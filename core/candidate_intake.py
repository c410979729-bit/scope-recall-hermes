"""Bringing candidates in: registration, source triggers and evaluation scheduling.

A claim version becomes a candidate when C2 registers it; sources that mention
it afterwards add evidence and, once that evidence settles, one evaluation is
queued per open question.  Nothing here writes a claim or grants authority.
"""

from __future__ import annotations

import hashlib
import json

from ..contracts import ContractError
from . import lineage
from .candidate_lifecycle import (
    MAX_CANDIDATE_EVIDENCE,
    MAX_NON_FIRST_HAND_EVIDENCE,
    RULE_VERSION,
    SELF_SUBJECTS,
    SOURCE_MATCH_LIMIT,
    CandidateRegistration,
    CandidateSourceTrigger,
    extract_trigger_terms,
    trigger_terms_for_payload,
)
from .candidate_tables import (
    ECHO_ORIGINS,
    EFFECTIVE_ORIGIN_SQL,
    EMPTY_FINGERPRINT,
    JUDGEABLE_STATES,
    UNRESOLVED_SUBJECT_REASON,
    CandidateTables,
    encode_refs,
    is_reachable,
    reachable_sql,
    rule,
    utc,
)
from .evidence_question import (
    AUTOMATIC_VERDICTS,
    PERSON_ABSENT_REASON,
    REPEAT_WITHOUT_RESTATEMENT_REASON,
    evidence_text,
    is_first_hand,
    needs_absent_person,
    nfkc_letters_and_digits,
    restatement_needle,
    rootless,
    unanswerable_reason,
)

#: Truncated source triggers still owe a page of candidates, joined to their
#: source so the audience filter can apply.
#: Read inside the worker's page writes, so it starts from the few triggers: CROSS JOIN keeps SQLite's join
#: order.  Left to choose, it starts from ``source_events`` through its scope index and looks up a trigger for
#: every source: 2.7-3.5 s a page on a shared store of 8,819 triggers (192 truncated), with the writer lease
#: held, where this order takes 4-5 ms.
_TRUNCATED_TRIGGERS = """FROM candidate_source_triggers t
    CROSS JOIN source_events s ON s.event_id=t.source_ref AND s.source_revision=t.source_revision
    WHERE t.truncated=1 AND {context}"""


class CandidateIntake(CandidateTables):
    """Register claim versions, index them for triggers and queue evaluations."""

    def register(
        self,
        candidate_ref: str,
        candidate_revision: int,
        *,
        observed_at: str,
        rule_version: str = RULE_VERSION,
        schedule_initial: bool = True,
    ) -> CandidateRegistration:
        """Observe one already-written fact version and register lifecycle metadata.

        Performs no claim write: C2 calls it inside the same transaction after
        its authoritative fact application.
        """
        now = utc(observed_at)
        rule_version = rule(rule_version)
        if type(schedule_initial) is not bool:
            raise ContractError("INPUT_INVALID", "candidate_schedule_initial")
        if (
            type(candidate_ref) is not str
            or not candidate_ref
            or type(candidate_revision) is not int
            or candidate_revision < 1
        ):
            raise ContractError("INPUT_INVALID", "candidate_ref")
        candidate = self._tx.claims.version(candidate_ref, candidate_revision)
        if candidate is None:
            raise ContractError("SOURCE_MISSING", "candidate")
        self._tx.claims.require_target(candidate)
        if candidate.current_revision != candidate_revision:
            raise ContractError("VERSION_CONFLICT", "candidate_revision")
        prior = self._lifecycle_row(candidate_ref, candidate_revision)
        state, reason, updated_at = _registration_target(candidate, prior, rule_version, now)
        if state == "pending_evaluation" and needs_absent_person(
            candidate.payload, self._cited_origins(candidate.ref, candidate.revision)
        ):
            # See core/evidence_question.py: only the person's own words can
            # promote it, and their consolidation proposes it with that authority.
            state, reason, updated_at = "archived", PERSON_ABSENT_REASON, now
            self._retire_evaluations(candidate.ref, candidate.revision, PERSON_ABSENT_REASON, now)
        self._write_lifecycle(candidate, state, reason, rule_version, now, updated_at)
        if self.retire_unresolved_subjects(now=now, refs=((candidate.ref, candidate.revision),)):
            state, reason = "archived", UNRESOLVED_SUBJECT_REASON
        evaluation_id, queued = None, False
        if is_reachable(state, reason):
            self._index(candidate, now)
            if state == "pending_evaluation" and schedule_initial:
                released = (
                    prior is not None
                    and prior["processing_state"] == "blocked"
                    and str(prior["reason"]).startswith("suppressed:")
                )
                evaluation_id, queued = self._schedule(
                    candidate, now=now, rule_version=rule_version, resume_suppressed=released
                )
            elif state == "pending_evaluation":
                self._move(
                    candidate.ref,
                    candidate.revision,
                    "waiting_evidence",
                    "evaluated_waiting_evidence",
                    now=now,
                    evaluated_at=now,
                )
            current = self._lifecycle_row(candidate.ref, candidate.revision)
            state, reason = current["processing_state"], current["reason"]
        disposition = "inserted" if prior is None else "updated"
        if prior is not None and (prior["processing_state"], prior["reason"]) == (state, reason) and not queued:
            disposition = "unchanged"
        return CandidateRegistration(
            candidate.ref, candidate.revision, state, reason, disposition, evaluation_id, queued
        )

    def _write_lifecycle(
        self, candidate, state: str, reason: str, rule_version: str, now: str, updated_at: str
    ) -> None:
        """Upsert the candidate's row; older revisions of the claim can no longer be judged."""
        conn = self._write()
        conn.execute(
            """UPDATE candidate_lifecycle SET processing_state='archived',reason='superseded_by_candidate_revision',
               dormant_at=?,updated_at=? WHERE candidate_ref=? AND candidate_revision<>?
               AND processing_state NOT IN ('resolved','blocked')""",
            (now, now, candidate.ref, candidate.revision),
        )
        self._retire_evaluations(candidate.ref, candidate.revision, "candidate_revision_changed", now, others=True)
        conn.execute(
            """INSERT INTO candidate_lifecycle(
                candidate_ref,candidate_revision,scope_id,project_id,branch_id,processing_state,reason,
                rule_version,evidence_fingerprint,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(candidate_ref,candidate_revision) DO UPDATE SET
                    processing_state=excluded.processing_state,reason=excluded.reason,
                    rule_version=excluded.rule_version,updated_at=excluded.updated_at""",
            (
                candidate.ref,
                candidate.revision,
                candidate.scope_id,
                candidate.project_id,
                candidate.branch_id,
                state,
                reason,
                rule_version,
                EMPTY_FINGERPRINT,
                now,
                updated_at,
            ),
        )
        # Older revisions of this claim were archived above and can never be woken again; drop all trigger terms for
        # ``candidate_ref`` so superseded revisions do not accumulate in ``candidate_trigger_terms``.
        conn.execute(
            "DELETE FROM candidate_trigger_terms WHERE candidate_ref=?",
            (candidate.ref,),
        )

    def _index(self, candidate, now: str) -> None:
        """Make the candidate findable by later sources and seed it from its own evidence links."""
        conn = self._write()
        conn.executemany(
            "INSERT INTO candidate_trigger_terms(term,candidate_ref,candidate_revision) VALUES (?,?,?)",
            ((term, candidate.ref, candidate.revision) for term in _trigger_terms(candidate)),
        )
        for source_ref, source_revision in lineage.evidence(conn, "claim", candidate.ref, candidate.revision):
            self._add_evidence(candidate, source_ref, source_revision, now)

    def _add_evidence(self, candidate, source_ref: str, source_revision: int, now: str) -> bool:
        source = self._tx.source(source_ref, source_revision)
        if source is None or source.suppressed or (source.event or {}).get("origin") in ECHO_ORIGINS:
            return False
        if (source.scope_id, source.project_id, source.branch_id) != (
            candidate.scope_id,
            candidate.project_id,
            candidate.branch_id,
        ):
            return False
        inserted = (
            self._write()
            .execute(
                """INSERT INTO candidate_evidence(
                candidate_ref,candidate_revision,source_ref,source_revision,observed_at)
                VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING""",
                (candidate.ref, candidate.revision, source_ref, source_revision, now),
            )
            .rowcount
            == 1
        )
        if not inserted:
            return False
        return self._trim_candidate_evidence(candidate.ref, candidate.revision, source_ref, source_revision)

    def _trim_candidate_evidence(self, ref: str, revision: int, source_ref: str, source_revision: int) -> bool:
        """Keep at most ``MAX_CANDIDATE_EVIDENCE`` rows by sliding out oldest dead/non-direct tail rows."""
        conn = self._write()
        if (
            conn.execute(
                "SELECT 1 FROM candidate_evidence WHERE candidate_ref=? AND candidate_revision=? LIMIT 1 OFFSET ?",
                (ref, revision, MAX_CANDIDATE_EVIDENCE),
            ).fetchone()
            is None
        ):
            return True
        keepers = conn.execute(
            f"""SELECT e.source_ref,e.source_revision,e.observed_at
            FROM candidate_evidence e
            LEFT JOIN source_events s
              ON s.event_id=e.source_ref AND s.source_revision=e.source_revision
            WHERE e.candidate_ref=? AND e.candidate_revision=?
            ORDER BY ({EFFECTIVE_ORIGIN_SQL}='human_direct') DESC,
                     (s.event_id IS NOT NULL AND s.read_blocked=0 AND s.suppressed=0) DESC,
                     e.observed_at DESC,e.source_ref,e.source_revision DESC
            LIMIT ?""",
            (ref, revision, MAX_CANDIDATE_EVIDENCE),
        ).fetchall()
        conn.execute(
            "DELETE FROM candidate_evidence WHERE candidate_ref=? AND candidate_revision=?",
            (ref, revision),
        )
        conn.executemany(
            "INSERT INTO candidate_evidence"
            "(candidate_ref,candidate_revision,source_ref,source_revision,observed_at)"
            " VALUES (?,?,?,?,?)",
            [(ref, revision, row[0], row[1], row[2]) for row in keepers],
        )
        return any(row[0] == source_ref and row[1] == source_revision for row in keepers)

    def observe_source(
        self,
        source_ref: str,
        source_revision: int,
        *,
        observed_at: str,
        rule_version: str = RULE_VERSION,
        limit: int = SOURCE_MATCH_LIMIT,
        _resume: bool = False,
        _matched: list[tuple[str, int]] | None = None,
    ) -> CandidateSourceTrigger:
        """Wake a bounded set of indexed, same-audience candidates with this source.

        ``_matched`` is the page ``next_source_page`` chose in a read; each candidate on it is checked again
        here, under the writer lease, before it takes the evidence.
        """
        if type(limit) is not int or not 1 <= limit <= SOURCE_MATCH_LIMIT:
            raise ContractError("INPUT_INVALID", "candidate_match_limit")
        now = utc(observed_at)
        rule_version = rule(rule_version)
        source = self._tx.source(source_ref, source_revision)
        current = self._tx.sources.source_current(source_ref)
        if source is None or source.suppressed or current is None or current.revision != source_revision:
            raise ContractError("SOURCE_MISSING", "candidate_trigger_source")
        conn = self._write()
        prior = conn.execute(
            "SELECT * FROM candidate_source_triggers WHERE source_ref=? AND source_revision=?",
            (source_ref, source_revision),
        ).fetchone()
        if prior is not None and not (_resume and prior["truncated"]):
            return CandidateSourceTrigger(
                source_ref,
                source_revision,
                "duplicate",
                prior["matched_count"],
                prior["scheduled_count"],
                bool(prior["truncated"]),
            )
        # Only first-hand testimony can pose a new question (``question_digest``).  Other evidence is recorded for
        # the next evaluation and changes nothing else about the candidate: marked pending and its clock reset, a
        # candidate would wait for an evaluation nothing schedules (2,045 did in one store), and a tool output
        # every few days would keep it from ever going dormant.  Its ``updated_at`` stays too, which is the
        # dormancy clock of a candidate with no first-hand evidence since it was evaluated.
        first_hand = is_first_hand(evidence_text(source).origin)

        def link(rows: list[tuple[str, int]], *, recheck: bool) -> tuple[int, int]:
            matched = scheduled = 0
            for candidate_ref, candidate_revision in rows[:limit]:
                candidate = self._tx.claims.version(candidate_ref, candidate_revision)
                if candidate is None or candidate.current_revision != candidate.revision:
                    continue
                if recheck:
                    # Read before this write: it may have been archived, suppressed or resolved since.
                    lifecycle = self._lifecycle_row(candidate.ref, candidate.revision)
                    if (
                        candidate.suppressed
                        or lifecycle is None
                        or not is_reachable(lifecycle["processing_state"], lifecycle["reason"])
                    ):
                        continue
                if not self._add_evidence(candidate, source_ref, source_revision, now):
                    continue
                matched += 1
                if not first_hand:
                    continue
                conn.execute(
                    f"""UPDATE candidate_lifecycle SET processing_state='pending_evaluation',reason='new_evidence',
                        last_evidence_at=?,updated_at=?,dormant_at=NULL
                        WHERE candidate_ref=? AND candidate_revision=? AND {reachable_sql()}""",
                    (now, now, candidate.ref, candidate.revision),
                )
                _, queued = self._schedule_when_settled(candidate, now=now, rule_version=rule_version)
                scheduled += int(queued)
            return matched, scheduled

        def here() -> list[tuple[str, int]]:
            return [
                (row["candidate_ref"], row["candidate_revision"])
                for row in self._candidates_mentioned_by(source, limit + 1)
            ]

        rows = here() if _matched is None else _matched
        matched, scheduled = link(rows, recheck=_matched is not None)
        if _matched is not None and rows and not matched:
            # Another drain linked this page between the read and this write.  Closing on it would leave the
            # candidates past it without this source, so the next page is found here instead.
            rows = here()
            matched, scheduled = link(rows, recheck=False)
        # Evidence membership is the cursor, so a page that linked nothing puts
        # the same rows first in line again and resuming it can never finish.
        # Only a page that made progress keeps its remainder open.
        truncated = len(rows) > limit and matched > 0
        # A resumed page adds to the counts the first page recorded.
        conn.execute(
            """INSERT INTO candidate_source_triggers(
                source_ref,source_revision,matched_count,scheduled_count,truncated,processed_at)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(source_ref,source_revision) DO UPDATE SET
                    matched_count=candidate_source_triggers.matched_count+excluded.matched_count,
                    scheduled_count=candidate_source_triggers.scheduled_count+excluded.scheduled_count,
                    truncated=excluded.truncated,processed_at=excluded.processed_at""",
            (source_ref, source_revision, matched, scheduled, int(truncated), now),
        )
        return CandidateSourceTrigger(source_ref, source_revision, "processed", matched, scheduled, truncated)

    def matching_candidates_for_event(
        self,
        *,
        content: str,
        effective_origin: str,
        scope_id: str,
        project_id: str | None,
        branch_id: str | None,
        limit: int,
        exclude_source: tuple[str, int] | None = None,
    ) -> list[dict]:
        """Reachable same-audience candidate heads that ``content`` can speak to.

        First-hand testimony needs only `(candidate_ref, candidate_revision)` in `updated_at` order, so SQLite orders
        and truncates to ``limit`` without reading ``claim_versions.payload_json`` overflow pages across thousands of
        candidates. Non-first-hand sources inspect ``payload_json`` in small ordered chunks and stop once ``limit``
        restating or subject-naming candidates are found.
        """
        if effective_origin in ECHO_ORIGINS:
            return []
        terms = extract_trigger_terms(content)
        if not terms:
            return []
        first_hand = is_first_hand(effective_origin)
        context, params = self._context("l.")
        not_linked = ""
        not_linked_params: tuple = ()
        if exclude_source is not None:
            not_linked = (
                " AND NOT EXISTS(SELECT 1 FROM candidate_evidence e"
                " WHERE e.candidate_ref=l.candidate_ref AND e.candidate_revision=l.candidate_revision"
                " AND e.source_ref=? AND e.source_revision=?)"
            )
            not_linked_params = exclude_source
        evidence_cap = ""
        evidence_cap_params: tuple = ()
        if not first_hand:
            evidence_cap = (
                " AND NOT EXISTS(SELECT 1 FROM candidate_evidence cap"
                " WHERE cap.candidate_ref=l.candidate_ref AND cap.candidate_revision=l.candidate_revision"
                " LIMIT 1 OFFSET ?)"
            )
            evidence_cap_params = (MAX_NON_FIRST_HAND_EVIDENCE - 1,)
        conn = self._read()
        # Non-first-hand outputs never schedule evaluations; cap their candidate scan so long assistant drafts
        # or tool transcripts do not read thousands of claim_versions overflow pages during a live capture.
        scan_limit = limit if first_hand else max(limit * 8, 192)
        row = conn.execute(
            f"""SELECT json_group_array(json_array(candidate_ref,candidate_revision)) FROM (
                SELECT l.candidate_ref,l.candidate_revision
                FROM (
                    SELECT DISTINCT t.candidate_ref,t.candidate_revision
                    FROM json_each(?) j CROSS JOIN candidate_trigger_terms t ON t.term=j.value
                ) m
                JOIN candidate_lifecycle l USING(candidate_ref,candidate_revision)
                JOIN claims c ON c.claim_id=l.candidate_ref
                WHERE {context}
                  AND l.scope_id=? AND l.project_id IS ? AND l.branch_id IS ?
                  AND c.current_revision=l.candidate_revision AND c.read_blocked=0 AND c.suppressed=0
                  AND {reachable_sql("l.")}{not_linked}{evidence_cap}
                ORDER BY l.updated_at,l.candidate_ref,l.candidate_revision LIMIT ?)""",
            (
                json.dumps(terms, ensure_ascii=False),
                *params,
                scope_id,
                project_id,
                branch_id,
                *not_linked_params,
                *evidence_cap_params,
                scan_limit,
            ),
        ).fetchone()
        pairs = [(str(ref), int(rev)) for ref, rev in json.loads(row[0])]
        if first_hand:
            return [{"candidate_ref": ref, "candidate_revision": rev} for ref, rev in pairs[:limit]]
        if not pairs:
            return []
        letters = nfkc_letters_and_digits(content)
        matched: list[dict] = []
        chunk_size = 128
        for offset in range(0, len(pairs), chunk_size):
            chunk = pairs[offset : offset + chunk_size]
            placeholders = ",".join("(?,?)" for _ in chunk)
            # Keep the bounded payload page on the SQLite side of the Python row boundary.
            page = conn.execute(
                "SELECT json_group_array(json_array(claim_id,revision,payload_json)) FROM claim_versions"
                f" WHERE (claim_id,revision) IN (VALUES {placeholders})",
                tuple(val for pair in chunk for val in pair),
            ).fetchone()
            payloads = {(ref, rev): payload for ref, rev, payload in json.loads(page[0])}
            for ref, rev in chunk:
                pjson = payloads.get((ref, rev))
                if pjson is not None and _speaks_to(json.loads(pjson), letters):
                    matched.append({"candidate_ref": ref, "candidate_revision": rev, "payload_json": pjson})
                    if len(matched) >= limit:
                        return matched
        return matched

    def _candidates_mentioned_by(self, source, limit: int) -> list:
        """Reachable same-audience candidate heads this source can speak to, not yet holding it."""
        if source.event.get("origin") in ECHO_ORIGINS:
            return []
        return self.matching_candidates_for_event(
            content=source.event["content"],
            effective_origin=evidence_text(source).origin,
            scope_id=source.scope_id,
            project_id=source.project_id,
            branch_id=source.branch_id,
            limit=limit,
            exclude_source=(source.ref, source.revision),
        )

    def _schedule_when_settled(self, candidate, *, now: str, rule_version: str) -> tuple[int | None, bool]:
        """Schedule only once this candidate has stopped collecting evidence.

        One schedule per arriving source, each retiring the ones still waiting,
        would pile evaluations up; ``core/candidate_debounce.py`` holds the
        window, and the slow pace of one asked many times without settling.
        The evidence is recorded either way, so nothing is dropped by waiting.
        """
        row = self._lifecycle_row(candidate.ref, candidate.revision)
        if row is None:
            return None, False
        queued = (
            self._read()
            .execute(
                "SELECT 1 FROM candidate_evaluations WHERE candidate_ref=? AND candidate_revision=? AND state='queued'",
                (candidate.ref, candidate.revision),
            )
            .fetchone()
            is not None
        )
        if self._ready_reason(row, now, has_queued_evaluation=queued) is None:
            return None, False
        return self._schedule(candidate, now=now, rule_version=rule_version)

    def _schedule(
        self, candidate, *, now: str, rule_version: str, resume_suppressed: bool = False
    ) -> tuple[int | None, bool]:
        """Queue one evaluation for the candidate's current question.

        Returns ``(evaluation_id, queued)``; ``queued`` is False when the
        candidate cannot be reached, holds no admissible evidence, or the same
        question was already asked under this rule version.
        """
        conn = self._write()
        self.retire_unresolved_subjects(now=now, refs=((candidate.ref, candidate.revision),))
        row = self._lifecycle_row(candidate.ref, candidate.revision)
        if row is None or not is_reachable(row["processing_state"], row["reason"]):
            return None, False
        payload = getattr(candidate, "payload", None)
        if needs_absent_person(payload, self._cited_origins(candidate.ref, candidate.revision)):
            # A candidate registered before this rule: archive it the way registration would.
            self._retire_evaluations(candidate.ref, candidate.revision, PERSON_ABSENT_REASON, now)
            self._move(candidate.ref, candidate.revision, "archived", PERSON_ABSENT_REASON, now=now, dormant_at=now)
            conn.execute(
                "DELETE FROM candidate_trigger_terms WHERE candidate_ref=? AND candidate_revision=?",
                (candidate.ref, candidate.revision),
            )
            return None, False
        refs, digest = self._question(candidate.ref, candidate.revision)
        if not refs:
            self._move(candidate.ref, candidate.revision, "waiting_evidence", "no_valid_evidence", now=now)
            return None, False
        epoch = int(conn.execute("SELECT memory_epoch FROM instance_meta WHERE singleton=1").fetchone()[0])
        unanswerable = self._unanswerable(candidate, refs)
        if unanswerable is None:
            verdicts, judged = self._model_verdicts(candidate.ref, candidate.revision)
            if verdicts >= AUTOMATIC_VERDICTS and not self._restated_in_unjudged(payload, refs, judged):
                unanswerable = REPEAT_WITHOUT_RESTATEMENT_REASON
        if unanswerable is not None:
            self._record_unanswerable(
                candidate, refs, digest, unanswerable, epoch=epoch, now=now, rule_version=rule_version
            )
            return None, False
        inserted = conn.execute(
            """INSERT INTO candidate_evaluations(
                candidate_ref,candidate_revision,evidence_fingerprint,evidence_refs_json,rule_version,
                memory_epoch,state,reason,created_at)
                VALUES (?,?,?,?,?,?,'queued','new_evidence',?)
                ON CONFLICT(candidate_ref,candidate_revision,evidence_fingerprint,rule_version) DO NOTHING""",
            (candidate.ref, candidate.revision, digest, encode_refs(refs), rule_version, epoch, now),
        )
        if inserted.rowcount != 1:
            conn.execute(
                "UPDATE candidate_lifecycle SET evidence_fingerprint=? WHERE candidate_ref=? AND candidate_revision=?",
                (digest, candidate.ref, candidate.revision),
            )
            if resume_suppressed:
                evaluation_id = self._requeue_suppressed(candidate, digest, rule_version, epoch, now)
                if evaluation_id is not None:
                    return evaluation_id, True
                self._move(candidate.ref, candidate.revision, "waiting_evidence", "suppression_released", now=now)
            return None, False
        evaluation_id = int(inserted.lastrowid)
        self._supersede_unstarted(candidate, evaluation_id, now)
        work_id = self._enqueue(candidate.ref, evaluation_id, now)
        conn.execute("UPDATE candidate_evaluations SET work_id=? WHERE evaluation_id=?", (work_id, evaluation_id))
        conn.execute(
            """UPDATE candidate_lifecycle SET processing_state='pending_evaluation',reason='new_evidence',
               rule_version=?,evidence_fingerprint=?,updated_at=?
               WHERE candidate_ref=? AND candidate_revision=?""",
            (rule_version, digest, now, candidate.ref, candidate.revision),
        )
        return evaluation_id, True

    def _unanswerable(self, candidate, refs) -> str | None:
        """Why no verdict on this evidence could promote the candidate; see ``core/evidence_question.py``."""
        payload = getattr(candidate, "payload", None)
        evidence = []
        for ref, revision in refs:
            source = self._tx.source(ref, revision)
            if source is None or source.suppressed:
                # Unreadable evidence is the worker's fence to judge, not this one.
                return None
            evidence.append(evidence_text(source))
        return unanswerable_reason(payload, evidence) or rootless(
            self._cited_origins(candidate.ref, candidate.revision), evidence
        )

    def _record_unanswerable(
        self, candidate, refs, digest: str, reason: str, *, epoch: int, now: str, rule_version: str
    ) -> None:
        """Answer the question without a model: recorded like a verdict, so it is never asked again.

        The row carries no work item and no model attempt.  Its fingerprint is
        what stops the settle sweep from selecting the same question every
        drain; new first-hand evidence poses a new question and is checked anew.
        A candidate that still holds a queued evaluation keeps its state, so
        that evaluation can run on the evidence it was queued with.
        """
        conn = self._write()
        inserted = conn.execute(
            """INSERT INTO candidate_evaluations(
                candidate_ref,candidate_revision,evidence_fingerprint,evidence_refs_json,rule_version,
                memory_epoch,state,reason,created_at,completed_at)
                VALUES (?,?,?,?,?,?,'waiting_evidence',?,?,?)
                ON CONFLICT(candidate_ref,candidate_revision,evidence_fingerprint,rule_version) DO NOTHING""",
            (candidate.ref, candidate.revision, digest, encode_refs(refs), rule_version, epoch, reason, now, now),
        )
        conn.execute(
            "UPDATE candidate_lifecycle SET evidence_fingerprint=? WHERE candidate_ref=? AND candidate_revision=?",
            (digest, candidate.ref, candidate.revision),
        )
        if inserted.rowcount != 1:
            return
        queued = conn.execute(
            "SELECT 1 FROM candidate_evaluations WHERE candidate_ref=? AND candidate_revision=? AND state='queued'",
            (candidate.ref, candidate.revision),
        ).fetchone()
        if queued is None:
            self._move(candidate.ref, candidate.revision, "waiting_evidence", reason, now=now, evaluated_at=now)

    def _supersede_unstarted(self, candidate, evaluation_id: int, now: str) -> None:
        """An older queued evaluation would judge a strictly smaller evidence set.

        Only evaluations that have not begun a model attempt are superseded:
        ``model_attempted_at IS NULL`` is the at-most-once fence, and touching a
        started one would race the worker holding it.  Their work items are
        retired only while still ``pending`` for the same reason.
        """
        conn = self._write()
        conn.execute(
            """UPDATE work_items SET state='obsolete' WHERE state='pending' AND work_id IN (
                   SELECT work_id FROM candidate_evaluations
                   WHERE candidate_ref=? AND candidate_revision=? AND evaluation_id<>?
                     AND state='queued' AND model_attempted_at IS NULL AND work_id IS NOT NULL)""",
            (candidate.ref, candidate.revision, evaluation_id),
        )
        conn.execute(
            """UPDATE candidate_evaluations SET state='obsolete',reason='superseded_by_new_evidence',completed_at=?
               WHERE candidate_ref=? AND candidate_revision=? AND evaluation_id<>?
                 AND state='queued' AND model_attempted_at IS NULL""",
            (now, candidate.ref, candidate.revision, evaluation_id),
        )

    def _enqueue(self, candidate_ref: str, evaluation_id: int, now: str) -> int:
        subject = "candidate:" + candidate_ref
        if not self._tx.work.enqueue("evaluate_candidate", subject, evaluation_id, available_at=now):
            raise ContractError("STORAGE_UNAVAILABLE", "candidate_work_missing")
        return (
            self._read()
            .execute(
                """SELECT work_id FROM work_items WHERE work_type='evaluate_candidate'
               AND subject_ref=? AND subject_revision=?""",
                (subject, evaluation_id),
            )
            .fetchone()[0]
        )

    def pending_source_pages(self) -> int:
        """The scoped durable remainder, including pages with no work yet."""
        context, params = self._context("s.")
        return (
            self._read()
            .execute(
                f"SELECT count(*) {_TRUNCATED_TRIGGERS.format(context=context)}",
                params,
            )
            .fetchone()[0]
        )

    def _oldest_owed_page(self):
        """The truncated trigger that has waited longest, as its source ref and revision; None when none waits."""
        context, params = self._context("s.")
        return (
            self._read()
            .execute(
                f"""SELECT t.source_ref,t.source_revision {_TRUNCATED_TRIGGERS.format(context=context)}
                ORDER BY t.processed_at,t.source_ref,t.source_revision LIMIT 1""",
                params,
            )
            .fetchone()
        )

    def next_source_page(self) -> tuple[str, int, list[tuple[str, int]] | None] | None:
        """The next page a truncated trigger owes, chosen in a read: its source and the candidates it names.

        Finding the candidates is most of a page: every candidate that shares a term with the source is
        joined, de-duplicated and sorted, and a source that is not first-hand is then read against them one
        by one.  Inside the page's write that would hold the writer lease 0.5-7.4 s a page on a shared store
        (median 1.3 s), and every hook that waited its second for the lease meanwhile would lose its capture.
        ``resume_source_pages(page=...)`` then links in a write of its own, checking each candidate again.
        The candidates are ``None`` when the source is gone: that write closes the trigger.
        """
        row = self._oldest_owed_page()
        if row is None:
            return None
        source = self._tx.source(row["source_ref"], row["source_revision"])
        current = self._tx.sources.source_current(row["source_ref"])
        if source is None or source.suppressed or current is None or current.revision != source.revision:
            return row["source_ref"], row["source_revision"], None
        return (
            row["source_ref"],
            row["source_revision"],
            [
                (match["candidate_ref"], match["candidate_revision"])
                for match in self._candidates_mentioned_by(source, SOURCE_MATCH_LIMIT + 1)
            ],
        )

    def resume_source_pages(
        self, *, now: str, page: tuple[str, int, list[tuple[str, int]] | None] | None = None
    ) -> int:
        """Continue one bounded page using persisted evidence membership as cursor.

        With ``page`` (from ``next_source_page``) the candidates are the ones that read found; without it
        they are found here, inside this write.
        """
        if page is None:
            row = self._oldest_owed_page()
            if row is None:
                return 0
            source_ref, source_revision, matched = row["source_ref"], row["source_revision"], None
        else:
            # A source the read found gone comes back as ``None`` candidates, found again here: the source is
            # checked first, so the trigger closes below.
            source_ref, source_revision, matched = page
            still = (
                self._read()
                .execute(
                    "SELECT truncated FROM candidate_source_triggers WHERE source_ref=? AND source_revision=?",
                    (source_ref, source_revision),
                )
                .fetchone()
            )
            if still is None or not still["truncated"]:
                return 0
        try:
            return self.observe_source(
                source_ref, source_revision, observed_at=now, _resume=True, _matched=matched
            ).matched
        except ContractError as exc:
            if exc.code != "SOURCE_MISSING":
                raise
            # Deleted, suppressed or superseded evidence cannot wake more claims.
            self._write().execute(
                "UPDATE candidate_source_triggers SET truncated=0,processed_at=? WHERE source_ref=? AND source_revision=?",
                (now, source_ref, source_revision),
            )
            return 0

    def backfill(self, *, now: str, limit: int = 8) -> int:
        """Bounded one-way cursor over proposed/disputed claim heads registered before the lifecycle existed."""
        if type(limit) is not int or not 1 <= limit <= 8:
            raise ContractError("INPUT_INVALID", "candidate_backfill_limit")
        now = utc(now)
        context, params = self._context("c.")
        partition_key = hashlib.sha256(json.dumps(params, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        cursor_name = f"claim_backfill_1108:{partition_key}"
        conn = self._write()
        cursor = conn.execute(
            "SELECT position_ref,position_revision,processed_count,completed FROM candidate_scan_cursors "
            "WHERE cursor_name=?",
            (cursor_name,),
        ).fetchone()
        if cursor is not None and int(cursor["completed"] or 0):
            return 0
        position_ref = str(cursor["position_ref"] or "") if cursor else ""
        position_revision = int(cursor["position_revision"] or 0) if cursor else 0
        rows = conn.execute(
            f"""SELECT c.claim_id,v.revision FROM claims c JOIN claim_versions v
                 ON v.claim_id=c.claim_id AND v.revision=c.current_revision
                WHERE {context} AND c.read_blocked=0 AND c.suppressed=0
                  AND v.state IN ('proposed','disputed')
                  AND (c.claim_id>? OR (c.claim_id=? AND v.revision>?))
                  AND NOT EXISTS(SELECT 1 FROM candidate_lifecycle l
                      WHERE l.candidate_ref=c.claim_id AND l.candidate_revision=v.revision)
                ORDER BY c.claim_id,v.revision LIMIT ?""",
            (*params, position_ref, position_ref, position_revision, limit),
        ).fetchall()
        for row in rows:
            self.register(row["claim_id"], row["revision"], observed_at=now)
            position_ref, position_revision = row["claim_id"], int(row["revision"])
        processed = int(cursor["processed_count"] if cursor else 0) + len(rows)
        conn.execute(
            """INSERT INTO candidate_scan_cursors(
                cursor_name,position_ref,position_revision,processed_count,completed,updated_at)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(cursor_name) DO UPDATE SET position_ref=excluded.position_ref,
                    position_revision=excluded.position_revision,processed_count=excluded.processed_count,
                    completed=excluded.completed,updated_at=excluded.updated_at""",
            (
                cursor_name,
                position_ref or (cursor["position_ref"] if cursor else None),
                position_revision or (cursor["position_revision"] if cursor else None),
                processed,
                int(len(rows) < limit),
                now,
            ),
        )
        return len(rows)


def _registration_target(candidate, prior, rule_version: str, now: str) -> tuple[str, str, str]:
    """Where registration puts the candidate: ``(processing_state, reason, updated_at)``."""
    judgeable = candidate.state in JUDGEABLE_STATES
    if judgeable:
        state, reason = "pending_evaluation", "candidate_registered"
    elif candidate.state == "active":
        state, reason = "resolved", "fact_active"
    else:
        state, reason = "archived", f"fact_{candidate.state}"
    if prior is None:
        return state, reason, now
    if prior["processing_state"] == "blocked" and not (
        str(prior["reason"]).startswith("suppressed:") and not candidate.suppressed
    ):
        return "blocked", prior["reason"], now
    if prior["processing_state"] == "blocked":
        return state, reason, now
    if judgeable and prior["rule_version"] == rule_version:
        # A replayed registration is a no-op: it cannot turn waiting or dormant
        # back into pending without a new evidence fingerprint.
        return prior["processing_state"], prior["reason"], prior["updated_at"]
    if judgeable:
        return "pending_evaluation", "rule_version_changed", now
    return state, reason, now


def _speaks_to(payload, letters: str) -> bool:
    """Whether a source that is not first-hand restates this candidate or names its subject.

    Compared on letters and digits, as ``evidence_question.restates`` compares.
    A self subject such as 我 names nearly every message, so it never counts.
    """
    needle = restatement_needle(payload)
    if not needle or needle in letters:
        return True

    subject = str(payload.get("subject") or "") if isinstance(payload, dict) else ""
    if subject.casefold() in SELF_SUBJECTS:
        return False
    named = nfkc_letters_and_digits(subject)
    return bool(named) and named in letters


def _trigger_terms(candidate) -> tuple[str, ...]:
    return trigger_terms_for_payload(candidate.payload)


__all__ = ["CandidateIntake"]
