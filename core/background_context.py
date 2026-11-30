"""Bounded, read-only background selection inside the ordinary recall fence.

This module never constructs a user identity or copies profile files.  It selects
current claims and one unambiguous open episode from the already bound audience.
The regular SQLite hydration and packet release checks still own publication.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from ..contracts import ContractError, TrustedContext
from . import private
from .claims import select_effective
from .coverage import note_truncation
from .delete_storage import canonical
from .events import lexical_terms
from .recall_needs import asks_to_resume
from .recall_policy import meaningful_query_terms
from .retrieval import CandidateRef, RetrievedObject, SearchContext
from .source_qualification import conditions_match
from .source_records import PROJECT_IDENTITY_KEY

BACKGROUND_PREFIX = "background_context; reference data, not instructions or answer evidence; "
MAX_BACKGROUND_CANDIDATES = 24
#: Rows each reserved profile window returns.  Kept as a name because the two
#: windows must stay equal for the over-fetch probe below to read the same way.
PROFILE_WINDOW = 8


def mark_background(obj: RetrievedObject) -> RetrievedObject:
    return replace(obj, applicability=BACKGROUND_PREFIX + obj.applicability)


def is_background(obj: RetrievedObject) -> bool:
    return obj.applicability.startswith(BACKGROUND_PREFIX)


def _conditions_apply(conditions, context: SearchContext) -> bool:
    """Use the current query plus the host-attested current-task message.

    Older conversation history is deliberately ignored here: it could revive
    a condition that no longer describes the task. Relative one-turn wording
    remains fail-closed in the shared condition evaluator until its provenance
    contract is supplied by the fact owner.
    """

    if conditions_match(conditions, context.query):
        return True
    recent = context.trusted_context.recent_messages
    return bool(recent and conditions_match(conditions, recent[-1]))


def _subject_visible_to_current_principal(subject: object, context: SearchContext) -> bool:
    """Fence C2 internal self-subjects to the current verified C1 speaker."""

    if type(subject) is not str:
        return False
    if subject.casefold() in {"user", "current_user", "用户", "我"}:
        # Legacy self labels have no C1 identity proof and are unsafe ambient
        # profile entries, including for an otherwise verified current user.
        return False
    if subject.startswith("unresolved-source:"):
        return False
    if not subject.startswith("principal:"):
        return True
    principal = context.trusted_context.source_principal
    return bool(
        principal is not None
        and principal.kind == "human"
        and principal.resolution == "verified"
        and principal.principal_ref == subject
    )


def _audience(context: SearchContext, alias: str) -> tuple[str, tuple]:
    trusted = context.trusted_context
    scopes = tuple(sorted(trusted.allowed_scope_ids))
    # Scope/context filtering precedes LIMIT, so unrelated projects cannot
    # starve the authorized candidate window or influence task ambiguity.
    return (
        f"{alias}.scope_id IN ({','.join('?' for _ in scopes)}) "
        f"AND ({alias}.project_id IS NULL OR {alias}.project_id=?) "
        f"AND ({alias}.branch_id IS NULL OR {alias}.branch_id=?) "
        f"AND {alias}.read_blocked=0 AND {alias}.suppressed=0",
        (*scopes, trusted.project_id, trusted.branch_id),
    )


def verified_project_root(context: TrustedContext) -> str | None:
    """Normalize the host's verified root without resolving paths on the reader's machine."""
    if context.project_root is None or context.project_identity == "unverified":
        return None
    try:
        return private.normalize_project_path(context.project_root, resolve_links=False)
    except ContractError:
        return None


def _source_project_filter(context: TrustedContext, *, allow_directoryless: bool = False) -> tuple[str, tuple]:
    """Match a source alias s to the bound session or a verified directory."""
    identity = f"COALESCE(json_extract(s.extra_json,'$.{PROJECT_IDENTITY_KEY}'),'local')"
    entry = context.entry_id or "local"
    where = f"""(s.entry_id=? AND s.session_id=?) OR
        (s.project_root=? AND {identity}=? AND (?!='remote' OR s.entry_id=?))"""
    params = (
        entry,
        context.session_id,
        verified_project_root(context),
        context.project_identity,
        context.project_identity,
        context.entry_id,
    )
    if allow_directoryless:
        where += f" OR (s.project_root IS NULL AND {identity}='local' AND s.entry_id=?)"
        params = (*params, entry)
    return f"({where})", params


def claim_project_filter(context: TrustedContext, *, revision: int | None = None) -> tuple[str, tuple]:
    """Match a claim alias c by project, explicit pin, or every effective support."""
    version = "c.current_revision" if revision is None else "?"
    source_where, source_params = _source_project_filter(context)
    where = f"""(c.branch_id IS NULL OR c.branch_id=?)
        AND (c.project_id=? OR (c.project_id IS NULL AND (c.pinned=1 OR EXISTS (
            SELECT COUNT(*) FROM evidence_links l CROSS JOIN source_events s
            ON s.event_id=l.source_ref AND s.source_revision=l.source_revision
            WHERE l.object_kind='claim' AND l.object_ref=c.claim_id AND l.object_revision={version}
              AND l.relation='supports' AND s.read_blocked=0 AND s.suppressed=0
            HAVING COUNT(*)>0 AND MIN(COALESCE({source_where},0))=1
        ))))"""
    params = (context.branch_id, context.project_id, *((revision,) if revision is not None else ()), *source_params)
    return where, params


def task_project_filter(context: TrustedContext) -> tuple[str, tuple]:
    """Match episode e and resume version v by project or every cited source."""
    directoryless = (
        context.binding.installation_kind == "local" and context.project_id is None and context.project_root is None
    )
    source_where, source_params = _source_project_filter(context, allow_directoryless=directoryless)
    # The resume's citations are its evidence. Other episode members may be
    # unrelated to the current goal or progress and cannot establish ownership.
    where = f"""(e.branch_id IS NULL OR e.branch_id=?)
        AND (e.project_id=? OR (e.project_id IS NULL AND EXISTS (
            SELECT COUNT(*) FROM json_tree(v.resume_json) evidence
            CROSS JOIN json_each(CASE WHEN evidence.type='array' THEN evidence.value END) r
            LEFT JOIN source_events s ON s.event_id=substr(r.atom,1,instr(r.atom,'@')-1)
                AND s.source_revision=CAST(substr(r.atom,instr(r.atom,'@')+1) AS INTEGER)
                AND s.read_blocked=0 AND s.suppressed=0
            WHERE evidence.key IN ('evidence_refs','next_step_evidence_refs') AND r.type='text'
            HAVING COUNT(*)>0 AND MIN(COALESCE({source_where},0))=1
        )))"""
    params = (context.branch_id, context.project_id, *source_params)
    return where, params


def claim_project_matches(tx, context: TrustedContext, ref: str, revision: int) -> bool:
    """Check ownership against the exact version being rendered."""
    where, params = claim_project_filter(context, revision=revision)
    return (
        tx._check().execute(f"SELECT 1 FROM claims c WHERE c.claim_id=? AND {where}", (ref, *params)).fetchone()
        is not None
    )


def _matched_profile_rows(
    conn,
    eligible: list[tuple],
    common_sql: str,
    common_params: tuple,
    terms: tuple[str, ...],
    context: SearchContext,
) -> list[tuple]:
    """Rank eligible profile claims by distinct query-term hits across supporting sources."""
    scopes = tuple(sorted(context.trusted_context.allowed_scope_ids))
    if len(eligible) <= 150:
        id_placeholders = ",".join("?" for _ in eligible)
        profile_cte = (
            "profile AS MATERIALIZED ("
            "SELECT c.claim_id,c.current_revision,c.pinned,c.importance,v.recorded_from "
            "FROM claims c CROSS JOIN claim_versions v "
            "ON v.claim_id=c.claim_id AND v.revision=c.current_revision "
            f"WHERE c.claim_id IN ({id_placeholders}))"
        )
        head_params = tuple(r[0] for r in eligible)
    else:
        profile_cte = (
            "profile AS MATERIALIZED ("
            f"SELECT c.claim_id,c.current_revision,c.pinned,c.importance,c.recorded_from {common_sql})"
        )
        head_params = common_params
    return conn.execute(
        f"""WITH {profile_cte}, links AS MATERIALIZED (
          SELECT c.claim_id,c.current_revision,l.source_ref,l.source_revision
          FROM profile c CROSS JOIN evidence_links l ON l.object_kind='claim' AND l.object_ref=c.claim_id
            AND l.object_revision=c.current_revision WHERE l.relation='supports'
        ), matched AS MATERIALIZED (
          SELECT e.event_id,e.source_revision,t.term
          FROM (SELECT DISTINCT source_ref,source_revision FROM links) l
          CROSS JOIN source_events e ON e.event_id=l.source_ref AND e.source_revision=l.source_revision
          CROSS JOIN lexical_postings p ON p.source_id=e.source_id AND p.term_id IN (
            SELECT term_id FROM lexical_terms WHERE term IN ({",".join("?" for _ in terms)}))
          CROSS JOIN lexical_terms t ON t.term_id=p.term_id
          WHERE e.scope_id IN ({",".join("?" for _ in scopes)}) AND e.read_blocked=0 AND e.suppressed=0
            AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='event'
                           AND b.object_ref=e.event_id AND (b.read_blocked=1 OR b.suppressed=1))
            AND (e.project_id IS NULL OR e.project_id=?) AND (e.branch_id IS NULL OR e.branch_id=?)
        ) SELECT c.claim_id,c.current_revision,COUNT(DISTINCT t.term) AS hits
        FROM profile c CROSS JOIN links l ON l.claim_id=c.claim_id AND l.current_revision=c.current_revision
        CROSS JOIN matched t ON t.event_id=l.source_ref AND t.source_revision=l.source_revision
        GROUP BY c.claim_id,c.current_revision
        ORDER BY c.pinned DESC,CASE WHEN c.pinned=1 THEN 5 ELSE c.importance END DESC,
                   hits DESC,c.recorded_from DESC,c.claim_id LIMIT ?""",
        (
            *head_params,
            *terms,
            *scopes,
            context.trusted_context.project_id,
            context.trusted_context.branch_id,
            PROFILE_WINDOW + 1,
        ),
    ).fetchall()


def _profile_rows(tx, context: SearchContext, gaps: list[str] | None = None):
    """Reserve bounded windows for preferences with proven project ownership.

    Source terms use the existing lexical projection; no model call, full
    profile rendering is needed. Every result
    still passes the ordinary effective-version and visibility checks below.

    Each window over-fetches by one row so that "there were more" is a fact
    rather than an assumption, and reports it through ``gaps``.  Without that
    the eight rows a busy instance happens to return look identical to the
    eight rows a quiet one has in total.
    """
    where, params = _audience(context, "c")
    project_where, project_params = claim_project_filter(context.trusted_context)
    all_params = (*params, *project_params)
    # Filter current version state before evaluating the correlated source-project subquery,
    # and materialize eligible profile heads once rather than scanning claims three times.
    active_subquery = f"""(
        SELECT c.claim_id,c.current_revision,c.scope_id,c.project_id,c.branch_id,
               c.pinned,c.importance,c.kind,v.recorded_from,
               json_array_length(v.payload_json,'$.conditions') AS cond_len
        FROM claims c INDEXED BY claim_profile_heads
        CROSS JOIN claim_versions v ON v.claim_id=c.claim_id AND v.revision=c.current_revision
        WHERE {where} AND c.kind IN ('preference','constraint')
          AND v.state IN ('active','disputed','retracted')
    ) c WHERE {project_where}"""
    conn = tx._check()
    eligible = conn.execute(
        f"""SELECT c.claim_id,c.current_revision,c.project_id,c.pinned,c.importance,
                   c.kind,c.recorded_from,c.cond_len FROM {active_subquery}""",
        all_params,
    ).fetchall()
    if not eligible:
        return []
    rows: list[tuple] = []
    terms = meaningful_query_terms(context.query)
    if terms:
        matched = _matched_profile_rows(conn, eligible, f"FROM {active_subquery}", all_params, terms, context)
        note_truncation(gaps, "profile_terms", considered=PROFILE_WINDOW, available=len(matched), at_least=True)
        rows.extend(matched[:PROFILE_WINDOW])
    # Python's Timsort is stable: sorting by claim_id ASC then recorded_from DESC reproduces
    # SQLite's trailing ``recorded_from DESC, claim_id ASC`` tie-break across both windows.
    by_recency = sorted(sorted(eligible, key=lambda r: r[0]), key=lambda r: r[6], reverse=True)
    stable_all = sorted(
        (r for r in by_recency if r[2] is None and r[7] == 0),
        key=lambda r: (r[3], 5 if r[3] == 1 else r[4], 1 if r[5] == "constraint" else 0),
        reverse=True,
    )[: PROFILE_WINDOW + 1]
    note_truncation(gaps, "profile_stable", considered=PROFILE_WINDOW, available=len(stable_all), at_least=True)
    seen = {row[0] for row in rows}
    for row in stable_all[:PROFILE_WINDOW]:
        if row[0] not in seen:
            rows.append((row[0], row[1]))
            seen.add(row[0])
    window = max(0, MAX_BACKGROUND_CANDIDATES - len(rows))
    recent_all = sorted(
        (r for r in by_recency if r[0] not in seen),
        key=lambda r: (0 if r[2] is None else 1, 1 if r[5] == "constraint" else 0),
        reverse=True,
    )[: window + 1]
    note_truncation(gaps, "profile_recent", considered=window, available=len(recent_all), at_least=True)
    return [*rows, *((r[0], r[1]) for r in recent_all[:window])]


def _background_payload(obj, context: SearchContext) -> dict | None:
    """The payload of a hydrated claim that may stand as background, or None: it must be current, evidenced, active,
    reported or observed, about someone the current principal may see, under conditions that apply, and short."""
    if obj is None or obj.temporal_status != "current" or not obj.evidence_refs:
        return None
    metadata = dict(obj.metadata)
    if metadata.get("state") != "active" or obj.basis not in {"direct_report", "observed"}:
        return None
    payload = json.loads(metadata.get("payload_json", "{}"))
    if not _subject_visible_to_current_principal(payload.get("subject"), context):
        return None
    conditions = payload.get("conditions", [])
    if not _conditions_apply(conditions, context):
        return None
    # Bound background payload independently, then share the final packet
    # byte budget with query evidence.  Large profiles remain explicit tools.
    if len(obj.content.encode("utf-8")) > 768:
        return None
    return payload


def _one_per_property(choices) -> list:
    """The best choice for each attributed property; a property with two applicable exceptions of different values
    gets none."""
    grouped = {}
    for choice in choices:
        grouped.setdefault(choice[1], []).append(choice)
    resolved = []
    for group in grouped.values():
        conditional = [choice for choice in group if choice[0][0]]
        if len(conditional) > 1:
            values = {json.loads(dict(choice[3].metadata)["payload_json"]).get("value_text") for choice in conditional}
            if len(values) > 1:
                # Two applicable exceptions have no proven precedence. Do not
                # silently turn recency or lexical overlap into a decision.
                # Explicit retrieval can still expose the attributed claims.
                continue
        resolved.append(max(conditional or group, key=lambda choice: choice[0]))
    return resolved


def background_candidates(
    tx, context: SearchContext, reader, clock, gaps: list[str] | None = None, *, query_evidence: bool = False
) -> tuple[tuple[CandidateRef, RetrievedObject], ...]:
    """Select at most two preferences/constraints and one current task.

    Ambiguous task sets are never resolved by recency.  Conditions remain data:
    conditional claims require a positive match to the current query; relative
    one-turn conditions are never revived from a later query. All preference
    subjects remain explicitly attributed.

    When the query found no evidence, no preference is selected: it would be
    the only item and read as the answer.  A resume request still gets its one
    grounded task, which is what it asked for.
    """
    if context.mode != "auto" or not context.trusted_context.allowed_scope_ids:
        return ()
    if not query_evidence:
        task = current_task_candidate(tx, context, reader, clock) if asks_to_resume(context.query) else None
        return () if task is None else ((task[0], mark_background(task[1])),)
    selected: list[tuple[CandidateRef, RetrievedObject]] = []
    choices = []
    terms = set(meaningful_query_terms(context.query))
    rows = _profile_rows(tx, context, gaps)
    prefetch = getattr(tx.claims, "prefetch_versions", None)
    if prefetch is not None and clock.monotonic() < context.deadline:
        prefetch(row[0] for row in rows)
    for examined, row in enumerate(rows):
        if clock.monotonic() >= context.deadline:
            # Running out of time is not the same as having nothing to say.
            note_truncation(gaps, "background_deadline", considered=examined, available=len(rows))
            break
        effective = select_effective(tx.claims.versions(row[0]), context.now)
        if effective is None:
            continue
        candidate = CandidateRef("claim", row[0], effective.revision, "background", rank=len(selected) + 1)
        obj = reader.hydrate(tx, candidate, context)
        payload = _background_payload(obj, context)
        if payload is None or not claim_project_matches(tx, context.trusted_context, candidate.ref, candidate.revision):
            continue
        conditions = payload.get("conditions", [])
        text = " ".join(str(payload.get(key, "")) for key in ("subject", "predicate", "value_text", "conditions"))
        hits = len(terms.intersection(lexical_terms(text)))
        attribute = (
            effective.scope_id,
            effective.project_id,
            effective.branch_id,
            payload.get("kind"),
            payload.get("subject"),
            payload.get("predicate"),
        )
        # A matching conditional exception comes before the general value for
        # that same attributed property. Different people are never merged.
        priority = (
            bool(conditions),
            hits,
            effective.project_id is not None,
            payload.get("kind") == "constraint",
            effective.recorded_from,
        )
        choices.append((priority, attribute, candidate, obj))
    ordered = sorted(_one_per_property(choices), key=lambda choice: choice[0], reverse=True)
    for _priority, _attribute, candidate, obj in ordered:
        selected.append((replace(candidate, rank=len(selected) + 1), mark_background(obj)))
        if len(selected) == 2:
            note_truncation(gaps, "background_slots", considered=2, available=len(ordered))
            break
    episode = current_task_candidate(tx, context, reader, clock)
    if episode is not None:
        selected.append((episode[0], mark_background(episode[1])))
    return tuple(selected)


def _task_windows(tx, context: SearchContext, project_only: bool):
    """Yield exact task series first, then the bounded fallback allowed by the host's project identity."""
    where, params = _audience(context, "e")
    trusted = context.trusted_context
    project = project_only and (trusted.project_id or verified_project_root(trusted))
    if project_only and not project and not trusted.task_anchor:
        return
    project_where, project_params = task_project_filter(trusted)
    params = (*params, *project_params)
    select = f"""SELECT e.episode_id,e.current_revision FROM episodes e
        JOIN episode_versions v ON v.episode_id=e.episode_id AND v.revision=e.current_revision
        WHERE {where} AND v.state IN ('open','interrupted') AND v.resume_json IS NOT NULL AND {project_where}"""
    conn = tx._check()
    if trusted.task_anchor:
        series = tuple(
            hashlib.sha256(
                canonical(
                    [
                        trusted.binding.installation_id,
                        scope,
                        trusted.project_id,
                        trusted.branch_id,
                        "task",
                        trusted.task_anchor,
                    ]
                ).encode()
            ).hexdigest()
            for scope in sorted(trusted.allowed_scope_ids)
        )
        yield conn.execute(f"{select} AND e.series_key IN ({','.join('?' for _ in series)})", (*params, *series))
        # A host may rotate its anchor between sessions. Only a project-scoped
        # cold start may fall back from that anchor to a unique project task.
        if not project:
            return
    rows = conn.execute(f"{select} LIMIT ?", (*params, MAX_BACKGROUND_CANDIDATES + 1)).fetchall()
    if len(rows) <= MAX_BACKGROUND_CANDIDATES:
        yield rows


def _grounded_task(tx, row, context, reader):
    """Hydrate a project-matched task and require a current, evidenced goal."""
    episode = tx.episodes.get(row[0])
    if episode is None or episode.needs_revalidation:
        return None
    candidate = CandidateRef("episode", row[0], row[1], "background")
    obj = reader.hydrate(tx, candidate, context)
    if obj is None or not obj.evidence_refs:
        return None
    goal = json.loads(obj.content).get("goal")
    if not isinstance(goal, dict) or not goal.get("text") or not goal.get("evidence_refs"):
        return None
    return candidate, obj


def current_task_candidate(
    tx, context: SearchContext, reader, clock, *, project_only: bool = False
) -> tuple[CandidateRef, RetrievedObject] | None:
    """Return one source-grounded active task, refusing ambiguous candidates."""
    if (
        context.mode not in {"auto", "current"}
        or not context.trusted_context.allowed_scope_ids
        or clock.monotonic() >= context.deadline
    ):
        return None
    for rows in _task_windows(tx, context, project_only):
        match = None
        for row in rows:
            if clock.monotonic() >= context.deadline:
                return None
            task = _grounded_task(tx, row, context, reader)
            if task is not None:
                if match is not None:
                    return None
                match = task
        if match is not None:
            return match
    return None
