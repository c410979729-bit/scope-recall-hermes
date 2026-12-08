"""Consolidation batching, model envelopes and acceptance fences.

Owned by the worker drain; model calls stay outside SQLite transactions.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Protocol

from ..contracts import (
    ENTITY_TYPES,
    ContractError,
    _check_reference_resolutions,
    _schema_validator,
    _validate_model_item,
    decode_payload,
    partition_consolidation_items,
    utc_instant,
    validate_payload,
)
from . import private
from .admission import is_memory_material
from .adoption_work import adoption_checkpoint, process_adoption
from .candidate_evaluations import restore_candidate_identity
from .candidate_tables import ECHO_ORIGINS
from .claim_storage import parse_source_ref
from .consolidate import (
    ConsolidationWorkFence,
    RejectedProposal,
    accept_consolidation,
    candidate_evaluation_messages,
    consolidation_messages,
    using_memory_instruction,
)
from .consolidation_chunks import source_chunk
from .consolidation_summary import resume_seed
from .entry_control import sources_paused, sources_paused_now
from .episodes import source_origin, source_watermark
from .evidence_question import DERIVATION_ROOT_ORIGINS, NO_DERIVATION_ROOT_REASON
from .evidence_quote import QuoteAnchors, align_claim_evidence
from .evidence_support import using_support
from .failure_policy import failure_category
from .retrieval_hydration import recall_echo
from .secret_patterns import structure_contains_secret_like_text
from .semantic_proposals import prepare_publication
from .source_records import StoredSource
from .worker_outcomes import (
    Outcome,
    budget_left,
    call_model_before_deadline,
    deadline_result,
    derivation_changed,
    epoch_changed,
    finalize_work,
    hold_for_entry_state,
    hold_for_private_mode,
    mark_obsolete,
    model_failure,
    provider_prepare_budget,
    read_derivation_fence,
    work_result,
)

_PROPOSAL_STAGES = {
    "claim_proposals": "claim",
    "resume_proposals": "summary",
    "reference_proposals": "summary",
}


class ConsolidationModel(Protocol):
    def propose(
        self,
        sources: tuple[StoredSource, ...],
        *,
        episode_ref: str | None,
        remaining_seconds: float,
        validation_feedback: dict[str, str] | None = None,
    ) -> str: ...


def _fit_prompt_budget(
    episode_ref: str | None,
    turns: tuple[tuple[StoredSource, ...], ...],
    subject: tuple[str, int],
    *,
    feedback: dict[str, str] | None,
) -> tuple[StoredSource, ...]:
    """Fit the leased turn first, then add whole sources in episode order.

    An oversized leased source stays in the batch for pagination. A reply
    can only occupy space after its first-hand source fits.
    """
    kept: list[StoredSource] = []
    selected: dict[int, list[StoredSource]] = {}
    order = sorted(range(len(turns)), key=lambda index: (turns[index][0].ref, turns[index][0].revision) != subject)
    for index in order:
        root, *replies = turns[index]
        leased = (root.ref, root.revision) == subject
        if len(kept) == 32:
            break
        if _prompt_over_budget((*kept, root), episode_ref, feedback):
            if leased:
                return (root,)
            continue
        selected[index] = [root]
        kept.append(root)
        for reply in replies:
            if len(kept) == 32:
                break
            if not _prompt_over_budget((*kept, reply), episode_ref, feedback):
                kept.append(reply)
                selected[index].append(reply)
    return tuple(stored for index in sorted(selected) for stored in selected[index])


def _episode_batch(tx, source: StoredSource, item, *, now: str):
    """Read the leased source and ready sibling work in episode order."""
    episode = tx.episodes.source_episode(source.ref, source.revision)
    if episode is None:
        return None, (source,), ()
    prior = (
        tx._check()
        .execute(
            """SELECT v.processed_sequence,v.resume_json,ee.sequence FROM episode_versions v
           JOIN episode_events ee ON ee.episode_id=v.episode_id
           WHERE v.episode_id=? AND v.revision=? AND ee.source_ref=? AND ee.source_revision=?""",
            (episode.ref, episode.revision, source.ref, source.revision),
        )
        .fetchone()
    )
    processed_sequence = prior["processed_sequence"] if prior and prior["resume_json"] else 0
    if prior and prior["sequence"] <= processed_sequence:
        return episode.ref, (), ()
    batch_rows = (
        tx._check()
        .execute(
            """SELECT ee.sequence,ee.source_ref,ee.source_revision,w.lease_token,w.work_id
           FROM episode_events ee JOIN work_items w ON w.work_type='consolidate'
             AND w.subject_ref=ee.source_ref AND w.subject_revision=ee.source_revision
           WHERE ee.episode_id=? AND ee.sequence>? AND w.scope_id=?
             AND w.project_id IS ? AND w.branch_id IS ?
             AND (w.work_id=? OR (w.state='pending' AND w.available_at<=? AND w.consolidation_offset=0))
           ORDER BY (w.work_id=?) DESC,ee.sequence LIMIT 32""",
            (
                episode.ref,
                processed_sequence,
                source.scope_id,
                source.project_id,
                source.branch_id,
                item.work_id,
                now,
                item.work_id,
            ),
        )
        .fetchall()
    )
    batch, pending = [], []
    for row in sorted(batch_rows, key=lambda row: row["sequence"]):
        stored = tx.source(row["source_ref"], row["source_revision"])
        if stored is None:
            continue
        try:
            tx.claims.require_live_source(stored.ref, stored.revision)
        except ContractError:
            continue
        batch.append(stored)
        if row["work_id"] != item.work_id:
            pending.append((stored.ref, stored.revision, row["lease_token"]))
    return episode.ref, tuple(batch), tuple(pending)


def _episode_reply_keys(
    tx, episode_ref: str | None, roots: tuple[StoredSource, ...]
) -> dict[tuple[str, int], list[tuple[str, int]]]:
    """Pair visible replies with the preceding first-hand source in their session."""
    if episode_ref is None or not roots:
        return {}
    root_keys = {(source.ref, source.revision) for source in roots}
    rows = tx._check().execute(
        """SELECT e.event_id,e.source_revision,e.session_id,e.entry_id,e.role,e.origin,e.source_original_origin
        FROM episode_events ee JOIN source_events e ON e.event_id=ee.source_ref AND e.source_revision=ee.source_revision
        WHERE ee.episode_id=? ORDER BY ee.sequence""",
        (episode_ref,),
    )
    anchors: dict[tuple[str, str], tuple[str, int]] = {}
    replies: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for row in rows:
        key = (row["event_id"], row["source_revision"])
        session = (row["entry_id"], row["session_id"])
        origin = row["origin"]
        if key in root_keys:
            anchors[session] = key
        elif origin in ECHO_ORIGINS:
            continue
        elif (
            row["role"] == "user"
            or (row["source_original_origin"] if origin == "imported" else origin) in DERIVATION_ROOT_ORIGINS
        ):
            # A turn outside the work batch still stops replies from being attached to an older turn.
            anchors.pop(session, None)
        elif origin == "assistant_visible" and row["role"] == "assistant" and session in anchors:
            replies.setdefault(anchors[session], []).append(key)
    return replies


def _root_only_sources(tx, sources: tuple[StoredSource, ...]) -> tuple[StoredSource, ...]:
    """Read live, complete roots and admit visible replies only alongside a root."""
    admitted: list[StoredSource] = []
    seen: set[tuple[str, int]] = set()
    has_root = False
    for source in sources:
        origin = source_origin(source)
        is_root = origin in DERIVATION_ROOT_ORIGINS
        is_reply = source.event["origin"] == "assistant_visible" and source.event["role"] == "assistant"
        if origin in ECHO_ORIGINS or not (is_root or is_reply):
            continue
        key = (source.ref, source.revision)
        if key in seen:
            continue
        # A partial/interrupted capture remains durable evidence with gaps,
        # but it is not a root from which the model may derive durable claims.
        if source.capture_gaps or source.event.get("capture_state") != "complete":
            continue
        seen.add(key)
        try:
            tx.claims.require_live_source(source.ref, source.revision)
        except ContractError:
            continue
        if is_reply and (source.suppressed or is_memory_material(source.event) or recall_echo(tx, source)):
            continue
        admitted.append(source)
        has_root |= is_root
    return tuple(admitted) if has_root else ()


def _model_batch(tx, episode_ref, batch, subject, intervals, feedback):
    """Fit first-hand work and its reply context, keeping deferred work outside coverage."""
    roots = _root_only_sources(
        tx, tuple(source for source in batch if source_origin(source) in DERIVATION_ROOT_ORIGINS)
    )
    reply_keys = _episode_reply_keys(tx, episode_ref, roots)
    tx.prefetch_sources(key for keys in reply_keys.values() for key in keys)
    turns: list[tuple[StoredSource, ...]] = []
    for root in roots:
        replies = tuple(
            reply for key in reply_keys.get((root.ref, root.revision), ()) if (reply := tx.source(*key)) is not None
        )
        if replies:
            replies = tuple(
                reply for reply in private.filter_sources(intervals, replies) if not sources_paused(tx, (reply,))
            )
        turns.append(_root_only_sources(tx, (root, *replies)) if replies else (root,))
    model_sources = _fit_prompt_budget(episode_ref, tuple(turns), subject, feedback=feedback)
    selected = {(source.ref, source.revision) for source in model_sources}
    deferred = {(root.ref, root.revision) for root in roots} - selected
    # Skipped work still needs a live-source fence. Context replies have no
    # work of their own but must be fenced along with the sources they join.
    covered = {
        (source.ref, source.revision): source for source in batch if (source.ref, source.revision) not in deferred
    }
    covered.update(((source.ref, source.revision), source) for source in model_sources)
    return tuple(covered.values()), model_sources


def _trim_literal_quote(span: dict, source) -> None:
    """Anchor a padded quote to an exact slice of the source window."""
    content, quote = source.event["content"], span["quote"]
    stripped = quote.strip()
    if not stripped or stripped == quote or quote in content:
        return
    first = content.find(stripped)
    if first < 0:
        return
    window = getattr(source, "consolidation_window", None)
    offset = window.start if window is not None else 0
    index = first
    if content.find(stripped, first + 1) >= 0:
        index = _closest_literal_quote(span, content, stripped, offset)
        if index is None:
            return
    span.update(quote=stripped, start=index + offset, end=index + offset + len(stripped))


def _closest_literal_quote(span: dict, content: str, stripped: str, offset: int) -> int | None:
    """Resolve repeated exact slices using the original offsets as location hints."""
    if "start" not in span or "end" not in span:
        return None
    quote = span["quote"]
    left_pad = len(quote) - len(quote.lstrip())
    right_pad = len(quote) - len(quote.rstrip())
    start = span["start"] + left_pad - offset
    end = span["end"] - right_pad - offset
    if not 0 <= start < end <= len(content):
        return None
    # Use doubled distances so midpoint ties stay exact for character offsets.
    midpoint = start + end - len(stripped)
    before = content.rfind(stripped, 0, midpoint // 2 + len(stripped)) if midpoint >= 0 else -1
    after = content.find(stripped, max(0, (midpoint + 1) // 2))
    if before < 0:
        return after if after >= 0 else None
    if after < 0 or before == after or before + after > midpoint:
        return before
    return after if before + after < midpoint else None


def _requote(claim: dict, span: dict, content: str) -> bool:
    """A quote of a serialized JSON value, re-escaped once (with the claim's fields that held it) when exactly that
    escaped span is stored."""
    quote = span["quote"]
    changed = False
    if quote not in content:
        # The model may quote the decoded value of serialized JSON.
        # Re-escape once only when that exact, unique stored span
        # exists. No fuzzy matching, truncation or text generation.
        encoded = json.dumps(quote, ensure_ascii=False)[1:-1]
        if encoded != quote and content.count(encoded) == 1 and len(encoded) <= 4096:
            span["quote"] = encoded
            for field in ("subject", "predicate", "value_text"):
                fragment = claim.get(field)
                if isinstance(fragment, str) and fragment in quote and fragment not in encoded:
                    claim[field] = json.dumps(fragment, ensure_ascii=False)[1:-1]
                    changed = True
    return changed


def _undecorate_spans(spans: object, source_text: dict) -> None:
    if not isinstance(spans, list):
        return
    for span in spans:
        if not isinstance(span, dict):
            continue
        if span.get("location") is None:
            span.pop("location", None)
        _bare_source_ref(span, source_text)
        start, end = span.get("start"), span.get("end")
        if source_text and (type(start) is not int or type(end) is not int or not 0 <= start < end):
            # Unverified positions are hints. Normalize only complete,
            # plausible pairs before validating shape and finding the anchor.
            span.pop("start", None)
            span.pop("end", None)


_STATEMENT_KIND_ALIASES = {
    "fact": "assertion",
    "preference": "assertion",
    "constraint": "assertion",
    "rule": "assertion",
    "procedure": "assertion",
    "intention": "assertion",
    "alias": "assertion",
    "observation": "assertion",
    "statement": "assertion",
}


def _clean_optional_string_list(container: dict, key: str, *, unique: bool = False) -> None:
    """Normalize blank/null optional string-list entries without masking non-string type errors."""
    if key not in container:
        return
    raw = container[key]
    if raw is None:
        container[key] = []
    elif type(raw) is str:
        stripped = raw.strip()
        container[key] = [stripped] if stripped else []
    elif isinstance(raw, list) and all(item is None or type(item) is str for item in raw):
        cleaned = [item.strip() for item in raw if type(item) is str and item.strip()]
        container[key] = list(dict.fromkeys(cleaned)) if unique else cleaned


def _undecorate_claim(claim: dict, source_text: dict, *, lenient_batch: bool = False) -> None:
    """Normalize optional transport decoration before checking item shape."""
    for kind_field in ("procedure", "intention", "alias"):
        if claim.get("kind") != kind_field and claim.get(kind_field) in (None, {}):
            claim.pop(kind_field, None)
    if lenient_batch:
        _clean_optional_string_list(claim, "conditions")
        _clean_optional_string_list(claim, "entity_names", unique=True)
        proc = claim.get("procedure")
        if isinstance(proc, dict):
            for proc_field in ("conditions", "non_applicable", "method"):
                _clean_optional_string_list(proc, proc_field)
        intent = claim.get("intention")
        if isinstance(intent, dict):
            _clean_optional_string_list(intent, "conditions")
    for optional_field in ("entity_type", "entity_names", "importance"):
        if optional_field in claim and claim[optional_field] is None:
            claim.pop(optional_field, None)
    if lenient_batch and type(claim.get("entity_type")) is str:
        # Optional taxonomy labels outside the closed schema enum fall back to "unknown" instead of
        # discarding a grounded claim or retrying candidate evaluation; non-string types still fail validation.
        normalized_entity_type = claim["entity_type"].strip().lower()
        claim["entity_type"] = normalized_entity_type if normalized_entity_type in ENTITY_TYPES else "unknown"
    if lenient_batch and type(claim.get("statement_kind")) is str:
        normalized_kind = claim["statement_kind"].strip().lower()
        claim["statement_kind"] = _STATEMENT_KIND_ALIASES.get(normalized_kind, normalized_kind)
    for time_field in ("valid_from", "valid_to", "occurred_at"):
        if time_field in claim:
            claim[time_field] = utc_instant(claim[time_field])
    _undecorate_spans(claim.get("evidence_spans"), source_text)


def _bare_source_ref(span: dict, source_text: dict) -> None:
    """A span's ``source_ref`` written in the combined ``ref@revision`` form, with that revision beside it in
    ``source_revision`` and that version among the sources the model was given, names nothing but that version: the
    suffix is taken off.  Left on, the pair would read ``ref@1@1`` and the result be refused as citing an undeclared
    source.  Any other ``@`` is left for the schema to refuse by name."""
    ref, revision = span.get("source_ref"), span.get("source_revision")
    if type(ref) is not str or type(revision) is not int:
        return
    bare, separator, suffix = ref.rpartition("@")
    if separator and suffix == str(revision) and (bare, revision) in source_text:
        span["source_ref"] = bare


def _unique_source_revisions(sources) -> dict[str, int]:
    counts: dict[str, set[int]] = {}
    for source in sources:
        counts.setdefault(source.ref, set()).add(source.revision)
    return {ref: next(iter(revs)) for ref, revs in counts.items() if len(revs) == 1}


def _normalize_ref_list(refs: object, unique_revisions: dict[str, int]) -> None:
    """Complete bare source references when the batch holds a single revision of that source."""
    if not isinstance(refs, list) or not unique_revisions:
        return
    changed = False
    for idx, item in enumerate(refs):
        if type(item) is str and "@" not in item and item in unique_revisions:
            refs[idx] = f"{item}@{unique_revisions[item]}"
            changed = True
    if changed and all(isinstance(item, str) for item in refs):
        refs[:] = list(dict.fromkeys(refs))


def _normalize_claim_refs(claims: object, unique_revisions: dict[str, int]) -> None:
    for claim in claims if isinstance(claims, list) else ():
        if not isinstance(claim, dict):
            continue
        for section, key in (("procedure", "counterexample_refs"), ("intention", "state_evidence_refs")):
            nested = claim.get(section)
            if isinstance(nested, dict):
                _normalize_ref_list(nested.get(key), unique_revisions)


def _locate_resume_text(text: str, sources) -> tuple[str, list[str]]:
    """Locate ``text`` verbatim or via typographic anchor normalization, preferring human_direct sources."""
    human = [
        f"{s.ref}@{s.revision}" for s in sources if source_origin(s) == "human_direct" and text in s.event["content"]
    ]
    refs = human or [f"{s.ref}@{s.revision}" for s in sources if text in s.event["content"]]
    if refs:
        return text, refs
    ordered = sorted(sources, key=lambda s: source_origin(s) != "human_direct")
    for source in ordered:
        content = source.event["content"]
        located = QuoteAnchors(content).locate(text)
        if located is not None:
            start, end = located
            return content[start:end], [f"{source.ref}@{source.revision}"]
    return text, []


def _ground_resume_item(item: object, sources) -> object:
    """Coerce a verbatim string or unreferenced SupportedText dict to grounded evidence_refs when unambiguous."""
    if type(item) is str and item.strip():
        matched, refs = _locate_resume_text(item.strip(), sources)
        return {"text": matched, "evidence_refs": refs} if refs else item
    if (
        isinstance(item, dict)
        and type(item.get("text")) is str
        and item["text"].strip()
        and not item.get("evidence_refs")
    ):
        matched, refs = _locate_resume_text(item["text"], sources)
        if refs:
            return {**item, "text": matched, "evidence_refs": refs}
    return item


def _undecorate_resume(resume: dict, sources, *, lenient_batch: bool = False) -> None:
    """Normalize benign model shape slips on resume_proposals without inventing missing required fields."""
    if not sources:
        return
    if "goal" in resume:
        resume["goal"] = _ground_resume_item(resume["goal"], sources)
    for field in ("decisions", "verified_progress", "open_items", "blockers"):
        entries = resume.get(field)
        if lenient_batch and entries is None and field in resume:
            resume[field] = []
        elif isinstance(entries, list):
            resume[field] = [_ground_resume_item(entry, sources) for entry in entries]
    if "next_step" in resume and isinstance(resume["next_step"], dict):
        step_obj = resume["next_step"]
        if set(step_obj).issubset({"text", "evidence_refs"}):
            step_text = step_obj.get("text")
            if step_text is None or type(step_text) is str:
                resume["next_step"] = step_text.strip() or None if type(step_text) is str else None


def _normalize_resume_refs(resumes: object, unique_revisions: dict[str, int]) -> None:
    for resume in resumes if isinstance(resumes, list) else ():
        if not isinstance(resume, dict):
            continue
        goal = resume.get("goal")
        if isinstance(goal, dict):
            _normalize_ref_list(goal.get("evidence_refs"), unique_revisions)
        for field in ("decisions", "verified_progress", "open_items", "blockers"):
            entries = resume.get(field)
            for entry in entries if isinstance(entries, list) else ():
                if isinstance(entry, dict):
                    _normalize_ref_list(entry.get("evidence_refs"), unique_revisions)


def _normalize_envelope_refs(value: dict, unique_revisions: dict[str, int]) -> None:
    if not unique_revisions:
        return
    _normalize_claim_refs(value.get("claim_proposals"), unique_revisions)
    _normalize_resume_refs(value.get("resume_proposals"), unique_revisions)
    bindings = value.get("reference_proposals")
    for binding in bindings if isinstance(bindings, list) else ():
        if isinstance(binding, dict):
            _normalize_ref_list(binding.get("evidence_refs"), unique_revisions)


def _valid_versioned_ref(ref: object) -> bool:
    """Whether ``ref`` is a syntactically valid ``id@revision`` reference."""
    if type(ref) is not str:
        return False
    try:
        parse_source_ref(ref)
    except ContractError:
        return False
    return True


def _filter_batch_references(
    value: dict, available: dict[tuple[str, int], StoredSource], rejected_items: list[RejectedProposal]
) -> None:
    """Isolate individual proposals citing undeclared sources, malformed artifact refs, or invalid progress origins."""
    if not available:
        return
    declared = set(value["source_refs"])
    by_key = {f"{s.ref}@{s.revision}": s for s in available.values()}
    kept_claims = []
    for claim in value["claim_proposals"]:
        counterexamples = claim.get("procedure", {}).get("counterexample_refs", [])
        state_refs = claim.get("intention", {}).get("state_evidence_refs", [])
        if not set(counterexamples) <= declared:
            rejected_items.append(RejectedProposal("claim", "DERIVATION_INVALID", "counterexample_refs"))
            continue
        if not set(state_refs) <= declared:
            rejected_items.append(RejectedProposal("claim", "DERIVATION_INVALID", "state_evidence_refs"))
            continue
        kept_claims.append(claim)
    value["claim_proposals"] = kept_claims

    kept_resumes = []
    for resume in value["resume_proposals"]:
        refs = list(resume["evidence_refs"]) + resume["goal"]["evidence_refs"]
        for field in ("decisions", "verified_progress", "open_items", "blockers"):
            for item in resume[field]:
                refs.extend(item["evidence_refs"])
        if not set(refs) <= declared:
            rejected_items.append(RejectedProposal("summary", "DERIVATION_INVALID", "resume_evidence_refs"))
            continue
        if not all(_valid_versioned_ref(ref) for ref in resume["artifact_refs"]):
            rejected_items.append(RejectedProposal("summary", "DERIVATION_INVALID", "artifact_version"))
            continue
        progress_ok = all(
            any(source_origin(by_key[ref]) in {"human_direct", "tool_observation"} for ref in item["evidence_refs"])
            for item in resume["verified_progress"]
        )
        if not progress_ok:
            rejected_items.append(RejectedProposal("summary", "DERIVATION_INVALID", "verified_progress_origin"))
            continue
        kept_resumes.append(resume)
    value["resume_proposals"] = kept_resumes

    kept_refs = []
    for binding in value["reference_proposals"]:
        if not set(binding["evidence_refs"]) <= declared:
            rejected_items.append(RejectedProposal("summary", "DERIVATION_INVALID", "reference_evidence_refs"))
            continue
        if not all(_valid_versioned_ref(ref) for ref in binding["candidate_refs"]) or (
            binding["resolved_ref"] is not None and not _valid_versioned_ref(binding["resolved_ref"])
        ):
            rejected_items.append(RejectedProposal("summary", "DERIVATION_INVALID", "reference_artifact_ref"))
            continue
        kept_refs.append(binding)
    value["reference_proposals"] = kept_refs


def _restore_request_fields(value, sources, episode_ref, candidate):
    """Rebuild request constants; selected evidence and values remain model choices."""
    # Missing/null arrays express no proposals; other types must reach validation.
    # Older callers send the complete storage envelope. Its identity fields
    # are request metadata, while an echo in the model's verdict is optional.
    legacy_envelope = {"protocol_version", "source_refs", "resume_proposals", "reference_proposals"} <= value.keys()
    for field in _PROPOSAL_STAGES:
        if value.get(field) is None:
            value[field] = []
    value["protocol_version"] = "1.1"
    if not sources:
        return
    refs = [f"{s.ref}@{s.revision}" for s in sources]
    value["source_refs"] = refs
    if candidate is not None:
        claims = value.get("claim_proposals")
        for claim in claims if isinstance(claims, list) else ():
            if isinstance(claim, dict):
                restore_candidate_identity(candidate, sources, claim, legacy_envelope=legacy_envelope)
    resumes = value.get("resume_proposals")
    watermark = source_watermark(refs)
    for resume in resumes if isinstance(resumes, list) else ():
        if isinstance(resume, dict):
            resume.update(episode_ref=episode_ref, evidence_refs=list(refs), source_watermark=watermark)


def _undecorate_envelope(value: dict, sources, source_text: dict, *, lenient_batch: bool = False) -> None:
    """Normalize optional transport decoration on claims and resumes before item validation."""
    resumes = value.get("resume_proposals")
    if sources and isinstance(resumes, list):
        for resume in resumes:
            if isinstance(resume, dict):
                _undecorate_resume(resume, sources, lenient_batch=lenient_batch)
    _normalize_envelope_refs(value, _unique_source_revisions(sources))
    claims = value.get("claim_proposals")
    if isinstance(claims, list):
        for claim in claims:
            if isinstance(claim, dict):
                _undecorate_claim(claim, source_text, lenient_batch=lenient_batch)


def decode_consolidation_result(
    raw: str, sources=(), *, rejected_items: list[RejectedProposal] | None = None, episode_ref=None, candidate=None
) -> dict:
    """Decode bounded model JSON and restore request-owned metadata.

    Ordinary worker batches may omit malformed claims and resumes, reporting
    each original index. Candidate evaluation keeps its single-verdict
    contract. Callers asking only for an envelope still get strict shape
    validation. Publication rechecks all accepted evidence against live data.
    """
    if type(raw) is not str:
        raise ValueError("consolidation_result_not_text")
    encoded = raw.strip()
    if encoded.startswith("```"):
        lines = encoded.splitlines()
        if len(lines) < 3 or lines[0].strip() not in {"```", "```json"} or lines[-1].strip() != "```":
            raise ValueError("consolidation_result_fence")
        encoded = "\n".join(lines[1:-1]).strip()
    value = decode_payload(encoded)
    _restore_request_fields(value, sources, episode_ref, candidate)
    source_text = {(s.ref, s.revision): s.event["content"] for s in sources}
    available = {(s.ref, s.revision): s for s in sources}
    # Model batches and single-candidate answers share optional field representations.
    # The candidate shape, its evidence, and the strict envelope below still have to validate.
    _undecorate_envelope(value, sources, source_text, lenient_batch=rejected_items is not None or candidate is not None)
    anchors: dict[tuple[str, int], QuoteAnchors] = {}
    align = partial(_align_model_claim, available=available, anchors=anchors) if available else None
    if rejected_items is None or candidate is not None:
        value = validate_payload("consolidation_result", value, indexed_errors=True)
        if candidate is not None:
            _check_candidate_shape(value)
        if align is not None:
            changed = False
            for index, claim in enumerate(value["claim_proposals"]):
                if align(claim, index):
                    changed = True
            if changed:
                return validate_payload("consolidation_result", value, indexed_errors=True)
        return value
    malformed = _partition_model_items(value, align)
    for collection, stage in _PROPOSAL_STAGES.items():
        value[collection] = _keep_model_items(value, collection, stage, malformed, rejected_items)
    _filter_batch_references(value, available, rejected_items)
    return value


def _check_candidate_shape(value: dict) -> None:
    """Limit a candidate verdict to one claim before it reaches publication."""
    if len(value["claim_proposals"]) > 1:
        raise ContractError("DERIVATION_INVALID", "candidate_proposal_count")
    for field in ("resume_proposals", "reference_proposals"):
        if value[field]:
            raise ContractError("INPUT_INVALID", field)


def _partition_model_items(value, align_claim):
    """Keep envelope limits strict while validating reference bindings individually."""
    refs = value["reference_proposals"]
    validator = _schema_validator("consolidation_result")
    root_schema = validator.schema
    properties = root_schema.get("properties") if isinstance(root_schema, dict) else None
    schema = properties.get("reference_proposals") if isinstance(properties, dict) else None
    if not isinstance(schema, dict) or not isinstance(refs, list) or len(refs) > schema["maxItems"]:
        return partition_consolidation_items(value, align_claim=align_claim)
    malformed = partition_consolidation_items({**value, "reference_proposals": []}, align_claim=align_claim)
    for index, item in enumerate(refs):
        try:
            _validate_model_item(validator, schema["items"], item, "reference_proposals", index)
            _check_reference_resolutions({"reference_proposals": [item]}, indexed_errors=False)
        except ContractError as exc:
            if exc.code == "DERIVATION_INVALID":
                exc = ContractError(exc.code, f"reference_proposals[{index}].{exc.field}")
            malformed["reference_proposals", index] = exc
    return malformed


def _keep_model_items(value, collection, stage, malformed, rejected_items):
    """Keep valid items in input order and count each rejected item once."""
    kept = []
    for index, proposal in enumerate(value[collection]):
        error = malformed.get((collection, index))
        if error is None and structure_contains_secret_like_text(proposal):
            error = ContractError("INPUT_INVALID", "plaintext_secret_rejected")
        if error is None:
            kept.append(proposal)
        else:
            rejected_items.append(RejectedProposal(stage, error.code, error.field))
    return kept


def _align_model_claim(claim, index, *, available, anchors) -> bool:
    """Locate quotes in the source versions the model actually received."""
    changed = False
    for span in claim["evidence_spans"]:
        source = available.get((span["source_ref"], span["source_revision"]))
        if source is not None:
            _trim_literal_quote(span, source)
            if _requote(claim, span, source.event["content"]):
                changed = True
    align_claim_evidence(claim, available, index=index, anchors=anchors)
    return changed


@dataclass(frozen=True)
class _ConsolidationBatch:
    """What one consolidation attempt works on, read in one snapshot: the work item's source (None when it is gone or
    no longer live), its episode, the batch and the sources left for a later one, the grounded sources the model
    reads, a long source's resume point, and the dependencies the result is fenced on."""

    source: Any = None
    episode_ref: str | None = None
    batch: tuple = ()
    pending_sources: tuple = ()
    roots: tuple = ()
    offset: int = 0
    seed: tuple = ()
    dependencies: Any = None


def _read_batch(tx, item, clock, feedback) -> _ConsolidationBatch:
    """The batch a consolidation attempt works on, in the read transaction that verified its lease."""
    source = tx.source(item.subject_ref, item.subject_revision)
    if source is not None:
        try:
            tx.claims.require_live_source(source.ref, source.revision)
        except ContractError:
            source = None
    if source is None:
        return _ConsolidationBatch()
    intervals = private.active_intervals(tx, clock.utc_now())
    seed = ()
    offset = tx.work.consolidation_offset(*item.lease, now=clock.utc_now())
    if offset:
        seed = resume_seed(tx, item.work_id)
        episode = tx.episodes.source_episode(source.ref, source.revision)
        episode_ref, batch, pending_sources = episode.ref if episode else None, (source,), ()
    else:
        episode_ref, batch, pending_sources = _episode_batch(tx, source, item, now=clock.utc_now())
    # A full interval may cover only some sources of an episode.  Leave those out
    # of this request; their own work items stay pending and will run when it ends.
    batch = private.filter_sources(intervals, batch)
    # Excluded entries keep their own queued work; another entry's source can
    # proceed without being coupled to a paused member of the same episode.
    batch = tuple(source for source in batch if not sources_paused(tx, (source,)))
    if offset:
        roots = _root_only_sources(tx, batch)
    else:
        batch, roots = _model_batch(tx, episode_ref, batch, (source.ref, source.revision), intervals, feedback)
    # The dependencies come from the same snapshot as the batch itself.
    dependencies = read_derivation_fence(tx, scope_id=item.scope_id, sources=(source, *batch), episode_ref=episode_ref)
    return _ConsolidationBatch(source, episode_ref, batch, pending_sources, roots, offset, seed, dependencies)


def _complete_without_model(storage, clock, context, item, read: _ConsolidationBatch, started: float, budget: float):
    """Complete a batch with nothing for the model to read (no root-only source) without a model call, while the
    lease, every source and the dependencies still hold."""
    if budget_left(started, clock, budget) <= 0:
        return deadline_result(storage, context, item)
    with storage.write(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
        now = clock.utc_now()
        if not tx.work._verify_lease(*item.lease, now=now):
            return work_result(tx.work.complete(*item.lease, now=now))
        try:
            tx.claims.require_live_source(item.subject_ref, item.subject_revision)
            for stored in read.batch:
                tx.claims.require_live_source(stored.ref, stored.revision)
        except ContractError:
            return mark_obsolete(tx, item, now)
        if derivation_changed(tx, read.dependencies) is not None:
            return epoch_changed(tx, item, now)
        return work_result(
            tx.work.complete_consolidation(
                *item.lease,
                now=now,
                covered_source_refs=frozenset(f"{s.ref}@{s.revision}" for s in read.batch)
                | {f"{read.source.ref}@{read.source.revision}"},
                pending_sources=read.pending_sources,
            )
        )


def _needs_chunk(roots, episode_ref, feedback, offset) -> bool:
    """Whether the source goes to the model a page at a time: it is already part-way through, or its messages exceed
    the input budget."""
    return bool(offset) or _prompt_over_budget(roots, episode_ref, feedback)


def _prompt_over_budget(sources, episode_ref, feedback) -> bool:
    """Use the same formatter and repair feedback for sizing and dispatch."""
    try:
        consolidation_messages(sources, episode_ref=episode_ref, validation_feedback=feedback)
    except ContractError as exc:
        if exc.code != "INPUT_INVALID" or exc.field != "consolidation_input_budget":
            raise
        return True
    return False


def _decode_refused(finish, exc: Exception, *, private_hold=None, stage: str = "decode"):
    """A model answer that does not decode: a bounded fresh attempt, with the clause or envelope that failed."""
    if isinstance(exc, ContractError) and exc.field == "private_mode" and private_hold is not None:
        return private_hold()
    if isinstance(exc, ContractError) and exc.code in {"SOURCE_MISSING", "VERSION_CONFLICT", "ACCESS_DENIED"}:
        return _accept_refused(finish, exc)
    if isinstance(exc, ContractError) and exc.code == "DEADLINE_EXCEEDED":
        return finish("retry", exc.code, error_detail=exc.field, stage="prepare_publication")
    detail = exc.field if isinstance(exc, ContractError) else "json_envelope"
    return Outcome(
        *finish(
            "retry",
            "derivation_invalid",
            error_detail=detail,
            stage=stage,
            validation_code=exc.code if isinstance(exc, ContractError) else "INPUT_INVALID",
        ),
        detail=detail,
    )


def _accept_refused(finish, exc: ContractError):
    """A decoded result the store refused to accept."""
    code = exc.code or "derivation_invalid"
    # Reject this result, but retain live work for a fresh bounded attempt:
    # something it was derived from changed during the call.
    if code == "VERSION_CONFLICT" and exc.field == "memory_epoch":
        return finish("retry", "memory_epoch_changed")
    if code in {"SOURCE_MISSING", "VERSION_CONFLICT", "ACCESS_DENIED"}:
        return finish("obsolete", "authority_revoked")
    recoverable = code in {"STORAGE_UNAVAILABLE", "DEADLINE_EXCEEDED", "DERIVATION_INVALID"}
    # Keep the clause that rejected the result. Without it a terminal
    # DERIVATION_INVALID cannot be told apart from any other, and diagnosing
    # one costs a full reproduction against live work.
    return Outcome(
        *finish("retry" if recoverable else "failed", code, error_detail=exc.field, stage="accept"),
        detail=exc.field,
    )


def _without_model(storage, clock, context, item, read, model, *, started, budget):
    """Settle unavailable or empty input before preparing a provider request."""
    if read.source is None:
        return finalize_work(
            storage, clock, context, item, "obsolete", "authority_revoked", started=started, budget=budget
        )
    if not read.roots:
        return _complete_without_model(storage, clock, context, item, read, started, budget)
    if model is None:
        return finalize_work(
            storage, clock, context, item, "retry", "model_unavailable", started=started, budget=budget
        )
    return None


def process_consolidate(
    storage,
    clock,
    context,
    item,
    *,
    model: ConsolidationModel | None,
    started: float,
    budget: float,
    ordinary_budget: float | None = None,
) -> tuple[str, str | None, str]:
    """Dispatch consolidation, with the lease budget applied to ordinary pages and their publication."""
    with storage.read(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
        feedback = tx.work.derivation_feedback(item.work_id)
        if not tx.work._verify_lease(*item.lease, now=clock.utc_now()):
            state = tx.work.read_state(item.work_id) or "stale"
            return "stale", "authority_revoked" if state == "obsolete" else None, state
        checkpoint = adoption_checkpoint(tx, item.work_id)
        source = tx.source(item.subject_ref, item.subject_revision)
        # Old queues may hold work that admission no longer creates. Do not let
        # such a subject consolidate neighbouring roots on its behalf. A started
        # adoption has its own durable fences and must retain its continuation.
        rootless_source = (
            checkpoint is None and source is not None and source_origin(source) not in DERIVATION_ROOT_ORIGINS
        )
        instruction = _memory_instruction(tx, source.scope_id) if source is not None else None
        # The batch is sized with the instruction it will be sent with.
        with using_memory_instruction(instruction):
            read = _read_batch(tx, item, clock, feedback) if checkpoint is None and not rootless_source else None
        entry_paused = source is not None and sources_paused(tx, (source,))
    if entry_paused:
        return hold_for_entry_state(storage, clock, context, item, started=started, budget=budget)
    if checkpoint is not None:
        return process_adoption(storage, clock, context, item, checkpoint, model, started=started, budget=budget)
    if rootless_source:
        return finalize_work(
            storage, clock, context, item, "obsolete", NO_DERIVATION_ROOT_REASON, started=started, budget=budget
        )
    if ordinary_budget is not None:
        budget = ordinary_budget
    with using_memory_instruction(instruction):
        return _process_ordinary(
            storage, clock, context, item, (read, feedback), model=model, started=started, budget=budget
        )


def _memory_instruction(tx, scope_id: str) -> str | None:
    """The scope's latest owner memory instruction, read in the snapshot its batch is read in."""
    row = (
        tx._check()
        .execute(
            "SELECT text FROM scope_memory_instructions WHERE scope_id=? ORDER BY version DESC LIMIT 1", (scope_id,)
        )
        .fetchone()
    )
    return row[0] if row else None


def _process_ordinary(storage, clock, context, item, prepared, *, model, started, budget):
    """Run ordinary consolidation independently of any pending adoption stage.

    The caller binds the scope's memory instruction, so a long source's pages
    are sized with it as well as the batch."""
    read, feedback = prepared
    finish = partial(finalize_work, storage, clock, context, item, started=started, budget=budget)
    # Do not open a write transaction while the read transaction above is
    # still active.  SQLite's reader lock otherwise turns an obsolete source
    # into a spurious "database is locked" failure.
    source, episode_ref = read.source, read.episode_ref
    refused = _without_model(storage, clock, context, item, read, model, started=started, budget=budget)
    if refused is not None:
        return refused
    assert model is not None
    roots, batch, pending_sources, chunk = read.roots, read.batch, read.pending_sources, None
    try:
        if _needs_chunk(roots, episode_ref, feedback, read.offset):
            page, chunk = source_chunk(
                source,
                read.offset,
                formatter=partial(consolidation_messages, validation_feedback=feedback),
                episode_ref=episode_ref,
                resume_seed=read.seed,
            )
            roots, batch, pending_sources = (page,), (source,), ()
        allowed_refs = frozenset(f"{stored.ref}@{stored.revision}" for stored in roots)
        repair = {"validation_feedback": feedback} if feedback is not None else {}
        if private.outbound_blocked(storage, clock, context, sources=roots):
            return hold_for_private_mode(storage, clock, context, item, started=started, budget=budget)
        if sources_paused_now(storage, context, roots, remaining_seconds=budget_left(started, clock, budget)):
            return hold_for_entry_state(storage, clock, context, item, started=started, budget=budget)
        # Proposal extraction and support checks share one deadline. Reading
        # evidence and committing the cursor still use the item's full budget.
        request_end = provider_prepare_budget(clock, started, budget)
        with private.using_outbound_check(lambda: private.outbound_blocked(storage, clock, context, sources=roots)):
            raw = call_model_before_deadline(
                model.propose, clock, started, request_end, roots, episode_ref=episode_ref, **repair
            )
    except ContractError as exc:
        # A probabilistic model occasionally emits an invalid derivation; give
        # the work item a bounded fresh attempt instead of killing it on the
        # first bad generation (attempts stay capped by MAX_RECOVERABLE_ATTEMPTS).
        return finish("retry", exc.code or "model_unavailable", error_detail=exc.field, stage="prepare_or_model")
    except Exception as exc:  # noqa: BLE001 - model ports may supply their own transport exceptions.
        return finish(*model_failure(exc))
    decode_stage = "decode"
    try:
        rejected_items: list[RejectedProposal] = []
        value = decode_consolidation_result(raw, roots, rejected_items=rejected_items, episode_ref=episode_ref)
        retryable = [
            rejected
            for rejected in rejected_items
            if not rejected.field.endswith(
                (".source_ref", ".quote", "evidence_refs", "counterexample_refs", "state_evidence_refs")
            )
        ]
        if chunk is None and retryable and not any(value[field] for field in _PROPOSAL_STAGES):
            first = retryable[0]
            # Derived proposals retain their diagnostic stage even when the whole answer needs a retry.
            if first.code == "DERIVATION_INVALID":
                decode_stage = first.stage
            raise ContractError(first.code, first.field)
        judge = getattr(model, "judge", None)
        if judge is not None:
            judge = partial(call_model_before_deadline, judge, clock, started, request_end)
        verdicts = prepare_publication(
            storage,
            context,
            value,
            roots,
            judge,
            remaining_seconds=budget_left(started, clock, budget),
            clock=clock,
        )
    except (ContractError, ValueError, TypeError, json.JSONDecodeError) as exc:
        exc = _reconcile_publication_conflict(
            storage, context, item, read, exc, left=budget_left(started, clock, budget)
        )
        return _decode_refused(
            finish,
            exc,
            stage=decode_stage,
            private_hold=partial(hold_for_private_mode, storage, clock, context, item, started=started, budget=budget),
        )
    fence = ConsolidationWorkFence(
        item.work_id,
        item.lease_token,
        item.lease_owner,
        item.subject_ref,
        item.subject_revision,
        read.dependencies.only_sources((source, *batch)),
        allowed_refs,
        skipped_source_refs=frozenset(f"{s.ref}@{s.revision}" for s in batch) - allowed_refs,
        pending_sources=pending_sources,
        chunk=chunk,
        rejected_items=tuple(rejected_items),
    )
    try:
        with using_support(verdicts):
            _publish_consolidation(
                storage,
                clock,
                # A durable work item runs outside the originating host session.
                # Use the session from its freshly read source, never from model
                # output, so current_human can validate that session's actual
                # latest evidence. Scope, project and the work/dependency fence
                # remain unchanged; stale or unrelated human evidence still fails.
                replace(context, session_id=source.session_id, recent_messages=()),
                value,
                scope_id=item.scope_id,
                remaining_seconds=budget_left(started, clock, budget),
                work_fence=fence,
            )
    except ContractError as exc:
        return _accept_refused(finish, exc)
    return _consolidation_outcome(
        storage, context, item, verdicts, chunk, remaining_seconds=budget_left(started, clock, budget)
    )


class _PublicationTransaction:
    """Let the acceptance entry point use the worker's open write transaction."""

    def __init__(self, tx):
        self.tx = tx

    @contextmanager
    def write(self, context, *, remaining_seconds):
        """Keep acceptance and the worker's final validity check in the same transaction."""
        yield self.tx


def _publish_consolidation(storage, clock, context, value, *, scope_id, remaining_seconds, work_fence):
    """Publish one ordinary batch, including its work outcome, in one write transaction."""
    if work_fence.chunk is not None:
        # Paged consolidation also applies earlier fragments; its cursor and
        # fragment rejections are settled together by the existing page path.
        return accept_consolidation(
            storage,
            clock,
            context,
            value,
            scope_id=scope_id,
            remaining_seconds=remaining_seconds,
            work_fence=work_fence,
        )
    with storage.write(context, remaining_seconds=remaining_seconds) as tx:
        accept = partial(
            accept_consolidation,
            _PublicationTransaction(tx),
            clock,
            context,
            scope_id=scope_id,
            remaining_seconds=remaining_seconds,
        )
        conn = tx._check(write=True)
        kept, fence, receipt = _accept_valid_proposals(conn, accept, value, work_fence)
        _require_published_proposal(conn, kept, fence, receipt)
        return receipt


@contextmanager
def _publication_savepoint(conn, *, trial=False):
    """Rollback a refused batch or a probe before taking the next publication step."""
    conn.execute("SAVEPOINT worker_consolidation")
    keep = False
    try:
        yield
        keep = not trial
    finally:
        # SQLite can already have rolled back the outer transaction on a fatal write error.
        if conn.in_transaction:
            if not keep:
                conn.execute("ROLLBACK TO worker_consolidation")
            conn.execute("RELEASE worker_consolidation")


def _proposal_refusal(exc: ContractError) -> tuple[str, str] | None:
    """Classify errors owned by a single proposal rather than the whole batch."""
    if exc.code in {"INPUT_INVALID", "DERIVATION_INVALID"}:
        return exc.code, exc.field or "proposal"
    if exc.code == "SOURCE_MISSING" and exc.field == "artifact_version":
        return "DERIVATION_INVALID", "artifact_version"
    return None


def _accept_valid_proposals(conn, accept, value, fence):
    """Retry publication with verified siblings after a proposal-local refusal."""
    try:
        with _publication_savepoint(conn):
            return value, fence, accept(value, work_fence=fence)
    except ContractError as exc:
        if _proposal_refusal(exc) is None:
            raise
        if sum(len(value[field]) for field in _PROPOSAL_STAGES) < 2:
            raise
        kept, refused = _probe_publication_items(conn, accept, value, fence)
        if not refused or not any(kept[field] for field in _PROPOSAL_STAGES):
            raise
    fence = replace(fence, rejected_items=(*fence.rejected_items, *refused))
    return kept, fence, accept(kept, work_fence=fence)


def _probe_publication_items(conn, accept, value, fence):
    """Use the real acceptance rules without keeping work transitions from singleton probes."""
    kept = {**value, **{field: [] for field in _PROPOSAL_STAGES}}
    empty = {**value, **{field: [] for field in _PROPOSAL_STAGES}}
    probe_fence = replace(fence, rejected_items=())
    refused = []
    for field, stage in _PROPOSAL_STAGES.items():
        for item in value[field]:
            try:
                with _publication_savepoint(conn, trial=True):
                    accept({**empty, field: [item]}, work_fence=probe_fence)
            except ContractError as exc:
                classified = _proposal_refusal(exc)
                if classified is None:
                    raise
                refused.append(RejectedProposal(stage, *classified))
            else:
                kept[field].append(item)
    return kept, refused


def _require_published_proposal(conn, value, fence, receipt):
    """Retry a batch whose proposals were all refused during acceptance."""
    count = sum(len(value[field]) for field in _PROPOSAL_STAGES)
    if receipt.items or not count:
        return
    errors = conn.execute(
        "SELECT error_code,error_field FROM work_error_details WHERE work_id=? AND lease_token=? "
        "AND stage IN ('claim','summary') ORDER BY detail_id",
        (fence.work_id, fence.lease_token),
    ).fetchall()
    # A proposal may be a duplicate and produce no mutation. Only refuse the
    # whole result when every input item has a corresponding rejection.
    if len(errors) >= count + len(fence.rejected_items):
        raise ContractError(*errors[0])


def _reconcile_publication_conflict(storage, context, item, read, exc: Exception, *, left: float) -> Exception:
    """Convert concurrent sibling-source or suppression changes into a retryable epoch conflict."""
    if not isinstance(exc, ContractError) or exc.code not in {"ACCESS_DENIED", "SOURCE_MISSING", "VERSION_CONFLICT"}:
        return exc
    if exc.field == "private_mode" or left <= 0:
        return exc
    with storage.read(context, remaining_seconds=left) as tx:
        if exc.code == "ACCESS_DENIED":
            if derivation_changed(tx, read.dependencies) is not None:
                return ContractError("VERSION_CONFLICT", "memory_epoch")
            return exc
        try:
            tx.claims.require_live_source(item.subject_ref, item.subject_revision)
        except ContractError:
            return exc
        if derivation_changed(tx, read.dependencies) is not None:
            return ContractError("VERSION_CONFLICT", "memory_epoch")
    return exc


def _consolidation_outcome(storage, context, item, verdicts, chunk, *, remaining_seconds):
    """Reflect the durable row when ordinary work handed off to adoption stages."""
    support_failure = next((v.failure_code for v in verdicts if v.failure_code), None)
    if chunk is not None and not chunk.final:
        return "deferred", support_failure, "pending"
    try:
        with storage.read(context, remaining_seconds=max(remaining_seconds, 1.0)) as tx:
            if tx.work.read_state(item.work_id) == "pending":
                return "deferred", support_failure, "pending"
    except ContractError as exc:
        if exc.code != "DEADLINE_EXCEEDED":
            raise
    disposition = "deferred" if support_failure and failure_category(support_failure) == "capability" else "completed"
    return disposition, support_failure, "done"


def build_consolidation_model(port) -> ConsolidationModel | None:
    if port is None:
        return None

    class Adapter:
        def __init__(self):
            self._used = 0

        @property
        def remaining_calls(self):
            """Expose a pass allowance without renewing or replacing the model port."""
            if hasattr(port, "remaining_calls"):
                return port.remaining_calls
            limit = getattr(port, "max_calls_per_pass", None)
            return max(0, limit - self._used) if limit is not None else None

        def _call(self, messages, remaining_seconds):
            self._used += 1
            return port.propose(messages, remaining_seconds=remaining_seconds)

        def judge(self, messages, *, remaining_seconds=1.0):
            return self._call(messages, remaining_seconds)

        def propose(self, sources, *, episode_ref=None, remaining_seconds=1.0, validation_feedback=None):
            messages = consolidation_messages(sources, episode_ref=episode_ref, validation_feedback=validation_feedback)
            return self._call(messages, remaining_seconds)

        def evaluate_candidate(self, candidate, sources, *, remaining_seconds=1.0, validation_feedback=None):
            messages = candidate_evaluation_messages(candidate, sources, validation_feedback=validation_feedback)
            return self._call(messages, remaining_seconds)

    return Adapter()
