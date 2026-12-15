"""The one production retrieval pipeline used by automatic and tool recall."""

from __future__ import annotations

import inspect
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from ..contracts import ContractError, utc_timestamp
from . import private
from .adoption_storage import adopted_source
from .auto_recall import automatic_recall_route
from .background_context import (
    background_candidates,
    current_task_candidate,
    personal_preference_reports,
    personal_profile_candidates,
)
from .capture_filters import without_private
from .claim_storage import parse_source_ref
from .claims import (
    UNASSERTED_STATEMENTS,
    canonical_time,
)
from .coverage import note_truncation
from .deadline import current_request_deadline, using_request_deadline
from .duplicate_collapse import DistinctContent, note_duplicates
from .entity_queries import _mention_spans
from .events import lexical_terms
from .model_content import withhold_secret_items
from .recall_budget import (
    estimate_tokens,
    event_admission_order,
    release_reserve_seconds,
    rerank_fallback,
)
from .recall_channels import CLAIM_CANDIDATES as CLAIM_CANDIDATES
from .recall_channels import DATED_CANDIDATES as DATED_CANDIDATES
from .recall_channels import SCOPED_CANDIDATES as SCOPED_CANDIDATES
from .recall_channels import SCOPED_WEIGHT as SCOPED_WEIGHT
from .recall_channels import (
    ChannelBudget,
    RecallChannels,
    _corpus_term_stats,
    _matched_statement_terms,
    candidate_sql_cutoff,
    candidate_sql_interrupted,
)
from .recall_channels import RetrievalClock as RetrievalClock
from .recall_confirmation import (
    MAX_AUTO_NEIGHBORS_PER_SEED,
    apply_event_proximity_weights,
    asks_compositional_chain,
    bridge_entities,
    join_anchor,
    join_terms,
    primary_question_names,
    same_source_session,
    select_auto_expansion_seeds,
    statement_slot_key,
)
from .recall_diagnostics import RecallTimings
from .recall_eligibility import (
    _DIRECT_EVENT_ORIGINS as _DIRECT_EVENT_ORIGINS,
)
from .recall_eligibility import (
    _asks_for_assistant as _asks_for_assistant,
)
from .recall_eligibility import (
    _assistant_reply as _assistant_reply,
)
from .recall_eligibility import (
    _claim_matches_attribute as _claim_matches_attribute,
)
from .recall_eligibility import (
    _current_slot_reports as _current_slot_reports,
)
from .recall_eligibility import (
    _dialogue_question_snippet as _dialogue_question_snippet,
)
from .recall_eligibility import (
    _dialogue_speaker_name as _dialogue_speaker_name,
)
from .recall_eligibility import (
    _eligible_automatic_pairs as _eligible_automatic_pairs,
)
from .recall_eligibility import (
    _english_stem as _english_stem,
)
from .recall_eligibility import (
    _entity_attribute_terms as _entity_attribute_terms,
)
from .recall_eligibility import (
    _event_occurred_epoch as _event_occurred_epoch,
)
from .recall_eligibility import (
    _is_ack_stub as _is_ack_stub,
)
from .recall_eligibility import (
    _is_bare_prompt as _is_bare_prompt,
)
from .recall_eligibility import (
    _is_bare_prompt_event as _is_bare_prompt_event,
)
from .recall_eligibility import (
    _is_unasserted_raw_event as _is_unasserted_raw_event,
)
from .recall_eligibility import (
    _named_subjects as _named_subjects,
)
from .recall_eligibility import (
    _needs_preceding_context as _needs_preceding_context,
)
from .recall_eligibility import (
    _order_current_reports as _order_current_reports,
)
from .recall_eligibility import (
    _owns_preference as _owns_preference,
)
from .recall_eligibility import (
    _personal_query as _personal_query,
)
from .recall_eligibility import (
    _personal_slot_requested as _personal_slot_requested,
)
from .recall_eligibility import (
    _personal_topic_terms as _personal_topic_terms,
)
from .recall_eligibility import (
    _points_to as _points_to,
)
from .recall_eligibility import (
    _preference_report_topic as _preference_report_topic,
)
from .recall_eligibility import (
    _ranks_current_values as _ranks_current_values,
)
from .recall_eligibility import (
    _report_timestamp as _report_timestamp,
)
from .recall_eligibility import (
    _said_within as _said_within,
)
from .recall_eligibility import (
    _seeks_turn_reply as _seeks_turn_reply,
)
from .recall_eligibility import (
    _spoken_body as _spoken_body,
)
from .recall_eligibility import (
    _stemmed_terms as _stemmed_terms,
)
from .recall_eligibility import (
    _structured_evidence as _structured_evidence,
)
from .recall_eligibility import (
    _unmatched_auto_claim_condition as _unmatched_auto_claim_condition,
)
from .recall_gatekeeper import (
    GatekeeperCandidate,
    GatekeeperPort,
    GatekeeperRequest,
    GatekeeperVerdict,
    candidate_score_key,
    gatekeeper_text_view,
    neutral_provenance_header,
    scrub_for_external_gatekeeper,
    to_clue_object,
)
from .recall_identifiers import (
    IdentifierResolution,
    identifier_keys,
    identifier_variants,
    resolve_identifiers,
)
from .recall_joins import (
    _collect_alt_terminal_chains as _collect_alt_terminal_chains,
)
from .recall_joins import (
    _dedup_current_slot_conflicts as _dedup_current_slot_conflicts,
)
from .recall_joins import (
    _dedup_latest_slot_events as _dedup_latest_slot_events,
)
from .recall_joins import (
    _fetch_join_hop_candidates as _fetch_join_hop_candidates,
)
from .recall_joins import (
    _filter_join_hops as _filter_join_hops,
)
from .recall_joins import (
    _filter_superseded_slot_peers as _filter_superseded_slot_peers,
)
from .recall_joins import (
    _fitting_join_keys as _fitting_join_keys,
)
from .recall_joins import (
    _joinable_event as _joinable_event,
)
from .recall_joins import (
    _JoinEnv as _JoinEnv,
)
from .recall_joins import (
    _matches_replacement_property as _matches_replacement_property,
)
from .recall_joins import (
    _ordered_join_group as _ordered_join_group,
)
from .recall_joins import (
    _question_semantic_stems as _question_semantic_stems,
)
from .recall_joins import (
    _rank_compositional_hops as _rank_compositional_hops,
)
from .recall_joins import (
    _register_join_chains as _register_join_chains,
)
from .recall_joins import (
    _semantic_term_stem as _semantic_term_stem,
)
from .recall_joins import (
    _text_semantic_stems as _text_semantic_stems,
)
from .recall_needs import (
    CHOICE_MARKERS,
    Answers,
    _question_names,
    _resumes,
    answering,
    asks_for_history_or_change,
    asks_for_multiple_items,
    asks_for_recommendation_or_advice,
    asks_to_resume,
    directed_followup_query,
    evidence_roots,
    mentions,
    statement_text,
    two_sided_query_terms,
    unmet_needs,
)
from .recall_overflow import query_evidence_roots, visible_evidence, visible_query_object, visible_query_pairs
from .recall_policy import (
    BUILTIN_VECTOR_THRESHOLD,
    MATURE_CORPUS_SIZE,
    VECTOR_SCORE_TOLERANCE,
    RecallPolicy,
    asked_terms,
    asks_without_answering,
    code_identifiers,
    ends_asking,
    hard_identifiers,
    identifiers_compatible,
    is_memory_diagnostic_meta,
    meaningful_query_terms,
    query_has_specific_anchor,
    query_is_specific,
    query_term_information,
    rrf_score,
    same_message,
)
from .recall_rescues import (
    _calibrated_onnx_rescues as _calibrated_onnx_rescues,
)
from .recall_rescues import (
    _calibrated_relevance as _calibrated_relevance,
)
from .recall_rescues import (
    _cand_semantic as _cand_semantic,
)
from .recall_rescues import (
    _cap_same_evidence_claims as _cap_same_evidence_claims,
)
from .recall_rescues import (
    _complementary_relations as _complementary_relations,
)
from .recall_rescues import (
    _content_term_hits as _content_term_hits,
)
from .recall_rescues import (
    _fill_review_pool as _fill_review_pool,
)
from .recall_rescues import (
    _history_and_recency_rescues as _history_and_recency_rescues,
)
from .recall_rescues import (
    _incompatible_wrong_entity_events as _incompatible_wrong_entity_events,
)
from .recall_rescues import (
    _inherit_turn_signals as _inherit_turn_signals,
)
from .recall_rescues import (
    _model_free_event_anchor as _model_free_event_anchor,
)
from .recall_rescues import (
    _rerank_pairs as _rerank_pairs,
)
from .recall_rescues import (
    _select_review_pool as _select_review_pool,
)
from .recall_restatement import (
    has_conversation_summaries,
    is_conversation_summary,
    prefer_originals,
    repeated_report_claims,
)
from .recall_scope import asks_what_held_before, asks_what_was_said, query_scope, query_time
from .recall_trace import note_candidate, note_gatekeeper, note_removed, snapshot
from .retrieval import (
    CandidateRef,
    CollectionQuery,
    NativeContextBoundary,
    RetrievalResult,
    RetrievedObject,
    SearchContext,
    SearchLimits,
    current_prompt_refs,
    effective_limits,
    optional_json,
)
from .retrieval_hydration import conflicting_record, note_superseded_evidence, replacements
from .retrieval_storage import CollectionPage, RetrievalStorage
from .source_qualification import (
    CONDITIONAL,
    first_person_reference,
)
from .vector_failure import note_gatekeeper_trace

#: Maximum candidates sent into the single batch semantic gatekeeper slot.
MAX_GATEKEEPER_CANDIDATES = 24
# Summary review reserves time for rehydrating originals in two release snapshots.
_SUMMARY_REVIEW_MIN = 16
#: Maximum cross-session unexpanded clue entries retained in model-free fallback.
MAX_FALLBACK_CLUES = 4
# Fallback reasons where no active scoring backend is runnable by configuration or policy.
# Transient failures (timeouts, budget exhaustion, endpoint restarts) are excluded so
# unreranked cross-session records are never injected when a configured gatekeeper fails.
_MODEL_FREE_FALLBACK_REASONS = frozenset(
    {
        "no_gatekeeper",
        "clue_only",
        "paid_gatekeeper_disallowed",
        "paid_llm_disallowed",
        "uncalibrated_reranker",
        "no_candidates",
    }
)
#: Minimum remaining budget (seconds) required before calling a model gatekeeper.
MIN_GATEKEEPER_BUDGET_SECONDS = 0.05
#: Minimum remaining relation budget (seconds) before running a secondary lexical query in sparse join.
_SPARSE_JOIN_FALLBACK_RESERVE_SECONDS = 0.15
#: Maximum budget (seconds) granted to one batch gatekeeper evaluation.
MAX_GATEKEEPER_BUDGET_SECONDS = 2.2


def _excluded_relation_source(tx, context, seed, candidate):
    """Keep held prompts and unselected assistant alternatives out of automatic evidence expansion.

    The adopted decision already contains its selected content and references.
    Explicit source reads retain the complete assistant reply for inspection.
    """
    if candidate.kind != "event":
        return False
    return f"{candidate.ref}@{candidate.revision}" in context.current_source_refs or (
        context.automatic_injection
        and seed.kind == "claim"
        and adopted_source(tx, seed.ref, seed.revision) == (candidate.ref, candidate.revision)
    )


#: Share of its fusion score context-only evidence keeps in live modes: a bare
#: question, or a reply restating what a recall tool returned in its turn.
#: Asked again, a question can return five earlier questions like it ahead of the
#: reply that answered one, and a report of a recall test can come back ahead of
#: the evidence it quoted.  At 0.6 a first-ranked one falls below a reply that
#: ranked in the mid-teens, and still ranks as context when nothing answers.
CONTEXT_ONLY_WEIGHT = 0.6
#: Meaningful terms a query needs before an older copy of it leads to what that copy was told
#: (``RetrievalPipeline._expand``).  A short command sent again asks nothing an old turn answered.  Chinese terms are
#: overlapping character pairs, so "继续执行" holds three and "按你说的做" four, and three would let both bring back
#: every old turn they opened; five is about six characters.  Of the owner's prompts over two weeks, 33 of the 115 with
#: fewer had an exact older copy; of the owner's real questions, 167 of 173 have five.
ECHO_TURN_MIN_TERMS = 5


#: What the fused score of a candidate said within the time its question names (``recall_scope.query_time``) is
#: multiplied by.  Notes on one subject from other days hold the question's words as well, and the newest ranked
#: first: 2.5 puts what one channel ranked within its first sixteen above any candidate of another time that two
#: channels agree on at their first rank.  Nothing is left out for its time, which may be the answer's.
IN_TIME_WEIGHT = 2.5


def _empty_result(context: SearchContext, gap: str) -> RetrievalResult:
    return RetrievalResult((), (), None, (gap,), "unknown", "unknown", 0, 0, request_id=context.request_id)


def _in_context(tx, obj: RetrievedObject, context: SearchContext) -> bool:
    """Whether everything ``obj`` stands on is this session's own and was said since ``context.in_context_since``,
    so that the asking host's model still holds it word for word.  Anything else is not: an item without evidence,
    one with any evidence of another session, from before that moment, or that cannot be read."""
    boundary = context.in_context_since
    if not obj.evidence_refs or boundary is None:
        return False
    session = context.trusted_context.session_id
    for ref in obj.evidence_refs:
        try:
            source = tx.source(*parse_source_ref(ref))
            if source is None or source.session_id != session:
                return False
            if isinstance(boundary, NativeContextBoundary):
                if boundary.original is None:
                    return False
                native = source.event.get("native_occurred_at")
                if native is not None:
                    if utc_timestamp(native) < boundary.original:
                        return False
                else:
                    said = utc_timestamp(source.event.get("occurred_at"))
                    if boundary.legacy_since is None or said is None or said < boundary.legacy_since:
                        return False
            else:
                said = utc_timestamp(source.event.get("occurred_at"))
                if said is None or said < boundary:
                    return False
        except ContractError:
            return False
    return True


def _says_only_its_state(content: str) -> bool:
    """Whether an episode body is the placeholder a never-consolidated resume leaves."""
    payload = optional_json(content)
    return isinstance(payload, dict) and set(payload) <= {"state"}


def _said_after(obj: RetrievedObject, moment: str) -> bool:
    """Whether ``obj`` was said after ``moment`` (``canonical_time``), as far as its time tells: an event's own, a
    claim's newest evidence's.  Without one it is taken as said before."""
    stamp = dict(obj.metadata).get("occurred_at")
    try:
        return (canonical_time(stamp) or "") > moment
    except ContractError:
        return False


def _identifiers_match(
    tx, candidate: CandidateRef, context: SearchContext, obj: RetrievedObject, question: str
) -> bool:
    """A scoped hit need not repeat the entry or date. Narrower follow-ups still target the original link."""
    query = context.query
    if candidate.source == "scoped" and context.scope is not None:
        query = context.scope.rest
    elif candidate.source == "dated" and context.time is not None:
        query = context.time.rest
    return identifiers_compatible(query, obj.content, numbered_urls=not context.focus_refs) and not conflicting_record(
        tx, context, obj, query=question
    )


def _identifier_resolution(question: str, pairs: list[tuple[CandidateRef, RetrievedObject]]) -> IdentifierResolution:
    """Resolve the question's identifier spellings from only the visible statements."""
    return resolve_identifiers(hard_identifiers(question), (statement_text(obj) for _, obj in pairs))


def _identifier_pairs(
    pairs: list[tuple[CandidateRef, RetrievedObject]],
    resolution: IdentifierResolution,
    context: SearchContext,
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Keep explicit references and records naming a credited spelling of the question's identifiers.

    A statement naming a competing spelling of the same identifier is dropped unless it also names a
    credited one, so an uncredited record cannot stand in for the requested literal.
    """
    if not resolution.credit:
        return pairs
    kept = []
    for candidate, obj in pairs:
        if _points_to(candidate, context):
            kept.append((candidate, obj))
            continue
        text = statement_text(obj)
        if resolution.matches(text) or resolution.permits(text):
            kept.append((candidate, obj))
    note_removed(pairs, kept, "identifier_mismatch")
    return kept


def _trim_extra_identifier_pairs(
    ranked: list[tuple[CandidateRef, RetrievedObject]],
    query_keys: frozenset[tuple[str, str, int]],
    query_items: tuple[RetrievedObject, ...],
    working: SearchContext,
    resolution: IdentifierResolution | None,
    approved_count: int,
) -> tuple[
    list[tuple[CandidateRef, RetrievedObject]],
    frozenset[tuple[str, str, int]],
    tuple[RetrievedObject, ...],
]:
    """Drop extras naming a competing identifier spelling after the approved prefix and resync query evidence."""
    if resolution is None or not resolution.credit or len(ranked) <= approved_count:
        return ranked, query_keys, query_items
    approved = ranked[:approved_count]
    added = ranked[approved_count:]
    kept = _identifier_pairs(added, resolution, working)
    if len(kept) == len(added):
        return ranked, query_keys, query_items
    kept_keys = {candidate.key for candidate, _ in kept}
    dropped = {candidate.key for candidate, _ in added if candidate.key not in kept_keys}
    query_keys = query_keys - dropped
    query_items = tuple(obj for candidate, obj in (*approved, *kept) if candidate.key in query_keys)
    return [*approved, *kept], query_keys, query_items


def _is_narrow_time_window(windows: tuple[tuple[str, str], ...], *, max_days: int = 35) -> bool:
    """Distinguish bounded date windows (a day, week, or month) from open-ended 'before/after/in <year>' spans."""
    if not windows:
        return False
    limit = timedelta(days=max_days)
    for start, end in windows:
        try:
            span = datetime.fromisoformat(utc_timestamp(end)) - datetime.fromisoformat(utc_timestamp(start))
        except (ContractError, ValueError, TypeError, AttributeError):
            return False
        if span <= timedelta(0) or span > limit:
            return False
    return True


def _weighed_by_time(
    hydrated: list[tuple[CandidateRef, RetrievedObject]], context: SearchContext
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """``hydrated`` with each candidate said within the time the question names (``SearchContext.time``) weighed by
    ``IN_TIME_WEIGHT``.  The others keep their scores, and nothing changes for a question that names no time or a read
    that leaves it unread (``RetrievalPipeline.search``)."""
    if context.time is None:
        return hydrated
    windows = tuple((utc_timestamp(start), utc_timestamp(end)) for start, end in context.time.windows)
    return [
        (replace(candidate, fusion_score=candidate.fusion_score * IN_TIME_WEIGHT), obj)
        if _said_within(obj, windows)
        else (candidate, obj)
        for candidate, obj in hydrated
    ]


#: See ``RetrievalPipeline.RELATION_WEIGHT``.
RELATION_WEIGHT = 0.5


def _takes_now(fn) -> bool:
    """Whether ``fn`` accepts a ``now`` keyword parameter."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "now" in params or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())


def _code_records_first(
    pairs: list[tuple[CandidateRef, RetrievedObject]], context: SearchContext
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Promote automatic raw records matching all explicit code identifiers ahead of partial/other events."""
    q_codes = code_identifiers(context.query)
    if not (context.automatic_injection and q_codes) or len(pairs) <= 1:
        return pairs
    full: list[tuple[CandidateRef, RetrievedObject]] = []
    rest: list[tuple[CandidateRef, RetrievedObject]] = []
    for pair in pairs:
        candidate, obj = pair
        if candidate.source == "exact_ref" or (obj.kind == "event" and q_codes.issubset(code_identifiers(obj.content))):
            full.append(pair)
        else:
            rest.append(pair)
    return full + rest if full and rest else pairs


def _turn_prompt_snippet(content: str) -> str:
    """The bounded scrubbed prompt text carried as gatekeeper ranking context."""
    return " ".join(scrub_for_external_gatekeeper(content).split())[:120].rstrip()


@dataclass
class _Aside:
    """What hydration sets aside rather than delivers (``RetrievalPipeline._hydrate_admit``): older copies of the
    current message, which lead to their turn's replies, and what the asking model still holds, which leads on to
    what is related to it.

    ``turn_prompts`` holds human prompts blocked only by a query identifier absent from them. They never become
    evidence or seeds; they only supply question context to the reply their own turn independently admitted.

    ``defer_already_injected`` keeps already-delivered main-pool objects through hydration so identifier resolution
    sees their spellings before selection filters them out."""

    echoes: list[CandidateRef] = field(default_factory=list)
    held: list[CandidateRef] = field(default_factory=list)
    defer_already_injected: bool = False
    turn_prompts: dict[tuple[str, str, int], tuple[CandidateRef, RetrievedObject]] = field(default_factory=dict)


@dataclass
class _RelationPass:
    """Inspections and parent links shared by the bounded relation walk."""

    inspected: int = 0
    parents: dict[tuple[str, str, int], tuple[str, str, int]] = field(default_factory=dict)


def _query_is_anchored(tx, query: str, *, remaining: float | None = None) -> bool:
    """Whether ``query`` carries enough store-specific self-information to anchor cross-session raw events."""
    freqs, corpus_size = _corpus_term_stats(tx, query, remaining=remaining)
    return query_has_specific_anchor(query, freqs, corpus_size)


def _ephemeral_auto_event(
    storage_reader,
    tx,
    candidate: CandidateRef,
    context: SearchContext,
    obj: RetrievedObject,
    question: str,
    *,
    policy: RecallPolicy,
    remaining: float,
) -> bool:
    """Whether ``obj`` is a consolidated raw event ineligible for ambient unscoped injection."""
    if not (
        context.automatic_injection
        and candidate.source != "exact_ref"
        and obj.kind == "event"
        and context.scope is None
        and remaining > 0
    ):
        return False
    if (
        obj.origin == "assistant_visible"
        and is_memory_diagnostic_meta(obj.content, query=question)
        and not _is_same_session_candidate(tx, obj, context)
    ):
        return True
    q_codes = code_identifiers(question)
    non_dialog = obj.origin in {"tool_observation", "host_generated", "origin_unknown", "memory_reinjection"}
    if q_codes and q_codes.issubset(code_identifiers(obj.content)) and (not non_dialog or len(q_codes) >= 2):
        return False
    if non_dialog and not _is_same_session_candidate(tx, obj, context):
        return True
    if context.time is not None or not callable(
        checker := getattr(storage_reader, "consolidated_ungrounded_event", None)
    ):
        return False
    freqs, corpus_size = _corpus_term_stats(tx, question, remaining=remaining)
    if freqs is None:
        return False
    anchored = query_has_specific_anchor(question, freqs, corpus_size)
    base = policy.vector_threshold if policy.vector_threshold is not None else BUILTIN_VECTOR_THRESHOLD
    vscore = candidate.vector_score if isinstance(candidate.vector_score, (int, float)) else None
    if (
        anchored
        and candidate.source == "vector"
        and vscore is not None
        and vscore + VECTOR_SCORE_TOLERANCE >= base + 0.10
        and obj.origin == "assistant_visible"
    ):
        return False
    return bool(checker(tx, candidate, context, query_anchored=anchored, corpus_size=corpus_size))


def _lexical_seed_focus(tx, query: str, *, remaining: float) -> set[str]:
    """Focus terms used to confirm claims expanded out of weaker lexical event seeds."""
    focus = set(asked_terms(query) or meaningful_query_terms(query))
    if focus and hasattr(tx, "_cache"):
        freqs, corpus_size = _corpus_term_stats(tx, query, remaining=remaining)
        if freqs is not None and corpus_size >= MATURE_CORPUS_SIZE:
            _, specific, _ = query_term_information(focus, query, freqs, corpus_size)
            if specific:
                return specific
    return focus


@dataclass(frozen=True)
class _SelectInput:
    """Ranked evidence and a gatekeeper batch prepared in the retrieval snapshot."""

    pool: list[tuple[CandidateRef, RetrievedObject]]
    distinct: DistinctContent
    overflow: tuple[CandidateRef, ...]
    fallback_full: frozenset[tuple[str, str, int]]
    request: GatekeeperRequest | None
    evidence_roots: frozenset[tuple[str, int]]
    same_session: frozenset[tuple[str, str, int]] = frozenset()
    structured_matches: frozenset[tuple[str, str, int]] = frozenset()
    structured_anchors: frozenset[tuple[str, str, int]] = frozenset()
    incompatible: frozenset[tuple[str, str, int]] = frozenset()
    in_window: frozenset[tuple[str, str, int]] = frozenset()
    relation_parents: dict[tuple[str, str, int], tuple[str, str, int]] = field(default_factory=dict)
    current_reports: dict[tuple[str, str, int], tuple[str, str, str]] = field(default_factory=dict)
    joined: tuple[tuple[tuple[str, str, int], ...], ...] = ()
    review_limit: int = MAX_GATEKEEPER_CANDIDATES
    identifier_resolution: IdentifierResolution | None = None


@dataclass(frozen=True)
class _SelectOutput:
    ranked: list[tuple[CandidateRef, RetrievedObject]]
    query_items: tuple[RetrievedObject, ...]
    overflow: tuple[CandidateRef, ...]
    query_keys: frozenset[tuple[str, str, int]] = frozenset()
    clue_keys: frozenset[tuple[str, str, int]] = frozenset()
    gate_decided_empty: bool = False
    gatekeeper_backend: str | None = None
    complete_join: bool = False


def _summary_review_window(
    ranked: list[tuple[CandidateRef, RetrievedObject]], *, limit: int, leading: int
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Reserve part of the release window for cited originals of leading summaries."""
    if len(ranked) <= limit:
        return ranked
    prefix = ranked[: min(limit, leading)]
    cited = {ref for _, obj in prefix if is_conversation_summary(obj) for ref in obj.evidence_refs}
    originals, alternatives = [], []
    for index in range(len(prefix), len(ranked)):
        candidate, _ = ranked[index]
        if candidate.kind == "event" and f"{candidate.ref}@{candidate.revision}" in cited:
            originals.append(index)
        else:
            alternatives.append(index)
    retained = sorted((originals + alternatives)[: limit - len(prefix)])
    # The compiler needs both alternatives and their input order for its own selection.
    return [*prefix, *(ranked[index] for index in retained)]


_SAME_SESSION_BARE_PROMPT_GRACE_SECONDS = 3600.0


def _is_same_session_candidate(tx: Any, obj: RetrievedObject, context: SearchContext) -> bool:
    """Use the persisted entry and session identity even for recent candidates."""
    return (
        obj.kind == "event"
        and hasattr(tx, "source")
        and same_source_session(tx.source(obj.ref, obj.revision), context.trusted_context)
    )


def _has_active_context_boundary(boundary: str | NativeContextBoundary | None) -> bool:
    """Whether the host supplied a concrete timestamp boundary for what the model still holds."""
    if boundary is None:
        return False
    if isinstance(boundary, NativeContextBoundary):
        return boundary.original is not None or boundary.legacy_since is not None
    return True


def _is_recent_same_session_event(tx: Any, obj: RetrievedObject, context: SearchContext) -> bool:
    """Whether ``obj`` keeps the same-session exemption from bare-prompt filtering.

    Once a session compacts (any surviving same-session candidate predates ``in_context_since``),
    bare questions and ack stubs carry no durable answer and are filtered like cross-session turns.
    In uncompacted sessions, preserve turns inside the active turn window and explicitly anchored
    open questions that share a code identifier with the query, while filtering aged generic prompts.
    """
    if not _is_same_session_candidate(tx, obj, context):
        return False
    if _has_active_context_boundary(context.in_context_since):
        return False
    q_codes = code_identifiers(context.query)
    if q_codes and q_codes.intersection(code_identifiers(obj.content)):
        return True
    occurred = _event_occurred_epoch(obj)
    if occurred is None or not context.now:
        return True
    try:
        now_epoch = datetime.fromisoformat(utc_timestamp(context.now)).timestamp()
    except ContractError:
        return True
    return (now_epoch - occurred) < _SAME_SESSION_BARE_PROMPT_GRACE_SECONDS


class RetrievalPipeline(RecallChannels):
    """Collect, hydrate, admit, and rank candidates in one read-only pass."""

    def _aside_turn_prompt(
        self,
        tx,
        candidate: CandidateRef,
        context: SearchContext,
        obj: RetrievedObject,
        question: str,
    ) -> bool:
        """Whether an identifier-blocked human prompt may still supply context to its own turn's reply."""
        if not (
            context.mode == "auto"
            and candidate.kind == "event"
            and obj.kind == "event"
            and obj.origin == "human_direct"
            and _seeks_turn_reply(obj.content)
            and not hard_identifiers(obj.content)
            and f"{candidate.ref}@{candidate.revision}" not in context.current_source_refs
            and not conflicting_record(tx, context, obj, query=question)
        ):
            return False
        if context.in_context_since is not None and _in_context(tx, obj, context):
            return False
        return not (
            _unmatched_auto_claim_condition(obj, context)
            or _ephemeral_auto_event(
                self.storage_reader,
                tx,
                candidate,
                context,
                obj,
                question,
                policy=self.policy,
                remaining=self._remaining(context),
            )
        )

    def _hydrate_admit(
        self,
        tx,
        candidate: CandidateRef,
        context: SearchContext,
        *,
        original_query: str | None = None,
        aside: _Aside | None = None,
    ) -> RetrievedObject | None:
        empty_episode = getattr(self.storage_reader, "empty_episode", None)
        if candidate.kind == "episode" and candidate.source != "exact_ref" and callable(empty_episode):
            if empty_episode(tx, candidate):
                # Preserve relation inspection/budget accounting while avoiding
                # the evidence walk for a state-only object admission discards.
                note_candidate(candidate, "empty_resume")
                return None
        obj = self.storage_reader.hydrate(tx, candidate, context)
        note_candidate(candidate, obj=obj)
        if obj is None:
            from .recall_log_view import rejection_reason

            note_candidate(candidate, rejection_reason(tx, candidate, context))
            return None
        if context.automatic_injection and not (aside is not None and aside.defer_already_injected):
            from .session_brief import recall_already_injected

            if recall_already_injected(tx, context, candidate):
                note_candidate(candidate, "already_injected")
                return None
        # The current message already supplies this text. Older copies add no
        # information to automatic context and can crowd out its actual evidence.
        # What such a copy was told in its turn still answers it: the copy is set
        # aside in ``aside.echoes`` to lead to its turn's replies, never delivered.
        question = context.query if original_query is None else original_query
        if context.mode == "auto" and obj.kind == "event":
            if same_message(obj.content, question) or (
                context.original_prompt is not None and same_message(obj.content, context.original_prompt)
            ):
                if aside is not None:
                    aside.echoes.append(candidate)
                note_candidate(candidate, "current_prompt")
                return None
        if candidate.source != "exact_ref":
            rejection = (
                "identifier_mismatch"
                if not _identifiers_match(tx, candidate, context, obj, question)
                else "threshold"
                if _unmatched_auto_claim_condition(obj, context)
                or _ephemeral_auto_event(
                    self.storage_reader,
                    tx,
                    candidate,
                    context,
                    obj,
                    question,
                    policy=self.policy,
                    remaining=self._remaining(context),
                )
                else "empty_resume"
                if obj.kind == "episode" and _says_only_its_state(obj.content)
                else None
            )
            if rejection is not None:
                if (
                    rejection == "identifier_mismatch"
                    and aside is not None
                    and self._aside_turn_prompt(tx, candidate, context, obj, question)
                ):
                    aside.turn_prompts.setdefault(candidate.key, (candidate, obj))
                note_candidate(candidate, rejection)
                return None
        if context.mode == "auto" and context.in_context_since is not None and _in_context(tx, obj, context):
            # The asking model still holds everything it stands on, word for word: delivered, it would be a second copy
            # in that model's context, and take a slot from what the model does not have.  Set aside in ``aside``, it
            # still leads to what is related to it, as it would if delivered: left out of that, a session's own messages
            # would stop leading to the claims and procedures drawn from it before its last compaction.
            if aside is not None:
                aside.held.append(candidate)
            note_candidate(candidate, "already_in_context")
            return None
        return obj

    def _hydrate_all(
        self,
        tx,
        hydrated: list[tuple[CandidateRef, RetrievedObject]],
        candidates,
        context: SearchContext,
        gaps: list[str],
        *,
        original_query: str | None = None,
        aside: _Aside | None = None,
        attempted: set[tuple[str, str, int]] | None = None,
    ) -> None:
        """Hydrate in rank order within the retrieval portion of the request."""
        known = {candidate.key for candidate, _obj in hydrated}
        candidates = tuple(candidates)
        prefetch = getattr(self.storage_reader, "prefetch", None)
        if prefetch is not None and self._remaining(context) > 0:
            # What hydration reads, loaded together (``RetrievalStorage.prefetch``).
            prefetch(tx, tuple(candidate for candidate in candidates if candidate.key not in known), context)
        for candidate in candidates:
            if self._remaining(context) <= 0:
                gaps.append("deadline_exceeded_hydrate")
                break
            if attempted is not None:
                attempted.add(candidate.key)
            if candidate.key in known:
                continue
            obj = self._hydrate_admit(tx, candidate, context, original_query=original_query, aside=aside)
            if obj is None:
                continue
            hydrated.append((candidate, obj))
            known.add(candidate.key)

    #: A relation hit receives half the smaller of its own reciprocal-rank score and its seed's fusion score.
    #: With the default ``rrf_k=60`` and 48-candidate pool, its score is at most 1/124, below a direct hit at rank 48.
    #: Related hits can differ in their own ranks, so their final order need not match seed order.  Turn replies are
    #: collected before relation hops and capped at their seed's score. Echoes
    #: retain the reply's own score to reach an earlier answer to the same question.
    RELATION_WEIGHT = RELATION_WEIGHT

    def _expand_turns(self, tx, context, seeds, *, echoes, candidates, seen) -> tuple[int, bool]:
        """Append turn replies with their strongest seed path; return inspections and deadline exhaustion."""
        turn_replies = getattr(self.storage_reader, "turn_replies", None)
        if not callable(turn_replies):
            return 0, False
        # Replies precede other relations so a low-ranked question can reach
        # its answer. Half the bound leaves room for claims and episodes.
        # Echoes lead only to their turn: over repeated real questions, 42 of
        # 46 otherwise missed answers were reached only through such a copy.
        turn_bound = max(1, context.limits.relation_objects // 2)
        visible_until = min(context.now, context.as_of) if context.as_of is not None else context.now
        pass_now = _takes_now(turn_replies)
        echo_keys = {candidate.key for candidate in echoes}
        strict_resolve = getattr(self.storage_reader, "turn_resolution_reply", None)
        query_focus = set(meaningful_query_terms(context.query))
        turn_at = {}
        inspected = 0
        for seed in sorted((*seeds, *echoes), key=lambda item: (-item.fusion_score, item.key)):
            if inspected >= turn_bound:
                break
            # A seed without replies still costs its bounded turn lookups.
            if self._remaining(context) <= 0:
                return inspected, True
            replies = turn_replies(tx, seed, now=visible_until) if pass_now else turn_replies(tx, seed)
            strict_empty = (
                context.mode in {"auto", "current"}
                and seed.key not in echo_keys
                and callable(strict_resolve)
                and bool(replies)
                and strict_resolve(tx, seed, now=visible_until) is None
            )
            for candidate in replies:
                if inspected >= turn_bound:
                    break
                if self._remaining(context) <= 0:
                    return inspected, True
                inspected += 1
                own = rrf_score((candidate.rank + 1,), k=self.policy.rrf_k)
                score = own if seed.key in echo_keys else min(own, seed.fusion_score)
                if candidate.key in turn_at:
                    # Several seeds can share a reply. An echo's path retains
                    # its own score even when an ordinary seed reached it first.
                    index = turn_at[candidate.key]
                    prior = candidates[index]
                    candidates[index] = replace(prior, fusion_score=max(prior.fusion_score, score))
                    continue
                if candidate.key in seen:
                    continue
                if f"{candidate.ref}@{candidate.revision}" in context.current_source_refs:
                    seen.add(candidate.key)
                    continue
                admitted_obj = self._hydrate_admit(tx, candidate, context)
                if admitted_obj is None:
                    seen.add(candidate.key)
                    continue
                if strict_empty and query_focus and not query_focus.intersection(lexical_terms(admitted_obj.content)):
                    continue
                seen.add(candidate.key)
                turn_at[candidate.key] = len(candidates)
                candidates.append(replace(candidate, fusion_score=score))
        return inspected, False

    def _related_candidate(
        self, tx, context, seed, candidate, *, held_keys: frozenset[tuple[str, str, int]] = frozenset()
    ):
        """Weight an accessible neighbor. Held evidence can lead to another hop without being displayed."""
        aside = _Aside()
        obj = self._hydrate_admit(tx, candidate, context, aside=aside)
        visible = obj is not None
        if not visible and not aside.held:
            return None
        if (
            context.automatic_injection
            and context.scope is None
            and context.time is None
            and obj is not None
            and seed.kind == "event"
            and seed.key not in held_keys
            and candidate.kind in {"claim", "procedure"}
        ):
            if is_conversation_summary(obj) and not asks_what_was_said(context.query):
                return None
            if seed.source == "lexical" and seed.rank > 6:
                focus = _lexical_seed_focus(tx, context.query, remaining=self._remaining(context))
                if focus and not focus.intersection(_matched_statement_terms(context.query, obj)):
                    return None
        score = rrf_score((candidate.rank + 1,), k=self.policy.rrf_k)
        if seed.fusion_score > 0:
            score = min(score, seed.fusion_score)
        follow = not context.automatic_injection or obj is None
        return replace(candidate, fusion_score=score * self.RELATION_WEIGHT), visible, follow

    def _expand_relation_seed(
        self,
        tx,
        context: SearchContext,
        seed: CandidateRef,
        *,
        seen: set[tuple[str, str, int]],
        frontiers: tuple[list[CandidateRef], list[CandidateRef]],
        held_keys: frozenset[tuple[str, str, int]],
        relation: _RelationPass,
    ) -> str | None:
        """Expand one seed up to the global object bound and per-seed auto neighbor cap."""
        next_frontier, all_candidates = frontiers
        neighbor_cap = MAX_AUTO_NEIGHBORS_PER_SEED if context.automatic_injection else None
        per_seed = 0
        limit = context.limits.relation_objects - relation.inspected
        for candidate in self.storage_reader.related(tx, seed, limit=limit):
            relation.inspected += 1
            bound_reached = relation.inspected >= context.limits.relation_objects
            if self._remaining(context) <= 0:
                return "deadline_exceeded_relation"
            if candidate.key in seen:
                if bound_reached:
                    return "relation_bound_reached"
                continue
            seen.add(candidate.key)
            if not _excluded_relation_source(tx, context, seed, candidate):
                related = self._related_candidate(tx, context, seed, candidate, held_keys=held_keys)
                if related is not None:
                    weighted, visible, follow = related
                    relation.parents[weighted.key] = seed.key
                    if follow:
                        next_frontier.append(weighted)
                    if visible:
                        all_candidates.append(weighted)
                    per_seed += 1
            if bound_reached:
                return "relation_bound_reached"
            if neighbor_cap is not None and per_seed >= neighbor_cap:
                break
        return None

    def _expand(
        self,
        tx,
        context: SearchContext,
        seeds: tuple[CandidateRef, ...],
        gaps: list[str],
        *,
        echoes: tuple[CandidateRef, ...] = (),
        held_keys: frozenset[tuple[str, str, int]] = frozenset(),
        extra_seen: frozenset[tuple[str, str, int]] = frozenset(),
        relation: _RelationPass | None = None,
    ) -> tuple[CandidateRef, ...]:
        """Expand ranked seeds for at most the configured hops within shared and per-seed bounds."""
        limits = context.limits
        if limits.relation_hops == 0 or limits.relation_objects == 0:
            return seeds
        all_candidates = list(seeds)
        seen = {candidate.key for candidate in (*seeds, *echoes)} | set(extra_seen)
        frontier = list(seeds)

        def stopped(gap: str) -> tuple[CandidateRef, ...]:
            gaps.append(gap)
            return tuple(all_candidates)

        inspected, expired = self._expand_turns(tx, context, seeds, echoes=echoes, candidates=all_candidates, seen=seen)
        if expired:
            return stopped("deadline_exceeded_relation")

        relation = _RelationPass() if relation is None else relation
        relation.inspected = inspected
        for _ in range(limits.relation_hops):
            next_frontier: list[CandidateRef] = []
            for seed in sorted(frontier, key=lambda item: (-item.fusion_score, item.key)):
                if relation.inspected >= limits.relation_objects:
                    return stopped("relation_bound_reached")
                if self._remaining(context) <= 0:
                    return stopped("deadline_exceeded_relation")
                gap = self._expand_relation_seed(
                    tx,
                    context,
                    seed,
                    seen=seen,
                    frontiers=(next_frontier, all_candidates),
                    held_keys=held_keys,
                    relation=relation,
                )
                if gap is not None:
                    return stopped(gap)
            frontier = next_frontier
            if not frontier:
                break
        return tuple(all_candidates)

    # -- ranking and budget ---------------------------------------------------

    def _rank_hydrated(
        self, hydrated: list[tuple[CandidateRef, RetrievedObject]], context: SearchContext | None = None, *, tx=None
    ) -> list[tuple[CandidateRef, RetrievedObject]]:
        context_only: set[tuple[str, str, int]] = set()
        unscoped_history = (
            context is not None
            and context.mode == "history"
            and context.scope is None
            and context.time is None
            and not asks_what_was_said(context.query)
            and not asks_what_held_before(context.query)
        )
        if context is not None and (context.mode in {"auto", "current"} or unscoped_history):
            # A bare question, an interim deferral stub, an unasserted/denied
            # raw statement in a current lookup, and a reply restating recall
            # output are context rather than direct factual evidence.
            downweight_unasserted = (
                _ranks_current_values(context)
                and not asks_what_was_said(context.query)
                and not _asks_for_assistant(context.query)
            )
            context_only = {
                candidate.key
                for candidate, obj in hydrated
                if obj.kind == "event"
                and candidate.source != "exact_ref"
                and (
                    (obj.origin == "human_direct" and _is_bare_prompt(obj.content))
                    or (
                        downweight_unasserted
                        and (tx is None or not _is_same_session_candidate(tx, obj, context))
                        and _is_unasserted_raw_event(obj)
                    )
                    or (
                        _assistant_reply(obj)
                        and _is_ack_stub(obj.content)
                        and "echo_turn_reply" not in dict(obj.metadata)
                    )
                    or dict(obj.metadata).get("recall_echo") == "true"
                )
            }
            hydrated = [
                (replace(candidate, fusion_score=candidate.fusion_score * CONTEXT_ONLY_WEIGHT), obj)
                if candidate.key in context_only
                else (candidate, obj)
                for candidate, obj in hydrated
            ]
        if context is not None:
            hydrated = _weighed_by_time(hydrated, context)
        ranked = sorted(
            hydrated,
            key=lambda pair: (
                -pair[0].fusion_score,
                -(sem if (sem := _cand_semantic(pair[0])) is not None else -1.0),
                pair[0].kind,
                pair[0].ref,
                pair[0].revision,
            ),
        )
        # Only candidates that already passed hydration, scope, time and source
        # admission reach this point; scores never create permission or facts.
        # Explicit historical lookups keep their original ordering.
        if context is None or context.mode in {"history", "as_of"}:
            return ranked
        query_terms = set(meaningful_query_terms(self._admission_query(context)))
        if not query_terms:
            return ranked
        if tx is not None and isinstance(self.storage_reader, RetrievalStorage):
            try:
                with candidate_sql_cutoff(tx, lambda: self._remaining(context) <= 0):
                    indexed = self.storage_reader.source_term_matches(tx, ranked, tuple(sorted(query_terms)))
            except sqlite3.OperationalError as exc:
                if not candidate_sql_interrupted(exc):
                    raise
                indexed = {}
        else:
            indexed = {}
        matched = {
            candidate.key: (
                indexed[candidate.key]
                if candidate.key in indexed
                else query_terms.intersection(lexical_terms(statement_text(obj)))
            )
            for candidate, obj in ranked
        }
        # Diversity rescoring visits a candidate repeatedly; its immutable
        # evidence roots need parsing only once for this admitted pool.
        roots_by_key = {candidate.key: evidence_roots(obj) for candidate, obj in ranked}
        copies = repeated_report_claims(tx, ranked, context, matched)
        # Multiple channels can nominate the same report under several labels. A
        # later copy keeps its best channel rank, without counting their votes again.
        fusion_caps = {
            c.key: min(c.fusion_score, rrf_score((c.rank,), k=self.policy.rrf_k)) for c, _ in ranked if c.key in copies
        }
        selected: list[tuple[CandidateRef, RetrievedObject]] = []
        covered: set[str] = set()
        selected_roots: set[str] = set()

        def score(pair: tuple[CandidateRef, RetrievedObject]) -> tuple[bool, float]:
            candidate, obj = pair
            hits = matched[candidate.key]
            roots = roots_by_key[candidate.key]
            # A small, bounded diversity bonus favours another part of the
            # question over repeats from one source. RRF remains the base.
            relevance = len(hits) / len(query_terms)
            additional = len(hits - covered) / len(query_terms)
            repeated = bool(roots and roots <= selected_roots and not (hits - covered))
            # An earlier question or a restating reply covers the query's words
            # by construction, so its coverage bonus is weighted like its fusion.
            weight = CONTEXT_ONLY_WEIGHT if candidate.key in context_only else 1.0
            return (
                candidate.source == "exact_ref",
                fusion_caps.get(candidate.key, candidate.fusion_score)
                + weight * (0.008 * relevance + 0.008 * additional)
                - 0.006 * repeated,
            )

        while ranked:
            if self._remaining(context) <= 0:
                selected.extend(ranked)
                break
            pair = ranked.pop(max(range(len(ranked)), key=lambda index: score(ranked[index])))
            selected.append(pair)
            covered.update(matched[pair[0].key])
            selected_roots.update(roots_by_key[pair[0].key])
        return selected

    def _apply_budget(
        self,
        ranked: list[tuple[CandidateRef, RetrievedObject]],
        limits: SearchLimits,
        gaps: list[str] | None = None,
        *,
        context: SearchContext | None = None,
        clues: dict[tuple[str, str, int], RetrievedObject] | None = None,
    ) -> list[tuple[CandidateRef, RetrievedObject]]:
        """Scan only candidates that can take a slot; withheld items consume no budget.

        Size-aware ranking still sees the original evidence. Admission charges the delivered projection.
        Admitted ordinary hits survive a collection deadline. The optional oversized fallback uses only time left.
        """
        gaps = [] if gaps is None else gaps
        kept: list[tuple[CandidateRef, RetrievedObject]] = []
        oversized: list[tuple[CandidateRef, RetrievedObject]] = []
        total_tokens = 0
        for candidate, original in event_admission_order(ranked, limits):
            if len(kept) >= limits.max_items:
                break
            item = clues.get(candidate.key, original) if clues else original
            tokens = estimate_tokens(item.content)
            if tokens > limits.budget_tokens:
                # Never charge an undeliverable item against all later hits.
                if clues is None or candidate.key not in clues:
                    oversized.append((candidate, item))
                continue
            if kept and total_tokens + tokens > limits.budget_tokens:
                # One large candidate must not starve smaller useful evidence
                # later in the ranking. The compiler budgets the whole packet.
                continue
            if not withhold_secret_items([item], gaps):
                continue
            total_tokens += tokens
            kept.append((candidate, item))
        # An item that alone exceeds the whole budget cannot fit in what is
        # left of it, so it is worth returning only when there is nothing else
        # to show: the expandable hint is a fallback, not a suffix.
        if kept:
            return kept
        for pair in oversized:
            if len(kept) >= limits.max_items:
                break
            if context is not None and self._remaining(context) <= 0:
                gaps.append("deadline_exceeded")
                break
            if withhold_secret_items([pair[1]], gaps):
                kept.append(pair)
        return kept

    # -- the search itself ----------------------------------------------------

    def search(self, context: SearchContext) -> RetrievalResult:
        """Retrieve evidence within the deadline, fencing private requests before provider work."""
        if not isinstance(context, SearchContext):
            raise ContractError("INPUT_INVALID", "search_context")
        limits = effective_limits(context)
        # A historical or as-of read is left as it was: the time a question names is read for a recall of what holds
        # now, and no channel searches it or weighs by it otherwise.
        reads_time = context.mode not in {"history", "as_of"}
        time = query_time(context.query, now=context.now, zone=context.zone) if reads_time else None
        started = self.clock.monotonic()
        deadline = context.deadline
        outer = current_request_deadline()
        if outer is not None:
            deadline = min(deadline, started + outer.remaining())
        remaining = deadline - started
        reserve = release_reserve_seconds(limits.max_items, remaining_seconds=remaining)
        working = replace(context, limits=limits, time=time, deadline=deadline - reserve)
        timings = RecallTimings(
            self.clock.monotonic,
            dict.fromkeys(("prefetch", "collect", "hydrate", "followup", "relation", "select"), 0.0),
        )
        with (
            timings.measure("retrieval"),
            using_request_deadline(self._deadline(working)),
            self._using_effective_gatekeeper(),
        ):
            result = self._search(working, timings, release_deadline=deadline)
        return replace(result, diagnostics=timings.snapshot(), release_deadline=deadline)

    def _search(self, working: SearchContext, timings: RecallTimings, *, release_deadline: float) -> RetrievalResult:
        """Read optional channels within the reserved retrieval window."""
        if self._remaining(working) <= 0:
            return _empty_result(working, "deadline_exceeded")
        gaps: list[str] = []
        try:
            with self.storage.read(
                working.trusted_context, remaining_seconds=max(self._remaining(working), 0.001)
            ) as tx:
                mode, private_marker = private.recall_state(tx, working.trusted_context, self._policy_now())
                if mode == "full":
                    return _empty_result(working, "private_mode:full")
                working = replace(working, current_source_refs=current_prompt_refs(tx, working.current_source_refs))
                snapshot(tx, working)
                epoch = self.storage_reader.epoch(tx)
                route = self._automatic_route(tx, working)
                relation = _RelationPass()
                joined = []
                if route == "current_task_only":
                    task = current_task_candidate(tx, working, self.storage_reader, self.clock, project_only=True)
                    if task is None:
                        empty = _empty_result(working, "auto_recall_skipped:unanchored_followup")
                        return replace(empty, unmet_needs=unmet_needs(working.query, ()))
                    hydrated, seed_count = [(replace(task[0], source="relation"), task[1])], 1
                elif route is not None:
                    return _empty_result(working, f"auto_recall_skipped:{route}")
                else:
                    hydrated, seed_count, working = self._collect_hydrated(
                        tx,
                        working,
                        gaps,
                        timings=timings,
                        release_deadline=release_deadline,
                        relation=relation,
                        joined=joined,
                    )
                include_background = route != "current_task_only"
                with timings.measure("select"):
                    prepared = self._select(
                        tx, working, hydrated, gaps, relation_parents=relation.parents, joined=tuple(joined)
                    )
                    selection = (
                        self._finish_selection(
                            working, prepared, gaps, None, tx=tx, include_background=include_background
                        )
                        if prepared.request is None
                        else None
                    )
                withheld = note_superseded_evidence(tx, gaps)
            if selection is None:
                with timings.measure("select"):
                    verdict = self._evaluate_gatekeeper(
                        working, prepared, private_marker, release_deadline=release_deadline
                    )
                    selection = self._finish_selection(
                        working, prepared, gaps, verdict, include_background=include_background
                    )
            note_gatekeeper_trace(selection.gatekeeper_backend, decided_empty=selection.gate_decided_empty)
            return replace(
                self._result(
                    working, epoch, selection, gaps, seed_count, len(hydrated), self._admission_query(working)
                ),
                overflow_candidates=selection.overflow,
                overflow_policy_revision=private_marker if selection.overflow else None,
                withheld_evidence=tuple(sorted(withheld)),
            )
        except ContractError as exc:
            gap = f"sqlite_unavailable:{exc.code}"
            if exc.code == "DEADLINE_EXCEEDED":
                gap = "deadline_exceeded"
            elif exc.code == "ACCESS_DENIED" and exc.field in {"private_mode", "gatekeeper_evidence"}:
                gap = "private_mode:full" if exc.field == "private_mode" else "gatekeeper_evidence_withheld"
            return _empty_result(working, gap)
        except Exception as exc:  # noqa: BLE001 - an unavailable read port cannot release unverified evidence.
            return _empty_result(working, f"sqlite_unavailable:{type(exc).__name__}")

    def _policy_now(self) -> str:
        utc_now = getattr(self.clock, "utc_now", None)
        return utc_timestamp(utc_now() if utc_now is not None else datetime.now(UTC).isoformat())

    def _automatic_route(self, tx, working: SearchContext) -> str | None:
        if not working.automatic_injection or working.focus_refs:
            return None
        return automatic_recall_route(
            working.query,
            tx=tx,
            context=working.trusted_context,
            current_source_refs=working.current_source_refs,
            deadline=working.deadline,
            clock=self.clock,
        )

    def _relation_context(self, working: SearchContext) -> SearchContext:
        """Bound optional relation expansion so an active gatekeeper retains selection headroom."""
        if self._effective_gatekeeper is None or working.mode not in {"auto", "current"}:
            return working
        remaining = self._remaining(working)
        if remaining <= 0.35:
            return replace(working, deadline=self.clock.monotonic())
        select_reserve = min(1.50, max(1.15, remaining * 0.65)) if remaining >= 1.70 else min(1.20, remaining * 0.65)
        max_relation = 0.55 if working.automatic_injection else 1.10
        relation_budget = min(max_relation, max(0.08, remaining - select_reserve))
        return replace(working, deadline=min(working.deadline, self.clock.monotonic() + relation_budget))

    def _collect_hydrated(self, tx, working, gaps, *, timings, release_deadline, relation, joined):
        """Collect, hydrate and expand candidates in the retrieval snapshot."""
        with timings.measure("prefetch"):
            prefetched = self._prefetch_query(working)
        working = self._scoped(tx, working, gaps)
        aside = _Aside(
            defer_already_injected=working.automatic_injection
            and bool(identifier_variants(hard_identifiers(working.query)))
        )
        hydrated, seed_count, working = self._collect_rounds(
            tx, working, gaps, prefetched=prefetched, aside=aside, timings=timings, release_deadline=release_deadline
        )
        self._collect_requested_reply(tx, working, hydrated, gaps)
        self._collect_dated_window(tx, working, hydrated, gaps)
        if (
            len(meaningful_query_terms(working.query)) < ECHO_TURN_MIN_TERMS
            or not _query_is_anchored(tx, working.query, remaining=self._remaining(working))
            or (
                working.automatic_injection
                and not hydrated
                and not ends_asking(working.query)
                and not asks_without_answering(working.query)
            )
        ):
            aside.echoes.clear()
        relation_working = self._relation_context(working)
        relation_gaps: list[str] = []
        with timings.measure("relation"):
            self._hydrate_related(
                tx,
                working,
                hydrated,
                relation_gaps,
                aside=aside,
                expand_context=relation_working,
                relation=relation,
            )
            left = working.limits.relation_objects - relation.inspected
            joined.extend(
                self._join_sparse_evidence(tx, relation_working, hydrated, relation_gaps, remaining_objects=left)
            )
        for gap in relation_gaps:
            gaps.append(
                "relation_bound_reached"
                if gap.startswith("deadline_exceeded") and self._remaining(working) > 0
                else gap
            )
        return hydrated, seed_count, working

    def _collect_requested_reply(self, tx, working, hydrated, gaps):
        """When attribution was requested, admit a matching public assistant reply for review."""
        if (
            not _asks_for_assistant(working.query)
            or working.scope is not None
            or working.time is not None
            or any(_assistant_reply(obj) and not _is_ack_stub(obj.content) for _, obj in hydrated)
            or not isinstance(self.storage_reader, RetrievalStorage)
        ):
            return
        slots = MAX_AUTO_NEIGHBORS_PER_SEED * 2
        candidates = self._lexical_before_cutoff(
            tx, working, gaps, "deadline_exceeded_attribution", limit=min(working.limits.candidate_pool, slots * 4)
        )
        for candidate in candidates:
            if self._hydration_expired(working, gaps, "deadline_exceeded_attribution"):
                return
            obj = self._hydrate_admit(tx, candidate, working)
            if obj is not None and _assistant_reply(obj) and not _is_ack_stub(obj.content):
                score = rrf_score((candidate.rank,), k=self.policy.rrf_k)
                hydrated.append((replace(candidate, fusion_score=score), obj))
                slots -= 1
                if not slots:
                    return

    def _collect_dated_window(self, tx, working, hydrated, gaps):
        """Admit direct user turns from a narrow named time window when lexical search missed paraphrases."""
        gatekeeper = self._effective_gatekeeper
        if (
            working.time is None
            or working.scope is not None
            or gatekeeper is None
            or getattr(gatekeeper, "is_off", False) is True
            or not isinstance(self.storage_reader, RetrievalStorage)
        ):
            return
        windows = tuple((utc_timestamp(start), utc_timestamp(end)) for start, end in working.time.windows)
        if any(
            obj.kind == "event" and obj.origin in _DIRECT_EVENT_ORIGINS and _said_within(obj, windows)
            for _, obj in hydrated
        ):
            return
        if self._hydration_expired(working, gaps, "deadline_exceeded_dated"):
            return
        try:
            with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                candidates = self.storage_reader.dated_window(tx, working, limit=8)
        except sqlite3.OperationalError as exc:
            if not candidate_sql_interrupted(exc):
                raise
            gaps.append("deadline_exceeded_dated")
            return
        seen = {cand.key for cand, _ in hydrated}
        for candidate in candidates:
            if self._hydration_expired(working, gaps, "deadline_exceeded_dated"):
                return
            if candidate.key in seen:
                continue
            obj = self._hydrate_admit(tx, candidate, working)
            if obj is not None:
                score = rrf_score((candidate.rank,), k=self.policy.rrf_k)
                hydrated.append((replace(candidate, fusion_score=score), obj))
                seen.add(candidate.key)

    def _hydration_expired(self, working, gaps, gap) -> bool:
        if self._remaining(working) > 0:
            return False
        if gap not in gaps:
            gaps.append(gap)
        return True

    def _lexical_before_cutoff(self, tx, working, gaps, gap, *, limit, among=None):
        """Keep the SQL deadline and the caller's following hydration deadline aligned."""
        if self._hydration_expired(working, gaps, gap):
            return ()
        try:
            with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                return self.storage_reader.lexical(tx, working, limit=limit, among=among)
        except sqlite3.OperationalError as exc:
            if not candidate_sql_interrupted(exc):
                raise
            gaps.append(gap)
            return ()

    def _collect_join_seeds(
        self, hydrated, question: str, q_stems: set[str], *, compositional: bool, sparse: bool, sources, evidence
    ) -> list[tuple[CandidateRef, RetrievedObject]]:
        """Collect and prioritize Hop-1 anchor seeds for multi-hop join expansion."""
        raw_seeds = [
            (cand, obj)
            for cand, _ in hydrated[: (len(hydrated) if sparse else 16)]
            if (obj := evidence(cand)) and join_anchor(obj.content, question)
        ]
        if compositional:
            seed_keys = {cand.key for cand, _ in raw_seeds}
            for name in primary_question_names(question)[:3]:
                name_terms = frozenset(lexical_terms(name))
                if not name_terms:
                    continue
                for cand in sources(name, name_terms, per_hop_limit=8):
                    if cand.key not in seed_keys and (obj := evidence(cand)) and join_anchor(obj.content, question):
                        raw_seeds.append((cand, obj))
                        seed_keys.add(cand.key)
            raw_seeds = _dedup_latest_slot_events(raw_seeds)
            raw_seeds.sort(
                key=lambda pair: (
                    len(q_stems.intersection(_text_semantic_stems(pair[1].content))),
                    round(pair[0].fusion_score, 3),
                    ts if (ts := _event_occurred_epoch(pair[1])) is not None else float("-inf"),
                ),
                reverse=True,
            )
        elif not raw_seeds:
            raw_seeds = [
                (cand, obj)
                for cand in sources(question)
                if (obj := evidence(cand)) and join_anchor(obj.content, question)
            ]
        return raw_seeds

    def _expand_join_chain(
        self,
        working,
        gaps,
        seed_pair: tuple[CandidateRef, RetrievedObject],
        env: _JoinEnv,
    ) -> tuple[list[tuple[CandidateRef, RetrievedObject]], list[list[tuple[CandidateRef, RetrievedObject]]], bool]:
        """Walk one seed up to ``env.max_hops`` via literal entity bridges, keeping alternate terminal slots."""
        _seed, statement = seed_pair
        uncovered = env.q_stems - env.q_stems.intersection(_text_semantic_stems(statement.content))
        if env.compositional and not uncovered:
            return [], [], False
        chain = [seed_pair]
        alt_chains: list[list[tuple[CandidateRef, RetrievedObject]]] = []
        used_slots = {s for s in (statement_slot_key(statement.content),) if s is not None}
        any_hop_covered = False
        for _ in range(env.max_hops):
            if self._hydration_expired(working, gaps, "deadline_exceeded_join"):
                return (chain if len(chain) >= 2 else []), alt_chains, True
            if env.compositional and not uncovered:
                break
            _, previous = chain[-1]
            prior_text = " ".join((env.question, *(obj.content for _, obj in chain[:-1])))
            bridges = bridge_entities(previous.content, prior_text)
            terms = join_terms(previous.content, prior_text)
            if not terms:
                break
            hop_cands = _fetch_join_hop_candidates(
                env.known, previous.content, bridges, terms, uncovered, env.raw_asked, env.sources, sparse=env.sparse
            )
            matched_hops = _filter_join_hops(
                hop_cands, previous.content, prior_text, used_slots, {cand.key for cand, _ in chain}, env.evidence
            )
            if not matched_hops:
                break
            if env.compositional:
                matched_hops = _rank_compositional_hops(matched_hops, uncovered, bridges)
                _collect_alt_terminal_chains(chain, matched_hops, uncovered, alt_chains)
            bridge = matched_hops[0]
            hop_hits = uncovered.intersection(_text_semantic_stems(bridge[1].content))
            if env.compositional and len(chain) >= 3 and any_hop_covered and not hop_hits:
                break
            chain.append(bridge)
            if (hop_slot := statement_slot_key(bridge[1].content)) is not None:
                used_slots.add(hop_slot)
            if hop_hits:
                any_hop_covered = True
                uncovered = uncovered - hop_hits
        return chain, alt_chains, False

    def _join_sparse_evidence(self, tx, working, hydrated, gaps, *, remaining_objects):
        """Find bounded multi-hop chains of original assertions across sparse or dense stores."""
        if (
            not working.automatic_injection
            or working.time is not None
            or working.scope is not None
            or not (ends_asking(working.query) or asks_without_answering(working.query))
            or not hydrated
            or working.limits.max_items < 2
            or working.focus_refs
            or working.limits.relation_hops == 0
            or remaining_objects < 2
            or not isinstance(self.storage_reader, RetrievalStorage)
        ):
            return ()
        question = self._admission_query(working)
        compositional = asks_compositional_chain(question)
        sparse = not compositional and len(hydrated) <= 6
        if not _ranks_current_values(working) or (not compositional and not sparse):
            return ()
        q_stems = _question_semantic_stems(question)
        known = {cand.key: (cand, obj) for cand, obj in hydrated}
        budget = min(8, remaining_objects) if sparse else min(80, remaining_objects * 4)

        def sources(query, terms=None, *, per_hop_limit: int = 4):
            nonlocal budget
            if budget <= 0 or self._remaining(working) <= _SPARSE_JOIN_FALLBACK_RESERVE_SECONDS:
                return ()
            found = self._lexical_before_cutoff(
                tx,
                replace(working, query=query),
                gaps,
                "deadline_exceeded_join",
                limit=min(budget, per_hop_limit),
                among=terms,
            )
            budget -= len(found)
            return found

        def evidence(cand):
            if self._hydration_expired(working, gaps, "deadline_exceeded_join"):
                return None
            pair = known.get(cand.key)
            obj = pair[1] if pair is not None else self._hydrate_admit(tx, cand, working)
            return obj if _joinable_event(cand, obj, working) else None

        raw_seeds = self._collect_join_seeds(
            hydrated, question, q_stems, compositional=compositional, sparse=sparse, sources=sources, evidence=evidence
        )
        if not raw_seeds:
            return ()
        max_hops = (
            3
            if (compositional and working.limits.max_items >= 4 and working.limits.relation_hops >= 2)
            else working.limits.relation_hops
        )
        env = _JoinEnv(
            question=question,
            q_stems=q_stems,
            raw_asked=tuple(asked_terms(question) or meaningful_query_terms(question)),
            known=known,
            sources=sources,
            evidence=evidence,
            compositional=compositional,
            sparse=sparse,
            max_hops=max_hops,
        )
        chains: list[tuple[tuple[str, str, int], ...]] = []
        for seed, statement in raw_seeds[: (MAX_AUTO_NEIGHBORS_PER_SEED if sparse else 3)]:
            chain, alt_chains, expired = self._expand_join_chain(working, gaps, (seed, statement), env)
            if len(chain) >= 2:
                _register_join_chains(
                    chains,
                    chain,
                    alt_chains,
                    seed=seed,
                    hydrated=hydrated,
                    rrf_k=self.policy.rrf_k,
                    env=env,
                )
            if expired:
                return tuple(chains)
        return tuple(chains)

    @staticmethod
    def _scoped(tx, working: SearchContext, gaps: list[str]) -> SearchContext:
        """The context with the days and entries its question names (``recall_scope``) when it names a day and asks
        only what was said or done then; any other question has no scope.

        Reading the scope never fails a recall: a question it cannot read is recalled as if it named no day, and the
        gap says so.  A prompt grown past the search's length by normalisation would empty the whole recall.
        """
        scope = None
        try:
            from .summary_storage import previous_conversation_scope

            if query_scope(working.query, now=working.now, zone=working.zone, entries={}) is not None:
                entries = getattr(getattr(tx, "registry", None), "entries", None)
                names = (
                    {entry_id: str(value.get("name") or entry_id) for entry_id, value in entries().items()}
                    if callable(entries)
                    else {}
                )
                scope = query_scope(working.query, now=working.now, zone=working.zone, entries=names)
                if scope is not None and not asks_what_was_said(scope.rest):
                    scope = None
            if scope is None:
                scope = previous_conversation_scope(tx, working.query, now=working.now)
        except Exception as exc:  # noqa: BLE001 - a failed optional scope lookup leaves the original query intact.
            gaps.append(f"scope_unreadable:{type(exc).__name__}")
            scope = None
        return working if working.scope == scope else replace(working, scope=scope)

    def _collect_rounds(
        self,
        tx,
        working: SearchContext,
        gaps: list[str],
        *,
        prefetched=None,
        aside: _Aside | None = None,
        timings: RecallTimings,
        release_deadline: float,
    ) -> tuple[list[tuple[CandidateRef, RetrievedObject]], int, SearchContext]:
        """The first round plus at most one directed follow-up for an open need; what hydration sets aside on the
        way goes to ``aside``."""
        hydrated: list[tuple[CandidateRef, RetrievedObject]] = []
        seen: set[tuple[str, str, int]] = set()
        seed_count = 0
        max_rounds = min(2, 1 + working.limits.followups)
        budget = ChannelBudget(working.limits)
        follow_query: str | None = None
        for round_index in range(max_rounds):
            if self._remaining(working) <= 0:
                gaps.append("deadline_exceeded_followup" if round_index else "deadline_exceeded")
                break
            # The day and the time a question names are read once: a follow-up asks for something else.
            round_context = replace(working, query=follow_query, scope=None, time=None) if follow_query else working
            budget.hold(max_rounds - round_index - 1)
            # Collection leaves one hydration pass and, when an automatic gatekeeper is active,
            # explicit scoring headroom before retrieval stops.
            remaining_work = self._remaining(working)
            hydration = (
                min(remaining_work * 0.25, 0.5)
                if remaining_work >= 1.0
                else min(remaining_work / 2, release_reserve_seconds(working.limits.max_items) / 4)
            )
            gate_active = (
                working.automatic_injection
                and self._effective_gatekeeper is not None
                and getattr(self._effective_gatekeeper, "is_off", False) is not True
            )
            gate_reserve = min(remaining_work * 0.32, 1.35) if gate_active and remaining_work >= 1.8 else 0.0
            collecting = replace(round_context, deadline=round_context.deadline - hydration - gate_reserve)
            attempted: set[tuple[str, str, int]] = set()

            def hydrate_ready(
                candidates,
                *,
                attempted=attempted,
                round_context=round_context,
                original_query=working.query,
            ):
                fresh = tuple(candidate for candidate in candidates if candidate.key not in attempted)
                if not fresh:
                    return
                with timings.measure("hydrate"):
                    self._hydrate_all(
                        tx,
                        hydrated,
                        fresh,
                        round_context,
                        gaps,
                        original_query=original_query,
                        aside=aside,
                        attempted=attempted,
                    )
                cutoff = self._release_cutoff(round_context, release_deadline, timings, hydrated)
                return cutoff

            prior_hydration = timings.stages["hydrate"]
            with (
                timings.measure("collect"),
                using_request_deadline(self._deadline(collecting)),
            ):
                seeds = self._collect(
                    tx, collecting, gaps, seen=seen, budget=budget, prefetched=prefetched, on_ready=hydrate_ready
                )
            timings.stages["collect"] -= timings.stages["hydrate"] - prior_hydration
            seed_count += len(seeds)
            seen.update(candidate.key for candidate in seeds)
            if not hydrated and seeds and self._remaining(round_context) <= 0:
                # When GIL contention or a slow channel pushes past the retrieval cutoff, spend at most half of
                # the remaining release reserve to hydrate the top already-collected seeds rather than returning 0.
                reserve_left = release_deadline - self.clock.monotonic()
                if reserve_left > 0.002:
                    salvage = replace(round_context, deadline=self.clock.monotonic() + reserve_left / 2)
                    hydrate_ready(seeds[: working.limits.max_items], round_context=salvage)
                else:
                    hydrate_ready(seeds)
            else:
                hydrate_ready(seeds)
            # Optional signals can improve a ready candidate's fused rank.
            # Refresh its rank without repeating hydration or echo side effects.
            # A ready candidate this round hydrated early that the final qualification dropped leaves with it.
            fused = {candidate.key: candidate for candidate in seeds}
            hydrated[:] = [
                (fused.get(candidate.key, candidate), obj)
                for candidate, obj in hydrated
                if candidate.key in fused or candidate.key not in attempted
            ]
            cutoff = self._release_cutoff(working, release_deadline, timings, hydrated)
            working = replace(working, deadline=cutoff)
            if round_index + 1 >= max_rounds:
                break
            follow_query = self._followup_query(tx, working, hydrated, gaps, timings)
            if follow_query is None:
                break
        return hydrated, seed_count, working

    def _release_cutoff(self, context, deadline, timings, hydrated) -> float:
        """Keep two fresh reads of the ready prefix before further optional work."""
        reserve = release_reserve_seconds(
            context.limits.max_items,
            remaining_seconds=deadline - self.clock.monotonic(),
            hydration_seconds=timings.stages["hydrate"] / 1000,
            hydrated_count=len(hydrated),
        )
        return deadline - reserve

    def _followup_query(self, tx, working, hydrated, gaps, timings) -> str | None:
        """Plan the next query and admit a grounded task only while retrieval has time."""
        items = tuple(obj for _candidate, obj in hydrated)
        needs = unmet_needs(working.query, items)
        if self._remaining(working) <= 0:
            if needs:
                gaps.append("deadline_exceeded_followup")
            return None
        with timings.measure("followup"):
            if not needs:
                # A date in one question does not describe the other question in the same prompt.
                parts = re.split(r"[?？]", working.query, maxsplit=1)
                if len(parts) == 2 and ends_asking(parts[1]):
                    tail = parts[1].strip()
                    for obj in items:
                        matches = _matched_statement_terms(tail, obj)
                        if query_is_specific(tail, matched_terms=len(matches), matched_query_terms=matches):
                            return None
                    return tail
                return None
            query = directed_followup_query(working, needs, items)
        if query is not None and "resume_state" in needs:
            task = current_task_candidate(tx, working, self.storage_reader, self.clock)
            if task is not None and task[0].key not in {candidate.key for candidate, _obj in hydrated}:
                hydrated.append((replace(task[0], source="relation", lexical_score=1.0), task[1]))
        return query

    def _hydrate_related(
        self,
        tx,
        working: SearchContext,
        hydrated: list[tuple[CandidateRef, RetrievedObject]],
        gaps: list[str],
        *,
        aside: _Aside | None = None,
        expand_context: SearchContext | None = None,
        relation: _RelationPass | None = None,
    ) -> frozenset[tuple[str, str, int]]:
        echoes: tuple[CandidateRef, ...] = () if aside is None else tuple(aside.echoes)
        held: tuple[CandidateRef, ...] = () if aside is None else tuple(aside.held)
        turn_prompts: tuple[tuple[CandidateRef, RetrievedObject], ...] = (
            () if aside is None else tuple(aside.turn_prompts.values())
        )
        # What the asking model holds is a seed as well, and never delivered (``_hydrate_admit``).
        all_seeds = (*(candidate for candidate, _obj in hydrated), *held)
        known = {candidate.key for candidate in (*all_seeds, *echoes)}
        if working.automatic_injection:
            seeds = select_auto_expansion_seeds(hydrated, held, working)
        else:
            seeds = all_seeds
        hop_context = working if expand_context is None else expand_context
        with using_request_deadline(self._deadline(hop_context)):
            expanded = [
                candidate
                for candidate in self._expand(
                    tx,
                    hop_context,
                    seeds,
                    gaps,
                    echoes=echoes,
                    held_keys=frozenset(item.key for item in held),
                    extra_seen=frozenset(known),
                    relation=relation,
                )
                if candidate.key not in known
            ]
        # Neighbors discovered before hop_context expired are already cached in tx; materialize them and
        # finish turn pairing within a short tail cap without starving selection/gatekeeper headroom.
        tail_context = working
        has_sub_cap = expand_context is not None and expand_context.deadline < working.deadline
        if has_sub_cap and expand_context is not None and self._remaining(working) > 0.25:
            tail_budget = min(0.15, max(0.04, self._remaining(working) * 0.15))
            tail_deadline = min(working.deadline, max(expand_context.deadline, self.clock.monotonic() + tail_budget))
            tail_context = replace(working, deadline=tail_deadline)
        with using_request_deadline(self._deadline(tail_context)):
            self._hydrate_all(tx, hydrated, expanded, tail_context, gaps)
            raised = self._raise_echo_turn(tx, tail_context, hydrated, echoes, gaps)
            self._resolve_turn_pairs(tx, tail_context, hydrated, gaps, aside_prompts=turn_prompts if hydrated else ())
        return raised

    def _visible_turn_reply(
        self,
        tx,
        working: SearchContext,
        seed: CandidateRef,
        gaps: list[str],
        *,
        resolve,
        policy_now: str,
        until: str | None,
    ) -> tuple[CandidateRef | None, bool]:
        """Resolve one turn's reply within the shared deadline and live visibility checks."""
        prompt_ref = f"{seed.ref}@{seed.revision}"
        if prompt_ref in working.current_source_refs or not visible_evidence(
            tx, ((seed.ref, seed.revision),), now=policy_now
        ):
            return None, False
        try:
            with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                reply = resolve(tx, seed, now=until)
        except sqlite3.OperationalError as exc:
            if not candidate_sql_interrupted(exc):
                raise
            gaps.append("deadline_exceeded_relation")
            return None, True
        if not isinstance(reply, CandidateRef):
            return None, False
        reply_ref = f"{reply.ref}@{reply.revision}"
        if reply_ref in working.current_source_refs or not visible_evidence(
            tx, ((reply.ref, reply.revision),), now=policy_now
        ):
            return None, False
        return reply, False

    def _resolve_turn_pairs(
        self,
        tx,
        working: SearchContext,
        hydrated: list[tuple[CandidateRef, RetrievedObject]],
        gaps: list[str],
        *,
        aside_prompts: tuple[tuple[CandidateRef, RetrievedObject], ...] = (),
    ) -> None:
        """Transfer an admitted prompt's search signals to its own turn's conclusion."""
        resolve = getattr(self.storage_reader, "turn_resolution_reply", None)
        if (
            not callable(resolve)
            or working.mode != "auto"
            or working.scope is not None
            or working.time is not None
            or asks_what_was_said(working.query)
        ):
            return
        seeds: list[tuple[int | None, CandidateRef, RetrievedObject]] = []
        seeds.extend(
            sorted(
                (
                    (index, candidate, obj)
                    for index, (candidate, obj) in enumerate(hydrated)
                    if candidate.kind == "event"
                    and candidate.source != "exact_ref"
                    and obj.origin == "human_direct"
                    and _seeks_turn_reply(obj.content)
                ),
                key=lambda seed: -seed[1].fusion_score,
            )
        )
        seeds.extend(
            (None, seed, prompt)
            for seed, prompt in sorted(
                aside_prompts,
                key=lambda item: (-item[0].fusion_score, item[0].key),
            )
        )
        positions = {candidate.key: index for index, (candidate, _) in enumerate(hydrated)}
        until = min(working.now, working.as_of) if working.as_of is not None else working.now
        policy_now = self._policy_now()
        for index, seed, prompt in seeds:
            if self._remaining(working) <= 0:
                gaps.append("deadline_exceeded_relation")
                break
            reply, expired = self._visible_turn_reply(
                tx, working, seed, gaps, resolve=resolve, policy_now=policy_now, until=until
            )
            if expired:
                break
            if reply is None:
                continue
            reply_ref = f"{reply.ref}@{reply.revision}"
            reply_index = positions.get(reply.key)
            if index is None and (
                reply_index is None
                or "turn_prompt" in dict(hydrated[reply_index][1].metadata)
                or not withhold_secret_items([(seed, prompt)], gaps, content=lambda pair: pair[1])
            ):
                continue
            existing, previous = hydrated[reply_index] if reply_index is not None else (reply, None)
            admitted = self._hydrate_admit(tx, existing, working)
            if admitted is None or _in_context(tx, admitted, working):
                continue
            answer = previous if previous is not None else admitted
            # Same-content duplicate openers can share a conclusion. Keep the strongest
            # prompt text and its own exact revision together in the gatekeeper view.
            snippet = dict(answer.metadata).get("turn_prompt")
            if snippet is None:
                snippet = _turn_prompt_snippet(prompt.content)
                if not snippet:
                    continue
                answer = replace(
                    answer,
                    metadata=(
                        *answer.metadata,
                        ("turn_prompt", snippet),
                        ("turn_prompt_ref", f"{seed.ref}@{seed.revision}"),
                    ),
                )
            if index is None:
                hydrated[positions[reply.key]] = (existing, answer)
                continue
            pair = (_inherit_turn_signals(existing, seed, in_pool=reply_index is not None), answer)
            if reply_index is None:
                positions[reply.key] = len(hydrated)
                hydrated.append(pair)
            else:
                hydrated[reply_index] = pair
            # Only bare prompts yield their packet slot to the paired conclusion; a user's
            # own factual assertion or correction remains an independent candidate.
            terms = seed.matched_query_terms or lexical_terms(prompt.content)
            if _is_bare_prompt(prompt.content) and (
                asks_without_answering(prompt.content) or (terms and set(terms).issubset(lexical_terms(answer.content)))
            ):
                current_seed, current_prompt = hydrated[index]
                hydrated[index] = (
                    replace(current_seed, fusion_score=current_seed.fusion_score * 0.35),
                    replace(current_prompt, metadata=(*current_prompt.metadata, ("turn_resolution_ref", reply_ref))),
                )
        self._resolve_dialogue_turn_pairs(tx, working, hydrated, positions, policy_now, gaps, until=until)

    def _resolve_dialogue_turn_pairs(
        self,
        tx,
        working: SearchContext,
        hydrated: list[tuple[CandidateRef, RetrievedObject]],
        positions: dict[tuple[str, str, int], int],
        policy_now: str,
        gaps: list[str],
        *,
        until: str | None = None,
    ) -> None:
        """Pair speaker-attributed dialogue questions with the other speaker's immediate reply."""
        resolve_dialogue = getattr(self.storage_reader, "following_dialogue_reply", None)
        if not callable(resolve_dialogue):
            return
        query_names = tuple(
            unicodedata.normalize("NFKC", name).casefold() for name in primary_question_names(working.query)
        )
        query_stems = _stemmed_terms(meaningful_query_terms(working.query))
        dialogue_seeds = sorted(
            (
                (index, candidate, obj)
                for index, (candidate, obj) in enumerate(hydrated)
                if candidate.kind == "event"
                and candidate.source != "exact_ref"
                and obj.origin == "external_document"
                and bool(_dialogue_speaker_name(obj.content))
                and ("?" in obj.content or "？" in obj.content)
            ),
            key=lambda seed: -seed[1].fusion_score,
        )[:16]
        for index, seed, prompt in dialogue_seeds:
            if self._remaining(working) <= 0:
                gaps.append("deadline_exceeded_relation")
                break
            prompt_speaker = _dialogue_speaker_name(prompt.content)
            if len(query_names) == 1 and prompt_speaker == query_names[0]:
                continue
            snippet = _dialogue_question_snippet(prompt.content, query_stems)
            if not snippet:
                continue
            reply, expired = self._visible_turn_reply(
                tx, working, seed, gaps, resolve=resolve_dialogue, policy_now=policy_now, until=until
            )
            if expired:
                break
            if reply is None:
                continue
            reply_ref = f"{reply.ref}@{reply.revision}"
            reply_index = positions.get(reply.key)
            existing, previous = hydrated[reply_index] if reply_index is not None else (reply, None)
            admitted = self._hydrate_admit(tx, existing, working)
            if admitted is None or _in_context(tx, admitted, working) or _is_bare_prompt_event(admitted):
                continue
            answer = previous if previous is not None else admitted
            reply_speaker = _dialogue_speaker_name(answer.content)
            if (
                not reply_speaker
                or (len(query_names) == 1 and reply_speaker != query_names[0])
                or _is_ack_stub(_spoken_body(answer.content))
            ):
                continue
            if "turn_prompt" not in dict(answer.metadata):
                answer = replace(
                    answer,
                    metadata=(
                        *answer.metadata,
                        ("turn_prompt", snippet),
                        ("turn_prompt_ref", f"{seed.ref}@{seed.revision}"),
                    ),
                )
            pair = (_inherit_turn_signals(existing, seed, in_pool=reply_index is not None), answer)
            if reply_index is None:
                positions[reply.key] = len(hydrated)
                hydrated.append(pair)
            else:
                hydrated[reply_index] = pair
            if _is_bare_prompt_event(prompt):
                current_seed, current_prompt = hydrated[index]
                hydrated[index] = (
                    replace(current_seed, fusion_score=current_seed.fusion_score * 0.35),
                    replace(current_prompt, metadata=(*current_prompt.metadata, ("turn_resolution_ref", reply_ref))),
                )

    def _raise_echo_turn(
        self,
        tx,
        working: SearchContext,
        hydrated: list[tuple[CandidateRef, RetrievedObject]],
        echoes: tuple[CandidateRef, ...],
        gaps: list[str],
    ) -> frozenset[tuple[str, str, int]]:
        """What the same question was told the last time it was asked goes before the best candidate of its time.

        Reached as any seed's turn is, at a first rank's fixed score, it would fall below every candidate two channels
        agree on: with vectors on, one person's questions asked again lost about 25 of 124 answers in a threshold sweep.
        Only the latest copy's turn is raised, so an answer that changed since is not raised beside the one that
        replaced it.  Of that turn at most half the packet is: the replies a channel ranked highest, which say what was
        asked, then the turn's last reply, which answers it, when the turn was read to its end.  An agent's turn opens
        with what it is about to do, and raising every reply would let an old turn's first messages fill the packet, as
        raising every reply a channel found would let its narration of the subject do; the last reply read of a turn cut
        by the window is narration too.  Raising only the best found reply lost 6 of the owner's 173 questions asked
        again with vectors on, where more replies are found and the answer is not always the best of them.  They go
        above the best candidate said up to that turn, the turn's other replies included, and not above what was said
        after it and ranks higher still, which may say the answer changed.  Kept below every such candidate outranking
        the best of the turn's time, the answer fell out of the packet for 5 of the owner's 173 questions asked again: a
        store keeps growing, and something said since matches most questions.
        """
        latest_turn = getattr(self.storage_reader, "latest_turn", None)
        if not echoes or not callable(latest_turn):
            return frozenset()
        if self._remaining(working) <= 0:
            gaps.append("deadline_exceeded_relation")
            return frozenset()
        read = latest_turn(tx, echoes, now=working.now)
        if read is None:
            return frozenset()
        opened, replies, ended = read
        at = {candidate.key: index for index, (candidate, _obj) in enumerate(hydrated)}
        found = [reply for reply in replies if reply.key in at and hydrated[at[reply.key]][0].source != "relation"]
        # At most half the packet: the replies a channel ranked highest, then the last reply of a whole turn.
        room = max(1, working.limits.max_items // 2)
        final = replies[-1] if ended else None
        by_score = [
            reply
            for reply in sorted(found, key=lambda reply: -hydrated[at[reply.key]][0].fusion_score)
            if final is None or reply.key != final.key
        ]
        raised = [*by_score[: room - (final is not None)], *([final] if final is not None else [])]
        # The turn's other replies are of its time, and stay below what is raised of it.
        of_turn, lifted = {reply.key for reply in replies}, {reply.key for reply in raised}
        others = [
            (candidate.fusion_score, candidate.key not in of_turn and _said_after(obj, opened))
            for candidate, obj in hydrated
            if candidate.key not in lifted
        ]
        best = max((score for score, after in others if not after), default=0.0)
        for index, reply in enumerate(raised):
            score = best + rrf_score((index + 2,), k=self.policy.rrf_k)
            if reply.key in at:
                candidate, obj = hydrated[at[reply.key]]
                if candidate.fusion_score < score:
                    hydrated[at[reply.key]] = (
                        replace(candidate, fusion_score=score),
                        replace(obj, metadata=(*obj.metadata, ("echo_turn_reply", "true"))),
                    )
            elif (
                f"{reply.ref}@{reply.revision}" not in working.current_source_refs
                and (obj := self._hydrate_admit(tx, reply, working)) is not None
                and not _is_ack_stub(obj.content)
            ):
                hydrated.append((replace(reply, fusion_score=score), obj))
        return frozenset(lifted)

    @staticmethod
    def _behind_replacements(
        ranked: list[tuple[CandidateRef, RetrievedObject]], working: SearchContext
    ) -> list[tuple[CandidateRef, RetrievedObject]]:
        """``ranked`` with each message whose values were all replaced (``retrieval_hydration.replacements``) moved
        right behind the first item that states what holds now in their place, where that ranked below it; messages
        moved behind one item keep the order they were ranked in, as does the rest, so a small packet keeps the
        highest-ranked of them.

        A claim's correction moves the claim's head and leaves the message that said the old value as it was, and
        that message often holds the question's words better than the one that changed it: ranked first, it is the
        answer a reader gives.  Only replaced messages move, and none is dropped: each still says what was said then,
        and a question about the old value still finds it.  A message the caller names by ref keeps its place first.
        A question that names a day or a time, or asks what held before (``recall_scope.asks_what_held_before``), is
        left as it is, since what was said or held then may be the value replaced since."""
        if not _ranks_current_values(working):
            return ranked
        place = {candidate.key: index for index, (candidate, _obj) in enumerate(ranked)}
        behind: dict[int, list[tuple[CandidateRef, RetrievedObject]]] = {}
        for index, (candidate, obj) in enumerate(ranked):
            first = min(
                (place[key] for key in replacements(obj) if key in place),
                default=index,
            )
            # What states a value that holds is never itself moved, so every message moved stays behind its item.
            if first > index and candidate.source != "exact_ref" and not replacements(ranked[first][1]):
                behind.setdefault(first, []).append((candidate, obj))
        moved = {pair[0].key for pairs in behind.values() for pair in pairs}
        return [
            pair
            for index, kept in enumerate(ranked)
            if kept[0].key not in moved
            for pair in (kept, *behind.get(index, ()))
        ]

    def _is_anchored_card(
        self,
        candidate: CandidateRef,
        obj: RetrievedObject,
        working: SearchContext,
        *,
        unique_episode: bool,
        focus_terms: set[str] | None = None,
    ) -> bool:
        """Recognize current structured evidence and explicitly requested, identifier-matched records."""
        if obj.temporal_status != "current":
            return False
        question = self._admission_query(working)
        if obj.kind == "event":
            # Multiple exact code identifiers can name a visible record.
            # A single identifier may name many unrelated messages about its project.
            codes = code_identifiers(question)
            return (
                obj.origin in {"human_direct", "assistant_visible"}
                and len(codes) >= 2
                and codes.issubset(code_identifiers(obj.content))
                and not asks_without_answering(obj.content)
            )
        if obj.kind in {"claim", "procedure"}:
            if (
                dict(obj.metadata).get("state") != "active"
                or obj.origin == "inductive_observation"
                or (obj.origin != "human_direct" and obj.basis not in {"direct_report", "observed"})
            ):
                return False
            q_ids = identifier_keys(question) | code_identifiers(question)
            matched = set(_matched_statement_terms(question, obj))
            if q_ids:
                text = statement_text(obj)
                return identifiers_compatible(question, text, numbered_urls=not working.focus_refs) and bool(
                    q_ids.intersection(identifier_keys(text) | code_identifiers(text))
                )
            q_terms = (
                focus_terms if focus_terms else (set(asked_terms(question)) or set(meaningful_query_terms(question)))
            )
            attr_terms = _entity_attribute_terms(question)
            if attr_terms:
                return _claim_matches_attribute(obj, matched, attr_terms)
            return bool(matched.intersection(q_terms)) if q_terms else False
        return (
            obj.kind == "episode"
            and unique_episode
            and not _says_only_its_state(obj.content)
            and bool(obj.evidence_refs)
            and _resumes(obj)
            and (
                asks_to_resume(working.query)
                or candidate.source == "background"
                or bool(_matched_statement_terms(question, obj))
            )
        )

    def _clue_fallback_partition(
        self,
        review_pool: list[tuple[CandidateRef, RetrievedObject]],
        working: SearchContext,
        fallback_full: frozenset[tuple[str, str, int]],
        same_session: frozenset[tuple[str, str, int]] = frozenset(),
        *,
        fallback_reason: str,
        elapsed_ms: int = 0,
        incompatible: frozenset[tuple[str, str, int]] = frozenset(),
    ) -> tuple[
        list[tuple[CandidateRef, RetrievedObject]],
        frozenset[tuple[str, str, int]],
        bool,
        str,
    ]:
        """Keep explicit and same-session records on transient gate failure; emit clues only in model-free modes."""
        model_free = self._model_free_fallback(fallback_reason)
        kept_full: list[tuple[CandidateRef, RetrievedObject]] = []
        clues: list[tuple[CandidateRef, RetrievedObject]] = []
        for cand, obj in review_pool:
            explicit_or_local = _points_to(cand, working) or cand.key in same_session
            if not _points_to(cand, working) and cand.key in incompatible:
                continue
            if explicit_or_local or (model_free and cand.key in fallback_full):
                kept_full.append((cand, obj))
            elif model_free and len(clues) < MAX_FALLBACK_CLUES:
                clues.append((cand, obj))
            else:
                note_candidate(cand, "clue_cap" if model_free else "gatekeeper_unavailable", obj=obj)
        ordered = [*kept_full, *clues]
        if not self._effective_gatekeeper:
            ordered = _code_records_first(ordered, working)
        clue_keys = frozenset(cand.key for cand, _ in clues)
        note_gatekeeper(
            backend="clue_fallback",
            elapsed_ms=elapsed_ms,
            decided_empty=False,
            fallback_reason=fallback_reason,
            candidate_count=len(review_pool),
            kept_keys={cand.key for cand, _ in kept_full},
            clue_keys=clue_keys,
            candidate_notes=((), tuple((f"{c.kind}:{c.ref}@{c.revision}", "clue_directory") for c, _ in clues)),
        )
        return ordered, clue_keys, False, "clue_fallback"

    def _model_free_fallback(self, reason: str | None) -> bool:
        """A configured gate may relax admission only in its explicit model-free modes."""
        return self._effective_gatekeeper is None or reason in _MODEL_FREE_FALLBACK_REASONS

    def _build_gatekeeper_request(
        self,
        pool: list[tuple[CandidateRef, RetrievedObject]],
        working: SearchContext,
        anchored: frozenset[tuple[str, str, int]],
        joined: tuple[tuple[tuple[str, str, int], ...], ...],
        preference_topics: dict[tuple[str, str, int], str],
    ) -> GatekeeperRequest:
        clean_query = without_private(working.query)[0]
        clean_window = tuple(
            clean for turn in working.conversation_window if (clean := without_private(turn)[0].strip())
        )
        fallback_entry = working.trusted_context.entry_id or working.trusted_context.binding.agent_id
        assistant_question = _asks_for_assistant(clean_query)
        candidates = tuple(
            GatekeeperCandidate(
                index=idx,
                key=cand.key,
                kind=obj.kind,
                origin=obj.origin,
                temporal_status=obj.temporal_status,
                provenance=(
                    "[assistant_visible]"
                    if assistant_question and _assistant_reply(obj)
                    else neutral_provenance_header(obj, fallback_entry=fallback_entry)
                ),
                text_view=gatekeeper_text_view(
                    obj,
                    query=clean_query,
                    matched_terms=cand.matched_query_terms or (),
                ),
                is_anchored_claim=cand.key in anchored,
                preference_topic=preference_topics.get(cand.key, ""),
            )
            for idx, (cand, obj) in enumerate(pool)
        )
        indices = {cand.key: cand.index for cand in candidates}
        return GatekeeperRequest(
            query=clean_query,
            conversation_window=clean_window,
            candidates=candidates,
            automatic_injection=working.automatic_injection,
            allow_paid_llm=working.actor_context not in {"cron", "flush"},
            joined_evidence=tuple(
                tuple(indices[key] for key in chain) for chain in joined if all(key in indices for key in chain)
            ),
        )

    def _gatekeeper_budget(self, working: SearchContext) -> float:
        """Keep selection and the provider's outbound fence within the retrieval deadline."""
        remaining = self._remaining(working)
        if remaining >= 1.2:
            reserve_margin = min(0.40, max(0.25, remaining * 0.18))
        elif remaining > 0.5:
            reserve_margin = min(0.22, max(0.12, remaining * 0.20))
        else:
            reserve_margin = max(0.02, remaining * 0.15)
        return min(MAX_GATEKEEPER_BUDGET_SECONDS, remaining - reserve_margin)

    def _adaptive_review_limit(self, working: SearchContext) -> int:
        """Trim the automatic gatekeeper batch when remaining budget is too tight for 24 CPU ONNX pairs."""
        if not working.automatic_injection:
            return MAX_GATEKEEPER_CANDIDATES
        budget = self._gatekeeper_budget(working)
        if budget >= 1.6:
            return MAX_GATEKEEPER_CANDIDATES
        if budget >= 1.1:
            return 16
        if budget >= 0.65:
            return 12
        return 8

    def _evaluate_gatekeeper(
        self, working, prepared, private_marker, *, release_deadline: float | None = None
    ) -> GatekeeperVerdict:
        """Fence the prepared batch in short reads around the provider boundary."""
        gatekeeper = self._effective_gatekeeper
        request = prepared.request
        assert gatekeeper is not None and request is not None
        trusted = working.trusted_context
        refused = None

        def blocked() -> bool:
            nonlocal refused
            now = self._policy_now()
            fence_left = (
                release_deadline - self.clock.monotonic() if release_deadline is not None else self._remaining(working)
            )
            with self.storage.read(trusted, remaining_seconds=min(0.05, max(fence_left, 0.005))) as tx:
                if private.recall_state(tx, trusted, now, after=private_marker)[0] == "full":
                    refused = "private_mode"
                elif refused is None and (
                    not visible_evidence(tx, prepared.evidence_roots, now=now)
                    or any(not visible_query_object(tx, candidate.key) for candidate in request.candidates)
                ):
                    refused = "gatekeeper_evidence"
            return refused is not None

        if self._gatekeeper_budget(working) <= MIN_GATEKEEPER_BUDGET_SECONDS:
            return GatekeeperVerdict("clue_fallback", (), fallback_reason="budget_exhausted")
        started = self.clock.monotonic()
        try:
            with private.using_outbound_check(blocked):
                gate_budget = self._gatekeeper_budget(working)
                if gate_budget <= MIN_GATEKEEPER_BUDGET_SECONDS:
                    return GatekeeperVerdict("clue_fallback", (), fallback_reason="budget_exhausted")
                verdict = gatekeeper.evaluate(request, remaining_seconds=gate_budget)
        except (ContractError, TimeoutError, OSError, RuntimeError, ValueError, TypeError) as exc:
            if isinstance(exc, ContractError) and exc.code == "ACCESS_DENIED" and exc.field == "private_mode":
                raise ContractError("ACCESS_DENIED", refused or "private_mode") from exc
            verdict = GatekeeperVerdict("clue_fallback", (), fallback_reason=f"gatekeeper_error:{type(exc).__name__}")
        if blocked():
            # Providers may swallow a send refusal when falling back. It must
            # also invalidate the evidence prepared before that refusal.
            raise ContractError("ACCESS_DENIED", refused or "gatekeeper_evidence")
        backend = "off" if verdict.backend == "clue_fallback" and verdict.fallback_reason == "off" else verdict.backend
        elapsed = verdict.elapsed_ms or max(0, int((self.clock.monotonic() - started) * 1000))
        return replace(verdict, backend=backend, elapsed_ms=elapsed)

    def _apply_gatekeeper_explicit(
        self,
        pool: list[tuple[CandidateRef, RetrievedObject]],
        working: SearchContext,
        verdict: GatekeeperVerdict,
        same_session: frozenset[tuple[str, str, int]],
        in_window: frozenset[tuple[str, str, int]],
        *,
        review_limit: int = MAX_GATEKEEPER_CANDIDATES,
    ) -> tuple[
        list[tuple[CandidateRef, RetrievedObject]],
        frozenset[tuple[str, str, int]],
        bool,
        str | None,
    ]:
        review_pool = pool[:review_limit]
        tail = pool[review_limit:]
        by_key = {cand.key: (cand, obj) for cand, obj in review_pool}
        kept_list = [by_key[key] for key in verdict.kept_keys if key in by_key]
        kept_set = {cand.key for cand, _ in kept_list}
        reordered = [*kept_list, *(pair for pair in review_pool if pair[0].key not in kept_set), *tail]
        if verdict.scores:
            reordered = _rerank_pairs(
                reordered,
                verdict,
                same_session,
                scored_keys=by_key,
                assistant_question=_asks_for_assistant(working.query),
                personal_question=_personal_query(working, self._admission_query(working), allow_implicit=True),
                preserve_close=_ranks_current_values(working),
            )
        reordered = self._order_gate_evidence(reordered, pool, working, in_window)
        reviewed_keys = {cand.key for cand, _ in reordered if cand.key in by_key}
        note_gatekeeper(
            backend=verdict.backend,
            elapsed_ms=verdict.elapsed_ms,
            decided_empty=False,
            fallback_reason=verdict.fallback_reason,
            candidate_count=len(review_pool),
            kept_keys=kept_set if kept_set else reviewed_keys,
            clue_keys=frozenset(),
            candidate_notes=(verdict.scores, verdict.rejected_reasons),
        )
        return reordered, frozenset(), False, verdict.backend

    @staticmethod
    def _apply_auto_score_rescues(
        prepared: _SelectInput,
        working: SearchContext,
        question: str,
        review_pool: list[tuple[CandidateRef, RetrievedObject]],
        verdict: GatekeeperVerdict,
        kept: set[tuple[str, str, int]],
        *,
        assistant_question: bool,
    ) -> None:
        """Promote anchored, in-window, calibrated-ONNX, and complementary-relation candidates using gate scores."""
        by_key = {cand.key: (cand, obj) for cand, obj in review_pool}
        scores = dict(verdict.scores)
        is_onnx = verdict.backend == "local_onnx"
        resumes = asks_to_resume(question)
        for key in prepared.in_window & by_key.keys():
            cand, _obj = by_key[key]
            score = scores.get(candidate_score_key(key))
            if cand.source == "scoped" or not is_onnx or score is None or score >= 0.25:
                kept.add(key)
        for cand, obj in review_pool:
            if cand.key in prepared.incompatible:
                continue
            score = scores.get(candidate_score_key(cand.key))
            anchor_ok = cand.key in prepared.structured_anchors and (
                not is_onnx
                or (obj.kind == "episode" and resumes)
                or (score or 0.0) >= (0.10 if obj.kind == "event" else 0.25)
            )
            match_ok = (
                cand.key in prepared.structured_matches and score is not None and score >= (0.35 if is_onnx else 0.05)
            )
            same_ok = cand.key in prepared.same_session and (not is_onnx or score is None or score >= 0.25)
            if _points_to(cand, working) or same_ok or anchor_ok or match_ok:
                kept.add(cand.key)
            if (
                cand.key in kept
                and _ranks_current_values(working)
                and not assistant_question
                and not _points_to(cand, working)
                and obj.kind == "event"
                and CONDITIONAL.match(obj.content.lstrip())
            ):
                kept.discard(cand.key)
        if is_onnx:
            kept.update(
                _calibrated_onnx_rescues(
                    review_pool,
                    scores,
                    kept,
                    prepared.incompatible,
                    working,
                    question,
                    assistant_question=assistant_question,
                    structured_anchors=prepared.structured_anchors,
                )
            )
        kept.update(
            _complementary_relations(
                review_pool,
                prepared.relation_parents,
                kept,
                prepared.incompatible,
                question,
                scores=scores,
                min_score=0.25 if is_onnx else 0.0,
            )
        )

    @staticmethod
    def _drop_unpaired_assistant_chatter(
        kept_list: list[tuple[CandidateRef, RetrievedObject]],
        working: SearchContext,
        question: str,
        same_session: frozenset[tuple[str, str, int]],
        *,
        assistant_question: bool,
    ) -> list[tuple[CandidateRef, RetrievedObject]]:
        """Drop unpaired assistant chatter when direct user facts already answer a first-person factual question."""
        if not (
            working.automatic_injection
            and not assistant_question
            and not asks_what_was_said(question)
            and first_person_reference(question)
            and not asks_for_recommendation_or_advice(question)
            and sum(1 for _, o in kept_list if o.kind == "event" and o.origin == "human_direct") >= 2
        ):
            return kept_list
        return [
            (c, o)
            for c, o in kept_list
            if not (
                _assistant_reply(o)
                and not _points_to(c, working)
                and c.key not in same_session
                and "turn_prompt" not in dict(o.metadata)
                and "echo_turn_reply" not in dict(o.metadata)
            )
        ]

    def _resolve_auto_verdict(
        self,
        prepared: _SelectInput,
        working: SearchContext,
        gaps: list[str],
        verdict: GatekeeperVerdict,
    ) -> tuple[
        list[tuple[CandidateRef, RetrievedObject]],
        frozenset[tuple[str, str, int]],
        bool,
        str | None,
    ]:
        review_pool = prepared.pool[: prepared.review_limit]
        if verdict.backend == "clue_fallback":
            return self._clue_fallback_partition(
                prepared.pool if self._effective_gatekeeper is None else review_pool,
                working,
                prepared.fallback_full,
                prepared.same_session,
                fallback_reason=verdict.fallback_reason or "clue_fallback",
                elapsed_ms=verdict.elapsed_ms,
                incompatible=prepared.incompatible,
            )
        by_key = {cand.key: (cand, obj) for cand, obj in review_pool}
        approvals = () if verdict.decided_empty else verdict.kept_keys
        kept = set(approvals).intersection(by_key) - prepared.incompatible
        assistant_question = _asks_for_assistant(working.query)
        question = self._admission_query(working)
        personal_question = _personal_query(working, question, allow_implicit=True)
        if verdict.scores:
            self._apply_auto_score_rescues(
                prepared, working, question, review_pool, verdict, kept, assistant_question=assistant_question
            )
        kept.difference_update(prepared.incompatible)
        kept_order = dict.fromkeys((*approvals, *by_key))
        kept_list = [by_key[key] for key in kept_order if key in kept]
        kept_list = self._drop_unpaired_assistant_chatter(
            kept_list, working, question, prepared.same_session, assistant_question=assistant_question
        )
        kept_list = _rerank_pairs(
            kept_list,
            verdict,
            prepared.same_session,
            scored_keys=by_key,
            assistant_question=assistant_question,
            personal_question=personal_question,
            preserve_close=_ranks_current_values(working),
        )
        exact = {cand.key for cand, _ in kept_list if cand.source == "exact_ref"}
        joined = _fitting_join_keys(
            (chain for chain in verdict.approved_joins if chain in prepared.joined),
            {key: pair for key, pair in by_key.items() if key not in prepared.incompatible},
            exact,
            working,
        )
        if joined:
            joined_map = {key: by_key[key] for key in joined}
            kept_list = _filter_superseded_slot_peers(_ordered_join_group(kept_list, joined_map, working), joined_map)
        if (
            _ranks_current_values(working)
            and not asks_for_history_or_change(question)
            and not asks_for_multiple_items(question)
        ):
            kept_list = _dedup_current_slot_conflicts(kept_list)
        kept_list = _cap_same_evidence_claims(kept_list, working, question, protected=set(joined))
        kept_list = self._order_gate_evidence(
            kept_list,
            prepared.pool,
            working,
            prepared.in_window,
            exclude=prepared.incompatible,
        )
        kept_set = {cand.key for cand, _ in kept_list}
        clue_keys = frozenset() if verdict.decided_empty else verdict.clue_keys - kept_set - prepared.incompatible
        clue_list = [pair for pair in review_pool if pair[0].key in clue_keys]
        decided_empty = not kept_list and not clue_list
        if decided_empty:
            gaps.append("gate_decided_empty")
        delivered = [
            *kept_list,
            *_rerank_pairs(clue_list, verdict, prepared.same_session, scored_keys=by_key),
        ]
        note_removed(review_pool, delivered, "gatekeeper_empty" if decided_empty else "gatekeeper_rejected")
        clue_keys = frozenset(cand.key for cand, _ in clue_list)
        note_gatekeeper(
            backend=verdict.backend,
            elapsed_ms=verdict.elapsed_ms,
            decided_empty=decided_empty,
            fallback_reason=verdict.fallback_reason,
            candidate_count=len(review_pool),
            kept_keys=kept_set,
            clue_keys=clue_keys,
            candidate_notes=(verdict.scores, verdict.rejected_reasons),
        )
        return delivered, clue_keys, decided_empty, verdict.backend

    def _order_gate_evidence(self, ranked, pool, working, in_window, *, exclude=frozenset()):
        """Restore temporal priority and replacements after the model orders relevance."""
        original = {cand.key: (cand, obj) for cand, obj in pool}
        present = {cand.key for cand, _ in ranked}
        protected = set(in_window)
        if _ranks_current_values(working):
            restored = []
            for cand, obj in ranked:
                if cand.source != "exact_ref":
                    for key in replacements(obj):
                        target = original.get(key)
                        if (
                            target is None
                            or key in exclude
                            or target[1].temporal_status != "current"
                            or replacements(target[1])
                            or not _matches_replacement_property(target[1], working.query)
                        ):
                            continue
                        protected.add(key)
                        if key not in present:
                            present.add(key)
                            restored.append(target)
                restored.append((cand, obj))
            ranked = self._behind_replacements(restored, working)
        if in_window:
            ranked = sorted(ranked, key=lambda pair: pair[0].source != "exact_ref" and pair[0].key not in in_window)
        # The compiler's low-score fallback tier must preserve these verified priorities.
        return [
            original[cand.key] if cand.key in protected and rerank_fallback(cand) else (cand, obj)
            for cand, obj in ranked
        ]

    def _apply_gatekeeper(
        self,
        prepared: _SelectInput,
        working: SearchContext,
        gaps: list[str],
        verdict: GatekeeperVerdict | None,
    ) -> tuple[
        list[tuple[CandidateRef, RetrievedObject]],
        frozenset[tuple[str, str, int]],
        bool,
        str | None,
    ]:
        pool = prepared.pool
        if not pool:
            return [], frozenset(), False, None
        gatekeeper = self._effective_gatekeeper
        if verdict is None and getattr(gatekeeper, "is_off", False) is True:
            verdict = GatekeeperVerdict("off", ())
        if verdict is not None and verdict.backend == "off":
            note_gatekeeper(
                backend="off",
                elapsed_ms=verdict.elapsed_ms,
                decided_empty=False,
                fallback_reason=None,
                candidate_count=len(pool),
                kept_keys={cand.key for cand, _ in pool},
                clue_keys=frozenset(),
                candidate_notes=((), ()),
            )
            return pool, frozenset(), False, "off"
        if not working.automatic_injection:
            return (
                (pool, frozenset(), False, None)
                if verdict is None
                else self._apply_gatekeeper_explicit(
                    pool,
                    working,
                    verdict,
                    prepared.same_session,
                    prepared.in_window,
                    review_limit=prepared.review_limit,
                )
            )
        review_pool = pool[: prepared.review_limit]
        note_removed(pool, review_pool, "gatekeeper_cap")
        if verdict is None:
            reason = "no_gatekeeper" if gatekeeper is None else "budget_exhausted"
            verdict = GatekeeperVerdict("clue_fallback", (), fallback_reason=reason)
        return self._resolve_auto_verdict(prepared, working, gaps, verdict)

    def _protect_two_sided_pool(
        self,
        tx,
        working: SearchContext,
        question: str,
        pool: list[tuple[CandidateRef, RetrievedObject]],
        distinct: DistinctContent,
        gaps: list[str],
        *,
        resolution: IdentifierResolution,
    ) -> set[tuple[str, str, int]]:
        """Ensure each named side of a two-sided query has at least one review-pool candidate."""
        sides = two_sided_query_terms(question)
        if sides is None or not isinstance(self.storage_reader, RetrievalStorage):
            return set()
        protected: set[tuple[str, str, int]] = set()
        pool_keys = {cand.key for cand, _ in pool}
        for side_terms in sides:
            side_stems = _stemmed_terms(side_terms)
            side_hits = [
                (
                    len(side_stems.intersection(_stemmed_terms(lexical_terms(statement_text(obj))))),
                    cand.fusion_score,
                    cand.key,
                )
                for cand, obj in pool
                if obj.kind == "event"
                and obj.origin in _DIRECT_EVENT_ORIGINS
                and side_stems.intersection(_stemmed_terms(lexical_terms(statement_text(obj))))
            ]
            if not side_hits and self._remaining(working) > _SPARSE_JOIN_FALLBACK_RESERVE_SECONDS:
                extra = self._lexical_before_cutoff(
                    tx,
                    replace(working, query=" ".join(sorted(side_terms))),
                    gaps,
                    "deadline_exceeded_relation",
                    limit=4,
                    among=side_terms,
                )
                extra_pairs = [
                    (replace(cand, fusion_score=rrf_score((cand.rank,), k=self.policy.rrf_k)), obj)
                    for cand in extra
                    if cand.key not in pool_keys
                    and (obj := self._hydrate_admit(tx, cand, working)) is not None
                    and obj.kind == "event"
                    and obj.origin in _DIRECT_EVENT_ORIGINS
                ]
                if extra_pairs:
                    extra_safe = withhold_secret_items(extra_pairs, gaps, content=lambda pair: pair[1])
                    extra_vis = visible_query_pairs(
                        tx, extra_safe, working, now=self._policy_now(), for_gatekeeper=True
                    )
                    extra_vis = _eligible_automatic_pairs(tx, extra_vis, working, question)
                    extra_vis = _identifier_pairs(extra_vis, resolution, working)
                    extra_vis = distinct.filtered(extra_vis)
                    for cand, obj in extra_vis:
                        if not _is_bare_prompt_event(obj):
                            pool.append((cand, obj))
                            pool_keys.add(cand.key)
                            side_hits.append(
                                (
                                    len(side_stems.intersection(_stemmed_terms(lexical_terms(statement_text(obj))))),
                                    cand.fusion_score,
                                    cand.key,
                                )
                            )
            side_hits.sort(reverse=True)
            protected.update(key for _, _, key in side_hits[:2])
        return protected

    def _prepend_personal_profile_hits(
        self,
        tx,
        working: SearchContext,
        question: str,
        ordered: list[tuple[CandidateRef, RetrievedObject]],
        gaps: list[str],
    ) -> tuple[list[tuple[CandidateRef, RetrievedObject]], frozenset[tuple[str, str, int]], dict]:
        """Prepend matching verified personal profile or preference report candidates when applicable."""
        if not (_personal_query(working, question, allow_implicit=True) and self._remaining(working) > 0):
            return ordered, frozenset(), {}
        try:
            with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                terms = _personal_topic_terms(question)
                extras = [
                    (cand, obj, payload)
                    for cand, obj, payload in personal_profile_candidates(
                        tx, working, self.storage_reader, self.clock, gaps
                    )
                    if _personal_slot_requested(payload, terms)
                ]
                if not extras:
                    extras = [
                        (cand, obj, payload)
                        for cand, obj, payload in personal_preference_reports(tx, working, self.storage_reader, terms)
                        if _personal_slot_requested(payload, terms, partial_value=True)
                    ]
            personal = {cand.key: (cand, obj) for cand, obj, _ in extras[:3]}
            preference_topics = {
                cand.key: topic
                for cand, obj, payload in extras[:3]
                if (topic := _preference_report_topic(obj, payload, terms, working))
            }
            merged = [*personal.values(), *(pair for pair in ordered if pair[0].key not in personal)]
            return merged, frozenset(personal), preference_topics
        except sqlite3.OperationalError as exc:
            if not candidate_sql_interrupted(exc):
                raise
            return ordered, frozenset(), {}

    @staticmethod
    def _filter_bare_auto_prompts(
        tx,
        working: SearchContext,
        pool: list[tuple[CandidateRef, RetrievedObject]],
    ) -> list[tuple[CandidateRef, RetrievedObject]]:
        """Drop resolved turn prompts, cross-session bare questions, and assistant ack stubs in automatic recall."""
        if not (working.mode == "auto" and working.scope is None and not asks_what_was_said(working.query)):
            return pool
        paired_replies = (
            {f"{cand.ref}@{cand.revision}" for cand, obj in pool if "turn_prompt" in dict(obj.metadata)}
            if working.time is None
            else set()
        )
        non_bare: list[tuple[CandidateRef, RetrievedObject]] = []
        for cand, obj in pool:
            if dict(obj.metadata).get("turn_resolution_ref") in paired_replies:
                note_candidate(cand, "resolved_turn_prompt", obj=obj)
                continue
            if (
                obj.kind == "event"
                and cand.source != "exact_ref"
                and not _is_recent_same_session_event(tx, obj, working)
                and (
                    (working.automatic_injection and _is_bare_prompt_event(obj))
                    or (
                        not _asks_for_assistant(working.query)
                        and obj.origin == "assistant_visible"
                        and _is_ack_stub(obj.content)
                    )
                )
            ):
                note_candidate(cand, "bare_question", obj=obj)
                continue
            non_bare.append((cand, obj))
        return non_bare

    def _select(
        self,
        tx,
        working: SearchContext,
        hydrated: list[tuple[CandidateRef, RetrievedObject]],
        gaps: list[str],
        *,
        relation_parents: dict | None = None,
        joined: tuple[tuple[tuple[str, str, int], ...], ...] = (),
    ) -> _SelectInput:
        """Rank and prepare a privacy-checked batch before the retrieval read closes."""
        distinct = DistinctContent()
        weighted = (
            apply_event_proximity_weights(tx, hydrated, working, assistant_question=_asks_for_assistant(working.query))
            if (
                working.mode in {"auto", "current"}
                and working.scope is None
                and working.time is None
                and self._remaining(working) > 0
            )
            else hydrated
        )
        ordered = self._behind_replacements(self._rank_hydrated(weighted, working, tx=tx), working)
        if self._remaining(working) > 0:
            try:
                with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                    originals = prefer_originals(tx, ordered, working, clock=self.clock.monotonic, gaps=gaps)
                note_removed(ordered, originals, "restatement")
                ordered = originals
            except sqlite3.OperationalError as exc:
                if not candidate_sql_interrupted(exc):
                    raise
        if self._remaining(working) <= 0:
            gaps.append("deadline_exceeded_select")
        question = self._admission_query(working)
        ordered, personal_keys, preference_topics = self._prepend_personal_profile_hits(
            tx, working, question, ordered, gaps
        )
        safe = withhold_secret_items(ordered, gaps, content=lambda pair: pair[1])
        note_removed(ordered, safe, "secret")
        gatekeeper = self._effective_gatekeeper
        review = (
            gatekeeper is not None
            and getattr(gatekeeper, "is_off", False) is not True
            and working.mode in {"auto", "current"}
        )
        visible = visible_query_pairs(tx, safe, working, now=self._policy_now(), for_gatekeeper=review)
        note_removed(safe, visible, "private_or_muted")
        visible = _eligible_automatic_pairs(tx, visible, working, question)
        resolution = _identifier_resolution(question, visible)
        if resolution.ambiguous and "identifier_ambiguous" not in gaps:
            gaps.append("identifier_ambiguous")
        visible = _identifier_pairs(visible, resolution, working)
        if working.automatic_injection and hasattr(tx, "_check"):
            from .session_brief import recall_already_injected

            unseen = [(cand, obj) for cand, obj in visible if not recall_already_injected(tx, working, cand)]
            note_removed(visible, unseen, "already_injected")
            visible = unseen
        pool = distinct.filtered(visible)
        note_removed(visible, pool, "duplicate")
        pool = self._filter_bare_auto_prompts(tx, working, pool)
        review_limit = self._adaptive_review_limit(working) if review else MAX_GATEKEEPER_CANDIDATES
        if review:
            pool = _fill_review_pool(
                tx,
                pool,
                limits=(review_limit, min(6, max(3, review_limit // 4)), min(12, max(4, review_limit // 2)), 3, 8),
                assistant_question=_asks_for_assistant(working.query),
                protected_keys=frozenset(
                    self._protect_two_sided_pool(tx, working, question, pool, distinct, gaps, resolution=resolution)
                    if (working.mode == "auto" and working.scope is None)
                    else ()
                ),
                protected_groups=joined,
            )
        # Equal bodies occupy one full slot. Each visible session still owns
        # its original record in a current lookup's matching list.
        overflow = (
            tuple(
                candidate
                for candidate, obj in visible
                if obj.kind in {"event", "claim"} and candidate.source not in {"background", "exact_ref"}
            )
            if working.mode == "current"
            else ()
        )
        prepared = self._prepare_gatekeeper(
            tx,
            working,
            pool,
            distinct,
            overflow,
            review=review,
            relation_parents=relation_parents or {},
            joined=joined,
            personal_keys=personal_keys,
            preference_topics=preference_topics,
            review_limit=review_limit,
        )
        return replace(prepared, identifier_resolution=resolution)

    @staticmethod
    def _classify_automatic_structured(
        tx,
        working: SearchContext,
        question: str,
        pool: list[tuple[CandidateRef, RetrievedObject]],
        review_pool: list[tuple[CandidateRef, RetrievedObject]],
        *,
        signals: tuple[
            frozenset[tuple[str, str, int]],
            frozenset[tuple[str, str, int]],
            tuple[tuple[tuple[str, str, int], ...], ...],
            frozenset[tuple[str, str, int]],
        ],
    ) -> tuple[set, set, set, dict]:
        """Partition structured claims/procedures/episodes into anchors, matches, and entity-incompatible entries."""
        anchored, same_session, joined, personal_keys = signals
        structured_matches: set[tuple[str, str, int]] = set()
        structured_anchors: set[tuple[str, str, int]] = set()
        incompatible: set[tuple[str, str, int]] = set()
        if not working.automatic_injection:
            return structured_matches, structured_anchors, incompatible, {}
        payloads = [
            (cand, obj, payload if isinstance((payload := optional_json(obj.content)), dict) else {})
            for cand, obj in pool
            if obj.kind in {"claim", "procedure", "episode"}
        ]
        folded = unicodedata.normalize("NFKC", question).casefold()
        subjects = {
            cand.key: _named_subjects(payload) for cand, _, payload in payloads if payload.get("kind") == "fact"
        }
        target_keys = {
            key
            for key, names in subjects.items()
            if any(next(_mention_spans(folded, name), None) is not None for name in names)
        }
        explicit_target = bool(target_keys or _question_names(question))
        attr_terms = _entity_attribute_terms(question)
        question_terms = set(asked_terms(question))
        matches = {cand.key: set(_matched_statement_terms(question, obj)) for cand, obj in pool}
        if not explicit_target:
            structured_anchors.update(personal_keys.intersection(cand.key for cand, _ in review_pool))
        if _personal_query(working, question):
            structured_anchors.update(
                cand.key
                for cand, obj in review_pool
                if len(matches[cand.key]) == 1 and _model_free_event_anchor(tx, cand, obj, working, matches[cand.key])
            )
        for cand, obj, payload in payloads:
            is_personal = payload.get("kind") in {"preference", "constraint"}
            if (explicit_target and subjects.get(cand.key) and cand.key not in target_keys) or (
                _ranks_current_values(working)
                and not _points_to(cand, working)
                and payload.get("statement_kind") in UNASSERTED_STATEMENTS
            ):
                incompatible.add(cand.key)
                continue
            if not _structured_evidence(obj, working):
                continue
            attr_ok = (
                obj.kind == "episode" or not attr_terms or _claim_matches_attribute(obj, matches[cand.key], attr_terms)
            )
            if (
                (is_personal and not explicit_target and _personal_slot_requested(payload, question_terms))
                or (cand.key in target_keys and cand.key in anchored and attr_ok)
                or (obj.kind == "episode" and asks_to_resume(question))
            ):
                structured_anchors.add(cand.key)
            if matches[cand.key] and attr_ok:
                structured_matches.add(cand.key)
        incompatible.update(_incompatible_wrong_entity_events(review_pool, question, same_session, joined, target_keys))
        return structured_matches, structured_anchors, incompatible, matches

    def _fallback_full_keys(
        self,
        tx,
        working: SearchContext,
        question: str,
        pool: list[tuple[CandidateRef, RetrievedObject]],
        *,
        signals: tuple[frozenset, set, set, frozenset, frozenset, dict],
        joined: tuple[tuple[tuple[str, str, int], ...], ...],
    ) -> frozenset[tuple[str, str, int]]:
        """Compute full-text fallback keys used when automatic recall runs without an active gatekeeper."""
        anchored, structured_matches, structured_anchors, in_window, same_session, matches = signals
        fallback_full = (
            frozenset(
                candidate.key
                for candidate, obj in pool
                if (candidate.key in anchored and obj.kind == "event" and candidate.source != "relation")
                or candidate.key in structured_matches
                or candidate.key in structured_anchors
                or (candidate.key in in_window and candidate.source in {"dated", "scoped"})
                or _points_to(candidate, working)
                or candidate.key in same_session
                or (
                    not working.focus_refs
                    and _model_free_event_anchor(tx, candidate, obj, working, matches[candidate.key])
                )
            )
            if working.automatic_injection
            else frozenset()
        )
        if self._effective_gatekeeper is None:
            fallback_full = fallback_full.union(
                _fitting_join_keys(
                    (chain for chain in joined if chain[0] in fallback_full),
                    {cand.key: (cand, obj) for cand, obj in pool},
                    {cand.key for cand, _ in pool if _points_to(cand, working)},
                    working,
                )
            )
            if _asks_for_assistant(question):
                replies = [cand.key for cand, obj in pool if _assistant_reply(obj) and matches.get(cand.key)]
                if len(replies) == 1:
                    fallback_full |= frozenset(replies)
        return fallback_full

    def _prepare_gatekeeper(  # noqa: PLR0913 - The prepared evidence carries the caller's selected lanes.
        self,
        tx,
        working,
        pool,
        distinct,
        overflow,
        *,
        review,
        relation_parents,
        joined,
        personal_keys,
        preference_topics,
        review_limit: int = MAX_GATEKEEPER_CANDIDATES,
    ) -> _SelectInput:
        """Compute fallback anchors and the exact source versions behind the review payload."""
        review_pool = pool[:review_limit]
        same_session = frozenset(
            candidate.key
            for candidate, obj in review_pool
            if (review or working.automatic_injection) and _is_same_session_candidate(tx, obj, working)
        )
        unique_episode = sum(obj.kind == "episode" for _, obj in review_pool) == 1
        focus_terms = (
            _lexical_seed_focus(tx, self._admission_query(working), remaining=max(self._remaining(working), 0.001))
            if (review or working.automatic_injection) and review_pool
            else None
        )
        anchored = (
            frozenset(
                candidate.key
                for candidate, obj in review_pool
                if self._is_anchored_card(
                    candidate, obj, working, unique_episode=unique_episode, focus_terms=focus_terms
                )
            )
            if review or working.automatic_injection
            else frozenset()
        )
        question = self._admission_query(working)
        windows = (
            tuple((utc_timestamp(start), utc_timestamp(end)) for start, end in working.time.windows)
            if working.time is not None
            else ()
        )
        narrow_window = _is_narrow_time_window(windows)
        in_window = (
            frozenset(
                cand.key
                for cand, obj in pool
                if cand.source == "scoped"
                or (narrow_window and _said_within(obj, windows) and _matched_statement_terms(question, obj))
            )
            if working.scope is not None or narrow_window
            else frozenset()
        )
        structured_matches, structured_anchors, incompatible, matches = self._classify_automatic_structured(
            tx,
            working,
            question,
            pool,
            review_pool,
            signals=(anchored, same_session, joined, personal_keys),
        )
        visible_keys = {cand.key for cand, _ in (review_pool if review else pool)} - incompatible
        joined = tuple(chain for chain in joined if visible_keys.issuperset(chain))
        fallback_full = self._fallback_full_keys(
            tx,
            working,
            question,
            pool,
            signals=(anchored, structured_matches, structured_anchors, in_window, same_session, matches),
            joined=joined,
        )
        request = (
            self._build_gatekeeper_request(review_pool, working, anchored, joined, preference_topics)
            if review and review_pool and self._remaining(working) > MIN_GATEKEEPER_BUDGET_SECONDS
            else None
        )
        roots = set()
        if request is not None:
            roots.update(root for candidate, obj in review_pool for root in query_evidence_roots(tx, candidate, obj))
            roots.update(parse_source_ref(ref) for ref in working.conversation_window_refs)
            # The question is gatekeeper context, outside the answer's public evidence refs.
            roots.update(
                parse_source_ref(ref) for _, obj in review_pool if (ref := dict(obj.metadata).get("turn_prompt_ref"))
            )
        return _SelectInput(
            pool,
            distinct,
            overflow,
            fallback_full,
            request,
            frozenset(roots),
            same_session,
            frozenset(structured_matches),
            frozenset(structured_anchors),
            frozenset(incompatible),
            in_window,
            relation_parents,
            _current_slot_reports(
                tx,
                review_pool,
                working,
                same_session,
                model_off=self._effective_gatekeeper is None
                or getattr(self._effective_gatekeeper, "is_off", False) is True,
            )
            if self._remaining(working) > 0.05
            else {},
            joined,
            review_limit,
        )

    def _visible_join_group(self, working, prepared, gated, clue_keys, verdict, backend):
        """Expose joint evidence only when the entire selected chain is still full and within budget."""
        if not prepared.joined:
            return (), gated
        if backend == "off" or (backend == "clue_fallback" and self._effective_gatekeeper is None):
            chains = prepared.joined
        else:
            chains = verdict.approved_joins if verdict is not None else ()
        full = {cand.key: (cand, obj) for cand, obj in gated if cand.key not in clue_keys}
        leading = {cand.key for cand, _ in full.values() if _points_to(cand, working)}
        joined = _fitting_join_keys((chain for chain in chains if chain in prepared.joined), full, leading, working)
        if not joined:
            return (), gated
        return tuple(joined), _ordered_join_group(gated, {key: full[key] for key in joined}, working)

    def _finish_selection(self, working, prepared, gaps, verdict, *, tx=None, include_background=True) -> _SelectOutput:
        """Apply the verdict and fit the actual delivered objects to the retrieval budget."""
        gated, clue_keys, gate_decided_empty, gatekeeper_backend = self._apply_gatekeeper(
            prepared, working, gaps, verdict
        )
        gated = _order_current_reports(
            gated,
            prepared.current_reports,
            verdict,
            gatekeeper_backend,
            model_free=self._model_free_fallback(verdict.fallback_reason if verdict is not None else None),
        )
        joined, gated = self._visible_join_group(working, prepared, gated, clue_keys, verdict, gatekeeper_backend)
        entry = working.trusted_context.entry_id or working.trusted_context.binding.agent_id
        clues = {
            candidate.key: to_clue_object(
                obj, query=working.query, provenance=neutral_provenance_header(obj, fallback_entry=entry)
            )
            for candidate, obj in gated
            if candidate.key in clue_keys
        }
        release_limit = working.limits.max_items
        if working.packet_selection and has_conversation_summaries(gated):
            release_limit = min(working.limits.candidate_pool, max(_SUMMARY_REVIEW_MIN, release_limit * 4))
            window = _summary_review_window(gated, limit=release_limit, leading=working.limits.max_items * 2)
            ranked = [(candidate, clues.get(candidate.key, obj)) for candidate, obj in window]
        else:
            ranked = self._apply_budget(gated, working.limits, gaps, context=working, clues=clues)
        complete_join = bool(joined) and {cand.key for cand, _ in ranked}.issuperset(joined)
        if joined and not complete_join:
            # Only drop relation-only join hops that could not complete; preserve solo-approved direct hits.
            solo_approved = set(verdict.kept_keys) if verdict is not None else set()
            ranked = [
                pair
                for pair in ranked
                if pair[0].key not in joined or _points_to(pair[0], working) or pair[0].key in solo_approved
            ]
        note_removed(gated, ranked, "budget")
        clue_keys = frozenset(cand.key for cand, _ in ranked if cand.key in clue_keys)
        query_items = tuple(obj for _candidate, obj in ranked)
        query_keys = frozenset(cand.key for cand, _ in ranked)
        restricted = gatekeeper_backend == "clue_fallback" and not self._model_free_fallback(
            verdict.fallback_reason if verdict is not None else None
        )
        if (
            include_background
            and not restricted
            and working.mode == "auto"
            and not gate_decided_empty
            and self._remaining(working) > 0
        ):
            if ranked and all(estimate_tokens(obj.content) > working.limits.budget_tokens for _, obj in ranked):
                ranked = ranked[:1]
                query_keys = frozenset(cand.key for cand, _ in ranked)
            bg_context: SearchContext | None = working
            if ranked:
                rem = self._remaining(working)
                if rem <= 0.12:
                    note_truncation(gaps, "background_deadline", considered=0, available=1, at_least=True)
                    bg_context = None
                else:
                    bg_budget = min(0.25, max(0.05, rem - 0.06))
                    bg_context = replace(working, deadline=min(working.deadline, self.clock.monotonic() + bg_budget))
            if bg_context is not None:
                reviewed_keys = (
                    {cand.key for cand, _ in prepared.pool[: prepared.review_limit]}
                    if gatekeeper_backend not in {None, "off"}
                    else set()
                )
                excluded_keys = frozenset(prepared.incompatible | (reviewed_keys - {cand.key for cand, _ in gated}))
                approved_count = len(ranked)
                if tx is None:
                    with self.storage.read(
                        bg_context.trusted_context, remaining_seconds=max(self._remaining(bg_context), 0.001)
                    ) as background_tx:
                        if self._attach_preceding_context(
                            background_tx,
                            bg_context,
                            ranked,
                            clue_keys,
                            prepared.distinct,
                            gaps,
                            release_limit,
                            excluded_keys=excluded_keys,
                        ):
                            query_items = tuple(obj for _candidate, obj in ranked)
                            query_keys = frozenset(cand.key for cand, _ in ranked)
                        self._add_background(background_tx, bg_context, ranked, prepared.distinct, gaps)
                else:
                    if self._attach_preceding_context(
                        tx,
                        bg_context,
                        ranked,
                        clue_keys,
                        prepared.distinct,
                        gaps,
                        release_limit,
                        excluded_keys=excluded_keys,
                    ):
                        query_items = tuple(obj for _candidate, obj in ranked)
                        query_keys = frozenset(cand.key for cand, _ in ranked)
                    self._add_background(tx, bg_context, ranked, prepared.distinct, gaps)
                ranked, query_keys, query_items = _trim_extra_identifier_pairs(
                    ranked,
                    query_keys,
                    query_items,
                    working,
                    prepared.identifier_resolution,
                    approved_count,
                )
                note_truncation(gaps, "packet_slots", considered=working.limits.max_items, available=len(ranked))
                ranked = ranked[:release_limit]
        note_duplicates(gaps, prepared.distinct.collapsed)
        return _SelectOutput(
            ranked=ranked,
            query_items=query_items,
            overflow=prepared.overflow,
            query_keys=query_keys,
            clue_keys=clue_keys,
            gate_decided_empty=gate_decided_empty,
            gatekeeper_backend=gatekeeper_backend,
            complete_join=complete_join,
        )

    def _preceding_event_ref(self, tx, working, anchor: CandidateRef) -> CandidateRef | None:
        """Read the immediately preceding same-session event reference within the remaining deadline."""
        assert isinstance(self.storage_reader, RetrievalStorage)
        try:
            with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                return self.storage_reader.preceding_session_event(tx, anchor)
        except sqlite3.OperationalError as exc:
            if not candidate_sql_interrupted(exc):
                raise
            return None

    def _admit_preceding_turn(
        self,
        tx,
        working,
        anchor: CandidateRef,
        seen: tuple[set[tuple[str, str, int]], frozenset[tuple[str, str, int]]],
        distinct: DistinctContent,
        gaps: list[str],
        *,
        remaining_tokens: int,
        direct_only: bool = False,
    ) -> tuple[CandidateRef, RetrievedObject] | None:
        """Fetch, policy-check, and admit the immediately preceding same-session event before ``anchor``."""
        present, excluded_keys = seen
        prev = self._preceding_event_ref(tx, working, anchor)
        if prev is None or prev.key in present or f"{prev.ref}@{prev.revision}" in working.current_source_refs:
            return None
        prev_obj = self._hydrate_admit(tx, prev, working)
        if prev_obj is None:
            return None
        if direct_only and prev_obj.origin == "assistant_visible":
            # Step past an unreviewed assistant reply to inspect the preceding direct user turn.
            prev = self._preceding_event_ref(tx, working, prev)
            if prev is None or prev.key in present or f"{prev.ref}@{prev.revision}" in working.current_source_refs:
                return None
            prev_obj = self._hydrate_admit(tx, prev, working)
        allowed_origins = _DIRECT_EVENT_ORIGINS if direct_only else _DIRECT_EVENT_ORIGINS | {"assistant_visible"}
        if (
            prev_obj is None
            or prev.key in excluded_keys
            or prev_obj.origin not in allowed_origins
            or _is_ack_stub(prev_obj.content)
            or (working.in_context_since is not None and _in_context(tx, prev_obj, working))
            or estimate_tokens(prev_obj.content) > remaining_tokens
        ):
            return None
        safe = withhold_secret_items([(prev, prev_obj)], gaps, content=lambda pair: pair[1])
        vis = visible_query_pairs(tx, safe, working, now=self._policy_now())
        vis = _eligible_automatic_pairs(tx, vis, working, self._admission_query(working))
        for pair in vis:
            if not conflicting_record(tx, working, pair[1]) and distinct.admits(pair[1]):
                return pair
        return None

    def _attach_preceding_context(
        self,
        tx,
        working,
        ranked,
        clue_keys,
        distinct,
        gaps,
        release_limit: int,
        *,
        excluded_keys: frozenset[tuple[str, str, int]] = frozenset(),
    ) -> bool:
        """Append at most one immediately preceding same-session turn when a top kept reply opens anaphorically."""
        if (
            not ranked
            or len(ranked) >= release_limit
            or working.scope is not None
            or working.time is not None
            or not isinstance(self.storage_reader, RetrievalStorage)
        ):
            return False
        used_tokens = sum(estimate_tokens(obj.content) for _, obj in ranked)
        present = {cand.key for cand, _ in ranked}
        assistant_question = _asks_for_assistant(working.query)
        for cand, obj in ranked[:2]:
            if cand.key in clue_keys or not _needs_preceding_context(obj):
                continue
            pair = self._admit_preceding_turn(
                tx,
                working,
                cand,
                (present, excluded_keys),
                distinct,
                gaps,
                remaining_tokens=working.limits.budget_tokens - used_tokens,
                direct_only=not assistant_question,
            )
            if pair is None:
                continue
            pair_tokens = estimate_tokens(pair[1].content)
            preceding_user = (
                self._admit_preceding_turn(
                    tx,
                    working,
                    pair[0],
                    (present | {pair[0].key}, excluded_keys),
                    distinct,
                    gaps,
                    remaining_tokens=working.limits.budget_tokens - used_tokens - pair_tokens,
                    direct_only=True,
                )
                if pair[1].origin == "assistant_visible" and len(ranked) + 1 < release_limit
                else None
            )
            if preceding_user is not None:
                ranked.append(preceding_user)
                present.add(preceding_user[0].key)
            ranked.append(pair)
            present.add(pair[0].key)
            return True
        return False

    def _add_background(self, tx, working, ranked, distinct, gaps) -> None:
        """Append visible background that does not duplicate the selected evidence."""
        try:
            with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                background = background_candidates(
                    tx, working, self.storage_reader, self.clock, gaps, query_evidence=bool(ranked)
                )
        except sqlite3.OperationalError as exc:
            if not candidate_sql_interrupted(exc):
                raise
            note_truncation(gaps, "background_deadline", considered=0, available=1, at_least=True)
            return
        visible = visible_query_pairs(tx, background, working, now=self._policy_now())
        visible = _eligible_automatic_pairs(tx, visible, working, self._admission_query(working))
        safe = withhold_secret_items(visible, gaps, content=lambda pair: pair[1])
        present = {candidate.key for candidate, _ in ranked}
        ranked.extend(
            pair
            for pair in safe
            if pair[0].key not in present
            and not conflicting_record(tx, working, pair[1])
            and distinct.admits(pair[1])
            and not (working.in_context_since is not None and _in_context(tx, pair[1], working))
        )

    @staticmethod
    def _result(
        working: SearchContext,
        epoch: int,
        selection: _SelectOutput,
        gaps: list[str],
        seed_count: int,
        hydrated_count: int,
        question: str,
    ) -> RetrievalResult:
        """The search's result and its verdict on its query evidence."""
        ranked = selection.ranked
        query_items = selection.query_items
        clue_keys = selection.clue_keys
        items = tuple(obj for _candidate, obj in ranked)
        non_clue_items = tuple(obj for candidate, obj in ranked if candidate.key not in clue_keys)
        full_query_items = tuple(
            obj for candidate, obj in ranked if candidate.key in selection.query_keys and candidate.key not in clue_keys
        )
        all_clues = bool(query_items) and not full_query_items
        needs = () if selection.gate_decided_empty or all_clues else unmet_needs(working.query, non_clue_items)
        if items and not query_items:
            needs = (*needs, "query_evidence_missing")
        answers = answering(question, non_clue_items) if working.scope is None and not all_clues else Answers(False, ())
        sources = {root for item in answers.items for root in evidence_roots(item)}
        if not query_items or all_clues:
            answerability = "unknown"
        elif needs or selection.complete_join:
            answerability = "partial"
        elif answers.judged and not answers.items:
            answerability = "unknown"
        elif len(sources) > 1 and mentions(working.query, CHOICE_MARKERS):
            answerability = "ambiguous"
        else:
            answerability = "supported" if answers.judged else "partial"
        return RetrievalResult(
            tuple(candidate for candidate, _obj in ranked),
            items,
            epoch,
            tuple(dict.fromkeys(gaps)),
            "partial" if gaps or all_clues else "unknown",
            answerability,
            seed_count,
            hydrated_count,
            request_id=working.request_id,
            unmet_needs=needs,
            clue_keys=clue_keys,
            gate_decided_empty=selection.gate_decided_empty,
            gatekeeper_backend=selection.gatekeeper_backend,
        )

    def collection(self, context: SearchContext, query: CollectionQuery, cursor=None) -> CollectionPage:
        if not isinstance(context, SearchContext) or not isinstance(query, CollectionQuery):
            raise ContractError("INPUT_INVALID", "collection_request")
        remaining = self._remaining(context)
        if remaining <= 0:
            raise ContractError("DEADLINE_EXCEEDED", "collection")
        with self.storage.read(context.trusted_context, remaining_seconds=remaining) as tx:
            return self.storage_reader.collection(tx, context, query, cursor)


def recall(
    context: SearchContext,
    *,
    storage,
    vector_port=None,
    policy: RecallPolicy | None = None,
    clock=None,
    gatekeeper: GatekeeperPort | None = None,
) -> RetrievalResult:
    """Small functional entry point for adapters that do not retain a service."""
    return RetrievalPipeline(
        storage, vector_port=vector_port, policy=policy, clock=clock, gatekeeper=gatekeeper
    ).search(context)
