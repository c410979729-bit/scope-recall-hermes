"""The one production retrieval pipeline used by automatic and tool recall."""

from __future__ import annotations

import inspect
import re
import sqlite3
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Any

from ..contracts import ContractError, utc_timestamp, verified_human_principal_ref
from . import lineage, private
from .adoption_storage import adopted_source
from .auto_recall import automatic_recall_route
from .background_context import (
    _conditions_apply,
    _subject_visible_to_current_principal,
    _task_windows,
    background_candidates,
    current_task_candidate,
    personal_preference_reports,
    personal_profile_candidates,
    profile_owner,
)
from .capture_filters import without_private
from .claim_storage import parse_source_ref
from .claims import (
    UNASSERTED_STATEMENTS,
    canonical_time,
    pasted_claim_evidence,
    states_a_value,
    uncertain_turn_outcome,
)
from .coverage import note_truncation
from .deadline import current_request_deadline, using_request_deadline
from .duplicate_collapse import DistinctContent, note_duplicates
from .entity_names import eligible_entity_name
from .entity_queries import _mention_spans
from .events import lexical_terms
from .model_content import withhold_secret_items
from .recall_budget import (
    RerankedCandidate,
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
    owner_statement_anchor,
)
from .recall_channels import RetrievalClock as RetrievalClock
from .recall_confirmation import (
    MAX_AUTO_NEIGHBORS_PER_SEED,
    apply_event_proximity_weights,
    asks_compositional_chain,
    bridge_entities,
    is_negated_statement,
    join_anchor,
    join_terms,
    joins_statement,
    primary_question_names,
    same_source_session,
    select_auto_expansion_seeds,
    statement_slot_key,
)
from .recall_diagnostics import RecallTimings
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
from .recall_needs import (
    CHOICE_MARKERS,
    Answers,
    _asserted,
    _names,
    _question_names,
    _resumes,
    answering,
    asks_for_history_or_change,
    asks_for_inference_or_likelihood,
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
    is_deferral_stub,
    is_memory_diagnostic_meta,
    meaningful_query_terms,
    query_has_specific_anchor,
    query_is_specific,
    query_term_information,
    rrf_score,
    same_message,
    synonym_expansions,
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
    AUTHORITY_QUESTION,
    CONDITIONAL,
    SENTENCE_BREAK,
    attributed_to_another,
    bound_literal,
    first_person_reference,
    is_transient_request,
    self_report_bound,
)
from .vector_failure import note_gatekeeper_trace
from .visibility import allowed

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


def _said_within(obj: RetrievedObject, windows: tuple[tuple[str, str], ...]) -> bool:
    """Whether ``obj`` was said within one of ``windows`` (``canonical_time`` bounds, ``[start, end)``), as far as its
    time tells (``_said_after``).  Without one it is not."""
    try:
        moment = canonical_time(dict(obj.metadata).get("occurred_at"))
    except ContractError:
        return False
    return moment is not None and any(start <= moment < end for start, end in windows)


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


@dataclass
class _Aside:
    """What hydration sets aside rather than delivers (``RetrievalPipeline._hydrate_admit``): older copies of the
    current message, which lead to their turn's replies, and what the asking model still holds, which leads on to
    what is related to it."""

    echoes: list[CandidateRef] = field(default_factory=list)
    held: list[CandidateRef] = field(default_factory=list)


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


_BARE_ACTION_REQUEST = re.compile(
    r"(?:^\s*(?:请|帮我|替我|给我|麻烦)(?:只读)?(?:查|看|核对|确认|检索|检查|测试|定位|找)(?:一?下|一?查|一?看)?)"
    r"|(?:^\s*(?:测试[，,：:\s]+)?(?:请|帮我|替我|给我|麻烦)?(?:联网)?(?:搜索|搜)(?:一?下|一?搜)?)"
    r"|(?:^\s*(?:你去|去一趟|去|先)?(?:查下|查一?下|查一?查|看下|看一?下|看一?看|核对一?下|"
    r"定位一?下|检查一?下|确认一?下|找一?下|找下|找一?找|登进|试一?下|试下))"
    r"|(?:^\s*(?:你去|去一趟)[^。！？!?\n]{1,48}(?:，|,)\s*(?:(?:帮我|替我|给我|先)?(?:查|看|找|定位|检查|确认|核对)|[^。！？!?\n]*(?:好像|是不是|连不通|打不开|挂了)))"
    r"|(?:(?:帮我|替我|给我|麻烦|请你?)(?:查下|查一?下|查一?查|看下|看一?下|看一?看|核对一?下|定位一?下|"
    r"检查一?下|确认一?下|找一?下|找下|找一?找|试一?下|试下)\s*[。！!？?~～]*$)"
)


def _unmatched_auto_claim_condition(obj: RetrievedObject, context: SearchContext) -> bool:
    """Whether an ambient preference/constraint claim carries explicit conditions that do not match."""
    if not (context.automatic_injection and obj.kind == "claim" and context.scope is None):
        return False
    payload = optional_json(dict(obj.metadata).get("payload_json")) or optional_json(obj.content)
    if not isinstance(payload, dict) or payload.get("kind") not in {"preference", "constraint"}:
        return False
    conditions = payload.get("conditions")
    return isinstance(conditions, list) and bool(conditions) and not _conditions_apply(conditions, context)


_LEADING_GREETING = re.compile(
    r"^(?:(?:hey|hi|hello|yo|good\s+(?:morning|afternoon|evening)|happy\s+\w+)(?:[\s,!]+(?:there|[A-Z][\w'-]{1,24}))?[\s,!.]+\s*)+",
    re.I,
)
_ANAPHORIC_OPENER = re.compile(
    r"^(?:yeah|yes|yep|nope|nah|no,|thanks|thank\s+you|actually|i\s+actually|that['’]?s|it['’]?s|oh,|ah,|"
    r"aww?|wow|glad|great|sure|same\s+here|me\s+too|right|totally|definitely|probably|maybe|not\s+really)\b"
    r"|^(?:是的|对的|对呀|对，|嗯|好吧|好的|确实|其实|谢谢|感谢|那[个里边]|这[个里边])",
    re.I,
)
_ANAPHORIC_PRONOUN = re.compile(r"\b(?:this|that|those|these|there|it)\b", re.I)


def _spoken_body(text: str) -> str:
    return RetrievalStorage.parse_dialogue_speaker(text)[1]


def _dialogue_speaker_name(text: str) -> str:
    return RetrievalStorage.parse_dialogue_speaker(text)[0]


def _dialogue_question_snippet(text: str, query_stems: set[str]) -> str:
    """Extract the interrogative portion of a dialogue turn for Q->A gatekeeper context."""
    cleaned = " ".join(scrub_for_external_gatekeeper(text).split())
    if not cleaned:
        return ""
    speaker, body = RetrievalStorage.parse_dialogue_speaker(cleaned)
    prefix = cleaned[: len(cleaned) - len(body)] if speaker else ""
    body = body.strip()
    sentences = [part.strip() for part in SENTENCE_BREAK.split(body) if part.strip()]
    q_indices = [idx for idx, sent in enumerate(sentences) if "?" in sent or "？" in sent]
    if not q_indices:
        return ""
    best_idx = max(
        q_indices,
        key=lambda idx: (len(query_stems.intersection(_stemmed_terms(lexical_terms(sentences[idx])))), idx),
    )
    parts = [sentences[best_idx]]
    if not query_stems.intersection(_stemmed_terms(lexical_terms(sentences[best_idx]))):
        context_candidates = [
            (len(query_stems.intersection(_stemmed_terms(lexical_terms(sentences[i])))), i) for i in range(best_idx)
        ]
        best_ctx = max(context_candidates, default=(0, -1))
        if best_ctx[0] > 0:
            parts.insert(0, sentences[best_ctx[1]])
    return f"{prefix}{' '.join(parts)}"[:120].rstrip()


def _is_bare_prompt(text: str) -> bool:
    """Whether a short user message only asks or dispatches an action without stating durable facts."""
    if asks_without_answering(text) or is_transient_request(text):
        return True
    stripped = text.strip()
    return 0 < len(stripped) <= 120 and "。" not in stripped[:-1] and bool(_BARE_ACTION_REQUEST.search(stripped))


def _is_bare_prompt_event(obj: RetrievedObject) -> bool:
    """Detect bare question-only turns across both ``human_direct`` and dialogue ``external_document`` events."""
    if obj.kind != "event":
        return False
    if obj.origin == "human_direct":
        return _is_bare_prompt(obj.content)
    if obj.origin == "external_document":
        body = _spoken_body(obj.content)
        stripped = _LEADING_GREETING.sub("", body).strip()
        return bool(stripped) and asks_without_answering(stripped)
    return False


def _needs_preceding_context(obj: RetrievedObject) -> bool:
    """Whether a top conversational event opens anaphorically and may rely on the immediately preceding turn."""
    if obj.kind != "event" or obj.origin not in _DIRECT_EVENT_ORIGINS:
        return False
    body = _spoken_body(obj.content)
    if not body:
        return False
    if _ANAPHORIC_OPENER.match(body) is not None:
        return True
    return len(body) <= 180 and _ANAPHORIC_PRONOUN.search(body) is not None


def _seeks_turn_reply(text: str) -> bool:
    """Whether a human turn asks a question or dispatches an action whose answer lives in the reply."""
    return _is_bare_prompt(text) or ends_asking(text) or AUTHORITY_QUESTION.search(text) is not None


_is_ack_stub = is_deferral_stub


_ASSISTANT_ATTRIBUTION = re.compile(
    r"\b(?:what|which|where|when|how)\b[^.!?]*\b(?:assistant|model|agent|you)\s+"
    r"(?:(?:previously|earlier|once|last time|before)\s+)?"
    r"(?:say|said|suggest(?:ed)?|recommend(?:ed)?|propos(?:e|ed)|told|tell)\b"
    r"|(?:助手|模型|代理|你)(?:此前|之前|以前|当时|上次|刚才|曾经|曾)?(?:说|建议|推荐|提议|提到)[^。！？]*"
    r"(?:什么|哪[个种些项里]|怎么|如何|多少)",
    re.I,
)


def _asks_for_assistant(query: str) -> bool:
    """Recognize attribution questions whose answer must be the assistant's own reply."""
    return _ASSISTANT_ATTRIBUTION.search(query) is not None


def _assistant_reply(obj: RetrievedObject) -> bool:
    return obj.kind == "event" and obj.origin == "assistant_visible"


def _ranks_current_values(working: SearchContext) -> bool:
    """A current lookup can prefer a replacement unless the question names a historical window."""
    return (
        working.mode in {"auto", "current"}
        and working.scope is None
        and working.time is None
        and not asks_what_held_before(working.query)
    )


def _named_subjects(payload: dict) -> tuple[str, ...]:
    names = payload.get("entity_names")
    return tuple(
        unicodedata.normalize("NFKC", name).casefold()
        for name in (payload.get("subject"), *(names if isinstance(names, list) else ()))
        if isinstance(name, str) and eligible_entity_name(name)
    )


_BARE_FACT_DENIAL = re.compile(
    r"(?:不是|并非|绝非|不再使用|不再用|不用|没用|没有用)"
    r"|\b(?:is\s+not|isn['’]t|are\s+not|aren['’]t|does\s+not\s+use|doesn['’]t\s+use"
    r"|no\s+longer\s+(?:uses?|runs?|hosts?|lives?|posts?)|never\s+uses?)\b",
    re.I,
)
_DENIAL_CONTRAST = re.compile(
    r"而是|改用|改为|改成|换成|换用|换为|实际(?:上)?是|其实是|\b(?:but|instead|rather|actually)\b",
    re.I,
)


def _entity_attribute_terms(question: str) -> set[str]:
    """Return non-name asked terms when ``question`` targets named entities alongside a specific attribute."""
    names = _question_names(question)
    if not names:
        return set()
    name_terms = {term for name in names for term in lexical_terms(name)}
    asked = set(asked_terms(question)) or set(meaningful_query_terms(question))
    return asked - name_terms


def _claim_matches_attribute(obj: RetrievedObject, matched: set[str], attr_terms: set[str]) -> bool:
    """Prevent entity-only claim matches from acting as anchors when the question asks a specific attribute."""
    if not attr_terms:
        return bool(matched)
    stemmed_attr = _stemmed_terms(attr_terms)
    if stemmed_attr.intersection(_stemmed_terms(matched)):
        return True
    return bool(stemmed_attr.intersection(_stemmed_terms(lexical_terms(statement_text(obj)))))


def _is_unasserted_raw_event(obj: RetrievedObject) -> bool:
    """Identify cross-session raw human events that only suppose, quote, or deny a fact."""
    if obj.kind != "event" or obj.origin != "human_direct":
        return False
    text = obj.content.strip()
    if not text:
        return False
    if (
        attributed_to_another(text)
        or pasted_claim_evidence(text, text, start=0, end=len(text))
        or not _asserted(text).strip()
    ):
        return True
    if len(text) > 240 or first_person_reference(text) or _DENIAL_CONTRAST.search(text):
        return False
    sentences = [part.strip() for part in SENTENCE_BREAK.split(text) if part.strip()]
    return bool(sentences) and all(_BARE_FACT_DENIAL.search(sentence) is not None for sentence in sentences)


def _slot_report_claim_entries(tx, pool, working, same_session, names, terms, *, model_off: bool) -> dict:
    """Collect comparable claim entries in ``pool`` for cross-version freshness ordering."""
    entries = {}
    for cand, obj in pool:
        if (
            obj.kind != "claim"
            or obj.origin != "human_direct"
            or cand.key in same_session
            or cand.source in {"exact_ref", "recent_raw"}
            or not allowed(tx, "claim", obj.ref, automatic=working.automatic_injection)
        ):
            continue
        stamp = _report_timestamp(dict(obj.metadata).get("occurred_at"))
        version = tx.claims.version(obj.ref, obj.revision)
        if not stamp or version is None or version.payload.get("kind") != "fact" or not states_a_value(version):
            continue
        payload = version.payload
        value = payload.get("value_text")
        if (
            payload.get("conditions")
            or not names.intersection(_named_subjects(payload))
            or not isinstance(value, str)
            or (model_off and not terms.intersection(meaningful_query_terms(payload.get("predicate", ""))))
            or (
                version.state != "active"
                and not (
                    version.state == "proposed"
                    and version.reason in {"different_source_principal", "fact_entailment_unproved"}
                )
            )
        ):
            continue
        entries[cand.key] = (obj.ref, stamp, value)
    return entries


def _current_slot_reports(tx, pool, working, same_session, *, model_off: bool) -> dict:
    """Identify independently reported values of the same named property using visible claim lineage."""
    names = {name.casefold() for name in _question_names(working.query)}
    if not names or not _ranks_current_values(working) or working.focus_refs or _asks_for_assistant(working.query):
        return {}
    review = {cand.key: obj for cand, obj in pool}
    terms = set(meaningful_query_terms(working.query))
    reports = _slot_report_claim_entries(tx, pool, working, same_session, names, terms, model_off=model_off)
    events = [
        obj
        for cand, obj in pool
        if obj.kind == "event"
        and obj.origin == "human_direct"
        and obj.temporal_status == "current"
        and cand.key not in same_session
        and cand.source not in {"exact_ref", "recent_raw"}
        and names.intersection(lexical_terms(obj.content))
        and not _is_bare_prompt(obj.content)
        and not CONDITIONAL.match(obj.content.lstrip())
        and not uncertain_turn_outcome(obj.content)
    ]
    if not events or (len(events) < 2 and not reports):
        return {}
    support = lineage.supported_claims(tx._check(), [(obj.ref, obj.revision) for obj in events])
    for obj in events:
        stamp = _report_timestamp(dict(obj.metadata).get("occurred_at"))
        source = tx.source(obj.ref, obj.revision)
        if not stamp or source is None or not verified_human_principal_ref(source.event.get("source_principal")):
            continue
        slots = {}
        for ref, revision in support.get((obj.ref, obj.revision), ()):
            if not allowed(tx, "claim", ref, automatic=working.automatic_injection):
                continue
            version = tx.claims.version(ref, revision)
            if version is None or version.payload.get("kind") != "fact" or not states_a_value(version):
                continue
            payload = version.payload
            value = payload.get("value_text")
            if (
                (source.scope_id, source.project_id, source.branch_id)
                != (version.scope_id, version.project_id, version.branch_id)
                or payload.get("conditions")
                or not names.intersection(_named_subjects(payload))
                or not isinstance(value, str)
                or not bound_literal(obj.content, value)
                or (model_off and not terms.intersection(meaningful_query_terms(payload.get("predicate", ""))))
                or (
                    version.state != "active"
                    and not (
                        version.state == "proposed"
                        and version.reason in {"different_source_principal", "fact_entailment_unproved"}
                    )
                )
            ):
                continue
            slots[ref] = revision, value
        if len(slots) != 1:
            continue
        ref, (revision, value) = next(iter(slots.items()))
        evidence = (ref, stamp, value)
        reports[("event", obj.ref, obj.revision)] = evidence
        key = ("claim", ref, revision)
        claim = review.get(key)
        if claim is not None and claim.evidence_refs == (f"{obj.ref}@{obj.revision}",) and key not in same_session:
            reports[key] = evidence
    return reports


def _report_timestamp(value: object) -> str | None:
    """Normalize comparable instants and skip reports without a valid timestamp."""
    try:
        return utc_timestamp(value)
    except ContractError:
        return None


def _order_current_reports(ranked, reports, verdict, backend, *, model_free: bool = False):
    """Break close relevance ties within one property by when its independent reports were made."""
    direct = backend == "off" or (model_free and backend in {None, "clue_fallback"})
    if not reports or (not direct and backend != "local_onnx"):
        return ranked
    approved = set(verdict.kept_keys) if verdict is not None else set()
    groups = {}
    for position, (candidate, _) in enumerate(ranked):
        report = reports.get(candidate.key)
        scored = isinstance(candidate, RerankedCandidate) and candidate.rerank_score is not None
        if report and (direct or scored and candidate.key in approved):
            groups.setdefault(report[0], []).append((position, candidate, report))
    ranked = list(ranked)
    duplicates = set()
    for group in groups.values():
        first, older, (_, old_time, old_value) = group[0]
        last, newer, (_, new_time, new_value) = max(group, key=lambda item: (item[2][1], item[1].kind == "event"))
        if new_time <= old_time or new_value == old_value:
            continue
        if not direct and abs(older.rerank_score - newer.rerank_score) > 0.12:
            continue
        ranked[first], ranked[last] = ranked[last], ranked[first]
        # The packet puts a claim ahead of its raw duplicate. Keep the older
        # assertion once, behind the newer independent source.
        if older.kind == "claim":
            duplicates.update(ranked[last][1].evidence_refs)
    return [pair for pair in ranked if pair[0].kind != "event" or f"{pair[0].ref}@{pair[0].revision}" not in duplicates]


def _owns_preference(payload: dict, working: SearchContext) -> bool:
    """Allow a bound personal subject or a rule explicitly scoped to the current project."""
    subject = payload.get("subject")
    if not _subject_visible_to_current_principal(subject, working):
        return False
    return isinstance(subject, str) and (
        subject.startswith("principal:human:") or subject == working.trusted_context.project_id
    )


def _personal_slot_requested(payload: dict, terms: set[str], *, partial_value: bool = False) -> bool:
    """Match the requested property or a value offered as a choice in the question."""
    predicate, value = payload.get("predicate"), payload.get("value_text")
    if isinstance(predicate, str) and terms.intersection(lexical_terms(predicate)):
        return True
    value_terms = set(meaningful_query_terms(value)) if isinstance(value, str) else set()
    return bool(value_terms and (terms.intersection(value_terms) if partial_value else value_terms <= terms))


def _personal_topic_terms(question: str) -> set[str]:
    """Expand inflections and short CJK spans for matching a profile's canonical property name."""
    terms = set(asked_terms(question)) - {"me", "my", "mine", "myself", "like", "prefer", "preferred"}
    variants = set(synonym_expansions(question))
    for term in terms:
        if term.isascii() and term.isalpha() and len(term) >= 4:
            variants.update((term + "s", term + "ing"))
            if term.endswith("s"):
                variants.add(term[:-1])
    # A lexical bigram may be separated by one modifier in a short question.
    if len(question) <= 24:
        variants.update(
            a + c
            for a, b, c in zip(question, question[1:], question[2:], strict=False)
            if a + b in terms and b + c in terms
        )
    return terms | variants


_IMPLICIT_CONDITION_QUESTION = re.compile(r"(?:时|的时候)\s*(?:能不能|能否|可不可以|是否可以)")


def _personal_query(working: SearchContext, question: str, *, allow_implicit: bool = False) -> bool:
    """Use the verified profile for a personal question with no named external target or past scope."""
    return (
        working.mode in {"auto", "current"}
        and _ranks_current_values(working)
        and not working.focus_refs
        and profile_owner(working.trusted_context) is not None
        and not _question_names(question)
        and not hard_identifiers(question)
        and not _asks_for_assistant(question)
        and not asks_what_was_said(question)
        and asks_without_answering(question)
        and (
            first_person_reference(question)
            or (allow_implicit and _IMPLICIT_CONDITION_QUESTION.search(question) is not None)
        )
    )


def _points_to(candidate: CandidateRef, working: SearchContext) -> bool:
    return (
        candidate.source == "exact_ref"
        or candidate.ref in working.focus_refs
        or f"{candidate.ref}@{candidate.revision}" in working.focus_refs
    )


_PERSONAL_REPORT = re.compile(
    r"喜欢|偏好|习惯|爱好|过敏|不吃|不喝|讨厌|受不了|我的要求|我的约束|"
    r"\b(?:I\s+(?:(?:really|always|usually|often|never|sometimes)\s+)*(?:prefer|like|dislike|enjoy|love|hate)"
    r"|my\s+(?:preference|habit|requirement)|(?:cannot|can['’]t)\s+stand)\b",
    re.I,
)


def _personal_report(text: str) -> bool:
    """Recognize self-reports while allowing first-person accounts of ordinary project work."""
    if not first_person_reference(text):
        return False
    return _PERSONAL_REPORT.search(text) is not None or any(
        self_report_bound(clause, clause, kind="fact")
        for part in re.split(r"[。！？.!?;\n]+", text)
        if (clause := part.strip())
    )


def _preference_report_topic(obj, payload, terms, working) -> str:
    """Supply an independently nominated property as context for an indirect personal report."""
    predicate, conditions = payload.get("predicate"), payload.get("conditions")
    if (
        obj.kind != "event"
        or not isinstance(predicate, str)
        or not terms.intersection(lexical_terms(predicate))
        or _PERSONAL_REPORT.search(obj.content)
        or (conditions and not _conditions_apply(conditions, working))
    ):
        return ""
    return scrub_for_external_gatekeeper(predicate).strip()[:96]


def _foreign_preference_source(tx, obj, working, owner, *, personal_question: bool) -> bool:
    """Apply speaker ownership to a raw turn as well as to its derived preference."""
    source = tx.source(obj.ref, obj.revision)
    if source is None:
        return False
    speaker = verified_human_principal_ref(source.event.get("source_principal"))
    if speaker is not None and speaker == owner:
        return False
    if speaker is not None and (personal_question or _personal_report(obj.content)):
        return True
    if speaker is None and owner is None:
        return False
    links = tx.remembered(
        ("supported_claims", obj.ref, obj.revision),
        lambda: lineage.supported_claims(tx._check(), ((obj.ref, obj.revision),)).get((obj.ref, obj.revision), ()),
    )
    return any(
        version.payload.get("kind") in {"preference", "constraint"} and not _owns_preference(version.payload, working)
        for ref, revision in links
        if (version := tx.claims.version(ref, revision)) is not None
    )


def _unbound_episode_matches(tx, candidate, obj, working) -> bool:
    """Bind projectless task evidence to the exact session or requested task series."""
    trusted = working.trusted_context
    if obj.evidence_refs and all(
        same_source_session(tx.source(*parse_source_ref(ref)), trusted) for ref in obj.evidence_refs
    ):
        return True
    if not trusted.task_anchor:
        return False
    anchored = tx.remembered(
        ("recall_task_anchor", trusted.task_anchor),
        lambda: frozenset(tuple(row) for rows in _task_windows(tx, working, project_only=True) for row in rows),
    )
    return (candidate.ref, candidate.revision) in anchored


def _eligible_automatic_pairs(tx, pairs, working, question):
    """Keep the same ownership and episode boundary for model review and packet release."""
    if not working.automatic_injection:
        return pairs
    owner = profile_owner(working.trusted_context)
    personal_question = _personal_query(working, question)

    def admitted(candidate, obj):
        if _points_to(candidate, working):
            return True
        if obj.kind == "claim":
            payload = optional_json(obj.content)
            return (
                not isinstance(payload, dict)
                or payload.get("kind") not in {"preference", "constraint"}
                or _owns_preference(payload, working)
            )
        if obj.kind == "event" and obj.origin == "human_direct":
            return not _foreign_preference_source(tx, obj, working, owner, personal_question=personal_question)
        if obj.kind == "episode" and working.trusted_context.project_id is None:
            return _unbound_episode_matches(tx, candidate, obj, working)
        return True

    eligible = [pair for pair in pairs if admitted(*pair)]
    note_removed(pairs, eligible, "auto_ownership_or_task")
    return eligible


def _structured_evidence(obj: RetrievedObject, working: SearchContext) -> bool:
    """Require a live record with accessible evidence before relaxing model admission."""
    if obj.temporal_status != "current" or not obj.evidence_refs or replacements(obj):
        return False
    if obj.origin == "inductive_observation":
        return False
    if obj.kind == "episode":
        return _resumes(obj)
    return (
        obj.kind in {"claim", "procedure"}
        and dict(obj.metadata).get("state") == "active"
        and not _unmatched_auto_claim_condition(obj, working)
    )


def _matches_replacement_property(obj: RetrievedObject, question: str) -> bool:
    """Require attribute evidence in the replacement independently of the old source."""
    names = {term for name in _question_names(question) for term in lexical_terms(name)}
    attributes = set(asked_terms(question)) - names
    subject, possessive, property_question = question.partition("的")
    if possessive and not names and 1 < len(subject) <= 24:
        # A shared Chinese subject can match its own bigrams even when the value concerns another property.
        attributes = set(asked_terms(property_question)) or attributes
    if obj.kind in {"claim", "procedure"}:
        payload = optional_json(obj.content)
        predicate = payload.get("predicate", "") if isinstance(payload, dict) else ""
        return isinstance(predicate, str) and bool(attributes.intersection(lexical_terms(predicate)))
    return bool(attributes.intersection(_matched_statement_terms(question, obj)))


def _fitting_join_keys(chains, pool, leading, working) -> dict:
    """Admit only whole visible chains that fit alongside explicitly requested evidence."""
    joined = {}
    for chain in chains:
        group = joined | dict.fromkeys(chain)
        keys = group.keys() | leading
        if (
            len(keys) <= working.limits.max_items
            and pool.keys() >= keys
            and sum(estimate_tokens(pool[key][1].content) for key in keys) <= working.limits.budget_tokens
        ):
            joined = group
    return joined


def _ordered_join_group(ranked, joined, working):
    """Put a complete evidence group after explicit refs and before ordinary hits."""
    return [
        *(pair for pair in ranked if _points_to(pair[0], working) and pair[0].key not in joined),
        *joined.values(),
        *(pair for pair in ranked if not _points_to(pair[0], working) and pair[0].key not in joined),
    ]


def _event_occurred_epoch(obj: RetrievedObject) -> float | None:
    stamp = dict(obj.metadata).get("occurred_at")
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(utc_timestamp(stamp)).timestamp()
    except ContractError:
        return None


def _asserted_slot_event(obj: RetrievedObject) -> bool:
    """Whether ``obj`` is a live, positively asserted direct event eligible to supersede older facts on its slot."""
    return (
        obj.kind == "event"
        and obj.origin in _DIRECT_EVENT_ORIGINS
        and obj.temporal_status == "current"
        and not replacements(obj)
        and not _is_bare_prompt_event(obj)
        and not _is_unasserted_raw_event(obj)
        and not uncertain_turn_outcome(obj.content)
        and CONDITIONAL.match(obj.content.lstrip()) is None
        and not is_negated_statement(obj.content)
    )


def _dedup_latest_slot_events(
    pairs: list[tuple[CandidateRef, RetrievedObject]],
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Keep only the newest asserted direct event when multiple short facts update the same slot."""
    max_ts: dict[str, float] = {}
    for _, obj in pairs:
        if not _asserted_slot_event(obj):
            continue
        slot = statement_slot_key(obj.content)
        ts = _event_occurred_epoch(obj) if slot is not None else None
        if slot is not None and ts is not None and (slot not in max_ts or ts > max_ts[slot]):
            max_ts[slot] = ts
    if not max_ts:
        return list(pairs)
    kept: list[tuple[CandidateRef, RetrievedObject]] = []
    for cand, obj in pairs:
        if _asserted_slot_event(obj):
            slot = statement_slot_key(obj.content)
            ts = _event_occurred_epoch(obj) if slot is not None else None
            if slot is not None and ts is not None and slot in max_ts and ts < max_ts[slot]:
                continue
        kept.append((cand, obj))
    return kept


def _semantic_term_stem(term: str) -> str:
    """Fold basic English derivational pairs (citizenship/citizen, birthplace/born) for uncovered-term checks."""
    base = _english_stem(term) if term.isascii() and term.isalpha() and len(term) >= 4 else term
    aliases = {
        "citizenship": "citizen",
        "birthplac": "born",
        "birth": "born",
        "educat": "university",
        "education": "university",
        "partn": "spous",
        "marri": "spous",
        "death": "died",
        "pass": "died",
        "origin": "creat",
        "creator": "creat",
        "spoken": "languag",
        "speak": "languag",
        "written": "languag",
        "faith": "religion",
        "titl": "field",
        "occupation": "field",
        "profession": "field",
        "job": "field",
        "ceo": "executiv",
        "director": "manag",
    }
    return aliases.get(base, base)


def _question_semantic_stems(text: str) -> set[str]:
    return {_semantic_term_stem(t) for t in asked_terms(text) or meaningful_query_terms(text)}


def _text_semantic_stems(text: str) -> set[str]:
    return {_semantic_term_stem(t) for t in lexical_terms(text)}


def _dedup_current_slot_conflicts(
    pairs: list[tuple[CandidateRef, RetrievedObject]],
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Drop older direct events on the same factual slot and stale claims superseded by a newer direct event."""
    deduped = _dedup_latest_slot_events(pairs)
    newest_slots: list[tuple[str, set[str], float, str]] = []
    for _, obj in deduped:
        if not _asserted_slot_event(obj):
            continue
        slot = statement_slot_key(obj.content)
        ts = _event_occurred_epoch(obj) if slot is not None else None
        if slot is not None and ts is not None:
            slot_stems = _stemmed_terms(asked_terms(slot) or meaningful_query_terms(slot))
            newest_slots.append((slot, slot_stems, ts, obj.content.casefold()))
    if not newest_slots:
        return deduped
    out: list[tuple[CandidateRef, RetrievedObject]] = []
    for cand, obj in deduped:
        if obj.kind == "claim":
            claim_ts = _event_occurred_epoch(obj)
            payload = optional_json(obj.content) if claim_ts is not None else None
            if isinstance(payload, dict) and payload.get("kind") == "fact":
                names = _named_subjects(payload)
                name_stems = _stemmed_terms(term for name in names for term in lexical_terms(name))
                pred_terms = _stemmed_terms(asked_terms(str(payload.get("predicate") or ""))) - name_stems
                val = str(payload.get("value_text") or "").strip().casefold()
                if (
                    claim_ts is not None
                    and names
                    and pred_terms
                    and val
                    and any(
                        claim_ts < ev_ts
                        and any(next(_mention_spans(slot, name), None) is not None for name in names)
                        and bool(pred_terms.intersection(slot_stems))
                        and val not in ev_text
                        for slot, slot_stems, ev_ts, ev_text in newest_slots
                    )
                ):
                    continue
        out.append((cand, obj))
    return out


def _filter_superseded_slot_peers(
    ranked: list[tuple[CandidateRef, RetrievedObject]],
    joined_keys: dict[tuple[str, str, int], tuple[CandidateRef, RetrievedObject]],
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Drop older same-slot events that directly contradict a newer event inside an approved multi-hop chain."""
    chain_slots: dict[str, float] = {}
    for _, obj in joined_keys.values():
        if _asserted_slot_event(obj):
            slot = statement_slot_key(obj.content)
            ts = _event_occurred_epoch(obj) if slot is not None else None
            if slot is not None and ts is not None and (slot not in chain_slots or ts > chain_slots[slot]):
                chain_slots[slot] = ts
    if not chain_slots:
        return ranked
    out: list[tuple[CandidateRef, RetrievedObject]] = []
    for cand, obj in ranked:
        if cand.key not in joined_keys and _asserted_slot_event(obj):
            slot = statement_slot_key(obj.content)
            peer_ts = _event_occurred_epoch(obj) if slot is not None else None
            if slot is not None and peer_ts is not None and slot in chain_slots and peer_ts < chain_slots[slot]:
                continue
        out.append((cand, obj))
    return out


def _fetch_join_hop_candidates(known, prev_content, bridges, terms, uncovered, raw_asked, sources, *, sparse: bool):
    """Fetch next-hop join candidates via pure bridge terms, plus a guided query on hub entities (>= 12 hits)."""
    if sparse:
        return [*known.values(), *((cand, None) for cand in sources(prev_content, terms, per_hop_limit=4))]
    bridge_q = " ".join(bridges[:3]) if bridges else prev_content
    fetched = list(sources(bridge_q, terms, per_hop_limit=24))
    if len(fetched) >= 12 and uncovered:
        uncovered_raw = tuple(t for t in raw_asked if _semantic_term_stem(t) in uncovered)
        guided_q = f"{bridge_q} {' '.join(uncovered_raw)}".strip()
        fetched.extend(sources(guided_q, frozenset((*terms, *uncovered_raw)), per_hop_limit=16))
    return [*known.values(), *((cand, None) for cand in fetched)]


def _filter_join_hops(hop_cands, prev_content, covered_text, used_slots, visited, evidence):
    """Keep unique join-eligible next hops whose slot has not already appeared in the chain."""
    matched: list[tuple[CandidateRef, RetrievedObject]] = []
    seen: set[tuple[str, str, int]] = set()
    for cand, _ in hop_cands:
        if cand.key in visited or cand.key in seen:
            continue
        seen.add(cand.key)
        obj = evidence(cand)
        if obj is None or not joins_statement(prev_content, obj.content, covered_text):
            continue
        slot = statement_slot_key(obj.content)
        if slot is not None and slot in used_slots:
            continue
        matched.append((cand, obj))
    return matched


def _rank_compositional_hops(matched_hops, uncovered, bridges):
    """Deduplicate same-slot hop updates and rank by uncovered question-stem hits, bridge match, and recency."""
    deduped = _dedup_latest_slot_events(matched_hops)
    bridge_folded = tuple(b.casefold() for b in bridges[:3])
    deduped.sort(
        key=lambda pair: (
            len(uncovered.intersection(_text_semantic_stems(pair[1].content))),
            any(b in pair[1].content.casefold() for b in bridge_folded),
            ts if (ts := _event_occurred_epoch(pair[1])) is not None else float("-inf"),
        ),
        reverse=True,
    )
    return deduped


def _collect_alt_terminal_chains(chain, matched_hops, uncovered, alt_chains) -> None:
    """Keep up to two distinct-slot alternate terminal branches when a hub entity has competing attributes."""
    if len(matched_hops) < 2 or len(alt_chains) >= 2:
        return
    top_slot = statement_slot_key(matched_hops[0][1].content)
    for alt in matched_hops[1:3]:
        alt_slot = statement_slot_key(alt[1].content)
        if (
            (top_slot is None or alt_slot != top_slot)
            and uncovered.intersection(_text_semantic_stems(alt[1].content))
            and len(alt_chains) < 2
        ):
            alt_chains.append([*chain, alt])


@dataclass(frozen=True)
class _JoinEnv:
    question: str
    q_stems: set[str]
    raw_asked: tuple[str, ...]
    known: dict
    sources: Any
    evidence: Any
    compositional: bool
    sparse: bool
    max_hops: int


def _register_join_chains(
    chains: list[tuple[tuple[str, str, int], ...]],
    chain: list[tuple[CandidateRef, RetrievedObject]],
    alt_chains: list[list[tuple[CandidateRef, RetrievedObject]]],
    *,
    seed: CandidateRef,
    known: dict,
    hydrated: list[tuple[CandidateRef, RetrievedObject]],
    rrf_k: int,
    compositional: bool,
) -> None:
    """Insert newly discovered hop objects into ``hydrated`` and emit candidate chain tuples."""
    for full_chain in (chain, *alt_chains):
        for index, (cand, obj) in enumerate(full_chain):
            if cand.key not in known:
                ranked = replace(
                    cand,
                    source="relation" if index else cand.source,
                    fusion_score=(seed.fusion_score or rrf_score((1,), k=rrf_k)) / (index + 1),
                )
                known[cand.key] = (ranked, obj)
                hydrated.append((ranked, obj))
    if compositional and len(chain) > 2:
        chains.extend(tuple(cand.key for cand, _ in chain[:end]) for end in range(len(chain), 1, -1))
    else:
        chains.append(tuple(cand.key for cand, _ in chain))
    for alt_chain in alt_chains:
        key_tuple = tuple(cand.key for cand, _ in alt_chain)
        if key_tuple not in chains:
            chains.append(key_tuple)


def _joinable_event(candidate, obj, working) -> bool:
    """Multi-hop joins require a concise, current direct assertion from its original source."""
    return (
        obj is not None
        and obj.kind == "event"
        and obj.origin in _DIRECT_EVENT_ORIGINS
        and obj.temporal_status == "current"
        and not replacements(obj)
        and f"{candidate.ref}@{candidate.revision}" not in working.current_source_refs
        and 0 < len(obj.content) <= 360
        and not _is_bare_prompt_event(obj)
        and not _is_unasserted_raw_event(obj)
        and CONDITIONAL.match(obj.content.lstrip()) is None
        and not uncertain_turn_outcome(obj.content)
        and not is_negated_statement(obj.content)
    )


_DIRECT_EVENT_ORIGINS = frozenset({"human_direct", "external_document"})


def _english_stem(word: str) -> str:
    """Fold simple English inflections on ASCII words so plural/verb forms match their base."""
    if len(word) >= 5 and word.endswith("ies"):
        return f"{word[:-3]}y"
    for suffix in ("ing", "ed", "es", "er", "s"):
        if len(word) - len(suffix) >= 4 and word.endswith(suffix):
            base = word[: -len(suffix)]
            return base[:-1] if len(base) >= 5 and base.endswith("e") else base
    return word[:-1] if len(word) >= 5 and word.endswith("e") else word


def _stemmed_terms(words) -> set[str]:
    return {_english_stem(w) if w.isascii() and w.isalpha() and len(w) >= 4 else w for w in words}


def _model_free_event_anchor(tx, candidate, obj, working, terms) -> bool:
    """Keep a first-hand source with a distinctive topic match in model-free recall."""
    technical_codes = any(
        not ("-" in token and token.replace("-", "").isalpha()) for token in code_identifiers(working.query)
    )
    if (
        obj.kind != "event"
        or obj.origin != "human_direct"
        or candidate.source not in {"lexical", "dated", "vector"}
        or technical_codes
        or not terms
        or _is_bare_prompt(obj.content)
        or CONDITIONAL.match(obj.content.lstrip())
    ):
        return False
    names = _question_names(working.query)
    if names and not any(name.casefold() in lexical_terms(obj.content) for name in names):
        return False
    principal = working.trusted_context.source_principal
    if principal is None or principal.kind != "human" or principal.resolution != "verified":
        return False
    source = tx.source(obj.ref, obj.revision)
    speaker = verified_human_principal_ref(source.event.get("source_principal")) if source is not None else None
    if speaker is None:
        return False
    if not names and speaker != principal.principal_ref:
        return False
    if len(terms) < 2:
        name_folded = {name.casefold() for name in names}
        extra_stems = {
            _english_stem(word)
            for word in meaningful_query_terms(working.query)
            if word.isascii() and word.isalpha() and len(word) >= 4 and word not in name_folded
        }
        content_stems = {
            _english_stem(word)
            for word in lexical_terms(obj.content)
            if word.isascii() and word.isalpha() and len(word) >= 4
        }
        if not (names and extra_stems & content_stems):
            freqs, size = _corpus_term_stats(tx, working.query)
            return owner_statement_anchor(tx, candidate, working, working.query, freqs, size)
    return True


def _complementary_relations(review_pool, parents, kept, incompatible, question):
    """Follow recorded edges from retained seeds when the neighbor answers another part."""
    coverage = {cand.key: set(_matched_statement_terms(question, obj)) for cand, obj in review_pool}
    bridges = set()
    for _ in range(2):
        for cand, obj in review_pool:
            parent = parents.get(cand.key)
            if (
                cand.source == "relation"
                and cand.key not in kept | bridges | incompatible
                and obj.temporal_status == "current"
                and obj.origin in {"human_direct", "external_document"}
                and not replacements(obj)
                and not (obj.kind == "event" and uncertain_turn_outcome(obj.content))
                and parent in kept | bridges
                and coverage[cand.key] - coverage[parent]
            ):
                coverage[cand.key].update(coverage[parent])
                bridges.add(cand.key)
    return bridges


def _calibrated_relevance(
    score: float,
    obj: RetrievedObject,
    *,
    same_session: bool,
    assistant_question: bool = False,
    personal_question: bool = False,
) -> float:
    """Adjust close scores only after raw relevance establishes a potential match."""
    if score < 0.30:
        return score
    current_record = (
        obj.kind in {"claim", "procedure", "episode"}
        and obj.temporal_status == "current"
        and dict(obj.metadata).get("state") in {"active", None}
    )
    unasserted = not same_session and _is_unasserted_raw_event(obj)
    assertive_human = (
        obj.kind == "event"
        and obj.origin in _DIRECT_EVENT_ORIGINS
        and not unasserted
        and not _is_bare_prompt_event(obj)
    )
    unpaired_retelling = _assistant_reply(obj) and not assistant_question and "turn_prompt" not in dict(obj.metadata)
    if personal_question and not assistant_question and _assistant_reply(obj):
        authority = -0.15
    elif unasserted:
        authority = -0.08
    elif current_record:
        authority = 0.03
    elif assertive_human:
        authority = 0.025
    elif unpaired_retelling:
        authority = -0.01
    else:
        authority = 0.0
    return score + authority + (0.02 if same_session else 0.0)


def _cand_semantic(cand: CandidateRef) -> float | None:
    """Return the fused semantic similarity even when lexical ranked ahead of vector in RRF representative selection."""
    return cand.semantic_score if cand.semantic_score is not None else cand.vector_score


def _event_session_id(tx, obj: RetrievedObject) -> str:
    if obj.kind != "event":
        return ""
    src = tx.source(obj.ref, obj.revision)
    return src.session_id if src is not None else ""


def _review_pool_fits(
    tx,
    obj: RetrievedObject,
    session_counts: dict[tuple[str, str], int],
    *,
    per_session: int,
    counts: tuple[int, int] | None = None,
    limits: tuple[int, int] | None = None,
) -> bool:
    sid = _event_session_id(tx, obj)
    if sid and session_counts.get((sid, obj.origin), 0) >= per_session:
        return False
    if counts is None or limits is None:
        return True
    tail_claims, asst_count = counts
    max_tail_claims, max_assistant = limits
    if obj.kind != "event" and tail_claims >= max_tail_claims:
        return False
    return not (obj.kind == "event" and obj.origin == "assistant_visible" and asst_count >= max_assistant)


def _fill_review_pool(
    tx,
    pool: list[tuple[CandidateRef, RetrievedObject]],
    *,
    limits: tuple[int, int, int, int, int],
    assistant_question: bool,
    protected_keys: frozenset[tuple[str, str, int]],
    protected_groups: tuple[tuple[tuple[str, str, int], ...], ...] = (),
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Select head fusion hits, atomic protected join chains, side keys, semantic events, and diverse session slots."""
    limit, preserve_head, vector_slots, per_session, max_assistant = limits
    if len(pool) <= limit:
        return pool
    selected: list[tuple[CandidateRef, RetrievedObject]] = []
    picked: set[tuple[str, str, int]] = set()
    session_counts: dict[tuple[str, str], int] = {}
    asst_count = 0

    def take(pair: tuple[CandidateRef, RetrievedObject]) -> None:
        nonlocal asst_count
        cand, obj = pair
        selected.append(pair)
        picked.add(cand.key)
        if sid := _event_session_id(tx, obj):
            skey = (sid, obj.origin)
            session_counts[skey] = session_counts.get(skey, 0) + 1
        asst_count += int(obj.kind == "event" and obj.origin == "assistant_visible")

    _take_review_head(
        pool, take, preserve_head=preserve_head, assistant_question=assistant_question, asst_ref=lambda: asst_count
    )
    protected_budget = 8
    if protected_groups:
        by_key = {pair[0].key: pair for pair in pool}
        for group in protected_groups:
            if not all(key in by_key for key in group):
                continue
            missing = [by_key[key] for key in group if key not in picked]
            if len(missing) <= protected_budget and len(selected) + len(missing) <= limit:
                for pair in missing:
                    take(pair)
                protected_budget -= len(missing)
    if protected_keys and protected_budget > 0:
        for pair in [p for p in pool if p[0].key in protected_keys and p[0].key not in picked][:protected_budget]:
            if len(selected) >= limit:
                break
            take(pair)
    vec_origins = _DIRECT_EVENT_ORIGINS | {"assistant_visible"} if assistant_question else _DIRECT_EVENT_ORIGINS
    vec_pairs = sorted(
        (
            pair
            for pair in pool
            if pair[0].key not in picked
            and _cand_semantic(pair[0]) is not None
            and pair[1].kind == "event"
            and pair[1].origin in vec_origins
        ),
        key=lambda pair: -(_cand_semantic(pair[0]) or 0.0),
    )
    vec_added = 0
    for pair in vec_pairs:
        if len(selected) >= limit or vec_added >= vector_slots:
            break
        if _review_pool_fits(tx, pair[1], session_counts, per_session=per_session):
            take(pair)
            vec_added += 1
    deferred = _take_review_tail(
        tx,
        pool,
        (picked, selected, session_counts),
        take,
        (limit, per_session, limit if assistant_question else max_assistant),
        asst_ref=lambda: asst_count,
    )
    need = max(0, limit - len(selected))
    return [*selected, *deferred[:need], *deferred[need:]]


def _take_review_head(pool, take, *, preserve_head: int, assistant_question: bool, asst_ref) -> None:
    head_asst_cap = preserve_head if assistant_question else 3
    head_claims = 0
    count = 0
    for pair in pool:
        if count >= preserve_head:
            break
        obj = pair[1]
        if obj.kind == "event" and obj.origin == "assistant_visible" and asst_ref() >= head_asst_cap:
            continue
        if obj.kind != "event" and head_claims >= 3:
            continue
        take(pair)
        count += 1
        head_claims += int(obj.kind != "event")


def _take_review_tail(
    tx,
    pool,
    state: tuple[set[tuple[str, str, int]], list[tuple[CandidateRef, RetrievedObject]], dict[tuple[str, str], int]],
    take,
    bounds: tuple[int, int, int],
    *,
    asst_ref,
) -> list[tuple[CandidateRef, RetrievedObject]]:
    picked, selected, session_counts = state
    limit, per_session, effective_max_asst = bounds
    deferred: list[tuple[CandidateRef, RetrievedObject]] = []
    tail_claims = 0
    for pair in pool:
        if pair[0].key in picked:
            continue
        if len(selected) < limit and _review_pool_fits(
            tx,
            pair[1],
            session_counts,
            per_session=per_session,
            counts=(tail_claims, asst_ref()),
            limits=(4, effective_max_asst),
        ):
            take(pair)
            tail_claims += int(pair[1].kind != "event")
        else:
            deferred.append(pair)
    return deferred


def _select_review_pool(
    tx,
    pool: list[tuple[CandidateRef, RetrievedObject]],
    *,
    limit: int = MAX_GATEKEEPER_CANDIDATES,
    preserve_head: int = 6,
    vector_slots: int = 12,
    per_session: int = 3,
    max_assistant: int = 8,
    assistant_question: bool = False,
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Keep top fusion hits, semantic direct events, and diverse session slots in the review pool."""
    return _fill_review_pool(
        tx,
        pool,
        limits=(limit, preserve_head, vector_slots, per_session, max_assistant),
        assistant_question=assistant_question,
        protected_keys=frozenset(),
    )


def _incompatible_wrong_entity_events(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    question: str,
    same_session: frozenset[tuple[str, str, int]],
    joined: tuple[tuple[tuple[str, str, int], ...], ...],
    target_keys: set[tuple[str, str, int]],
) -> set[tuple[str, str, int]]:
    """Exclude standalone cross-session raw human events clearly naming another entity when a target claim exists."""
    qnames = _question_names(question)
    if not qnames or not target_keys or asks_for_multiple_items(question):
        return set()
    q_folded = tuple(unicodedata.normalize("NFKC", n).casefold() for n in qnames)
    in_joined = {key for chain in joined for key in chain}

    def mentions_target(obj: RetrievedObject) -> bool:
        body = unicodedata.normalize("NFKC", obj.content).casefold()
        return any(next(_mention_spans(body, name), None) is not None for name in q_folded)

    if not any(mentions_target(obj) for _, obj in review_pool):
        return set()
    wrong: set[tuple[str, str, int]] = set()
    for cand, obj in review_pool:
        if (
            obj.kind != "event"
            or obj.origin != "human_direct"
            or cand.source == "exact_ref"
            or cand.key in same_session
            or cand.key in in_joined
        ):
            continue
        if mentions_target(obj):
            continue
        other_names = tuple(
            n for n in _names(obj.content) if unicodedata.normalize("NFKC", n).casefold() not in q_folded
        )
        if other_names:
            wrong.add(cand.key)
    return wrong


def _side_covered(side_terms: frozenset[str], kept_terms: Iterable[str]) -> bool:
    """Require full distinctive-term coverage (or at least two terms) before treating one comparison side as covered."""
    overlap = len(_stemmed_terms(side_terms).intersection(_stemmed_terms(kept_terms)))
    return overlap >= min(2, len(side_terms))


def _content_term_hits(qterms: set[str], obj: RetrievedObject) -> int:
    return len(_stemmed_terms(qterms).intersection(_stemmed_terms(lexical_terms(statement_text(obj)))))


def _complementary_side_keys(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    kept: set[tuple[str, str, int]],
    question: str,
    eligible,
) -> set[tuple[str, str, int]]:
    """Fill the missing side(s) of a two-event temporal/comparison or change-over-time question."""
    added: set[tuple[str, str, int]] = set()
    by_key = {cand.key: (cand, obj) for cand, obj in review_pool}
    qterms = set(meaningful_query_terms(question))
    sides = two_sided_query_terms(question)
    if sides is not None:
        kept_terms = set()
        for key in kept:
            if key in by_key:
                kept_terms.update(lexical_terms(statement_text(by_key[key][1])))
        side_picks: list[tuple[str, str, int]] = []
        for side_terms in sides:
            if kept and _side_covered(side_terms, kept_terms):
                continue
            min_vec = 0.0 if kept else 0.44
            best = max(
                (
                    (
                        len(side_terms.intersection(lexical_terms(statement_text(obj)))),
                        _cand_semantic(cand) or 0.0,
                        scores.get(candidate_score_key(cand.key), 0.0),
                        cand.key,
                    )
                    for cand, obj in review_pool
                    if cand.key not in kept
                    and cand.key not in side_picks
                    and eligible(cand, obj)
                    and obj.kind == "event"
                    and side_terms.intersection(lexical_terms(statement_text(obj)))
                    and (
                        ((sem := _cand_semantic(cand)) is not None and sem >= min_vec)
                        or (kept and _content_term_hits(qterms, obj) >= 2)
                        or _side_covered(side_terms, lexical_terms(statement_text(obj)))
                    )
                    and (
                        kept
                        or _content_term_hits(qterms, obj) >= 2
                        or _side_covered(side_terms, lexical_terms(statement_text(obj)))
                    )
                    and scores.get(candidate_score_key(cand.key), 0.0)
                    >= (0.001 if (not kept or (_cand_semantic(cand) or 0.0) >= 0.46) else 0.005)
                ),
                default=None,
            )
            if best is not None:
                side_picks.append(best[3])
        if kept or len(side_picks) == len(sides):
            added.update(side_picks)
        return added
    if not kept or not asks_for_history_or_change(question):
        return added
    kept_dates = {
        dict(by_key[key][1].metadata).get("occurred_at", "")[:10]
        for key in kept
        if key in by_key
        and by_key[key][1].kind == "event"
        and not _is_bare_prompt_event(by_key[key][1])
        and not _is_unasserted_raw_event(by_key[key][1])
    }
    kept_dates.discard("")
    if not kept_dates:
        return added
    direct_kept = sum(
        1
        for key in kept
        if key in by_key and by_key[key][1].kind == "event" and by_key[key][1].origin in _DIRECT_EVENT_ORIGINS
    )
    if direct_kept >= 5:
        return added
    earliest_kept = min(kept_dates)
    other_day = sorted(
        (
            (
                day < earliest_kept,
                scores.get(candidate_score_key(cand.key), 0.0),
                _cand_semantic(cand) or 0.0,
                cand.key,
            )
            for cand, obj in review_pool
            if cand.key not in kept
            and eligible(cand, obj)
            and obj.kind == "event"
            and (day := dict(obj.metadata).get("occurred_at", "")[:10])
            and day not in kept_dates
            and _content_term_hits(qterms, obj) >= (1 if len(kept_dates) == 1 else 2)
            and (
                ((sem := _cand_semantic(cand)) is not None and sem >= 0.44)
                or scores.get(candidate_score_key(cand.key), 0.0) >= 0.05
            )
            and scores.get(candidate_score_key(cand.key), 0.0) >= 0.03
        ),
        reverse=True,
    )
    if other_day:
        limit = 1 if len(kept_dates) == 1 else min(2, max(0, 6 - direct_kept))
        added.update(item[3] for item in other_day[:limit])
    return added


def _dual_channel_aggregation_keys(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    kept: set[tuple[str, str, int]],
    question: str,
    eligible,
) -> set[tuple[str, str, int]]:
    """Rescue high-agreement lexical+vector or lexical+ONNX records for multi-instance counting/aggregation."""
    by_key = {cand.key: obj for cand, obj in review_pool}
    direct_count = sum(
        1
        for key in kept
        if (o := by_key.get(key)) is not None and o.kind == "event" and o.origin in _DIRECT_EVENT_ORIGINS
    )
    if direct_count >= 5:
        return set()
    qterms = set(meaningful_query_terms(question))
    vec_hits = sorted(
        (
            (
                sem,
                scores.get(candidate_score_key(cand.key), 0.0),
                cand.key,
            )
            for cand, obj in review_pool
            if cand.key not in kept
            and eligible(cand, obj)
            and obj.kind == "event"
            and (sem := _cand_semantic(cand)) is not None
            and sem >= 0.46
            and (
                _content_term_hits(qterms, obj) >= 2
                or sem >= 0.62
                or (sem >= 0.60 and scores.get(candidate_score_key(cand.key), 0.0) >= 0.01)
            )
        ),
        reverse=True,
    )
    lex_hits = sorted(
        (
            (
                scores.get(candidate_score_key(cand.key), 0.0),
                _content_term_hits(qterms, obj),
                cand.key,
            )
            for cand, obj in review_pool
            if cand.key not in kept
            and eligible(cand, obj)
            and (obj.kind == "event" or obj.kind == "claim")
            and _cand_semantic(cand) is None
            and not _is_unasserted_raw_event(obj)
            and not _is_bare_prompt_event(obj)
            and _content_term_hits(qterms, obj) >= 2
            and scores.get(candidate_score_key(cand.key), 0.0) >= (0.015 if obj.kind == "claim" else 0.005)
        ),
        reverse=True,
    )
    slots = max(0, 6 - direct_count)
    picked: list[tuple[str, str, int]] = []
    if kept or len(vec_hits) >= 2 or (vec_hits and vec_hits[0][0] >= 0.58):
        picked.extend(key for _, _, key in vec_hits[:slots])
    if len(picked) < slots and (kept or len(lex_hits) >= 2 or (lex_hits and lex_hits[0][0] >= 0.025)):
        seen = set(picked)
        for _, _, key in lex_hits:
            if key not in seen:
                picked.append(key)
                seen.add(key)
                if len(picked) >= slots:
                    break
    return set(picked)


def _named_entity_empty_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    question: str,
    qterms: set[str],
    eligible,
) -> set[tuple[str, str, int]]:
    """Rescue named-entity records with strong vector alignment when the gatekeeper would return empty."""
    qnames = _question_names(question)
    if not qnames:
        return set()
    q_folded = tuple(unicodedata.normalize("NFKC", n).casefold() for n in qnames)
    hits = sorted(
        (
            (scores.get(candidate_score_key(cand.key), 0.0), sem, cand.key)
            for cand, obj in review_pool
            if eligible(cand, obj)
            and (sem := _cand_semantic(cand)) is not None
            and (
                (
                    sem >= 0.48
                    and scores.get(candidate_score_key(cand.key), 0.0) >= 0.05
                    and (_content_term_hits(qterms, obj) >= 2 or sem >= 0.56)
                )
                or (
                    obj.kind == "event"
                    and sem >= 0.52
                    and _content_term_hits(qterms, obj) >= 2
                    and scores.get(candidate_score_key(cand.key), 0.0) >= 0.025
                )
            )
            and any(
                next(_mention_spans(unicodedata.normalize("NFKC", statement_text(obj)).casefold(), name), None)
                is not None
                for name in q_folded
            )
        ),
        reverse=True,
    )
    return {key for _, _, key in hits[:2]}


def _recommendation_preference_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    kept: set[tuple[str, str, int]],
    eligible,
    *,
    question: str = "",
) -> set[tuple[str, str, int]]:
    """Rescue strong semantic personal context for open-ended recommendation, advice, or inference requests."""
    by_key = {cand.key: obj for cand, obj in review_pool}
    direct_count = sum(
        1
        for key in kept
        if (o := by_key.get(key)) is not None and o.kind == "event" and o.origin in _DIRECT_EVENT_ORIGINS
    )
    qnames = _question_names(question) if question else ()
    q_folded = tuple(unicodedata.normalize("NFKC", n).casefold() for n in qnames)
    target_count = 4 if q_folded else 3
    if direct_count >= (3 if q_folded else 2):
        return set()
    min_sem = 0.46 if q_folded else 0.49

    def mentions_entity(obj: RetrievedObject) -> bool:
        if not q_folded:
            return False
        body = unicodedata.normalize("NFKC", statement_text(obj)).casefold()
        return any(next(_mention_spans(body, name), None) is not None for name in q_folded)

    hits = sorted(
        (
            (mentions_entity(obj), obj.kind == "event", sem, scores.get(candidate_score_key(cand.key), 0.0), cand.key)
            for cand, obj in review_pool
            if cand.key not in kept
            and eligible(cand, obj)
            and obj.origin in _DIRECT_EVENT_ORIGINS
            and (obj.kind == "event" or obj.kind == "claim")
            and (sem := _cand_semantic(cand)) is not None
            and sem >= min_sem
        ),
        reverse=True,
    )
    if q_folded:
        entity_hits = [h for h in hits if h[0]]
        if entity_hits:
            hits = entity_hits
        else:
            hits = [h for h in hits if h[2] >= 0.49]
    return {key for _, _, _, _, key in hits[: max(0, target_count - direct_count)]}


def _secondary_direct_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    existing: set[tuple[str, str, int]],
    qterms: set[str],
    eligible,
) -> set[tuple[str, str, int]]:
    """Rescue up to two strong secondary direct-user facts (>= 0.55 ONNX) for multi-hop questions."""
    hits = sorted(
        (
            (score, cand.key)
            for cand, obj in review_pool
            if cand.key not in existing
            and eligible(cand, obj)
            and obj.kind == "event"
            and obj.origin in _DIRECT_EVENT_ORIGINS
            and not _is_unasserted_raw_event(obj)
            and (score := scores.get(candidate_score_key(cand.key))) is not None
            and score >= 0.55
            and (((sem := _cand_semantic(cand)) is not None and sem >= 0.55) or _content_term_hits(qterms, obj) >= 2)
        ),
        reverse=True,
    )
    return {key for _, key in hits[:2]}


def _dated_window_empty_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    working: SearchContext,
    eligible,
) -> set[tuple[str, str, int]]:
    """Rescue top ONNX-confirmed direct events from an explicitly requested time window when recall would be empty."""
    if working.time is None:
        return set()
    windows = tuple((utc_timestamp(start), utc_timestamp(end)) for start, end in working.time.windows)
    hits = sorted(
        (
            (score, cand.key)
            for cand, obj in review_pool
            if eligible(cand, obj)
            and obj.kind == "event"
            and obj.origin in _DIRECT_EVENT_ORIGINS
            and (cand.source == "dated" or _said_within(obj, windows))
            and (score := scores.get(candidate_score_key(cand.key))) is not None
            and score >= 0.12
        ),
        reverse=True,
    )
    return {key for _, key in hits[:2]}


_RECENCY_SUPERLATIVE = re.compile(
    r"\b(?:most\s+recent(?:ly)?|newest|latest)\b|最近(?:一次|买|换|用|新)|最新的",
    re.I,
)


def _history_and_recency_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    existing: set[tuple[str, str, int]],
    qterms: set[str],
    question: str,
    eligible,
    *,
    history_intent: bool,
) -> set[tuple[str, str, int]]:
    """Rescue prior-state direct events for history queries and newer direct events for recency superlatives."""
    rescued: set[tuple[str, str, int]] = set()
    if history_intent:
        hist_direct = sorted(
            (
                (score, _cand_semantic(cand) or 0.0, cand.key)
                for cand, obj in review_pool
                if cand.key not in existing
                and eligible(cand, obj)
                and obj.kind == "event"
                and obj.origin in _DIRECT_EVENT_ORIGINS
                and not _is_bare_prompt_event(obj)
                and (score := scores.get(candidate_score_key(cand.key))) is not None
                and score >= 0.08
                and (
                    ((sem := _cand_semantic(cand)) is not None and sem >= 0.44 and _content_term_hits(qterms, obj) >= 2)
                    or (_content_term_hits(qterms, obj) >= 3)
                )
            ),
            reverse=True,
        )
        rescued.update(key for _, _, key in hist_direct[:3])
    if _RECENCY_SUPERLATIVE.search(question) is not None and (existing or rescued):
        by_key_cur = {cand.key: obj for cand, obj in review_pool}
        kept_epochs = [
            ts
            for k in existing | rescued
            if k in by_key_cur and (ts := _event_occurred_epoch(by_key_cur[k])) is not None
        ]
        if kept_epochs:
            max_kept_ts = max(kept_epochs)
            newer_hits = sorted(
                (
                    (cand_ts, score, cand.key)
                    for cand, obj in review_pool
                    if cand.key not in existing | rescued
                    and eligible(cand, obj)
                    and obj.kind == "event"
                    and obj.origin in _DIRECT_EVENT_ORIGINS
                    and not _is_bare_prompt_event(obj)
                    and (score := scores.get(candidate_score_key(cand.key))) is not None
                    and score >= 0.08
                    and (sem := _cand_semantic(cand)) is not None
                    and sem >= 0.50
                    and _content_term_hits(qterms, obj) >= 1
                    and (cand_ts := _event_occurred_epoch(obj)) is not None
                    and cand_ts > max_kept_ts
                ),
                reverse=True,
            )
            if newer_hits:
                rescued.add(newer_hits[0][2])
    return rescued


def _calibrated_onnx_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    kept: set[tuple[str, str, int]],
    incompatible: frozenset[tuple[str, str, int]],
    working: SearchContext,
    question: str,
    *,
    assistant_question: bool,
    structured_anchors: frozenset[tuple[str, str, int]],
) -> set[tuple[str, str, int]]:
    """Rescue high-signal multi-part, two-sided, and dual-channel conversational hits below 0.75."""
    qterms = set(meaningful_query_terms(question))
    allowed_origins = _DIRECT_EVENT_ORIGINS | {"assistant_visible"} if assistant_question else _DIRECT_EVENT_ORIGINS

    def eligible_candidate(cand: CandidateRef, obj: RetrievedObject) -> bool:
        if cand.key in incompatible or (_assistant_reply(obj) and not assistant_question):
            return False
        if obj.kind != "event":
            return True
        if obj.origin not in allowed_origins:
            return False
        # Long multi-clause user turns with strong semantic alignment may open with "I'm thinking of..."
        # before stating a real fact; keep strict unasserted filtering on short or lower-similarity turns.
        sem = _cand_semantic(cand)
        strict_unasserted = not (len(obj.content) > 180 and sem is not None and sem >= 0.60)
        if strict_unasserted and _is_unasserted_raw_event(obj):
            return False
        return not (
            _ranks_current_values(working) and not _points_to(cand, working) and CONDITIONAL.match(obj.content.lstrip())
        )

    rescued: set[tuple[str, str, int]] = set()
    multi_intent = asks_for_multiple_items(question)
    history_intent = asks_for_history_or_change(question)
    if multi_intent or history_intent:
        multi = sorted(
            (
                (score, cand.key)
                for cand, obj in review_pool
                if eligible_candidate(cand, obj)
                and (score := scores.get(candidate_score_key(cand.key))) is not None
                and score >= 0.18
            ),
            reverse=True,
        )
        if multi and (kept or multi[0][0] >= 0.22):
            rescued.update(key for _, key in multi[:6])
    rescued.update(
        _history_and_recency_rescues(
            review_pool, scores, kept | rescued, qterms, question, eligible_candidate, history_intent=history_intent
        )
    )
    by_key = {cand.key: obj for cand, obj in review_pool}
    has_direct_user = any(
        (obj := by_key.get(key)) is not None
        and obj.origin in _DIRECT_EVENT_ORIGINS
        and scores.get(candidate_score_key(key), 1.0) >= 0.35
        for key in kept | rescued
    )
    if not has_direct_user:
        dual = sorted(
            (
                (score, cand.key)
                for cand, obj in review_pool
                if eligible_candidate(cand, obj)
                and (score := scores.get(candidate_score_key(cand.key))) is not None
                and (
                    (
                        score >= 0.35
                        and (
                            (_cand_semantic(cand) is not None and _content_term_hits(qterms, obj) >= 2)
                            or cand.key in structured_anchors
                        )
                    )
                    or (
                        score >= 0.55
                        and (
                            ((sem := _cand_semantic(cand)) is not None and sem >= 0.55)
                            or _content_term_hits(qterms, obj) >= 2
                        )
                    )
                )
            ),
            reverse=True,
        )
        rescued.update(key for _, key in dual[:3])
    else:
        rescued.update(_secondary_direct_rescues(review_pool, scores, kept | rescued, qterms, eligible_candidate))
    rescued.update(_complementary_side_keys(review_pool, scores, kept | rescued, question, eligible_candidate))
    if multi_intent:
        rescued.update(
            _dual_channel_aggregation_keys(review_pool, scores, kept | rescued, question, eligible_candidate)
        )
    if asks_for_recommendation_or_advice(question) or asks_for_inference_or_likelihood(question):
        rescued.update(
            _recommendation_preference_rescues(
                review_pool, scores, kept | rescued, eligible_candidate, question=question
            )
        )
    if not kept and not rescued:
        rescued.update(_dated_window_empty_rescues(review_pool, scores, working, eligible_candidate))
    if not kept and not rescued:
        rescued.update(_named_entity_empty_rescues(review_pool, scores, question, qterms, eligible_candidate))
    return rescued


def _inherit_turn_signals(reply: CandidateRef, prompt: CandidateRef, *, in_pool: bool) -> CandidateRef:
    """Keep the strongest per-channel signals when an answer already has its own retrieval path."""
    if not in_pool:
        return replace(reply, fusion_score=prompt.fusion_score, matched_query_terms=prompt.matched_query_terms)
    vector_scores = (score for score in (reply.vector_score, prompt.vector_score) if score is not None)
    matched_terms = (*(reply.matched_query_terms or ()), *(prompt.matched_query_terms or ()))
    return replace(
        reply,
        fusion_score=max(reply.fusion_score, prompt.fusion_score),
        matched_query_terms=tuple(dict.fromkeys(matched_terms)),
        vector_score=max(vector_scores, default=None),
    )


def _rerank_pairs(
    pairs,
    verdict,
    same_session,
    *,
    scored_keys,
    assistant_question=False,
    personal_question=False,
    preserve_close=False,
):
    """Carry raw relevance and the calibrated ranking through both budget passes."""
    scores = {key: score for key, score in verdict.scores if type(score) in (int, float) and isfinite(score)}
    if not scores:
        return pairs
    reranked = []
    for candidate, obj in pairs:
        score = None
        if candidate.key in scored_keys:
            legacy_key = f"{candidate.ref}@{candidate.revision}"
            score = scores.get(candidate_score_key(candidate.key), scores.get(legacy_key))
        fusion = (
            0.0
            if score is None
            else _calibrated_relevance(
                score,
                obj,
                same_session=candidate.key in same_session,
                assistant_question=assistant_question,
                personal_question=personal_question,
            )
        )
        reranked.append((RerankedCandidate(**{**vars(candidate), "fusion_score": fusion}, rerank_score=score), obj))
    if all(candidate.rerank_score is None for candidate, _ in reranked):
        return pairs

    def rank(pair):
        candidate, obj = pair
        score = candidate.fusion_score
        said = 0.0
        if preserve_close and candidate.rerank_score is not None:
            # Saturated scores cannot reliably order two first-hand reports.
            score = round(score, 3)
            if obj.kind == "event" and obj.origin in _DIRECT_EVENT_ORIGINS and not _is_bare_prompt_event(obj):
                said = _event_occurred_epoch(obj) or 0.0
        return (
            candidate.source != "exact_ref",
            assistant_question and not _assistant_reply(obj),
            personal_question and not assistant_question and _assistant_reply(obj),
            rerank_fallback(candidate),
            candidate.rerank_score is None,
            -score,
            -said,
        )

    return sorted(reranked, key=rank)


class RetrievalPipeline(RecallChannels):
    """Collect, hydrate, admit, and rank candidates in one read-only pass."""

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
        if context.automatic_injection:
            from .session_brief import recall_already_injected

            if recall_already_injected(tx, context, candidate):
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
                    verdict = self._evaluate_gatekeeper(working, prepared, private_marker)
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
        if remaining <= 0.25:
            return working
        select_reserve = min(1.50, max(1.15, remaining * 0.65)) if remaining >= 1.70 else min(1.20, remaining * 0.65)
        max_relation = 0.55 if working.automatic_injection else 1.10
        relation_budget = min(max_relation, max(0.08, remaining - select_reserve))
        return replace(working, deadline=min(working.deadline, self.clock.monotonic() + relation_budget))

    def _collect_hydrated(self, tx, working, gaps, *, timings, release_deadline, relation, joined):
        """Collect, hydrate and expand candidates in the retrieval snapshot."""
        with timings.measure("prefetch"):
            prefetched = self._prefetch_query(working)
        working = self._scoped(tx, working, gaps)
        aside = _Aside()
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
                echoes=tuple(aside.echoes),
                held=tuple(aside.held),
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
                    known=known,
                    hydrated=hydrated,
                    rrf_k=self.policy.rrf_k,
                    compositional=compositional,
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
            # Collection leaves one hydration pass before retrieval itself stops.
            remaining_work = self._remaining(working)
            hydration = (
                min(remaining_work * 0.25, 0.5)
                if remaining_work >= 1.0
                else min(remaining_work / 2, release_reserve_seconds(working.limits.max_items) / 4)
            )
            collecting = replace(round_context, deadline=round_context.deadline - hydration)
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
        echoes: tuple[CandidateRef, ...] = (),
        held: tuple[CandidateRef, ...] = (),
        expand_context: SearchContext | None = None,
        relation: _RelationPass | None = None,
    ) -> frozenset[tuple[str, str, int]]:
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
            self._resolve_turn_pairs(tx, tail_context, hydrated, gaps)
        return raised

    def _resolve_turn_pairs(
        self,
        tx,
        working: SearchContext,
        hydrated: list[tuple[CandidateRef, RetrievedObject]],
        gaps: list[str],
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
        seeds = sorted(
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
        positions = {candidate.key: index for index, (candidate, _) in enumerate(hydrated)}
        until = min(working.now, working.as_of) if working.as_of is not None else working.now
        policy_now = self._policy_now()
        for index, seed, prompt in seeds:
            if self._remaining(working) <= 0:
                gaps.append("deadline_exceeded_relation")
                break
            prompt_ref = f"{seed.ref}@{seed.revision}"
            if prompt_ref in working.current_source_refs or not visible_evidence(
                tx, ((seed.ref, seed.revision),), now=policy_now
            ):
                continue
            try:
                with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                    reply = resolve(tx, seed, now=until)
            except sqlite3.OperationalError as exc:
                if not candidate_sql_interrupted(exc):
                    raise
                gaps.append("deadline_exceeded_relation")
                break
            if not isinstance(reply, CandidateRef):
                continue
            reply_ref = f"{reply.ref}@{reply.revision}"
            if reply_ref in working.current_source_refs or not visible_evidence(
                tx, ((reply.ref, reply.revision),), now=policy_now
            ):
                continue
            reply_index = positions.get(reply.key)
            existing, previous = hydrated[reply_index] if reply_index is not None else (reply, None)
            admitted = self._hydrate_admit(tx, existing, working)
            if admitted is None or _in_context(tx, admitted, working):
                continue
            answer = previous if previous is not None else admitted
            # Same-content duplicate openers can share a conclusion. Keep the strongest
            # prompt text and its own exact revision together in the gatekeeper view.
            snippet = dict(answer.metadata).get("turn_prompt")
            if snippet is None:
                snippet = " ".join(scrub_for_external_gatekeeper(prompt.content).split())[:120].rstrip()
                if not snippet:
                    continue
                answer = replace(
                    answer,
                    metadata=(*answer.metadata, ("turn_prompt", snippet), ("turn_prompt_ref", prompt_ref)),
                )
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
            prompt_ref = f"{seed.ref}@{seed.revision}"
            if (
                not snippet
                or prompt_ref in working.current_source_refs
                or not visible_evidence(tx, ((seed.ref, seed.revision),), now=policy_now)
            ):
                continue
            try:
                with candidate_sql_cutoff(tx, lambda: self._remaining(working) <= 0):
                    reply = resolve_dialogue(tx, seed, now=until)
            except sqlite3.OperationalError as exc:
                if not candidate_sql_interrupted(exc):
                    raise
                gaps.append("deadline_exceeded_relation")
                break
            if not isinstance(reply, CandidateRef):
                continue
            reply_ref = f"{reply.ref}@{reply.revision}"
            if reply_ref in working.current_source_refs or not visible_evidence(
                tx, ((reply.ref, reply.revision),), now=policy_now
            ):
                continue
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
                    metadata=(*answer.metadata, ("turn_prompt", snippet), ("turn_prompt_ref", prompt_ref)),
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
            q_ids = hard_identifiers(question) | code_identifiers(question)
            matched = set(_matched_statement_terms(question, obj))
            if q_ids:
                text = statement_text(obj)
                return identifiers_compatible(question, text, numbered_urls=not working.focus_refs) and bool(
                    q_ids.intersection(hard_identifiers(text) | code_identifiers(text))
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

    def _evaluate_gatekeeper(self, working, prepared, private_marker) -> GatekeeperVerdict:
        """Fence the prepared batch in short reads around the provider boundary."""
        gatekeeper = self._effective_gatekeeper
        request = prepared.request
        assert gatekeeper is not None and request is not None
        trusted = working.trusted_context
        refused = None

        def blocked() -> bool:
            nonlocal refused
            now = self._policy_now()
            with self.storage.read(trusted, remaining_seconds=min(0.05, max(self._remaining(working), 0.001))) as tx:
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
    ) -> tuple[
        list[tuple[CandidateRef, RetrievedObject]],
        frozenset[tuple[str, str, int]],
        bool,
        str | None,
    ]:
        review_pool = pool[:MAX_GATEKEEPER_CANDIDATES]
        tail = pool[MAX_GATEKEEPER_CANDIDATES:]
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
        note_gatekeeper(
            backend=verdict.backend,
            elapsed_ms=verdict.elapsed_ms,
            decided_empty=False,
            fallback_reason=verdict.fallback_reason,
            candidate_count=len(review_pool),
            kept_keys={cand.key for cand, _ in reordered},
            clue_keys=frozenset(),
            candidate_notes=(verdict.scores, verdict.rejected_reasons),
        )
        return reordered, frozenset(), False, verdict.backend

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
        review_pool = prepared.pool[:MAX_GATEKEEPER_CANDIDATES]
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
            scores = dict(verdict.scores)
            kept.update(prepared.in_window & by_key.keys())
            for cand, obj in review_pool:
                if cand.key in prepared.incompatible:
                    continue
                score = scores.get(candidate_score_key(cand.key))
                if (
                    _points_to(cand, working)
                    or cand.key in prepared.same_session
                    or (
                        cand.key in prepared.structured_anchors
                        and (obj.kind != "event" or verdict.backend != "local_onnx" or (score or 0.0) >= 0.05)
                    )
                    or (cand.key in prepared.structured_matches and score is not None and score >= 0.05)
                ):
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
            if verdict.backend == "local_onnx":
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
                )
            )
        kept.difference_update(prepared.incompatible)
        kept_order = dict.fromkeys((*approvals, *by_key))
        kept_list = [by_key[key] for key in kept_order if key in kept]
        if (
            working.automatic_injection
            and not assistant_question
            and not asks_what_was_said(question)
            and first_person_reference(question)
            and not asks_for_recommendation_or_advice(question)
            and sum(1 for _, o in kept_list if o.kind == "event" and o.origin == "human_direct") >= 2
        ):
            # When direct user facts already answer a first-person factual question, drop unpaired assistant chatter
            # that could introduce unasserted external details (e.g. generic advice or estimates).
            kept_list = [
                (c, o)
                for c, o in kept_list
                if not (
                    _assistant_reply(o)
                    and not _points_to(c, working)
                    and c.key not in prepared.same_session
                    and "turn_prompt" not in dict(o.metadata)
                    and "echo_turn_reply" not in dict(o.metadata)
                )
            ]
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
                else self._apply_gatekeeper_explicit(pool, working, verdict, prepared.same_session, prepared.in_window)
            )
        review_pool = pool[:MAX_GATEKEEPER_CANDIDATES]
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
        review: bool,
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
                        tx, extra_safe, working, now=self._policy_now(), for_gatekeeper=review
                    )
                    extra_vis = distinct.filtered(_eligible_automatic_pairs(tx, extra_vis, working, question))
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
        personal_keys = frozenset()
        preference_topics = {}
        if _personal_query(working, question, allow_implicit=True) and self._remaining(working) > 0:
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
                            for cand, obj, payload in personal_preference_reports(
                                tx, working, self.storage_reader, terms
                            )
                            if _personal_slot_requested(payload, terms, partial_value=True)
                        ]
                personal = {cand.key: (cand, obj) for cand, obj, _ in extras[:3]}
                personal_keys = frozenset(personal)
                preference_topics = {
                    cand.key: topic
                    for cand, obj, payload in extras[:3]
                    if (topic := _preference_report_topic(obj, payload, terms, working))
                }
                ordered = [*personal.values(), *(pair for pair in ordered if pair[0].key not in personal)]
            except sqlite3.OperationalError as exc:
                if not candidate_sql_interrupted(exc):
                    raise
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
        if working.automatic_injection and hasattr(tx, "_check"):
            from .session_brief import recall_already_injected

            unseen = [(cand, obj) for cand, obj in visible if not recall_already_injected(tx, working, cand)]
            note_removed(visible, unseen, "already_injected")
            visible = unseen
        pool = distinct.filtered(visible)
        note_removed(visible, pool, "duplicate")
        if working.mode == "auto" and working.scope is None and not asks_what_was_said(working.query):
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
            pool = non_bare
        if review:
            pool = _fill_review_pool(
                tx,
                pool,
                limits=(MAX_GATEKEEPER_CANDIDATES, 6, 12, 3, 8),
                assistant_question=_asks_for_assistant(working.query),
                protected_keys=frozenset(
                    self._protect_two_sided_pool(tx, working, question, pool, distinct, gaps, review=True)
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
        return self._prepare_gatekeeper(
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
        )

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
    ) -> _SelectInput:
        """Compute fallback anchors and the exact source versions behind the review payload."""
        review_pool = pool[:MAX_GATEKEEPER_CANDIDATES]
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

        structured_matches, structured_anchors, incompatible = set(), set(), set()
        matches = {}
        if working.automatic_injection:
            payloads = []
            for cand, obj in pool:
                if obj.kind in {"claim", "procedure", "episode"}:
                    payload = optional_json(obj.content)
                    payloads.append((cand, obj, payload if isinstance(payload, dict) else {}))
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
                    if len(matches[cand.key]) == 1
                    and _model_free_event_anchor(tx, cand, obj, working, matches[cand.key])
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
                if _structured_evidence(obj, working):
                    if (
                        (is_personal and not explicit_target and _personal_slot_requested(payload, question_terms))
                        or (
                            cand.key in target_keys
                            and cand.key in anchored
                            and (
                                obj.kind == "episode"
                                or not attr_terms
                                or _claim_matches_attribute(obj, matches[cand.key], attr_terms)
                            )
                        )
                        or (obj.kind == "episode" and asks_to_resume(question))
                    ):
                        structured_anchors.add(cand.key)
                    if matches[cand.key] and (
                        obj.kind == "episode"
                        or not attr_terms
                        or _claim_matches_attribute(obj, matches[cand.key], attr_terms)
                    ):
                        structured_matches.add(cand.key)
            incompatible.update(
                _incompatible_wrong_entity_events(review_pool, question, same_session, joined, target_keys)
            )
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
        visible_keys = {cand.key for cand, _ in (review_pool if review else pool)} - incompatible
        joined = tuple(chain for chain in joined if visible_keys.issuperset(chain))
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
                    {cand.key for cand, _ in prepared.pool[:MAX_GATEKEEPER_CANDIDATES]}
                    if gatekeeper_backend not in {None, "off"}
                    else set()
                )
                excluded_keys = frozenset(prepared.incompatible | (reviewed_keys - {cand.key for cand, _ in gated}))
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
