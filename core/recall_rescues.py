"""Review pool selection, calibrated ONNX rescues, and rerank ordering helpers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import replace
from math import isfinite

from ..contracts import utc_timestamp, verified_human_principal_ref
from .claims import uncertain_turn_outcome
from .entity_queries import _mention_spans
from .events import lexical_terms
from .recall_budget import RerankedCandidate, rerank_fallback
from .recall_channels import _corpus_term_stats, _matched_statement_terms, owner_statement_anchor
from .recall_eligibility import (
    _DIRECT_EVENT_ORIGINS,
    _assistant_reply,
    _english_stem,
    _event_occurred_epoch,
    _is_bare_prompt,
    _is_bare_prompt_event,
    _is_unasserted_raw_event,
    _points_to,
    _ranks_current_values,
    _said_within,
    _stemmed_terms,
)
from .recall_gatekeeper import candidate_score_key
from .recall_needs import (
    _names,
    _question_names,
    asks_for_history_or_change,
    asks_for_inference_or_likelihood,
    asks_for_multiple_items,
    asks_for_recommendation_or_advice,
    statement_text,
    two_sided_query_terms,
)
from .recall_policy import code_identifiers, meaningful_query_terms
from .retrieval import CandidateRef, RetrievedObject, SearchContext
from .retrieval_hydration import replacements
from .source_qualification import CONDITIONAL

_RECENCY_SUPERLATIVE = re.compile(
    r"\b(?:most\s+recent(?:ly)?|newest|latest)\b|最近(?:一次|买|换|用|新)|最新的",
    re.I,
)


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
    if speaker is None or (not names and speaker != principal.principal_ref):
        return False
    if len(terms) >= 2:
        return True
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
    if names and extra_stems & content_stems:
        return True
    freqs, size = _corpus_term_stats(tx, working.query)
    return owner_statement_anchor(tx, candidate, working, working.query, freqs, size)


def _complementary_relations(
    review_pool, parents, kept, incompatible, question, *, scores=None, min_score: float = 0.0
):
    """Follow recorded edges from retained seeds when the neighbor answers another part."""
    coverage = {cand.key: set(_matched_statement_terms(question, obj)) for cand, obj in review_pool}
    bridges: set[tuple[str, str, int]] = set()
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
                and (scores is None or scores.get(candidate_score_key(cand.key), 0.0) >= min_score)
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


def _single_source_evidence_root(obj: RetrievedObject) -> str:
    """Return the normalized source-event ref when a claim/procedure derives from one single source event."""
    if obj.kind not in {"claim", "procedure"} or len(obj.evidence_refs) != 1:
        return ""
    return obj.evidence_refs[0].partition("@")[0]


def _cap_same_evidence_claims(
    kept_list: list[tuple[CandidateRef, RetrievedObject]],
    working: SearchContext,
    question: str,
    *,
    protected: set[tuple[str, str, int]] | frozenset[tuple[str, str, int]] = frozenset(),
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Prevent multiple claims derived from one single source event from flooding automatic recall slots."""
    if not working.automatic_injection or len(kept_list) <= 1:
        return kept_list
    kept_event_refs = {obj.ref for _, obj in kept_list if obj.kind == "event"}
    multi_items = asks_for_multiple_items(question)
    qterms = set(meaningful_query_terms(question)) if multi_items else set()
    historical_counts: dict[str, int] = {}
    current_counts: dict[str, int] = {}
    current_terms: dict[str, set[str]] = {}
    filtered: list[tuple[CandidateRef, RetrievedObject]] = []
    for pair in kept_list:
        cand, obj = pair
        root = _single_source_evidence_root(obj)
        if not root or cand.source == "exact_ref" or cand.key in protected:
            filtered.append(pair)
            continue
        if obj.temporal_status != "current":
            if root in kept_event_refs or historical_counts.get(root, 0) >= 1:
                continue
            historical_counts[root] = historical_counts.get(root, 0) + 1
            filtered.append(pair)
            continue
        seen_count = current_counts.get(root, 0)
        if seen_count >= 2:
            if not multi_items:
                continue
            matched = set(_matched_statement_terms(question, obj)) & qterms
            if not (matched - current_terms.get(root, set())):
                continue
        current_counts[root] = seen_count + 1
        if multi_items:
            current_terms.setdefault(root, set()).update(set(_matched_statement_terms(question, obj)) & qterms)
        filtered.append(pair)
    return filtered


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


def _take_protected_review_items(
    pool: list[tuple[CandidateRef, RetrievedObject]],
    picked: set[tuple[str, str, int]],
    selected: list[tuple[CandidateRef, RetrievedObject]],
    take,
    *,
    limit: int,
    protected_keys: frozenset[tuple[str, str, int]],
    protected_groups: tuple[tuple[tuple[str, str, int], ...], ...],
) -> None:
    """Reserve atomic multi-hop join groups and protected side keys before general slots."""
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


def _take_semantic_review_events(
    tx,
    pool: list[tuple[CandidateRef, RetrievedObject]],
    state: tuple[set[tuple[str, str, int]], list[tuple[CandidateRef, RetrievedObject]], dict[tuple[str, str], int]],
    take,
    *,
    limit: int,
    vector_slots: int,
    per_session: int,
    assistant_question: bool,
) -> None:
    """Reserve high-similarity direct (and optionally assistant) vector events inside session caps."""
    picked, selected, session_counts = state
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
    root_counts: dict[str, int] = {}
    asst_count = 0

    def take(pair: tuple[CandidateRef, RetrievedObject]) -> None:
        nonlocal asst_count
        cand, obj = pair
        selected.append(pair)
        picked.add(cand.key)
        if sid := _event_session_id(tx, obj):
            skey = (sid, obj.origin)
            session_counts[skey] = session_counts.get(skey, 0) + 1
        if root := _single_source_evidence_root(obj):
            root_counts[root] = root_counts.get(root, 0) + 1
        asst_count += int(obj.kind == "event" and obj.origin == "assistant_visible")

    _take_review_head(
        pool,
        take,
        preserve_head=preserve_head,
        assistant_question=assistant_question,
        asst_ref=lambda: asst_count,
        root_counts=root_counts,
    )
    _take_protected_review_items(
        pool,
        picked,
        selected,
        take,
        limit=limit,
        protected_keys=protected_keys,
        protected_groups=protected_groups,
    )
    _take_semantic_review_events(
        tx,
        pool,
        (picked, selected, session_counts),
        take,
        limit=limit,
        vector_slots=vector_slots,
        per_session=per_session,
        assistant_question=assistant_question,
    )
    deferred = _take_review_tail(
        tx,
        pool,
        (picked, selected, session_counts),
        take,
        (limit, per_session, limit if assistant_question else max_assistant),
        asst_ref=lambda: asst_count,
        root_counts=root_counts,
    )
    need = max(0, limit - len(selected))
    return [*selected, *deferred[:need], *deferred[need:]]


def _take_review_head(
    pool, take, *, preserve_head: int, assistant_question: bool, asst_ref, root_counts: dict[str, int]
) -> None:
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
        root = _single_source_evidence_root(obj)
        if root and pair[0].source != "exact_ref" and root_counts.get(root, 0) >= 2:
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
    root_counts: dict[str, int],
) -> list[tuple[CandidateRef, RetrievedObject]]:
    picked, selected, session_counts = state
    limit, per_session, effective_max_asst = bounds
    deferred: list[tuple[CandidateRef, RetrievedObject]] = []
    tail_claims = 0
    for pair in pool:
        if pair[0].key in picked:
            continue
        root = _single_source_evidence_root(pair[1])
        root_full = bool(root and pair[0].source != "exact_ref" and root_counts.get(root, 0) >= 2)
        if (
            len(selected) < limit
            and not root_full
            and _review_pool_fits(
                tx,
                pair[1],
                session_counts,
                per_session=per_session,
                counts=(tail_claims, asst_ref()),
                limits=(4, effective_max_asst),
            )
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
    limit: int = 24,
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
            or mentions_target(obj)
        ):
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


def _side_candidate_rank(
    cand: CandidateRef,
    obj: RetrievedObject,
    side_terms: frozenset[str],
    qterms: set[str],
    scores: dict[str, float],
    *,
    has_kept: bool,
) -> tuple[int, float, float, tuple[str, str, int]] | None:
    """Rank one event candidate for a missing comparison side, or return None if ineligible."""
    if obj.kind != "event":
        return None
    obj_terms = lexical_terms(statement_text(obj))
    overlap = len(side_terms.intersection(obj_terms))
    if not overlap:
        return None
    sem = _cand_semantic(cand)
    min_vec = 0.0 if has_kept else 0.44
    covered = _side_covered(side_terms, obj_terms)
    hits = _content_term_hits(qterms, obj)
    if not ((sem is not None and sem >= min_vec) or (has_kept and hits >= 2) or covered):
        return None
    if not (has_kept or hits >= 2 or covered):
        return None
    score = scores.get(candidate_score_key(cand.key), 0.0)
    min_score = 0.001 if (not has_kept or (sem or 0.0) >= 0.46) else 0.005
    if score < min_score:
        return None
    return (overlap, sem or 0.0, score, cand.key)


def _two_sided_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    kept: set[tuple[str, str, int]],
    sides: tuple[frozenset[str], ...],
    qterms: set[str],
    eligible,
) -> set[tuple[str, str, int]]:
    """Select the best candidate for each uncovered side of a two-sided comparison query."""
    by_key = {cand.key: (cand, obj) for cand, obj in review_pool}
    kept_terms: set[str] = set()
    for key in kept:
        if key in by_key:
            kept_terms.update(lexical_terms(statement_text(by_key[key][1])))
    side_picks: list[tuple[str, str, int]] = []
    has_kept = bool(kept)
    for side_terms in sides:
        if has_kept and _side_covered(side_terms, kept_terms):
            continue
        ranked = [
            rank
            for cand, obj in review_pool
            if cand.key not in kept
            and cand.key not in side_picks
            and eligible(cand, obj)
            and (rank := _side_candidate_rank(cand, obj, side_terms, qterms, scores, has_kept=has_kept)) is not None
        ]
        if ranked:
            side_picks.append(max(ranked)[3])
    return set(side_picks) if (has_kept or len(side_picks) == len(sides)) else set()


def _history_other_day_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    kept: set[tuple[str, str, int]],
    qterms: set[str],
    eligible,
) -> set[tuple[str, str, int]]:
    """Rescue prior/other-day events for change-over-time queries once at least one event date is kept."""
    by_key = {cand.key: (cand, obj) for cand, obj in review_pool}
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
        return set()
    direct_kept = sum(
        1
        for key in kept
        if key in by_key and by_key[key][1].kind == "event" and by_key[key][1].origin in _DIRECT_EVENT_ORIGINS
    )
    if direct_kept >= 5:
        return set()
    earliest_kept = min(kept_dates)
    min_hits = 1 if len(kept_dates) == 1 else 2
    other_day = sorted(
        (
            (day < earliest_kept, scores.get(candidate_score_key(cand.key), 0.0), _cand_semantic(cand) or 0.0, cand.key)
            for cand, obj in review_pool
            if cand.key not in kept
            and eligible(cand, obj)
            and obj.kind == "event"
            and (day := dict(obj.metadata).get("occurred_at", "")[:10])
            and day not in kept_dates
            and _content_term_hits(qterms, obj) >= min_hits
            and scores.get(candidate_score_key(cand.key), 0.0) >= 0.03
            and (
                ((sem := _cand_semantic(cand)) is not None and sem >= 0.44)
                or scores.get(candidate_score_key(cand.key), 0.0) >= 0.05
            )
        ),
        reverse=True,
    )
    if not other_day:
        return set()
    limit = 1 if len(kept_dates) == 1 else min(2, max(0, 6 - direct_kept))
    return {item[3] for item in other_day[:limit]}


def _complementary_side_keys(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    kept: set[tuple[str, str, int]],
    question: str,
    eligible,
) -> set[tuple[str, str, int]]:
    """Fill the missing side(s) of a two-event temporal/comparison or change-over-time question."""
    qterms = set(meaningful_query_terms(question))
    sides = two_sided_query_terms(question)
    if sides is not None:
        return _two_sided_rescues(review_pool, scores, kept, sides, qterms, eligible)
    if not kept or not asks_for_history_or_change(question):
        return set()
    return _history_other_day_rescues(review_pool, scores, kept, qterms, eligible)


def _rank_aggregation_hits(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    kept: set[tuple[str, str, int]],
    qterms: set[str],
    eligible,
) -> tuple[list[tuple[float, float, tuple[str, str, int]]], list[tuple[float, int, tuple[str, str, int]]]]:
    """Collect vector-backed and lexical-only candidates eligible for multi-item aggregation rescue."""
    vec_hits: list[tuple[float, float, tuple[str, str, int]]] = []
    lex_hits: list[tuple[float, int, tuple[str, str, int]]] = []
    for cand, obj in review_pool:
        if cand.key in kept or not eligible(cand, obj):
            continue
        score = scores.get(candidate_score_key(cand.key), 0.0)
        sem = _cand_semantic(cand)
        if obj.kind == "event" and sem is not None and sem >= 0.46:
            if (sem >= 0.62 and score >= 0.015) or (
                score >= 0.03 and (_content_term_hits(qterms, obj) >= 2 or sem >= 0.60)
            ):
                vec_hits.append((sem, score, cand.key))
        elif (
            obj.kind in {"event", "claim"}
            and sem is None
            and not _is_unasserted_raw_event(obj)
            and not _is_bare_prompt_event(obj)
            and score >= (0.03 if obj.kind == "claim" else 0.025)
            and (hits := _content_term_hits(qterms, obj)) >= 2
        ):
            lex_hits.append((score, hits, cand.key))
    vec_hits.sort(reverse=True)
    lex_hits.sort(reverse=True)
    return vec_hits, lex_hits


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
    vec_hits, lex_hits = _rank_aggregation_hits(
        review_pool, scores, kept, set(meaningful_query_terms(question)), eligible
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
    hits: list[tuple[float, float, tuple[str, str, int]]] = []
    for cand, obj in review_pool:
        sem = _cand_semantic(cand)
        if sem is None or not eligible(cand, obj):
            continue
        score = scores.get(candidate_score_key(cand.key), 0.0)
        strong_general = sem >= 0.48 and score >= 0.05 and (_content_term_hits(qterms, obj) >= 2 or sem >= 0.56)
        strong_event = obj.kind == "event" and sem >= 0.52 and _content_term_hits(qterms, obj) >= 2 and score >= 0.025
        if not (strong_general or strong_event):
            continue
        body = unicodedata.normalize("NFKC", statement_text(obj)).casefold()
        if any(next(_mention_spans(body, name), None) is not None for name in q_folded):
            hits.append((score, sem, cand.key))
    hits.sort(reverse=True)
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
            and obj.kind in {"event", "claim"}
            and (sem := _cand_semantic(cand)) is not None
            and sem >= min_sem
        ),
        reverse=True,
    )
    if q_folded:
        entity_hits = [h for h in hits if h[0]]
        hits = entity_hits if entity_hits else [h for h in hits if h[2] >= 0.49]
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


def _recency_newer_rescue(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    excluded: set[tuple[str, str, int]],
    qterms: set[str],
    eligible,
) -> set[tuple[str, str, int]]:
    """Rescue the newest direct event newer than currently kept events for recency superlatives."""
    by_key_cur = {cand.key: obj for cand, obj in review_pool}
    kept_epochs = [ts for k in excluded if k in by_key_cur and (ts := _event_occurred_epoch(by_key_cur[k])) is not None]
    if not kept_epochs:
        return set()
    max_kept_ts = max(kept_epochs)
    newer_hits = sorted(
        (
            (cand_ts, score, cand.key)
            for cand, obj in review_pool
            if cand.key not in excluded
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
    return {newer_hits[0][2]} if newer_hits else set()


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
        rescued.update(_recency_newer_rescue(review_pool, scores, existing | rescued, qterms, eligible))
    return rescued


def _make_onnx_rescue_filter(
    incompatible: frozenset[tuple[str, str, int]],
    working: SearchContext,
    *,
    assistant_question: bool,
):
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

    return eligible_candidate


def _dual_signal_direct_rescues(
    review_pool: list[tuple[CandidateRef, RetrievedObject]],
    scores: dict[str, float],
    qterms: set[str],
    eligible,
    structured_anchors: frozenset[tuple[str, str, int]],
) -> set[tuple[str, str, int]]:
    """Rescue up to three dual-signal hits when no direct-user record crossed 0.35 ONNX."""
    dual: list[tuple[float, tuple[str, str, int]]] = []
    for cand, obj in review_pool:
        if not eligible(cand, obj):
            continue
        score = scores.get(candidate_score_key(cand.key))
        if score is None:
            continue
        sem = _cand_semantic(cand)
        hits = _content_term_hits(qterms, obj)
        moderate_dual = score >= 0.35 and ((sem is not None and hits >= 2) or cand.key in structured_anchors)
        strong_dual = score >= 0.55 and ((sem is not None and sem >= 0.55) or hits >= 2)
        if moderate_dual or strong_dual:
            dual.append((score, cand.key))
    dual.sort(reverse=True)
    return {key for _, key in dual[:3]}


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
    eligible = _make_onnx_rescue_filter(incompatible, working, assistant_question=assistant_question)
    rescued: set[tuple[str, str, int]] = set()
    multi_intent = asks_for_multiple_items(question)
    history_intent = asks_for_history_or_change(question)
    if multi_intent or history_intent:
        multi = sorted(
            (
                (score, cand.key)
                for cand, obj in review_pool
                if eligible(cand, obj)
                and (score := scores.get(candidate_score_key(cand.key))) is not None
                and score >= 0.18
            ),
            reverse=True,
        )
        if multi and (kept or multi[0][0] >= 0.22):
            rescued.update(key for _, key in multi[:6])
    rescued.update(
        _history_and_recency_rescues(
            review_pool, scores, kept | rescued, qterms, question, eligible, history_intent=history_intent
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
        rescued.update(_dual_signal_direct_rescues(review_pool, scores, qterms, eligible, structured_anchors))
    else:
        rescued.update(_secondary_direct_rescues(review_pool, scores, kept | rescued, qterms, eligible))
    rescued.update(_complementary_side_keys(review_pool, scores, kept | rescued, question, eligible))
    if multi_intent:
        rescued.update(_dual_channel_aggregation_keys(review_pool, scores, kept | rescued, question, eligible))
    if asks_for_recommendation_or_advice(question) or asks_for_inference_or_likelihood(question):
        rescued.update(
            _recommendation_preference_rescues(review_pool, scores, kept | rescued, eligible, question=question)
        )
    if not kept and not rescued:
        rescued.update(_dated_window_empty_rescues(review_pool, scores, working, eligible))
    if not kept and not rescued:
        rescued.update(_named_entity_empty_rescues(review_pool, scores, question, qterms, eligible))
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


__all__ = [
    "_calibrated_onnx_rescues",
    "_calibrated_relevance",
    "_cand_semantic",
    "_cap_same_evidence_claims",
    "_complementary_relations",
    "_complementary_side_keys",
    "_content_term_hits",
    "_dated_window_empty_rescues",
    "_dual_channel_aggregation_keys",
    "_event_session_id",
    "_fill_review_pool",
    "_history_and_recency_rescues",
    "_incompatible_wrong_entity_events",
    "_inherit_turn_signals",
    "_model_free_event_anchor",
    "_named_entity_empty_rescues",
    "_recommendation_preference_rescues",
    "_rerank_pairs",
    "_review_pool_fits",
    "_secondary_direct_rescues",
    "_select_review_pool",
    "_side_covered",
    "_single_source_evidence_root",
    "_take_review_head",
    "_take_review_tail",
]
