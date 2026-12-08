"""Multi-hop compositional join expansion and current-slot conflict deduplication."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .claims import uncertain_turn_outcome
from .entity_queries import _mention_spans
from .events import lexical_terms
from .recall_budget import estimate_tokens
from .recall_channels import _matched_statement_terms
from .recall_confirmation import is_negated_statement, joins_statement, statement_slot_key
from .recall_eligibility import (
    _DIRECT_EVENT_ORIGINS,
    _english_stem,
    _event_occurred_epoch,
    _is_bare_prompt_event,
    _is_unasserted_raw_event,
    _named_subjects,
    _points_to,
    _stemmed_terms,
)
from .recall_needs import _question_names
from .recall_policy import asked_terms, meaningful_query_terms, rrf_score
from .retrieval import CandidateRef, RetrievedObject, optional_json
from .retrieval_hydration import replacements
from .source_qualification import CONDITIONAL

_SEMANTIC_STEM_ALIASES = {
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
    return _SEMANTIC_STEM_ALIASES.get(base, base)


def _question_semantic_stems(text: str) -> set[str]:
    return {_semantic_term_stem(t) for t in asked_terms(text) or meaningful_query_terms(text)}


def _text_semantic_stems(text: str) -> set[str]:
    return {_semantic_term_stem(t) for t in lexical_terms(text)}


def _claim_superseded_by_slots(obj: RetrievedObject, newest_slots: list[tuple[str, set[str], float, str]]) -> bool:
    """Whether a fact claim is older than a newer asserted direct event updating the same subject/predicate."""
    if obj.kind != "claim":
        return False
    claim_ts = _event_occurred_epoch(obj)
    payload = optional_json(obj.content) if claim_ts is not None else None
    if claim_ts is None or not isinstance(payload, dict) or payload.get("kind") != "fact":
        return False
    names = _named_subjects(payload)
    if not names:
        return False
    name_stems = _stemmed_terms(term for name in names for term in lexical_terms(name))
    pred_terms = _stemmed_terms(asked_terms(str(payload.get("predicate") or ""))) - name_stems
    val = str(payload.get("value_text") or "").strip().casefold()
    if not pred_terms or not val:
        return False
    return any(
        claim_ts < ev_ts
        and any(next(_mention_spans(slot, name), None) is not None for name in names)
        and bool(pred_terms.intersection(slot_stems))
        and val not in ev_text
        for slot, slot_stems, ev_ts, ev_text in newest_slots
    )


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
    return [pair for pair in deduped if not _claim_superseded_by_slots(pair[1], newest_slots)]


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
    hydrated: list[tuple[CandidateRef, RetrievedObject]],
    rrf_k: int,
    env: _JoinEnv,
) -> None:
    """Insert newly discovered hop objects into ``hydrated`` and emit candidate chain tuples."""
    for full_chain in (chain, *alt_chains):
        for index, (cand, obj) in enumerate(full_chain):
            if cand.key not in env.known:
                ranked = replace(
                    cand,
                    source="relation" if index else cand.source,
                    fusion_score=(seed.fusion_score or rrf_score((1,), k=rrf_k)) / (index + 1),
                )
                env.known[cand.key] = (ranked, obj)
                hydrated.append((ranked, obj))
    if env.compositional and len(chain) > 2:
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


__all__ = [
    "_JoinEnv",
    "_asserted_slot_event",
    "_collect_alt_terminal_chains",
    "_dedup_current_slot_conflicts",
    "_dedup_latest_slot_events",
    "_fetch_join_hop_candidates",
    "_filter_join_hops",
    "_filter_superseded_slot_peers",
    "_fitting_join_keys",
    "_joinable_event",
    "_matches_replacement_property",
    "_ordered_join_group",
    "_question_semantic_stems",
    "_rank_compositional_hops",
    "_register_join_chains",
    "_semantic_term_stem",
    "_text_semantic_stems",
]
