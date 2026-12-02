"""Session/project proximity weighting and bounded seed selection for automatic recall."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from typing import Any

from .claims import is_denial, uncertain_turn_outcome
from .events import lexical_terms
from .recall_needs import _question_names, evidence_roots
from .recall_policy import asked_terms, asks_without_answering, code_identifiers
from .recall_scope import asks_what_was_said
from .retrieval import CandidateRef, RetrievedObject, SearchContext

#: Maximum number of distinct-evidence-root seeds expanded in one automatic recall pass.
MAX_AUTO_EXPANSION_SEEDS = 4
#: Maximum neighbors admitted per seed in automatic mode.
MAX_AUTO_NEIGHBORS_PER_SEED = 2
#: RRF-calibrated session/project proximity and assistant-role tie-breakers.
SAME_SESSION_PROXIMITY = 1.015
SAME_PROJECT_PROXIMITY = 1.00
OTHER_PROJECT_PROXIMITY = 0.985
ASSISTANT_EVENT_WEIGHT = 0.992

_NAME = re.compile(r"[A-Z][a-z][A-Za-z0-9-]*(?: [A-Z][a-z][A-Za-z0-9-]*){0,3}|[\u3400-\u9fff]{2,}")
_ALIAS = re.compile(r"别名|别称|昵称|小名|又名|也叫")
_GENERIC_ENTITIES = frozenset(
    {
        "finance",
        "hr",
        "marketing",
        "sales",
        "engineering",
        "operations",
        "support",
        "customer service",
        "department",
        "company",
        "library",
        "office",
        "venue",
        "客服中心",
        "客服",
        "财务",
        "财务部",
        "人事部",
        "技术部",
        "公司",
        "办公室",
        "展馆",
        "图书馆",
    }
)


def _is_generic_bridge(name: str) -> bool:
    folded = name.casefold().strip()
    return folded in _GENERIC_ENTITIES or any(
        folded == term or (not folded.isascii() and folded.startswith(term)) for term in _GENERIC_ENTITIES
    )


def join_terms(text: str, question: str) -> frozenset[str]:
    """Propose terms for a bounded search for another statement about a named object."""
    folded_q = question.casefold()
    return frozenset(
        term
        for match in _NAME.finditer(unicodedata.normalize("NFKC", text))
        if not _is_generic_bridge(match.group())
        for term in lexical_terms(match.group())
        if term not in folded_q and term not in _GENERIC_ENTITIES
    )


def joins_statement(left: str, right: str, question: str) -> bool:
    """Require a literal non-generic name from one statement as the subject of another."""
    if not right or is_denial({"value_text": right}) or uncertain_turn_outcome(right) or asks_without_answering(right):
        return False
    folded_q = unicodedata.normalize("NFKC", question).casefold()
    left_norm = unicodedata.normalize("NFKC", left)
    left_terms = lexical_terms(left_norm)
    for match in _NAME.finditer(unicodedata.normalize("NFKC", right)):
        name = match.group()
        if match.start() > 0 or _is_generic_bridge(name):
            return False
        if name.isascii():
            folded = name.casefold()
            if folded in folded_q:
                return False
            parts = folded.split()
            return folded in left_norm.casefold() and all(part in left_terms for part in parts)
        # A common suffix such as 展馆 is not a link between two named venues.
        # The start of the second assertion must occur contiguously in the first.
        minimum = 2 if _ALIAS.search(left_norm) else 3
        for size in range(min(len(name), 16), minimum - 1, -1):
            prefix = name[:size]
            if prefix in left_norm and prefix not in question and not _is_generic_bridge(prefix):
                return True
        return False
    return False


def join_anchor(text: str, question: str) -> bool:
    """Start a join only with a source naming the question's subject."""
    names = _question_names(question)
    if names:
        return any(name.casefold() in lexical_terms(text) for name in names)
    lead = re.match(r"[\u3400-\u9fff]{2,}", question)
    terms = set(asked_terms(question))
    return bool(lead and len(terms) >= 4 and lead.group()[:2] in lexical_terms(text))


def _source_for_event(tx: Any, obj: RetrievedObject | None) -> Any:
    if obj is None or obj.kind != "event" or not hasattr(tx, "source"):
        return None
    return tx.source(obj.ref, obj.revision)


def same_source_session(source, trusted) -> bool:
    """Session identifiers are local to the entry that recorded them."""
    return source is not None and (source.entry_id, source.session_id) == (
        trusted.entry_id or "local",
        trusted.session_id,
    )


def _reweight_pair(
    pair: tuple[CandidateRef, RetrievedObject],
    *,
    same_session: bool,
    src: Any,
    project_id: str | None,
    project_root: str | None,
    q_codes: frozenset[str],
    assistant_question: bool = False,
    allow_boost: bool = True,
) -> tuple[CandidateRef, RetrievedObject]:
    """Apply session/project proximity and assistant-role weights to a surviving raw event."""
    candidate, obj = pair
    if obj.kind != "event" or candidate.source in {"exact_ref", "background"} or src is None:
        return pair
    if same_session:
        prox = SAME_SESSION_PROXIMITY if allow_boost else 1.0
    elif (project_id and src.project_id == project_id) or (
        project_id is None and project_root and src.project_root == project_root
    ):
        prox = SAME_PROJECT_PROXIMITY if allow_boost else 1.0
    elif (
        (project_id and src.project_id != project_id)
        or (not project_id and src.project_id)
        or (project_root and src.project_root != project_root)
    ):
        prox = OTHER_PROJECT_PROXIMITY
    else:
        prox = 1.0
    code_exact = bool(q_codes and q_codes.intersection(code_identifiers(obj.content)))
    role_w = (
        ASSISTANT_EVENT_WEIGHT
        if not same_session and not assistant_question and obj.origin == "assistant_visible" and not code_exact
        else 1.0
    )
    factor = prox * role_w
    if factor == 1.0:
        return pair
    return replace(candidate, fusion_score=candidate.fusion_score * factor), obj


def apply_event_proximity_weights(
    tx: Any,
    pairs: list[tuple[CandidateRef, RetrievedObject]],
    context: SearchContext,
    *,
    assistant_question: bool = False,
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Apply RRF-scale session/project proximity and role multipliers before final ranking."""
    if not (context.mode in {"auto", "current"} and context.scope is None and context.time is None) or not pairs:
        return pairs
    project_id = context.trusted_context.project_id
    project_root = context.trusted_context.project_root
    q_codes = code_identifiers(context.query)
    out: list[tuple[CandidateRef, RetrievedObject]] = []
    for cand, obj in pairs:
        if obj is None:
            continue
        src = _source_for_event(tx, obj)
        is_same = same_source_session(src, context.trusted_context)
        out.append(
            _reweight_pair(
                (cand, obj),
                same_session=is_same,
                src=src,
                project_id=project_id,
                project_root=project_root,
                q_codes=q_codes,
                assistant_question=assistant_question,
                allow_boost=context.automatic_injection,
            )
        )
    return out


def select_auto_expansion_seeds(
    hydrated: list[tuple[CandidateRef, RetrievedObject]],
    held: tuple[CandidateRef, ...],
    context: SearchContext,
    *,
    max_seeds: int = MAX_AUTO_EXPANSION_SEEDS,
) -> tuple[CandidateRef, ...]:
    """Select at most ``max_seeds`` high-confidence seeds from distinct evidence roots."""
    asked_verbatim = asks_what_was_said(context.query)
    ranked_hydrated = sorted(
        (
            (cand, obj)
            for cand, obj in hydrated
            if obj is not None and (asked_verbatim or obj.kind != "event" or not asks_without_answering(obj.content))
        ),
        key=lambda pair: (-pair[0].fusion_score, pair[0].key),
    )
    chosen: list[CandidateRef] = []
    covered_roots: set[str] = set()
    chosen_keys: set[tuple[str, str, int]] = set()
    for cand, obj in ranked_hydrated:
        roots = evidence_roots(obj) or frozenset({cand.ref})
        if cand.source != "exact_ref" and roots <= covered_roots:
            continue
        chosen.append(cand)
        chosen_keys.add(cand.key)
        covered_roots.update(roots)
        if len(chosen) >= max_seeds:
            return tuple(chosen)
    for cand in sorted(held, key=lambda item: (-item.fusion_score, item.key)):
        if cand.key in chosen_keys or cand.ref in covered_roots:
            continue
        chosen.append(cand)
        chosen_keys.add(cand.key)
        covered_roots.add(cand.ref)
        if len(chosen) >= max_seeds:
            break
    return tuple(chosen)
