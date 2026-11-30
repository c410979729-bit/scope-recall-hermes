"""Session/project proximity weighting and bounded seed selection for automatic recall."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .recall_needs import evidence_roots
from .recall_policy import asks_without_answering, code_identifiers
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


def _source_for_event(tx: Any, obj: RetrievedObject | None) -> Any:
    if obj is None or obj.kind != "event" or not hasattr(tx, "source"):
        return None
    return tx.source(obj.ref, obj.revision)


def _reweight_pair(
    pair: tuple[CandidateRef, RetrievedObject],
    *,
    same_session: bool,
    src: Any,
    project_id: str | None,
    project_root: str | None,
    q_codes: frozenset[str],
) -> tuple[CandidateRef, RetrievedObject]:
    """Apply session/project proximity and assistant-role weights to a surviving raw event."""
    candidate, obj = pair
    if obj.kind != "event" or candidate.source in {"exact_ref", "background"} or src is None:
        return pair
    if same_session:
        prox = SAME_SESSION_PROXIMITY
    elif (project_id and src.project_id == project_id) or (
        project_id is None and project_root and src.project_root == project_root
    ):
        prox = SAME_PROJECT_PROXIMITY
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
        ASSISTANT_EVENT_WEIGHT if not same_session and obj.origin == "assistant_visible" and not code_exact else 1.0
    )
    factor = prox * role_w
    if factor == 1.0:
        return pair
    return replace(candidate, fusion_score=candidate.fusion_score * factor), obj


def apply_event_proximity_weights(
    tx: Any,
    pairs: list[tuple[CandidateRef, RetrievedObject]],
    context: SearchContext,
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Apply RRF-scale session/project proximity and role multipliers before final ranking."""
    if not (context.automatic_injection and context.scope is None and context.time is None) or not pairs:
        return pairs
    session_id = context.trusted_context.session_id
    project_id = context.trusted_context.project_id
    project_root = context.trusted_context.project_root
    q_codes = code_identifiers(context.query)
    out: list[tuple[CandidateRef, RetrievedObject]] = []
    for cand, obj in pairs:
        if obj is None:
            continue
        src = _source_for_event(tx, obj)
        is_same = obj.kind == "event" and (
            (src is not None and src.session_id == session_id) or cand.source == "recent_raw"
        )
        out.append(
            _reweight_pair(
                (cand, obj),
                same_session=is_same,
                src=src,
                project_id=project_id,
                project_root=project_root,
                q_codes=q_codes,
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
