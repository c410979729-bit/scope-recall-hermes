"""Candidate evaluation attempts, provider errors and fenced verdicts.

Owned by the worker drain; model calls stay outside SQLite transactions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from typing import TypeVar, cast

from ..contracts import ClaimProposal, ContractError
from . import private
from .candidate_lifecycle import (
    CandidateEvaluationSnapshot,
    CandidateEvaluator,
    candidate_identity_restored,
    verified_human_principal_refs,
)
from .candidate_tables import UNRESOLVED_SUBJECT_REASON
from .claim_normalization import normalize_frame
from .claims import bind_claim_subject, evidence_refs, evidence_span_context
from .consolidate import candidate_evidence_sources
from .entry_control import paused_since, sources_paused
from .evidence_question import evidence_text, rooted_verdict
from .evidence_support import SupportVerdict, positioned, support_fingerprint, using_support
from .failure_policy import BUDGET_PAUSE_ERRORS
from .failure_retry import validation_feedback
from .mutate import apply_claim, validate_claims
from .source_qualification import condition_supports_value
from .source_records import StoredSource
from .work_storage import _lease_remaining
from .worker_consolidation import decode_consolidation_result
from .worker_outcomes import (
    DerivationFence,
    budget_left,
    claim_versions_mark,
    claims_changed,
    deadline_result,
    derivation_changed,
    model_failure,
    provider_prepare_budget,
    read_derivation_fence,
    stale_result,
    work_result,
)

_CANDIDATE_WRITEBACK_S = 2.0
_MIN_CANDIDATE_MODEL_S = 0.1


def _candidate_verdict(storage, clock, context, item, *, code: str, started: float, budget: float, mutate):
    """Record one fenced candidate outcome; ``mutate(tx, now)`` picks the transition."""
    if budget_left(started, clock, budget) <= 0:
        return deadline_result(storage, context, item)
    with storage.write(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
        now = clock.utc_now()
        if not tx.work._verify_lease(*item.lease, now=now):
            return stale_result(tx, item, code)
        return work_result(mutate(tx, now), error_code=code)


def _candidate_failure(
    verdict,
    item,
    *,
    code: str,
    field: str | None = None,
    budget_pause: bool = False,
    validation_code: str | None = None,
):
    evaluation_id = item.subject_revision

    def mutate(tx, now):
        if budget_pause:
            return tx.candidates.defer_budget(evaluation_id, item, now=now, code=code)
        safe_field = validation_feedback(validation_code or code, field)["field"] if field else None
        return tx.candidates.fail(
            evaluation_id, item, now=now, code=code, field=safe_field, validation_code=validation_code
        )

    return verdict(code=code, mutate=mutate)


class _StaleCandidateWrite(Exception):
    """Abort a verdict write transaction when completing the work item loses its lease."""

    def __init__(self, mutation) -> None:
        self.outcome = work_result(mutation)
        super().__init__(self.outcome)


def _defer_short_candidate_lease(tx, item, now, *, began: bool = False):
    """Refund the claim when its remaining window cannot support a request."""
    code = "lease_ending"
    mutation = tx.work.defer_without_attempt(*item.lease, now=now, error_code=code, seconds=1)
    if mutation.disposition != "stale" and began:
        tx.candidates._release_attempt(item.subject_revision, code, code)
    return mutation


def _apply_verdict(tx, item, current, value, live_sources, now):
    """Apply a decoded proposal and report whether an added condition was dropped."""
    # A verdict whose value no source it cites carries is no verdict on this candidate: the evaluation waits for
    # evidence as when the verdict's value is not in a root's words (``rooted_verdict``), instead of failing.
    validated = validate_claims(tx, value, item.scope_id, ungrounded_values=[])
    if not validated["claim_proposals"]:
        return None
    proposal = validated["claim_proposals"][0]

    roots = tx.claims.roots(evidence_refs(proposal))
    proposal = normalize_frame(proposal, roots)
    expected_candidate = replace(
        current.candidate,
        payload=normalize_frame(current.candidate.payload, tx.claims.roots(evidence_refs(current.candidate.payload))),
    )
    authorized_sources = tuple(source for source in live_sources if source is not None)
    # What the candidate is was recorded before the call; the verdict decides
    # whether the evidence supports it, with what value and on which quote.
    proposal = candidate_identity_restored(expected_candidate, authorized_sources, proposal)
    # A version the evaluator writes rests on a person's or a document's words, as a
    # consolidation's does, and those words carry what it says (``rooted_verdict``).

    texts = {(source.ref, source.revision): evidence_text(source) for source in authorized_sources}
    quoted = [
        (texts[key], span["quote"])
        for span in proposal["evidence_spans"]
        if (key := (span["source_ref"], span["source_revision"])) in texts
    ]
    if not rooted_verdict(proposal, quoted):
        return None
    original_conditions = current.candidate.payload["conditions"]
    conditions = proposal["conditions"]
    dropped_condition = False
    # A replacement of an existing condition retains the evaluator's existing
    # semantics; only pure additions can be distinguished without guessing.
    if all(condition in conditions for condition in original_conditions):
        source_text = "\n".join(
            evidence_span_context(root.content, span)
            for root in roots
            if root.capture_state == "complete" and not root.capture_gaps
            for span in proposal["evidence_spans"]
            if (span["source_ref"], span["source_revision"]) == (root.ref, root.revision)
        )
        kept = [
            condition
            for condition in conditions
            if condition in original_conditions
            or condition_supports_value(source_text, condition, proposal["value_text"])
        ]
        dropped_condition = len(kept) != len(conditions)
        if dropped_condition:
            proposal = {**proposal, "conditions": kept}
    is_positioned = positioned(proposal)
    verdicts = ()
    if is_positioned:
        contents = {(source.ref, source.revision): source.event["content"] for source in authorized_sources}
        # The candidate verdict supports the value. Attribution still needs the cited author's words.
        verdicts = (SupportVerdict(support_fingerprint(proposal, contents), "supported"),)
    human_target = expected_candidate.payload.get("subject") in verified_human_principal_refs(authorized_sources)
    if human_target:
        _bound, _is_bound, binding_issue = bind_claim_subject(
            cast(ClaimProposal, proposal),
            roots,
            semantic_support=is_positioned,
        )
        if binding_issue is not None:
            return None
    with using_support(verdicts):
        applied = apply_claim(tx, proposal, item.scope_id, now)
    applied_version = tx.claims.version(applied.ref, applied.revision)
    if applied_version is None or applied_version.payload.get("subject") != expected_candidate.payload.get("subject"):
        raise ContractError("DERIVATION_INVALID", "candidate_subject_binding")
    return applied, dropped_condition


def _live_evidence(tx, evaluation):
    """The sources an evaluation cites when every one is still there, unsuppressed and live; None when the
    candidate's authority is gone (the evaluation, a source, or a source's liveness)."""
    if evaluation is None:
        return None
    sources = tuple(tx.source(ref, revision) for ref, revision in evaluation.evidence_refs)
    if any(source is None or source.suppressed for source in sources):
        return None
    evidence_sources = tuple(source for source in sources if source is not None)
    for source in evidence_sources:
        try:
            tx.claims.require_live_source(source.ref, source.revision)
        except ContractError:
            return None
    return evidence_sources


def _record_verdict(tx, item, evaluation, dependencies, value, result_digest: str, now: str):
    """Record the model's verdict on a candidate, in the transaction that re-checked the lease: obsolete when the
    candidate, its evidence or anything it was judged on changed during the call; else the claim the verdict
    supports, if any, applied and the evaluation completed."""
    if paused_since(tx, dependencies.entries or {}):
        return work_result(
            tx.candidates.defer_entry(evaluation.evaluation_id, item, now=now), error_code="entry_paused"
        )
    current = tx.candidates.evaluation(evaluation.evaluation_id)
    if current is None:
        mutation = tx.candidates.obsolete(evaluation.evaluation_id, item, now=now, reason="authority_revoked")
        return work_result(mutation, error_code="authority_revoked")
    # The row's stamp identifies this model attempt; the recorded
    # dependencies say whether anything the verdict was judged on
    # changed.  A capture or a write to another object changes neither.
    if current.memory_epoch != dependencies.memory_epoch or derivation_changed(tx, dependencies) is not None:
        mutation = tx.candidates.obsolete(evaluation.evaluation_id, item, now=now, reason="memory_epoch_changed")
        return work_result(mutation, error_code="memory_epoch_changed")
    live_sources = tuple(tx.source(ref, revision) for ref, revision in current.evidence_refs)
    if any(source is None or source.suppressed for source in live_sources):
        mutation = tx.candidates.obsolete(evaluation.evaluation_id, item, now=now, reason="authority_revoked")
        return work_result(mutation, error_code="authority_revoked")
    mark = claim_versions_mark(tx)
    try:
        verdict = _apply_verdict(tx, item, current, value, live_sources, now)
    except ContractError as exc:
        # A rejection caused by a claim written during the call is
        # reported as the ``VERSION_CONFLICT`` (``memory_epoch``) of a changed dependency.
        if claims_changed(tx, dependencies, until=mark):
            raise ContractError("VERSION_CONFLICT", "memory_epoch") from exc
        raise
    if verdict is None:
        mutation = tx.candidates.complete(
            evaluation.evaluation_id,
            item,
            now=now,
            state="waiting_evidence",
            reason="insufficient_evidence",
            result_digest=result_digest,
        )
        return work_result(mutation)
    applied, dropped_condition = verdict
    # Another writer's version in the slot the verdict just wrote to
    # would have the stale verdict ordered against it; discard instead.
    if claims_changed(tx, dependencies, until=mark, claim_refs={applied.ref, current.candidate.ref}):
        raise ContractError("VERSION_CONFLICT", "memory_epoch")
    lifecycle_state = "resolved" if applied.state == "active" else "waiting_evidence"
    reason = "fact_active" if lifecycle_state == "resolved" else "evaluated_waiting_evidence"
    if dropped_condition:
        reason = "unsupported_added_condition_dropped"
    mutation = tx.candidates.complete(
        evaluation.evaluation_id,
        item,
        now=now,
        state=lifecycle_state,
        reason=reason,
        result_digest=result_digest,
    )
    if mutation.disposition == "stale":
        raise _StaleCandidateWrite(mutation)
    applied_head = tx.claims.version(applied.ref, applied.revision)
    if (applied.ref, applied.revision) != (
        current.candidate.ref,
        current.candidate.revision,
    ) and applied_head.current_revision == applied.revision:
        tx.candidates.register(
            applied.ref,
            applied.revision,
            observed_at=now,
            rule_version=current.candidate.rule_version,
            schedule_initial=False,
        )
        tx.candidates.inherit_answer(current, applied.revision, now=now, target_ref=applied.ref)
    return work_result(mutation)


_T = TypeVar("_T")


def _coerce_unpromoted_verdict(raw: _T) -> _T | str:
    """Treat a single unspanned or empty candidate verdict item as an explicit insufficient-evidence {}."""
    if type(raw) is not str:
        return raw
    encoded = raw.strip()
    if encoded.startswith("```"):
        lines = encoded.splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in {"```", "```json"} and lines[-1].strip() == "```":
            encoded = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(encoded)
    except ValueError:
        return raw
    if not isinstance(parsed, dict):
        return raw
    if parsed.get("resume_proposals") or parsed.get("reference_proposals"):
        return raw
    claims = parsed.get("claim_proposals")
    if isinstance(claims, list) and len(claims) == 1:
        only = claims[0]
        if only is None or (isinstance(only, dict) and (not only or only.get("evidence_spans") in (None, []))):
            return "{}"
    return raw


@dataclass(frozen=True)
class _CandidateAttempt:
    """Inputs pinned by the evaluation's at-most-once fence."""

    evaluation: CandidateEvaluationSnapshot
    evidence: tuple[StoredSource, ...]
    dependencies: DerivationFence
    feedback: dict | None
    model_end: float
    lease_until: str | None


def _start_candidate_attempt(tx, clock, item, *, started, budget):
    """Settle deterministic outcomes and claim an attempt only if a model request fits."""
    now = clock.utc_now()
    if not tx.work._verify_lease(*item.lease, now=now):
        return stale_result(tx, item)
    if tx.candidates.retire_unresolved_evaluation(item.subject_revision, now=now):
        return "obsolete", UNRESOLVED_SUBJECT_REASON, "obsolete"
    evaluation = tx.candidates.evaluation(item.subject_revision)
    evidence = _live_evidence(tx, evaluation)
    if evaluation is None or evidence is None:
        code = "authority_revoked"
        return work_result(tx.candidates.obsolete(item.subject_revision, item, now=now, reason=code), error_code=code)
    if sources_paused(tx, evidence):
        settled = tx.work.defer_without_attempt(*item.lease, now=now, error_code="entry_paused", seconds=60)
        return work_result(settled, error_code="entry_paused")
    settled = tx.candidates.settle_without_model(evaluation, item, evidence, now=now)
    if settled is not None:
        return work_result(settled)

    dependencies = read_derivation_fence(tx, scope_id=item.scope_id, sources=evidence)
    feedback = tx.work.derivation_feedback(item.work_id)
    until = tx._check().execute("SELECT lease_until FROM work_items WHERE work_id=?", (item.work_id,)).fetchone()[0]
    now = clock.utc_now()
    tick = clock.monotonic()
    model_end = started + provider_prepare_budget(clock, started, budget)
    if until is not None:
        # Convert the persisted UTC lease to the same monotonic deadline as the pass.
        model_end = min(model_end, tick + _lease_remaining(until, now) - _CANDIDATE_WRITEBACK_S)
    if evaluation.model_attempted_at is None and model_end - tick < _MIN_CANDIDATE_MODEL_S:
        return work_result(_defer_short_candidate_lease(tx, item, now), error_code="lease_ending")
    if not tx.candidates.begin_model_attempt(evaluation.evaluation_id, *item.lease, now=now):
        code = "candidate_attempt_interrupted"
        return work_result(tx.candidates.fail(evaluation.evaluation_id, item, now=now, code=code), error_code=code)
    return _CandidateAttempt(evaluation, evidence, dependencies, feedback, model_end, until)


def process_candidate_evaluation(
    storage,
    clock,
    context,
    item,
    *,
    evaluator: CandidateEvaluator,
    started: float,
    budget: float,
) -> tuple[str, str | None, str]:
    """Evaluate one snapshot; only explicit provider rejection can retry."""
    # The evaluation id is the subject revision of the work item.
    verdict = partial(_candidate_verdict, storage, clock, context, item, started=started, budget=budget)
    fail = partial(_candidate_failure, verdict, item)

    with storage.write(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
        attempt = _start_candidate_attempt(tx, clock, item, started=started, budget=budget)
    if isinstance(attempt, tuple):
        return attempt
    # The committed attempt fence prevents a replacement lease from calling again after a crash.
    evaluation, evidence_sources, dependencies = attempt.evaluation, attempt.evidence, attempt.dependencies
    try:
        repair = {"validation_feedback": attempt.feedback} if attempt.feedback is not None else {}
        blocked = private.outbound_blocked(
            storage, clock, context, sources=evidence_sources, claims=(evaluation.candidate,)
        )
        with storage.read(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
            interrupted = paused_since(tx, dependencies.entries or {})
        if blocked or interrupted:
            return (
                fail(code="private_mode", budget_pause=True)
                if blocked
                else verdict(
                    code="entry_paused",
                    mutate=lambda tx, now: tx.candidates.defer_entry(evaluation.evaluation_id, item, now=now),
                )
            )
        with private.using_outbound_check(
            lambda: private.outbound_blocked(
                storage, clock, context, sources=evidence_sources, claims=(evaluation.candidate,)
            )
        ):
            model_sources = candidate_evidence_sources(evaluation.candidate, evidence_sources)
            request_seconds = attempt.model_end - clock.monotonic()
            if attempt.lease_until is not None:
                lease_left = _lease_remaining(attempt.lease_until, clock.utc_now())
                request_seconds = min(request_seconds, lease_left - _CANDIDATE_WRITEBACK_S)
            if request_seconds < _MIN_CANDIDATE_MODEL_S:
                return verdict(
                    code="lease_ending",
                    mutate=lambda tx, now: _defer_short_candidate_lease(tx, item, now, began=True),
                )
            raw = evaluator.evaluate_candidate(
                evaluation.candidate, model_sources, remaining_seconds=request_seconds, **repair
            )
    except ContractError as exc:
        code = (exc.code or "candidate_evaluation_failed").lower()
        return fail(code=code, field=exc.field, budget_pause=code in BUDGET_PAUSE_ERRORS)
    except Exception as exc:  # noqa: BLE001 - provider implementations can raise arbitrary transport errors.
        code = model_failure(exc)[1]
        return fail(code=code, budget_pause=code in BUDGET_PAUSE_ERRORS)
    return _publish_candidate_verdict(
        storage, clock, context, item, attempt, (model_sources, raw), (started, budget), verdict
    )


def _publish_candidate_verdict(storage, clock, context, item, attempt, response, timing, verdict):
    """Decode the provider result and publish it through the original lease and derivation fence."""
    evaluation, dependencies = attempt.evaluation, attempt.dependencies
    model_sources, raw = response
    started, budget = timing
    fail = partial(_candidate_failure, verdict, item)
    try:
        normalized_raw = _coerce_unpromoted_verdict(raw)
        value = decode_consolidation_result(normalized_raw, model_sources, candidate=evaluation.candidate)
    except (ContractError, ValueError, TypeError, json.JSONDecodeError) as exc:
        contract = isinstance(exc, ContractError)
        return fail(
            code="derivation_invalid",
            field=exc.field if contract else "json_envelope",
            validation_code=exc.code if contract else "INPUT_INVALID",
        )
    result_digest = hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    try:
        with storage.write(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
            now = clock.utc_now()
            if not tx.work._verify_lease(*item.lease, now=now):
                return stale_result(tx, item)
            return _record_verdict(tx, item, evaluation, dependencies, value, result_digest, now)
    except _StaleCandidateWrite as exc:
        return exc.outcome
    except ContractError as exc:
        code = exc.code or "DERIVATION_INVALID"
        if code in {"SOURCE_MISSING", "VERSION_CONFLICT", "ACCESS_DENIED"}:
            reason = "memory_epoch_changed" if exc.field == "memory_epoch" else "authority_revoked"
            return verdict(
                code=reason,
                mutate=lambda tx, now: tx.candidates.obsolete(item.subject_revision, item, now=now, reason=reason),
            )
        return fail(code=code.lower(), field=exc.field)
