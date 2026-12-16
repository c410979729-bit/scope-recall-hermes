"""Candidate retries target only the current question of a visible, evaluable head version."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
from scope_recall.core import suppression
from scope_recall.core.candidate_tables import STALE_QUESTION_REASON, parse_refs
from scope_recall.core.consolidate import candidate_evaluation_messages
from scope_recall.runtime.models import AuxiliaryModelError
from test_candidate_lifecycle import (
    Evaluator,
    _candidate,
    _candidate_rows,
    _finish_source_work,
    _settle_evidence,
    _sweep,
)
from test_claims import app, capture
from test_deletion import authorize, request


class _Failing:
    def __init__(self, error="model_output_interrupted"):
        self.error = error
        self.calls = 0

    def evaluate_candidate(self, candidate, sources, *, remaining_seconds, **kwargs):
        self.calls += 1
        raise AuxiliaryModelError(self.error)


class _RecordingEvaluator(Evaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = []

    def evaluate_candidate(self, candidate, sources, *, remaining_seconds, **kwargs):
        self.seen.append(tuple((source.ref, source.revision) for source in sources))
        return super().evaluate_candidate(candidate, sources, remaining_seconds=remaining_seconds)


def _candidate_state(core, ref):
    lifecycle, evaluations, work = _candidate_rows(core)
    return {
        "lifecycle": [row for row in lifecycle if row["candidate_ref"] == ref],
        "evaluations": [row for row in evaluations if row["candidate_ref"] == ref],
        "work": [row for row in work if row["subject_ref"] == "candidate:" + ref],
    }


def _row(rows, key, value):
    return next(row for row in rows if row[key] == value)


def _failed_candidate(core, ctx, slug, *, error="model_output_interrupted"):
    saved, source, _proposal, _registration = _candidate(core, ctx, key=f"TEST-retry/{slug}")
    _finish_source_work(core)
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=_Failing(error))
    state = _candidate_state(core, saved.ref)
    assert [row["state"] for row in state["evaluations"]] == ["failed"]
    assert [row["state"] for row in state["work"]] == ["failed"]
    return saved, source, state["evaluations"][0]["evaluation_id"], state["work"][0]["work_id"]


def _new_evidence(core, ctx, slug):
    source = capture(core, ctx, f"entity-{slug} property-{slug} 蓝色，新的证据。", key=f"TEST-retry/{slug}-new")
    _finish_source_work(core)
    _settle_evidence(core)
    return source


def _unsettled_evidence(core, ctx, slug):
    source = capture(core, ctx, f"entity-{slug} property-{slug} 蓝色，新的证据。", key=f"TEST-retry/{slug}-new")
    _finish_source_work(core)
    return source


def _assert_unscheduled_new_question(core, ctx, saved, evaluation_id):
    before = _candidate_state(core, saved.ref)
    evaluation = _row(before["evaluations"], "evaluation_id", evaluation_id)
    assert before["lifecycle"][0]["evidence_fingerprint"] == evaluation["evidence_fingerprint"]
    with core.storage.read(ctx) as tx:
        refs, digest = tx.candidates._question(saved.ref, saved.revision)
    assert refs
    assert digest != evaluation["evidence_fingerprint"]


def _interrupted_candidate(core, ctx, slug):
    saved, _source, _proposal, _registration = _candidate(core, ctx, key=f"TEST-retry/{slug}")
    _finish_source_work(core)
    with core.storage.write(ctx) as tx:
        (item,) = tx.work.claim_next(
            "TEST-crashed",
            core.clock.utc_now(),
            lease_seconds=60,
            limit=1,
            allowed_work_types=frozenset({"evaluate_candidate"}),
        )
        assert tx.candidates.begin_model_attempt(
            item.subject_revision, item.work_id, item.lease_token, item.lease_owner, now=core.clock.utc_now()
        )
        tx._check(write=True).execute(
            "UPDATE work_items SET lease_until='2026-09-06T11:00:00Z' WHERE work_id=?", (item.work_id,)
        )
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=Evaluator())
    state = _candidate_state(core, saved.ref)
    assert (state["work"][0]["state"], state["work"][0]["last_error_code"]) == (
        "failed",
        "candidate_attempt_interrupted",
    )
    return saved, state["work"][0]["work_id"], state["evaluations"][0]["evaluation_id"]


def _set_failure_code(core, failure_code, stale_work_id, stale_eval_id, current_work_id, current_eval_id):
    assert stale_work_id < current_work_id
    with closing(sqlite3.connect(core.storage.path)) as conn, conn:
        conn.execute(
            "UPDATE work_items SET last_error_code=? WHERE work_id IN (?,?)",
            (failure_code, stale_work_id, current_work_id),
        )
        conn.execute(
            "UPDATE candidate_evaluations SET failure_code=? WHERE evaluation_id IN (?,?)",
            (failure_code, stale_eval_id, current_eval_id),
        )
        conn.commit()
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM work_items WHERE work_id IN (?,?) AND state='failed' AND last_error_code=?",
                (stale_work_id, current_work_id, failure_code),
            ).fetchone()[0]
            == 2
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM candidate_evaluations"
                " WHERE evaluation_id IN (?,?) AND state='failed' AND failure_code=?",
                (stale_eval_id, current_eval_id, failure_code),
            ).fetchone()[0]
            == 2
        )


def test_retry_skips_failed_evaluation_superseded_by_new_question(app):
    core, ctx = app
    saved, _old_source, old_eval_id, old_work_id = _failed_candidate(core, ctx, "stale")
    new_source = _new_evidence(core, ctx, "stale")
    assert _sweep(core, ctx) == 1
    before = _candidate_state(core, saved.ref)
    old_eval = _row(before["evaluations"], "evaluation_id", old_eval_id)
    old_work = _row(before["work"], "work_id", old_work_id)
    current_eval = next(row for row in before["evaluations"] if row["evaluation_id"] != old_eval_id)
    assert current_eval["state"] == "queued"

    preview = core.operations.retry_failed_work(ctx, dry_run=True)
    assert preview["retried"] == 0
    assert preview["declined_work_items"] == [{"work_id": old_work_id, "reason": STALE_QUESTION_REASON}]
    assert core.operations.retry_failed_work(ctx, include_terminal=True, dry_run=True) == preview
    applied = core.operations.retry_failed_work(ctx, dry_run=False)
    assert applied == {**preview, "applied": True}
    after = _candidate_state(core, saved.ref)
    assert _row(after["evaluations"], "evaluation_id", old_eval_id) == old_eval
    assert _row(after["work"], "work_id", old_work_id) == old_work

    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1
    assert (new_source.ref, new_source.revision) in evaluator.seen[0]
    assert set(evaluator.seen[0]) == set(parse_refs(current_eval["evidence_refs_json"]))
    final = _candidate_state(core, saved.ref)
    assert _row(final["evaluations"], "evaluation_id", old_eval_id) == old_eval
    assert _row(final["work"], "work_id", old_work_id) == old_work


def test_batch_retry_after_two_failures_reopens_only_current_question(app):
    core, ctx = app
    saved, _source, old_eval_id, old_work_id = _failed_candidate(core, ctx, "twice")
    _new_evidence(core, ctx, "twice")
    assert _sweep(core, ctx) == 1
    state = _candidate_state(core, saved.ref)
    current_eval_id = next(row["evaluation_id"] for row in state["evaluations"] if row["evaluation_id"] != old_eval_id)
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=_Failing())
    state = _candidate_state(core, saved.ref)
    old_eval = _row(state["evaluations"], "evaluation_id", old_eval_id)
    old_work = _row(state["work"], "work_id", old_work_id)
    current_eval = _row(state["evaluations"], "evaluation_id", current_eval_id)
    current_work = next(row for row in state["work"] if row["work_id"] != old_work_id)
    assert old_eval["state"] == current_eval["state"] == "failed"

    preview = core.operations.retry_failed_work(ctx, dry_run=True)
    assert preview["retried"] == 1
    assert preview["retried_work_ids"] == [current_work["work_id"]]
    assert preview["declined_work_items"] == [{"work_id": old_work_id, "reason": STALE_QUESTION_REASON}]
    applied = core.operations.retry_failed_work(ctx, dry_run=False)
    assert applied == {**preview, "applied": True}
    after = _candidate_state(core, saved.ref)
    assert _row(after["evaluations"], "evaluation_id", old_eval_id) == old_eval
    assert _row(after["work"], "work_id", old_work_id) == old_work
    assert _row(after["evaluations"], "evaluation_id", current_eval_id)["state"] == "queued"
    assert _row(after["work"], "work_id", current_work["work_id"])["state"] == "pending"

    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1
    assert set(evaluator.seen[0]) == set(parse_refs(current_eval["evidence_refs_json"]))
    final = _candidate_state(core, saved.ref)
    assert _row(final["evaluations"], "evaluation_id", old_eval_id) == old_eval
    assert _row(final["work"], "work_id", old_work_id) == old_work


def test_retry_authority_follows_live_question_before_sweep(app):
    core, ctx = app
    saved, _source, old_eval_id, old_work_id = _failed_candidate(core, ctx, "unsettled")
    new_source = _unsettled_evidence(core, ctx, "unsettled")
    _assert_unscheduled_new_question(core, ctx, saved, old_eval_id)
    before = _candidate_state(core, saved.ref)
    old_eval = _row(before["evaluations"], "evaluation_id", old_eval_id)
    old_work = _row(before["work"], "work_id", old_work_id)

    preview = core.operations.retry_failed_work(ctx, dry_run=True)
    assert preview["retried"] == 0
    assert preview["declined_work_items"] == [{"work_id": old_work_id, "reason": STALE_QUESTION_REASON}]
    applied = core.operations.retry_failed_work(ctx, dry_run=False)
    assert applied == {**preview, "applied": True}
    after = _candidate_state(core, saved.ref)
    assert after == before
    assert _row(after["evaluations"], "evaluation_id", old_eval_id) == old_eval
    assert _row(after["work"], "work_id", old_work_id) == old_work

    _settle_evidence(core)
    assert _sweep(core, ctx) == 1
    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1
    assert (new_source.ref, new_source.revision) in evaluator.seen[0]
    final = _candidate_state(core, saved.ref)
    assert _row(final["evaluations"], "evaluation_id", old_eval_id) == old_eval
    assert _row(final["work"], "work_id", old_work_id) == old_work


def test_retry_authority_follows_lifecycle_question_over_latest_evaluation(app):
    core, ctx = app
    saved, _source, first_eval_id, first_work_id = _failed_candidate(core, ctx, "first")
    new_source = _new_evidence(core, ctx, "first")
    assert _sweep(core, ctx) == 1
    state = _candidate_state(core, saved.ref)
    latest_eval_id = next(row["evaluation_id"] for row in state["evaluations"] if row["evaluation_id"] != first_eval_id)
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=_Failing())
    state = _candidate_state(core, saved.ref)
    first_eval = _row(state["evaluations"], "evaluation_id", first_eval_id)
    latest_eval = _row(state["evaluations"], "evaluation_id", latest_eval_id)
    latest_work = next(row for row in state["work"] if row["work_id"] != first_work_id)
    assert first_eval["state"] == latest_eval["state"] == "failed"

    with closing(sqlite3.connect(core.storage.path)) as conn, conn:
        conn.execute(
            "UPDATE candidate_lifecycle SET evidence_fingerprint=?,rule_version=? "
            "WHERE candidate_ref=? AND candidate_revision=?",
            (first_eval["evidence_fingerprint"], first_eval["rule_version"], saved.ref, saved.revision),
        )
        conn.execute(
            "UPDATE source_events SET suppressed=1 WHERE event_id=?",
            (new_source.ref,),
        )
        conn.commit()
        assert (
            conn.execute("SELECT count(*) FROM candidate_evidence WHERE candidate_ref=?", (saved.ref,)).fetchone()[0]
            == 2
        )
        assert (
            conn.execute("SELECT suppressed FROM source_events WHERE event_id=?", (new_source.ref,)).fetchone()[0] == 1
        )
    with core.storage.read(ctx) as tx:
        refs, digest = tx.candidates._question(saved.ref, saved.revision)
    assert refs == parse_refs(first_eval["evidence_refs_json"])
    assert digest == first_eval["evidence_fingerprint"]

    preview = core.operations.retry_failed_work(ctx, dry_run=True)
    assert preview["retried"] == 1
    assert preview["retried_work_ids"] == [first_work_id]
    assert preview["declined_work_items"] == [{"work_id": latest_work["work_id"], "reason": STALE_QUESTION_REASON}]
    applied = core.operations.retry_failed_work(ctx, dry_run=False)
    assert applied == {**preview, "applied": True}
    after = _candidate_state(core, saved.ref)
    assert _row(after["evaluations"], "evaluation_id", first_eval_id)["state"] == "queued"
    assert _row(after["work"], "work_id", first_work_id)["state"] == "pending"
    assert _row(after["evaluations"], "evaluation_id", latest_eval_id) == latest_eval
    assert next(row for row in after["work"] if row["work_id"] == latest_work["work_id"]) == latest_work

    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1
    assert set(evaluator.seen[0]) == set(parse_refs(first_eval["evidence_refs_json"]))
    final = _candidate_state(core, saved.ref)
    assert _row(final["evaluations"], "evaluation_id", latest_eval_id) == latest_eval
    assert next(row for row in final["work"] if row["work_id"] == latest_work["work_id"]) == latest_work


@pytest.mark.parametrize("include_terminal", [False, True])
def test_suppressed_failed_candidate_is_declined_until_suppression_released(app, include_terminal):
    core, ctx = app
    saved, source, old_eval_id, old_work_id = _failed_candidate(core, ctx, "muted")
    authorize(core, ctx, saved, mode="suppress")
    core.forget(ctx, request(saved, mode="suppress"), remaining_seconds=10)
    _finish_source_work(core)
    before = _candidate_state(core, saved.ref)
    assert before["lifecycle"][0]["processing_state"] == "blocked"
    old_eval = _row(before["evaluations"], "evaluation_id", old_eval_id)
    old_work = _row(before["work"], "work_id", old_work_id)

    preview = core.operations.retry_failed_work(ctx, include_terminal=include_terminal, dry_run=True)
    assert preview["retried"] == 0
    assert preview["declined_work_items"] == [{"work_id": old_work_id, "reason": STALE_QUESTION_REASON}]
    applied = core.operations.retry_failed_work(ctx, include_terminal=include_terminal, dry_run=False)
    assert applied == {**preview, "applied": True}
    after = _candidate_state(core, saved.ref)
    assert after == before
    assert _row(after["evaluations"], "evaluation_id", old_eval_id) == old_eval
    assert _row(after["work"], "work_id", old_work_id) == old_work

    with core.storage.write(ctx) as tx:
        suppression.release(
            tx,
            (tx.deletions.target(saved.ref), tx.deletions.target(source.ref)),
            now=core.clock.utc_now(),
        )
    released = core.operations.retry_failed_work(ctx, include_terminal=include_terminal, dry_run=True)
    assert released["retried"] == 1 and released["declined"] == 0
    assert core.operations.retry_failed_work(ctx, include_terminal=include_terminal, dry_run=False)["retried"] == 1
    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1


def test_partially_released_suppression_does_not_call_model(app):
    core, ctx = app
    saved, source, old_eval_id, old_work_id = _failed_candidate(core, ctx, "partial")
    authorize(core, ctx, saved, mode="suppress")
    core.forget(ctx, request(saved, mode="suppress"), remaining_seconds=10)
    _finish_source_work(core)
    with core.storage.write(ctx) as tx:
        suppression.release(tx, (tx.deletions.target(saved.ref),), now=core.clock.utc_now())
    with closing(sqlite3.connect(core.storage.path)) as conn:
        assert conn.execute("SELECT suppressed FROM source_events WHERE event_id=?", (source.ref,)).fetchone()[0] == 1

    before = _candidate_state(core, saved.ref)
    old_work = _row(before["work"], "work_id", old_work_id)
    assert (_row(before["evaluations"], "evaluation_id", old_eval_id)["state"], old_work["state"]) == (
        "failed",
        "failed",
    )
    preview = core.operations.retry_failed_work(ctx, dry_run=True)
    assert preview["retried"] == 0
    assert preview["declined_work_items"] == [{"work_id": old_work_id, "reason": STALE_QUESTION_REASON}]
    applied = core.operations.retry_failed_work(ctx, dry_run=False)
    assert applied == {**preview, "applied": True}
    after = _candidate_state(core, saved.ref)
    assert after == before
    assert _row(after["evaluations"], "evaluation_id", old_eval_id)["state"] == "failed"
    assert _row(after["work"], "work_id", old_work_id)["state"] == "failed"
    assert _row(after["work"], "work_id", old_work_id)["attempt"] == old_work["attempt"]

    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 0
    final = _candidate_state(core, saved.ref)
    assert _row(final["evaluations"], "evaluation_id", old_eval_id)["state"] == "failed"
    assert _row(final["work"], "work_id", old_work_id)["state"] == "failed"
    assert _row(final["work"], "work_id", old_work_id)["attempt"] == old_work["attempt"]


def test_reconcile_repairs_stale_queued_bookkeeping_without_moving_lifecycle(app):
    core, ctx = app
    saved, _source, old_eval_id, old_work_id = _failed_candidate(core, ctx, "reconcile")
    _new_evidence(core, ctx, "reconcile")
    assert _sweep(core, ctx) == 1
    before = _candidate_state(core, saved.ref)
    old_work = _row(before["work"], "work_id", old_work_id)
    current_eval = next(row for row in before["evaluations"] if row["evaluation_id"] != old_eval_id)
    current_work = next(row for row in before["work"] if row["work_id"] != old_work_id)
    assert before["lifecycle"][0]["processing_state"] == "pending_evaluation"
    with closing(sqlite3.connect(core.storage.path)) as conn, conn:
        conn.execute(
            """UPDATE candidate_evaluations SET state='queued',reason='new_evidence',completed_at=NULL,
               model_attempted_at=NULL,failure_code=NULL WHERE evaluation_id=?""",
            (old_eval_id,),
        )
        conn.commit()

    preview = core.operations.retry_failed_work(ctx, dry_run=True)
    assert preview["retried"] == 0
    assert preview["reconciled_evaluations"] == 1
    assert preview["declined_work_items"] == [{"work_id": old_work_id, "reason": STALE_QUESTION_REASON}]
    applied = core.operations.retry_failed_work(ctx, dry_run=False)
    assert applied == {**preview, "applied": True}
    after = _candidate_state(core, saved.ref)
    assert after["lifecycle"][0] == before["lifecycle"][0]
    assert _row(after["evaluations"], "evaluation_id", current_eval["evaluation_id"]) == current_eval
    assert _row(after["work"], "work_id", current_work["work_id"]) == current_work
    assert _row(after["work"], "work_id", old_work_id) == old_work
    repaired = _row(after["evaluations"], "evaluation_id", old_eval_id)
    assert (repaired["state"], repaired["reason"], repaired["failure_code"]) == (
        "failed",
        "work_failed",
        "model_output_interrupted",
    )
    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1
    assert set(evaluator.seen[0]) == set(parse_refs(current_eval["evidence_refs_json"]))


def test_reconcile_sole_stale_queued_bookkeeping_keeps_lifecycle(app):
    core, ctx = app
    saved, _source, old_eval_id, old_work_id = _failed_candidate(core, ctx, "reconcile-sole")
    _new_evidence(core, ctx, "reconcile-sole")
    assert _sweep(core, ctx) == 1
    before = _candidate_state(core, saved.ref)
    current_eval = next(row for row in before["evaluations"] if row["evaluation_id"] != old_eval_id)
    current_work = next(row for row in before["work"] if row["work_id"] != old_work_id)
    with closing(sqlite3.connect(core.storage.path)) as conn, conn:
        conn.execute(
            """UPDATE candidate_evaluations SET state='queued',reason='new_evidence',completed_at=NULL,
               model_attempted_at=NULL,failure_code=NULL WHERE evaluation_id=?""",
            (old_eval_id,),
        )
        conn.execute(
            "UPDATE candidate_evaluations SET state='obsolete' WHERE evaluation_id=?",
            (current_eval["evaluation_id"],),
        )
        conn.execute(
            "UPDATE work_items SET state='obsolete',last_error_code='superseded' WHERE work_id=?",
            (current_work["work_id"],),
        )
        conn.commit()
    preview = core.operations.retry_failed_work(ctx, dry_run=True)
    assert preview["reconciled_evaluations"] == 1
    assert preview["retried"] == 0
    assert preview["declined_work_items"] == [{"work_id": old_work_id, "reason": STALE_QUESTION_REASON}]
    applied = core.operations.retry_failed_work(ctx, dry_run=False)
    assert applied == {**preview, "applied": True}
    after = _candidate_state(core, saved.ref)
    assert after["lifecycle"][0] == before["lifecycle"][0]
    repaired = _row(after["evaluations"], "evaluation_id", old_eval_id)
    assert (repaired["state"], repaired["reason"], repaired["failure_code"]) == (
        "failed",
        "work_failed",
        "model_output_interrupted",
    )


@pytest.mark.parametrize("stale_delayed", [False, True])
def test_stale_queued_residue_does_not_call_model_or_hide_current_question(app, stale_delayed):
    from datetime import datetime, timedelta

    core, ctx = app
    saved, _source, old_eval_id, old_work_id = _failed_candidate(core, ctx, "residue")
    new_source = _new_evidence(core, ctx, "residue")
    assert _sweep(core, ctx) == 1
    before = _candidate_state(core, saved.ref)
    current_eval = next(row for row in before["evaluations"] if row["evaluation_id"] != old_eval_id)
    current_work = next(row for row in before["work"] if row["work_id"] != old_work_id)
    stale_available_at = core.clock.utc_now()
    if stale_delayed:
        stale_available_at = (
            (datetime.fromisoformat(stale_available_at.replace("Z", "+00:00")) + timedelta(days=1))
            .isoformat()
            .replace("+00:00", "Z")
        )
    with closing(sqlite3.connect(core.storage.path)) as conn, conn:
        conn.execute(
            """UPDATE candidate_evaluations SET state='queued',reason='operator_retry',completed_at=NULL,
               model_attempted_at=NULL,failure_code=NULL WHERE evaluation_id=?""",
            (old_eval_id,),
        )
        conn.execute(
            "UPDATE work_items SET state='pending',available_at=?,attempt=0,last_error_code=NULL WHERE work_id=?",
            (stale_available_at, old_work_id),
        )
        conn.commit()

    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    if stale_delayed:
        settled = _candidate_state(core, saved.ref)
        current_eval_settled = _row(settled["evaluations"], "evaluation_id", current_eval["evaluation_id"])
        assert current_eval_settled["state"] == "waiting_evidence"
        assert settled["lifecycle"][0]["processing_state"] == "waiting_evidence"
        assert settled["lifecycle"][0]["reason"] == "insufficient_evidence"
        assert _row(settled["evaluations"], "evaluation_id", old_eval_id)["state"] == "queued"
        lifecycle = settled["lifecycle"]
        # Unlocking the stale task after the current question settles must leave the lifecycle intact.
        with closing(sqlite3.connect(core.storage.path)) as conn, conn:
            conn.execute(
                "UPDATE work_items SET available_at=? WHERE work_id=?",
                (core.clock.utc_now(), old_work_id),
            )
            conn.commit()
        core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
        assert _candidate_state(core, saved.ref)["lifecycle"] == lifecycle

    assert evaluator.calls == 1
    assert (new_source.ref, new_source.revision) in evaluator.seen[0]
    assert set(evaluator.seen[0]) == set(parse_refs(current_eval["evidence_refs_json"]))
    after = _candidate_state(core, saved.ref)
    old_eval = _row(after["evaluations"], "evaluation_id", old_eval_id)
    old_work = _row(after["work"], "work_id", old_work_id)
    current_eval_after = _row(after["evaluations"], "evaluation_id", current_eval["evaluation_id"])
    current_work_after = _row(after["work"], "work_id", current_work["work_id"])
    assert old_eval["state"] == old_work["state"] == "obsolete"
    assert old_eval["model_attempted_at"] is None
    assert current_eval_after["state"] == "waiting_evidence"
    assert current_eval_after["model_attempted_at"] is not None
    assert current_work_after["state"] == "done"
    assert after["lifecycle"][0]["reason"] == "insufficient_evidence"


def test_automatic_interrupted_recovery_skips_stale_question_before_limit(app):
    core, ctx = app
    stale, _source, stale_eval_id, stale_work_id = _failed_candidate(core, ctx, "crash-stale")
    _unsettled_evidence(core, ctx, "crash-stale")
    _assert_unscheduled_new_question(core, ctx, stale, stale_eval_id)
    current, current_work_id, current_eval_id = _interrupted_candidate(core, ctx, "crash-current")
    _set_failure_code(
        core,
        "candidate_attempt_interrupted",
        stale_work_id,
        stale_eval_id,
        current_work_id,
        current_eval_id,
    )
    stale_before = _candidate_state(core, stale.ref)
    stale_eval = _row(stale_before["evaluations"], "evaluation_id", stale_eval_id)
    stale_work = _row(stale_before["work"], "work_id", stale_work_id)

    with core.storage.write(ctx) as tx:
        recovered = tx.work.recover_interrupted_attempts(
            now=core.clock.utc_now(),
            allowed_work_types=frozenset({"evaluate_candidate"}),
            limit=1,
        )
    assert recovered == 1
    stale_after = _candidate_state(core, stale.ref)
    assert _row(stale_after["evaluations"], "evaluation_id", stale_eval_id) == stale_eval
    assert _row(stale_after["work"], "work_id", stale_work_id) == stale_work
    current_after = _candidate_state(core, current.ref)
    current_work = _row(current_after["work"], "work_id", current_work_id)
    assert current_work["state"] == "pending"
    assert "interrupted_retry:1" in current_work["last_error_code"]
    assert _row(current_after["evaluations"], "evaluation_id", current_eval_id)["state"] == "queued"
    assert current_after["lifecycle"][0]["processing_state"] == "pending_evaluation"
    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1


def test_automatic_derivation_recovery_skips_stale_question_before_limit(app):
    core, ctx = app
    stale, _source, stale_eval_id, stale_work_id = _failed_candidate(core, ctx, "derive-stale")
    _unsettled_evidence(core, ctx, "derive-stale")
    _assert_unscheduled_new_question(core, ctx, stale, stale_eval_id)
    current, _source, current_eval_id, current_work_id = _failed_candidate(core, ctx, "derive-current")
    _set_failure_code(
        core,
        "derivation_invalid",
        stale_work_id,
        stale_eval_id,
        current_work_id,
        current_eval_id,
    )
    stale_before = _candidate_state(core, stale.ref)
    stale_eval = _row(stale_before["evaluations"], "evaluation_id", stale_eval_id)
    stale_work = _row(stale_before["work"], "work_id", stale_work_id)

    with core.storage.write(ctx) as tx:
        recovered = tx.work.recover_invalid_derivations(
            now=core.clock.utc_now(),
            allowed_work_types=frozenset({"evaluate_candidate"}),
            limit=1,
        )
    assert recovered == 1
    stale_after = _candidate_state(core, stale.ref)
    assert _row(stale_after["evaluations"], "evaluation_id", stale_eval_id) == stale_eval
    assert _row(stale_after["work"], "work_id", stale_work_id) == stale_work
    current_after = _candidate_state(core, current.ref)
    current_work = _row(current_after["work"], "work_id", current_work_id)
    assert current_work["state"] == "pending"
    assert current_work["last_error_code"] == "derivation_retry:1|derivation_invalid"
    assert _row(current_after["evaluations"], "evaluation_id", current_eval_id)["state"] == "queued"
    assert current_after["lifecycle"][0]["processing_state"] == "pending_evaluation"
    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1


def test_automatic_oversized_recovery_skips_stale_question_before_limit(app):
    core, ctx = app
    stale, _source, stale_eval_id, stale_work_id = _failed_candidate(core, ctx, "oversized-stale")
    _unsettled_evidence(core, ctx, "oversized-stale")
    _assert_unscheduled_new_question(core, ctx, stale, stale_eval_id)
    current, _source, current_eval_id, current_work_id = _failed_candidate(
        core, ctx, "oversized-current", error="input_invalid"
    )
    _set_failure_code(
        core,
        "INPUT_INVALID",
        stale_work_id,
        stale_eval_id,
        current_work_id,
        current_eval_id,
    )
    stale_before = _candidate_state(core, stale.ref)
    stale_eval = _row(stale_before["evaluations"], "evaluation_id", stale_eval_id)
    stale_work = _row(stale_before["work"], "work_id", stale_work_id)

    with core.storage.write(ctx) as tx:
        recovered = tx.candidates.recover_oversized_evaluations(
            now=core.clock.utc_now(), formatter=candidate_evaluation_messages, limit=1
        )
    assert recovered == 1
    stale_after = _candidate_state(core, stale.ref)
    assert _row(stale_after["evaluations"], "evaluation_id", stale_eval_id) == stale_eval
    assert _row(stale_after["work"], "work_id", stale_work_id) == stale_work
    current_after = _candidate_state(core, current.ref)
    current_work = _row(current_after["work"], "work_id", current_work_id)
    current_eval = _row(current_after["evaluations"], "evaluation_id", current_eval_id)
    assert current_work["state"] == "pending"
    assert current_work["last_error_code"].startswith("budget_upgrade:")
    assert (current_eval["state"], current_eval["reason"]) == ("queued", "budget_upgrade")
    assert (current_after["lifecycle"][0]["processing_state"], current_after["lifecycle"][0]["reason"]) == (
        "pending_evaluation",
        "budget_upgrade",
    )
    evaluator = _RecordingEvaluator()
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert evaluator.calls == 1
