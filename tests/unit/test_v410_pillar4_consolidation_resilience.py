"""Worker resilience against malformed model items, evidence drift and short leases."""

import itertools
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from scope_recall.contracts import TrustedSourcePrincipal
from scope_recall.core import CoreConfig, MemoryCore, private, worker_entities
from scope_recall.core.artifact_storage import artifact_identity
from scope_recall.core.claims import Qualification
from scope_recall.core.entity_resolution import queue_entity_backfill
from scope_recall.core.worker_consolidation import decode_consolidation_result
from v11_support import context, source_event

SCOPE = "TEST-scope"


class Clock:
    """Advance the worker wall and monotonic clocks together."""

    elapsed = 0.0

    def utc_now(self):
        instant = datetime(2026, 9, 6, 12, tzinfo=UTC) + timedelta(seconds=self.elapsed)
        return instant.isoformat().replace("+00:00", "Z")

    def monotonic(self):
        return self.elapsed


@pytest.fixture
def store(tmp_path):
    ctx = replace(context(tmp_path / "TEST-resilience"), project_id="TEST-project", branch_id="TEST-main")
    core = MemoryCore(CoreConfig(ctx.binding), clock=Clock())
    core.initialize()
    core.test_sequence = itertools.count(1)
    return core, ctx


def _capture(core, ctx, text, **metadata):
    event = source_event(
        source_event_key=f"TEST-resilience/{next(core.test_sequence)}",
        origin="human_direct",
        role="user",
        content=text,
        occurred_at="2026-09-01T12:00:00Z",
        **metadata,
    )
    result = core.record_event(ctx, event, scope_id=SCOPE, remaining_seconds=10)
    return core.source(ctx, result.event_refs[0].ref, 1)


def _claim(source, value="blue", **changes):
    return {
        "kind": "fact",
        "subject": "TEST-Project",
        "predicate": "Color",
        "value_text": value,
        "conditions": [],
        "statement_kind": "assertion",
        "valid_from": source.event["occurred_at"],
        "valid_to": None,
        "evidence_spans": [dict(source_ref=source.ref, source_revision=source.revision, quote=source.event["content"])],
        **changes,
    }


class Model:
    """Return synthetic model envelopes without contacting a provider."""

    def __init__(self, value):
        self.value = value

    def propose(self, sources, **kwargs):
        return json.dumps(self.value)

    def evaluate_candidate(self, candidate, sources, **kwargs):
        return json.dumps(self.value)


def _truth(core, ctx):
    with core.storage.read(ctx) as tx:
        conn = tx._check()
        claims = [json.loads(row[0]) for row in conn.execute("SELECT payload_json FROM claim_versions")]
        errors = [
            tuple(row)
            for row in conn.execute("SELECT error_code,error_field FROM work_error_details ORDER BY detail_id")
        ]
    return claims, errors


def test_mixed_batch_keeps_valid_claim_and_drops_malformed_secret_and_forged_items(store):
    core, ctx = store
    source = _capture(core, ctx, "TEST-Project Color blue.")
    good = _claim(source)
    forged = _claim(source, "red")
    forged["evidence_spans"][0]["quote"] = " TEST-Project Color red.\n"
    secret = _claim(source, subject='PASSWORD="Synthet1c"meadow')
    model = Model(dict(claim_proposals=[forged, secret, good], resume_proposals=[{"goal": ""}]))
    result = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=20)

    assert (result.completed, result.retried, result.failed) == (1, 0, 0)
    claims, errors = _truth(core, ctx)
    assert [claim["value_text"] for claim in claims] == ["blue"]
    assert errors == [
        ("DERIVATION_INVALID", "claim_proposals[0].evidence_spans[0].quote"),
        ("INPUT_INVALID", "plaintext_secret_rejected"),
        ("INPUT_INVALID", "resume_proposals[0].goal"),
    ]


def test_resume_with_unrelated_artifact_isolated_at_publication(store):
    core, context = store
    ctx = replace(context, task_anchor="TEST-report")
    attachment_ctx = replace(ctx, session_id="TEST-attachment", task_anchor="TEST-other")
    ref = artifact_identity(ctx, SCOPE, "TEST-slide")
    attachment = _capture(core, attachment_ctx, "TEST slide was uploaded.", artifact_refs=[ref])
    core.records.register_artifact(
        ctx,
        key="TEST-slide",
        revision=1,
        scope_id=SCOPE,
        source_ref=f"{attachment.ref}@1",
        label="TEST slide",
        media_type="image/svg+xml",
        remaining_seconds=10,
    )
    goal = "请帮我整理测试报告。"
    source = _capture(core, ctx, f"{goal}\nTEST-Project Color blue.")
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE subject_ref=?", (attachment.ref,))
    resume = dict(
        goal=dict(text=goal, evidence_refs=[f"{source.ref}@1"]),
        decisions=[],
        verified_progress=[],
        open_items=[],
        blockers=[],
        next_step=None,
        next_step_basis="unknown",
        artifact_refs=[],
    )
    model = Model(
        dict(
            claim_proposals=[_claim(source)],
            resume_proposals=[dict(resume, artifact_refs=[f"{ref}@1"]), resume],
            reference_proposals=[{"mention": None}],
        )
    )
    result = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=20)

    assert (result.completed, result.retried) == (1, 0)
    claims, errors = _truth(core, ctx)
    assert [claim["value_text"] for claim in claims] == ["blue"]
    assert errors == [
        ("INPUT_INVALID", "reference_proposals[0].mention"),
        ("DERIVATION_INVALID", "artifact_version_evidence"),
    ]
    (saved,) = [episode.resume for episode in core.episodes(ctx) if episode.resume]
    assert saved["goal"] == resume["goal"]
    assert saved["artifact_refs"] == []


@pytest.mark.parametrize(
    ("case", "code", "field"),
    [
        ("goal", "INPUT_INVALID", "resume_proposals[0].goal"),
        ("interval", "DERIVATION_INVALID", "claim_proposals[0].valid_interval"),
        ("publication", "DERIVATION_INVALID", "evidence_value"),
    ],
)
def test_wholly_bad_batch_retries_with_original_contract_error(store, case, code, field):
    core, ctx = store
    source = _capture(core, ctx, "TEST-Project Color blue.")
    claim = _claim(source, "red")
    if case == "interval":
        claim["valid_from"] = "2026-09-06T00:00:00Z"
        claim["valid_to"] = "2026-09-05T00:00:00Z"
    value = {"resume_proposals": [{"goal": ""}]} if case == "goal" else {"claim_proposals": [claim]}
    result = core.drain_worker(ctx, consolidation=Model(value), max_items=1, remaining_seconds=20)

    assert result.retried == 1 and result.completed == 0
    assert result.items[0].error_detail == field
    assert _truth(core, ctx) == ([], [(code, field)])


def test_padded_literal_uses_the_hinted_occurrence_in_the_source_window(store):
    core, ctx = store
    quote = "我就2台电脑"
    source = _capture(core, ctx, f"{quote}。另一次：{quote}。")
    offset = 400
    window = SimpleNamespace(start=offset, final=False)
    page = SimpleNamespace(
        ref=source.ref, revision=source.revision, event=source.event, consolidation_window=window, capture_gaps=()
    )
    middle = offset + source.event["content"].rindex(quote)
    claim = _claim(source, "2台电脑")
    claim["evidence_spans"][0].update(quote=f" {quote}\n", start=middle - 1, end=middle + len(quote) + 1)
    result = decode_consolidation_result(json.dumps(dict(claim_proposals=[claim])), (page,))
    (span,) = result["claim_proposals"][0]["evidence_spans"]
    assert (span["quote"], span["start"], span["end"]) == (quote, middle, middle + len(quote))


def _evaluate(core, ctx, source, proposal, **changes):
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            SCOPE,
            proposal,
            Qualification("proposed", "inferred_suggestion", "TEST_candidate"),
            recorded_at=core.clock.utc_now(),
        )
        registration = tx.candidates.register(saved.ref, saved.revision, observed_at=core.clock.utc_now())
        assert registration.work_queued, registration
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type IN ('embed','consolidate')")
    quote = changes.pop("quote", f" {source.event['content']}\n")
    verdict = {**proposal, **changes, "evidence_spans": [dict(proposal["evidence_spans"][0], quote=quote)]}
    result = core.drain_worker(
        ctx, consolidation=Model({"claim_proposals": [verdict]}), max_items=1, remaining_seconds=20
    )
    with core.storage.read(ctx) as tx:
        return tx.claims.versions(saved.ref)[-1], result


def test_candidate_identity_and_padded_quote_publish_canonical_values(store):
    core, ctx = store
    source = _capture(core, ctx, "TEST-Project Color blue.")
    head, result = _evaluate(core, ctx, source, _claim(source), subject="  test-project ", predicate=" COLOR\n")
    assert result.completed == 1 and head.state == "active"
    assert (head.payload["subject"], head.payload["predicate"]) == ("TEST-Project", "Color")
    assert head.payload["evidence_spans"][0]["quote"] == source.event["content"]


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"subject": "other project"}, "candidate_subject"),
        ({"predicate": "does not use this color"}, "candidate_predicate"),
        ({"quote": " TEST-Project Color red.\n"}, "claim_proposals[0].evidence_spans[0].quote"),
    ],
)
def test_candidate_does_not_accept_identity_changes_or_invented_quotes(store, changes, field):
    core, ctx = store
    source = _capture(core, ctx, "TEST-Project Color blue.")
    head, result = _evaluate(core, ctx, source, _claim(source), **changes)
    assert (head.state == "proposed") and (result.retried + result.failed == 1)
    assert _truth(core, ctx)[1][-1] == ("DERIVATION_INVALID", field)


def test_missing_artifact_version_in_resume_preserves_valid_claim(store):
    core, context = store
    ctx = replace(context, task_anchor="TEST-missing-artifact")
    goal = "请帮我整理测试报告。"
    source = _capture(core, ctx, f"{goal}\nTEST-Project Color blue.")
    missing_ref = artifact_identity(ctx, SCOPE, "TEST-nonexistent")
    bad_resume = dict(
        goal=dict(text=goal, evidence_refs=[f"{source.ref}@1"]),
        decisions=[],
        verified_progress=[],
        open_items=[],
        blockers=[],
        next_step=None,
        next_step_basis="unknown",
        artifact_refs=[f"{missing_ref}@1"],
    )
    model = Model(dict(claim_proposals=[_claim(source)], resume_proposals=[bad_resume], reference_proposals=[]))
    result = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=20)
    assert (result.completed, result.retried) == (1, 0)
    claims, errors = _truth(core, ctx)
    assert [c["value_text"] for c in claims] == ["blue"]
    assert ("DERIVATION_INVALID", "artifact_version") in errors


def test_padded_third_party_quote_cannot_confirm_a_human_candidate(store):
    core, ctx = store
    target = "principal:TEST-owner"
    ctx = replace(ctx, source_principal=TrustedSourcePrincipal("human", "verified", principal_ref=target))
    source = _capture(core, ctx, "My boss prefers dark mode.")
    claim = _claim(source, "dark mode", kind="preference", subject=target, predicate="UI theme")
    head, result = _evaluate(core, ctx, source, claim, subject=" CURRENT_USER ")
    assert head.state == "proposed" and result.processed == 1


@pytest.mark.parametrize(
    ("lease", "elapsed", "queued_for", "seconds"),
    [(10, 3, 0, 5), (3, 2.2, 0, None), (3, 0, 0, 1.5), (3, 0, 2.2, None)],
)
def test_entity_judge_checks_the_live_lease_after_preparation(store, monkeypatch, lease, elapsed, queued_for, seconds):
    core, ctx = store
    # A grounded alias gives the otherwise unique entity a candidate to judge.
    source = _capture(core, ctx, "TEST-Project (TEST-Colorwheel) Color blue.")
    claim = _claim(source, entity_names=["TEST-Colorwheel"])
    with core.storage.write(ctx) as tx:
        tx.claims.append(
            SCOPE, claim, Qualification("active", "direct_report", "TEST_fact"), recorded_at=core.clock.utc_now()
        )
        queue_entity_backfill(tx, now=core.clock.utc_now())
        (item,) = tx.work.claim_next(
            "TEST-entity",
            core.clock.utc_now(),
            lease_seconds=lease,
            allowed_work_types=frozenset({"rebuild_projection"}),
        )
    original = worker_entities.entity_messages

    def prepare(*args, **kwargs):
        core.clock.elapsed += elapsed
        return original(*args, **kwargs)

    calls = []

    class Judge:
        def judge(self, messages, *, remaining_seconds):
            core.clock.elapsed += queued_for
            private.require_outbound()
            calls.append(remaining_seconds)
            return json.dumps(dict(support="supported", action="new", target_ref=None, target_revision=None))

    monkeypatch.setattr(worker_entities, "entity_messages", prepare)
    result = worker_entities.process_entity_projection(
        core.storage, core.clock, ctx, item, model=Judge(), started=0.0, budget=30
    )
    if seconds is None:
        assert calls == [] and result == ("deferred", "lease_ending", "pending")
        with core.storage.read(ctx) as tx:
            conn = tx._check()
            assert conn.execute("SELECT attempt FROM work_items WHERE work_id=?", (item.work_id,)).fetchone()[0] == 0
            assert conn.execute("SELECT work_id FROM entity_names").fetchone()[0] is None
    else:
        assert calls == [pytest.approx(seconds)] and result == ("completed", None, "done")
