"""Regression boundaries for private, durable and bounded inductive observations."""

import json
from dataclasses import replace

import pytest
from scope_recall.core.claims import Qualification
from scope_recall.core.reflection_storage import decode_observations, next_reflection_due, queue_reflections
from scope_recall.core.reflection_validity import reflection_live
from test_claims import capture, draft
from test_importance_summaries import app  # noqa: F401
from test_reflection import ReflectionModel, observation, owner_api, populate, run


def test_private_dependency_blocks_read_hydration_and_release(app):
    from scope_recall.contracts import ContractError
    from scope_recall.core.visibility import ObjectRef, _released_claim

    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    owner_api(core, ctx).private_on(target="session", session="TEST-session-1")
    with core.storage.read(ctx) as tx:
        assert not reflection_live(tx, item)
        with pytest.raises(ContractError):
            _released_claim(tx, core.clock, ObjectRef("claim", item.ref, item.revision), automatic=True, history=False)
    packet = core.recall_packet(
        ctx,
        dict(
            protocol_version="1.1",
            request_id="TEST-private-observation",
            query="connection timeouts",
            mode="current",
            max_items=10,
            budget_tokens=4096,
        ),
    )
    assert not any(row["ref"] == item.ref for row in packet["items"])


def test_unrelated_backlog_preserves_observation_until_actual_conflict(app):
    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    for _ in range(260):
        capture(core, ctx, "TEST-owner mentions an unrelated weather report.")
    with core.storage.read(ctx) as tx:
        assert reflection_live(tx, item)
    # Each idle write advances only a bounded conflict page; reads retain the
    # last conclusion while the remaining source history is still being checked.
    for _ in range(4):
        with core.storage.write(ctx) as tx:
            from scope_recall.core.reflection_conflicts import advance_conflicts

            advance_conflicts(tx)
    capture(core, ctx, "TEST-project does not repeatedly encounter connection timeouts.")
    with core.storage.read(ctx) as tx:
        assert not reflection_live(tx, item)


_LONG_FILLER = "TEST-owner records an ordinary kitchen log. "
_LONG_TOPIC = "TEST-project repeatedly encounters connection timeouts."
_LONG_DENIAL = "TEST-project does not repeatedly encounter connection timeouts."
_LONG_UNRELATED_DENIAL = "The kitchen pantry does not contain any utensils. "


def _long_owner_message(length, *, sentence=None, position="middle"):
    """Build a stored user message of exactly ``length`` characters."""
    if sentence is None:
        return (_LONG_FILLER * (length // len(_LONG_FILLER) + 1))[:length]
    if position == "start":
        return (sentence + " " + _LONG_FILLER * (length // len(_LONG_FILLER) + 1))[:length]
    if position == "end":
        prefix_length = length - len(sentence) - 1
        prefix = (_LONG_FILLER * (prefix_length // len(_LONG_FILLER) + 1))[:prefix_length]
        return prefix + " " + sentence
    half = (length - len(sentence) - 2) // 2
    left = (_LONG_FILLER * (half // len(_LONG_FILLER) + 1))[:half]
    right_length = length - len(left) - len(sentence) - 2
    right = (_LONG_FILLER * (right_length // len(_LONG_FILLER) + 1))[:right_length]
    return left + " " + sentence + " " + right


def _long_message_with_negation_and_topic(length):
    """Place an unrelated denial near the start and the topic near the end, in separate sentences."""
    body_length = length - len(_LONG_UNRELATED_DENIAL) - len(_LONG_TOPIC) - 1
    body = (_LONG_FILLER * (body_length // len(_LONG_FILLER) + 1))[:body_length]
    return _LONG_UNRELATED_DENIAL + body + " " + _LONG_TOPIC


def _recall_observation(core, ctx, item):
    return core.recall_packet(
        ctx,
        dict(
            protocol_version="1.1",
            request_id="TEST-long-observation-view",
            query="TEST-project recurring connection timeouts",
            mode="current",
            max_items=10,
            budget_tokens=4096,
            focus_refs=[f"{item.ref}@{item.revision}"],
        ),
        deadline_seconds=10,
    )


@pytest.mark.parametrize("length", [8193, 65536])
def test_long_history_preserves_observation_progress_and_queued_work(app, length):
    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    long_source = capture(core, ctx, _long_message_with_negation_and_topic(length))
    assert len(long_source.event["content"]) == length
    with core.storage.write(ctx) as tx:
        tx._check().execute("UPDATE work_items SET state='done'")
    queued = capture(core, ctx, "TEST-owner records a routine pantry inventory note.")
    with core.storage.read(ctx) as tx:
        rowid = (
            tx._check()
            .execute(
                "SELECT rowid FROM source_events WHERE event_id=? AND source_revision=?",
                (queued.ref, queued.revision),
            )
            .fetchone()[0]
        )
    calls = []

    class EmptyConsolidation:
        def propose(self, messages, *, remaining_seconds):
            calls.append(messages)
            return json.dumps(json.loads(messages[-1]["content"])["empty_result"])

    core.consolidation = EmptyConsolidation()
    receipt = core.drain_worker(ctx, max_items=1, remaining_seconds=10)
    assert receipt.processed == 1 and receipt.completed == 1 and calls
    with core.storage.read(ctx) as tx:
        progress = (
            tx._check()
            .execute(
                "SELECT position,conflicted FROM observation_conflicts WHERE claim_ref=? AND claim_revision=?",
                (item.ref, item.revision),
            )
            .fetchone()
        )
        assert progress is not None and tuple(progress) == (rowid, 0)
        assert reflection_live(tx, item)
        state = (
            tx._check()
            .execute("SELECT state FROM work_items WHERE subject_ref=? AND work_type='consolidate'", (queued.ref,))
            .fetchone()[0]
        )
        assert state == "done"
    packet = _recall_observation(core, ctx, item)
    assert any(row["ref"] == item.ref for row in packet["items"])


@pytest.mark.parametrize("length", [8193, 65536])
@pytest.mark.parametrize("position", ["start", "middle", "end"])
def test_long_owner_denial_suppresses_observation_at_any_position(app, length, position):
    from scope_recall.core.reflection_conflicts import advance_conflicts

    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    denial = capture(core, ctx, _long_owner_message(length, sentence=_LONG_DENIAL, position=position))
    assert len(denial.event["content"]) == length
    with core.storage.write(ctx) as tx:
        advance_conflicts(tx)
    with core.storage.read(ctx) as tx:
        rowid = (
            tx._check()
            .execute(
                "SELECT rowid FROM source_events WHERE event_id=? AND source_revision=?",
                (denial.ref, denial.revision),
            )
            .fetchone()[0]
        )
        progress = (
            tx._check()
            .execute(
                "SELECT position,conflicted FROM observation_conflicts WHERE claim_ref=? AND claim_revision=?",
                (item.ref, item.revision),
            )
            .fetchone()
        )
        assert progress is not None and tuple(progress) == (rowid, 1)
        assert not reflection_live(tx, item)
    packet = _recall_observation(core, ctx, item)
    assert not any(row["ref"] == item.ref for row in packet["items"])


def test_single_long_line_denial_suppresses_observation(app):
    from scope_recall.core.reflection_conflicts import advance_conflicts

    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    prefix = ("x " * 65536)[: 65536 - len(_LONG_DENIAL) - 1]
    source = capture(core, ctx, prefix + " " + _LONG_DENIAL)
    assert len(source.event["content"]) == 65536 and "\n" not in source.event["content"]
    with core.storage.write(ctx) as tx:
        advance_conflicts(tx)
    with core.storage.read(ctx) as tx:
        rowid = (
            tx._check()
            .execute(
                "SELECT rowid FROM source_events WHERE event_id=? AND source_revision=?",
                (source.ref, source.revision),
            )
            .fetchone()[0]
        )
        progress = (
            tx._check()
            .execute(
                "SELECT position,conflicted FROM observation_conflicts WHERE claim_ref=? AND claim_revision=?",
                (item.ref, item.revision),
            )
            .fetchone()
        )
        assert progress is not None and tuple(progress) == (rowid, 1)
        assert not reflection_live(tx, item)


def test_cross_sentence_owner_correction_suppresses_observation(app):
    from scope_recall.core.reflection_conflicts import advance_conflicts

    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    capture(core, ctx, "Our project repeatedly encounters connection timeouts. That is no longer true.")
    with core.storage.write(ctx) as tx:
        advance_conflicts(tx)
    with core.storage.read(ctx) as tx:
        assert not reflection_live(tx, item)
    packet = _recall_observation(core, ctx, item)
    assert not any(row["ref"] == item.ref for row in packet["items"])


def test_cross_sentence_owner_correction_survives_many_terms_after_long_sentence(app):
    from scope_recall.core.reflection_conflicts import advance_conflicts

    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    distinct_terms = " ".join(f"signal{index}" for index in range(130))
    source = capture(
        core,
        ctx,
        "x " * 4200
        + distinct_terms
        + " TEST-project repeatedly encounters connection timeouts. That is no longer true.",
    )
    assert len(source.event["content"]) > 8192 and "\n" not in source.event["content"]
    with core.storage.write(ctx) as tx:
        advance_conflicts(tx)
    with core.storage.read(ctx) as tx:
        assert not reflection_live(tx, item)


def test_long_unpunctuated_filler_separates_unrelated_denial(app):
    from scope_recall.core.reflection_conflicts import advance_conflicts

    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    content = _LONG_TOPIC + " " + "TEST-filler " * 800 + "The garden has no pear trees."
    assert len(content) > 8192 and "\n" not in content
    source = capture(core, ctx, content)
    assert len(source.event["content"]) == len(content)
    with core.storage.write(ctx) as tx:
        advance_conflicts(tx)
    with core.storage.read(ctx) as tx:
        rowid = (
            tx._check()
            .execute(
                "SELECT rowid FROM source_events WHERE event_id=? AND source_revision=?",
                (source.ref, source.revision),
            )
            .fetchone()[0]
        )
        progress = (
            tx._check()
            .execute(
                "SELECT position,conflicted FROM observation_conflicts WHERE claim_ref=? AND claim_revision=?",
                (item.ref, item.revision),
            )
            .fetchone()
        )
        assert progress is not None and tuple(progress) == (rowid, 0)
        assert reflection_live(tx, item)


def test_cross_paragraph_owner_correction_suppresses_observation(app):
    from scope_recall.core.reflection_conflicts import advance_conflicts

    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    content = _LONG_FILLER * 200 + _LONG_TOPIC + "\n\nThat is no longer true."
    assert len(content) > 8192 and "\n\n" in content
    capture(core, ctx, content)
    with core.storage.write(ctx) as tx:
        advance_conflicts(tx)
    with core.storage.read(ctx) as tx:
        assert not reflection_live(tx, item)
    packet = _recall_observation(core, ctx, item)
    assert not any(row["ref"] == item.ref for row in packet["items"])


def test_invalid_observation_slot_accepts_new_supported_revision(app):
    core, ctx = app
    roots = populate(core, ctx)
    run(core, ctx, ReflectionModel())
    old = observation(core, ctx)
    owner_api(core, ctx).apply(owner_api(core, ctx).preview([roots[0].ref], mode="suppress"))
    with core.storage.read(ctx) as tx:
        assert not reflection_live(tx, old)
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    new = observation(core, ctx)
    assert new.ref == old.ref and new.revision > old.revision
    with core.storage.read(ctx) as tx:
        assert reflection_live(tx, new) and not reflection_live(tx, old)
        assert tx._check().execute("SELECT count(*) FROM observations WHERE claim_ref=?", (old.ref,)).fetchone()[0] == 2


@pytest.mark.parametrize("confirmed", [False, True])
def test_text_requalification_preserves_observation_state(app, confirmed):
    from scope_recall.core.requalify import requalify_claims

    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    item = observation(core, ctx)
    if confirmed:
        owner_api(core, ctx).revise(item.ref, expected_revision=item.revision, value=item.payload["value_text"])
    with core.storage.write(ctx) as tx:
        before = tx.claims.versions(item.ref)[-1]
        requalify_claims(tx, now=core.clock.utc_now(), dry_run=False, limit=16)
        after = tx.claims.versions(item.ref)[-1]
        assert (after.revision, after.state, after.reason) == (before.revision, before.state, before.reason)
        assert reflection_live(tx, after)


def test_obsolete_buffer_is_persisted_and_stops_immediate_wakes(app):
    core, ctx = app
    roots = populate(core, ctx)
    with core.storage.write(ctx) as tx:
        from scope_recall.core.reflection_storage import _discover

        _discover(tx, limit=8)
        original = tx.claims.append(
            "TEST-scope",
            draft(roots[0]),
            Qualification("active", "direct_report", "TEST-direct"),
            recorded_at=core.clock.utc_now(),
        )
        tx.claims.append(
            "TEST-scope",
            original.payload,
            Qualification("retracted", "direct_report", "TEST-withdrawn"),
            previous=original,
            recorded_at=core.clock.utc_now(),
        )
        assert queue_reflections(tx, now=core.clock.utc_now(), enabled=True) == 0
        assert tx._check().execute("SELECT json_array_length(buffered_json) FROM reflection_groups").fetchone()[0] == 7
        assert next_reflection_due(tx, now=core.clock.utc_now()) is None


def decoded_scene(core, ctx):
    roots = populate(core, ctx)
    with core.storage.write(ctx) as tx:
        queue_reflections(tx, now=core.clock.utc_now(), enabled=True)
        row = tx._check().execute("SELECT * FROM reflection_groups WHERE job_ref IS NOT NULL").fetchone()
        members = json.loads(row["manifest_json"])
    raw = ReflectionModel().judge(
        [
            dict(
                content=json.dumps(
                    dict(
                        task="reflect",
                        sources=[dict(m, content=s.event["content"]) for m, s in zip(members, roots, strict=True)],
                    )
                )
            )
        ],
        remaining_seconds=10,
    )
    value = json.loads(raw)
    value["observations"][0]["sessions"] = [1, 2]
    return roots, members, value


def test_invalid_candidate_does_not_discard_valid_sibling(app):
    core, ctx = app
    roots, members, value = decoded_scene(core, ctx)
    bad = dict(
        value["observations"][0],
        value_text="unsupported TEST value",
        evidence_spans=[dict(value["observations"][0]["evidence_spans"][0], quote="absent TEST quote")],
    )
    good = value["observations"][0]
    value["observations"] = [bad, good]
    assert len(decode_observations(value, members, roots)) == 1


@pytest.mark.parametrize("declared", [[1], [1, 99], [1, 2, 3]])
def test_declared_sessions_must_equal_actual_distinct_citations(app, declared):
    core, ctx = app
    roots, members, value = decoded_scene(core, ctx)
    value["observations"][0]["sessions"] = declared
    assert decode_observations(value, members, roots) == []


def test_scope_daily_reflection_cap_is_independent_and_visible(app):
    core, ctx = app
    model = ReflectionModel(empty=True)
    for _ in range(6):
        populate(core, ctx)
        run(core, ctx, model)
    assert len(model.calls) <= 4
    from scope_recall.core.reflection_policy import reflection_usage

    with core.storage.read(ctx) as tx:
        usage = reflection_usage(tx, now=core.clock.utc_now())
        assert usage[0]["limit"] == 4 and usage[0]["calls"] == len(model.calls)


def test_backfill_scans_one_page_before_cooldown(app):
    core, ctx = app
    populate(core, ctx, 40)
    model = ReflectionModel(empty=True)
    for _ in range(6):
        run(core, ctx, model)
    with core.storage.read(ctx) as tx:
        position = (
            tx._check()
            .execute("SELECT position FROM reflection_cursors WHERE audience NOT LIKE 'groups:%'")
            .fetchone()[0]
        )
    assert position == 8 and len(model.calls) <= 1
    with core.storage.read(ctx) as tx:
        assert next_reflection_due(tx, now=core.clock.utc_now()) > core.clock.utc_now()


def test_empty_groups_wait_for_more_new_evidence(app):
    core, ctx = app
    model = ReflectionModel(empty=True)
    for _ in range(2):
        populate(core, ctx)
        run(core, ctx, model)
    assert len(model.calls) == 2
    populate(core, ctx)
    run(core, ctx, model)
    assert len(model.calls) == 2


def test_valid_sibling_reaches_support_and_rejection_is_durable(app):
    core, ctx = app
    populate(core, ctx)

    class Mixed(ReflectionModel):
        def judge(self, messages, *, remaining_seconds):
            value = json.loads(super().judge(messages, remaining_seconds=remaining_seconds))
            if "observations" in value:
                good = value["observations"][0]
                bad = dict(good, evidence_spans=[dict(good["evidence_spans"][0], quote="absent TEST phrase")])
                value["observations"] = [bad, good]
            return json.dumps(value)

    model = Mixed()
    run(core, ctx, model)
    assert observation(core, ctx) is not None and len(model.calls) == 2
    with core.storage.read(ctx) as tx:
        rejected = tx._check().execute("SELECT candidate,reason FROM reflection_rejections").fetchall()
        assert len(rejected) == 1 and rejected[0][0] == 0 and rejected[0][1]


def test_private_rule_opened_and_closed_during_support_invalidates_result(app):
    core, ctx = app
    populate(core, ctx)
    api = owner_api(core, ctx)

    class ChangesPrivacy(ReflectionModel):
        def judge(self, messages, *, remaining_seconds):
            result = super().judge(messages, remaining_seconds=remaining_seconds)
            if json.loads(messages[-1]["content"]).get("task") != "reflect":
                api.private_on(target="session", session="TEST-session-2")
                api.private_off(target="session", session="TEST-session-2")
            return result

    run(core, ctx, ChangesPrivacy())
    assert observation(core, ctx) is None


def test_owner_suppressed_observation_is_not_renewed_by_model(app):
    core, ctx = app
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    old = observation(core, ctx)
    api = owner_api(core, ctx)
    api.apply(api.preview([old.ref], mode="suppress"))
    populate(core, ctx)
    run(core, ctx, ReflectionModel())
    with core.storage.read(ctx) as tx:
        assert tx.claims.current_revision(old.ref) == old.revision
        assert not reflection_live(tx, tx.claims.version(old.ref, old.revision))


def test_daily_counter_is_shared_across_projects_and_resets_only_at_utc_midnight(app):
    from scope_recall.core.reflection_policy import reflection_usage, reserve_call

    core, ctx = app
    with core.storage.write(ctx) as tx:
        assert [reserve_call(tx, "TEST-scope", now=core.clock.utc_now()) for _ in range(5)] == [
            True,
            True,
            True,
            True,
            False,
        ]
    other = replace(ctx, project_id="TEST-another-project")
    with core.storage.write(other) as tx:
        assert not reserve_call(tx, "TEST-scope", now=core.clock.utc_now())
        assert reflection_usage(tx, now=core.clock.utc_now())[0]["calls"] == 4
        assert reserve_call(tx, "TEST-scope", now="2026-09-07T00:00:00Z")


def test_doctor_reports_independent_scope_reflection_usage(app):
    from datetime import UTC, datetime

    from scope_recall.core.reflection_policy import reserve_call
    from scope_recall.maintenance.doctor_report import DoctorReport
    from scope_recall.maintenance.doctor_store import _derived_progress

    core, ctx = app
    now = datetime.now(UTC).isoformat()
    report = DoctorReport(host="hermes", status="ok")
    with core.storage.write(ctx) as tx:
        assert reserve_call(tx, "TEST-scope", now=now)
    with core.storage.read(ctx) as tx:
        _derived_progress(report, tx, ctx.binding)
    assert report.reflections["daily"][0]["calls"] == 1
    assert report.reflections["daily"][0]["limit"] == 4


def test_exhausted_scope_does_not_borrow_another_scopes_immediate_wake(app):
    from scope_recall.core.reflection_policy import reserve_call
    from scope_recall.core.reflection_storage import _discover

    core, ctx = app
    ctx = replace(ctx, allowed_scope_ids=ctx.binding.scope_ids)
    populate(core, ctx)
    with core.storage.write(ctx) as tx:
        for _ in range(4):
            assert reserve_call(tx, "TEST-scope", now=core.clock.utc_now())
        _discover(tx, limit=8)
        assert next_reflection_due(tx, now=core.clock.utc_now()) > core.clock.utc_now()


def test_another_authorized_audience_does_not_recount_old_sources(app):
    core, ctx = app
    populate(core, ctx)
    model = ReflectionModel(empty=True)
    run(core, ctx, model)
    assert len(model.calls) == 1
    run(core, replace(ctx, allowed_scope_ids=ctx.binding.scope_ids), model)
    assert len(model.calls) == 1


def test_buffered_available_scope_wakes_immediately(app):
    from scope_recall.core.reflection_storage import _discover

    core, ctx = app
    populate(core, ctx)
    with core.storage.write(ctx) as tx:
        _discover(tx, limit=8)
        assert next_reflection_due(tx, now=core.clock.utc_now()) == core.clock.utc_now()
