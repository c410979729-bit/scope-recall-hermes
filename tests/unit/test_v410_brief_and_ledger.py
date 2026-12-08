"""Project-grounded ambient recall and session delivery guarantees."""

import itertools
import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest
from scope_recall.core import CoreConfig, MemoryCore, session_brief
from scope_recall.core.background_context import background_candidates
from scope_recall.core.episodes import source_watermark
from scope_recall.core.management import MemoryManagement
from scope_recall.core.recall_budget import canonical_render_json
from scope_recall.core.restore import InstallationMaintenance
from scope_recall.core.retrieval import SearchContext

from tests.contract.test_claims import Clock, accept, capture, draft
from tests.v11_support import context, recall_item, recall_packet, recall_request

CLUE_PREFIX = "clue_directory; unexpanded summary clue, call inspect before relying on details; "


@pytest.fixture
def app(tmp_path):
    base = context(tmp_path / "TEST-brief-ledger")
    binding = replace(base.binding, installation_kind="shared")
    ctx = replace(base, binding=binding, entry_id="codex", project_root="c:/test/workspace-a")
    core = MemoryCore(CoreConfig(binding), clock=Clock())
    core.initialize()
    core.test_sequence = itertools.count(1)
    with core.storage.write(ctx) as tx:
        for entry in ("codex", "claude"):
            tx.registry.register_entry(entry, entry, "codex", now=core.clock.now)
    return core, ctx


def _preference(core, ctx, name, *, kind="preference", pinned=False, importance=4, extra_source=None, predicate=None):
    source = capture(core, ctx, f"TEST-project prefers {name}.")
    proposal = draft(source, name, kind=kind, predicate=predicate or f"style {name}", statement_kind="assertion")
    if extra_source is not None:
        proposal["evidence_spans"].extend(draft(extra_source)["evidence_spans"])
    item = accept(core, ctx, proposal).items[0]
    assert item.state == "active"
    owner = MemoryManagement(core, InstallationMaintenance(replace(ctx, allowed_scope_ids=ctx.binding.scope_ids)))
    owner.importance(item.ref, expected_revision=item.revision, importance=importance, pinned=pinned)
    return item


def _background_refs(core, ctx):
    search = SearchContext.from_request(
        recall_request(query="TEST-project prefers"), ctx, now=core.clock.now, deadline=core.clock.monotonic() + 5
    )
    with core.storage.read(ctx) as tx:
        background = background_candidates(
            tx, search, core.recall_pipeline.storage_reader, core.clock, query_evidence=True
        )
    return {candidate.ref for candidate, _ in background}


def _brief_refs(core, ctx):
    with core.storage.write(ctx) as tx:
        session_brief.rebuild_scope(tx, "TEST-scope", core.clock.now)
    return {item["ref"] for item in core.session_brief(ctx)["items"]}


def _ambient_refs(core, ctx):
    return _brief_refs(core, ctx), _background_refs(core, ctx)


def _task(core, ctx, name, *, extra_context=None):
    source = capture(core, ctx, f"TEST 继续核对{name}，余下两处尚未核对。")
    refs = [f"{source.ref}@{source.revision}"]
    open_items = []
    if extra_context is not None:
        extra = capture(core, extra_context, "TEST 继续核对备用图纸，尺寸尚未核对。")
        extra_ref = f"{extra.ref}@{extra.revision}"
        refs.append(extra_ref)
        open_items.append({"text": extra.event["content"], "evidence_refs": [extra_ref]})
    proposal = dict(
        episode_ref=None,
        goal={"text": source.event["content"], "evidence_refs": refs[:1]},
        decisions=[],
        verified_progress=[],
        open_items=open_items,
        blockers=[],
        next_step=None,
        next_step_basis="unknown",
        artifact_refs=[],
        source_watermark=source_watermark(refs),
        evidence_refs=refs,
    )
    return core.records.accept_consolidation(
        ctx,
        dict(
            protocol_version="1.1",
            source_refs=refs,
            claim_proposals=[],
            resume_proposals=[proposal],
            reference_proposals=[],
        ),
        scope_id="TEST-scope",
        remaining_seconds=10,
    ).items[0]


def test_project_filter_precedes_brief_and_profile_windows(app):
    core, writer = app
    foreign = replace(writer, project_root="c:/test/workspace-b", session_id="TEST-foreign")
    for n in range(25):
        _preference(core, foreign, f"foreign {n}", importance=5)
    local = _preference(core, writer, "local style")
    local_rule = _preference(core, writer, "local rule", kind="constraint")
    reader = replace(writer, project_root="C:/Test/Workspace-A/.", session_id="TEST-reader")
    assert _ambient_refs(core, reader) == ({local.ref, local_rule.ref}, {local.ref, local_rule.ref})


@pytest.mark.parametrize(("reader_identity", "matches"), [("remote", True), ("local", False), ("unverified", False)])
def test_remote_project_root_requires_same_verified_identity_and_entry(app, reader_identity, matches):
    core, writer = app
    remote = replace(writer, project_identity="remote")
    local_entry = _preference(core, remote, "local entry style")
    other_entry = replace(remote, entry_id="claude")
    _preference(core, other_entry, "foreign entry style", kind="constraint")
    reader = replace(remote, project_identity=reader_identity, session_id="TEST-reader")
    expected = {local_entry.ref} if matches else set()
    assert _ambient_refs(core, reader) == (expected, expected)
    assert _ambient_refs(core, replace(reader, session_id=remote.session_id)) == ({local_entry.ref}, {local_entry.ref})


def test_mixed_support_is_ineligible_but_global_pin_crosses_projects(app):
    core, writer = app
    foreign = replace(writer, project_root="c:/test/workspace-b", session_id="TEST-foreign")
    second_source = capture(core, foreign, "TEST-project prefers mixed style.")
    _preference(core, writer, "mixed style", extra_source=second_source)
    pinned = _preference(core, foreign, "owner pinned style", pinned=True)
    reader = replace(writer, session_id="TEST-reader")
    assert _ambient_refs(core, reader) == ({pinned.ref}, {pinned.ref})
    assert _ambient_refs(core, writer) == ({pinned.ref}, {pinned.ref})


def test_each_support_may_match_the_session_or_the_verified_project(app):
    core, writer = app
    earlier = replace(writer, session_id="TEST-earlier")
    same_project = capture(core, earlier, "TEST-project prefers supported style.")
    unrooted = replace(writer, project_root=None)
    preference = _preference(core, unrooted, "supported style", extra_source=same_project)
    assert _ambient_refs(core, writer) == ({preference.ref}, {preference.ref})


@pytest.mark.parametrize("different", ["directory", "entry", "unverified", "unbound"])
def test_ordinary_background_rejects_the_only_task_without_project_ownership(app, different):
    core, reader = app
    reader = replace(reader, project_identity="remote")
    changes = {
        "directory": {"project_root": "c:/test/workspace-b"},
        "entry": {"entry_id": "claude"},
        "unverified": {"project_identity": "unverified"},
        "unbound": {"project_root": None},
    }
    writer = replace(reader, session_id="TEST-foreign", task_anchor="TEST-foreign-task", **changes[different])
    task = _task(core, writer, "外部项目图纸")
    assert task.ref in _background_refs(core, writer)
    assert task.ref not in _background_refs(core, reader)


def test_task_rejects_mixed_resume_evidence_even_with_a_session_match(app):
    core, writer = app
    writer = replace(writer, task_anchor="TEST-mixed-task")
    foreign = replace(writer, project_root="c:/test/workspace-b", session_id="TEST-foreign")
    task = _task(core, writer, "本项目图纸", extra_context=foreign)
    assert task.ref not in _brief_refs(core, writer)
    assert task.ref not in _background_refs(core, writer)


def test_brief_ranks_project_tasks_and_decisions_before_the_scope_limits(app):
    core, writer = app
    writer = replace(writer, project_id="TEST-project-a")
    local_task = _task(core, replace(writer, task_anchor="TEST-local-task"), "本项目图纸")
    local_decision = _preference(
        core, replace(writer, session_id="TEST-local-decision"), "local color", kind="decision"
    )
    foreign = replace(
        writer, project_id="TEST-project-b", project_root="c:/test/workspace-b", session_id="TEST-foreign"
    )
    core.clock.now = "2026-09-07T12:00:00Z"
    for n in range(5):
        episode = replace(foreign, session_id=f"TEST-foreign-{n}", task_anchor=f"TEST-foreign-{n}")
        _task(core, episode, f"外部项目图纸{n}")
        _preference(core, foreign, f"foreign color {n}", kind="decision", importance=5)
    with core.storage.write(writer) as tx:
        assert session_brief.rebuild_scope(tx, "TEST-scope", core.clock.now)
        (encoded,) = tx._check().execute("SELECT items_json FROM session_briefs").fetchone()
        cached = json.loads(encoded)
    assert len(cached) == 8
    assert {local_task.ref, local_decision.ref}.isdisjoint(item["ref"] for item in cached)
    reader = replace(writer, session_id="TEST-reader")
    assert {item["ref"] for item in core.session_brief(reader)["items"]} == {local_task.ref, local_decision.ref}


def test_brief_requires_important_or_pinned_decisions(app):
    core, ctx = app
    _preference(core, ctx, "minor color", kind="decision", importance=3)
    important = _preference(core, ctx, "important color", kind="decision", importance=4)
    pinned = _preference(core, ctx, "pinned color", kind="decision", importance=2, pinned=True)

    assert _brief_refs(core, ctx) == {important.ref, pinned.ref}


@pytest.mark.parametrize("snapshot_type", [frozenset, set, tuple])
def test_brief_host_dedup_survives_preparation_and_authority_recheck(app, snapshot_type, monkeypatch):
    core, ctx = app
    duplicate = "TEST-project stores drawings in the archive"
    source = capture(core, ctx, duplicate)
    rule = accept(
        core,
        ctx,
        draft(
            source,
            "in the archive",
            kind="constraint",
            predicate="stores drawings",
            statement_kind="assertion",
            valid_from=None,
            importance=4,
        ),
    ).items[0]
    keep = _preference(core, ctx, "local color")
    task = _task(core, replace(ctx, task_anchor="TEST-brief-task"), "项目图纸")
    assert _brief_refs(core, ctx) == {rule.ref, keep.ref, task.ref}
    entries = snapshot_type([f"  {duplicate}  ", "TEST 继续核对项目图纸，余下两处尚未核对。"])

    brief = core.session_brief(ctx, deliver=True, defer_confirmation=True, host_memory_entries=entries)
    assert {item["ref"] for item in brief["items"]} == {keep.ref, task.ref}
    prepared = core.prepare_session_injection(ctx, brief["text"], brief=brief)
    assert rule.ref not in prepared["_injection"]["text"]

    checks = []
    safe_line = session_brief._safe_line

    def observe(tx, search, item, intervals, hydration):
        checks.append(item["ref"])
        return safe_line(tx, search, item, intervals, hydration)

    # A later truth write requires confirmation to recheck the retained lines.
    capture(core, replace(ctx, session_id="TEST-unrelated"), "TEST unrelated background note.")
    monkeypatch.setattr(session_brief, "_safe_line", observe)
    assert core.confirm_session_brief(ctx, prepared, remaining_seconds=1) == "brief_delivered"
    assert set(checks) == {keep.ref, task.ref}


def test_brief_reads_760_scopes_with_a_fixed_number_of_sql_statements(tmp_path):
    scopes = frozenset(f"TEST-scope-{n}" for n in range(759)) | {"TEST-scope"}
    base = context(tmp_path / "TEST-brief-batch")
    binding = replace(base.binding, scope_ids=scopes, installation_kind="shared")
    writer = replace(base, binding=binding, entry_id="codex", project_root="c:/test/workspace")
    core = MemoryCore(CoreConfig(binding), clock=Clock())
    core.initialize()
    core.test_sequence = itertools.count(1)
    with core.storage.write(writer) as tx:
        tx.registry.register_entry("codex", "codex", "codex", now=core.clock.now)
    preference = _preference(core, writer, "local style")
    assert _brief_refs(core, writer) == {preference.ref}
    reader = replace(writer, allowed_scope_ids=scopes, session_id="TEST-reader")
    with core.storage.write(reader) as tx:
        tx._check().execute(
            "INSERT INTO session_briefs(scope_id,version,signature,generated_at,items_json) "
            "SELECT scope_id,1,'TEST-empty',?,'[]' FROM instance_scopes WHERE scope_id!='TEST-scope'",
            (core.clock.now,),
        )
    statements = []
    with core.storage.read(reader) as tx:
        conn = tx._check()
        conn.set_trace_callback(statements.append)
        try:
            brief = session_brief.read_snapshot(tx, core.clock, reader)
        finally:
            conn.set_trace_callback(None)
    assert {item["ref"] for item in brief["items"]} == {preference.ref}
    windows = [statement for statement in statements if "FROM session_briefs" in statement]
    assert len(windows) == 3
    assert all("IN (SELECT value FROM json_each(" in statement for statement in windows)


def _mark(tx, core, ctx, kind, ref, revision=1, *, cutoff=0, level="full"):
    session_brief.mark_delivered(
        tx,
        ctx,
        [dict(kind=kind, ref=ref, revision=revision, delivery_level=level)],
        core.clock.now,
        cutoff,
        "question",
    )


def test_delivery_level_is_monotonic_within_the_compaction_watermark(app):
    core, ctx = app
    with core.storage.write(ctx) as tx:
        _mark(tx, core, ctx, "claim", "TEST-ref", cutoff=1, level="clue")
        assert not session_brief.already_injected(tx, "claim", "TEST-ref", 1)
        _mark(tx, core, ctx, "procedure", "TEST-ref", cutoff=1)
        _mark(tx, core, ctx, "claim", "TEST-ref", cutoff=1, level="clue")
        assert session_brief.already_injected(tx, "procedure", "TEST-ref", 1)
        _mark(tx, core, ctx, "claim", "TEST-ref", cutoff=2, level="clue")
        _mark(tx, core, ctx, "claim", "TEST-ref", cutoff=1)
        assert not session_brief.already_injected(tx, "claim", "TEST-ref", 1)
        assert tuple(
            tx._check().execute("SELECT delivery_compacted_seq,delivery_level FROM session_brief_injections").fetchone()
        ) == (2, "clue")


def test_only_current_session_and_watermark_deduplicate_full_objects(app):
    core, ctx = app
    with core.storage.write(ctx) as tx:
        for kind in ("event", "task", "artifact"):
            _mark(tx, core, ctx, kind, f"TEST-{kind}")
            assert session_brief.already_injected(tx, kind, f"TEST-{kind}", 1)
        assert session_brief.already_injected(tx, "episode", "TEST-task", 1)
    for other in (
        replace(ctx, session_id="TEST-other"),
        replace(ctx, entry_id="claude"),
        replace(ctx, compaction_seq=1, compaction_epoch="TEST-compact"),
    ):
        with core.storage.read(other) as tx:
            assert not session_brief.already_injected(tx, "event", "TEST-event", 1)
            assert not session_brief.already_injected(tx, "episode", "TEST-task", 1)


def _deliver_clue(core, ctx, item, *, revision):
    packet = recall_packet(
        schema="scope-recall.recall_context/1.1",
        items=[
            recall_item(
                ref=item.ref, revision=revision, content="Directory clue", applicability=CLUE_PREFIX + "same scope"
            )
        ],
    )
    prepared = core.prepare_session_injection(ctx, canonical_render_json(packet))
    assert prepared["_injection"]["items"]
    assert core.confirm_session_brief(ctx, prepared, remaining_seconds=1) == "brief_delivered"


@pytest.mark.parametrize("withdraw", [False, True])
def test_clue_notice_rechecks_without_disclosing_replacement(app, withdraw):
    core, ctx = app
    item = _preference(core, ctx, "old style")
    _deliver_clue(core, ctx, item, revision=1)
    owner = MemoryManagement(core, InstallationMaintenance(ctx))
    if withdraw:
        owner.apply(owner.preview([item.ref], mode="suppress"))
    else:
        owner.revise(item.ref, expected_revision=1, value="replacement body")
    prepared = core.prepare_session_injection(ctx, "")
    (notice,) = prepared["_injection"]["notices"]
    expected = (
        "withdrawn; do not rely on it." if withdraw else "corrected; inspect current version before relying on it."
    )
    assert notice["text"] == f"{item.ref}@1: {expected}"
    assert notice["corrected"] is not withdraw
    assert notice["_statement"] is None and notice["current"] is None
    assert "replacement body" not in prepared["_injection"]["text"]
    if not withdraw:
        notice["text"] += " replacement body"
        assert core.confirm_session_brief(ctx, prepared, remaining_seconds=1) == "brief_invalidated"
        notice["text"] = f"{item.ref}@1: {expected}"
    assert core.confirm_session_brief(ctx, prepared, remaining_seconds=1) == "brief_delivered"
    assert not core.prepare_session_injection(ctx, "")["_injection"]["notices"]


def test_newer_clue_keeps_the_older_full_correction(app):
    core, ctx = app
    item = _preference(core, ctx, "old style")
    owner = MemoryManagement(core, InstallationMaintenance(ctx))
    owner.revise(item.ref, expected_revision=1, value="second body")
    with core.storage.write(ctx) as tx:
        _mark(tx, core, ctx, "claim", item.ref)
        _mark(tx, core, ctx, "claim", item.ref, revision=2, level="clue")
    owner.revise(item.ref, expected_revision=2, value="third body")
    prepared = core.prepare_session_injection(ctx, "")
    notices = {n["revision"]: n for n in prepared["_injection"]["notices"]}
    assert "third body" in notices[1]["text"]
    assert notices[2]["text"] == f"{item.ref}@2: corrected; inspect current version before relying on it."
    assert notices[2]["_statement"] is None and notices[2]["current"] is None
    assert core.confirm_session_brief(ctx, prepared, remaining_seconds=1) == "brief_delivered"


def test_upgrade_1135_marks_legacy_brief_tasks_as_clues(app):
    core, ctx = app
    with core.storage.write(ctx) as tx:
        tx._check().executemany(
            "INSERT INTO session_brief_injections(entry_id,session_id,object_kind,object_ref,revision,"
            "delivered_at,source) VALUES(?,?,?,?,1,?,?)",
            [
                (ctx.entry_id, ctx.session_id, kind, ref, core.clock.now, source)
                for kind, ref, source in (
                    ("episode", "TEST-goal", "brief"),
                    ("episode", "TEST-resume", "question"),
                    ("event", "TEST-legacy", "brief"),
                )
            ],
        )
    with closing(sqlite3.connect(core.storage.path)) as conn, conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(session_brief_injections)")}
        if "delivery_level" in columns:
            conn.execute("ALTER TABLE session_brief_injections DROP COLUMN delivery_level")
        conn.execute("UPDATE instance_meta SET schema_version=1135")
        conn.execute("PRAGMA user_version=1135")
    from scope_recall.core.schema import SCHEMA_VERSION

    assert core.storage.initialize(remaining_seconds=30).schema_version == SCHEMA_VERSION
    with core.storage.write(ctx) as tx:
        conn = tx._check()
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert conn.execute("SELECT schema_version FROM instance_meta").fetchone()[0] == SCHEMA_VERSION
        assert dict(conn.execute("SELECT object_ref,delivery_level FROM session_brief_injections")) == {
            "TEST-goal": "clue",
            "TEST-resume": "full",
            "TEST-legacy": "full",
        }
        assert not session_brief.already_injected(tx, "episode", "TEST-goal", 1)
        assert session_brief.already_injected(tx, "episode", "TEST-resume", 1)
        assert session_brief.already_injected(tx, "event", "TEST-legacy", 1)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE session_brief_injections SET delivery_level='invalid'")


@pytest.mark.parametrize("source", ["brief", "question"])
def test_outline_only_delivery_is_a_clue_and_does_not_disclose_corrections(app, source):
    core, ctx = app
    value = "TEST outline words " * 12 + "TEST long ending"
    item = _preference(core, ctx, value, predicate="outline style")
    packet = recall_packet(
        schema="scope-recall.recall_context/1.1",
        items=[recall_item(ref=item.ref, revision=1, content=value)],
    )
    core.config = replace(core.config, injection_format="outline")
    if source == "brief":
        assert _brief_refs(core, ctx) == {item.ref}
        brief = core.session_brief(ctx, deliver=True, defer_confirmation=True)
        prepared = core.prepare_session_injection(ctx, brief["text"], brief=brief)
    else:
        prepared = core.prepare_session_injection(ctx, canonical_render_json(packet))
    assert "TEST long ending" not in prepared["_injection"]["text"]
    assert "[summary]" in prepared["_injection"]["text"]
    assert core.confirm_session_brief(ctx, prepared, remaining_seconds=1) == "brief_delivered"
    with core.storage.read(ctx) as tx:
        assert not session_brief.already_injected(tx, "claim", item.ref, 1)
        assert tuple(tx._check().execute("SELECT source,delivery_level FROM session_brief_injections").fetchone()) == (
            source,
            "clue",
        )
    core.config = replace(core.config, injection_format="json")
    full = core.prepare_session_injection(ctx, canonical_render_json(packet))
    assert "TEST long ending" in full["_injection"]["text"]
    owner = MemoryManagement(core, InstallationMaintenance(ctx))
    owner.revise(item.ref, expected_revision=1, value="replacement body")
    prepared = core.prepare_session_injection(ctx, "")
    (notice,) = prepared["_injection"]["notices"]
    assert notice["text"] == f"{item.ref}@1: corrected; inspect current version before relying on it."
    assert notice["_statement"] is None and notice["current"] is None
