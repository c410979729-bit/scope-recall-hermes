import gc
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from scope_recall.contracts import InstanceBinding, TrustedContext, validate_capture
from scope_recall.core.retrieval import AUTOMATIC_PACKET_BUDGET_UNITS
from scope_recall.core.schema import SUPPRESSION_TRIGGERS

ROOT = Path(__file__).resolve().parents[1]


def replay_capture_inbox(core, context, *, host, timeout=30.0):
    """Replay the context's due inbox rows with the host's real authorization until they are drained.

    Fail when a replayable row makes no progress for ``timeout`` seconds; deferred and terminal rows are not due.
    """
    from scope_recall.adapters.clients.authorization import build_ingress_authorizer as client_authorizer
    from scope_recall.adapters.hermes.authorization import build_ingress_authorizer as hermes_authorizer
    from scope_recall.core.capture_inbox import replay_inbox
    from scope_recall.core.inbox_rules import deferred_path, replayable

    binding = core.storage.binding
    authorize = (hermes_authorizer if host == "hermes" or binding.installation_kind == "shared" else client_authorizer)(
        binding
    )
    last_rows = None
    progress_deadline = time.monotonic() + timeout
    while True:
        now = datetime.fromisoformat(core.clock.utc_now().replace("Z", "+00:00"))
        with core.storage.read(context) as tx:
            rows = tuple(
                (token, code)
                for token, code, scope, project, branch in tx._check().execute(
                    "SELECT token,last_error_code,scope_id,project_id,branch_id FROM capture_inbox ORDER BY token"
                )
                if scope in context.allowed_scope_ids
                and project == context.project_id
                and branch == context.branch_id
                and code != "VERSION_CONFLICT"
                and deferred_path(code) != "rekey"
                and replayable(code, now)
            )
        if not rows:
            return
        if rows != last_rows:
            last_rows = rows
            progress_deadline = time.monotonic() + timeout
        remaining = progress_deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"capture inbox replay made no progress for {timeout}s: {rows!r}")
        replay_inbox(core.storage, core.clock, context, authorize=authorize, remaining_seconds=remaining)
        time.sleep(min(0.05, remaining))


@dataclass
class FixedInputs:
    now: datetime = datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc)
    sequence: int = 0

    def time(self):
        return self.now.isoformat()

    def next_id(self):
        self.sequence += 1
        return f"TEST-generated-{self.sequence}"


def context(directory, origin="human_direct", test_mode=True, scope="TEST-scope"):
    binding = InstanceBinding("TEST-agent", "TEST-installation", directory, frozenset({scope}), test_mode)
    return TrustedContext(binding, "TEST-session", frozenset({scope}), origin)


def source_event(**changes):
    event = dict(
        protocol_version="1.1",
        source_event_key="TEST-S1/m1",
        source_revision=1,
        origin="human_direct",
        role="user",
        content="仅 TEST 项目用白色，内部表保留价格。",
        occurred_at="2026-09-05T12:00:00Z",
        recorded_at="2026-09-05T12:00:00Z",
        time_precision="instant",
        capture_state="complete",
        evidence_refs=[],
    )
    event.update(changes)
    return event


def recall_request(**changes):
    request = dict(
        protocol_version="1.1",
        request_id="TEST-request",
        query="继续 TEST 项目",
        mode="auto",
        max_items=6,
        budget_tokens=AUTOMATIC_PACKET_BUDGET_UNITS,
    )
    request.update(changes)
    return request


def recall_item(**changes):
    item = dict(
        ref="TEST-claim",
        revision=1,
        kind="claim",
        content="TEST 白色",
        temporal_status="current",
        origin="human_direct",
        applicability="仅 TEST 项目",
        evidence_refs=["TEST-event@1"],
        expandable=True,
        basis="direct_report",
    )
    item.update(changes)
    return item


def recall_packet(**changes):
    packet = dict(
        protocol_version="1.1",
        request_id="TEST-request",
        status="ok",
        memory_epoch=1,
        items=[recall_item()],
        gaps=[],
        diagnostic_ref=None,
        answerability="supported",
        coverage="partial",
        unmet_needs=[],
    )
    packet.update(changes)
    return packet


def proposal(**changes):
    claim = dict(
        kind="constraint",
        subject="TEST-project",
        predicate="palette",
        value_text="仅项目用白色",
        conditions=["仅 TEST 项目"],
        statement_kind="assertion",
        valid_from=None,
        valid_to=None,
        evidence_spans=[dict(source_ref="TEST-event", source_revision=1, quote="仅 TEST 项目用白色")],
    )
    result = dict(
        protocol_version="1.1",
        source_refs=["TEST-event@1"],
        claim_proposals=[claim],
        resume_proposals=[],
        reference_proposals=[],
    )
    result.update(changes)
    return result


def public_cases(filename):
    return [
        json.loads(line) for line in (ROOT / "fixtures" / filename).read_text(encoding="utf-8").splitlines() if line
    ]


def raw_case_inputs(case_id, directory, clock):
    route = json.loads((ROOT / "fixtures/input_routes.json").read_text(encoding="utf-8"))["cognitive"][case_id]
    if route["input_status"] != "raw_text_ready":
        raise NotImplementedError(f"{case_id}: requires actual {route['required_setup']}")
    case = next(c for c in public_cases("cognitive_cases.jsonl") if c["id"] == case_id)
    events = []
    for raw in case["source_events"]:
        event = source_event(
            **raw,
            recorded_at=clock.time(),
            occurred_at=None,
            time_precision="unknown",
            dataset_id="SYNTHETIC_TEST_ONLY",
        )
        events.append(validate_capture(event, context(directory, raw["origin"])))
    return {"events": events, "query": {"session": case["query"]["session"], "text": case["query"]["text"]}}


#: What each schema step added.  A fabricated older store is a fresh one with
#: the later objects removed; every test that needs one goes through here, so a
#: new step is added in one place instead of in each of them.
_LEXICAL_PROJECTION_1108 = (
    """CREATE TABLE lexical_projection (
        term TEXT NOT NULL, event_id TEXT NOT NULL, source_revision INTEGER NOT NULL,
        PRIMARY KEY(term,event_id,source_revision)
    ) STRICT, WITHOUT ROWID""",
    """INSERT INTO lexical_projection(term,event_id,source_revision)
        SELECT t.term,e.event_id,e.source_revision FROM lexical_postings p
        JOIN lexical_terms t ON t.term_id=p.term_id JOIN source_events e ON e.source_id=p.source_id""",
    "CREATE INDEX lexical_source ON lexical_projection(event_id,source_revision)",
)
_SCHEMA_STEPS = {
    1138: {
        "indexes": (
            "source_persisted_at",
            "source_admission_disposition",
            "work_type_state",
            "source_entry_origin",
            "claim_scope_kind",
        )
    },
    1137: {
        "indexes": (
            "work_subject_state",
            "summary_group_subject",
            "source_scope_role_partition",
            "source_deferred_admission",
            "claim_aliases",
        )
    },
    1136: {"columns": (("session_brief_injections", "delivery_level"),)},
    1135: {"tables": ("model_revision_receipts",)},
    1134: {
        "before": tuple(
            f"DROP TRIGGER {name}"
            for name in (
                "storage_cursor_insert",
                "storage_cursor_update",
                "storage_cursor_delete",
                "source_secret_body_changed",
            )
        ),
        "columns": (
            ("source_events", "secret_scan_version"),
            ("source_events", "secret_scan_names"),
            ("source_events", "secret_scan_input_sha256"),
            ("instance_meta", "storage_revision"),
        ),
    },
    1133: {"indexes": ("claim_profile_heads",)},
    1132: {
        "before": (
            "DROP TRIGGER claim_terms_insert",
            "DROP TRIGGER claim_terms_delete",
            "DROP TRIGGER claim_terms_update",
            "DROP TRIGGER claim_terms_head",
        ),
        "tables": ("claim_version_postings", "claim_lexical_dirty"),
    },
    1131: {"tables": ("scope_review_policy",)},
    1130: {"tables": ("handoff_events", "handoffs")},
    1129: {"columns": (("session_brief_injections", "notice_marker"), ("session_brief_injections", "source"))},
    1128: {"tables": ("entry_control_history", "entry_controls")},
    1127: {"tables": ("private_command_fences", "scope_memory_instructions")},
    1125: {
        "tables": (
            "session_brief_compaction_epochs",
            "session_brief_injections",
            "session_brief_sessions",
            "session_briefs",
            "safety_retractions",
        ),
    },
    1124: {
        "tables": ("observation_conflicts", "reflection_daily_usage", "reflection_discovery", "reflection_rejections"),
        "columns": tuple(("reflection_groups", name) for name in ("empty_streak", "new_sources", "required_sources")),
    },
    1123: {"indexes": ("reflection_jobs",), "tables": ("observations", "reflection_groups", "reflection_cursors")},
    1122: {"tables": ("adoption_processing",)},
    1121: {"tables": ("adoption_relations",)},
    1120: {
        "indexes": ("importance_backfill", "summary_due"),
        "tables": ("summary_parts", "summary_groups", "summary_backfill"),
        "columns": tuple(
            ("claims", name) for name in ("importance", "pinned", "importance_assigned", "importance_owner")
        ),
    },
    1119: {"columns": (("instance_meta", "database_id"), ("instance_meta", "database_created_at"))},
    1118: {
        "before": (
            "DROP TRIGGER claim_lexical_insert",
            "DROP TRIGGER claim_lexical_update",
            "DROP TRIGGER claim_lexical_delete",
            "DROP TRIGGER claim_lexical_head",
            "DROP TABLE claim_lexical_heads",
            "DROP INDEX claim_lexical_versions",
            "DROP INDEX claim_lexical_subject",
            "ALTER TABLE claim_lexical_postings DROP COLUMN subject_terms",
        ),
    },
    1117: {
        "before": ("DELETE FROM candidate_scan_cursors WHERE cursor_name='claim_lexical'",),
        "tables": ("claim_lexical_postings",),
    },
    1116: {"tables": ("source_scan_progress",)},
    1115: {},
    1114: {"tables": ("source_safety", "injection_rules")},
    1113: {
        "before": tuple(
            f"DROP TRIGGER {name}"
            for name in (
                "entity_alias_version",
                "entity_alias_head",
                "entity_name_index",
                "entity_name_reindex",
                "entity_name_unindex",
                "entity_name_orphan",
                "entity_name_pending",
                "entity_name_changed",
                "entity_name_deleted",
                "entity_source_changed",
            )
        ),
        "indexes": (
            "entity_unresolved",
            "entity_alias_scope",
            "entity_subject_lookup",
            "entity_subject_presence",
            "entity_index_pending",
        ),
        "tables": (
            "entity_name_search",
            "entity_name_mentions",
            "entity_names",
            "entity_alias_labels",
            "entity_alias_proofs",
        ),
        "columns": (("claim_versions", "entity_resolved"), ("claims", "entity_indexed")),
    },
    1112: {"tables": ("private_intervals",), "columns": (("source_events", "project_root"),)},
    1111: {
        "before": tuple(f"DROP TRIGGER {name}" for name, _sql in SUPPRESSION_TRIGGERS),
        "tables": ("management_actions", "restored_suppression_blocks"),
    },
    1110: {"tables": ("entries",), "columns": (("source_events", "entry_id"), ("instance_meta", "installation_kind"))},
    1109: {
        "before": _LEXICAL_PROJECTION_1108,
        "indexes": ("source_content", "lexical_postings_source", "source_ids"),
        "tables": (
            "source_authorizations",
            "authorization_payloads",
            "expired_vectors",
            "lexical_postings",
            "lexical_terms",
        ),
        "columns": (("source_events", "source_id"),),
    },
    1108: {
        "tables": (
            "candidate_source_triggers",
            "candidate_evaluations",
            "candidate_trigger_terms",
            "candidate_evidence",
            "candidate_lifecycle",
            "candidate_scan_cursors",
        )
    },
    1107: {"tables": ("capture_inbox", "work_error_details", "consolidation_fragments", "consolidation_outcomes")},
    1106: {"columns": (("work_items", "consolidation_offset"),)},
}


def downgrade_store(path, version: int) -> None:
    """Turn a fresh store into what a real store at ``version`` could hold, and stamp it."""
    import sqlite3
    from contextlib import closing

    # Closed here: left to the garbage collector, the connection moved its pages from the WAL into the file at a
    # moment nobody chose, and a byte comparison after it failed at random.
    with closing(sqlite3.connect(path)) as conn:
        # Current-reader indexes can name columns absent in older stores;
        # initialization rebuilds these accelerators after the schema upgrade.
        conn.execute("DROP INDEX IF EXISTS source_adoption_order")
        for step in sorted((step for step in _SCHEMA_STEPS if step > version), reverse=True):
            objects = _SCHEMA_STEPS[step]
            for statement in objects.get("before", ()):
                conn.execute(statement)
            for index in objects.get("indexes", ()):
                conn.execute(f"DROP INDEX {index}")
            for table in objects.get("tables", ()):
                conn.execute(f"DROP TABLE {table}")
            for table, column in objects.get("columns", ()):
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        conn.execute("UPDATE instance_meta SET schema_version=? WHERE singleton=1", (version,))
        conn.execute(f"PRAGMA user_version={int(version)}")
        conn.commit()


def _windows_thread_cycles():
    """Return a reader for the current thread's native CPU cycles, or ``None`` off Windows.

    Windows ``time.thread_time()`` comes from ``GetThreadTimes`` and moves in
    coarse scheduler ticks, so short calls can accumulate too little recorded
    time for a meaningful work ratio. ``QueryThreadCycleTime`` reports the
    thread's native CPU cycles instead. The Windows API is loaded only on
    Windows; elsewhere the caller keeps measuring with ``time.thread_time()``.
    """
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    current_thread = kernel.GetCurrentThread
    current_thread.argtypes = ()
    current_thread.restype = wintypes.HANDLE
    query_cycles = kernel.QueryThreadCycleTime
    query_cycles.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_uint64))
    query_cycles.restype = wintypes.BOOL
    thread = current_thread()

    def read_cycles():
        cycles = ctypes.c_uint64()
        if not query_cycles(thread, ctypes.byref(cycles)):
            raise ctypes.WinError(ctypes.get_last_error())
        return cycles.value

    return read_cycles


def slowdown(work, small, large, *, runs: int = 5) -> float:
    """Compare per-call CPU work, excluding time the operating system schedules other packages.

    Each sample accumulates enough CPU time to cross coarse Windows accounting
    ticks. Four times the input costs roughly four times the work for a linear
    scan and sixteen for a quadratic one; wall-clock latency is measured elsewhere.

    On Windows the work is measured in native CPU cycles from
    ``QueryThreadCycleTime``, read only at each batch's start and end, because
    ``time.thread_time()`` advances in coarse ``GetThreadTimes`` ticks and can
    undercount short calls; ``time.thread_time()`` still decides when a batch
    has run long enough. Off Windows both the sampling condition and the work
    measurement use ``time.thread_time()``.
    """
    read_cycles = _windows_thread_cycles()
    best = [math.inf, math.inf]
    collecting = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        for _ in range(runs):
            for index, value in enumerate((small, large)):
                started_cycles = read_cycles() if read_cycles is not None else None
                started = time.thread_time()
                iterations = 0
                duration = 0.0
                while duration < 0.05:
                    work(value)
                    iterations += 1
                    duration = time.thread_time() - started
                if read_cycles is None:
                    cost = duration / iterations
                else:
                    cycles = read_cycles() - started_cycles
                    if cycles <= 0:
                        raise RuntimeError(f"QueryThreadCycleTime advanced by {cycles} cycles in {iterations} calls")
                    cost = cycles / iterations
                best[index] = min(best[index], cost)
    finally:
        if collecting:
            gc.enable()
    return best[1] / best[0]
