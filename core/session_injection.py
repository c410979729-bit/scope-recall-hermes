"""Final host-text budgets, delivery accounting and session correction notices.

Preparation reads authority only. Confirmation rechecks the chosen text before
one bounded transaction records references, notice acknowledgements and usage.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3

from ..contracts import ContractError, utc_timestamp
from . import injection_format as formats
from . import lineage, private
from . import session_brief as briefing
from .claims import statement_key
from .entry_control import context_fence
from .recall_budget import canonical_render_json, estimate_tokens
from .retrieval import SearchContext, SearchLimits
from .review_policy import PENDING, PENDING_OBSERVATION
from .secret_patterns import contains_secret_like_text, structure_contains_secret_like_text
from .visibility import check_claim_release
from .writer_lease import TruthWriterBusyError

NOTICE_TOKEN_CAP = 300
NOTICE_ITEM_CAP = 3
#: Stands in a notice for text left out to fit the budget, an omitted condition included.
NOTICE_ELLIPSIS = "\u2026"
#: A shortened notice keeps at least this many characters of its body, and a shortened fact of its value.
NOTICE_MIN_KEPT_CHARS = 48
#: Characters one shortening step takes off a notice that is not a fact statement.
NOTICE_TRIM_CHARS = 17


def _tokens(text):
    return estimate_tokens(text) if text else 0


def _usage(tx, context):
    row = (
        tx._check()
        .execute(
            "SELECT brief_tokens+recall_tokens,compacted_seq FROM session_brief_sessions "
            "WHERE entry_id=? AND session_id=?",
            (briefing.session_entry(context), context.session_id),
        )
        .fetchone()
    )
    return row[0] if row and row[1] >= briefing.compaction_cutoff(tx, context) else 0


def _search(clock, context, *, remaining_seconds: float | None = 5.0):
    budget = 5.0 if remaining_seconds is None else max(0.0, float(remaining_seconds))
    return SearchContext(
        "session delivery",
        "auto",
        None,
        (),
        SearchLimits(),
        clock.monotonic() + budget,
        utc_timestamp(clock.utc_now()),
        context,
    )


def _current(tx, search, kind, ref, revision, batch=None):
    obj = briefing.visible_object(tx, search, kind, ref, revision, batch=batch)
    return None if obj is not None and dict(obj.metadata).get("replaced_by") else obj


def _head(tx, kind, ref):
    kind = "claim" if kind == "procedure" else kind
    table, column = {
        "claim": ("claims", "claim_id"),
        "episode": ("episodes", "episode_id"),
        "artifact": ("artifacts", "artifact_id"),
        "reference": ("reference_bindings", "reference_id"),
    }[kind]
    row = tx._check().execute(f"SELECT current_revision FROM {table} WHERE {column}=?", (ref,)).fetchone()
    return row[0] if row else None


def _markers(row):
    value = row["notice_marker"]
    if not value:
        return {}
    return json.loads(value)


def _notice_text(ref, revision, value, *, inspect_only=False):
    """Render one correction or withdrawal in the delivered reference's terms."""
    if inspect_only:
        return f"{ref}@{revision}: corrected; inspect current version before relying on it."
    return f"{ref}@{revision}: " + (f"corrected; current value: {value}" if value else "withdrawn; do not rely on it.")


def _notice_identity(kind, ref, revision, key, replacement, claim, value, inspect_only):
    """Identify a change without replaying a correction after evidence-only revisions."""
    if inspect_only:
        assertion = statement_key(claim.payload) if claim else replacement.revision
        return ["clue", ref, revision, key.rsplit("@", 1)[0], replacement.ref, assertion]
    if value and claim:
        return [key.rsplit("@", 1)[0], replacement.ref, statement_key(claim.payload)]
    if value:
        return [replacement.ref, replacement.revision, value]
    if key == "object" or kind == "claim":
        return [kind, ref, "withdrawn"]
    return [kind, ref, key, "withdrawn"]


def _make_notice(tx, row, key, replacement):
    """Respect the original delivery level even when a current replacement is readable."""
    kind, ref, revision = row["object_kind"], row["object_ref"], row["revision"]
    claim = statement = value = None
    clue = row["delivery_level"] == "clue"
    inspect_only = False
    if replacement is not None and replacement.temporal_status == "current":
        if replacement.kind in {"claim", "procedure"}:
            claim = tx.claims.version(replacement.ref, replacement.revision)
            if claim is not None:
                try:
                    check_claim_release(tx, claim, history=False, owner_review=False)
                except ContractError:
                    return None
            if claim and claim.state == "active" and claim.payload["value_text"]:
                if clue:
                    inspect_only = True
                else:
                    statement = {
                        name: claim.payload[name]
                        for name in ("subject", "predicate", "value_text", "conditions")
                        if name in claim.payload
                    }
                    if not structure_contains_secret_like_text(statement):
                        value = formats.item_content(
                            dict(kind=replacement.kind, content=json.dumps(statement, ensure_ascii=False))
                        )
        elif clue:
            inspect_only = True
        else:
            value = replacement.content
    if value and contains_secret_like_text(value):
        value = None
    identity = _notice_identity(kind, ref, revision, key, replacement, claim, value, inspect_only)
    marker = hashlib.sha256(canonical_render_json(identity).encode()).hexdigest()
    saved = _markers(row)
    if marker == saved.get(key):
        return None
    return {
        "kind": kind,
        "ref": ref,
        "revision": revision,
        "marker": marker,
        "corrected": inspect_only or bool(value),
        "_statement": statement if value else None,
        "current": dict(kind=replacement.kind, ref=replacement.ref, revision=replacement.revision)
        if value and replacement
        else None,
        "text": _notice_text(ref, revision, value, inspect_only=inspect_only),
        "targets": [(kind, ref, revision, key)],
    }


def _claim_change(tx, search, ref, revision, batch):
    """Resolve reviewed replacements; evidence alone does not change an assertion."""
    # A held correction has no publishable value or withdrawal notice. Once
    # decided, the ordinary change detector compares the effective assertion.
    versions = tx.claims.versions(ref)
    if any(v.reason in {PENDING, PENDING_OBSERVATION} for v in versions):
        return False, None
    head = versions[0].current_revision if versions else None
    by_revision = {version.revision: version for version in versions}
    version = by_revision.get(head)
    target = (
        lineage.resolve_replacement(tx, ref, search.now, rules=batch["intervals"])
        if version and version.state == "superseded" and version.reason == "health_superseded"
        else None
    )
    replacement = (
        _current(tx, search, "claim", target.ref, target.revision, batch)
        if target
        else (_current(tx, search, "claim", ref, head, batch) if head else None)
    )
    if replacement is None:
        return True, None
    saved = by_revision.get(revision)
    current = (
        by_revision[replacement.revision]
        if replacement.ref == ref
        else tx.claims.version(replacement.ref, replacement.revision)
    )
    changed = replacement.ref != ref or saved is None or statement_key(saved.payload) != statement_key(current.payload)
    return changed, replacement


def _notice_claim_change(tx, search, ref, revision, batch):
    """Reuse the same assertion check for a delivered claim and all its delivered witnesses."""
    changes = batch["notice_claim_changes"]
    pair = ref, revision
    if pair not in changes:
        changes[pair] = _claim_change(tx, search, ref, revision, batch)
    return changes[pair]


def _event_changes(tx, search, row, batch, keys=None):
    ref, revision = row["object_ref"], row["revision"]
    supported = batch["notice_support"].get((ref, revision), ())
    # One original may support several independent facts. No first replacement
    # can stand in for the others, even when the original remains current.
    baselines = {}
    for claim_ref, baseline in supported:
        baselines[claim_ref] = max(baseline, baselines.get(claim_ref, 0))
    for claim_ref, baseline in sorted(baselines.items()):
        key = f"claim:{claim_ref}@{baseline}"
        if keys is not None and key not in keys:
            continue
        changed, replacement = _notice_claim_change(tx, search, claim_ref, baseline, batch)
        if changed:
            yield key, replacement
    if keys is not None and "object" not in keys:
        return
    head = batch["notice_event_heads"].get((ref, revision))
    if head and head != revision:
        yield "object", _current(tx, search, "event", ref, head, batch)


def _row_notices(tx, search, row, batch, reveal, keys=None):
    kind, ref, revision = row["object_kind"], row["object_ref"], row["revision"]
    if not reveal or briefing.visible_object(tx, search, kind, ref, revision, history=True, batch=batch) is None:
        changes = [("object", None)]
    elif kind == "event":
        changes = _event_changes(tx, search, row, batch, keys)
    elif kind == "claim":
        changed, replacement = _notice_claim_change(tx, search, ref, revision, batch)
        if not changed:
            return
        changes = [(f"claim:{ref}@{revision}", replacement)]
    else:
        current = _current(tx, search, kind, ref, revision, batch)
        if current is not None and current.temporal_status == "current":
            return
        head = _head(tx, kind, ref)
        changes = [("object", _current(tx, search, kind, ref, head, batch) if head else None)]
    for key, replacement in changes:
        notice = _make_notice(tx, row, key, replacement)
        if notice is not None:
            yield notice


def _delivery_rows(tx, context):
    """Keep every active delivery eligible for a notice, including full revisions behind a clue."""
    return (
        tx._check()
        .execute(
            "SELECT * FROM session_brief_injections WHERE entry_id=? AND session_id=? "
            "AND delivery_compacted_seq>=? ORDER BY delivered_at,object_ref,revision",
            (briefing.session_entry(context), context.session_id, briefing.compaction_cutoff(tx, context)),
        )
        .fetchall()
    )


def _delivery_target_rows(tx, context, pairs):
    """Seek only the delivered versions targeted by a prepared notice in this session."""
    if not pairs:
        return {}
    rows = tx._check().execute(
        """SELECT i.* FROM json_each(?) target CROSS JOIN session_brief_injections i
        ON i.object_kind=target.value->>'$[0]' AND i.object_ref=target.value->>'$[1]'
        AND i.revision=target.value->>'$[2]' WHERE i.entry_id=? AND i.session_id=?""",
        (canonical_render_json(list(pairs)), briefing.session_entry(context), context.session_id),
    )
    return {(row["object_kind"], row["object_ref"], row["revision"]): row for row in rows}


def _notice_preflight(tx, rows, batch, reveal):
    """Batch event lineage and head lookups within the snapshot used to check visibility."""
    if not reveal:
        return
    events = [(row["object_ref"], row["revision"]) for row in rows if row["object_kind"] == "event"]
    conn = tx._check()
    supported = lineage.supported_claims(conn, events)
    batch["notice_support"] = supported
    batch["notice_claim_changes"] = {}
    batch["notice_event_heads"] = {}
    if events:
        heads = conn.execute(
            """SELECT e.event_id,e.source_revision,
               (SELECT max(source_revision) FROM source_events WHERE source_group_key=e.source_group_key)
               FROM json_each(?) target CROSS JOIN source_events e
               ON e.event_id=target.value->>'$[0]' AND e.source_revision=target.value->>'$[1]'""",
            (canonical_render_json(events),),
        )
        batch["notice_event_heads"] = {(ref, revision): head for ref, revision, head in heads}
    tx.claims.prefetch_versions(
        [row["object_ref"] for row in rows if row["object_kind"] == "claim"]
        + [ref for links in supported.values() for ref, _ in links]
    )


def _shrink_statement_notice(notice):
    """Shorten the longest subject, predicate or condition before shortening the value.

    Keep the value until last because it states the correction. Stop if no field can shrink, the rendered text
    would not be shorter, or the shortened statement looks secret; the caller then omits it if it cannot fit.
    """
    statement = dict(notice["_statement"])
    shown = {
        key: str(statement.get(key) or "").rstrip(NOTICE_ELLIPSIS) for key in ("subject", "predicate", "value_text")
    }
    candidates = [key for key in ("subject", "predicate") if len(shown[key]) > 2]
    if statement.get("conditions") and len("; ".join(map(str, statement["conditions"]))) > len(NOTICE_ELLIPSIS):
        candidates.append("conditions")
    if candidates:
        key = max(candidates, key=lambda name: len(str(statement[name])))
        if key == "conditions":
            statement[key] = [NOTICE_ELLIPSIS]
        else:
            statement[key] = shown[key][: max(1, len(shown[key]) // 2)] + NOTICE_ELLIPSIS
    elif len(shown["value_text"]) > NOTICE_MIN_KEPT_CHARS + len(NOTICE_ELLIPSIS):
        value = shown["value_text"]
        statement["value_text"] = value[: max(NOTICE_MIN_KEPT_CHARS, len(value) // 2)] + NOTICE_ELLIPSIS
    else:
        return False
    if structure_contains_secret_like_text(statement):
        return False
    content = formats.item_content(dict(kind="claim", content=json.dumps(statement, ensure_ascii=False)))
    if contains_secret_like_text(content):
        return False
    raw = _notice_text(notice["ref"], notice["revision"], content)
    text = formats.notice(dict(notice, text=raw), notice.get("_format", "json"))
    if len(text) >= len(notice["text"]):
        return False
    notice.update(_statement=statement, text=text)
    return True


def _select_notices(candidates, limit):
    selected = []
    for notice in candidates:
        duplicate = next((saved for saved in selected if saved["marker"] == notice["marker"]), None)
        if duplicate is not None:
            duplicate["targets"].extend(notice["targets"])
            continue
        if len(selected) == NOTICE_ITEM_CAP:
            continue
        prefix = notice.get("_text_prefix", f"{notice['ref']}@{notice['revision']}: ")
        while _tokens("\n".join(["Memory updates:", *(n["text"] for n in selected), notice["text"]])) > limit:
            if notice["corrected"] and notice["current"] is None:
                break
            if notice.get("_statement"):
                if not _shrink_statement_notice(notice):
                    break
                continue
            if len(notice["text"]) <= len(prefix) + NOTICE_MIN_KEPT_CHARS:
                break
            notice["text"] = notice["text"][:-NOTICE_TRIM_CHARS] + NOTICE_ELLIPSIS
        if _tokens("\n".join(["Memory updates:", *(n["text"] for n in selected), notice["text"]])) <= limit:
            selected.append(notice)
    return selected


def _notices(tx, search, limit, *, batch=None, reveal=None, style="json"):
    batch = briefing.visibility_batch(tx, search) if batch is None else batch
    if reveal is None:
        reveal = private.recall_state(tx, search.trusted_context, search.now)[0] != "full"
    rows = _delivery_rows(tx, search.trusted_context)
    _notice_preflight(tx, rows, batch, reveal)
    candidates = (notice for row in rows for notice in _row_notices(tx, search, row, batch, reveal))
    return _select_notices(
        (
            dict(n, text=formats.notice(n, style), _text_prefix=formats.notice_prefix(n, style), _format=style)
            for n in candidates
        ),
        limit,
    )


def _notices_valid(tx, search, brief, batch, reveal):
    injection = brief["_injection"]
    wanted = {}
    for notice in injection["notices"]:
        for kind, ref, revision, key in notice["targets"]:
            wanted.setdefault((kind, ref, revision), set()).add(key)
    if not wanted:
        return True
    rows = _delivery_target_rows(tx, search.trusted_context, wanted)
    if len(rows) != len(wanted):
        return False
    _notice_preflight(tx, rows.values(), batch, reveal)
    loaded = {
        pair: (_markers(row), tuple(_row_notices(tx, search, row, batch, reveal, wanted[pair])))
        for pair, row in rows.items()
    }
    for notice in injection["notices"]:
        for kind, ref, revision, key in notice["targets"]:
            pair = kind, ref, revision
            markers, candidates = loaded[pair]
            if notice["marker"] == markers.get(key):
                return False
            if not any(_matches_notice(n, notice, (*pair, key)) for n in candidates):
                return False
    return True


def _matches_notice(current, prepared, target):
    """Require the exact content-free correction when the delivery was a clue."""
    if current["marker"] != prepared["marker"] or target not in current["targets"]:
        return False
    if current["corrected"] and current["current"] is None:
        return (
            prepared["corrected"]
            and prepared["current"] is None
            and prepared["_statement"] is None
            and prepared["text"] == formats.notice(current, prepared["_format"])
        )
    return True


def _question(text):
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if payload.get("schema") == "scope-recall.recall_context/1.1":
            return line, payload
    return None, None


def _refresh_brief(brief, style="json"):
    brief["text"] = (
        "\n".join(["Session background:", *formats.background(brief["_lines"], style)]) if brief.get("_lines") else ""
    )
    brief["tokens"] = _tokens(brief["text"])


def _item_live(tx, search, item, batch=None):
    obj = _current(tx, search, item["kind"], item["ref"], item["revision"], batch)
    return obj is not None and obj.temporal_status == item["temporal_status"]


def _fit(text, brief, limit, tx, search, batch, style="json"):
    line, payload = _question(text)
    items = payload["items"] if payload else []
    kept = [item for item in items if _item_live(tx, search, item, batch)]
    original = list(items)
    reason = None
    if kept != items:
        reason = "injection_invalidated"
    base = text.replace(brief["text"], "", 1).strip() if brief["text"] else text
    if style != "json":
        _refresh_brief(brief, style)

    def render():
        question = base
        if payload and (kept != original or style != "json"):
            changed = dict(
                payload,
                items=kept,
                gaps=[*payload["gaps"], reason or "injection_token_cap"],
                coverage="unknown",
                answerability="unknown",
            )
            if kept == original:
                changed = payload
            projection = canonical_render_json(changed) if style == "json" else formats.question(changed, style)
            question = base.replace(line, projection) if kept else ""
        return "\n\n".join(part for part in (brief["text"], question) if part)

    rendered = render()
    while _tokens(rendered) > limit:
        reason = "injection_token_cap"
        if kept:
            kept.pop()
        elif brief.get("_lines"):
            brief["_lines"].pop()
            brief["items"].pop()
            _refresh_brief(brief, style)
        else:
            return "", [], reason
        rendered = render()
    return rendered, kept, reason


def prepare(core, context, text, *, brief=None, entry_fence=None, request_id=None, remaining_seconds=0.2):
    """Read and fit complete host text, retaining only references actually included."""
    started = core.clock.monotonic()
    with core.storage.read(context, remaining_seconds=remaining_seconds) as tx:
        # Both preparations use the same authority snapshot. Final delivery
        # still opens its own snapshots to detect later privacy or entry changes.
        if brief is None or "_epoch" not in brief:
            generation = brief.get("_generation") if brief else None
            brief = briefing.read_snapshot(
                tx,
                core.clock,
                context,
                token_limit=0,
                deliver=False,
                remaining_seconds=remaining_seconds,
                started=started,
            )
            if generation is not None:
                brief["_generation"] = generation
        search_budget = (
            None if remaining_seconds is None else max(0.0, remaining_seconds - (core.clock.monotonic() - started))
        )
        search = _search(core.clock, context, remaining_seconds=search_budget)
        used = _usage(tx, context)
        brief["_entry_fence"] = context_fence(tx, context) if entry_fence is None else entry_fence
        paused = briefing.entry_invalid(tx, context, brief["_entry_fence"])
        mode, marker = (None, 0) if paused else private.recall_state(tx, context, search.now)
        brief.setdefault("_epoch", tx.memory_epoch())
        brief.setdefault("_privacy_marker", marker)
        brief.setdefault("_compaction_cutoff", briefing.compaction_cutoff(tx, context))
        brief.setdefault("_deliver", False)
        brief.setdefault("_compact", False)
        brief.setdefault("_lines", [])
        brief.setdefault("_log_allowed", mode is None)
        batch = None if paused else briefing.visibility_batch(tx, search)
        # Compaction discards the old context and its notice targets together.
        notices = (
            []
            if paused or brief["_compact"]
            else _notices(
                tx,
                search,
                min(NOTICE_TOKEN_CAP, core.config.injection_token_cap),
                batch=batch,
                reveal=mode != "full",
                style=core.config.injection_format,
            )
        )
        notice_text = "\n".join(["Memory updates:", *(n["text"] for n in notices)]) if notices else ""
        left = None if core.config.session_token_cap is None else max(0, core.config.session_token_cap - used)
        limit = core.config.injection_token_cap - _tokens(notice_text) - (1 if notice_text else 0)
        exhausted = left is not None and left <= 0
        if left is not None:
            limit = min(limit, left)
        if paused:
            text = ""
            brief.update(text="", items=[], tokens=0, _lines=[], _deliver=False)
        elif mode == "full":
            brief["_discarded"] = bool(brief["text"] or _question(text)[1])
            text = private.notice_for_mode("full") or ""
            brief.update(text="", items=[], tokens=0, _lines=[], _deliver=False)
        ordinary, items, reason = _fit(text, brief, max(0, limit), tx, search, batch, core.config.injection_format)
        output = "\n\n".join(part for part in (notice_text, ordinary) if part)
        brief["_injection"] = {
            "text": output,
            "format": core.config.injection_format,
            "references": tuple(
                dict.fromkeys(
                    (item["kind"], item["ref"], item["revision"]) for item in [*brief["items"], *items, *notices]
                )
            ),
            "request_id": (request_id or (_question(text)[1] or {}).get("request_id") or "")[:100] or None,
            "items": items,
            "notices": notices,
            "tokens": _tokens(output),
            "session_tokens": used,
            "injection_token_cap": core.config.injection_token_cap,
            "session_token_cap": core.config.session_token_cap,
            "reason": "entry_state:paused" if paused else "session_injection_budget_exhausted" if exhausted else reason,
            "ordinary_tokens": _tokens(ordinary),
            "session_before": used,
        }
    return brief


def _valid(tx, clock, context, brief, *, deadline=None):
    if not briefing.validate_prepared(tx, clock, context, brief, deadline=deadline):
        return False
    injection = brief["_injection"]
    search = _search(
        clock,
        context,
        remaining_seconds=None if deadline is None else max(0.0, deadline - clock.monotonic()),
    )
    mode, _marker = private.recall_state(tx, context, search.now, after=brief["_privacy_marker"])
    if mode == "full":
        notices = (
            "\n".join(["Memory updates:", *(n["text"] for n in injection["notices"])]) if injection["notices"] else ""
        )
        allowed = "\n\n".join(part for part in (notices, private.notice_for_mode("full")) if part)
        if any(n["corrected"] for n in injection["notices"]) or injection["text"] not in ("", notices, allowed):
            return False
    # A concurrent delivery may consume the remaining session budget. It must
    # invalidate this response rather than charge two packets against one slot.
    cap = injection["session_token_cap"]
    if cap is not None and injection["ordinary_tokens"] > max(0, cap - _usage(tx, context)):
        return False
    batch = briefing.visibility_batch(tx, search)
    for item in injection["items"]:
        if not _item_live(tx, search, item, batch):
            return False
    return _notices_valid(tx, search, brief, batch, mode != "full")


def _record(tx, clock, context, brief):
    injection = brief["_injection"]
    now = utc_timestamp(clock.utc_now())
    if brief["_compact"] and context.compaction_seq is None:
        briefing.clear_session(tx, context)
    briefing.apply_compaction(tx, context)
    cutoff = briefing.compaction_cutoff(tx, context)
    brief["_confirmed_seq"] = cutoff
    outline = injection["format"] == formats.OUTLINE
    if brief["_deliver"]:
        briefing.mark_delivered(tx, context, brief["items"], now, cutoff, outline=outline)
        briefing.record_brief_usage(tx, context, brief["tokens"], brief["elapsed_ms"], now, cutoff)
    briefing.mark_delivered(tx, context, injection["items"], now, cutoff, "question", outline=outline)
    targets = {target[:3] for notice in injection["notices"] for target in notice["targets"]}
    acknowledgements = {pair: _markers(row) for pair, row in _delivery_target_rows(tx, context, targets).items()}
    for notice in injection["notices"]:
        for kind, ref, revision, key in notice["targets"]:
            acknowledgements[(kind, ref, revision)][key] = notice["marker"]
    tx._check(write=True).executemany(
        "UPDATE session_brief_injections SET notice_marker=? WHERE entry_id=? AND session_id=? "
        "AND object_kind=? AND object_ref=? AND revision=?",
        [
            (canonical_render_json(markers), briefing.session_entry(context), context.session_id, *pair)
            for pair, markers in acknowledgements.items()
        ],
    )
    tokens = injection["tokens"] - (brief["tokens"] if brief["_deliver"] else 0)
    tx._check(write=True).execute(
        "INSERT INTO session_brief_sessions(entry_id,session_id,started,recall_tokens,recall_elapsed_ms) "
        "VALUES(?,?,0,?,?) "
        "ON CONFLICT(entry_id,session_id) DO UPDATE SET recall_tokens=recall_tokens+excluded.recall_tokens, "
        "recall_elapsed_ms=recall_elapsed_ms+excluded.recall_elapsed_ms",
        (briefing.session_entry(context), context.session_id, max(0, tokens), injection.get("elapsed_ms", 0)),
    )
    injection["session_tokens"] = _usage(tx, context)


def _release_refusal(tx, clock, context, brief, entry_fence, *, deadline=None):
    """Apply entry authority before content and accounting checks in each snapshot."""
    if briefing.entry_invalid(tx, context, entry_fence):
        return "entry_state:paused"
    return None if _valid(tx, clock, context, brief, deadline=deadline) else "brief_invalidated"


def delivery_failure_reason(exc: Exception) -> str:
    """Classify a failed injection check without persisting errors or payloads."""
    if isinstance(exc, TimeoutError) or isinstance(exc, ContractError) and exc.code == "DEADLINE_EXCEEDED":
        return "deadline_exceeded"
    sqlite_code = getattr(exc, "sqlite_errorcode", 0) if isinstance(exc, sqlite3.Error) else 0
    if isinstance(exc, TruthWriterBusyError) or (sqlite_code & 0xFF) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
        return "storage_busy"
    return "brief_safety_unconfirmed"


def confirm(storage, clock, context, brief, *, entry_fence, remaining_seconds=None):
    """Fence release first; a busy writer returns safe text without delivery marks."""
    brief["_confirmation_stage"] = "confirmation_read"
    brief.pop("_confirmation_failure", None)
    if remaining_seconds is not None and remaining_seconds <= 0:
        brief["_confirmation_failure"] = "deadline_exceeded"
        return "brief_safety_unconfirmed"
    started = clock.monotonic()
    deadline = started + (5 if remaining_seconds is None else remaining_seconds)
    try:
        with storage.read(context, remaining_seconds=remaining_seconds) as tx:
            if refusal := _release_refusal(tx, clock, context, brief, entry_fence, deadline=deadline):
                return refusal
    except Exception as exc:  # noqa: BLE001 - unfinished safety checks cannot release content.
        brief["_confirmation_failure"] = delivery_failure_reason(exc)
        return "brief_safety_unconfirmed"
    rem = None if remaining_seconds is None else remaining_seconds - (clock.monotonic() - started)
    left = 0.25 if rem is None else min(0.45, max(0.15, rem * 0.40), rem)
    if left <= 0:
        brief["_confirmation_failure"] = "deadline_exceeded"
        return "brief_safety_unconfirmed"
    brief["_confirmation_stage"] = "confirmation_write"
    entered = validated = False
    try:
        with storage.write(context, remaining_seconds=max(0, left)) as tx:
            entered = True
            if refusal := _release_refusal(tx, clock, context, brief, entry_fence, deadline=deadline):
                return refusal
            validated = True
            _record(tx, clock, context, brief)
    except (TruthWriterBusyError, sqlite3.OperationalError) as exc:
        if entered and not validated:
            brief["_confirmation_failure"] = delivery_failure_reason(exc)
        return (
            "brief_safety_unconfirmed"
            if entered and not validated
            else "brief_delivery_unconfirmed"
            if brief["_deliver"]
            else "injection_delivery_unconfirmed"
        )
    except Exception as exc:  # noqa: BLE001 - no partial accounting or unsafe release on storage failure.
        brief["_confirmation_failure"] = delivery_failure_reason(exc)
        return "brief_safety_unconfirmed"
    return "injection_delivered" if brief.get("_discarded") else "brief_delivered"
