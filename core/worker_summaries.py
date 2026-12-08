"""Grounded conversation summarization through the existing leased, budgeted model port."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial

from ..contracts import ContractError, claim_evidence_span_limit
from . import private
from .consolidation_chunks import ChunkedSource, ConsolidationChunk, source_chunk
from .consolidation_summary import grounded_sentences
from .entry_control import entry_fence, paused_since, sources_paused
from .failure_policy import BUDGET_PAUSE_ERRORS, PROVIDER_RECHECK
from .failure_retry import validation_feedback
from .language_resources import prompt_text
from .resume_compaction import resume_evidence_refs
from .secret_patterns import safe_prefix_cut
from .source_qualification import sentence_bounds
from .summary_parts import queue_summary_part, store_excerpt_claim, unprocessed_ranges, update_progress
from .summary_storage import schedule_summary_generation, set_summary_state, summary_wait_state
from .summary_validity import (
    group_members,
    group_signature,
    obsolete_ranges,
    require_summary_source,
    summary_source_failure,
)
from .worker_outcomes import (
    budget_left,
    call_model_before_deadline,
    deadline_result,
    defer_model_pass,
    finalize_work,
    hold_for_entry_state,
    hold_for_private_mode,
    model_failure,
    provider_prepare_budget,
    record_error_detail,
    stale_result,
    work_result,
)

SUMMARY_SOURCE_LIMITS = {"user": 1000, "assistant": 600, "tool": 300}


def summary_messages(sources, *, episode_ref=None):
    """Format bounded raw windows; task recovery is a hint, never authority for generated text."""
    records = []
    for source in sources:
        window = getattr(source, "consolidation_window", None)
        content = source.event["content"]
        limit = SUMMARY_SOURCE_LIMITS[source.event["role"]]
        total = window.total if window else len(content)
        if total > limit:
            available = max(0, limit - (window.start if window else 0))
            end = safe_prefix_cut(content, available)
            content = content[:end] + f"（已截断，全文 {total} 字符）"
        records.append(
            dict(
                ref=source.ref,
                revision=source.revision,
                content=content,
                role=source.event["role"],
                start=window.start if window is not None else 0,
            )
        )
    body = dict(sources=records, task=episode_ref)
    instructions = prompt_text("session_summary").replace("{max_sentences}", str(claim_evidence_span_limit()))
    messages = [
        dict(role="system", content=instructions),
        dict(role="user", content=json.dumps(body, ensure_ascii=False)),
    ]
    if sum(len(m["content"].encode()) for m in messages) > 12000:
        raise ContractError("INPUT_INVALID", "consolidation_input_budget")
    return messages


def _task_hint(episode, sources):
    """Include recovery context only when all its evidence is on this page."""
    if episode is None:
        return None
    refs = {f"{source.ref}@{source.revision}" for source in sources}
    resume = episode.resume if set(resume_evidence_refs(episode.resume)) <= refs else None
    return dict(ref=episode.ref, resume=resume)


def _page_task(sources, episode, omitted):
    """Fit the optional recovery hint once, returning the exact hint used to test the page."""
    task = _task_hint(episode, sources)
    if omitted and task is not None:
        task = dict(task, resume=None)
    try:
        summary_messages(sources, episode_ref=task)
        return task, omitted, True
    except ContractError as exc:
        if exc.code != "INPUT_INVALID" or exc.field != "consolidation_input_budget":
            raise
    if task is not None and task["resume"] is not None:
        source = sources[-1]
        empty = replace(source, event=dict(source.event, content=""))
        try:
            summary_messages((empty,), episode_ref=task)
        except ContractError as exc:
            if exc.code != "INPUT_INVALID" or exc.field != "consolidation_input_budget":
                raise
            task, omitted = dict(task, resume=None), True
            try:
                summary_messages(sources, episode_ref=task)
                return task, omitted, True
            except ContractError as retry_error:
                if retry_error.code != "INPUT_INVALID" or retry_error.field != "consolidation_input_budget":
                    raise
    return task, omitted, False


def _read_page(tx, group, episode):
    """Prepare only unprocessed ranges, hiding whole sentences of obsolete facts."""
    members = json.loads(group["manifest_json"])
    blocked = obsolete_ranges(tx, members)
    sources, task, omitted = [], None, False
    for index, start, end in unprocessed_ranges(tx, group):
        member = members[index]
        source = require_summary_source(tx, member["ref"], member["revision"])
        content = source.event["content"]
        mask = list(content)
        for a, b in blocked.get((source.ref, source.revision), ()):
            left, right = sentence_bounds(content, a, b)
            mask[left:right] = " " * (right - left)
        # Previously started generations can have gaps beyond the prefix. Mark
        # those ranges traversed without sending a later part of the message.
        limit = SUMMARY_SOURCE_LIMITS[source.event["role"]]
        if start >= limit:
            mask[start:end] = " " * (end - start)
        source = replace(source, event=dict(source.event, content="".join(mask)))
        if start or end != member["total"]:
            if sources:
                break
            values: dict = dict(source.__dict__, event=dict(source.event, content=source.event["content"][start:end]))
            source = ChunkedSource(**values, consolidation_window=ConsolidationChunk(start, end, member["total"]))
        candidate = (*sources, source)
        candidate_task, candidate_omitted, fits = _page_task(candidate, episode, omitted)
        if not fits:
            if sources:
                break
            source = tx.source(member["ref"], member["revision"])
            source = replace(source, event=dict(source.event, content="".join(mask)))
            try:
                source, _chunk = source_chunk(source, start, formatter=summary_messages, episode_ref=candidate_task)
            except ContractError as exc:
                if (
                    exc.code != "INPUT_INVALID"
                    or exc.field != "consolidation_metadata_budget"
                    or candidate_task is None
                    or candidate_task["resume"] is None
                ):
                    raise
                # Even one source character must fit for the page to progress.
                candidate_task, candidate_omitted = dict(candidate_task, resume=None), True
                source, _chunk = source_chunk(source, start, formatter=summary_messages, episode_ref=candidate_task)
            assert _chunk is not None
            if _chunk.end > end:
                source = replace(
                    source,
                    event=dict(source.event, content=source.event["content"][: end - start]),
                    consolidation_window=ConsolidationChunk(start, end, member["total"]),
                )
        sources.append(source)
        task, omitted = candidate_task, candidate_omitted
        if len(sources) == 16 or getattr(source, "consolidation_window", None) is not None:
            break
    coverage = []
    for source in sources:
        window = getattr(source, "consolidation_window", None)
        coverage.append(
            [
                source.ref,
                source.revision,
                window.start if window else 0,
                window.end if window else len(source.event["content"]),
                window.total if window else len(source.event["content"]),
            ]
        )
    return tuple(sources), coverage, task, omitted


def _job(tx, item):
    return (
        tx._check()
        .execute(
            "SELECT g.*,p.ordinal,p.claim_ref,p.claim_revision FROM summary_parts p JOIN "
            "summary_groups g USING(group_key) "
            "WHERE p.claim_ref=? AND p.claim_revision=? AND p.generation=g.generation AND p.coverage_json='[]' "
            "AND g.state!='complete' AND g.scope_id=? AND g.project_id IS ? AND g.branch_id IS ?",
            (item.subject_ref, item.subject_revision, item.scope_id, item.project_id, item.branch_id),
        )
        .fetchone()
    )


def _require_job(tx, item, now):
    """Bind one leased page to the ended group and its current, eligible inputs."""
    if not tx.work._verify_lease(*item.lease, now=now):
        raise ContractError("ACCESS_DENIED", "lease_stale")
    group = _job(tx, item)
    if group is None or summary_wait_state(tx, group, now) is not None:
        raise ContractError("VERSION_CONFLICT", "summary_sources")
    members = group_members(tx, group)
    if group["signature"] != group_signature(tx, members):
        raise ContractError("VERSION_CONFLICT", "summary_sources")
    if summary_source_failure(tx, members) is not None:
        raise ContractError("SOURCE_MISSING", "summary_source")
    return group


def _outbound_blocked(storage, clock, context, item, sources):
    """Recheck deletion, authorization and source versions at each transport boundary, beside private intervals."""
    with storage.read(context, remaining_seconds=1.0) as tx:
        _require_job(tx, item, clock.utc_now())
        if sources_paused(tx, sources):
            raise ContractError("ACCESS_DENIED", "entry_state:paused")
    return private.outbound_blocked(storage, clock, context, sources=sources)


def process_summary(storage, clock, context, item, *, model, started, budget, defer_code: str | None = None):
    """Generate one page outside SQLite, then commit only under unchanged sources and work lease."""
    if defer_code is not None:
        left = budget_left(started, clock, budget)
        if left <= 0:
            return deadline_result(storage, context, item)
        with storage.write(context, remaining_seconds=left) as tx:
            now = clock.utc_now()
            if not tx.work._verify_lease(*item.lease, now=now):
                return stale_result(tx, item)
            return work_result(
                tx.work.defer_without_attempt(*item.lease, now=now, error_code=defer_code, seconds=60),
                error_code=defer_code,
            )
    if not callable(getattr(model, "judge", None)):
        return finalize_work(
            storage, clock, context, item, "retry", "model_unavailable", started=started, budget=budget
        )
    deferred = defer_model_pass(storage, clock, context, item, model, started=started, budget=budget)
    if deferred is not None:
        return deferred
    return _process_summary_page(storage, clock, context, item, model=model, started=started, budget=budget)


def _process_summary_page(storage, clock, context, item, *, model, started, budget):
    """Read, generate and publish one page after the pass allowance has been checked."""
    finish = partial(finalize_work, storage, clock, context, item, started=started, budget=budget)
    try:
        with storage.read(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
            group = _require_job(tx, item, clock.utc_now())
            episode = tx.episodes.get(group["subject_ref"]) if group["kind"] == "task" else None
            sources, coverage, task, hint_omitted = _read_page(tx, group, episode)
            originals = {(s.ref, s.revision): tx.source(s.ref, s.revision).event["content"] for s in sources}
            blocked = obsolete_ranges(tx, json.loads(group["manifest_json"]))
            entries = entry_fence(tx, sources)
        entry_paused = any(state == "paused" for state, _version in entries.values())
        guard = partial(_outbound_blocked, storage, clock, context, item, sources)
        if entry_paused or guard():
            hold = hold_for_entry_state if entry_paused else hold_for_private_mode
            return hold(storage, clock, context, item, started=started, budget=budget)
        submitted = tuple(source for source in sources if source.event["content"].strip())
        sentences, spans = [], []
        if submitted:
            request_end = provider_prepare_budget(clock, started, budget)
            with private.using_outbound_check(guard):
                private.require_outbound()
                raw = call_model_before_deadline(
                    model.judge,
                    clock,
                    started,
                    request_end,
                    summary_messages(submitted, episode_ref=task),
                )
            if isinstance(raw, str):
                encoded = raw.strip()
                if encoded.startswith("```"):
                    fence_lines = encoded.splitlines()
                    if (
                        len(fence_lines) >= 3
                        and fence_lines[0].strip().lower() in {"```", "```json"}
                        and fence_lines[-1].strip() == "```"
                    ):
                        encoded = "\n".join(fence_lines[1:-1]).strip()
                value = json.loads(encoded)
            else:
                value = raw
            sentences, spans = grounded_sentences(
                value, submitted, originals=originals, blocked=blocked, display_limits=SUMMARY_SOURCE_LIMITS
            )
        return _publish_summary(
            storage,
            clock,
            context,
            item,
            (group, coverage, sentences, spans, hint_omitted and bool(submitted), entries),
            started=started,
            budget=budget,
        )
    except (ContractError, ValueError, TypeError) as exc:
        return _summary_error(storage, clock, context, item, exc, started=started, budget=budget)
    except (OSError, RuntimeError, TimeoutError) as exc:
        return finish(*model_failure(exc))


def _reconcile_job(tx, clock, item, group):
    """Retire a stale page under its lease and advance only an ended, fully available group."""
    if group is None:
        return work_result(tx.work.mark_obsolete(*item.lease, now=clock.utc_now()))
    wait_state = summary_wait_state(tx, group, clock.utc_now())
    members, signature, failure = None, None, None
    if wait_state is None:
        members = group_members(tx, group)
        failure = summary_source_failure(tx, members)
        if failure is None:
            signature = group_signature(tx, members)
            if signature == group["signature"]:
                return None
    outcome = tx.work.mark_obsolete(*item.lease, now=clock.utc_now())
    if outcome.disposition == "obsolete":
        if wait_state is not None:
            set_summary_state(tx, group, wait_state)
        elif failure is not None:
            set_summary_state(tx, group, "partial", failure)
        else:
            assert members is not None and signature is not None
            schedule_summary_generation(tx, group, members, signature, now=clock.utc_now())
    return work_result(outcome)


def _summary_error(storage, clock, context, item, exc, *, started, budget):
    """Reconcile source changes before counting an ordinary model or output failure."""
    field = getattr(exc, "field", None)
    if field == "private_mode":
        return hold_for_private_mode(storage, clock, context, item, started=started, budget=budget)
    if field == "entry_state:paused":
        return hold_for_entry_state(storage, clock, context, item, started=started, budget=budget)
    code = getattr(exc, "code", None) or "DERIVATION_INVALID"
    if code == "DEADLINE_EXCEEDED":
        return finalize_work(
            storage, clock, context, item, "retry", code, started=started, budget=budget, error_detail=field
        )
    left = budget_left(started, clock, budget)
    if left <= 0:
        return deadline_result(storage, context, item)
    failure = validation_feedback(code, field or "summary_invalid")["field"]
    with storage.write(context, remaining_seconds=left) as tx:
        if not tx.work._verify_lease(*item.lease, now=clock.utc_now()):
            return stale_result(tx, item)
        current = _job(tx, item)
        reconciled = _reconcile_job(tx, clock, item, current)
        if reconciled is not None:
            return reconciled
        if field in {"summary_source", "summary_sources", "lease_stale"}:
            # The authority recovered between snapshots. Take a new input
            # snapshot without spending an attempt on the aborted request.
            return work_result(
                tx.work.defer_without_attempt(
                    *item.lease, now=clock.utc_now(), error_code="summary_source_changed", seconds=1
                )
            )
        now = clock.utc_now()
        if code in BUDGET_PAUSE_ERRORS:
            outcome = tx.work.defer_without_attempt(
                *item.lease, now=now, error_code=code, seconds=PROVIDER_RECHECK.delay()
            )
        else:
            outcome = tx.work.fail(*item.lease, now=now, error_code=code, recoverable=True)
        if outcome.disposition != "stale":
            set_summary_state(tx, current, "partial", failure)
            record_error_detail(
                tx._check(),
                item.work_id,
                item.lease_token,
                now=now,
                stage="process",
                code=code,
                field=failure,
                retain=True,
            )
        return work_result(outcome, error_code=code)


def _publish_summary(storage, clock, context, item, prepared, *, started, budget):
    """Publish a grounded page and its next job in one fenced transaction."""
    left = budget_left(started, clock, budget)
    if left <= 0:
        return deadline_result(storage, context, item)
    group, coverage, sentences, spans, hint_omitted, entries = prepared
    with storage.write(context, remaining_seconds=left) as tx:
        if not tx.work._verify_lease(*item.lease, now=clock.utc_now()):
            return stale_result(tx, item)
        if paused_since(tx, entries):
            return work_result(
                tx.work.defer_without_attempt(*item.lease, now=clock.utc_now(), error_code="entry_paused", seconds=60),
                error_code="entry_paused",
            )
        current = _job(tx, item)
        reconciled = _reconcile_job(tx, clock, item, current)
        if reconciled is not None:
            return reconciled
        head = tx.claims.version(item.subject_ref, item.subject_revision)
        if hint_omitted:
            record_error_detail(
                tx._check(),
                item.work_id,
                item.lease_token,
                now=clock.utc_now(),
                stage="summary",
                code="resume_hint_omitted",
                field="resume_hint_omitted_input_budget",
            )
        saved = store_excerpt_claim(tx, group, head, sentences, spans, coverage, now=clock.utc_now())
        tx._check().execute(
            "UPDATE summary_parts SET claim_revision=?,coverage_json=? WHERE group_key=? AND "
            "generation=? AND ordinal=?",
            (saved.revision, json.dumps(coverage), group["group_key"], group["generation"], group["ordinal"]),
        )
        updated = update_progress(tx, group)
        if updated["state"] != "complete":
            queue_summary_part(tx, updated, group["ordinal"] + 1, clock.utc_now())
        outcome = tx.work.complete(*item.lease, now=clock.utc_now())
        if outcome.disposition != "completed":
            # Roll back the page and its successor if the writer ran past the lease.
            raise ContractError("ACCESS_DENIED", "lease_stale")
        return work_result(outcome)


def is_summary_job(tx, item):
    """Recognize only claim-backed summary jobs; other projection work keeps its owner."""
    return (
        tx._check()
        .execute(
            "SELECT 1 FROM summary_parts WHERE claim_ref=? AND claim_revision=?",
            (item.subject_ref, item.subject_revision),
        )
        .fetchone()
        is not None
    )
