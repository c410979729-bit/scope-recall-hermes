"""Bounded durable-work drain. Model and vector calls stay outside SQLite transactions."""

from __future__ import annotations

import math
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import Any

from ..contracts import ContractError, TrustedContext
from . import private
from .admission import resume_deferred
from .candidate_lifecycle import PROCESS_BATCH_LIMIT, CandidateEvaluator
from .consolidate import candidate_evaluation_messages, consolidation_messages
from .entity_resolution import queue_entity_backfill
from .failure_policy import (
    BUDGET_PAUSE_ERRORS,
    CAPACITY_REFUSALS,
    PROVIDER_RECHECK,
    RATE_LIMITED_ERRORS,
    WORK_RETRY,
    capacity_backoff_seconds,
    failure_category,
)
from .importance import backfill_importance
from .reflection_storage import queue_reflections
from .session_brief import dirty_scopes, rebuild_scope
from .source_storage import backfill_secret_scans
from .storage import SQLiteStorage
from .summary_storage import queue_summaries
from .work_storage import MAX_RECOVERY_PAGE
from .worker_candidates import process_candidate_evaluation
from .worker_consolidation import (
    ConsolidationModel,
    build_consolidation_model,
    process_consolidate,
)
from .worker_outcomes import (
    FINALIZE_MARGIN_SECONDS,
    budget_left,
    deadline_result,
    finalize_work,
    hold_for_private_mode,
    provider_prepare_budget,
)
from .worker_projection import (
    PAUSED_MODEL,
    RATE_LIMITED_MODEL,
    EmbedGroupFailure,
    EmbedPort,
    PurgePort,
    complete_embed_group,
    prepare_embed_group,
    process_embed,
    process_purge,
    process_rebuild_projection,
    publish_embed_group,
)

__all__ = [
    "FINALIZE_MARGIN_SECONDS",
    "ConsolidationModel",
    "EmbedPort",
    "PurgePort",
    "WorkerConfig",
    "WorkerItemReceipt",
    "WorkerReceipt",
    "build_consolidation_model",
    "drain_worker",
]

#: A credential gap also holds projection rebuilds because summaries and reflections share that lane.
_HOLDABLE_WORK_TYPES = frozenset({"consolidate", "embed", "evaluate_candidate", "rebuild_projection"})
#: Truncated source-trigger pages a pass continues before it claims work.  At
#: one page a pass, a source matching a thousand candidates would take sixty
#: passes, started back to back, each paying a whole pass to link sixteen of them.
SOURCE_PAGES_PER_PASS = 16
#: Seconds a pass waits after each of those pages.  Each page is its own write, but with the next one begun at once a
#: hook waiting for the writer lease, which polls every 10 ms (``core/storage.py``), would rarely land in the gap, and
#: would wait behind every page of the pass instead of one.  Two polls' worth lets it in.
PAGE_TURN_SECONDS = 0.02
#: Seconds of those pages a pass spends at most.  A page holds the writer lease while it matches its source
#: against the candidates sharing a term: 0.5-7 s a page on a shared store with thousands of candidates, so
#: sixteen pages would hold it for half a minute of each pass.  A small store's pages take
#: milliseconds and all sixteen still fit.
SOURCE_PAGE_SECONDS = 5.0
#: Source embeddings one group may carry.  The adapter sends them as consecutive
#: full provider requests (``runtime/models.py``: a hundred each), so this is
#: how many items share one read, one group commit and one set of per-pass costs
#: -- the numbers a drain is actually paying.  A pass still claims no more than
#: its own ``max_items``.
EMBED_BATCH_LIMIT = 1000
#: Least lease time a group member must have left to still ask for itself.  Members
#: are claimed together, so asked one at a time, the last ones would be asked after the
#: lease had run out and dropped as stale, with the attempt spent and the vector paid for.
GROUP_REQUEST_FLOOR_SECONDS = 5.0


@dataclass(frozen=True)
class WorkerConfig:
    owner_id: str
    lease_seconds: float = 60.0
    max_items: int = 32
    auto_retry_cooldown_seconds: float = 3600.0
    max_auto_recoveries: int = 2
    purge_only: bool = False
    admission_policy: object | None = None
    candidate_batch_limit: int = PROCESS_BATCH_LIMIT
    #: Source embeddings a pass may ask for in one request.  One request per
    #: source would make a vector store of a hundred thousand sources take days
    #: of wall clock to rebuild, for minutes of tokens.
    embed_batch_limit: int = EMBED_BATCH_LIMIT
    #: The bound the caller clamps every model and embedding request to (the
    #: runtime's ``request_seconds``).  None means the ports are unbounded and
    #: each call gets whatever the pass has left, so no reserve can be known.
    request_seconds: float | None = None
    #: The bound consolidation and candidate-evaluation requests are clamped to instead, when the runtime gives
    #: them a longer one (``model_request_seconds``).  None: ``request_seconds``.
    model_request_seconds: float | None = None
    #: Work types whose provider or credential is unavailable: not
    #: claimed at all this pass, so no item is leased only to be parked.
    held_work_types: frozenset[str] = frozenset()
    summary_capable: bool = False
    reflection_capable: bool = False

    def __post_init__(self) -> None:
        if type(self.owner_id) is not str or not self.owner_id:
            raise ValueError("owner_id is required")
        if (
            type(self.lease_seconds) not in (int, float)
            or not math.isfinite(self.lease_seconds)
            or self.lease_seconds <= 0
        ):
            raise ValueError("lease_seconds must be positive")
        if type(self.max_items) is not int or not 1 <= self.max_items <= 1000:
            raise ValueError("max_items must be between 1 and 1000")
        if (
            type(self.auto_retry_cooldown_seconds) not in (int, float)
            or not math.isfinite(self.auto_retry_cooldown_seconds)
            or not 60 <= self.auto_retry_cooldown_seconds <= 86400
        ):
            raise ValueError("auto_retry_cooldown_seconds")
        if type(self.max_auto_recoveries) is not int or not 0 <= self.max_auto_recoveries <= 4:
            raise ValueError("max_auto_recoveries")
        if type(self.purge_only) is not bool:
            raise ValueError("purge_only")
        if type(self.candidate_batch_limit) is not int or not 1 <= self.candidate_batch_limit <= PROCESS_BATCH_LIMIT:
            raise ValueError("candidate_batch_limit")
        if type(self.embed_batch_limit) is not int or not 1 <= self.embed_batch_limit <= EMBED_BATCH_LIMIT:
            raise ValueError("embed_batch_limit")
        for name in ("request_seconds", "model_request_seconds"):
            value = getattr(self, name)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive")
        if type(self.summary_capable) is not bool or type(self.reflection_capable) is not bool:
            raise ValueError("derived_model_capability")
        if type(self.held_work_types) is not frozenset or not self.held_work_types <= _HOLDABLE_WORK_TYPES:
            raise ValueError("held_work_types")


#: Work whose port is the consolidation model, bounded by ``model_request_seconds`` when one is set.
_MODEL_REQUEST_TYPES = frozenset({"consolidate", "evaluate_candidate"})
#: Projection sublanes that call the consolidation model; the others rebuild locally without one.
_MODEL_PROJECTION_KINDS = frozenset({"summary", "reflection", "entity"})


def _request_ceilings(config: WorkerConfig) -> tuple[float | None, float | None]:
    """The ordinary and model request ceilings before the finalize margin, or ``(None, None)`` when unbounded."""
    if config.request_seconds is None:
        return None, None
    model = config.request_seconds if config.model_request_seconds is None else config.model_request_seconds
    return config.request_seconds, model


def _request_reserves(config: WorkerConfig, ports) -> dict[str, float]:
    """The pass time each port-backed work type needs left before one is claimed: its request's ceiling and the
    margin to record the verdict.  Consolidation and candidate evaluation may have a longer ceiling than embedding
    (``model_request_seconds``); each waits only for its own."""
    ordinary, model = _request_ceilings(config)
    if ordinary is None or model is None:
        return {}
    reserve = ordinary + FINALIZE_MARGIN_SECONDS
    longer = model + FINALIZE_MARGIN_SECONDS
    return {work_type: longer if work_type in _MODEL_REQUEST_TYPES else reserve for work_type in ports}


def _projection_model_reserve(config: WorkerConfig) -> float | None:
    """The model request ceiling plus its finalize margin a model-backed projection needs left to be claimed."""
    ordinary, model = _request_ceilings(config)
    return None if ordinary is None or model is None else model + FINALIZE_MARGIN_SECONDS


def _projection_lanes(
    config: WorkerConfig, consolidation, *, paused: bool, has_judge: bool
) -> tuple[frozenset[str], frozenset[str]]:
    """Projection sublanes skipped this pass by capability or pause, and those that would call the model."""
    skipped = frozenset(
        name
        for name, enabled in (("summary", config.summary_capable), ("reflection", config.reflection_capable))
        if not enabled or not has_judge or paused
    )
    if consolidation is not None and (paused or getattr(consolidation, "remaining_calls", None) == 0):
        skipped = skipped | {"entity"}
    model_bound = frozenset(
        name
        for name in _MODEL_PROJECTION_KINDS
        if name not in skipped and (name != "entity" or (consolidation is not None and has_judge))
    )
    return skipped, model_bound


@dataclass(frozen=True)
class WorkerItemReceipt:
    work_id: int
    work_type: str
    disposition: str
    state: str
    error_code: str | None = None
    error_detail: str | None = None


@dataclass(frozen=True)
class WorkerReceipt:
    processed: int
    completed: int
    failed: int
    retried: int
    skipped: int
    stale: int
    obsolete: int
    idle: bool
    items: tuple[WorkerItemReceipt, ...]
    deferred: int = 0
    recovered: int = 0
    unavailable_work_types: tuple[str, ...] = ()
    #: Whether the pass's settle sweep saw every candidate ready (``_recover_failed_work``).
    settle_swept: bool = False
    #: Whether it filled its page, so that more may be ready behind it.
    settle_partial: bool = False


def _resume_admission(
    storage, clock, context, config: WorkerConfig, started: float, budget: float, *, candidate_available: bool
) -> None:
    """Wake deferred captures and settle candidate pages before any claim."""
    left = budget_left(started, clock, budget)
    if left <= 0:
        return
    resume_deferred(
        storage,
        clock,
        context,
        config.admission_policy,
        limit=min(16, config.max_items),
        remaining_seconds=min(1.0, left),
    )
    # Each page is chosen in a read and linked in a write of its own, so a capture waits behind at most one
    # page's links, never its matching; the pages may take at most half of the pass, and at most
    # SOURCE_PAGE_SECONDS, on the pass's clock.
    pages_started = clock.monotonic()
    for _ in range(SOURCE_PAGES_PER_PASS):
        left = budget_left(started, clock, budget)
        if left <= budget / 2:
            break
        with storage.read(context, remaining_seconds=min(1.0, left)) as tx:
            page = tx.candidates.next_source_page()
        left = budget_left(started, clock, budget)
        if page is None or left <= 0:
            break
        with storage.write(context, remaining_seconds=min(1.0, left)) as tx:
            tx.candidates.resume_source_pages(now=clock.utc_now(), page=page)
        time.sleep(PAGE_TURN_SECONDS)
        if clock.monotonic() - pages_started >= SOURCE_PAGE_SECONDS:
            break
    left = budget_left(started, clock, budget)
    if left <= 0:
        return
    page = min(config.candidate_batch_limit, config.max_items)
    sweep_steps = [
        lambda tx: tx.candidates.backfill(now=clock.utc_now(), limit=page),
        lambda tx: tx.candidates.retire_unresolved_backlog(now=clock.utc_now()),
        lambda tx: tx.candidates.prune_unreachable_triggers(now=clock.utc_now()),
        lambda tx: tx.candidates.archive_dormant(now=clock.utc_now(), limit=page),
    ]
    if not candidate_available:
        sweep_steps.append(lambda tx: tx.candidates.mark_capability_unavailable())
    for step_index, step in enumerate(sweep_steps):
        left = budget_left(started, clock, budget)
        if left <= 0:
            break
        step_started = clock.monotonic()
        with storage.write(context, remaining_seconds=min(1.0, left)) as tx:
            step(tx)
        if (
            step_index + 1 < len(sweep_steps)
            and clock.monotonic() - step_started >= 0.03
            and budget_left(started, clock, budget) > PAGE_TURN_SECONDS
        ):
            time.sleep(PAGE_TURN_SECONDS)


def _queued_work_types(storage, clock, context, started: float, budget: float, kinds: list[str]) -> tuple[str, ...]:
    """Which of ``kinds`` have queued rows, so the receipt reports only real gaps."""
    left = budget_left(started, clock, budget)
    if not kinds or left <= 0:
        return ()
    with storage.read(context, remaining_seconds=left) as tx:
        visible, params = tx.work._visible_filter()
        queued = {
            row[0]
            for row in tx._check().execute(
                f"SELECT DISTINCT work_type FROM work_items WHERE state IN ('pending','failed','leased') AND {visible}",
                params,
            )
        }
    return tuple(kind for kind in kinds if kind in queued)


#: Candidate evaluations allowed to wait before a pass stops queueing more.
#:
#: Scheduling settled candidates is how a candidate whose evidence stopped
#: arriving is finally judged.  Run every pass however deep the queue already
#: is, it would grow the queue by eight a pass, since a pass evaluates at most
#: ``candidate_batch_limit`` of them, to hundreds waiting for hours, while every
#: one of them costs a model call to get there.  Above this depth the work is
#: already recorded and waiting; adding more only ages it.  Twelve passes'
#: worth, an hour at the default wake, so an idle instance clears the ceiling
#: before the next sweep.
CANDIDATE_QUEUE_CEILING = PROCESS_BATCH_LIMIT * 12

#: Stale pending candidates a pass returns to waiting for evidence, each checked again under the writer lease;
#: 2,045 of them, as one store held, take about 64 passes.
STALE_PENDING_PAGE = 32


#: Seconds a pass may still spend handing untouched leases back once its budget
#: is gone.  The usual reason a group is cut short is that the pass ran out of
#: time; with nothing handed back then, every item claimed and never looked at
#: would keep its spent attempt, and after three such passes it would be failed
#: as ``lease_exhausted`` without having been tried once (888 embeddings in an
#: hour on a store whose ``max_items`` was 1000, through all four automatic
#: recoveries).  This is one page of UPDATEs; the runtime keeps a margin of the
#: handed deadline for what follows the drain and the watchdog waits
#: ``KILL_GRACE_SECONDS`` beyond it.
RELEASE_SECONDS = 1.0


def _release_group(
    storage, clock, context, members, error_code, started: float, budget: float, *, seconds: float = 0
) -> None:
    """Return leased work nobody will look at this pass, without spending its attempt."""
    if not members:
        return
    try:
        with storage.write(context, remaining_seconds=max(budget_left(started, clock, budget), RELEASE_SECONDS)) as tx:
            now = clock.utc_now()
            for member in members:
                tx.work.defer_without_attempt(
                    *member.lease, now=now, error_code=str(error_code or "pass_ended"), seconds=seconds
                )
    except ContractError:
        # The lease expires on its own; a failure to hand work back early is
        # never worth failing a pass over.
        return


def _private_allowed(storage, clock, context, allowed: frozenset[str], started: float, budget: float) -> frozenset[str]:
    """Drop every optional outbound work type while a store-wide full interval is open."""
    left = budget_left(started, clock, budget)
    if left <= 0:
        return frozenset()
    with storage.read(context, remaining_seconds=left) as tx:
        now = clock.utc_now()
        rules = private.active_intervals(tx, now)
    if private.source_blocked(rules, None):
        return allowed - _HOLDABLE_WORK_TYPES
    return allowed


def _run_member(storage, clock, context, member, *, run, started: float, budget: float):
    """Run one processor, returning a bounded deadline outcome if the budget expires mid-flight."""
    if budget_left(started, clock, budget) <= 0:
        return deadline_result(storage, context, member)
    try:
        if private.work_blocked(storage, clock, context, member):
            return hold_for_private_mode(storage, clock, context, member, started=started, budget=budget)
        return run(storage, clock, context, member, started=started, budget=budget)
    except ContractError as exc:
        if exc.code == "DEADLINE_EXCEEDED":
            return deadline_result(storage, context, member)
        raise


def _other_work_ready(storage, clock, context, started: float, budget: float, kinds: frozenset[str]) -> bool:
    """Whether work this pass can still do, other than candidate evaluation, is ready now."""
    left = budget_left(started, clock, budget)
    if not kinds or left <= 0:
        return False
    with storage.read(context, remaining_seconds=left) as tx:
        return tx.work.other_work_ready(now=clock.utc_now(), kinds=kinds)


def _schedule_settled_chunk(run_chunk, clock, config: WorkerConfig, settled: tuple, stale: tuple, sweep: str | None):
    """Queue settled candidates and close stale pending rows in one write chunk, clearing ``sweep`` if unscheduled."""
    if not settled and not stale:
        return sweep
    settled_written = False

    def _step(tx) -> int:
        nonlocal settled_written
        if settled:
            tx.candidates.schedule_settled_candidates(
                now=clock.utc_now(), limit=min(config.candidate_batch_limit, config.max_items), refs=settled
            )
            settled_written = True
        if stale:
            tx.candidates.settle_stale_pending(stale, now=clock.utc_now())
        return 0

    run_chunk(_step)
    return None if (settled and not settled_written) else sweep


def _recover_failed_work(
    storage,
    clock,
    context,
    config: WorkerConfig,
    allowed: frozenset[str],
    started: float,
    budget: float,
    *,
    entity_model=None,
) -> tuple[int, str | None]:
    """Grant bounded fresh attempts to failures a later fix or budget may have cured.  Also says how far the settle
    sweep looked, for the wake plan (``runtime/scheduling``): ``"complete"``, ``"partial"`` when it filled its page
    (more may be ready behind it), or ``None`` when it did not look (a provider hold, no evaluator, a purge-only
    pass, the evaluation queue full)."""
    settled: tuple = ()
    stale: tuple = ()
    sweep = None
    left = budget_left(started, clock, budget)
    if left <= 0:
        return 0, None
    if "evaluate_candidate" in allowed:
        # Which settled candidates to queue is read before the write: finding them walks every candidate still
        # settling, so bound the read query with a fraction of the pass budget to guarantee pending work is never
        # starved on large stores.
        sweep_budget = min(left, max(2.0, min(15.0, budget * 0.25)))
        sweep_deadline = time.monotonic() + sweep_budget
        try:
            with storage.read(context, remaining_seconds=sweep_budget) as tx:
                conn = tx._check()
                conn.set_progress_handler(lambda: int(time.monotonic() > sweep_deadline), 10_000)
                try:
                    if tx.work.pending_depth("evaluate_candidate") < CANDIDATE_QUEUE_CEILING:
                        page = min(config.candidate_batch_limit, config.max_items)
                        settled = tx.candidates.settled_to_schedule(now=clock.utc_now(), limit=page)
                        sweep = "complete" if len(settled) < page else "partial"
                    stale = tx.candidates.stale_pending(now=clock.utc_now(), limit=STALE_PENDING_PAGE)
                finally:
                    conn.set_progress_handler(None, 0)
        except sqlite3.OperationalError as exc:
            if "interrupted" not in str(exc).lower():
                raise
            settled = ()
            stale = ()
            sweep = None
    left = budget_left(started, clock, budget)
    if left <= 0:
        return 0, (None if settled else sweep)
    recovery_page = min(MAX_RECOVERY_PAGE, config.max_items)
    recovered = 0

    def _run_write_chunk(step) -> int:
        rem = budget_left(started, clock, budget)
        if rem <= 0:
            return 0
        chunk_started = clock.monotonic()
        with storage.write(context, remaining_seconds=rem) as tx:
            delta = step(tx) or 0
        if clock.monotonic() - chunk_started >= 0.05 and budget_left(started, clock, budget) > PAGE_TURN_SECONDS:
            time.sleep(PAGE_TURN_SECONDS)
        return int(delta)

    _run_write_chunk(lambda tx: backfill_importance(tx, limit=128))
    _run_write_chunk(
        lambda tx: backfill_secret_scans(
            tx,
            now=clock.utc_now(),
            limit=min(8, config.max_items),
            remaining=lambda: budget_left(started, clock, budget),
        )
    )
    recovered += _run_write_chunk(
        lambda tx: (
            tx.work.recover_invalid_derivations(now=clock.utc_now(), allowed_work_types=allowed, limit=recovery_page)
            + (tx.claims.close_unplaceable_updates(limit=64) and 0)
        )
    )
    if "consolidate" in allowed:
        if callable(getattr(entity_model, "judge", None)):
            _run_write_chunk(
                lambda tx: (
                    queue_summaries(tx, now=clock.utc_now(), limit=128, enabled=config.summary_capable),
                    queue_entity_backfill(
                        tx,
                        now=clock.utc_now(),
                        limit=min(8, config.max_items),
                        yield_to=allowed & {"evaluate_candidate"},
                    ),
                    0,
                )[-1]
            )
        recovered += _run_write_chunk(
            lambda tx: tx.work.recover_oversized_consolidations(
                now=clock.utc_now(), formatter=consolidation_messages, limit=min(8, config.max_items)
            )
        )
    if "evaluate_candidate" in allowed:
        # Evidence stops arriving silently, so something has to notice.
        # observe_source does not schedule while a candidate is still
        # collecting; this is where a settled one finally gets its one
        # evaluation.  See core/candidate_debounce.py.  A pass queues at
        # most what it can also evaluate, and stops queueing entirely once
        # the queue is deeper than passes can reach, so a backlog cannot
        # grow on its own: what is not queued now waits and is queued later.
        sweep = _schedule_settled_chunk(_run_write_chunk, clock, config, settled, stale, sweep)
        recovered += _run_write_chunk(
            lambda tx: (
                tx.candidates.reschedule_budget_blocked_candidates(now=clock.utc_now(), limit=min(8, config.max_items))
                + tx.candidates.recover_oversized_evaluations(
                    now=clock.utc_now(), formatter=candidate_evaluation_messages, limit=min(8, config.max_items)
                )
                + tx.work.recover_interrupted_attempts(
                    now=clock.utc_now(), allowed_work_types=allowed, limit=min(8, config.max_items)
                )
            )
        )
    recovered += _run_write_chunk(
        lambda tx: (
            tx.work.recover_transient_failures(
                now=clock.utc_now(),
                allowed_work_types=allowed,
                cooldown_seconds=config.auto_retry_cooldown_seconds,
                max_recoveries=config.max_auto_recoveries,
                limit=recovery_page,
            )
            + (
                tx.deletions.requeue_unfinished_purges(now=clock.utc_now(), limit=min(8, config.max_items))
                if "purge" in allowed
                else 0
            )
        )
    )
    return recovered, sweep


def _pass_work_types(
    storage, clock, context, config: WorkerConfig, ports: dict, started: float, budget: float
) -> tuple[frozenset[str], tuple[str, ...]]:
    """The work types a pass may claim, and the queued ones it has no port for (after resuming admission)."""
    if config.purge_only:
        return frozenset({"purge"}), ()
    allowed = (
        frozenset({"purge", "rebuild_projection", *(kind for kind, port in ports.items() if port is not None)})
        - config.held_work_types
    )
    _resume_admission(
        storage, clock, context, config, started, budget, candidate_available=ports["evaluate_candidate"] is not None
    )
    unavailable = _queued_work_types(
        storage,
        clock,
        context,
        started,
        budget,
        sorted({kind for kind, port in ports.items() if port is None} | config.held_work_types),
    )
    return _private_allowed(storage, clock, context, allowed, started, budget), unavailable


def _embed_group(storage, clock, context, group: tuple, embed, started: float, budget: float):
    """One request for a claimed embedding group's texts, one commit for its vectors, one record for the members it
    wrote: the group as processed, its prepared and published vectors, and each recorded member's outcome."""
    failure = None
    try:
        prepared_group = prepare_embed_group(
            storage,
            clock,
            context,
            group,
            embed=embed,
            started=started,
            budget=provider_prepare_budget(clock, started, budget),
        )
    except EmbedGroupFailure as exc:
        failure, prepared_group = exc, exc.prepared
    # One commit for the group's vectors, for the same reason as one
    # request for its texts: the per-item cost is the store's lock,
    # not the work.  Then one record for the members it wrote.
    published_group = publish_embed_group(
        storage,
        clock,
        context,
        group,
        embed=embed,
        prepared_group=prepared_group,
        started=started,
        budget=budget,
    )
    recorded = complete_embed_group(
        storage, clock, context, group, published=published_group, started=started, budget=budget
    )
    if failure is not None:
        recorded.update(_finish_embedding_failure(storage, clock, context, group, failure, started, budget))
    return group, prepared_group, published_group, recorded, failure is not None


def _finish_embedding_failure(storage, clock, context, group, failure, started, budget) -> dict:
    """Record the attempted failure and defer unasked members without spending their attempts."""
    tail = [member for member in group if (member.subject_ref, member.subject_revision) not in failure.prepared]
    failed = next(
        (member for member in tail if (member.subject_ref, member.subject_revision) == failure.failed_subject), None
    )
    unasked = [member for member in tail if member is not failed]
    code = failure.error_code
    delay = (
        PROVIDER_RECHECK.delay()
        if code in BUDGET_PAUSE_ERRORS
        else capacity_backoff_seconds(1)
        if code.lower() in CAPACITY_REFUSALS
        else WORK_RETRY.delay()
    )
    _release_group(storage, clock, context, unasked, code, started, budget, seconds=delay)
    recorded = {member.work_id: ("deferred", code, "pending") for member in unasked}
    if failed is not None:
        recorded[failed.work_id] = finalize_work(
            storage, clock, context, failed, failure.disposition, code, started=started, budget=budget
        )
    return recorded


_PROJECTION_SUBLANE_REFUSALS = frozenset({"summary_disabled", "reflection_disabled", "projection_model_unavailable"})


def _port_refused(disposition: str, error_code) -> bool:
    """Whether an allowance or capability refusal ends this port's current pass."""
    if error_code in _PROJECTION_SUBLANE_REFUSALS:
        return False
    return disposition == "deferred" and (
        failure_category(error_code) == "capability" or error_code == "pass_call_limit"
    )


def _paused_types(work_type, error_code, *, has_evaluator: bool = True):
    """A spent pass allowance resumes next pass without a provider capability hold."""
    if error_code == "pass_call_limit":
        return ()
    if work_type in {"consolidate", "rebuild_projection", "evaluate_candidate"}:
        return ("consolidate", "evaluate_candidate") if has_evaluator else ("consolidate",)
    return (work_type,)


def _rate_limited(error_code) -> bool:
    """Whether a provider failure ends this work type's pass; refund policy is decided separately."""
    return str(error_code or "").lower() in RATE_LIMITED_ERRORS


def _claim_embed_members(
    storage, clock, context, config, first, *, remaining_items: int, started: float, budget: float
) -> tuple:
    """Claim the rest of one embedding group under the pass's original budget."""
    room = min(config.embed_batch_limit, remaining_items) - 1
    left = budget_left(started, clock, budget)
    if room <= 0 or left <= 0:
        return (first,)
    with storage.write(context, remaining_seconds=left) as tx:
        return (
            first,
            *tx.work.claim_next(
                config.owner_id,
                clock.utc_now(),
                lease_seconds=config.lease_seconds,
                limit=room,
                allowed_work_types=frozenset({"embed"}),
            ),
        )


def _group_request_floor(budget: float, lease_seconds: float) -> float:
    """Keep a request window inside both a short pass and a short positive lease."""
    return min(GROUP_REQUEST_FLOOR_SECONDS, budget / 2, lease_seconds / 4)


def _refresh_briefs(storage, clock, context, started, budget):
    """Backfill changed manifests at worker wakeup, checking signatures in a read first."""
    left = budget_left(started, clock, budget)
    if left <= 0 or not context.allowed_scope_ids:
        return
    scopes = sorted(context.allowed_scope_ids)
    with storage.read(context, remaining_seconds=left) as tx:
        dirty = dirty_scopes(tx, scopes, clock.utc_now())
    if not dirty:
        return
    for offset in range(0, len(dirty), 4):
        left = budget_left(started, clock, budget)
        if left <= 0:
            break
        batch = dirty[offset : offset + 4]
        batch_started = clock.monotonic()
        with storage.write(context, remaining_seconds=left) as tx:
            now = clock.utc_now()
            for scope_id in batch:
                rebuild_scope(tx, scope_id, now)
        if (
            offset + 4 < len(dirty)
            and clock.monotonic() - batch_started >= 0.03
            and budget_left(started, clock, budget) > PAGE_TURN_SECONDS
        ):
            time.sleep(PAGE_TURN_SECONDS)


def _claim_budget(state: _DrainState, left: float) -> tuple[frozenset[str], frozenset[str]]:
    """Work types and projection sublanes this pass may still claim with ``left`` seconds of its budget and lease.

    The pass must hold a work type's request ceiling plus finalize margin; the lease only has to hold the request
    ceiling itself, while execution stays bounded by ``provider_prepare_budget`` and ``lease_end``.
    """
    ordinary, model = _request_ceilings(state.config)
    if ordinary is None or model is None:
        return state.allowed, state.skip_projections
    lease = state.config.lease_seconds
    blocked = frozenset(
        work_type
        for work_type, reserve in state.reserves.items()
        if left < reserve or lease < (model if work_type in _MODEL_REQUEST_TYPES else ordinary)
    )
    skip_projections = state.skip_projections
    if state.projection_model_reserve is not None and (left < state.projection_model_reserve or lease < model):
        skip_projections = skip_projections | state.model_projections
    return state.allowed - blocked, skip_projections


def _claim_idle(storage, clock, context, state: _DrainState, fresh_lane: bool):
    """Return a claim and its monotonic start, after obtaining the writer lock.

    Each claim re-reads the clock just before leasing so work already spent under the lock, including queued
    reflection rows, cannot claim with a stale budget.
    """
    left = budget_left(state.started, clock, state.budget)
    if left <= 0:
        return (), clock.monotonic()
    with storage.write(context, remaining_seconds=left) as tx:
        if budget_left(state.started, clock, state.budget) <= 0:
            return (), clock.monotonic()
        from .reflection_conflicts import advance_conflicts

        advance_conflicts(tx)

        def claim():
            lease_started = clock.monotonic()
            left = max(0.0, state.budget - (lease_started - state.started))
            if left <= 0:
                return (), frozenset(), state.skip_projections, lease_started
            allowed, skip_projections = _claim_budget(state, left)
            state.allowed = allowed
            items = tx.work.claim_next(
                state.config.owner_id,
                clock.utc_now(),
                lease_seconds=state.config.lease_seconds,
                limit=1,
                allowed_work_types=allowed,
                fresh_lane=fresh_lane,
                skip_projections=skip_projections,
            )
            return items, allowed, skip_projections, lease_started

        items, allowed, skip_projections, lease_started = claim()
        if (
            not items
            and state.config.reflection_capable
            and "reflection" not in skip_projections
            and "consolidate" in allowed
        ):
            if queue_reflections(tx, now=clock.utc_now(), enabled=True):
                items, _, _, lease_started = claim()
        return items, lease_started


@dataclass
class _DrainState:
    """Mutable progress carried across claimed groups inside one worker drain pass."""

    config: WorkerConfig
    started: float
    budget: float
    allowed: frozenset[str]
    candidate_ceiling: int
    receipts: list[WorkerItemReceipt]
    dispositions: Counter[str]
    claimed_types: Counter[str]
    paused: list[str]
    reserves: dict[str, float]
    projection_model_reserve: float | None
    model_projections: frozenset[str]
    skip_projections: frozenset[str] = frozenset()


def _run_claimed_group(
    storage: SQLiteStorage,
    clock,
    context: TrustedContext,
    state: _DrainState,
    group,
    *,
    lease_end: float,
    processors: dict[str, Any],
    embed: EmbedPort | None,
) -> tuple[Any, str, str | None]:
    """Execute one claimed work item (or batched embed group) and record its receipts."""
    item = group[0]
    prepared_group, published_group, recorded = {}, {}, {}
    if item.work_type == "embed" and embed is not None:
        # Embedding is one request per source; batching ready sources keeps rebuilds bounded.
        group = _claim_embed_members(
            storage,
            clock,
            context,
            state.config,
            item,
            remaining_items=state.config.max_items - len(state.receipts),
            started=state.started,
            budget=state.budget,
        )
        group, prepared_group, published_group, recorded, stopped = _embed_group(
            storage, clock, context, group, embed, state.started, lease_end
        )
        if stopped:
            state.allowed = state.allowed - {"embed"}
    disposition, error_code = "skipped", None
    for member in group:
        if member.work_id not in recorded:
            continue
        state.claimed_types[member.work_type] += 1
        disposition, error_code, item_state = recorded[member.work_id]
        state.dispositions[disposition] += 1
        state.receipts.append(WorkerItemReceipt(member.work_id, member.work_type, disposition, item_state, error_code))
        item = member
    # Remaining members stay bounded by the lease they were claimed with so stale work is not paid for.
    rest = [member for member in group if member.work_id not in recorded]
    for index, member in enumerate(rest):
        member_budget = lease_end if member.work_type == "rebuild_projection" else state.budget
        if member.work_type == "embed":
            floor = _group_request_floor(state.budget, state.config.lease_seconds)
            if budget_left(state.started, clock, lease_end) <= floor:
                _release_group(storage, clock, context, rest[index:], "lease_ending", state.started, state.budget)
                if budget_left(state.started, clock, state.budget) <= floor:
                    state.allowed = state.allowed - {"embed"}
                break
            member_budget = lease_end
        state.claimed_types[member.work_type] += 1
        run = (
            partial(process_embed, embed=embed, prepared_group=prepared_group, published_group=published_group)
            if member.work_type == "embed"
            else processors[member.work_type]
        )
        outcome = _run_member(storage, clock, context, member, run=run, started=state.started, budget=member_budget)
        disposition, error_code, item_state = outcome
        state.dispositions[disposition] += 1
        state.receipts.append(
            WorkerItemReceipt(
                member.work_id, member.work_type, disposition, item_state, error_code, getattr(outcome, "detail", None)
            )
        )
        item = member
        if (
            _port_refused(disposition, error_code)
            or _rate_limited(error_code)
            or budget_left(state.started, clock, state.budget) <= 0
        ):
            _release_group(storage, clock, context, rest[index + 1 :], error_code, state.started, state.budget)
            break
    return item, disposition, error_code


def _update_lane_allowance(
    storage: SQLiteStorage,
    clock,
    context: TrustedContext,
    state: _DrainState,
    item,
    disposition: str,
    error_code: str | None,
    *,
    has_evaluator: bool = True,
) -> frozenset[str]:
    """Stand down refused or candidate-capped work types for the rest of this pass."""
    allowed = state.allowed
    if _port_refused(disposition, error_code):
        if item.work_type != "rebuild_projection":
            allowed = allowed - {item.work_type}
        if item.work_type in {"consolidate", "rebuild_projection", "evaluate_candidate"}:
            allowed = allowed - {"consolidate", "evaluate_candidate"}
        state.paused.extend(_paused_types(item.work_type, error_code, has_evaluator=has_evaluator))
    if "evaluate_candidate" in allowed and state.claimed_types["evaluate_candidate"] >= state.candidate_ceiling:
        if state.candidate_ceiling < state.config.max_items and not _other_work_ready(
            storage, clock, context, state.started, state.budget, allowed - {"evaluate_candidate"}
        ):
            state.candidate_ceiling = state.config.max_items
        else:
            allowed = allowed - {"evaluate_candidate"}
    return allowed


def drain_worker(
    storage: SQLiteStorage,
    clock,
    context: TrustedContext,
    *,
    config: WorkerConfig,
    consolidation: ConsolidationModel | None = None,
    candidate: CandidateEvaluator | None = None,
    embed: EmbedPort | None = None,
    purge: PurgePort | None = None,
    remaining_seconds: float = 30.0,
) -> WorkerReceipt:
    """Process ready work until idle or the bounded limit is reached."""
    if type(remaining_seconds) not in (int, float) or not math.isfinite(remaining_seconds) or remaining_seconds <= 0:
        raise ContractError("DEADLINE_EXCEEDED")
    started, budget = clock.monotonic(), remaining_seconds
    _refresh_briefs(storage, clock, context, started, budget)
    if candidate is None and callable(getattr(consolidation, "evaluate_candidate", None)):
        candidate = consolidation  # type: ignore[assignment]
    # Missing optional ports are a capability state, not attempted model work.
    # Their items remain pending and become eligible at the next configured wakeup.
    ports = {"consolidate": consolidation, "embed": embed, "evaluate_candidate": candidate}
    allowed, unavailable = _pass_work_types(storage, clock, context, config, ports, started, budget)
    recovered, sweep = _recover_failed_work(
        storage, clock, context, config, allowed, started, budget, entity_model=consolidation
    )
    consolidation_paused = "consolidate" not in allowed
    consolidation_rate_limited = False
    has_judge = callable(getattr(consolidation, "judge", None))
    skipped_projections, model_projections = _projection_lanes(
        config, consolidation, paused=consolidation_paused, has_judge=has_judge
    )
    processors: dict[str, Any] = {
        "embed": partial(process_embed, embed=embed),
        "evaluate_candidate": partial(process_candidate_evaluation, evaluator=candidate),
        "purge": partial(process_purge, purge=purge),
    }
    state = _DrainState(
        config=config,
        started=started,
        budget=budget,
        allowed=allowed,
        candidate_ceiling=min(config.candidate_batch_limit, config.max_items),
        receipts=[],
        dispositions=Counter(),
        claimed_types=Counter(),
        paused=[],
        reserves=_request_reserves(config, ports),
        projection_model_reserve=_projection_model_reserve(config),
        model_projections=model_projections,
        skip_projections=skipped_projections,
    )
    while len(state.receipts) < config.max_items and budget_left(started, clock, budget) > 0:
        group, lease_started = _claim_idle(storage, clock, context, state, len(state.receipts) % 2 == 1)
        if not group:
            break
        lease_end = min(budget, lease_started - started + config.lease_seconds)
        processors["consolidate"] = partial(process_consolidate, model=consolidation, ordinary_budget=lease_end)
        projection_model = (
            None
            if consolidation is None
            else RATE_LIMITED_MODEL
            if consolidation_rate_limited
            else PAUSED_MODEL
            if consolidation_paused
            else consolidation
        )
        processors["rebuild_projection"] = partial(
            process_rebuild_projection,
            model=projection_model,
            config=config,
        )
        item, disposition, error_code = _run_claimed_group(
            storage, clock, context, state, group, lease_end=lease_end, processors=processors, embed=embed
        )
        allowed = state.allowed
        if _rate_limited(error_code):
            if item.work_type != "rebuild_projection":
                allowed = allowed - {item.work_type}
            if item.work_type in {"consolidate", "rebuild_projection", "evaluate_candidate"}:
                consolidation_paused = True
                consolidation_rate_limited = True
                allowed = allowed - {"consolidate", "evaluate_candidate"}
                state.skip_projections = state.skip_projections | {"summary", "reflection", "entity"}
            state.allowed = allowed
        allowed = _update_lane_allowance(
            storage,
            clock,
            context,
            state,
            item,
            disposition,
            error_code,
            has_evaluator=candidate is not None,
        )
        if getattr(consolidation, "remaining_calls", None) == 0:
            state.skip_projections = state.skip_projections | {"entity"}
        if "consolidate" in state.paused:
            consolidation_paused = True
            state.skip_projections = state.skip_projections | {"summary", "reflection", "entity"}
        elif error_code == "pass_call_limit" and item.work_type == "rebuild_projection":
            state.skip_projections = state.skip_projections | {"summary", "reflection", "entity"}
        state.allowed = allowed
        if budget_left(started, clock, budget) <= 0:
            break
    return WorkerReceipt(
        processed=len(state.receipts),
        completed=state.dispositions["completed"],
        failed=state.dispositions["failed"],
        retried=state.dispositions["retry"],
        skipped=state.dispositions["skipped"],
        stale=state.dispositions["stale"],
        obsolete=state.dispositions["obsolete"],
        idle=not state.receipts,
        items=tuple(state.receipts),
        deferred=state.dispositions["deferred"],
        recovered=recovered,
        unavailable_work_types=tuple(dict.fromkeys((*unavailable, *state.paused))),
        settle_swept=sweep == "complete",
        settle_partial=sweep == "partial",
    )
