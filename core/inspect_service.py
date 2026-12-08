"""Bounded authority-backed object inspection for host adapters."""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import ContractError, TrustedContext
from . import lineage, private
from .injection_guard import notice
from .review_policy import REVIEW_REASONS
from .storage import SQLiteStorage
from .visibility import ObjectRef, object_private_blocked, release_objects


@dataclass(frozen=True)
class InspectedObject:
    kind: str
    ref: str
    revision: int
    value: object
    memory_epoch: int
    gaps: tuple[str, ...] = ()
    historical: bool = False


def _resolve(tx, ref, revision):
    """Find a visible object using bounded repository lookups, in source-first order."""
    value = tx.source(ref, revision) if revision is not None else tx.sources.source_current(ref)
    if value is not None:
        return "event", value
    claim_revision = revision if revision is not None else tx.claims.current_revision(ref)
    if claim_revision is not None:
        value = tx.claims.version(ref, claim_revision)
        if value is not None:
            return "claim", value
    for kind, repository in (("episode", tx.episodes), ("artifact", tx.artifacts), ("reference", tx.references)):
        value = repository.get(ref, revision)
        if value is not None:
            return kind, value
    raise ContractError("SOURCE_MISSING", "ref")


def _held_source_private(tx, intervals, ref: str, revision: int) -> bool:
    if not intervals:
        return False
    if private.source_blocked(intervals, None):
        return True
    row = (
        tx._check()
        .execute(
            "SELECT session_id,project_root,extra_json FROM source_events WHERE event_id=? AND source_revision=?",
            (ref, revision),
        )
        .fetchone()
    )
    return row is not None and private.source_blocked(intervals, row)


def inspect_object(
    storage: SQLiteStorage,
    clock,
    context: TrustedContext,
    ref: str,
    revision: int | None = None,
    *,
    limit: int = 24,
    owner_authority=None,
) -> InspectedObject:
    """Resolve one object by direct repository lookups, then release it again.

    No history/list scan is used: current revisions come from their owning head
    row, while an explicit revision addresses exactly one version.  The final
    ``release_objects`` read is the authority boundary after the initial read.
    """
    if type(ref) is not str or not 1 <= len(ref) <= 240:
        raise ContractError("INPUT_INVALID", "ref")
    if revision is not None and (type(revision) is not int or revision < 1):
        raise ContractError("INPUT_INVALID", "revision")
    if type(limit) is not int or not 1 <= limit <= 24:
        raise ContractError("INPUT_INVALID", "limit")
    with storage.read(context) as tx:
        status = tx.status()
        intervals = () if owner_authority is not None else private.active_intervals(tx, clock.utc_now())
        held = notice(tx, ref, revision)
        if held is not None:
            if _held_source_private(tx, intervals, ref, held["revision"]):
                raise ContractError("SOURCE_MISSING", "ref")
            return InspectedObject("event", ref, held["revision"], held, status.memory_epoch, (held["state"],))
        kind, value = _resolve(tx, ref, revision)
        if intervals and object_private_blocked(tx, intervals, kind, value):
            raise ContractError("SOURCE_MISSING", "ref")
        actual_revision = int(value.revision)
        if kind == "claim" and getattr(value, "reason", None) in REVIEW_REASONS and owner_authority is None:
            return InspectedObject(kind, ref, actual_revision, None, status.memory_epoch, ("owner_review_required",))
    released = release_objects(
        storage,
        clock,
        context,
        (ObjectRef(kind, ref, actual_revision),),
        expected_epoch=status.memory_epoch,
        automatic=False,
        history=revision is not None,
        owner_authority=owner_authority,
    )
    item = released[0]
    historical = (
        kind == "claim"
        and revision is not None
        and (item.revision != item.current_revision or item.state == "superseded")
    )
    gaps = ()
    if kind == "event":
        with storage.read(context) as tx:
            obsolete, only_obsolete = lineage.source_evidence_status(
                tx, ref, actual_revision, clock.utc_now(), include_history=True
            )
        historical |= only_obsolete
        gaps = tuple(f"superseded_evidence:{claim}@{rev}" for claim, rev in obsolete[:limit])
    return InspectedObject(kind, ref, actual_revision, item, status.memory_epoch, gaps=gaps, historical=historical)
