"""Claim mutations inside one storage transaction; models only submit proposals."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from ..contracts import (
    ClaimProposal,
    ContractError,
    EvidenceSpan,
    SourceSnapshot,
    TrustedContext,
    clean_claim_enumeration_suffix,
    validate_model_request,
    validate_payload,
    validate_proposal_references,
    verified_human_principal_ref,
)
from .adoption_order import recorded_key
from .adoption_storage import adoption_qualification
from .aliases import validate_alias_source, validate_alias_target
from .candidate_lifecycle import SELF_SUBJECTS
from .claim_management import health_apply_facts as health_apply_facts
from .claim_management import health_fact_pair as health_fact_pair
from .claim_management import health_observation_dependencies as health_observation_dependencies
from .claim_management import health_pair_kind as health_pair_kind
from .claim_management import health_restore_fact as health_restore_fact
from .claim_management import management_claims_private as management_claims_private
from .claim_management import merge_entity_from_management as merge_entity_from_management
from .claim_normalization import expand_frames, human_owner, name_frame, normalize_frame, source_order
from .claim_storage import parse_source_ref
from .claims import (
    DENIAL_REASON,
    DENIED_REASON,
    NOT_A_VALUE_REASON,
    REPLACED_MEMBER_REASON,
    VERIFIED_TURN_REASON,
    ClaimVersion,
    Qualification,
    RootEvidence,
    accepts_turn_outcome,
    bind_claim_subject,
    canonical_time,
    claim_slot,
    dated_after,
    effective_origin,
    evidence_context,
    evidence_refs,
    evidence_span_context,
    grounded_time,
    negates,
    qualify,
    read_denial,
    same_assertion,
    select_effective,
    valid_at,
)
from .confirmation import CONFIRMED_REASON, confirmation_targets, is_confirmation
from .corroboration import CORROBORATED_REASON, corroboration_promotes
from .evidence_question import assistant_reply
from .evidence_quote import resolve_evidence_quotes, same_evidence
from .evidence_support import positioned, support_verdict
from .fact_identity import FACT_REPLACEMENT, functional_predicate, member_predicate, normalize_fact_component
from .fact_temporal_semantics import date_value
from .model_revision_storage import ModelRevisionReceipts
from .reflection_revision import revise_observation
from .reflection_validity import reflection_live
from .review_policy import PENDING, REVIEW_REASONS, held_proposal, policy
from .secret_patterns import structure_contains_secret_like_text
from .semantic_proposals import merge_candidates
from .source_qualification import (
    AUTHORITY_QUESTION,
    CONDITIONAL,
    RELATIVE_SCOPE,
    attributed_to_another,
    bound_literal,
    first_person_reference,
    quoted_at,
)


@dataclass(frozen=True)
class Mutation:
    ref: str
    revision: int
    disposition: str
    state: str


@dataclass(frozen=True)
class MutationReceipt:
    items: tuple[Mutation, ...]
    memory_epoch: int
    durability: str = "persisted"


def validate_claims(
    tx,
    value,
    scope_id: str,
    *,
    ungrounded_values: list[int] | None = None,
    contents: dict[tuple[str, int], str] | None = None,
):
    """``ungrounded_values``: a worker's list to receive the claims left out because no cited source carries
    their value (``contracts.validate_proposal_references``); omitted, such a claim refuses the proposal.
    ``contents`` receives the checked source text when publication needs to match prepared support receipts."""
    tx._scope(scope_id)
    result = validate_payload("consolidation_result", value)
    # Text by text, as written: a quote copies its source verbatim, and the source was admitted as written.
    if structure_contains_secret_like_text(result):
        raise ContractError("INPUT_INVALID", "plaintext_secret_rejected")
    snapshots = []
    for ref in result["source_refs"]:
        key = parse_source_ref(ref)
        tx.claims.require_live_source(*key)
        source = tx.source(*key)
        if source is None:
            raise ContractError("SOURCE_MISSING")
        if source.scope_id != scope_id:
            raise ContractError("ACCESS_DENIED", "evidence_scope")
        snapshots.append(
            SourceSnapshot(
                source.ref,
                source.revision,
                source.event["content"],
                source.scope_id,
                source.event["origin"],
                verified_original_origin=source.event.get("source_original_origin")
                if source.import_provenance_sha256
                else None,
            )
        )
    # Every entry above has been checked live and in scope, so this is the one
    # place where a model's quotes can be mapped back to stored slices for every
    # path that accepts a proposal: consolidation, candidate re-evaluation and
    # the host-facing proposal surface all come through here.  Spans naming
    # anything outside this map are left untouched and the strict checks that
    # follow reject them.
    source_text = {(s.ref, s.revision): s.content for s in snapshots}
    resolve_evidence_quotes(result, source_text)
    for proposal in result.get("claim_proposals") or ():
        if isinstance(proposal, dict):
            clean_claim_enumeration_suffix(proposal, source_text)
    if contents is not None:
        contents.update(source_text)
    return validate_proposal_references(result, tuple(snapshots), tx.context, ungrounded_values=ungrounded_values)


def _alias_verified(tx, proposal: ClaimProposal, roots, scope_id: str, now: str) -> bool:
    """A sourced naming claim supplies stable identity; the alias must name a live
    target and be bound to it by a complete first-hand quote."""
    alias = proposal.get("alias")
    if alias is None:
        raise ContractError("INPUT_INVALID", "alias")
    try:
        target = select_effective(tx.claims.versions(alias["target_ref"]), now)
        if target is None:
            raise ContractError("SOURCE_MISSING", "alias_target")
        validate_alias_target(
            target, scope_id=scope_id, project_id=tx.context.project_id, branch_id=tx.context.branch_id
        )
        if proposal["subject"] != target.payload["subject"]:
            raise ContractError("ACCESS_DENIED", "alias_subject_identity")
        for root in roots:
            if effective_origin(root) != "human_direct" or root.capture_state != "complete" or root.capture_gaps:
                continue
            for span in proposal["evidence_spans"]:
                if (span["source_ref"], span["source_revision"]) != (root.ref, root.revision):
                    continue
                try:
                    validate_alias_source(span["quote"], alias["name"], target, source_text=root.content)
                    return True
                except ContractError:
                    continue
        raise ContractError("ACCESS_DENIED", "alias_relation_not_bound")
    except ContractError:
        return False


def _corroborated(tx, proposal, roots, identical, previous, qualification, denial_reason) -> bool:
    """The same assertion from a second independent first-hand source is not a
    duplicate but corroboration; see core/corroboration.py.  Only when the slot's
    head is this assertion, so corroboration can never bypass ordering,
    principal or disputed-state handling below; and never for a denial the
    denial rule keeps a proposal (``denial_reason``), which no witness makes its
    slot's value."""
    head_is_this_assertion = previous is None or same_assertion(previous.payload, proposal)
    return (
        denial_reason is None
        and head_is_this_assertion
        and corroboration_promotes(
            existing=identical,
            existing_reason=identical.reason,
            incoming_reason=qualification.reason,
            incoming_roots=roots,
            existing_roots=tx.claims.roots(evidence_refs(identical.payload)),
        )
    )


def _said_times(roots) -> list[str]:
    """When each source was said, of those that say it."""
    return [stamp for r in roots if r.occurred_at is not None if (stamp := canonical_time(r.occurred_at)) is not None]


def _dated_before(new_start, old_start, new_times, old_times) -> bool:
    """Whether the new assertion is dated before the head's: by its stated start, or by when its sources were said
    unless its start says it comes after."""
    return bool(
        (new_start is not None and old_start is not None and new_start < old_start)
        or (
            new_times
            and old_times
            and max(new_times) < max(old_times)
            and not (new_start and old_start and new_start > old_start)
        )
    )


def _historical_start(proposal):
    """Return a validity start usable for historical ordering, without changing the stored assertion.

    A complete calendar-date value echoed into valid_from supplies no independent order: only the source's time
    can establish that such evidence is historical. The possible calendar day spans UTC+14 through UTC-12;
    validity-based reads still use the original interval.
    """
    start = canonical_time(proposal["valid_from"])
    day = date_value(proposal["value_text"])
    if start and day:
        # Compare timedeltas to avoid overflowing at the first and last representable calendar dates.
        offset = datetime.fromisoformat(start) - datetime(*day, tzinfo=UTC)
        if -timedelta(hours=14) <= offset < timedelta(days=1, hours=12):
            return None
    return start


def _assistant_turn_context(tx, source) -> tuple[str | None, tuple[str, int] | None]:
    """Find a preceding human or tool in this reply's turn and exact audience via the conversation-order index."""
    from .retrieval_hydration import recall_echo

    if source.suppressed or recall_echo(tx, source):
        return None, None
    conn = tx._check()
    rec_expr = recorded_key("e.recorded_at")
    reply_row = conn.execute(
        f"SELECT session_id,scope_id,project_id,branch_id,entry_id,occurred_at,recorded_at,source_id,"
        f"{recorded_key('recorded_at')} AS moment FROM source_events WHERE event_id=? AND source_revision=?",
        (source.ref, source.revision),
    ).fetchone()
    if reply_row is None:
        return None, None
    reply_stamp = canonical_time(reply_row["occurred_at"] or reply_row["recorded_at"])
    if reply_stamp is None:
        return None, None
    reply_dt = datetime.fromisoformat(reply_stamp)
    reply_occ_stamp = canonical_time(reply_row["occurred_at"]) if reply_row["occurred_at"] else None
    reply_occ_dt = datetime.fromisoformat(reply_occ_stamp) if reply_occ_stamp is not None else None
    rows = conn.execute(
        f"""SELECT e.event_id,e.source_revision,e.origin,e.role,e.source_group_key,e.occurred_at,e.recorded_at
           FROM source_events e INDEXED BY source_adoption_order
           WHERE e.session_id=? AND e.scope_id=? AND e.project_id IS ? AND e.branch_id IS ? AND e.entry_id=?
             AND {rec_expr}<=? AND ({rec_expr},e.source_id)<(?,?)
             AND e.origin IN ('human_direct','tool_observation','assistant_visible')
             AND e.read_blocked=0 AND e.suppressed=0
             AND NOT EXISTS(SELECT 1 FROM source_events newer WHERE newer.source_group_key=e.source_group_key
                            AND newer.source_revision>e.source_revision)
             AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='event' AND b.object_ref=e.event_id
                            AND (b.read_blocked=1 OR b.suppressed=1))
           ORDER BY {rec_expr} DESC,e.source_id DESC LIMIT 64""",
        (
            reply_row["session_id"],
            reply_row["scope_id"],
            reply_row["project_id"],
            reply_row["branch_id"],
            reply_row["entry_id"],
            reply_row["moment"],
            reply_row["moment"],
            reply_row["source_id"],
        ),
    ).fetchall()
    tool_seen = False
    for row in rows:
        row_stamp = canonical_time(row["occurred_at"] or row["recorded_at"])
        if row_stamp is None:
            continue
        row_dt = datetime.fromisoformat(row_stamp)
        if reply_occ_dt is not None and row["occurred_at"]:
            occ_stamp = canonical_time(row["occurred_at"])
            if occ_stamp is not None and datetime.fromisoformat(occ_stamp) >= reply_occ_dt:
                continue
        if row_dt > reply_dt:
            continue
        if reply_dt - row_dt > timedelta(hours=2):
            break
        if row["origin"] == "assistant_visible":
            if ":interim:" not in row["source_group_key"]:
                break
            continue
        is_tool = row["origin"] == "tool_observation"
        if row["role"] != ("tool" if is_tool else "user"):
            continue
        key = row["event_id"], row["source_revision"]
        parent = tx.source(*key)
        if parent is not None and parent.event["capture_state"] == "complete" and not parent.capture_gaps:
            if is_tool:
                tool_seen = True
            else:
                return ("tool_observation" if tool_seen else "human_direct"), key
    return ("tool_observation" if tool_seen else None), None


def _claim_roots(tx, proposal, *, check_turn=False):
    """Add only directly cited assistant replies; context itself is never a claim citation."""
    roots = {(r.ref, r.revision): r for r in tx.claims.roots(evidence_refs(proposal))}
    if proposal["kind"] not in {"fact", "procedure"}:
        return tuple(roots.values())
    for span in proposal["evidence_spans"]:
        key = span["source_ref"], span["source_revision"]
        if key in roots:
            continue
        source = tx.source(*key)
        if source is None or source.event["origin"] != "assistant_visible":
            continue
        event = source.event
        context, opener = None, None
        if (
            check_turn
            and accepts_turn_outcome(proposal)
            and assistant_reply(source)
            and event["capture_state"] == "complete"
            and not source.capture_gaps
        ):
            context, opener = tx.remembered(
                ("assistant_turn_context", *key), lambda source=source: _assistant_turn_context(tx, source)
            )
        roots[key] = RootEvidence(
            source.ref,
            source.revision,
            "assistant_visible",
            None,
            event["content"],
            event["occurred_at"],
            event["capture_state"],
            source.session_id,
            capture_gaps=source.capture_gaps,
            turn_context=context,
            turn_opener=opener,
        )
    return tuple(roots.values())


def _order_against_head(tx, proposal, roots, previous, qualification, scope_id):
    """Decide whether a differing assertion advances the slot head.

    Returns (qualification, advance_head, conflict_revisions).  A different
    human principal or evidence that is older than the head's stays historical;
    evidence whose order against the head is unknown and has no live human
    behind it becomes disputed.
    """
    old_roots = _claim_roots(tx, previous.payload, check_turn=previous.reason == VERIFIED_TURN_REASON)
    previous_assistant_only = previous.reason == VERIFIED_TURN_REASON or (
        previous.basis == "observed"
        and bool(old_roots)
        and all(effective_origin(r) == "assistant_visible" for r in old_roots)
    )
    assistant_replaces_human = qualification.reason == VERIFIED_TURN_REASON and previous.basis == "direct_report"
    human_replaces_assistant = qualification.basis == "direct_report" and previous_assistant_only
    if same_assertion(previous.payload, proposal) and not (assistant_replaces_human or human_replaces_assistant):
        # Replaying an assertion cannot create a conflict with itself. An
        # existing dispute still needs changed evidence before it can resolve.
        if (
            previous.state == "disputed"
            and qualification.state == "active"
            and same_evidence(previous.payload, proposal, {(r.ref, r.revision): r.content for r in roots})
        ):
            qualification = Qualification(previous.state, previous.basis, previous.reason)
        return qualification, True, ()
    # An observed outcome does not acquire a human owner from source lineage.
    if qualification.reason == VERIFIED_TURN_REASON:
        roots = tuple(root for root in roots if effective_origin(root) == "assistant_visible")
    if previous_assistant_only:
        old_roots = tuple(root for root in old_roots if effective_origin(root) == "assistant_visible")
    proof_memo: dict = {}
    new_owner, old_owner = human_owner(roots, tx=tx, memo=proof_memo), human_owner(old_roots, tx=tx, memo=proof_memo)
    new_order, old_order = source_order(tx, roots), source_order(tx, old_roots)
    ingestion_ordered = (
        new_owner is not None
        and new_owner == old_owner
        and new_order is not None
        and old_order is not None
        and all(r.occurred_at is None for r in (*roots, *old_roots))
    )
    new_start, old_start = _historical_start(proposal), _historical_start(previous.payload)

    def authority_times(items, reason, basis):
        origin = (
            "assistant_visible"
            if reason == VERIFIED_TURN_REASON
            else "human_direct"
            if basis == "direct_report"
            else None
        )
        return _said_times([r for r in items if origin is None or effective_origin(r) == origin])

    new_times = authority_times(roots, qualification.reason, qualification.basis)
    old_times = authority_times(old_roots, previous.reason, previous.basis)
    late = _dated_before(new_start, old_start, new_times, old_times) or (ingestion_ordered and new_order < old_order)
    if new_owner is not None and old_owner is not None and new_owner != old_owner:
        return Qualification("proposed", "inferred_suggestion", "different_source_principal"), False, ()
    dated = dated_after(new_start, old_start, new_times, old_times)
    if assistant_replaces_human and (not dated or _same_user_turn(roots, previous.payload)):
        return Qualification("proposed", "inferred_suggestion", "human_head_requires_later_outcome"), False, ()
    if late and not (human_replaces_assistant and _same_user_turn(old_roots, proposal)):
        return Qualification("active", qualification.basis, "late_historical_evidence"), False, ()
    if human_replaces_assistant:
        return qualification, True, ()
    if (
        new_owner is None
        and any(r.origin == "imported" and effective_origin(r) == "human_direct" for r in roots)
        and any(effective_origin(r) == "human_direct" for r in old_roots)
    ):
        return Qualification("proposed", "inferred_suggestion", "source_identity_unresolved"), False, ()
    try:
        tx.claims.current_human(evidence_refs(proposal), scope_id)
        live_human = True
    except ContractError:
        live_human = False
    ordered = dated or (ingestion_ordered and new_order > old_order)
    if (not live_human or qualification.reason == VERIFIED_TURN_REASON) and not ordered:
        conflicts = tuple(dict.fromkeys((*previous.conflict_revisions, previous.revision)))
        return Qualification("disputed", qualification.basis, "conflicting_evidence_order_unknown"), True, conflicts
    return qualification, True, ()


def _same_user_turn(roots, previous) -> bool:
    """A reply to the statement that set the head cannot overrule it inside that turn."""
    old_sources = {(span["source_ref"], span["source_revision"]) for span in previous["evidence_spans"]}
    return any(root.turn_opener in old_sources for root in roots)


def denial_verdict(proposal, held, roots, versions=()) -> tuple[str | None, bool]:
    """Why a denial's own version is a proposal, if it is, and whether the value its slot holds (``held``) ends.

    A denial of another value than the one held ("not CircleCI" while Jenkins is, ``claims.negates``) leaves the slot
    as it is.  In the person's own slot, a preference or a fact about the person whose words it cites (its subject
    the principal their 我 was bound to, or the self label 用户, user or 我 a converted 2.0 store keeps, having
    bound none), a denial that names a value and only denies it is their answer where the slot holds nothing
    ("我不吃辣") and replaces the value it denies.  Any other denial says what its slot is not and is never its
    value: one in a fact about anything else and one that goes on to say what holds instead (不用 X 了，而是用 Y,
    "not X but Y"); when it denies the value held,
    that value ends.  Writing (``apply_claim``) and re-judging the store (``requalify``) read a denial by this alone;
    writing binds a self label to a principal before it asks. Slot versions supply target evidence to ``read_denial``.
    """
    values = tuple(v.payload for v in versions if v.state != "proposed")
    denial = read_denial(proposal, values + (() if held is None else (held.payload,)))
    if denial is None:
        return None, False
    denies_held = held is not None and negates(proposal, held.payload)
    if held is not None and not denies_held:
        return DENIAL_REASON, False
    subject = proposal["subject"]
    owned = proposal["kind"] == "preference" or subject == human_owner(roots) or subject.casefold() in SELF_SUBJECTS
    if owned and not denial.contrast:
        return None, False
    return NOT_A_VALUE_REASON, denies_held


def _end_denied_value(tx, proposal, roots, previous, held, qualification, scope_id, now) -> Mutation | None:
    """End the value a denial says no longer holds where a value of the denial's would replace it
    (``_order_against_head``): a retraction of it from the denial's time, on the denial's evidence, becomes the slot's
    head, and the denial is kept beside it as a proposal.  None where it would not replace it."""
    if previous.state != "proposed":
        ordered, advance, _conflicts = _order_against_head(tx, proposal, roots, previous, qualification, scope_id)
        if not advance or ordered.state != "active":
            return None
    ended = deepcopy(held.payload)
    ended.update(valid_from=proposal["valid_from"], evidence_spans=deepcopy(proposal["evidence_spans"]))
    retraction = Qualification("retracted", qualification.basis, DENIED_REASON)
    retracted = tx.claims.append(scope_id, ended, retraction, recorded_at=now, previous=previous)
    beside = Qualification("proposed", "inferred_suggestion", NOT_A_VALUE_REASON)
    tx.claims.append(scope_id, proposal, beside, recorded_at=now, previous=retracted, advance_head=False)
    return Mutation(retracted.ref, retracted.revision, "retracted", retracted.state)


def _merge_target(tx, proposal: ClaimProposal, verdict, scope_id, now) -> ClaimProposal | None:
    """The payload of the claim version a prepared judgement merges ``proposal`` into, if it still is a candidate of
    it in this transaction; None when the judgement names none."""
    if verdict is None or verdict.target_ref is None or verdict.state != "supported":
        return None
    if verdict.attribution in {"third_party", "quoted_or_example"} or verdict.scope in {"ephemeral_turn", "unasserted"}:
        return None
    choices = merge_candidates(tx, proposal, scope_id, now=now, verdict=verdict)
    target = next(
        (c for c in choices if (c["ref"], c["revision"]) == (verdict.target_ref, verdict.target_revision)), None
    )
    if target is None:
        raise ContractError("VERSION_CONFLICT", "merge_target")
    return target["payload"]


def _qualify_incoming(
    tx, proposal: ClaimProposal, roots, scope_id, now, subject_already_bound
) -> tuple[ClaimProposal, Qualification, bool]:
    """Bind source identity, classify support and revalidate any prepared slot decision."""
    if adoption_qualification(tx, proposal):
        return proposal, Qualification("active", "direct_report", "owner_adopted_assistant_proposal"), False
    verdict = support_verdict(proposal, roots) if positioned(proposal) else None
    target = _merge_target(tx, proposal, verdict, scope_id, now)
    if target is not None and target["kind"] != proposal["kind"]:
        # A slot keeps the kind of its claim, and that kind's rules decide what the slot may be told and by whom.
        proposal = cast(ClaimProposal, dict(proposal, kind=target["kind"]))
    support_state = verdict.state if verdict else None
    if positioned(proposal) and support_state is None:
        support_state = "supported" if qualify(proposal, roots, _legacy=True).state == "active" else "unavailable"
    if not positioned(proposal):
        proposal = cast(ClaimProposal, name_frame(normalize_frame(proposal, roots), roots))
    if subject_already_bound:
        subject_bound, binding_issue = True, None
    else:
        proposal, subject_bound, binding_issue = bind_claim_subject(
            proposal, roots, semantic_support=positioned(proposal), verdict=verdict
        )
    if binding_issue is not None:
        target = None
        qualification = Qualification("proposed", "inferred_suggestion", binding_issue)
    else:
        qualification = qualify(
            proposal,
            roots,
            project_id=tx.context.project_id,
            _subject_bound=subject_bound,
            _support_state=support_state,
            _verdict=verdict,
        )
    if proposal["kind"] == "alias" and not _alias_verified(tx, proposal, roots, scope_id, now):
        qualification = Qualification("proposed", "inferred_suggestion", "alias_target_or_relation_unverified")
    if target is not None:
        proposal = deepcopy(proposal)
        proposal.update(subject=target["subject"], predicate=target["predicate"])
    return proposal, qualification, verdict is not None and verdict.action == "duplicate"


def _related_fact_slots(tx, scope_id, proposal):
    """Recover legacy keys in the same audience and exact subject, matching only named attributes."""
    predicate = proposal["predicate"]
    relation = functional_predicate(predicate) or member_predicate(predicate)
    if proposal["kind"] != "fact" or relation is None:
        return
    rows = tx._check().execute(
        """SELECT claim_id,predicate FROM claims WHERE scope_id=? AND subject=? AND kind='fact'
           AND project_id IS ? AND branch_id IS ? AND read_blocked=0 AND suppressed=0""",
        (scope_id, proposal["subject"], tx.context.project_id, tx.context.branch_id),
    )
    for row in rows:
        label = row["predicate"]
        if (functional_predicate(label) or member_predicate(label)) != relation:
            continue
        versions = tx.claims.versions(row["claim_id"])
        head = next((v for v in versions if v.revision == v.current_revision), None)
        if head is not None and set(head.payload["conditions"]) == set(proposal["conditions"]):
            yield head, versions


def _slot_history(tx, scope_id, proposal):
    """Resolve the normal key first, then recover the most recent compatible pre-normalization slot."""
    history = tx.claims.slot(scope_id, proposal)
    if history:
        return history
    namespace = (scope_id, tx.context.project_id, tx.context.branch_id)
    slot = claim_slot(*namespace, proposal)
    matches = [
        (head, versions)
        for head, versions in _related_fact_slots(tx, scope_id, proposal)
        if claim_slot(*namespace, head.payload) == slot
    ]
    if not matches:
        return ()
    matches.sort(
        key=lambda pair: (
            pair[0].state == "active",
            canonical_time(pair[0].recorded_from) or "",
            pair[0].ref,
        ),
        reverse=True,
    )
    return matches[0][1]


def _replacement_clauses(proposal, roots, qualification):
    """Read transitions from the same qualified source as the new value."""
    for root in roots:
        origin = effective_origin(root)
        if root.capture_state != "complete" or root.capture_gaps:
            continue
        if qualification.reason == VERIFIED_TURN_REASON:
            if origin != "assistant_visible" or not root.turn_context:
                continue
        elif origin not in {"human_direct", "tool_observation", "external_document"}:
            continue
        for span in proposal["evidence_spans"]:
            if (span["source_ref"], span["source_revision"]) == (root.ref, root.revision):
                context = evidence_span_context(root.content, span)
                for clause in re.split(r"[。！？!?;；\n]", context):
                    for signal in FACT_REPLACEMENT.finditer(clause):
                        if bound_literal(clause[signal.end() :], proposal["value_text"]):
                            yield clause[: signal.start()]


def _member_to_replace(tx, scope_id, proposal, clauses, now):
    """Resolve a set-member replacement to one old value, without dropping other members."""
    predicate = member_predicate(proposal["predicate"])
    if not clauses or predicate is None:
        return None, None
    clauses = tuple(
        clause for clause in clauses if bound_literal(clause, proposal["subject"]) and bound_literal(clause, predicate)
    )
    if not clauses:
        return None, "member_replacement_not_bound"
    current = [
        head
        for head, _versions in _related_fact_slots(tx, scope_id, proposal)
        if head.state == "active"
        and valid_at(head, now, historical=False)
        and normalize_fact_component(head.payload["value_text"], max_chars=2048)
        != normalize_fact_component(proposal["value_text"], max_chars=2048)
    ]
    named = [head for head in current if any(bound_literal(clause, head.payload["value_text"]) for clause in clauses)]
    if named:
        if len(named) > 1:
            return None, "ambiguous_member_replacement"
        return named[0], None
    # If the clause explicitly names an old member that is not currently stored,
    # add the new member independently instead of retiring an unrelated active member.
    for clause in clauses:
        remainder = clause
        for token in (proposal["subject"], proposal["predicate"], predicate):
            remainder = re.sub(re.escape(token), " ", remainder, flags=re.I)
        remainder = re.sub(r"^(?:\s|[的之把将由从])+|(?:\s|[的之])+$", "", remainder)
        if remainder and any(ch.isalnum() for ch in remainder):
            return None, None
    if len(current) > 1:
        return None, "ambiguous_member_replacement"
    return (current[0] if current else None), None


def _ordered_member_replacement(tx, scope_id, proposal, roots, qualification, clauses, now):
    """Apply the ordinary source-order and authority checks to the explicit target member."""
    member, reason = _member_to_replace(tx, scope_id, proposal, clauses, now)
    if member is None:
        return None, reason
    ordered, advance, _ = _order_against_head(tx, proposal, roots, member, qualification, scope_id)
    if not advance or ordered.state != "active":
        return None, ordered.reason
    return member, None


def _retire_member(tx, previous, saved, now):
    """Close only the replaced member through its own version chain."""
    ended = deepcopy(previous.payload)
    ended.update(valid_from=saved.valid_from or now, valid_to=None, evidence_spans=saved.payload["evidence_spans"])
    retired = tx.claims.append(
        previous.scope_id,
        ended,
        Qualification("superseded", saved.basis, REPLACED_MEMBER_REASON),
        recorded_at=now,
        previous=previous,
    )
    tx.candidates.register(retired.ref, retired.revision, observed_at=now, schedule_initial=False)


def _mark_replaced_version(tx, previous, saved, now, *, transition=False):
    """Mark a displaced concrete value while keeping its original validity interval."""
    if (
        previous is not None
        and previous.state == saved.state == "active"
        and saved.replaces_revision == previous.revision
        and saved.valid_to is None
        and valid_at(saved, now, historical=False)
        and (
            transition
            or previous.reason == VERIFIED_TURN_REASON
            or (saved.payload["kind"] == "fact" and functional_predicate(saved.payload["predicate"]) is not None)
        )
        and (
            (previous.reason == VERIFIED_TURN_REASON and saved.basis == "direct_report")
            or normalize_fact_component(previous.payload["value_text"], max_chars=2048, allow_empty=True)
            != normalize_fact_component(saved.payload["value_text"], max_chars=2048, allow_empty=True)
        )
    ):
        tx._check(write=True).execute(
            "UPDATE claim_versions SET state='superseded' WHERE claim_id=? AND revision=? AND recorded_to IS NOT NULL",
            (previous.ref, previous.revision),
        )


def _repeat_claim(tx, proposal, roots, history, previous, qualification, denial_reason, now):
    """Return final duplicates without writes; independent corroboration may promote the same assertion."""
    for identical in reversed(history):
        if not same_assertion(identical.payload, proposal):
            continue
        if _corroborated(tx, proposal, roots, identical, previous, qualification, denial_reason):
            saved = tx.claims.append(
                identical.scope_id,
                proposal,
                Qualification("active", "direct_report", CORROBORATED_REASON),
                recorded_at=now,
                previous=previous if previous is not None else identical,
                advance_head=True,
            )
            return Mutation(saved.ref, saved.revision, "inserted", saved.state)
        # Legacy active-assertion replays are no-ops even when another source
        # repeats them after retraction. Final disputed verdicts cannot use this path.
        upgrades_authority = identical.reason == VERIFIED_TURN_REASON and qualification.basis == "direct_report"
        legacy_active = (
            not upgrades_authority and not positioned(proposal) and identical.state == qualification.state == "active"
        )
        if legacy_active or (
            (
                identical.state == "superseded"
                or (identical.state, identical.basis, identical.reason)
                == (qualification.state, qualification.basis, qualification.reason)
            )
            and same_evidence(identical.payload, proposal, {(r.ref, r.revision): r.content for r in roots})
        ):
            return Mutation(identical.ref, identical.revision, "duplicate", identical.state)
    return None


def apply_claim(tx, proposal: ClaimProposal, scope_id: str, now: str, *, _subject_bound: bool = False) -> Mutation:
    """Publish a grounded assertion and its slot transition in the same transaction."""
    roots = _claim_roots(tx, proposal, check_turn=True)

    proposal, qualification, semantic_duplicate = _qualify_incoming(tx, proposal, roots, scope_id, now, _subject_bound)
    history = _slot_history(tx, scope_id, proposal)
    previous = next((v for v in history if v.revision == v.current_revision), None)
    reviewed = held_proposal(tx, proposal, scope_id, history)
    if reviewed is not None:
        return Mutation(reviewed.ref, reviewed.revision, "duplicate", reviewed.state)
    if policy(tx, scope_id)["enabled"]:
        # Store beside an existing head: review must not displace a fact before
        # the owner approves, nor trigger automatic conflict/retraction effects.
        saved = tx.claims.append(
            scope_id,
            proposal,
            Qualification("proposed", qualification.basis, PENDING),
            recorded_at=now,
            previous=previous,
            advance_head=previous is None,
        )
        return Mutation(saved.ref, saved.revision, "historical", saved.state)
    held = select_effective(history, now) if history else None
    denial_reason, ends_held = denial_verdict(proposal, held, roots, history)
    gated = qualification
    if denial_reason is not None and qualification.state != "proposed":
        qualification = Qualification("proposed", "inferred_suggestion", denial_reason)
    if (
        semantic_duplicate
        and previous is not None
        and previous.state == qualification.state == "active"
        and not (previous.reason == VERIFIED_TURN_REASON and qualification.basis == "direct_report")
    ):
        ordered, advance, _ = _order_against_head(tx, proposal, roots, previous, qualification, scope_id)
        qualification = ordered
        if ordered.state == "active" and advance:
            return Mutation(previous.ref, previous.revision, "duplicate", previous.state)
    if ends_held and gated.state == "active":
        ended = _end_denied_value(tx, proposal, roots, previous, held, gated, scope_id, now)
        if ended is not None:
            return ended
    advance, conflicts = True, ()
    if denial_reason is not None and previous is not None:
        advance = False
    elif previous is not None and previous.state != "proposed":
        if qualification.state == "proposed":
            advance = False
        else:
            qualification, advance, conflicts = _order_against_head(
                tx, proposal, roots, previous, qualification, scope_id
            )
    clauses = (
        tuple(_replacement_clauses(proposal, roots, qualification))
        if (advance and proposal["kind"] == "fact" and qualification.state == "active")
        else ()
    )
    replaced_member, reason = _ordered_member_replacement(tx, scope_id, proposal, roots, qualification, clauses, now)
    if reason is not None:
        qualification = Qualification("proposed", "inferred_suggestion", reason)
        advance = previous is None
    repeated = (
        None
        if replaced_member is not None and qualification.state == "active"
        else _repeat_claim(tx, proposal, roots, history, previous, qualification, denial_reason, now)
    )
    if repeated is not None:
        return repeated
    saved = tx.claims.append(
        scope_id, proposal, qualification, recorded_at=now, previous=previous, advance_head=advance, conflicts=conflicts
    )
    _mark_replaced_version(tx, previous, saved, now, transition=bool(clauses))
    if advance and replaced_member is not None and saved.state == "active" and saved.valid_to is None:
        _retire_member(tx, replaced_member, saved, now)
    return Mutation(saved.ref, saved.revision, "inserted" if advance else "historical", saved.state)


def register_applied_candidate(tx, mutation: Mutation, now: str, *, schedule_initial: bool = True):
    """Register a newly current fact version through C3 in this transaction.

    Candidate-worker publication calls ``apply_claim`` directly and performs
    its own ``schedule_initial=False`` registration.  The ordinary C2
    orchestrators use this helper so a failed registration rolls the fact
    write back instead of leaving a crash window between the two commits.
    """
    if mutation.disposition not in {"inserted", "revised", "retracted"}:
        return None
    return tx.candidates.register(
        mutation.ref,
        mutation.revision,
        observed_at=now,
        schedule_initial=schedule_initial,
    )


def apply_claim_frames(tx, proposal, scope_id, now):
    roots = tx.claims.roots(evidence_refs(proposal))
    items = []
    frames: list[ClaimProposal] = (
        [proposal] if positioned(proposal) else cast(list[ClaimProposal], expand_frames(proposal, roots))
    )
    for frame in frames:
        item = apply_claim(tx, frame, scope_id, now)
        register_applied_candidate(tx, item, now)
        items.append(item)
    return items


def accept_claim_proposals(
    storage, clock, context: TrustedContext, value, *, scope_id: str, remaining_seconds: float = 1.0
) -> MutationReceipt:
    with storage.write(context, remaining_seconds=remaining_seconds) as tx:
        result = validate_claims(tx, value, scope_id)
        if result["resume_proposals"] or result["reference_proposals"]:
            raise ContractError("INPUT_INVALID", "use_consolidation_dispatch_for_nonclaims")
        items = []
        for proposal in result["claim_proposals"]:
            items.extend(apply_claim_frames(tx, proposal, scope_id, clock.utc_now()))
        epoch = tx.status().memory_epoch
    return MutationReceipt(tuple(items), epoch)


_CORRECTION = re.compile(
    r"写错|说错|不对|改为|改成|改用|换成|换为|调整为|调整成|更正|纠正|替代|替换|更换|"
    r"\b(?:correct|replace|change to|switch to)\b",
    re.I,
)
_RETRACT = re.compile(
    r"撤回|撤销|作废|删除这个事实|不再使用|不再采用|停止使用|停止采用|弃用|"
    r"\b(?:retract|withdraw|revoke|stop using|discontinue)\b",
    re.I,
)
_AMBIGUOUS = re.compile(
    r"那个不对|改一下|(?:把)?(?:那个|这个|它)(?:改掉|改一下|换掉|删掉|撤回)|"
    r"\b(?:change that|that is wrong|replace it|remove it)\b",
    re.I,
)
#: What the fast path cannot date to its message: a limit in time, a change said for later ("下周换成 X", "会改成 X",
#: "will switch to X"), or an instruction to leave the value alone.
_NO_FAST_PATH = re.compile(
    r"仅限|只限|今天|明天|以后|日起|下周|下个?月|明年|将来|将要|将会|会改|会换|将停止|将不再|将弃用|不要改|别改|"
    r"\b(?:only today|tomorrow|next (?:week|month|year)|do not change|will (?:change|switch|move|stop|discontinue))\b",
    re.I,
)
_NEGATED_ACTION = re.compile(
    r"(?:不要|别|不能|不必|暂不)[^。！？!?;；\n]{0,4096}"
    r"(?:改|换成|换为|调整为|调整成|替换|更换|更正|撤回|撤销|作废|停止|不再|弃用)|"
    r"\b(?:do not|don't|never)\s+(?:change|correct|retract|withdraw|replace|stop|discontinue|switch)\b",
    re.I,
)
#: A question asked without a question mark ("换成 X 怎么样", "为什么改成 X 了", "Did it change to X"), beside those
#: ``AUTHORITY_QUESTION`` knows.
_ASKED = re.compile(
    r"为什么|为何|怎么样|好不好|行不行|可不可以|能不能|难道|\b(?:why|how\s+about|what\s+about)\b"
    r"|(?:^|[.!?。！？\n]\s*)(?:do|does|did|is|are|was|were)\s+(?!not\b)\w",
    re.I,
)


def _not_asserted(raw: str) -> bool:
    """Whether a message's change is not the person making it: negated, asked, said under a condition or a
    supposition, someone else's words or an example, or a correction word inside quoted text."""
    return bool(
        _NEGATED_ACTION.search(raw)
        or AUTHORITY_QUESTION.search(raw)
        or _ASKED.search(raw)
        or CONDITIONAL.search(raw)
        or _reported(raw)
    )


def _reported(raw: str) -> bool:
    """Whether a message reports someone else's change: words it gives to anyone but the person, an example included
    (``attributed_to_another``, as claims are read), or a correction or retraction word standing in quoted text."""
    if attributed_to_another(raw):
        return True
    markers = (*_CORRECTION.finditer(raw), *_RETRACT.finditer(raw))
    return any(quoted_at(raw, marker.start()) for marker in markers)


def _source_principal_ref(source) -> str | None:
    return verified_human_principal_ref(source.event.get("source_principal"))


@dataclass(frozen=True)
class _Authority:
    """The person's current message that authorizes a revision, and what it says of the target."""

    source: Any
    raw: str
    principal_matches: bool
    first_person_target: bool
    retraction: bool


def _revision_head(tx, request):
    """The current version of the claim a revision names, at the revision the request expects."""
    if request["target_ref"].startswith("event-"):
        raise ContractError(
            "SOURCE_MISSING",
            "target_ref",
            hint=(
                "这是原始消息记录，不能用 revise 修改。用户在对话里说出新值时无需调用任何工具；"
                "请按新的说法回答，不要重试 revise 或直接编辑记忆库。"
            ),
        )
    history = tx.claims.versions(request["target_ref"])
    if not history:
        raise ContractError("SOURCE_MISSING")
    head = next(v for v in history if v.revision == v.current_revision)
    try:
        tx.claims.require_target(head)
    except ContractError:
        # Global facts can be readable while outside this request's write context.
        # Match an unknown target's refusal before reporting revision conflicts.
        raise ContractError("SOURCE_MISSING") from None
    if head.current_revision != request["expected_revision"]:
        raise ContractError("VERSION_CONFLICT")
    return head


def _names_target(text: str, head, first_person_target: bool) -> bool:
    """Whether ``text`` names the claim: its ref, subject or value, or its predicate when the person speaks of
    themselves and the claim's subject is them."""
    return any(
        bound_literal(text, marker) for marker in (head.ref, head.payload["subject"], head.payload["value_text"])
    ) or (first_person_target and bound_literal(text, head.payload["predicate"]))


def _revision_authority(tx, head, request) -> _Authority:
    """The person's current message the request cites, checked to assert this revision of this claim: not older
    than the claim's version, asserted (``_not_asserted``), a correction or a plain retraction, naming the claim."""
    source = tx.claims.current_human(tuple(request["source_evidence_refs"]), head.scope_id)
    raw = source.event["content"]
    principal_matches = _source_principal_ref(source) == head.payload["subject"]
    first_person_target = principal_matches and first_person_reference(raw)
    source_time = canonical_time(source.event["occurred_at"])
    head_time = canonical_time(head.valid_from)
    if source_time is not None and head_time is not None and source_time < head_time:
        raise ContractError("DERIVATION_INVALID", "late_historical_correction")
    if _not_asserted(raw):
        raise ContractError("ACCESS_DENIED", "revision_not_asserted")
    new_value = request["new_value"]
    retraction = new_value is None or new_value == {"state": "retracted"}
    if retraction:
        if not _RETRACT.search(raw):
            raise ContractError("ACCESS_DENIED", "retraction_not_authorized")
        if _NO_FAST_PATH.search(raw) or RELATIVE_SCOPE.search(raw):
            raise ContractError("ACCESS_DENIED", "conditional_retraction_not_authorized")
    elif head.payload["kind"] == "observation" and new_value == {"confirmed": True}:
        if not is_confirmation(raw):
            raise ContractError("ACCESS_DENIED", "confirmation_not_authorized")
    elif not _CORRECTION.search(raw):
        raise ContractError("ACCESS_DENIED", "correction_not_authorized")
    if not _names_target(raw, head, first_person_target):
        raise ContractError("ACCESS_DENIED", "target_not_bound")
    return _Authority(source, raw, principal_matches, first_person_target, retraction)


def _revised_payload(head, request, retraction: bool):
    """The claim's payload with the request's new value, conditions and start."""
    new_value = request["new_value"]
    updated = deepcopy(head.payload)
    if isinstance(new_value, str):
        updated["value_text"] = new_value
    elif not retraction:
        if type(new_value) is not dict or set(new_value) - {
            "value_text",
            "valid_to",
            "procedure",
            "intention",
            "alias",
        }:
            raise ContractError("INPUT_INVALID", "new_value")
        updated.update(deepcopy(new_value))
    updated["conditions"] = request["conditions"]
    updated["valid_from"] = request["valid_from"]
    updated["statement_kind"] = "assertion"
    return updated


def _revision_proof(head, updated, authority: _Authority) -> str:
    """The passage of the person's message that proves the revision.

    Explicit revisions bind their spans to the authorizing current utterance.
    They do not silently reuse an old quotation as permission for a new action.
    """
    raw = authority.raw
    anchor = (
        next(
            (
                marker
                for marker in (head.ref, head.payload["subject"], head.payload["value_text"])
                if bound_literal(raw, marker)
            ),
            "",
        )
        if authority.retraction
        else updated["value_text"]
    )
    proof = evidence_context(raw, anchor) if anchor else ""
    if not proof or proof not in raw or not _names_target(proof, head, authority.first_person_target):
        raise ContractError("DERIVATION_INVALID", "revision_proof_ambiguous")
    if not (_RETRACT.search(proof) if authority.retraction else _CORRECTION.search(proof)):
        raise ContractError("ACCESS_DENIED", "revision_not_bound_to_assertion")
    if len(proof) > 4096:
        raise ContractError("INPUT_INVALID", "explicit_revision_quote_budget")
    return proof


#: What a correction refused because its value is a denial that is no value of its slot can do instead.
_DENIAL_REVISION_HINT = "give the value that holds instead, or withdraw the claim with new_value null"


def _revision_qualification(tx, updated, proof: str, authority: _Authority, held, versions) -> Qualification:
    """The revised claim's qualification: a retraction is the person's report; a correction must qualify active and
    be a value of its slot, given ``held``, the value the slot holds: a denial the denial rule keeps a proposal
    (``denial_verdict``) is none."""
    roots = tx.claims.roots(evidence_refs(updated))
    roots = tuple(replace(root, content=evidence_context(root.content, proof)) for root in roots)
    if not all(grounded_time(updated[field], roots) for field in ("valid_from", "valid_to")):
        raise ContractError("DERIVATION_INVALID", "time_not_grounded")
    if authority.retraction:
        return Qualification("retracted", "direct_report", "explicit_retraction")
    if updated["value_text"] not in authority.raw:
        raise ContractError("DERIVATION_INVALID", "new_value_not_supported")
    qualification = qualify(
        updated,
        roots,
        project_id=tx.context.project_id,
        explicit_attribute_correction=bool(_CORRECTION.search(proof)),
        _subject_bound=authority.principal_matches,
    )
    # An explicit, scoped attribute correction may omit the old predicate
    # while naming the subject/old value and replacement literally.
    # The exception is applied inside qualification so it cannot skip
    # polarity, conditions, source identity or temporal checks.
    if qualification.state != "active":
        raise ContractError("DERIVATION_INVALID", qualification.reason)
    denial_reason, _ends_held = denial_verdict(updated, held, roots, versions)
    if denial_reason is not None:
        raise ContractError("DERIVATION_INVALID", denial_reason, hint=_DENIAL_REVISION_HINT)
    return qualification


def _record_revision(tx, clock, head, updated, qualification, request, authority: _Authority) -> Mutation:
    """The revision written: nothing for a duplicate, a claim of its own when the conditions changed, else the
    claim's next version."""
    replaces_outcome = head.reason == VERIFIED_TURN_REASON and qualification.basis == "direct_report"
    if not replaces_outcome and same_assertion(head.payload, updated) and head.state == qualification.state:
        return Mutation(head.ref, head.revision, "duplicate", head.state)
    same_conditions = sorted(set(head.payload["conditions"])) == sorted(set(updated["conditions"]))
    if not same_conditions:
        if authority.retraction:
            raise ContractError("INPUT_INVALID", "retraction_conditions")
        now = clock.utc_now()
        mutation = apply_claim(tx, updated, head.scope_id, now, _subject_bound=authority.principal_matches)
        register_applied_candidate(tx, mutation, now)
        tx.claims.resolve_updates(mutation.ref, resolved_at=now)
        return mutation
    now = clock.utc_now()
    separate_member = (
        updated["kind"] == "fact"
        and member_predicate(updated["predicate"]) is not None
        and claim_slot(head.scope_id, head.project_id, head.branch_id, updated)
        != claim_slot(head.scope_id, head.project_id, head.branch_id, head.payload)
    )
    previous = head
    if separate_member:
        previous = next(
            (v for v in _slot_history(tx, head.scope_id, updated) if v.revision == v.current_revision), None
        )
    saved = tx.claims.append(
        head.scope_id,
        updated,
        qualification,
        recorded_at=now,
        previous=previous,
        expected_revision=request["expected_revision"] if not separate_member else None,
    )
    if separate_member:
        _retire_member(tx, head, saved, now)
    else:
        _mark_replaced_version(tx, head, saved, now, transition=updated["kind"] == "fact")
    mutation = Mutation(saved.ref, saved.revision, "retracted" if authority.retraction else "revised", saved.state)
    register_applied_candidate(tx, mutation, now)
    # The ambiguity this claim was a candidate for has now been answered by an
    # authorized revision of it.  Without this, ``unresolved_updates`` would only
    # ever grow: nothing else writes ``resolved``.
    tx.claims.resolve_updates(mutation.ref, resolved_at=now)
    return mutation


def _revise_in_transaction(tx, clock, request) -> Mutation:
    head = _revision_head(tx, request)
    authority = _revision_authority(tx, head, request)
    changes = request["new_value"]
    if head.payload["kind"] == "observation":
        saved = revise_observation(tx, clock, head, changes, authority.source)
        return Mutation(
            saved.ref, saved.revision, "retracted" if saved.state == "retracted" else "revised", saved.state
        )
    if isinstance(changes, dict) and changes and set(changes) <= {"importance", "pinned"}:
        from .importance import require_importance_statement, set_importance

        require_importance_statement(authority.raw, changes)
        set_importance(tx, head, **changes)
        return Mutation(head.ref, head.revision, "revised", head.state)
    updated = _revised_payload(head, request, authority.retraction)
    proof = _revision_proof(head, updated, authority)
    source = authority.source
    updated["evidence_spans"] = [dict(source_ref=source.ref, source_revision=source.revision, quote=proof)]
    if "intention" in updated:
        updated["intention"]["state_evidence_refs"] = [f"{source.ref}@{source.revision}"]
    result = dict(
        protocol_version="1.1",
        source_refs=list(request["source_evidence_refs"]),
        claim_proposals=[updated],
        resume_proposals=[],
        reference_proposals=[],
    )
    validate_claims(tx, result, head.scope_id)
    history = tx.claims.slot(head.scope_id, updated)
    held = select_effective(history, clock.utc_now()) if history else None
    qualification = _revision_qualification(tx, updated, proof, authority, held, history)
    return _record_revision(tx, clock, head, updated, qualification, request, authority)


def revise(
    storage, clock, context: TrustedContext, value, *, request_id: str | None = None, remaining_seconds: float = 1.0
) -> MutationReceipt:
    """Apply a model revision inside the storage writer's transaction."""
    request = validate_model_request("revise_request", value, context)
    with storage.write(context, remaining_seconds=remaining_seconds) as tx:
        from .entry_control import capture_refusal

        tx.claims.require_request_message()
        if reason := capture_refusal(tx, context):
            raise ContractError("ACCESS_DENIED", reason)
        receipts = ModelRevisionReceipts(tx, clock, request, request_id) if request_id is not None else None
        if receipts is not None and (row := receipts.replay()) is not None:
            return MutationReceipt(
                (Mutation(row["result_ref"], row["result_revision"], row["disposition"], row["state"]),),
                row["memory_epoch"],
            )
        item = _revise_in_transaction(tx, clock, request)
        epoch = tx.status().memory_epoch
        if receipts is not None:
            receipts.record(item, epoch)
    return MutationReceipt((item,), epoch)


def revise_from_management(tx, clock, request, source) -> Mutation:
    """Apply an owner's literal correction using its distinct management source.

    Only the local management capability calls this entry. Its source is a
    host-generated management record, never a fabricated conversation message.
    Version writes, candidate resolution and indexing use ordinary revision
    storage; existing evidence remains on the earlier claim versions.
    """
    head = _revision_head(tx, request)
    if request["conditions"] != head.payload["conditions"]:
        raise ContractError("INPUT_INVALID", "management_conditions")
    if head.payload["kind"] == "observation":
        saved = revise_observation(tx, clock, head, request["new_value"], source)
        return Mutation(
            saved.ref, saved.revision, "retracted" if saved.state == "retracted" else "revised", saved.state
        )
    retraction = request["new_value"] is None
    updated = _revised_payload(head, request, retraction)
    updated["evidence_spans"] = [
        dict(source_ref=source.ref, source_revision=source.revision, quote=source.event["content"])
    ]
    if "intention" in updated:
        updated["intention"]["state_evidence_refs"] = [f"{source.ref}@{source.revision}"]
    validate_claims(
        tx,
        dict(
            protocol_version="1.1",
            source_refs=[f"{source.ref}@{source.revision}"],
            claim_proposals=[updated],
            resume_proposals=[],
            reference_proposals=[],
        ),
        head.scope_id,
    )
    qualification = Qualification("retracted" if retraction else "active", "direct_report", "local_user_management")
    authority = _Authority(source, source.event["content"], True, False, retraction)
    return _record_revision(tx, clock, head, updated, qualification, request, authority)


#: A value said as one word: letters, digits, CJK and the marks identifiers carry ("#ops-pager", "@owner", "v3.1").
_WORD_VALUE = r"[#@]?[\w./+-]{1,120}"
#: Where such a word ends: a space, a clause's punctuation, a full stop before a space or the end, or the end.
_WORD_END = r"(?=[\s。！？；，,;!?]|\.(?:\s|$)|$)"
#: The value a replacement names: the rest of its clause, spaces included, without a closing particle ("改成 90 天了"
#: names "90 天", "switch to Jenkins for CI" names "Jenkins for CI").
_CLAUSE_VALUE = (
    r"([^\s。！？；，,;!?][^。！？；，,;!?\n]{0,119}?)\s*(?:了|啦|吧|呢)?(?=[。！？；，,;!?\n]|\.(?:\s|$)|$)"
)
_EXPLICIT_REPLACEMENT = re.compile(
    r"(?:改为|改成|改用|换成|换为|调整为|调整成|替换为|更换为|\b(?:change|switch)\s+to\b)[\s:：]*" + _CLAUSE_VALUE, re.I
)
#: The looser words that put a value in place too: "用 X", "是 X".
_LOOSE_REPLACEMENT = re.compile(rf"(?:用|是)\s*({_WORD_VALUE}){_WORD_END}")
#: A value the fast path applies as it is said: one word (an identifier, a #mark or an @name, or CJK text alone) or
#: a number with its unit ("90 天", "2 GB", "30 分钟").  Anything longer may hold more than the value ("Jenkins 来跑
#: CI"), and is left for the person or the worker to settle.
_UNAMBIGUOUS_VALUE = re.compile(
    r"[#@]?(?:[^\W\u3400-\u9fff]|[./+-])+|[\u3400-\u9fff]+"
    r"|\d+(?:\.\d+)?\s*(?:%|[^\W\d_\u3400-\u9fff]{1,8}|[\u3400-\u9fff]{1,3})"
)


def _may_correct(source, raw: str) -> bool:
    """Whether a message can correct a claim: complete, typed by a person, not quoted or reported, and worded as a
    correction, a retraction or an ambiguous change."""
    if source.event["origin"] != "human_direct" or source.capture_gaps or source.event["capture_state"] != "complete":
        return False
    if _reported(raw):
        return False
    return bool(_CORRECTION.search(raw) or _RETRACT.search(raw) or _AMBIGUOUS.search(raw))


def _correction_refs(tx, source, raw: str):
    """The claims a correction may be about: those it names in its scope, and the person's own when they speak of
    themselves; with nothing named, the scope's list as context only (fallback).  Also the person's ref and
    whether they speak of themselves."""
    refs = tx.claims.correction_refs(raw, source.scope_id)
    principal_ref = _source_principal_ref(source)
    self_reference = principal_ref is not None and first_person_reference(raw)
    if self_reference:
        refs = tuple(dict.fromkeys((*refs, *tx.claims.list_refs(subject=principal_ref))))
    fallback = False
    if not refs and _AMBIGUOUS.search(raw):
        # Keep the previous bounded disambiguation context, without selecting
        # any of its candidates as an authorized target.
        refs = tx.claims.list_refs()
        fallback = True
    return refs, principal_ref, self_reference, fallback


def _correction_targets(tx, source, raw: str):
    """The current claims a correction may be about, those among them it names, and whether the scope's list only
    stands in as context because it named none."""
    refs, principal_ref, self_reference, fallback_context = _correction_refs(tx, source, raw)
    heads = [next(v for v in tx.claims.versions(ref) if v.revision == v.current_revision) for ref in refs]
    heads = [
        v
        for v in heads
        if v.scope_id == source.scope_id
        and (v.project_id, v.branch_id) == (source.project_id, source.branch_id)
        and v.state in {"active", "disputed"}
    ]
    matches = [
        v
        for v in heads
        if any(bound_literal(raw, s) for s in (v.ref, v.payload["subject"], v.payload["value_text"]))
        or (self_reference and v.payload["subject"] == principal_ref)
    ]
    exact = [v for v in matches if bound_literal(raw, v.ref) or bound_literal(raw, v.payload["predicate"])]
    return heads, exact or matches, fallback_context


def _replacement_words(raw: str, matches) -> tuple[list[str], list[str]]:
    """The words a message puts in a value's place, and the explicit replacements among them; with one claim matched,
    "replace OLD with NEW" counts as both.  A sentence-final ASCII full stop is punctuation, not part of the value."""
    replacements = _EXPLICIT_REPLACEMENT.findall(raw)
    tokens = [*replacements, *_LOOSE_REPLACEMENT.findall(raw)]
    if len(matches) == 1:
        old = re.escape(matches[0].payload["value_text"])
        english = re.findall(r"(?i:\breplace)\s+" + old + r"\s+(?i:with)\s+" + _CLAUSE_VALUE, raw)
        tokens.extend(english)
        replacements.extend(english)
    return [token.rstrip(".") for token in tokens], [token.rstrip(".") for token in replacements]


def _plain_correction(raw: str, matches, tokens, replacements, new_value) -> bool:
    """Whether the message corrects or retracts one claim plainly enough to apply at once: one claim, at most one
    explicit replacement, a value or a retraction, the value unambiguous (``_UNAMBIGUOUS_VALUE``), nothing limited to
    a time or relative to the moment, and asserted (``_not_asserted``)."""
    return (
        len(matches) == 1
        and len(replacements) <= 1
        and bool(tokens or _RETRACT.search(raw))
        and (new_value is None or _UNAMBIGUOUS_VALUE.fullmatch(new_value) is not None)
        and not (_NO_FAST_PATH.search(raw) or RELATIVE_SCOPE.search(raw) or _not_asserted(raw))
    )


def capture_correction(tx, source, clock) -> Mutation | None:
    """Bounded model-free explicit target path. Ambiguity preserves the raw update."""
    raw = source.event["content"]
    if not _may_correct(source, raw):
        return None
    heads, matches, fallback_context = _correction_targets(tx, source, raw)
    tokens, replacements = _replacement_words(raw, matches)
    # An explicit replacement ("改成 X") names the value; a looser word ("是", "用") can stand inside another word
    # ("还是改成 X" yields "改成").
    replacement = replacements[-1] if replacements else None
    new_value = replacement if _RETRACT.search(raw) else (replacement or (tokens[-1] if tokens else None))
    if not fallback_context and _plain_correction(raw, matches, tokens, replacements, new_value):
        target = matches[0]
        source_time = canonical_time(source.event["occurred_at"])
        target_time = canonical_time(target.valid_from)
        if source_time is not None and target_time is not None and source_time < target_time:
            tx.claims.unresolved(source.ref, source.revision, (target.ref,), recorded_at=clock.utc_now())
            return None
        request = dict(
            protocol_version="1.1",
            target_ref=target.ref,
            expected_revision=target.current_revision,
            new_value=new_value,
            conditions=target.payload["conditions"],
            source_evidence_refs=[f"{source.ref}@{source.revision}"],
            valid_from=source.event["occurred_at"],
        )
        try:
            with tx.savepoint():
                return _revise_in_transaction(tx, clock, request)
        except ContractError:
            # Rejected semantics do not discard the user's captured occurrence.
            pass
    candidates = tuple(v.ref for v in (matches or heads))
    # With no claim to place it against there is no ambiguity to keep: a row naming none could never be closed
    # (``resolve_updates`` needs one of its candidates revised), and each such row would be handed to every read for
    # good.  The message itself is stored and consolidated as any other.
    if candidates:
        tx.claims.unresolved(source.ref, source.revision, candidates, recorded_at=clock.utc_now())
    return None


def capture_confirmation(tx, source, clock) -> Mutation | None:
    """Promote one proposal a person explicitly adopted.  Model-free.

    The gates exist to stop the *model* asserting what the evidence does not
    support.  A person reading a proposal and keeping it is not that, and is
    the highest authority this system has -- so this does not re-run any gate,
    it records who vouched for the claim.

    Everything that makes it safe is in the targeting: the text must literally
    name the claim, and it must name exactly one.  A bare "记住" resolves to
    nothing and is recorded as unresolved rather than guessed at.  So is a
    denial the denial rule keeps a proposal (``denial_verdict``): adopted or
    not, it is no value of its slot.
    """
    raw = source.event["content"]
    if source.event["origin"] != "human_direct" or source.capture_gaps or source.event["capture_state"] != "complete":
        return None
    if not is_confirmation(raw):
        return None
    refs = tx.claims.proposed_refs(raw, source.scope_id)
    heads = [next((v for v in tx.claims.versions(ref) if v.revision == v.current_revision), None) for ref in refs]
    heads = [
        v
        for v in heads
        if v is not None
        and v.state == "proposed"
        and v.reason not in REVIEW_REASONS
        and v.payload["kind"] != "observation"
        and v.scope_id == source.scope_id
        and (v.project_id, v.branch_id) == (source.project_id, source.branch_id)
    ]
    matches = confirmation_targets(raw, heads, bound_literal=bound_literal)
    if len(matches) != 1:
        if heads:
            tx.claims.unresolved(source.ref, source.revision, tuple(v.ref for v in heads), recorded_at=clock.utc_now())
        return None
    target = matches[0]
    versions = tx.claims.versions(target.ref)
    held = select_effective(versions, clock.utc_now())
    if denial_verdict(target.payload, held, tx.claims.roots(evidence_refs(target.payload)), versions)[0] is not None:
        tx.claims.unresolved(source.ref, source.revision, (target.ref,), recorded_at=clock.utc_now())
        return None
    payload = deepcopy(target.payload)
    spans: list[EvidenceSpan] = list(payload.get("evidence_spans") or ())
    # The confirmation is itself evidence: it is the record of who vouched.
    spans.append({"source_ref": source.ref, "source_revision": source.revision, "quote": raw[:2000]})
    payload["evidence_spans"] = spans
    try:
        with tx.savepoint():
            saved = tx.claims.append(
                target.scope_id,
                payload,
                Qualification("active", "direct_report", CONFIRMED_REASON),
                recorded_at=clock.utc_now(),
                previous=target,
                advance_head=True,
            )
    except ContractError:
        tx.claims.unresolved(source.ref, source.revision, (target.ref,), recorded_at=clock.utc_now())
        return None
    return Mutation(saved.ref, saved.revision, "inserted", saved.state)


def current_claim(
    storage, clock, context: TrustedContext, ref: str, *, as_of: str | None = None, known_at: str | None = None
) -> ClaimVersion | None:
    with storage.read(context) as tx:
        version = select_effective(
            tx.claims.versions(ref), as_of or clock.utc_now(), as_of=as_of is not None, known_at=known_at
        )
        return version if version is None or reflection_live(tx, version) else None
