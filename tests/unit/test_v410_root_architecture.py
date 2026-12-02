"""Regression contracts over synthetic conversations and SQLite-backed claims."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest
from scope_recall.contracts import ContractError, TrustedSourcePrincipal
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.claims import Qualification, RootEvidence, evidence_refs, qualify
from scope_recall.core.consolidate import accept_consolidation
from scope_recall.core.entity_queries import resolved_query
from scope_recall.core.entity_resolution import publish_entity_merge
from scope_recall.core.evidence_support import SupportVerdict
from scope_recall.core.recall import RetrievalPipeline
from scope_recall.core.retrieval import CandidateRef, SearchContext

from tests.contract.test_recall_selection import restatement_assistant, restatement_store
from tests.v11_support import context, recall_request, source_event

SCOPE = "TEST-scope"
HOST = "demo-bwh-usca9"
OLD_IP = "198.51.100.20"
NEW_IP = "198.51.100.187"
ANSWER = f"已核实：搬瓦工测试机（{HOST}）位于洛杉矶机房，当前公网 IP 为 {NEW_IP}。"


class _Clock:
    """Keep the synthetic turns old enough to have ended; use real elapsed deadlines."""

    @staticmethod
    def utc_now():
        return "2025-05-10T12:00:00Z"

    monotonic = staticmethod(time.monotonic)


def _open_store(tmp_path, **ports):
    """Initialize a disposable store with no vector or consolidation provider."""
    ctx = replace(
        context(tmp_path / "TEST-root-architecture"),
        project_id="TEST-project",
        branch_id="TEST-main",
        source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"),
    )
    core = MemoryCore(CoreConfig(ctx.binding), clock=_Clock(), **ports)
    core.initialize()
    assert isinstance(core.recall_pipeline, RetrievalPipeline)
    return core, ctx


@pytest.fixture
def app(tmp_path):
    """Isolate each test's source rows, claim versions, and recall indices."""
    return _open_store(tmp_path)


def _say(core, ctx, key, content, *, assistant=False, day=1, second=0):
    """Capture a complete message and read back its exact stored revision."""
    origin, role = ("assistant_visible", "assistant") if assistant else ("human_direct", "user")
    when = f"2025-05-{day:02d}T12:00:{second:02d}Z"
    event = source_event(
        source_event_key=f"{ctx.session_id}/{key}",
        content=content,
        origin=origin,
        role=role,
        occurred_at=when,
        recorded_at=when,
    )
    actor = replace(ctx, actor_origin=origin, source_principal=None) if assistant else ctx
    saved = core.record_event(actor, event, scope_id=SCOPE, remaining_seconds=10)
    assert saved.durability == "persisted"
    source = core.source(ctx, saved.event_refs[0].ref, 1)
    assert source is not None and source.event["origin"] == origin
    return source


def _packet(core, ctx, query):
    """Run automatic recall in a separate reader session through the public entry point."""
    reader = replace(ctx, session_id="TEST-reader")
    return core.recall_packet(
        reader, recall_request(query=query, mode="auto"), deadline_seconds=10, background_without_evidence=False
    )


def _candidate(source):
    return CandidateRef("event", source.ref, source.revision, "lexical", rank=1)


@pytest.fixture
def historical_turns(app):
    """Capture four unanswered requests and one older answered request in distinct sessions."""
    core, ctx = app
    commands = (
        "你去我搬瓦工测试机，帮我找下他地址",
        "你能登进搬瓦工测试机试下吗",
        "帮我查下搬瓦工测试机状态",
        "搬瓦工测试机的地址给我查一下",
        "去定位一下搬瓦工那台机器的机房",
    )
    sessions = [replace(ctx, session_id=f"TEST-history-{day}") for day in range(1, 6)]
    openings = [
        _say(core, session, "ask", command, day=day)
        for day, (session, command) in enumerate(zip(sessions, commands, strict=True), start=1)
    ]
    answer = _say(core, sessions[0], "answer", ANSWER, assistant=True, second=12)
    return answer, openings[1:]


@pytest.mark.parametrize(
    "query",
    [
        pytest.param("我的搬瓦工测试机在哪", id="direct-question"),
        pytest.param("搬瓦工那台机器有不有记录", id="dialect"),
        pytest.param("难道搬瓦工测试机不是在洛杉矶吗", id="rhetorical-question"),
        pytest.param("给我看看搬瓦工测试机的信息", id="imperative"),
        pytest.param("搬瓦工测试机 地址", id="noun-phrase"),
        pytest.param("check 一下搬瓦工测试机 where is it", id="mixed-languages"),
    ],
)
def test_automatic_recall_returns_the_verified_answer_before_unanswered_commands(app, historical_turns, query):
    """Recent requests about the same machine cannot crowd out its older verified answer."""
    core, ctx = app
    answer, commands = historical_turns
    packet = _packet(core, ctx, query)
    positions = {item["ref"]: index for index, item in enumerate(packet["items"])}
    assert answer.ref in positions, packet
    rank = positions[answer.ref]
    item = packet["items"][rank]
    assert (item["revision"], item["origin"]) == (answer.revision, "assistant_visible")
    assert "洛杉矶" in item["content"] and NEW_IP in item["content"]
    unanswered_refs = {command.ref for command in commands}
    outranking_commands = [item["content"] for item in packet["items"][:rank] if item["ref"] in unanswered_refs]
    assert not outranking_commands


def test_relevance_calibration_preserves_higher_answer_score(app, historical_turns):
    """Equal session proximity leaves the answer ahead of each raw-scored command."""
    from scope_recall.core.recall import _calibrated_relevance

    core, ctx = app
    answer, commands = historical_turns
    search = SearchContext.from_request(
        recall_request(query="搬瓦工测试机地址"),
        replace(ctx, session_id="TEST-reader"),
        now=core.clock.utc_now(),
        deadline=core.clock.monotonic() + 10,
    )
    reader = core.recall_pipeline.storage_reader
    with core.storage.read(search.trusted_context) as tx:
        hydrated = [reader.hydrate(tx, _candidate(source), search) for source in (answer, *commands)]
    assert all(obj is not None for obj in hydrated)
    answer_obj, *command_objects = hydrated
    assert answer_obj.origin == "assistant_visible" and all(obj.origin == "human_direct" for obj in command_objects)
    answer_score = _calibrated_relevance(0.99, answer_obj, same_session=False)
    assert all(answer_score > _calibrated_relevance(0.97, obj, same_session=False) for obj in command_objects)


def test_a_new_user_request_owns_its_own_reply(app):
    """An intervening user message splits two topics even when they are sent seconds apart."""
    core, ctx = app
    first = _say(core, ctx, "machine", "查下搬瓦工测试机地址")
    second = _say(core, ctx, "gateway", "顺便看下星河网关在不在", second=2)
    reply = _say(core, ctx, "gateway-reply", "星河网关正常运行中", assistant=True, second=4)

    reader = core.recall_pipeline.storage_reader
    now = core.clock.utc_now()
    with core.storage.read(ctx) as tx:
        resolved = reader.turn_resolution_reply(tx, _candidate(second), now=now)
        assert resolved is not None and resolved.ref == reply.ref
        assert reader.turn_resolution_reply(tx, _candidate(first), now=now) is None
    packet = _packet(core, ctx, "搬瓦工测试机地址")
    assert reply.ref not in {item["ref"] for item in packet["items"]}, packet


def test_an_acknowledgment_alone_does_not_answer_a_request(app):
    """A completed capture of an acknowledgment still supplies no answer to the address query."""
    core, ctx = app
    _say(core, ctx, "ask", "查下搬瓦工测试机")
    ack = _say(core, ctx, "ack", "好的，我去查", assistant=True, second=3)

    packet = _packet(core, ctx, "查下搬瓦工测试机")
    assert packet["answerability"] != "supported", packet
    assert not packet["items"] or packet["items"][0]["ref"] != ack.ref, packet


def test_long_reply_gatekeeper_view_contains_question_and_distant_hit(tmp_path):
    """Budget the paired question and the best answer excerpt together in the real ranker's input."""
    from scope_recall.core.recall_gatekeeper import GatekeeperVerdict

    class RecordingGatekeeper:
        """Return every admitted candidate and retain the ranking views for assertions."""

        def __init__(self):
            self.candidates = []

        def evaluate(self, request, *, remaining_seconds):
            self.candidates.extend(request.candidates)
            return GatekeeperVerdict("local_onnx", tuple(item.key for item in request.candidates))

    gatekeeper = RecordingGatekeeper()
    core, ctx = _open_store(tmp_path, gatekeeper=gatekeeper)
    question = "请核对搬瓦工测试机的公网地址。"
    hit = f"搬瓦工测试机位于洛杉矶机房，公网 IP 为 {NEW_IP}。"
    body = "核实记录如下。".ljust(1700, "附") + hit
    body = body.ljust(3500, "录")
    _say(core, ctx, "long-ask", question)
    answer = _say(core, ctx, "long-answer", body, assistant=True, second=5)
    assert len(answer.event["content"]) == 3500

    _packet(core, ctx, f"搬瓦工测试机 洛杉矶 {NEW_IP}")
    views = [item.text_view for item in gatekeeper.candidates if item.key == _candidate(answer).key]
    assert views, "the stored paired answer must reach the gatekeeper"
    for view in views:
        assert len(view) <= 480
        assert question in view
        assert "洛杉矶" in view and NEW_IP in view


def _proposal(source, subject, predicate, value, *, kind="fact", positioned=False):
    """Build a claim proposal citing the exact stored message."""
    quote = source.event["content"]
    span = dict(source_ref=source.ref, source_revision=source.revision, quote=quote)
    if positioned:
        span.update(start=0, end=len(quote))
    return dict(
        kind=kind,
        subject=subject,
        predicate=predicate,
        value_text=value,
        statement_kind="assertion",
        conditions=[],
        valid_from=None,
        valid_to=None,
        evidence_spans=[span],
    )


def _consolidate(core, ctx, proposal, *sources):
    """Submit one model proposal through the ordinary SQLite publication path."""
    return accept_consolidation(
        core.storage,
        core.clock,
        ctx,
        dict(
            protocol_version="1.1",
            source_refs=[f"{source.ref}@{source.revision}" for source in sources],
            claim_proposals=[proposal],
            resume_proposals=[],
            reference_proposals=[],
        ),
        scope_id=SCOPE,
        remaining_seconds=10,
    )


@pytest.mark.parametrize(
    "kind, subject, predicate, value, text, reason",
    [
        pytest.param(
            "fact",
            "搬瓦工测试机",
            "机房",
            "圣何塞",
            "搬瓦工测试机可能是在圣何塞机房，我先查一下。",
            None,
            id="assistant-speculation",
        ),
        pytest.param(
            "preference", "测试站", "偏好", "蓝色", "测试站偏好蓝色。", "requires_human_source", id="preference"
        ),
        pytest.param(
            "constraint", "测试站", "要求", "稳定运行", "测试站要求稳定运行。", "requires_human_source", id="constraint"
        ),
        pytest.param(
            "decision", "测试站", "采用", "蓝色", "测试站决定采用蓝色。", "requires_human_source", id="decision"
        ),
        pytest.param("fact", "current_user", "居住地", "东京", "用户目前居住在东京。", None, id="user-attribute"),
    ],
)
def test_assistant_evidence_cannot_promote_speculation_or_human_only_claims(
    app, kind, subject, predicate, value, text, reason
):
    """Qualify each proposal against its complete, assistant-authored SQLite root."""
    core, ctx = app
    source = _say(core, ctx, "assistant-claim", text, assistant=True)
    proposal = _proposal(source, subject, predicate, value, kind=kind)
    # Supply the stored message itself so this checks qualification even when lineage omits assistant messages.
    root = RootEvidence(
        ref=source.ref,
        revision=source.revision,
        origin=source.event["origin"],
        original_origin=None,
        content=source.event["content"],
        occurred_at=source.event["occurred_at"],
        capture_state=source.event["capture_state"],
        session_id=source.session_id,
        capture_gaps=source.capture_gaps,
    )
    qualification = qualify(proposal, (root,), project_id=ctx.project_id)
    assert qualification.state == "proposed", qualification
    if reason is not None:
        assert qualification.reason == reason


def _active_fact(core, ctx, source, subject, predicate, value):
    """Publish a grounded fact and verify it is the effective version read from SQLite."""
    result = _consolidate(core, ctx, _proposal(source, subject, predicate, value), source)
    (saved,) = result.items
    assert saved.state == "active", result
    current = core.current_claim(ctx, saved.ref)
    assert current is not None and current.state == "active" and current.revision == saved.revision
    assert current.payload["value_text"] == value
    return current


def test_human_correction_outranks_an_active_assistant_fact_at_equal_source_time(app):
    """Authenticated human evidence changes the head even without a later source timestamp."""
    core, ctx = app
    checked = _say(core, ctx, "verified", f"已核实：{HOST} 机房在洛杉矶。", assistant=True)
    # Seed an already-published head to exercise correction of existing SQLite data.
    with core.storage.write(ctx) as tx:
        original = tx.claims.append(
            SCOPE,
            _proposal(checked, HOST, "机房在", "洛杉矶"),
            Qualification("active", "observed", "observation_at_source_time"),
            recorded_at=core.clock.utc_now(),
        )
    assert core.current_claim(ctx, original.ref) == original
    corrected = _say(core, ctx, "corrected", f"更正：{HOST} 机房在东京。")
    assert checked.event["occurred_at"] == corrected.event["occurred_at"]
    current = _active_fact(core, ctx, corrected, HOST, "机房在", "东京")

    assert current.ref == original.ref and current.revision > original.revision
    assert current.basis == "direct_report"
    assert evidence_refs(current.payload) == (f"{corrected.ref}@{corrected.revision}",)


def test_new_ip_supersedes_the_old_value_in_the_same_slot(app):
    """A later address replaces the current value while preserving its historical version."""
    core, ctx = app
    old_source = _say(core, ctx, "old-ip", f"{HOST} IP {OLD_IP}.")
    old = _active_fact(core, ctx, old_source, HOST, "IP", OLD_IP)
    new_source = _say(core, ctx, "new-ip", f"{HOST} IP {NEW_IP}.", day=2)
    new = _active_fact(core, ctx, new_source, HOST, "IP", NEW_IP)

    assert new.ref == old.ref and new.revision > old.revision
    history = {version.revision: version for version in core.claim_history(ctx, new.ref)}
    assert history[old.revision].state == "superseded"
    assert history[old.revision].payload["value_text"] == OLD_IP
    assert history[new.revision].state == "active"


def test_ownership_of_multiple_assets_survives_later_publication(app):
    """Two affirmative facts with the same owner and relation describe separate assets."""
    core, ctx = app
    owner = "测试项目"
    first_source = _say(core, ctx, "first-asset", f"{owner} 拥有 搬瓦工测试机。")
    first = _active_fact(core, ctx, first_source, owner, "拥有", "搬瓦工测试机")
    second_source = _say(core, ctx, "second-asset", f"{owner} 拥有 腾讯云测试机。", day=2)
    second = _active_fact(core, ctx, second_source, owner, "拥有", "腾讯云测试机")

    assert first.ref != second.ref
    for original in (first, second):
        current = core.current_claim(ctx, original.ref)
        assert current is not None and current.state == "active"
        assert current.payload["value_text"] == original.payload["value_text"]


def test_consolidation_trims_enumeration_from_value_and_preserves_quote(app):
    """An extraction that reaches the next list marker keeps the original evidence intact."""
    core, ctx = app
    text = "首先，小热是一个女孩子，第2个，测试站需要稳定运行"
    source = _say(core, ctx, "enumeration", text)
    proposal = _proposal(source, "小热", "是", "一个女孩子，第2个")
    (saved,) = _consolidate(core, ctx, proposal, source).items

    with core.storage.read(ctx) as tx:
        version = tx.claims.version(saved.ref, saved.revision)
    assert version is not None and version.payload["value_text"] == "一个女孩子"
    assert version.payload["evidence_spans"][0]["quote"] == text


@pytest.mark.parametrize(
    "predicate, source_value, unsupported_value",
    [("IP", "198.51.100.10", "198.51.100.99"), ("端口", "8080", "80")],
    ids=["other-declared-source", "numeric-substring"],
)
def test_hard_literal_must_be_whole_and_present_in_the_cited_source(app, predicate, source_value, unsupported_value):
    """Located evidence still has to ground the whole literal in the proposal's own source."""
    core, ctx = app
    cited = _say(core, ctx, "machine-a", f"机器A {predicate} {source_value}")
    other = _say(core, ctx, "machine-b", "机器B IP 198.51.100.99，端口 80")
    valid = _proposal(cited, "机器A", predicate, source_value, positioned=True)
    (original,) = _consolidate(core, ctx, valid, cited, other).items
    proposal = _proposal(cited, "机器A", predicate, unsupported_value, positioned=True)

    with pytest.raises(ContractError) as error:
        _consolidate(core, ctx, proposal, cited, other)
    assert error.value.code == "DERIVATION_INVALID"
    (stored,) = core.claim_history(ctx, original.ref)
    assert stored.revision == original.revision and stored.payload["value_text"] == source_value


def _merge(core, ctx, source, target):
    """Submit a supported same-entity judgement through the real publication transaction."""
    judgement = SupportVerdict("", "supported", target.ref, target.revision, "duplicate")
    with core.storage.write(ctx) as tx:
        return publish_entity_merge(tx, source, target, judgement, now=core.clock.utc_now())


def test_published_equivalent_machine_names_resolve_to_the_same_entity(app):
    """Human-sourced facts can publish an alias whose presence affects a later lookup."""
    core, ctx = app
    label = "搬瓦工测试机"
    named = _say(core, ctx, "label", f"{label} IP {NEW_IP}。{label} 的主机名是 {HOST}。")
    technical = _say(core, ctx, "hostname", f"{HOST} IP {NEW_IP}.")
    source = _active_fact(core, ctx, named, label, "IP", NEW_IP)
    target = _active_fact(core, ctx, technical, HOST, "IP", NEW_IP)
    alias = _merge(core, ctx, source, target)

    assert alias is not None and alias.state == "active"
    assert alias.payload["alias"]["target_ref"] == target.ref
    with core.storage.read(ctx) as tx:
        now = core.clock.utc_now()
        assert resolved_query(tx, f"{label} 的 IP", now) == f"{HOST} 的 IP"
        assert resolved_query(tx, f"{HOST} 的 IP", now) == f"{HOST} 的 IP"


def test_conflicting_numbered_entities_cannot_publish_an_alias(app):
    """A supported model verdict cannot merge two otherwise eligible numbered hosts."""
    core, ctx = app
    first = _say(core, ctx, "node-1", "node-1 category server.")
    second = _say(core, ctx, "node-2", "node-2 category server.")
    source = _active_fact(core, ctx, first, "node-1", "category", "server")
    target = _active_fact(core, ctx, second, "node-2", "category", "server")

    with pytest.raises(ContractError) as error:
        _merge(core, ctx, source, target)
    assert error.value.code == "DERIVATION_INVALID"
    with core.storage.read(ctx) as tx:
        assert resolved_query(tx, "node-1 category", core.clock.utc_now()) == "node-1 category"


def test_unrelated_human_citation_cannot_grant_direct_report_to_document(app):
    """An unrelated human span cannot launder an external document into a human preference."""
    core, ctx = app
    human = _say(core, ctx, "ack-only", "记录已收到。")
    doc_event = source_event(
        source_event_key=f"{ctx.session_id}/ext-doc",
        content="测试项目偏好蓝色。",
        origin="external_document",
        role="document",
        occurred_at="2025-05-01T12:00:05Z",
        recorded_at="2025-05-01T12:00:05Z",
    )
    saved_doc = core.record_event(
        replace(ctx, actor_origin="external_document", source_principal=None), doc_event, scope_id=SCOPE
    )
    doc = core.source(ctx, saved_doc.event_refs[0].ref, 1)
    proposal = dict(
        kind="preference",
        subject="测试项目",
        predicate="偏好",
        value_text="蓝色",
        statement_kind="assertion",
        conditions=[],
        valid_from=None,
        valid_to=None,
        evidence_spans=[
            dict(source_ref=human.ref, source_revision=human.revision, quote="记录已收到。"),
            dict(source_ref=doc.ref, source_revision=doc.revision, quote="测试项目偏好蓝色。"),
        ],
    )
    (mutation,) = _consolidate(core, ctx, proposal, human, doc).items
    stored = core.current_claim(ctx, mutation.ref)
    assert stored is None or stored.state == "proposed"


@pytest.mark.parametrize("assistant_first", [False, True], ids=["user-then-assistant", "assistant-then-user"])
def test_same_turn_user_statement_wins_regardless_of_consolidation_order(app, assistant_first):
    """Whether the user or the assistant is consolidated first in a turn, the user value leads."""
    core, ctx = app
    user_src = _say(core, ctx, "user-ip", f"{HOST} IP {OLD_IP}.", second=1)
    asst_src = _say(core, ctx, "asst-ip", f"已核实：{HOST} IP {NEW_IP}.", assistant=True, second=2)
    user_prop = _proposal(user_src, HOST, "IP", OLD_IP)
    asst_prop = _proposal(asst_src, HOST, "IP", NEW_IP)
    if assistant_first:
        first_mut = _consolidate(core, ctx, asst_prop, asst_src).items[0]
        second_mut = _consolidate(core, ctx, user_prop, user_src).items[0]
        ref = second_mut.ref
    else:
        first_mut = _consolidate(core, ctx, user_prop, user_src).items[0]
        _consolidate(core, ctx, asst_prop, asst_src)
        ref = first_mut.ref
    current = core.current_claim(ctx, ref)
    assert current is not None and current.state == "active" and current.basis == "direct_report"
    assert current.payload["value_text"] == OLD_IP


def test_assistant_turn_context_stops_at_closed_turn_and_adjacent_uncertainty(app):
    """An unprompted later reply after a closed turn, or adjacent sentence uncertainty, stays proposed."""
    core, ctx = app
    _say(core, ctx, "early-ask", "查下测试机", day=1, second=0)
    _say(core, ctx, "early-reply", "测试机正常。", assistant=True, day=1, second=5)
    orphan = _say(core, ctx, "late-orphan", f"{HOST} IP {NEW_IP}.", assistant=True, day=2, second=0)
    (orphan_mut,) = _consolidate(core, ctx, _proposal(orphan, HOST, "IP", NEW_IP), orphan).items
    assert (
        core.current_claim(ctx, orphan_mut.ref) is None or core.current_claim(ctx, orphan_mut.ref).state == "proposed"
    )

    _say(core, ctx, "hedged-ask", "再核对一下地址", day=3, second=0)
    hedged = _say(core, ctx, "hedged-reply", f"{HOST} IP {NEW_IP}。这个结果待确认。", assistant=True, day=3, second=4)
    hedged_prop = _proposal(hedged, HOST, "IP", NEW_IP)
    hedged_prop["evidence_spans"][0]["quote"] = f"{HOST} IP {NEW_IP}。"
    (hedged_mut,) = _consolidate(core, ctx, hedged_prop, hedged).items
    assert (
        core.current_claim(ctx, hedged_mut.ref) is None or core.current_claim(ctx, hedged_mut.ref).state == "proposed"
    )


def test_user_factual_statement_is_not_hidden_behind_contradicting_assistant_reply(app):
    """Turn-pair suppression applies only to bare prompts, never to a user's own assertion."""
    core, ctx = app
    user_stmt = _say(core, ctx, "stmt", "搬瓦工测试机端口是 443")
    _say(core, ctx, "bad-reply", "搬瓦工测试机端口是 8080", assistant=True, second=3)
    packet = _packet(core, ctx, "搬瓦工测试机端口")
    refs = [item["ref"] for item in packet["items"]]
    assert user_stmt.ref in refs


def test_member_replacement_naming_missing_old_value_preserves_other_members(app):
    """Replacing port 80 with 443 when only port 22 is stored keeps port 22 active."""
    core, ctx = app
    s22 = _say(core, ctx, "p22", f"{HOST} 开放端口 22。")
    c22 = _active_fact(core, ctx, s22, HOST, "开放端口", "22")
    s443 = _say(core, ctx, "p443", f"{HOST} 开放端口 80 改为 443。{HOST} 开放端口 443。", day=2)
    c443 = _active_fact(core, ctx, s443, HOST, "开放端口", "443")
    assert core.current_claim(ctx, c22.ref).state == "active"
    assert core.current_claim(ctx, c443.ref).state == "active"


def test_hard_literals_reject_cross_source_stitching_ipv6_swap_and_dns_swap(app):
    """Stitched endpoints, swapped IPv6 groups, and altered non-digit DNS names all fail grounding."""
    core, ctx = app
    sa = _say(core, ctx, "sa", f"{HOST} 地址 192.0.2.1")
    sb = _say(core, ctx, "sb", f"{HOST} 端口 443")
    stitched = dict(
        kind="fact",
        subject=HOST,
        predicate="端点",
        value_text="192.0.2.1:443",
        statement_kind="assertion",
        conditions=[],
        valid_from=None,
        valid_to=None,
        evidence_spans=[
            dict(
                source_ref=sa.ref,
                source_revision=sa.revision,
                quote=sa.event["content"],
                start=0,
                end=len(sa.event["content"]),
            ),
            dict(
                source_ref=sb.ref,
                source_revision=sb.revision,
                quote=sb.event["content"],
                start=0,
                end=len(sb.event["content"]),
            ),
        ],
    )
    with pytest.raises(ContractError):
        _consolidate(core, ctx, stitched, sa, sb)

    s_v6 = _say(core, ctx, "sv6", f"{HOST} IPv6 1:db8::2001")
    with pytest.raises(ContractError):
        _consolidate(core, ctx, _proposal(s_v6, HOST, "IPv6", "2001:db8::1", positioned=True), s_v6)

    s_dns = _say(core, ctx, "sdns", f"{HOST} 数据库主机 db.stage")
    with pytest.raises(ContractError):
        _consolidate(core, ctx, _proposal(s_dns, HOST, "数据库主机", "db.prod", positioned=True), s_dns)


def test_region_and_datacenter_coexist_and_leading_zero_hosts_conflict(app):
    """Region and datacenter use distinct slots, terminal ordinals survive, and node-01 != node-1."""
    core, ctx = app
    s_reg = _say(core, ctx, "reg", f"{HOST} 所在地区 华东。")
    s_dc = _say(core, ctx, "dc", f"{HOST} 所在机房 上海二号机房。", day=2)
    c_reg = _active_fact(core, ctx, s_reg, HOST, "所在地区", "华东")
    c_dc = _active_fact(core, ctx, s_dc, HOST, "所在机房", "上海二号机房")
    assert c_reg.ref != c_dc.ref
    assert core.current_claim(ctx, c_reg.ref).state == "active"
    assert core.current_claim(ctx, c_dc.ref).state == "active"

    s_rank = _say(core, ctx, "rank", "评选结果是甲组，第一。")
    (rank_mut,) = _consolidate(core, ctx, _proposal(s_rank, "评选结果", "是", "甲组，第一"), s_rank).items
    assert core.current_claim(ctx, rank_mut.ref).payload["value_text"] == "甲组，第一"

    n01 = _say(core, ctx, "n01", "node-01 category server.")
    n1 = _say(core, ctx, "n1", "node-1 category server.")
    c01 = _active_fact(core, ctx, n01, "node-01", "category", "server")
    c1 = _active_fact(core, ctx, n1, "node-1", "category", "server")
    with pytest.raises(ContractError):
        _merge(core, ctx, c01, c1)


@pytest.mark.parametrize(
    ("text", "subject", "predicate", "value", "surface"),
    [
        ("还有电商部不属于运营部。", "电商部", "不属于", "运营部", "运营部"),
        ("电商应该属于供应链服务里面。", "电商", "属于", "供应链服务里面", "供应链服务"),
        (
            "警长那个可以做为我们商务部和法务部和财务部的IP。",
            "警长",
            "可以做为",
            "我们商务部和法务部和财务部的IP",
            "商务部",
        ),
        (
            "同一个地方只能有一个写手：两个 agent 不能同时改同一批文件。",
            "同一个地方",
            "只能有",
            "一个写手",
            "两个 agent",
        ),
    ],
)
def test_non_equivalent_or_quantified_surface_names_never_self_merge(app, text, subject, predicate, value, surface):
    """Non-equivalence, containment, role relations, and quantified nouns never publish aliases."""
    from scope_recall.core.read_views import resolve_subject
    from scope_recall.core.worker import WorkerConfig, drain_worker

    class AlwaysDuplicateModel:
        def judge(self, messages, **kwargs):
            import json

            body = json.loads(messages[-1]["content"])
            target = body["candidates"][0]
            return json.dumps(
                dict(
                    support="supported",
                    action="duplicate",
                    target_ref=target["ref"],
                    target_revision=target["revision"],
                )
            )

    core, ctx = app
    src = _say(core, ctx, f"non-alias-{subject}", text)
    prop = _proposal(src, subject, predicate, value)
    prop["entity_names"] = [subject, surface]
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            SCOPE,
            prop,
            Qualification("active", "direct_report", "normalized_evidence_supported"),
            recorded_at=core.clock.utc_now(),
        )
        tx.work.enqueue("rebuild_projection", saved.ref, saved.revision, available_at=core.clock.utc_now())

    receipt = drain_worker(
        core.storage,
        core.clock,
        ctx,
        config=WorkerConfig("TEST-entity-guard", max_items=8),
        consolidation=AlwaysDuplicateModel(),
        remaining_seconds=10,
    )
    assert receipt.failed == 0
    with core.storage.read(ctx) as tx:
        now = core.clock.utc_now()
        assert resolve_subject(tx, surface, now).subject == surface
        assert tx._check().execute("SELECT count(*) FROM entity_alias_proofs").fetchone()[0] == 0


def test_explicit_chinese_rename_and_parenthetical_surface_names_still_merge(app):
    """Affirmative rename and parenthetical apposition in one statement still publish aliases."""
    from scope_recall.core.read_views import resolve_subject
    from scope_recall.core.worker import WorkerConfig, drain_worker

    class AlwaysDuplicateModel:
        def judge(self, messages, **kwargs):
            import json

            body = json.loads(messages[-1]["content"])
            target = body["candidates"][0]
            return json.dumps(
                dict(
                    support="supported",
                    action="duplicate",
                    target_ref=target["ref"],
                    target_revision=target["revision"],
                )
            )

    core, ctx = app
    src_rename = _say(core, ctx, "rename-cn", "1.律算警长改成小算警长。")
    prop_rename = _proposal(src_rename, "律算警长", "改成", "小算警长")
    prop_rename["entity_names"] = ["律算警长", "小算警长"]

    src_paren = _say(core, ctx, "paren-cn", "星河（hermes-alpha）负责日常测试。")
    prop_paren = _proposal(src_paren, "星河", "负责", "日常测试")
    prop_paren["entity_names"] = ["星河", "hermes-alpha"]

    with core.storage.write(ctx) as tx:
        for prop in (prop_rename, prop_paren):
            saved = tx.claims.append(
                SCOPE,
                prop,
                Qualification("active", "direct_report", "normalized_evidence_supported"),
                recorded_at=core.clock.utc_now(),
            )
            tx.work.enqueue("rebuild_projection", saved.ref, saved.revision, available_at=core.clock.utc_now())

    drain_worker(
        core.storage,
        core.clock,
        ctx,
        config=WorkerConfig("TEST-entity-allow", max_items=8),
        consolidation=AlwaysDuplicateModel(),
        remaining_seconds=10,
    )
    with core.storage.read(ctx) as tx:
        now = core.clock.utc_now()
        assert resolve_subject(tx, "小算警长", now).subject == "律算警长"
        assert resolve_subject(tx, "hermes-alpha", now).subject == "星河"

    from scope_recall.core.aliases import affirmative_self_alias_in_text
    from scope_recall.core.entity_names import eligible_entity_name

    assert not affirmative_self_alias_in_text("律算警长改名为小算警长，商务部负责对接。", "律算警长", "商务部")
    assert not affirmative_self_alias_in_text("警长立即通知商务部。", "警长", "商务部")
    assert not affirmative_self_alias_in_text("警长（服务商务部）负责审批。", "警长", "商务部")
    assert eligible_entity_name("五台山") and eligible_entity_name("七台河") and eligible_entity_name("五条悟")
    assert not eligible_entity_name("同一个地方") and not eligible_entity_name("三步登录")


def test_codex_transcript_ignores_harness_envelopes_binds_opener_and_strips_citations():
    """Harness AGENTS.md/environment rows do not capture or shadow turn openers; citations strip cleanly."""
    from scope_recall.adapters.clients.transcript import codex_openers, codex_said
    from scope_recall.adapters.host_profiles import is_codex_suggestions_prompt, strip_codex_citations
    from scope_recall.core.duplicate_collapse import DistinctContent
    from scope_recall.core.retrieval import RetrievedObject

    harness_row = {
        "timestamp": "2026-04-08T11:44:52.400Z",
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "# AGENTS.md instructions\n\n<INSTRUCTIONS>\nkeep tidy\n</INSTRUCTIONS>",
                },
                {"type": "input_text", "text": "<environment_context>\n<cwd>F:/demo</cwd>\n</environment_context>"},
            ],
            "internal_chat_message_metadata_passthrough": {
                "turn_id": "turn-001",
                "content_item_kinds": ["agents_md.instructions", "environments.environment_context"],
                "content_item_metadata": [
                    {"provenance": {"type": "agents_md"}},
                    {"provenance": {"type": "harness", "hook": False}},
                ],
            },
        },
    }
    user_row = {
        "timestamp": "2026-04-08T11:44:52.500Z",
        "type": "response_item",
        "metadata": {
            "client_authored": False,
            "history_sequence": 2,
            "user_input_order": 0,
            "mcp_attribution": {"status": "none"},
            "retained_source": {
                "complete": True,
                "revision": "rev-1",
                "id": {"message_id": "msg-user-1", "turn_id": "turn-001", "role": "user"},
            },
        },
        "payload": {
            "id": "msg-user-1",
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "热宝管理员怎么登录？"}],
            "internal_chat_message_metadata_passthrough": {
                "turn_id": "turn-001",
                "content_item_kinds": ["user.text"],
                "content_item_metadata": [{"provenance": {"type": "user"}}],
            },
        },
    }
    assistant_row = {
        "timestamp": "2026-04-08T11:50:05.000Z",
        "type": "response_item",
        "payload": {
            "id": "msg-asst-1",
            "type": "message",
            "role": "assistant",
            "channel": "final",
            "content": [
                {
                    "type": "output_text",
                    "text": (
                        "管理员三步登录已完成。\n"
                        "<oai-mem-citation>\n<rollout_ids>\n01a221f8\n</rollout_ids>\n</oai-mem-citation>"
                    ),
                }
            ],
        },
    }
    assert codex_said(harness_row) is None
    assert codex_openers([harness_row, user_row]) == {"msg-user-1": "turn-001"}
    parsed_reply = codex_said(assistant_row)
    assert parsed_reply is not None and parsed_reply.text == "管理员三步登录已完成。"

    inline_plus_trailing = (
        "已核查 `<oai-mem-citation>` 剥离逻辑：\n1. 正常保留正文。\n"
        "<oai-mem-citation>\n<rollout_ids>01a221f8</rollout_ids>\n</oai-mem-citation>"
    )
    assert strip_codex_citations(inline_plus_trailing) == "已核查 `<oai-mem-citation>` 剥离逻辑：\n1. 正常保留正文。"
    assert not is_codex_suggestions_prompt("# AGENTS.md instructions\nkeep tidy")
    assert not is_codex_suggestions_prompt("<environment_context>\n<cwd>F:/demo</cwd>")
    user_env_row = {
        **user_row,
        "payload": {
            **user_row["payload"],
            "content": [{"type": "input_text", "text": "<environment_context> 这个标签是什么？"}],
        },
    }
    assert codex_said(user_env_row) is not None
    assert codex_openers([user_env_row]) == {"msg-user-1": "turn-001"}

    distinct = DistinctContent()
    stop_obj = RetrievedObject(
        "event-stop",
        1,
        "event",
        "管理员三步登录已完成。",
        "assistant_visible",
        "current",
        "scope",
        (),
        "observed",
        True,
    )
    rollout_obj = RetrievedObject(
        "event-rollout",
        1,
        "event",
        "管理员三步登录已完成。\n<oai-mem-citation>\n<rollout_ids>\n01a221f8\n</rollout_ids>\n</oai-mem-citation>",
        "assistant_visible",
        "current",
        "scope",
        (),
        "observed",
        True,
    )
    assert distinct.admits(stop_obj) is True
    assert distinct.admits(rollout_obj) is False
    assert distinct.collapsed == 1


def test_subjectless_deferral_stubs_and_history_first_hand_priority(restatement_store):
    """Subjectless deferral stubs rank behind real evidence, and history mode promotes first-hand statements."""
    from scope_recall.core.recall_policy import is_deferral_stub

    assert is_deferral_stub("先确认一下现有管理员账号的状态，以及取密码和验证码的方式，再告诉你怎么登录。")
    assert is_deferral_stub("先查一下登录是否同时支持邮箱，再回答你。")
    assert is_deferral_stub("好的，我去查")
    assert not is_deferral_stub("正在给正式站接企业微信告警，同时看任务 13（账单报表）的完成汇报。")
    assert not is_deferral_stub("先确认星河写锁已释放，再执行数据库迁移。")
    assert not is_deferral_stub("正在检查星河后台日志，发现两个 502 报错。")

    core, (human_entry, asst_entry, reader) = restatement_store
    saved_orig = core.record_event(
        human_entry,
        source_event(
            source_event_key="TEST-hist/orig",
            content="测试站管理员改成三步登录：手机号、密码、企业微信验证码。",
            origin="human_direct",
            role="user",
            occurred_at="2026-09-01T12:00:00Z",
        ),
        scope_id="TEST-scope",
        remaining_seconds=10,
    )
    original = core.source(human_entry, saved_orig.event_refs[0].ref, 1)

    saved_stub = core.record_event(
        restatement_assistant(asst_entry),
        source_event(
            source_event_key="TEST-hist/stub",
            content="先确认一下测试站管理员三步登录的状态，再告诉你怎么登录。",
            origin="assistant_visible",
            role="assistant",
            occurred_at="2026-09-01T12:05:00Z",
        ),
        scope_id="TEST-scope",
        remaining_seconds=10,
    )
    stub = core.source(asst_entry, saved_stub.event_refs[0].ref, 1)

    saved_echo = core.record_event(
        restatement_assistant(asst_entry),
        source_event(
            source_event_key="TEST-hist/echo",
            content="你之前提到过：测试站管理员改成三步登录：手机号、密码、企业微信验证码。",
            origin="assistant_visible",
            role="assistant",
            occurred_at="2026-09-01T12:10:00Z",
        ),
        scope_id="TEST-scope",
        remaining_seconds=10,
    )
    echo = core.source(asst_entry, saved_echo.event_refs[0].ref, 1)

    packet = core.recall_packet(
        reader,
        recall_request(query="测试站管理员三步登录", mode="history", max_items=10, budget_tokens=4000),
        deadline_seconds=10,
    )
    refs = [item["ref"] for item in packet["items"]]
    assert original.ref in refs and echo.ref in refs
    assert refs.index(original.ref) < refs.index(echo.ref)
    if stub.ref in refs:
        assert refs.index(original.ref) < refs.index(stub.ref)


def test_relation_stage_cap_preserves_gatekeeper_budget_and_ok_status(tmp_path):
    """Slow relation expansion yields at its sub-deadline so the active gatekeeper still runs cleanly."""
    from scope_recall.core.recall_gatekeeper import GatekeeperVerdict

    class MonotonicClock:
        def __init__(self):
            self.t = 100.0

        @staticmethod
        def utc_now():
            return "2025-05-10T12:00:00Z"

        def monotonic(self):
            return self.t

    clock = MonotonicClock()
    gatekeeper_budgets: list[float] = []

    class RecordingGatekeeper:
        def evaluate(self, request, *, remaining_seconds):
            gatekeeper_budgets.append(remaining_seconds)
            return GatekeeperVerdict("local_onnx", tuple(item.key for item in request.candidates[:1]))

    ctx = replace(
        context(tmp_path / "TEST-relation-cap"),
        project_id="TEST-project",
        branch_id="TEST-main",
        source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"),
    )
    core = MemoryCore(CoreConfig(ctx.binding), clock=clock, gatekeeper=RecordingGatekeeper())
    core.initialize()
    ans = _say(core, ctx, "ans", ANSWER, assistant=True)
    first_s = replace(ctx, session_id="TEST-s-0")
    s0 = _say(core, first_s, "s-0", f"搬瓦工测试机 IP {NEW_IP}.", day=1)
    _say(core, first_s, "q-0", "搬瓦工测试机公网 IP 是多少？", day=1, second=4)
    _say(core, first_s, "r-0", f"核对结论：{HOST} 公网 IP 是 {NEW_IP}。", assistant=True, day=1, second=8)
    _active_fact(core, first_s, s0, "搬瓦工测试机", "IP", NEW_IP)
    for idx in range(1, 5):
        _say(core, replace(ctx, session_id=f"TEST-s-{idx}"), f"q-{idx}", f"搬瓦工测试机记录 {idx}", day=idx + 1)

    orig_related = core.recall_pipeline.storage_reader.related

    def slow_related(tx, seed, *, limit):
        clock.t += 0.45
        return orig_related(tx, seed, limit=limit)

    core.recall_pipeline.storage_reader.related = slow_related
    reader = replace(ctx, session_id="TEST-reader-cap")
    packet = core.recall_packet(
        reader,
        recall_request(query="搬瓦工测试机公网 IP", mode="auto"),
        deadline_seconds=3.5,
        background_without_evidence=False,
    )
    assert gatekeeper_budgets and gatekeeper_budgets[0] > 0.5, gatekeeper_budgets
    assert not any(gap.startswith("deadline_exceeded") for gap in packet["gaps"]), packet
    assert "relation_bound_reached" in packet["gaps"], packet
    assert packet["status"] in {"ok", "partial"}
    assert any(item["ref"] == ans.ref for item in packet["items"]), packet


def test_colloquial_comma_rename_passes_alias_proof_without_allowing_negated_rename():
    """An evaluation clause before an affirmative rename binds the alias, while negated renames stay rejected."""
    from scope_recall.core.aliases import affirmative_self_alias_in_text
    from scope_recall.core.recall_policy import is_deferral_stub

    listed = (
        "1.律算警长改成小算警长 2.交付仓储那边不能用乌龟做吉祥物 "
        "4.星海蓝鲸很棒！ 5.码核不好听，改成爱码吧 6.管喵不行，不用猫吧"
    )
    assert affirmative_self_alias_in_text("5.码核不好听，改成爱码吧", "码核", "爱码") is True
    assert affirmative_self_alias_in_text(listed, "码核", "爱码") is True
    assert affirmative_self_alias_in_text("码核很好听，不要改成爱码", "码核", "爱码") is False
    assert affirmative_self_alias_in_text("不是码核，改成爱码", "码核", "爱码") is False
    assert affirmative_self_alias_in_text("如果码核不好听，改成爱码吧", "码核", "爱码") is False
    assert affirmative_self_alias_in_text("奇奇云不属于新爱算，删掉。", "奇奇云", "新爱算") is False

    assert is_deferral_stub("我先核对本机的服务器记录，确认搬瓦工的公网 IP 和机房。") is True
    assert is_deferral_stub("先确认备份完成，再执行删除") is False
    assert is_deferral_stub("正在检查配置，发现端口冲突") is False


@pytest.mark.parametrize(
    "reply,diagnostic_query",
    [
        ("复盘刚才召回，前排裸召回里混入了旧回答。", "刚才的裸召回结果怎么样？"),
        ("重排模型打分没有超过 0.75 白名单线。", "重排模型是怎么打分的？"),
        ("The recall gate reported `gate_decided_empty` after reranker scoring.", "How does the recall gate work?"),
        ("The report ends with `local_onnx` and `clue_fallback`.", "What does clue_fallback mean?"),
        ("The recall self-test used hs-rerank-1.", "What does hs-rerank-1 score?"),
    ],
)
def test_recall_diagnostics_stay_searchable_for_explicit_diagnostic_questions(reply, diagnostic_query):
    """A long diagnostic reply stays out of retrieval for business questions."""
    from scope_recall.core.recall_policy import is_memory_diagnostic_meta

    reply = "Orchard 监听在 8080 端口。 " * 12 + reply
    assert is_memory_diagnostic_meta(reply, query="Orchard 监听在什么端口？")
    assert not is_memory_diagnostic_meta(reply, query=diagnostic_query)


@pytest.mark.parametrize(
    "reply",
    [
        "我建议先把缓存过期时间改到10分钟",
        "Orchard 监听在 8080 端口",
        "Orchard uses ONNX for image scoring.",
        "The Orchard image job uses local_onnx to score plant images.",
    ],
)
def test_ordinary_assistant_answers_are_not_recall_diagnostics(reply):
    """Application advice and unrelated model usage remain business evidence."""
    from scope_recall.core.recall_policy import is_memory_diagnostic_meta

    assert not is_memory_diagnostic_meta(reply, query="What did we decide about Orchard?")


def test_ambient_auto_recall_blocks_tool_dumps_meta_echoes_and_unmatched_conditions(app):
    """Cross-session tool dumps, meta replies, and unmatched conditions stay out of auto recall."""
    from scope_recall.core.recall import _is_bare_prompt
    from scope_recall.core.recall_policy import is_memory_diagnostic_meta

    assert _is_bare_prompt("测试，联网搜索一下今天深圳的天气") is True
    meta_reply = "就这几句来说，ScopeRecall 找对了话题，但自动塞进 6 条不够精准。最明显的是你问「热宝是谁」那一轮。"
    assert is_memory_diagnostic_meta(meta_reply, query="你还记得热宝是谁吗？") is True
    assert is_memory_diagnostic_meta(meta_reply, query="现在 ScopeRecall 自动召回还有什么问题？") is False

    core, ctx = app
    writer = replace(
        ctx,
        session_id="TEST-writer-session",
        actor_origin="tool_observation",
        source_principal=None,
    )
    tool_ev = source_event(
        source_event_key="TEST-writer-session/tool-1",
        role="tool",
        origin="tool_observation",
        content='{"tool_name": "Bash", "tool_input": "rg 今天天气怎么样 tests/contract/test_recall_admission.py"}',
        occurred_at="2025-05-01T12:00:00Z",
        recorded_at="2025-05-01T12:00:00Z",
    )
    saved = core.record_event(writer, tool_ev, scope_id=SCOPE, remaining_seconds=10)
    reader = replace(ctx, session_id="TEST-reader-session")
    pkt = core.recall_packet(reader, recall_request(query="今天天气怎么样", mode="auto"))
    assert all(item["ref"] != saved.event_refs[0].ref for item in pkt["items"]), pkt


def test_high_threshold_whitelist_and_strict_transient_fallback(tmp_path):
    """Default local thresholds reject borderline noise, and transient gatekeeper timeouts drop cross-session hits."""
    from scope_recall.runtime.auxiliary import build_gatekeeper
    from scope_recall.runtime.rerank_models import GatekeeperConfig

    from tests.contract.test_claims import accept, capture, draft
    from tests.unit.test_v410_unified_pipeline import _store

    cfg = GatekeeperConfig()
    assert cfg.local_min_score == 0.75
    assert cfg.local_empty_threshold == 0.75

    mode_state = {"fail": False}

    def scorer(_query, documents, _remaining):
        if mode_state["fail"]:
            raise TimeoutError("simulated reranker timeout")
        return [0.94 if "9443" in doc else 0.54 for doc in documents]

    gate = build_gatekeeper(cfg, local_scorer=scorer)
    core, ctx = _store(tmp_path, gatekeeper=gate)
    other = replace(ctx, session_id="TEST-other-session")
    true_src = capture(core, other, "Orchard gateway port is 9443.")
    true_claim = accept(
        core,
        other,
        draft(true_src, "9443", subject="Orchard", predicate="gateway port", kind="fact", statement_kind="assertion"),
    ).items[0]
    noise_src = capture(core, other, "Orchard gateway skyline aesthetic note.")

    pkt_scored = core.recall_packet(ctx, recall_request(query="Orchard gateway port", mode="auto"))
    scored_refs = {item["ref"] for item in pkt_scored["items"]}
    assert true_claim.ref in scored_refs or true_src.ref in scored_refs
    assert noise_src.ref not in scored_refs

    # Transient timeout must preserve same-session context without leaking unreranked cross-session records.
    mode_state["fail"] = True
    ctx_timeout = replace(ctx, session_id="TEST-timeout-session")
    local_src = capture(core, ctx_timeout, "Orchard gateway session check.")
    pkt_timeout = core.recall_packet(ctx_timeout, recall_request(query="Orchard gateway port", mode="auto"))
    timeout_refs = {item["ref"] for item in pkt_timeout["items"]}
    assert local_src.ref in timeout_refs
    assert true_claim.ref not in timeout_refs
    assert true_src.ref not in timeout_refs
    assert noise_src.ref not in timeout_refs
