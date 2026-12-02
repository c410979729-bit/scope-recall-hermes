"""Reproduce user-visible recall failures with synthetic, isolated source stores."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from scope_recall.adapters.clients.prompt_recall import extract_prompt_recall_query
from scope_recall.contracts import InstanceBinding, TrustedContext, TrustedSourcePrincipal
from scope_recall.core import CoreConfig, MemoryCore, capture_inbox, capture_staging
from scope_recall.core.deadline import RequestDeadline, using_request_deadline
from scope_recall.core.episodes import source_watermark
from scope_recall.core.evidence_support import using_support
from scope_recall.core.recall_gatekeeper import is_clue_applicability
from scope_recall.core.semantic_proposals import prepare_support

from tests.recall_bench.compare_modes import (
    default_model_dir,
    hook_fallbacks_pass,
    local_gatekeeper,
    timed_hook_fallbacks,
)
from tests.v11_support import recall_request, source_event

SCOPE = "TEST-shared-recall"
_OWNER = "principal:human:test-owner"
_OTHER = "principal:human:other"


class _RecallClock:
    """Hold calendar time still while deadlines use the real monotonic clock."""

    def utc_now(self) -> str:
        return "2026-09-19T22:00:00Z"

    def monotonic(self) -> float:
        return time.monotonic()


class _RecallCase:
    """Drive the same public capture, continuation, profile and automatic recall contracts as an entry."""

    def __init__(self, root: Path, gatekeeper) -> None:
        self.scopes = frozenset({SCOPE})
        self.binding = InstanceBinding("TEST-agent", "TEST-recall", root, self.scopes, True, "shared")
        self.core = MemoryCore(CoreConfig(self.binding), clock=_RecallClock(), gatekeeper=gatekeeper)
        self.core.initialize()
        self.db = self.core.storage.path
        self._sequence = count(1)
        with self.core.storage.write(self.context("registry")) as tx:
            tx.registry.register_scopes(self.scopes)
            for entry, host in (("host-editor", "host-editor"), ("hermes-alpha", "test-shell")):
                tx.registry.register_entry(entry, entry, host, now=self.core.clock.utc_now())

    def context(
        self,
        session,
        *,
        role="user",
        entry="host-editor",
        project_id=None,
        project_root=None,
        principal=None,
        task_anchor=None,
    ):
        """Create the scope and actor attestation supplied by the synthetic host."""
        if role == "assistant":
            origin = "assistant_visible"
            actor = TrustedSourcePrincipal("assistant", "verified", f"principal:assistant:{entry}")
        else:
            origin = "human_direct"
            actor = TrustedSourcePrincipal("human", "verified", principal or _OWNER)
        return TrustedContext(
            self.binding,
            session,
            self.scopes,
            origin,
            entry_id=entry,
            project_id=project_id,
            project_root=project_root,
            task_anchor=task_anchor,
            source_principal=actor,
        )

    def event(self, text, *, day=19, role="user") -> dict:
        """Prepare a distinct event within the fixed September replay window."""
        sequence = next(self._sequence)
        stamp = (datetime(2026, 9, day, 12, tzinfo=UTC) + timedelta(seconds=sequence)).isoformat()
        return source_event(
            source_event_key=f"TEST-recall/{sequence}",
            content=text,
            role=role,
            origin="assistant_visible" if role == "assistant" else "human_direct",
            occurred_at=stamp,
            recorded_at=stamp,
        )

    def add(self, session, text, *, day=19, role="user", **identity):
        """Capture a source and return its persisted receipt reference."""
        context = self.context(session, role=role, **identity)
        saved = self.core.record_event(context, self.event(text, day=day, role=role), scope_id=SCOPE)
        assert saved.durability == "persisted", saved
        (ref,) = saved.event_refs
        return ref

    def add_many(self, session, texts, *, day=19) -> None:
        """Capture distinct background turns through the ordinary capture boundary."""
        for text in texts:
            self.add(session, text, day=day)

    def claim(self, session, text, *, kind, subject, predicate, value, day=19, **identity):
        """Publish a grounded claim proposal citing the newly captured source."""
        ref = self.add(session, text, day=day, **identity)
        context = self.context(session, **identity)
        source = self.core.source(context, ref.ref, ref.revision)
        proposal = _claim_proposal(source, kind, subject, predicate, value)
        envelope = _consolidation(source, proposal)
        support = ()
        if kind == "preference":
            # A positioned judgment attests that the literal source is the author's own standing preference.
            proposal["evidence_spans"][0].update(start=0, end=len(text))
            support = prepare_support(envelope, (source,), _affirmative_author_report)
        with using_support(support):
            receipt = self.core.records.accept_claim_proposals(context, envelope, scope_id=SCOPE, remaining_seconds=10)
        (item,) = receipt.items
        return item

    def package(self, session, query, **identity) -> dict:
        """Read the default automatic packet in the store's calendar zone."""
        return self.core.recall_packet(self.context(session, **identity), recall_request(query=query), zone=UTC)

    def brief(self, session, **identity) -> dict:
        """Read the opening session brief through the normal delivery path."""
        return self.core.session_brief(self.context(session, **identity), deliver=True, remaining_seconds=5)

    def profile(self, session, **identity) -> dict:
        """Read the verified owner's current facts through the public profile contract."""
        return self.core.profile(
            self.context(session, **identity), {"protocol_version": "1.1", "request_id": session, "subject": "user"}
        )

    @staticmethod
    def bodies(package):
        """Return delivered bodies in their original order, skipping directory-only clues."""
        return [item["content"] for item in package["items"] if not is_clue_applicability(item["applicability"])]


def _claim_proposal(source, kind, subject, predicate, value) -> dict:
    return {
        "kind": kind,
        "subject": subject,
        "predicate": predicate,
        "value_text": value,
        "conditions": [],
        "statement_kind": "decision" if kind == "decision" else "assertion",
        "valid_from": source.event["occurred_at"],
        "valid_to": None,
        "evidence_spans": [
            {"source_ref": source.ref, "source_revision": source.revision, "quote": source.event["content"]}
        ],
    }


def _consolidation(source, proposal) -> dict:
    return {
        "protocol_version": "1.1",
        "source_refs": [f"{source.ref}@{source.revision}"],
        "claim_proposals": [proposal],
        "resume_proposals": [],
        "reference_proposals": [],
    }


def _affirmative_author_report(_messages, **_options) -> str:
    return json.dumps(
        {
            "support": "supported",
            "action": "new",
            "target_ref": None,
            "target_revision": None,
            "attribution": "author",
            "polarity": "affirmative",
            "scope": "durable",
        }
    )


@pytest.fixture(params=("none", "onnx"))
def case(request, tmp_path):
    """Use a fresh store for each mode and reuse the real model's process-local session."""
    gatekeeper = None
    if request.param == "onnx":
        model_dir = default_model_dir()
        if model_dir is None or not model_dir.is_dir():
            pytest.skip("the read-only hs-rerank-1 model directory is absent")
        gatekeeper = local_gatekeeper(model_dir)
    store = _RecallCase(tmp_path / "TEST-store", gatekeeper)
    try:
        yield store
    finally:
        assert store.core.recall_diagnostics.close(timeout=5)


def _accept_resume(case, context, source, goal):
    """Materialize an open episode from its captured user evidence."""
    refs = [f"{source.ref}@{source.revision}"]
    receipt = case.core.records.accept_consolidation(
        context,
        {
            "protocol_version": "1.1",
            "source_refs": refs,
            "claim_proposals": [],
            "resume_proposals": [
                {
                    "episode_ref": None,
                    "goal": {"text": goal, "evidence_refs": refs},
                    "decisions": [],
                    "verified_progress": [],
                    "open_items": [{"text": goal, "evidence_refs": refs}],
                    "blockers": [],
                    "next_step": None,
                    "next_step_basis": "unknown",
                    "artifact_refs": [],
                    "source_watermark": source_watermark(refs),
                    "evidence_refs": refs,
                }
            ],
            "reference_proposals": [],
        },
        scope_id=SCOPE,
        remaining_seconds=10,
    )
    (episode,) = receipt.items
    assert episode.state == "open", receipt
    return episode


def test_two_current_servers_reach_the_front_of_automatic_recall(case):
    """Retrieve both current server identities across sessions."""
    case.add("old-sample-catalog", "以前跑 样品目录站的青岚旧机器已经退租，那台就是以前的青岚服务器。", day=8)
    case.add("write-plan", "管理员权限只有在核对 13 个库的写入安排时才用。")
    case.add("new-qinglan-server", "今天新租了一台青岚服务器 198.51.100.26")
    case.add("local-server", "公司三楼自建本地服务器是 TEST-SRV-00015")

    query = "我今天又租了一台青岚服务器你知道吗？还有我们3楼的自己本地服务器你知道吗"
    package = case.package("server-reader", query)
    bodies = case.bodies(package)

    # A single good match may still leave the other topic unanswered.
    front = bodies[:3]
    missing = [identity for identity in ("198.51.100.26", "TEST-SRV-00015") if not any(identity in b for b in front)]
    assert not missing and "13个库" not in json.dumps(package, ensure_ascii=False).replace(" ", ""), (missing, package)

    case.add("orchard-server", "The Orchard server address is 203.0.113.14.")
    case.add("second-floor-server", "The Hilltop second floor server identifier is TEST-LAB-015.")
    english = "What is the Orchard server address and which identifier does the Hilltop server use?"
    front = case.bodies(case.package("server-reader-english", english))[:3]
    assert all(any(identity in body for body in front) for identity in ("203.0.113.14", "TEST-LAB-015")), front


def test_same_directory_alone_does_not_carry_an_unrelated_task(case):
    """Keep an earlier task and decision out of a new session's opening context."""
    location = {"project_root": str(case.binding.data_directory.parent / "shared-folder")}
    writer_identity = dict(location, task_anchor="admin-task")
    writer = case.context("admin-writer", **writer_identity)
    goal = "请核对管理员权限与 13 个库的写入安排。"
    task_source = case.add("admin-writer", goal, **writer_identity)
    episode = _accept_resume(case, writer, task_source, goal)

    decision_text = "我决定管理员权限只用于 13 个库的写入安排。"
    saved = case.add("admin-writer", decision_text, **writer_identity)
    source = case.core.source(writer, saved.ref, saved.revision)
    proposal = dict(
        _claim_proposal(source, "decision", "管理员权限", "使用范围", "13 个库的写入安排"),
        importance=4,
    )
    decision_receipt = case.core.records.accept_claim_proposals(
        writer,
        _consolidation(source, proposal),
        scope_id=SCOPE,
        remaining_seconds=10,
    )
    (decision,) = decision_receipt.items
    assert decision.state == "active", decision_receipt
    case.core.drain_worker(writer, remaining_seconds=10)
    writer_brief = case.core.session_brief(writer, remaining_seconds=5)
    assert episode.ref in {item.ref for item in case.core.episodes(writer)}
    assert decision.ref in {item["ref"] for item in writer_brief["items"]}, writer_brief

    deliveries = {}
    for query in ("在吗", "刚才自动召回有什么问题吗"):
        deliveries[(query, "brief")] = case.brief(f"admin-reader-{query}", **location)
        package = case.package("admin-reader", query, **location)
        deliveries[(query, "automatic")] = package
    leaked = {
        key: delivery
        for key, delivery in deliveries.items()
        if any(term in json.dumps(delivery, ensure_ascii=False).replace(" ", "") for term in ("管理员权限", "13个库"))
    }
    assert not leaked, leaked


def test_explicit_project_continues_an_open_task_in_a_new_session(case):
    """An explicit project lets the user resume its grounded open task."""
    project = {"project_id": "proj-alpha"}
    writer_identity = dict(project, task_anchor="catalog-task")
    goal = "请继续核对样品入库清单里的青鹭标签。"
    source = case.add("alpha-writer", goal, **writer_identity)
    writer = case.context("alpha-writer", **writer_identity)
    _accept_resume(case, writer, source, goal)
    case.core.drain_worker(writer, remaining_seconds=10)

    bodies = case.bodies(case.package("alpha-reader", "继续上次进度", **project))
    brief = case.brief("alpha-reader", **project)

    assert any("样品入库清单里的青鹭标签" in body for body in [brief["text"], *bodies]), (bodies, brief)


@pytest.mark.parametrize(
    ("writer", "reader", "statement", "question"),
    (
        pytest.param(
            "host-editor",
            "hermes-alpha",
            "我把青鹭温室的夜间通风阈值设成了 24 摄氏度。",
            "青鹭温室的夜间通风阈值是多少？",
            id="editor-to-alpha",
        ),
        pytest.param(
            "hermes-alpha",
            "host-editor",
            "我给星桥冷库的备用温控器换上了银色探头 P7。",
            "星桥冷库的备用温控器换了什么探头？",
            id="alpha-to-editor",
        ),
    ),
)
def test_automatic_recall_reaches_original_words_across_entries(case, writer, reader, statement, question):
    """Use a shared-scope original in the receiving entry."""
    case.add(f"{writer}-writer", statement, entry=writer)
    bodies = case.bodies(case.package(f"{reader}-reader", question, entry=reader))
    assert any(statement in body for body in bodies), (writer, reader, bodies)


def test_assistant_suggestion_precedes_the_bare_question(case):
    """Deliver the original, unadopted suggestion first."""
    question = "助手当时建议了什么方案？"
    suggestion = "我建议先把缓存过期时间改到10分钟，但目前尚未采纳。"
    bare_question = "缓存过期时间要怎么设？请给我一个方案。"
    case.add("cache-discussion", bare_question)
    case.add("cache-discussion", suggestion, role="assistant")

    package = case.package("cache-reader", question)
    items = package["items"]

    assert items, package
    first = items[0]
    assert not is_clue_applicability(first["applicability"]), items
    assert (first["kind"], first["origin"], first["content"]) == ("event", "assistant_visible", suggestion), items


def test_medium_terminal_paste_recalls_the_tail_question(case):
    """Retrieve a port answer even when terminal noise fills the model's query window."""
    answer = "Orchard listens on port 8080."
    question = "What port does Orchard listen on?"
    case.add("orchard-setup", question)
    case.add("orchard-setup", answer, role="user")
    log = "\n".join(
        f"12:00:{i:02d}.000 INFO Dune fixture worker is polling the synthetic queue for batch {i}" for i in range(45)
    )
    prompt = f"{log}\n{question}"
    assert 3000 < len(prompt) < 8192
    for query in (prompt, extract_prompt_recall_query(prompt)):
        packet = case.package("port-reader", query)
        assert answer in case.bodies(packet)[:3], packet
    if gatekeeper := case.core.gatekeeper:
        assert gatekeeper.verdicts["local_onnx"] > 0


@pytest.mark.parametrize(
    "query",
    [
        "好的，选项2",
        "go with option 2",
        "帮我把这个按钮向左移 4 像素，颜色调浅一点",
        "Move this button 4px left and make the color lighter",
    ],
)
def test_local_edits_and_selections_do_not_search_older_sessions(case, query):
    """The first turn skips ambient retrieval even when older words match exactly."""
    case.add("old-discussion", f"{query}，这就是 Dune 原型的变更清单。")
    packet = case.package("unbound-reader", query)
    assert not packet["items"]
    assert "auto_recall_skipped:unanchored_followup" in packet["gaps"]


def _assert_original_port_answer_survives_diagnostic(case, *, answer_role):
    """Check both delivery of the original answer and total exclusion of the later echo."""
    answer = "Orchard listens on port 8080."
    question = "What port does Orchard listen on?"
    case.add("orchard-configuration", question, day=18)
    original = case.add("orchard-configuration", answer, role=answer_role, day=18)
    case.add("recall-replay", "Review the recall gate diagnostics for the last replay.")
    echo = case.add(
        "recall-replay",
        f"Recall gate diagnostics for “{question}” The reranker score did not reach the cutoff. "
        "Backend local_onnx reported gate_decided_empty.",
        role="assistant",
    )

    packet = case.package("port-reader", question)
    assert answer in case.bodies(packet)[:3], packet
    assert original.ref in {item["ref"] for item in packet["items"][:3]}, packet
    assert echo.ref not in {item["ref"] for item in packet["items"]}, packet


def test_recall_diagnostic_reply_cannot_displace_an_original_answer(case):
    """Exclude a diagnostic echo of a verified user's original answer in every mode."""
    _assert_original_port_answer_survives_diagnostic(case, answer_role="user")


@pytest.mark.parametrize("case", ["onnx"], indirect=True)
def test_recall_diagnostic_reply_cannot_displace_an_original_assistant_answer(case):
    """With model scoring, distinguish the original assistant answer from its diagnostic echo."""
    _assert_original_port_answer_survives_diagnostic(case, answer_role="assistant")
    assert case.core.gatekeeper.verdicts["local_onnx"] > 0


def test_two_server_recall_excludes_diagnostic_that_repeats_server_identifiers(case):
    """A diagnostic cannot qualify for delivery by repeating the server identifiers."""
    build = case.add(
        "build-server",
        "我核对过这两台服务器的分工。TEST-SRV-00015 是构建服务器，专门负责应用构建和打包。",
        day=18,
    )
    archive = case.add(
        "archive-server",
        "我核对过这两台服务器的分工。和 TEST-SRV-00015 配对的是 198.51.100.26，专门负责备份归档。",
        day=18,
    )
    echo = case.add(
        "recall-review",
        "复盘刚才的自动召回。用户问的是 TEST-SRV-00015 和 198.51.100.26 这两台服务器的分工。"
        "前排裸召回确实命中了两个服务器标识，但只命中了重复转述。重排分没有达到 0.75 白名单线。"
        "这轮有漏召回和跨话题乱召回，注入条数也不能用来判断服务器用途是否答对。"
        "检查时要分别对照构建打包和备份归档两条原始记录，再核对重排前后的顺序。",
        role="assistant",
    )

    packet = case.package("server-reader", "TEST-SRV-00015 和它配对的那台服务器分别负责什么？")
    refs = [item["ref"] for item in packet["items"]]
    assert {build.ref, archive.ref} <= set(refs[:3]), packet
    assert echo.ref not in refs, packet


_BACKGROUND_EVENTS = (
    (
        "展馆",
        "木版馆 纺织馆 留声机馆 陶器馆 邮政馆 钟表馆 工艺馆 纸艺馆 木雕馆 玻璃馆 民俗馆 壁画馆 电影馆".split(),
        (
            "入口动线增设低位标牌|发现展柜垫片老化，需要更换|闭馆后擦拭扶手并巡查展板|"
            "借展箱已拍照，等待归还|展签上的作者年份按纸本校订|暂停修复室门口的灯光演示|"
            "把无障碍地图放在服务台左侧|周五给新志愿者讲解观众路线|用三份样票检查检票器|"
            "更换储藏室的湿度记录纸|排定周二亲子体验的预约时段|把讲解器的备用电池重新分类"
        ).split("|"),
    ),
    (
        "园圃",
        "薄荷圃 迷迭香圃 翡翠白菜田 荷花池 紫菀花坛 菊花圃 玫瑰园 李子园 石榴园 香草园 樱桃园 杏树林 月季园".split(),
        (
            "补测排水沟末端的水位|把南侧滴灌软管接回分水阀|按苗床长度裁三张防鸟网|"
            "清理步道旁倒下的枝条|收到土壤样本，周末送去验酸碱度|撤掉靠近围栏的坏指示牌|"
            "记录晨检时发现的两类虫害|从工具房取出新的接水盘|把四个堆肥箱依照日期排好|"
            "沿北侧篱笆检查支柱松动|检查水桶绳结后再补浇|给新换的水龙头配两只垫圈"
        ).split("|"),
    ),
    (
        "实验室",
        "测量室 色谱室 恒温室 材料室 成像室 照明室 声学室 制图室 洁净室 计量室 光学室 织物室 样本间".split(),
        (
            "先把借出的保护套清点回库|用空白样复核昨日的刻度偏差|给标记磨损的夹具换盒|"
            "检查抽屉内的防潮包变色程度|安排校准后的第二轮读数|固定线缆之后拍一张接线照片|"
            "把作废的空白记录纸单独装袋|加盖上次送检报告的接收日期|水平台漏放了一块小砝码|"
            "转交打包好的返修接头|在桌边留下周四的设备交接单|换掉借用架上松脱的压板"
        ).split("|"),
    ),
    (
        "公共设施",
        (
            "青瓦书屋 风栖步道 枫叶驿站 石桥集市 紫藤广场 东湖栈桥 北岸露台 "
            "南渡码头 清溪画室 银杉球馆 松里茶亭 仓前服务站 梧桐候车点"
        ).split(),
        (
            "给自行车停车架补上两个锁扣|篮球架边的积水已经清理|检查扶手螺栓是否需要加固|"
            "公示栏需要一张更新后的导览图|把失物登记单交给值班员|在西侧添设雨伞滴水盘|"
            "给短台阶加贴一条防滑边|查看井盖附近的黄线是否磨损|换下两盏亮度不足的廊灯|"
            "检查清洁工具箱的手套余量|值班员已收回活动结束后的桌牌|给志愿者增加周六上午的签到点"
        ).split("|"),
    ),
)


def test_direct_user_preference_survives_mature_background(case):
    """Recall the user's own standing request from a mature, crowded store."""
    principal = _OWNER
    preference = "晚上群消息一直响，九点以后帮我把群都静音。"
    case.add("quiet-evening-writer", preference, day=2, principal=principal)

    for domain, locations, updates in _BACKGROUND_EVENTS:
        for index, location in enumerate(locations):
            case.add_many(
                f"background-{location}",
                [f"{domain}巡查记事：{location}{update}。" for update in updates],
                day=index + 4,
            )

    bodies = case.bodies(case.package("quiet-evening-reader", "晚上我的群聊要怎么处理？", principal=principal))

    assert any(preference in body for body in bodies), bodies


_DRIVING_QUESTION = "车上给我放点什么？"
_STATUS_QUESTION = "Dune 的状态页是哪个网址？"
_VENUE_QUESTION = "林青负责维护的展馆在哪座城市？"


@pytest.fixture
def driving_preferences(case):
    """Capture two verified speakers' preferences in the same rootless audience."""
    for speaker, source, value in (
        (_OWNER, "我开车的时候喜欢听交通广播。", "交通广播"),
        (_OTHER, "我开车喜欢听摇滚乐。", "摇滚乐"),
    ):
        claim = case.claim(
            f"driving-{value}",
            source,
            kind="preference",
            subject="user",
            predicate="喜欢听",
            value=value,
            principal=speaker,
        )
        context = case.context("profile-control", principal=speaker)
        stored = case.core.claim_history(context, claim.ref)[-1]
        assert (stored.state, stored.payload["subject"]) == ("active", speaker), stored
    case.add("driving-accessory", "车上买了个手机支架。", principal=_OWNER)
    return case


def test_driving_preference_is_available_to_verified_owner(driving_preferences):
    case = driving_preferences
    package = case.package("driving-reader", _DRIVING_QUESTION, principal=_OWNER)
    bodies = case.bodies(package)
    profile = case.profile("driving-reader", principal=_OWNER)
    preferences = [item["value_text"] for item in profile["sections"]["preferences"]]
    assert "交通广播" in preferences, profile
    brief = case.brief("driving-reader", principal=_OWNER)
    assert "交通广播" in brief["text"], (bodies, brief)


def test_driving_preference_respects_verified_owner(driving_preferences):
    case = driving_preferences
    package = case.package("driving-reader", _DRIVING_QUESTION, principal=_OWNER)
    profile = case.profile("driving-reader", principal=_OWNER)
    brief = case.brief("driving-reader", principal=_OWNER)
    assert "摇滚乐" not in json.dumps([package, profile, brief], ensure_ascii=False), (package, profile, brief)
    unrelated = case.package("driving-unrelated", "我家的窗外有什么？", principal=_OWNER)
    assert unrelated["items"] == [], unrelated


@pytest.fixture
def status_pages(case):
    """Capture three active status-page addresses and one hypothetical address."""
    for subject, value in (
        ("Dune", "status.example.net"),
        ("Bobbin", "pulse.example.com"),
        ("Umber", "beat.example.test"),
    ):
        claim = case.claim(
            f"status-{subject}",
            f"{subject} 的状态页是 {value}。",
            kind="fact",
            subject=subject,
            predicate="状态页",
            value=value,
        )
        assert claim.state == "active", claim
    case.add("status-hypothetical", "假设不用托管服务，Dune 的状态页就会放到 pulse.example.com。")
    return case


def test_named_status_page_leads_delivered_body(status_pages):
    package = status_pages.package("status-reader", _STATUS_QUESTION)
    items = package["items"]
    assert items and not is_clue_applicability(items[0]["applicability"]), package
    assert "status.example.net" in items[0]["content"] and not items[0]["content"].startswith("[仅目录线索"), items


def test_other_status_page_addresses_stay_out_of_delivered_body(status_pages):
    package = status_pages.package("status-reader", _STATUS_QUESTION)
    bodies = status_pages.bodies(package)
    assert all("pulse.example.com" not in body and "beat.example.test" not in body for body in bodies), bodies


def test_two_hop_recall_delivers_both_relations(case):
    case.add("venue-maintenance", "林青负责维护北辰展馆。")
    case.add("venue-location", "北辰展馆位于林港。")
    case.add("other-venue", "南山展馆位于松浦。")

    bodies = case.bodies(case.package("venue-reader", _VENUE_QUESTION))
    missing = [
        (subject, value)
        for subject, value in (("林青", "北辰展馆"), ("北辰展馆", "林港"))
        if not any(subject in body and value in body for body in bodies)
    ]
    assert not missing, (missing, bodies)


def test_two_hop_recall_does_not_supply_an_unrelated_city(case):
    case.add("venue-maintenance", "林青负责维护北辰展馆。")
    case.add("other-venue", "南山展馆位于松浦。")

    bodies = case.bodies(case.package("venue-reader", _VENUE_QUESTION))
    assert all("松浦" not in body for body in bodies), bodies


@pytest.fixture
def work_music_preferences(case):
    """Use dated original reports as evidence of the correction and its predecessor."""
    case.add("work-music-old", "我工作的时候喜欢听古典钢琴曲。", day=9, principal=_OWNER)
    case.add("work-music-new", "我现在工作时更喜欢听轻音乐。", day=19, principal=_OWNER)
    return case


def test_current_work_music_preference_leads_older_preference(work_music_preferences):
    case = work_music_preferences
    package = case.package("work-music-reader", "我工作时喜欢听什么？", principal=_OWNER)
    bodies = case.bodies(package)
    current = next((index for index, body in enumerate(bodies) if "轻音乐" in body), len(bodies))
    previous = next((index for index, body in enumerate(bodies) if "古典钢琴曲" in body), len(bodies))
    assert current < previous, bodies


@pytest.mark.parametrize(
    "query",
    (
        pytest.param("9月9日我工作的时候喜欢听什么音乐？", id="dated"),
        pytest.param("我以前工作的时候喜欢听什么音乐？", id="earlier"),
    ),
)
def test_historical_work_music_recall_finds_the_previous_preference(work_music_preferences, query):
    case = work_music_preferences
    package = case.package("work-music-reader", query, principal=_OWNER)
    bodies = case.bodies(package)
    assert any("古典钢琴曲" in body for body in bodies), bodies


def test_consolidation_does_not_promote_assistant_speculation(case):
    """Publish an assistant-sourced proposal and count active revisions through its history."""
    session = "warehouse-chat"
    ctx = case.context(session)
    case.add(session, "我还没看到型号，你猜蓝鹭仓库的扫描仪是什么型号？")
    source_ref = case.add(session, "我推测蓝鹭仓库扫描仪的型号可能是 Cedar 42。", role="assistant")
    source = case.core.source(ctx, source_ref.ref, source_ref.revision)
    proposal = _claim_proposal(source, "fact", "蓝鹭仓库扫描仪", "型号", "Cedar 42")
    receipt = case.core.records.accept_consolidation(
        ctx, _consolidation(source, proposal), scope_id=SCOPE, remaining_seconds=10
    )
    active = [
        version
        for item in receipt.items
        for version in case.core.claim_history(ctx, item.ref)
        if version.state == "active"
    ]
    assert not active, (receipt, active)


def test_busy_writer_stages_and_replays_every_event_once(case):
    """Hold the SQLite write lock and replay both staged inputs through a fresh application."""
    context = case.context("locked-prompt")
    inputs = [
        case.event(text)
        for text in (
            "请保存琥珀扫描仪的标定值 18。",
            "请保存青鹭冷库的温度阈值 24。",
        )
    ]
    with closing(sqlite3.connect(case.db, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        try:
            for event in inputs:
                with using_request_deadline(RequestDeadline.from_budget(0.05)):
                    receipt = case.core.record_host_event(
                        context, event, scope_id=SCOPE, host_scope=None, remaining_seconds=0.05
                    )
                assert receipt.durability == "queued" and "capture_wait:sqlite_writer" in receipt.gaps, receipt
            assert capture_staging.count_pending(case.binding.data_directory) == len(inputs)
        finally:
            writer.execute("ROLLBACK")

    fresh = MemoryCore(case.core.config, clock=case.core.clock)
    replay = capture_inbox.replay_inbox(
        fresh.storage, fresh.clock, context, authorize=lambda _: context.allowed_scope_ids, remaining_seconds=5
    )
    assert [receipt.durability for receipt in replay] == ["persisted"] * len(inputs), replay
    refs = {ref.ref: ref.revision for receipt in replay for ref in receipt.event_refs}
    assert len(refs) == len(inputs), refs
    captured = [fresh.source(context, ref, revision).event for ref, revision in refs.items()]
    assert {e["source_event_key"]: e["content"] for e in captured} == {
        e["source_event_key"]: e["content"] for e in inputs
    }
    assert capture_staging.count_pending(case.binding.data_directory) == 0
    assert not capture_inbox.replay_inbox(
        fresh.storage, fresh.clock, context, authorize=lambda _: context.allowed_scope_ids, remaining_seconds=5
    )


def test_actual_hook_does_not_deliver_cross_session_raw_noise_on_model_failure():
    """Exercise the real prompt hook with an unavailable, failing and deadline-exhausted scorer."""
    # The hook installer's atomic ledger temp name also needs room under Windows MAX_PATH.
    with TemporaryDirectory(prefix="t4h-", dir=os.environ["SCOPE_RECALL_TEST_BOUNDARY_PARENT"]) as root:
        results = timed_hook_fallbacks(Path(root))
    assert hook_fallbacks_pass(results), results


@pytest.mark.parametrize(
    "query",
    (
        "看一下，开机了吗",
        "好像开机了，你看看",
        "重启好了吗",
        "上线了吗",
    ),
)
def test_unanchored_power_status_checks_skip_automatic_recall(case, query):
    case.add(
        "old-essay",
        "如果工作机重启或者开机慢，可以先看引导日志、驱动顺序和电源计划配置。",
        day=10,
        role="assistant",
    )
    package = case.package("live-check", query, principal=_OWNER)
    assert package["items"] == [], package


def test_named_host_power_status_check_still_recalls(case):
    case.add("ops-note", "TEST-host-09 开机后默认监听 18290 端口。", day=10, principal=_OWNER)
    package = case.package("live-check", "看一下 TEST-host-09 开机了吗", principal=_OWNER)
    contents = [item["content"] for item in package["items"]]
    assert any("18290" in body for body in contents), package


def test_unasserted_and_bare_denial_events_rank_below_direct_assertion(case):
    case.add("s-hyp", "如果 Cobalt 迁去奥斯陆，延迟会变高吗？", day=15, principal=_OWNER)
    case.add("s-deny", "Cobalt 不是跑在伦敦。", day=16, principal=_OWNER)
    case.add("s-fact", "Cobalt 目前运行在柏林机房。", day=14, principal=_OWNER)
    package = case.package("reader", "Cobalt 目前运行在哪个机房？", principal=_OWNER)
    bodies = case.bodies(package)
    assert bodies and "柏林" in bodies[0], bodies


def test_explicit_current_recall_finds_owner_preference(case):
    case.add("pref-session", "我写周报的时候更喜欢用项目符号列出重点。", day=10, principal=_OWNER)
    ctx = case.context("explicit-reader", principal=_OWNER)
    packet = case.core.recall_packet(ctx, recall_request(query="我写周报有什么偏好？", mode="current"))
    bodies = [item["content"] for item in packet["items"]]
    assert any("项目符号" in body for body in bodies), bodies
