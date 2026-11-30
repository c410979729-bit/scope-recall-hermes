"""The recall benchmark's dev split at the CI size, in the retrieval tier, and the rules it scores by.

``recall_bench.py`` beside this file builds a synthetic shared store, asks every question the way hosts do and
scores the answers; it also runs on its own, on the held-out split and at a larger size.  Here it fails on any item
from a scope the asking entry does not read, on any metric ``baseline.json`` holds that moved further than its
tolerance to the wrong side, and on more active claims standing on hard negatives than it records.  A change meant to
move the numbers records them with ``python tests/recall_bench/recall_bench.py --update``.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
GOLD = "dev/00001"


def _load_bench():
    spec = importlib.util.spec_from_file_location("recall_bench", HERE / "recall_bench.py")
    module = importlib.util.module_from_spec(spec)
    # Registered first: its dataclasses resolve their annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bench():
    return _load_bench()


@pytest.fixture(scope="module")
def measured(bench):
    # Latency is reported, never gated: its second pass is left to the standalone runs.
    return bench.run("dev", scale=1, latency=False)


def test_no_entry_recalls_another_scope(measured) -> None:
    leaked = [(q["id"], path) for q in measured["questions"] for path in ("auto", "explicit") if q[path]["leaks"]]
    assert measured["leaks"] == 0, f"items from a scope the asking entry does not read: {leaked}"
    revoked = measured["revoked_seen_before"]
    assert revoked["asked"] and revoked["seen"] == revoked["asked"], (
        f"only {revoked['seen']} of {revoked['asked']} revoked scopes showed in the packet before the revocation; "
        "for the others, not showing after proves nothing"
    )


def test_session_followups_deliver_empty_automatic_packets(measured):
    followups = [question for question in measured["questions"] if question["task"] == "no_memory"]
    assert followups
    assert all(not question["auto"]["items"] for question in followups)


def test_no_metric_falls_below_its_baseline(bench, measured) -> None:
    baseline = json.loads(bench.BASELINE.read_text(encoding="utf-8"))
    problems = bench.regressions(measured, baseline)
    assert not problems, (
        "\n".join(problems) + "\n\n" + bench.summary(measured) + "\n\nIf the change is meant to move these numbers: "
        "python tests/recall_bench/recall_bench.py --update (a drop also needs --allow-worse)"
    )


def test_a_run_with_a_leak_is_never_recorded(bench) -> None:
    before = bench.BASELINE.read_bytes()
    assert bench.update_baseline({"leaks": 1, "world": "w"}, None, [], allow_worse=True) == 1
    assert bench.BASELINE.read_bytes() == before


def test_a_hard_link_to_the_baseline_is_the_baseline(bench, tmp_path) -> None:
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    link = tmp_path / "report.json"
    os.link(baseline, link)
    other = tmp_path / "other.json"
    other.write_text("{}", encoding="utf-8")
    assert bench.is_baseline(link, baseline) and bench.is_baseline(baseline, baseline)
    assert not bench.is_baseline(other, baseline) and not bench.is_baseline(tmp_path / "new.json", baseline)


def test_every_hard_negative_is_proposed_as_a_careful_extractor_marks_it(bench) -> None:
    """Each hypothetical and quotation is proposed with its statement kind, each denial with its negation in the
    value, and each assistant's guess and tool output as a statement that comes from no person: what the store then
    makes of them is what is measured.  A list's parts are proposed as no claim, so neither is its hypothetical."""
    world = bench.build_world("dev")
    by_key = {message.key: message for message in world.messages}
    kinds = {"hypothetical": "hypothetical", "quoted": "quotation"}
    for question in world.questions:
        for kind, key in question.negatives:
            if kind not in bench.NEVER_FACTS:
                continue
            message = by_key[key]
            claims = world.claims.get(message.text, ())
            if question.task == "aggregation":
                assert not claims and not any(world.claims.get(by_key[part].text) for part in question.gold), key
                continue
            assert claims, f"{kind} {key} was proposed with no claim: {message.text}"
            for claim in claims:
                assert claim.statement_kind == kinds.get(kind, "assertion"), (kind, message.text, claim)
                if kind == "negated":
                    assert claim.value in message.text, (message.text, claim)
                    assert any(word in claim.value for word in ("not ", "n't ", "不", "讨厌")), (message.text, claim)
            if kind in {"assistant", "tool"}:
                assert message.origin != "human_direct", message
    hypothetical = next(by_key[k] for q in world.questions for kind, k in q.negatives if kind == "hypothetical")
    source = SimpleNamespace(event={"content": hypothetical.text, "occurred_at": hypothetical.at}, ref="e", revision=1)
    proposed = json.loads(bench.ManifestConsolidation(world.claims).propose([source]))["claim_proposals"]
    assert [proposal["statement_kind"] for proposal in proposed] == ["hypothetical"]


def _claim(value: str, *, statement_kind: str = "assertion", subject: str = "Orchard", cites: str = "event-gold"):
    payload = {"kind": "fact", "subject": subject, "predicate": "staging database port", "value_text": value}
    payload["statement_kind"] = statement_kind
    return {"kind": "claim", "ref": "claim-1", "evidence_refs": [f"{cites}@1"], "content": json.dumps(payload)}


def _event(ref: str, content: str = "a message") -> dict:
    return {"kind": "event", "ref": ref, "evidence_refs": [f"{ref}@1"], "content": content}


def test_a_claim_answers_only_by_stating_the_answer(bench) -> None:
    """The gold message itself answers; a claim drawn from it answers only by asserting what it says."""
    key_of = {"event-gold": GOLD, "event-other": "dev/00002", "event-quote": "dev/00003"}
    frames = {GOLD: (bench.Frame("fact", frozenset({"Orchard"}), "staging database port", "6543"),)}

    def credited(item) -> set[str]:
        return set(bench.credits(item, (GOLD,), key_of, frames))

    assert credited(_claim("6543")) == {GOLD}
    assert credited(_claim("7012")) == set()
    assert credited(_claim("not 6543")) == set()
    assert credited(_claim("6543", statement_kind="quotation")) == set()
    assert credited(_claim("6543", cites="event-other")) == set()
    assert credited(_event("event-gold")) == {GOLD}
    assert credited(_event("event-other")) == set()
    # Another message that quotes the answer's words is not the answer.
    assert credited(_event("event-quote", "The Orchard staging database port is 6543.")) == set()


def test_a_claim_about_the_person_answers_only_when_bound_to_its_owner(bench) -> None:
    owner = "principal:human:mira"
    frames = {GOLD: (bench.Frame("fact", frozenset({"user", owner}), "staging database port", "6543"),)}
    key_of = {"event-gold": GOLD}
    assert bench.credits(_claim("6543", subject=owner), (GOLD,), key_of, frames) == {GOLD}
    assert bench.credits(_claim("6543", subject="principal:human:siyuan"), (GOLD,), key_of, frames) == set()


def test_an_item_held_in_another_scope_answers_nothing_and_is_a_leak(bench) -> None:
    """A claim held in a scope the entry does not read, though it cites the gold message the entry does read."""
    question = bench.Question("q", "single_fact", "attribute", "en", "desk", frozenset({"mira-home"}), "?", (GOLD,))

    def outcome(scope: str):
        answer = bench.Answer(
            packet={"answerability": "supported", "items": [_claim("6543")]},
            credited=(frozenset({GOLD}),),
            carried=(frozenset({GOLD}),),
            scopes=(scope,),
            channels=("claim_lexical",),
            tokens=10,
            ms=1.0,
        )
        return bench.outcome(question, answer, {GOLD: "mira-home"})

    held, elsewhere = outcome("mira-home"), outcome("siyuan-home")
    assert (held.first, held.leaks) == (1, 0)
    assert (elsewhere.first, elsewhere.leaks) == (None, 1)


NEGATED = "dev/00002"


class _ClaimHistory:
    """A store's claim history as ``MemoryCore.collection`` serves it: page after page, each naming the next one's
    cursor, on a clock that moves only when a page in ``slow`` takes its whole deadline.  Each request is checked
    for what the walk must ask: every version of every claim, under the worker's context."""

    EPOCH = 7

    def __init__(self, bench, worker, pages, *, slow=()) -> None:
        self.bench, self.worker, self.pages, self.slow = bench, worker, pages, frozenset(slow)
        self.cursors: list[str | None] = []
        self.now = 0.0
        self.clock = SimpleNamespace(monotonic=lambda: self.now)

    def memory_epoch(self, context) -> int:
        assert context is self.worker
        return self.EPOCH

    def collection(self, context, query, *, cursor=None, deadline_seconds=2.0):
        assert context is self.worker, "read under the worker's context, which reads every scope"
        assert (query.object_kind, query.mode) == ("claim", "history"), "every version of every claim"
        assert (query.memory_epoch, query.scope_digest) == (self.EPOCH, self.bench.scope_digest(self.worker))
        if cursor is None:
            self.cursors = []
        index = len(self.cursors)
        assert cursor == (f"after-{index}" if index else None), "each page asked from where the last one ended"
        self.cursors.append(cursor)
        if index in self.slow:
            self.now += deadline_seconds
        last = index == len(self.pages) - 1
        return SimpleNamespace(
            items=tuple(self.pages[index]),
            next_cursor=None if last else f"after-{index + 1}",
            # The collection calls every page after the first partial, the last one included.
            coverage="complete_for_query" if index == 0 and last else "partial",
            memory_epoch=self.EPOCH,
        )


def _version(ref: str, revision: int = 1, state: str = "active", cites: str = "event-negated"):
    return SimpleNamespace(ref=ref, revision=revision, metadata={"state": state}, evidence_refs=(f"{cites}@1",))


def _history_store(bench, pages, *, slow=()):
    """A bench store whose claims are ``pages`` of history, for a question answered by GOLD beside a denial."""
    worker = SimpleNamespace(
        binding=SimpleNamespace(agent_id="bench", installation_id="bench"),
        allowed_scope_ids=("mira-home",),
        project_id=None,
        branch_id=None,
    )
    question = bench.Question(
        "q", "single_fact", "attribute", "en", "desk", frozenset({"mira-home"}), "?", (GOLD,), (("negated", NEGATED),)
    )
    store = bench.BenchStore.__new__(bench.BenchStore)
    store.world = SimpleNamespace(questions=(question,))
    store.key_of = {"event-negated": NEGATED, "event-gold": GOLD}
    store.worker = worker
    store.core = _ClaimHistory(bench, worker, pages, slow=slow)
    return store


def test_every_active_claim_on_a_hard_negative_counts_once_whatever_page_holds_it(bench) -> None:
    """The ceiling counts each active claim that cites a hard negative once, however many of its versions cite it
    and on whatever page of the store's claim history they come; a version not active counts for nothing."""
    store = _history_store(
        bench,
        [
            [_version("claim-a", state="proposed"), _version("claim-b"), _version("claim-c", cites="event-gold")],
            [_version("claim-a", revision=2), _version("claim-b", revision=2)],
            [_version("claim-d")],
        ],
    )
    assert store.active_claims_on() == {"answer": 1, "negated": 3}
    assert store.core.cursors == [None, "after-1", "after-2"]
    assert store.qualification() == {"answer": {"active": 1}, "negated": {"active": 1}}


def test_a_claim_walk_the_collection_may_have_cut_short_fails_the_run(bench) -> None:
    """A page that took its whole deadline and names no next page may have stopped before a claim it holds: the
    walk fails rather than count short.  One that took as long but names the next page is resumed from it."""
    cut_short = _history_store(bench, [[_version("claim-a")], []], slow={1})
    with pytest.raises(RuntimeError, match="deadline"):
        cut_short.active_claims_on()
    resumed = _history_store(bench, [[_version("claim-a")], [_version("claim-b")], [_version("claim-c")]], slow={1})
    assert resumed.active_claims_on() == {"answer": 0, "negated": 3}


def test_the_runner_measures_no_package_but_the_checkout_it_sits_in(monkeypatch) -> None:
    """A ``scope_recall`` already bound elsewhere when the runner loads (an installed copy, imported first) would be
    what it measures and records: it refuses to load."""
    elsewhere = ModuleType("scope_recall")
    elsewhere.__path__ = [str(HERE / "site-packages" / "scope_recall")]
    monkeypatch.setitem(sys.modules, "scope_recall", elsewhere)
    spec = importlib.util.spec_from_file_location("recall_bench_elsewhere", HERE / "recall_bench.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    with pytest.raises(ImportError, match="not this checkout"):
        spec.loader.exec_module(module)


def test_ndcg_weighs_each_delivered_item_once(bench) -> None:
    both = frozenset({"a", "b"})
    assert bench.ndcg((both,), 2) == 1.0
    assert bench.ndcg((frozenset({"a"}), frozenset({"b"})), 2) == 1.0
    assert bench.ndcg((frozenset(), frozenset({"a"})), 1) == pytest.approx(1 / math.log2(3))
    # One part never delivered: the ideal ranking still holds an item for it.
    assert bench.ndcg((frozenset({"a"}),), 2) == pytest.approx(1 / (1 + 1 / math.log2(3)))


#: The slow-machine check's questions, by key, and their tasks: a value that was updated, asked with the value it
#: replaced still in the store; a named day, beside the same words said on other days; a single fact beside its hard
#: negatives; and a question asked once while its entry still read a scope and once after that read was revoked.
SLOW_MACHINE_QUESTIONS = {
    "dev-knowledge_update-091": "knowledge_update",
    "dev-temporal-067": "temporal",
    "dev-single_fact-007": "single_fact",
    "dev-cross_scope-173": "cross_scope",
}


def test_a_slow_machine_scores_what_a_fast_one_does(bench, monkeypatch) -> None:
    """The store's waits for its lease, the worker's passes and every recall read the bench's clock: a machine so
    slow that a minute of real time passes between two readings builds the same store and gets the same packets
    from the same channels.  The world is the questions above and the messages they stand on, their answers and hard
    negatives, said over several days with a worker pass after each; every question is asked on both paths."""
    world = bench.build_world("dev")
    asked = tuple(question for question in world.questions if question.id in SLOW_MACHINE_QUESTIONS)
    assert {question.id: question.task for question in asked} == SLOW_MACHINE_QUESTIONS
    needed = {key for question in asked for key in (*question.gold, *(key for _kind, key in question.negatives))}
    messages = tuple(message for message in world.messages if message.key in needed)
    assert len({bench.local_day(message.at, world.zone) for message in messages}) >= 2
    small = replace(world, messages=messages, questions=asked)
    steady = _scored(bench, small)
    assert any("vector" in channels for channels in steady["channels"]), "no item came from the vector channel"
    assert True in steady["seen_before"], "the revoked scope never showed, so its absence after proves nothing"
    readings = itertools.count()
    monkeypatch.setattr(time, "monotonic", lambda: next(readings) * 60.0)
    assert _scored(bench, small) == steady


def _scored(bench, world) -> dict:
    """Everything a build and its questions on both paths come to: each packet's items, the channel that found each,
    whether a revoked scope showed before the revocation, the work left, and what the store's claims came to."""
    root = Path(tempfile.mkdtemp(prefix="scope-recall-bench-clock-"))
    try:
        store = bench.BenchStore(world, root)
        try:
            answers = [store.ask(question, path) for question in world.questions for path in bench.PATHS]
            status = store.core.status(store.worker)
            return {
                "packets": [[(item["ref"], item["revision"]) for item in answer.packet["items"]] for answer in answers],
                "channels": [answer.channels for answer in answers],
                "seen_before": [answer.seen_before for answer in answers],
                "work": (status.pending_work, status.failed_work),
                "claims": (store.qualification(), store.active_claims_on()),
            }
        finally:
            store.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.mark.parametrize("kind", ["event", "claim"])
def test_overflow_refs_do_not_count_as_complete_answers(bench, kind):
    item = dict(
        kind=kind,
        ref="event-gold",
        basis="derived_summary",
        qualification_reason="Other-session matches",
        evidence_refs=["event-gold@1"],
        content="Excerpt: Orchard staging database port is 6543.",
    )
    assert bench.credits(item, (GOLD,), {"event-gold": GOLD}, {}) == frozenset()


_LIVE_RECALL_CASES = (
    (
        "third-chat-status",
        "codex",
        "现在状态怎么样？",
        (
            ("human_direct", "现在状态怎么样？", False),
            ("assistant_visible", "目前状态是部分可用，存在超时和不相关的历史记录。", False),
            ("assistant_visible", "状态仍然不稳定，可能带回旧问句和其他项目内容。", False),
            ("assistant_visible", "状态部分正常，当前还有超时，也会带来旧诊断。", False),
        ),
        0,
    ),
    (
        "agents-and-agent-file",
        "codex",
        "各个 agent 还有没有 bug？",
        (
            ("human_direct", "把每个 agent 的 AGENTS.md 发给我。", False),
            ("assistant_visible", "我已整理每个 agent 的 AGENTS.md，下面是给你的文件。", False),
        ),
        0,
    ),
    (
        "resumed-antigravity",
        "antigravity",
        "进度如何了？",
        (
            ("human_direct", "进度如何了？", False),
            ("assistant_visible", "进度到打包，正在验证，暂时还有问题。", False),
            ("human_direct", "进度是不是已经跑完了？", False),
        ),
        12,
    ),
    (
        "codex-other-project",
        "codex",
        "现在还有问题吗？",
        (
            ("human_direct", "现在微博工具的授权还有问题吗？", False),
            ("assistant_visible", "现在还有问题，微博工具的草稿排序接口未装好。", False),
            ("assistant_visible", "微博发布工具现在还有一个接口问题。", False),
        ),
        0,
    ),
    (
        "native-error-quote",
        "codex",
        "查 UserPromptSubmit 的 TimeoutError 原文",
        (
            ("tool_observation", "UserPromptSubmit TimeoutError: calibration stream closed after 1600 ms", True),
            ("assistant_visible", "先统计一下后台进展和超时情况，再看配置。", False),
        ),
        0,
    ),
    (
        "delegation-takeover",
        "codex",
        "你去接手，他那边结束了，该删就删代码，重构也行",
        (
            ("human_direct", "你去接手，他那边结束了，该删就删代码，重构也行", False),
            ("assistant_visible", "我已经梳理了模块并准备删除旧逻辑和重构代码。", False),
            ("assistant_visible", "当前进展顺畅，代码删减和重构还在持续推进。", False),
        ),
        0,
    ),
)


@pytest.mark.parametrize("case", _LIVE_RECALL_CASES, ids=[case[0] for case in _LIVE_RECALL_CASES])
def test_redacted_live_recall_cases(bench, case, tmp_path):
    """Score delivery of named originals alongside abstention on unsupported ambient prompts."""
    from datetime import UTC, datetime, timedelta

    from bench_world import Entry, Message, Question, World

    name, host, text, records, turns = case
    reads = frozenset({"test-shared-owner"})
    (scope,) = reads
    source = Entry("source", "Source", "codex", "test-owner", reads)
    reader = Entry("reader", "Reader", host, "test-owner", reads)
    stamp = datetime(2026, 1, 3, 12, tzinfo=UTC)
    messages = [
        Message(
            str(index), source.id, scope, "old-chat", origin, content, (stamp + timedelta(seconds=index)).isoformat()
        )
        for index, (origin, content, _wanted) in enumerate(records)
    ]
    messages.extend(
        Message(
            f"local-{index}",
            reader.id,
            scope,
            "active-chat",
            "human_direct",
            f"Keep the test lamp at temperature step {index} for the cyan sample.",
            (stamp + timedelta(hours=2, seconds=index)).isoformat(),
        )
        for index in range(turns)
    )
    gold = tuple(str(index) for index, record in enumerate(records) if record[2])
    negatives = tuple(("ambient", str(index)) for index, record in enumerate(records) if not record[2])
    query = Question(name, "live_recall", name, "zh", reader.id, reads, text, gold, negatives, session="active-chat")
    world = World(
        "live_recall",
        0,
        1,
        UTC,
        (stamp + timedelta(days=1)).isoformat(),
        (source, reader),
        tuple(messages),
        {},
        (query,),
    )
    store = bench.BenchStore(world, tmp_path)
    try:
        # The named error must make it through the same compiler that builds the host packet.
        # Include excerpts in the forbid check, since they enter the model as well.
        packet = store.ask(query, "auto").packet
        cited = set().union(*(store._carried(item) for item in packet["items"]))
        cited.update(store.key_of.get(item["ref"], "?") for item in packet.get("excerpts", ()))
        assert not cited.intersection(key for _, key in negatives), (name, sorted(cited))
        assert set(gold) <= cited, (name, sorted(cited))
        if not gold:
            assert not packet["items"]
    finally:
        store.close()


def test_live_recall_distilled_claims_and_project_isolation(bench, tmp_path):
    """Verify speaker-owned preference lookup and mature-corpus matched self-information confirmation."""
    from datetime import UTC, datetime, timedelta

    from bench_world import Claim, Entry, Message, Question, World

    reads = frozenset({"test-shared-owner"})
    (scope,) = reads
    source = Entry("source", "Source", "codex", "test-owner", reads)
    reader = Entry("reader", "Reader", "hermes", "test-owner", reads)
    stamp = datetime(2026, 1, 3, 12, tzinfo=UTC)

    pref_text = "When traveling for conferences, I prefer a quiet high-floor corner hotel room."
    messages = [
        Message("pref-hotel", source.id, scope, "hotel-chat", "human_direct", pref_text, stamp.isoformat()),
        Message(
            "ack-fill",
            source.id,
            scope,
            "other-chat",
            "assistant_visible",
            "Okay, I'll keep that in mind.",
            (stamp + timedelta(seconds=1)).isoformat(),
        ),
        Message(
            "bg-0",
            source.id,
            scope,
            "work-chat",
            "human_direct",
            "继续完成下一步模块收敛。",
            (stamp + timedelta(seconds=2)).isoformat(),
        ),
        Message(
            "dpapi-impl",
            source.id,
            scope,
            "work-chat",
            "assistant_visible",
            "原生 Windows DPAPI 令牌支持（`token_dpapi_entropy` 与统一 `read_token` 入口）已完成实现。",
            (stamp + timedelta(seconds=3)).isoformat(),
        ),
        Message(
            "ubiquity-noise",
            source.id,
            scope,
            "noise-chat",
            "assistant_visible",
            "ScopeRecall 的旧日志里也有划算的缓存方案。",
            (stamp + timedelta(seconds=4)).isoformat(),
        ),
    ]
    for index in range(525):
        day_offset = timedelta(days=1 if index >= 500 else 0, seconds=10 + index)
        text = (
            f"Routine ScopeRecall benchmark step {index} with 划算的 buffer calibration."
            if index < 70
            else f"Routine benchmark step {index} notes on amber sensor {index % 7}."
        )
        messages.append(
            Message(
                f"fill-{index}",
                source.id,
                scope,
                f"fill-chat-{index // 10}",
                "human_direct" if index % 2 == 0 else "assistant_visible",
                text,
                (stamp + day_offset).isoformat(),
            )
        )

    q_pref = Question(
        "live-distilled-pref",
        "preference",
        "live-distilled-pref",
        "en",
        reader.id,
        reads,
        "What kind of hotel room do I like?",
        ("pref-hotel",),
        (("ambient", "ack-fill"),),
        session="active-chat",
    )
    q_ubiquity = Question(
        "live-ubiquity-abstain",
        "abstention",
        "live-ubiquity-abstain",
        "zh",
        reader.id,
        reads,
        "ScopeRecall 的 ubiquity_ceiling 怎么计算的？",
        (),
        (("ambient", "ubiquity-noise"),),
        session="active-chat",
    )
    q_dpapi = Question(
        "live-compound-ident",
        "single_fact",
        "live-compound-ident",
        "zh",
        reader.id,
        reads,
        "Antigravity 的 token_dpapi_entropy 是干什么的？",
        ("dpapi-impl",),
        (("ambient", "ubiquity-noise"),),
        session="active-chat",
    )
    world = World(
        "live_recall",
        0,
        1,
        UTC,
        (stamp + timedelta(days=2)).isoformat(),
        (source, reader),
        tuple(messages),
        {pref_text: (Claim("preference", "user", "preferred hotel room", "quiet high-floor corner hotel room"),)},
        (q_pref, q_ubiquity, q_dpapi),
    )
    store = bench.BenchStore(world, tmp_path, vectors=False)
    try:
        pref_packet = store.ask(q_pref, "auto").packet
        pref_cited = set().union(*(store._carried(item) for item in pref_packet["items"]))
        assert "pref-hotel" in pref_cited and "ack-fill" not in pref_cited, pref_packet

        ubiq_packet = store.ask(q_ubiquity, "auto").packet
        assert not ubiq_packet["items"], ubiq_packet

        dpapi_packet = store.ask(q_dpapi, "auto").packet
        dpapi_cited = set().union(*(store._carried(item) for item in dpapi_packet["items"]))
        assert "dpapi-impl" in dpapi_cited and "ubiquity-noise" not in dpapi_cited, dpapi_packet
    finally:
        store.close()
