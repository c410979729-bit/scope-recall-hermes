"""Regression checks for candidate admission and bounded channel collection."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest
from scope_recall.core import recall_channels
from scope_recall.core.deadline import current_request_deadline
from scope_recall.core.recall_channels import ChannelBudget, RecallChannels
from scope_recall.core.recall_policy import RecallPolicy, asked_terms, asks_without_answering, query_has_specific_anchor
from scope_recall.core.retrieval import CandidateRef, SearchContext
from scope_recall.core.retrieval_storage import RetrievalStorage
from scope_recall.core.schema import LEXICAL_STATEMENTS

from tests.v11_support import context, recall_request

CORPUS_SIZE = 419_000


@pytest.mark.parametrize(
    ("query", "topic", "frequencies"),
    [
        ("我有多少电脑", ("电脑",), {"我有": 16_000, "有多": 761, "少电": 88, "电脑": 6_641}),
        ("我有多少台电脑", ("电脑",), {"我有": 16_000, "有多": 761, "台电": 42, "电脑": 6_641}),
        ("我家里有多少台服务器", ("服务", "务器"), {"我家": 900, "家里": 2_400, "服务": 18_808, "务器": 8_916}),
        ("服务器有多少台", ("服务", "务器"), {"服务": 18_808, "务器": 8_916, "少台": 55}),
        ("我有多少服务器", ("服务", "务器"), {"我有": 16_000, "有多": 761, "服务": 18_808, "务器": 8_916}),
    ],
)
def test_frequent_topic_enters_vector_and_reviewed_lexical_pools(tmp_path, monkeypatch, query, topic, frequencies):
    policy = RecallPolicy(vector_threshold=0.70)
    vector = CandidateRef("event", "event-answer", 1, "vector", vector_score=0.747, matched_query_terms=topic)
    assert set(asked_terms(query)) == set(topic)
    assert query_has_specific_anchor(query, frequencies, CORPUS_SIZE)
    assert policy.automatic_admission(vector, query, term_frequencies=frequencies, corpus_size=CORPUS_SIZE)
    for score, terms, expected in ((0.699, topic, False), (0.747, topic[1:], False), (0.99, (), True)):
        hit = replace(vector, vector_score=score, matched_query_terms=terms)
        assert policy.automatic_admission(hit, query, term_frequencies=frequencies, corpus_size=CORPUS_SIZE) is expected

    search = SearchContext.from_request(
        recall_request(query=query), context(tmp_path), now="2026-01-01T00:00:00Z", deadline=100
    )
    monkeypatch.setattr(recall_channels, "_corpus_term_stats", lambda *args, **kwargs: (frequencies, CORPUS_SIZE))
    reader = RecallChannels(None, policy=policy, gatekeeper=object())
    lexical = replace(vector, source="lexical", vector_score=None)
    assert reader._automatic_floor(None, lexical, search, [])
    assert not reader._automatic_floor(None, replace(lexical, matched_query_terms=topic[1:]), search, [])
    assert not RecallChannels(None, policy=policy)._automatic_floor(None, lexical, search, [])
    claim = replace(lexical, kind="claim", source="claim_lexical")
    assert policy.automatic_admission(claim, query, term_frequencies=frequencies, corpus_size=CORPUS_SIZE)


def test_progress_and_corpus_wide_terms_do_not_anchor_even_at_high_cosine():
    policy = RecallPolicy(vector_threshold=0.70)
    for query, frequencies in (
        ("目前什么进度了", {"目前": 5_902, "进度": 4_318, "度了": 223, "什么": 12_683}),
        ("电脑", {"电脑": 35_000}),
    ):
        assert not query_has_specific_anchor(query, frequencies, CORPUS_SIZE)
        vector = CandidateRef("event", "event-other", 1, "vector", vector_score=0.99, matched_query_terms=())
        assert not policy.automatic_admission(vector, query, term_frequencies=frequencies, corpus_size=CORPUS_SIZE)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("你现在scoperecall里存了多少记忆", True),
        ("我们scoperecall的遗忘机制是不是还不够成熟", True),
        ("为什么刚刚说的记忆你就不记得了", True),
        ("目前什么进度了", True),
        ("有几台电脑；服务器能不能重启", True),
        ("几个实例？网关会不会掉线", True),
        ("家里有两台电脑。你想查哪台？", False),
        ("I have two computers. Which one?", False),
        ("你想查哪台？家里有两台电脑", False),
        ("不知道家里有多少电脑。你想查哪台？", False),
        ("去看下有多少电脑", False),
        ("我有几台电脑都放家里了", False),
        ("新系统已经在好几台服务器上稳定运行了半年。", False),
        ("前几台机器已经退役了", False),
        ("设备没有什么问题", False),
        ("什么都没发生", False),
    ],
)
def test_bare_questions_are_classified_sentence_by_sentence(text, expected):
    assert asks_without_answering(text) is expected


def test_single_term_lexical_work_is_independent_of_the_old_posting_tail(tmp_path):
    search = SearchContext.from_request(
        recall_request(query="电脑"), context(tmp_path), now="2026-01-01T00:00:00Z", deadline=100
    )
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        for statement in LEXICAL_STATEMENTS:
            conn.execute(statement)
        conn.executescript(
            "CREATE TABLE source_events(source_id INTEGER PRIMARY KEY,event_id TEXT,source_revision INTEGER,"
            "source_group_key TEXT,scope_id TEXT,project_id TEXT,branch_id TEXT,role TEXT,origin TEXT,"
            "source_original_origin TEXT,occurred_at TEXT,content TEXT,read_blocked INTEGER,suppressed INTEGER,"
            "UNIQUE(source_group_key,source_revision));"
            "CREATE TABLE object_blocks(object_kind TEXT,object_ref TEXT,read_blocked INTEGER,suppressed INTEGER);"
            "INSERT INTO lexical_terms VALUES(1,'电脑');"
            "INSERT INTO source_events VALUES(50000,'event-newest',1,'g1','TEST-scope',NULL,NULL,"
            "'user','human_direct',NULL,'2026-01-01','两台电脑',0,0);"
            "INSERT INTO source_events VALUES(50001,'event-other-scope',1,'g2','other',NULL,NULL,"
            "'user','human_direct',NULL,'2026-01-01','另一台电脑',0,0);"
            "INSERT INTO lexical_postings VALUES(1,50000),(1,50001);"
        )
        tx = SimpleNamespace(_check=lambda: conn)
        steps = 0

        def count_steps():
            nonlocal steps
            steps += 1_000
            return 0

        work = []
        for start, end in ((1, 6642), (6642, 45_001)):
            conn.executemany("INSERT INTO lexical_postings VALUES(1,?)", ((row,) for row in range(start, end)))
            steps = 0
            conn.set_progress_handler(count_steps, 1_000)
            found = RetrievalStorage().lexical(tx, search, limit=6)
            conn.set_progress_handler(None, 0)
            assert [item.ref for item in found] == ["event-newest"]
            assert found[0].matched_query_terms == ("电脑",)
            work.append(steps)
        # The index can gain a level as rows are inserted. Its old tail must
        # not turn into proportional work in the recall statement.
        assert 0 < min(work) <= max(work) < 300_000 and abs(work[1] - work[0]) <= 2_000, work
        framed = replace(search, query="我有多少电脑")
        assert [hit.ref for hit in RetrievalStorage().lexical(tx, framed, limit=6)] == ["event-newest"]

        def remembered(key, load):
            return CORPUS_SIZE if key == ("lexical_corpus_size",) else load()

        tx.remembered = remembered
        freqs, corpus_size = recall_channels._corpus_term_stats(tx, framed.query)
        assert freqs == {"电脑": 33_520}
        assert not query_has_specific_anchor(framed.query, freqs, corpus_size)


def test_lexical_sql_interrupt_preserves_claim_recent_and_prefetched_vector(tmp_path, monkeypatch):
    rows = 0
    calls = []
    policy = RecallPolicy(vector_threshold=0.70)
    search = SearchContext.from_request(
        recall_request(query="Orchard", mode="current"),
        context(tmp_path),
        now="2026-01-01T00:00:00Z",
        deadline=1.0,
    )
    prefetched = SimpleNamespace(query=search.query)
    candidate = CandidateRef(
        "event",
        "event-vector",
        1,
        "vector",
        vector_id="vector-1",
        embedding_space=policy.embedding_space_id,
        vector_score=0.91,
    )

    def tick():
        nonlocal rows
        rows += 1
        return 1

    def slow_lexical(tx, context, *, limit):
        calls.append("lexical")
        bound = current_request_deadline()
        if bound is not None:
            assert bound.deadline_monotonic == context.deadline
        tx._check().execute(
            "WITH RECURSIVE work(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM work WHERE tick() LIMIT 10000) "
            "SELECT count(*) FROM work"
        ).fetchone()
        pytest.fail("lexical SQL finished without a deadline interrupt")

    def later(name):
        def load(tx, context, *, limit):
            calls.append(name)
            return ()

        return load

    def vector_search(context, *, limit, remaining_seconds, prefetched):
        calls.append("vector")
        assert prefetched is early and remaining_seconds > 0
        return (candidate,)

    early = prefetched
    storage = SimpleNamespace(exact=later("exact"), lexical=slow_lexical, claims=later("claim"), recent=later("recent"))
    channels = RecallChannels(
        None,
        policy=policy,
        clock=SimpleNamespace(monotonic=lambda: rows / 1000),
        storage_reader=storage,
        vector_port=SimpleNamespace(search=vector_search),
    )
    monkeypatch.setattr(recall_channels, "_INTERRUPT_STEPS", 100)
    gaps = []
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.create_function("tick", 0, tick)
        found = channels._collect(
            SimpleNamespace(_check=lambda: conn),
            search,
            gaps,
            seen=set(),
            budget=ChannelBudget(search.limits),
            prefetched=prefetched,
        )
    assert calls == ["exact", "lexical", "claim", "recent", "vector"]
    assert [hit.ref for hit in found] == [candidate.ref]
    assert 500 <= rows < 550
    assert "deadline_exceeded_lexical" in gaps
    assert "deadline_exceeded_collect" not in gaps


def test_conversational_inquiry_prefixes_preserve_compact_topics_and_dialectal_questions_filter():
    from scope_recall.core.recall_policy import RecallPolicy, asked_terms, asks_without_answering, compact_topic_terms
    from scope_recall.core.retrieval import CandidateRef

    for query in ("顺便问一下，我有多少电脑", "帮我查一下我有多少台电脑", "我想问一下我有多少电脑"):
        assert asked_terms(query) == ("电脑",), query
        assert compact_topic_terms(query) == ("电脑",), query
    assert asked_terms("请问我有多少服务器") == ("务器", "服务")
    assert compact_topic_terms("请问我有多少服务器") == ("务器", "服务")
    assert "查询" in asked_terms("查询慢的原因是什么")
    assert "确认" in asked_terms("身份确认逻辑是什么")

    policy = RecallPolicy()
    hit = CandidateRef(
        kind="event",
        ref="event-computers",
        revision=1,
        source="lexical",
        lexical_score=1.0,
        matched_query_terms=("电脑",),
    )
    assert policy.lexical_admission(hit, "顺便问一下，我有多少电脑") == (True, None)
    assert (
        policy.automatic_admission(
            hit,
            "顺便问一下，我有多少电脑",
            term_frequencies={"电脑": 4812, "顺便": 300, "便问": 50},
            corpus_size=420_000,
            allow_common_topic=True,
        )
        is True
    )
    assert (
        policy.automatic_admission(
            hit,
            "顺便问一下，我有多少电脑",
            term_frequencies={"电脑": 4812, "顺便": 300, "便问": 50},
            corpus_size=420_000,
            allow_common_topic=False,
        )
        is False
    )

    assert asks_without_answering("那个，记忆里有不有关于我dimit服务器的信息 ") is True
    assert asks_without_answering("目前你已经知道的我有几个服务器？我看下有不有漏掉的") is True
    assert asks_without_answering("我先看一下有没有报错。") is False
