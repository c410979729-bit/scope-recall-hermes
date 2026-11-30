"""Automatic injection needs channel evidence and a prompt that needs memory."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest
from scope_recall.adapters.clients.hermes_resident import bounded_hermes_prompt
from scope_recall.adapters.clients.prompt_recall import extract_prompt_recall_query
from scope_recall.core.auto_recall import automatic_query_topic, automatic_recall_skip_reason, compact_pasted_query
from scope_recall.core.recall_policy import (
    RecallPolicy,
    is_memory_diagnostic_meta,
    numbered_link_conflict,
    numbered_links,
    rrf_score,
)
from scope_recall.core.retrieval import CandidateRef, SearchContext

from tests.contract.test_autonomous_context import app, task
from tests.contract.test_recall_admission import _app, _candidate, _capture, recall
from tests.contract.test_recall_dating_and_order import _say
from tests.v11_support import recall_request, source_event


def test_explicit_recall_never_sends_inline_private_text_to_vector_port(tmp_path):
    core, ctx, vectors = _app(tmp_path)
    _capture(core, ctx, "TEST-seed-private-query", "TEST visible topic.")
    recall(core, ctx, query="TEST visible <private>TEST secret sentinel</private> topic", mode="current")
    assert vectors.calls
    assert "TEST secret sentinel" not in vectors.calls[0]["query"]


def test_one_common_identifier_is_below_floor_but_explicit_recall_keeps_it(tmp_path):
    core, ctx, _ = _app(tmp_path)
    source = _capture(core, ctx, "one-word", "2a invoice archive")
    result = core.recall_packet(ctx, recall_request(query="2a telescope lens"))
    assert result["items"] == []
    assert "auto_relevance_below_floor:lexical:1" in result["gaps"]
    explicit = recall(core, ctx, query="2a telescope lens", mode="current")
    assert source.ref in {item.ref for item in explicit.items}
    explicit_auto = core.recall_packet(
        ctx, recall_request(query="2a telescope lens"), background_without_evidence=False
    )
    assert source.ref in {item["ref"] for item in explicit_auto["items"]}
    assert not any(gap.startswith("auto_relevance_below_floor:") for gap in explicit_auto["gaps"])


def test_explicit_auto_lookup_can_search_a_mid_session_continuation(tmp_path):
    core, ctx, vectors = _app(tmp_path)
    source = _capture(core, ctx, "earlier-task", "continue the synthetic poster")
    assert not core.recall_packet(ctx, recall_request(query="continue"))["items"]
    assert not vectors.calls
    explicit = core.recall_packet(ctx, recall_request(query="continue"), background_without_evidence=False)
    assert source.ref in {item["ref"] for item in explicit["items"]}
    assert vectors.calls


def test_strong_channel_and_exact_reference_can_qualify_a_weak_lexical_hit(tmp_path, monkeypatch):
    core, ctx, vectors = _app(tmp_path)
    source = _capture(core, ctx, "weak-seed", "2a invoice archive")
    vectors.candidates = (_candidate(source),)
    assert source.ref in {item.ref for item in recall(core, ctx, query="2a telescope lens").items}
    vectors.candidates = ()
    monkeypatch.setattr(
        core.recall_pipeline.storage_reader, "related", lambda *a, **k: pytest.fail("weak seed expanded")
    )
    assert not recall(core, ctx, query="2a telescope lens").items
    monkeypatch.undo()
    exact = recall(core, ctx, query="2a telescope lens", focus_refs=(f"{source.ref}@1",))
    assert source.ref in {item.ref for item in exact.items}


@pytest.mark.parametrize(
    "query,content",
    [("window", "window pigeon"), ("window bird", "window bird pigeon"), ("我家窗外有什么", "我窗外有只鸽子")],
)
def test_short_questions_retain_matching_terms(tmp_path, query, content):
    core, ctx, _ = _app(tmp_path)
    source = _capture(core, ctx, "short", content)
    result = recall(core, ctx, query=query)
    assert source.ref in {item.ref for item in result.items}


def test_each_lexical_answer_qualifies_independently_of_an_echo(tmp_path):
    core, ctx, _ = _app(tmp_path)
    query = "What is the orchard sprinkler pressure?"
    answer = _capture(core, ctx, "pressure-answer", "The sprinkler pressure is forty psi.")
    assert answer.ref in {item["ref"] for item in core.recall_packet(ctx, recall_request(query=query))["items"]}
    echo = _capture(core, replace(ctx, session_id="TEST-earlier-question"), "pressure-echo", query)
    result = core.recall_packet(ctx, recall_request(query=query))
    assert answer.ref in {item["ref"] for item in result["items"]}
    assert echo.ref not in {item["ref"] for item in result["items"]}


def test_a_weak_long_message_cannot_lift_its_reply_above_a_strong_answer(tmp_path, monkeypatch):
    core, ctx, vectors = _app(tmp_path)
    document = _say(
        core,
        ctx,
        "orchard sprinkler " + "合成文档内容。" * 1000,
        origin="human_direct",
        role="user",
        when="2026-09-01T09:00:00Z",
        key="TEST-manual",
    )
    reply = _say(
        core,
        ctx,
        "First I check where each rule file is.",
        origin="assistant_visible",
        role="assistant",
        when="2026-09-01T09:00:12Z",
        key="TEST-manual-reply",
    )
    answer = _capture(core, replace(ctx, session_id="TEST-pressure-answer"), "strong-answer", "Set it to forty psi.")
    seed = CandidateRef(
        "event", document.ref, 1, "lexical", rank=11, lexical_score=2.0, matched_query_terms=("orchard", "sprinkler")
    )
    monkeypatch.setattr(core.recall_pipeline.storage_reader, "lexical", lambda *a, **k: (seed,))
    leading = [
        _capture(
            core,
            replace(ctx, session_id=f"TEST-leading-{index}"),
            f"leading-{index}",
            f"Synthetic direct evidence {index}.",
        )
        for index in range(2)
    ]
    vectors.candidates = (*(_candidate(source) for source in leading), _candidate(answer, score=0.84))
    reader = replace(ctx, session_id="TEST-pressure-reader")
    result = core.recall_packet(reader, recall_request(query="orchard sprinkler operating pressure", max_items=5))
    refs = {item["ref"] for item in result["items"]}
    assert answer.ref in refs, result
    assert reply.ref not in refs, result


@pytest.mark.parametrize("path", ["ordinary", "echo", "shared_echo"])
def test_turn_reply_score_inherits_only_an_ordinary_seed_bound(tmp_path, monkeypatch, path):
    core, ctx, _ = _app(tmp_path)
    question = _say(
        core,
        ctx,
        "synthetic orchard sprinkler manual",
        origin="human_direct",
        role="user",
        when="2026-09-01T09:00:00Z",
        key="TEST-score-question",
    )
    reply = _say(
        core,
        ctx,
        "The valve is beside the gate.",
        origin="assistant_visible",
        role="assistant",
        when="2026-09-01T09:00:12Z",
        key="TEST-score-reply",
    )
    seed = CandidateRef("event", question.ref, 1, "lexical", rank=11, fusion_score=rrf_score((11,)))
    seeds, echoes = ((seed,), ()) if path == "ordinary" else ((), (seed,))
    if path == "shared_echo":
        seeds = (replace(seed, ref="TEST-ordinary-seed", rank=3, fusion_score=rrf_score((3,))),)
        monkeypatch.setattr(
            core.recall_pipeline.storage_reader,
            "turn_replies",
            lambda *args: (CandidateRef("event", reply.ref, 1, "recent_raw", rank=1),),
        )
    search = SearchContext.from_request(
        recall_request(query="orchard sprinkler operating pressure"), ctx, now=core.clock.utc_now(), deadline=102.0
    )
    with core.storage.read(ctx) as tx:
        expanded = core.recall_pipeline._expand(tx, search, seeds, [], echoes=echoes)
    candidate = next(candidate for candidate in expanded if candidate.ref == reply.ref)
    assert candidate.fusion_score == (seed.fusion_score if path == "ordinary" else rrf_score((2,)))


def test_multi_topic_question_retains_each_lexical_answer(tmp_path):
    core, ctx, _ = _app(tmp_path)
    queue = _capture(core, ctx, "queue", "Onyx 自研的队列换成了托管队列。")
    audit = _capture(core, ctx, "audit", "Onyx 的管理接口开启了审计日志。")
    result = recall(core, ctx, query="替换 Onyx 自研的队列和给 Onyx 管理接口开审计日志，我们先做的是哪个？")
    assert {queue.ref, audit.ref} <= {item.ref for item in result.items}


def test_attachment_terms_do_not_dilute_an_independently_matched_question(tmp_path):
    core, ctx, _ = _app(tmp_path)
    source = _capture(core, ctx, "project-owner", "TEST 白鹭项目的负责人是 KZ-42。")
    attachment = "".join(chr(0x4E00 + index) for index in range(180))
    result = recall(core, ctx, query=f"白鹭项目的负责人 KZ-42 是谁？下面是附件：\n{attachment}")
    assert source.ref in {item.ref for item in result.items}


def test_vector_floor_is_independent_of_lexical_coverage_and_admission(tmp_path):
    core, ctx, vectors = _app(tmp_path)
    source = _capture(core, ctx, "semantic", "quiet aviary")
    vectors.candidates = (_candidate(source, score=0.95),)
    assert source.ref in {item.ref for item in recall(core, ctx, query="violet lantern").items}
    core.recall_pipeline.policy = RecallPolicy(vector_threshold=0.8, auto_vector_threshold=0.9)
    vectors.candidates = (_candidate(source, score=0.85),)
    result = core.recall_packet(ctx, recall_request(query="violet lantern"))
    assert result["items"] == []
    assert "auto_relevance_below_floor:vector:1" in result["gaps"]
    explicit_auto = core.recall_packet(ctx, recall_request(query="violet lantern"), background_without_evidence=False)
    assert source.ref in {item["ref"] for item in explicit_auto["items"]}
    assert source.ref in {item.ref for item in recall(core, ctx, query="violet lantern", mode="current").items}


@pytest.mark.parametrize(
    "query",
    [
        "继续",
        "好的",
        "按你推荐的办",
        "删除了吗",
        "codex在开始跑了吗",
        "太棒了！",
        "Thanks!",
        "go ahead",
        "Is it done?",
        "Great job, continue!",
        "Continue, thanks",
        "继续，谢谢",
        "Thanks, continue",
        "继续，谢谢，进度如何？",
        "可以，按照你说的设置",
        "好，按你建议的来",
        "按你推荐的改",
        "按照你刚才说的弄吧",
        "删除了吗\n",
        "删除了吗\r\n  ",
    ],
)
def test_mid_session_conversation_starts_no_embedding_or_search(tmp_path, monkeypatch, query):
    core, ctx, vectors = _app(tmp_path)
    _capture(core, ctx, "earlier", "Please prepare a synthetic poster.")
    current = _capture(core, ctx, "current", query)
    monkeypatch.setattr(vectors, "prefetch_query", lambda *a, **k: pytest.fail("embedding requested"), raising=False)
    monkeypatch.setattr(core.recall_pipeline.storage_reader, "lexical", lambda *a, **k: pytest.fail("search requested"))
    result = core.recall_packet(ctx, recall_request(query=query), current_source_refs=(f"{current.ref}@1",))
    assert result["items"] == []
    assert any(gap.startswith("auto_recall_skipped:") for gap in result["gaps"])
    assert vectors.calls == []


@pytest.mark.parametrize("query", ["继续", "还有什么没做完的吗？", "这个如何修"])
def test_first_prompt_continues_grounded_task_after_current_prompt_capture(app, query):
    core, ctx = app
    ctx = replace(ctx, task_anchor="TEST-active-task")
    episode = task(core, ctx, "TEST 海报排版还未完成")
    fresh = replace(ctx, session_id="TEST-new-session", task_anchor=None)
    _capture(core, fresh, "notice", "A synthetic assistant notice.", origin="assistant_visible")
    current = _capture(core, fresh, "first", query)
    result = core.recall_packet(fresh, recall_request(query=query), current_source_refs=(f"{current.ref}@1",))
    assert episode.ref in {item["ref"] for item in result["items"]}
    assert not any(gap.startswith("auto_recall_skipped:") for gap in result["gaps"])


def test_first_unfinished_question_requires_one_grounded_task_in_its_project(app):
    core, ctx = app
    query = "还有什么没做完的吗？"
    reader = replace(ctx, session_id="TEST-new-session")
    for project in (None, "TEST-other-project"):
        task(core, replace(ctx, project_id=project, task_anchor="TEST-foreign"), "TEST unrelated translation")
    assert not core.recall_packet(reader, recall_request(query=query))["items"]
    first = task(core, replace(ctx, task_anchor="TEST-layout"), "TEST layout still needs approval")
    packet = core.recall_packet(reader, recall_request(query=query))
    assert [item["ref"] for item in packet["items"]] == [first.ref]
    assert not core.recall_packet(reader, recall_request(query="测试，在吗？"))["items"]
    task(core, replace(ctx, task_anchor="TEST-colour"), "TEST colour still needs approval")
    assert not core.recall_packet(reader, recall_request(query=query))["items"]


def test_exact_task_anchor_survives_a_crowded_project(app):
    core, ctx = app
    target = replace(ctx, task_anchor="TEST-layout")
    episode = task(core, target, "TEST verify the poster layout")
    for index in range(24):
        task(core, replace(ctx, task_anchor=f"TEST-other-{index}"), f"TEST inspect pump {index}")
    reader = replace(target, session_id="TEST-new-session")
    query = recall_request(query="还有什么没做完的吗？")
    assert [item["ref"] for item in core.recall_packet(reader, query)["items"]] == [episode.ref]
    assert not core.recall_packet(replace(reader, task_anchor="TEST-new-anchor"), query)["items"]


def test_two_grounded_segments_for_the_same_anchor_are_ambiguous(app, monkeypatch):
    from scope_recall.core.episode_storage import Episodes

    core, ctx = app
    anchored = replace(ctx, task_anchor="TEST-layout")
    task(core, anchored, "TEST verify the poster dimensions")
    # Advance to the next real segment without capturing 200 unrelated events.
    monkeypatch.setattr(Episodes, "_segment_index", lambda self, series: 1)
    task(core, anchored, "TEST prepare the print proof")
    reader = replace(anchored, session_id="TEST-new-session")
    assert not core.recall_packet(reader, recall_request(query="继续"))["items"]


@pytest.mark.parametrize("prompt", ["还有什么没做完的吗？", "继续"])
def test_first_followup_requires_a_project_when_each_session_has_its_own_task_anchor(app, prompt):
    core, ctx = app
    old = replace(ctx, project_id="TEST-orchard", task_anchor="TEST-old-session-task", project_root="/test/orchard")
    reader = replace(old, session_id="TEST-new-session", task_anchor="TEST-new-session-task")
    episode = task(core, old, "TEST verify the poster dimensions")
    task(core, replace(old, project_id="TEST-other-project", task_anchor="TEST-other"), "TEST replace pump")
    query = recall_request(query=prompt)
    assert [item["ref"] for item in core.recall_packet(reader, query)["items"]] == [episode.ref]
    for identity in ("local", "unverified", "remote"):
        assert not core.recall_packet(replace(reader, project_id=None, project_identity=identity), query)["items"]


@pytest.mark.parametrize(
    "query",
    [
        "这个如何修",
        "那怎么修这个问题？",
        "How do we fix this?",
        "还有什么没做完的吗？",
        "测试，在吗？",
        "全部停止！然后升级",
    ],
)
def test_unanchored_prompt_does_not_inject_another_tasks_strong_match(tmp_path, query):
    core, ctx, vectors = _app(tmp_path)
    unrelated = _capture(core, ctx, "past-task", "旧任务：修理水泵以后，升级温室控制器。")
    vectors.candidates = (_candidate(unrelated, score=0.99),)
    for reader in (ctx, replace(ctx, session_id="fresh")):
        packet = core.recall_packet(reader, recall_request(query=query))
        assert not packet["items"], packet["items"]
        assert "auto_recall_skipped:unanchored_followup" in packet["gaps"]
    assert not vectors.calls
    explicit = core.recall_packet(ctx, recall_request(query=query), background_without_evidence=False)
    assert unrelated.ref in {item["ref"] for item in explicit["items"]}


@pytest.mark.parametrize("status_first", [True, False])
def test_mixed_prompt_searches_its_topic_and_keeps_a_cross_session_answer(tmp_path, status_first):
    core, ctx, vectors = _app(tmp_path)
    status, topic = "还有什么没做完的吗？", "白鹭温室的喷头压力是多少？"
    query = status + topic if status_first else topic + status
    wrong = _capture(core, ctx, "unrelated-status", "还有什么没做完的吗？旧画册的插图没做完。")
    echo = _capture(core, ctx, "old-question", query)
    answer = _capture(core, ctx, "greenhouse", "白鹭温室的喷头压力是四十千帕。")
    packet = core.recall_packet(replace(ctx, session_id="new-reader"), recall_request(query=query))
    assert vectors.calls[0]["query"] == "白鹭温室的喷头压力是多少？"
    refs = {item["ref"] for item in packet["items"]}
    assert answer.ref in refs
    assert refs.isdisjoint({wrong.ref, echo.ref})
    vectors.calls.clear()
    core.recall_packet(ctx, recall_request(query=query), background_without_evidence=False)
    assert vectors.calls[0]["query"] == query


@pytest.mark.parametrize(
    "query,topic",
    [
        ("这个如何修复 Atlas？", "这个如何修复 Atlas？"),
        ("怎么修这个问题，别动 core/recall.py？", "怎么修这个问题，别动 core/recall.py？"),
        ("这个怎么修？只看 https://board.example/tickets/17", "这个怎么修？只看 https://board.example/tickets/17"),
        ("白鹭温室用什么系统？然后升级。", "白鹭温室用什么系统？然后升级。"),
        ("上次温室排水是怎么修的？", "上次温室排水是怎么修的？"),
        ("测试环境的端口是多少？", "测试环境的端口是多少？"),
        ("白鹭温室漏水了。怎么修这个问题？", "白鹭温室漏水了。怎么修这个问题？"),
        ("Great.Basin is the project name", "Great.Basin is the project name"),
        ("Thanks. .env.example is missing", ".env.example is missing"),
        ("好的。/opt/orchard 如何安装？", "好的。/opt/orchard 如何安装？"),
        ("OK, see https://board.example/t/17?a=1&b=2#Here", "see https://board.example/t/17?a=1&b=2#Here"),
        ("选项1，顺便查一下 Orchard 端口是多少？", "顺便查一下 Orchard 端口是多少？"),
        ("选项1，顺便问下 Orchard 端口是多少？", "顺便问下 Orchard 端口是多少？"),
        ("Option 1, what port does Orchard listen on?", "what port does Orchard listen on?"),
        ("Option 1, also what port does Orchard use?", "also what port does Orchard use?"),
        ("Option 1, what was its timeout?", "Option 1, what was its timeout?"),
        ("Option 1, what about the timeout?", "Option 1, what about the timeout?"),
        ("Option 1, what port?", "Option 1, what port?"),
        ("Option 1, what are the risks?", "Option 1, what are the risks?"),
        ("Option 1, timeout?", "Option 1, timeout?"),
        ("Option 1, what's the timeout?", "Option 1, what's the timeout?"),
        ("Option 1, why?", "Option 1, why?"),
        ("选项1，端口呢？", "选项1，端口呢？"),
        ("选项1，什么端口？", "选项1，什么端口？"),
        ("选项1，什么时候上线？", "选项1，什么时候上线？"),
        ("选项1，怎么办？", "选项1，怎么办？"),
        ("选项1，后者的端口呢？", "选项1，后者的端口呢？"),
        ("方案A的成本是多少？", "方案A的成本是多少？"),
        ("What is option 1's timeout?", "What is option 1's timeout?"),
    ],
)
def test_conversational_prefix_preserves_the_literal_topic(query, topic):
    assert automatic_query_topic(query) == topic
    assert automatic_recall_skip_reason(query) is None


@pytest.mark.parametrize("ending", ["", "!"])
def test_numbered_links_do_not_cross_to_another_record_in_the_same_collection(tmp_path, ending):
    core, ctx, vectors = _app(tmp_path)
    wanted = "https://board.example/orchard/tickets/42017"
    other = "https://board.example/orchard/tickets/42018"
    query = f"查一下这个工单的解决办法 {wanted}{ending}"
    wrong = _capture(core, ctx, "wrong-ticket", f"这个工单的解决办法是换皮带。{other}")
    right = _capture(core, replace(ctx, session_id="right"), "right-ticket", f"这个工单要换轴承。{wanted}?view=full")
    answer = _capture(core, replace(ctx, session_id="notes"), "maintenance", "换轴承后，喷头的压力恢复到四十千帕。")
    vectors.candidates = (_candidate(wrong, score=0.99), _candidate(right, score=0.95), _candidate(answer))
    packet = core.recall_packet(replace(ctx, session_id="reader"), recall_request(query=query))
    assert {right.ref, answer.ref} <= {item["ref"] for item in packet["items"]}
    assert all(other not in item["content"] for item in packet["items"]), packet["items"]
    explicit = core.recall_packet(ctx, recall_request(query=query), background_without_evidence=False)
    assert wrong.ref in {item["ref"] for item in explicit["items"]}


def test_numbered_link_veto_accepts_either_comparison_target_and_supporting_prose():
    first, second = "https://board.example/Atlas/issues/17", "https://board.example/Atlas/issues/18"
    search = numbered_links(f"Compare {first} and {second}")
    assert not numbered_link_conflict(search, second + "#reply")
    assert not numbered_link_conflict(search, "The pump bearing needs replacement.")
    assert not numbered_link_conflict(search, "See the manual at https://docs.example/chapters/42")
    assert not numbered_link_conflict(search, "https://board.example/atlas/issues/17")
    assert not numbered_link_conflict(search, "https://board.example/atlas/issues/19")
    assert numbered_link_conflict(
        numbered_links("https://board.example/Atlas!/issues/17!"), "https://board.example/Atlas!/issues/19"
    )
    assert numbered_link_conflict(search, "https://board.example/Atlas/issues/19的维修记录。")
    assert numbered_link_conflict(search, "https://board.example/Atlas/issues/19/files")


@pytest.mark.parametrize(
    "candidate,conflicts",
    [
        ("https://github.com/CherryHQ/cherry-studio/issues/14250", False),
        ("https://github.com/orchard/another-repo/issues/6", False),
        ("https://github.com/another-owner/scope-recall/issues/6", False),
        ("https://mirror.example/orchard/scope-recall/issues/6", False),
        ("issues/6", False),
        ("https://github.com/Orchard/Scope-Recall/issues/6/files", True),
    ],
)
def test_issue_conflict_requires_the_same_host_owner_and_repository(candidate, conflicts):
    search = numbered_links("https://github.com/orchard/scope-recall/issues/5")
    assert numbered_link_conflict(search, candidate) is conflicts


def test_repository_case_does_not_change_a_records_identity():
    mixed = "https://github.com/CherryHQ/cherry-studio/issues/14250"
    alias = "https://github.com/cherryhq/Cherry-Studio/issues/14250#reply"
    assert numbered_links(mixed) == numbered_links(alias)
    assert not numbered_link_conflict(numbered_links(mixed), alias)


def test_chinese_text_ends_numbered_links_without_a_space():
    first = "https://github.com/orchard/scope-recall/issues/5"
    second = "https://github.com/CherryHQ/cherry-studio/issues/14250"
    assert numbered_links(f"{first}和{second}里的讨论") == numbered_links(first) | numbered_links(second)
    assert numbered_links(f"{first}more") == set()


@pytest.mark.parametrize("nominate", [True, False])
def test_status_links_bind_the_post_across_handles_hosts_and_media_views(tmp_path, nominate):
    core, ctx, vectors = _app(tmp_path)
    query = "https://x.com/orchard42/status/42017里说的是什么？"
    wrong = _capture(core, ctx, "wrong-post", "旧帖说要换皮带 https://twitter.com/pump/status/42018/photo/1")
    right = _capture(core, ctx, "right-post", "帖子说要换轴承 https://twitter.com/i/web/status/42017")
    if nominate:
        vectors.candidates = (_candidate(wrong, score=0.99), _candidate(right, score=0.95))
    packet = core.recall_packet(replace(ctx, session_id="reader"), recall_request(query=query))
    assert right.ref in {item["ref"] for item in packet["items"]}
    assert all("42018" not in item["content"] for item in packet["items"])
    explicit_req = {**recall_request(query=query), "mode": "current"}
    explicit_packet = core.recall_packet(
        replace(ctx, session_id="reader"), explicit_req, background_without_evidence=False
    )
    assert right.ref in {item["ref"] for item in explicit_packet["items"]}


@pytest.mark.parametrize(
    "query",
    [
        "我是谁",
        "我以前删除了吗",
        "我喜欢什么",
        "Who am I?",
        "What did we delete?",
        "继续查找我的偏好",
        "Is Orchard running?",
        "Thanks, what is my preferred editor?",
        "Continue, thanks, and check the orchard pressure",
        "继续，谢谢，检查喷头压力",
        "按你说的设置喷头压力",
        "可以，按你建议的改配置文件",
    ],
)
def test_owner_past_and_named_topic_questions_are_not_skipped(tmp_path, query):
    core, ctx, _ = _app(tmp_path)
    _capture(core, ctx, "earlier", "synthetic session context")
    with core.storage.read(ctx) as tx:
        assert automatic_recall_skip_reason(query, tx=tx, context=ctx) is None


@pytest.mark.parametrize("query,reason", [("", "blank_prompt"), ("  ", "blank_prompt"), (" /help", "slash_command")])
def test_input_only_skips_need_no_session(query, reason):
    assert automatic_recall_skip_reason(query) == reason


@pytest.mark.parametrize(
    "query",
    [
        "选项1",
        "选项一",
        "选项A",
        "选1",
        "选A",
        "选择1",
        "选择A",
        "方案1",
        "方案一",
        "方案A",
        "第一个",
        "第1个",
        "第二个",
        "第2个",
        "第三个",
        "最后一个",
        "就选1",
        "就第一个",
        "就选第一个吧",
        "就选项1就行",
        "就方案A好了",
        "好的，选项2",
        "Option 1",
        "option one",
        "option five",
        "option third",
        "Plan B",
        "plan three",
        "go with option 2",
        "go with #1",
        "choose 1",
        "choose #1",
        "pick A",
        "pick #2",
        "the first one",
    ],
)
def test_bare_option_selections_skip_even_in_the_first_turn(query):
    assert automatic_recall_skip_reason(query) == "unanchored_followup"


@pytest.mark.parametrize("query", ["Option A?  ", "选项1？", "第一个？", "choose 1?", "好的，选项2？", "#1"])
def test_option_questions_and_bare_issue_refs_remain_searchable(query):
    assert automatic_recall_skip_reason(query) is None
    assert automatic_query_topic(query).strip() == query.strip()


@pytest.mark.parametrize(
    "query",
    [
        "帮我把这个按钮向左移 4 像素，颜色调浅一点",
        "Move this button 4px left and make the color lighter",
        "Move this button left by 1.5rem",
        "Move this button up by 12pt",
        "Move this button 2em up",
        "Move this button left by 50%",
        "Make this card 4px wider",
        "Set this button's padding to 4px",
        "把这个图标向右移4px",
        "把这个图标缩小 2 像素",
        "把这里的字体稍微放大一号，间距也拉宽一点",
        "把字体调大一点",
        "Make this font slightly larger and widen the spacing",
        "make the border slightly lighter",
        "align left; set its opacity to 50%",
        "选中的面板居中、内边距设为 8px",
        "把这个按钮的透明度降低一点",
    ],
)
def test_local_ui_edit_only_skips_without_a_bound_project(app, query):
    _, context = app
    assert automatic_recall_skip_reason(query) == "unanchored_followup"
    assert automatic_recall_skip_reason(query, context=replace(context, project_id=None)) == "unanchored_followup"
    assert automatic_recall_skip_reason(query, context=replace(context, project_id="TEST-orchard")) is None


@pytest.mark.parametrize(
    "query",
    [
        "这个按钮之前用的是什么颜色？",
        "这个按钮用的是什么颜色",
        "Move this button 4px left?",
        "帮我把这个按钮改成我喜欢的颜色",
        "Move this button 4px left as we decided last time",
        "把青鹭首页的按钮向左移 4 像素",
        "Change the Orchard header button color",
        "Move this button 4px left in settings_panel.py",
        "Move this button 4px left and update TEST-SRV-00015",
        "Move this button 4px left and export the Orchard design",
        "把字体调大一点，顺便检查 Orchard",
        "把字体调大一点，和之前的风格一致",
        "把字体调大一点，符合这份规范",
        "Make this font slightly larger and follow the brand style guide",
        "Make the border slightly lighter; use README.md",
        "Make the border slightly lighter in v2",
        "Set button_primary padding to 8px",
        "Set the color to #ff00aa",
        "Make this font" + (" " * 200) + " slightly larger",
    ],
)
def test_ui_context_with_a_question_preference_or_named_target_remains_searchable(query):
    assert automatic_recall_skip_reason(query) is None


@pytest.mark.parametrize("indexed", [True, False], ids=["session-index", "before-index-initialization"])
def test_session_probe_finds_the_prior_turn_despite_another_sessions_traffic(tmp_path, indexed):
    from scope_recall.core.schema import SOURCE_SESSION_INDEX

    _, ctx, _ = _app(tmp_path)
    with sqlite3.connect(":memory:") as conn:
        conn.execute("""CREATE TABLE source_events(scope_id, occurred_at, event_id, source_revision,
                     session_id, entry_id, role, source_original_origin, origin,
                     project_id, branch_id, read_blocked, content_sha256)""")
        conn.execute("""CREATE INDEX source_scope_time
                     ON source_events(scope_id,occurred_at,event_id,source_revision)""")
        if indexed:
            conn.execute(SOURCE_SESSION_INDEX)
        conn.execute("CREATE INDEX source_content ON source_events(scope_id,role,content_sha256)")
        insert = """INSERT INTO source_events(scope_id,occurred_at,event_id,source_revision,session_id,entry_id,
            role,source_original_origin,origin,project_id,branch_id,read_blocked) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)"""
        conn.executemany(
            insert,
            (
                (
                    "TEST-scope",
                    str(index).zfill(8),
                    str(index),
                    1,
                    "TEST-other-session",
                    "local",
                    "user",
                    None,
                    "human_direct",
                    None,
                    None,
                    0,
                )
                for index in range(10000)
            ),
        )
        steps = []
        conn.set_progress_handler(lambda: steps.append(1) or 0, 100)
        tx = SimpleNamespace(_check=lambda: conn)
        assert automatic_recall_skip_reason("继续", tx=tx, context=ctx) is None
        if indexed:
            assert len(steps) < 150, "a first prompt must not scan every earlier human message in its scope"
        conn.execute(
            insert,
            ("TEST-scope", "", "TEST-earlier", 1, ctx.session_id, "local", "user", None, "human_direct", None, None, 0),
        )
        steps.clear()
        assert automatic_recall_skip_reason("还有什么没做完的吗？", tx=tx, context=ctx) == "unanchored_followup"
        if indexed:
            assert len(steps) < 150


def test_session_probe_obeys_the_deadline_and_releases_its_handler(tmp_path):
    from scope_recall.contracts import ContractError

    core, ctx, _ = _app(tmp_path)
    _capture(core, ctx, "prior", "Prepare a synthetic poster.")
    with core.storage.read(ctx) as tx:
        with pytest.raises(ContractError, match="DEADLINE_EXCEEDED"):
            automatic_recall_skip_reason("继续", tx=tx, context=ctx, deadline=99.0, clock=core.clock)
        assert tx._check().execute("SELECT 1").fetchone()[0] == 1


def test_session_probe_interrupts_an_inflight_statement(tmp_path):
    from scope_recall.contracts import ContractError

    _, ctx, _ = _app(tmp_path)
    ticks = iter(range(100))
    with sqlite3.connect(":memory:") as conn:

        class SlowProbe:
            set_progress_handler = conn.set_progress_handler

            def execute(self, *args):
                return conn.execute("""WITH RECURSIVE rows(n) AS (VALUES(1) UNION ALL
                                    SELECT n+1 FROM rows WHERE n<100000) SELECT sum(n) FROM rows""")

        tx = SimpleNamespace(_check=lambda: SlowProbe())
        with pytest.raises(ContractError, match="DEADLINE_EXCEEDED"):
            automatic_recall_skip_reason(
                "继续", tx=tx, context=ctx, deadline=3.0, clock=SimpleNamespace(monotonic=lambda: next(ticks))
            )
        assert SlowProbe().execute().fetchone()[0] == 5000050000


def _said_as(core, ctx, key, content, *, role):
    origin = "assistant_visible" if role == "assistant" else "human_direct"
    event = source_event(source_event_key=key, origin=origin, role=role, content=content)
    saved = core.record_event(
        replace(ctx, actor_origin=origin), event, scope_id=next(iter(ctx.allowed_scope_ids)), remaining_seconds=10
    )
    assert saved.durability == "persisted"
    return core.source(ctx, saved.event_refs[0].ref, 1)


def _embedded(core, *sources):
    """Finish the sources' embedding work, as the worker does once their vectors are written."""
    with closing(sqlite3.connect(core.storage.path)) as conn:
        conn.executemany(
            "UPDATE work_items SET state='done' WHERE work_type='embed' AND subject_ref=?",
            [(source.ref,) for source in sources],
        )
        conn.commit()


SEEDLINGS = "What watering schedule did we settle on for the tomato seedlings?"


def _passed_over(tmp_path, *, role="assistant", embedded=True, note=""):
    """A message whose words match ``SEEDLINGS`` and a vector search that ranked only something else, below the
    threshold."""
    core, ctx, vectors = _app(tmp_path)
    content = f"Tomato seedlings do best on a steady watering schedule.{note}"
    said = _said_as(core, ctx, "TEST-seedlings", content, role=role)
    other = _capture(core, ctx, "TEST-unrelated", "TEST an unrelated note about invoices.")
    if embedded:
        _embedded(core, said, other)
    vectors.candidates = (_candidate(other, score=0.3),)
    return core, ctx, vectors, said


def test_an_embedded_reply_the_vector_search_passed_over_is_filtered_by_gatekeeper(tmp_path):
    from scope_recall.core.recall_gatekeeper import GatekeeperVerdict

    core, ctx, _vectors, reply = _passed_over(tmp_path)

    class RejectingGatekeeper:
        def evaluate(self, request, *, remaining_seconds):
            return GatekeeperVerdict(
                backend="test-gatekeeper",
                kept_keys=(),
                decided_empty=True,
                rejected_reasons=tuple((f"{c.kind}:{c.key[1]}@{c.key[2]}", "irrelevant") for c in request.candidates),
            )

    core.recall_pipeline.gatekeeper = RejectingGatekeeper()
    automatic = core.recall_packet(ctx, recall_request(query=SEEDLINGS))
    explicit = recall(core, ctx, query=SEEDLINGS, mode="current")

    assert automatic["items"] == []
    assert "gate_decided_empty" in automatic["gaps"]
    assert reply.ref in {item.ref for item in explicit.items}


@pytest.mark.parametrize("case", ["not_embedded", "owner_message", "vector_unavailable", "identifier"])
def test_a_passed_over_lexical_hit_stays_when_meaning_could_not_judge_it(tmp_path, case):
    """A reply said a moment ago has no vector yet, the owner's own messages answer aggregate questions, a failed
    vector search ranked nothing, and an identifier is found by its words."""
    core, ctx, vectors, said = _passed_over(
        tmp_path,
        role="user" if case == "owner_message" else "assistant",
        embedded=case != "not_embedded",
        note=" SR4127 tracks it." if case == "identifier" else "",
    )
    query = SEEDLINGS
    if case == "vector_unavailable":

        def unavailable(*_args, **_kwargs):
            raise TimeoutError("TEST vector search timed out")

        vectors.search = unavailable
    if case == "identifier":
        query = "What watering schedule did SR4127 set for the tomato seedlings?"

    automatic = core.recall_packet(ctx, recall_request(query=query))

    assert said.ref in {item["ref"] for item in automatic["items"]}, automatic["gaps"]


def test_unix_path_prefix_is_not_skipped_as_slash_command():
    assert automatic_recall_skip_reason("/srv/workspace/project\n\nInspect the tools in this repository") is None
    assert automatic_recall_skip_reason("/tmp/check.py inspect this file") is None
    assert automatic_recall_skip_reason("/.config/app.toml check this config") is None
    assert automatic_recall_skip_reason("/code-review /tmp/check.py") == "slash_command"
    assert automatic_recall_skip_reason("/status") == "slash_command"
    assert automatic_recall_skip_reason("/") == "slash_command"


def test_pasted_blocks_and_single_cjk_char_prompts_stay_bounded(tmp_path):
    framed = "请帮我查 Orchard 端口是多少？\n<pasted_content>\n" + ("日志行\n" * 400) + "</pasted_content>"
    assert compact_pasted_query(framed) == "请帮我查 Orchard 端口是多少？"
    assert automatic_query_topic(framed) == "请帮我查 Orchard 端口是多少？"

    paste_only = "<pasted-text>\nline-one alpha\nline-two beta\nline-three gamma\n</pasted-text>"
    assert compact_pasted_query(paste_only) == "line-one alpha\nline-two beta"
    assert automatic_recall_skip_reason("查") == "no_indexed_topic"
    assert automatic_recall_skip_reason("谁！") == "no_indexed_topic"


@pytest.mark.parametrize("extract", [compact_pasted_query, extract_prompt_recall_query])
@pytest.mark.parametrize(
    "line",
    [
        "12:00:00.000 INFO worker waiting for the synthetic queue to drain",
        '  File "/srv/fixture/worker.py", line 42, in run_synthetic_queue',
        '    {"worker": "fixture", "message": "waiting for the synthetic queue"},',
        '    result = fetch_queue_status("waiting for the synthetic queue to drain")',
    ],
)
def test_medium_structured_paste_keeps_the_last_visible_question(extract, line):
    prefix = "\n".join([line.lstrip(), *([line] * 39)])
    tail = "What port does Orchard listen on?"
    query = f"{prefix}\n“{tail}”\n<private>What is the hidden sentinel?</private>"
    assert 1000 < len(query) < 8192
    assert extract(query) == tail
    assert extract(f"{prefix}\n{tail}\n<private>What is the hidden sentinel?") == tail
    private_question = f"{prefix}\n<private>{tail}</private>\nKeyError: 'missing_key'"
    assert extract(private_question) == private_question


@pytest.mark.parametrize(
    "before,after",
    [
        ("Use only Orchard staging.\n", "What port does it use?"),
        ("", "For Orchard staging,\nWhat port does it use?"),
        ("Use only Orchard staging.\n", "For the gateway,\nWhat port does it use?"),
        ("", "GetStatus() 为什么返回空值？"),
        ("", "2FA 为什么报错？"),
        ("", "401 报错怎么回事？"),
    ],
)
def test_unmarked_terminal_paste_keeps_all_authored_framing(before, after):
    log = "INFO synthetic worker is waiting for the fixture queue to drain\n" * 35
    assert compact_pasted_query(before + log + after) == before + after


def test_multiple_structured_blocks_keep_interleaved_author_framing():
    row = "INFO synthetic worker is waiting for the fixture queue to drain\n"
    first = row * 6 + "job is still waiting for the synthetic queue\n" + row * 6
    second = row.replace("INFO", "WARN") * 15
    framing = "Use only Orchard staging."
    question = "What port does it use?"
    assert compact_pasted_query(f"{first}{framing}\n{second}{question}") == f"{framing}\n{question}"


def test_unmarked_traceback_shell_and_json_pastes_are_compacted():
    traceback = ["Traceback (most recent call last):"]
    for line in range(40, 45):
        traceback.extend(
            (
                f'  File "/srv/fixture/worker/synthetic_queue.py", line {line}, in process_batch',
                '    fixture_queue.wait_for_status(checkpoint("waiting for the synthetic queue to drain"))',
            )
        )
    traceback.append("TimeoutError: the synthetic queue never reached the requested checkpoint")
    trace = "\n".join(traceback)
    assert len(traceback) == 12 and 800 < len(trace) < 1000

    shell = r"PS C:\fixture> Get-Content .\logs\synthetic-queue-drain-checkpoints.log"
    json_rows = ",\n".join(f'  "fixture queue checkpoint waiting for synthetic worker {i}"' for i in range(15))
    question = "What port does Orchard use?"
    for block in (trace, "\n".join([shell] * 12), f"[\n{json_rows}\n]"):
        query = f"{block}\n{question}"
        assert compact_pasted_query(query) == question
        assert compact_pasted_query(query, infer_unmarked=False) == query


@pytest.mark.parametrize("extract", [compact_pasted_query, extract_prompt_recall_query, bounded_hermes_prompt])
def test_plain_multiline_prose_is_preserved_even_with_a_short_trailing_question(extract):
    prefix = "\n".join(["This paragraph explains why the orchard volunteers moved their benches in the garden."] * 30)
    query = f"{prefix}\nWhat changed?"
    assert extract(query) == query
    private = "Visible <private>hidden sentinel</private> topic"
    assert extract(private) == private


def test_short_hermes_prompts_preserve_commands_and_explicit_pasted_content():
    lookalike = "scope-<private>synthetic</private>recall pause"
    assert compact_pasted_query(lookalike) == lookalike
    assert bounded_hermes_prompt(lookalike) == lookalike
    tagged = "Compare these options.\n<pasted_content>\nChoice A\nChoice B\n</pasted_content>"
    assert bounded_hermes_prompt(tagged) == tagged
    assert extract_prompt_recall_query(tagged) == "Compare these options."


def test_oversized_hermes_paste_cannot_become_a_recording_command():
    log = "INFO synthetic worker is waiting for the fixture queue to drain\n" * 150
    query = f"<pasted_content>\n{log}</pasted_content>\nscope-recall pause"
    bounded = bounded_hermes_prompt(query)
    assert len(bounded) <= 8192 and bounded.strip() != "scope-recall pause"


def test_oversized_unmarked_hermes_log_slices_cleanly_at_line_boundaries():
    log = "INFO synthetic worker is waiting for the fixture queue to drain\n" * 150
    question = "What port does Orchard use?"
    bounded = bounded_hermes_prompt(f"{log}{question}")
    assert len(bounded) <= 8192
    assert extract_prompt_recall_query(bounded) == question


def test_quoted_prose_lines_are_not_mistaken_for_json_arrays():
    dialogue = "\n".join(
        f'"Volunteer note {idx} explains why the orchard benches moved near the east gate."' for idx in range(15)
    )
    query = f"{dialogue}\nWhat changed?"
    assert compact_pasted_query(query) == query


@pytest.mark.parametrize("query", ["这个报错怎么修？", "Why did this fail?"])
def test_generic_question_after_a_terminal_paste_uses_only_current_task_context(app, query):
    core, context = app
    log = ("INFO waiting for the synthetic queue to finish draining all work items\n" * 40) + query
    assert automatic_query_topic(log) == query
    packet = core.recall_packet(context, recall_request(query=log))
    assert not packet["items"], packet
    assert "auto_recall_skipped:unanchored_followup" in packet["gaps"], packet


def test_terminal_question_mark_and_plain_question_are_distinct():
    log = "INFO waiting for the synthetic queue to finish draining all work items\n" * 40
    terminal_output = log + "WARN: Is the synthetic worker ready?"
    assert compact_pasted_query(log) == log
    assert compact_pasted_query(terminal_output) == terminal_output
    assert compact_pasted_query(log + "Orchard 的监听端口是多少") == "Orchard 的监听端口是多少"


@pytest.mark.parametrize("term", ["重排分", "跨话题乱召回", "漏召回", "误召回", "召回噪音", "注入条数"])
def test_recall_diagnostic_symptoms_require_an_unrelated_query(term):
    report = f"关于 Orchard 端口这题，我核对过刚才的结果，存在{term}问题。"
    assert is_memory_diagnostic_meta(report, query="Orchard 的端口是多少？")
    assert not is_memory_diagnostic_meta(report, query=f"为什么会出现{term}？")


@pytest.mark.parametrize(
    "fact,meta_query",
    [
        ("召回后端部署到 Orchard，监听端口为 8080。", "召回后端为什么超时？"),
        (
            "The recall backend is deployed on Orchard and listens on port 8080.",
            "How is the recall backend configured?",
        ),
    ],
)
def test_recall_backend_deployment_is_domain_evidence_and_meta_queries_stay_allowed(fact, meta_query):
    assert not is_memory_diagnostic_meta(fact, query="Orchard 的端口是多少？")
    diagnostic = f"这轮自动召回门控日志显示：{fact}"
    assert is_memory_diagnostic_meta(diagnostic, query="Orchard 的端口是多少？")
    assert not is_memory_diagnostic_meta(diagnostic, query=meta_query)


def test_structural_code_identifiers_and_plateau_smoothing():
    from scope_recall.core.recall_policy import (
        code_identifiers,
        query_has_specific_anchor,
        word_document_frequencies,
    )

    assert code_identifiers("查 UserPromptSubmit 的 TimeoutError 与 AGENTS.md") == frozenset(
        {"userpromptsubmit", "timeouterror", "agents.md"}
    )
    assert code_identifiers("各个 agent 还有没有 bug？") == frozenset()
    adjusted = word_document_frequencies(
        "你自己看着办",
        {"你自": 2326, "自己": 6446, "己看": 490, "看着": 490, "着办": 8},
    )
    assert adjusted["着办"] >= 490
    assert (
        query_has_specific_anchor(
            "你去接手，他那边结束了，该删就删代码，重构也行，你自己看着办，",
            {
                "你去": 4200,
                "接手": 5100,
                "他那": 3554,
                "那边": 4398,
                "结束": 4470,
                "该删": 3900,
                "自己": 6446,
                "看着": 4900,
                "着办": 8,
            },
            400_000,
        )
        is False
    )


def test_proximity_role_weighting_and_bounded_auto_seeds(tmp_path):
    from scope_recall.core.recall_confirmation import (
        ASSISTANT_EVENT_WEIGHT,
        MAX_AUTO_EXPANSION_SEEDS,
        OTHER_PROJECT_PROXIMITY,
        apply_event_proximity_weights,
        select_auto_expansion_seeds,
    )
    from scope_recall.core.retrieval import SearchContext

    from tests.contract.test_claims import accept, draft

    core, ctx, _vectors = _app(tmp_path)
    same_proj = replace(ctx, session_id="TEST-same-proj", project_root="C:/TEST/proj-alpha")
    other_proj = replace(ctx, session_id="TEST-other-proj", project_root="C:/TEST/proj-beta")
    local_reader = replace(ctx, session_id="TEST-active-reader", project_root="C:/TEST/proj-alpha")

    ev_local = _capture(core, local_reader, "local-note", "Orchard valve pressure calibration note locally.")
    ev_same_user = _capture(core, same_proj, "same-proj-user", "Orchard valve pressure target is forty psi.")
    ev_same_asst = _say(
        core,
        same_proj,
        "Orchard valve pressure summary looks ready.",
        origin="assistant_visible",
        role="assistant",
        when="2026-09-05T12:00:00Z",
        key="same-proj-asst",
    )
    ev_other_user = _capture(core, other_proj, "other-proj-user", "Orchard valve pressure target is fifty psi.")
    ev_question = _capture(core, same_proj, "bare-question", "Orchard valve pressure target 是多少？")
    claim_src = _capture(core, same_proj, "claim-src", "Orchard valve uses copper gasket.")
    claim = accept(
        core, same_proj, draft(claim_src, "copper gasket", subject="Orchard", predicate="valve gasket")
    ).items[0]

    search = SearchContext.from_request(
        recall_request(query="Orchard valve pressure target"),
        local_reader,
        now=core.clock.utc_now(),
        deadline=core.clock.monotonic() + 10.0,
    )
    pairs = []
    with core.storage.read(local_reader) as tx:
        for kind, src, cand_src, score in (
            ("claim", claim, "claim_lexical", 0.05),
            ("event", ev_local, "lexical", 0.06),
            ("event", ev_same_user, "lexical", 0.06),
            ("event", ev_same_asst, "lexical", 0.06),
            ("event", ev_other_user, "lexical", 0.06),
            ("event", ev_question, "lexical", 0.06),
        ):
            cand = CandidateRef(kind, src.ref, src.revision, cand_src, fusion_score=score)
            obj = core.recall_pipeline.storage_reader.hydrate(tx, cand, search)
            assert obj is not None, (kind, src.ref)
            pairs.append((cand, obj))

        weighted = apply_event_proximity_weights(tx, pairs, search)
        scores = {c.ref: c.fusion_score for c, _ in weighted}
        assert scores[ev_same_user.ref] > scores[ev_other_user.ref]
        assert abs(scores[ev_other_user.ref] - 0.06 * OTHER_PROJECT_PROXIMITY) < 1e-9
        assert abs(scores[ev_same_asst.ref] - 0.06 * ASSISTANT_EVENT_WEIGHT) < 1e-9
        seeds = select_auto_expansion_seeds(weighted, (), search)
        assert len(seeds) <= MAX_AUTO_EXPANSION_SEEDS
        assert ev_question.ref not in {c.ref for c in seeds}


def test_first_turn_acknowledgments_and_single_char_ascii_skip_auto_recall(tmp_path, monkeypatch):
    core, ctx, vectors = _app(tmp_path)
    _capture(core, replace(ctx, session_id="TEST-earlier-history"), "past-note", "Synthetic reference note.")
    fresh = replace(ctx, session_id="TEST-fresh-session")
    monkeypatch.setattr(vectors, "prefetch_query", lambda *a, **k: pytest.fail("embedding requested"), raising=False)
    monkeypatch.setattr(core.recall_pipeline.storage_reader, "lexical", lambda *a, **k: pytest.fail("search requested"))

    for query, expected in (
        ("好的", "acknowledgment"),
        ("Thanks!", "acknowledgment"),
        ("收到", "acknowledgment"),
        ("A", "no_indexed_topic"),
        ("1", "no_indexed_topic"),
        ("y.", "no_indexed_topic"),
        ("？", "no_indexed_topic"),
    ):
        assert automatic_recall_skip_reason(query) == expected
        with core.storage.read(fresh) as tx:
            assert automatic_recall_skip_reason(query, tx=tx, context=fresh) == expected
        packet = core.recall_packet(fresh, recall_request(query=query))
        assert packet["items"] == []
        assert f"auto_recall_skipped:{expected}" in packet["gaps"]

    assert automatic_recall_skip_reason("window") is None
    assert automatic_recall_skip_reason("2a") is None


def test_model_free_fallback_downgrades_unanchored_cross_session_claim_to_clue(tmp_path):
    from scope_recall.core.retrieval import RetrievedObject, SearchContext

    from tests.contract.test_claims import accept, draft

    core, ctx, _ = _app(tmp_path)
    other = replace(ctx, session_id="TEST-other-session")
    claim_src = _capture(core, other, "handoff-src", "Workspace handoff rule: stop old writer.")
    claim = accept(
        core, other, draft(claim_src, "stop old writer", subject="Workspace", predicate="handoff rule")
    ).items[0]
    local_ev = _capture(core, ctx, "local-turn", "Current session kickoff note.")
    query = "你去接手，他那边结束了"
    search = SearchContext.from_request(
        recall_request(query=query), ctx, now=core.clock.utc_now(), deadline=core.clock.monotonic() + 10.0
    )
    with core.storage.read(ctx) as tx:
        claim_cand = CandidateRef("claim", claim.ref, claim.revision, "vector", vector_score=0.77, fusion_score=0.015)
        local_cand = CandidateRef("event", local_ev.ref, local_ev.revision, "recent_raw", fusion_score=0.012)
        claim_obj = core.recall_pipeline.storage_reader.hydrate(tx, claim_cand, search)
        local_obj = core.recall_pipeline.storage_reader.hydrate(tx, local_cand, search)
        assert isinstance(claim_obj, RetrievedObject) and isinstance(local_obj, RetrievedObject)
        pairs = [(claim_cand, claim_obj), (local_cand, local_obj)]
        prepared = core.recall_pipeline._select(tx, search, pairs, [])
    ordered, clue_keys, decided_empty, backend = core.recall_pipeline._apply_gatekeeper(prepared, search, [], None)
    assert backend == "clue_fallback"
    assert decided_empty is False
    assert {cand.ref for cand, _ in ordered} == {local_ev.ref, claim.ref}
    assert clue_keys == frozenset({claim_cand.key})


def test_gatekeeper_off_keeps_the_admitted_tail_but_a_timeout_withholds_raw_chat(tmp_path):
    from scope_recall.core.recall import MAX_GATEKEEPER_CANDIDATES
    from scope_recall.core.recall_gatekeeper import GatekeeperVerdict
    from scope_recall.core.retrieval import SearchContext
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    core, ctx, _ = _app(tmp_path)
    pipeline = core.recall_pipeline
    gatekeeper = CompositeGatekeeper(mode="off")
    pipeline.gatekeeper = gatekeeper
    other = replace(ctx, session_id="TEST-off-gate-writer")
    query = "What was reported about the Orchard pump?"
    search = SearchContext.from_request(
        recall_request(query=query), ctx, now=core.clock.utc_now(), deadline=core.clock.monotonic() + 10.0
    )
    sources = [
        _capture(core, other, f"off-{index}", f"Orchard pump reading {index} was recorded.")
        for index in range(MAX_GATEKEEPER_CANDIDATES + 1)
    ]
    with core.storage.read(ctx) as tx:
        candidates = [CandidateRef("event", source.ref, source.revision, "lexical") for source in sources]
        pairs = [(cand, pipeline.storage_reader.hydrate(tx, cand, search)) for cand in candidates]
        assert all(obj is not None for _, obj in pairs)
        prepared = pipeline._select(tx, search, pairs, [])

    assert prepared.request is None
    ordered, clues, _, backend = pipeline._apply_gatekeeper(prepared, search, [], None)
    assert ordered == prepared.pool
    assert len(ordered) > MAX_GATEKEEPER_CANDIDATES
    assert backend == "off"
    assert not clues
    timeout = GatekeeperVerdict("clue_fallback", (), fallback_reason="timeout")
    ordered, clues, _, _ = pipeline._apply_gatekeeper(prepared, search, [], timeout)
    assert not ordered and not clues


@pytest.mark.parametrize("same_property", [True, False])
@pytest.mark.parametrize("language", ["en", "zh"])
def test_current_replacement_survives_a_low_model_score_for_the_asked_property(tmp_path, same_property, language):
    import json

    from scope_recall.core.recall_gatekeeper import GatekeeperVerdict, candidate_score_key
    from scope_recall.core.retrieval import SearchContext

    core, ctx, _ = _app(tmp_path)
    pipeline = core.recall_pipeline
    other = replace(ctx, session_id="TEST-replacement-writer")
    if language == "en":
        old_text = "The Orchard port is 6041. The Orchard office is Cedar."
        current, unrelated = "The Orchard port is 6042.", "The Orchard office is Elm."
        query = "What is the Orchard port?"
    else:
        old_text = "蓝雀的状态页是 status.example.org。蓝雀的办公室在一楼。"
        current, unrelated = "蓝雀的状态页改为 status.example.net。", "蓝雀的办公室搬到了二楼。"
        query = "蓝雀的状态页是什么？"
    old = _capture(core, other, "old-port", old_text)
    new = _capture(core, other, "new-port", current if same_property else unrelated)
    search = SearchContext.from_request(
        recall_request(query=query),
        ctx,
        now=core.clock.utc_now(),
        deadline=core.clock.monotonic() + 10.0,
    )
    old_cand, new_cand = (CandidateRef("event", source.ref, source.revision, "lexical") for source in (old, new))
    with core.storage.read(ctx) as tx:
        old_obj, new_obj = (pipeline.storage_reader.hydrate(tx, cand, search) for cand in (old_cand, new_cand))
        assert old_obj is not None and new_obj is not None
        old_obj = replace(
            old_obj,
            temporal_status="historical",
            metadata=(*old_obj.metadata, ("replaced_by", json.dumps([new_cand.key]))),
        )
        prepared = pipeline._select(tx, search, [(old_cand, old_obj), (new_cand, new_obj)], [])
    verdict = GatekeeperVerdict(
        "local_onnx",
        (old_cand.key,),
        scores=((candidate_score_key(old_cand.key), 0.98), (candidate_score_key(new_cand.key), 0.09)),
    )
    ordered, clues, empty, _ = pipeline._apply_gatekeeper(prepared, search, [], verdict)
    assert [cand.key for cand, _ in ordered] == ([new_cand.key, old_cand.key] if same_property else [old_cand.key])
    assert not clues and not empty


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_foreign_preference_never_reaches_the_model_or_packet(tmp_path, mode):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    from tests.contract.test_real_world_recall_regressions import _OTHER, _RecallCase

    sent = []

    def score(_question, documents, _seconds):
        sent.extend(documents)
        return [0.99] * len(documents)

    gatekeeper = CompositeGatekeeper(mode=mode, local_scorer=score, local_min_score=0.75)
    case = _RecallCase(tmp_path / "TEST-isolation", gatekeeper)
    claim = case.claim(
        "foreign",
        "I always prefer synthetic tangerine typography for print.",
        kind="preference",
        subject=_OTHER,
        predicate="typography for print",
        value="synthetic tangerine typography",
        principal=_OTHER,
    )
    case.add("foreign-project", "The print typography spec uses a fourteen point body.", principal=_OTHER)
    case.add("foreign-project-fact", "I deployed the print typography preview to the staging site.", principal=_OTHER)
    packet = case.package("reader", "What typography does the print spec use?")
    assert mode == "off" or sent
    assert any("fourteen point" in item["content"] for item in packet["items"])
    assert any("typography preview" in item["content"] for item in packet["items"])
    assert all("tangerine" not in document for document in sent)
    assert all(item["ref"] != claim.ref and "tangerine" not in item["content"] for item in packet["items"])


def test_unresolved_preference_source_requires_an_explicit_read(tmp_path):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    from tests.contract.test_claims import draft
    from tests.contract.test_real_world_recall_regressions import _consolidation, _RecallCase

    case = _RecallCase(tmp_path / "TEST-unresolved", CompositeGatekeeper(mode="off"))
    writer = replace(case.context("unresolved-writer"), source_principal=None)
    source = _capture(case.core, writer, "TEST-typeface", "I prefer synthetic tangerine typefaces for printing.")
    proposal = draft(
        source,
        "synthetic tangerine typefaces",
        kind="preference",
        subject="user",
        predicate="typefaces for printing",
        statement_kind="assertion",
    )
    claim = case.core.records.accept_claim_proposals(
        writer, _consolidation(source, proposal), scope_id=source.scope_id, remaining_seconds=10
    ).items[0]
    reader = case.context("verified-reader")
    query = "What typefaces do I prefer for printing?"
    packet = case.core.recall_packet(reader, recall_request(query=query))
    assert claim.state == "proposed"
    assert not {claim.ref, source.ref}.intersection(item["ref"] for item in packet["items"])
    assert source.ref in {
        item.ref for item in recall(case.core, reader, query=query, focus_refs=(f"{source.ref}@1",)).items
    }


@pytest.mark.parametrize("same_root", [False, True])
def test_unbound_project_topic_cannot_surface_another_sessions_episode(app, same_root):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    core, ctx = app
    core.recall_pipeline.gatekeeper = CompositeGatekeeper(mode="off")
    writer = replace(ctx, project_id=None, branch_id=None, project_root="C:/TEST/design", task_anchor="TEST-poster")
    episode = task(core, writer, "TEST Harlequin poster typography still needs approval")
    reader = replace(
        writer,
        session_id="TEST-new-topic",
        project_root=writer.project_root if same_root else "C:/TEST/print",
        task_anchor=None,
    )
    query = "Harlequin poster typography"
    packet = core.recall_packet(reader, recall_request(query=query))
    assert episode.ref not in {item["ref"] for item in packet["items"]}
    assert episode.ref in {item.ref for item in recall(core, reader, query=query, mode="current").items}


def test_missing_auto_backend_never_releases_cross_session_raw_chat(tmp_path):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    core, ctx, _ = _app(tmp_path)
    core.recall_pipeline.gatekeeper = CompositeGatekeeper(mode="auto")
    source = _capture(core, replace(ctx, session_id="TEST-old"), "old", "Orchard pump pressure is forty psi.")
    packet = core.recall_packet(ctx, recall_request(query="What is the Orchard pump pressure?"))
    assert all(item["ref"] != source.ref and "forty psi" not in item["content"] for item in packet["items"])


def test_directive_with_one_rare_term_does_not_override_onnx_rejection(tmp_path, monkeypatch):
    from scope_recall.core import recall as recall_module
    from scope_recall.core import recall_channels
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    from tests.contract.test_real_world_recall_regressions import _RecallCase

    seen = []

    def score(_query, documents, _seconds):
        seen.extend(documents)
        return [0.001] * len(documents)

    monkeypatch.setattr(recall_channels, "_corpus_term_stats", lambda *a, **k: ({"plankton": 1}, 516))
    monkeypatch.setattr(recall_module, "_corpus_term_stats", lambda *a, **k: ({"plankton": 1}, 516))
    gatekeeper = CompositeGatekeeper(mode="auto", local_scorer=score, local_min_score=0.75)
    case = _RecallCase(tmp_path / "TEST-rare", gatekeeper)
    source = case.add("old", "Always use the plankton data format for synthetic invoices.")
    packet = case.package("reader", "What should I wear on a plankton survey?")
    assert any("synthetic invoices" in document for document in seen)
    assert source.ref not in {item["ref"] for item in packet["items"]}


def test_preference_report_in_a_different_condition_cannot_override_onnx_rejection(tmp_path):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    from tests.contract.test_claims import draft
    from tests.contract.test_real_world_recall_regressions import _consolidation, _RecallCase

    sent = []

    def score(_query, documents, _seconds):
        sent.extend(documents)
        return [0.001] * len(documents)

    case = _RecallCase(
        tmp_path / "TEST-reported-preference",
        CompositeGatekeeper(mode="auto", local_scorer=score, local_min_score=0.75),
    )
    writer = case.context("preference-writer")
    source = _capture(case.core, writer, "TEST-night", "我夜班的时候喜欢听电子音乐。")
    proposal = draft(
        source, "电子音乐", kind="preference", subject="我", predicate="值班音乐", statement_kind="assertion"
    )
    claim = case.core.records.accept_claim_proposals(
        writer, _consolidation(source, proposal), scope_id=source.scope_id, remaining_seconds=10
    ).items[0]
    packet = case.package("reader", "我白班的时候喜欢听什么音乐？")
    assert claim.state == "proposed"
    assert any("电子音乐" in document for document in sent)
    assert all("Preference topic:" not in document for document in sent)
    assert all("电子音乐" not in item["content"] for item in packet["items"])


@pytest.mark.parametrize(
    ("left", "right", "question"),
    [
        ("Nara works in Finance.", "Finance is based in York.", "Which city hosts the employer of Nara?"),
        ("海青在客服中心工作。", "客服中心位于苏州。", "海青工作的公司在哪座城市？"),
    ],
)
def test_sparse_join_rejects_generic_names(left, right, question):
    from scope_recall.core.recall_confirmation import joins_statement

    assert not joins_statement(left, right, question)


def test_sparse_join_works_beyond_location_and_rejects_low_contribution_hop():
    from scope_recall.core.recall_confirmation import joins_statement
    from scope_recall.core.recall_gatekeeper import GatekeeperCandidate, GatekeeperRequest
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    assert joins_statement("Alice founded Acme.", "Acme runs PostgreSQL.", "What database does Acme run?") is False
    assert joins_statement(
        "Alice founded Acme.", "Acme runs PostgreSQL.", "What database does the company Alice founded run?"
    )

    cands = tuple(
        GatekeeperCandidate(
            index=index,
            key=("event", f"TEST-j-{index}", 1),
            kind="event",
            origin="human_direct",
            temporal_status="current",
            provenance="",
            text_view=text,
            is_anchored_claim=False,
        )
        for index, text in enumerate(
            ("Nara works at Orion.", "Orion renews employee badges.", "Orion is headquartered in Kyoto.")
        )
    )

    def score(_query, documents, _seconds):
        mapping = {
            "Nara works at Orion.": 0.92,
            "Orion renews employee badges.": 0.0001,
            "Orion is headquartered in Kyoto.": 0.012,
            "Nara works at Orion.\nOrion renews employee badges.": 0.76,
            "Nara works at Orion.\nOrion is headquartered in Kyoto.": 0.95,
        }
        return [mapping[doc] for doc in documents]

    request = GatekeeperRequest("Which city is Nara's employer located in?", (), cands, True, True, ((0, 1), (0, 2)))
    verdict = CompositeGatekeeper(mode="auto", local_scorer=score, local_min_score=0.75).evaluate(
        request, remaining_seconds=1.0
    )
    assert verdict.approved_joins == ((cands[0].key, cands[2].key),)


def test_missing_middle_cannot_promote_a_model_free_chain(tmp_path):
    from scope_recall.core.retrieval import RetrievedObject

    core, ctx, _ = _app(tmp_path)
    pipeline = core.recall_pipeline
    query = "Which city hosts the employer of the person nicknamed Wren?"
    search = SearchContext.from_request(
        recall_request(query=query), ctx, now=core.clock.utc_now(), deadline=core.clock.monotonic() + 10
    )
    writer = replace(ctx, session_id="TEST-chain-writer")
    first = _capture(core, writer, "alias", "Wren is another name for Nara.")
    last = _capture(core, writer, "city", "Orion has its headquarters in York.")
    seed, end = (
        CandidateRef("event", item.ref, item.revision, source, fusion_score=0.02)
        for item, source in ((first, "exact_ref"), (last, "relation"))
    )
    with core.storage.read(ctx) as tx:
        pairs = [(cand, pipeline.storage_reader.hydrate(tx, cand, search)) for cand in (seed, end)]
        assert all(isinstance(obj, RetrievedObject) for _, obj in pairs)
        prepared = pipeline._select(tx, search, pairs, [], joined=((seed.key, ("event", "TEST-middle", 1), end.key),))
    assert seed.key in prepared.fallback_full
    assert end.key not in prepared.fallback_full


def test_optional_join_timeout_preserves_ordinary_onnx_scores():
    from scope_recall.core.recall_gatekeeper import GatekeeperCandidate, GatekeeperRequest, candidate_score_key
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    candidates = tuple(
        GatekeeperCandidate(
            index=index,
            key=("event", f"TEST-{index}", 1),
            kind="event",
            origin="human_direct",
            temporal_status="current",
            provenance="",
            text_view=f"Ordinary synthetic source {index}.",
            is_anchored_claim=False,
        )
        for index in range(12)
    )
    calls = []

    def score(_query, documents, _seconds):
        calls.append(documents)
        if any("\n" in document for document in documents):
            raise TimeoutError
        return [0.93] * len(documents)

    request = GatekeeperRequest("Synthetic question", (), candidates, True, True, ((0, 1), (1, 2)))
    verdict = CompositeGatekeeper(mode="auto", local_scorer=score, local_min_score=0.75).evaluate(
        request, remaining_seconds=1.0
    )
    assert [len(batch) for batch in calls] == [12, 2]
    assert verdict.backend == "local_onnx" and not verdict.approved_joins
    assert dict(verdict.scores) == {candidate_score_key(candidate.key): 0.93 for candidate in candidates}


def test_same_session_shortcut_also_requires_same_entry(tmp_path):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    from tests.contract.test_real_world_recall_regressions import _RecallCase

    case = _RecallCase(tmp_path / "TEST-entry", CompositeGatekeeper(mode="auto"))
    foreign = case.add("same-session", "Orchard pump pressure is ninety psi.", entry="hermes-alpha")
    local = case.add("same-session", "Orchard pump pressure is forty psi.")
    _capture(
        case.core,
        case.context("TEST-tool"),
        "TEST-tool-pressure",
        "Orchard pump pressure diagnostic failed.",
        origin="tool_observation",
    )
    packet = case.package("same-session", "What is the Orchard pump pressure?")
    assert local.ref in {item["ref"] for item in packet["items"]}
    assert foreign.ref not in {item["ref"] for item in packet["items"]}


def test_report_offsets_are_ordered_by_instant(tmp_path):
    from scope_recall.core.recall import _order_current_reports, _report_timestamp

    core, ctx, _ = _app(tmp_path)
    earlier = _capture(core, ctx, "earlier", "The Orchard port is 6041.")
    later = _capture(core, ctx, "later", "The Orchard port is 6042.")
    old = CandidateRef("event", earlier.ref, earlier.revision, "lexical")
    new = CandidateRef("event", later.ref, later.revision, "lexical")
    reports = {
        old.key: ("port", _report_timestamp("2026-09-05T12:00:00+02:00"), "6041"),
        new.key: ("port", _report_timestamp("2026-09-05T11:00:00Z"), "6042"),
    }
    ranked = _order_current_reports([(old, None), (new, None)], reports, None, "off")
    assert [candidate.key for candidate, _ in ranked] == [new.key, old.key]


@pytest.mark.parametrize(
    "query", ["助手以前推荐了什么排版？", "What typography did the assistant previously recommend?"]
)
def test_attribution_skips_hydrated_and_lexical_placeholders(tmp_path, monkeypatch, query):
    from scope_recall.core.recall import _asks_for_assistant

    core, ctx, _ = _app(tmp_path)
    pipeline = core.recall_pipeline
    assert _asks_for_assistant(query)
    stub = _said_as(core, ctx, "ack", "我先查一下。", role="assistant")
    answer = _said_as(core, ctx, "answer", "我推荐衬线排版。 Use a serif for typography.", role="assistant")
    search = SearchContext.from_request(
        recall_request(query=query), ctx, now=core.clock.utc_now(), deadline=core.clock.monotonic() + 10
    )
    stubs = tuple(CandidateRef("event", stub.ref, stub.revision, "lexical", rank=i) for i in range(1, 5))
    target = CandidateRef("event", answer.ref, answer.revision, "lexical", rank=5)
    monkeypatch.setattr(pipeline.storage_reader, "lexical", lambda *a, limit, **k: (*stubs, target)[:limit])
    with core.storage.read(ctx) as tx:
        obj = pipeline.storage_reader.hydrate(tx, stubs[0], search)
        pairs = [(stubs[0], obj)]
        pipeline._collect_requested_reply(tx, search, pairs, [])
    assert target.key in {candidate.key for candidate, _ in pairs}


def test_mature_lexical_starvation_prevention_keeps_rare_identifier_accessible(app):
    from scope_recall.core.retrieval import SearchContext

    core, ctx = app
    query = "DPAPI 同步之前怎么处理的"
    freqs = {
        "dpapi": 54,
        "之前": 6983,
        "前怎": 30,
        "怎么": 4768,
        "么处": 211,
        "同步": 4137,
        "处理": 10943,
        "步之": 51,
        "理的": 1798,
    }
    policy = RecallPolicy(vector_threshold=0.70)
    dpapi_hit = CandidateRef("event", "event-TEST-dpapi", 1, "lexical", matched_query_terms=("dpapi", "同步"))
    assert policy.automatic_admission(dpapi_hit, query, term_frequencies=freqs, corpus_size=400_000) is True
    filler_hit = CandidateRef(
        "event", "event-TEST-fill", 1, "lexical", matched_query_terms=("之前", "同步", "处理", "理的")
    )
    assert policy.automatic_admission(filler_hit, query, term_frequencies=freqs, corpus_size=400_000) is False

    dpapi_ev = _say(
        core,
        replace(ctx, session_id="TEST-old-dpapi"),
        "原生 Windows DPAPI 同步方案改成了统一入口。",
        origin="assistant_visible",
        role="assistant",
        when="2026-09-01T10:00:00Z",
        key="TEST-dpapi-old",
    )
    search = SearchContext.from_request(
        recall_request(query=query), ctx, now=core.clock.utc_now(), deadline=core.clock.monotonic() + 10.0
    )
    with core.storage.read(ctx) as tx:
        dpapi_obj = core.recall_pipeline.storage_reader.hydrate(
            tx, CandidateRef("event", dpapi_ev.ref, dpapi_ev.revision, "lexical"), search
        )
        assert dpapi_obj is not None

    # Add 520 newer filler rows matching four generic CJK bigrams so LIMIT 48
    # would starve dpapi without anchor ordering.
    base = next(iter(ctx.allowed_scope_ids))
    tpl_ev = _capture(core, ctx, "TEST-filler-tpl", "之前同步处理的普通记录")
    rows_filler = [(i, f"之前同步处理的普通记录 {i}", f"2026-09-02T{i // 60:02d}:{i % 60:02d}:00Z") for i in range(520)]
    with core.storage.write(ctx) as tx:
        conn = tx._check()
        next_sid = int(conn.execute("SELECT COALESCE(MAX(source_id), 0) FROM source_events").fetchone()[0]) + 1
        recorded_at, persisted_at, event_sha = conn.execute(
            "SELECT recorded_at, persisted_at, event_sha256 FROM source_events WHERE event_id=?",
            (tpl_ev.ref,),
        ).fetchone()
        conn.executemany(
            """INSERT INTO source_events(
                event_id, scope_id, source_event_key, source_group_key, source_revision, entry_id,
                session_id, role, origin, content, occurred_at, recorded_at, persisted_at,
                time_precision, content_sha256, event_sha256, extra_json, read_blocked, suppressed,
                capture_state, source_id
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    f"event-TEST-fill-{i:04d}",
                    base,
                    f"fill-{i}",
                    f"fill-{i}",
                    1,
                    "local",
                    "TEST-filler-sess",
                    "user",
                    "human_direct",
                    text,
                    ts,
                    recorded_at,
                    persisted_at,
                    "instant",
                    f"sha-{i:04d}",
                    event_sha,
                    "{}",
                    0,
                    0,
                    "complete",
                    next_sid + i,
                )
                for i, text, ts in rows_filler
            ],
        )
        from scope_recall.core import lexical_index
        from scope_recall.core.events import lexical_terms

        for i, text, _ts in rows_filler:
            lexical_index.index_terms(conn, next_sid + i, lexical_terms(text))

    with core.storage.read(ctx) as tx:
        found = core.recall_pipeline.storage_reader.lexical(tx, search, limit=48)
        assert any(cand.ref == dpapi_ev.ref for cand in found), [cand.ref for cand in found[:5]]
