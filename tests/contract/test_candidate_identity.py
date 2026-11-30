"""Candidate identity belongs to the request, while value and evidence remain model choices.

Identity echoes cannot retarget the candidate. The name comparison helpers still distinguish harmless wording
from names that negate, narrow or change the assertion.
"""

from __future__ import annotations

import pytest
from scope_recall.core.candidate_lifecycle import candidate_name_matches
from scope_recall.core.claims import Qualification

from tests.contract.test_candidate_lifecycle import (  # noqa: F401  (fixture)
    Evaluator,
    _candidate,
    _candidate_rows,
    _finish_source_work,
    app,
)
from tests.contract.test_claims import capture, draft


def _verdict(core, ctx, *, candidate_predicate=None, **changes):
    """Run one evaluation whose proposal differs from the candidate as ``changes`` says."""
    saved, _source, proposal, _registration = _candidate(core, ctx, predicate=candidate_predicate)
    _finish_source_work(core)
    evaluator = Evaluator({**proposal, **changes})
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    _lifecycle, evaluations, work = _candidate_rows(core)
    return core.current_claim(ctx, saved.ref), evaluations[0], work[0]


def test_a_predicate_shortened_to_its_first_word_still_settles_the_candidate(app):
    core, ctx = app
    current, evaluation, work = _verdict(core, ctx, candidate_predicate="prefers blue paint", predicate="prefers")
    assert work["state"] == "done" and evaluation["state"] == "resolved"
    assert current.state == "active" and current.payload["predicate"] == "prefers blue paint"


def test_a_chinese_demonstrative_echo_settles_the_original_candidate(app):
    """The request fixes identity; a longer Chinese echo must not spend four retries on its spelling."""
    core, ctx = app
    subject, predicate = "自动处理通知消息的cron", "增加相应能力"
    source = capture(core, ctx, f"{subject} {predicate} 蓝色。")
    proposal = draft(source, "蓝色", subject=subject, predicate=predicate)
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            "TEST-scope",
            proposal,
            Qualification("proposed", "inferred_suggestion", "TEST_candidate"),
            recorded_at=core.clock.utc_now(),
        )
        tx.candidates.register(saved.ref, saved.revision, observed_at=core.clock.utc_now())
    _finish_source_work(core)
    evaluator = Evaluator({**proposal, "subject": "配套的自动处理通知消息的那个cron"})
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    current = core.current_claim(ctx, saved.ref)
    _lifecycle, evaluations, work = _candidate_rows(core)
    assert (current.state, current.payload["subject"], current.payload["predicate"]) == ("active", subject, predicate)
    assert (evaluations[0]["state"], work[0]["state"], evaluator.calls) == ("resolved", "done", 1)


def test_a_predicate_without_its_subject_s_words_still_settles_the_candidate(app):
    """A candidate's predicate that repeats its subject came back without it: the same predicate."""
    core, ctx = app
    current, evaluation, work = _verdict(
        core, ctx, candidate_predicate="entity-blue needs review", predicate="needs review"
    )
    assert work["state"] == "done" and evaluation["state"] == "resolved"
    assert current.payload["predicate"] == "entity-blue needs review"


def test_an_echoed_opposite_predicate_cannot_replace_the_candidate(app):
    core, ctx = app
    current, evaluation, work = _verdict(core, ctx, candidate_predicate="吃辣", predicate="不吃辣")
    assert work["state"] == "done" and evaluation["state"] == "resolved"
    assert current.payload["predicate"] == "吃辣"


def test_an_echoed_longer_subject_cannot_narrow_the_candidate(app):
    core, ctx = app
    current, evaluation, work = _verdict(core, ctx, subject="entity-blue in staging")
    assert work["state"] == "done" and evaluation["state"] == "resolved"
    assert current.payload["subject"] == "entity-blue"


def test_a_name_quoted_by_the_model_is_the_same_name(app):
    core, ctx = app
    current, evaluation, _work = _verdict(core, ctx, subject="「entity-blue」")
    assert evaluation["state"] == "resolved" and current.payload["subject"] == "entity-blue"


def test_an_echoed_different_subject_cannot_retarget_the_candidate(app):
    core, ctx = app
    current, evaluation, work = _verdict(core, ctx, subject="entity-red")
    assert work["state"] == "done" and evaluation["state"] == "resolved"
    assert current.payload["subject"] == "entity-blue"


def test_an_echoed_different_kind_cannot_replace_the_candidate_kind(app):
    core, ctx = app
    current, evaluation, work = _verdict(core, ctx, kind="fact")
    assert work["state"] == "done" and evaluation["state"] == "resolved"
    assert current.payload["kind"] == "decision"


@pytest.mark.parametrize(
    ("expected", "proposed"),
    [("自己维护", "自己维护了"), ("确认", "确认了"), ("决定", "决定了"), ("跟随", "跟随着"), ("使用", "使用的")],
)
def test_trailing_chinese_particles_keep_the_candidates_identity(app, expected, proposed):
    core, ctx = app
    assert candidate_name_matches(expected, proposed, predicate=True)
    current, evaluation, work = _verdict(core, ctx, candidate_predicate=expected, predicate=proposed)
    assert work["state"] == "done" and evaluation["state"] == "resolved"
    assert current.payload["predicate"] == expected


@pytest.mark.parametrize(
    ("expected", "proposed"),
    [
        ("清理", "清理掉"),
        ("跟随", "跟随一下"),
        ("使用", "使用过"),
        ("清理", "清理好"),
        ("清理", "清理完"),
        ("喜欢", "不喜欢"),
        ("使用", "没使用"),
        ("使用", "只使用"),
        ("使用", "暂时使用"),
        ("确认", "了确认"),
        ("confirm", "confirm了"),
        ("确认", "确认了之后"),
    ],
)
def test_chinese_complements_and_qualifiers_remain_different_names(expected, proposed):
    assert not candidate_name_matches(expected, proposed, predicate=True)


def test_a_subject_with_a_trailing_particle_is_another_name():
    """After a subject, 的 makes a possessive: ``张三的`` names something of 张三's, not 张三."""
    for expected, proposed in (("张三", "张三的"), ("项目", "项目的"), ("团队", "团队了")):
        assert not candidate_name_matches(expected, proposed)
        assert candidate_name_matches(expected, proposed, predicate=True)


def test_what_counts_as_the_same_name():
    same = (
        ('无 vision_analyze 工具时要\\"看图\\"（截图识别）', '无 vision_analyze 工具时要"看图"（截图识别）'),
        ("prefer PYTHONDONTWRITEBYTECODE=1 to avoid __pycache__", "prefer"),
        ("host_adapter", "HOST_ADAPTER"),
        ("配色", "**配色**"),
        ("hourly health check store access", "hourly health check"),
        ("喜欢喝咖啡", "喜欢"),
        ("Issue comments", "issue comments"),
        ("defect", "a defect"),
        ("fixed_by", "is fixed by"),
        ("has access", "have access"),
        ("API KEY", "API"),
        ("live store queries", "live store"),
    )
    different = (
        ("吃辣", "不吃辣"),
        ("允许删除", "不允许删除"),
        ("吃辣", "偶尔吃辣"),
        ("吃辣", "吃辣（偶尔）"),
        ("prod", "nonprod"),
        ("prod", "non-prod"),
        ("allow delete", "do not allow delete"),
        ("allow delete", "allow delete temporarily"),
        ("allow delete", "allow delete in staging"),
        ("不吃辣", "吃辣"),
        ("nonprod", "prod"),
        ("rc28", "rc2"),
        ("gpt-5-mini", "gpt-5"),
        ("吃辣不行", "吃辣"),
        ("allow delete if approved", "allow delete"),
        ("embedding_retry.py", "embedding_retry.py 全文"),
        ("allow delete", "allow delete if approved"),
        ("部署", "部署之前确认"),
        ("fixed_by", "is not fixed by"),
        ("has access", "had access"),
        ("had access", "has access"),
        ("fixed_by", "was fixed by"),
        ("allow delete", "allow delete only on Fridays"),
        ("rc2", "rc28"),
        ("gpt-5", "gpt-5-mini"),
        ("方案", "方案2"),
        ("kimi-k3", "ollama-cloud-provider"),
        ("entity-blue", "entity-red"),
        ("rc28", "rc29"),
        ("host_adapter", ""),
        ("", "host_adapter"),
        ("predicate", None),
    )
    for expected, proposed in same:
        assert candidate_name_matches(expected, proposed), (expected, proposed)
    for expected, proposed in different:
        assert not candidate_name_matches(expected, proposed), (expected, proposed)
    # A predicate that repeats its subject is the same predicate without it; a negation never falls away with it.
    said = ("issue comments need NameOne's OK", "need NameOne's OK")
    assert candidate_name_matches(*said, subject="issue comments")
    assert not candidate_name_matches(*said)
    assert not candidate_name_matches(
        "issue comments need NameOne's OK", "do not need NameOne's OK", subject="issue comments"
    )
    assert not candidate_name_matches("NameOne吃辣", "不吃辣", subject="NameOne")
    assert not candidate_name_matches("prodigy plan", "igy plan", subject="prod")


def test_omitted_pronoun_chinese_human_candidate_rebinds_verified_principal_on_evaluation(app):
    """Evaluating a verified-human candidate with omitted '我' rebinds current_user without subject_binding failure."""
    import sqlite3
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal

    core, ctx = app
    principal_ref = "principal:TEST-joy-owner"
    human_ctx = replace(
        ctx,
        source_principal=TrustedSourcePrincipal("human", "verified", principal_ref=principal_ref, display_name="Joy"),
    )

    # 1. Direct self-reports and opening preference verbs bind to the verified human principal.
    for ok_idx, (durable_text, durable_val) in enumerate(
        (
            ("习惯用深色主题，字号调大一点", "深色主题，字号调大一点"),
            ("平时偏好使用深色主题", "深色主题"),
            ("I prefer dark mode", "dark mode"),
        )
    ):
        durable_source = capture(core, human_ctx, durable_text, key=f"TEST-omitted-pronoun/durable-{ok_idx}")
        durable_proposal = {
            **draft(
                durable_source,
                durable_val,
                kind="preference",
                subject=principal_ref,
                predicate=f"界面显示偏好_{ok_idx}",
            ),
            "evidence_spans": [
                {
                    "source_ref": durable_source.ref,
                    "source_revision": durable_source.revision,
                    "quote": durable_text,
                    "start": 0,
                    "end": len(durable_text),
                }
            ],
        }
        with core.storage.write(human_ctx) as tx:
            saved_durable = tx.claims.append(
                "TEST-scope",
                durable_proposal,
                Qualification("proposed", "inferred_suggestion", "evidence_support_unavailable"),
                recorded_at=core.clock.utc_now(),
            )
            tx.candidates.register(saved_durable.ref, saved_durable.revision, observed_at=core.clock.utc_now())
        _finish_source_work(core)
        evaluator = Evaluator({**durable_proposal, "subject": "current_user"})
        receipt = core.drain_worker(human_ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
        assert receipt.failed == 0 and receipt.retried == 0 and evaluator.calls == 1
        current = core.current_claim(human_ctx, saved_durable.ref)
        assert current is not None and current.state == "active" and current.payload["subject"] == principal_ref

    # 2. Qualified/transient omitted-pronoun sentences settle cleanly without candidate_subject_binding failure.
    for idx, (text, quote, value, conditions) in enumerate(
        (
            ("主要是让你学的是如何讲话没有AI味", "主要是让你学的是如何讲话没有AI味", "讲话没有AI味", []),
            (
                "可以，是这个意思，但是你要自己控制下节奏，比如介绍树的时候，没必要一直镜头介绍顶部也跟着转移晃动，后面都挺好的",
                "介绍树的时候，没必要一直镜头介绍顶部也跟着转移晃动",
                "没必要一直镜头介绍顶部也跟着转移晃动",
                ["介绍树的时候"],
            ),
        )
    ):
        source = capture(core, human_ctx, text, key=f"TEST-omitted-pronoun/{idx}")
        start = text.index(quote)
        stored_proposal = {
            **draft(source, value, kind="preference", subject=principal_ref, predicate=f"表达节奏_{idx}"),
            "conditions": conditions,
            "evidence_spans": [
                {
                    "source_ref": source.ref,
                    "source_revision": source.revision,
                    "quote": quote,
                    "start": start,
                    "end": start + len(quote),
                }
            ],
        }
        with core.storage.write(human_ctx) as tx:
            saved = tx.claims.append(
                "TEST-scope",
                stored_proposal,
                Qualification("proposed", "inferred_suggestion", "evidence_support_unavailable"),
                recorded_at=core.clock.utc_now(),
            )
            tx.candidates.register(saved.ref, saved.revision, observed_at=core.clock.utc_now())
        _finish_source_work(core)
        evaluator = Evaluator({**stored_proposal, "subject": "current_user"})
        receipt = core.drain_worker(human_ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
        assert receipt.failed == 0 and receipt.retried == 0
        history = core.claim_history(human_ctx, saved.ref)
        assert history[-1].payload["subject"] == principal_ref

        # 3. Third-party, cross-sentence, fenced, blockquoted, and wholly quoted spans do not promote.
    for bad_idx, (bad_text, bad_quote, bad_val) in enumerate(
        (
            (
                "客户原文：习惯用深色主题，字号调大一点",
                "客户原文：习惯用深色主题，字号调大一点",
                "深色主题，字号调大一点",
            ),
            ("老板要求默认用中文回复", "老板要求默认用中文回复", "用中文回复"),
            ("我的老板要求默认用中文回复", "我的老板要求默认用中文回复", "用中文回复"),
            ("My boss prefers dark mode", "My boss prefers dark mode", "dark mode"),
            ("The customer prefers dark mode", "The customer prefers dark mode", "dark mode"),
            (
                "For the current design, the customer prefers dark mode",
                "For the current design, the customer prefers dark mode",
                "dark mode",
            ),
            ("The project team prefers dark mode", "The project team prefers dark mode", "dark mode"),
            ("用户界面默认用深色主题", "用户界面默认用深色主题", "用深色主题"),
            ("偏好设置已选深色主题", "偏好设置已选深色主题", "深色主题"),
            ("习惯用法里有深色主题", "习惯用法里有深色主题", "深色主题"),
            ("客户有自己的做法。习惯用深色主题。", "习惯用深色主题。", "深色主题"),
            ("习惯用深色主题的用户更满意", "习惯用深色主题", "深色"),
            ("习惯用深色主题。那是同事的偏好。", "习惯用深色主题。", "深色主题"),
            ("客户说先看下这个视频。默认用中文回复。", "默认用中文回复。", "用中文回复"),
            ("“默认用中文回复”", "“默认用中文回复”", "用中文回复"),
            ("> 默认用中文回复", "> 默认用中文回复", "用中文回复"),
            ("```\n默认用中文回复\n```", "```\n默认用中文回复\n```", "用中文回复"),
        )
    ):
        bad_source = capture(core, human_ctx, bad_text, key=f"TEST-omitted-pronoun/blocked-{bad_idx}")
        at = bad_text.index(bad_quote)
        span = {
            "source_ref": bad_source.ref,
            "source_revision": bad_source.revision,
            "quote": bad_quote,
            "start": at,
            "end": at + len(bad_quote),
        }
        bad_proposal = {
            **draft(bad_source, bad_val, kind="preference", subject=principal_ref, predicate=f"被拦偏好_{bad_idx}"),
            "evidence_spans": [span],
        }
        with core.storage.write(human_ctx) as tx:
            saved_bad = tx.claims.append(
                "TEST-scope",
                bad_proposal,
                Qualification("proposed", "inferred_suggestion", "evidence_support_unavailable"),
                recorded_at=core.clock.utc_now(),
            )
            tx.candidates.register(saved_bad.ref, saved_bad.revision, observed_at=core.clock.utc_now())
        _finish_source_work(core)
        bad_receipt = core.drain_worker(
            human_ctx,
            max_items=8,
            remaining_seconds=10,
            consolidation=Evaluator({**bad_proposal, "subject": "current_user"}),
        )
        assert bad_receipt.failed == 0, bad_text
        assert core.current_claim(human_ctx, saved_bad.ref) is None, bad_text
        with sqlite3.connect(core.storage.path) as conn:
            unresolved = conn.execute(
                "SELECT count(*) FROM claim_versions WHERE claim_id=? AND payload_json LIKE '%unresolved-source:%'",
                (saved_bad.ref,),
            ).fetchone()[0]
        assert unresolved == 0, bad_text


def test_unreachable_candidate_revisions_drop_trigger_terms_and_sweep_cleans_legacy_rows(app):
    """Superseded and resolved candidates leave zero trigger terms, and prune_unreachable_triggers cleans orphans."""
    import sqlite3

    core, ctx = app
    saved, source, proposal, _reg = _candidate(core, ctx, value="青色", key="TEST-trigger-prune/1")
    with sqlite3.connect(core.storage.path) as conn:
        rev1_terms = conn.execute(
            "SELECT count(*) FROM candidate_trigger_terms WHERE candidate_ref=? AND candidate_revision=1",
            (saved.ref,),
        ).fetchone()[0]
    assert rev1_terms > 0

    _finish_source_work(core)
    evaluator = Evaluator(proposal)
    core.drain_worker(ctx, max_items=8, remaining_seconds=10, consolidation=evaluator)
    assert core.current_claim(ctx, saved.ref).state == "active"

    with sqlite3.connect(core.storage.path) as conn:
        remaining_terms = conn.execute(
            "SELECT count(*) FROM candidate_trigger_terms WHERE candidate_ref=?",
            (saved.ref,),
        ).fetchone()[0]
        assert remaining_terms == 0
        # Simulate an upgraded store that predates the one-way prune cursor and still holds legacy orphan terms.
        conn.execute("DELETE FROM candidate_scan_cursors WHERE cursor_name='prune_unreachable_triggers_v1'")
        conn.executemany(
            "INSERT INTO candidate_trigger_terms(term,candidate_ref,candidate_revision) VALUES (?,?,?)",
            [("legacyterm1", saved.ref, 1), ("legacyterm2", saved.ref, 2)],
        )
        conn.commit()

    with core.storage.write(ctx) as tx:
        removed = tx.candidates.prune_unreachable_triggers(now=core.clock.utc_now(), limit=16)
        repeat = tx.candidates.prune_unreachable_triggers(now=core.clock.utc_now(), limit=16)
    assert removed == 2
    assert repeat == 0
    with sqlite3.connect(core.storage.path) as conn:
        assert (
            conn.execute("SELECT count(*) FROM candidate_trigger_terms WHERE candidate_ref=?", (saved.ref,)).fetchone()[
                0
            ]
            == 0
        )
