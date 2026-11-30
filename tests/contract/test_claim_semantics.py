"""Bounded source-grounded claim rules; synthetic text and no model calls."""

import itertools
from dataclasses import replace

import pytest
from scope_recall.contracts import ContractError, TrustedSourcePrincipal
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.background_context import personal_preference_reports
from scope_recall.core.claims import RootEvidence, qualify, select_effective
from scope_recall.core.retrieval import SearchContext, SearchLimits
from scope_recall.core.retrieval_storage import RetrievalStorage
from scope_recall.core.source_qualification import conditions_match, in_pasted_text, self_report_bound, unquoted

from tests.contract.test_claims import Clock, accept, capture, draft, initial, revise_request
from tests.v11_support import context, source_event


def qualification(text, *, subject="user", value="蓝色", conditions=(), principal=None, quote=None):
    if principal is None:
        principal = {
            "kind": "human",
            "resolution": "verified",
            "principal_ref": "principal:TEST-owner",
        }
    root = RootEvidence(
        "TEST-root",
        1,
        "human_direct",
        None,
        text,
        "2026-09-06T12:00:00Z",
        "complete",
        "TEST-session",
        source_principal=principal,
    )
    proposal = dict(
        kind="preference",
        subject=subject,
        predicate="颜色偏好",
        value_text=value,
        conditions=list(conditions),
        statement_kind="assertion",
        valid_from=root.occurred_at,
        valid_to=None,
        evidence_spans=[dict(source_ref=root.ref, source_revision=1, quote=text if quote is None else quote)],
    )
    return qualify(proposal, (root,))


def test_condition_wrappers_preserve_assertion_and_identity():
    for condition, query in (
        ("写小说时", "现在写小说"),
        ("当写小说时", "现在写小说"),
        ("when writing fiction", "I am writing fiction"),
        ("when writing  fiction", "I am writing fiction"),
        ("café", "cafe\u0301"),
        ("TEST-sandbox", "TEST-sandbox."),
        ("写小说时", "现在写小说，能帮我润色吗？"),
    ):
        assert conditions_match([condition], query), (condition, query)
    for condition, query in (
        ("写小说时", "现在不写小说"),
        ("TEST-sandbox", "TEST-sandbox-other"),
        ("blue", "blue.txt"),
        ("TEST-sandbox", "test-sandbox"),
        ("写小说", "如果写小说"),
        ("写小说", "客户说写小说"),
        ("写小说", "写小说吗？"),
        ("写小说时", "是不是写小说"),
        ("今天", "今天"),
        ("本次", "本次"),
        ("暂时", "暂时"),
    ):
        assert not conditions_match([condition], query), (condition, query)


@pytest.mark.parametrize(
    ("text", "quote", "value"),
    [
        ("我到同事那里选择了蓝色", "我到同事那里选择了蓝色", "蓝色"),
        ("我去展厅选择蓝色", "我去展厅选择蓝色", "蓝色"),
        ("我选择了蓝色", "我选择了蓝色", "蓝色"),
        ("转发同事发来的消息\n我平时习惯使用深色模式。", "我平时习惯使用深色模式。", "深色模式"),
        ("Forwarded message\nI prefer blue.", "I prefer blue.", "blue"),
        ("摘录如下\n> 我平时习惯使用深色模式。", "我平时习惯使用深色模式。", "深色模式"),
    ],
)
def test_a_choice_or_forwarded_preference_does_not_establish_a_standing_report(text, quote, value):
    assert qualification(text, value=value, quote=quote).state == "proposed"


def test_an_authored_sentence_about_quoting_does_not_mark_the_next_line_as_pasted():
    quote = "我平时习惯使用深色模式。"
    text = f"引用太多会降低可读性。\n{quote}"
    assert qualification(text, value="深色模式", quote=quote).state == "active"


def test_a_preference_can_describe_an_object_with_a_completed_choice():
    assert qualification("我喜欢选择了也能撤销的选项。", value="也能撤销的选项").state == "active"


def test_self_report_does_not_promote_third_party_or_team_to_user():
    for text, value in (
        ("我喜欢蓝色。", "蓝色"),
        ("我的偏好是蓝色。", "蓝色"),
        ("I prefer blue.", "blue"),
        ("My preference is blue.", "blue"),
        ("我不喜欢蓝色。", "不喜欢蓝色"),
        ("I do not like blue.", "do not like blue"),
    ):
        assert qualification(text, value=value).state == "active", text
    for text, value in (
        ("我的同事喜欢蓝色。", "蓝色"),
        ("我们喜欢蓝色。", "蓝色"),
        ("我朋友喜欢蓝色。", "蓝色"),
        ("我同事喜欢蓝色。", "蓝色"),
        ("我有个同事喜欢蓝色。", "蓝色"),
        ("I have a colleague who likes blue.", "blue"),
        ("My colleague likes blue.", "blue"),
        ("We prefer blue.", "blue"),
        ("她说：“我喜欢蓝色。”", "蓝色"),
        ('He said "I prefer blue."', "blue"),
    ):
        assert qualification(text, value=value).state == "proposed", text
    assert qualification("我的同事喜欢蓝色。", subject="我").state == "proposed"


def test_an_everyday_self_report_is_the_speaker_s():
    """我不吃辣 is the speaker's own as 我喜欢蓝色 is, after their own framing too (老实说，That said, a list
    marker).  Said of someone else, quoted, reported, or with the value away from the verb, it is not."""
    said = "我登陆了，我不吃辣，预算40以下都可以，尽量20左右，但是超出也没事，不超过40最好，除非那菜特别好"
    assert self_report_bound(said, "不吃辣", kind="preference")
    assert not self_report_bound("客户说" + said, "不吃辣", kind="preference")
    for text, value in (
        ("我不吃辣。", "不吃辣"),
        ("我不喝酒。", "不喝酒"),
        ("我平时不太吃辣。", "不太吃辣"),
        ("我从来不抽烟。", "从来不抽烟"),
        ("我从不抽烟。", "从不抽烟"),
        ("我爱吃辣。", "辣"),
        ("我对花生过敏。", "对花生过敏"),
        ("我讨厌香菜。", "讨厌香菜"),
        ("I do not eat spicy food.", "do not eat spicy food"),
        ("I never drink coffee.", "never drink coffee"),
        ("I'm allergic to peanuts.", "allergic to peanuts"),
        ("I don't eat spicy food.", "don't eat spicy food"),
        ("我说：我不吃辣。", "不吃辣"),
        ("我不能吃辣。", "不能吃辣"),
        ("我只喝美式。", "只喝美式"),
        ("Honestly, I never drink coffee.", "never drink coffee"),
        ("I don't really eat pork.", "don't really eat pork"),
        ("老实说，我不吃辣。", "不吃辣"),
        ("一般来说，我不喝酒。", "不喝酒"),
        ("跟你说，我不吃辣。", "不吃辣"),
        ("That said, I never drink coffee.", "never drink coffee"),
        ("- I don't eat spicy food.", "don't eat spicy food"),
        ("- I prefer dark mode.", "dark mode"),
        ("In general I never drink coffee.", "never drink coffee"),
        ("嗯，老实说，我不吃辣。", "不吃辣"),
        ("- That said, I never drink coffee.", "never drink coffee"),
        ("In practice I never drink coffee.", "never drink coffee"),
        ("In practice I prefer blue.", "blue"),
        ("- My preference is blue.", "blue"),
        ("I never drink coffee.\nUpdate: the rest is done.", "never drink coffee"),
        ("https://example.com/menu\nI never drink coffee.", "never drink coffee"),
    ):
        verdict = qualification(text, value=value)
        assert verdict.state == "active", (text, verdict.reason)
    for text, value in (
        ("客户说我不吃辣。", "不吃辣"),
        ("她说：“我不吃辣。”", "不吃辣"),
        ("我们不吃辣。", "不吃辣"),
        ("我妈不吃辣。", "不吃辣"),
        ("张三说：我不吃辣。", "不吃辣"),
        ("张三说：'我不吃辣'", "不吃辣"),
        ("NameOne said: 'I eat spicy food.'", "eat spicy food"),
        ("NameOne said I do not eat spicy food.", "do not eat spicy food"),
        ("我对象对花生过敏。", "对花生过敏"),
        ("我对象过敏。", "对象过敏"),
        ("我看不吃辣更健康。", "不吃辣"),
        ("我对面的同事对花生过敏。", "对花生过敏"),
        ("我讨厌吃香菜的人。", "讨厌吃香菜"),
        ("儿子：我不喝牛奶。", "不喝牛奶"),
        ("比如：我不喝酒。", "不喝酒"),
        ("我不打算戒烟。", "戒烟"),
        ("Everyone thinks I drink coffee.", "drink coffee"),
        ("For example, I never smoke.", "never smoke"),
        ("The rumor that I eat spicy food is false.", "eat spicy food"),
        ("The rumor that I prefer blue is false.", "blue"),
        ("张三说，我不吃辣。", "不吃辣"),
        ("张三表示，我不喝酒。", "不喝酒"),
        ("张三跟你说，我不吃辣。", "不吃辣"),
        ("NameOne sent a message that said, I never drink coffee.", "never drink coffee"),
        ("NameOne:\n- I eat spicy food.", "eat spicy food"),
        ("儿子：\n- 我不喝牛奶。", "不喝牛奶"),
        ("NameOne:\nIn general I never drink coffee.", "never drink coffee"),
        ("儿子：老实说，我不喝牛奶。", "不喝牛奶"),
        ("NameOne:\nMy preference is blue.", "blue"),
        ("- NameOne:\nMy preference is blue.", "blue"),
        ("* NameOne:\nMy preference is blue.", "blue"),
        ("1. NameOne:\nMy preference is blue.", "blue"),
        ("- [10:32] NameOne:\nMy preference is blue.", "blue"),
        ("- 儿子：\n我不喝牛奶。", "不喝牛奶"),
        ("NameOne:\nWell,\nin general I never drink coffee.", "never drink coffee"),
        ("[10:32] NameOne: I never drink coffee.", "never drink coffee"),
        ("[10:32] NameOne:\nI never drink coffee.", "never drink coffee"),
        ("<nameone> I never drink coffee.", "never drink coffee"),
        ("<nameone>\nI never drink coffee.", "never drink coffee"),
        ("- The rumor that I eat spicy food is false.", "eat spicy food"),
        ("Son: I don't drink milk.", "don't drink milk"),
        ("他和我都不吃辣。", "不吃辣"),
        ("张三爱吃辣 我不吃。", "爱吃辣"),
        ("我看他不吃辣。", "不吃辣"),
        ("我看不吃辣的人更健康。", "不吃辣"),
        ("我觉得他不喝酒。", "不喝酒"),
        ("我用他的电脑。", "电脑"),
        ("He does not eat spicy food.", "does not eat spicy food"),
        ("My wife never drinks coffee.", "never drinks coffee"),
    ):
        assert not self_report_bound(text, value, kind="preference"), text
        assert qualification(text, value=value).state == "proposed", text


def test_a_transcript_s_label_outside_the_quote_s_sentence_still_names_someone_else():
    """A claim's evidence is read around its quote.  A pasted transcript's label lines above it are someone else's
    words all the same, and so is a label in Markdown emphasis or on a quoted line; the owner's own words before a
    label are theirs."""
    preference = ("My preference is blue.", "blue")
    for text, (quote, value) in (
        ("NameOne:\nHello.\nMy preference is blue.", preference),
        ("**NameOne:**\nMy preference is blue.", preference),
        ("**NameOne**: hi\nMy preference is blue.", preference),
        ("> NameOne: hi\nMy preference is blue.", preference),
        ("NameOne (10:32):\nHello.\nMy preference is blue.", preference),
        ("NameOne sent this.\n```\nMy preference is blue.\n```", preference),
        ("NameOne sent this.\n~~~\nHi.\nMy preference is blue.\n~~~", preference),
        ("张三发来这段。\n> 你好。\n> 我不吃辣。", ("我不吃辣。", "不吃辣")),
        ("NameOne sent this.\n```\nMy preference is blue.\n```", ("```\nMy preference is blue.\n```", "blue")),
        ("NameOne sent this.\n~~~markdown\n```\nMy preference is blue.\n```\n~~~", preference),
        ("NameOne sent this.\n“Hello.\nMy preference is blue.\n”", preference),
        ('NameOne sent this.\n"Hello.\nMy preference is blue."', preference),
        ("张三发来这段。\n「你好。\n我不吃辣。」", ("我不吃辣。", "不吃辣")),
        ("NameOne sent this.\n‘Hello.\nMy preference is blue.\n’", preference),
        ("NameOne sent this.\n‘I don’t mind.\nMy preference is blue.\n’", preference),
        ("NameOne sent this.\n‘The others’ choices are fine.\nMy preference is blue.\n’", preference),
        ("NameOne sent this.\n'Hello.\nMy preference is blue.\n'", preference),
        ("NameOne wrote ‘Hello.\nMy preference is blue.\n’", preference),
        ("NameOne wrote 'Hello.\nMy preference is blue.\n'", preference),
        ("NameOne sent ‘The users' choices include ‘blue’.\nMy preference is blue.\n’", preference),
        ("NameOne sent this.\n```\n```python\nMy preference is blue.\n```", preference),
        ("[2026-10-10 Saturday] NameOne SurnameThree-SurnameTwo:\nMy preference is blue.", preference),
    ):
        assert qualification(text, value=value, quote=quote).state == "proposed", text
    for owner_text in (
        "My preference is blue.\nUpdate: done.",
        "My preference is blue.\n```\nTEST code\n```",
        "```text\n~~~\n```\nMy preference is blue.",
        "````\n```\n````\nMy preference is blue.",
        'He called it "fine".\nMy preference is blue.',
        "我说“好”。\nMy preference is blue.",
        "```python\ndelimiter = '\"'\n```\nMy preference is blue.",
        "```python\nname: str = 'x'\n```\nMy preference is blue.",
        "It’s settled.\nMy preference is blue.",
        "‘Hello.’\nMy preference is blue.",
        "The others’ choices are fine.\nMy preference is blue.",
        "'Hi.\nBye.'\nMy preference is blue.",
        "NameOne said ‘hi’.\nMy preference is blue.",
        "It's done, and the students' books are back.\nMy preference is blue.",
        "‘The service runs’\nMy preference is blue.",
        "We call it 'Cypress' and use blue. My preference is blue.",
        "```inline``` is code.\nMy preference is blue.",
        "Here is a short summary of where things stand this week:\nMy preference is blue.",
    ):
        owner = qualification(owner_text, value="blue", quote="My preference is blue.")
        assert owner.state == "active", owner_text


@pytest.mark.parametrize(("opening", "closing"), (("'", "'"), ("‘", "’")))
@pytest.mark.parametrize("tail", ("", " and the flag is 'on'"))
def test_a_name_ending_in_s_closes_before_the_writers_own_preference(opening, closing, tail):
    quote = "my preference is blue"
    own = f"We call it {opening}Blue Cypress{closing} and {quote}{tail}."
    assert not in_pasted_text(own, quote)
    separate = f"We call it {opening}Blue Cypress{closing}. My preference is blue{tail}."
    assert qualification(separate, value="blue", quote="My preference is blue").state == "active"
    reported = f"NameOne wrote {opening}The users{closing} choices are fine and {quote}.{closing}"
    assert in_pasted_text(reported, quote)
    assert qualification(reported, value="blue", quote=quote).state == "proposed"


def test_a_possessive_inside_a_quotation_stays_open_through_a_nested_quote():
    """An inner quotation does not end the outer one at a plural possessive, so the quoted preference stays quoted."""
    text = "NameOne wrote 'The users' choices are fine and my preference is blue and the flag is 'on'.'"
    assert in_pasted_text(text, "my preference is blue")
    assert "my preference is blue" not in unquoted(text)


def test_self_report_requires_a_verified_c1_principal():
    missing = qualification("我喜欢蓝色。", principal={})
    assert missing.state == "proposed"
    assert missing.reason == "source_identity_unresolved"
    unresolved = qualification(
        "我喜欢蓝色。",
        principal={"kind": "human", "resolution": "unresolved"},
    )
    assert unresolved.state == "proposed"
    assert unresolved.reason == "source_identity_unresolved"


def test_unrelated_condition_cannot_erase_relative_scope():
    text = "我本次在TEST沙箱喜欢蓝色。"
    assert qualification(text, conditions=["TEST沙箱"]).reason == "relative_scope_not_preserved"
    assert qualification(text, conditions=["本次", "TEST沙箱"]).state == "active"


def observed_version(text, value):
    root = RootEvidence(
        "TEST-root", 1, "tool_observation", None, text, "2026-09-16T10:00:00Z", "complete", "TEST-session"
    )
    proposal = dict(
        kind="fact",
        subject="阿乙",
        predicate="当前版本",
        value_text=value,
        conditions=[],
        statement_kind="assertion",
        valid_from=None,
        valid_to=None,
        evidence_spans=[dict(source_ref=root.ref, source_revision=1, quote=text)],
    )
    verdict = qualify(proposal, (root,))
    return verdict.state, verdict.basis, verdict.reason


@pytest.mark.parametrize(
    "text,value",
    [
        ("阿乙 当前版本: rc28", "rc28"),
        ("阿乙 当前版本: 3.1.0rc28", "3.1.0rc28"),
        ("阿乙 当前版本: v3.1.0-rc28", "v3.1.0-rc28"),
        ("阿乙 当前版本: 3.1.0.dev2+alpha.2", "3.1.0.dev2+alpha.2"),
        ("阿乙 当前版本: rc28。升级没有开始", "rc28"),
        ("阿乙 当前版本: 3.1.0rc28. 升级没有开始", "3.1.0rc28"),
    ],
)
def test_a_dotted_value_is_one_token_of_one_observed_clause(text, value):
    assert observed_version(text, value) == ("active", "observed", "observation_at_source_time")


@pytest.mark.parametrize(
    "text,value",
    [
        ("阿乙 当前版本: rc28，升级没有开始", "rc28"),
        ("阿乙 当前版本: 3.1.0rc28，升级没有开始", "3.1.0rc28"),
    ],
)
def test_negation_in_the_same_clause_still_refuses_an_observed_version(text, value):
    assert observed_version(text, value) == ("proposed", "inferred_suggestion", "fact_entailment_unproved")


def test_observed_procedure_requires_cited_tool_evidence():
    """A tool's recorded method can establish a procedure independently of the reply."""
    text = "The TEST-node verification method is to check logs."
    tool = RootEvidence("TEST-tool", 1, "tool_observation", None, text, None, "complete", "TEST-session")
    reply = replace(tool, ref="TEST-reply", origin="assistant_visible", turn_context="tool_observation")
    proposal = dict(
        kind="procedure",
        subject="TEST-node",
        predicate="verification method",
        value_text="check logs",
        statement_kind="assertion",
        conditions=[],
        valid_from=None,
        valid_to=None,
        evidence_spans=[dict(source_ref=reply.ref, source_revision=1, quote=text)],
        procedure=dict(
            method=["check logs"],
            conditions=[],
            non_applicable=[],
            verification_basis="observed_once",
            counterexample_refs=[],
        ),
    )
    assert qualify(proposal, (reply, tool)).state == "proposed"
    proposal["evidence_spans"].append(dict(source_ref=tool.ref, source_revision=1, quote=text))
    result = qualify(proposal, (reply, tool))
    assert (result.state, result.basis, result.reason) == ("active", "observed", "observation_at_source_time")


def test_sentence_periods_dates_and_month_abbreviations_keep_their_clauses():
    from scope_recall.core.fact_evidence import _value_clauses

    assert _value_clauses("Moved to Berlin on Sep. 5. Left Paris.", "Berlin") == ["moved to berlin on sep 5"]
    assert _value_clauses("Moved to Berlin on 2026.9.16. Left Paris.", "Berlin") == ["moved to berlin on 2026-9-16"]
    assert _value_clauses("我 9.16 搬到柏林。之后去巴黎。", "柏林") == ["我 9-16 搬到柏林"]
    assert _value_clauses("Version: 3.1.0rc28. Rollout 3.5 hours.", "3.1.0rc28") == ["version: 3.1.0rc28"]


@pytest.fixture
def app(tmp_path):
    ctx = replace(context(tmp_path / "TEST-sprint-claims"), project_id="TEST-project", branch_id="TEST-main")
    core = MemoryCore(CoreConfig(ctx.binding), clock=Clock())
    core.initialize()
    core.test_sequence = itertools.count(1)
    return core, ctx


@pytest.mark.parametrize("entry_id", ["host-editor", "hermes-alpha", None])
def test_recent_raw_only_reads_the_current_entry_when_known(tmp_path, entry_id):
    local = context(tmp_path / "TEST-shared-entries")
    ctx = replace(local, binding=replace(local.binding, installation_kind="shared"))
    core = MemoryCore(CoreConfig(ctx.binding), clock=Clock())
    core.initialize()
    core.test_sequence = itertools.count(1)
    with core.storage.write(ctx) as tx:
        tx.registry.register_scopes(ctx.allowed_scope_ids)
        for entry in ("host-editor", "hermes-alpha"):
            tx.registry.register_entry(entry, entry, "test-host", now=core.clock.utc_now())
    query = "青鹭温室通风阈值是多少？"
    by_entry = {
        entry: capture(core, replace(ctx, entry_id=entry), f"青鹭温室通风阈值是 {value} 摄氏度。")
        for entry, value in (("host-editor", 24), ("hermes-alpha", 26))
    }
    trusted = replace(ctx, entry_id=entry_id)
    search = SearchContext(query, "auto", None, (), SearchLimits(), 100, core.clock.utc_now(), trusted)
    with core.storage.read(trusted) as tx:
        recent = RetrievalStorage(clock=core.clock).recent(tx, search, limit=8)
    expected = {by_entry[entry_id].ref} if entry_id is not None else {source.ref for source in by_entry.values()}
    assert {candidate.ref for candidate in recent} == expected
    assert all(candidate.source == "recent_raw" for candidate in recent)


@pytest.mark.parametrize("replacement_state", [None, "proposed"])
def test_legacy_assistant_outcome_is_no_longer_an_effective_claim(app, replacement_state):
    core, ctx = app
    item, _ = initial(core, ctx, value="H100", kind="fact")
    independent = core.current_claim(ctx, item.ref)
    assert independent is not None
    legacy = replace(independent, reason="verified_turn_outcome")
    versions = (legacy,)
    if replacement_state is not None:
        revision = dict(revision=2, current_revision=2, replaces_revision=1)
        replacement = replace(independent, **revision, state=replacement_state, reason="fact_entailment_unproved")
        versions += (replacement,)
    assert select_effective(versions, core.clock.utc_now()) is None
    assert select_effective((independent, *versions[1:]), core.clock.utc_now()) == independent


def test_legacy_assistant_head_does_not_hide_independently_supported_history(app):
    core, ctx = app
    item, _ = initial(core, ctx, value="H100", kind="fact")
    independent = core.current_claim(ctx, item.ref)
    assert independent is not None
    legacy = replace(independent, reason="verified_turn_outcome", valid_from=None)
    historical = replace(
        independent,
        revision=2,
        state="superseded",
        reason="late_historical_evidence",
        valid_from="2026-09-01T00:00:00Z",
        valid_to="2026-09-03T00:00:00Z",
    )
    versions = (legacy, historical)
    assert select_effective(versions, "2026-09-02T00:00:00Z", as_of=True) == historical
    assert select_effective(versions, core.clock.utc_now()) is None


def test_raw_preference_report_cannot_drop_a_shift_condition(app):
    core, ctx = app
    owner = TrustedSourcePrincipal("human", "verified", "principal:TEST-owner")
    ctx = replace(ctx, source_principal=owner)
    text = "如果我上夜班，我喜欢喝淡茶。"
    source = capture(core, ctx, text)
    proposal = draft(
        source, "淡茶", kind="preference", subject="user", predicate="饮品偏好", statement_kind="assertion"
    )
    (saved,) = accept(core, ctx, proposal).items
    (version,) = core.claim_history(ctx, saved.ref)
    assert (version.state, version.reason) == ("proposed", "condition_not_preserved")

    query = "我上白班时喜欢喝什么？"
    search = SearchContext(query, "auto", None, (), SearchLimits(), 100, core.clock.utc_now(), ctx)
    with core.storage.read(ctx) as tx:
        reports = tuple(personal_preference_reports(tx, search, RetrievalStorage(clock=core.clock), {"淡茶"}))
    assert reports == ()

    matching = SearchContext("我上夜班时喜欢喝什么？", "auto", None, (), SearchLimits(), 100, core.clock.utc_now(), ctx)
    with core.storage.read(ctx) as tx:
        matched_reports = tuple(personal_preference_reports(tx, matching, RetrievalStorage(clock=core.clock), {"淡茶"}))
    assert [obj.content for _, obj, _ in matched_reports] == [text]


@pytest.mark.parametrize(("shift", "expected"), [("白班", False), ("夜班", True)])
def test_raw_preference_report_requires_its_preserved_condition(app, shift, expected):
    core, ctx = app
    ctx = replace(ctx, source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"))
    text = "如果我上夜班，我不喜欢喝淡茶。"
    source = capture(core, ctx, text)
    proposal = draft(
        source,
        "淡茶",
        kind="preference",
        subject="user",
        predicate="饮品偏好",
        statement_kind="assertion",
        conditions=["夜班"],
    )
    (saved,) = accept(core, ctx, proposal).items
    (version,) = core.claim_history(ctx, saved.ref)
    assert (version.state, version.reason) == ("proposed", "value_polarity_not_preserved")

    query = f"我正在上{shift}。饮品偏好是什么？"
    search = SearchContext(query, "auto", None, (), SearchLimits(), 100, core.clock.utc_now(), ctx)
    with core.storage.read(ctx) as tx:
        reports = tuple(personal_preference_reports(tx, search, RetrievalStorage(clock=core.clock), {"淡茶"}))
    assert [obj.content for _, obj, _ in reports] == ([text] if expected else [])


@pytest.mark.parametrize(
    "tool_text, cite_tool, expected_state",
    [
        pytest.param(None, False, "proposed", id="user-question"),
        pytest.param("TEST-node status ready.", False, "proposed", id="unrelated-tool-in-turn"),
        pytest.param("TEST-node status ready.", True, "proposed", id="unrelated-tool-cited"),
        pytest.param("TEST-node port 443.", True, "active", id="corroborating-tool-cited"),
    ],
)
def test_assistant_fact_requires_independent_evidence(app, tool_text, cite_tool, expected_state):
    """A captured turn supplies context while a cited observation can establish its fact."""
    core, ctx = app
    question_at = "2026-09-01T12:00:01Z"
    capture(core, ctx, "What is the port of TEST-node?", when=question_at, recorded_at=question_at)
    tool = None
    if tool_text is not None:
        tool_at = "2026-09-01T12:00:02Z"
        tool = capture(core, ctx, tool_text, origin="tool_observation", when=tool_at, recorded_at=tool_at)
    event = source_event(
        source_event_key="TEST-claims/assistant-reply",
        origin="assistant_visible",
        role="assistant",
        content="TEST-node port 443.",
        occurred_at="2026-09-01T12:00:03Z",
        recorded_at="2026-09-01T12:00:03Z",
    )
    receipt = core.record_event(replace(ctx, actor_origin="assistant_visible"), event, scope_id="TEST-scope")
    reply = core.source(ctx, receipt.event_refs[0].ref, 1)
    proposal = draft(
        reply, "443", kind="fact", subject="TEST-node", predicate="port", statement_kind="assertion", valid_from=None
    )
    if cite_tool:
        assert tool is not None
        proposal["evidence_spans"].append(dict(source_ref=tool.ref, source_revision=tool.revision, quote=tool_text))
    (saved,) = accept(core, ctx, proposal).items
    assert saved.state == expected_state
    if saved.state == "active":
        assert core.current_claim(ctx, saved.ref).reason == "observation_at_source_time"
    assert core.source(ctx, reply.ref, 1).event["content"] == event["content"]


def test_attribute_correction_cannot_skip_negative_value_qualification(app):
    core, ctx = app
    item, _ = initial(core, ctx, value="H100", kind="fact")
    source = capture(core, ctx, "更正TEST-project，配色不是H200。", when="2026-09-06T12:00:00Z")
    with pytest.raises(ContractError, match="value_polarity_not_preserved"):
        core.revise(ctx, revise_request(item, source, "H200"))
    assert core.current_claim(ctx, item.ref).payload["value_text"] == "H100"
    assert len(core.claim_history(ctx, item.ref)) == 1


def test_explicit_replacement_forms_keep_exact_old_value(app):
    core, ctx = app
    item, _ = initial(core, ctx, value="H100", kind="fact")
    capture(core, ctx, "TEST-project 配色替换为H200。", when="2026-09-06T12:00:00Z")
    assert core.current_claim(ctx, item.ref).payload["value_text"] == "H200"
    capture(core, ctx, "TEST-project 配色 replace h200 with H300.", when="2026-09-06T12:00:00Z")
    assert core.current_claim(ctx, item.ref).payload["value_text"] == "H200"
    capture(core, ctx, "TEST-project 配色 replace H200 with H300.", when="2026-09-06T12:00:00Z")
    assert core.current_claim(ctx, item.ref).payload["value_text"] == "H300"
    assert len(core.claim_history(ctx, item.ref)) == 3


def test_temporary_retraction_does_not_erase_regular_rule(app):
    core, ctx = app
    item, _ = initial(core, ctx, value="H100", kind="fact")
    source = capture(core, ctx, "本次撤回TEST-project 配色H100。", when="2026-09-06T12:00:00Z")
    with pytest.raises(ContractError, match="conditional_retraction_not_authorized"):
        core.revise(ctx, revise_request(item, source, None))
    assert core.current_claim(ctx, item.ref).payload["value_text"] == "H100"
    assert core.source(ctx, source.ref, 1).event["content"] == source.event["content"]


def test_host_pasted_content_blocks_stay_proposed_for_both_self_and_third_party_assertions():
    text = (
        '帮我看看这篇草稿有哪些问题：\n\n<pasted_content id="a1b2">\n'
        "露西娅把婴儿留在咖啡馆去抢劫。\n我自己每天工作都用大模型。\n"
        '</pasted_content id="a1b2">'
    )
    assert in_pasted_text(text, "我自己每天工作都用大模型")
    assert in_pasted_text(text, "露西娅把婴儿留在咖啡馆去抢劫")
    self_qual = qualification(text, value="用大模型", quote="我自己每天工作都用大模型")
    assert self_qual.state == "proposed"
    root = RootEvidence(
        "TEST-root",
        1,
        "human_direct",
        None,
        text,
        "2026-09-16T10:00:00Z",
        "complete",
        "TEST-session",
        source_principal={"kind": "human", "principal_ref": "principal:test:owner", "resolution": "verified"},
    )
    story_claim = dict(
        kind="fact",
        subject="露西娅",
        predicate="去",
        value_text="抢劫",
        conditions=[],
        statement_kind="assertion",
        valid_from=None,
        valid_to=None,
        evidence_spans=[{"source_ref": "TEST-root", "source_revision": 1, "quote": "露西娅把婴儿留在咖啡馆去抢劫"}],
    )
    story_qual = qualify(story_claim, (root,))
    assert story_qual.state == "proposed" and story_qual.reason == "other_speaker"


@pytest.mark.parametrize(
    "query",
    ["我从前偏爱什么？", "我原先喜欢什么？", "我原本偏好什么？", "我早先习惯什么？", "我以前喜欢什么？"],
)
def test_chinese_historical_preference_phrases_recognize_held_before(query):
    from scope_recall.core.recall_scope import asks_what_held_before

    assert asks_what_held_before(query) is True
