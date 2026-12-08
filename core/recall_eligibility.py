"""Eligibility, ownership, dialogue parsing, and current-slot report helpers for retrieval."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime

from ..contracts import ContractError, utc_timestamp, verified_human_principal_ref
from . import lineage
from .background_context import (
    _conditions_apply,
    _subject_visible_to_current_principal,
    _task_windows,
    profile_owner,
)
from .claim_storage import parse_source_ref
from .claims import canonical_time, pasted_claim_evidence, states_a_value, uncertain_turn_outcome
from .entity_names import eligible_entity_name
from .events import lexical_terms
from .recall_budget import RerankedCandidate
from .recall_confirmation import same_source_session
from .recall_gatekeeper import scrub_for_external_gatekeeper
from .recall_needs import _asserted, _question_names, _resumes, statement_text
from .recall_policy import (
    asked_terms,
    asks_without_answering,
    ends_asking,
    hard_identifiers,
    is_deferral_stub,
    meaningful_query_terms,
    synonym_expansions,
)
from .recall_scope import asks_what_held_before, asks_what_was_said
from .recall_trace import note_removed
from .retrieval import CandidateRef, RetrievedObject, SearchContext, optional_json
from .retrieval_hydration import replacements
from .retrieval_storage import RetrievalStorage
from .source_qualification import (
    AUTHORITY_QUESTION,
    CONDITIONAL,
    SENTENCE_BREAK,
    attributed_to_another,
    bound_literal,
    first_person_reference,
    is_transient_request,
    self_report_bound,
)
from .visibility import allowed

_DIRECT_EVENT_ORIGINS = frozenset({"human_direct", "external_document"})

_BARE_ACTION_REQUEST = re.compile(
    r"(?:^\s*(?:请|帮我|替我|给我|麻烦)(?:只读)?(?:查|看|核对|确认|检索|检查|测试|定位|找)(?:一?下|一?查|一?看)?)"
    r"|(?:^\s*(?:测试[，,：:\s]+)?(?:请|帮我|替我|给我|麻烦)?(?:联网)?(?:搜索|搜)(?:一?下|一?搜)?)"
    r"|(?:^\s*(?:你去|去一趟|去|先)?(?:查下|查一?下|查一?查|看下|看一?下|看一?看|核对一?下|"
    r"定位一?下|检查一?下|确认一?下|找一?下|找下|找一?找|登进|试一?下|试下))"
    r"|(?:^\s*(?:你去|去一趟)[^。！？!?\n]{1,48}(?:，|,)\s*(?:(?:帮我|替我|给我|先)?(?:查|看|找|定位|检查|确认|核对)|[^。！？!?\n]*(?:好像|是不是|连不通|打不开|挂了)))"
    r"|(?:(?:帮我|替我|给我|麻烦|请你?)(?:查下|查一?下|查一?查|看下|看一?下|看一?看|核对一?下|定位一?下|"
    r"检查一?下|确认一?下|找一?下|找下|找一?找|试一?下|试下)\s*[。！!？?~～]*$)"
)

_LEADING_GREETING = re.compile(
    r"^(?:(?:hey|hi|hello|yo|good\s+(?:morning|afternoon|evening)|happy\s+\w+)(?:[\s,!]+(?:there|[A-Z][\w'-]{1,24}))?[\s,!.]+\s*)+",
    re.I,
)
_ANAPHORIC_OPENER = re.compile(
    r"^(?:yeah|yes|yep|nope|nah|no,|thanks|thank\s+you|actually|i\s+actually|that['’]?s|it['’]?s|oh,|ah,|"
    r"aww?|wow|glad|great|sure|same\s+here|me\s+too|right|totally|definitely|probably|maybe|not\s+really)\b"
    r"|^(?:是的|对的|对呀|对，|嗯|好吧|好的|确实|其实|谢谢|感谢|那[个里边]|这[个里边])",
    re.I,
)
_ANAPHORIC_PRONOUN = re.compile(r"\b(?:this|that|those|these|there|it)\b", re.I)

_ASSISTANT_ATTRIBUTION = re.compile(
    r"\b(?:what|which|where|when|how)\b[^.!?]*\b(?:assistant|model|agent|you)\s+"
    r"(?:(?:previously|earlier|once|last time|before)\s+)?"
    r"(?:say|said|suggest(?:ed)?|recommend(?:ed)?|propos(?:e|ed)|told|tell)\b"
    r"|(?:助手|模型|代理|你)(?:此前|之前|以前|当时|上次|刚才|曾经|曾)?(?:说|建议|推荐|提议|提到)[^。！？]*"
    r"(?:什么|哪[个种些项里]|怎么|如何|多少)",
    re.I,
)

_BARE_FACT_DENIAL = re.compile(
    r"(?:不是|并非|绝非|不再使用|不再用|不用|没用|没有用)"
    r"|\b(?:is\s+not|isn['’]t|are\s+not|aren['’]t|does\s+not\s+use|doesn['’]t\s+use"
    r"|no\s+longer\s+(?:uses?|runs?|hosts?|lives?|posts?)|never\s+uses?)\b",
    re.I,
)
_DENIAL_CONTRAST = re.compile(
    r"而是|改用|改为|改成|换成|换用|换为|实际(?:上)?是|其实是|\b(?:but|instead|rather|actually)\b",
    re.I,
)

_IMPLICIT_CONDITION_QUESTION = re.compile(r"(?:时|的时候)\s*(?:能不能|能否|可不可以|是否可以)")

_PERSONAL_REPORT = re.compile(
    r"喜欢|偏好|习惯|爱好|过敏|不吃|不喝|讨厌|受不了|我的要求|我的约束|"
    r"\b(?:I\s+(?:(?:really|always|usually|often|never|sometimes)\s+)*(?:prefer|like|dislike|enjoy|love|hate)"
    r"|my\s+(?:preference|habit|requirement)|(?:cannot|can['’]t)\s+stand)\b",
    re.I,
)

_is_ack_stub = is_deferral_stub


def _english_stem(word: str) -> str:
    """Fold simple English inflections on ASCII words so plural/verb forms match their base."""
    if len(word) >= 5 and word.endswith("ies"):
        return f"{word[:-3]}y"
    for suffix in ("ing", "ed", "es", "er", "s"):
        if len(word) - len(suffix) >= 4 and word.endswith(suffix):
            base = word[: -len(suffix)]
            return base[:-1] if len(base) >= 5 and base.endswith("e") else base
    return word[:-1] if len(word) >= 5 and word.endswith("e") else word


def _stemmed_terms(words) -> set[str]:
    return {_english_stem(w) if w.isascii() and w.isalpha() and len(w) >= 4 else w for w in words}


def _said_within(obj: RetrievedObject, windows: tuple[tuple[str, str], ...]) -> bool:
    """Whether ``obj`` was said within one of ``windows`` (``canonical_time`` bounds, ``[start, end)``)."""
    try:
        moment = canonical_time(dict(obj.metadata).get("occurred_at"))
    except ContractError:
        return False
    return moment is not None and any(start <= moment < end for start, end in windows)


def _event_occurred_epoch(obj: RetrievedObject) -> float | None:
    stamp = dict(obj.metadata).get("occurred_at")
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(utc_timestamp(stamp)).timestamp()
    except ContractError:
        return None


def _unmatched_auto_claim_condition(obj: RetrievedObject, context: SearchContext) -> bool:
    """Whether an ambient preference/constraint claim carries explicit conditions that do not match."""
    if not (context.automatic_injection and obj.kind == "claim" and context.scope is None):
        return False
    payload = optional_json(dict(obj.metadata).get("payload_json")) or optional_json(obj.content)
    if not isinstance(payload, dict) or payload.get("kind") not in {"preference", "constraint"}:
        return False
    conditions = payload.get("conditions")
    return isinstance(conditions, list) and bool(conditions) and not _conditions_apply(conditions, context)


def _spoken_body(text: str) -> str:
    return RetrievalStorage.parse_dialogue_speaker(text)[1]


def _dialogue_speaker_name(text: str) -> str:
    return RetrievalStorage.parse_dialogue_speaker(text)[0]


def _dialogue_question_snippet(text: str, query_stems: set[str]) -> str:
    """Extract the interrogative portion of a dialogue turn for Q->A gatekeeper context."""
    cleaned = " ".join(scrub_for_external_gatekeeper(text).split())
    if not cleaned:
        return ""
    speaker, body = RetrievalStorage.parse_dialogue_speaker(cleaned)
    prefix = cleaned[: len(cleaned) - len(body)] if speaker else ""
    body = body.strip()
    sentences = [part.strip() for part in SENTENCE_BREAK.split(body) if part.strip()]
    q_indices = [idx for idx, sent in enumerate(sentences) if "?" in sent or "？" in sent]
    if not q_indices:
        return ""
    best_idx = max(
        q_indices,
        key=lambda idx: (len(query_stems.intersection(_stemmed_terms(lexical_terms(sentences[idx])))), idx),
    )
    parts = [sentences[best_idx]]
    if not query_stems.intersection(_stemmed_terms(lexical_terms(sentences[best_idx]))):
        context_candidates = [
            (len(query_stems.intersection(_stemmed_terms(lexical_terms(sentences[i])))), i) for i in range(best_idx)
        ]
        best_ctx = max(context_candidates, default=(0, -1))
        if best_ctx[0] > 0:
            parts.insert(0, sentences[best_ctx[1]])
    return f"{prefix}{' '.join(parts)}"[:120].rstrip()


def _is_bare_prompt(text: str) -> bool:
    """Whether a short user message only asks or dispatches an action without stating durable facts."""
    if asks_without_answering(text) or is_transient_request(text):
        return True
    stripped = text.strip()
    return 0 < len(stripped) <= 120 and "。" not in stripped[:-1] and bool(_BARE_ACTION_REQUEST.search(stripped))


def _is_bare_prompt_event(obj: RetrievedObject) -> bool:
    """Detect bare question-only turns across both ``human_direct`` and dialogue ``external_document`` events."""
    if obj.kind != "event":
        return False
    if obj.origin == "human_direct":
        return _is_bare_prompt(obj.content)
    if obj.origin == "external_document":
        body = _spoken_body(obj.content)
        stripped = _LEADING_GREETING.sub("", body).strip()
        return bool(stripped) and asks_without_answering(stripped)
    return False


def _needs_preceding_context(obj: RetrievedObject) -> bool:
    """Whether a top conversational event opens anaphorically and may rely on the immediately preceding turn."""
    if obj.kind != "event" or obj.origin not in _DIRECT_EVENT_ORIGINS:
        return False
    body = _spoken_body(obj.content)
    if not body:
        return False
    if _ANAPHORIC_OPENER.match(body) is not None:
        return True
    return len(body) <= 180 and _ANAPHORIC_PRONOUN.search(body) is not None


def _seeks_turn_reply(text: str) -> bool:
    """Whether a human turn asks a question or dispatches an action whose answer lives in the reply."""
    return _is_bare_prompt(text) or ends_asking(text) or AUTHORITY_QUESTION.search(text) is not None


def _asks_for_assistant(query: str) -> bool:
    """Recognize attribution questions whose answer must be the assistant's own reply."""
    return _ASSISTANT_ATTRIBUTION.search(query) is not None


def _assistant_reply(obj: RetrievedObject) -> bool:
    return obj.kind == "event" and obj.origin == "assistant_visible"


def _ranks_current_values(working: SearchContext) -> bool:
    """A current lookup can prefer a replacement unless the question names a historical window."""
    return (
        working.mode in {"auto", "current"}
        and working.scope is None
        and working.time is None
        and not asks_what_held_before(working.query)
    )


def _named_subjects(payload: dict) -> tuple[str, ...]:
    names = payload.get("entity_names")
    return tuple(
        unicodedata.normalize("NFKC", name).casefold()
        for name in (payload.get("subject"), *(names if isinstance(names, list) else ()))
        if isinstance(name, str) and eligible_entity_name(name)
    )


def _entity_attribute_terms(question: str) -> set[str]:
    """Return non-name asked terms when ``question`` targets named entities alongside a specific attribute."""
    names = _question_names(question)
    if not names:
        return set()
    name_terms = {term for name in names for term in lexical_terms(name)}
    asked = set(asked_terms(question)) or set(meaningful_query_terms(question))
    return asked - name_terms


def _claim_matches_attribute(obj: RetrievedObject, matched: set[str], attr_terms: set[str]) -> bool:
    """Prevent entity-only claim matches from acting as anchors when the question asks a specific attribute."""
    if not attr_terms:
        return bool(matched)
    stemmed_attr = _stemmed_terms(attr_terms)
    if stemmed_attr.intersection(_stemmed_terms(matched)):
        return True
    return bool(stemmed_attr.intersection(_stemmed_terms(lexical_terms(statement_text(obj)))))


def _is_unasserted_raw_event(obj: RetrievedObject) -> bool:
    """Identify cross-session raw human events that only suppose, quote, or deny a fact."""
    if obj.kind != "event" or obj.origin != "human_direct":
        return False
    text = obj.content.strip()
    if not text:
        return False
    if (
        attributed_to_another(text)
        or pasted_claim_evidence(text, text, start=0, end=len(text))
        or not _asserted(text).strip()
    ):
        return True
    if len(text) > 240 or first_person_reference(text) or _DENIAL_CONTRAST.search(text):
        return False
    sentences = [part.strip() for part in SENTENCE_BREAK.split(text) if part.strip()]
    return bool(sentences) and all(_BARE_FACT_DENIAL.search(sentence) is not None for sentence in sentences)


def _comparable_fact_version(version, names: set[str], terms: set[str], *, model_off: bool) -> str | None:
    """Return ``value_text`` if ``version`` is an eligible unconditioned fact matching ``names``."""
    if version is None or version.payload.get("kind") != "fact" or not states_a_value(version):
        return None
    payload = version.payload
    value = payload.get("value_text")
    if (
        payload.get("conditions")
        or not names.intersection(_named_subjects(payload))
        or not isinstance(value, str)
        or (model_off and not terms.intersection(meaningful_query_terms(payload.get("predicate", ""))))
    ):
        return None
    if version.state != "active" and not (
        version.state == "proposed" and version.reason in {"different_source_principal", "fact_entailment_unproved"}
    ):
        return None
    return value


def _slot_report_claim_entries(tx, pool, working, same_session, names, terms, *, model_off: bool) -> dict:
    """Collect comparable claim entries in ``pool`` for cross-version freshness ordering."""
    entries = {}
    for cand, obj in pool:
        if (
            obj.kind != "claim"
            or obj.origin != "human_direct"
            or cand.key in same_session
            or cand.source in {"exact_ref", "recent_raw"}
            or not allowed(tx, "claim", obj.ref, automatic=working.automatic_injection)
        ):
            continue
        stamp = _report_timestamp(dict(obj.metadata).get("occurred_at"))
        version = tx.claims.version(obj.ref, obj.revision)
        value = _comparable_fact_version(version, names, terms, model_off=model_off) if stamp else None
        if stamp and value is not None:
            entries[cand.key] = (obj.ref, stamp, value)
    return entries


def _single_event_slot(
    tx,
    obj: RetrievedObject,
    source,
    linked_claims,
    names: set[str],
    terms: set[str],
    *,
    automatic: bool,
    model_off: bool,
) -> tuple[str, int, str] | None:
    """Resolve the unique comparable claim slot supported by one human event, or None."""
    slots: dict[str, tuple[int, str]] = {}
    for ref, revision in linked_claims:
        if not allowed(tx, "claim", ref, automatic=automatic):
            continue
        version = tx.claims.version(ref, revision)
        value = _comparable_fact_version(version, names, terms, model_off=model_off)
        if value is None or version is None:
            continue
        if (source.scope_id, source.project_id, source.branch_id) != (
            version.scope_id,
            version.project_id,
            version.branch_id,
        ) or not bound_literal(obj.content, value):
            continue
        slots[ref] = (revision, value)
    if len(slots) != 1:
        return None
    ref, (revision, value) = next(iter(slots.items()))
    return ref, revision, value


def _current_slot_reports(tx, pool, working, same_session, *, model_off: bool) -> dict:
    """Identify independently reported values of the same named property using visible claim lineage."""
    names = {name.casefold() for name in _question_names(working.query)}
    if not names or not _ranks_current_values(working) or working.focus_refs or _asks_for_assistant(working.query):
        return {}
    review = {cand.key: obj for cand, obj in pool}
    terms = set(meaningful_query_terms(working.query))
    reports = _slot_report_claim_entries(tx, pool, working, same_session, names, terms, model_off=model_off)
    events = [
        obj
        for cand, obj in pool
        if obj.kind == "event"
        and obj.origin == "human_direct"
        and obj.temporal_status == "current"
        and cand.key not in same_session
        and cand.source not in {"exact_ref", "recent_raw"}
        and names.intersection(lexical_terms(obj.content))
        and not _is_bare_prompt(obj.content)
        and not CONDITIONAL.match(obj.content.lstrip())
        and not uncertain_turn_outcome(obj.content)
    ]
    if not events or (len(events) < 2 and not reports):
        return {}
    support = lineage.supported_claims(tx._check(), [(obj.ref, obj.revision) for obj in events])
    for obj in events:
        stamp = _report_timestamp(dict(obj.metadata).get("occurred_at"))
        source = tx.source(obj.ref, obj.revision)
        if not stamp or source is None or not verified_human_principal_ref(source.event.get("source_principal")):
            continue
        slot = _single_event_slot(
            tx,
            obj,
            source,
            support.get((obj.ref, obj.revision), ()),
            names,
            terms,
            automatic=working.automatic_injection,
            model_off=model_off,
        )
        if slot is None:
            continue
        ref, revision, value = slot
        evidence = (ref, stamp, value)
        reports[("event", obj.ref, obj.revision)] = evidence
        key = ("claim", ref, revision)
        claim = review.get(key)
        if claim is not None and claim.evidence_refs == (f"{obj.ref}@{obj.revision}",) and key not in same_session:
            reports[key] = evidence
    return reports


def _report_timestamp(value: object) -> str | None:
    """Normalize comparable instants and skip reports without a valid timestamp."""
    try:
        return utc_timestamp(value)
    except ContractError:
        return None


def _order_current_reports(ranked, reports, verdict, backend, *, model_free: bool = False):
    """Break close relevance ties within one property by when its independent reports were made."""
    direct = backend == "off" or (model_free and backend in {None, "clue_fallback"})
    if not reports or (not direct and backend != "local_onnx"):
        return ranked
    approved = set(verdict.kept_keys) if verdict is not None else set()
    groups: dict[str, list] = {}
    for position, (candidate, _) in enumerate(ranked):
        report = reports.get(candidate.key)
        scored = isinstance(candidate, RerankedCandidate) and candidate.rerank_score is not None
        if report and (direct or (scored and candidate.key in approved)):
            groups.setdefault(report[0], []).append((position, candidate, report))
    ranked = list(ranked)
    duplicates: set[str] = set()
    for group in groups.values():
        first, older, (_, old_time, old_value) = group[0]
        last, newer, (_, new_time, new_value) = max(group, key=lambda item: (item[2][1], item[1].kind == "event"))
        if new_time <= old_time or new_value == old_value:
            continue
        if not direct and abs(older.rerank_score - newer.rerank_score) > 0.12:
            continue
        ranked[first], ranked[last] = ranked[last], ranked[first]
        # The packet puts a claim ahead of its raw duplicate. Keep the older
        # assertion once, behind the newer independent source.
        if older.kind == "claim":
            duplicates.update(ranked[last][1].evidence_refs)
    return [pair for pair in ranked if pair[0].kind != "event" or f"{pair[0].ref}@{pair[0].revision}" not in duplicates]


def _owns_preference(payload: dict, working: SearchContext) -> bool:
    """Allow a bound personal subject or a rule explicitly scoped to the current project."""
    subject = payload.get("subject")
    if not _subject_visible_to_current_principal(subject, working):
        return False
    return isinstance(subject, str) and (
        subject.startswith("principal:human:") or subject == working.trusted_context.project_id
    )


def _personal_slot_requested(payload: dict, terms: set[str], *, partial_value: bool = False) -> bool:
    """Match the requested property or a value offered as a choice in the question."""
    predicate, value = payload.get("predicate"), payload.get("value_text")
    if isinstance(predicate, str) and terms.intersection(lexical_terms(predicate)):
        return True
    value_terms = set(meaningful_query_terms(value)) if isinstance(value, str) else set()
    return bool(value_terms and (terms.intersection(value_terms) if partial_value else value_terms <= terms))


def _personal_topic_terms(question: str) -> set[str]:
    """Expand inflections and short CJK spans for matching a profile's canonical property name."""
    terms = set(asked_terms(question)) - {"me", "my", "mine", "myself", "like", "prefer", "preferred"}
    variants = set(synonym_expansions(question))
    for term in terms:
        if term.isascii() and term.isalpha() and len(term) >= 4:
            variants.update((term + "s", term + "ing"))
            if term.endswith("s"):
                variants.add(term[:-1])
    # A lexical bigram may be separated by one modifier in a short question.
    if len(question) <= 24:
        variants.update(
            a + c
            for a, b, c in zip(question, question[1:], question[2:], strict=False)
            if a + b in terms and b + c in terms
        )
    return terms | variants


def _personal_query(working: SearchContext, question: str, *, allow_implicit: bool = False) -> bool:
    """Use the verified profile for a personal question with no named external target or past scope."""
    return (
        working.mode in {"auto", "current"}
        and _ranks_current_values(working)
        and not working.focus_refs
        and profile_owner(working.trusted_context) is not None
        and not _question_names(question)
        and not hard_identifiers(question)
        and not _asks_for_assistant(question)
        and not asks_what_was_said(question)
        and asks_without_answering(question)
        and (
            first_person_reference(question)
            or (allow_implicit and _IMPLICIT_CONDITION_QUESTION.search(question) is not None)
        )
    )


def _points_to(candidate: CandidateRef, working: SearchContext) -> bool:
    return (
        candidate.source == "exact_ref"
        or candidate.ref in working.focus_refs
        or f"{candidate.ref}@{candidate.revision}" in working.focus_refs
    )


def _personal_report(text: str) -> bool:
    """Recognize self-reports while allowing first-person accounts of ordinary project work."""
    if not first_person_reference(text):
        return False
    return _PERSONAL_REPORT.search(text) is not None or any(
        self_report_bound(clause, clause, kind="fact")
        for part in re.split(r"[。！？.!?;\n]+", text)
        if (clause := part.strip())
    )


def _preference_report_topic(obj, payload, terms, working) -> str:
    """Supply an independently nominated property as context for an indirect personal report."""
    predicate, conditions = payload.get("predicate"), payload.get("conditions")
    if (
        obj.kind != "event"
        or not isinstance(predicate, str)
        or not terms.intersection(lexical_terms(predicate))
        or _PERSONAL_REPORT.search(obj.content)
        or (conditions and not _conditions_apply(conditions, working))
    ):
        return ""
    return scrub_for_external_gatekeeper(predicate).strip()[:96]


def _foreign_preference_source(tx, obj, working, owner, *, personal_question: bool) -> bool:
    """Apply speaker ownership to a raw turn as well as to its derived preference."""
    source = tx.source(obj.ref, obj.revision)
    if source is None:
        return False
    speaker = verified_human_principal_ref(source.event.get("source_principal"))
    if speaker is not None and speaker == owner:
        return False
    if speaker is not None and (personal_question or _personal_report(obj.content)):
        return True
    if speaker is None and owner is None:
        return False
    links = tx.remembered(
        ("supported_claims", obj.ref, obj.revision),
        lambda: lineage.supported_claims(tx._check(), ((obj.ref, obj.revision),)).get((obj.ref, obj.revision), ()),
    )
    return any(
        version.payload.get("kind") in {"preference", "constraint"} and not _owns_preference(version.payload, working)
        for ref, revision in links
        if (version := tx.claims.version(ref, revision)) is not None
    )


def _unbound_episode_matches(tx, candidate, obj, working) -> bool:
    """Bind projectless task evidence to the exact session or requested task series."""
    trusted = working.trusted_context
    if obj.evidence_refs and all(
        same_source_session(tx.source(*parse_source_ref(ref)), trusted) for ref in obj.evidence_refs
    ):
        return True
    if not trusted.task_anchor:
        return False
    anchored = tx.remembered(
        ("recall_task_anchor", trusted.task_anchor),
        lambda: frozenset(tuple(row) for rows in _task_windows(tx, working, project_only=True) for row in rows),
    )
    return (candidate.ref, candidate.revision) in anchored


def _eligible_automatic_pairs(tx, pairs, working, question):
    """Keep the same ownership and episode boundary for model review and packet release."""
    if not working.automatic_injection:
        return pairs
    owner = profile_owner(working.trusted_context)
    personal_question = _personal_query(working, question)

    def admitted(candidate, obj):
        if _points_to(candidate, working):
            return True
        if obj.kind == "claim":
            payload = optional_json(obj.content)
            return (
                not isinstance(payload, dict)
                or payload.get("kind") not in {"preference", "constraint"}
                or _owns_preference(payload, working)
            )
        if obj.kind == "event" and obj.origin == "human_direct":
            return not _foreign_preference_source(tx, obj, working, owner, personal_question=personal_question)
        if obj.kind == "episode" and working.trusted_context.project_id is None:
            return _unbound_episode_matches(tx, candidate, obj, working)
        return True

    eligible = [pair for pair in pairs if admitted(*pair)]
    note_removed(pairs, eligible, "auto_ownership_or_task")
    return eligible


def _structured_evidence(obj: RetrievedObject, working: SearchContext) -> bool:
    """Require a live record with accessible evidence before relaxing model admission."""
    if obj.temporal_status != "current" or not obj.evidence_refs or replacements(obj):
        return False
    if obj.origin == "inductive_observation":
        return False
    if obj.kind == "episode":
        return _resumes(obj)
    return (
        obj.kind in {"claim", "procedure"}
        and dict(obj.metadata).get("state") == "active"
        and not _unmatched_auto_claim_condition(obj, working)
    )


__all__ = [
    "_DIRECT_EVENT_ORIGINS",
    "_asks_for_assistant",
    "_assistant_reply",
    "_claim_matches_attribute",
    "_current_slot_reports",
    "_dialogue_question_snippet",
    "_dialogue_speaker_name",
    "_eligible_automatic_pairs",
    "_english_stem",
    "_entity_attribute_terms",
    "_event_occurred_epoch",
    "_foreign_preference_source",
    "_is_ack_stub",
    "_is_bare_prompt",
    "_is_bare_prompt_event",
    "_is_unasserted_raw_event",
    "_named_subjects",
    "_needs_preceding_context",
    "_order_current_reports",
    "_owns_preference",
    "_personal_query",
    "_personal_report",
    "_personal_slot_requested",
    "_personal_topic_terms",
    "_points_to",
    "_preference_report_topic",
    "_ranks_current_values",
    "_report_timestamp",
    "_said_within",
    "_seeks_turn_reply",
    "_slot_report_claim_entries",
    "_spoken_body",
    "_stemmed_terms",
    "_structured_evidence",
    "_unbound_episode_matches",
    "_unmatched_auto_claim_condition",
]
