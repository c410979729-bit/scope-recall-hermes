"""Conservative validation for durable project-name aliases."""

from __future__ import annotations

import re
import unicodedata
from ipaddress import ip_address
from itertools import combinations

from ..contracts import ContractError
from .fact_identity import normalize_fact_component
from .language_resources import language_rules
from .source_qualification import (
    AUTHORITY_QUESTION,
    CLAUSE_BREAK,
    CONDITIONAL,
    bound_literal,
    literal_spans,
    preserves_qualifiers,
)
from .subject_binding import quote_neighbourhood

ENTITY_KINDS = ("fact", "preference", "constraint", "decision", "intention")
_RULES = language_rules("aliases")
_NEGATED = re.compile(_RULES["negated"], re.I)
_HYPOTHETICAL = re.compile(CONDITIONAL.pattern + _RULES["hypothetical"], re.I)
_NAME_CHAR = r"\w\u3400-\u9fff./\\-"
_IDENTIFIER_NUMBER = re.compile(r"(\d+)")
_SENTENCE_BREAK = re.compile(r"(?:[。！？!?；;\n]+|\s+(?=\d+[.、)）](?!\d)))")
_LIST_ITEM_PREFIX = re.compile(r"^\s*(?:[\(（]\d+[\)）]|\d+[.、)）])\s*")
_NEGATED_SUBJECT_HEAD = re.compile(r"(?:不是|并非|不叫|不算|别把|不要把)\s*$")
_NON_EQUIVALENT_BETWEEN = re.compile(
    r"(?:不属于|不是|并非|不叫|不同于|区别于|不等于|属于|归属于|归入|归到|作为|做为|充当|当作|当做|包含|包括|"
    r"\b(?:is\s+not|are\s+not|not\s+the\s+same\s+as|belongs?\s+to|part\s+of|serves?\s+as|acts?\s+as)\b)",
    re.I,
)
_PARENTHETICAL_LEAD = (
    r"(?:(?:又称|又叫|也叫|亦称|俗称|简称为?|全称为?|别称为?|别名[是为]?|代号[是为]?|原名[是为]?|"
    r"曾用名[是为]?|英文名[是为]?|中文名[是为]?|主机名[是为]?|即(?![使便将刻])\s*|"
    r"(?:also\s+called|also\s+known\s+as|aka|a\.k\.a\.|alias(?:\s+is)?|codenamed|short\s+for|i\.e\.)\s*)[ \t:：]*)?"
)
_DIRECT_SELF_ALIAS_BETWEEN = re.compile(
    r"[ \t]*(?:"
    r"(?:的)?[ \t]*(?:名字|名称|项目名|服务名|系统名|产品名)?[ \t]*(?:已经|已|正式|统一)?[ \t]*"
    r"(?:改名为|更名为|改称|改叫|叫做|叫作|又称|又叫|也叫|亦称|俗称|简称为?|全称为?|别称为?|"
    r"别名[是为]?|代号[是为]?|原名[是为]?|曾用名[是为]?|英文名[是为]?|中文名[是为]?|主机名[是为]?|(?<!立)(?:改成|改为))"
    r"|(?:is[ \t]+|was[ \t]+)(?:also[ \t]+)?called"
    r"|(?:is[ \t]+|was[ \t]+)?(?:also[ \t]+called|also[ \t]+known[ \t]+as|aka|a\.k\.a\.|known[ \t]+as|"
    r"renamed(?:[ \t]+to)?|formerly(?:[ \t]+called)?|codenamed|short[ \t]+for|alias(?:[ \t]+is)?)"
    r")[ \t:：“\"'「『‘]*",
    re.I,
)


def _identifier_signature(name: str) -> tuple[tuple[str, ...], tuple[str | int, ...]]:
    """Separate an identifier's fixed text from its numbers, or canonicalize an IP address."""
    label = normalize_fact_component(name.strip().strip("`\"'“”‘’"), allow_empty=True)
    try:
        return (), (str(ip_address(label)),)
    except ValueError:
        parts = _IDENTIFIER_NUMBER.split(label)
    # Fold separators next to numbers while preserving digit width (e.g. node-01 vs node-1) and DNS labels.
    stem = tuple(part.strip(" -_") for part in parts[::2])
    return stem, tuple(parts[1::2])


def entity_identifiers_conflict(source: str, name: object, target: str) -> bool:
    """Veto entity equivalence across different addresses or numbers in the same naming pattern."""
    signatures = (
        _identifier_signature(value)
        for value in (source, name, target)
        if isinstance(value, str) and len(value.strip()) <= 240
    )
    return any(
        a_stem == b_stem and a_numbers != b_numbers
        for (a_stem, a_numbers), (b_stem, b_numbers) in combinations(signatures, 2)
    )


def _folded_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold()


def entity_relation_conflicts_in_text(text: str, left: object, right: object) -> bool:
    """Return True when one clause places a negation, containment, or role relation between two names."""
    if not isinstance(text, str) or not isinstance(left, str) or not isinstance(right, str):
        return False
    a, b = _folded_text(left.strip()), _folded_text(right.strip())
    if not a or not b or a == b:
        return False
    for clause in CLAUSE_BREAK.split(_folded_text(text)):
        if not bound_literal(clause, a) or not bound_literal(clause, b):
            continue
        for first, second in ((a, b), (b, a)):
            if any(
                m1.end() <= m2.start() and _NON_EQUIVALENT_BETWEEN.search(clause[m1.end() : m2.start()]) is not None
                for m1 in literal_spans(clause, first)
                for m2 in literal_spans(clause, second)
            ):
                return True
    return False


def _has_parenthetical_apposition(sentence: str, first: str, second: str) -> bool:
    pattern = re.compile(
        rf"(?<![{_NAME_CHAR}]){re.escape(first)}\s*[（(\[【]\s*{_PARENTHETICAL_LEAD}"
        rf"[“\"'「『‘]?{re.escape(second)}[”\"'」』’]?\s*[）)\]】]",
        re.I,
    )
    return pattern.search(sentence) is not None


def _has_comma_apposition(sentence: str, first: str, second: str) -> bool:
    cue = (
        r"(?:即(?![使便将刻])|又称|又叫|也叫|亦称|俗称|简称为?|全称为?|别称为?|别名[是为]?|"
        r"(?:also\s+called|also\s+known\s+as|aka|a\.k\.a\.|known\s+as|renamed(?:\s+to)?|"
        r"formerly(?:\s+called)?|codenamed|short\s+for|alias(?:\s+is)?|i\.e\.))"
    )
    pattern = re.compile(
        rf"(?<![{_NAME_CHAR}]){re.escape(first)}\s*[，,]\s*{cue}[ \t:：]*"
        rf"[“\"'「『‘]?{re.escape(second)}(?=$|[\s，,。.;；!！?？\”\"'」』’）)\]】])",
        re.I,
    )
    return pattern.search(sentence) is not None


def _has_comma_rename(sentence: str, first: str, second: str) -> bool:
    """Match colloquial two-clause renames (e.g. ``码核不好听，改成爱码吧``) when the rename clause is affirmative."""
    clauses = CLAUSE_BREAK.split(sentence)
    rename_tail = re.compile(
        r"^\s*(?:那就|干脆|直接|不如|还是|统一|正式)?\s*"
        rf"(?:改名为|更名为|改称|改叫|(?<!立)(?:改成|改为))[ \t:：“\"'「『‘]*{re.escape(second)}"
        r"(?:[吧呀啦嘛呢哈了])?(?=$|[\s，,。.;；!！?？\”\"'」』’）)\]】])",
        re.I,
    )
    for idx in range(len(clauses) - 1):
        head = _LIST_ITEM_PREFIX.sub("", clauses[idx]).strip()
        tail = clauses[idx + 1]
        if not head or len(head) > len(first) + 12 or _NEGATED.search(tail):
            continue
        spans = literal_spans(head, first)
        if not spans or any(_NEGATED_SUBJECT_HEAD.search(head[: span.start()]) for span in spans):
            continue
        if rename_tail.search(tail) is not None:
            return True
    return False


def _has_direct_self_alias(sentence: str, a: str, b: str, *, sentence_negated: bool = False) -> bool:
    if not sentence_negated and (_has_comma_apposition(sentence, a, b) or _has_comma_apposition(sentence, b, a)):
        return True
    if _has_comma_rename(sentence, a, b) or _has_comma_rename(sentence, b, a):
        return True
    for clause in CLAUSE_BREAK.split(sentence):
        if _NEGATED.search(clause) or not bound_literal(clause, a) or not bound_literal(clause, b):
            continue
        for first, second in ((a, b), (b, a)):
            if any(
                m1.end() <= m2.start() and _DIRECT_SELF_ALIAS_BETWEEN.fullmatch(clause[m1.end() : m2.start()])
                for m1 in literal_spans(clause, first)
                for m2 in literal_spans(clause, second)
            ):
                return True
    return False


def affirmative_self_alias_in_text(text: str, subject: object, name: object) -> bool:
    """Require an explicit rename, alias cue, or parenthetical apposition directly binding two names."""
    if not isinstance(text, str) or not isinstance(subject, str) or not isinstance(name, str):
        return False
    a, b = _folded_text(subject.strip()), _folded_text(name.strip())
    if not a or not b:
        return False
    if a == b:
        return True
    if entity_relation_conflicts_in_text(text, subject, name):
        return False
    for sentence in _SENTENCE_BREAK.split(text):
        folded = _folded_text(sentence)
        if not bound_literal(folded, a) or not bound_literal(folded, b):
            continue
        if AUTHORITY_QUESTION.search(sentence) or _HYPOTHETICAL.search(sentence):
            continue
        negated = _NEGATED.search(sentence) is not None
        if not negated and (_has_parenthetical_apposition(folded, a, b) or _has_parenthetical_apposition(folded, b, a)):
            return True
        if _has_direct_self_alias(folded, a, b, sentence_negated=negated):
            return True
    return False


def _rename_pattern(anchor: str, name: str) -> re.Pattern[str]:
    """Match a complete old identity and complete new name in one clause."""

    return re.compile(
        rf"(?<![{_NAME_CHAR}]){re.escape(anchor)}[ \t]*"
        rf"{_RULES['project']}[ \t]*"
        rf"{_RULES['aspect']}[ \t]*"
        rf"{_RULES['rename']}[ \t]*"
        rf"[“\"'「]?{re.escape(name)}"
        rf"(?=$|[”\"'」\s，,。.;；!！?？])",
        re.I,
    )


def _relation_clause(text: str, match: re.Match[str]) -> str:
    """Return only the punctuation-delimited clause containing a relation."""

    before = list(CLAUSE_BREAK.finditer(text, 0, match.start()))
    left = before[-1].end() if before else 0
    after = CLAUSE_BREAK.search(text, match.end())
    right = after.start() if after else len(text)
    return text[left:right]


def validate_alias_source(
    text: str,
    name: str,
    target,
    *,
    source_text: str,
) -> None:
    """Require an asserted, human-readable name relation.

    The model may propose a shape, but only the captured source can authorize
    the alias.  Keep this check local to alias handling because ordinary claim
    negation rules deliberately do not apply to every claim kind.
    """
    quote = text
    content = source_text
    if (
        not isinstance(quote, str)
        or not isinstance(content, str)
        or not name
        or name not in content
        or not quote
        or quote not in content
    ):
        raise ContractError("ACCESS_DENIED", "alias_name_not_bound")
    # A name appearing beside an arbitrary valid ref does not establish identity.
    # The full source must connect the target's actual stable subject or its
    # previously sourced name to the complete new name within one clause. The
    # quote must contain that complete relation; it cannot drop a leading name
    # or a qualifier and then authorize a different assertion.
    anchors = {target.payload["subject"], target.payload["value_text"]}
    for anchor in anchors:
        if not isinstance(anchor, str) or not anchor:
            continue
        for match in _rename_pattern(anchor, name).finditer(content):
            clause = _relation_clause(content, match)
            if (
                AUTHORITY_QUESTION.search(clause)
                or _NEGATED.search(clause)
                or _HYPOTHETICAL.search(clause)
                or not preserves_qualifiers(content, quote)
                or match.group(0) not in quote
            ):
                continue
            return
    raise ContractError("ACCESS_DENIED", "alias_relation_not_bound")


def validate_alias_target(
    target, *, scope_id: str, project_id: str | None, branch_id: str | None, entity: bool = False
) -> None:
    """Bind an alias to one live claim in the caller's exact identity scope."""
    if target is None or target.scope_id != scope_id:
        raise ContractError("ACCESS_DENIED", "alias_target_scope")
    if target.project_id != project_id or target.branch_id != branch_id:
        raise ContractError("ACCESS_DENIED", "alias_target_project")
    if target.state != "active" or target.suppressed:
        raise ContractError("ACCESS_DENIED", "alias_target_not_live")
    if entity:
        if target.payload["kind"] not in ENTITY_KINDS:
            raise ContractError("ACCESS_DENIED", "alias_target_not_entity")
    elif target.payload["kind"] != "fact" or target.payload["predicate"].casefold() not in _RULES["name_predicates"]:
        raise ContractError("ACCESS_DENIED", "alias_target_not_name_identity")


def _record_content(item) -> str:
    content = getattr(item, "content", None)
    if isinstance(content, str):
        return content
    event = getattr(item, "event", None)
    return event.get("content", "") if isinstance(event, dict) and isinstance(event.get("content"), str) else ""


def _span_windows(span: dict, by_ref: dict[tuple[object, object], str]) -> tuple[str, ...]:
    quote = span.get("quote", "")
    content = by_ref.get((span.get("source_ref"), span.get("source_revision")), "")
    return (quote, quote_neighbourhood(content, quote)) if content else (quote,)


def _alias_proof_spans_valid(source, target, alias, alias_name, *, sources=()) -> bool:
    source_subject = source.payload.get("subject")
    target_subject = target.payload["subject"]
    source_names = {source_subject, *source.payload.get("entity_names", [])}
    if (
        alias_name not in source_names
        or target_subject != alias.payload["subject"]
        or entity_identifiers_conflict(source.payload["subject"], alias_name, target_subject)
    ):
        return False
    by_ref: dict[tuple[object, object], str] = {
        (getattr(item, "ref", None), getattr(item, "revision", None)): _record_content(item) for item in sources
    }
    spans = (*source.payload.get("evidence_spans", ()), *target.payload.get("evidence_spans", ()))
    if any(
        entity_relation_conflicts_in_text(text, alias_name, target_subject)
        or entity_relation_conflicts_in_text(text, source_subject, target_subject)
        or entity_relation_conflicts_in_text(text, source_subject, alias_name)
        for span in spans
        for text in _span_windows(span, by_ref)
    ):
        return False
    return alias_name == source_subject or any(
        affirmative_self_alias_in_text(text, source_subject, alias_name)
        for span in source.payload.get("evidence_spans", ())
        for text in _span_windows(span, by_ref)
    )


def entity_alias_proof(tx, alias, target, now: str) -> bool:
    """Accept only a stored judgement whose two live fact versions still match the alias.

    Retraction, a changed endpoint, a deleted source or a different audience invalidates
    the relation without changing either fact. No model is called while reading.
    """
    from .claims import evidence_refs, valid_at
    from .visibility import allowed

    row = (
        tx._check()
        .execute(
            "SELECT source_ref,source_revision,target_ref,target_revision FROM entity_alias_proofs "
            "WHERE alias_ref=? AND alias_revision=?",
            (alias.ref, alias.revision),
        )
        .fetchone()
    )
    if row is None or (target.ref, target.revision) != (row[2], row[3]):
        return False
    source = tx.claims.version(row[0], row[1])
    if source is None:
        return False
    audience = (alias.scope_id, alias.project_id, alias.branch_id)
    records = []
    for version in (source, target):
        if (
            (version.scope_id, version.project_id, version.branch_id) != audience
            or version.current_revision != version.revision
            or version.state != "active"
            or version.suppressed
            or not valid_at(version, now, historical=False)
            or not allowed(tx, "claim", version.ref, automatic=False)
        ):
            return False
        try:
            records.extend(tx.claims.live_sources(evidence_refs(version.payload), version.scope_id))
        except ContractError:
            return False
    alias_name = alias.payload.get("alias", {}).get("name")
    return _alias_proof_spans_valid(source, target, alias, alias_name, sources=records)
