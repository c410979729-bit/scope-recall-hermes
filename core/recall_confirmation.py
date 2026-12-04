"""Session/project proximity weighting and bounded seed selection for automatic recall."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from typing import Any

from .claims import is_denial, uncertain_turn_outcome
from .events import lexical_terms
from .recall_needs import _names, evidence_roots
from .recall_policy import asked_terms, asks_without_answering, code_identifiers, meaningful_query_terms
from .recall_scope import asks_what_was_said
from .retrieval import CandidateRef, RetrievedObject, SearchContext

#: Maximum number of distinct-evidence-root seeds expanded in one automatic recall pass.
MAX_AUTO_EXPANSION_SEEDS = 4
#: Maximum neighbors admitted per seed in automatic mode.
MAX_AUTO_NEIGHBORS_PER_SEED = 2
#: RRF-calibrated session/project proximity and assistant-role tie-breakers.
SAME_SESSION_PROXIMITY = 1.015
SAME_PROJECT_PROXIMITY = 1.00
OTHER_PROJECT_PROXIMITY = 0.985
ASSISTANT_EVENT_WEIGHT = 0.992

_INNER_CONN = r"(?:of|de|del|da|la|le|van|von|the|and|for)"
_NAME = re.compile(
    rf"(?:(?-i:[A-Z])(?:[\w'-]*|\.)(?:\s+(?:{_INNER_CONN}\s+)?(?-i:[A-Z])(?:[\w'-]*|\.)){{0,4}})|[\u3400-\u9fff]{{2,}}",
    re.UNICODE,
)
_SENTENCE_INTERNAL_PERIOD = re.compile(r"[a-z0-9]{2}\.\s+[A-Z]")
_COMPOSITIONAL_EN = re.compile(
    r"(?:\bof\b[^?.!]{1,64}\bof\b)"
    r"|(?:\b(?:in\s+which|to\s+which|with\s+which|for\s+which|from\s+which|on\s+which|whose)\b[^?.!]{1,64}"
    r"\b(?:of|is|was|does|did|has|belongs?|associated|educated|origin(?:ates?)?|created|made|works?|plays?|runs?|uses?|written|come\s+from)\b)"
    r"|(?:(?<=\w\s)where\b[^?.!]{1,64}\b(?:of|is|was|does|did|has|belongs?|associated|educated|origin(?:ates?)?|created|made|works?|plays?|runs?|uses?|written|come\s+from|holds?|born|died)\b)"
    r"|(?:\b(?:who|that|which)\s+(?:founded|created|developed|wrote|directed|employs|works?\s+for|belongs?\s+to|"
    r"originates?|specializes?|associated\s+with|plays?|married|leads?|manages?|runs?|owns?|hosts?)\b)"
    r"|(?:\b(?:the|a|an)\s+(?:\w+\s+){0,2}(?:company|organization|country|city|sport|religion|genre|person|position|team|school|university)\s+"
    r"(?:that|which|who|where)\b)"
    r"|(?:['’]s\b[^?.!]{1,48}\b(?:of|['’]s|position|partner|spouse|author|founder|creator|employer|company|country|city|sport|religion)\b"
    r"|\bof\b[^?.!]{1,48}['’]s\b)"
    r"|(?:\b(?:spouse|partner|author|founder|chairperson|ceo|director|manager|employer|creator|performer|birthplace|"
    r"origin|capital|country|continent|city|sport|religion|database|service|company)\s+of\b)"
    r"|(?:\b(?:used|founded|created|written|performed|directed|managed|owned|hosted|built|operated|played|employed)\s+by\b)"
    r"|(?:\bassociated\s+with\b|\baccording\s+to\s+(?:its|his|her|their)\s+\w+\b)",
    re.I,
)
_COMPOSITIONAL_ZH = re.compile(r"的[^？?。!！]{1,24}的")
_LEADING_INDEX = re.compile(r"^\s*(?:\d{1,6}[.)]\s+|[-*•]\s+)")
_SPEAKER_PREFIX = re.compile(r"^\s*([A-Z][\w'-]{1,24})\s*:\s+")
_VOCATIVE_GREETING = re.compile(
    r"(?:^|[.!?]\s+)(?:hey|hi|hello|thanks?|thank\s+you|wow|glad|congrats?|sorry|yeah|yes|yep|sure|okay|ok|oh|aw|aww)"
    r"[\s,!]+([A-Z][\w'-]{1,24})\b",
    re.I,
)
_OBJECT_VALUE = re.compile(
    r"(?:\b(?:is|was|were|are|of|by|to|uses?|runs?|plays?|called|named)\s+)"
    r"(?!(?:is|was|were|are|the|a|an)\b)"
    r"([^\W\d_A-Z](?:[^\W_A-Z]|-)*(?:\s+(?!(?:is|was|were|are)\b)[^\W\d_A-Z](?:[^\W_A-Z]|-)*){0,2})\s*[.!?]?\s*$",
    re.UNICODE,
)
_SUBJECT_BREAK = re.compile(
    r"\s+(?:is|was|were|are|has|have|had|died|worked|works?|plays?|runs?|uses?|belongs?|lives?|created|founded|"
    r"located|educated|associated|affiliated|born|written|spoken|known|serves?|performed|directed|managed|married)\b",
    re.I,
)
_SLOT_SPLIT = re.compile(
    r"^(.{3,120}?\b(?:"
    r"(?:is|was|were|are|plays?|works?|worked|died|lives?|belongs?|originated|serves?|graduated|studied)"
    r"(?:\s+(?:[a-z]{1,16}\s+){0,5}(?:is|was|were|are|in|at|on|of|by|to|for|from|with|as))"
    r"|(?:is|was|were|are)"
    r"))\s+(.{2,100}?)[.!?]?\s*$"
)
_SLOT_SPLIT_ZH = re.compile(
    r"^(.{4,60}?(?:是|位于|在|使用|端口为|端口是|改为|换成|属于|毕业于))\s*(.+?)[。！？.!?]?\s*$"
)
_STOP_OPENERS = frozenset(
    {
        "the",
        "this",
        "that",
        "these",
        "those",
        "here",
        "there",
        "in",
        "on",
        "at",
        "by",
        "from",
        "with",
        "actually",
        "anyway",
        "however",
        "well",
        "yes",
        "yeah",
        "no",
        "hey",
        "hi",
        "hello",
        "thanks",
        "thank",
        "wow",
        "sure",
        "glad",
        "great",
    }
)
_ALIAS = re.compile(r"别名|别称|昵称|小名|又名|也叫")
_GENERIC_ENTITIES = frozenset(
    {
        "finance",
        "hr",
        "marketing",
        "sales",
        "engineering",
        "operations",
        "support",
        "customer service",
        "department",
        "company",
        "library",
        "office",
        "venue",
        "city",
        "country",
        "continent",
        "sport",
        "position",
        "religion",
        "university",
        "author",
        "spouse",
        "partner",
        "capital",
        "language",
        "founder",
        "location",
        "place",
        "work",
        "birth",
        "time",
        "today",
        "yesterday",
        "tomorrow",
        "year",
        "years",
        "month",
        "months",
        "week",
        "weeks",
        "day",
        "days",
        "客服中心",
        "客服",
        "财务",
        "财务部",
        "人事部",
        "技术部",
        "公司",
        "办公室",
        "展馆",
        "图书馆",
    }
)


def asks_compositional_chain(question: str) -> bool:
    """Whether ``question`` expresses a multi-hop relational composition (e.g., X of the Y of Z)."""
    text = unicodedata.normalize("NFKC", question).strip()
    if len(text) > 320:
        return False
    return _COMPOSITIONAL_EN.search(text) is not None or _COMPOSITIONAL_ZH.search(text) is not None


def _strip_leading_index(text: str) -> str:
    return _LEADING_INDEX.sub("", unicodedata.normalize("NFKC", text)).strip()


def _strip_speaker_prefix(text: str) -> tuple[str | None, str]:
    """Separate a leading dialogue attribution (`Speaker: ...`) from the spoken body."""
    match = _SPEAKER_PREFIX.match(text)
    if match is None:
        return None, text
    return match.group(1), text[match.end() :].strip()


_SLOT_NEGATION_EN = re.compile(r"(?:\b(?:not|no\s+longer|never|cannot)\b|n['’]t\b)", re.I)
_SLOT_NEGATION_ZH = re.compile(r"(?:不是|并非|绝非|不再|不在|不位于|不属于|没在|并未|不用|没用|没有|不再是|并不是)")
_LEADING_CONNS = frozenset({"the", "of", "a", "an"})
_CJK_QUESTION_PREFIX = re.compile(r"^(?:请问一下|请问|我想知道|想知道|帮我查一下|帮我查|帮我找|查一下|告诉我|谁知道)")
_CJK_QUESTION_WORDS = frozenset(
    {"哪里", "哪儿", "什么", "是谁", "是什么", "多少", "哪些", "怎么", "为什么", "哪个", "哪位", "何时", "什么时候"}
)


def is_negated_statement(text: str) -> bool:
    """Whether ``text`` contains an explicit English/Chinese negation or denial value."""
    return (
        _SLOT_NEGATION_EN.search(text) is not None
        or _SLOT_NEGATION_ZH.search(text) is not None
        or is_denial({"kind": "fact", "value_text": text})
    )


def _strip_leading_openers(raw: str, openers: frozenset[str]) -> str:
    """Drop leading sentence-opener/question words and following articles while keeping capitalized names."""
    parts = raw.split()
    stripped_any = False
    while len(parts) >= 2 and (
        parts[0].casefold() in openers or (stripped_any and parts[0].casefold() in _LEADING_CONNS)
    ):
        parts = parts[1:]
        stripped_any = True
    if not stripped_any:
        return raw
    candidate = " ".join(parts)
    return candidate if candidate and candidate[0].isupper() else ""


def statement_slot_key(text: str) -> str | None:
    """Return a normalized (subject + relation) prefix for short factual updates, or None if not a slot statement."""
    cleaned = _strip_leading_index(text)
    speaker, body = _strip_speaker_prefix(cleaned)
    if speaker is not None or not body or len(body) > 240 or "\n" in body or is_negated_statement(body):
        return None
    # Single-sentence factual assertions only; allow middle initials like "George W. Bush".
    if _SENTENCE_INTERNAL_PERIOD.search(body[:-1]) or "? " in body or "! " in body:
        return None
    match = _SLOT_SPLIT.match(body)
    if match is not None:
        if is_denial({"kind": "fact", "value_text": match.group(2)}):
            return None
        prefix = " ".join(match.group(1).casefold().split())
        if len(prefix.split()) >= 2 and len(prefix) >= 10:
            return prefix
    zh_match = _SLOT_SPLIT_ZH.match(body)
    if zh_match is not None:
        if is_denial({"kind": "fact", "value_text": zh_match.group(2)}):
            return None
        prefix = "".join(zh_match.group(1).casefold().split())
        if len(prefix) >= 4:
            return prefix
    return None


def _is_generic_bridge(name: str) -> bool:
    folded = name.casefold().strip()
    if not folded or folded in _STOP_OPENERS:
        return True
    return folded in _GENERIC_ENTITIES or any(
        folded == term or (not folded.isascii() and folded.startswith(term)) for term in _GENERIC_ENTITIES
    )


def _clean_extracted_name(raw: str) -> str:
    """Strip possessive suffixes and unmatched surrounding quotes from regex-extracted proper names."""
    cleaned = raw.strip().strip("\"'“”‘’")
    if cleaned.endswith(("'s", "’s")):
        cleaned = cleaned[:-2].strip()
    return cleaned.strip("\"'“”‘’")


def bridge_entities(text: str, covered_text: str) -> tuple[str, ...]:
    """Extract novel non-generic entity or object phrases from ``text`` absent from ``covered_text``."""
    cleaned = _strip_leading_index(text)
    speaker, body = _strip_speaker_prefix(cleaned)
    vocatives = {m.group(1).casefold() for m in _VOCATIVE_GREETING.finditer(body)}
    if speaker is not None:
        vocatives.add(speaker.casefold())
    covered_folded = unicodedata.normalize("NFKC", covered_text).casefold()
    covered_terms = set(lexical_terms(covered_folded))
    found: list[str] = []
    for match in _NAME.finditer(body):
        raw = _clean_extracted_name(match.group())
        # Drop leading sentence-opener words and articles ("In the New York Times" -> "New York Times").
        raw = _strip_leading_openers(raw, _STOP_OPENERS)
        if not raw:
            continue
        folded = raw.casefold()
        if folded in vocatives or _is_generic_bridge(raw) or folded in covered_folded:
            continue
        terms = lexical_terms(folded)
        if not terms or all(t in covered_terms or t in _GENERIC_ENTITIES for t in terms):
            continue
        found.append(raw)
    if speaker is None and len(body) <= 240:
        val_match = _OBJECT_VALUE.search(body)
        if val_match is not None:
            val = val_match.group(1).strip()
            vfolded = val.casefold()
            vterms = lexical_terms(vfolded)
            if (
                len(val) >= 4
                and not _is_generic_bridge(val)
                and vfolded not in covered_folded
                and vterms
                and not all(t in covered_terms or t in _GENERIC_ENTITIES or t in _STOP_OPENERS for t in vterms)
            ):
                found.append(val)
    found.sort(key=lambda item: (-len(item), item))
    return tuple(dict.fromkeys(found))


def join_terms(text: str, question: str) -> frozenset[str]:
    """Propose terms for a bounded search for another statement about a named object."""
    folded_q = unicodedata.normalize("NFKC", question).casefold()
    terms: set[str] = set()
    for phrase in bridge_entities(text, question):
        for term in lexical_terms(phrase):
            if term not in folded_q and term not in _GENERIC_ENTITIES and term not in _STOP_OPENERS:
                terms.add(term)
    return frozenset(terms)


def _subject_clause(right_clean: str) -> str:
    """Return the subject/lead clause of ``right_clean`` before the main predicate verb."""
    brk = _SUBJECT_BREAK.search(right_clean)
    if brk is not None and brk.start() >= 2:
        return right_clean[: brk.start()]
    return right_clean[: max(24, len(right_clean) * 2 // 3)]


def _opening_name_joins(
    left_body: str,
    left_folded: str,
    left_terms: set[str],
    right_body: str,
    right_spk: str | None,
    question: str,
    folded_q: str,
) -> bool:
    """Classic CJK/Latin opening-subject check preserving strict contiguous-prefix CJK matching."""
    lead_match = _NAME.match(right_body)
    if lead_match is None:
        return False
    name = _clean_extracted_name(lead_match.group())
    if _is_generic_bridge(name) or (right_spk is not None and name.casefold() == right_spk.casefold()):
        return False
    if name.isascii():
        folded = name.casefold()
        parts = lexical_terms(folded)
        return bool(folded not in folded_q and parts and folded in left_folded and all(p in left_terms for p in parts))
    minimum = 2 if _ALIAS.search(left_body) else 3
    return any(
        prefix in left_body and prefix not in question and not _is_generic_bridge(prefix)
        for size in range(min(len(name), 16), minimum - 1, -1)
        if (prefix := name[:size])
    )


def joins_statement(left: str, right: str, question: str) -> bool:
    """Require a literal non-generic bridge entity/value from ``left`` in the subject clause of ``right``."""
    if not right or is_negated_statement(right) or uncertain_turn_outcome(right) or asks_without_answering(right):
        return False
    folded_q = unicodedata.normalize("NFKC", question).casefold()
    left_clean = _strip_leading_index(left)
    right_clean = _strip_leading_index(right)
    _left_spk, left_body = _strip_speaker_prefix(left_clean)
    right_spk, right_body = _strip_speaker_prefix(right_clean)
    left_folded = left_body.casefold()
    left_terms = set(lexical_terms(left_folded))
    if _opening_name_joins(left_body, left_folded, left_terms, right_body, right_spk, question, folded_q):
        return True
    # General subject-clause bridge check (handles "The spouse of X is ...", numbered facts, possessives,
    # lowercase object values, and Unicode names).
    subject = _subject_clause(right_body)
    subject_folded = subject.casefold()
    subject_terms = set(lexical_terms(subject_folded))
    for phrase in bridge_entities(left_clean, question):
        pfolded = phrase.casefold()
        if pfolded in folded_q or _is_generic_bridge(phrase):
            continue
        if phrase.isascii() or any(ch.isalpha() and ord(ch) < 0x3000 for ch in phrase):
            parts = lexical_terms(pfolded)
            if parts and pfolded in subject_folded and all(part in subject_terms for part in parts):
                return True
        else:
            minimum = 2 if _ALIAS.search(left_body) else 3
            if len(phrase) >= minimum and phrase in subject:
                return True
    return False


_QUOTED_PHRASE = re.compile(r'["“]([^"”]{2,64})["”]|(?<!\w)[\'‘]([^\'’]{2,64})[\'’](?!\w)')
_QUESTION_STARTERS = frozenset(
    {
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "how",
        "why",
        "from",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "of",
        "did",
        "does",
        "do",
        "is",
        "was",
        "are",
        "were",
        "can",
        "could",
        "would",
        "should",
        "has",
        "have",
        "had",
        "will",
        "may",
        "might",
        "according",
        "name",
        "list",
        "tell",
        "find",
        "give",
    }
)


def _extract_cjk_question_name(raw: str) -> str:
    """Extract the leading CJK entity span from a Chinese question phrase."""
    head = raw.split("的", 1)[0]
    cleaned = _CJK_QUESTION_PREFIX.sub("", head).strip()
    if (
        len(cleaned) < 2
        or cleaned in _CJK_QUESTION_WORDS
        or any(w in cleaned for w in ("什么", "哪里", "哪儿", "多少"))
    ):
        return ""
    return cleaned


def primary_question_names(question: str) -> tuple[str, ...]:
    """Extract multi-word proper names, CJK entity subjects, and quoted titles from ``question``."""
    text = unicodedata.normalize("NFKC", question).strip()
    extracted: list[str] = []
    for m in _QUOTED_PHRASE.finditer(text):
        phrase = _clean_extracted_name(m.group(1) or m.group(2) or "")
        if phrase and not _is_generic_bridge(phrase):
            extracted.append(phrase)
    for m in _NAME.finditer(text):
        raw = _clean_extracted_name(m.group())
        if not raw:
            continue
        if not raw.isascii() and not any(ch.isalpha() and ord(ch) < 0x3000 for ch in raw):
            raw = _extract_cjk_question_name(raw)
            if not raw:
                continue
        elif m.start() == 0:
            raw = _strip_leading_openers(raw, _QUESTION_STARTERS | _STOP_OPENERS)
            if not raw:
                continue
        if raw.isascii() and raw.isupper() and len(raw) <= 3:
            continue
        if _is_generic_bridge(raw) or raw.casefold() in _QUESTION_STARTERS:
            continue
        if any(raw.casefold() in existing.casefold() for existing in extracted):
            continue
        extracted.append(raw)
    if extracted:
        return tuple(dict.fromkeys(extracted))
    names = _names(question)
    primary = tuple(n for n in names if not (n.isascii() and n.isupper() and len(n) <= 3) and not _is_generic_bridge(n))
    return primary or names


def join_anchor(text: str, question: str) -> bool:
    """Start a join only with a source naming the question's full target entity or subject."""
    names = primary_question_names(question)
    text_folded = unicodedata.normalize("NFKC", text).casefold()
    text_terms = set(lexical_terms(text_folded))
    if names:
        for name in names:
            nfolded = name.casefold()
            nterms = lexical_terms(nfolded)
            if nterms and nfolded in text_folded and all(t in text_terms for t in nterms):
                return True
        return False
    lead = re.match(r"[\u3400-\u9fff]{2,}", question)
    terms = set(asked_terms(question))
    if lead:
        return bool(len(terms) >= 4 and lead.group()[:2] in text_terms)
    q_terms = set(meaningful_query_terms(question))
    return len(q_terms) >= 2 and len(q_terms.intersection(text_terms)) >= 2


def _source_for_event(tx: Any, obj: RetrievedObject | None) -> Any:
    if obj is None or obj.kind != "event" or not hasattr(tx, "source"):
        return None
    return tx.source(obj.ref, obj.revision)


def same_source_session(source, trusted) -> bool:
    """Session identifiers are local to the entry that recorded them."""
    return source is not None and (source.entry_id, source.session_id) == (
        trusted.entry_id or "local",
        trusted.session_id,
    )


def _reweight_pair(
    pair: tuple[CandidateRef, RetrievedObject],
    *,
    same_session: bool,
    src: Any,
    project_id: str | None,
    project_root: str | None,
    q_codes: frozenset[str],
    assistant_question: bool = False,
    allow_boost: bool = True,
) -> tuple[CandidateRef, RetrievedObject]:
    """Apply session/project proximity and assistant-role weights to a surviving raw event."""
    candidate, obj = pair
    if obj.kind != "event" or candidate.source in {"exact_ref", "background"} or src is None:
        return pair
    if same_session:
        prox = SAME_SESSION_PROXIMITY if allow_boost else 1.0
    elif (project_id and src.project_id == project_id) or (
        project_id is None and project_root and src.project_root == project_root
    ):
        prox = SAME_PROJECT_PROXIMITY if allow_boost else 1.0
    elif (
        (project_id and src.project_id != project_id)
        or (not project_id and src.project_id)
        or (project_root and src.project_root != project_root)
    ):
        prox = OTHER_PROJECT_PROXIMITY
    else:
        prox = 1.0
    code_exact = bool(q_codes and q_codes.intersection(code_identifiers(obj.content)))
    role_w = (
        ASSISTANT_EVENT_WEIGHT
        if not same_session and not assistant_question and obj.origin == "assistant_visible" and not code_exact
        else 1.0
    )
    factor = prox * role_w
    if factor == 1.0:
        return pair
    return replace(candidate, fusion_score=candidate.fusion_score * factor), obj


def apply_event_proximity_weights(
    tx: Any,
    pairs: list[tuple[CandidateRef, RetrievedObject]],
    context: SearchContext,
    *,
    assistant_question: bool = False,
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Apply RRF-scale session/project proximity and role multipliers before final ranking."""
    if not (context.mode in {"auto", "current"} and context.scope is None and context.time is None) or not pairs:
        return pairs
    project_id = context.trusted_context.project_id
    project_root = context.trusted_context.project_root
    q_codes = code_identifiers(context.query)
    out: list[tuple[CandidateRef, RetrievedObject]] = []
    for cand, obj in pairs:
        if obj is None:
            continue
        src = _source_for_event(tx, obj)
        is_same = same_source_session(src, context.trusted_context)
        out.append(
            _reweight_pair(
                (cand, obj),
                same_session=is_same,
                src=src,
                project_id=project_id,
                project_root=project_root,
                q_codes=q_codes,
                assistant_question=assistant_question,
                allow_boost=context.automatic_injection,
            )
        )
    return out


def select_auto_expansion_seeds(
    hydrated: list[tuple[CandidateRef, RetrievedObject]],
    held: tuple[CandidateRef, ...],
    context: SearchContext,
    *,
    max_seeds: int = MAX_AUTO_EXPANSION_SEEDS,
) -> tuple[CandidateRef, ...]:
    """Select at most ``max_seeds`` high-confidence seeds from distinct evidence roots."""
    asked_verbatim = asks_what_was_said(context.query)
    ranked_hydrated = sorted(
        (
            (cand, obj)
            for cand, obj in hydrated
            if obj is not None and (asked_verbatim or obj.kind != "event" or not asks_without_answering(obj.content))
        ),
        key=lambda pair: (-pair[0].fusion_score, pair[0].key),
    )
    chosen: list[CandidateRef] = []
    covered_roots: set[str] = set()
    chosen_keys: set[tuple[str, str, int]] = set()
    for cand, obj in ranked_hydrated:
        roots = evidence_roots(obj) or frozenset({cand.ref})
        if cand.source != "exact_ref" and roots <= covered_roots:
            continue
        chosen.append(cand)
        chosen_keys.add(cand.key)
        covered_roots.update(roots)
        if len(chosen) >= max_seeds:
            return tuple(chosen)
    for cand in sorted(held, key=lambda item: (-item.fusion_score, item.key)):
        if cand.key in chosen_keys or cand.ref in covered_roots:
            continue
        chosen.append(cand)
        chosen_keys.add(cand.key)
        covered_roots.add(cand.ref)
        if len(chosen) >= max_seeds:
            break
    return tuple(chosen)
