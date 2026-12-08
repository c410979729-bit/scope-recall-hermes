"""Recall gatekeeper boundary and bounded, source-aware candidate views."""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import Any, Protocol

from .capture_filters import redact_secret_text, unwrap_codex_question_reply, without_private
from .events import lexical_terms
from .recall_budget import estimate_tokens
from .recall_policy import asked_terms, asks_without_answering
from .retrieval import RetrievedObject
from .secret_patterns import REDACTED_SECRET, contains_secret_like_text, structure_contains_secret_like_text
from .source_qualification import SENTENCE_BREAK

CLUE_APPLICABILITY_PREFIX = "clue_directory; unexpanded summary clue, call inspect before relying on details; "
RECALL_QUERY_CHARS = 8192

_STRUCTURED_KINDS = frozenset({"claim", "procedure", "episode"})
_IDENTIFIER = re.compile(r"(?<![\w.])[a-zA-Z0-9][a-zA-Z0-9_.-]*[a-zA-Z0-9](?![\w.])", re.ASCII)
_ASCII_TERM = re.compile(r"[a-zA-Z0-9_.-]+")


def is_clue_applicability(applicability: str) -> bool:
    """Identify an item delivered as an unexpanded directory clue."""
    return isinstance(applicability, str) and applicability.startswith(CLUE_APPLICABILITY_PREFIX)


@dataclass(frozen=True)
class GatekeeperCandidate:
    """A caller-admitted candidate, with no live store handles or raw evidence."""

    index: int
    key: tuple[str, str, int]
    kind: str
    origin: str
    temporal_status: str
    provenance: str
    text_view: str
    is_anchored_claim: bool
    preference_topic: str = ""


@dataclass(frozen=True)
class GatekeeperRequest:
    """A recall question, up to two prior visible same-session turns, and its candidates."""

    query: str
    conversation_window: tuple[str, ...]
    candidates: tuple[GatekeeperCandidate, ...]
    automatic_injection: bool = True
    allow_paid_llm: bool = True
    #: Positions of complete chains whose adjacent assertions share the required relationship.
    joined_evidence: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class GatekeeperVerdict:
    """Ranked full deliveries and the identities of any unexpanded clues."""

    backend: str
    kept_keys: tuple[tuple[str, str, int], ...]
    clue_keys: frozenset[tuple[str, str, int]] = frozenset()
    decided_empty: bool = False
    scores: tuple[tuple[str, float], ...] = ()
    rejected_reasons: tuple[tuple[str, str], ...] = ()
    fallback_reason: str | None = None
    elapsed_ms: int = 0
    #: Complete jointly scored chains, in evidence order.
    approved_joins: tuple[tuple[tuple[str, str, int], ...], ...] = ()


class GatekeeperPort(Protocol):
    """A bounded gate over candidates already admitted by Core."""

    def evaluate(self, request: GatekeeperRequest, *, remaining_seconds: float) -> GatekeeperVerdict:
        """Rank or filter the available candidates under the caller's deadline."""
        ...


def candidate_score_key(key: tuple[str, str, int]) -> str:
    """Identify a model score by the candidate's kind and exact revision."""
    kind, ref, revision = key
    return f"{kind}:{ref}@{revision}"


def bounded_recall_query(query: str, *, max_chars: int = RECALL_QUERY_CHARS) -> str:
    """Keep both ends of an oversized query without joining partial words."""
    if len(query) <= max_chars:
        return query
    if max_chars <= 2:
        return query[:max_chars]
    head = max_chars // 2
    return f"{query[:head]}\n{query[-(max_chars - head - 1) :]}"


def _read_json(value: str) -> Any:
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        return None


def scrub_for_external_gatekeeper(text: str) -> str:
    """Scrub an outbound field before slicing or wrapping it in a wire format."""
    text, _ = without_private(text)
    if text.lstrip().startswith(("{", "[")) and structure_contains_secret_like_text(_read_json(text)):
        return REDACTED_SECRET
    if contains_secret_like_text(text):
        return redact_secret_text(text)[0]
    return text


def _plain(text: str) -> str:
    return " ".join(text.split())


def _text_parts(value: Any) -> tuple[str, ...]:
    """Use only readable field values, including the evidence-backed episode text shape."""
    values = value if isinstance(value, (list, tuple)) else (value,)
    fields = (item.get("text") if isinstance(item, dict) else item for item in values)
    return tuple(part for field in fields if isinstance(field, str) and (part := _plain(without_private(field)[0])))


def _display_subject(value: Any) -> tuple[str, ...]:
    """Render internal verified principal references as natural-language speaker roles for rerankers."""
    rendered: list[str] = []
    for part in _text_parts(value):
        if part.startswith("principal:human:"):
            rendered.append("User")
        elif part.startswith("principal:assistant:"):
            rendered.append("Assistant")
        elif not part.startswith("unresolved-source:"):
            rendered.append(part)
    return tuple(rendered)


def _claim_text(payload: dict) -> str:
    statement = " ".join(
        (
            *_display_subject(payload.get("subject")),
            *_text_parts(payload.get("predicate")),
            *_text_parts(payload.get("value_text")),
        )
    )
    conditions = ", ".join(_text_parts(payload.get("conditions")))
    steps = ""
    proc = payload.get("procedure")
    if isinstance(proc, dict):
        steps = " -> ".join(_text_parts(proc.get("method"))[:5])
    start = " ".join(_text_parts(payload.get("valid_from")))
    end = " ".join(_text_parts(payload.get("valid_to")))
    dates = (f"Valid from {start}" if start else "", f"Until {end}" if end else "")
    return ". ".join(filter(None, (statement, conditions, steps, *dates)))


def _episode_text(payload: dict) -> str:
    fields = (
        ("Goal", payload.get("goal")),
        ("Progress", payload.get("progress") or payload.get("verified_progress")),
        ("Next step", payload.get("next_step")),
        ("State", payload.get("state")),
    )
    return ". ".join(f"{label}: {', '.join(parts)}" for label, value in fields if (parts := _text_parts(value)))


def _candidate_text(obj: RetrievedObject) -> str:
    if obj.kind in _STRUCTURED_KINDS:
        raw_meta = dict(obj.metadata).get("payload_json")
        meta_payload = _read_json(raw_meta) if isinstance(raw_meta, str) else None
        body_payload = _read_json(obj.content)
        payload = meta_payload if isinstance(meta_payload, dict) else body_payload
        if isinstance(payload, dict):
            if structure_contains_secret_like_text(payload) or (
                isinstance(body_payload, dict) and structure_contains_secret_like_text(body_payload)
            ):
                return REDACTED_SECRET
            return _episode_text(payload) if obj.kind == "episode" else _claim_text(payload)
    raw = unwrap_codex_question_reply(obj.content)
    return scrub_for_external_gatekeeper(obj.content if raw is None else raw)


def neutral_provenance_label(
    obj: RetrievedObject, *, verified_project: str | None = None, fallback_entry: str = ""
) -> str:
    """Label provenance from the hydrated metadata and a project verified by the caller."""
    metadata = dict(obj.metadata)
    entries = _read_json(metadata.get("entries", ""))
    names = []
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict):
                names.extend(_text_parts(entry.get("name") or entry.get("id")))
    if not names and fallback_entry:
        names.append(fallback_entry)
    project = verified_project or ""
    if not project:
        for part in str(obj.applicability or "").split(","):
            cleaned = part.strip()
            if cleaned.startswith("project:") and len(cleaned) > 8:
                project = cleaned[8:]
                break
    date = scrub_for_external_gatekeeper(metadata.get("occurred_at", ""))[:10]
    fields = (", ".join(dict.fromkeys(names)), project, date, obj.origin)
    parts = [_plain(scrub_for_external_gatekeeper(field)) for field in fields if field]
    return f"[{' | '.join(parts)}]" if parts else ""


neutral_provenance_header = neutral_provenance_label


def _ascii_boundary(term: str) -> str:
    escaped = re.escape(term)
    if len(term) >= 4:
        return rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
    return rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"


def _query_matches(text: str, terms: set[str]) -> list[tuple[int, int, str]]:
    """Match identifiers whole (including ``PREFIX_*`` families) and CJK terms inside contiguous runs."""
    alternatives = [
        _ascii_boundary(term) if _ASCII_TERM.fullmatch(term) else re.escape(term)
        for term in sorted(terms, key=lambda term: (-len(term), term))[:64]
    ]
    if not alternatives:
        return []
    pattern = re.compile(r"(?=(" + "|".join(alternatives) + r"))", re.IGNORECASE)
    return [(match.start(1), match.end(1), match[1].lower()) for match in pattern.finditer(text)]


def _term_weight(term: str, identifiers: set[str]) -> int:
    if term not in identifiers:
        return 1
    return 8 if (any(ch in term for ch in "_.-/") or len(term) >= 6) else 4


def _best_match(
    matches: list[tuple[int, int, str]], identifiers: set[str], head: int, max_chars: int, width: int
) -> int:
    """Return a split-window center when ``head + window`` covers stronger terms than ``text[:max_chars]``."""
    weights = {term: _term_weight(term, identifiers) for _, _, term in matches}
    prefix_terms = {term for _, end, term in matches if end <= max_chars}
    head_terms = {term for _, end, term in matches if end <= head}
    best = (sum(weights[term] for term in prefix_terms), len(prefix_terms), 0)
    center = 0
    tail = [item for item in matches if item[1] > head]
    right = 0
    window_counts: dict[str, int] = {}
    for left, (start, end, term) in enumerate(tail):
        while right < len(tail) and tail[right][0] < max(head, start) + width:
            token = tail[right][2]
            window_counts[token] = window_counts.get(token, 0) + 1
            right += 1
        combined = head_terms | window_counts.keys()
        score = (sum(weights[token] for token in combined), len(combined), weights[term])
        if score > best:
            best = score
            last_end = max(end, tail[max(left, right - 1)][1])
            # A match can start within the window and end past it. Shift the
            # window to keep the final matched term intact when it fits.
            center = (max(start, last_end - width) + last_end) // 2
        window_counts[term] -= 1
        if window_counts[term] == 0:
            del window_counts[term]
    return center


def query_focused_snippet(text: str, query: str, *, max_chars: int = 380, matched_terms: tuple[str, ...] = ()) -> str:
    """Keep the opening and, when distant terms add coverage, a window around the strongest match."""
    text = _plain(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text[: max(0, max_chars)]
    separator = " ... "
    head = min(100, max_chars // 4)
    width = max(1, max_chars - head - len(separator))
    query = bounded_recall_query(query)
    identifiers = {
        token.lower()
        for token in _IDENTIFIER.findall(query)
        if any(c in token for c in "_.-") or any(c.isdigit() for c in token) or (token.isupper() and len(token) >= 4)
    }
    extra_terms = {t.lower() for t in matched_terms if isinstance(t, str) and len(t) >= 2}
    matches = _query_matches(text, identifiers | set(asked_terms(query)) | extra_terms)
    center = _best_match(matches, identifiers, head, max_chars, width)
    if center == 0:
        return text[:max_chars].rstrip()
    start = min(max(head, center - width // 2), len(text) - width)
    if not head or max_chars <= len(separator) + head:
        return text[start : start + width]
    return text[:head].rstrip() + separator + text[start : start + width].strip()


_SPEAKER_ATTR = re.compile(r"^([A-Z][\w'-]{1,24}:\s+)")


def _focus_stem(word: str) -> str:
    """Fold basic English plural and verb inflections so sentence focusing matches root words."""
    if not (word.isascii() and word.isalpha() and len(word) >= 4):
        return word
    if len(word) >= 5 and word.endswith("ies"):
        return f"{word[:-3]}y"
    for suffix in ("ing", "ed", "es", "er", "s"):
        if len(word) - len(suffix) >= 4 and word.endswith(suffix):
            base = word[: -len(suffix)]
            return base[:-1] if len(base) >= 5 and base.endswith("e") else base
    return word[:-1] if len(word) >= 5 and word.endswith("e") else word


def _focus_event_sentences(text: str, query: str, matched_terms: tuple[str, ...]) -> str:
    """Lead a multi-sentence conversational turn with its strongest query-matching declarative sentence."""
    cleaned = _plain(text)
    if not query or len(cleaned) < 80:
        return cleaned
    prefix_match = _SPEAKER_ATTR.match(cleaned)
    prefix = prefix_match.group(1) if prefix_match else ""
    body = cleaned[len(prefix) :].strip() if prefix else cleaned
    sentences = [part.strip() for part in SENTENCE_BREAK.split(body) if part.strip()]
    if len(sentences) < 2:
        return cleaned
    qterms = {
        _focus_stem(term)
        for term in (
            *asked_terms(bounded_recall_query(query)),
            *(t.lower() for t in matched_terms if isinstance(t, str) and len(t) >= 2),
        )
    }
    if not qterms:
        return cleaned
    scored = []
    for index, sentence in enumerate(sentences):
        hits = len(qterms.intersection(_focus_stem(term) for term in lexical_terms(sentence)))
        declarative = not asks_without_answering(sentence)
        scored.append((hits, declarative, -index, sentence))
    best_hits, best_decl, neg_idx, best_sent = max(scored)
    best_idx = -neg_idx
    first_hits, first_decl = scored[0][0], scored[0][1]
    if best_hits == 0 or (best_hits <= first_hits and (first_decl or not best_decl)):
        return cleaned
    # For turns under 140 chars, only reorder when the opener has zero query hits (e.g. a greeting or pleasantry).
    if len(cleaned) < 140 and first_hits > 0 and first_decl:
        return cleaned
    # Keep the best-matching sentence first so an unrelated opener or greeting cannot dilute cross-encoder scoring.
    if best_hits >= 2 or first_hits == 0 or not first_decl:
        rest = [sentence for idx, sentence in enumerate(sentences) if idx != best_idx]
        return f"{prefix}{' '.join((best_sent, *rest))}"
    return cleaned


def gatekeeper_text_view(
    obj: RetrievedObject,
    *,
    query: str = "",
    provenance: str = "",
    matched_terms: tuple[str, ...] = (),
    max_chars: int = 480,
) -> str:
    """Render a bounded ranking view from safe evidence text and optional provenance."""
    label = _plain(scrub_for_external_gatekeeper(provenance))
    prompt = _plain(scrub_for_external_gatekeeper(dict(obj.metadata).get("turn_prompt", "")))
    # The question and provenance share the budget with the answer. At the
    # default size the answer keeps at least 300 characters for its excerpt.
    question = ""
    if prompt and max_chars >= 24:
        label = label[: min(48, max_chars // 8)].rstrip()
        question = f"[Q: {prompt[: min(100, max_chars // 3)].rstrip()}]"
    else:
        label = label[: min(100, max(0, max_chars))].rstrip()
    prefix = " ".join(part for part in (label, question) if part)
    answer_chars = max(0, max_chars - len(prefix) - bool(prefix))
    body = _candidate_text(obj)
    if obj.kind == "event" and obj.origin in {"human_direct", "external_document"}:
        body = _focus_event_sentences(body, query, matched_terms)
    snippet = query_focused_snippet(body, query, max_chars=answer_chars, matched_terms=matched_terms)
    return " ".join(part for part in (prefix, snippet) if part)


def render_clue_summary(
    obj: RetrievedObject, *, query: str = "", provenance: str = "", provenance_header: str = ""
) -> str:
    """Render a compact clue with a versioned inspect target and a single-line excerpt."""
    label = scrub_for_external_gatekeeper(provenance or provenance_header or neutral_provenance_label(obj))
    excerpt = query_focused_snippet(_candidate_text(obj), query, max_chars=60)
    # Leave the inspect target and provenance intact when CJK or symbols
    # use more tokens per character than Latin prose.
    cutoff = bisect_right(range(len(excerpt) + 1), 30, key=lambda length: estimate_tokens(excerpt[:length])) - 1
    excerpt = excerpt[:cutoff].rstrip()
    target = json.dumps(f"{obj.ref}@{obj.revision}", ensure_ascii=False)
    instruction = (
        f"[仅目录线索，未展开原文；确需具体数值或原话时按需调用 inspect({target})，无关请忽略，严禁凭标题臆测]"
    )
    return _plain(f"{instruction} {label[:100]} {excerpt}")


def to_clue_object(obj: RetrievedObject, *, query: str = "", provenance: str = "") -> RetrievedObject:
    """Deliver a clue for the same inspectable identity, dropping the original body's scan."""
    already_clue = is_clue_applicability(obj.applicability)
    if already_clue and obj.expandable and obj.basis == "derived_summary":
        return obj
    source_digest = hashlib.sha256(obj.content.encode("utf-8")).hexdigest()
    return replace(
        obj,
        content=render_clue_summary(obj, query=query, provenance=provenance),
        expandable=True,
        basis="derived_summary",
        applicability=obj.applicability if already_clue else CLUE_APPLICABILITY_PREFIX + obj.applicability,
        metadata=(
            *tuple(pair for pair in obj.metadata if pair[0] not in {"payload_json", "clue_source_sha256"}),
            ("clue_source_sha256", source_digest),
        ),
        content_secret_scan=None,
    )
