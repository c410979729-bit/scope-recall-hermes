"""Pure admission and ranking policy for the P08 retrieval pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urlsplit

from ..contracts import ContractError
from .capture_filters import strip_attachment_placeholders, unwrap_codex_question_reply
from .embedding_budget import bounded_embedding_text, kept_length
from .endpoint_policy import endpoint_url_shape_ok
from .events import CJK_RUN, lexical_terms, query_terms, version_suffixes
from .owner_view import OWNER_NAME_LENGTH, OWNER_NAMES_LIMIT
from .retrieval import CandidateRef, SearchContext
from .secret_patterns import secret_like_text_starts_before

EMBEDDING_SPACE = {
    "model": "gemini-embedding-2",
    "dimensions": 3072,
    "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:batchEmbedContents",
    "task_type": None,
    "prompt_encoding": {
        "document": "title: none | text: {NFKC source}",
        "query": "task: question answering | query: {NFKC query}",
    },
    "input_preprocessing": {"id": "nfkc-v1", "unicode_version": "15.0.0"},
    "metric": "cosine",
    "vector_normalization": "l2_at_scoring",
    "request_encoding": {
        "id": "gemini002-native-batch-v1",
        "task_type_field": None,
        "task_type_location": None,
        "prompt_encoding": "official-question-answering-v1",
    },
}
_SPACE_BYTES = json.dumps(EMBEDDING_SPACE, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
SPACE_ID = hashlib.sha256(_SPACE_BYTES).hexdigest()
VECTOR_SCORE_TOLERANCE = 1e-6
#: The score a recall's best vector hit must reach before the vector channel admits anything.  Gemini embedding 2
#: scores sit between 0.6 and 0.8: on LongMemEval-S a question's best hit in its own history has a median of 0.72-0.74,
#: its best hit in another question's history a median of 0.62 and a 75th percentile of 0.65, and over half of the
#: turns holding an answer score below 0.70.  On the 150-question tuning replay, 0.66 found 0.78 of the answer turns
#: against 0.69 at 0.70, and 0.64 only 0.01 more while injecting into 4 % more unrelated histories.
BUILTIN_VECTOR_THRESHOLD = 0.66
#: Once the best hit reaches the threshold, the hits ranked in the channel's first ``BUILTIN_VECTOR_NEAR_RANK`` are
#: admitted down to ``BUILTIN_VECTOR_MARGIN`` below the threshold.  The turns holding an answer rank in a question's
#: first six 80-89 % of the time, yet half of them score below 0.70.  Rank rather than distance from the best hit,
#: because an earlier copy of the question itself scores near 1 and would push every other hit out of a margin.
BUILTIN_VECTOR_NEAR_RANK = 6
BUILTIN_VECTOR_MARGIN = 0.10
#: Minimum source count before mature-corpus statistical rules engage; smaller stores keep young-instance floors.
MATURE_CORPUS_SIZE = 512
#: A compact topic may exceed the rare-anchor ceiling without being corpus-wide vocabulary.
COMMON_TOPIC_MAX_SHARE = 0.08
#: Corpus size at which ``BUILTIN_VECTOR_THRESHOLD`` was calibrated before extreme-value cosine drift sets in.
VECTOR_CALIBRATION_CORPUS_SIZE = 2048
#: Minimum self-information ratio relative to a query's rarest specific term for primary anchor membership.
AUTO_ANCHOR_INFO_RATIO = 0.88
#: Self-information (nats) above which a specific term (~<0.055% corpus prevalence) is intrinsically a primary anchor.
AUTO_INTRINSIC_ANCHOR_INFO = 7.5
#: Maximum cosine margin above the vector threshold required on large stores without a lexical primary anchor.
AUTO_STRONG_VECTOR_MARGIN = 0.06
#: Minimum specific or total self-information (nats) to anchor cross-session raw event recall on a mature store.
AUTO_ONGOING_SPECIFIC_INFO_FLOOR = 11.5
AUTO_ONGOING_PEAK_INFO_FLOOR = 8.2

_WEAK_QUERY = frozenset({"那次", "那件", "那个", "这个", "怎样", "如何", "what", "that", "it"})
_DEICTIC_CHARS = frozenset("我你您他她它咱这那")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{1,239}")
_HARD_IDENTIFIER = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z]{1,24}\d[A-Za-z0-9._/-]*|\d+[A-Za-z][A-Za-z0-9._/-]*)(?![A-Za-z0-9_])"
)
_MEASUREMENT_TOKEN = re.compile(
    r"^\d+(?:\.\d+)?(?:ms|us|ns|sec|secs|s|min|mins|hr|hrs|h|day|days|wk|wks|"
    r"kb|mb|gb|tb|pb|kib|mib|gib|tib|hz|khz|mhz|ghz|px|rem|em|pt|vw|vh|am|pm|st|nd|rd|th)$",
    re.I,
)
_GENERIC_ATTACHMENT_FILENAME = re.compile(
    r"^(?:clipboard[_-]?screenshot|screen[_-]?shot(?:[_-]\d[\w.-]*)?|"
    r"pasted[_-]?image(?:[_-]\d*)?|image(?:[_-]\d+)?|snipaste(?:[_-]\d[\w.-]*)?)\."
    r"(?:png|jpe?g|webp|gif|bmp)$",
    re.I,
)
_GENERIC_ACTION_TOPICS = frozenset(
    {
        "改好",
        "修好",
        "重跑",
        "重试",
        "重启",
        "回滚",
        "撤回",
        "提交",
        "推送",
        "合并",
        "发版",
        "翻译",
        "总结",
        "润色",
        "改写",
        "解释",
        "启动服务",
        "重启服务",
        "停止服务",
        "关闭服务",
        "停掉服务",
        "下载完",
        "安装完",
        "编译完",
        "构建完",
        "打包完",
        "上传完",
        "拉取完",
        "同步完",
        "部署完",
        "复制完",
        "解压完",
        "导出完",
        "导入完",
        "更新完",
        "生成完",
        "跑完",
        "测完",
        "改完",
        "修完",
    }
)


def _clean_identifier_source(text: str) -> str:
    unwrapped = unwrap_codex_question_reply(text)
    source = text if unwrapped is None else unwrapped
    source = strip_attachment_placeholders(source)
    return _HTTP_LINK.sub(" ", source) if "://" in source else source


def code_identifiers(text: str) -> frozenset[str]:
    """Return explicit structural file, symbol, path, or alphanumeric identifiers in ``text``."""
    found: set[str] = set()
    normalized = unicodedata.normalize("NFKC", _clean_identifier_source(text))
    for match in _IDENTIFIER.finditer(normalized):
        token = match.group().strip("._/-")
        if len(token) < 2 or _GENERIC_ATTACHMENT_FILENAME.fullmatch(token):
            continue
        has_sep = any(ch in "._/-" for ch in token)
        has_alpha = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in token)
        has_digit = any("0" <= ch <= "9" for ch in token)
        inner_upper = any("A" <= ch <= "Z" for ch in token[1:]) and any("a" <= ch <= "z" for ch in token)
        if has_sep or (has_alpha and has_digit) or inner_upper:
            found.add(token.casefold())
    return frozenset(found)


def compound_code_identifiers(text: str) -> frozenset[str]:
    """Return compound symbol/path/file identifiers excluding PascalCase proper nouns and short tokens."""
    found: set[str] = set()
    normalized = unicodedata.normalize("NFKC", _clean_identifier_source(text))
    for match in _IDENTIFIER.finditer(normalized):
        token = match.group().strip("._/-")
        if len(token) < 6 or _GENERIC_ATTACHMENT_FILENAME.fullmatch(token):
            continue
        has_sep = any(ch in "._/-" for ch in token)
        camel_case = "a" <= token[0] <= "z" and any("A" <= ch <= "Z" for ch in token[1:])
        if has_sep or camel_case:
            found.add(token.casefold())
    return frozenset(found)


_CJK_TEXT = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_IDENTIFIER_JOINT = re.compile(r"(?<=[A-Za-z])[ \t_-](?=\d)")
_CLAUSE_BOUNDARY = re.compile(r"[，,；;。！？!?\n]+|\s+(?:and|also)\s+(?=(?:what|where|which|who|when|how)\b)", re.I)
# Stop at adjacent non-ASCII prose and common Markdown delimiters. Percent
# escapes stay in the URL, so an encoded path segment retains its identity.
_HTTP_LINK = re.compile(r"https?://[a-z0-9._~:/?#\[\]@!$&*+;=%-]+", re.ASCII | re.I)
_RECORD_PATH = re.compile(r"(?P<parent>.*)/(?P<number>[0-9]+)(?:/(?:files|diff|changes|commits|checks))?/?")
_POST_PATH = re.compile(r"/(?:[^/]+|i/web)/status/(?P<number>[0-9]+)(?:/(?:photo|video)/[0-9]+)?/?")
_POST_SITES = frozenset({"x.com", "www.x.com", "mobile.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"})


def _validate_prompt_encoding(prompt_encoding: object) -> None:
    if type(prompt_encoding) is not dict or set(prompt_encoding) != {"document", "query"}:
        raise ContractError("INPUT_INVALID", "embedding_space")
    for prompt_value in prompt_encoding.values():
        if type(prompt_value) is not str or len(prompt_value) > 256 or any(ch in prompt_value for ch in ("\r", "\x00")):
            raise ContractError("INPUT_INVALID", "embedding_space")


def canonical_embedding_space(value: dict) -> dict:
    """Return the frozen descriptor with a stable key order and strict fields."""

    if type(value) is not dict or set(value) != set(EMBEDDING_SPACE):
        raise ContractError("INPUT_INVALID", "embedding_space")
    # Shape and bounds, not identity: requiring every field to equal the module
    # default would make the embedding model unconfigurable, though the vector
    # store keys everything on the space digest and rebuilds cleanly for
    # another provider.  Identity is enforced one layer out, where it belongs —
    # a vector whose space digest differs from the one its `RecallPolicy` is
    # bound to (`embedding_space_id`, the configured route's space in a runtime
    # instance) is refused admission in `RecallPolicy.vector_admission`.
    if type(value.get("model")) is not str or not 1 <= len(value["model"]) <= 200:
        raise ContractError("INPUT_INVALID", "embedding_space")
    if type(value.get("dimensions")) is not int or not 8 <= value["dimensions"] <= 16384:
        raise ContractError("INPUT_INVALID", "embedding_space")
    endpoint = value.get("endpoint")
    if type(endpoint) is not str or not endpoint_url_shape_ok(endpoint) or len(endpoint) > 2048:
        raise ContractError("INPUT_INVALID", "embedding_space")
    if value.get("task_type") is not None:
        raise ContractError("INPUT_INVALID", "embedding_space")
    _validate_prompt_encoding(value.get("prompt_encoding"))
    if type(value.get("input_preprocessing")) is not dict or set(value["input_preprocessing"]) != {
        "id",
        "unicode_version",
    }:
        raise ContractError("INPUT_INVALID", "embedding_space")
    if value["input_preprocessing"] != EMBEDDING_SPACE["input_preprocessing"]:
        raise ContractError("INPUT_INVALID", "embedding_space")
    if value.get("metric") != "cosine" or value.get("vector_normalization") != "l2_at_scoring":
        raise ContractError("INPUT_INVALID", "embedding_space")
    if type(value.get("request_encoding")) is not dict or set(value["request_encoding"]) != {
        "id",
        "task_type_field",
        "task_type_location",
        "prompt_encoding",
    }:
        raise ContractError("INPUT_INVALID", "embedding_space")
    if type(value["request_encoding"].get("id")) is not str or not value["request_encoding"]["id"]:
        raise ContractError("INPUT_INVALID", "embedding_space")
    if (
        value["request_encoding"]["task_type_field"] is not None
        or value["request_encoding"]["task_type_location"] is not None
    ):
        raise ContractError("INPUT_INVALID", "embedding_space")
    if (
        type(value["request_encoding"].get("prompt_encoding")) is not str
        or not value["request_encoding"]["prompt_encoding"]
    ):
        raise ContractError("INPUT_INVALID", "embedding_space")
    result = {
        "model": value["model"],
        "dimensions": value["dimensions"],
        "endpoint": value["endpoint"],
        "task_type": None,
        "prompt_encoding": {
            "document": value["prompt_encoding"]["document"],
            "query": value["prompt_encoding"]["query"],
        },
        "input_preprocessing": {
            "id": value["input_preprocessing"]["id"],
            "unicode_version": value["input_preprocessing"]["unicode_version"],
        },
        "metric": value["metric"],
        "vector_normalization": value["vector_normalization"],
        "request_encoding": {
            "id": value["request_encoding"]["id"],
            "task_type_field": value["request_encoding"]["task_type_field"],
            "task_type_location": value["request_encoding"]["task_type_location"],
            "prompt_encoding": value["request_encoding"]["prompt_encoding"],
        },
    }
    return result


def embedding_space_id(value: dict) -> str:
    canonical = canonical_embedding_space(value)
    return hashlib.sha256(json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


#: Wire dialects the embedding adapter can speak. "gemini" is Google's native
#: batchEmbedContents shape; "openai" is the /v1/embeddings shape that MiniMax,
#: Qwen, OpenAI and most other providers accept.
EMBEDDING_DIALECTS = frozenset({"gemini", "openai"})


def build_embedding_space(
    *,
    model: str,
    dimensions: int,
    endpoint: str,
    dialect: str = "gemini",
    prompt_encoding: Mapping[str, str] | None = None,
) -> dict:
    """Describe one embedding space so its digest can key the vector store.

    Everything about how text reaches a model belongs in this descriptor,
    because the digest of it is the vector directory name. Change the model, the
    dimensionality or the request shape and the digest changes, the store moves
    to a new directory, and vectors from the old space are refused admission
    instead of being silently compared across incompatible geometries. That
    property is what makes swapping embedding models safe.
    """
    if dialect not in EMBEDDING_DIALECTS:
        raise ContractError("INPUT_INVALID", "embedding_dialect")
    resolved_encoding = dict(EMBEDDING_SPACE["prompt_encoding"]) if prompt_encoding is None else dict(prompt_encoding)
    encoding_id = (
        EMBEDDING_SPACE["request_encoding"]["prompt_encoding"]
        if resolved_encoding == EMBEDDING_SPACE["prompt_encoding"]
        else "configured-prefix-v1"
    )
    return canonical_embedding_space(
        {
            "model": model,
            "dimensions": dimensions,
            "endpoint": endpoint,
            "task_type": None,
            "prompt_encoding": resolved_encoding,
            "input_preprocessing": dict(EMBEDDING_SPACE["input_preprocessing"]),
            "metric": "cosine",
            "vector_normalization": "l2_at_scoring",
            "request_encoding": {
                "id": f"{dialect}-embed-v1",
                "task_type_field": None,
                "task_type_location": None,
                "prompt_encoding": encoding_id,
            },
        }
    )


def _bound_input(raw_text: object) -> str:
    """``raw_text`` as the input bound cuts it and every embedded body carries it: in NFKC form."""
    if type(raw_text) is not str:
        raise ContractError("INPUT_INVALID", "embedding_text")
    return unicodedata.normalize("NFKC", raw_text)


def encode_embedding_text(raw_text: str, *, kind: str, prompt_encoding: Mapping[str, str] | None = None) -> str:
    """Encode raw source/query text without changing raw identity.

    The one choke point every embedded body passes through -- source, claim and
    query alike -- which is why the input bound lives here rather than in each
    caller.  Without a bound, an oversized source is permanently unembeddable; see
    ``core/embedding_budget.py``.
    """

    if kind not in {"document", "query"}:
        raise ContractError("INPUT_INVALID", "embedding_text")
    bounded, _truncated = bounded_embedding_text(_bound_input(raw_text))
    if prompt_encoding is not None:
        template = prompt_encoding.get(kind)
        if type(template) is str:
            expected_suffix = "{NFKC query}" if kind == "query" else "{NFKC source}"
            if template.endswith(expected_suffix):
                return f"{template.removesuffix(expected_suffix)}{bounded}"
            for placeholder in ("{NFKC query}", "{NFKC source}", "{text}"):
                if placeholder in template:
                    return template.replace(placeholder, bounded, 1)
            return f"{template}{bounded}"
    if kind == "query":
        return f"task: question answering | query: {bounded}"
    return f"title: none | text: {bounded}"


def embedding_sends_secret_like_text(raw_text: str) -> bool:
    """Whether the part of ``raw_text`` that ``encode_embedding_text`` sends holds secret-like text.

    A run counts when it starts in the part the input bound keeps, and is judged with the rest of the line the cut
    falls in (``secret_like_text_starts_before``); the template around the text and the marker after a cut are this
    module's own words.  Judged in the encoded body, a cut right after a key name puts the marker where its value
    would be (``credential_env: …[truncated]``), and a cut inside a value exempt only whole leaves its start
    (``credential_env: nu`` of ``null``); either reads as a credential, and a text is cut in the same place every
    time, so its source could never be embedded.  Judged with the rest of its line, a key the cut runs through is
    caught although too few of its characters are sent for its pattern.
    """
    text = _bound_input(raw_text)
    return secret_like_text_starts_before(text, kept_length(text))


def claim_embedding_text(payload: dict) -> str:
    """Render one claim as the assertion it makes, for embedding.

    The stored payload is JSON; embedding it verbatim would index braces and
    field names rather than meaning. Subject, predicate and value are the
    assertion, so they lead; conditions follow because they qualify it rather
    than identify it.

    Derived objects are unreachable from automatic recall until they are in the
    vector index: the lexical, vector and recent channels all yield events, so a
    claim's only other route is relation expansion out of an event that happened
    to be retrieved first.
    """
    if not isinstance(payload, dict):
        raise ContractError("INPUT_INVALID", "claim_embedding_text")
    statement = " ".join(
        part for field in ("subject", "predicate", "value_text") if (part := str(payload.get(field) or "").strip())
    )
    conditions = payload.get("conditions")
    if isinstance(conditions, (list, tuple)):
        qualifiers = " ".join(text for item in conditions if (text := str(item).strip()))
        if qualifiers:
            statement = f"{statement}（{qualifiers}）" if statement else qualifiers
    if not statement:
        raise ContractError("DERIVATION_INVALID", "claim_embedding_text")
    return statement


def _finite_score(value: object) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return None
    return float(value)


@dataclass(frozen=True)
class RecallPolicy:
    """Resolve the built-in space's floor; explicit thresholds override it."""

    #: The score the best vector hit must reach (``BUILTIN_VECTOR_THRESHOLD`` in the built-in space).
    vector_threshold: float | None = None
    #: Ranked hits admitted below the threshold once the best reaches it, and how far below (``BUILTIN_VECTOR_*``).
    vector_near_rank: int = BUILTIN_VECTOR_NEAR_RANK
    vector_margin: float = BUILTIN_VECTOR_MARGIN
    #: Automatic injection needs independent lexical coverage or vector evidence;
    #: fusion ranks admitted evidence but cannot turn a weak hit into a strong one.
    auto_lexical_min_coverage: float = 0.20
    auto_lexical_min_terms: int = 2
    auto_vector_threshold: float = 0.30
    lexical_min_terms: int = 1
    rrf_k: int = 60
    #: Digest of the space the query is embedded in; only vectors from that
    #: space are comparable to it.  The shipped space is the default, so a Core
    #: or an installation that names no embedding route keeps its behavior.
    embedding_space_id: str = SPACE_ID
    #: Names the store's owner is called by besides the one the host attests for the person asking
    #: (``core/owner_view.py``); none by default.
    owner_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.vector_threshold is None and self.embedding_space_id == SPACE_ID:
            object.__setattr__(self, "vector_threshold", BUILTIN_VECTOR_THRESHOLD)
        threshold = _finite_score(self.vector_threshold)
        if self.vector_threshold is not None and (threshold is None or not -1.0 <= threshold <= 1.0):
            raise ContractError("INPUT_INVALID", "vector_threshold")
        for name, low in (("auto_lexical_min_coverage", 0.0), ("auto_vector_threshold", -1.0), ("vector_margin", 0.0)):
            value = _finite_score(getattr(self, name))
            if value is None or not low <= value <= 1.0:
                raise ContractError("INPUT_INVALID", name)
        if type(self.auto_lexical_min_terms) is not int or self.auto_lexical_min_terms < 2:
            raise ContractError("INPUT_INVALID", "auto_lexical_min_terms")
        if type(self.vector_near_rank) is not int or self.vector_near_rank < 0:
            raise ContractError("INPUT_INVALID", "vector_near_rank")
        if type(self.lexical_min_terms) is not int or self.lexical_min_terms < 1:
            raise ContractError("INPUT_INVALID", "lexical_min_terms")
        if type(self.rrf_k) is not int or self.rrf_k < 1:
            raise ContractError("INPUT_INVALID", "rrf_k")
        if type(self.embedding_space_id) is not str or not self.embedding_space_id.strip():
            raise ContractError("INPUT_INVALID", "embedding_space_id")
        if (
            type(self.owner_names) is not tuple
            or len(self.owner_names) > OWNER_NAMES_LIMIT
            or any(
                type(name) is not str
                or name != name.strip()
                or not 2 <= len(name) <= OWNER_NAME_LENGTH
                or not name.isprintable()
                for name in self.owner_names
            )
        ):
            raise ContractError("INPUT_INVALID", "owner_names")

    def _vector_automatic_admission(
        self,
        candidate: CandidateRef,
        query: str,
        *,
        term_frequencies: dict[str, int] | None,
        corpus_size: int,
    ) -> bool:
        """Admit strong paraphrases of anchored topics and marginal hits with matching evidence."""
        score = _finite_score(candidate.vector_score)
        if score is None or score + VECTOR_SCORE_TOLERANCE < self.auto_vector_threshold:
            return False
        margin = extreme_value_vector_margin(corpus_size)
        if term_frequencies is None or margin <= 0.0:
            return True
        asked = asked_terms(query)
        present, specific, anchors = query_term_information(asked, query, term_frequencies, corpus_size)
        base = self.vector_threshold if self.vector_threshold is not None else BUILTIN_VECTOR_THRESHOLD
        strong = score + VECTOR_SCORE_TOLERANCE >= base + margin
        matched = set(candidate.matched_query_terms or ())
        if not specific:
            if _observed_common_topic(query, term_frequencies, corpus_size):
                return strong or (score + VECTOR_SCORE_TOLERANCE >= base and matched.issuperset(asked))
            if _unindexed_script(query):
                return strong
            return candidate.kind in {"claim", "procedure"} and bool(set(asked) - present.keys())
        return strong or bool(anchors.intersection(matched))

    def _idf_lexical_admission(
        self,
        scope_terms: set[str] | tuple[str, ...],
        matched: set[str],
        query: str,
        term_frequencies: dict[str, int],
        corpus_size: int,
        *,
        dated: bool = False,
        allow_common_topic: bool = False,
    ) -> bool:
        """Evaluate self-information coverage and primary-anchor presence for one query or substantive clause."""
        present, specific, anchors = query_term_information(scope_terms, query, term_frequencies, corpus_size)
        if not present:
            return dated or corpus_size < MATURE_CORPUS_SIZE
        if corpus_size >= MATURE_CORPUS_SIZE and not dated:
            if not specific or not matched.intersection(anchors):
                return (
                    allow_common_topic
                    and matched.issuperset(scope_terms)
                    and _observed_common_topic(query, term_frequencies, corpus_size)
                )
            floor = self.auto_lexical_min_coverage
        else:
            if specific and not matched.intersection(specific):
                return False
            floor = self.auto_lexical_min_coverage if specific else max(0.60, self.auto_lexical_min_coverage)
        present_info = sum(present.values())
        matched_info = sum(present[term] for term in matched.intersection(present))
        return present_info > 0 and matched_info / present_info >= floor

    def automatic_admission(
        self,
        candidate: CandidateRef,
        query: str,
        *,
        term_frequencies: dict[str, int] | None = None,
        corpus_size: int = 0,
        allow_common_topic: bool = False,
    ) -> bool:
        """Whether a channel's evidence is strong enough for automatic injection.

        Named references and a named day's scoped conversation are already
        narrowed by the request. Relations inherit admission from their seed.
        One-term questions may match one term; longer ones need several. When
        corpus document frequencies are supplied, CJK boundary bigrams are
        de-artifacted by character-cover monotonicity, mature stores require
        primary-anchor coherence for lexical and marginal vector hits, and
        complete matches of compact, moderately frequent topics can reach a
        gatekeeper or qualify as evidence from a claim or procedure.
        """
        if candidate.source in {"exact_ref", "scoped", "relation"}:
            return True
        if candidate.source == "vector":
            return self._vector_automatic_admission(
                candidate, query, term_frequencies=term_frequencies, corpus_size=corpus_size
            )
        is_dated = candidate.source == "dated"
        terms = set(meaningful_query_terms(query))
        if term_frequencies is not None and not is_dated:
            asked = set(asked_terms(query))
            if asked or corpus_size >= MATURE_CORPUS_SIZE:
                terms = asked
        matched = terms.intersection(candidate.matched_query_terms or ())
        single_anchor_hits = bool(matched.intersection(compound_code_identifiers(query))) or _single_atomic_anchor_ok(
            query, terms, matched, term_frequencies, corpus_size
        )
        min_terms = 1 if single_anchor_hits else min(len(terms), self.auto_lexical_min_terms)
        if not terms or len(matched) < min_terms:
            return False
        substantive_clauses = [
            clause
            for clause in _substantive_question_clauses(query)
            if (hits := len(matched.intersection(clause)))
            >= max(_clause_minimum(clause), min(len(clause), self.auto_lexical_min_terms))
            and hits / len(clause) >= self.auto_lexical_min_coverage
        ]
        coverage_terms = terms
        if term_frequencies is not None:
            observed = {term for term in terms if term_frequencies.get(term, 0) > 0 or not _is_cjk_bigram(term)}
            if len(observed) >= min_terms:
                coverage_terms = observed
        if (
            not single_anchor_hits
            and not substantive_clauses
            and len(matched) / len(coverage_terms) < self.auto_lexical_min_coverage
        ):
            return False
        if term_frequencies is not None and corpus_size >= 64:
            whole_ok = (
                single_anchor_hits or len(matched) / len(coverage_terms) >= self.auto_lexical_min_coverage
            ) and self._idf_lexical_admission(
                terms,
                matched,
                query,
                term_frequencies,
                corpus_size,
                dated=is_dated,
                allow_common_topic=allow_common_topic or candidate.kind in {"claim", "procedure"},
            )
            return whole_ok or any(
                self._idf_lexical_admission(clause, matched, query, term_frequencies, corpus_size, dated=is_dated)
                for clause in substantive_clauses
            )
        return True

    def vector_best(self, candidates) -> float | None:
        """The best valid score among ``candidates`` in this policy's space; None when there is none."""
        scores = [
            score
            for candidate in candidates
            if candidate.source == "vector"
            and candidate.embedding_space == self.embedding_space_id
            and (score := _finite_score(candidate.vector_score)) is not None
            and -1.0 - VECTOR_SCORE_TOLERANCE <= score <= 1.0 + VECTOR_SCORE_TOLERANCE
        ]
        return max(scores, default=None)

    def vector_admission(
        self, candidate: CandidateRef, *, best: float | None = None, rank: int | None = None
    ) -> tuple[bool, str | None]:
        """Admit a vector hit that reaches the threshold, or that ranks ``rank`` within ``vector_near_rank`` and scores
        no more than ``vector_margin`` below the threshold when the best hit of its recall (``best``) reaches it.

        The threshold says whether the store holds anything this close to the question; rank keeps the hits that
        stand with the best rather than only the ones that clear a fixed line.  Without ``best`` and ``rank`` a hit
        is judged alone, against the threshold.
        """
        if candidate.source != "vector":
            return False, "not_vector"
        if type(candidate.vector_id) is not str or not candidate.vector_id:
            return False, "vector_id_missing"
        if candidate.embedding_space != self.embedding_space_id:
            return False, "embedding_space_mismatch"
        score = _finite_score(candidate.vector_score)
        if score is None:
            return False, "vector_score_invalid"
        # Cosine similarity is mathematically bounded.  Allow only the same
        # fixed float32/calibration tolerance used at the threshold boundary;
        # an arbitrary out-of-range score must never become high-confidence.
        if score > 1.0 + VECTOR_SCORE_TOLERANCE or score < -1.0 - VECTOR_SCORE_TOLERANCE:
            return False, "vector_score_invalid"
        if self.vector_threshold is None:
            return False, "vector_threshold_unconfigured"
        near = (
            best is not None
            and rank is not None
            and rank <= self.vector_near_rank
            and best + VECTOR_SCORE_TOLERANCE >= self.vector_threshold
            and score + VECTOR_SCORE_TOLERANCE >= self.vector_threshold - self.vector_margin
        )
        if near or score + VECTOR_SCORE_TOLERANCE >= self.vector_threshold:
            return True, None
        return False, "vector_below_threshold"

    def lexical_admission(self, candidate: CandidateRef, query: str, *, exact: bool = False) -> tuple[bool, str | None]:
        if candidate.source == "exact_ref" or exact:
            return True, None
        if candidate.source not in {"lexical", "recent_raw", "relation"}:
            return False, "not_lexical"
        score = _finite_score(candidate.lexical_score)
        if score is None:
            return False, "lexical_score_invalid"
        terms = [term for term in query_terms(query) if term not in _WEAK_QUERY]
        if not terms and candidate.source == "recent_raw":
            return False, "weak_query_only"
        if candidate.matched_query_terms is not None:
            # Only the query's own terms count.  Storage credits a synonym hit
            # to the one query term it stands in for (``synonym_expansions``);
            # a synonym reported as itself adds nothing.
            matched = set(meaningful_query_terms(query)).intersection(candidate.matched_query_terms)
            score = min(score, float(len(matched)))
        compact = compact_topic_terms(query)
        min_terms = (
            min(self.lexical_min_terms, len(compact))
            if compact
            and candidate.matched_query_terms is not None
            and set(compact).issubset(candidate.matched_query_terms)
            else self.lexical_min_terms
        )
        if score < min_terms:
            return False, "lexical_below_minimum"
        if not query_is_specific(
            query,
            matched_terms=score,
            matched_query_terms=candidate.matched_query_terms,
        ):
            return False, "lexical_insufficient_specificity"
        return True, None


def parse_time(value: str) -> datetime:
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ContractError("INPUT_INVALID", "timestamp") from exc
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ContractError("INPUT_INVALID", "timestamp")
    return stamp.astimezone(UTC)


def in_time_window(value: str | None, context: SearchContext) -> bool:
    """Check source/object time against one fixed query clock."""

    if value is None:
        return context.mode not in {"current", "as_of"}
    stamp = parse_time(value)
    now = parse_time(context.now)
    if stamp > now:
        return False
    if context.as_of is not None and stamp > parse_time(context.as_of):
        return False
    return True


def query_is_relevant(query: str, content: str) -> bool:
    """Use meaningful lexical anchors for recent raw admission.

    Weak conversational words alone do not force an unrelated same-project
    source into the result; vector candidates remain independent of this gate.
    """

    q = set(meaningful_query_terms(query))
    if not q:
        return False
    overlap = len(q.intersection(lexical_terms(content)))
    if hard_identifiers(query).intersection(hard_identifiers(content)):
        return True
    return shares_enough(overlap, len(q))


def shares_enough(overlap: int, terms: int) -> bool:
    """Whether ``overlap`` of a query's ``terms`` meaningful terms is enough for a source something else already
    narrowed down, as the session for its recent messages or the time a question names: one of one, else two and
    three in ten."""
    if terms == 1:
        return overlap == 1
    return overlap >= max(2, math.ceil(terms * 0.30))


def _specificity_required(term_count: int) -> int:
    required = max(2, math.ceil(term_count * 0.30))
    return max(required, 3) if term_count >= 3 else required


def _clause_minimum(terms: tuple[str, ...]) -> int:
    return max(5 if any(_is_cjk_bigram(term) for term in terms) else 2, _specificity_required(len(terms)))


def _substantive_question_clauses(query: str) -> tuple[tuple[str, ...], ...]:
    """Keep independent topics when the query contains multiple substantive clauses."""
    parts = [part for text in _CLAUSE_BOUNDARY.split(query) if (part := text.strip())]
    if len(parts) < 2:
        return ()
    clauses = []
    for clause in parts:
        chinese = _CJK_TEXT.search(clause) is not None
        terms = meaningful_query_terms(clause) if chinese else asked_terms(clause)
        if len(terms) < _clause_minimum(terms):
            continue
        # Short deictic steering clauses ("你自己看着办") are contextual framing,
        # not standalone subject clauses that can bypass global query coverage.
        if (
            any(ch in _DEICTIC_CHARS for ch in clause)
            and len(terms) < 10
            and not hard_identifiers(clause)
            and not code_identifiers(clause)
        ):
            continue
        clauses.append(terms)
    return tuple(clauses) if len(clauses) >= 2 else ()


def _matched_substantive_clauses(query: str, matches: Iterable[str]) -> tuple[tuple[int, int], ...]:
    """Matched and total term counts for clauses meeting the lexical specificity minimum."""
    held = frozenset(matches)
    return tuple(
        (hits, len(terms))
        for terms in _substantive_question_clauses(query)
        if (hits := len(held.intersection(terms))) >= _clause_minimum(terms)
    )


def _has_cjk_trigram_anchor(query: str, matches: Iterable[str]) -> bool:
    """Whether two matched bigrams form a contiguous 3-character CJK span in the asked text."""
    held = [term for term in matches if len(term) == 2 and CJK_RUN.fullmatch(term) is not None]
    if len(held) < 2:
        return False
    asked = unicodedata.normalize("NFKC", _asked_text(query)).casefold()
    by_first: dict[str, list[str]] = {}
    for term in held:
        by_first.setdefault(term[0], []).append(term)
    return any(first + second[1] in asked for first in held for second in by_first.get(first[1], ()))


def query_is_specific(
    query: str,
    *,
    matched_terms: float,
    matched_query_terms: Iterable[str] | None = None,
) -> bool:
    """Require global or substantive clause-level lexical coverage."""

    terms = meaningful_query_terms(query)
    if not terms:
        return False
    # Automatic lexical admission checks compound identifiers against the
    # candidate's matched terms. A project name alone cannot qualify this hit.
    if hard_identifiers(query):
        return True
    if len(terms) == 1:
        return matched_terms >= 1.0
    compact = compact_topic_terms(query)
    if compact and matched_query_terms is not None and set(compact).issubset(matched_query_terms):
        return True
    required = _specificity_required(len(terms))
    if matched_terms >= required and matched_terms / len(terms) >= 0.30:
        return True
    if matched_terms >= 2.0 and asks_without_answering(query):
        effective = asked_terms(query) or terms
        if matched_terms / len(effective) >= 0.30 and _has_cjk_trigram_anchor(query, matched_query_terms or ()):
            return True
    return any(hits / count >= 0.30 for hits, count in _matched_substantive_clauses(query, matched_query_terms or ()))


#: Characters that only ask: 什么, 怎么, 哪个, 谁, 多少 and the sentence-final
#: particles.  The index holds overlapping bigrams, so "这个实例当前是什么模型"
#: would search 是什, 什么 and 么模 too -- terms every earlier question shares
#: and no answer does -- and "你现在是什么模型呀" would come back as the best match.
#: A bigram holding one of these asks rather than names, so it proves nothing.
#: The few nouns built on them (酒吧, 哪吒) are the price of that rule.
_RETRIEVAL_ASKING_CHARACTERS = frozenset("什么吗呢呀吧嘛哪啥谁")
#: Asking words whose characters also appear in naming words (怎 in 怎样 only,
#: but 多 in 多少 and 多个, 是 in 是否 and 于是).
_RETRIEVAL_ASKING_WORDS = frozenset({"怎样", "如何", "为何", "多少", "是否", "何时", "几时"})
#: English asking and helper words: in a question they carry no subject matter.
_RETRIEVAL_ASKING_ENGLISH = frozenset(
    {
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "the",
        "an",
        "of",
        "to",
        "in",
        "on",
        "for",
        "at",
        "by",
        "with",
        "about",
    }
)


def _asks_only(term: str) -> bool:
    if term in _RETRIEVAL_ASKING_WORDS or term in _RETRIEVAL_ASKING_ENGLISH:
        return True
    return _CJK_TEXT.search(term) is not None and any(char in _RETRIEVAL_ASKING_CHARACTERS for char in term)


#: English words that only frame a request to be told about what a question names ("Describe Orchard", "Any updates
#: on Orchard?"), which an answer need not say: it names what it answers.  Read by ``asked_terms`` alone: recall
#: searches them as it searches any word (``meaningful_query_terms``), since a message that says one may be what was
#: asked for ("show me the summary" finds "Summary: the deployment ended at noon.").  status names something itself
#: (a status page, a status code) and is none of them.
_FRAMING_ENGLISH = frozenset(
    {
        "please",
        "tell",
        "show",
        "give",
        "you",
        "know",
        "remember",
        "remind",
        "say",
        "said",
        "describe",
        "explain",
        "summarize",
        "summarise",
        "any",
        "anything",
        "something",
        "everything",
        "update",
        "updates",
        "latest",
        "news",
        "progress",
        "situation",
        "overview",
        "summary",
        "info",
        "information",
        "details",
    }
)
#: What ``asked_terms`` reads a question without, whole, so that the bigrams joining a Chinese one to its neighbours go
#: with it (是多 in 端口是多少, 绍一 and 一下 in 介绍一下): the Chinese words that ask
#: (``_RETRIEVAL_ASKING_WORDS``); the Chinese
#: words that only frame a request (介绍一下, 说说, 告诉, 关于, 知道, 怎么样, 进展, 消息 ...), where 情况 frames
#: "X 的情况" but not 情况下, a condition an answer says too; and the person a request to be told is addressed to:
#: tell me, 给我讲讲, and me or us closing a request ("Explain Orchard to me").  Elsewhere me and 我 name whom a
#: request is about (contact me, 给我订), and an answer says them.  Recall reads the question with all of them.
_FRAMING_PHRASES = re.compile(
    "|".join(
        (
            "(?:(?:(?:我们?|咱们?)(?:家里|公司|手头|名下)?|家里|公司|手头|名下)(?:一共|总共|现在|目前|当前)?)?"
            "(?:有|是)(?:多少[台个套条项次种名位部块张份路]?|几[台个套条项次种名位部块张份路]|哪些)",
            "(?:多少|几)[台个套条项次种名位部块张份路]|哪些",
            "什么时候|是?什么(?!情况下)",
            "目前|当前|现在|刚才|刚刚|下一步|应该",
            r"(?:^|(?<=[，,。；;\n]))\s*(?:开始|继续)(?=[吧吗呢嘛\s，,。！!？?；;]|$)",
            r"进度了?(?=是多少|如何|[吗呢吧呀嘛]|\W|$)",
            "进展",
            *sorted(_RETRIEVAL_ASKING_WORDS),
            "怎么样",
            "(?:给我|跟我|帮我|替我)(?:查查|查一?下|看一?下|确认一?下|回忆一?下|数一?下|数数|算一?下|算算)",
            "(?:给我|跟我|帮我)?(?:介绍|说说|讲讲|谈谈|聊聊|看看)",
            "(?:顺便|另外|对了)[，,\\s]*(?:想|再|先)?问(?:你)?(?:一?下|问)?",
            "(?:请问|想问|敢问|借问)(?:你)?(?:一?下)?",
            "(?:我想|我再|先)问(?:你)?(?:一?下|问)?",
            "告诉我?",
            "一下",
            "关于",
            "(?:有没有|有不有|有无)(?:记录|印象|存档)?",
            "知不知道",
            "记不记得",
            "知道",
            "还记得",
            "记得",
            "情况(?!下)",
            "消息",
            "最新",
            "动态",
            r"\b(?:tell|show|give|remind) (?:me|us)\b",
            r"\b(?:let (?:me|us) know|fill (?:me|us) in|catch (?:me|us) up|walk (?:me|us) through)\b",
            r"\b(?:to|for) (?:me|us)\b(?=\W*$)",
        )
    ),
    re.I,
)


def _asked_text(question: str) -> str:
    """Strip whole framing spans so indexing cannot form a bigram across a removed span."""
    return _FRAMING_PHRASES.sub(" ", question)


def asked_terms(question: str) -> tuple[str, ...]:
    """The terms a question asks an answer to say (``recall_needs.answering``): its meaningful terms
    (``meaningful_query_terms``) read without what asks or only frames a request (``_FRAMING_PHRASES``,
    ``_FRAMING_ENGLISH``).  "Tell me about Orchard" asks nothing past its name, as "What is Orchard?" does; "What do you
    know about Orchard's port?" asks for its port."""
    return tuple(term for term in meaningful_query_terms(_asked_text(question)) if term not in _FRAMING_ENGLISH)


def compact_topic_terms(question: str) -> tuple[str, ...]:
    """Return the indexed terms of a short CJK topic label after stripping request framing.

    A connected run of two to five characters can name an entity with overlapping
    bigrams. Longer or multi-clause requests still need rare-anchor evidence.
    """
    cleaned = strip_attachment_placeholders(question)
    label = _asked_text(cleaned).strip(" \t\r\n,，:：;；、").rstrip("了吧吗呢嘛呀。！!？?").strip(" \t\r\n,，:：;；、")
    if (
        2 <= len(label) <= 5
        and CJK_RUN.fullmatch(label)
        and not _DEICTIC_CHARS.intersection(label)
        and label not in _GENERIC_ACTION_TOPICS
    ):
        return asked_terms(cleaned)
    return ()


#: Longest text still read as a bare question rather than a message that also
#: says something.  Replies, reports and tool output run far longer.
QUESTION_MAX_CHARS = 120
#: A question either carries a question mark or ends on an asking particle or word.
_QUESTION_ENDINGS = (
    "吗",
    "呢",
    "么",
    "呀",
    "没",
    "多少",
    "是否",
    "如何",
    "怎样",
    "怎么样",
    "如何了",
    "怎样了",
    "怎么样了",
    "哪",
    "哪里",
    "哪儿",
)
_QUESTION_SENTENCE = re.compile(r"(?:[^。！!；;\n？?.]|\.(?!\s|$))+[？?]*")
_QUESTION_STRUCTURE = re.compile(
    r"(?:^|[,，\s])为什么|什么|多少|(?<![好十百千万廿卅第这那某前近头上下一二两三四五六七八九])几[台个套条项次种名位部块张份路]|"
    r"是不是|有没有|有不有|是也不是|知不知道|记不记得|能不能|会不会|对不对|行不行|好不好|可不可以|存不存在"
)
_EMBEDDED_QUESTION = re.compile(r"不知道|不清楚|不确定|不管|无论|没有什么|(?:去|先)看(?:一?下|看)")
_DECLARATIVE_QUANTITY = re.compile(
    r"(?:已经|一共|总共|足足|整整|至少|差不多|大概|约)[^，,。？?]*几[台个套条项次种名位部块张份路]|"
    r"几[台个套条项次种名位部块张份路][^,，]*[都均各]|什么[都也]|多少(?:有点|有些)"
)
#: Marks a question may trail off with before the mark or particle that makes it one.
_TRAILING_MARKS = frozenset("。！!~～…,.，、)）]】\"'”’")
#: Marks that may close a message without changing what it says, question marks included (a question mark does change
#: it, unless both messages ask: ``same_message``).
_CLOSING_MARKS = _TRAILING_MARKS | frozenset("？?;；:：")


def _without_closing(text: str, marks: frozenset[str] = _CLOSING_MARKS) -> str:
    """``text`` without the spaces and ``marks`` it ends with, read from the end once.  A pattern anchored at the end
    tried a run of them again from each of its positions: seconds for one long message."""
    end = len(text)
    while end and (text[end - 1].isspace() or text[end - 1] in marks):
        end -= 1
    return text[:end]


def _is_question_sentence(sentence: str) -> bool:
    """Recognize explicit questions and bare interrogatives outside reported speech or instructions."""
    if sentence.endswith(("?", "？")):
        return True
    marker = _QUESTION_STRUCTURE.search(sentence)
    onset = (
        marker.start()
        if marker
        else next((len(sentence) - len(ending) for ending in _QUESTION_ENDINGS if sentence.endswith(ending)), None)
    )
    if onset is None:
        return False
    embedded = _EMBEDDED_QUESTION.search(sentence)
    if embedded is not None and embedded.start() < onset:
        return False
    return _DECLARATIVE_QUANTITY.search(sentence) is None


def asks_without_answering(text: str) -> bool:
    """Whether a message only asks.

    Asked again, a question can return five earlier questions like it and not
    the reply that answered one: a question shares every content word with
    a later one and is short, so it outranks its own answer. Every sentence
    must ask. A statement followed by a question still supplies evidence.
    """
    if type(text) is not str:
        return False
    cleaned = _HTTP_LINK.sub(" ", text) if "://" in text else text
    body = _without_closing(unicodedata.normalize("NFKC", cleaned).strip(), _TRAILING_MARKS)
    if not body or len(body) > QUESTION_MAX_CHARS:
        return False
    sentences = tuple(
        sentence
        for match in _QUESTION_SENTENCE.finditer(body)
        if (sentence := _without_closing(match[0].strip(), _TRAILING_MARKS)) and _without_closing(sentence)
    )
    return bool(sentences) and all(map(_is_question_sentence, sentences))


def _ends_asking(text: str) -> bool:
    """Whether a message ends asking: on a question mark, or on an asking particle before its closing marks.  Read at
    its end only, whatever its length: a long statement asked back with a question mark still asks."""
    body = _without_closing(text, _TRAILING_MARKS)
    return body.endswith(("?", "？")) or _without_closing(body).endswith(_QUESTION_ENDINGS)


ends_asking = _ends_asking


def same_message(text: str, other: str) -> bool:
    """Whether two messages say the same words, whatever their closing marks and surrounding spaces, as long as both
    end asking or neither does.

    The automatic recall sets an older copy of the current message aside (``RetrievalPipeline._hydrate_admit``):
    the message already says it.  Compared character for character, "我家窗外有什么" and "我家窗外有什么？" (both ask)
    would be two messages, and the copy without the question mark would take a packet slot as if it answered the one
    with it.
    "我的航班改到周五早上八点了。" asked back as "……八点了？" is not a copy: the person's statement stays found, at
    any length.  Letter case still tells two messages apart ("Release-2" is not "release-2").  A
    message of closing marks alone is compared as it is.
    """
    if type(text) is not str or type(other) is not str:
        return False
    plain, other_plain = unicodedata.normalize("NFKC", text).strip(), unicodedata.normalize("NFKC", other).strip()
    words, other_words = _without_closing(plain), _without_closing(other_plain)
    if not words and not other_words:
        return plain == other_plain
    return words == other_words and _ends_asking(plain) == _ends_asking(other_plain)


_PURE_ACK_LINE = re.compile(
    r"^(?:好的?|收到|明白|了解|嗯+|行|没问题|ok|okay|sure|got\s+it)[，,。.!！~～]*$",
    re.I,
)
_LEADING_ACK_PREFIX = re.compile(r"^(?:好的?|收到|明白|了解|嗯+|行|没问题|ok|okay|sure)[，,\s]+", re.I)
_EXPLICIT_DEFERRAL_HANDOFF = re.compile(
    r"(?:再(?:回答|告诉|回复|答复|汇报)|稍等|马上查|这就去查|我帮[你您]查|"
    r"^\s*(?:我去|我先|我来|我会)(?:只读)?(?:查|看|核对|确认|检索|检查|测试|翻|搜|读)[^，,。！？!?\n]{0,24}"
    r"[，,]\s*(?:先)?(?:确认|核实|查看|看看|查明|找找|定位|弄清|排查)(?:一?下)?[^，,。！？!?\n]*[。！!~～…]*$|"
    r"\b(?:let\s+me\s+check|checking\s+now|one\s+moment|i(?:'ll|\s+will)\s+check)\b)",
    re.I,
)
_DEFERRAL_STUB = re.compile(
    r"(?:(?:我去|我先|我来|我会|正在)(?:只读)?(?:查|看|核对|确认|检索|检查|测试)|"
    r"^\s*先(?:只读)?(?:查|看|核对|确认|检索|检查|测试|摸清|翻|搜)(?:一?下)?|"
    r"再(?:回答|告诉|回复|答复|汇报)你?[。！!~～…]*$|"
    r"我(?:查|看|核对|确认|检查)一?下|"
    r"稍等|马上查|这就去查|我帮您查|我帮你查|"
    r"\b(?:let\s+me\s+check|checking\s+now|one\s+moment|i(?:'ll|\s+will)\s+check)\b)",
    re.I,
)
_SUBSTANTIVE_OUTCOME = re.compile(
    r"(?:已核实|查到了|核实结果|结果是|位于|一共|总共|当前为|地址是|地址为|"
    r"\b(?:verified|located\s+in|is\s+\d)\b)",
    re.I,
)


def is_deferral_stub(text: str) -> bool:
    """Whether a short assistant turn is only a bare acknowledgment or interim deferral."""
    stripped = text.strip()
    if not stripped or len(stripped) >= 64 or "\n" in stripped:
        return False
    if _PURE_ACK_LINE.fullmatch(stripped) is not None:
        return True
    body = stripped.rstrip("。！!~～…")
    if _SUBSTANTIVE_OUTCOME.search(stripped) is not None or any(sep in body for sep in ("。", "！", "!", "；", ";")):
        return False
    unprefixed = _LEADING_ACK_PREFIX.sub("", body)
    if any(sep in unprefixed for sep in ("，", ",")) and _EXPLICIT_DEFERRAL_HANDOFF.search(stripped) is None:
        return False
    return _DEFERRAL_STUB.search(stripped) is not None


_RECALL_DIAGNOSTIC_TERMS = (
    r"裸召回|跨话题乱召回|重排分|漏召回|误召回|召回噪音|注入条数|"
    r"召回(?:门控|诊断|体检|自测|复盘)|复盘(?:刚才|上轮|这一轮)(?:的)?(?:自动)?召回|"
    r"重排(?:模型)?(?:的)?(?:打分|评分|分数|得分)|0\.75\s*(?:白名单(?:线|阈值)|whitelist (?:cutoff|threshold|line))|"
    r"\b(?:recall (?:gate|diagnostics?|postmortem|self[- ]test)|raw recall|"
    r"rerank(?:er|ing)? (?:model )?(?:scores?|scoring))\b|"
    r"(?<![a-z0-9_])(?:clue_fallback|gate_decided_empty|hs-rerank-1)(?![a-z0-9_])"
)
_RECALL_DIAGNOSTIC_METRIC_TERMS = r"召回率|召回后端|\brecall backend\b"
_RECALL_DIAGNOSTIC_METRIC = re.compile(_RECALL_DIAGNOSTIC_METRIC_TERMS, re.I)
_RECALL_DIAGNOSTIC_CONTEXT = re.compile(
    r"自动召回|记忆召回|门控|重排|白名单|scope[-_\s]?recall|\b(?:rerank(?:er|ing)?|gatekeeper)\b",
    re.I,
)
_MEMORY_META_QUERY = re.compile(
    r"(?:scope[-_\s]?recall|recall\.sqlite3|memory\.sqlite3|记忆库|共享库|自动召回|记忆召回|"
    r"召回情况|记忆污染|乱召回|盲测|目录线索|出题测试|重排模型|\brerank(?:er|ing) model\b|"
    rf"(?<![a-z0-9_])local_onnx(?![a-z0-9_])|{_RECALL_DIAGNOSTIC_TERMS}|{_RECALL_DIAGNOSTIC_METRIC_TERMS})",
    re.I,
)
_MEMORY_META_BODY = re.compile(
    r"(?:(?:scope[-_\s]?recall|recall\.sqlite3|memory\.sqlite3)[\s\S]{0,160}"
    r"(?:自动召回|记忆召回|召回|目录线索|盲测|自动塞进|自动发给|找对了话题|展开的原始记录|找到了这些)"
    r"|(?:那轮自动召回|在刚才的实测预检中|真实\s*Agent\s*出题问答测试|合成回归测试|"
    rf"偏好背景查询每轮|打包好最新轮子|盲测\s*Agent\s*问答联考)|{_RECALL_DIAGNOSTIC_TERMS})",
    re.I,
)


def is_memory_diagnostic_meta(text: str, *, query: str) -> bool:
    """Whether an assistant reply is diagnosing memory-recall mechanics while the query asks a domain question."""
    if not text or _MEMORY_META_QUERY.search(query) is not None:
        return False
    return _MEMORY_META_BODY.search(text) is not None or (
        _RECALL_DIAGNOSTIC_METRIC.search(text) is not None and _RECALL_DIAGNOSTIC_CONTEXT.search(text) is not None
    )


def meaningful_query_terms(query: str) -> tuple[str, ...]:
    """Terms that can establish lexical relevance for one candidate."""

    return tuple(
        term for term in query_terms(query) if term not in _WEAK_QUERY and len(term) > 1 and not _asks_only(term)
    )


def cjk_run_bigrams(text: str, *, limit: int = 256) -> tuple[str, ...]:
    """Bounded overlapping 2-character bigrams across contiguous CJK runs in NFKC-normalized ``text``."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    seen: dict[str, None] = {}
    for run in CJK_RUN.findall(normalized):
        for index in range(len(run) - 1):
            seen.setdefault(run[index : index + 2], None)
            if len(seen) >= limit:
                return tuple(seen)
    return tuple(seen)


def word_document_frequencies(query: str, raw_frequencies: dict[str, int]) -> dict[str, int]:
    """Bound length-1 and length-2 interior CJK cross-word bridge valleys without segmentation dictionaries.

    Two adjacent words separated by zero characters form one bridge bigram ``b_i`` bounded by
    ``min(df(b_{i-1}), df(b_{i+1}))``; separated by a single particle or conjunction character they form a
    two-bigram valley ``(b_i, b_{i+1})`` bounded by ``min(df(b_{i-1}), df(b_{i+2}))``. A genuine two-character
    rare word spans three low-frequency bigrams, so its core bigram retains its rarity, as do three-character
    proper names and prefix/suffix compounds.
    """
    adjusted = dict(raw_frequencies)
    normalized = unicodedata.normalize("NFKC", query).casefold()
    for run in CJK_RUN.findall(normalized):
        if len(run) < 3:
            continue
        if len(run) == 3:
            b0, b1 = run[:2], run[1:3]
            v0, v1 = raw_frequencies.get(b0, 0), raw_frequencies.get(b1, 0)
            if v0 > 0 and v1 > 0:
                geo = math.isqrt(v0 * v1)
                adjusted[b0] = max(v0, v1 if v1 >= 16 * v0 else geo)
                adjusted[b1] = max(v1, geo)
            continue
        count = len(run) - 1
        vals = [raw_frequencies.get(run[index : index + 2], 0) for index in range(count)]
        bound = list(vals)
        if vals[1] >= 4 * max(vals[0], 1):
            bound[0] = max(bound[0], vals[1])
        if vals[-2] >= 4 * max(vals[-1], 1):
            bound[-1] = max(bound[-1], vals[-2])
        for index in range(1, count - 1):
            bound[index] = max(bound[index], min(vals[index - 1], vals[index + 1]))
        for index in range(1, count - 2):
            pair_cap = min(vals[index - 1], vals[index + 2])
            bound[index] = max(bound[index], pair_cap)
            bound[index + 1] = max(bound[index + 1], pair_cap)
        for index in range(count):
            if vals[index] > 0:
                adjusted[run[index : index + 2]] = bound[index]
    return adjusted


def ubiquity_ceiling(corpus_size: int) -> int:
    """Sublinear Heaps'-law document-frequency ceiling separating ubiquitous vocabulary from store-specific terms."""
    if corpus_size <= 0:
        return 64
    return max(64, int(min(corpus_size * 0.10, 5.0 * math.sqrt(corpus_size))))


def _is_cjk_bigram(term: str) -> bool:
    return len(term) == 2 and CJK_RUN.fullmatch(term) is not None


def _independent_specific_sum(query: str, present: dict[str, float], specific: set[str]) -> float:
    """Sum specific self-information without double-counting adjacent overlapping bigrams in the same CJK run."""
    cjk_specific = {term for term in specific if _is_cjk_bigram(term)}
    total = sum(present[term] for term in specific - cjk_specific)
    if not cjk_specific:
        return total
    normalized = unicodedata.normalize("NFKC", query).casefold()
    accounted: set[str] = set()
    for run in CJK_RUN.findall(normalized):
        prev2, prev1 = 0.0, 0.0
        for index in range(len(run) - 1):
            bigram = run[index : index + 2]
            weight = present[bigram] if bigram in cjk_specific and bigram not in accounted else 0.0
            if weight > 0.0:
                accounted.add(bigram)
            prev2, prev1 = prev1, max(prev1, prev2 + weight)
        total += prev1
    total += sum(present[term] for term in cjk_specific - accounted)
    return total


def extreme_value_vector_margin(corpus_size: int) -> float:
    """Scale-aware cosine margin above the calibration threshold as corpus size grows beyond ``2048``."""
    if corpus_size <= VECTOR_CALIBRATION_CORPUS_SIZE:
        return 0.0
    return min(AUTO_STRONG_VECTOR_MARGIN, 0.012 * math.log(corpus_size / VECTOR_CALIBRATION_CORPUS_SIZE))


def query_term_information(
    scope_terms: Iterable[str],
    query: str,
    term_frequencies: dict[str, int],
    corpus_size: int,
) -> tuple[dict[str, float], set[str], set[str]]:
    """Return ``(present_weights, specific_terms, primary_anchors)`` over observed store terms."""
    adjusted = word_document_frequencies(query, term_frequencies)
    ceiling = ubiquity_ceiling(corpus_size)
    mature = corpus_size >= MATURE_CORPUS_SIZE
    smoothing = 1e-6 if mature else 1.0
    present: dict[str, float] = {}
    for term in set(scope_terms):
        df = adjusted.get(term, 0)
        if df > 0:
            present[term] = math.log((corpus_size + 1) / (df + 1)) + smoothing
    specific = {
        term
        for term in present
        if adjusted.get(term, 0) < ceiling and not (_is_cjk_bigram(term) and any(ch in _DEICTIC_CHARS for ch in term))
    }
    peak = max((present[term] for term in specific), default=0.0)
    intrinsic = min(AUTO_INTRINSIC_ANCHOR_INFO, 0.58 * math.log(max(2, corpus_size + 1)))
    anchor_floor = min(intrinsic, AUTO_ANCHOR_INFO_RATIO * peak)
    anchors = {term for term in specific if present[term] >= anchor_floor} if peak > 0.0 else set()
    return present, specific, anchors


def head_lexical_anchor(
    candidate: CandidateRef, query: str, frequencies: dict[str, int] | None, corpus_size: int
) -> bool:
    """Recognize a top lexical event with a genuinely distinctive match in a mature store."""
    if (
        frequencies is None
        or corpus_size < MATURE_CORPUS_SIZE
        or candidate.kind != "event"
        or candidate.source != "lexical"
        or candidate.rank > 2
    ):
        return False
    present, _, anchors = query_term_information(asked_terms(query), query, frequencies, corpus_size)
    return any(
        present[term] >= 0.75 * math.log(corpus_size + 1)
        for term in anchors.intersection(candidate.matched_query_terms or ())
    )


def _observed_common_topic(query: str, frequencies: dict[str, int], corpus_size: int) -> bool:
    """Require each term of a compact topic to occur below the corpus-wide noise limit."""
    dfs = [frequencies.get(term, 0) for term in compact_topic_terms(query)]
    return (
        bool(dfs) and ubiquity_ceiling(corpus_size) <= max(dfs) < corpus_size * COMMON_TOPIC_MAX_SHARE and min(dfs) > 0
    )


def _unindexed_script(query: str) -> bool:
    """Distinguish text in unindexed scripts from an indexed query with its framing removed."""
    return not meaningful_query_terms(query) and any(
        char.isalpha() and not char.isascii() and CJK_RUN.fullmatch(char) is None for char in query
    )


def query_has_specific_anchor(query: str, term_frequencies: dict[str, int] | None, corpus_size: int) -> bool:
    """Whether ``query`` carries sufficient scale-normalized self-information to anchor cross-session raw events."""
    if code_identifiers(query):
        return True
    if term_frequencies is None or corpus_size < MATURE_CORPUS_SIZE:
        return True
    if _unindexed_script(query) or _observed_common_topic(query, term_frequencies, corpus_size):
        return True
    content_terms = asked_terms(query)
    present, specific, _anchors = query_term_information(content_terms, query, term_frequencies, corpus_size)
    spec_sum = _independent_specific_sum(query, present, specific)
    spec_peak = max((present[term] for term in specific), default=0.0)
    scale = math.log(corpus_size + 1)
    return spec_sum >= min(AUTO_ONGOING_SPECIFIC_INFO_FLOOR, 0.89 * scale) or spec_peak >= min(
        AUTO_ONGOING_PEAK_INFO_FLOOR, 0.63 * scale
    )


def rare_atomic_anchors(query: str, term_frequencies: dict[str, int] | None, corpus_size: int) -> frozenset[str]:
    """Non-CJK tokens (length >= 3) whose store self-information meets the mature anchor floor."""
    if term_frequencies is None or corpus_size < MATURE_CORPUS_SIZE:
        return frozenset()
    terms = meaningful_query_terms(query)
    if not terms:
        return frozenset()
    present, _specific, anchors = query_term_information(terms, query, term_frequencies, corpus_size)
    return frozenset(
        term
        for term in anchors
        if len(term) >= 3 and not _is_cjk_bigram(term) and present.get(term, 0.0) >= AUTO_ONGOING_PEAK_INFO_FLOOR
    )


def _single_atomic_anchor_ok(
    query: str,
    terms: set[str],
    matched: set[str],
    term_frequencies: dict[str, int] | None,
    corpus_size: int,
) -> bool:
    """Whether a matched rare atomic anchor covers all specific and unseen non-CJK query terms."""
    rare_anchors = rare_atomic_anchors(query, term_frequencies, corpus_size)
    if term_frequencies is None or not rare_anchors or not matched.intersection(rare_anchors):
        return False
    present, specific, _anchors = query_term_information(terms, query, term_frequencies, corpus_size)
    unseen_non_cjk = {term for term in terms if term not in present and not _is_cjk_bigram(term)}
    return not unseen_non_cjk and specific.issubset(matched)


#: Chinese words that agent-operations conversations use interchangeably.
#:
#: The lexical index holds overlapping CJK bigrams, so "这个实例装上了吗" and
#: "这个实例已经安装好了" share no term for the one word they both use.  A query
#: naming a member also searches for the others (``synonym_expansions``); that
#: happens at query time only, so nothing is stored and nothing is re-indexed.
#:
#: Curated and reviewed, not generated.  A group holds words interchangeable in
#: this domain, and a word with a common second sense stays out even when one of
#: its senses fits: 还是 is "still" but also "or"; 开始 is to begin, not to boot
#: like 启动; 回退 is also a regression; 删掉 deletes but does not uninstall
#: like 卸载.  Every member is exactly two CJK characters, one index term, so a
#: swap replaces bigrams one for one (and 没成功 or 版本号 cannot join).
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("仍然", "依然", "仍旧", "依旧"),  # still
    ("安装", "装上", "装好"),  # install, installed
    ("卸载", "卸掉"),  # uninstall
    ("删除", "删掉"),  # delete
    ("完成", "做完", "搞定"),  # done
    ("修复", "修好"),  # fix, fixed
    ("报错", "出错"),  # an error was raised
    ("停止", "停掉"),  # stop
    ("登录", "登陆"),  # log in; 登陆 is its common misspelling
    ("账号", "帐号"),  # account (variant character)
    ("账户", "帐户"),  # account (variant character)
    ("密钥", "秘钥"),  # secret key; 秘钥 is its common misspelling
    ("默认", "缺省"),  # default
    ("截图", "截屏"),  # screenshot
)
_SYNONYMS = {member: tuple(other for other in group if other != member) for group in SYNONYM_GROUPS for member in group}
#: Bound on the synonym terms one query adds to the lexical search.
_SYNONYM_TERM_LIMIT = 64


def synonym_expansions(query: str) -> dict[str, str]:
    """Index terms a synonym of a query word adds, each mapped to the query term it stands in for.

    Writing another member in place of a group member changes three bigrams:
    the word's own and the two it forms with its neighbours.  Swapping 安装 for
    装上 in "这个实例装上了吗" turns 姬装, 装上 and 上了 into 姬安, 安装 and 装了.
    Each changed bigram is credited to the query term at its position, so a
    source phrased with the synonym matches at most the terms the question
    written with that synonym would have matched, and one synonym term never
    counts for more than one query term.  Coverage and specificity are still
    measured against the query's own terms, and a synonym is a CJK word, so it
    never names or satisfies a hard identifier.
    """
    terms = frozenset(meaningful_query_terms(query))
    expansions: dict[str, str] = {}
    for run in CJK_RUN.findall(unicodedata.normalize("NFKC", query).casefold()):
        for start in range(len(run) - 1):
            for other in _SYNONYMS.get(run[start : start + 2], ()):
                variant = run[:start] + other + run[start + 2 :]
                for position in range(max(start - 1, 0), min(start + 2, len(run) - 1)):
                    original, replacement = run[position : position + 2], variant[position : position + 2]
                    # A neighbouring member is an occurrence of its own and is
                    # expanded as one; blending it with this swap makes noise.
                    if position != start and original in _SYNONYMS:
                        continue
                    if original not in terms or replacement in terms or replacement in _WEAK_QUERY:
                        continue
                    expansions.setdefault(replacement, original)
                    if len(expansions) >= _SYNONYM_TERM_LIMIT:
                        return expansions
    return expansions


def hard_identifiers(text: str) -> frozenset[str]:
    # A release is also identified by its version suffix: "rc28" for 3.1.0rc28.
    unwrapped = unwrap_codex_question_reply(text)
    source = strip_attachment_placeholders(text if unwrapped is None else unwrapped)
    matches = frozenset(
        token
        for match in _HARD_IDENTIFIER.finditer(source)
        if not _MEASUREMENT_TOKEN.fullmatch(token := match.group(0).casefold())
    )
    return matches | version_suffixes(source)


def _written_forms(text: str) -> frozenset[str]:
    """Hard identifiers with their hyphens and underscores dropped, so H-100 and H100 are one name."""
    return frozenset(identifier.replace("-", "").replace("_", "") for identifier in hard_identifiers(text))


def _spelled_out_forms(text: str) -> frozenset[str]:
    """The same names, also as they read with a space or dash between letters and their digits.

    A reply writes "DLSS 5" and "glm-5.3-flash" where the question wrote DLSS5
    and glm5.3-flash; compared as written, the reply would be refused as naming
    a different thing.  Only the text being offered is read both ways: read that
    way, a query asking for "the top 5 options" would start demanding that an
    answer contain "top5", and a query about H100 would ask for "H100as".
    """
    return _written_forms(text) | _written_forms(_IDENTIFIER_JOINT.sub("", text))


def _is_hex_digest(form: str) -> bool:
    """Whether ``form`` is an 8..64 character hexadecimal digest rather than a named product or version token."""
    return (
        8 <= len(form) <= 64
        and all(ch in "0123456789abcdef" for ch in form)
        and any(ch.isdigit() for ch in form)
        and any(ch.isalpha() for ch in form)
        and (len(form) >= 16 or sum(a.isdigit() != b.isdigit() for a, b in zip(form, form[1:], strict=False)) >= 2)
    )


def _hex_prefix_compatible(left: str, right: str) -> bool:
    if left == right:
        return True
    short, full = (left, right) if len(left) <= len(right) else (right, left)
    return (
        len(short) >= 7
        and len(full) <= 64
        and _is_hex_digest(full)
        and all(ch in "0123456789abcdef" for ch in short)
        and full.startswith(short)
    )


def identifiers_compatible(query: str, content: str, *, numbered_urls: bool = False) -> bool:
    """Keep distinct hard identifiers separate while supporting comparisons and short/full hex digest prefixes.

    A query naming H100 may only admit content that carries H100.  A query
    naming both H100 and H200 can therefore admit one side of the comparison
    at a time, with the evidence identity preserved for each side.
    """

    # Account handles and tracking parameters inside a record's URL do not
    # name additional objects. Identifiers in the surrounding question still do.
    if numbered_urls and "://" in query:
        query = _HTTP_LINK.sub(lambda match: " " if _numbered_link(match[0]) else match[0], query)
    requested = _written_forms(query)
    if not requested:
        return True
    if any(len(item) >= 10 and not _is_hex_digest(item) for item in requested):
        specific_requested = frozenset(
            item for item in requested if len(item) >= 4 or any(item in other for other in requested if other != item)
        )
        if specific_requested:
            requested = specific_requested
    offered = _spelled_out_forms(content)
    if requested.intersection(offered):
        return True
    return any(_hex_prefix_compatible(req, off) for req in requested for off in offered)


def _numbered_link(link: str) -> tuple[str, str, str] | None:
    """Read a record's identity from its permalink, including views of the same record."""
    try:
        url = urlsplit(link.partition("?")[0].partition("#")[0].rstrip(".;:]!"))
    except ValueError:
        return None
    site = url.netloc.rpartition("@")[2].casefold()
    if site in _POST_SITES and (post := _POST_PATH.fullmatch(url.path.casefold())):
        return "x.com", "/status", post["number"]
    path = url.path.casefold() if site in {"github.com", "www.github.com"} else url.path
    if site and (record := _RECORD_PATH.fullmatch(path)):
        return site, record["parent"], record["number"]
    return None


def numbered_links(text: str) -> set[tuple[str, str, str]]:
    """Return canonical (site, collection path, record number) identities for absolute links."""
    return {record for match in _HTTP_LINK.finditer(text) if (record := _numbered_link(match[0])) is not None}


def numbered_link_conflict(requested: set[tuple[str, str, str]], content: str) -> bool:
    """Veto an automatic match naming a different record in the same collection.

    Replies may omit a link or cite another site. Only an explicit competing
    identity is negative evidence. A comparison may find either requested record.
    """
    if not requested or "://" not in content:
        return False
    families: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for site, parent, number in requested:
        families.setdefault((site, parent.casefold()), set()).add((parent, number))
    conflict = False
    for site, parent, number in numbered_links(content):
        targets = families.get((site, parent.casefold()), ())
        if any(other_number == number for _, other_number in targets):
            return False
        # GitHub normalizes repository names. On a generic site, only the
        # same spelling proves that different numbers compete in one collection.
        if any(other_parent == parent for other_parent, _ in targets):
            conflict = True
    return conflict


def applicability(context: SearchContext, project_id: str | None, branch_id: str | None) -> str:
    parts = []
    if project_id is not None:
        parts.append(f"project:{project_id}")
    if branch_id is not None:
        parts.append(f"branch:{branch_id}")
    return ",".join(parts) if parts else "trusted scope"


def rrf_score(ranks: Iterable[int], *, k: int = 60) -> float:
    return sum(1.0 / (k + rank) for rank in ranks)
