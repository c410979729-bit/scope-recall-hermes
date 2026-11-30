"""Pure, deterministic identity helpers for structured factual assertions.

A fact key identifies a subject/predicate slot. The value fingerprint identifies
one value asserted for that slot. This separation lets temporal evolution close
or supersede one value without losing the stable slot identity.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

FACT_IDENTITY_VERSION = 1
MAX_FACT_SUBJECT_CHARS = 200
MAX_FACT_PREDICATE_CHARS = 120
MAX_FACT_VALUE_CHARS = 2000
_WHITESPACE_RE = re.compile(r"\s+")


class FactIdentityError(ValueError):
    """Raised when a structured fact cannot form a safe, stable identity."""


def normalize_fact_component(
    value: Any,
    *,
    field_name: str = "component",
    max_chars: int = MAX_FACT_VALUE_CHARS,
    allow_empty: bool = False,
) -> str:
    """Normalize one identity component with NFKC, whitespace folding, and casefold."""

    normalized = unicodedata.normalize("NFKC", str(value or ""))
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip().casefold()
    if not normalized and not allow_empty:
        raise FactIdentityError(f"{field_name} is required")
    if len(normalized) > max_chars:
        raise FactIdentityError(f"{field_name} exceeds {max_chars} characters")
    return normalized


_WORD_RE = re.compile(r"[^\W_]+")

_FUNCTIONAL_PREDICATES = {
    "公网IP": ("公网IP", "IP地址", "IP", "public IP", "IP address", "public IP address"),
    "所在机房": ("所在机房", "机房", "datacenter", "data center"),
    "所在地区": ("所在地区", "地区", "区域", "region"),
    "当前版本": ("当前版本", "运行版本", "已安装版本", "版本", "current version", "running version", "version"),
    "运行状态": ("运行状态", "服务状态", "运行状况", "running status", "runtime status", "service status"),
}
_MEMBER_PREDICATES = frozenset(
    {
        "拥有",
        "名下有",
        "包含",
        "包括",
        "开放端口",
        "支持",
        "成员",
        "安装了",
        "owns",
        "contains",
        "includes",
        "open port",
        "open ports",
        "supports",
        "member",
        "members",
        "installed",
    }
)
FACT_REPLACEMENT = re.compile(r"改为|改成|换成|更新为|迁移到|切换为|\b(?:changed|updated|switched|moved)\s+to\b", re.I)


def _words(label: Any) -> list[str]:
    """A label's runs of letters and digits, case and width folded."""
    return _WORD_RE.findall(unicodedata.normalize("NFKC", str(label or "")).casefold())


_FUNCTIONAL_LABELS = {
    "".join(_words(prefix + label)): canonical
    for canonical, labels in _FUNCTIONAL_PREDICATES.items()
    for label in labels
    for prefix in ("", "当前", "目前", "现", "current ")
}
_MEMBER_LABELS = {"".join(_words(label)): label for label in _MEMBER_PREDICATES}


def functional_predicate(predicate: Any) -> str | None:
    """Read a known single-valued label, including a current or transition wrapper."""
    label = FACT_REPLACEMENT.sub("", unicodedata.normalize("NFKC", str(predicate or "")))
    return _FUNCTIONAL_LABELS.get("".join(_words(label)))


def functional_predicate_labels(predicate: Any) -> tuple[str, ...]:
    """Return literal alternative labels for the same functional attribute."""
    canonical = functional_predicate(predicate)
    return _FUNCTIONAL_PREDICATES.get(canonical, ()) if canonical is not None else ()


def member_predicate(predicate: Any) -> str | None:
    """Identify an additive relation even when its label mentions a transition."""
    label = FACT_REPLACEMENT.sub("", unicodedata.normalize("NFKC", str(predicate or "")))
    return _MEMBER_LABELS.get("".join(_words(label)))


def fact_frame(subject: Any, predicate: Any) -> str:
    """What a subject and its relation say together: their letters and digits in order, case and width folded.

    An extraction model writes these labels afresh for every message, so one slot comes back as "launch date" and
    "launch_date", divided as ("Atlas beta", "launch date") and ("Atlas", "beta launch date"), or with the words that
    open the relation also closing the subject, ("Atlas beta launch", "launch date"); those words are read once.
    Equal frames only nominate claims for a same-slot judgement (``claims.slot_reading``).

    Labels undergo Unicode NFKC then casefold; runs of letters and digits are concatenated. Non-segmented scripts
    are not tokenized by language: overlap removal compares complete runs, never substrings within a run.
    Empty frames carry no candidate identity and must be excluded from loose matching.
    """
    named, relation = _words(subject), _words(predicate)
    # The slot lookup runs this on every claim of a scope, and few labels repeat a word across the two.
    if named and named[-1] in relation:
        for size in range(min(len(named), len(relation)), 0, -1):
            if named[-size:] == relation[:size]:
                relation = relation[size:]
                break
    return "".join(named + relation)


def _digest(kind: str, components: list[str]) -> str:
    material = json.dumps(
        {
            "components": components,
            "kind": kind,
            "version": FACT_IDENTITY_VERSION,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _subject(subject: Any) -> str:
    return normalize_fact_component(subject, field_name="subject", max_chars=MAX_FACT_SUBJECT_CHARS)


def _predicate(predicate: Any) -> str:
    return normalize_fact_component(predicate, field_name="predicate", max_chars=MAX_FACT_PREDICATE_CHARS)


def _value(value: Any) -> str:
    return normalize_fact_component(value, field_name="value", max_chars=MAX_FACT_VALUE_CHARS)


def canonical_fact_key(subject: Any, predicate: Any) -> str:
    """Return the versioned key for one subject/predicate fact slot."""

    return f"fact:v{FACT_IDENTITY_VERSION}:{_digest('slot', [_subject(subject), _predicate(predicate)])}"


def canonical_fact_fingerprint(subject: Any, predicate: Any, value: Any) -> str:
    """Return a versioned fingerprint for one normalized slot/value assertion."""

    components = [_subject(subject), _predicate(predicate), _value(value)]
    return f"assertion:v{FACT_IDENTITY_VERSION}:{_digest('assertion', components)}"


@dataclass(frozen=True, slots=True)
class FactIdentity:
    """Normalized identity of one fact slot and asserted value."""

    subject: str
    predicate: str
    value: str
    fact_key: str
    value_fingerprint: str

    @classmethod
    def from_parts(cls, subject: Any, predicate: Any, value: Any) -> FactIdentity:
        subject, predicate, value = _subject(subject), _predicate(predicate), _value(value)
        return cls(
            subject=subject,
            predicate=predicate,
            value=value,
            fact_key=canonical_fact_key(subject, predicate),
            value_fingerprint=canonical_fact_fingerprint(subject, predicate, value),
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "value": self.value,
            "fact_key": self.fact_key,
            "value_fingerprint": self.value_fingerprint,
        }


def build_fact_identity(subject: Any, predicate: Any, value: Any) -> FactIdentity:
    """Build a validated normalized identity for one factual assertion."""

    return FactIdentity.from_parts(subject, predicate, value)
