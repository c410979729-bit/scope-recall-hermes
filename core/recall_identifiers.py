"""Identifier spelling, literal record links and the matching rules shared by recall channels."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlsplit

from .capture_filters import strip_attachment_placeholders, unwrap_codex_question_reply
from .events import version_suffixes

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{1,239}")
_SERIAL = r"([A-Za-z]{1,24})[-_]?([0-9][A-Za-z0-9._/-]*)"
_SERIAL_PARTS = re.compile(_SERIAL)
_HARD_IDENTIFIER = re.compile(rf"(?<![A-Za-z0-9_])(?:{_SERIAL}|\d+[A-Za-z][A-Za-z0-9._/-]*)(?![A-Za-z0-9_])")
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_IPV4 = re.compile(rf"(?<![A-Za-z0-9_.-])(?:{_OCTET}\.){{3}}{_OCTET}(?![A-Za-z0-9_]|\.[0-9])")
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
_SPACED_IDENTIFIER = re.compile(r"(?<![A-Za-z0-9._/-])([A-Za-z]{1,24})[ \t](?=[0-9])")
# Stop at adjacent non-ASCII prose and common Markdown delimiters. Percent
# escapes stay in the URL, so an encoded path segment retains its identity.
_HTTP_LINK = re.compile(r"https?://[a-z0-9._~:/?#\[\]@!$&*+;=%-]+", re.ASCII | re.I)
_RECORD_PATH = re.compile(r"(?P<parent>.*)/(?P<number>[0-9]+)(?:/(?:files|diff|changes|commits|checks))?/?")
_POST_PATH = re.compile(r"/(?:[^/]+|i/web)/status/(?P<number>[0-9]+)(?:/(?:photo|video)/[0-9]+)?/?")
_POST_SITES = frozenset({"x.com", "www.x.com", "mobile.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"})


def without_links(text: str) -> str:
    """Remove link tokens when the surrounding prose supplies the identifier."""
    return _HTTP_LINK.sub(" ", text) if "://" in text else text


def _clean_identifier_source(text: str) -> str:
    unwrapped = unwrap_codex_question_reply(text)
    source = text if unwrapped is None else unwrapped
    source = strip_attachment_placeholders(source)
    return without_links(source)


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


def hard_identifiers(text: str) -> frozenset[str]:
    """Keep literal identifiers for index lookup, excluding sentence punctuation and units."""
    # A release is also identified by its version suffix: "rc28" for 3.1.0rc28.
    unwrapped = unwrap_codex_question_reply(text)
    source = unicodedata.normalize("NFKC", strip_attachment_placeholders(text if unwrapped is None else unwrapped))
    matches = frozenset(
        token
        for match in _HARD_IDENTIFIER.finditer(source)
        if not _MEASUREMENT_TOKEN.fullmatch(token := match.group(0).rstrip("._/-").casefold())
    )
    return matches | version_suffixes(source) | frozenset(_IPV4.findall(source))


def identifier_keys(text: str) -> frozenset[str]:
    """Only the letter-to-number join varies. Keep separators inside a serial or version suffix."""
    return frozenset(
        "".join(parts.groups()) if (parts := _SERIAL_PARTS.fullmatch(token)) else token
        for token in hard_identifiers(text)
    )


def _serial_families(terms: Iterable[str]) -> dict[frozenset[str], set[str]]:
    """Group literal query tokens by the spellings that can nominate the same record."""
    families: dict[frozenset[str], set[str]] = {}
    for term in sorted(set(terms)):
        if parts := _SERIAL_PARTS.fullmatch(term):
            group = frozenset(join.join(parts.groups()) for join in ("", "-", "_"))
            families.setdefault(group, set()).add(term)
    return families


def identifier_variants(terms: Iterable[str]) -> dict[str, str]:
    """Expand index probes only when a spelling can be credited to one query token."""
    variants: dict[str, str] = {}
    for family, names in _serial_families(terms).items():
        if len(names) == 1:
            (original,) = names
            variants.update({alt: original for alt in sorted(family - names) if len(alt) <= 240})
    return variants


@dataclass(frozen=True)
class IdentifierResolution:
    """Spelling choices for one question, based solely on the reader's eligible evidence."""

    credit: dict[str, str]
    competing: dict[str, frozenset[str]]
    ambiguous: bool

    def matches(self, text: str) -> frozenset[str]:
        """Return literal query names that this statement can support."""
        return frozenset(self.credit[name] for name in hard_identifiers(text) if name in self.credit)

    def permits(self, text: str) -> bool:
        """Keep a statement naming both spellings, but never substitute a competing record."""
        if not self.competing:
            return True
        present = hard_identifiers(text)
        return all(self.competing[other] & present for other in present.intersection(self.competing))


def resolve_identifiers(requested: frozenset[str], evidence: Iterable[str]) -> IdentifierResolution:
    """Prefer a visible literal. Only a unique alternative may stand in for an absent literal.

    A question naming both spellings keeps them as distinct targets. Resolve after visibility and time
    checks so an unseen project, suppressed event or future revision cannot change a reader's answer.
    """
    credit = {name: name for name in requested}
    competing: dict[str, frozenset[str]] = {}
    families = _serial_families(requested)
    ambiguous = False
    if families:
        seen = {name for text in evidence for name in hard_identifiers(text)}
        for family, names in families.items():
            accepted = frozenset(names)
            if len(names) == 1 and not names.intersection(seen):
                alternatives = family.intersection(seen)
                if len(alternatives) == 1:
                    (alternate,) = alternatives
                    (literal,) = names
                    credit[alternate] = literal
                    accepted |= alternatives
                elif alternatives:
                    ambiguous = True
            competing.update({other: accepted for other in family - accepted})
    return IdentifierResolution(credit, competing, ambiguous)


def _spelled_out_forms(text: str) -> frozenset[str]:
    """Read an answer's "DLSS 5" as DLSS5 without turning a question's "top 5" into an identifier."""
    keys = identifier_keys(text)
    joined = _SPACED_IDENTIFIER.sub(r"\1", text)
    return keys if joined == text else keys | identifier_keys(joined)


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
    requested = identifier_keys(query)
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
