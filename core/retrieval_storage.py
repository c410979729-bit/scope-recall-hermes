"""Read-only SQLite collection and collection pagination; hydration is in ``retrieval_hydration``.

This module is intentionally coupled to the existing ``Transaction`` surface,
which remains the only authority for source visibility and versioned objects.
No function here writes, schedules work, increments counters, or releases text
outside the trusted context.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import combinations
from typing import cast

from ..contracts import (
    ContractError,
)
from . import lexical_index, lineage, private
from .claim_storage import parse_source_ref
from .claims import canonical_time, select_effective, select_proposal
from .delete_storage import canonical, retraction_after
from .episodes import source_origin
from .events import lexical_terms
from .injection_guard import held_roots_sql
from .recall_policy import (
    MATURE_CORPUS_SIZE,
    asks_without_answering,
    cjk_run_bigrams,
    claim_embedding_text,
    code_identifiers,
    compact_topic_terms,
    compound_code_identifiers,
    hard_identifiers,
    identifier_variants,
    is_deferral_stub,
    meaningful_query_terms,
    query_has_specific_anchor,
    query_is_relevant,
    query_term_information,
    shares_enough,
    synonym_expansions,
    word_document_frequencies,
)
from .recall_scope import says_something
from .retrieval import (
    CandidateRef,
    CollectionQuery,
    ObjectKind,
    PageCursor,
    RecallMode,
    RetrievedObject,
    SearchContext,
)
from .retrieval_hydration import RetrievalHydration, recall_echo, source_key
from .summary_storage import summarized_rows
from .visibility import OBJECT_KINDS, object_private_blocked

_EXACT_REF = re.compile(r"(?:event|claim|episode|artifact|reference)-[A-Za-z0-9._/-]+@\d+")
#: High-frequency terms have low discriminative value and long posting lists.  Terms matching at least this share
#: of all sources are candidates for pruning, subject to the floor and protected query terms below.
_LEXICAL_DF_FRACTION = 0.10
#: Floor so a young or small instance is never pruned: on a corpus of thirty
#: sources, "10% of everything" is three, and ordinary words would vanish.
_LEXICAL_DF_FLOOR = 64
#: Prefer rare posting lists when the total grouping work is over budget.
_LEXICAL_POSTING_BUDGET = 20_000
_LEXICAL_POSTING_WINDOW = 4_096
_LEXICAL_MIN_TERMS = 16
#: An ordinary-message allowance preserves hit/recency order; further byte steps discount larger bodies.
#: These numeric scales carry forward the development/regression replay's empirical length choices.
_LEXICAL_UNDISCOUNTED_BYTES = 4_000
_LEXICAL_LENGTH_STEP_BYTES = 1_000
#: octet_length obtains bytes from record metadata. Choose once for this linked SQLite engine;
#: older engines keep hit order rather than reading every matching body before LIMIT.
_LEXICAL_RANK = (
    f"hits / (1.0 + MAX(0, octet_length(e.content) - {_LEXICAL_UNDISCOUNTED_BYTES})"
    f" / {float(_LEXICAL_LENGTH_STEP_BYTES)})"
    if sqlite3.sqlite_version_info >= (3, 43, 0)
    else "hits"
)
_NEWER_SOURCE = (
    "SELECT 1 FROM source_events newer WHERE newer.source_group_key=e.source_group_key "
    "AND newer.source_revision>e.source_revision"
)


def _collection_private_blocked(tx, intervals, candidate: CandidateRef, obj: RetrievedObject) -> bool:
    """Whether any active full-private interval covers this hydrated collection candidate."""
    if not intervals:
        return False
    if private.source_blocked(intervals, None):
        return True
    if candidate.kind == "event":
        source = tx.source(candidate.ref, candidate.revision)
        return source is None or private.source_blocked(intervals, source)
    if object_private_blocked(tx, intervals, candidate.kind, candidate):
        return True
    for ref in obj.evidence_refs:
        source = tx.source(*parse_source_ref(ref))
        if source is not None and private.source_blocked(intervals, source):
            return True
    return False


def scope_digest(context) -> str:
    payload = [
        context.binding.agent_id,
        context.binding.installation_id,
        sorted(context.allowed_scope_ids),
        context.project_id,
        context.branch_id,
    ]
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def _marks(values: Iterable[object]) -> str:
    values = tuple(values)
    if not values:
        raise ContractError("ACCESS_DENIED", "scope")
    return ",".join("?" for _ in values)


def _discriminating_terms(
    tx, terms: tuple[str, ...], keep: tuple[str, ...] = (), *, query: str | None = None
) -> tuple[str, ...]:
    """The terms the lexical statement searches (``_searched_terms``)."""
    return _searched_terms(tx, terms, keep, query=query)[0]


def _searched_terms(
    tx,
    terms: tuple[str, ...],
    keep: tuple[str, ...] = (),
    *,
    query: str | None = None,
    exact_common_counts: bool = True,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the terms the lexical statement searches, those the posting budget left out of it).

    Drop query terms too common to separate anything.

    Counts stop once a term is known to be common and over budget. Every
    retained unprotected term still has an exact count. When the minimum
    saturates the bound, exhaustive searches break the tie by exact count.
    Windowed searches can use the tied terms with bounded posting reads.

    ``keep`` is never dropped however common: the query's hard identifiers,
    which hydration requires of every source.  Without them the SQL cannot
    reach a single source hydration would admit.
    """
    if len(terms) <= 1:
        return terms, ()
    conn = tx._check()
    # Query expansion and followups share this snapshot's corpus size.
    ceiling = tx.remembered(("lexical_common_ceiling",), lambda: _common_term_ceiling(tx))
    cap = max(ceiling, _LEXICAL_POSTING_BUDGET + 1)
    raw_frequencies = lexical_index.document_frequency(conn, terms, limit=cap)
    if not raw_frequencies:
        return terms, ()
    kept = tuple(term for term in terms if term in keep or raw_frequencies.get(term, 0) < ceiling)
    if kept:
        budget_freqs = word_document_frequencies(query, raw_frequencies) if query else raw_frequencies
        searched = _within_posting_budget(kept, budget_freqs, keep)
        return searched, tuple(term for term in kept if term not in searched)
    rarest = min(raw_frequencies.values())
    if rarest == cap and exact_common_counts:
        raw_frequencies = lexical_index.document_frequency(conn, terms)
        rarest = min(raw_frequencies.values())
    return tuple(term for term in terms if raw_frequencies.get(term, 0) == rarest) or terms, ()


def query_document_frequency(conn, terms: tuple[str, ...], *, limit: int) -> dict[str, int]:
    """Count source versions across identifier spellings, without counting any source twice."""
    variants = identifier_variants(terms)
    counts = lexical_index.document_frequency(conn, (*terms, *variants), limit=limit)
    groups: dict[str, list[str]] = {}
    for variant, original in variants.items():
        if variant in counts:
            groups.setdefault(original, []).append(variant)
    for original, aliases in groups.items():
        if original not in counts and len(aliases) == 1:
            counts[original] = counts.pop(aliases[0])
            continue
        keys = (original, *aliases)
        counts[original] = conn.execute(
            f"SELECT COUNT(*) FROM (SELECT DISTINCT p.source_id FROM lexical_postings p "
            f"WHERE p.term_id IN (SELECT term_id FROM lexical_terms WHERE term IN ({_marks(keys)})) LIMIT ?)",
            (*keys, limit),
        ).fetchone()[0]
        for alias in aliases:
            del counts[alias]
    return counts


def _mature_primary_anchors(tx, query: str, terms: tuple[str, ...]) -> tuple[str, ...]:
    """Return mature-corpus primary anchor terms so SQL ranking keeps rare anchors ahead of common fillers."""
    if len(terms) <= 1 or not hasattr(tx, "_check") or not hasattr(tx, "remembered"):
        return ()
    conn = tx._check()
    corpus = int(
        tx.remembered(
            ("lexical_corpus_size",),
            lambda: int(conn.execute("SELECT COUNT(*) FROM source_events").fetchone()[0] or 0),
        )
    )
    if corpus < MATURE_CORPUS_SIZE:
        return ()
    all_terms = tuple(dict.fromkeys((*terms, *cjk_run_bigrams(query, limit=256))))[:256]
    cap = min(max(64, corpus + 1), _LEXICAL_POSTING_BUDGET)
    freqs: dict[str, int] = tx.remembered(
        ("auto_term_stats", all_terms),
        lambda: query_document_frequency(conn, all_terms, limit=cap),
    )
    if not query_has_specific_anchor(query, freqs, corpus):
        return ()
    _, _specific, anchors = query_term_information(terms, query, freqs, corpus)
    return tuple(term for term in terms if term in anchors)


def _within_posting_budget(
    terms: tuple[str, ...], frequencies: dict[str, int], keep: tuple[str, ...]
) -> tuple[str, ...]:
    """The rarest ``_LEXICAL_MIN_TERMS`` of the terms more than one source holds, and more of them while their
    postings stay within ``_LEXICAL_POSTING_BUDGET``.  ``keep`` stays whatever it costs.  A term one source at most
    holds costs a posting at most and stays, but takes none of the rarest places: the prompt is stored before its own
    recall, and the words only it holds would have taken them all.  The query's own order is kept."""
    held = sorted(
        (term for term in terms if term not in keep and frequencies.get(term, 0) > 1),
        key=lambda term: (frequencies[term], term),
    )
    if len(held) <= _LEXICAL_MIN_TERMS:
        return terms
    spent = sum(frequencies.get(term, 0) for term in set(keep).intersection(terms))
    chosen: set[str] = set()
    for term in held:
        if len(chosen) >= _LEXICAL_MIN_TERMS and spent + frequencies[term] > _LEXICAL_POSTING_BUDGET:
            break
        chosen.add(term)
        spent += frequencies[term]
    return tuple(term for term in terms if term in chosen or term in keep or frequencies.get(term, 0) <= 1)


def _posting_windows(conn, terms: tuple[str, ...]) -> dict[str, int]:
    """Bound per-term ranges and share the aggregate budget after funding rare lists in full."""
    if len(terms) == 1:
        return {terms[0]: _LEXICAL_POSTING_WINDOW}
    counts = lexical_index.document_frequency(conn, terms, limit=_LEXICAL_POSTING_WINDOW + 1)
    windows = {}
    # Leave room for at least one ordinary posting window even when term selection has a smaller budget.
    remaining = max(_LEXICAL_POSTING_BUDGET, _LEXICAL_POSTING_WINDOW)
    rare_first = sorted(counts.items(), key=lambda item: item[1])
    for lists_left, (term, count) in zip(range(len(counts), 0, -1), rare_first, strict=True):
        size = min(count, _LEXICAL_POSTING_WINDOW, remaining // lists_left)
        remaining -= size
        if size < count:
            windows[term] = size
    return windows


def _posting_source(terms: tuple[str, ...], windows: dict[str, int]) -> tuple[str, tuple[object, ...]]:
    """Build an index range per bounded term and one shared scan for the remaining terms."""
    statements = []
    params: list[object] = []
    full = tuple(term for term in terms if term not in windows)
    if full:
        statements.append(
            "SELECT t.term,p.source_id FROM lexical_terms t CROSS JOIN lexical_postings p ON p.term_id=t.term_id "
            f"WHERE t.term IN ({_marks(full)})"
        )
        params.extend(full)
    for term, size in windows.items():
        # Equality on the leading key lets SQLite walk (term_id, source_id) backwards without a sort.
        statements.append(
            "SELECT ? AS term,source_id FROM (SELECT source_id FROM lexical_postings "
            "WHERE term_id=(SELECT term_id FROM lexical_terms WHERE term=?) ORDER BY source_id DESC LIMIT ?)"
        )
        params.extend((term, term, size))
    return " UNION ALL ".join(statements), tuple(params)


def _held_terms(tx, source_ids: list[int], terms: tuple[str, ...]) -> dict[int, set[str]]:
    """Which of ``terms`` each of these sources holds, in one look-up of the ``(source_id, term_id)`` index."""
    rows = (
        tx._check()
        .execute(
            f"SELECT p.source_id,t.term FROM lexical_postings p JOIN lexical_terms t ON t.term_id=p.term_id "
            f"WHERE p.source_id IN ({_marks(tuple(source_ids))}) AND t.term IN ({_marks(terms)})",
            (*source_ids, *terms),
        )
        .fetchall()
    )
    held: dict[int, set[str]] = {}
    for source_id, term in rows:
        held.setdefault(source_id, set()).add(term)
    return held


def _common_term_ceiling(tx) -> int:
    """Document frequency at which a term is too common to separate anything."""
    corpus = tx.remembered(
        ("lexical_corpus_size",), lambda: int(tx._check().execute("SELECT COUNT(*) FROM source_events").fetchone()[0])
    )
    return max(_LEXICAL_DF_FLOOR, int(corpus * _LEXICAL_DF_FRACTION))


_SINGULAR_S_TOKENS = frozenset(
    {
        "always",
        "does",
        "goes",
        "news",
        "physics",
        "plus",
        "politics",
        "progress",
        "series",
        "species",
        "this",
        "thus",
    }
)
_NON_VERB_SUFFIX_TOKENS = frozenset(
    {
        "anything",
        "building",
        "evening",
        "everything",
        "feeling",
        "meaning",
        "meeting",
        "morning",
        "naked",
        "nothing",
        "sacred",
        "something",
        "united",
        "wedding",
        "wicked",
    }
)


def _english_term_inflections(term: str) -> tuple[str, ...]:
    """Generate conservative singular/plural or verb-stem variants for one ASCII query token."""
    if len(term) >= 5 and term.endswith("ies"):
        return (f"{term[:-3]}y", term[:-1])
    if len(term) >= 5 and term.endswith("es"):
        variants = [term[:-1]] if len(term[:-1]) >= 4 else []
        stem2 = term[:-2]
        if len(stem2) >= 4 and stem2.endswith(("s", "x", "z", "ch", "sh", "o")):
            variants.insert(0, stem2)
        return tuple(variants)
    if term.endswith("s") and not term.endswith(("ss", "us", "is")) and term not in _SINGULAR_S_TOKENS:
        return (term[:-1],)
    if len(term) >= 6 and term.endswith("ed") and term not in _NON_VERB_SUFFIX_TOKENS:
        root = term[:-2]
        return (root, f"{root}ing", term[:-1]) if len(root) >= 4 else ()
    if len(term) >= 7 and term.endswith("ing") and term not in _NON_VERB_SUFFIX_TOKENS:
        root = term[:-3]
        return (root, f"{root}ed", f"{root}e") if len(root) >= 4 else ()
    if term in _SINGULAR_S_TOKENS:
        return ()
    if term.endswith(("s", "x", "z", "ch", "sh")):
        return (f"{term}es",)
    return (f"{term[:-1]}ies",) if (term.endswith("y") and term[-2] not in "aeiou") else (f"{term}s",)


def _english_inflection_expansions(terms: tuple[str, ...], identifiers: tuple[str, ...]) -> dict[str, str]:
    """Generate candidate English plural/singular and verb-form variants credited to their query term.

    Every variant is subsequently filtered by ``_discriminating_synonyms`` so non-words (df == 0)
    and overly frequent words (df >= ceiling) incur zero posting scans.
    """
    existing = set(terms)
    blocked = set(identifiers)
    expansions: dict[str, str] = {}
    for term in terms:
        if term in blocked or not (term.isascii() and term.isalpha() and len(term) >= 4):
            continue
        for variant in _english_term_inflections(term):
            if len(variant) >= 3 and variant not in existing and variant not in blocked:
                expansions.setdefault(variant, term)
    return expansions


def _discriminating_synonyms(tx, synonyms: dict[str, str], terms: tuple[str, ...]) -> dict[str, str]:
    """The synonym terms worth searching, each still mapped to the query term it stands in for.

    A synonym term goes when the query term it stands in for was pruned, and it
    is held to the same document-frequency bar without the query terms'
    fallback: one too common to separate anything is not searched, and neither
    is one the index has never seen, which could not match.
    """
    live = {term: original for term, original in synonyms.items() if original in terms}
    if not live:
        return {}
    conn = tx._check()
    ceiling = tx.remembered(("lexical_common_ceiling",), lambda: _common_term_ceiling(tx))
    frequencies = lexical_index.document_frequency(conn, live, limit=ceiling)
    if not frequencies:
        return {}
    return {term: original for term, original in live.items() if 0 < frequencies.get(term, 0) < ceiling}


def _spelling_heads(column: str, order: str) -> str:
    """Give each visible spelling a first row before repetitions fill the channel limit."""
    return f"({column} IS NOT NULL AND ROW_NUMBER() OVER (PARTITION BY {column} ORDER BY {order})=1) DESC,"


def _identifier_order(identifiers, codes, variants) -> tuple[str, tuple[str, ...], str]:
    """Rank literals first, keeping a witness for each spelling even in a crowded index."""
    rank = f"{_LEXICAL_RANK} DESC,e.occurred_at DESC,e.event_id,e.source_revision DESC"
    if not identifiers:
        return "", (), rank
    probes = (*identifiers, *variants)
    params = probes
    score = f"p.term IN ({_marks(probes)})"
    order = "m.identified DESC,"
    if variants:
        originals = tuple(dict.fromkeys(variants.values()))
        params = (*originals, *params)
        score = f"CASE WHEN p.term IN ({_marks(originals)}) THEN 2 ELSE {score} END"
    fields = f",MAX({score}) AS identified"
    forms = (*codes, *variants)
    if len(forms) > 1:
        fields += f",MAX(CASE WHEN p.term IN ({_marks(forms)}) THEN p.term END) AS spelling"
        params = (*params, *forms)
        order += _spelling_heads("m.spelling", rank)
    return fields, params, order + rank


def _claim_visibility(context: SearchContext) -> tuple[str, tuple]:
    """The fact prefilter's audience and policy, shared by every indexed intersection."""
    trusted = context.trusted_context
    scopes = tuple(sorted(trusted.allowed_scope_ids))
    automatic = "AND c.suppressed=0" if context.mode == "auto" else ""
    automatic_block = "OR b.suppressed=1" if context.mode == "auto" else ""
    held = held_roots_sql("SELECT c.claim_id,'claim',c.claim_id")
    return (
        f"""c.scope_id IN ({_marks(scopes)}) AND c.read_blocked=0 {automatic} AND c.kind!='alias'
            AND (c.project_id IS NULL OR c.project_id=?) AND (c.branch_id IS NULL OR c.branch_id=?)
            AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='claim'
                AND b.object_ref=c.claim_id AND (b.read_blocked=1 {automatic_block}))
            AND NOT EXISTS(SELECT 1 FROM restored_absence_blocks a
                WHERE a.object_kind='claim' AND a.object_ref=c.claim_id)
            AND NOT EXISTS({held})""",
        (*scopes, trusted.project_id, trusted.branch_id),
    )


def _claim_term_counts(conn, needles: tuple[str, ...]) -> tuple[list[tuple[int, int]], dict[int, str]]:
    """Posting sizes for choosing an intersection driver, never for pruning or ranking.

    A lone common term needs no full count. Several capped terms are measured
    exactly so a shared word cannot hide a much cheaper intersection driver.
    """
    rows = conn.execute(
        f"SELECT t.term_id,(SELECT COUNT(*) FROM (SELECT 1 FROM claim_lexical_postings p "
        f"WHERE p.term_id=t.term_id LIMIT 1024)) AS n,t.term "
        f"FROM lexical_terms t WHERE t.term IN ({_marks(needles)})",
        needles,
    ).fetchall()
    counts = {int(row[0]): int(row[1]) for row in rows if row[1]}
    capped = tuple(term for term, count in counts.items() if count == 1024)
    if 1 < len(capped) and len(counts) <= 4:
        counts.update(
            (int(row[0]), int(row[1]))
            for row in conn.execute(
                f"SELECT term_id,COUNT(*) FROM claim_lexical_postings "
                f"WHERE term_id IN ({_marks(capped)}) GROUP BY term_id",
                capped,
            )
        )
    return sorted(counts.items()), {int(row[0]): row[2] for row in rows if row[1]}


def _claim_coverage(terms: tuple[int, ...], ref: str) -> str:
    """Subject coverage from the posting reverse index, for a bounded candidate probe."""
    return (
        "(SELECT COUNT(*)*1.0/MAX(q.subject_terms) FROM claim_lexical_postings q "
        f"WHERE q.claim_id={ref} AND q.subject_terms>0 AND q.term_id IN ({','.join(map(str, terms))}))"
    )


def _subject_claim_rows(tx, context, terms, *, simple: bool) -> list:
    """Probe subject postings; only certified heads can use current-head coverage."""
    if not terms:
        return []
    visibility, parameters = _claim_visibility(context)
    ids = ",".join(map(str, terms))
    coverage = "HAVING COUNT(*)*2>=MAX(p.subject_terms)" if simple else ""
    return (
        tx._check()
        .execute(
            f"""WITH subjects AS MATERIALIZED (
            SELECT p.claim_id FROM claim_lexical_postings p INDEXED BY claim_lexical_subject
            WHERE p.term_id IN ({ids}) AND p.subject_terms>0 GROUP BY p.claim_id
            {coverage})
            SELECT c.claim_id,(SELECT COUNT(*) FROM claim_lexical_postings q
                WHERE q.claim_id=c.claim_id AND q.term_id IN ({ids})) AS hits
            FROM subjects s CROSS JOIN claim_lexical_heads h ON h.claim_id=s.claim_id
            CROSS JOIN claims c ON c.claim_id=s.claim_id
            WHERE {visibility} AND h.is_simple={int(simple)} ORDER BY hits DESC,c.claim_id""",
            parameters,
        )
        .fetchall()
    )


def _complex_claim_rows(tx, context, needles) -> list:
    """Nominate only facts whose selected subject can overlap, across all versions.

    The union never certifies a score: temporal selection, conditions and state
    still use complete versions. Only unprojected direct truth edits bypass it.
    """
    visibility, parameters = _claim_visibility(context)
    return (
        tx._check()
        .execute(
            f"""WITH nominated AS MATERIALIZED (
            SELECT p.claim_id FROM lexical_terms t
            CROSS JOIN claim_version_postings p INDEXED BY claim_version_subject ON p.term_id=t.term_id
            WHERE t.term IN ({_marks(needles)}) AND p.subject_term=1
            UNION SELECT claim_id FROM claim_lexical_dirty)
        SELECT c.claim_id,(SELECT COUNT(*) FROM claim_lexical_postings q
            JOIN lexical_terms qt ON qt.term_id=q.term_id
            WHERE q.claim_id=c.claim_id AND qt.term IN ({_marks(needles)})) AS hits FROM nominated n
        CROSS JOIN claims c ON c.claim_id=n.claim_id
        LEFT JOIN claim_lexical_heads h ON h.claim_id=c.claim_id
        WHERE {visibility} AND (coalesce(h.is_simple,0)=0
            OR EXISTS(SELECT 1 FROM claim_lexical_dirty d WHERE d.claim_id=c.claim_id))""",
            (*needles, *needles, *parameters),
        )
        .fetchall()
    )


def _simple_claim_subset(tx, context, terms, subset, selected, limit) -> list:
    """A final-rank prefix of one posting intersection, after all audience checks."""
    ordered = sorted(subset, key=lambda term: term[1])
    probes = " ".join(
        f"CROSS JOIN claim_lexical_postings k{i} ON k{i}.term_id=? AND k{i}.claim_id=p.claim_id"
        for i, _ in enumerate(ordered[1:])
    )
    visibility, parameters = _claim_visibility(context)
    excluded = f"AND p.claim_id NOT IN ({_marks(selected)})" if selected else ""
    return (
        tx._check()
        .execute(
            f"""SELECT p.claim_id,h.recorded,{_claim_coverage(terms, "p.claim_id")} AS covered
            FROM claim_lexical_postings p {probes}
            CROSS JOIN claim_lexical_heads h ON h.claim_id=p.claim_id
            CROSS JOIN claims c ON c.claim_id=p.claim_id
            WHERE p.term_id=? AND h.is_simple=1 AND covered>=0.5 AND {visibility} {excluded}
            ORDER BY covered DESC,h.recorded DESC,p.claim_id DESC LIMIT ?""",
            (*(term for term, _ in ordered[1:]), ordered[0][0], *parameters, *selected, limit),
        )
        .fetchall()
    )


def _claim_spelling_scores(names: dict[int, str], variants: dict[str, str]) -> tuple[str, str, str] | None:
    """Give each query name one vote and keep literal hits ahead of alternatives.

    Only integer posting ids enter these expressions. A one-to-one probe still uses the bounded
    intersection plan if no competing forms or other topics can displace a literal.
    """
    if not variants or len(names) < 2:
        return None
    groups: dict[str, list[int]] = {}
    originals = set(variants.values())
    literal = [str(key) for key, name in names.items() if name in originals]
    for key, name in names.items():
        groups.setdefault(variants.get(name, name), []).append(key)
    aliases = [f"WHEN {other} THEN {ids[0]}" for ids in groups.values() for other in ids[1:]]
    if not aliases and (not literal or len(literal) == len(names)):
        return None
    hits = f"COUNT(DISTINCT CASE term_id {' '.join(aliases)} ELSE term_id END)" if aliases else "COUNT(*)"
    exact = f"MAX(term_id IN ({','.join(literal)}))" if literal else "0"
    forms = [str(key) for key, name in names.items() if name in originals or name in variants]
    spelling = f"MAX(CASE WHEN term_id IN ({','.join(forms)}) THEN term_id END)" if len(forms) > 1 else "NULL"
    return hits, exact, spelling


def _simple_claim_rows(tx, context, present, needed, limit, scores) -> list:
    """Exact top active heads, merging equal-hit prefixes by the final score's tie keys.

    Subject coverage is between one half and one. A whole extra body hit always
    wins over that interval, so descending hit levels need no lower-level scan
    after the result limit is full. No certificate is used for a version that
    could have conditions, another revision or temporal selection.
    """
    terms = tuple(term for term, _ in present)
    if not tx._check().execute("SELECT 1 FROM claim_lexical_heads WHERE is_simple=1 LIMIT 1").fetchone():
        return []
    if scores or len(present) > 4:
        visibility, parameters = _claim_visibility(context)
        ids = ",".join(map(str, terms))
        hits_sql, literal_sql, spelling = scores or ("COUNT(*)", "0", "NULL")
        rank = "hits+covered DESC,recorded DESC,claim_id DESC"
        heads = _spelling_heads("spelling", rank) if spelling != "NULL" else ""
        return (
            tx._check()
            .execute(
                f"""WITH hits AS MATERIALIZED (
                SELECT claim_id,{hits_sql} AS hits,{literal_sql} AS literal,{spelling} AS spelling
                FROM claim_lexical_postings WHERE term_id IN ({ids}) GROUP BY claim_id),
                eligible AS (
                SELECT c.claim_id,p.hits,p.literal,p.spelling,h.recorded,
                       {_claim_coverage(terms, "c.claim_id")} AS covered
                FROM hits p CROSS JOIN claim_lexical_heads h ON h.claim_id=p.claim_id
                CROSS JOIN claims c ON c.claim_id=p.claim_id
                WHERE h.is_simple=1 AND p.hits>=? AND covered>=0.5 AND {visibility})
                SELECT claim_id,hits,covered FROM eligible ORDER BY literal DESC,{heads}{rank} LIMIT ?""",
                (needed, *parameters, limit),
            )
            .fetchall()
        )
    selected: dict[str, dict] = {}
    for hits in range(len(present), needed - 1, -1):
        remaining = limit - len(selected)
        level = {}
        for subset in combinations(present, hits):
            for row in _simple_claim_subset(tx, context, terms, subset, selected, remaining):
                level[row["claim_id"]] = dict(row, hits=hits)
        ranked = sorted(
            level.values(), key=lambda row: (row["covered"], row["recorded"], row["claim_id"]), reverse=True
        )
        selected.update((row["claim_id"], row) for row in ranked[:remaining])
        if len(selected) == limit:
            break
    return list(selected.values())


def _speaker_principal_ref(context: SearchContext) -> str | None:
    """Verified human speaker principal identifier for direct personal preference matching."""
    principal = context.trusted_context.source_principal
    if (
        principal is not None
        and principal.kind == "human"
        and principal.resolution == "verified"
        and principal.principal_ref
    ):
        return principal.principal_ref
    return None


def _speaker_preference_rows(tx, context: SearchContext, terms: tuple[int, ...], limit: int) -> list:
    """Match active/proposed preference or constraint claims owned directly by the verified speaker."""
    speaker_ref = _speaker_principal_ref(context)
    if speaker_ref is None or not terms:
        return []
    visibility, parameters = _claim_visibility(context)
    ids = ",".join(map(str, terms))
    cap = max(limit, 16) if limit > 0 else 64
    return (
        tx._check()
        .execute(
            f"""SELECT c.claim_id, COUNT(DISTINCT p.term_id) AS hits
            FROM claims c CROSS JOIN claim_lexical_postings p ON p.claim_id=c.claim_id
            WHERE {visibility} AND c.kind IN ('preference','constraint')
              AND c.subject=? AND p.term_id IN ({ids})
            GROUP BY c.claim_id ORDER BY hits DESC, c.claim_id LIMIT ?""",
            (*parameters, speaker_ref, cap),
        )
        .fetchall()
    )


def _claim_rows(tx, context: SearchContext, needles: tuple[str, ...], limit: int = -1) -> list:
    """Complete undecidable candidates plus an exact final-rank prefix of certified heads.

    The certificate is atomically projected and conservatively invalidated by
    SQLite truth edits. It only permits pruning heads whose final score is
    completely known; every other version still uses the ordinary selector.
    """
    # Spellings expand the index probe without adding requirements to the original question.
    needed = 1 if len(needles) == 1 else 2
    variants = identifier_variants(needles)
    needles = (*needles, *variants)
    present, names = _claim_term_counts(tx._check(), needles)
    terms = tuple(term for term, _ in present)
    rows = _complex_claim_rows(tx, context, needles)
    if present and context.mode != "as_of":
        rows.extend(
            _subject_claim_rows(tx, context, terms, simple=True)
            if limit < 0
            else _simple_claim_rows(tx, context, present, needed, limit, _claim_spelling_scores(names, variants))
        )
    by_id = {row["claim_id"]: row for row in rows}
    for row in _speaker_preference_rows(tx, context, terms, limit):
        existing = by_id.get(row["claim_id"])
        if existing is None or int(row["hits"]) > int(existing["hits"]):
            by_id[row["claim_id"]] = row
    return sorted(by_id.values(), key=lambda row: (-row["hits"], row["claim_id"]))


def _claim_version_for(versions, context: SearchContext, instant: str):
    """The version of one claim that answers in this mode, as hydration would admit it."""
    if not versions:
        return None
    if context.mode == "as_of":
        return select_effective(versions, instant, as_of=True)
    effective = select_effective(versions, instant)
    if effective is not None:
        return effective
    if context.mode == "history":
        return max(versions, key=lambda version: version.revision)
    return select_proposal(versions, instant)


def _claim_answers(hits: int, covered: float, term_count: int, *, proposed: bool) -> bool:
    """Whether a claim's statement answers the query well enough to be offered.

    The query must name the claim's subject -- at least half of its terms -- and
    hit the statement beyond a single word; a one-term query can only name a
    subject outright.  An unpromoted proposal needs one hit more: it is offered
    as a lead, and a lead that shares two words is noise.
    """
    if covered < 0.5:
        return False
    needed = 1 if term_count == 1 else 2
    return hits >= needed + (1 if proposed else 0)


def _said_by(stamp: str | None, end: str) -> bool:
    """Whether a stored time is at or before ``end`` (both ``canonical_time``); a time that cannot be read is not."""
    try:
        moment = canonical_time(stamp) if stamp else None
    except ContractError:
        return False
    return moment is not None and moment <= end


@dataclass(frozen=True)
class CollectionPage:
    items: tuple[RetrievedObject, ...]
    next_cursor: PageCursor | None
    coverage: str
    memory_epoch: int
    gaps: tuple[str, ...] = ()


#: How long after a person's message its turn's replies may come, and how many are followed.
TURN_REPLY_SECONDS = 1800
TURN_REPLY_LIMIT = 3
#: How long after a person's message a further message of theirs, sent before the agent's first reply, still joins
#: its turn (``RetrievalStorage._turn``).  The person adds to what they asked while the agent works, and the reply
#: answers both: of one person's 1,242 messages over two weeks, 141 had such a follow-up before a reply, 70 of them
#: inside the same host turn, and without this their turns would read empty, so a question asked again would never
#: reach what it was told.  Nine in ten such follow-ups came within ten minutes; a later one may open a turn of its
#: own.
TURN_FOLLOWUP_SECONDS = 600
#: Rows of one named day (and entries) the scoped channel reads before it chooses (``RetrievalStorage.scoped``), in time
#: order, one statement a day.  A shared store's busiest day was 861 messages of every entry, 542 of one: a day cut
#: short loses its evening, so the bound sits well above that.
_SCOPED_SCAN_ROWS = 2000
#: Characters of a scoped message an automatic packet (4,096 units, six items) can still deliver beside others.
_SCOPED_ITEM_CHARS = 600
#: Characters up to which a message is read for whether it says anything of its day (``recall_scope.says_something``):
#: "继续", "好的，继续吧", "OK 继续执行" and "按你说的做" do not, and on a day of long prompts they would fill the
#: packet.
_SCOPED_SHORT_CHARS = 20


def _shares(counts: list[int], limit: int) -> list[int]:
    """``limit`` slots split evenly between days holding ``counts`` messages, a day with fewer handing the rest on."""
    shares = [0] * len(counts)
    left = limit
    open_days = [index for index, count in enumerate(counts) if count]
    while left > 0 and open_days:
        each = max(1, left // len(open_days))
        for index in list(open_days):
            given = min(each, counts[index] - shares[index], left)
            shares[index] += given
            left -= given
            if shares[index] >= counts[index]:
                open_days.remove(index)
            if left <= 0:
                break
    return shares


def _coarse_to_fine(items: list) -> list:
    """``items``, in time order, reordered so that any first part of them spreads across all of them: the first, the
    middle, the quarters, the eighths (the positions' bits read backwards).  Offered in time order, a packet of six
    would take a day's morning and leave its afternoon out."""
    bits = max(1, (len(items) - 1).bit_length())
    return [items[index] for index in sorted(range(len(items)), key=lambda index: int(f"{index:0{bits}b}"[::-1], 2))]


def _scoped_day_selection(days, limit):
    """Distribute candidate slots across days, spreading each day's retained messages."""
    picks = []
    for tiers, share in zip(days, _shares([sum(map(len, tiers)) for tiers in days], limit), strict=True):
        day = []
        for tier in tiers:
            room = share - len(day)
            if room <= 0:
                break
            step = max(1.0, len(tier) / room)
            day.extend(_coarse_to_fine([tier[int(position * step)] for position in range(min(room, len(tier)))]))
        picks.append(day)
    return [day[turn] for turn in range(max(map(len, picks), default=0)) for day in picks if turn < len(day)]


class RetrievalStorage(RetrievalHydration):
    """Typed read boundary used by one ``RetrievalPipeline`` instance."""

    def __init__(self, *, clock=None):
        self.clock = clock if clock is not None else time

    def _remaining(self, context: SearchContext) -> float:
        return context.deadline - self.clock.monotonic()

    def embedded_replies(self, tx, candidates, *, searched_scopes: set[str]) -> frozenset[tuple[str, str, int]]:
        """The keys of embedded non-owner event ``candidates`` the completed vector search passed over.

        Owner messages stay exempt so multi-turn aggregation and preference statements remain reachable via lexical
        search; expired vectors are never treated as live embeddings.
        """
        wanted = [[candidate.ref, candidate.revision] for candidate in candidates if candidate.kind == "event"]
        if not wanted or not searched_scopes:
            return frozenset()
        rows = tx._check().execute(
            "SELECT i.subject_ref,i.subject_revision FROM json_each(?) w CROSS JOIN work_items i "
            "ON i.work_type='embed' AND i.subject_ref=json_extract(w.value,'$[0]') "
            "AND i.subject_revision=json_extract(w.value,'$[1]') "
            "JOIN source_events e ON e.event_id=i.subject_ref AND e.source_revision=i.subject_revision "
            f"WHERE +i.state='done' AND e.role!='user' AND e.scope_id IN ({_marks(searched_scopes)}) "
            "AND NOT EXISTS (SELECT 1 FROM expired_vectors x "
            "WHERE x.source_ref=i.subject_ref AND x.source_revision=i.subject_revision)",
            (json.dumps(wanted), *sorted(searched_scopes)),
        )
        return frozenset(("event", ref, revision) for ref, revision in rows)

    def consolidated_ungrounded_event(
        self,
        tx,
        candidate: CandidateRef,
        context: SearchContext,
        *,
        query_anchored: bool = True,
        corpus_size: int = 0,
    ) -> bool:
        """Whether a raw event has already completed consolidation without warranting ambient re-injection.

        Fresh, deferred, or failed-consolidation conversational events stay eligible so unprocessed turns remain
        reachable. Once settled, machine/host telemetry that produced no durable object (or any cross-session
        settled machine telemetry on a mature store), ungrounded cross-session assistant chatter under an unanchored
        prompt, and bare cross-session user questions that grounded no durable object are excluded from automatic
        injection; owner declarative statements stay eligible.
        """
        if candidate.kind != "event" or (src := tx.source(candidate.ref, candidate.revision)) is None:
            return False
        origin = str(src.event.get("origin") or "")
        role = str(src.event.get("role") or "")
        same_session = src.session_id == context.trusted_context.session_id
        machine_row = source_origin(src) in {
            "tool_observation",
            "host_generated",
            "origin_unknown",
            "memory_reinjection",
        } or role in {"tool", "system", "unknown"}
        content_text = str(src.event.get("content") or "")
        q_codes = code_identifiers(context.query)
        if q_codes and q_codes.issubset(code_identifiers(content_text)) and (not machine_row or len(q_codes) >= 2):
            return False
        conversational_candidate = (
            corpus_size >= MATURE_CORPUS_SIZE
            and not same_session
            and ((role != "user" and not query_anchored) or (role == "user" and asks_without_answering(content_text)))
        )
        if not (machine_row or conversational_candidate):
            return False
        conn = tx._check()
        adm_row = conn.execute(
            "SELECT json_extract(extra_json,'$._scope_recall_admission.disposition') "
            "FROM source_events WHERE event_id=? AND source_revision=?",
            (candidate.ref, candidate.revision),
        ).fetchone()
        deferred = adm_row is not None and adm_row[0] == "deferred"
        work = dict(
            conn.execute(
                "SELECT work_type, state FROM work_items WHERE work_type IN ('consolidate','embed') "
                "AND subject_ref=? AND subject_revision=?",
                (candidate.ref, candidate.revision),
            ).fetchall()
        )
        states = set(work.values())
        in_flight = deferred or bool(states.intersection({"pending", "leased"}))
        same_session_source_only = same_session and not states and origin != "imported"
        failed_unanchored = not machine_row and work.get("consolidate") == "failed" and query_anchored
        if in_flight or same_session_source_only or failed_unanchored:
            return False
        if machine_row and corpus_size >= MATURE_CORPUS_SIZE:
            return True
        grounded = (
            conn.execute(
                "SELECT 1 FROM evidence_links WHERE source_ref=? AND source_revision=? "
                "AND object_kind IN ('claim','reference','artifact') LIMIT 1",
                (candidate.ref, candidate.revision),
            ).fetchone()
            is not None
        )
        return not grounded

    def epoch(self, tx) -> int:
        return tx.memory_epoch()

    def retracted_since(self, tx, context: SearchContext, since: int) -> bool:
        """Whether a deletion or suppression in this recall's scopes was recorded after epoch ``since``."""
        return retraction_after(tx._check(), context.trusted_context.allowed_scope_ids, since)

    # -- candidate channels ---------------------------------------------------

    def lexical(
        self,
        tx,
        context: SearchContext,
        *,
        limit: int,
        within: tuple[tuple[str, str], ...] = (),
        among: frozenset[str] | None = None,
    ) -> tuple[CandidateRef, ...]:
        """Sources ranked by query hits, discounting unusually large encoded bodies.

        Bodies within the byte allowance retain their hit-count and recency order. Each further byte step increases
        the divisor by one. Multibyte text reaches that allowance in fewer characters; distinct query hits, including
        CJK bigrams, remain the admission signal.

        ``within`` restricts sources to its UTC ``[start, end)`` windows. ``among`` keeps only the named terms of the
        ordinary lexical search, so dated lookups group no additional postings.
        """
        terms = (compact_topic_terms(context.query) if context.mode == "auto" and not within else ()) or (
            meaningful_query_terms(context.query)
        )
        if not terms:
            return ()
        # Hydration admits only content naming one of the query's hard
        # identifiers (``identifiers_compatible``).  A term naming one is never
        # pruned as common, and rows holding one rank first: otherwise sources
        # sharing more generic terms fill the pool and the admissible source is
        # never hydrated.
        requested = hard_identifiers(context.query) | compound_code_identifiers(context.query)
        hard_id_terms = tuple(
            term for term in terms if requested.intersection(hard_identifiers(term)) or term in requested
        )
        identifiers = hard_id_terms
        mature_anchors = _mature_primary_anchors(tx, context.query, terms)
        if mature_anchors:
            identifiers = tuple(dict.fromkeys((*identifiers, *mature_anchors)))
        # A named day or historical search must be able to find old postings outside the recent window.
        windowed = not within and context.mode not in {"history", "as_of"}
        terms, cut = _searched_terms(tx, terms, keep=identifiers, query=context.query, exact_common_counts=not windowed)
        if among is not None:
            terms, cut, identifiers, hard_id_terms = (
                tuple(term for term in group if term in among) for group in (terms, cut, identifiers, hard_id_terms)
            )
            if not terms:
                return ()
        # A synonym or English morphological variant matches as the query term it stands in for,
        # so hits and matched terms still count the query's own terms, once each.
        raw_synonyms = synonym_expansions(context.query)
        for variant, original in _english_inflection_expansions(terms, hard_id_terms).items():
            raw_synonyms.setdefault(variant, original)
        synonyms = _discriminating_synonyms(tx, raw_synonyms, terms)
        # Alternatives can nominate a record. Only eligible evidence can resolve an ambiguous spelling.
        spellings = identifier_variants(hard_id_terms)
        synonyms.update(spellings)
        searched = (*terms, *synonyms)
        conn = tx._check()
        windows = _posting_windows(conn, searched) if windowed else {}
        credit = f"CASE p.term {' '.join('WHEN ? THEN ?' for _ in synonyms)} ELSE p.term END" if synonyms else "p.term"
        credits = tuple(value for pair in synonyms.items() for value in pair)
        scopes = tuple(sorted(context.trusted_context.allowed_scope_ids))
        scope_marks = _marks(scopes)
        identified, identifier_params, identifier_order = _identifier_order(identifiers, hard_id_terms, spellings)
        current = "" if context.mode in {"history", "as_of"} else f"AND NOT EXISTS ({_NEWER_SOURCE})"
        automatic = "AND e.suppressed=0" if context.mode == "auto" else ""
        automatic_block = "OR b.suppressed=1" if context.mode == "auto" else ""
        as_of = ""
        params: list[object] = [
            *scopes,
            context.trusted_context.project_id,
            context.trusted_context.branch_id,
        ]
        if context.as_of is not None:
            as_of = " AND (e.occurred_at IS NULL OR e.occurred_at<=?)"
            params.append(context.as_of)
        said = " AND (" + " OR ".join("(e.occurred_at>=? AND e.occurred_at<?)" for _ in within) + ")" if within else ""
        params.extend(bound for window in within for bound in window)

        def run_lexical(active_windows: dict[str, int]):
            postings, posting_params = _posting_source(searched, active_windows)
            return conn.execute(
                f"""WITH matched AS MATERIALIZED (
                        SELECT p.source_id,COUNT(DISTINCT {credit}) AS hits,
                               GROUP_CONCAT(DISTINCT hex({credit})) AS matched_term_hexes{identified}
                        FROM ({postings}) p GROUP BY p.source_id
                    ) SELECT e.event_id,e.source_revision,e.source_id,m.hits,m.matched_term_hexes
                    FROM matched m CROSS JOIN source_events e ON e.source_id=m.source_id
                    WHERE +e.scope_id IN ({scope_marks})
                      AND e.read_blocked=0 {automatic} AND (e.project_id IS NULL OR e.project_id=?)
                      AND (e.branch_id IS NULL OR e.branch_id=?)
                      AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='event'
                          AND b.object_ref=e.event_id AND (b.read_blocked=1 {automatic_block}))
                      {current}{as_of}{said}
                    ORDER BY CASE
                        WHEN e.role='tool' AND (
                            e.origin='memory_reinjection'
                            OR (e.origin='imported' AND e.source_original_origin='memory_reinjection')
                        ) THEN 1 ELSE 0
                    END,
                    {identifier_order}
                    LIMIT ?""",
                (*credits, *credits, *identifier_params, *posting_params, *params, limit),
            ).fetchall()

        rows = run_lexical(windows)
        if not rows and windows:
            # Another partition's burst can fill the recent posting slice; fall back under the caller's SQL cutoff.
            windows = {}
            rows = run_lexical(windows)
        # A row found through one list can also hold terms whose lists were cut or windowed.
        verify = tuple(dict.fromkeys((*cut, *windows))) if len(searched) > 1 else cut
        held = _held_terms(tx, [row["source_id"] for row in rows], verify) if verify and rows else {}
        candidates = []
        for index, row in enumerate(rows, 1):
            matched = {bytes.fromhex(encoded).decode("utf-8") for encoded in row["matched_term_hexes"].split(",")}
            matched.update(synonyms.get(term, term) for term in held.get(row["source_id"], ()))
            candidates.append(
                CandidateRef(
                    "event",
                    row["event_id"],
                    row["source_revision"],
                    "lexical",
                    rank=index,
                    lexical_score=float(len(matched)),
                    matched_query_terms=tuple(sorted(matched)),
                )
            )
        return tuple(candidates)

    def dated(self, tx, context: SearchContext, *, limit: int) -> tuple[CandidateRef, ...]:
        """Sources said within the time the question names (``context.time``) that hold enough of what else it asks
        (``shares_enough``): the lexical statement for the question, on the words of what else it asks alone, kept to
        that time.  It searches none of the terms the plain statement leaves out, so it groups no posting that one
        would not. Its windows filter sources before candidate ordering and truncation.

        Weighed against the whole question, a note said on the day asked about is short of the words that name the
        day, which it never repeats ("September", "11"), and below the notes on its subject that hold more words; on
        a long-lived store the newest of those fill the lexical pool before it.
        """
        named = context.time
        # A question about what was said on its day is read in that day already (``scoped``).
        if named is None or context.scope is not None or limit <= 0:
            return ()
        terms = frozenset(meaningful_query_terms(named.rest))
        if not terms:
            return ()
        found = self.lexical(tx, context, limit=limit, within=named.windows, among=terms)
        held = [
            candidate
            for candidate in found
            if shares_enough(len(terms.intersection(candidate.matched_query_terms or ())), len(terms))
        ]
        return tuple(replace(candidate, source="dated", rank=index) for index, candidate in enumerate(held, 1))

    def dated_window(self, tx, context: SearchContext, *, limit: int) -> tuple[CandidateRef, ...]:
        """Return substantive direct user turns inside a single narrow named time window (<= 5 days).

        Used only when lexical search inside the named window finds nothing and an active semantic gatekeeper
        will judge relevance, covering paraphrases such as 'sports event two weeks ago' vs 'soccer tournament'.
        """
        named = context.time
        if named is None or context.scope is not None or limit <= 0 or len(named.windows) != 1:
            return ()
        start, end = named.windows[0]
        try:
            span = datetime.fromisoformat(end.replace("Z", "+00:00")) - datetime.fromisoformat(
                start.replace("Z", "+00:00")
            )
        except ValueError:
            return ()
        if span <= timedelta(0) or span > timedelta(days=5):
            return ()
        trusted = context.trusted_context
        scopes = tuple(sorted(trusted.allowed_scope_ids))
        current = "" if context.mode in {"history", "as_of"} else f"AND NOT EXISTS ({_NEWER_SOURCE})"
        as_of = "AND e.occurred_at<=?" if context.as_of is not None else ""
        excluded = set(context.current_source_refs)
        rows = (
            tx._check()
            .execute(
                f"""SELECT e.event_id,e.source_revision,
                           CASE WHEN length(e.content)<=? THEN e.content END AS short
                    FROM source_events e
                    WHERE e.scope_id IN ({_marks(scopes)}) AND e.occurred_at>=? AND e.occurred_at<?
                      AND e.role='user'
                      AND (e.origin='human_direct' OR (e.origin='imported'
                           AND e.import_provenance_sha256 IS NOT NULL
                           AND e.source_original_origin='human_direct'))
                      AND e.read_blocked=0 AND e.suppressed=0
                      AND (e.project_id IS NULL OR e.project_id=?) AND (e.branch_id IS NULL OR e.branch_id=?)
                      AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='event'
                          AND b.object_ref=e.event_id AND (b.read_blocked=1 OR b.suppressed=1))
                      {current} {as_of}
                    ORDER BY e.occurred_at DESC,e.rowid DESC LIMIT ?""",
                (
                    _SCOPED_SHORT_CHARS,
                    *scopes,
                    start,
                    end,
                    trusted.project_id,
                    trusted.branch_id,
                    *((context.as_of,) if as_of else ()),
                    max(limit * 4, 32),
                ),
            )
            .fetchall()
        )
        kept = [
            row
            for row in rows
            if source_key(row["event_id"], row["source_revision"]) not in excluded
            and (row["short"] is None or says_something(row["short"]))
        ]
        return tuple(
            CandidateRef("event", row["event_id"], row["source_revision"], "dated", rank=index)
            for index, row in enumerate(kept[:limit], 1)
        )

    def claims(self, tx, context: SearchContext, *, limit: int) -> tuple[CandidateRef, ...]:
        """Claims whose own statement answers the query.

        The lexical, vector and recent channels all yield events, so without
        this a fact reaches recall only through relation expansion out of an
        event that was retrieved first.  In a benchmark, 19 of the 29 facts
        recall missed that way were never reached at all: newer talk about the
        same subject filled the lexical pool before the fact's own evidence.  A
        claim is short and structured, so it is matched on its statement, with
        its own rule (``_claim_answers``) instead of the event specificity bar.

        One candidate per claim: the version answering in this mode, chosen with
        the same selectors hydration applies, so a replaced value is never the
        one offered.
        """
        topic = compact_topic_terms(context.query) if context.mode == "auto" else ()
        terms = frozenset(topic or meaningful_query_terms(context.query))
        if not terms or limit <= 0:
            return ()
        speaker_ref = _speaker_principal_ref(context)
        needles = tuple(sorted(terms))
        spellings = identifier_variants(needles)
        lookup = terms.union(spellings)
        originals = frozenset(spellings.values())
        rows = _claim_rows(tx, context, needles, limit)
        instant = context.as_of or context.now
        scored = []
        prefetch = getattr(tx.claims, "prefetch_versions", None)
        if prefetch is not None:
            prefetch(row["claim_id"] for row in rows)
        for row in rows:
            # Scoring is Python work after the SQL statement. Its interrupt
            # handler cannot stop it, so return the already scored prefix.
            if self.clock.monotonic() >= context.deadline:
                break
            chosen = _claim_version_for(tx.claims.versions(row["claim_id"]), context, instant)
            if chosen is None or chosen.payload.get("kind") == "alias":
                continue
            try:
                statement = claim_embedding_text(chosen.payload)
            except ContractError:
                continue
            found = lookup.intersection(lexical_terms(statement))
            hits = frozenset(spellings.get(term, term) for term in found)
            proposed = chosen.state == "proposed"
            if (
                speaker_ref is not None
                and chosen.payload.get("subject") == speaker_ref
                and chosen.payload.get("kind") in {"preference", "constraint"}
            ):
                pred_terms = {
                    term for term in lexical_terms(str(chosen.payload.get("predicate") or "")) if len(term) > 1
                }
                covered = len(pred_terms & lookup) / len(pred_terms) if pred_terms else 0.0
                if len(hits) < 2 or not _claim_answers(len(hits), covered, len(terms), proposed=proposed):
                    continue
            else:
                subject = {term for term in lexical_terms(str(chosen.payload.get("subject") or "")) if len(term) > 1}
                covered = len(subject & lookup) / len(subject) if subject else 0.0
                if not _claim_answers(len(hits), covered, len(terms), proposed=proposed):
                    continue
            rank_key = (
                not originals.isdisjoint(found),
                not proposed,
                len(hits) + covered,
                canonical_time(chosen.recorded_from) or "",
                chosen.ref,
            )
            scored.append((rank_key, chosen, hits, found.intersection(spellings)))
        scored.sort(key=lambda entry: entry[0], reverse=True)
        if spellings and len(scored) > limit:
            # Complex versions compete with the certified heads after hydration. Keep the
            # same literal priority and one representative per alternative in that merge.
            first: dict[str, str] = {}
            for _, chosen, _, forms in scored:
                for form in forms:
                    first.setdefault(form, chosen.ref)
            heads = set(first.values())
            scored.sort(key=lambda entry: (entry[0][0], entry[1].ref in heads), reverse=True)
        return tuple(
            CandidateRef(
                "claim",
                chosen.ref,
                chosen.revision,
                "claim_lexical",
                rank=index,
                lexical_score=float(len(hits)),
                matched_query_terms=tuple(sorted(hits)),
            )
            for index, (_key, chosen, hits, _forms) in enumerate(scored[:limit], 1)
        )

    def exact(self, tx, context: SearchContext, *, limit: int) -> tuple[CandidateRef, ...]:
        seen: set[tuple[str, str, int]] = set()
        candidates: list[CandidateRef] = []
        for raw in (*context.focus_refs, *_EXACT_REF.findall(context.query)):
            try:
                identity, version = raw.rsplit("@", 1)
                revision = int(version)
            except (ValueError, AttributeError):
                continue
            kind = next((name for name in OBJECT_KINDS if identity.startswith(name + "-")), None)
            if kind is None or revision < 1 or (kind, identity, revision) in seen:
                continue
            seen.add((kind, identity, revision))
            candidates.append(
                CandidateRef(cast(ObjectKind, kind), identity, revision, "exact_ref", rank=len(candidates) + 1)
            )
            if len(candidates) >= limit:
                break
        return tuple(candidates)

    def scoped(self, tx, context: SearchContext, *, limit: int) -> tuple[CandidateRef, ...]:
        """The conversation of the days, and entries, that a question asking what was said then names
        (``recall_scope``).

        The person's own messages and the replies they were shown, in the question's audience, from the named days
        (and entries), spread evenly across each day so it is seen whole rather than its last hour: the person's
        messages of a length a packet can deliver beside others first, then their longer ones, then the replies.
        Longer replies follow the shorter candidates; the packet budget still decides what fits.
        A short message that says nothing ("继续", "好的，继续吧") is not offered.  The days share the slots evenly,
        a day with fewer messages handing the rest on, and take turns in the order offered, so the first-named day
        does not fill the packet.  Only lengths are read, and the text of short messages.
        """
        scope = context.scope
        if scope is None or limit <= 0:
            return ()
        trusted = context.trusted_context
        scopes = tuple(sorted(trusted.allowed_scope_ids))
        entries = f"AND e.entry_id IN ({_marks(scope.entry_ids)})" if scope.entry_ids else ""
        sessions = f"AND e.session_id IN ({_marks(scope.session_ids)})" if scope.session_ids else ""
        current = "" if context.mode in {"history", "as_of"} else f"AND NOT EXISTS ({_NEWER_SOURCE})"
        as_of = "AND e.occurred_at<=?" if context.as_of is not None else ""
        excluded = set(context.current_source_refs)
        days = []
        # One statement a day, so each reads the (scope, time) index for its own window.
        for start, end in scope.windows:
            rows = (
                tx._check()
                .execute(
                    f"""SELECT e.event_id,e.source_revision,e.role,length(e.content) AS size,
                           CASE WHEN length(e.content)<=? THEN e.content END AS short FROM source_events e
                    WHERE e.scope_id IN ({_marks(scopes)}) AND e.occurred_at>=? AND e.occurred_at<? {entries} {sessions}
                      AND e.role IN ('user','assistant')
                      AND (e.origin IN ('human_direct','assistant_visible') OR (e.origin='imported'
                           AND e.import_provenance_sha256 IS NOT NULL
                           AND e.source_original_origin IN ('human_direct','assistant_visible')))
                      AND e.read_blocked=0 AND e.suppressed=0
                      AND (e.project_id IS NULL OR e.project_id=?) AND (e.branch_id IS NULL OR e.branch_id=?)
                      AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='event'
                          AND b.object_ref=e.event_id AND (b.read_blocked=1 OR b.suppressed=1))
                      {current} {as_of}
                    ORDER BY e.occurred_at,e.rowid LIMIT ?""",
                    (
                        _SCOPED_SHORT_CHARS,
                        *scopes,
                        start,
                        end,
                        *scope.entry_ids,
                        *scope.session_ids,
                        trusted.project_id,
                        trusted.branch_id,
                        *((context.as_of,) if as_of else ()),
                        _SCOPED_SCAN_ROWS,
                    ),
                )
                .fetchall()
            )
            rows = [row for row in rows if source_key(row["event_id"], row["source_revision"]) not in excluded]
            rows = summarized_rows(tx, context, rows, limit=limit)
            rows = [row for row in rows if row["short"] is None or says_something(row["short"])]
            # Longer messages follow shorter candidates because the compiler
            # cannot slice them to fit an automatic packet.
            days.append(
                [
                    [row for row in rows if row["role"] == "summary"],
                    [row for row in rows if row["role"] == "user" and row["size"] <= _SCOPED_ITEM_CHARS],
                    [row for row in rows if row["role"] == "user" and row["size"] > _SCOPED_ITEM_CHARS],
                    [row for row in rows if row["role"] == "assistant" and row["size"] <= _SCOPED_ITEM_CHARS],
                    [row for row in rows if row["role"] == "assistant" and row["size"] > _SCOPED_ITEM_CHARS],
                ]
            )
        # Long replies cannot reserve another day's short-message slots. They
        # stay candidates when the other tiers leave room.
        chosen = _scoped_day_selection([tiers[:-1] for tiers in days], limit)
        chosen += _scoped_day_selection([[tiers[-1]] for tiers in days], limit - len(chosen))
        return tuple(
            CandidateRef(
                row["candidate_kind"] if "candidate_kind" in row.keys() else "event",
                row["event_id"],
                row["source_revision"],
                "scoped",
                rank=index,
            )
            for index, row in enumerate(chosen[:limit], 1)
        )

    def recent(self, tx, context: SearchContext, *, limit: int) -> tuple[CandidateRef, ...]:
        """Return pending raw captures from the current session and its known entry."""
        trusted = context.trusted_context
        scopes = tuple(sorted(trusted.allowed_scope_ids))
        excluded = set(context.current_source_refs)
        entry_filter = " AND e.entry_id=?" if trusted.entry_id is not None else ""
        entry_params = (trusted.entry_id,) if trusted.entry_id is not None else ()
        # Seek only pending/leased consolidate rows via ``work_type_state(work_type, state)``: done items are kept,
        # and with no planner statistics SQLite would otherwise read every consolidation ever made or, with one scope,
        # every event of it.  ``+`` on ``e.scope_id`` keeps the scope filter from picking a scope scan; ``CROSS JOIN``
        # anchors the join order on ``work_items``.
        rows = (
            tx._check()
            .execute(
                f"""SELECT e.event_id,e.source_revision,e.content,e.recorded_at
                FROM work_items w CROSS JOIN source_events e
                ON w.subject_ref=e.event_id AND w.subject_revision=e.source_revision
                WHERE w.work_type='consolidate' AND w.state IN ('pending','leased')
                  AND e.session_id=?{entry_filter} AND +e.scope_id IN ({_marks(scopes)})
                  AND (e.project_id IS NULL OR e.project_id=?)
                  AND (e.branch_id IS NULL OR e.branch_id=?)
                  AND e.read_blocked=0 AND e.suppressed=0
                  AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='event'
                      AND b.object_ref=e.event_id AND (b.read_blocked=1 OR b.suppressed=1))
                ORDER BY e.recorded_at DESC,e.event_id,e.source_revision DESC LIMIT ?""",
                (trusted.session_id, *entry_params, *scopes, trusted.project_id, trusted.branch_id, limit * 4),
            )
            .fetchall()
        )
        result = []
        for row in rows:
            key = source_key(row["event_id"], row["source_revision"])
            if key in excluded or not query_is_relevant(context.query, row["content"]):
                continue
            result.append(
                CandidateRef(
                    "event",
                    row["event_id"],
                    row["source_revision"],
                    "recent_raw",
                    rank=len(result) + 1,
                    lexical_score=1.0,
                )
            )
            if len(result) >= limit:
                break
        return tuple(result)

    def turn_replies(self, tx, candidate: CandidateRef, *, now: str | None = None) -> tuple[CandidateRef, ...]:
        """What the assistant said back in the turn a person's message opened: up to ``TURN_REPLY_LIMIT`` replies,
        preferring the turn's concluding replies when an agent emitted intermediate progress lines first."""
        conn = tx._check()
        opening = self._opening(conn, candidate)
        if opening is None:
            return ()
        replies, complete = self._turn(conn, *opening, now=now, join=True)
        if not complete:
            # The last row of a bounded scan may be a progress note in a longer turn.
            return replies[:TURN_REPLY_LIMIT]
        if len(replies) <= 1:
            return replies
        tail = replies[-TURN_REPLY_LIMIT:]
        ordered = (tail[-1], *tail[:-1])
        return tuple(replace(reply, rank=index) for index, reply in enumerate(ordered, 1))

    def turn_resolution_reply(self, tx, candidate: CandidateRef, *, now: str | None = None) -> CandidateRef | None:
        """Find the last substantive visible reply in a completed turn opened by a person."""
        conn = tx._check()
        opening = self._opening(conn, candidate)
        if opening is None or opening[0]["origin"] != "human_direct":
            return None
        replies, complete = self._turn(conn, *opening, now=now, strict=True)
        if not complete:
            return None
        for reply in reversed(replies):
            source = tx.source(reply.ref, reply.revision)
            if source is None or source.suppressed:
                continue
            content = source.event["content"].strip()
            # Skip empty ack tokens and interim deferral lines while keeping short concrete answers ("东京", "是").
            if not content or is_deferral_stub(content):
                continue
            if not recall_echo(tx, source):
                return reply
        return None

    def latest_turn(
        self, tx, candidates, *, now: str | None = None
    ) -> tuple[str, tuple[CandidateRef, ...], bool] | None:
        """Of the turns the person's messages ``candidates`` opened, the latest that received a reply: when it opened
        (UTC, ``canonical_time``), its replies, and whether they were read to the turn's end by ``now``.  The openings
        are read first and the turns newest first, so older copies of a question cost one look-up each; equal times
        fall back to capture order."""
        conn = tx._check()
        openings = [opening for candidate in candidates if (opening := self._opening(conn, candidate)) is not None]
        for row, opened in sorted(openings, key=lambda opening: (opening[1], opening[0]["rowid"]), reverse=True):
            replies, ended = self._turn(conn, row, opened, now=now)
            if replies:
                return opened, replies, ended
        return None

    @staticmethod
    def _opening(conn, candidate: CandidateRef):
        """The row of a message that opens a turn, the person's or one the host wrote into the conversation (a finished
        background process, which Hermes opens a turn with), and when (``canonical_time``); None for anything else."""
        if candidate.kind != "event":
            return None
        row = conn.execute(
            """SELECT rowid,scope_id,session_id,entry_id,source_event_key,role,origin,occurred_at,content_sha256
               FROM source_events WHERE event_id=? AND source_revision=?""",
            (candidate.ref, candidate.revision),
        ).fetchone()
        if (
            row is None
            or row["role"] != "user"
            or row["origin"] not in ("human_direct", "host_generated")
            or not row["occurred_at"]
        ):
            return None
        opened = canonical_time(row["occurred_at"])
        return (row, opened) if opened is not None else None

    @staticmethod
    def _turn(
        conn, row, opened: str, *, now: str | None = None, join: bool = False, strict: bool = False
    ) -> tuple[tuple[CandidateRef, ...], bool]:
        """A turn's bounded replies and whether the scan established an ending by the query clock.

        Episode membership reaches a reply only through every event of its
        episode, in id order, so a recalled question would use up the relation
        bound long before its own answer.  A turn's replies are the assistant's
        visible messages in the same scope and session after the message, in
        capture order, until the person speaks again, within the first 64 rows
        and ``TURN_REPLY_SECONDS``.  A gateway can capture a whole turn under
        one timestamp, so equal times fall back to rowid.  The turn was read to
        its end when the person spoke again within them, or when the rows ran
        out, its window has closed, and what the session says in the window
        after it, if anything, is the person's: an agent's turn of forty tool
        calls can go past the 64 rows, and its last reply read is then not its
        answer, nor is the last of a turn still going on.  That look is bounded
        to the next window, which the scope's time index reads in order:
        unbounded, it would read every later row of the scope.

        The same message stored again is not the person speaking again: a store
        can hold a turn's message twice, the second copy with the reply under the
        host's ordinal (a Hermes provider rebuilt with its agent stored it again),
        and the first copy would otherwise stop at the second before reaching the
        answer.  With
        ``join``, neither is what the person adds before the agent's first
        reply, within ``TURN_FOLLOWUP_SECONDS``: the reply often answers both.
        Only the replies a turn offers as candidates join (``turn_replies``),
        which rank them like any other: the reply can answer a new request
        instead ("算了，先查值班表"), so it never leads an older copy to it
        (``latest_turn``), where the last reply is raised above the rest.  A
        message the host writes into the conversation (a finished background
        process) ends a turn as the person's does: the rows do not say which
        turn its job began in.
        """
        opened_at = datetime.fromisoformat(opened)
        window_end = opened_at + timedelta(seconds=TURN_REPLY_SECONDS)
        visible_until = (
            datetime.fromisoformat(now) if now is not None else opened_at + timedelta(seconds=TURN_REPLY_SECONDS * 2)
        )
        window_closed = window_end <= visible_until
        # Read the first possible continuation in the same indexed scan, under the same row limit.
        scan_end = window_end + timedelta(seconds=TURN_REPLY_SECONDS) if window_closed else window_end
        cutoff = min(scan_end, visible_until)
        # The indexed range includes both whole-second Z and fractional UTC spellings.
        # Compare exact instants below before spending a reply slot.
        scan_end_stamp = cutoff.isoformat(timespec="seconds").replace("+00:00", "Z")
        followup_end = (opened_at + timedelta(seconds=TURN_FOLLOWUP_SECONDS)).isoformat(timespec="microseconds")
        # Keep suppressed user rows as boundaries for resolution. The indexed
        # strict scan includes the opening second so mixed timestamp precision
        # cannot hide a subsequent user message within that second.
        start = opened_at.strftime("%Y-%m-%dT%H:%M:%S") if strict else row["occurred_at"]
        rows = conn.execute(
            """SELECT rowid,event_id,source_revision,source_event_key,role,origin,content_sha256,occurred_at
               FROM source_events
               WHERE scope_id=? AND session_id=? AND entry_id=? AND role!='tool'
                 AND ((occurred_at>=? AND occurred_at<=?) OR (? AND role='user' AND occurred_at IS NULL AND rowid>?))
                 AND (occurred_at>? OR rowid>? OR ?)
                 AND ((read_blocked=0 AND suppressed=0) OR (? AND role='user'))
               ORDER BY CASE WHEN occurred_at IS NULL THEN 1 ELSE 0 END,occurred_at,rowid LIMIT 64""",
            (
                row["scope_id"],
                row["session_id"],
                row["entry_id"],
                start,
                scan_end_stamp,
                strict,
                row["rowid"],
                row["occurred_at"],
                row["rowid"],
                strict,
                strict,
            ),
        ).fetchall()
        saturated = len(rows) == 64
        if strict:
            if saturated:
                # The last second may have been cut in the middle; its true
                # order cannot be established from a partial group.
                last_second = (rows[-1]["occurred_at"] or "")[:19]
                if last_second:
                    rows = [
                        reply for reply in rows if not reply["occurred_at"] or reply["occurred_at"][:19] < last_second
                    ]
            rows.sort(
                key=lambda r: (
                    datetime.fromisoformat(r["occurred_at"]) if r["occurred_at"] else opened_at,
                    r["rowid"],
                )
            )
        replies: list[CandidateRef] = []
        for reply in rows:
            if reply["occurred_at"] is None:
                if reply["role"] == "user" and reply["rowid"] > row["rowid"]:
                    return tuple(replies), True
                continue
            reply_time = datetime.fromisoformat(reply["occurred_at"])
            if strict and (reply_time, reply["rowid"]) <= (opened_at, row["rowid"]):
                continue
            if reply_time > cutoff:
                continue
            if reply_time > window_end:
                return tuple(replies), bool(replies) and reply["role"] == "user"
            if reply["role"] == "user":
                if (
                    not replies
                    and not strict
                    and reply["origin"] == "human_direct"
                    and reply["content_sha256"] == row["content_sha256"]
                ):
                    continue
                if (
                    join
                    and not replies
                    and reply["origin"] == "human_direct"
                    and _said_by(reply["occurred_at"], followup_end)
                ):
                    continue
                return tuple(replies), True
            if reply["role"] == "assistant" and reply["origin"] == "assistant_visible":
                replies.append(
                    CandidateRef(
                        "event",
                        reply["event_id"],
                        int(reply["source_revision"]),
                        "relation",
                        rank=len(replies) + 1,
                        lexical_score=1.0,
                    )
                )
        return tuple(replies), window_closed and bool(replies) and not saturated

    @staticmethod
    def _safe_utc_datetime(raw: str | None) -> datetime | None:
        if not raw:
            return None
        try:
            canon = canonical_time(raw)
        except ContractError:
            return None
        return datetime.fromisoformat(canon) if canon is not None else None

    @staticmethod
    def parse_dialogue_speaker(content: str) -> tuple[str, str]:
        """Parse a valid ``Speaker: body`` dialogue turn, rejecting URL schemes and malformed prefixes."""
        stripped = (content or "").strip()
        head, sep, body = stripped.partition(":")
        if not sep or body.startswith("//") or not body[:1].isspace():
            return "", stripped
        name = head.strip()
        if (
            not name
            or len(name) > 24
            or len(name.split()) > 2
            or (name[0].isascii() and not name[0].isupper())
            or not all(ch.isalpha() or ch in " '-_" for ch in name)
            or not body.strip()
        ):
            return "", stripped
        folded = name.casefold()
        if folded in {"http", "https", "ftp", "mailto", "file", "note", "warning", "error"}:
            return "", stripped
        return folded, body.strip()

    def preceding_session_event(
        self, tx, candidate: CandidateRef, *, max_gap_seconds: int = 1800
    ) -> CandidateRef | None:
        """Return the immediately preceding visible dialog event in the same session within ``max_gap_seconds``."""
        if candidate.kind != "event":
            return None
        conn = tx._check()
        row = conn.execute(
            """SELECT rowid,scope_id,session_id,entry_id,project_id,branch_id,occurred_at
               FROM source_events WHERE event_id=? AND source_revision=?""",
            (candidate.ref, candidate.revision),
        ).fetchone()
        if row is None or not row["session_id"]:
            return None
        current_at = self._safe_utc_datetime(row["occurred_at"])
        if current_at is None:
            return None
        floor_stamp = (current_at - timedelta(seconds=max_gap_seconds)).strftime("%Y-%m-%dT%H:%M:%S")
        ceil_stamp = (current_at + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        candidates = conn.execute(
            """SELECT rowid,event_id,source_revision,occurred_at
               FROM source_events
               WHERE scope_id=? AND session_id=? AND entry_id=? AND role!='tool'
                 AND origin IN ('human_direct','assistant_visible','external_document')
                 AND project_id IS ? AND branch_id IS ?
                 AND read_blocked=0 AND suppressed=0
                 AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='event'
                     AND b.object_ref=source_events.event_id AND (b.read_blocked=1 OR b.suppressed=1))
                 AND occurred_at>=? AND occurred_at<=?
                 AND rowid!=?
               ORDER BY occurred_at DESC, rowid DESC LIMIT 12""",
            (
                row["scope_id"],
                row["session_id"],
                row["entry_id"],
                row["project_id"],
                row["branch_id"],
                floor_stamp,
                ceil_stamp,
                row["rowid"],
            ),
        ).fetchall()
        best: tuple[datetime, int, sqlite3.Row] | None = None
        for prev in candidates:
            prev_at = self._safe_utc_datetime(prev["occurred_at"])
            if prev_at is None:
                continue
            if prev_at > current_at or (prev_at == current_at and prev["rowid"] >= row["rowid"]):
                continue
            if (current_at - prev_at).total_seconds() > max_gap_seconds:
                continue
            key = (prev_at, int(prev["rowid"]))
            if best is None or key > (best[0], best[1]):
                best = (prev_at, int(prev["rowid"]), prev)
        if best is None:
            return None
        chosen = best[2]
        return CandidateRef(
            "event", chosen["event_id"], int(chosen["source_revision"]), "relation", rank=1, lexical_score=1.0
        )

    def following_dialogue_reply(
        self, tx, candidate: CandidateRef, *, max_gap_seconds: int = 600, now: str | None = None
    ) -> CandidateRef | None:
        """Return the immediately following visible dialogue reply by another speaker in the same session."""
        if candidate.kind != "event":
            return None
        conn = tx._check()
        row = conn.execute(
            """SELECT rowid,scope_id,session_id,entry_id,project_id,branch_id,origin,occurred_at,content
               FROM source_events WHERE event_id=? AND source_revision=?""",
            (candidate.ref, candidate.revision),
        ).fetchone()
        if row is None or row["origin"] != "external_document" or not row["session_id"]:
            return None
        speaker, _ = self.parse_dialogue_speaker(row["content"] or "")
        if not speaker:
            return None
        current_at = self._safe_utc_datetime(row["occurred_at"])
        if current_at is None:
            return None
        visible_until = self._safe_utc_datetime(now) if now is not None else None
        floor_stamp = current_at.strftime("%Y-%m-%dT%H:%M:%S")
        cutoff = current_at + timedelta(seconds=max_gap_seconds)
        if visible_until is not None and visible_until < cutoff:
            cutoff = visible_until
        ceil_stamp = (cutoff + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = conn.execute(
            """SELECT rowid,event_id,source_revision,occurred_at,content
               FROM source_events
               WHERE scope_id=? AND session_id=? AND entry_id=? AND origin='external_document'
                 AND project_id IS ? AND branch_id IS ?
                 AND read_blocked=0 AND suppressed=0
                 AND NOT EXISTS(SELECT 1 FROM object_blocks b WHERE b.object_kind='event'
                     AND b.object_ref=source_events.event_id AND (b.read_blocked=1 OR b.suppressed=1))
                 AND occurred_at>=? AND occurred_at<=?
                 AND rowid!=?
               ORDER BY occurred_at ASC, rowid ASC LIMIT 12""",
            (
                row["scope_id"],
                row["session_id"],
                row["entry_id"],
                row["project_id"],
                row["branch_id"],
                floor_stamp,
                ceil_stamp,
                row["rowid"],
            ),
        ).fetchall()
        ordered: list[tuple[datetime, int, sqlite3.Row]] = []
        for nxt in rows:
            nxt_at = self._safe_utc_datetime(nxt["occurred_at"])
            if nxt_at is None:
                continue
            if nxt_at < current_at or (nxt_at == current_at and nxt["rowid"] <= row["rowid"]):
                continue
            if visible_until is not None and nxt_at > visible_until:
                continue
            if (nxt_at - current_at).total_seconds() > max_gap_seconds:
                continue
            ordered.append((nxt_at, int(nxt["rowid"]), nxt))
        ordered.sort(key=lambda item: (item[0], item[1]))
        for _, _, nxt in ordered[:3]:
            nxt_speaker, nxt_body = self.parse_dialogue_speaker(nxt["content"] or "")
            if nxt_speaker and nxt_speaker != speaker and nxt_body:
                return CandidateRef(
                    "event", nxt["event_id"], int(nxt["source_revision"]), "relation", rank=1, lexical_score=1.0
                )
        return None

    def related(self, tx, candidate: CandidateRef, *, limit: int) -> tuple[CandidateRef, ...]:
        rows = lineage.related(tx._check(), candidate.kind, candidate.ref, limit=limit)
        result = []
        seen: set[tuple[str, str, int]] = set()
        for row in rows:
            key = (row["object_kind"], row["object_ref"], row["object_revision"])
            if key[0] not in OBJECT_KINDS or key in seen or key == candidate.key:
                continue
            seen.add(key)
            result.append(CandidateRef(key[0], key[1], key[2], "relation", rank=len(result) + 1, lexical_score=1.0))
            if len(result) >= limit:
                break
        return tuple(result)

    # -- hydration ------------------------------------------------------------

    # -- collection paging ----------------------------------------------------

    def collection_objects(self, tx, context: SearchContext, candidates) -> Iterator[RetrievedObject | None]:
        """Yield one rendered object or None per identity in the caller's snapshot.

        Collection and owner inventory use the same hydration and visibility
        policy. The caller bounds the batch, owns its transaction lifetime and
        can stop consuming at its match limit or deadline.
        """
        self.prefetch(tx, candidates, context)
        for candidate in candidates:
            yield self.hydrate(tx, candidate, context)

    def _collection_identity(
        self, tx, context: SearchContext, query: CollectionQuery, cursor: PageCursor | None = None
    ) -> tuple[int, str, str | None, str | None, RecallMode, str | None, tuple[tuple[str, str], ...], str]:
        """Validate a collection query and cursor against this snapshot and audience."""
        epoch = self.epoch(tx)
        expected_digest = scope_digest(context.trusted_context)
        if query.scope_digest != expected_digest or query.memory_epoch != epoch:
            raise ContractError("VERSION_CONFLICT", "collection_epoch")
        query_as_of = canonical_time(query.as_of) if query.as_of is not None else None
        if query.mode != context.mode or query_as_of != context.as_of:
            raise ContractError("ACCESS_DENIED", "collection_context")
        allowed_fields = {"ref", "scope_id", "project_id", "branch_id", "revision"} | {
            "claim": {"kind", "subject", "predicate", "state"},
            "episode": {"state"},
            "artifact": {"label"},
        }.get(query.object_kind, set())
        if any(key not in allowed_fields for key, _ in query.where):
            raise ContractError("INPUT_INVALID", "collection_where")
        trusted = context.trusted_context
        identity = (
            epoch,
            expected_digest,
            trusted.project_id,
            trusted.branch_id,
            context.mode,
            context.as_of,
            query.where,
            query.object_kind,
        )
        if (
            cursor is not None
            and (
                cursor.memory_epoch,
                cursor.scope_digest,
                cursor.project_id,
                cursor.branch_id,
                cursor.mode,
                cursor.as_of,
                cursor.filters,
                cursor.object_kind,
            )
            != identity
        ):
            raise ContractError("VERSION_CONFLICT", "cursor")
        return identity

    def collection(
        self, tx, context: SearchContext, query: CollectionQuery, cursor: PageCursor | None = None
    ) -> CollectionPage:
        """Read one authorized collection page within the current snapshot and deadline."""
        identity = self._collection_identity(tx, context, query, cursor)
        hydrated: list[RetrievedObject] = []
        scan_cursor = cursor
        last: CandidateRef | None = None
        dropped = False
        has_more = False
        cut_short = False
        scan_budget = min(256, max(query.page_size + 1, query.page_size * 4))
        scanned = 0
        intervals = tx.remembered(("recall_private", context.now), lambda: private.active_intervals(tx, context.now))
        while len(hydrated) < query.page_size and scanned < scan_budget:
            if self._remaining(context) <= 0:
                cut_short = True
                break
            fetch_limit = min(query.page_size + 1, scan_budget - scanned)
            batch = self._collection_candidates(tx, context, query, scan_cursor, limit=fetch_limit)
            if not batch:
                break
            scanned += len(batch)
            has_more = len(batch) > query.page_size or (fetch_limit <= query.page_size and len(batch) >= fetch_limit)
            for candidate in batch[: query.page_size]:
                if self._remaining(context) <= 0:
                    cut_short = True
                    break
                last = candidate
                obj = self.hydrate(tx, candidate, context)
                if obj is None or (intervals and _collection_private_blocked(tx, intervals, candidate, obj)):
                    dropped = True
                else:
                    hydrated.append(obj)
                if len(hydrated) >= query.page_size:
                    break
            if last is not None:
                epoch, digest, project_id, branch_id, mode, as_of, filters, _kind = identity
                scan_cursor = PageCursor(
                    epoch,
                    digest,
                    project_id,
                    branch_id,
                    mode,
                    as_of,
                    filters,
                    (last.kind, last.ref, last.revision),
                    query.object_kind,
                )
            if cut_short or not has_more:
                break
            if scanned >= scan_budget:
                cut_short = True
                break
        next_cursor = scan_cursor if (has_more or cut_short) and last is not None else None
        if next_cursor is not None or dropped or cut_short or cursor is not None:
            coverage = "partial"
        else:
            coverage = "complete_for_query"
        return CollectionPage(tuple(hydrated), next_cursor, coverage, identity[0])

    def _collection_candidates(
        self, tx, context: SearchContext, query: CollectionQuery, cursor: PageCursor | None, *, limit: int | None = None
    ) -> tuple[CandidateRef, ...]:
        scopes = tuple(sorted(context.trusted_context.allowed_scope_ids))
        # Versioned objects are enumerated from their version tables: the parent
        # tables carry only the live head, so using them for history would omit
        # revisions and make state filters either invalid or falsely complete.
        table, ref_col, rev_col, parent_alias, version_alias = {
            "event": ("source_events e", "e.event_id", "e.source_revision", "e", "e"),
            "claim": ("claims c JOIN claim_versions v ON v.claim_id=c.claim_id", "c.claim_id", "v.revision", "c", "v"),
            "episode": (
                "episodes e JOIN episode_versions v ON v.episode_id=e.episode_id",
                "e.episode_id",
                "v.revision",
                "e",
                "v",
            ),
            "artifact": (
                "artifacts a JOIN artifact_versions v ON v.artifact_id=a.artifact_id",
                "a.artifact_id",
                "v.revision",
                "a",
                "v",
            ),
            "reference": (
                "reference_bindings b JOIN reference_versions v ON v.reference_id=b.reference_id",
                "b.reference_id",
                "v.revision",
                "b",
                "v",
            ),
        }[query.object_kind]
        filters = [
            f"{parent_alias}.scope_id IN ({_marks(scopes)})",
            f"{parent_alias}.read_blocked=0",
            f"({parent_alias}.project_id IS NULL OR {parent_alias}.project_id=?)",
            f"({parent_alias}.branch_id IS NULL OR {parent_alias}.branch_id=?)",
            "NOT EXISTS (SELECT 1 FROM object_blocks ob "
            f"WHERE ob.object_kind=? AND ob.object_ref={ref_col} AND ob.read_blocked=1)",
        ]
        params: list[object] = [
            *scopes,
            context.trusted_context.project_id,
            context.trusted_context.branch_id,
            query.object_kind,
        ]
        for key, value in query.where:
            if key == "ref":
                column = ref_col
            elif key == "revision":
                column = rev_col
            else:
                column = f"{version_alias if key in {'state', 'label'} else parent_alias}.{key}"
            filters.append(f"{column}=?")
            if key == "revision":
                try:
                    params.append(int(value))
                except (TypeError, ValueError) as exc:
                    raise ContractError("INPUT_INVALID", "collection_where") from exc
            else:
                params.append(value)
        if context.mode == "current":
            if query.object_kind == "event":
                filters.append(f"NOT EXISTS({_NEWER_SOURCE})")
            elif query.object_kind != "claim":
                filters.append(f"{rev_col}={parent_alias}.current_revision")
        elif context.mode == "as_of" and context.as_of is not None:
            if query.object_kind == "event":
                filters.append(f"({parent_alias}.occurred_at IS NULL OR {parent_alias}.occurred_at<=?)")
                filters.append(f"NOT EXISTS({_NEWER_SOURCE} AND (newer.occurred_at IS NULL OR newer.occurred_at<=?))")
                params.extend((context.as_of, context.as_of))
            elif query.object_kind != "claim":
                # Claims stay broad here; hydrate() applies the one temporal contract.
                filters.append(f"({version_alias}.recorded_at IS NULL OR {version_alias}.recorded_at<=?)")
                params.append(context.as_of)
        if cursor is not None:
            last = cursor.last_sort_key
            filters.append(f"({ref_col} > ? OR ({ref_col} = ? AND {rev_col} > ?))")
            params.extend((last[1], last[1], last[2]))
        fetch_limit = limit if limit is not None else query.page_size + 1
        rows = (
            tx._check()
            .execute(
                f"SELECT {ref_col} AS ref_sort,{rev_col} AS revision_sort FROM {table} "
                f"WHERE {' AND '.join(filters)} ORDER BY {ref_col}, {rev_col} LIMIT ?",
                (*params, fetch_limit),
            )
            .fetchall()
        )
        return tuple(
            CandidateRef(query.object_kind, row["ref_sort"], int(row["revision_sort"]), "exact_ref", rank=index)
            for index, row in enumerate(rows, 1)
        )
