"""Consecutive fragment coverage and grounded, bounded summary assembly."""

from __future__ import annotations

import json
import re

from ..contracts import ContractError, claim_evidence_span_limit, validate_payload
from .evidence_quote import QuoteAnchors, resolve_fragment_summaries
from .source_qualification import sentence_bounds
from .worker_outcomes import record_error_detail

_SUMMARY_CHARACTER_LIMIT = 1536
_TRUNCATION_NOTICE_RE = re.compile(r"（已截断，全文\s*\d+\s*字符）\s*$")


def _bounded_spans(spans):
    """Fit whole sentences into one claim, representing as many of its sources as possible."""
    capacity = claim_evidence_span_limit()
    if len(spans) <= capacity and len("\n".join(span["quote"] for span in spans)) <= _SUMMARY_CHARACTER_LIMIT:
        return spans
    # The shortest complete quote from each source maximizes representation when
    # expansion added conditions. Other quotes retain the model's preference order.
    by_length = sorted(range(len(spans)), key=lambda index: len(spans[index]["quote"]))
    shortest = {}
    for index in by_length:
        span = spans[index]
        shortest.setdefault((span["source_ref"], span["source_revision"]), index)
    selected = set()
    available = _SUMMARY_CHARACTER_LIMIT
    for index in dict.fromkeys([*shortest.values(), *range(len(spans))]):
        cost = len(spans[index]["quote"]) + bool(selected)
        if cost <= available:
            selected.add(index)
            available -= cost
            if len(selected) == capacity:
                break
    return [spans[index] for index in sorted(selected)]


def _locate_grounded_sentence(
    item,
    index: int,
    by_ref,
    anchors: dict[tuple[str, int], QuoteAnchors],
    originals,
    positions,
    *,
    strict: bool,
):
    """Validate and locate one model-proposed summary sentence inside its source event."""
    if not isinstance(item, dict) or set(item) != {"text", "source_ref", "source_revision"}:
        raise ContractError("DERIVATION_INVALID", "summary_sentence")
    raw_ref, raw_rev = item["source_ref"], item["source_revision"]
    if type(raw_ref) is str and type(raw_rev) is int:
        bare, sep, suffix = raw_ref.rpartition("@")
        if sep and suffix == str(raw_rev) and (bare, raw_rev) in by_ref:
            raw_ref = bare
    key = (raw_ref, raw_rev)
    source, raw_text = by_ref.get(key), item["text"]
    text = _TRUNCATION_NOTICE_RE.sub("", raw_text.strip()).strip() if isinstance(raw_text, str) else ""
    if source is None or not text:
        if strict:
            raise ContractError("DERIVATION_INVALID", "summary_grounding")
        return None
    content = source.event["content"]
    original = originals.get(key, content) if originals is not None else content
    offset = getattr(source, "consolidation_window", None)
    positioned = positions[index] if positions is not None else {}
    at = positioned.get("start")
    if type(at) is not int:
        if text in content:
            at = content.index(text) + (offset.start if offset else 0)
        else:
            anchor = anchors.get(key)
            if anchor is None:
                anchor = QuoteAnchors(content)
                anchors[key] = anchor
            located = anchor.locate(text)
            if located is None:
                if strict:
                    raise ContractError("DERIVATION_INVALID", "summary_grounding")
                return None
            local_start, local_end = located
            text = content[local_start:local_end]
            at = local_start + (offset.start if offset else 0)
    if original[at : at + len(text)] != text:
        if strict:
            raise ContractError("DERIVATION_INVALID", "summary_grounding")
        return None
    return key, source, original, offset, text, at


def grounded_sentences(
    value, sources, *, originals=None, blocked=None, stats=None, positions=None, display_limits=None
):
    """Expand literal excerpts to whole sentences and omit obsolete or over-budget selections.

    Traversing a source is independent of quoting it. Omitted excerpts leave its
    raw message eligible; they do not spend another request to fill the omission.
    """
    if not isinstance(value, dict) or set(value) != {"sentences"} or not isinstance(value["sentences"], list):
        raise ContractError("DERIVATION_INVALID", "summary_sentences")
    if not 1 <= len(value["sentences"]) <= 32:
        raise ContractError("DERIVATION_INVALID", "summary_capacity")
    by_ref = {(source.ref, source.revision): source for source in sources}
    anchors: dict[tuple[str, int], QuoteAnchors] = {}
    strict = len(value["sentences"]) <= 1
    spans = []
    grounded_any = False
    for index, item in enumerate(value["sentences"]):
        resolved = _locate_grounded_sentence(item, index, by_ref, anchors, originals, positions, strict=strict)
        if resolved is None:
            continue
        key, source, original, offset, text, at = resolved
        grounded_any = True
        start, end = sentence_bounds(original, at, at + len(text))
        whole = original[start:end]
        if stats is not None and whole != text:
            stats["expanded"] = stats.get("expanded", 0) + 1
        # Expanding to the full sentence cannot authorize quoting text outside the shown prefix.
        outside = display_limits is not None and (
            start < (offset.start if offset else 0)
            or end > min(offset.end if offset else len(original), display_limits[source.event["role"]])
        )
        if (
            outside
            or len(whole) > _SUMMARY_CHARACTER_LIMIT
            or any(start < b and a < end for a, b in (blocked or {}).get(key, ()))
        ):
            if stats is not None:
                stats["rejected"] = stats.get("rejected", 0) + 1
            continue
        span = dict(source_ref=key[0], source_revision=key[1], quote=whole, start=start, end=end)
        if span not in spans:
            spans.append(span)
    if not grounded_any:
        raise ContractError("DERIVATION_INVALID", "summary_grounding")
    retained = _bounded_spans(spans)
    if stats is not None and len(retained) < len(spans):
        stats["rejected"] = stats.get("rejected", 0) + len(spans) - len(retained)
    return [span["quote"] for span in retained], retained


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _unique(values):
    return list({_json(value): value for value in values}.values())


def resume_seed(tx, work_id):
    goals = []
    for row in tx._check().execute(
        "SELECT proposals_json FROM consolidation_fragments WHERE work_id=? ORDER BY start_offset", (work_id,)
    ):
        for p in json.loads(row[0])["resume_proposals"]:
            proposed = _unique([*goals, p["goal"]])
            if len(_json(proposed).encode("utf-8")) <= 2048:
                goals = proposed
    return tuple(goals)


def validate_fragment(tx, value, fence, content):
    """Drop what this page proposes but does not ground, and name what was dropped.

    A goal from an earlier *accepted* page may be carried forward.  Every other proposed item must be grounded in the
    current page; final Core qualification still uses the complete original including negations.  A summary that is
    not is dropped, as a whole message's summary is when it does not qualify (``apply_summary``): refusing the page
    for it would lose the page's claims, checked on their own, and every page after it.
    """
    seeds = resume_seed(tx, fence.work_id)
    page = content[fence.chunk.start : fence.chunk.end]
    resolve_fragment_summaries(value, page, seeds)
    dropped, resumes = [], []
    for proposal in value["resume_proposals"]:
        field = _ungrounded(proposal, seeds, page)
        if field is None:
            resumes.append(proposal)
        else:
            dropped.append(field)
    references = [p for p in value["reference_proposals"] if p["mention"] in page]
    if len(references) < len(value["reference_proposals"]):
        dropped.append("fragment_reference")
    value["resume_proposals"], value["reference_proposals"] = resumes, references
    return dropped


def _ungrounded(proposal, seeds, page):
    """The field of the first part of a resume proposal the page does not ground, or None."""
    if proposal["goal"] not in seeds and proposal["goal"]["text"] not in page:
        return "fragment_goal"
    for field in ("decisions", "verified_progress", "open_items", "blockers"):
        if any(item["text"] not in page for item in proposal[field]):
            return "fragment_resume"
    if proposal["next_step"] and proposal["next_step"] not in page:
        return "fragment_next_step"
    return None


def stage_fragment(tx, value, fence, now, *, dropped=()):
    """Store this page's proposals and what it dropped; on the final page, merge every page into one bounded result,
    partial when any page dropped a summary."""
    conn = tx._check(write=True)
    chunk = fence.chunk
    staged = {k: value[k] for k in ("resume_proposals", "reference_proposals")}
    encoded = _json({**staged, "dropped": sorted(set(dropped))} if dropped else staged)
    if len(encoded) > 131072:
        raise ContractError("DERIVATION_INVALID", "fragment_summary_budget")
    conn.execute(
        "INSERT INTO consolidation_fragments VALUES (?,?,?,?,?)",
        (fence.work_id, chunk.start, chunk.end, chunk.total, encoded),
    )
    result = dict(value, resume_proposals=[], reference_proposals=[])
    if not chunk.final:
        return result
    resumes, references, gaps = _covered_fragments(conn, fence.work_id, chunk.total)
    result["resume_proposals"] = _merge_resumes(resumes, gaps)
    result["reference_proposals"] = _merge_references(references, gaps)
    validate_payload("consolidation_result", result)
    conn.execute(
        "INSERT OR REPLACE INTO consolidation_outcomes VALUES (?,?,?,?)",
        (fence.work_id, "partial" if gaps else "complete", ",".join(sorted(set(gaps))) or "all_fragments_covered", now),
    )
    conn.execute("DELETE FROM consolidation_fragments WHERE work_id=?", (fence.work_id,))
    return result


def _covered_fragments(conn, work_id, total):
    """Every accepted page in order with no gap or overlap, or the coverage is invalid; with what the pages dropped."""
    rows = conn.execute(
        "SELECT * FROM consolidation_fragments WHERE work_id=? ORDER BY start_offset", (work_id,)
    ).fetchall()
    cursor, resumes, references, dropped = 0, [], [], []
    for row in rows:
        if row["start_offset"] != cursor or row["total"] != total or row["end_offset"] <= cursor:
            raise ContractError("DERIVATION_INVALID", "fragment_coverage")
        cursor = row["end_offset"]
        part = json.loads(row["proposals_json"])
        resumes.extend(part["resume_proposals"])
        references.extend(part["reference_proposals"])
        dropped.extend(part.get("dropped", ()))
    if cursor != total:
        raise ContractError("DERIVATION_INVALID", "fragment_coverage")
    return resumes, references, sorted(set(dropped))


def _merge_resumes(resumes, gaps):
    """One resume proposal when every page agreed on the goal, else none."""
    goals = _unique(p["goal"] for p in resumes)
    if len(goals) > 1:
        gaps.append("multiple_goals")
    if len(goals) != 1:
        return []
    merged = dict(resumes[0])
    for field in ("decisions", "verified_progress", "open_items", "blockers", "artifact_refs"):
        limit = 32 if field == "artifact_refs" else 12
        values = _unique(item for p in resumes for item in p[field])
        if len(values) > limit:
            gaps.append("summary_capacity")
        merged[field] = values[:limit]
    steps = _unique((p["next_step"], p["next_step_basis"]) for p in resumes if p["next_step"])
    if len(steps) == 1:
        merged["next_step"], merged["next_step_basis"] = steps[0]
    elif len(steps) > 1:
        merged.update(next_step=None, next_step_basis="unknown")
        gaps.append("next_step_ambiguous")
    return [merged]


def _merge_references(references, gaps):
    """One reference proposal per mention, ambiguous when pages resolved it differently."""
    mentions = {}
    for proposal in references:
        mentions.setdefault(proposal["mention"], []).append(proposal)
    merged_all = []
    for proposals in list(mentions.values())[:16]:
        candidates = _unique(ref for p in proposals for ref in p["candidate_refs"])
        merged = dict(proposals[0], candidate_refs=candidates[:16])
        resolved = _unique(p["resolved_ref"] for p in proposals if p["resolved_ref"] is not None)
        if len(resolved) > 1:
            merged.update(resolved_ref=None, resolution="ambiguous")
            gaps.append("reference_ambiguous")
        elif len(resolved) == 1:
            merged.update(resolved_ref=resolved[0], resolution="resolved")
        if len(candidates) > 16:
            gaps.append("reference_capacity")
            merged.update(resolved_ref=None, resolution="ambiguous")
        merged_all.append(merged)
    if len(mentions) > 16:
        gaps.append("reference_capacity")
    return merged_all


def mark_partial(conn, work_id, detail, now):
    """A consolidation's outcome is partial, with ``detail`` added to what it already names: each part a result
    lost (a page's summary, a claim, the whole message's summary) stays named, whichever was recorded first."""
    row = conn.execute("SELECT detail FROM consolidation_outcomes WHERE work_id=?", (work_id,)).fetchone()
    details = set(row[0].split(",")) - {"all_fragments_covered"} if row is not None else set()
    conn.execute(
        "INSERT OR REPLACE INTO consolidation_outcomes VALUES (?,?,?,?)",
        (work_id, "partial", ",".join(sorted(details | {detail})), now),
    )


_UNSUPPORTED_SUMMARY_FIELDS = {
    "resume": frozenset(
        {
            "goal_authority",
            "resume_authority",
            "resume_text_support",
            "resume_qualifier_omitted",
            "next_step_authority",
            "next_step_support",
            "next_step_qualifier_omitted",
            "work_goal_unconfirmed",
        }
    ),
    "reference": frozenset({"reference_mention"}),
}


def apply_summary(tx, fence, kind, proposal, scope_id, now):
    """Omit unsupported worker summaries after rolling back their local effects."""
    apply = tx.episodes.apply_resume if kind == "resume" else tx.references.apply
    if fence is None:
        return apply(proposal, scope_id, now)
    # A worker's summary that does not qualify is dropped and named; the claims
    # accepted beside it stay.  Rolled back whole, a single page would cost a
    # second model call for each unqualified goal (hundreds a day in one store),
    # losing the page's claims when that failed too.
    conn = tx._check(write=True)
    conn.execute("SAVEPOINT consolidation_summary")
    try:
        item = apply(proposal, scope_id, now)
    except ContractError as exc:
        conn.execute("ROLLBACK TO consolidation_summary")
        if exc.code != "DERIVATION_INVALID" or exc.field not in _UNSUPPORTED_SUMMARY_FIELDS[kind]:
            raise
        mark_partial(conn, fence.work_id, kind + "_qualification_failed", now)
        record_error_detail(
            conn, fence.work_id, fence.lease_token, now=now, stage="summary", code=exc.code, field=exc.field
        )
        return None
    finally:
        conn.execute("RELEASE consolidation_summary")
    return item
