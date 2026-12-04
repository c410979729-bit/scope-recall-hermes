"""Run pinned local public datasets through isolated stores and explicit ports.

Run with --fake for a plumbing smoke. Live requests require --allow-model-calls,
an explicit route file and exact --approved-endpoint arguments. Evaluation does
not download, discover host settings, invoke host programs or use a CLI model.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cache import RequestCache, digest
from cases import category_counts, factconsolidation, fixed_splits, locomo, longmemeval
from dataset_files import verify_inputs
from lab import Lab
from ports import Ports
from scoring import BINARY_METRICS, score_local, summarize, summarize_retrieval

ANSWER_SYSTEM = "Answer using only the supplied history. If the history does not answer the question, say so."


def official_prompts(path: Path) -> dict[str, str]:
    """Read only literal prompt strings from upstream source text; never execute it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_anscheck_prompt"
    )
    templates = [
        node.value.value
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "template" for target in node.targets)
    ]
    if len(templates) != 5 or any(not isinstance(template, str) for template in templates):
        raise ValueError("upstream judge contract changed")
    selected = {}
    for template in templates:
        if "unanswerable question" in template:
            selected["abstention"] = template
        elif "off-by-one" in template:
            selected["temporal-reasoning"] = template
        elif "previous information" in template:
            selected["knowledge-update"] = template
        elif "rubric for desired" in template:
            selected["single-session-preference"] = template
        else:
            selected["default"] = template
    return selected


def wilson(successes: int, total: int) -> list[float] | None:
    """Return a two-sided 95% Wilson interval for a binary question score."""
    if not total:
        return None
    z, proportion = 1.959963984540054, successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [centre - radius, centre + radius]


def score_retrieval(case, lab: Lab, packet: dict) -> dict:
    """Report session/turn evidence coverage and Top-K purity; unlabeled gold stays null."""
    turns, sessions = lab.retrieved_sources(packet)
    items_fn = getattr(lab, "retrieved_items", None)
    items = items_fn(packet) if callable(items_fn) else None
    return evidence_metrics(case, turns, sessions, items=items)


def _purity_metrics(case, gold_turns: set[str], gold_sessions: set[str], items: list[dict] | None) -> dict:
    """Measure Top-K precision, noise-above-answer, clean abstention and noise token share."""
    empty = {
        "precision_at_3": None,
        "precision_at_6": None,
        "first_gold_rank": None,
        "noise_above_answer": None,
        "no_noise_above_answer": None,
        "clean_abstention": None,
        "noise_token_ratio": None,
        "item_count": None if items is None else len(items),
        "clue_count": None if items is None else sum(1 for item in items if item.get("is_clue")),
    }
    if items is None:
        return empty
    has_gold = bool(gold_turns or gold_sessions)
    if not has_gold:
        if case.category not in {"abstention", "adversarial"}:
            return empty
        polluted = bool(items)
        return {
            **empty,
            "noise_above_answer": polluted,
            "no_noise_above_answer": not polluted,
            "clean_abstention": not polluted,
            "noise_token_ratio": 1.0 if polluted else 0.0,
        }
    hits = [
        bool(item["turns"] & gold_turns) if gold_turns else bool(item["sessions"] & gold_sessions) for item in items
    ]
    first_rank = next((index + 1 for index, hit in enumerate(hits) if hit), None)
    top3, top6 = hits[:3], hits[:6]
    total_tokens = sum(item["tokens"] for item in items)
    noise_tokens = sum(item["tokens"] for item, hit in zip(items, hits, strict=True) if not hit)
    polluted = bool(items) and (first_rank is None or first_rank > 1)
    return {
        **empty,
        "precision_at_3": round(sum(top3) / len(top3), 4) if top3 else 0.0,
        "precision_at_6": round(sum(top6) / len(top6), 4) if top6 else 0.0,
        "first_gold_rank": first_rank,
        "noise_above_answer": polluted,
        "no_noise_above_answer": not polluted,
        "noise_token_ratio": round(noise_tokens / total_tokens, 4) if total_tokens else 0.0,
    }


def evidence_metrics(case, turns: set, sessions: set, *, items: list[dict] | None = None) -> dict:
    """Score evidence coverage and Top-K purity for the measured retrieval method."""
    gold_turns = {turn.key for turn in case.turns if turn.answer}
    gold_sessions = set(case.sessions)
    return {
        "session_recall": len(gold_sessions & sessions) / len(gold_sessions) if gold_sessions else None,
        "session_recall_all": gold_sessions <= sessions if gold_sessions else None,
        "turn_recall": len(gold_turns & turns) / len(gold_turns) if gold_turns else None,
        "turn_recall_all": gold_turns <= turns if gold_turns else None,
        **_purity_metrics(case, gold_turns, gold_sessions, items),
    }


def alternative_context(case, ports: Ports, method: str) -> tuple[str, dict, float]:
    """Build full-history or raw-vector context without paying for consolidation."""
    started = time.perf_counter()
    selected = case.turns
    if method == "naive-rag":
        query = ports.evaluator_embedder.embed_query(case.question, remaining_seconds=30)
        vectors = ports.evaluator_embedder.embed_texts([turn.content for turn in case.turns], remaining_seconds=30)
        ranked = []
        for turn, vector in zip(case.turns, vectors, strict=True):
            ranked.append((sum(a * b for a, b in zip(query, vector, strict=True)), turn))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        selected = tuple(turn for _, turn in ranked[:6])
    context = json.dumps(
        [{"role": turn.role, "content": turn.content, "at": turn.at, "session": turn.session} for turn in selected],
        ensure_ascii=False,
    )
    ordered = [
        {
            "turns": {turn.key},
            "sessions": {turn.session},
            "tokens": max(1, len(turn.content.encode("utf-8")) // 4),
            "is_clue": False,
        }
        for turn in selected
    ]
    metrics = evidence_metrics(
        case, {turn.key for turn in selected}, {turn.session for turn in selected}, items=ordered
    )
    return context, metrics, (time.perf_counter() - started) * 1000


def build_gatekeeper(
    mode: str, *, model_dir: Path | None = None, min_score: float = 0.75, empty_threshold: float = 0.75
) -> tuple[object | None, dict]:
    """Build a shared per-process gatekeeper matching the shipped 4.1.1+ local ONNX path."""
    if mode == "none":
        return None, {"mode": "none"}
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    if mode == "off":
        return CompositeGatekeeper(mode="off"), {"mode": "off"}
    if mode != "onnx":
        raise ValueError(f"unsupported_gatekeeper_mode:{mode}")
    from scope_recall.runtime.local_reranker import (
        LocalOnnxReranker,
        resolve_shared_model_dir,
        warm_local_reranker,
    )

    target_dir = model_dir.expanduser().resolve() if model_dir is not None else resolve_shared_model_dir()
    if not warm_local_reranker(target_dir, timeout_seconds=30.0):
        raise RuntimeError(f"local_onnx_reranker_not_ready:{target_dir}")
    reranker = LocalOnnxReranker.instance(target_dir)

    def score(query: str, documents, budget: float) -> list[float]:
        return reranker.score_pairs(query, documents, remaining_seconds=budget)

    gatekeeper = CompositeGatekeeper(
        mode="auto", local_scorer=score, local_min_score=min_score, local_empty_threshold=empty_threshold
    )
    record = {
        "mode": "onnx",
        "model_dir": str(target_dir),
        "local_min_score": min_score,
        "local_empty_threshold": empty_threshold,
    }
    return gatekeeper, record


PACKET_STYLES = ("raw", "json", "compact", "outline")


def packet_context(packet: dict, style: str) -> str:
    """The recall packet as the answer model reads it.

    ``raw`` is the packet's own JSON, which earlier results were measured with. The other styles render it the way a
    host receives it (``core.session_injection``): canonical JSON, or the compact or outline projection, so a run can
    compare injection formats on the same recall.
    """
    if style == "raw":
        return json.dumps(packet, ensure_ascii=False)
    from scope_recall.core import injection_format
    from scope_recall.core.recall_budget import canonical_render_json

    return canonical_render_json(packet) if style == "json" else injection_format.question(packet, style)


def judge_label(text: str) -> bool:
    """LongMemEval's own rule: a judge reply counts as correct when it contains "yes"."""
    return "yes" in text.lower()


def isolated(run, case, *, cache_only: bool) -> dict:
    """One question's failure is recorded and the split continues; a cache-only run still stops on any error."""
    started = time.perf_counter()
    try:
        return run(case)
    except Exception as exc:
        if cache_only:
            raise
        return {
            "id": case.id,
            "category": case.category,
            "status": "failed",
            "turns": len(case.turns),
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            # Code locations only, innermost last: a ContractError message names a code, not where it was raised.
            "error_at": [
                f"{Path(frame.filename).name}:{frame.lineno} {frame.name}"
                for frame in traceback.extract_tb(exc.__traceback__)[-4:]
            ],
            "answer": None,
            "judge_correct": None,
            "evaluation": {"status": "not_run", "reason": "question_failed"},
            "total_seconds": time.perf_counter() - started,
        }


_REUSED_STORE_INIT_LOCK = threading.Lock()


def _history_key(case) -> str:
    """Stable store directory key for questions that share an identical ordered turn history."""
    return "hist-" + digest([(t.key, t.session, t.role, t.content, t.at) for t in case.turns])[:15]


def _discover_existing_stores(roots: list[Path]) -> dict[str, Path]:
    """Index settled per-question or shared-history store directories by their directory name."""
    found: dict[str, Path] = {}
    for root in roots:
        bases = [root, *sorted(root.glob("stores-*")), *sorted(root.glob("shard-*/stores-*"))]
        for base in bases:
            if not base.is_dir():
                continue
            for candidate in sorted(base.iterdir()):
                if candidate.name not in found and (candidate / "truth" / "memory.sqlite3").is_file():
                    found[candidate.name] = candidate
    return found


def _reused_store_state(lab: Lab) -> dict:
    """Read the settled backend state from an existing store without re-running settle."""
    raw = lab.state()
    failed = sum(count for _, status, _, count in raw["work"] if status == "failed")
    blocked = sum(count for status, _, count in raw["candidates"] if status == "blocked")
    status = "unavailable" if blocked else "failed" if failed else "complete"
    return {"status": status, "reused_store": True, **raw}


def _settle_history_store(
    case,
    *,
    root: Path,
    ports: Ports,
    settle_seconds: float,
) -> tuple[Path, list[dict], dict]:
    """Capture and settle one shared-history store once before replaying its questions."""
    store_dir = root / _history_key(case)
    lab = Lab(store_dir, ports, now=case.turns[0].at, existing=False)
    try:
        admissions = []
        for turn in case.turns:
            receipt = lab.capture(turn)
            if receipt.durability != "persisted":
                admissions.append({"turn": turn.key, "error": receipt.error_code, "gaps": list(receipt.gaps)})
        state = lab.settle(wall_seconds=settle_seconds)
        ports.cache.raise_if_missing()
        return store_dir, admissions, state
    finally:
        lab.close()


def _open_case_lab(
    case,
    *,
    root: Path,
    ports: Ports,
    method: str,
    gatekeeper,
    existing_store: Path | None,
) -> tuple[Lab | None, bool]:
    """Open either a reused settled store (serialized init) or a fresh per-question store."""
    if method != "scope-recall":
        return None, False
    if existing_store is not None:
        with _REUSED_STORE_INIT_LOCK:
            return Lab(existing_store, ports, now=case.turns[0].at, existing=True, gatekeeper=gatekeeper), True
    return Lab(root / digest(case.id)[:20], ports, now=case.turns[0].at, existing=False, gatekeeper=gatekeeper), False


def run_case(  # noqa: PLR0913 - keyword-only settings, one per command-line option of the run
    case,
    *,
    root: Path,
    ports: Ports,
    prompts: dict,
    method: str,
    retrieval_only: bool,
    dataset="longmemeval",
    settle_seconds=900,
    packet_style="raw",
    gatekeeper=None,
    existing_store: Path | None = None,
) -> dict:
    """Capture, settle, recall, answer and judge a question without leaking gold."""
    started = time.perf_counter()
    lab, reused = _open_case_lab(
        case, root=root, ports=ports, method=method, gatekeeper=gatekeeper, existing_store=existing_store
    )
    try:
        admissions = []
        packet, state = None, {"status": "not_required"}
        if lab is not None:
            if reused:
                state = _reused_store_state(lab)
            else:
                for turn in case.turns:
                    receipt = lab.capture(turn)
                    if receipt.durability != "persisted":
                        admissions.append({"turn": turn.key, "error": receipt.error_code, "gaps": list(receipt.gaps)})
                state = lab.settle(wall_seconds=settle_seconds)
                ports.cache.raise_if_missing()
            # The owner is answered from what the store holds when the question is asked, however the queue ended:
            # complete, with work the product gave up on, or still busy when a settle limit ran out (a candidate
            # whose evaluation keeps producing a new revision never settles). Only a missing capability leaves the
            # question unanswered, because then the run measured a broken configuration, not the product.
            if state["status"] == "unavailable":
                return {
                    "id": case.id,
                    "category": case.category,
                    "status": "incomplete",
                    "turns": len(case.turns),
                    "admission_failures": admissions,
                    "backend_state": state,
                    "answer": None,
                    "judge_correct": None,
                    "evaluation": {"status": "not_run", "reason": "pipeline_incomplete"},
                    "total_seconds": time.perf_counter() - started,
                }
            packet, latency = lab.recall(case)
            context = packet_context(packet, packet_style)
            retrieval = score_retrieval(case, lab, packet)
        else:
            context, retrieval, latency = alternative_context(case, ports, method)
        ports.cache.raise_if_missing()
        answer_messages = [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"History:\n{context}\nQuestion date: {case.at}\nQuestion: {case.question}"},
        ]
        answer = verdict = None
        evaluation = {"status": "not_run", "reason": "retrieval_only"}
        if not retrieval_only:
            answer = ports.complete(answer_messages, operation="answer")
            if dataset == "longmemeval":
                template = prompts.get(case.category, prompts["default"])
                judge_prompt = template.format(case.question, case.gold, answer)
                judge = ports.complete([{"role": "user", "content": judge_prompt}], operation="judge")
                verdict = judge_label(judge)
                evaluation = {"status": "scored", "metric": "judge_accuracy", "score": float(verdict)}
            else:
                evaluation = score_local(dataset, case.category, case.gold, answer)
                if evaluation["status"] == "scored" and evaluation["metric"] in BINARY_METRICS:
                    verdict = bool(evaluation["score"])
        ports.cache.raise_if_missing()
        return {
            "id": case.id,
            "category": case.category,
            "status": "complete",
            "turns": len(case.turns),
            "admission_failures": admissions,
            "backend_state": state,
            "retrieval": retrieval,
            "vector_threshold": getattr(lab, "vector_threshold", None),
            "packet": packet,
            "answer": answer,
            "judge_correct": verdict,
            "evaluation": evaluation,
            "answer_prompt_sha256": digest(answer_messages),
            "injected_token_units": len(context.encode()) // 4 + 1,
            "token_measure": "utf8_bytes_div4_estimate",
            "recall_ms": latency,
            "total_seconds": time.perf_counter() - started,
            "query_embedding_network_ms": None if ports.fake else "included_in_recall; separate probe required",
        }
    finally:
        if lab is not None:
            lab.close()


def parse_args() -> argparse.Namespace:
    """Read explicit routes, cache mode and bounded question-worker settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="reuse request cache across separate result directories")
    parser.add_argument("--dataset", choices=["longmemeval", "locomo", "factconsolidation"], default="longmemeval")
    parser.add_argument("--split", choices=["dev", "regression", "sealed", "all"], default="dev")
    parser.add_argument("--category", action="append", default=[], help="filter selected questions to named categories")
    parser.add_argument(
        "--id-prefix", action="append", default=[], help="filter selected questions whose id starts with any prefix"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--shard",
        help="K/N: run only questions K, K+N, K+2N, ... of the selection, so N processes share one split; "
        "merge_shards.py joins their reports",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--settle-seconds", type=float, default=900)
    parser.add_argument("--start-interval-seconds", type=float, default=0)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--approved-endpoint", action="append", default=[])
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--method", choices=["scope-recall", "full-context", "naive-rag"], default="scope-recall")
    parser.add_argument("--gatekeeper", choices=["none", "off", "onnx"], default="none")
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--local-min-score", type=float, default=0.75)
    parser.add_argument("--local-empty-threshold", type=float, default=0.75)
    parser.add_argument(
        "--reuse-stores",
        action="append",
        type=Path,
        default=[],
        help="directory or shard parent with settled stores to replay recall without re-consolidating",
    )
    parser.add_argument(
        "--share-history-stores",
        action="store_true",
        help="settle each distinct turn history once and share it across questions with identical turns",
    )
    parser.add_argument(
        "--injection-format",
        choices=PACKET_STYLES,
        default="raw",
        help="how a scope-recall packet reaches the answer model; raw keeps earlier results reproducible",
    )
    args = parser.parse_args()
    if args.fake == bool(args.config) or (not args.fake and not (args.allow_model_calls or args.cache_only)):
        parser.error("choose --fake, or explicit --config with --allow-model-calls")
    if args.cache_only and not args.retrieval_only:
        parser.error("cache-only commit runs must be retrieval-only")
    if not 1 <= args.workers <= 64:
        parser.error("workers must be between 1 and 64")
    if not math.isfinite(args.settle_seconds) or args.settle_seconds <= 0:
        parser.error("settle-seconds must be finite and positive")
    if not math.isfinite(args.start_interval_seconds) or args.start_interval_seconds < 0:
        parser.error("start-interval-seconds must be finite and not negative")
    if not math.isfinite(args.local_min_score) or not math.isfinite(args.local_empty_threshold):
        parser.error("local reranker thresholds must be finite")
    if args.shard is not None:
        try:
            index, count = (int(part) for part in args.shard.split("/"))
        except ValueError:
            parser.error("shard must be K/N")
        if not 0 <= index < count:
            parser.error("shard must be K/N with 0 <= K < N")
        args.shard = (index, count)
    return args


def _select_cases(
    dataset: str,
    split: str,
    cases: list,
    data_root: Path,
    *,
    categories: list[str] | None = None,
    id_prefixes: list[str] | None = None,
) -> tuple[list, str | None]:
    """Resolve split selection, optional category/prefix filters, and LongMemEval split-manifest hash."""
    if dataset == "longmemeval":
        splits = fixed_splits(cases)
        split_file = data_root / "longmemeval-splits.json"
        text = json.dumps(splits, indent=2) + "\n"
        if split_file.exists():
            if split_file.read_text(encoding="utf-8") != text:
                raise ValueError("frozen split differs")
        else:
            split_file.write_text(text, encoding="utf-8")
        by_id = {case.id: case for case in cases}
        ids = [*splits["dev"], *splits["regression"], *splits["sealed"]] if split == "all" else splits[split]
        selected, split_sha = [by_id[qid] for qid in ids], hashlib.sha256(split_file.read_bytes()).hexdigest()
    elif split == "all":
        selected, split_sha = list(cases), None
    else:
        # Local smoke covers every category rather than taking only the first
        # conversation or the first FactConsolidation hop class.
        selected, split_sha = (
            [next(case for case in cases if case.category == cat) for cat in category_counts(cases)],
            None,
        )
    if categories:
        allowed = set(categories)
        selected = [case for case in selected if case.category in allowed]
    if id_prefixes:
        prefixes = tuple(id_prefixes)
        selected = [case for case in selected if case.id.startswith(prefixes)]
    return selected, split_sha


def main() -> None:
    """Execute a fixed split, with four independent question stores by default."""
    args = parse_args()
    loaders = {
        "longmemeval": (longmemeval, "longmemeval_s_cleaned.json"),
        "locomo": (locomo, "locomo10.json"),
        "factconsolidation": (factconsolidation, "Conflict_Resolution-00000-of-00001.parquet"),
    }
    manifest = verify_inputs(args.data, args.dataset)
    loader, filename = loaders[args.dataset]
    cases = loader(args.data / filename)
    selected, split_sha = _select_cases(
        args.dataset, args.split, cases, args.data, categories=args.category, id_prefixes=args.id_prefix
    )
    if args.limit:
        selected = selected[: args.limit]
    # One runner process keeps about two cores busy, since its question threads share one interpreter; a long
    # split therefore runs as several processes, each taking every N-th question.
    if args.shard:
        selected = selected[args.shard[0] :: args.shard[1]]
    args.output.mkdir(parents=True, exist_ok=True)
    cache = RequestCache(args.cache or args.output / "requests.sqlite3", only=args.cache_only)
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
    ports = Ports(cache, config, approved=args.approved_endpoint, ledger_root=args.output)
    gatekeeper, gatekeeper_record = (
        build_gatekeeper(
            args.gatekeeper,
            model_dir=args.reranker_model_dir,
            min_score=args.local_min_score,
            empty_threshold=args.local_empty_threshold,
        )
        if args.method == "scope-recall"
        else (None, {"mode": "none"})
    )
    prompts = official_prompts(args.data / "lme-evaluate-qa.py.txt") if args.dataset == "longmemeval" else {}
    started = time.perf_counter()
    existing_stores = _discover_existing_stores(args.reuse_stores) if args.reuse_stores else {}

    def lookup_store(case) -> Path | None:
        return existing_stores.get(digest(case.id)[:20]) or existing_stores.get(_history_key(case))

    if args.reuse_stores and not args.share_history_stores and args.method == "scope-recall":
        missing = [case.id for case in selected if lookup_store(case) is None]
        if missing:
            raise SystemExit(f"missing_reused_stores:{len(missing)}:{missing[:3]}")
    stores = args.output / f"stores-{time.time_ns()}"
    needs_new_stores = args.method == "scope-recall" and any(lookup_store(case) is None for case in selected)
    if needs_new_stores:
        stores.mkdir()
    if args.share_history_stores and args.method == "scope-recall":
        missing_histories: dict[str, object] = {}
        for case in selected:
            if lookup_store(case) is None:
                missing_histories.setdefault(_history_key(case), case)
        if missing_histories:
            with ThreadPoolExecutor(max_workers=min(args.workers, len(missing_histories))) as settle_pool:
                settled = list(
                    settle_pool.map(
                        lambda item: (
                            item[0],
                            _settle_history_store(
                                item[1], root=stores, ports=ports, settle_seconds=args.settle_seconds
                            ),
                        ),
                        missing_histories.items(),
                    )
                )
            for hkey, (store_dir, _admissions, _state) in settled:
                existing_stores[hkey] = store_dir

    def execute(indexed):
        index, case = indexed
        # The first wave starts one question at a time, so its captures and embeddings do not all reach the
        # providers in the same few seconds; later questions start whenever a worker frees up.
        if index < args.workers and index * args.start_interval_seconds > 0:
            time.sleep(index * args.start_interval_seconds)
        return isolated(
            lambda one: run_case(
                one,
                root=stores,
                ports=ports,
                prompts=prompts,
                method=args.method,
                retrieval_only=args.retrieval_only,
                dataset=args.dataset,
                settle_seconds=args.settle_seconds,
                packet_style=args.injection_format,
                gatekeeper=gatekeeper,
                existing_store=lookup_store(one),
            ),
            case,
            cache_only=cache.only,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(execute, enumerate(selected)))
    cache.raise_if_missing()
    incomplete = [row for row in results if row["status"] != "complete"]
    results = [row for row in results if row["status"] == "complete"]
    scores = summarize(results, incomplete, fake=args.fake, retrieval_only=args.retrieval_only)
    retrieval_summary = summarize_retrieval(results)
    report = {
        "schema": "public-bench/1",
        "mode": "fake-smoke" if args.fake else "live",
        "dataset": args.dataset,
        "dataset_manifest": manifest,
        "split": args.split,
        "split_manifest_sha256": split_sha,
        "method": args.method,
        "injection_format": args.injection_format,
        "gatekeeper": gatekeeper_record,
        "shard": f"{args.shard[0]}/{args.shard[1]}" if args.shard else None,
        "retrieval_only": args.retrieval_only,
        "models": ports.config,
        "official_judge_prompts_sha256": digest(prompts) if prompts else None,
        "corpus_categories": category_counts(cases),
        "selected_categories": category_counts(selected),
        "questions": len(selected),
        "completed_questions": len(results),
        "pipeline_states": dict(Counter((row.get("backend_state") or {}).get("status") for row in results)),
        "results": results,
        "incomplete_results": incomplete,
        "workers": args.workers,
        "settle_seconds": args.settle_seconds,
        "start_interval_seconds": args.start_interval_seconds,
        "total_seconds": time.perf_counter() - started,
        "cache": {"hits": cache.hits, "misses": cache.misses, "operations": dict(cache.operations)},
        "retrieval_summary": retrieval_summary,
        "scoring": scores,
        "accuracy": scores["accuracy"],
        "accuracy_ci95": wilson(round(scores["accuracy"] * len(results)), len(results))
        if scores["accuracy"] is not None
        else None,
        "quality_claim": "none"
        if args.fake
        else "within-run comparison only; configured answer model and dataset-specific evaluator",
    }
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"results", "dataset_manifest"}}))
    if incomplete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
