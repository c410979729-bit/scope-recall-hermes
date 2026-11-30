#!/usr/bin/env python3
"""Compare gatekeeper modes on the existing synthetic recall benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import operator
import os
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from scope_recall.runtime.local_reranker import LocalRerankerError, resolve_shared_model_dir

MODES = ("none", "off", "onnx", "onnx_timed")


def default_model_dir() -> Path | None:
    """Resolve the local ONNX reranker directory on demand without probing host paths at import time."""
    override = os.environ.get("SCOPE_RECALL_BENCH_MODEL_DIR")
    if override:
        return Path(override)
    try:
        return resolve_shared_model_dir()
    except (LocalRerankerError, OSError, ValueError):
        return None


HOOK_SECONDS = 1.8
QUALITY_SECONDS = 15.0
LOCAL_THRESHOLD = 0.75

AUTO_METRICS = (
    (
        "all",
        (
            "r@1",
            "r@3",
            "r@6",
            "mrr",
            "ndcg@10",
            "answered",
            "abstention_balanced_accuracy",
            "outdated_above_current",
            "leaks",
            "tokens p50/p95",
            "ms p50/p95",
        ),
    ),
    ("single_fact", ("r@1", "r@3")),
    ("preference", ("r@1", "r@3", "r@6", "answered")),
    ("temporal", ("r@3", "answered")),
    ("knowledge_update", ("r@1", "r@3", "old>new")),
    ("aggregation", ("r@6", "answered")),
    ("multi_hop", ("r@3", "mrr", "answered")),
    ("assistant_said", ("r@1", "answered")),
)
EXPLICIT_METRICS = (("all", ("r@1", "r@3", "mrr")), ("single_fact", ("r@1",)))
NEGATIVES = ("other_project", "assistant", "other_day", "hypothetical", "negated", "one_common_term")
CLAIMS = ("assistant", "negated", "hypothetical", "quoted", "tool", "answer")
QUALITY_LIMITS = (
    ("all", "answered", ">=", 0.94),
    ("preference", "recall@3", ">=", 0.625),
    ("single_fact", "recall@1", ">=", 0.75),
    ("multi_hop", "recall@3", ">=", 0.50),
    ("temporal", "answered", "==", 1.0),
    ("all", "outdated_above_current", "<=", 0.1333),
    ("negative_above_answer", "other_project", "<=", 0.15),
    ("negative_above_answer", "assistant", "<=", 0.42),
    ("negative_above_answer", "other_day", "<=", 0.10),
)
COMPARE = {"==": operator.eq, ">=": operator.ge, "<=": operator.le}


class MeasuredGatekeeper:
    """Record public verdicts and give the quality pass an independent model deadline."""

    def __init__(self, gatekeeper, *, quality: bool = False) -> None:
        self.gatekeeper = gatekeeper
        self.quality = quality
        self.verdicts: Counter[str] = Counter()
        self.fallbacks: Counter[str] = Counter()

    def evaluate(self, request, *, remaining_seconds: float):
        """Forward one admitted batch, tracking backend and any reported fallback."""
        budget = max(remaining_seconds, QUALITY_SECONDS) if self.quality else remaining_seconds
        verdict = self.gatekeeper.evaluate(request, remaining_seconds=budget)
        self.verdicts[verdict.backend] += 1
        if verdict.fallback_reason:
            self.fallbacks[verdict.fallback_reason] += 1
        return verdict


def local_gatekeeper(model_dir: Path, *, timed: bool = False) -> MeasuredGatekeeper:
    """Build the real local-only gatekeeper, deferring all model reads until scoring."""
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    score_pairs = onnx_score(model_dir)

    def score(query, documents, budget):
        seconds = budget if timed else max(budget, QUALITY_SECONDS)
        return score_pairs(query, documents, seconds)

    gatekeeper = CompositeGatekeeper(
        mode="auto", local_scorer=score, local_min_score=LOCAL_THRESHOLD, local_empty_threshold=LOCAL_THRESHOLD
    )
    return MeasuredGatekeeper(gatekeeper, quality=not timed)


def _gatekeeper(mode: str, model_dir: Path):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    if mode == "none":
        return None
    if mode == "off":
        return MeasuredGatekeeper(CompositeGatekeeper(mode="off"))
    return local_gatekeeper(model_dir, timed=mode == "onnx_timed")


def _measure(bench, world, store, mode: str, model_dir: Path) -> dict:
    gatekeeper = _gatekeeper(mode, model_dir)
    timed = mode == "onnx_timed"
    if gatekeeper is not None:
        # Gatekeeper ownership is on this store's pipeline. Keep the original bench's
        # candidate observer and use its existing packet compiler and scoring rules.
        store.core.gatekeeper = store.core.recall_pipeline.gatekeeper = gatekeeper
    if timed:
        store.core.config = replace(store.core.config, auto_recall_seconds=HOOK_SECONDS)

    claims = {"qualification": store.qualification(), "active_claims_on": store.active_claims_on()}
    store.clock.realtime = timed
    results = {}
    for path in bench.PATHS:
        rows = []
        for q in world.questions:
            answer = store.ask(q, path)
            rows.append(replace(bench.outcome(q, answer, store.scope_of), ms=answer.ms))
        results[path] = rows

    report = bench.report(world, store, results, claims)
    report["gatekeeper"] = {
        "backends": dict(gatekeeper.verdicts) if gatekeeper else {},
        "fallbacks": dict(gatekeeper.fallbacks) if gatekeeper else {},
    }
    report["timing"] = {
        "clock": "monotonic" if timed else "deterministic_deadlines_measured_in_wall_time",
        "auto_budget_seconds": store.core.config.auto_recall_seconds,
        "minimum_model_budget_seconds": QUALITY_SECONDS if mode == "onnx" else None,
    }
    if timed:
        report["timing"]["first_auto_packet_ms"] = round(results["auto"][0].ms, 1)
    for index, q in enumerate(report["questions"]):
        for path, rows in results.items():
            q[path].update(ms=round(rows[index].ms, 3), tokens=rows[index].tokens)
    return report


def _limit(name: str, actual, relation: str, target) -> dict:
    passed = actual is not None and COMPARE[relation](actual, target)
    return dict(name=name, actual=actual, relation=relation, target=target, status="PASS" if passed else "FAIL")


def _checks(mode: str, report: dict) -> list[dict]:
    checks = [
        _limit("assistant active claims", report["active_claims_on"].get("assistant", 0), "==", 0),
        _limit("leaks (both paths)", report["leaks"], "==", 0),
    ]
    if mode == "onnx":
        local_verdicts = report["gatekeeper"]["backends"].get("local_onnx", 0)
        checks.append(_limit("real local ONNX verdicts", local_verdicts, ">=", 1))
        auto = report["paths"]["auto"]
        blocks = auto | {"negative_above_answer": auto["all"].get("negative_above_answer", {})}
        checks.extend(
            _limit(f"auto {block} {metric}", blocks[block].get(metric), op, target)
            for block, metric, op, target in QUALITY_LIMITS
        )
    if mode == "onnx_timed":
        hook = report["hook"]
        checks.extend(
            (
                _limit("hook fallback controls and zero raw noise", hook["fallbacks_passed"], "==", True),
                _limit("cold hook ms", hook["cold"]["ms"], "<=", HOOK_SECONDS * 1000),
            )
        )
    return checks


def _cell(value) -> str:
    if value is None:
        return "—"
    return f"{value:g}" if isinstance(value, float) else str(value)


def _metric(block: dict, name: str) -> str:
    if name in {"tokens p50/p95", "ms p50/p95"}:
        prefix = "packet_tokens" if name.startswith("tokens") else "latency_ms"
        return " / ".join(_cell(block.get(f"{prefix}_p{p}")) for p in (50, 95))
    key = "outdated_above_current" if name == "old>new" else name
    if key.startswith("r@"):
        key = f"recall{key[1:]}"
    return _cell(block.get(key))


def _rows(report: dict):
    for path, blocks in (("auto", AUTO_METRICS), ("explicit", EXPLICIT_METRICS)):
        for block, names in blocks:
            for name in names:
                yield f"{path} {block} {name}", _metric(report["paths"][path][block], name)
    above = report["paths"]["auto"]["all"].get("negative_above_answer", {})
    for key in NEGATIVES:
        yield f"auto negative_above_answer {key}", _cell(above.get(key))
    for key in CLAIMS:
        yield f"active_claims_on {key}", _cell(report["active_claims_on"].get(key, 0))


def _print_report(reports: dict, *, comparable: bool) -> None:
    for mode, report in reports.items():
        problems = report["regressions"]
        label = "" if comparable else " (benchmark worlds differ)"
        print(f"\n{mode} — baseline.regressions() returned {len(problems)} result(s){label}")
        for problem in problems:
            print(f"- {problem}")
    values = {mode: dict(_rows(report)) for mode, report in reports.items()}
    print("\n| Metric | " + " | ".join(reports) + " |")
    print("| --- |" + " ---: |" * len(reports))
    for name in next(iter(values.values())):
        print(f"| {name} | " + " | ".join(rows[name] for rows in values.values()) + " |")
    print("\n| Mode | Hard limit | Measured | Required | Result |")
    print("| --- | --- | ---: | ---: | --- |")
    for mode, report in reports.items():
        for check in report["checks"]:
            print(
                f"| {mode} | {check['name']} | {_cell(check['actual'])} | "
                f"{check['relation']} {_cell(check['target'])} | {check['status']} |"
            )
    if "onnx_timed" in reports:
        hook = reports["onnx_timed"]["hook"]
        print("\n| Hook scenario | ms | Backend | Fallback | Packets | Packet raw noise | Hook raw noise |")
        print("| --- | ---: | --- | --- | ---: | ---: | ---: |")
        for name, trial in {"cold": hook["cold"], **hook["fallbacks"]}.items():
            print(
                f"| {name} | {trial['ms']:.1f} | {_cell(trial['backend'])} | {_cell(trial['fallback_reason'])} | "
                f"{trial['packet_count']} | {trial['packet_leaks']} | {trial['hook_leaks']} |"
            )
        print(
            f"\nWhole hook ms p50/p95: {hook['latency_ms_p50']} / {hook['latency_ms_p95']} "
            f"({len(hook['samples'])} turns including cold)"
        )
        print(f"Warm hook ms p50/p95: {hook['warm_latency_ms_p50']} / {hook['warm_latency_ms_p95']}")


def _checkout_revision(checkout: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _checkout_is_dirty(checkout: Path) -> bool:
    """Include staged, unstaged and untracked changes in the benchmark provenance."""
    return bool(
        subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain=v1", "--untracked-files=normal"], cwd=checkout
        ).strip()
    )


def _collect(bench, modes: tuple[str, ...], split: str, model_dir: Path) -> dict:
    revision = _checkout_revision(bench.CHECKOUT)
    git_dirty = _checkout_is_dirty(bench.CHECKOUT)
    baseline_bytes = bench.BASELINE.read_bytes()
    baseline = json.loads(baseline_bytes)
    world = bench.build_world(split, scale=1)
    comparable = world.fingerprint() == baseline["world"]
    scratch = os.environ.get("SCOPE_RECALL_TEST_BOUNDARY_PARENT")
    if scratch:
        Path(scratch).mkdir(parents=True, exist_ok=True)
    reports = {}
    for mode in sorted(modes, key=lambda name: name != "onnx_timed"):
        with TemporaryDirectory(prefix="scope-recall-compare-", dir=scratch) as tmp:
            root = Path(tmp)
            # The real hook must make the process's first call to the lazy model.
            hook = _measure_hook(root / "hook", model_dir) if mode == "onnx_timed" else None
            store = bench.BenchStore(world, root)
            try:
                report = _measure(bench, world, store, mode, model_dir)
            finally:
                store.close()
                if not store.core.recall_diagnostics.close(timeout=5):
                    raise RuntimeError("benchmark diagnostics did not close")
        if hook is not None:
            report["hook"] = hook
        report["regressions"] = bench.regressions(report, baseline)
        report["checks"] = _checks(mode, report)
        reports[mode] = report
    return {
        "checkout_revision": revision,
        "git_dirty": git_dirty,
        "model_dir": str(model_dir.resolve()),
        "model_threads": 4,
        "local_min_score": LOCAL_THRESHOLD,
        "local_empty_threshold": LOCAL_THRESHOLD,
        "split": split,
        "baseline": {
            "world": baseline["world"],
            "sha256": hashlib.sha256(baseline_bytes).hexdigest(),
            "comparable": comparable,
        },
        "modes": {mode: reports[mode] for mode in modes},
    }


def main() -> int:
    """Run the modes, optionally freeze the full JSON, and return 1 on comparison failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--modes", default="none,onnx", help=f"comma-separated choices: {', '.join(MODES)}")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    modes = tuple(part.strip() for part in args.modes.split(","))
    if len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        parser.error("--modes requires distinct mode names from the listed choices")
    model_dir = args.model_dir if args.model_dir is not None else default_model_dir()
    if model_dir is None:
        parser.error("--model-dir is required when the shared model directory cannot be resolved")

    # The existing standalone benchmark binds scope_recall to its own checkout.
    import recall_bench as bench

    if args.json_out and bench.is_baseline(args.json_out):
        parser.error("--json-out cannot overwrite baseline.json")
    result = _collect(bench, modes, args.split, model_dir)
    if args.json_out:
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    comparable = result["baseline"]["comparable"]
    _print_report(result["modes"], comparable=comparable)
    return int(
        any(
            (comparable and report["regressions"]) or any(c["status"] == "FAIL" for c in report["checks"])
            for report in result["modes"].values()
        )
    )


_NOISE = "violet turnips"
_QUERY = "What is the deployment port for Orchard?"
Scorer = Callable[[str, Sequence[str], float], list[float]]


@dataclass
class TimedHookResult:
    """Observe the provider call, released packet and serialized hook output for one turn."""

    ms: float = 0.0
    scorer_budgets: list[float] = field(default_factory=list)
    saw_noise_candidate: bool = False
    backend: str | None = None
    fallback_reason: str | None = None
    packet_count: int = 0
    packet_leaks: int = 0
    hook_leaks: int = 0


def onnx_score(model_dir: Path) -> Scorer:
    """Adapt the lazy process-local reranker to the composite scorer signature."""
    from scope_recall.runtime.local_reranker import LocalOnnxReranker

    reranker = LocalOnnxReranker.instance(model_dir, 4)

    def score(query: str, documents: Sequence[str], budget: float) -> list[float]:
        return reranker.score_pairs(query, documents, remaining_seconds=budget)

    return score


def timed_hook_trial(root: Path, score: Scorer | None, *, session: str = "TEST-reader") -> TimedHookResult:
    """Run one captured prompt with a 1.8-second whole-hook deadline on a fresh store."""
    from scope_recall.adapters.clients import CodexHookHandler, install_codex_scope_recall
    from scope_recall.adapters.clients.identity import resolve_runtime_audience, trusted_context
    from scope_recall.adapters.runtime_wiring import TrustedHostRuntime
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    result = TimedHookResult()

    def observed_score(query: str, documents: Sequence[str], budget: float) -> list[float]:
        result.scorer_budgets.append(budget)
        result.saw_noise_candidate |= any(_NOISE in document for document in documents)
        assert score is not None
        return score(query, documents, budget)

    class ObservedGatekeeper(CompositeGatekeeper):
        def evaluate(self, request, *, remaining_seconds):
            if score is None:
                result.saw_noise_candidate |= any(_NOISE in candidate.text_view for candidate in request.candidates)
            verdict = super().evaluate(request, remaining_seconds=remaining_seconds)
            result.backend = verdict.backend
            result.fallback_reason = verdict.fallback_reason
            return verdict

    class ObservedCore(MemoryCore):
        def recall_packet(self, context, request, **options):
            packet = super().recall_packet(context, request, **options)
            result.packet_count += 1
            result.packet_leaks += _NOISE in json.dumps(packet, ensure_ascii=False)
            return packet

    project = root / "project"
    project.mkdir(parents=True)
    config, _installed = install_codex_scope_recall(root / "entry", project_root=project)
    core = ObservedCore(
        CoreConfig(config.to_binding(), auto_recall_seconds=HOOK_SECONDS),
        gatekeeper=ObservedGatekeeper(
            mode="auto",
            local_scorer=observed_score if score is not None else None,
            local_min_score=0.75,
            local_empty_threshold=0.75,
        ),
    )
    audience = resolve_runtime_audience(config, str(project))
    old = trusted_context(config, audience, session_id="TEST-previous-conversation")
    now = core.clock.utc_now()
    receipt = core.record_event(
        old,
        {
            "protocol_version": "1.1",
            "source_event_key": "TEST-previous-conversation/m1",
            "source_revision": 1,
            "origin": "human_direct",
            "role": "user",
            "content": f"The Orchard deployment port review moved to Friday. The warehouse counted {_NOISE}.",
            "occurred_at": now,
            "recorded_at": now,
            "time_precision": "instant",
            "capture_state": "complete",
            "evidence_refs": [],
        },
        scope_id=audience.capture_scope_id,
        remaining_seconds=2,
    )
    if not receipt.event_refs:
        raise RuntimeError("the hook probe did not capture its synthetic source")
    runtime = TrustedHostRuntime(core, _hook_processing_seconds=HOOK_SECONDS)
    payload = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": session,
        "turn_id": "TEST-timed-prompt",
        "cwd": str(project),
        "prompt": _QUERY,
    }
    measured_at = time.perf_counter()
    started = time.monotonic()
    handler = CodexHookHandler(config, host_runtime=runtime, hook_started_at=started)
    try:
        answer = handler.handle_payload(payload, local_record=False)
        serialized = json.dumps(answer, ensure_ascii=False)
        result.ms = (time.perf_counter() - measured_at) * 1000
        result.hook_leaks = int(_NOISE in serialized)
    finally:
        handler.close()
        # A queued diagnostic can otherwise hold the disposable SQLite file open on Windows.
        if not core.recall_diagnostics.close(timeout=5):
            raise RuntimeError("hook diagnostics did not close")
    return result


def timed_onnx_hook_trials(root: Path, model_dir: Path, *, samples: int = 5) -> list[TimedHookResult]:
    """Record the first model call and later turns in a process with no prior ONNX scoring."""
    scorer = onnx_score(model_dir)
    return [timed_hook_trial(root / f"turn-{index + 1}", scorer) for index in range(samples)]


def timed_hook_fallbacks(root: Path) -> dict[str, TimedHookResult]:
    """Use a positive control, absent model files and a scorer consuming its actual allowance."""

    def approves_all(_query: str, documents: Sequence[str], _budget: float) -> list[float]:
        return [0.99] * len(documents)

    def times_out(_query: str, _documents: Sequence[str], budget: float) -> list[float]:
        time.sleep(budget)
        raise TimeoutError("synthetic scorer exhausted its allotted time")

    def raises_error(_query: str, _documents: Sequence[str], _budget: float) -> list[float]:
        raise RuntimeError("synthetic inference error")

    return {
        "control": timed_hook_trial(root / "control", approves_all),
        "unavailable": timed_hook_trial(root / "unavailable", onnx_score(root / "absent-model")),
        "timeout": timed_hook_trial(root / "timeout", times_out),
        "error": timed_hook_trial(root / "error", raises_error),
    }


def hook_fallbacks_pass(results: dict[str, TimedHookResult]) -> bool:
    """Require an observable raw candidate and an actual safe fallback packet for each failure."""
    control = results["control"]
    return (
        all(trial.saw_noise_candidate and trial.packet_count >= 1 for trial in results.values())
        and all(_hook_scorer_called_as_expected(name, trial) for name, trial in results.items())
        and control.backend == "local_onnx"
        and control.packet_leaks >= 1
        and control.hook_leaks == 1
        and all(
            trial.backend == "clue_fallback" and trial.packet_leaks == trial.hook_leaks == 0
            for name, trial in results.items()
            if name != "control"
        )
        and results["unavailable"].fallback_reason in {"local_reranker_model_not_ready", "local_reranker_deps_missing"}
        and results["timeout"].fallback_reason == "timeout"
        and results["error"].fallback_reason == "backend_error"
    )


def _hook_scorer_called_as_expected(name: str, trial: TimedHookResult) -> bool:
    """The backend-less control must reach the gate without ever invoking a scorer."""
    if name == "no_backend":
        return not trial.scorer_budgets and trial.fallback_reason == "backend_unavailable"
    return bool(trial.scorer_budgets) and all(0 < budget < HOOK_SECONDS for budget in trial.scorer_budgets)


def _measure_hook(root: Path, model_dir: Path) -> dict:
    """Capture actual hook latency separately from the benchmark's packet latency."""
    samples = timed_onnx_hook_trials(root / "onnx", model_dir)
    fallbacks = timed_hook_fallbacks(root / "fallback")
    fallbacks["no_backend"] = timed_hook_trial(root / "fallback" / "no-backend", None)
    ordered = sorted(sample.ms for sample in samples)
    warm = sorted(sample.ms for sample in samples[1:])
    # Five total turns and four warm turns use nearest-rank percentiles.
    return {
        "budget_seconds": HOOK_SECONDS,
        "cold": asdict(samples[0]),
        "samples": [asdict(sample) for sample in samples],
        "latency_ms_p50": round(ordered[2], 1),
        "latency_ms_p95": round(ordered[-1], 1),
        "warm_latency_ms_p50": round(warm[1], 1),
        "warm_latency_ms_p95": round(warm[-1], 1),
        "fallbacks": {name: asdict(trial) for name, trial in fallbacks.items()},
        "fallbacks_passed": hook_fallbacks_pass(fallbacks),
    }


if __name__ == "__main__":
    raise SystemExit(main())
