"""CLI entry for bounded v1.1 install, doctor, and uninstall flows."""

# ruff: noqa: E402 -- Numerical defaults must precede imports that can load NumPy.

from __future__ import annotations

import argparse
import io
import json
import math
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from scope_recall.core.process_environment import configure_numeric_threads

configure_numeric_threads()

from scope_recall.contracts import ContractError
from scope_recall.core.failure_policy import TERMINAL_FAILURES
from scope_recall.core.schema import (
    SCHEMA_VERSION,
    STATEMENTS,
    UPGRADE_CHAIN,
    source_session_index_present,
)
from scope_recall.core.storage import SQLiteStorage
from scope_recall.core.store_upgrade import read_upgrade_state
from scope_recall.core.truth_connection import connect_truth_database
from scope_recall.core.writer_lease import TruthWriterBusyError, TruthWriterLease
from scope_recall.host_registry import ENTRY_HOSTS, INSTALL_HOSTS

from .backup import BackupError, sqlite_busy
from .candidate_flow import summarize as summarize_candidate_flow
from .compact_store import add_arguments as _add_compact_store_arguments
from .compact_store import compact_store
from .doctor import run_doctor
from .doctor_store import read_journal_mode, recorded_schema_under_stale_header, schema_on_disk
from .install import InstallError, apply_install, apply_uninstall, default_target, plan_install, plan_uninstall
from .install_common import absolute
from .install_hermes import LOCAL_PLATFORM_CHOICES
from .store_snapshot import SNAPSHOT_OPERATIONAL_MESSAGES


def _emit(payload: dict) -> None:
    """Write one UTF-8 JSON receipt, including when the caller redirects a legacy Windows stream."""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    stream = getattr(sys.stdout, "buffer", None)
    if stream is None:
        sys.stdout.write(text)
    else:
        stream.write(text.encode("utf-8", errors="backslashreplace"))


def _path(value: str, field: str) -> Path:
    return absolute(value, field, error=SystemExit).resolve()


def _optional_path(value: str | None, field: str) -> Path | None:
    return _path(value, field) if value else None


def _interpreter(value: str | None, field: str) -> Path | None:
    """An interpreter path as given, never resolved: a POSIX venv's ``bin/python`` is a symlink to the base
    interpreter, which cannot import this package.  The installer and the doctor check the chain."""
    return absolute(value, field, error=SystemExit) if value else None


# Sub-commands with their own parser: the first token routes to them before the
# maintenance parser runs, and the stubs registered below only make ``--help``
# list them.  Their modules load on demand to keep the common commands quick.
def _setup(argv: list[str]) -> int:
    from .setup import main

    return main(argv[1:])


def _upgrade_cli(argv: list[str]) -> int:
    from .upgrade_cli import main

    return main(argv)


def _package_upgrade(argv: list[str]) -> int:
    from .package_upgrade import main

    return main(argv[1:])


def _autostart(argv: list[str]) -> int:
    from .autostart import main

    return main(argv[1:])


def _shared(argv: list[str]) -> int:
    from .shared import main

    return main(argv)


def _resident(argv: list[str]) -> int:
    from .resident import main

    return main(argv[1:])


def _restore(argv: list[str]) -> int:
    from .restore import main

    return main(argv[1:])


def _backup_cli_entry(argv: list[str]) -> int:
    from .backup_cli import main

    return main(argv)


def _memory(argv: list[str]) -> int:
    from .memory import main

    return main(argv[1:])


def _approve_local_account(argv: list[str]) -> int:
    """Route explicit local approval without opening an agent or a memory request."""
    from .local_account import main

    return main(argv[1:])


def _private(argv: list[str]) -> int:
    from .private import main

    return main(argv[1:])


def _ui(argv: list[str]) -> int:
    from .ui import main

    return main(argv[1:])


def _replay_sessions(argv: list[str]) -> int:
    from .replay_sessions import main

    return main(argv[1:])


def _release_budget_reservations(argv: list[str]) -> int:
    from .budget import main

    return main(argv[1:])


def _source_review(argv: list[str]) -> int:
    from .source_review import main

    return main(argv)


_DELEGATED: dict[str, tuple[str, Callable[[list[str]], int]]] = {
    "approve-local-account": (
        "approve the current OS account for a selected local installation",
        _approve_local_account,
    ),
    "release-budget-reservations": ("preview or release uncertain auxiliary charges", _release_budget_reservations),
    "review-sources": ("preview and decide a batch of pending source reviews as the local owner", _source_review),
    "injection-policy": ("inspect or set the store's optional owner quote exception", _source_review),
    "replay-sessions": ("preview or recover missed host session records", _replay_sessions),
    "ui": ("open the local owner's memory management page", _ui),
    "memory": ("browse, correct, mute or forget memories as the local store owner", _memory),
    "private": (
        "turn private full or read-only capture and recall on or off for a session, project or the whole store",
        _private,
    ),
    "setup": ("discover, plan, confirm and configure local memory", _setup),
    "migrate": ("prepare, resume, verify and index a legacy migration job", _upgrade_cli),
    "package-upgrade": ("offline wheel replacement after stopping all target writers", _package_upgrade),
    "autostart": (
        "plan, enable, pause or remove a bounded background wake (a Windows task, elsewhere a timer of your own)",
        _autostart,
    ),
    "init-shared": ("create a shared store, the one store every agent attaches to", _shared),
    "attach": ("make a host's home an entry of a shared store, with the grants it had", _shared),
    "detach": ("stop a home being an entry of a shared store; its memories stay", _shared),
    "grants": ("show an attached entry's grants, or change them from an edited copy", _shared),
    "adopt": ("record the directory a copied shared store now lives in", _shared),
    "entries": ("list a shared store's entries and when each was last heard from", _shared),
    "import-entry": ("copy an entry's own store, moved aside at attach, into its shared store", _shared),
    "resident": ("see or stop an entry's resident prompt recall server, as before a package upgrade", _resident),
    "backup": ("create or verify consistent snapshot or full backup bundle", _backup_cli_entry),
    "restore": ("go back to a snapshot backup took, keeping every deletion made since", _restore),
}


def _run_core(
    args: argparse.Namespace,
    call: Callable[[Any, Any], dict],
    *,
    failed: Callable[[dict], bool] = lambda receipt: False,
) -> int:
    """Open the bound core for one maintenance call; contract and config failures exit 2."""
    from scope_recall.contracts import ContractError
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.runtime.worker_entry import load_config

    try:
        config = load_config(_path(args.config, "config"))
        receipt = call(MemoryCore(CoreConfig(config.binding)), config)
    except ContractError as exc:
        _emit({"status": "error", "code": exc.code, "field": exc.field})
        return 2
    except (ValueError, OSError):
        _emit({"status": "error", "code": "CONFIG_INVALID"})
        return 2
    _emit(receipt)
    return 1 if failed(receipt) else 0


def _add_page_arguments(parser: argparse.ArgumentParser, *, limit: int) -> None:
    parser.add_argument("--config", required=True)
    parser.add_argument("--after-ref", default="")
    parser.add_argument("--limit", type=int, default=limit)


def _add_repair_arguments(parser: argparse.ArgumentParser) -> None:
    _add_page_arguments(parser, limit=16)


def _repair_claim_frames(args: argparse.Namespace) -> int:
    return _run_core(
        args,
        lambda core, config: core.operations.repair_claim_frames(
            config.context(), after_ref=args.after_ref, limit=args.limit, remaining_seconds=config.request_seconds
        ),
        failed=lambda receipt: bool(receipt["errors"]),
    )


def _add_requalify_arguments(parser: argparse.ArgumentParser) -> None:
    _add_page_arguments(parser, limit=16)
    parser.add_argument("--apply", action="store_true", help="write the new verdicts; without it nothing is changed")


def _requalify(args: argparse.Namespace) -> int:
    return _run_core(
        args,
        lambda core, config: core.operations.requalify_claims(
            config.context(),
            after_ref=args.after_ref,
            limit=args.limit,
            dry_run=not args.apply,
            remaining_seconds=config.request_seconds,
        ),
    )


def _retire_rootless(args: argparse.Namespace) -> int:
    return _run_core(
        args,
        lambda core, config: core.operations.retire_rootless_proposals(
            config.context(),
            after_ref=args.after_ref,
            limit=args.limit,
            dry_run=not args.apply,
            remaining_seconds=config.request_seconds,
        ),
    )


def _restore_displaced(args: argparse.Namespace) -> int:
    return _run_core(
        args,
        lambda core, config: core.operations.restore_displaced_values(
            config.context(),
            after_ref=args.after_ref,
            limit=args.limit,
            dry_run=not args.apply,
            remaining_seconds=config.request_seconds,
        ),
    )


def _retire_invalid_aliases(args: argparse.Namespace) -> int:
    return _run_core(
        args,
        lambda core, config: core.operations.retire_invalid_aliases(
            config.context(),
            after_ref=args.after_ref,
            limit=args.limit,
            dry_run=not args.apply,
            remaining_seconds=config.request_seconds,
        ),
    )


#: Seconds between two pages of ``unindex-withheld-outputs --until-done``.
_UNINDEX_PAGE_PAUSE = 0.2


def _add_unindex_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True)
    parser.add_argument("--after-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--until-done", action="store_true", help="go on page after page, each its own transaction")
    parser.add_argument("--apply", action="store_true", help="drop the postings; without it nothing is changed")


def _unindex_withheld(args: argparse.Namespace) -> int:
    def pages(core, config) -> dict:
        total = {
            "dry_run": not args.apply,
            "pages": 0,
            "sources": 0,
            "postings": 0,
            "next_after_id": args.after_id,
            "more": True,
        }
        while total["more"]:
            if total["pages"]:
                # Each page holds the store's writer lease; captures waiting for it get it between pages.
                time.sleep(_UNINDEX_PAGE_PAUSE)
            page = core.operations.unindex_withheld_outputs(
                config.context(),
                after_id=total["next_after_id"],
                limit=args.limit,
                dry_run=not args.apply,
                remaining_seconds=config.request_seconds,
            )
            total.update(
                pages=total["pages"] + 1,
                sources=total["sources"] + page["sources"],
                postings=total["postings"] + page["postings"],
                next_after_id=page["next_after_id"],
                more=page["more"],
            )
            if not args.until_done:
                break
        return total

    return _run_core(args, pages)


def _add_retry_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument(
        "--include-terminal",
        action="store_true",
        help=f"also re-run the by-design failures ({', '.join(sorted(TERMINAL_FAILURES))})",
    )
    parser.add_argument("--apply", action="store_true", help="write the re-opened rows; without it nothing is changed")


def _retry_failures(args: argparse.Namespace) -> int:
    def retry(core, config):
        from scope_recall.adapters.clients.ledger import retry_given_up

        receipt = core.operations.retry_failed_work(
            config.context(),
            limit=args.limit,
            include_terminal=args.include_terminal,
            dry_run=not args.apply,
            remaining_seconds=config.request_seconds,
        )
        receipt["transcript_replay"] = retry_given_up(
            config.binding, limit=args.limit, dry_run=not args.apply, include_terminal=args.include_terminal
        )
        return receipt

    return _run_core(args, retry)


def _add_respace_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--start",
        action="store_true",
        help="start re-embedding everything embedded so far into the config's space (paid: every "
        "source and claim is embedded again)",
    )
    action.add_argument("--restart", action="store_true", help="start again from the top, replacing a running run")
    action.add_argument("--cancel", action="store_true", help="stop the run; what it reopened is still embedded")
    parser.add_argument("--apply", action="store_true", help="write the change; without it nothing is changed")


def _respace_embeddings(args: argparse.Namespace) -> int:
    action = "start" if args.start else "restart" if args.restart else "cancel" if args.cancel else "status"
    return _run_core(
        args,
        lambda core, config: core.operations.respace_embeddings(
            config.context(),
            space_id=config.embedding_space_id(),
            action=action,
            dry_run=not args.apply,
            remaining_seconds=config.request_seconds,
        ),
    )


def _add_install_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", required=True, choices=INSTALL_HOSTS)
    parser.add_argument(
        "--target-plugin-dir",
        default=None,
        help="the plugin directory the installer writes (for minimax-code, typically <home>/plugins/scope-recall); "
        "for workbuddy, WorkBuddy's own home, whose settings.json and mcp.json it merges its entries into "
        "(default: WORKBUDDY_CONFIG_DIR, else ~/.workbuddy); for dsh, dsh's home, whose cordis.patch.yml it adds "
        "its rows to (default: DSH_HOME, else ~/.dsh)",
    )
    parser.add_argument("--instance-root", required=True)
    parser.add_argument(
        "--project-root",
        default=None,
        help="the workspace a Codex installation of its own maps; a client attached to a shared store has none",
    )
    parser.add_argument("--agent-id", required=True)
    parser.add_argument(
        "--agent-workspace",
        default=None,
        help=(
            "Hermes audience workspace; defaults to hermes to match the host memory-provider init contract. "
            "Codex rejects this flag."
        ),
    )
    parser.add_argument("--python", required=True)
    parser.add_argument(
        "--env-file",
        default=None,
        help="Every host but Hermes: absolute file with the credential names the runtime config declares; written "
        "into the MCP server's and the hooks' commands because the client starts those processes without them.",
    )
    parser.add_argument(
        "--local-platform",
        action="append",
        default=[],
        choices=LOCAL_PLATFORM_CHOICES,
        help="Hermes only, repeatable: approve a host surface that names no user (the Desktop chat panel, "
        "hermes --tui) as the owner's own, the way the CLI is. Without it such a session is refused. Approve one "
        "only where everyone who can reach that surface without logging in is the owner; a dashboard served to "
        "other machines runs its Chat tab there for every login.",
    )
    parser.add_argument(
        "--owner-login",
        action="append",
        default=[],
        metavar="PLATFORM=LOGIN",
        help="Hermes only, repeatable: approve a dashboard login on a local surface (desktop=basic:nameone) as the "
        "owner's own. The host passes the login as the session's user; without this such a session binds no "
        "memory. Whoever holds that login gets the owner's private memory there, from any machine that reaches "
        "the host.",
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="use isolated TEST binding semantics; omitted for production installation",
    )


def _install_target(args: argparse.Namespace) -> Path:
    if args.target_plugin_dir:
        return _path(args.target_plugin_dir, "target_plugin_dir")
    target = default_target(args.host)
    if target is not None:
        return target
    raise SystemExit(f"--target-plugin-dir is required for --host {args.host}")


def _install_plan(args: argparse.Namespace):
    return plan_install(
        target_plugin_dir=_install_target(args),
        instance_root=_path(args.instance_root, "instance_root"),
        project_root=_optional_path(args.project_root, "project_root"),
        agent_id=args.agent_id,
        python_executable=_interpreter(args.python, "python"),
        host=args.host,
        test_mode=args.test_mode,
        agent_workspace=args.agent_workspace,
        env_file=_optional_path(args.env_file, "env_file"),
        local_platforms=tuple(args.local_platform),
        owner_logins=tuple(args.owner_login),
    )


def _plan_install(args: argparse.Namespace) -> int:
    plan = _install_plan(args)
    _emit(plan.to_dict())
    return 1 if plan.conflicts else 0


def _apply_install(args: argparse.Namespace) -> int:
    _emit(apply_install(_install_plan(args)).to_dict())
    return 0


def _add_doctor_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", required=True, choices=ENTRY_HOSTS)
    parser.add_argument("--instance-root", required=True)
    parser.add_argument("--python")
    parser.add_argument("--recall-request-id")
    parser.add_argument("--project-root")


def _doctor(args: argparse.Namespace) -> int:
    report = run_doctor(
        host=args.host,
        instance_root=_path(args.instance_root, "instance_root"),
        python_executable=_interpreter(args.python, "python"),
        recall_request_id=getattr(args, "recall_request_id", None),
        project_root=_optional_path(args.project_root, "project_root"),
    )
    _emit(report.to_dict())
    return 0 if report.status == "ok" else 1


def _add_warmup_reranker_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the library selector and download mirror options."""
    library = parser.add_mutually_exclusive_group()
    library.add_argument("--data-dir", "--data-directory", dest="data_directory", help="library data directory")
    library.add_argument("--config", help="runtime configuration containing the library binding")
    parser.add_argument("--hf-endpoint", help="override HF_ENDPOINT for this download")


def _warmup_reranker(args: argparse.Namespace) -> int:
    """Download or verify the shared reranker assets and print the cache location."""
    from scope_recall.runtime.instance_config import RuntimeInstanceConfig
    from scope_recall.runtime.local_reranker import (
        MODEL_ID,
        LocalRerankerError,
        ensure_model_downloaded,
        resolve_shared_model_dir,
    )

    directory = Path(args.data_directory) if args.data_directory is not None else None
    if args.config is not None:
        try:
            raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
            directory = RuntimeInstanceConfig.from_mapping(raw).binding.data_directory
        except (OSError, ValueError, RecursionError):
            _emit({"status": "error", "error": "invalid_runtime_config"})
            return 2
    try:
        target = resolve_shared_model_dir(directory)
        ensure_model_downloaded(target, hf_endpoint=args.hf_endpoint)
    except LocalRerankerError as exc:
        _emit({"status": "error", "error": exc.code})
        return 2
    except TimeoutError:
        _emit({"status": "error", "error": "local_reranker_timeout"})
        return 2
    except (OSError, ValueError):
        _emit({"status": "error", "error": "local_reranker_download_failed"})
        return 2
    _emit({"status": "ok", "model": MODEL_ID, "model_dir": str(target)})
    return 0


def _tables_not_in_schema(database: Path) -> dict[str, int]:
    """Tables a current store holds that this release's schema does not create, with their rows.

    Read after a restamp once the store is at this release's schema, when every table an older
    step used is gone: what is left is another program's.  A 2.0 process that stamped the header
    may have captured turns into its own tables; those rows are not part of this store and would
    otherwise stay in the file unseen.
    """
    import sqlite3
    from contextlib import closing

    from scope_recall.core.truth_connection import connect_readonly_sqlite

    with closing(sqlite3.connect(":memory:")) as scratch:
        for statement in STATEMENTS:
            scratch.execute(statement)
        known = {row[0] for row in scratch.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    with closing(connect_readonly_sqlite(database, row_factory=None)) as db:
        names = [
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            if row[0] not in known and not row[0].startswith("sqlite_")
        ]
        return {
            name: db.execute('SELECT count(*) FROM "' + name.replace('"', '""') + '"').fetchone()[0] for name in names
        }


def _add_upgrade_store_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", required=True, choices=ENTRY_HOSTS)
    parser.add_argument("--instance-root", required=True)
    parser.add_argument("--backup-dir", help="snapshot directory; defaults to upgrade-snapshots beside the store")
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=30.0,
        help="how long to wait for a running worker to release the store (at most 30)",
    )


def _upgrade_wait_seconds(wait: float) -> float:
    """Validate and cap lock waiting before any store or lease access."""
    if not math.isfinite(wait):
        raise InstallError("wait_seconds must be finite")
    return min(max(wait, 0.0), 30.0)


def _wait_for_upgrade_lease(data_directory: Path, wait: float) -> TruthWriterLease:
    """Acquire the store's writer lease, bounding both elapsed time and polls."""
    wait = _upgrade_wait_seconds(wait)
    lease = TruthWriterLease(data_directory, role="upgrade_store")
    started = time.monotonic()
    slept = 0.0
    while True:
        outcome = lease.acquire()
        if outcome.get("status") == "acquired":
            return lease
        remaining = min(wait - slept, wait - (time.monotonic() - started))
        if remaining <= 0:
            raise TruthWriterBusyError(role="upgrade_store", scope=str(outcome.get("scope") or ""))
        pause = min(0.1, remaining)
        time.sleep(pause)
        slept += pause


def _supply_session_index(binding, database: Path, wait: float) -> str:
    """Supply a missing lookup index under the caller's writer lease and report its state."""
    with closing(connect_truth_database(database, mode="ro", timeout=wait)) as conn:
        present = source_session_index_present(conn)
    if not present:
        SQLiteStorage(binding, timeout_seconds=wait).initialize()
    return "present" if present else "added"


def _upgrade_held_store(args, binding, database: Path, result: dict[str, Any]) -> int:
    """Snapshot and migrate while the caller holds the canonical writer lease."""
    wait = _upgrade_wait_seconds(float(args.wait_seconds))
    before = schema_on_disk(database)
    recorded = recorded_schema_under_stale_header(database)
    result.update(schema_before=before, schema_target=SCHEMA_VERSION)
    if recorded is None and before == SCHEMA_VERSION:
        result.update(
            status="current",
            session_index=_supply_session_index(binding, database, wait),
            journal_mode=read_journal_mode(database),
        )
        return 0
    if recorded is None and before not in UPGRADE_CHAIN:
        result.update(status="unsupported", error="schema_not_in_upgrade_chain")
        return 2
    with closing(connect_truth_database(database, mode="ro", timeout=wait)) as conn:
        index_present = source_session_index_present(conn)
    try:
        status = SQLiteStorage(binding, timeout_seconds=wait).initialize(
            unbounded_upgrade=True,
            backup_dir=_optional_path(args.backup_dir, "backup_dir"),
            repair_header=True,
            receipt=result,
        )
    except (ContractError, BackupError, OSError, sqlite3.Error):
        result.update(read_upgrade_state(database.parent))
        raise
    result.update(
        status="restamped" if recorded == SCHEMA_VERSION else "upgraded",
        schema_after=status.schema_version,
        session_index="present" if index_present else "added",
        journal_mode=read_journal_mode(database),
    )
    if recorded is not None:
        _report_other_tables(result, database)
    return 0


def _upgrade_store(args: argparse.Namespace) -> int:
    """Wait for write ownership, then read, snapshot and migrate under that lease.

    Other processes' captures and worker writes wait or report a busy store for
    the duration of the snapshot and migration. Read-only connections take no lease.
    """
    import sqlite3

    from scope_recall.contracts import ContractError

    from .doctor import load_binding

    wait = _upgrade_wait_seconds(float(args.wait_seconds))
    instance = _path(args.instance_root, "instance_root")
    binding, data_directory = load_binding(args.host, instance)
    database = data_directory / "memory.sqlite3"
    result: dict[str, Any] = {}
    try:
        lease = _wait_for_upgrade_lease(data_directory, wait)
        try:
            code = _upgrade_held_store(args, binding, database, result)
        finally:
            lease.release()
    except TruthWriterBusyError as exc:
        result.update(
            status="not_upgraded",
            error="store_busy",
            detail=type(exc).__name__,
            hint="stop the worker (autostart pause) and run again",
        )
        code = 2
    except sqlite3.Error as exc:
        busy = result.get("reason") == "upgrade_blocked_by_reader" or (
            isinstance(exc, sqlite3.OperationalError) and sqlite_busy(exc)
        )
        result.update(
            status="not_upgraded",
            error="store_busy" if busy else getattr(exc, "sqlite_errorname", type(exc).__name__),
            detail=type(exc).__name__,
            hint="close active store read transactions and stop other store writers, then retry upgrade-store"
            if busy
            else "resolve the storage error and retry",
        )
        code = 2
    except ContractError as exc:
        result.update(status="not_upgraded", error=exc.field or exc.code, detail=exc.field)
        code = 2
    except (BackupError, OSError) as exc:
        result.update(status="not_upgraded", error="snapshot_or_upgrade_io", detail=type(exc).__name__)
        code = 2
    _emit(result)
    return code


def _report_other_tables(result: dict[str, Any], database: Path) -> None:
    """Name what a restamp leaves in the file that is not this store's, so it is never a silent success.

    The restamp has already committed and the snapshot exists: a failure to read the tables is
    reported beside them, never in place of the result that names the snapshot.
    """
    import sqlite3

    try:
        others = _tables_not_in_schema(database)
    except sqlite3.Error as exc:
        result["tables_not_in_schema_error"] = f"{type(exc).__name__}: {exc}"
        result["warning"] = "this file's other tables could not be listed; look at the snapshot before relying on it"
        return
    if others:
        result["tables_not_in_schema"] = others
        if any(others.values()):
            result["warning"] = (
                "these tables are another program's, likely the 2.0 plugin that stamped the "
                "header, and anything it captured is in them, not in this store; they are kept "
                "in the file and in the snapshot"
            )


def _compact_store(args: argparse.Namespace) -> int:
    """Emit a read-only estimate or a verified offline compaction receipt."""
    if args.apply != (args.output is not None):
        raise BackupError("--output is required with --apply and unavailable with --dry-run")
    if args.apply and args.temp_dir is not None:
        raise BackupError("--temp-dir is only available with --dry-run")
    try:
        result = compact_store(
            args.source,
            output=args.output,
            retention_days=args.retention_days,
            temp_dir=args.temp_dir,
        )
    except sqlite3.OperationalError as exc:
        detail = str(exc)
        if detail in SNAPSHOT_OPERATIONAL_MESSAGES:
            raise BackupError(f"SQLite compaction failed: {detail}") from exc
        raise BackupError(f"SQLite compaction failed ({getattr(exc, 'sqlite_errorname', type(exc).__name__)})") from exc
    except sqlite3.Error as exc:
        raise BackupError(f"SQLite compaction failed ({getattr(exc, 'sqlite_errorname', type(exc).__name__)})") from exc
    except OSError as exc:
        raise BackupError(f"store compaction I/O failed ({type(exc).__name__}, error {exc.errno})") from exc
    _emit(result)
    return 0


def _add_uninstall_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--instance-root", required=True)
    parser.add_argument("--target-plugin-dir")
    parser.add_argument("--purge", action="store_true")


def _uninstall_plan(args: argparse.Namespace):
    return plan_uninstall(
        instance_root=_path(args.instance_root, "instance_root"),
        target_plugin_dir=_optional_path(args.target_plugin_dir, "target_plugin_dir"),
        purge=bool(args.purge),
    )


def _plan_uninstall(args: argparse.Namespace) -> int:
    plan = _uninstall_plan(args)
    _emit(plan.to_dict())
    return 1 if plan.conflicts else 0


def _apply_uninstall(args: argparse.Namespace) -> int:
    _emit(apply_uninstall(_uninstall_plan(args), purge=bool(args.purge)).to_dict())
    return 0


def _add_candidate_flow_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", required=True, choices=ENTRY_HOSTS)
    parser.add_argument("--instance-root", required=True)
    parser.add_argument("--hours", type=int, default=24)


def _candidate_flow(args: argparse.Namespace) -> int:
    """Read-only: how much of the candidate intake needed no model, and how old the queue is."""
    from scope_recall.adapters.audiences import HermesIdentityError
    from scope_recall.adapters.clients.config import CodexConfigError

    from .doctor import load_binding

    if args.hours <= 0:
        raise InstallError("hours must be a positive integer")
    try:
        _binding, data_directory = load_binding(args.host, _path(args.instance_root, "instance_root"))
    except (InstallError, BackupError):
        raise
    except (CodexConfigError, HermesIdentityError, OSError, ValueError) as exc:
        raise InstallError(f"candidate-flow binding unavailable ({type(exc).__name__})") from exc
    from scope_recall.core.truth_connection import connect_readonly_sqlite

    db_path = data_directory / "memory.sqlite3"
    if not db_path.is_file():
        raise InstallError("store database not found")
    try:
        with closing(connect_readonly_sqlite(db_path, row_factory=None)) as connection:
            _emit(summarize_candidate_flow(connection, window_hours=args.hours))
    except (sqlite3.Error, ValueError, OverflowError) as exc:
        raise InstallError(f"candidate-flow failed ({type(exc).__name__})") from exc
    return 0


# name, help, argument builder, handler
_COMMANDS: tuple[
    tuple[str, str | None, Callable[[argparse.ArgumentParser], None], Callable[[argparse.Namespace], int]], ...
] = (
    (
        "repair-claim-frames",
        "revalidate a bounded page of legacy claim frames without model calls",
        _add_repair_arguments,
        _repair_claim_frames,
    ),
    ("requalify", "re-judge a bounded page of stored claims after a gate change", _add_requalify_arguments, _requalify),
    (
        "retire-rootless-claims",
        "retire a bounded page of proposed claims no derivation root supports (tool output alone)",
        _add_requalify_arguments,
        _retire_rootless,
    ),
    (
        "restore-displaced-values",
        "withdraw a page of denials holding a claim's head without being its value, restoring what they displaced",
        _add_requalify_arguments,
        _restore_displaced,
    ),
    (
        "retire-invalid-aliases",
        "preview or retract a bounded page of unreviewed entity aliases that fail structural or source grounding",
        _add_requalify_arguments,
        _retire_invalid_aliases,
    ),
    (
        "unindex-withheld-outputs",
        "drop the lexical postings of withheld tool outputs' placeholders, a bounded page at a time",
        _add_unindex_arguments,
        _unindex_withheld,
    ),
    (
        "retry-failures",
        "grant one bounded re-look to failed work after a fix has shipped",
        _add_retry_arguments,
        _retry_failures,
    ),
    (
        "respace-embeddings",
        "re-embed what was embedded so far into a new embedding space, a worker page at a time",
        _add_respace_arguments,
        _respace_embeddings,
    ),
    ("plan-install", None, _add_install_arguments, _plan_install),
    ("apply-install", None, _add_install_arguments, _apply_install),
    ("doctor", None, _add_doctor_arguments, _doctor),
    (
        "candidate-flow",
        "how many candidate evaluations were answered without a model call, and how old the queue is",
        _add_candidate_flow_arguments,
        _candidate_flow,
    ),
    (
        "warmup-reranker",
        "download and verify the shared local reranker model",
        _add_warmup_reranker_arguments,
        _warmup_reranker,
    ),
    (
        "upgrade-store",
        "bring one store forward to this release's schema now, with a snapshot first",
        _add_upgrade_store_arguments,
        _upgrade_store,
    ),
    (
        "compact-store",
        "preview live SQLite storage or compact a separate offline copy",
        _add_compact_store_arguments,
        _compact_store,
    ),
    ("plan-uninstall", None, _add_uninstall_arguments, _plan_uninstall),
    ("apply-uninstall", None, _add_uninstall_arguments, _apply_uninstall),
)


def _subparser(sub, name: str, help_text: str | None) -> argparse.ArgumentParser:
    return sub.add_parser(name, help=help_text) if help_text else sub.add_parser(name)


def main(argv: list[str] | None = None) -> int:
    """Run a maintenance command. The installed CLI also owns its redirected output encoding."""
    if argv is None and isinstance(sys.stdout, io.TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in _DELEGATED:
        return _DELEGATED[arguments[0]][1](arguments)
    parser = argparse.ArgumentParser(prog="scope-recall-maintenance")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (help_text, _delegate) in _DELEGATED.items():
        _subparser(sub, name, help_text)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {}
    for name, help_text, add_arguments, run in _COMMANDS:
        add_arguments(_subparser(sub, name, help_text))
        handlers[name] = run
    args = parser.parse_args(arguments)
    try:
        return handlers[args.command](args)
    except (InstallError, BackupError) as exc:
        _emit({"status": "error", "error": str(exc)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
