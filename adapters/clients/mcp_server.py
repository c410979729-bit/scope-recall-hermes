"""Bounded Codex MCP facade over the existing Core.

This module deliberately contains no storage implementation.  The process is
given a verified installation config and a verified project workspace once at
startup; clients cannot supply identity, paths, scopes, or SQL.  The MCP
session id belongs to the server. Reserved client metadata may identify a
conversation. Local Codex native hooks can bind a retained user occurrence to
one tool invocation; missing or unsupported witnesses refuse writes. A client attached to a
shared store (Codex or Claude Code) is given
its entry instead: its audience is the entry's, while the server's working
directory names the project for a project-scoped private interval.  Claude Code
sends no conversation id at all, so its mutations are refused.
"""

from __future__ import annotations

import functools
import threading
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field, StrictInt, StrictStr
from scope_recall.contracts import (
    ContractError,
    Origin,
    SourceEvent,
    TrustedContext,
    validate_model_request,
)
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.handoff import execute as execute_handoff
from scope_recall.core.handoff import tool_schemas as handoff_schemas
from scope_recall.core.read_views import DEFAULT_BUDGET_TOKENS, DEFAULT_MAX_ITEMS
from scope_recall.core.trace import TRACE_GUIDANCE, fence_trace_epoch

from ...host_registry import HOSTS
from ..runtime_wiring import (
    FORGET_GUIDANCE,
    INSPECT_GUIDANCE,
    READ_VIEW_BUDGET_GUIDANCE,
    RECALL_CONTEXT_GUIDANCE,
    RECALL_TOOL_GUIDANCE,
    REVISE_GUIDANCE,
    STATUS_GUIDANCE,
)
from ..shared_entries import attachment_path
from ..tool_common import (
    FENCED_ENTITY,
    FENCED_PROFILE,
    FENCED_RECALL,
    MAX_CONTENT,
    MAX_REFS,
    PROTOCOL_VERSION,
    check_protocol,
    envelope,
    fence_epoch,
    note_explicit_recall_fallback,
    revision_ref,
    strict_object,
)
from ..tool_common import (
    request_id as bounded_request_id,
)
from .config import (
    CodexConfigError,
    CodexInstallationConfig,
    SharedClientConfig,
    file_stamp,
    load_remote_client,
    load_shared_client,
    remote_server_config_path,
)
from .identity import (
    CodexRuntimeAudience,
    capture_owner_principal,
    owner_subjects,
    resolve_runtime_audience,
    trusted_context,
)
from .native_binding import request_context as native_request_context
from .runtime_wiring import TrustedHostRuntime, attach_trusted_host_runtime
from .tool_schema import host_schema

OUTPUT_ORIGIN = "memory_reinjection"
RECOMMENDED_EXPLICIT_BUDGET_TOKENS = 4096
EXPLICIT_RECALL_SECONDS = 8.0
BUDGET_RETRY_HINT = "retry_once_with_budget_tokens_4096"
_RECALL_BUDGET_GUIDANCE = (
    "budget_tokens caps the character-calibrated token estimate of the complete canonical "
    "packet, including packet and source metadata; it is neither UTF-8 bytes nor an exact tokenizer count. "
    "Recommended 4096 for explicit retrieval; omit the field to use that default. "
    "Explicit smaller values are honored and may clip every item. "
    "If a smaller budget hits budget_token_cap or budget_packet_cap, retry once with budget_tokens=4096."
)
_BUDGET_CAP_GAPS = ("budget_token_cap", "budget_packet_cap")
#: Tools whose calls require attestation of a visible source occurrence.
_MUTATIONS = frozenset({"propose_memory", "revise", "forget"})

_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
#: The public tool surface in registration order.  Each entry names the
#: ``CodexMCPServer`` method of the same name: the SDK derives the advertised
#: argument/output schema titles from the function name, so the method name is
#: part of the frozen contract.
_TOOLS: tuple[tuple[str, str, ToolAnnotations], ...] = (
    (
        "recall",
        RECALL_TOOL_GUIDANCE
        + " Runs the shared bounded read-only recall pipeline. Protocol version 1.1. "
        + _RECALL_BUDGET_GUIDANCE
        + " "
        + RECALL_CONTEXT_GUIDANCE,
        _READ_ONLY,
    ),
    (
        "inspect",
        INSPECT_GUIDANCE + " Protocol version 1.1.",
        _READ_ONLY,
    ),
    (
        "profile",
        "Read-only categorized current-fact profile for one explicitly named subject. Uses only admitted consolidated claims; does not dump raw chat or USER.md/MEMORY.md. Protocol version 1.1. "
        + READ_VIEW_BUDGET_GUIDANCE
        + " "
        + RECALL_CONTEXT_GUIDANCE,
        _READ_ONLY,
    ),
    ("trace", TRACE_GUIDANCE, _READ_ONLY),
    (
        "entity",
        "Read-only exact one-hop entity view. action=probe returns current facts about the subject; action=related returns direct recorded statements. Incoming matches full scalar value_text only. No multi-hop traversal or inferred identity merge. Protocol version 1.1. "
        + READ_VIEW_BUDGET_GUIDANCE
        + " "
        + RECALL_CONTEXT_GUIDANCE,
        _READ_ONLY,
    ),
    (
        "propose_memory",
        "Record an assistant-visible candidate without promoting it to authority. Protocol version 1.1.",
        ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False),
    ),
    (
        "revise",
        REVISE_GUIDANCE + " Protocol version 1.1.",
        ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False),
    ),
    (
        "forget",
        FORGET_GUIDANCE + " Protocol version 1.1.",
        ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False),
    ),
    ("status", STATUS_GUIDANCE + " Protocol version 1.1.", _READ_ONLY),
    *(
        (
            schema["name"],
            schema["description"],
            _READ_ONLY
            if schema["name"] == "handoff_list"
            else ToolAnnotations(
                read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
            ),
        )
        for schema in handoff_schemas()
    ),
)


def _refusals_said(method):
    """``method`` as a tool whose contract refusals reach the model as what they are.

    mcp 2 shows the model ``Error executing tool <name>`` and nothing else for any exception but its own ``ToolError``,
    so a refused call would give no reason to correct: an ``inspect`` asked for 40 lines where 24 is the most, a scope
    the caller may not write.  A ``ContractError`` says only its code and the field it refused, never what was in it.
    """

    @functools.wraps(method)
    def tool(*args: Any, **kwargs: Any) -> Any:
        try:
            return method(*args, **kwargs)
        except ContractError as exc:
            raise ToolError(str(exc)) from exc

    return tool


def _budget_retry_hint(packet: object, budget_tokens: int) -> None:
    """Tell the caller to retry once at 4096 when a small explicit budget clipped."""
    if budget_tokens >= RECOMMENDED_EXPLICIT_BUDGET_TOKENS or type(packet) is not dict:
        return
    gaps = packet.get("gaps")
    if type(gaps) is not list:
        return
    if not any(type(gap) is str and gap.startswith(_BUDGET_CAP_GAPS) for gap in gaps):
        return
    needs = packet.get("unmet_needs")
    if type(needs) is not list:
        packet["unmet_needs"] = [BUDGET_RETRY_HINT]
        return
    if BUDGET_RETRY_HINT not in needs:
        needs.append(BUDGET_RETRY_HINT)


class CodexMCPServer:
    """MCP tool registration and trusted runtime binding."""

    _remote: bool = False

    def __init__(
        self,
        config: CodexInstallationConfig | SharedClientConfig,
        *,
        workspace: Path | None,
        core: MemoryCore | None = None,
        host_runtime: TrustedHostRuntime | None = None,
        trusted_runtime_config_path: str | Path | None = None,
        remote: bool = False,
    ) -> None:
        shared = isinstance(config, SharedClientConfig)
        self.host = config.host if shared else "codex"
        self.config = config
        self._remote = bool(remote)
        if shared:
            # Remote servers with no explicit workspace must not leak the server process's CWD.
            if workspace is not None:
                self.workspace: Path | None = workspace.resolve()
            elif self._remote:
                self.workspace = None
            else:
                self.workspace = Path.cwd().resolve()
            if trusted_runtime_config_path is None:
                # The store's directory holds the worker's config; the entry's is beside its pointer.
                trusted_runtime_config_path = config.runtime_config_path
        else:
            if workspace is None or not workspace.is_absolute():
                raise ValueError("workspace must be absolute")
            self.workspace = workspace.resolve()
        workspace_root = str(self.workspace) if self.workspace is not None else None
        self.audience: CodexRuntimeAudience = resolve_runtime_audience(config, workspace_root)
        self._initial_audience = self.audience
        if self.audience.capability_gaps:
            raise ValueError("workspace is not mapped to a trusted project root")
        self._host_runtime = host_runtime
        self._owns_host_runtime = host_runtime is None
        self._owns_core = host_runtime is None and core is None
        self._trusted_runtime_config_path = (
            Path(trusted_runtime_config_path) if trusted_runtime_config_path is not None else None
        )
        self._binding_lock = threading.RLock()
        self._live_cache: tuple[tuple, SharedClientConfig, CodexRuntimeAudience] | None = None
        self._retired_runtimes: list[TrustedHostRuntime] = []
        self._retired_cores: list[MemoryCore] = []
        self._runtime_stamp: tuple = file_stamp(self._trusted_runtime_config_path)
        if host_runtime is None:
            # With no CLI override, attach_trusted_host_runtime checks only
            # the verified binding data directory's runtime-config.json.
            partition_context = trusted_context(
                config,
                self.audience,
                session_id=f"{self.host}-mcp:{config.installation_id}",
                actor_origin="host_generated",
                project_root=workspace_root,
            )
            host_runtime = attach_trusted_host_runtime(
                config_path=trusted_runtime_config_path,
                expected_binding=config.to_binding(),
                session_id=f"{self.host}-mcp:{config.installation_id}",
                allowed_scope_ids=self.audience.allowed_scope_ids,
                host_adapter=self.host,
                core=core,
                project_id=partition_context.project_id,
                branch_id=partition_context.branch_id,
            )
            self._host_runtime = host_runtime
        if host_runtime is not None:
            if core is not None and core is not host_runtime.core:
                raise ValueError("injected core mismatch")
            self.core = host_runtime.core
        elif core is not None:
            self.core = core
        else:
            self.core = MemoryCore(CoreConfig(config.to_binding()))
        self.session_id = f"mcp-server:{uuid.uuid4().hex}"
        self.context = trusted_context(
            config,
            self.audience,
            session_id=self.session_id,
            actor_origin="memory_reinjection",
            project_root=workspace_root,
        )
        if isinstance(config, SharedClientConfig):
            self._live_cache = (self._live_stamp(config), config, self.audience)
        self.server = MCPServer(
            name=f"scope-recall-{self.host}",
            version=PROTOCOL_VERSION,
            description="Scoped read and explicitly authorized memory tools",
        )
        self._register_tools()

    def _register_tools(self) -> None:
        profile = HOSTS[self.host]
        for name, description, hints in _TOOLS:
            if profile.integration == "mcp" and hints.read_only_hint is not True:
                continue
            # A mutation must carry a native witness tying the exact tool call to a visible session.
            if name in _MUTATIONS and not profile.native_write_witness:
                continue
            self.server.tool(name=name, description=description, annotations=hints, structured_output=True)(
                _refusals_said(getattr(self, name))
            )
            # mcp 2.1 builds argument models from signatures with Pydantic's
            # default ``extra=ignore``.  Public tools must reject forged
            # identity, path, scope, and host-session fields, so tighten the
            # generated model and the advertised JSON Schema.
            tool = self.server._tool_manager.get_tool(name)
            assert tool is not None
            tool.fn_metadata.arg_model.model_config["extra"] = "forbid"
            tool.fn_metadata.arg_model.model_rebuild(force=True)
            tool.parameters["additionalProperties"] = False
            tool.parameters = host_schema(tool.parameters)

    # -- trusted binding -------------------------------------------------

    def _workspace_root(self) -> str | None:
        return str(self.workspace) if self.workspace is not None else None

    def _live_stamp(self, config: SharedClientConfig) -> tuple:
        """Fingerprint the attachment, store manifest, runtime config, and remote settings."""
        paths: list[Path | None] = [
            attachment_path(config.home),
            config.manifest.data_directory / "installation.json",
            self._trusted_runtime_config_path,
        ]
        if self._remote:
            paths.append(remote_server_config_path(config.home))
        return file_stamp(*paths)

    def _sync_live_runtime(self, fresh: SharedClientConfig, audience: CodexRuntimeAudience) -> None:
        """Hot-swap the owned core/runtime when disk grants or runtime-config.json change."""
        new_binding = fresh.to_binding()
        rc_stamp = file_stamp(self._trusted_runtime_config_path)
        binding_changed = new_binding != self.core.storage.binding
        runtime_changed = rc_stamp != self._runtime_stamp
        self.config = fresh
        if not binding_changed and not runtime_changed:
            return
        if self._owns_core:
            workspace_root = self._workspace_root()
            partition_context = trusted_context(
                fresh,
                audience,
                session_id=f"{self.host}-mcp:{fresh.installation_id}",
                actor_origin="host_generated",
                project_root=workspace_root,
            )
            new_runtime = attach_trusted_host_runtime(
                config_path=self._trusted_runtime_config_path,
                expected_binding=new_binding,
                session_id=f"{self.host}-mcp:{fresh.installation_id}",
                allowed_scope_ids=audience.allowed_scope_ids,
                host_adapter=self.host,
                core=None,
                project_id=partition_context.project_id,
                branch_id=partition_context.branch_id,
            )
            new_core = new_runtime.core if new_runtime is not None else MemoryCore(CoreConfig(new_binding))
            # Defer closing swapped-out instances until server.close() so concurrent in-flight requests stay safe.
            if self._owns_host_runtime and self._host_runtime is not None:
                self._retired_runtimes.append(self._host_runtime)
            elif self.core is not None:
                self._retired_cores.append(self.core)
            self._host_runtime = new_runtime
            self.core = new_core
            self._runtime_stamp = rc_stamp
        self.context = replace(
            trusted_context(
                fresh,
                audience,
                session_id=self.session_id,
                actor_origin=self.context.actor_origin,
                project_root=self._workspace_root(),
            ),
            subject_resolver=self._subject_resolver_for(fresh),
        )

    def _live_binding(self) -> tuple[CodexInstallationConfig | SharedClientConfig, CodexRuntimeAudience]:
        """Re-read a shared entry's grants on disk change so revocations, scope edits and detaches apply immediately."""
        if not isinstance(self.config, SharedClientConfig) or not hasattr(self, "_binding_lock"):
            return self.config, self.audience
        with self._binding_lock:
            current_stamp = self._live_stamp(self.config)
            if (
                self._live_cache is not None
                and self._live_cache[0] == current_stamp
                and getattr(self, "_initial_audience", self.audience) is self.audience
            ):
                return self._live_cache[1], self._live_cache[2]
            reload_host = self.config.manifest.entry_host or self.config.host
            try:
                if self._remote and HOSTS[reload_host].integration == "hook":
                    fresh = load_remote_client(self.config.home, reload_host, require_capture=False)
                else:
                    fresh = load_shared_client(self.config.home, reload_host, require_capture=False)
            except CodexConfigError as exc:
                self._live_cache = None
                raise ContractError("ACCESS_DENIED", "entry_unavailable") from exc
            if reload_host != self.config.host:
                fresh = replace(fresh, host=self.config.host)
            audience = resolve_runtime_audience(fresh, self._workspace_root())
            narrowed = getattr(self, "_initial_audience", self.audience) is not self.audience
            if narrowed:
                audience = replace(
                    audience,
                    allowed_scope_ids=audience.allowed_scope_ids & self.audience.allowed_scope_ids,
                    writable_scope_ids=audience.writable_scope_ids & self.audience.writable_scope_ids,
                )
            if audience.capability_gaps or not audience.allowed_scope_ids:
                self._live_cache = None
                raise ContractError("ACCESS_DENIED", "entry_scope_revoked")
            self._sync_live_runtime(fresh, audience)
            self._live_cache = None if narrowed else (self._live_stamp(fresh), fresh, audience)
            return fresh, audience

    def _subject_resolver_for(self, config: CodexInstallationConfig | SharedClientConfig):
        if not isinstance(config, SharedClientConfig) or not hasattr(self, "_binding_lock"):
            return self.context.subject_resolver
        current_resolver = self.context.subject_resolver
        use_current_owner = self._remote or (
            isinstance(current_resolver, functools.partial)
            and current_resolver.func is owner_subjects
            and "current" in (current_resolver.keywords or {})
        )
        if use_current_owner:
            return functools.partial(
                owner_subjects,
                config.to_binding(),
                config.entry_id,
                current=capture_owner_principal(config).to_payload(),
            )
        return functools.partial(owner_subjects, config.to_binding(), config.entry_id)

    def _context(self, origin: Origin = "memory_reinjection") -> TrustedContext:
        config, audience = self._live_binding()
        if not isinstance(self.config, SharedClientConfig) and not self._remote and origin == self.context.actor_origin:
            return self.context
        if self._host_runtime is not None:
            self._host_runtime.rebind_session(self.session_id, audience.allowed_scope_ids)
        return replace(
            trusted_context(
                config,
                audience,
                session_id=self.session_id,
                actor_origin=origin,
                project_root=self._workspace_root(),
            ),
            subject_resolver=self._subject_resolver_for(config),
        )

    def _thread_id(self, ctx: Context) -> str | None:
        """Codex's reserved MCP thread metadata, or None when absent, malformed or not sent by this client."""
        key = HOSTS[self.host].thread_meta
        meta = getattr(ctx.request_context, "meta", None) or {}
        value = meta.get(key) if key is not None and isinstance(meta, dict) else None
        if not isinstance(value, str):
            return None
        try:
            return str(uuid.UUID(value))
        except ValueError:
            return None

    def _request_context(
        self, ctx: Context, *, mutation: bool = False, origin: Origin = "memory_reinjection"
    ) -> TrustedContext:
        """Bind one call to Codex's reserved MCP thread metadata.

        The model cannot provide this value as a tool argument.  A missing or
        malformed host binding remains usable for reads with an explicit gap,
        while writes require a conversation. Native request witnesses are checked
        separately before revisions, forgetting or linked proposals reach Core.
        """
        thread_id = self._thread_id(ctx)
        if thread_id is None:
            if mutation:
                raise ContractError("ACCESS_DENIED", "codex_thread_id")
            return self._context(origin)
        config, audience = self._live_binding()
        if mutation and isinstance(config, SharedClientConfig) and not audience.writable_scope_ids:
            raise ContractError("ACCESS_DENIED", "writable_scope")
        if self._host_runtime is not None:
            self._host_runtime.rebind_session(thread_id, audience.allowed_scope_ids)
        # Capture and read tools share the raw host session_id. This identifies
        # a conversation without attesting which message a model request saw.
        return replace(
            trusted_context(
                config,
                audience,
                session_id=thread_id,
                actor_origin=origin,
                mutation=mutation,
                project_root=self._workspace_root(),
            ),
            subject_resolver=self._subject_resolver_for(config),
        )

    def _capability_gaps(self, ctx: Context) -> tuple[str, ...]:
        if self._thread_id(ctx) is not None:
            return ()
        return (f"mcp_session_is_not_{self.host.replace('-', '_')}_conversation_id",)

    # -- per-call plumbing -----------------------------------------------

    def _request(self, **fields: Any) -> tuple[dict[str, Any], str]:
        """Rebuild the typed call as a strict v1.1 JSON object and pin its request id.

        Unset optionals are dropped so Core sees what a raw JSON caller would
        have sent.  The SDK already typed every field; this re-applies the
        bounded size/depth contract that free-form values like ``new_value``
        still need, on the same code path Hermes uses.
        """
        body = strict_object(
            {key: value for key, value in fields.items() if value is not None}, allowed=frozenset(fields)
        )
        check_protocol(body)
        call_id = bounded_request_id(body, prefix="mcp-call")
        body["request_id"] = call_id
        return body, call_id

    def _reply(self, ctx: Context, call_id: str, result: object) -> dict[str, Any]:
        return envelope(call_id, result, origin=OUTPUT_ORIGIN, capability_gaps=self._capability_gaps(ctx))

    # -- tools (method name == MCP tool name, see _TOOLS) ----------------

    def _handoff(self, ctx, action, protocol_version, payload, request_id):
        body, call_id = self._request(protocol_version=protocol_version, request_id=request_id)
        del body
        config, audience = self._live_binding()
        if action != "list" and isinstance(config, SharedClientConfig) and not audience.writable_scope_ids:
            raise ContractError("ACCESS_DENIED", "writable_scope")
        try:
            thread_id = self._thread_id(ctx)
        except ValueError:
            # Direct SDK calls have no request context; only host metadata attests a conversation.
            thread_id = None
        context = replace(
            trusted_context(
                config,
                audience,
                session_id=thread_id or self.session_id,
                actor_origin="assistant_visible",
                mutation=action != "list",
                project_root=self._workspace_root(),
            ),
            subject_resolver=self._subject_resolver_for(config),
        )
        result = execute_handoff(self.core, context, action, payload, session_known=thread_id is not None)
        return envelope(call_id, result, origin=OUTPUT_ORIGIN)

    def handoff_write(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        report: Annotated[
            dict[str, Any], Field(json_schema_extra=handoff_schemas()[0]["parameters"]["properties"]["report"])
        ],
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        """Write an agent report or confirm this entry's versioned draft."""
        return self._handoff(ctx, "write", protocol_version, report, request_id)

    def handoff_list(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        include_closed: bool = False,
        limit: StrictInt = 30,
        before: StrictInt | None = None,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        """List pending reports, with explicit safety and confirmation labels."""
        return self._handoff(
            ctx, "list", protocol_version, dict(include_closed=include_closed, limit=limit, before=before), request_id
        )

    def handoff_accept(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        ref: StrictStr,
        expected_revision: StrictInt,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        """Claim one pending handoff for this authenticated entry."""
        return self._handoff(
            ctx, "accept", protocol_version, dict(ref=ref, expected_revision=expected_revision), request_id
        )

    def handoff_cancel(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        ref: StrictStr,
        expected_revision: StrictInt,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        """Cancel one report written by this authenticated entry."""
        return self._handoff(
            ctx, "cancel", protocol_version, dict(ref=ref, expected_revision=expected_revision), request_id
        )

    def recall(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        query: Annotated[
            StrictStr,
            Field(description="Search query; include specific identifiers, repo/symbol names, or topic terms."),
        ],
        mode: Annotated[
            Literal["auto", "current", "history", "as_of", "method"],
            Field(
                description="current: what holds now. history: what was believed before, with what replaced it. "
                "as_of: what held at one instant, which requires as_of. method: how something is done. "
                "auto: background context."
            ),
        ],
        max_items: Annotated[
            StrictInt,
            Field(description="Maximum items to return (higher values spend budget_tokens faster)."),
        ],
        budget_tokens: Annotated[
            StrictInt, Field(description=_RECALL_BUDGET_GUIDANCE)
        ] = RECOMMENDED_EXPLICIT_BUDGET_TOKENS,
        as_of: Annotated[
            StrictStr | None,
            Field(
                description="Required by mode='as_of', and ignored otherwise. One ISO-8601 instant with an explicit "
                "timezone offset or 'Z' (e.g. '2026-09-17T12:00:00Z')."
            ),
        ] = None,
        focus_refs: Annotated[
            list[StrictStr] | None,
            Field(description="Optional prior ref strings to bias relation/claim expansion around."),
        ] = None,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        body, call_id = self._request(
            protocol_version=protocol_version,
            request_id=request_id,
            query=query,
            mode=mode,
            max_items=max_items,
            budget_tokens=budget_tokens,
            as_of=as_of,
            focus_refs=focus_refs,
        )
        # Core's recall_packet validates recall_request via validate_model_request
        # before opening storage; no MCP identity fields are merged into body.
        context = self._request_context(ctx)
        # Explicit tool calls get the bounded deep-search ceiling.  Auto
        # mode is still clamped by the trusted CoreConfig budget.  A lookup
        # that finds nothing says so; its lookup intent remains explicit in auto mode.
        packet = self.core.recall_packet(
            context, body, deadline_seconds=EXPLICIT_RECALL_SECONDS, background_without_evidence=False
        )
        original_packet = packet
        packet = fence_epoch(
            packet,
            self.core.memory_epoch(context),
            FENCED_RECALL,
            retracted=lambda since: self.core.memory_retracted_since(context, since),
        )
        packet = self.core.release_recall_packet(context, packet, original=original_packet)
        _budget_retry_hint(packet, budget_tokens)
        note_explicit_recall_fallback(packet, budget_tokens=budget_tokens)
        return self._reply(ctx, call_id, packet)

    def inspect(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        ref: Annotated[
            StrictStr,
            Field(
                description="Object ref (e.g. 'event-...@1', 'claim-...') from auto-injected memory or recall(), "
                "or a diagnostic_ref from this session."
            ),
        ],
        limit: Annotated[
            StrictInt,
            Field(ge=1, le=24, description="Maximum linked evidence/claim items to include (1-24, default 24)."),
        ] = 24,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        body, call_id = self._request(protocol_version=protocol_version, request_id=request_id, ref=ref, limit=limit)
        context = self._request_context(ctx)
        ref, revision = revision_ref(body["ref"])
        if not 1 <= body["limit"] <= 24:
            raise ContractError("INPUT_INVALID", "limit")
        inspected = self.core.inspect_object(context, ref, revision, limit=body["limit"])
        result = {
            "kind": inspected.kind,
            "ref": inspected.ref,
            "revision": inspected.revision,
            "value": inspected.value,
            "memory_epoch": inspected.memory_epoch,
        }
        if inspected.gaps:
            result["gaps"] = list(inspected.gaps)
        return self._reply(ctx, call_id, result)

    def profile(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        subject: StrictStr,
        max_items: Annotated[StrictInt, Field(ge=1, le=30)] = DEFAULT_MAX_ITEMS,
        budget_tokens: Annotated[StrictInt, Field(description=READ_VIEW_BUDGET_GUIDANCE)] = DEFAULT_BUDGET_TOKENS,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        body, call_id = self._request(
            protocol_version=protocol_version,
            request_id=request_id,
            subject=subject,
            max_items=max_items,
            budget_tokens=budget_tokens,
        )
        context = self._request_context(ctx)
        view = self.core.profile(context, body)
        view = fence_epoch(
            view,
            self.core.status(context).memory_epoch,
            FENCED_PROFILE,
            retracted=lambda since: self.core.memory_retracted_since(context, since),
        )
        return self._reply(ctx, call_id, view)

    def trace(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        subject: StrictStr,
        target: StrictStr | None = None,
        max_hops: StrictInt = 2,
        max_nodes: StrictInt = 24,
        max_paths: StrictInt = 12,
        direction: Literal["incoming", "outgoing", "both"] = "both",
        budget_bytes: StrictInt = 16384,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        body, call_id = self._request(
            protocol_version=protocol_version,
            request_id=request_id,
            subject=subject,
            target=target,
            max_hops=max_hops,
            max_nodes=max_nodes,
            max_paths=max_paths,
            direction=direction,
            budget_bytes=budget_bytes,
        )
        context = self._request_context(ctx)
        view = self.core.trace(context, body)
        view = fence_trace_epoch(
            view,
            self.core.status(context).memory_epoch,
            retracted=lambda since: self.core.memory_retracted_since(context, since),
        )
        return self._reply(ctx, call_id, view)

    def entity(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        subject: StrictStr,
        action: Literal["probe", "related"],
        direction: Literal["outgoing", "incoming", "both"] = "both",
        predicate: StrictStr | None = None,
        max_items: Annotated[StrictInt, Field(ge=1, le=30)] = DEFAULT_MAX_ITEMS,
        budget_tokens: Annotated[StrictInt, Field(description=READ_VIEW_BUDGET_GUIDANCE)] = DEFAULT_BUDGET_TOKENS,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        body, call_id = self._request(
            protocol_version=protocol_version,
            request_id=request_id,
            subject=subject,
            action=action,
            direction=direction,
            predicate=predicate,
            max_items=max_items,
            budget_tokens=budget_tokens,
        )
        context = self._request_context(ctx)
        view = self.core.entity(context, body)
        view = fence_epoch(
            view,
            self.core.status(context).memory_epoch,
            FENCED_ENTITY,
            retracted=lambda since: self.core.memory_retracted_since(context, since),
        )
        return self._reply(ctx, call_id, view)

    def propose_memory(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        content: StrictStr,
        evidence_refs: list[StrictStr] | None = None,
        reason: StrictStr | None = None,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        body, call_id = self._request(
            protocol_version=protocol_version,
            request_id=request_id,
            content=content,
            evidence_refs=evidence_refs,
            reason=reason,
        )
        context = self._request_context(ctx, mutation=True, origin="assistant_visible")
        if not 1 <= len(body["content"]) <= MAX_CONTENT:
            raise ContractError("INPUT_INVALID", "content")
        refs = body.get("evidence_refs", [])
        if len(refs) > MAX_REFS or any(not 1 <= len(ref) <= 240 for ref in refs):
            raise ContractError("INPUT_INVALID", "evidence_refs")
        if len(body.get("reason") or "") > 1024:
            raise ContractError("INPUT_INVALID", "reason")
        _config, live_audience = self._live_binding()
        if live_audience.capture_scope_id is None:
            raise ContractError("ACCESS_DENIED", "capture_scope")
        now = self.core.clock.utc_now()
        event: SourceEvent = {
            "protocol_version": PROTOCOL_VERSION,
            "source_event_key": f"{self.host}-mcp:{self.session_id}:{call_id}",
            "source_revision": 1,
            "origin": "assistant_visible",
            "role": "assistant",
            "content": body["content"],
            "occurred_at": now,
            "recorded_at": now,
            "time_precision": "instant",
            "capture_state": "complete",
            "evidence_refs": list(refs),
        }
        human = self._request_context(ctx, mutation=True, origin="human_direct")
        with native_request_context(self, ctx, "propose_memory", body, human) as bound:
            proof = bound.request_message
            event["evidence_refs"] = list(dict.fromkeys([*refs, f"{proof.source_ref}@{proof.source_revision}"]))
            context = replace(context, request_message=proof)
            receipt = self.core.record_event(
                context, event, scope_id=live_audience.capture_scope_id, remaining_seconds=1.0
            )
        return self._reply(ctx, call_id, {"candidate": True, "authority": "assistant_visible_only", "receipt": receipt})

    def revise(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        target_ref: StrictStr,
        expected_revision: StrictInt,
        new_value: Any,
        conditions: list[StrictStr],
        source_evidence_refs: list[StrictStr],
        valid_from: StrictStr | None,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        body, call_id = self._request(
            protocol_version=protocol_version,
            request_id=request_id,
            target_ref=target_ref,
            expected_revision=expected_revision,
            new_value=new_value,
            conditions=conditions,
            source_evidence_refs=source_evidence_refs,
        )
        # Required by the DTO, where None is a value and not "unset": a null new value withdraws the fact.
        body["new_value"] = new_value
        body["valid_from"] = valid_from
        body.pop("request_id")
        context = self._request_context(ctx, mutation=True, origin="human_direct")
        validate_model_request("revise_request", body, context)
        with native_request_context(self, ctx, "revise", body, context) as bound:
            result = self.core.revise(bound, body, request_id=request_id)
        return self._reply(ctx, call_id, result)

    def forget(
        self,
        ctx: Context,
        protocol_version: Literal["1.1"],
        target_refs: list[StrictStr],
        mode: Literal["suppress", "delete"],
        expected_revisions: dict[StrictStr, StrictInt],
        reason: StrictStr | None = None,
        request_id: StrictStr | None = None,
    ) -> dict[str, Any]:
        body, call_id = self._request(
            protocol_version=protocol_version,
            request_id=request_id,
            target_refs=target_refs,
            mode=mode,
            expected_revisions=expected_revisions,
            reason=reason,
        )
        body.pop("request_id")
        context = self._request_context(ctx, mutation=True, origin="human_direct")
        validate_model_request("forget_request", body, context)
        with native_request_context(self, ctx, "forget", body, context) as bound:
            result = self.core.forget(bound, body)
        return self._reply(ctx, call_id, result)

    def close(self) -> None:
        """Close runtime resources owned by this MCP server instance."""
        runtimes = list(getattr(self, "_retired_runtimes", ()))
        if hasattr(self, "_retired_runtimes"):
            self._retired_runtimes.clear()
        host_runtime = getattr(self, "_host_runtime", None)
        if getattr(self, "_owns_host_runtime", False) and host_runtime is not None:
            self._host_runtime = None
            runtimes.append(host_runtime)
        for runtime in runtimes:
            try:
                runtime.close()
            except Exception:  # noqa: BLE001 - best-effort process shutdown cleanup
                pass
        cores = list(getattr(self, "_retired_cores", ()))
        if hasattr(self, "_retired_cores"):
            self._retired_cores.clear()
        if getattr(self, "_owns_core", False):
            core = getattr(self, "core", None)
            if core is not None:
                cores.append(core)
        for core in cores:
            diagnostics = getattr(core, "recall_diagnostics", None)
            if diagnostics is not None:
                try:
                    diagnostics.close(timeout=1.0)
                except Exception:  # noqa: BLE001 - best-effort process shutdown cleanup
                    pass

    def status(
        self, ctx: Context, protocol_version: Literal["1.1"] = "1.1", request_id: StrictStr | None = None
    ) -> dict[str, Any]:
        _body, call_id = self._request(protocol_version=protocol_version, request_id=request_id)
        context = self._request_context(ctx)
        result = {
            "status": self.core.status(context),
            "session": "independent_mcp_server",
            "workspace": str(self.workspace) if self.workspace is not None else None,
            "agent_id": self.config.agent_id,
            "installation_id": self.config.installation_id,
        }
        if isinstance(self.config, SharedClientConfig):
            result["entry"] = {"id": self.config.entry_id, "name": self.config.entry_name}
        return self._reply(ctx, call_id, result)


def build_server(
    config: CodexInstallationConfig | SharedClientConfig,
    *,
    workspace: Path | None,
    core: MemoryCore | None = None,
    host_runtime: TrustedHostRuntime | None = None,
    trusted_runtime_config_path: str | Path | None = None,
    remote: bool = False,
) -> CodexMCPServer:
    return CodexMCPServer(
        config,
        workspace=workspace,
        core=core,
        host_runtime=host_runtime,
        trusted_runtime_config_path=trusted_runtime_config_path,
        remote=remote,
    )
