"""What each hook event does once the handler has admitted it (its session, audience and budget): a session's start
and end, a prompt (stored, then recalled for), a turn's end (the reply stored), an interruption and a tool's output.
The hook's state stays the handler's, reached through ``self._hook``; reading the session record after a turn is
``record_reader``'s, recalling ``prompt_recall``'s."""

from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING, Any, cast

from scope_recall.contracts import ContractError, Origin
from scope_recall.core import private
from scope_recall.core.capture_filters import without_private
from scope_recall.core.deadline import RequestDeadline, using_request_deadline
from scope_recall.core.secret_patterns import contains_secret_like_text
from scope_recall.host_registry import HOSTS

from . import transcript
from .boundary import (
    CURRENT_OCCURRED_AT_FIELD,
    IN_CONTEXT_FIELD,
    NATIVE_OCCURRED_AT_FIELD,
    TURN_FIELD,
    assistant_stop_source_event,
    authorized_attachment_refs,
    claude_code_person_text,
    host_prompt,
    in_context_since,
    is_codex_question_reply,
    is_codex_suggestions_prompt,
    is_codex_suggestions_reply,
    is_workbuddy_notice,
    lifecycle_source_event,
    normalized_turn_time,
    person_text,
    tool_use_source_event,
    turn_id_from_payload,
    user_prompt_source_event,
    workbuddy_person_text,
)
from .hook_answer import command_block
from .session_marks import (
    close_turn,
    in_suggestions_thread,
    mark_suggestions_thread,
    note_error_reply,
    open_turn,
    words_of,
)

if TYPE_CHECKING:
    from .handler import CodexHookHandler
    from .record_reader import RecordLines

#: How long a capture waits for the writer lease.
CAPTURE_TIMEOUT_S = 1.0
#: The owner's own message may wait longer for the writer lease: another agent's long reply can hold it 1-2 s
#: while it is matched against the candidates, and on one machine's first day 12 of its 55 prompts
#: waited their one second and were not stored.  It takes at most half of what the hook has left, and never
#: less than the one second every other capture waits, so a 6 s budget waits 2 s and a 2 s one still 1 s.  The
#: core a hook writes through lets a write wait this long (``handler``).
PROMPT_CAPTURE_TIMEOUT_S = 2.0
#: Durable staging and transcript recovery let prompt capture leave more of the host's time for recall.
BACKGROUND_PROMPT_CAPTURE_WAIT_S = 0.6
#: Attaching the trusted runtime after a capture needs this much budget left; the hook waits for it no longer than what
#: it has left (``CodexHookHandler.ensure_runtime``).
RUNTIME_ATTACH_MIN_S = 0.3
#: Starting the bounded worker needs this much left: it writes the worker's config and starts a process, a few
#: milliseconds on a machine that is not loaded.  The hook waits for it no longer than what it has left.
WORKER_START_MIN_S = 0.1
#: Leave the resident recall its one-second minimum when a prompt also needs a briefing.
BRIEF_WAIT_S = 0.2
BRIEF_RECALL_RESERVE_S = 1.0


def _inline_gaps(payload):
    """Retain a remote filter's bounded omission count without its removed text."""
    removed = payload.get("scope_recall_private_spans_removed", 0)
    return (
        (f"private_spans_removed:{removed}", "private_content_omitted")
        if type(removed) is int and 0 < removed <= 1000000
        else ()
    )


class HookEvents:
    """A hook's handling of each event; one per handler."""

    def __init__(self, hook: CodexHookHandler) -> None:
        self._hook = hook

    def _end_capture_wait(self, deadline: float) -> float:
        """Non-recall hooks have no retrieval phase after capture, so let them wait past a transient worker commit."""
        return min(3.5, max(CAPTURE_TIMEOUT_S, self._hook.remaining(deadline) - 0.25))

    def session_end(self, session_id: str, audience, payload: dict[str, Any], deadline: float) -> dict[str, Any]:
        reason = payload.get("reason")
        label = reason if type(reason) is str and reason.strip() else "unknown"
        event = lifecycle_source_event(
            installation_id=self._hook.config.installation_id,
            host=self._hook.host,
            session_id=session_id,
            event_kind="session_end",
            event_id=session_id,
            content=f"session_end:{label}",
            recorded_at=self._hook.clock.utc_now(),
        )
        self._hook.capture(
            self._hook.context(audience, session_id, "host_generated"),
            audience,
            event,
            deadline=deadline,
            wait=self._end_capture_wait(deadline),
        )
        return {}

    def interrupt(self, session_id: str, audience, payload: dict[str, Any], deadline: float) -> dict[str, Any]:
        turn_id, gaps = turn_id_from_payload(payload, required=True, field=TURN_FIELD[self._hook.host])
        if turn_id is None:
            gaps = (*gaps, "outcome_gap:interrupt_without_turn")
        event = lifecycle_source_event(
            installation_id=self._hook.config.installation_id,
            host=self._hook.host,
            session_id=session_id,
            event_kind="interrupt",
            event_id=turn_id or session_id,
            content="interrupt:turn_stopped",
            recorded_at=self._hook.clock.utc_now(),
            gaps=gaps,
        )
        self._hook.capture(
            self._hook.context(audience, session_id, "host_generated"),
            audience,
            event,
            deadline=deadline,
            gaps=gaps,
            wait=self._end_capture_wait(deadline),
        )
        return {}

    def recording_command(self, session_id, audience, payload):
        """Apply only a source-attested complete command and return its receipt."""
        command = private.parse_recording_command(payload.get("prompt"))
        legacy = self._hook.remote_paths and payload.get("scope_recall_legacy_command") is True
        if command == "resume" and legacy:
            return command_block(
                self._hook.host,
                "Upgrade this client to Scope Recall 4.0 to resume recording remotely, "
                "or resume on the local management page.",
            )
        eligible = not self._hook.remote_paths or payload.get("scope_recall_direct_command") is True or legacy
        if command and self._hook.remote_paths and not eligible and not _inline_gaps(payload):
            return command_block(self._hook.host, "Scope Recall remote command unavailable.")
        if self._hook.host == "antigravity":
            # PreInvocation can repeat an old input; it is not a fresh owner command.
            return None
        if self._hook.host == "dsh" and payload.get("scope_recall_command_eligible") is False:
            eligible = False
        if command and eligible and payload.get("attachments") in (None, []):
            context = self._hook.context(audience, session_id, "human_direct")
            if self._hook.remote_paths:
                private.apply_remote_command(
                    self._hook.core.storage,
                    self._hook.core.clock,
                    context,
                    command=command,
                    command_id=payload.get("scope_recall_command_id"),
                    observed_at=payload.get("scope_recall_command_observed_at"),
                    legacy=legacy,
                )
                if legacy:
                    logging.getLogger("scope_recall.remote_server").info(
                        "legacy client pause applied for entry %s", context.entry_id
                    )
            elif command == "pause":
                private.open_interval(
                    self._hook.core.storage,
                    self._hook.core.clock,
                    context,
                    target="session",
                    session=context.session_id,
                )
            else:
                private.close_interval(
                    self._hook.core.storage,
                    self._hook.core.clock,
                    context,
                    target="session",
                    session=context.session_id,
                )
            mode = self._hook.core.private_mode(context) or "none"
            message = f"Scope Recall recording mode: {mode}."
            if legacy:
                message += (
                    " Upgrade this client to Scope Recall 4.0 to resume remotely, or use the local management page."
                )
            return command_block(self._hook.host, message)
        return None

    def _prompt_event(self, session_id, turn_id, prompt, gaps, payload, attachment_refs):
        """Assemble a source event with native time and authorized attachments."""
        event = user_prompt_source_event(
            installation_id=self._hook.config.installation_id,
            host=self._hook.host,
            session_id=session_id,
            turn_id=turn_id,
            prompt=prompt,
            recorded_at=self._hook.clock.utc_now(),
            gaps=gaps,
        )
        if event is not None and self._hook.host == "antigravity":
            if normalized_turn_time(payload.get("occurred_at")) is not None:
                event["occurred_at"] = payload["occurred_at"]
            if self._hook.remote_paths and (native_time := payload.get(NATIVE_OCCURRED_AT_FIELD)) is not None:
                event["native_occurred_at"] = native_time
        if event is not None and attachment_refs:
            event["artifact_refs"] = attachment_refs
        return event

    def _prepare_prompt_vectors(self, audience, *, vectors: bool, deadline: float) -> None:
        # Defer cold vector-store and embedding-worker startup whenever a resident recall service is configured
        # (either in-process on a remote server or over loopback from a short-lived CLI hook); PromptRecall attaches
        # lazily only if the resident server is absent, busy, or reports a local vector fault.
        defer_for_resident = bool(vectors and self._hook.resident_recall is not None)
        self._hook._deferred_attach_audience = audience if defer_for_resident else None
        if not vectors:
            return
        if not defer_for_resident:
            self._hook.ensure_runtime(audience, deadline=deadline)

    def prompt(self, session_id: str, audience, payload: dict[str, Any], deadline: float) -> dict[str, Any]:
        """Process a prompt with monotonic headroom for its final read-only and confirmation checks."""
        remaining = self._hook.remaining(deadline)
        if remaining <= 0.6:
            reserve = 0.0
        elif remaining <= 2.5:
            reserve = (remaining - 0.6) * (0.25 / 1.9)
        else:
            reserve = min(0.40, 0.25 + (remaining - 2.5) * 0.10)
        processing = deadline - reserve
        with using_request_deadline(RequestDeadline.from_absolute(processing, clock=self._hook.clock.monotonic)):
            return self._prompt(session_id, audience, payload, processing)

    def _prompt(self, session_id: str, audience, payload: dict[str, Any], deadline: float) -> dict[str, Any]:
        taken = self._prompt_turn(session_id, payload)
        if taken is None:
            return {}
        turn_id, prompt, gaps = taken
        gaps = (*gaps, *_inline_gaps(payload))
        attachment_refs, attachment_gaps = authorized_attachment_refs(payload)
        gaps = (*gaps, *attachment_gaps)
        if attachment_gaps:
            self._hook.note("attachment_gap", gaps=attachment_gaps)
        event = self._prompt_event(session_id, turn_id, prompt, gaps, payload, attachment_refs)
        self._hook._prompt_occurred_at = normalized_turn_time(event["occurred_at"] if event else None)
        context = self._hook.context(audience, session_id, "human_direct")
        wait = min(PROMPT_CAPTURE_TIMEOUT_S, max(CAPTURE_TIMEOUT_S, self._hook.remaining(deadline) / 2))
        if self._hook.background_prompt_capture or (
            self._hook.resident_recall is not None and self._hook.record_reader.reads("Stop")
        ):
            wait = min(wait, BACKGROUND_PROMPT_CAPTURE_WAIT_S)
        if context.compaction_seq is not None:
            # A pending compaction can coincide with the writer that blocked its confirmation; leave the
            # read-only recall enough time to use the watermark while capture follows its ordinary retry path.
            wait = min(wait, 0.1)
        current_refs, capture_gaps = self._hook.capture(
            context, audience, event, deadline=deadline, gaps=gaps, wait=wait
        )
        if self._hook.pending_capture is not None:
            # A concurrent commit can become visible during recall. Its deterministic
            # references fence the current prompt even before its write has finished.
            current_refs = self._hook.pending_capture.current_refs
        if self._hook.host == "codex" and is_codex_question_reply(prompt):
            self._hook.note("auto_recall_skipped:codex_question_reply", gaps=capture_gaps)
            return {}
        # The vector search comes with the runtime.  A prompt the store was too busy to take is recalled by meaning as
        # well: without it, six on one machine's two entries in one night were recalled by words alone.  One the
        # capture refused, or that holds a credential however the capture ended, goes without it, so that nothing of it
        # reaches an embedding provider.  A read-only private interval is the exception the person asked for: it
        # refuses capture but keeps the ordinary recall, including its query embedding.
        prompt, _removed = without_private(prompt)
        read_mode = getattr(self._hook.core, "private_mode", None)
        if self._hook.remaining(deadline) <= 0:
            self._hook.note("deadline_exceeded")
            return {}
        try:
            mode = read_mode(context) if callable(read_mode) else None
        except (ContractError, sqlite3.Error, OSError) as exc:
            # Capture already has its own outcome. An unreadable privacy state cannot start recall.
            code = exc.code if isinstance(exc, ContractError) else type(exc).__name__
            self._hook.diagnostics.recall_error_detail = code
            self._hook.note("deadline_exceeded" if code == "DEADLINE_EXCEEDED" else "recall_exception")
            return {}
        vectors = (
            (
                self._hook.call.captured
                or (
                    event is not None
                    and (
                        mode == "read-only"
                        or self._hook.diagnostics.capture_error_code == "ENTRY_STATE"
                        or not self._hook.diagnostics.capture_refused
                    )
                )
            )
            and not contains_secret_like_text(prompt)
            and self._hook.remaining(deadline) >= RUNTIME_ATTACH_MIN_S
        )
        self._prepare_prompt_vectors(audience, vectors=vectors, deadline=deadline)
        if not prompt.strip():
            return {}
        if event is not None and not current_refs and not self._hook.call.queued:
            self._hook.note("capture_failed", gaps=capture_gaps)
        # These hosts expose their first model-visible injection on the prompt
        # hook; the core keeps the once-per-session decision across processes.
        brief = ""
        if self._hook.host in {"workbuddy", "dsh"} and self._hook.remaining(deadline) > (
            BRIEF_RECALL_RESERVE_S + BRIEF_WAIT_S
        ):
            brief = self._hook.briefing(context, min(deadline, self._hook.clock.monotonic() + BRIEF_WAIT_S))
        # The turn is recalled whether or not its message was stored; skipping here would leave it without memory
        # whenever the store is busy, which is when a writer holds the lease.  A message that failed or still
        # waits in the inbox is not among the sources a recall reads, so there is nothing of this turn to fence
        # out.  One holding a credential attached no runtime above, so its recall has no vector channel and
        # nothing of it goes to an embedding provider.
        request_id = f"{self._hook.host}-auto:{session_id}:{turn_id}"
        self._hook._injection_request_id = request_id[:100]
        if self._hook.host in {"claude-code", "minimax-code"}:
            payload = self._with_context_since(session_id, payload)
        since = (
            in_context_since(payload)
            if HOSTS[self._hook.host].record_format in transcript.CONTEXT_SINCE_FORMATS
            else None
        )
        try:
            if vectors and self._hook.resident_recall is not None:
                result = self._hook.prompt_recall.answer(
                    {**payload, CURRENT_OCCURRED_AT_FIELD: self._hook._prompt_occurred_at},
                    context,
                    prompt,
                    request_id,
                    current_refs,
                    deadline,
                    capture_gaps,
                    since=since,
                )
            else:
                result = self._hook.prompt_recall.own(
                    context,
                    prompt,
                    request_id,
                    current_refs,
                    deadline,
                    capture_gaps,
                    since=since,
                    session_id=session_id,
                )
        finally:
            self._hook._deferred_attach_audience = None
        return self._combine_prompt_context(result, brief)

    def _combine_prompt_context(self, result, brief):
        """Place the session brief before the disjoint question evidence."""
        if not brief or not (brief := self._distinct_brief(result, brief)):
            return result
        output = result.get("hookSpecificOutput", {})
        prior = output.get("additionalContext", "")
        text = f"{brief}\n\n{prior}" if prior else brief
        return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}}

    def _with_context_since(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """The payload with since when the host's model still holds this session's own turns
        (``transcript.context_since``), read from the session record here, for this recall and the entry's server's.
        A client on another machine read its own record and sent it (the server opens no path a request names)."""
        if not self._hook.call.local_record:
            return payload
        record = transcript.host_record_path(self._hook.host, payload, session_id)
        record_format = HOSTS[self._hook.host].record_format or "claude-code"
        since = (
            transcript.context_since(record, record_format=record_format, session_id=session_id)
            if record is not None
            else None
        )
        kept = {key: value for key, value in payload.items() if key != IN_CONTEXT_FIELD}
        return kept if since is None else {**kept, IN_CONTEXT_FIELD: since}

    def _distinct_brief(self, result, text: str) -> str:
        """Count and render only briefing material absent from the question's packet."""
        if self._hook._pending_brief is None:
            return text
        prepared = self._hook._pending_brief[1]
        question_text = result.get("hookSpecificOutput", {}).get("additionalContext", "")
        self._hook.core.remove_question_overlaps(prepared, question_text)
        self._hook.diagnostics.brief_tokens = prepared["tokens"]
        self._hook.diagnostics.brief_items = tuple((item["ref"], item["revision"]) for item in prepared["items"])
        return prepared["text"]

    def _prompt_turn(self, session_id: str, payload: dict[str, Any]) -> tuple[str, str, tuple[str, ...]] | None:
        """The turn and the words of a prompt this hook stores and recalls for, with its gaps; or None, said why: a
        prompt without its turn or words, a client's own notice, or Codex asking the model for suggestions."""
        if self._hook.host == "workbuddy":
            prompt = payload.get("prompt")
            if type(prompt) is not str:
                self._hook.note("missing_prompt", gaps=("capability_gap:missing_prompt",))
                return None
            # Only the person's words are stored and recalled for, never what WorkBuddy wraps around them.
            prompt = workbuddy_person_text(prompt)
            notice = is_workbuddy_notice(prompt)
            # A turn is kept for a notice too, so that the reply to it is stored under a turn of its own.
            turn_id, gaps = (
                open_turn(
                    self._hook.config, session_id, payload, None if notice else prompt, self._hook.clock.utc_now()
                ),
                (),
            )
        else:
            turn_id, gaps = turn_id_from_payload(payload, required=True, field=TURN_FIELD[self._hook.host])
            if turn_id is None:
                self._hook.note("missing_turn_id", gaps=gaps)
                return None
            prompt = payload.get("prompt")
            if type(prompt) is not str:
                self._hook.note("missing_prompt", gaps=(*gaps, "capability_gap:missing_prompt"))
                return None
            if self._hook.host == "claude-code":
                # The reminders Claude's desktop app puts in a message are not the person's; one that holds nothing
                # else stores nothing and is recalled for nothing, as an empty prompt.
                prompt = claude_code_person_text(prompt)
            elif self._hook.host == "minimax-code":
                prompt = person_text(self._hook.host, prompt)
            notice = self._hook.host in {"claude-code", "minimax-code"} and host_prompt(self._hook.host, prompt)
        if notice:
            # Claude Code's own notice that a background task finished: recorded as the owner's words it
            # would become a message they never wrote, and a recall on it answers nothing they asked.  WorkBuddy
            # hands its model the same notice (its ``BackgroundTaskNotifier``), and a Stop hook's or a goal's
            # request to go on.
            self._hook.note("task_notification")
            return None
        if self._hook.host == "codex" and is_codex_suggestions_prompt(prompt):
            # Codex asking the model what the owner might do next, through the hook a message comes by: not their
            # words, and nothing for a recall to answer.  The thread is marked, so that its later hooks, each a
            # process of its own, keep the rest of it out too.
            mark_suggestions_thread(self._hook.config, session_id)
            self._hook.note("host_generated_prompt")
            return None
        if self._hook.host == "codex":
            # The owner speaking in a marked thread makes the rest of it theirs.
            in_suggestions_thread(self._hook.config, session_id, ended=True)
        return turn_id, prompt, gaps

    def stop(
        self, session_id: str, audience, payload: dict[str, Any], deadline: float, *, record: RecordLines | None = None
    ) -> dict[str, Any]:
        """Store the turn's reply; ``record`` holds the lines the Stop carries (``record_reader.RecordLines``)."""
        if self._hook.host == "antigravity":
            # Native steps are the sole authority for visible replies, not lastUserInput or termination metadata.
            return {}
        if self._hook.host == "dsh" and type(payload.get("last_assistant_message")) is not str:
            # A turn that ended without a reply (aborted, failed), or dsh's plugin sending what it kept of earlier
            # turns: the record lines carry whatever was said.
            self._hook.note("no_reply")
            return {}
        if self._hook.host == "workbuddy":
            reply = payload.get("last_assistant_message")
            if type(reply) is str and self._workbuddy_error_reply(session_id, payload, reply):
                # WorkBuddy hands the Stop the error it showed in place of a reply (not signed in, a model or network
                # failure) as the reply; the model said nothing, and the record marks that message with the error.
                note_error_reply(self._hook.config, session_id, reply)
                self._hook.note("client_error_reply")
                return {}
            turn_id, repeated = close_turn(
                self._hook.config, session_id, payload, reply if type(reply) is str else "", self._hook.clock.utc_now()
            )
            self._hook.call.closed_reply = (turn_id, words_of(reply)) if type(reply) is str and reply.strip() else None
            gaps = ()
            if repeated:
                # A turn that failed or was stopped before it said anything hands the Stop the reply before it.
                self._hook.note("repeated_reply")
                return {}
        else:
            turn_id, gaps = turn_id_from_payload(payload, required=True, field=TURN_FIELD[self._hook.host])
            if turn_id is None:
                self._hook.note("missing_turn_id", gaps=gaps)
                return {}
        message = payload.get("last_assistant_message")
        if type(message) is not str:
            gaps = (*gaps, "outcome_gap:missing_assistant_body")
            message = ""
        if self._hook.host == "codex" and is_codex_suggestions_reply(message):
            # The model's answer to Codex's request for suggestions (``is_codex_suggestions_prompt``).
            self._hook.note("host_generated_reply")
            return {}
        # dsh's plugin names the line that holds the reply (``reply_id``): the reply is said when that line was, and the
        # read of the lines after this Stop holds that line as this reply.
        line = None
        if self._hook.host == "dsh" and record is not None:
            line = record.reply(payload.get("reply_id"), message)
        if line is not None:
            self._hook.call.reply_line = (line.entry_id, turn_id)
        event, outcome_gaps = assistant_stop_source_event(
            installation_id=self._hook.config.installation_id,
            host=self._hook.host,
            session_id=session_id,
            turn_id=turn_id,
            message=message,
            recorded_at=self._hook.clock.utc_now(),
            occurred_at=line.occurred_at if line is not None else None,
        )
        gaps = (*gaps, *_inline_gaps(payload))
        if event is not None and _inline_gaps(payload):
            event["capture_state"] = "partial"
        context = self._hook.context(audience, session_id, "assistant_visible")
        self._hook.capture(
            context,
            audience,
            event,
            deadline=deadline,
            gaps=(*gaps, *outcome_gaps),
            wait=self._end_capture_wait(deadline),
        )
        return {}

    def _workbuddy_error_reply(self, session_id: str, payload: dict[str, Any], reply: str) -> bool:
        """Check whether WorkBuddy's record marks the Stop reply as an error.

        A remote client reports its own check because this side cannot open its record. If the local record is
        unreadable, store the reply.
        """
        if not self._hook.call.local_record:
            return self._hook.call.client_error_reply
        try:
            record = transcript.workbuddy_record_path(
                payload.get("transcript_path"), session_id, record_id=payload.get("agent_id")
            )
        except OSError:
            return False
        return record is not None and transcript.workbuddy_error_reply(record, reply)

    def post_tool_use(self, session_id: str, audience, payload: dict[str, Any], deadline: float) -> dict[str, Any]:
        turn_id, gaps = turn_id_from_payload(payload, required=True, field=TURN_FIELD[self._hook.host])
        if turn_id is None:
            self._hook.note("missing_turn_id", gaps=gaps)
            return {}
        tool_use_id = payload.get("tool_use_id")
        if type(tool_use_id) is not str or not tool_use_id.strip() or len(tool_use_id) > 240:
            self._hook.note("missing_tool_use_id", gaps=(*gaps, "capability_gap:missing_tool_use_id"))
            return {}
        tool_name = payload.get("tool_name")
        if type(tool_name) is not str or not tool_name.strip():
            self._hook.note("missing_tool_name", gaps=(*gaps, "capability_gap:missing_tool_name"))
            return {}
        event, tool_gaps, origin = tool_use_source_event(
            installation_id=self._hook.config.installation_id,
            host=self._hook.host,
            session_id=session_id,
            turn_id=turn_id,
            tool_use_id=tool_use_id.strip(),
            tool_name=tool_name.strip(),
            tool_input=payload.get("tool_input"),
            tool_response=payload.get("tool_response"),
            recorded_at=self._hook.clock.utc_now(),
        )
        gaps = (*gaps, *_inline_gaps(payload))
        if event is not None and _inline_gaps(payload):
            event["capture_state"] = "partial"
        if tool_gaps:
            self._hook.note("tool_payload_gap", gaps=tool_gaps)
        context = self._hook.context(audience, session_id, cast(Origin, origin))
        self._hook.capture(
            context,
            audience,
            event,
            deadline=deadline,
            gaps=(*gaps, *tool_gaps),
            wait=self._end_capture_wait(deadline),
        )
        return {}
