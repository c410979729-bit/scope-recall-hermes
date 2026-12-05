# MiniMax Code

1. Install the package in the intended Python environment: `python -m pip install -U "hermes-scope-recall[codex]"`.
2. Run `scope-recall setup --host minimax-code`, review its plan and confirm.
3. Start a new MiniMax Code session (CLI or Desktop) and complete any approval shown by the host.

Discovery uses `MINIMAX_DATA_DIR`, otherwise `~/.minimax`. A host-local venv is preferred; setup shows the exact
interpreter and whether it fell back to its own Python. Use `--home` or `--python` only to override that choice.

The plugin is placed in `<data-dir>/plugins/scope-recall` (default `~/.minimax/plugins/scope-recall`) using
MiniMax Code's compatible plugin layout with exec-form hook commands, MCP stdio wiring under server key
`scope_recall` (underscore so PTC `run_code` dot access works without bracket quoting), and the
`scope-recall-memory` skill. MiniMax Code watches that directory and loads the plugin automatically on a new session.

Because MiniMax Code stores its `.compatible.jsonl` hook transcript projections in a temporary directory and cleans
them up after `SessionEnd`, capture reconciles live during `Stop` and `SessionEnd` rather than via offline
`replay-sessions`. Remote MiniMax Code entries additionally spool offline hook events and incremental parsed record
lines (including any unacknowledged `SessionEnd` tail, capped at 256 hooks / 32 MiB) under `state_dir/spool` and flush
them automatically once the store machine is reachable again (when private rules are already cached on the client,
unverified offline hooks are not spooled).

To attach manually to an existing shared store:

```text
scope-recall attach --host minimax-code --instance-root "<minimax-home>" --root "<store>" --entry minimax-code --display-name "MiniMax Code" --grants-like all --capture-like <existing-entry>
scope-recall apply-install --host minimax-code --target-plugin-dir "<minimax-home>/plugins/scope-recall" --instance-root "<minimax-home>" --agent-id "<store-agent-id>" --python "<python>"
```

[Common installation options, models, worker modes and verification](../install.md) apply to this host.
