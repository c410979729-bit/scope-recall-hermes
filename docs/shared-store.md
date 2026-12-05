# One store for every agent

A shared store is one Scope Recall store that several agents read and write. Each agent is an
*entry* of it: its home holds only a pointer, and every source it captures is marked with its
entry. What the owner tells one agent, another can recall, and the recall says which agent it
came in through. A deletion through any entry is gone for all of them. Moving the memory to
another machine is copying one directory.

A home without a pointer keeps its own store and binds as its own installation says.

Hermes on another machine can use a [remote entry](remote-entries.md#hermes-on-the-client-machine) of this same store.
Its entry home and grants live on the store machine. The Hermes profile keeps the remote address, token and pending
hooks, and opens no local database. The store-side handler reuses the local Hermes source and audience functions. Private and group routes need
their own exact grants, and the token trusts its holder with every route granted to that entry. The remote installer
selects the provider automatically; use the remote attach command and retention guidance in the linked setup.

Local owner routes are pinned to the account approved for each entry, independently of other entries.
Older unbound local entries require the [explicit account approval](manage.md#local-account-approval) command.
A token forwarded from another machine does not prove that machine's OS account or identify its human user.
Remote coding clients and Hermes local routes retain their token-authorized entry scopes, while captured human
principals remain unresolved; the server's OS account cannot promote them to the local owner.
Remote channel routes continue to require their exact platform sender grants.

## What is where

```
<root>\                       the shared store; everything memory needs is in here
  installation.json           the store's id, and every entry's grants
  memory.sqlite3              the one store (current schema 1135)
  vectors\<space>\            vector companions of the one store
  runtime-config.json         the shared worker's config: every scope, the worker's model routes
  .env                        the shared worker's credentials (you write this)
  receipts\                   one receipt per command, and a copy of every file it replaced
  commands.lock               held by the command that writes the store, for as long as it runs
<home>\scope-recall\
  attachment.json             the pointer: the root, the entry id, its display name
  runtime-config.json         the entry's own model routes, used for query vectors at recall
<home>\scope-recall-attachment.lock
                              held by the command that reads or changes the pointer, while it runs
```

The store's id is drawn once, when the store is made, and is not a path. A copied store opens
nowhere until `adopt` records its new directory; opening it before that fails with
`store_moved:run_adopt`.

Each entry keeps the grants its own installation had: the same audience rows, so every chat
reaches the same scopes it reached before. Entries meet where their scopes are the same
strings, which for installations migrated from 2.x includes the owner's private scopes.

## Make a store and attach the first agent

Replace angle-bracketed paths and IDs with your installation's values. Commands are single-line examples;
the `ren` command and `%USERPROFILE%` spelling use Windows Command Prompt. Use equivalent paths and a
rename operation on POSIX. Credential files are supplied by the operator and are not created by attach.

Run the operator CLI from outside any source tree (`python -I -X utf8 -m scope_recall.maintenance.cli ...`).
Put the store outside every agent's home, on a short path.

```text
scope-recall init-shared --root "<store>"
```

The first agent may be a Hermes instance, as below, or a client, so that clients share the store
with no Hermes at all ([A store of clients alone](#a-store-of-clients-alone)).

To attach a Hermes instance that has its own store today, stop its gateway first (and its
worker: `autostart pause`), then move its `scope-recall` directory aside and attach:

```text
scope-recall backup --database "<home>/scope-recall/memory.sqlite3" --output "<backup-dir>/memory.sqlite3"
ren "<home>\scope-recall" scope-recall.local-backup
scope-recall attach --host hermes --instance-root "<home>" --root "<store>" --entry desk --display-name Desk --grants-from "<home>/scope-recall.local-backup/installation.json" --runtime-config-from "<home>/scope-recall.local-backup/runtime-config.json"
```

`--grants-from` carries over that installation's audience rows and owner principals, unchanged.
Without it the entry gets a fresh installation's grants: the CLI only. The old store stays where
you moved it; its memories are not copied into the shared store.

`--runtime-config-from` gives the entry its model routes, bound to the shared store and to the
worker's vector table, with the entry's spend ledger beside its pointer. The first entry attached
with one also gives the shared worker its routes, and its spend ledger moves to the store's
directory. Every later entry must use the same embedding model as the worker: a
query vector from another model searches a directory the worker never fills, so `attach`
refuses with `embedding_space_differs`. An entry attached without a runtime config recalls
lexically only (`vector_recall_unavailable`). The entry keeps the `vector_threshold` of the config it was attached from. An omitted value uses `0.66` for the built-in embedding space: the best vector hit must reach it, and automatic recall then also admits the hits ranked in its first six down to 0.10 below it; a custom space needs an explicit threshold; automatic recall also applies `auto_vector_threshold`
([configuration.md](configuration.md#vector_threshold)).

Then give the shared worker its credentials in `<root>\.env` and register it once, with an
interpreter that has the same package version as every entry:

```text
scope-recall autostart enable --config "<store>/runtime-config.json" --python "<worker-python>" --env-file "<credential-file>"
```

On POSIX hosts, `autostart enable` writes the control file and prints the timer/cron entry without
registering a timer; pass `--install` to opt into registering a `systemd --user` timer or `crontab`
entry. When neither scheduler is available, `--install` reports `no_scheduler_available` together
with the exact wake command so a host process can drive periodic wakes via
`scope_recall.adapters.runtime_wiring.resume_tick(config_path)`. By default `--env-file` forwards
only configured route credentials and reports unforwarded key names in diagnostics; pass
`--env-allow KEY` (repeatable or comma-separated) to forward explicit non-credential keys. Running
`autostart enable` again without `--env-file` preserves the previously saved `--env-file` and
`--env-allow`; pass `--env-file ""` to clear them.

An entry never starts a worker of its own. Leave the instance's own autostart paused or
removed; the shared store's worker does all background work.

Attaching another agent later adds its scopes to the store. Agents already running keep working
without a restart. A command that writes the store (`init-shared`, `attach`, `detach`, `adopt`,
`import-entry`), and `grants`, holds its `commands.lock` from its first read
to its last write, so no other writes in between. One that finds it held waits up to 10 s, then
writes nothing and names the command that holds it: run it again once that one has finished.
`attach`, `detach` and `grants` hold the home's `scope-recall-attachment.lock` as well, taken
before the store's, so that no other command points the home at another store meanwhile; `detach`
and `grants` read the home's pointer again once they hold both, and refuse, writing nothing, when
it names another store or entry by then. An `attach` run again from a home already attached (one
that stopped, or after `adopt`) keeps the entry's grants as they are and needs no grant options
([Changing an entry's grants](#changing-an-entrys-grants)).

## Bringing an agent's memories along

`attach` starts an agent on the shared store without what its own store held. To bring that in,
stop every attached host (and any running resident recall server: `scope-recall resident stop`) and
pause the shared worker, then run for each agent:

```text
scope-recall import-entry --root "<store>" --entry desk --from "<home>/scope-recall.local-backup"
```

The old store is opened read-only and copied in one transaction: sources, facts and their history,
episodes, candidates, deletions and blocks. Every imported source is marked with the entry and
gets an id of its own, since stores migrated from 2.x can share ids for different content; its
key and session take the entry's prefix, and what the old store had forgotten stays forgotten.
A fact whose slot is already filled is left out, and the receipt under `receipts\` names it; its
sources are imported. A fact whose current version is a denial the old store took for its value
("not CircleCI") is settled in the same transaction, as `restore-displaced-values` settles it,
and the receipt counts them (`denials_settled`). No vector is copied: the embeddings the old
store had are queued for the shared worker, and until it has made them those memories are found
by their words.
`--dry-run` runs the whole import and rolls it back. A store is imported once per entry; a
second run is refused, and so is a store that was not this entry's home's. It reads a 3.x
store; a 1.x or 2.x store is migrated into the agent's home first (`scope-recall migrate`,
[maintenance/AGENT_WORKFLOW.md](../maintenance/AGENT_WORKFLOW.md)).

## Attach Codex or Claude Code

Omit both grant options to preview a command that gives a new client the same access as a verified client on this
computer. The preview checks local clients' OS account, attachment pointer, active owner grants and store entry
state. Local clients must agree on the readable scopes. A client that captures needs a hook client whose writable
scopes and capture destination agree with the other local hook clients. A read-only MCP client can take its read
scopes from either client type. The preview reads committed SQLite changes while the worker is active, including
changes still in the write-ahead log.

Review the suggested command before running it. If a local client's grants conflict, its binding cannot be verified,
or its store entry is paused, read-only or pending recovery, choose the grants explicitly with `--grants-like`
and the capture destination with `--capture-like`. The capture scope must be readable by the effective owner rows
of the attached entries with capture support, including Hermes and remote entries. `attach` names the owner rows
that would miss the capture. For a read-only MCP client, provide only `--grants-like`. On a store with no attached
entries, leave both options out to use the new client's owner scope ([A store of clients alone](#a-store-of-clients-alone)).

```text
scope-recall attach --host claude-code --instance-root "<claude-code-home>" --root "<store>" --entry claude-code --display-name "Claude Code" --grants-like all --capture-like desk --runtime-config-from "<attached-runtime-config>"
scope-recall apply-install --host claude-code --target-plugin-dir %USERPROFILE%\.claude\skills\scope-recall --instance-root "<claude-code-home>" --agent-id "<store-agent-id>" --python "<claude-code-python>" --env-file "<credential-file>"
```

The plugin under `~/.claude/skills/` loads in every new Claude Code session of that user, the
desktop app's included; `claude plugin disable scope-recall@skills-dir` stops it. Its hooks record
each prompt as the owner's and each final reply as Claude Code's, and put what is remembered in
front of the prompt. What the model still has word for word is not put there again: an item that
stands only on this session's messages since its last compaction (the session record names it; with
none, since the session began) is left out, and other memories take its place. What was said before
a compaction reaches the model only as the compaction's summary, and is recalled. The
reminders Claude's desktop app puts in a message (a `<system-reminder>` block that opens a line) are
not the owner's words: they are neither recorded nor recalled for.
A turn is recorded under the prompt id supplied by Claude Code; a missing prompt id is refused.
At the end of each turn the Stop hook also reads the session record Claude Code keeps (the hook's
`transcript_path`) from where the last read stopped, and records what it shows being said: the
owner's messages, those sent while a turn was running included, and the text Claude Code shows
while it works. Tool calls and results, compaction summaries, task notifications and anything the
record does not mark as the owner's or as shown text are not recorded. A background task's
completion notice, which Claude Code hands to the model as a prompt, is not the owner's and is
neither recorded nor answered from memory. A message a hook already stored, or one still waiting in
the capture inbox, is recognised by its prompt id (one sent while a turn was running, which has none,
by its words and moment) and not stored twice; one that cannot be written now is written at a later turn. A long session is read over several turns, at most 3 s each. Where a
read stopped is kept in `<home>\scope-recall\transcripts`; deleting it only makes the next read
start from the top. Claude Code runs a hook command through a shell (Git Bash, or
PowerShell without it), so keep the interpreter, the home and the env file on ASCII paths without
spaces; `apply-install` refuses others. Its MCP tools read the store. The three tools that change
memory facts (`propose_memory`, `revise`, `forget`) are not offered: the store takes such a change only on the
word of the person's latest message in the same conversation, and Claude Code does not tell the tools
which conversation a call comes from, so the store would refuse each. Correct or delete through a Hermes
agent or Codex; the store is one, so the change holds for every entry. Each answer of the tools that
are offered names the gap `mcp_session_is_not_claude_code_conversation_id` (`..._workbuddy_...`,
`..._dsh_...` on those entries): the call is tied to no conversation. It is expected and needs
nothing.

Hooks and MCP servers use the shared library's resident recall service when it is available.
The existing worker starts and maintains that service; hooks and MCP servers publish activity but do not start
one themselves. Each request reloads its own entry binding before recall. Capture stays in the calling hook.
The default idle allowance is 120 minutes for local coding clients. A library-wide override takes precedence;
otherwise the longest enabled entry allowance applies. Without the worker or a ready service, hooks use bounded
direct recall. See [resident recall](host-integration.md#resident-recall) for lifecycle and diagnostics.

Claude Code or Codex on another machine attaches the same way, under a name of its own, and reaches
its entry here over HTTP on a private network: [remote-entries.md](remote-entries.md).

A Codex that keeps its own store today: pause its autostart, move `codex-installation.json` and
`data` aside, attach it with `--host codex` (its routes are the moved `data\runtime-config.json`),
and run `apply-install --host codex` without `--project-root`. Its hooks and MCP server then name
the home and serve every workspace. For a plugin managed with `apply-install`, run
`codex plugin add <plugin>@<marketplace>` to refresh the installed launcher, including when the package
version stays the same. Use the name in the local marketplace catalog and review changed hooks in Codex.
The interactive setup also refreshes an enabled local plugin whose cached launchers have changed.
The moved store's memories are not imported.

`doctor --host codex|claude-code|workbuddy|dsh|antigravity|minimax-code|cherry-studio --instance-root "<home>"` and `detach` work for these
entries as for a Hermes home.

## Attach WorkBuddy

Use the same package version for the shared worker and every entry.

WorkBuddy attaches the same way, as the owner at this machine, and runs the same hooks and MCP
server, which offers the same memory-reading tools and entry-authenticated handoff tools as Claude Code; its installer adds them to WorkBuddy's own `settings.json` and `mcp.json` rather than
writing a plugin ([WorkBuddy installation](install/workbuddy.md)):

```text
scope-recall attach --host workbuddy --instance-root "<workbuddy-home>" --root "<store>" --entry workbuddy --display-name WorkBuddy --grants-like all --capture-like desk --runtime-config-from "<attached-runtime-config>"
scope-recall apply-install --host workbuddy --instance-root "<workbuddy-home>" --agent-id "<store-agent-id>" --python "<workbuddy-python>" --env-file "<credential-file>"
```

Quit WorkBuddy before `apply-install` and start it again after, then approve the MCP server
`scope-recall` in WorkBuddy's MCP settings. Resident recall is supplied by the shared worker,
independently of a conversation's MCP process. Its `Stop` hook reads WorkBuddy's session record.
Take the hooks out with `apply-uninstall` before `detach`;
`detach` alone leaves WorkBuddy's settings as they are.

## Attach dsh

Use the same package version for the shared worker and every entry.

dsh attaches the same way, as the owner at this machine. A plugin the installer writes runs the
same hooks (dsh's own hooks name no turn and no reply), and dsh's MCP client runs the same MCP
server, with the same memory-reading and handoff tools as Claude Code; the installer adds both as rows of dsh's home patch, `cordis.patch.yml`, and switches off
dsh's upload of its session logs to its model API ([dsh installation](install/dsh.md)):

```text
scope-recall attach --host dsh --instance-root "<dsh-home>" --root "<store>" --entry dsh --display-name "DeepSeek Harness" --grants-like all --capture-like desk --runtime-config-from "<attached-runtime-config>"
scope-recall apply-install --host dsh --instance-root "<dsh-home>" --agent-id "<store-agent-id>" --python "<dsh-python>" --env-file "<credential-file>"
```

Quit every dsh before `apply-install` and start it again after. Its prompt hook asks the entry's
worker-managed library recall service, as WorkBuddy's does. Its idle allowance follows the shared
[resident recall policy](host-integration.md#resident-recall). Take the rows out with
`apply-uninstall` before `detach`; `detach` alone leaves dsh's patch file as it is. For dsh on
another machine, attach its entry on the store machine and use the
[remote client installer](remote-entries.md#dsh-on-the-client-machine), not a local `apply-install`.

## A store of clients alone

Clients can share a store that no Hermes home is attached to. The first client attached to a new
store has no entry to take grants like, so it is given neither `--grants-like` nor
`--capture-like`: it gets the owner grants of a fresh installation, the ones a Hermes home
attached without `--grants-from` gets, and brings their owner scope into the store
(`new_scopes: 1`). It reads, writes and captures there as the owner at this machine. Each client
attached after it names it, or any entry attached since, as above. Codex, Claude Code, WorkBuddy
and dsh can each be the first:

```text
scope-recall init-shared --root "<store>"
scope-recall attach --host workbuddy --instance-root "<workbuddy-home>" --root "<store>" --entry workbuddy --display-name WorkBuddy --runtime-config-from "<runtime-config>"
scope-recall attach --host dsh --instance-root "<dsh-home>" --root "<store>" --entry dsh --display-name "DeepSeek Harness" --grants-like all --capture-like workbuddy --runtime-config-from "<runtime-config>"
```

With no attached home to take routes from, `--runtime-config-from` names a runtime config you
wrote with the model routes ([configuration.md](configuration.md)); `attach` binds what it writes
to the store whatever that file's `binding` block names, and the first client attached with one
gives the shared worker its routes. Then install each client as its section says, and give the
shared worker its credentials and register it as for a Hermes entry
([above](#make-a-store-and-attach-the-first-agent)). A first client given `--grants-like` or
`--capture-like` is refused. Later clients can request a command to inherit matching verified owner grants as described above.

A Hermes home attached to such a store later meets the clients in that scope when it is attached
without `--grants-from`, or with the grants of an installation made with the default
`--agent-workspace` (`hermes`): its owner rows read, write and capture into the clients' scope, so
it brings no scope of its own (`new_scopes: 0`), reads what the clients were told, and they read
what it is told, with nothing to change. An installation whose owner rows read and capture
elsewhere (one made with another `--agent-workspace`, say) keeps its scopes: its owner and the
clients do not hear each other, and `attach` refuses a later client that captures where the
clients do, naming that entry's owner rows. Change the grants on both sides
([Changing an entry's grants](#changing-an-entrys-grants)): let each owner row of the Hermes entry
read the clients' scope, and each client's owner row read the Hermes entry's owner scope. A client
attached after that with `--grants-like all` reads both.

## Check

```text
scope-recall entries --root "<store>"
scope-recall doctor --host hermes --instance-root "<home>"
```

`entries` lists each entry, whether it could verify a local pointer to this store, and when the store last heard
from it. It reads each local home's pointer holding that home's lock, one home at a time. `doctor` on an
attached home reports the shared store it belongs to, the store's health
and the shared worker's registration.

## Changing an entry's grants

`owner_principals` declares that these identities belong to one and the same owner. It is not a list of different
people who share administrative access. First-person facts under the listed identities are read together in
`profile` and `entity`, within existing read scopes and publication checks.

An entry keeps the grants it was attached with: its owner principals, the capture scope of each
audience kind, and its exact audience rows. An `attach` run again from the entry's home keeps them
too, a change made here included, with or without other entries attached, and needs none of the
options grants are taken from (`--grants-from`, `--grants-like`, `--capture-like`); given, they are
not used, and its result says so (`grants_kept`). To add a route (a gateway DM of the owner), let a
row read another scope (a conversation another route captured into, or an older scope), or take a
row away, change them from an edited copy:

```text
scope-recall grants --instance-root "<home>" --out "<grants-file>"
rem edit "<grants-file>"
scope-recall grants --instance-root "<home>" --grants-from "<grants-file>"
rem stop the entry's host (its gateway, or the client)
scope-recall grants --instance-root "<home>" --grants-from "<grants-file>" --apply
rem start it again, then doctor
```

The first command writes the entry's grants to a new file. The second checks the edited copy and
shows the change and writes nothing: the rows that go and the rows that come, each whole, with
the scopes it reads, writes and captures into (two rows may share a route, and each counts);
whether the rows kept changed order (`rows_reordered`); each route a row names that would read,
write or capture otherwise, as its sessions bind before and after (`routes_changed`: of the rows a
session matches, the first that captures into a scope it may write decides, so the order of rows
counts, and an owner row grants only with its principal); the owner principals; the scopes the
entry gains or gives up; and any owner row that grants nothing.
With `--apply` it writes the store's manifest, and the entry's runtime config when the scopes it
binds change, keeping a copy of each file under `receipts\`, with `grants-before.json`, the
grants as they were: applied the same way, it puts them back. A write that fails, the receipt's
included, puts the copies back (a file it could not put back is named with its copy, to copy by
hand); run again, the command also rebinds an entry config that a failed run left behind. From
reading the home's pointer to its last write it holds the home's lock and the store's
`commands.lock`, so no other shared-store command writes in between
([above](#make-a-store-and-attach-the-first-agent)).

A Hermes entry attached from a home whose installer never approved Hermes Desktop or
`hermes --tui` has no grant for that surface, and `apply-install --local-platform` refuses an
entry; its owner's sessions there bind no scope, and the host log and `doctor`
(`local_session_unbound`) say so. Add the surface as the installer would: the owner principal
`{"platform": "desktop", "user_id": "local"}` and an `owner_private` row on `desktop`, user
`local`, chat type `private`, chat `local`, thread `main`, an empty `gateway_session_key` and the
entry's `agent_workspace`, reading, writing and capturing into the scope the entry's CLI owner row
captures into. That route is also where the conversations Hermes's local session transport runs
for the gateway's own account bind ([Hermes installation](install/hermes.md)). An owner's login is
added the same way, the login in place of `local` as the principal's user and the row's user and
chat.

A row matches a session field by field, as at attach: `platform`, `user_id`, `chat_type`,
`chat_id`, `thread_id`, `gateway_session_key` (empty does not pin the host's session key) and
`agent_workspace`; there is no wildcard. An `owner_private` row grants something only when its
platform and user are among the owner principals, so add the principal with the row; one that
names no principal grants nothing, and the change lists it (`owner_rows_granting_nothing`), as
`doctor` does (`audience_owner_unverified`). Write and capture scopes must be among the row's
read scopes. Only scopes the store already holds are named: a scope comes into the store with an
entry that holds it. A change that would leave a scope held by no entry is refused: what is in it
would leave every binding, the worker's included; keep it on a row that only reads, or `detach`
the entry. So the store's own scopes, and the shared worker's config, never change here, and the
grants before a change apply back. A client (Codex, Claude Code, WorkBuddy, dsh) takes whoever
types into it for the owner, so its own route keeps an owner row, of an owner principal, that
reads and captures; a conversation row beside it is a grant like any other. Memories keep their
scopes and their entry; only who reads and writes them changes. Whoever can run this can grant
any route the store's memory, as whoever can write the manifest always could: it is an operator
command, never a host's.

## Detach, and going back

```text
scope-recall detach --instance-root "<home>"
```

`detach` removes the pointer and the entry's runtime config (copies are kept under
`receipts\`). The entry stays on record: its memories stay in the store and keep its mark. To
return an instance to its own store, detach it, rename `scope-recall.local-backup` back to
`scope-recall`, install the package version that store was last opened with, re-enable its
autostart and start its gateway.

## One owner, several entries

Each entry, and each surface of a Hermes entry, names the owner by a principal of its own. The store's manifest
approves those principals as one person's. Within the same authorized scope, a correction that can be recognized as
the same fact can become its next version, preserving the earlier value as history. First-person subjects remain
bound to each entry's original principal, and stored split facts are not automatically merged. The read-only
`profile` and `entity` views read those principals together when the manifest approves them as the same owner,
within the caller's existing scopes and publication checks. Each fact retains its subject, evidence and entry label.
An accepted, source-verified alias to an approved owner principal uses the same read equivalence; a name alone does
not establish it. Ambiguous names retain separate readable audience groups rather than joining their identities.
Only the local stdio MCP entry for an attached Codex, Claude Code, WorkBuddy or dsh client explicitly enables the
current-owner fallback. It uses the same installed-owner approval and human identity as that entry's captured user
input, and rechecks the manifest approval. The program does not compare the process's OS account with an installer
account. OS file permissions determine who can start the entry and read its configuration and store. Sharing an OS
account or granting another account access to the entry directories also shares its approved owner identity.
This does not bind a conversation, grant scopes or authorize mutations. Generic contexts, including hooks, handoffs,
private-state checks and remote HTTP, have owner equivalences without this fallback. Hermes surfaces keep their
existing speaker rules. See [profile and entity views](profile-entity.zh-CN.md)
for the word list and response fields. The shared
worker reads the approvals from the manifest each time it orders a new statement against a stored one. A principal
no entry approves as the owner's is somebody else, and that person's differing statement stays a proposal beside the
fact (`different_source_principal`).

`local` identifies the approved local owner, not a verified natural person. Hermes's account-bound local transport
retains its existing peer-account checks. Owner approvals are rechecked only through the last identity resolution;
they are not an atomic snapshot with the database and do not cover later manifest changes.

These corrections are stated in conversation and take effect through background consolidation.
Hermes and local Codex shared entries expose `revise` and `forget` when the host attests a verified binding
to the exact latest complete user message in that model request (`request_message_binding`); other MCP and remote
entries omit or refuse model mutations, and local memory management provides explicit correction and deletion
everywhere. See [Claim mutation](claim-mutation-contract.md) for host requirements and errors.

## Repeated evidence in recall

Automatic injection and current lookups prefer a matching first-hand statement or
source-backed fact when trusted owner bindings and audience proofs agree. The reader and both source
entries must resolve to the same owner; speaker identity remains human or assistant.
Missing owner binding preserves the existing order and content. Pairing across audiences needs
explicit evidence links whose nodes are readable in the current request.

A retelling is omitted only when its complete body equals the first-hand body
after collapsing whitespace. Proper substrings remain available even when all their
words occur in the original. Numbers, single characters, case, punctuation and
repetitions remain significant. Bounded or unfinished comparisons retain the
content. A pairing cutoff preserves completed ordering relations and all bodies;
unconfirmed pairs keep their original order. A retained retelling keeps its assistant
origin and entry labels and uses the existing `derived_summary` basis. The existing
`qualification_reason` field identifies the retelling's entry and a readable original
reference in both the packet and host-injected text. Original content and stored
evidence references remain unchanged. The packet does not publish a `restatement_of` field because
its transport has no field-capability negotiation. Historical reads and exact
references retain their existing semantics.

## Moving the store

1. Pause the shared worker (`autostart pause`), stop every attached host and any running resident
   recall server (`scope-recall resident stop`), and take a `backup`. The server reads the store, and on Windows its open
   files keep the old root from being removed.
2. Copy the whole root directory to the new place.
3. `scope-recall adopt --root <new root>`. It checks the store is the one its manifest names,
   records the new directory in the store, the manifest and the worker's config, and says what
   to do next.
4. Register the worker again (`autostart enable` with the new config path) and fill in `.env`
   for the new machine.
5. Attach every agent again from its home. An active entry can reuse its id from a new home when its previous
   local pointer is absent or points to a different local store. Detaching the entry releases its id for a new home.

## Upgrading

Stop all attached hosts, remote entry servers, resident recall and the shared worker before replacing packages.
Back up the store and its configuration. The shared worker and every entry run the same package version. Upgrade the worker's
environment first, then each entry's, and run `plan-install`/`apply-install` on each attached
home as after any upgrade; they recognize the pointer. Until the last one is done, `doctor` on
any entry may report `version_mismatch`. Each running process is judged against the package it
was loaded from, so upgrading one entry never makes another entry's process look stale.

## Limits

`recall` has no general per-entry filter. Dated-conversation questions can name an entry; local management
commands have an `--agent` filter and deletion previews include affected entries.

A deletion an agent's own store made before `import-entry` covers that agent's copies only. The
same thing told to another agent, in the same scope, comes in with that agent's store; delete it
again through any entry once both are imported.
