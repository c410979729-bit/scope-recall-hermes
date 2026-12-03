# Scope Recall

English | [简体中文](README.zh-CN.md)

[![PyPI version](https://img.shields.io/pypi/v/hermes-scope-recall)](https://pypi.org/project/hermes-scope-recall/)
[![Python versions](https://img.shields.io/pypi/pyversions/hermes-scope-recall)](https://pypi.org/project/hermes-scope-recall/)
[![Latest release](https://img.shields.io/github/v/release/c410979729-bit/scope-recall-hermes)](https://github.com/c410979729-bit/scope-recall-hermes/releases/latest)
[![License: MIT](https://img.shields.io/github/license/c410979729-bit/scope-recall-hermes)](LICENSE)

**Local-first, source-backed long-term memory for AI coding and desktop assistants.**  
Keep memory on one machine or share one SQLite truth store across your own agents, with verifiable source references, explicit scope boundaries, and optional local ONNX reranking.

*Current cycle: `4.2.1.dev0` (latest release: `4.2.0`) · [PyPI](https://pypi.org/project/hermes-scope-recall/) · [GitHub Releases](https://github.com/c410979729-bit/scope-recall-hermes/releases/latest) · [Changelog](CHANGELOG.md).*

---

## Why Scope Recall

- **SQLite truth with source evidence.** Captured turns live in a local SQLite database. Structured claims cite exact source revisions and text spans so an assistant can show where an answer came from, and unverified assistant restatements do not silently overwrite owner decisions.
- **High-precision, small-model-friendly recall.** Instead of flooding prompts with noisy chunks, Scope Recall combines lexical, structured-claim, dated, and vector channels with an optional local ONNX cross-encoder (`hs-rerank-1`). Across all 500 questions of LongMemEval-S, single-pass automatic recall delivers **1.72× the Top-6 precision** of Naive RAG (`40.2%` vs `23.4%`), **+24.0pp cleaner top-of-packet ordering** (`79.8%` vs `55.8%`, `p = 2.15e-20`), **30.7pp less noise tokens** (`46.1%` vs `76.8%`), and **45% fewer injected items** (`3.28` vs `6.00`).
- **Current facts beat outdated ones — with strict causal boundaries.** Knowledge updates supersede stale claims (`83.3%` overall / `85.7%` sealed on LongMemEval-S `knowledge-update`, beating Naive RAG by `+6.9pp` / `+10.2pp`), outdated-above-current inversions drop to `3.3%`, negated distractors drop to `0.0%`, and strict causal timestamps (`occurred_at <= now`) prevent leaking future conversations.
- **One store across seven hosts, strict isolation.** Connect Hermes, Codex, Claude Code, Antigravity, WorkBuddy, DeepSeek Harness, and Cherry Studio to one local or shared store. Each entry keeps its own approved audience scopes and project/worktree boundaries.
- **Zero API cost to start, local-first privacy.** Capture and lexical search work without any model key or token budget; add a vector route and/or local ONNX reranking (~90 ms median on the synthetic benchmark) when you want semantic ranking. Includes inline `<private>...</private>` redaction, timed private mode, secret scrubbing before storage, a local web UI (`scope-recall ui`), plus import, export, and verified backup/restore.

## Verified Benchmarks

Measured under identical local model routes (`DeepSeek-V4.1-Flash` + `Qwen3-Embedding-4B` + local `hs-rerank-1` ONNX, single-pass automatic recall with no agentic follow-up tools) across the entire 500-question **LongMemEval-S** corpus (50 `dev`, 150 `regression`, and 300 strictly blind `sealed` questions):

| Split / Metric | `4.1.1` (ONNX) | **`4.2.0` (ONNX)** | Naive RAG (Top-6) | Paired Stat (`4.2.0` vs `4.1.1` / Naive RAG) |
|---|---:|---:|---:|---|
| **300q Sealed (Blind) — Accuracy** | `52.0%` | **`61.7%`** | `71.3%` | **`+9.7pp`** (`p = 0.00077`, Holm sig) |
| **300q Sealed — Causally Valid (275q)**\* | `55.6%` | **`65.8%`** | `70.5%` | **`+10.2pp`** vs `4.1.1`; `-4.7pp` vs RAG (`p = 0.14`, n.s.) |
| **500q Full Corpus — Accuracy** | `51.2%` | **`63.0%`** | `71.6%` | **`+11.8pp`** (`p = 5.69e-8`, Holm sig) |
| **500q Full Corpus — Causally Valid (456q)**\* | `54.4%` | **`67.1%`** | `70.4%` | **`+12.7pp`** vs `4.1.1`; `-3.3pp` vs RAG (`p = 0.17`, n.s.) |
| **500q Full Session Recall (All)** | `44.6%` | **`63.8%`** | `78.2%` | **`+19.2pp`** (`98w / 2l`, `p = 7.97e-27`) |
| **500q Full Turn Recall (All)** | `39.5%` | **`57.4%`** | `64.9%` | **`+18.0pp`** (`88w / 2l`, `p = 6.62e-24`) |
| **500q Top-3 / Top-6 Precision (`P@3` / `P@6`)** | `32.1%` / `29.3%` | **`46.9%` / `40.2%`** | `36.3%` / `23.4%` | **`+10.6pp` / `1.72×`** over Naive RAG |
| **500q No Noise Above Answer** | `81.8%` | **`79.8%`** | `55.8%` | **`+24.0pp`** over Naive RAG (`p = 2.15e-20`) |
| **500q Noise Token Ratio / Items per Turn** | `35.1%` / `1.89` | **`46.1%` / `3.28`** | `76.8%` / `6.00` | **`-30.7pp`** less noise, **45% fewer items** |
| **500q Knowledge Update / Preference / Abstention** | `77.8%` / `16.7%` / `93.3%` | **`83.3%` / `33.3%` / `96.7%`** | `76.4%` / `20.0%` / `96.7%` | Beats Naive RAG by **`+6.9pp`** / **`+13.3pp`** (`100%` abstention on sealed) |

*\*44 of the 500 upstream LongMemEval-S questions (25 in `sealed`) have gold sessions dated after `question_date`. Scope Recall enforces causal time (`occurred_at <= now`) and never leaks future sessions, whereas Naive RAG ignores timestamps (`37/44 = 84.1%` answered via future sessions).*

- **Conflict resolution (`FactConsolidation single-hop 6k`, 100q):** `98.0%` exact match (`100/100` retrieval parity with `4.1.1`).
- **Retrieval hygiene (`compare_modes`, real local ONNX):** `dev` passes 14/14 hard limits (`0` cross-scope leaks, `0` assistant active claims), `outdated_above_current` halved (`6.7% → 3.3%`), negated distractors eliminated (`14.3% → 0.0%`), and explicit `R@1` improved by `+11.2pp` (`dev`) / `+11.5pp` (`heldout`). See [Memory benchmarks](docs/benchmarks.md) for reproduction commands.

## Architecture

```mermaid
flowchart LR
    H["AI Hosts (Hermes, Codex, Claude Code, Antigravity, WorkBuddy, dsh, Cherry Studio)"]
    I["Native Provider / Hooks / MCP"]
    R["Resident Recall Service (optional)"]
    DB[("SQLite Truth Store (sources, lexical index, claims, episodes)")]
    V["Rebuildable Vector Companion (optional)"]
    ONNX["Local ONNX Reranker (hs-rerank-1, optional)"]
    W["Background Worker (consolidation, embeddings, upkeep)"]

    H --> I
    I --> R
    I --> DB
    R --> DB
    R --> V
    R --> ONNX
    W --> DB
    W --> V
```

## Quick start

Requires Python 3.11–3.14.

1. **Install the package:**

   ```bash
   python -m pip install -U "hermes-scope-recall[codex]"
   ```

   *(The `[codex]` extra installs the shared MCP server dependencies used by desktop and CLI hosts, not only Codex.)*

   To also enable the optional local ONNX reranker (`hs-rerank-1`):

   ```bash
   python -m pip install -U "hermes-scope-recall[codex,rerank-onnx]"
   ```

   To install from a local source checkout instead of PyPI:

   ```bash
   python -m pip install -U ".[codex]"
   ```

2. **Configure hosts and store:**

   ```bash
   scope-recall setup
   ```

   Review the detected hosts and store layout, then confirm the plan.

3. **Approve and verify:**  
   Approve the integration in your host, open a new session, send a distinctive test phrase, finish the turn, then ask for that phrase in a second session.

## Supported hosts

| Host | Integration | Capture & recall | Guide |
|---|---|---|---|
| **Hermes** | Native memory provider + hooks | Full capture, automatic recall, tools, remote client | [Setup and local identity](docs/install/hermes.md) |
| **Codex** | Hooks + MCP server | Full capture, automatic recall, MCP tools | [Setup and hook review](docs/install/codex.md) |
| **Claude Code** | Hooks + MCP server | Full capture, automatic recall, MCP tools | [Setup](docs/install/claude-code.md) |
| **Antigravity** | Hooks + MCP server | Full capture, automatic recall, MCP tools | [Set up capture and recall](docs/install/antigravity.md) |
| **WorkBuddy** | Hooks + MCP server | Full capture, automatic recall, MCP tools | [Setup and MCP approval](docs/install/workbuddy.md) |
| **DeepSeek Harness (`dsh`)** | Native plugin + MCP server | Full capture, automatic recall, MCP tools | [Setup and plugin check](docs/install/dsh.md) |
| **Cherry Studio** | MCP server | Read-only search over an existing store | [Connect a read-only MCP entry](docs/install/cherry-studio.md) |

*Cherry Studio searches an existing store through MCP; use another connected host to capture new memories. Shared stores and standalone local Hermes installs also support the worker-managed resident recall service.*

## How recall works

1. **Multi-channel retrieval:** Combines lexical matches, structured claims, and vector matches (when an embedding route is configured) within a single bounded request window.
2. **Evidence & deduplication:** Checks source visibility, audience boundaries, and session delivery history; collapses duplicate captures and filters complete restatements of host instructions already loaded in the session.
3. **Optional local reranking & clues:** In the default `auto` gatekeeper mode, when the optional `rerank-onnx` extra and `hs-rerank-1` model assets are ready, a local cross-encoder scores candidates before injection. Strong grounded evidence is injected with source references, while weaker candidates can be surfaced as compact clues expandable via `inspect`.
4. **Resident recall:** A background worker can keep a local loopback recall process warm for shared stores and standalone local Hermes installations so per-turn hooks stay responsive. See [Local reranking and resident recall](docs/configuration.md#recall-and-reranking).

## Documentation

### Setup and deployment
- [Installation and upgrades](docs/install.md) — host approval, model routes, and verification
- [Shared stores](docs/shared-store.md) — sharing one truth store across multiple local agents
- [Remote entries](docs/remote-entries.md) — connecting another computer over an authenticated endpoint
- [Docker](docs/docker.md) — containerized server setup
- [Migration instructions](maintenance/AGENT_WORKFLOW.md) — upgrading older installations

### Daily use and data lifecycle
- [Local interface (`scope-recall ui`)](docs/ui.md) — browse evidence, revise or mute memories, and inspect diagnostics
- [Private mode](docs/private-mode.md) — inline `<private>` spans and timed recording pauses
- [Import](docs/import.md) · [Export](docs/export.md) · [Backup and restore](docs/backup-restore.md) — move conversations in and out safely

### Contracts, diagnostics, and development
- [Host identity and data access](docs/host-integration.md#data-and-host-boundaries) — scope grants, worktree rules, and trust boundaries
- [Claim evidence and mutation contract](docs/claim-mutation-contract.md) — how facts are grounded and revised
- [Background work](docs/background-work.md) and [task handoffs](docs/host-integration.md#task-handoffs) — worker queues and cross-agent handoffs
- [Profile and entity views (Chinese)](docs/profile-entity.zh-CN.md) and [evidence paths (Chinese)](docs/trace.zh-CN.md)
- [Development and benchmarks](CONTRIBUTING.md) — running test tiers, quality gates, and recall benchmarks
