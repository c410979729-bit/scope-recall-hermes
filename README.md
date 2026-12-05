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
- **High-precision, small-model-friendly recall.** Instead of flooding prompts with noisy chunks, Scope Recall combines lexical, structured-claim, dated, and vector channels with an optional local ONNX cross-encoder (`hs-rerank-1`). Across 2,094 strictly sealed blind questions on three public benchmarks, single-pass automatic recall beats Naive RAG Top-6 by **+23.5pp** on MemoryAgentBench `Conflict_Resolution` 32k (`80.5%` vs `57.0%`, `2.27` vs `6.00` items/turn), **+6.0pp** on LoCoMo (`68.4%` vs `62.4%`, `2.17×` Top-6 precision), and **+0.7pp** on causally valid LongMemEval-S (`69.5%` vs `68.7%`) with **-30.1pp fewer noise tokens** (`46.1%` vs `76.2%`) and **44% fewer injected items** (`3.34` vs `6.00`).
- **Current facts beat outdated ones — with strict causal boundaries.** Knowledge updates supersede stale claims (**`91.8%`** on LongMemEval-S sealed `knowledge-update`, beating Naive RAG by `+14.3pp`; **`80.5%`** on MemoryAgentBench `Conflict_Resolution` 32k with multi-hop at **`63.0%`** vs Naive RAG's `14.0%`), `outdated_above_current` drops to `0.0%` on the synthetic `dev` gate, negated distractors stay at `0.0%`, and strict causal timestamps (`occurred_at <= now`) prevent leaking future conversations.
- **One store across eight hosts, strict isolation.** Connect Hermes, Codex, Claude Code, MiniMax Code, Antigravity, WorkBuddy, DeepSeek Harness, and Cherry Studio to one local or shared store. Each entry keeps its own approved audience scopes and project/worktree boundaries.
- **Zero API cost to start, local-first privacy.** Capture and lexical search work without any model key or token budget; add a vector route and/or local ONNX reranking (~90 ms median on the synthetic benchmark) when you want semantic ranking. Includes inline `<private>...</private>` redaction, timed private mode, secret scrubbing before storage, a local web UI (`scope-recall ui`), plus import, export, and verified backup/restore.

## Verified Benchmarks

Measured under identical local model routes (`DeepSeek-V4.1-Flash` + `Qwen3-Embedding-4B` + local `hs-rerank-1` ONNX, single-pass automatic recall with no agentic follow-up tools) across **2,094 strictly sealed unseen questions** spanning three published memory benchmarks (**6,282 paired evaluations**). All three sealed benchmarks pass Holm-Bonferroni corrected significance (`p_Holm < 0.05`) over `4.2.0`:

### Sealed Blind Accuracy Across Three Benchmarks

| Sealed Benchmark | Questions | `4.2.0` (ONNX) | **`4.2.1.dev0` (`main`)** | Naive RAG (Top-6) | Paired Stat (`main` vs `4.2.0` / Naive RAG) |
|---|---:|---:|---:|---:|---|
| **MemoryAgentBench `Conflict_Resolution` 32k** (ICLR 2026) | 200 | `49.5%`<br>(`97.0%` sh / `2.0%` mh) | **`80.5%`**<br>(**`98.0%`** sh / **`63.0%`** mh) | `57.0%`<br>(`100.0%` sh / `14.0%` mh) | **`+31.0pp`** vs `4.2.0` (`64w/2l`, Holm `p = 1.80e-16`); **`+23.5pp`** vs RAG (`53w/6l`, Holm `p = 5.26e-10`) |
| **LoCoMo Sealed** (ACL 2024, 8 unseen convs, LLM-Judge) | 1,594 | `66.0%`<br>(ans. `57.6%`) | **`68.4%`**<br>(ans. **`60.6%`**) | `62.4%`<br>(ans. `53.5%`) | **`+2.4pp`** vs `4.2.0` (`97w/58l`, Holm `p = 0.0043`); **`+6.0pp`** vs RAG (`198w/102l`, Holm `p = 6.37e-8`) |
| **LongMemEval-S Sealed — Causally Valid**\* (ICLR 2025) | 275 | `64.7%` | **`69.5%`** | `68.7%` | **`+4.7pp`** vs `4.2.0` (`18w/5l`, `p = 0.0106`); **`+0.7pp`** over RAG with **`-30.1pp` less noise** |
| **LongMemEval-S Sealed — All**\* (ICLR 2025) | 300 | `61.7%` | **`65.7%`** | `68.0%`\* | **`+4.0pp`** vs `4.2.0` (`21w/9l`, Holm `p = 0.0428`; up from `4.1.1`'s `52.0%`) |

### Context Purity, Precision, and Key Categories (`4.2.1.dev0` vs Naive RAG Top-6)

| Benchmark / Metric | `4.2.0` (ONNX) | **`4.2.1.dev0` (`main`)** | Naive RAG (Top-6) | `main` vs Naive RAG |
|---|---:|---:|---:|---|
| **LoCoMo (1,594q) — Turn Recall / `P@3` / `P@6`** | `58.7%` / `24.5%` / `15.5%` | **`64.3%` / `29.7%` / `23.2%`** | `51.6%` / `17.3%` / `10.7%` | **`+12.6pp`** recall, **`1.71×` / `2.17×`** precision |
| **LoCoMo (1,594q) — No Noise Above / Noise Tokens / Items** | `47.3%` / `84.7%` / `5.54` | **`52.6%` / `75.2%` / `4.47`** | `31.2%` / `86.4%` / `6.00` | **`+21.5pp`** cleaner top, **`-11.3pp`** noise, **26% fewer items** |
| **LoCoMo — Single-Hop / Temporal / Adversarial Abstention** | `69.5%` / `51.4%` / `95.0%` | **`74.3%` / `57.6%` / `95.5%`** | `63.8%` / `52.9%` / `93.3%` | **`+10.5pp`** / **`+4.7pp`** / **`+2.2pp`** |
| **LongMemEval-S Sealed (300q) — `P@3` / `P@6`** | `46.9%` / `40.4%` | **`46.8%` / `39.6%`** | `37.0%` / `23.8%` | **`+9.8pp` / `1.66×`** precision |
| **LongMemEval-S Sealed (300q) — No Noise Above / Noise / Items** | `80.0%` / `43.7%` / `3.15` | **`78.3%` / `46.1%` / `3.34`** | `56.7%` / `76.2%` / `6.00` | **`+21.7pp`** cleaner top, **`-30.1pp`** noise, **44% fewer items** |
| **LongMemEval-S Sealed — Knowledge Update / Multi-Session / Abstention** | `87.8%` / `45.1%` / `100.0%` | **`91.8%` / `50.7%` / `100.0%`** | `77.6%` / `49.3%` / `94.4%` | **`+14.3pp`** / **`+1.4pp`** / **`+5.6pp`** (zero category regressions vs `4.2.0`) |

*\*25 of the 300 upstream LongMemEval-S `sealed` questions (24 `temporal-reasoning` + 1 `abstention`) have gold sessions dated after `question_date`. Scope Recall enforces causal time (`occurred_at <= now`) and never leaks future sessions, whereas Naive RAG ignores timestamps (`14/24` answered via future sessions). On LongMemEval-S `sealed`, `4.2.0` and `4.2.1.dev0` are compared on the exact same 300 settled stores (`82.3%` consolidated / `93.0%` embedded within the 1,800s per-store settle cap; `4.2.0` matches its fully settled `61.7%` score).*

- **MemoryAgentBench `Conflict_Resolution` 6k (200q):** **`93.5%`** overall (`4.2.0`: `51.0%`; Naive RAG: `59.0%`), with multi-hop jumping from `2.0%` to **`87.0%`**.
- **Retrieval hygiene (`compare_modes`, real local ONNX `hs-rerank-1`):** `dev` passes **12/12 hard limits** (`0` cross-scope leaks, `0.0%` `outdated_above_current`, `0.0%` negated distractors, `100%` multi-hop, `100%` temporal answered, `100%` assistant attribution); `heldout` maintains `0` leaks, `100%` multi-hop `R@3`, and `6.7%` `outdated_above_current`. See [Memory benchmarks](docs/benchmarks.md) for reproduction commands.

## Architecture

```mermaid
flowchart LR
    H["AI Hosts (Hermes, Codex, Claude Code, MiniMax Code, Antigravity, WorkBuddy, dsh, Cherry Studio)"]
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
| **MiniMax Code** | Hooks + MCP server | Full capture, automatic recall, MCP tools | [Setup](docs/install/minimax-code.md) |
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
