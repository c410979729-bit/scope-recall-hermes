# Scope Recall

[English](README.md) | 简体中文

[![PyPI version](https://img.shields.io/pypi/v/hermes-scope-recall)](https://pypi.org/project/hermes-scope-recall/)
[![Python versions](https://img.shields.io/pypi/pyversions/hermes-scope-recall)](https://pypi.org/project/hermes-scope-recall/)
[![Latest release](https://img.shields.io/github/v/release/c410979729-bit/scope-recall-hermes)](https://github.com/c410979729-bit/scope-recall-hermes/releases/latest)
[![License: MIT](https://img.shields.io/github/license/c410979729-bit/scope-recall-hermes)](LICENSE)

**面向 AI 编程与桌面助手的本地优先、可溯源长期记忆系统。**  
既可以在单机使用，也可以让同一台或跨设备的多款 AI 助手共用一份 SQLite 真值记忆库；每条召回都带原文出处，支持严格的权限/项目边界，并可选配全本地 ONNX 语义重排。

*当前开发周期：`4.2.1.dev0`（最新正式版：`4.2.0`）· [PyPI](https://pypi.org/project/hermes-scope-recall/) · [GitHub Releases](https://github.com/c410979729-bit/scope-recall-hermes/releases/latest) · [更新日志](CHANGELOG.md)。*

---

## 核心特性

- **SQLite 真值源 + 证据链溯源**：所有捕获对话持久化在本地 SQLite 数据库中，结构化记忆必须精确引用原始记录版本与字符区间，助手能说清结论出处，未经确认的助手复述也不会静默覆盖主人的决定。
- **高精度、不乱召回、对小模型友好**：摒弃“把大量噪音塞满上下文”的粗暴做法，融合词法、结构化主张、时间窗口与向量多路通道，并支持本地 ONNX 交叉编码重排（`hs-rerank-1`）。在三大公开基准共 **2,094 道严格封存盲测题**的单次自动召回中，全面超越 Naive RAG Top-6：MemoryAgentBench `Conflict_Resolution` 32k 领先 **`+23.5pp`**（`80.5%` vs `57.0%`，每轮仅注入 `2.27` 条 vs `6.00` 条），LoCoMo 领先 **`+6.0pp`**（`68.4%` vs `62.4%`，Top-6 精准度达 **`2.17 倍`**），LongMemEval-S 因果有效子集反超 **`+0.7pp`**（`69.5%` vs `68.7%`）同时噪音 Token 占比直降 **`30.1pp`**（`46.1%` vs `76.2%`）、注入条数少 **44%**（`3.34` vs `6.00`）。
- **记得准、新事实压旧事实、严守因果时钟**：新决定自动覆盖过期事实（LongMemEval-S 盲测知识更新题 **`91.8%`**，领先 Naive RAG **`+14.3pp`**；MemoryAgentBench `Conflict_Resolution` 32k 达 **`80.5%`**，其中多跳冲突推理 **`63.0%`** 达到 Naive RAG `14.0%` 的 **4.5 倍**）；合成基准 `dev` 门禁下旧值倒挂率压至 **`0.0%`**、否定句干扰保持 **`0.0%`**；严格按 `occurred_at <= now` 执行因果时间边界，绝不穿越泄露“未来”对话。
- **8 款宿主共享一份记忆，边界互不串权**：支持 Hermes、Codex、Claude Code、MiniMax Code、Antigravity、WorkBuddy、DeepSeek Harness（`dsh`）与 Cherry Studio 接入同一个本地或共享库，每个入口独立持有授权范围（scope）与项目/worktree 边界。
- **零模型成本开箱即用，本地可控隐私**：原文采集和词法检索不依赖任何 API 密钥或 token 预算；按需接入向量路由与后台常驻本地 ONNX 重排（合成基准中位耗时约 ~90 ms）。内置 `<private>...</private>` 行内过滤、按时段暂停记录、入库前敏感凭据脱敏、本地 Web 管理面板（`scope-recall ui`），以及完整的导入、导出和校验备份恢复。

## 实测基准对比

在完全一致的本地模型与环境（`DeepSeek-V4.1-Flash` + `Qwen3-Embedding-4B` + 本地 `hs-rerank-1` ONNX，单次自动召回、不触发额外工具补查）下，覆盖三大顶会公开基准共 **2,094 道严格封存未见题（6,282 次配对盲测）**。相较 `4.2.0`，三榜全部通过 Holm-Bonferroni 多重检验校正（`p_Holm < 0.05`）：

### 三大公开基准严格封盲准确率总览

| 封存盲测基准 | 题量 | `4.2.0`（ONNX） | **`4.2.1.dev0`（`main`）** | Naive RAG（Top-6） | 配对统计检验（`main` 对比 `4.2.0` / Naive RAG） |
|---|---:|---:|---:|---:|---|
| **MemoryAgentBench `Conflict_Resolution` 32k**（ICLR 2026） | 200 | `49.5%`<br>（单跳 `97.0%` / 多跳 `2.0%`） | **`80.5%`**<br>（单跳 **`98.0%`** / 多跳 **`63.0%`**） | `57.0%`<br>（单跳 `100.0%` / 多跳 `14.0%`） | 较 `4.2.0` **`+31.0pp`**（`64 胜 2 负`，Holm `p = 1.80e-16`）；较 RAG **`+23.5pp`**（`53 胜 6 负`，Holm `p = 5.26e-10`） |
| **LoCoMo Sealed**（ACL 2024，8 段未见对话，LLM 裁判） | 1,594 | `66.0%`<br>（可答题 `57.6%`） | **`68.4%`**<br>（可答题 **`60.6%`**） | `62.4%`<br>（可答题 `53.5%`） | 较 `4.2.0` **`+2.4pp`**（`97 胜 58 负`，Holm `p = 0.0043`）；较 RAG **`+6.0pp`**（`198 胜 102 负`，Holm `p = 6.37e-8`） |
| **LongMemEval-S Sealed — 因果有效子集**\*（ICLR 2025） | 275 | `64.7%` | **`69.5%`** | `68.7%` | 较 `4.2.0` **`+4.7pp`**（`18 胜 5 负`，`p = 0.0106`）；**反超 RAG `+0.7pp`** 且噪音少 **`30.1pp`** |
| **LongMemEval-S Sealed — 全量 300 题**\*（ICLR 2025） | 300 | `61.7%` | **`65.7%`** | `68.0%`\* | 较 `4.2.0` **`+4.0pp`**（`21 胜 9 负`，Holm `p = 0.0428`；较 `4.1.1` 的 `52.0%` 累计 `+13.7pp`） |

### 上下文纯度、Top-K 精准度与关键题类明细（`4.2.1.dev0` 对比 Naive RAG Top-6）

| 基准 / 评测指标 | `4.2.0`（ONNX） | **`4.2.1.dev0`（`main`）** | Naive RAG（Top-6） | `main` 对比 Naive RAG |
|---|---:|---:|---:|---|
| **LoCoMo（1,594 题）— 轮次召回 / `P@3` / `P@6`** | `58.7%` / `24.5%` / `15.5%` | **`64.3%` / `29.7%` / `23.2%`** | `51.6%` / `17.3%` / `10.7%` | 召回 **`+12.6pp`**，精准度 **`1.71 倍` / `2.17 倍`** |
| **LoCoMo（1,594 题）— 无前置噪音 / 噪音 Token / 条数** | `47.3%` / `84.7%` / `5.54` | **`52.6%` / `75.2%` / `4.47`** | `31.2%` / `86.4%` / `6.00` | 顶部干净 **`+21.5pp`**，噪音降 **`11.3pp`**，少注 **26%** |
| **LoCoMo — 单跳 / 时间推理 / 对抗拒答** | `69.5%` / `51.4%` / `95.0%` | **`74.3%` / `57.6%` / `95.5%`** | `63.8%` / `52.9%` / `93.3%` | **`+10.5pp`** / **`+4.7pp`** / **`+2.2pp`** |
| **LongMemEval-S 盲测（300 题）— `P@3` / `P@6`** | `46.9%` / `40.4%` | **`46.8%` / `39.6%`** | `37.0%` / `23.8%` | 精准度领先 **`+9.8pp` / `1.66 倍`** |
| **LongMemEval-S 盲测（300 题）— 无前置噪音 / 噪音 / 条数** | `80.0%` / `43.7%` / `3.15` | **`78.3%` / `46.1%` / `3.34`** | `56.7%` / `76.2%` / `6.00` | 顶部干净 **`+21.7pp`**，噪音降 **`30.1pp`**，少注 **44%** |
| **LongMemEval-S 盲测 — 知识更新 / 跨会话 / 拒答** | `87.8%` / `45.1%` / `100.0%` | **`91.8%` / `50.7%` / `100.0%`** | `77.6%` / `49.3%` / `94.4%` | **`+14.3pp`** / **`+1.4pp`** / **`+5.6pp`**（全部 7 类较 `4.2.0` 零回退） |

*\*注：LongMemEval-S 上游 300 题封盲集中有 25 题（24 题 `temporal-reasoning` + 1 题 `abstention`）的标准答案会话日期晚于提问日期。Scope Recall 严格执行因果时钟（`occurred_at <= now`）不泄露未来对话，而 Naive RAG 忽略时间戳直接在 24 道时间题上靠未来会话拿到 14 分。LongMemEval-S 封盲对比中 `4.2.0` 与 `4.2.1.dev0` 在同一套 300 个库上严格同库复盘（1,800s 单库上限内完成 `82.3%` 沉淀与 `93.0%` 向量化，其中 `4.2.0` 与全量充分沉淀的 `61.7%` 完全一致）。*

- **MemoryAgentBench `Conflict_Resolution` 6k（200 题）**：总准确率 **`93.5%`**（`4.2.0` 为 `51.0%`，Naive RAG 为 `59.0%`），其中多跳冲突推理从 `2.0%` 跃升至 **`87.0%`**。
- **检索卫生与隔离门禁（`compare_modes`，真实本地 ONNX `hs-rerank-1`）**：`dev` 12/12 硬指标全过（零跨 scope 泄露、`outdated_above_current = 0.0%`、否定句干扰 `0.0%`、多跳 `100%`、时间题 `100%`、助手归属 `100%`）；`heldout` 保持零泄露、多跳 `R@3 = 100%`、旧值倒挂 `6.7%`。复现方式见 [评测基准说明](docs/benchmarks.md)。

## 架构概览

```mermaid
flowchart LR
    H["AI 宿主 (Hermes, Codex, Claude Code, MiniMax Code, Antigravity, WorkBuddy, dsh, Cherry Studio)"]
    I["原生插件 / Hooks / MCP 服务"]
    R["本地常驻召回服务 (可选)"]
    DB[("SQLite 真值库 (原文、词法索引、结构化记忆、任务片段)")]
    V["可重建向量伴随库 (可选)"]
    ONNX["本地 ONNX 重排模型 (hs-rerank-1, 可选)"]
    W["后台工人 (整理提炼、向量写入、日常维护)"]

    H --> I
    I --> R
    I --> DB
    R --> DB
    R --> V
    R --> ONNX
    W --> DB
    W --> V
```

## 快速开始

需要 Python 3.11–3.14。

1. **安装正式包：**

   ```bash
   python -m pip install -U "hermes-scope-recall[codex]"
   ```

   *（注：`[codex]` 附加项安装的是各桌面/命令行宿主共用的 MCP 服务依赖，不仅限于 Codex 使用。）*

   如需同时启用可选的本地 ONNX 重排（`hs-rerank-1`）：

   ```bash
   python -m pip install -U "hermes-scope-recall[codex,rerank-onnx]"
   ```

   如果从本地源码目录安装：

   ```bash
   python -m pip install -U ".[codex]"
   ```

2. **自动检测宿主并初始化：**

   ```bash
   scope-recall setup
   ```

   核对检测到的宿主和记忆库路径后确认执行。

3. **在宿主里批准并验证：**  
   在对应助手中批准插件/MCP 接入后新开一个会话，发送一句有区分度的测试短语并完成该轮对话，再新开第二个会话询问这句短语即可验证跨会话召回。

## 支持的宿主

| 宿主 | 接入方式 | 能力范围 | 配置文档 |
|---|---|---|---|
| **Hermes** | 原生记忆提供方 + 钩子 | 采集、自动召回、工具调用、远程客户端 | [安装与本地身份配置](docs/install/hermes.md) |
| **Codex** | 钩子 + MCP 服务 | 采集、自动召回、MCP 工具 | [安装与钩子检查](docs/install/codex.md) |
| **Claude Code** | 钩子 + MCP 服务 | 采集、自动召回、MCP 工具 | [安装指南](docs/install/claude-code.md) |
| **MiniMax Code** | 钩子 + MCP 服务 | 采集、自动召回、MCP 工具 | [安装指南](docs/install/minimax-code.md) |
| **Antigravity** | 钩子 + MCP 服务 | 采集、自动召回、MCP 工具 | [采集与召回配置](docs/install/antigravity.md) |
| **WorkBuddy** | 钩子 + MCP 服务 | 采集、自动召回、MCP 工具 | [安装与 MCP 批准](docs/install/workbuddy.md) |
| **DeepSeek Harness (`dsh`)** | 原生插件 + MCP 服务 | 采集、自动召回、MCP 工具 | [安装与插件校验](docs/install/dsh.md) |
| **Cherry Studio** | MCP 服务 | 对已有记忆库的只读检索 | [只读 MCP 接入](docs/install/cherry-studio.md) |

*Cherry Studio 通过 MCP 只读检索已有记忆库；新增对话记录请使用其他已接入宿主采集。共享记忆库与独立本地 Hermes 安装同时支持由后台工人托管的常驻召回服务。*

## 召回如何工作

1. **多路合并检索**：在受控耗时窗口内并行汇总词法匹配、结构化主张（claims）和向量匹配（配置了向量路由时）。
2. **证据校验与去噪**：统一校验可见性、权限边界与当前会话已送达记录，折叠重复采集，并过滤与宿主已加载指令完全重复的条目。
3. **可选本地重排与线索模式**：在默认 `auto` 门控模式下，安装 `rerank-onnx` 并准备好 `hs-rerank-1` 模型后会自动使用本地交叉编码器打分；高把握的带证据记录直接注入上下文，较弱候选可作为紧凑线索返回，供助手按需调用 `inspect` 展开。
4. **常驻召回服务**：后台工人可为共享库及独立本地 Hermes 实例维持常驻回环召回进程，减少每轮冷启动与 GIL 竞争。详见 [本地重排与常驻召回配置](docs/configuration.md#recall-and-reranking)。

## 文档导航

### 安装与部署
- [安装与升级总览](docs/install.md) — 宿主授权、模型路由与验收方法
- [共享记忆库](docs/shared-store.md) — 本机多 agent 共用同一份真值库
- [远程客户端接入](docs/remote-entries.md) — 跨电脑通过鉴权端点连接共享库
- [Docker 部署](docs/docker.md) — 容器化运行说明
- [旧版本迁移说明](maintenance/AGENT_WORKFLOW.md) — 历史版本升级路径

### 日常使用与数据管理
- [本地 Web 管理界面（`scope-recall ui`）](docs/ui.md) — 查看证据、修订或静音记忆、排查诊断日志
- [隐私模式](docs/private-mode.md) — `<private>` 行内脱敏与按时段暂停记录
- [导入](docs/import.md) · [导出](docs/export.md) · [备份与恢复](docs/backup-restore.md) — 安全迁移与容灾

### 契约、诊断与开发
- [宿主身份与数据边界](docs/host-integration.md#data-and-host-boundaries) — 权限授权、worktree 识别与信任边界
- [记忆证据与修订契约](docs/claim-mutation-contract.md) — 事实如何立据与更正
- [后台工作队列](docs/background-work.md) 与 [跨 agent 任务交接](docs/host-integration.md#task-handoffs)
- [人物画像与实体视图](docs/profile-entity.zh-CN.md) 与 [召回证据路径追踪](docs/trace.zh-CN.md)
- [开发与评测基准](CONTRIBUTING.md) — 分层测试、代码质量门禁与召回基准
