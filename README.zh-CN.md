# Scope Recall

[English](README.md) | 简体中文

[![PyPI version](https://img.shields.io/pypi/v/hermes-scope-recall)](https://pypi.org/project/hermes-scope-recall/)
[![Python versions](https://img.shields.io/pypi/pyversions/hermes-scope-recall)](https://pypi.org/project/hermes-scope-recall/)
[![Latest release](https://img.shields.io/github/v/release/c410979729-bit/scope-recall-hermes)](https://github.com/c410979729-bit/scope-recall-hermes/releases/latest)
[![License: MIT](https://img.shields.io/github/license/c410979729-bit/scope-recall-hermes)](LICENSE)

**面向 AI 编程与桌面助手的本地优先、可溯源长期记忆系统。**  
既可以在单机使用，也可以让同一台或跨设备的多款 AI 助手共用一份 SQLite 真值记忆库；每条召回都带原文出处，支持严格的权限/项目边界，并可选配全本地 ONNX 语义重排。

*最新版本与发布说明见 [PyPI](https://pypi.org/project/hermes-scope-recall/)、[GitHub Releases](https://github.com/c410979729-bit/scope-recall-hermes/releases/latest) 与 [更新日志](CHANGELOG.md)。*

---

## 核心特性

- **SQLite 真值源 + 证据链溯源**：所有捕获对话持久化在本地 SQLite 数据库中，结构化记忆必须精确引用原始记录版本与字符区间，助手能说清结论出处，未经确认的助手复述也不会静默覆盖主人的决定。
- **高精度、不乱召回、对小模型友好**：摒弃“把大量噪音塞满上下文”的粗暴做法，融合词法、结构化主张、时间窗口与向量多路通道，并支持本地 ONNX 交叉编码重排（`hs-rerank-1`）。在 LongMemEval-S 全部 500 题的单次自动召回实测中，**Top-6 精准度达到 Naive RAG 的 1.72 倍**（`40.2%` vs `23.4%`），**无前置噪音率高出 +24.0pp**（`79.8%` vs `55.8%`，`p = 2.15e-20`），**噪音 Token 占比直降 30.7pp**（`46.1%` vs `76.8%`），**平均每轮仅注入 3.28 条**（较 Naive RAG 减少 45%）。
- **记得准、新事实压旧事实、严守因果时钟**：新决定自动覆盖过期事实（LongMemEval-S 知识更新题全集 **`83.3%`** / 300 题盲测 **`85.7%`**，领先 Naive RAG **`+6.9pp` / `+10.2pp`**）；旧值排在新值前的倒挂率压至 **`3.3%`**，否定句干扰归零（`0.0%`）；严格按 `occurred_at <= now` 执行因果时间边界，绝不穿越泄露“未来”对话。
- **7 款宿主共享一份记忆，边界互不串权**：支持 Hermes、Codex、Claude Code、Antigravity、WorkBuddy、DeepSeek Harness（`dsh`）与 Cherry Studio 接入同一个本地或共享库，每个入口独立持有授权范围（scope）与项目/worktree 边界。
- **零模型成本开箱即用，本地可控隐私**：原文采集和词法检索不依赖任何 API 密钥或 token 预算；按需接入向量路由与后台常驻本地 ONNX 重排（合成基准中位耗时约 ~90 ms）。内置 `<private>...</private>` 行内过滤、按时段暂停记录、入库前敏感凭据脱敏、本地 Web 管理面板（`scope-recall ui`），以及完整的导入、导出和校验备份恢复。

## 实测基准对比

在完全一致的本地模型与环境（`DeepSeek-V4.1-Flash` + `Qwen3-Embedding-4B` + 本地 `hs-rerank-1` ONNX，单次自动召回、不触发额外工具补查）下，覆盖 **LongMemEval-S 完整 500 题**（50 题 `dev` + 150 题 `regression` + 300 题严格封盲 `sealed`）的三方实测：

| 评测维度 | `4.1.1`（ONNX） | **`4.2.0`（ONNX）** | Naive RAG（Top-6） | 配对统计检验（`4.2.0` 对比 `4.1.1` / Naive RAG） |
|---|---:|---:|---:|---|
| **300 题严格盲测（`sealed`）— 准确率** | `52.0%` | **`61.7%`** | `71.3%` | 较 `4.1.1` **`+9.7pp`**（`p = 0.00077`，Holm 显著） |
| **300 题盲测 — 因果有效子集（275 题）**\* | `55.6%` | **`65.8%`** | `70.5%` | 较 `4.1.1` **`+10.2pp`**；与 Naive RAG 差 `-4.7pp`（`p = 0.14`，非显著） |
| **500 题全集 — 准确率** | `51.2%` | **`63.0%`** | `71.6%` | 较 `4.1.1` **`+11.8pp`**（`p = 5.69e-8`，Holm 显著） |
| **500 题全集 — 因果有效子集（456 题）**\* | `54.4%` | **`67.1%`** | `70.4%` | 较 `4.1.1` **`+12.7pp`**；与 Naive RAG 仅差 `-3.3pp`（`p = 0.17`，非显著） |
| **500 题完整会话召回（`session_recall_all`）** | `44.6%` | **`63.8%`** | `78.2%` | 较 `4.1.1` **`+19.2pp`**（`98 胜 2 负`，`p = 7.97e-27`） |
| **500 题完整轮次召回（`turn_recall_all`）** | `39.5%` | **`57.4%`** | `64.9%` | 较 `4.1.1` **`+18.0pp`**（`88 胜 2 负`，`p = 6.62e-24`） |
| **500 题 Top-3 / Top-6 精准度（`P@3` / `P@6`）** | `32.1%` / `29.3%` | **`46.9%` / `40.2%`** | `36.3%` / `23.4%` | 领先 Naive RAG **`+10.6pp` / `1.72 倍`** |
| **500 题无前置噪音率（`no_noise_above`）** | `81.8%` | **`79.8%`** | `55.8%` | 比 Naive RAG 干净 **`+24.0pp`**（`p = 2.15e-20`） |
| **500 题噪音 Token 占比 / 每轮注入条数** | `35.1%` / `1.89` | **`46.1%` / `3.28`** | `76.8%` / `6.00` | 噪音 Token 降 **`30.7pp`**，注入条数少 **45%** |
| **500 题 知识更新 / 用户偏好 / 拒答准确率** | `77.8%` / `16.7%` / `93.3%` | **`83.3%` / `33.3%` / `96.7%`** | `76.4%` / `20.0%` / `96.7%` | 知识更新与偏好反超 Naive RAG **`+6.9pp` / `+13.3pp`**（盲测拒答 **`100%`**） |

*\*注：LongMemEval-S 上游 500 题中有 44 题（其中 `sealed` 占 25 题）的标准答案会话日期晚于提问日期。Scope Recall 严格执行因果时钟（`occurred_at <= now`）不泄露未来对话，而 Naive RAG 忽略时间戳直接召回了未来会话（44 题里答对 37 题）。*

- **冲突消解（`FactConsolidation single-hop 6k`，100 题）**：精确子串匹配 **`98.0%`**（与 `4.1.1` 100/100 召回等价）。
- **检索卫生与隔离门禁（`compare_modes`，真实本地 ONNX）**：`dev` 14/14 硬指标全过（零跨 scope 泄露、零助手自动立据），`outdated_above_current` 减半（`6.7% → 3.3%`），否定句干扰归零（`14.3% → 0.0%`），`explicit R@1` 提升 `+11.2pp`（`dev`）/ `+11.5pp`（`heldout`）。复现方式见 [评测基准说明](docs/benchmarks.md)。

## 架构概览

```mermaid
flowchart LR
    H["AI 宿主 (Hermes, Codex, Claude Code, Antigravity, WorkBuddy, dsh, Cherry Studio)"]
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
