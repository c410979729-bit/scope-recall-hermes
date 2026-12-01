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
- **7 款宿主共享一份记忆，边界互不串权**：支持 Hermes、Codex、Claude Code、Antigravity、WorkBuddy、DeepSeek Harness（`dsh`）与 Cherry Studio 接入同一个本地或共享库，每个入口独立持有授权范围（scope）与项目/worktree 边界。
- **零模型成本开箱即用，按需开启本地 ONNX 重排**：原文采集和词法检索不依赖任何 API 密钥或 token 预算；需要语义排序时，可按需接入向量检索以及由后台工人托管的本地 ONNX 交叉编码重排模型（`hs-rerank-1`）。
- **本地可控的隐私与运维能力**：支持行内 `<private>...</private>` 过滤、按时间段暂停记录、入库前敏感凭据脱敏、本地 Web 面板（`scope-recall ui`），以及完整的导入、导出和校验备份恢复。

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
