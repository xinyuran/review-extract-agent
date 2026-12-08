# v4 Phase 2 详细执行计划：标准 MCP Server 协议化暴露

> 所属总计划：[v4 总体执行计划](./README.md)  
> 阶段目标：**将 Extract Agent 封装为标准 Model Context Protocol (MCP) Server**，让外部通用 Agent / IDE（Claude Desktop、Cursor、Antigravity 等）能直接把它当作“零幻觉、带原文 `[start, end)` 溯源与 DuckDB 确定性聚合的数据分析工具”调用。

---

## 一、技术设计细节

### 1. MCP Server 架构与模块
#### `[NEW]` `extract_agent/mcp_server/__init__.py`、`server.py` & `__main__.py`
- 使用官方 `mcp.server.fastmcp.FastMCP("extract-agent")` 构建标准服务。
- 支持两种传输模式：
  - `stdio`（默认，适配 Claude Desktop / Cursor / Antigravity 本地进程挂载）；
  - `streamable-http`（适配远程容器或 Docker 服务化接入）。
- **严格分层**：MCP 层只做薄协议适配（参数校验、调用现有 `comparison` 引擎、结构化 JSON 返回、错误隔离），绝不复制业务逻辑。

### 2. 暴露 3 个高内聚 MCP Tools
1. **`check_facts_contract(reviews_json, facts_json, aspects?)`**
   - 零 LLM 调用，执行原文 `[start, end)` 与 6 字段硬合约校验，返回合法性结论与精确报错明细。
2. **`run_grounded_analysis(question, reviews_json, backend?, enable_cascade?, route_threshold?, dynamic_aspects?, run_id?)`**
   - 执行完整可验证对比分析（默认支持内置 `fixture` 零成本演示模式与 `llm` 真实模式），返回 `status`（`completed` / `needs_review` / `unsupported`）、`groups`、`report`、`stats` 与 `run_id`。
3. **`resume_hitl_review(run_id, corrections_json, exclude_keys)`**
   - 从 SQLite Checkpoint 恢复因抽取失败挂起的 HITL 任务，校验人工修正事实并重新聚合输出最终报告。

### 3. 暴露 2 个 MCP Resources
- `extract://samples`：列出内置免 Key 演示样板（`demo`、`demo_hitl`）的元数据与示例问题。
- `extract://runs/{run_id}/report`：按 `run_id` 读取历史运行的 Markdown 报告（附路径安全校验，防止目录穿越）。

---

## 二、节点 Checklist

- [x] **2.1** 确认 `mcp` Python SDK 依赖并在 `requirements.txt` 补充安装说明。
- [x] **2.2** 新增 `extract_agent/mcp_server/server.py` 与 `__main__.py`，实现 3 个 Tools + 2 个 Resources + `stdio` / `streamable-http` 传输切换。
- [x] **2.3** 新增单元测试 `tests/test_mcp_server.py`（覆盖工具清单、零成本 `fixture` 模式端到端调用、HITL 挂起与恢复、非法 JSON/越权 `run_id` 安全拦截）。
- [x] **2.4** 在 `README.md` 与 `README_EN.md` 补充标准 `mcpServers` JSON 客户端接入示例。

---

## 三、验收标准

1. `tests/test_mcp_server.py` 及全量既有测试 100% 通过。
2. `python -m extract_agent.mcp_server --transport stdio` 启动无报错，可被标准 MCP 客户端正常握手、列出全部 Tools 与 Resources 并完成端到端调用。

---

## 四、执行记录与问题追踪

| 日期 | 对应节点 | 状态 | 执行摘要 / 指标变化 | 遇到的问题与解决方案 |
| :--- | :--- | :---: | :--- | :--- |
| 2026-12-08 | 2.1–2.2 | ✅ 完成 | `requirements.txt` 新增 `mcp>=1.2.0`；实现 `mcp_server/`（3 Tools + 2 Resources，支持 `stdio` / `streamable-http`） | 补齐 `run_dir.mkdir()` 于 `SqliteSaver` 初始化前，避免首次运行打开 Checkpoint 报错；对齐 `pending_review` 结构化映射 |
| 2026-12-08 | 2.3–2.4 | ✅ 完成 | `tests/test_mcp_server.py` 5/5 全部通过；双语 README 同步补充 MCP 启动命令与 `mcpServers` 接入 JSON | — |
