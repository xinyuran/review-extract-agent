# Extract Agent v4 总体执行计划（面试作品集打磨、严谨评测与 MCP 协议化）

> **版本定位**：面向高质量 AI 工程面试作品集的收官打磨版（不做泛化换皮，聚焦**评测严谨性 + 协议工程深度 + 零门槛在线可跑 + 技术叙事沉淀**）。  
> **范围调整说明**：已移除原 DomainPack 与第二领域扩充计划，聚焦把当前已验证的电商可验证抽取与级联路由架构做到**经得起面试官深度追问、随手点开即可体验**。

```mermaid
flowchart LR
    P1["Phase 1: 评测严谨化与局限性披露<br/>(120 条人工高难子集独立出表 + Limitations)"] --> P2["Phase 2: 标准 MCP Server 协议化<br/>(stdio + HTTP · 供外部 Agent 调用)"]
    P2 --> P3["Phase 3: Docker 与 HF Spaces 在线 Demo<br/>(一键可跑 + 零 Key 交互体验)"]
    P3 --> P4["Phase 4: 深度技术文章沉淀<br/>(1–2 篇架构与评测实战复盘 / 面试讲稿)"]
```

---

## 总体执行 Checklist

### Phase 1：人工复核高难子集独立评测与局限性披露
> 详细执行文档：[phase1_eval_rigor_and_limitations.md](./phase1_eval_rigor_and_limitations.md)

- [x] **1.1 补齐人工复核子集评测支持**：在 `eval/` 增加按人工复核样本 ID 切片汇总指标的能力，消除 `qwen4-max` 生成参考集再用 `qwen4-max` 跑分带来的“自己出题自己答”质疑。
- [x] **1.2 输出人工高难子集独立指标**：在智能手环 60 条 + 美妆爽肤水 60 条（共 120 条人工复核高难样本）上单独统计 `qwen4-max`、`qwen-plus` 与级联路由（`t=0.3 / 0.5 / 0.7`）的综合 F1、证据 F1、原文定位率、延迟与成本。
- [x] **1.3 双语 README 同步披露口径与局限性**：同步更新 `README.md` 与 `README_EN.md`，并列说明全量参考集与人工复核子集口径，并新增独立的 **Limitations（局限性与边界）** 章节（主动披露 `t=0.7` 掉点 18pp、原文定位 100% ≠ 语义判断正确、单条 8,000 字符上限等）。

### Phase 2：标准 MCP Server 协议化暴露
> 详细执行文档：[phase2_mcp_server.md](./phase2_mcp_server.md)

- [x] **2.1 搭建 `mcp_server/` 模块**：基于官方 `mcp` SDK（`FastMCP`）实现标准 MCP Server（`python -m extract_agent.mcp_server`），支持 `stdio` 与 `streamable-http` 两种传输。
- [x] **2.2 暴露 3 个高内聚 MCP Tools 与 2 个 Resources**：`check_facts_contract`、`run_grounded_analysis`、`resume_hitl_review`；以及 `extract://samples`、`extract://runs/{run_id}/report`。
- [x] **2.3 协议兼容性单测与接入示例**：新增 `tests/test_mcp_server.py`，补齐 Claude Desktop / Cursor / Antigravity 标准 `mcpServers` JSON 配置说明。

### Phase 3：Docker 一键运行与 Hugging Face Spaces 在线 Demo
> 详细执行文档：[phase3_docker_and_hf_demo.md](./phase3_docker_and_hf_demo.md)

- [x] **3.1 容器化打包**：新增 `Dockerfile`、`.dockerignore` 与 `docker-compose.yml`，默认暴露 `7860` 端口，支持本地一键启动完整后端。
- [x] **3.2 部署 Hugging Face Spaces 在线 Demo**：上线永久免费 Static Space（`https://huggingface.co/spaces/xinyuran/extract-agent-demo`），支持免 Key 交互演示（`demo` / `demo_hitl`）与浏览器直连自填 API Key（BYOK）实测真实评论。
- [x] **3.3 更新 README 一键运行与 Live Demo 入口**：在 `README.md` 与 `README_EN.md` 顶部显著位置添加 Live Demo 徽章与链接，并补充 Docker 一键启动命令。

### Phase 4：深度技术文章与面试讲稿沉淀
> 详细执行文档：[phase4_technical_articles.md](./phase4_technical_articles.md)

- [x] **4.1 文章 1（架构取舍）**：《为什么单条结构化抽取不用 ReAct，以及长上下文直出为什么会算错数》。
- [x] **4.2 文章 2（评测与降本）**：《级联路由阈值怎么选：基于 320 条真实评论与 120 条人工高难集的成本、延迟与 F1 权衡实测》。
- [x] **4.3 v4 最终回归与封版**：全量回归通过，确认中英文 README 1:1 同步后封版 v4。

---

## 总体进度记录

| 阶段 | 状态 | 启动日期 | 完成日期 | 关键产出 / 里程碑备注 |
| :--- | :---: | :---: | :---: | :--- |
| Phase 1（评测严谨化与局限性披露） | ✅ 已完成 | 2026-12-08 | 2026-12-08 | 补齐 `--subset-ids` 切片统计、产出 120 条人工高难子集指标并同步双语 README 与 Limitations |
| Phase 2（MCP Server 协议化） | ✅ 已完成 | 2026-12-08 | 2026-12-08 | 实现 `mcp_server/`（3 Tools + 2 Resources，stdio/HTTP）、`test_mcp_server.py` 5/5 通过并同步双语 README |
| Phase 3（Docker 与 HF Spaces Demo） | ✅ 已完成 | 2026-12-08 | 2026-12-08 | `Dockerfile` / `docker-compose.yml` 就绪；HF Static Space（免 Key + BYOK 实测）已上线并同步双语 README |
| Phase 4（深度技术文章与封版） | ✅ 已完成 | 2026-12-08 | 2026-12-08 | 完成 2 篇深度技术文章、双语 README 导读同步与 v4 全量回归封版 |
