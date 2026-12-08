<div align="center">

# Extract Agent · 可验证中文电商评论分析引擎

**面向真实中文电商评论的结构化抽取与多商品决策分析系统 — 零数字幻觉、100% 原文字符级溯源、可断点续跑。**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C.svg)](https://github.com/langchain-ai/langgraph)
[![DuckDB](https://img.shields.io/badge/Analytics-DuckDB-FFF000.svg)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 为什么做这个架构？

直接把上百条商品评论塞进大模型做对比分析，往往会遇到三大生产痛点：**长输出截断崩溃、统计数字幻觉（数错/重复计数）、以及编造原文引用**。而把单条评论的固定清洗抽取流程硬包成 ReAct Agent，又会白白增加 3–5 倍 Token 成本与延迟。

**Extract Agent** 采用克制的双层架构边界：
- **Layer 1（单条评论确定性管线）**：`FastPathExecutor + ResultReflector`，按确定性 DAG 快速完成单条评论抽取与增量补抽；
- **Layer 2（多评论决策分析引擎）**：基于 **LangGraph + SQLite Checkpoint + DuckDB**，将动态方面发现、原文 Unicode 偏移 `[start, end)` 硬校验、二级纠错（定向 Self-Repair → 人工复核 HITL）与参数化确定性聚合融为一体。

---

## 全景架构导览

```mermaid
flowchart TD
    U["用户开放问题 + 多条商品评论 (JSONL)"] --> P["Agent Planner · 范围规划"]
    P -->|"开放维度"| D["Dynamic Aspect Discovery<br/>(分层抽样归纳 1-8 个业务方面)"]
    D --> RT["Model Cascade Router (v3)<br/>(复杂度分流: Fast vs Strong 档)"]
    P -->|"显式维度"| RT
    RT --> E["Constrained Decoding + 分批并发抽取<br/>(JSON Schema 约束 + SQLite WAL 增量缓存)"]
    E --> V{"原文字符偏移 [start, end) 硬校验<br/>quote 唯一 · opinion/condition 逐字包含"}
    V -->|"校验通过"| DB["DuckDB 内存参数化聚合<br/>(模型严禁生成 SQL · 零数字幻觉)"]
    V -->|"校验失败"| R["Tier-1: 定向 Self-Repair<br/>(Fast 失败自动升级 Strong · 最多 2 轮)"]
    R -->|"修复成功"| DB
    R -->|"仍失败"| H["Tier-2: LangGraph Interrupt (HITL)<br/>(SQLite Checkpoint 挂起 · 在线修正/排除)"]
    H -->|"Command(resume)"| DB
    DB --> UI["FastAPI SSE 实时流 + 可交互原文高亮工作台"]
```

### 交互式 Web 工作台演示

点击对比表格中任意数字，右侧面板按 Unicode 码点 `[start, end)` 精确高亮对应原文证据与触发条件：

![Web UI 交互演示](imgs/web_ui_demo.png)

---

## 消融实验与工程实证

在 **160 条分层抽样的真实中文电商评论**（智能手环双竞品，覆盖长难句、正负混合、条件触发、旧款对比、反讽与水评；以 `qwen4-max` 深度思考模式产出并通过 100% 合约校验的 280 条事实作为参考集）上，使用 `qwen-plus` 对比了三种架构：

| 架构方案 | 有效输出完成度 | 原文定位合规率 | 自修复 / 拦截机制 | Fact Recall 增益 | P95 延迟 | 估算成本 (160条) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Direct Long-Context**（长上下文直出） | 截断失败 (`length`) | — | 无 | 0.0%（统计格全错，MAE=12.1） | 191.6s | ¥0.050 |
| **Single-Pass Pipeline**（单轮固定管线） | 96.3%（静默丢弃 6 条） | 96.6% | 无 | 基准（Strict Recall 33.6%） | 7.22s | ¥0.215 |
| **Grounded Agent v2（本引擎）** | **100% 可控**（仅 1 条进 HITL） | **100.0%（硬保证）** | **自修复救回 6/9 (66.7%)** | **+7.1pp（相对 +21.1%）** | **6.89s** | ¥0.240 |

> **口径补充**：在同份真实评测集上，`Grounded Agent v2` 的 **Review-Level Aspect Detection F1 达 76.4%（Precision 85.6%）**、**Review-Level `(aspect, polarity, target)` F1 达 73.6%（Precision 82.6%）**、**Evidence-Overlap Fact F1 达 69.1%（Precision 79.5%）**；在极严苛的字符边界 `Span-IoU ≥ 0.5` 口径下为 `46.1%`（较 Single-Pass `40.7%` 提升 `+5.4pp`）。上述数据来自本地脱敏评测集（原始电商评论未上传仓库），可通过 `python -m extract_agent.eval` 在任意自定义数据集上完整复现。

### v3 跨品类实测：Constrained Decoding + Model Cascade 帕累托前沿

在 **2 个跨品类真实京东评测集**（**智能手环 160 条** + **美妆爽肤水 160 条**，共 320 条评论，每类目分层抽检 60 条高难样本人工复核校验通过）上，测试 **Constrained Decoding (`json_schema` auto)** + **Model Cascade（`qwen-plus` Fast → `qwen4-max` Strong 失败自动升级）** 的 Cost–F1–Latency 帕累托前沿：

| 品类 | 方案 | Review-Level F1 | Evidence F1 | 原文定位率 | 升级救回 / HITL | P95 延迟 | 估算成本 (160条) | 相对全量成本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **智能手环 (3C)** | Full Strong (`qwen4-max`) | **95.0%** | **90.4%** | **100.0%** | 0/0 · HITL=0 | 33.1s | ¥0.8910 | 基准 |
| **智能手环 (3C)** | Cascade `t=0.3` (Fast 54 / Strong 106) | **90.0%** | **84.8%** | **100.0%** | **1/1 (100%)** · 0 | **16.1s (-51%)** | ¥0.7000 | **-21.4%** |
| **智能手环 (3C)** | Cascade `t=0.5` (Fast 118 / Strong 42) | 81.0% | 70.8% | **100.0%** | **5/5 (100%)** · 0 | 27.9s | ¥0.3780 | **-57.6%** |
| **智能手环 (3C)** | Cascade `t=0.7` (Fast 148 / Strong 12) | 77.0% | 65.3% | **100.0%** | **8/8 (100%)** · 0 | **16.5s (-50%)** | **¥0.2126** | **-76.1%** |
| **美妆爽肤水** | Full Strong (`qwen4-max`) | **93.6%** | **91.8%** | **100.0%** | 0/0 · HITL=0 | 31.7s | ¥1.0571 | 基准 |
| **美妆爽肤水** | Cascade `t=0.3` (Fast 32 / Strong 128) | **93.0%** | **90.3%** | **100.0%** | 0/0 · HITL=0 | **19.9s (-37%)** | ¥0.9530 | **-9.8%** |
| **美妆爽肤水** | Cascade `t=0.5` (Fast 79 / Strong 81) | **87.9%** | **80.5%** | **100.0%** | 0/0 · HITL=0 | 20.9s (-34%) | ¥0.7018 | **-33.6%** |
| **美妆爽肤水** | Cascade `t=0.7` (Fast 120 / Strong 40) | 83.3% | 76.4% | **100.0%** | **4/4 (100%)** · 0 | **17.7s (-44%)** | **¥0.4615** | **-56.3%** |

> **关键结论**：① **1,280 次跨品类端到端抽取全程 0 条掉入 HITL、100.0% 原文定位合规**，所有 Fast 档合约失败经升级 `qwen4-max` **18/18 (100%) 全部救回**；② 在智能手环上，`Cascade(t=0.7)` 较原 v2 全量 `qwen-plus`（F1 73.6% / ¥0.240）精度高出 **+3.4pp** 且成本更低（¥0.2126）；③ 在美妆爽肤水上，`Cascade(t=0.3)` 几乎零精度损失（93.6% → 93.0%）即可将 P95 延迟降低 **37%**，`Cascade(t=0.7)` 将成本直降 **56.3%**。

---

## 30 秒快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动交互式 Web 工作台（零成本内置演示）

```bash
uvicorn extract_agent.api.app:app --host 127.0.0.1 --port 8000
```

打开浏览器访问 `http://127.0.0.1:8000/ui/`：
- 无需配置 API Key 即可一键运行内置 `demo`（完整对比与原文高亮）和 `demo_hitl`（在线人工复核与 Checkpoint 断点恢复）；
- 上传自定义 `.jsonl` 评论并在 `.env` 中配置任意 OpenAI 兼容端点（阿里云百炼 / DeepSeek / 本地 vLLM）即可切至真实 `llm` 模式；
- 访问 `/docs` 查看 OpenAPI 接口文档，访问 `/metrics` 查看 Prometheus 业务指标。

### 3. CLI 命令行与评测入口

```bash
# 1) 零模型调用：校验评论与事实合约
python -m extract_agent.comparison check \
  --reviews examples/comparison/reviews.jsonl \
  --facts examples/comparison/facts.json

# 2) 运行多评论对比引擎（支持 --dynamic-aspects / --max-repair-rounds / --max-workers / --cache-path）
python -m extract_agent.comparison run \
  --reviews examples/comparison/reviews.jsonl \
  --question "比较商品A和B在充电、续航方面的评论数量和负面占比。" \
  --backend fixture \
  --facts examples/comparison/facts.json \
  --cases examples/comparison/cases.json \
  --run-id demo-q01 \
  --output extract_agent_output/demo-q01

# 3) 在自定义 Gold 数据集上运行消融与级联路由阈值扫描评测
python -m extract_agent.eval \
  --reviews <reviews.jsonl> \
  --gold <gold_facts.json> \
  --questions <eval_questions.json> \
  --mode all \
  --route-thresholds 0.3 0.5 0.7 \
  --output extract_agent_output/eval_report

# 4) Eval 驱动受控 Skill 自动优化（分层 train/val 切分 + 留出集防过拟合门禁）
python -m extract_agent.eval.skill_optimizer \
  --skill skills/comparison_facts.skill.md \
  --reviews <reviews.jsonl> \
  --gold <gold_facts.json> \
  --questions <eval_questions.json> \
  --output extract_agent_output/skill_opt
```

---

## 架构决策记录（ADR）与 v3 演进文档

- [ADR-001：为什么禁止 LLM 生成 SQL，改用 DuckDB 参数化聚合](docs/adr/001-deterministic-duckdb-over-text2sql.md)
- [ADR-002：为什么 Layer 1 放弃 ReAct，只在 Layer 2 使用 LangGraph](docs/adr/002-two-layer-boundary-and-no-react-fastpath.md)
- [ADR-003：Unicode `[start, end)` 硬校验 + Constrained Decoding + 二级纠错恢复](docs/adr/003-unicode-span-contract-and-two-tier-recovery.md)
- [ADR-004：大小模型级联路由（Model Cascade）与 Eval 驱动受控 Skill 优化](docs/adr/004-model-cascade-and-eval-driven-skills.md)
- [Extract Agent v3 总体与分阶段执行计划](docs/plans/v3/README.md)

---

## 目录结构

```text
extract_agent/
├── comparison/         # Layer 2：LangGraph 工作流、原文合约、SQLite WAL 缓存、DuckDB 聚合
├── agent/              # Layer 1：确定性单条抽取管线 (FastPathExecutor) + 增量反思器
├── llm_service/        # 统一双端点 LLM 调度、SkillLoader、指数重试与截断续写
├── skills/             # 纯 Markdown + YAML Skill 模板（发现 / 规划 / 抽取 / 自修复 / 反思）
├── tools/ & core/      # 文本清洗、关键词过滤、原文对齐与 Jieba 离线兜底
├── eval/               # 可复现三路消融评测框架与多粒度指标计算
├── api/ & web/         # FastAPI v1/v2 SSE 接口、Prometheus 监控与零构建交互式 Web UI
├── cli/                # Typer 命令行工具
└── tests/              # 187 项单元测试（合约 / 工作流 / API v2 / 鉴权 / 评测指标）
```

## 测试验收

```bash
# 核心单元测试（API v2 / 鉴权 / 评测指标 / SkillLoader / Layer 1）
pytest -q

# Layer 2 对比引擎 v1 + v2 专项测试（动态方面 / 自修复 / HITL / 并发缓存）
python -m unittest -v extract_agent.tests.test_comparison extract_agent.tests.test_comparison_v2
```

## License

MIT License
