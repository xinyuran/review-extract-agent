<div align="center">

# Extract Agent: 原文可溯源的电商评论分析引擎

面向中文电商评论的结构化抽取与多商品对比分析工具。所有统计由 DuckDB 参数化聚合完成以避免模型算错，每条结论按字符偏移溯源到原文，支持断点续跑。

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-HF%20Spaces-FFD21E.svg)](https://huggingface.co/spaces/xinyuran/extract-agent-demo)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C.svg)](https://github.com/langchain-ai/langgraph)
[![DuckDB](https://img.shields.io/badge/Analytics-DuckDB-FFF000.svg)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

简体中文 | [English](README_EN.md) · [在线交互 Demo（免 Key / 支持自填 API Key）](https://huggingface.co/spaces/xinyuran/extract-agent-demo)

</div>

## 效果预览

点击对比表格中的任意数字，右侧面板按 Unicode 字符偏移 `[start, end)` 高亮对应的原文证据与触发条件：

![Web UI 交互演示](imgs/web_ui_demo.png)

## 双层架构与执行流程

直接把上百条商品评论塞进大模型做对比分析，常见问题是长输出被截断、统计数字算错或重复计数、以及编造原文引用。如果把单条评论的固定抽取流程也包成 ReAct Agent，又会多出 3 到 5 倍的 Token 开销和延迟。

Extract Agent 因此拆成两层：

- Layer 1 负责单条评论抽取。通过 `FastPathExecutor + ResultReflector` 按确定性 DAG 执行抽取和增量补抽，不引入 Agent 循环。
- Layer 2 负责多评论对比分析。基于 LangGraph、SQLite Checkpoint 和 DuckDB，串联动态维度归纳、原文字符偏移硬校验、自动修复与人工复核（HITL）以及参数化聚合统计。

```mermaid
flowchart LR
    A["1. 评论输入与规划<br/>用户问题 + JSONL 评论<br/>自动归纳分析维度"] --> B["2. 大小模型分级抽取<br/>按复杂度分流 Fast / Strong<br/>JSON Schema 约束输出"]
    B --> C["3. 原文校验与自修复<br/>Unicode 字符偏移硬校验<br/>失败升级强模型或进 HITL"]
    C --> D["4. 确定性统计与溯源<br/>DuckDB 参数化聚合<br/>点击数字高亮对应原文"]

    style A fill:#e8f4fd,stroke:#4a90d9,color:#1a1a1a
    style B fill:#fef6e4,stroke:#e09f3e,color:#1a1a1a
    style C fill:#fdecea,stroke:#d9534f,color:#1a1a1a
    style D fill:#e8f8f0,stroke:#3c9d6e,color:#1a1a1a
```

## 评测结果

### 架构消融对比（160 条智能手环真实评论）

使用 `qwen-plus` 对比三种架构：相比直接把评论全塞给大模型，本方案避免了输出截断和统计算错；相比单轮固定管线，原文定位率从 96.6% 提升到 100.0%，事实召回率相对提升 21.1%。

| 方案 | 有效完成度 | 原文定位率 | 事实召回增益 | P95 延迟 | 160 条成本 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 长上下文直出 | 截断失败 | - | 0.0%（统计全错） | 191.6s | ¥0.050 |
| 单轮固定管线 | 96.3%（丢弃 6 条） | 96.6% | 基准 | 7.22s | ¥0.215 |
| 本方案（单模型校验与自修复） | 100%（仅 1 条进 HITL） | 100.0% | +7.1pp（相对 +21.1%） | 6.89s | ¥0.240 |

<details>
<summary>展开查看评测集说明与细粒度指标口径</summary>

- 评测集包含 160 条分层抽样的真实中文电商评论（智能手环双竞品，覆盖长难句、正负混合、条件触发、旧款对比、反讽与水评），参考集为 `qwen4-max` 深度思考模式产出并通过 100% 合约校验的 280 条事实。
- 长上下文直出因超出输出长度截断（`length`），统计单元格平均绝对误差 MAE=12.1；单轮固定管线静默丢弃 6 条，Strict Recall 基准为 33.6%；本方案通过自修复救回 6/9 (66.7%) 失败样本。
- 在同份评测集上，本方案的 Review-Level Aspect Detection F1 为 76.4%（Precision 85.6%），`(aspect, polarity, target)` 综合 F1 为 73.6%（Precision 82.6%），Evidence-Overlap Fact F1 为 69.1%（Precision 79.5%）；在 `Span-IoU ≥ 0.5` 的字符边界口径下为 46.1%（较单轮管线 40.7% 提升 +5.4pp）。
- 原始脱敏评测集未上传仓库，可通过 `python -m extract_agent.eval` 在任意自定义数据集上复现上述实验。

</details>

### 跨品类级联路由实测（320 条京东真实评论）

在智能手环与美妆爽肤水两个品类上，采用 JSON Schema 约束输出与大小模型级联路由（`qwen-plus` 失败时自动升级 `qwen4-max`），在保持 100.0% 原文定位率且 0 条进入人工介入的前提下，最高可将成本降低 56% 到 76%、P95 延迟降低 44% 到 50%。

| 品类 | 方案 | 综合 F1 | 原文定位率 | P95 延迟 | 160 条成本 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 智能手环 (3C) | 全量强模型 (`qwen4-max`) | 95.0% | 100.0% | 33.1s | ¥0.8910 |
| 智能手环 (3C) | 级联路由 (`t=0.7`) | 77.0% | 100.0% | 16.5s (-50%) | ¥0.2126 (-76.1%) |
| 美妆爽肤水 | 全量强模型 (`qwen4-max`) | 93.6% | 100.0% | 31.7s | ¥1.0571 |
| 美妆爽肤水 | 级联路由 (`t=0.7`) | 83.3% | 100.0% | 17.7s (-44%) | ¥0.4615 (-56.3%) |

1,280 次跨品类端到端抽取全程 0 条掉入 HITL，Fast 档合约失败升级强模型后 18/18 (100%) 全部救回；在智能手环上，`t=0.7` 级联档的 F1（77.0%）高于单模型全量 `qwen-plus`（73.6%）且成本更低（¥0.2126 对比 ¥0.240）。若追求更高精度，可将路由阈值调至 `t=0.3`（手环 F1 90.0%、美妆 F1 93.0%，P95 延迟仍降低 37% 到 51%）。

<details>
<summary>展开查看完整 8 组阈值扫描数据（320 条全量参考集）</summary>

评测集为智能手环 160 条 + 美妆爽肤水 160 条（共 320 条京东真实评论，其中全量参考答案由 `qwen4-max` 初标生成，并按转折、条件、对比、反讽与长文本复杂度每类目分层抽检 60 条高难样本进行人工复核）。

| 品类 | 方案 | 综合 F1 | 证据 F1 | 原文定位率 | 升级救回 / HITL | P95 延迟 | 160 条成本 | 相对全量成本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 智能手环 (3C) | 全量强模型 (`qwen4-max`) | 95.0% | 90.4% | 100.0% | 0/0 · HITL=0 | 33.1s | ¥0.8910 | 基准 |
| 智能手环 (3C) | 级联 `t=0.3` (Fast 54 / Strong 106) | 90.0% | 84.8% | 100.0% | 1/1 (100%) · 0 | 16.1s (-51%) | ¥0.7000 | -21.4% |
| 智能手环 (3C) | 级联 `t=0.5` (Fast 118 / Strong 42) | 81.0% | 70.8% | 100.0% | 5/5 (100%) · 0 | 27.9s | ¥0.3780 | -57.6% |
| 智能手环 (3C) | 级联 `t=0.7` (Fast 148 / Strong 12) | 77.0% | 65.3% | 100.0% | 8/8 (100%) · 0 | 16.5s (-50%) | ¥0.2126 | -76.1% |
| 美妆爽肤水 | 全量强模型 (`qwen4-max`) | 93.6% | 91.8% | 100.0% | 0/0 · HITL=0 | 31.7s | ¥1.0571 | 基准 |
| 美妆爽肤水 | 级联 `t=0.3` (Fast 32 / Strong 128) | 93.0% | 90.3% | 100.0% | 0/0 · HITL=0 | 19.9s (-37%) | ¥0.9530 | -9.8% |
| 美妆爽肤水 | 级联 `t=0.5` (Fast 79 / Strong 81) | 87.9% | 80.5% | 100.0% | 0/0 · HITL=0 | 20.9s (-34%) | ¥0.7018 | -33.6% |
| 美妆爽肤水 | 级联 `t=0.7` (Fast 120 / Strong 40) | 83.3% | 76.4% | 100.0% | 4/4 (100%) · 0 | 17.7s (-44%) | ¥0.4615 | -56.3% |

</details>

### 人工复核高难子集独立评测（120 条）

为避免“强模型初标参考集、再由同模型跑分”带来的自评口径偏差，下面单独汇报每品类 60 条（共 120 条）**人工复核高难子集**上的切片指标（聚焦含转折、条件限定、竞品对比与长文本的难例）：

| 品类（60 条高难子集） | 方案 | 综合 F1 | 精确率 / 召回率 | 证据 F1 | 字符边界 F1 | 原文定位率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 智能手环 (3C) | 全量强模型 (`qwen4-max`) | 94.9% | 92.7% / 97.1% | 89.5% | 84.6% | 100.0% |
| 智能手环 (3C) | 级联路由 (`t=0.3`) | 92.0% | 90.7% / 93.3% | 87.3% | 82.4% | 100.0% |
| 智能手环 (3C) | 级联路由 (`t=0.5`) | 85.7% | 85.7% / 85.7% | 78.7% | 73.5% | 100.0% |
| 智能手环 (3C) | 级联路由 (`t=0.7`) | 83.7% | 90.1% / 78.1% | 74.8% | 66.1% | 100.0% |
| 美妆爽肤水 | 全量强模型 (`qwen4-max`) | 92.8% | 92.5% / 93.1% | 90.1% | 84.5% | 100.0% |
| 美妆爽肤水 | 级联路由 (`t=0.3`) | 93.7% | 93.1% / 94.2% | 91.2% | 85.0% | 100.0% |
| 美妆爽肤水 | 级联路由 (`t=0.5`) | 91.7% | 90.9% / 92.5% | 86.2% | 80.9% | 100.0% |
| 美妆爽肤水 | 级联路由 (`t=0.7`) | 86.4% | 90.5% / 82.7% | 80.7% | 73.5% | 100.0% |

在高难子集上，复杂度路由器在 `t=0.7` 时仍把大部分真正复杂的样本分流给了强模型，因此高难子集的 F1 反而高于全量集（手环 83.7% 对比 77.0%，美妆 86.4% 对比 83.3%）；全量集上的主要掉点来自被分流到 `qwen-plus` 的中短评论召回率下降。

## 深度技术文章

- [为什么单条结构化抽取不用 ReAct，以及长上下文直出为什么会算错数](docs/articles/01-why-no-react-and-duckdb-grounding.md)
- [级联路由阈值怎么选：基于 320 条真实评论与 120 条人工高难集的成本、延迟与 F1 权衡实测](docs/articles/02-cascade-routing-threshold-tradeoff.md)

## 局限性与边界

- **激进路由阈值的精度折损**：级联路由本质上是成本与召回率的权衡。在智能手环全量集上，`t=0.7` 虽然将成本降低 76.1%，但综合 F1 从 95.0% 下降至 77.0%（-18.0pp）；对召回敏感的场景应将阈值收紧至 `t=0.3`（手环 90.0%、美妆 93.0%）或直接使用全量强模型。
- **原文定位率 100% 不等于语义判断正确**：硬合约校验只能保证 `quote` 逐字存在于原文且 `[start, end)` 精确对齐，杜绝编造引文；若模型截取了真实原句但将正负极性或归属对象判反，校验器无法自动拦截，仍依赖离线评测与人工抽检。
- **参考答案存在初标锚定偏差**：320 条全量参考集由 `qwen4-max` 生成初标，120 条高难子集采用“模型初标 + 人工复核”而非从零双盲手标；因此全量强模型 93.6%–95.0% 的 F1 应理解为“相对复核参考集的对齐度”，而非绝对无偏上限。
- **当前工程输入与聚合边界**：单条输入硬上限为 8,000 字符（超出需先切分再入库）；前置条件（`condition`）当前按原文精确字面分组统计，未在缺乏等价标注的情况下做自动同义词归并，以避免引入不可审计的语义合并误差。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 Web 工作台（本地或 Docker 一键启动）

```bash
# 方式 A：本地启动
uvicorn extract_agent.api.app:app --host 127.0.0.1 --port 8000

# 方式 B：Docker 一键构建并启动（原生兼容 Hugging Face Spaces 7860 端口）
docker compose up --build
```

打开浏览器访问 `http://127.0.0.1:8000/ui/`（Docker 模式访问 `http://127.0.0.1:7860/`，根路径自动跳转至 `/ui/`）：
- 无需配置 API Key 即可直接运行内置的 `demo`（完整对比与原文高亮）和 `demo_hitl`（在线人工复核与 Checkpoint 断点恢复）；
- 上传自定义 `.jsonl` 评论并在 `.env` 中配置任意 OpenAI 兼容端点（阿里云百炼 / DeepSeek / 本地 vLLM），即可切换到真实 `llm` 模式；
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

# 3) 在自定义 Gold 数据集上运行消融与级联路由阈值扫描评测（可选 --subset-ids 单独输出人工高难子集指标）
python -m extract_agent.eval \
  --reviews <reviews.jsonl> \
  --gold <gold_facts.json> \
  --questions <eval_questions.json> \
  --mode all \
  --route-thresholds 0.3 0.5 0.7 \
  --subset-ids <human_gold_facts.json> \
  --output extract_agent_output/eval_report

# 4) Eval 驱动受控 Skill 自动优化（分层 train/val 切分 + 留出集防过拟合门禁）
python -m extract_agent.eval.skill_optimizer \
  --skill skills/comparison_facts.skill.md \
  --reviews <reviews.jsonl> \
  --gold <gold_facts.json> \
  --questions <eval_questions.json> \
  --output extract_agent_output/skill_opt
```

### 4. MCP Server 协议接入（Claude Desktop / Cursor / Antigravity）

支持以标准 Model Context Protocol (MCP) 暴露 `check_facts_contract`、`run_grounded_analysis`、`resume_hitl_review` 3 个工具与 `extract://samples`、`extract://runs/{run_id}/report` 2 个资源：

```bash
# 本地 stdio 传输（默认）
python -m extract_agent.mcp_server --transport stdio

# 远程 Streamable HTTP 传输
python -m extract_agent.mcp_server --transport streamable-http --host 127.0.0.1 --port 8001
```

在支持 MCP 的客户端配置中加入：

```json
{
  "mcpServers": {
    "extract-agent": {
      "command": "python",
      "args": ["-m", "extract_agent.mcp_server", "--transport", "stdio"]
    }
  }
}
```

## 目录结构

```text
extract_agent/
├── comparison/         # Layer 2：LangGraph 工作流、原文合约、SQLite WAL 缓存、DuckDB 聚合
├── mcp_server/         # 标准 MCP Server（FastMCP · stdio / Streamable HTTP）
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
