[English](README_EN.md) | 中文

# Extract Agent — 可验证的中文电商评论分析引擎

面向中文电商评论的结构化抽取与多评论决策分析系统。项目强调**工程克制与可验证性**：单条评论走确定性管线，跨评论对比与归因才引入 Agent 规划、原文字符级硬校验与确定性统计聚合，彻底消除大模型计数幻觉与编造引用。

![Web UI 交互演示](imgs/web_ui_demo.png)

## 核心架构

系统划分为清晰的两层能力边界与公共基础设施：

| 层级 | 目录 | 职责与核心机制 |
| :--- | :--- | :--- |
| **Layer 2 · 多评论决策分析引擎** | `comparison/` | 基于 **LangGraph + SQLite Checkpoint + DuckDB**：支持抽样动态发现方面、原文 Unicode 字符偏移 `[start, end)` 硬校验、二级纠错（最多 2 轮定向 Self-Repair → LangGraph `interrupt` 人工复核）、SQLite Fact 级增量缓存与分批并发抽取。 |
| **Layer 1 · 单条评论确定性管线** | `agent/` + `tools/` + `core/` | 针对单条评论的「预处理 → 关键词抽取 → 原文对齐校验 → 情感分析」固定 DAG，由 `FastPathExecutor` 直接执行，按需叠加 `ResultReflector` 增量补抽与 Jieba 离线降级。 |
| **Skill & LLM Service 层** | `skills/` + `llm_service/` | 纯 Markdown + YAML 模板化 Prompt 管理、双端点 LLM 调度、指数退避重试与输出截断（`finish_reason=length`）自动续写。 |
| **评测与服务展示层** | `eval/` + `api/` + `web/` | 三路消融评测套件（`Direct LLM` vs `Single-Pass` vs `Grounded Agent v2`）、FastAPI + SSE 实时进度流、Prometheus 业务指标与零构建交互式证据高亮工作台。 |

> 架构演进说明：早期将单条评论包装为 ReAct 循环的模块、硬编码词表画像及轨迹导出脚本已归档至 [`legacy/`](legacy/README.md)。

## 目录结构

```text
extract_agent/
├── comparison/         # Layer 2：LangGraph 工作流、原文合约、SQLite 缓存、DuckDB 聚合
├── agent/              # Layer 1：确定性单条抽取管线 + 增量反思器
├── llm_service/        # 统一 LLM 调用、SkillLoader、指数重试与截断恢复
├── skills/             # 纯 Markdown Skill Prompt 模板（规划 / 发现 / 抽取 / 自修复 / 反思）
├── tools/ & core/      # 文本清洗、关键词过滤、原文对齐与 Jieba 兜底
├── eval/               # 可复现三路消融评测框架与指标计算
├── api/ & web/         # FastAPI v1/v2 SSE 接口、Prometheus 监控与交互式 Web UI
├── cli/                # Typer 命令行工具
├── tests/              # 单元测试（合约 / 工作流 / API v2 / 鉴权 / 评测指标）
└── legacy/             # v1 历史归档模块
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量（使用真实 LLM 时）

复制 `.env.example` 为 `.env` 并填写兼容 OpenAI 协议的端点（如阿里云百炼 / DeepSeek / 本地 vLLM）：

```bash
BACKEND_MODE=cloud_api
AGENT_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
AGENT_LLM_MODEL=qwen-plus
AGENT_LLM_API_KEY=sk-your-key

TOOL_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
TOOL_LLM_MODEL=qwen-plus
TOOL_LLM_API_KEY=sk-your-key
```

### 3. 启动交互式 Web 工作台（推荐体验）

```bash
uvicorn extract_agent.api.app:app --host 127.0.0.1 --port 8000
```

浏览器访问 `http://127.0.0.1:8000/ui/`：
- 内置 `demo`（零成本预置演示）与 `demo_hitl`（注入非法引用演示在线人工复核与断点恢复），也支持直接上传 `.jsonl` 评论文件并使用真实 LLM 分析；
- 点击统计表格中任意数字，右侧面板按 `[start, end)` 精确高亮对应原文片段并展示触发条件与来源；
- 访问 `/docs` 查看 OpenAPI 文档，访问 `/metrics` 查看 Prometheus 业务指标（缓存命中、自修复结果、HITL 次数、耗时分布）。

### 4. CLI 命令行运行多评论对比引擎

```bash
# 校验输入与预置事实合约（零模型调用）
python -m extract_agent.comparison check \
  --reviews examples/comparison/reviews.jsonl \
  --facts examples/comparison/facts.json

# 运行完整对比链路（支持 --dynamic-aspects / --max-repair-rounds / --max-workers / --cache-path）
python -m extract_agent.comparison run \
  --reviews examples/comparison/reviews.jsonl \
  --question "比较商品A和B在充电、续航方面的评论数量和负面占比。" \
  --backend fixture \
  --facts examples/comparison/facts.json \
  --cases examples/comparison/cases.json \
  --run-id demo-q01 \
  --output extract_agent_output/demo-q01
```

## 评测与测试

```bash
# 运行核心单元测试（API v2 / 鉴权 / 评测指标 / SkillLoader / Layer 1）
pytest -q

# 运行多评论对比引擎 v1 + v2 专项测试（需安装 langgraph 与 duckdb）
python -m unittest -v extract_agent.tests.test_comparison extract_agent.tests.test_comparison_v2

# 运行自定义三路消融评测（Direct LLM vs Single-Pass vs Grounded Agent v2）
python -m extract_agent.eval \
  --reviews <reviews.jsonl> \
  --gold <gold_facts.json> \
  --questions <eval_questions.json> \
  --mode all \
  --output extract_agent_output/eval_report
```

## License

MIT License
