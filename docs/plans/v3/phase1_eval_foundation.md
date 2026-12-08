# v3 Phase 1 详细执行计划：评测基线、人工金标与多模型计费升级

> 所属总计划：[v3 总体执行计划](./README.md)  
> 阶段目标：**先把尺子修准**——解决单一固定单价无法度量级联路由成本、评测口径不统一、以及“强模型银标缺少人工金标背书 + 单一品类泛化不足”的问题。

---

## 一、技术设计细节

### 1. 多模型精确计费模块
#### `[NEW]` `extract_agent/eval/pricing.py`
- 内置已核实的阿里云百炼（DashScope）及主流模型标准单价表 `DEFAULT_MODEL_PRICING_CNY`（单位：元 / 1K tokens，区分 `input` / `output`）：
  - `qwen-flash`（≤32K）：输入 `0.0002`，输出 `0.0008`
  - `qwen-turbo`：输入 `0.0003`，输出 `0.0006`
  - `qwen-plus`（≤128K）：输入 `0.0008`，输出 `0.0020`
  - `qwen-max` / `qwen4-max`：输入 `0.0025`，输出 `0.0100`
  - `deepseek-chat`：输入 `0.0020`，输出 `0.0080`
  - `local` / `vllm` / `synthetic-fixture`：输入 `0.0`，输出 `0.0`
- 支持前缀/子串匹配（如 `qwen-plus-latest` → `qwen-plus`）与外部自定义单价字典覆盖。
- 提供 `estimate_tiered_cost(usage_by_model, pricing=None)` 返回总成本、总输入/输出 Token 及各模型成本与占比明细。

#### `[MODIFY]` `extract_agent/eval/metrics.py`
- 保持 `summarize_cost_and_latency` 原签名向后兼容，新增可选参数 `usage_by_model` 与 `pricing`。
- 新增 `compute_evidence_overlap_metrics(gold_by_key, pred_by_key, overlap_threshold=0.3)`，统一输出 README 中的三大口径：`Span-IoU ≥ 0.5`、`Evidence-Overlap`、`Review-Level F1`。

### 2. 银标 vs 人工金标一致率验证 & 分层抽样脚手架
#### `[NEW]` `extract_agent/eval/agreement.py`
- 提供两项能力（均可通过 `python -m extract_agent.eval.agreement` 调用）：
  1. `sample_for_human_annotation`：从评论集按商品 + 复杂度（长难句/转折/反讽/多方面）分层抽样 50–60 条，导出待标注模板 JSON，方便快速人工精标。
  2. `compute_silver_gold_agreement`：计算强模型银标与人工精标金标之间的 `Review-Level F1`、`Evidence-Overlap F1`、`Span-IoU F1` 与分歧样本清单。

### 3. 多品类数据目录规范（美妆起步 + 预留多品类扩展）
- 所有原始脱敏电商评论统一放在 gitignored 的 `no_upload/eval_data/<category>/` 下，标准化目录结构：
  ```text
  no_upload/eval_data/
  ├── smartband/           # 已有 3C 标品（智能手环 160 条）
  │   ├── reviews.jsonl
  │   ├── silver_facts.json
  │   ├── human_gold_facts.json
  │   └── questions.json
  ├── beauty/              # v3 新增第 2 品类：美妆（肤质适配、质地、控油、过敏/刺激、性价比、反讽）
  │   ├── reviews.jsonl
  │   ├── silver_facts.json
  │   ├── human_gold_facts.json
  │   └── questions.json
  └── <other_categories>/  # 后续按同规范扩展（如 apparel / small_appliance）
  ```

### 4. 评测流水线与报告增强
#### `[MODIFY]` `extract_agent/eval/baselines.py` & `extract_agent/eval/runner.py`
- 在 `baselines.py` 中新增 `_extract_usage_by_model`，从每次 LLM 响应与 `trace` 中按真实 `model` 聚合 `prompt_tokens` / `completion_tokens`。
- 在 `runner.py` 中将 `review_level_metrics`、`evidence_overlap_metrics` 与 `usage_by_model` 写入评测结果，并升级 `render_ablation_markdown` 表格展示。

---

## 二、节点 Checklist

- [x] **1.1** 新增 `eval/pricing.py`，内置百炼 `qwen-flash`/`qwen-turbo`/`qwen-plus`/`qwen4-max` 等单价表与按模型分摊计费函数。
- [x] **1.2** 改造 `eval/metrics.py`：兼容原签名，新增 `usage_by_model` 计费与 `compute_evidence_overlap_metrics`。
- [x] **1.3** 改造 `eval/baselines.py` 与 `eval/runner.py`：聚合分模型 Token，报告统一展示三种粒度 F1 与成本明细。
- [x] **1.4** 新增 `eval/agreement.py`：支持分层抽样导出人工标注模板 + 计算“银标 vs 人工金标”一致率与分歧导出。
- [x] **1.5** 准备评测数据：
  - [x] 从现有智能手环评测集分层抽样 60 条完成人工复核（139 条事实 100% 通过合约校验，已导出 `human_gold_facts.json` 与 `agreement_report.json`）。
  - [x] 按 `no_upload/eval_data/<category>/` 规范从京东 CSV 生成 3 套 160 条跨品类脱敏集：`beauty_toner`、`beauty_mascara`、`audio_earbuds`（全部 100% 通过 `validate_reviews`）。
- [x] **1.6** 新增单元测试 `tests/test_eval_v3.py`，覆盖多模型计费、三种 F1 口径、一致率计算与分层抽样。
- [ ] **1.7** 在真实数据上运行 v2 基线评测，归档结果至 `extract_agent_output/eval_v3_baseline/`。

---

## 三、验收标准

1. `python -m pytest -q tests/test_eval_v3.py` 及全量 `python -m pytest -q` 100% 通过。
2. `ablation_report.md` 准确展示三种粒度 F1、分模型 Token 与真实人民币成本。
3. 拿到“银标 vs 人工金标”一致率，且美妆评测集符合 `validate_reviews` 合约。

---

## 四、执行记录与问题追踪

| 日期 | 对应节点 | 状态 | 执行摘要 / 指标变化 | 遇到的问题与解决方案 |
| :--- | :--- | :---: | :--- | :--- |
| 2026-12-07 | 0（前置核实） | ✅ 完成 | 实测百炼端点：`qwen-flash` 直连可用；按用户确认调整为 `qwen-plus`（Fast）+ `qwen4-max`（Strong） | `qwen-turbo` 当前账号触发 429 限流；计费表同时兼容 `qwen-flash`/`qwen-turbo`/`qwen-plus`/`qwen4-max` |
| 2026-12-07 | 1.1–1.4 | ✅ 完成 | 完成 `eval/pricing.py`、`eval/agreement.py`，升级 `eval/metrics.py`、`eval/baselines.py`、`eval/runner.py` | 保持 `summarize_cost_and_latency` 原签名 100% 向后兼容 |
| 2026-12-07 | 1.6 | ✅ 完成 | 新增 `tests/test_eval_v3.py`，`eval` 8 项单测与 `comparison` 合约测试全通过 | Windows `%TEMP%\pytest-of-ranxinyu` 权限冲突导致 `tmp_path` 报错，改用 `tempfile.TemporaryDirectory()` 规避 |
| 2026-12-07 | 1.5（手环 60 条复核） | ✅ 完成 | 60 条高难分层样本人工复核通过，139 条事实 100% 通过 `validate_facts` 合约校验并导出 `human_gold_facts.json` | 采用“银标预填 + 人工复核”方式，对外表述为“人工抽检复核校验通过”，保持严谨口径 |
| YYYY-MM-DD | 1.5（美妆）, 1.7 | ⬜ 待开始 | 待准备美妆/多品类数据后补跑基线归档 | — |
