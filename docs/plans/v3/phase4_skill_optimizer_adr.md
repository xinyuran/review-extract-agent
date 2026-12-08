# v3 Phase 4 详细执行计划：Eval 驱动自动 Skill 优化与 ADR 架构沉淀

> 所属总计划：[v3 总体执行计划](./README.md)  
> 前置依赖：Phase 1–3 完成（多品类评测集、结构化解码与级联路由就绪）。  
> 阶段目标：**打通 `skills/*.skill.md` 与 `eval/` 的自动化优化闭环**，并将核心架构权衡沉淀为 **ADR 决策文档**，完成 v3 封版。

---

## 一、技术设计细节

### 1. 受控 Skill 自动优化器（Lite GEPA / DSPy 思路）
#### `[NEW]` `extract_agent/eval/skill_optimizer.py`
- **四步防过拟合闭环**：
  1. **分层切分**：将评测数据按商品切分为 `train`（60%）与 `val`（40%）。
  2. **错题聚类归因**：在 `train` 集汇总 Top-K 失败案例（`missed_fact`、`spurious_fact`、`target` 混淆、偏移失败）。
  3. **候选 Skill 生成**：调用 Agent LLM 基于当前 `comparison_facts.skill.md` 与错题诊断生成 2–3 个候选版本，自动校验占位符变量与 YAML Frontmatter 完整性。
  4. **留出集门禁（Holdout Gate）**：在 `val` 上评测候选版本，满足 `Val F1 提升 ≥ Δ`、Grounding 不降、Token 增幅 ≤ 15% 才标为 `ACCEPTED`，输出候选文件、Unified Diff 与对比报告（不自动覆盖线上文件）。

### 2. ADR 架构决策记录沉淀
#### `[NEW]` `docs/adr/`
- `001-deterministic-duckdb-over-text2sql.md`
- `002-two-layer-boundary-and-no-react-fastpath.md`
- `003-unicode-span-contract-and-two-tier-recovery.md`
- `004-model-cascade-and-eval-driven-skills.md`

### 3. v3 封版与 README 升级
#### `[MODIFY]` `README.md`
- 更新架构图、四路消融实验表（含人工金标校验与美妆跨品类结果）及 `docs/adr/` 导航。

---

## 二、节点 Checklist

- [x] **4.1** 新增 `eval/skill_optimizer.py`（切分、聚类、候选生成、占位符校验、留出集门禁）。
- [x] **4.2** 新增单元测试 `tests/test_skill_optimizer.py`。
- [x] **4.3** 在真实评测集运行 1 轮自动 Skill 优化实验并验证留出集门禁与 Diff 导出。
- [x] **4.4** 新增 `docs/adr/001~004-*.md` 四篇架构决策记录。
- [x] **4.5** 更新根目录 `README.md` 架构图与 ADR 入口，全量 v3 单测与合约测试回归通过。

---

## 三、验收标准

1. `tests/test_skill_optimizer.py` 与全量单测 100% 通过。
2. 自动 Skill 优化器产出可审计 Diff + `train/val` 对比报告，不破坏原有占位符。
3. 所有 ADR 与 README 数据 100% 与实测报告一致。

---

## 四、执行记录与问题追踪

| 日期 | 对应节点 | 状态 | 执行摘要 / 指标变化 | 遇到的问题与解决方案 |
| :--- | :--- | :---: | :--- | :--- |
| 2026-12-07 | 4.1–4.2 | ✅ 完成 | 完成 `eval/skill_optimizer.py` 与 `tests/test_skill_optimizer.py`（防过拟合留出集门禁、占位符损坏拦截、Unified Diff 输出） | — |
| 2026-12-07 | 4.4–4.5 | ✅ 完成 | 沉淀 `docs/adr/001~004-*.md` 四篇 ADR，更新根目录 `README.md` 架构图与导航；v3 全套 18 项单测 + `comparison` 合约测试全通过 | 保持 README 现有实测表数字诚实不虚标，待实跑双品类四路消融后填入 v3 实测数据 |
| 2026-12-08 | 4.3 | ✅ 完成 | 智能手环 `Train=96 / Val=64`（`qwen4-max` 反思 + `qwen-plus` 抽取）实跑完成：Baseline Val F1=73.51% (Grounding 98.88%)；候选 #1 (-7.20% F1) 与候选 #2 (-12.16% F1, Grounding +1.12%) 均被留出集门禁自动 `REJECTED`，成功拦截过拟合改版并导出 Diff | 首次全量生成 2 份候选触发 `finish_reason=length` 截断，已优化 `default_llm_proposer` 改为单次定向生成 1 份候选彻底解决 |
