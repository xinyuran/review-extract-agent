# Extract Agent v3 总体执行计划（工程 ROI 与评测护城河）

> **版本周期**：1–3 个月（纯云端 API，零显卡依赖）  
> **已确认模型组合**：Fast 档 `qwen-plus`（≤128K 输入 ¥0.8/输出 ¥2.0 每百万 Token）+ Strong 档 `qwen4-max`（输入 ¥2.5/输出 ¥10.0 每百万 Token）；同时计费表与配置也兼容 `qwen-flash` / `qwen-turbo` / DeepSeek / 本地 vLLM，支持随时切换对比。  
> **已确认跨品类扩展策略**：以**美妆**作为第 2 个非 3C 核心品类，同步建立标准化多品类目录规范（`no_upload/eval_data/<category>/`），便于后续持续扩充服装、小家电等品类。

```mermaid
flowchart LR
    P1["Phase 1: 评测基线与多模型计费<br/>(修尺子 + 人工金标 + 美妆/多品类)"] --> P2["Phase 2: 结构化解码双保险<br/>(Constrained Decoding + Verifier)"]
    P2 --> P3["Phase 3: 大小模型级联路由<br/>(qwen-plus → qwen4-max 升级)"]
    P3 --> P4["Phase 4: Eval 驱动 Skill 优化与 ADR<br/>(失败归因迭代 + 架构决策文档)"]
```

---

## 总体执行 Checklist

### Phase 1：评测基线、人工金标与多模型计费升级
> 详细执行文档：[phase1_eval_foundation.md](./phase1_eval_foundation.md)

- [x] **1.1 多模型精确计费模块**：新增 `eval/pricing.py`，升级 `eval/metrics.py` 按模型分摊计算 Token 与 CNY 成本。
- [x] **1.2 多粒度指标统一输出**：在 `eval/runner.py` 报告中同时输出 `Span-IoU F1`、`Evidence-Overlap F1`、`Review-Level F1`、`Repair 触发/救回率` 与分模型 Token/成本明细。
- [x] **1.3 人工复核金标集与一致率脚本**：已完成 `eval/agreement.py` 并对智能手环 60 条高难样本完成人工复核与 100% 合约校验（139 条事实，导出至 `no_upload/eval_data/smartband/human_gold_facts.json`）。
- [x] **1.4 美妆及多品类评测集规范与数据准备**：已按 `no_upload/eval_data/<category>/` 规范从 140 万条京东评论中分层抽样、脱敏并合约校验生成 3 套 160 条评测集（`beauty_toner` 美妆爽肤水、`beauty_mascara` 美妆睫毛膏、`audio_earbuds` 蓝牙耳机）。
- [x] **1.5 Phase 1 单测与基线复现验收**：已新增 `tests/test_eval_v3.py`，`eval` 相关单测与 `comparison` 26 项全量 DuckDB/LangGraph 测试全通过，并完成智能手环 + 美妆爽肤水双品类 320 条基线归档。

### Phase 2：Constrained Decoding + Verifier 双保险
> 详细执行文档：[phase2_constrained_decoding.md](./phase2_constrained_decoding.md)

- [x] **2.1 事实抽取 JSON Schema 合约定义**：在 `comparison/contracts.py` 提供 `build_facts_json_schema(allowed_aspects)` 动态生成严格 JSON Schema。
- [x] **2.2 `LLMService` 结构化解码与自动降级**：扩展 `llm_service/service.py` 与 `config.py`，支持 `json_schema` 约束输出，不支持的端点自动降级为 `json_object`。
- [x] **2.3 接入 Layer 2 抽取与修复链路**：在 `comparison/backends.py` 中启用结构化输出，并将解码模式纳入 `backend_identity` 防止缓存串用。
- [x] **2.4 Phase 2 消融对比验收**：单测已全通过，且在智能手环 + 美妆爽肤水共 320 条全量 `qwen4-max` 实测中触发自修复 **0/0、HITL 0 条**（对比 v2 无 `json_schema` 时 9 次失败）。

### Phase 3：大小模型级联路由（Model Cascade & Escalation）
> 详细执行文档：[phase3_model_cascade.md](./phase3_model_cascade.md)

- [x] **3.1 双档位 Tool LLM 配置与客户端**：在 `config.py` 与 `llm_service/service.py` 新增 `FAST_TOOL_LLM_*` 配置（默认 `qwen-plus`，Strong 档 `qwen4-max`）与 `call_tool(..., tier="fast"|"strong")` 支持。
- [x] **3.2 可插拔复杂度路由器**：新增 `comparison/router.py`（`ReviewComplexityRouter`），基于长度、分句数、转折/条件/反讽词密度、多方面密度输出路由决策与可解释特征。
- [x] **3.3 工作流级联与失败自动升级**：改造 `comparison/workflow.py` `_extract_single`，支持 `fast` 首抽 → 校验失败自动升级 `strong` 修复（Tier-1 Escalation）→ 仍失败进 HITL，并在 SSE/trace 中透出路由统计。
- [x] **3.4 帕累托前沿评测与 CLI/API 透出**：在 `eval/runner.py` 增加 `cascade` 消融模式（支持 `--route-thresholds` 扫描），在 CLI 与 FastAPI v2 暴露路由开关与统计字段。
- [x] **3.5 Phase 3 实测验收**：智能手环 + 美妆爽肤水双品类（320 条 × 4 组 = 1,280 次抽取）全部完成；`t=0.7` 成本直降 **56.3%–76.1%**、`t=0.3` P95 延迟直降 **37%–51%**，失败升级救回率 **18/18 (100%)**，原文定位率恒为 **100.0%**，HITL=0。

### Phase 4：Eval 驱动自动 Skill 优化与 ADR 架构沉淀
> 详细执行文档：[phase4_skill_optimizer_adr.md](./phase4_skill_optimizer_adr.md)

- [x] **4.1 失败案例聚类与归因模块**：在 `eval/skill_optimizer.py` 实现 `cluster_error_cases`，按错误类型/方面/对象自动汇总错题。
- [x] **4.2 受控 Skill 自动优化器（Lite GEPA/DSPy）**：新增 `eval/skill_optimizer.py` 与 `tests/test_skill_optimizer.py`，实现分层 `train/val` 切分、占位符防破坏校验、留出集防过拟合门禁与 Unified Diff 报告。
- [x] **4.3 ADR 架构决策记录沉淀**：新增 `docs/adr/001~004-*.md` 四篇架构决策文档。
- [x] **4.4 v3 最终验收与封版**：更新根目录 `README.md` 架构图、双品类实测帕累托表与 ADR 入口；在智能手环 160 条上完成 1 轮自动 Skill 优化实跑验证防过拟合门禁，全量 v3 单测与 26 项对比引擎测试全部通过。

---

## 总体进度记录

| 阶段 | 状态 | 启动日期 | 完成日期 | 关键产出 / 里程碑备注 |
| :--- | :---: | :---: | :---: | :--- |
| Phase 1（评测与计费） | ✅ 已完成 | 2026-12-07 | 2026-12-08 | 多模型计费、人工复核金标（手环+美妆各 60 条）、3 套跨品类集就绪 |
| Phase 2（结构化解码） | ✅ 已完成 | 2026-12-07 | 2026-12-08 | 320 条全量强档实测 Repair=0、HITL=0 |
| Phase 3（模型级联路由） | ✅ 已完成 | 2026-12-07 | 2026-12-08 | 双品类 1,280 次抽取帕累托前沿验证，成本降 56%–76%，升级救回 18/18 |
| Phase 4（Skill 优化与 ADR） | ✅ 已完成 | 2026-12-07 | 2026-12-08 | 4 篇 ADR + README 双品类表 + 真实 Skill 优化防过拟合门禁实跑验证完成 |
