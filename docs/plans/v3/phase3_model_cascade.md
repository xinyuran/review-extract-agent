# v3 Phase 3 详细执行计划：大小模型级联路由（Model Cascade & Escalation）

> 所属总计划：[v3 总体执行计划](./README.md)  
> 前置依赖：Phase 1（多模型计费）+ Phase 2（结构化解码）完成。  
> 阶段目标：**通过“前置复杂度分流（`qwen-plus` vs `qwen4-max`）+ 后置校验失败升级”将整体推理成本压低 40%–50%+，同时守住 100% 原文溯源与 F1 精度。**

---

## 一、技术设计细节

### 1. 双档位 Tool LLM 配置与服务
#### `[MODIFY]` `extract_agent/config.py` & `extract_agent/llm_service/service.py`
- `LLMConfig` 新增 `FAST_TOOL_LLM_BASE_URL`、`FAST_TOOL_LLM_API_KEY`、`FAST_TOOL_LLM_MODEL`（默认配置示例为 `qwen-plus`，Strong 档为 `qwen4-max`；为空时自动退化为单模型模式）。
- `LLMService.call_tool(..., tier: str = "strong")` 支持按 `"fast"` / `"strong"` 路由至对应客户端与模型。

### 2. 可解释复杂度路由器
#### `[NEW]` `extract_agent/comparison/router.py`
- 实现 `ReviewComplexityRouter`（零 LLM 调用，微秒级确定性打分）：
  - 字符长度分档、分句/标点密度；
  - 中文复杂语义触发词（转折词、条件词、竞品/旧款对比词、反讽词）；
  - 追评标记与多方面密度。
- 输出 `RouteDecision(tier="fast"|"strong", score: float, reasons: list[str])`，支持阈值调优。

### 3. 工作流级联与失败自动升级
#### `[MODIFY]` `extract_agent/comparison/backends.py` & `extract_agent/comparison/workflow.py`
- `extract` 首抽按 `decision.tier` 执行；若 `fast` 模型输出未通过 `validate_facts` 或发生截断，Tier-1 Self-Repair **强制升级 `tier="strong"`** 修复（标记 `escalated=True`）。
- 在 SSE `extract_progress` 事件与 `analysis` 中透出 `fast_count`、`strong_count`、`escalated_count`。

### 4. CLI / API 与帕累托前沿评测
#### `[MODIFY]` `extract_agent/comparison/__main__.py`, `api/compare_routes.py`, `api/compare_schemas.py`, `eval/runner.py`
- CLI 增加 `--cascade` / `--route-threshold`；API v2 增加 `enable_cascade: bool = False`。
- `eval/runner.py` 新增 `cascade` 模式与 Cost–F1 帕累托对比表。

---

## 二、节点 Checklist

- [x] **3.1** 在 `config.py` 与 `llm_service/service.py` 接入 `FAST_TOOL_LLM_*` 与 `tier` 调用。
- [x] **3.2** 新增 `comparison/router.py`（`ReviewComplexityRouter`）。
- [x] **3.3** 改造 `comparison/backends.py` 与 `comparison/workflow.py`：Pre-Routing、失败升级 Strong、缓存键隔离与 SSE 路由统计。
- [x] **3.4** 透出 CLI 参数与 FastAPI v2 `enable_cascade` 开关，并在 `eval/` 增加 `cascade` 与 `--route-thresholds` 扫描。
- [x] **3.5** 新增单元测试 `tests/test_router_cascade.py`。
- [x] **3.6** 在智能手环 + 美妆双品类评测集上运行阈值扫描（`0.3 / 0.5 / 0.7`），产出 Cost–F1 帕累托报告。

---

## 三、验收标准

1. `tests/test_router_cascade.py` 及全量单测 100% 通过。
2. 实测**估算成本较全量 Strong 降低 ≥ 40%–50%**，Review-Level F1 波动 ≤ 1.5pp，原文定位合规率 100%。
3. 未配置 `FAST_TOOL_LLM_MODEL` 时 100% 无感退化为原 v2 行为。

---

## 四、执行记录与问题追踪

| 日期 | 对应节点 | 状态 | 执行摘要 / 指标变化 | 遇到的问题与解决方案 |
| :--- | :--- | :---: | :--- | :--- |
| 2026-12-07 | 3.1–3.4 | ✅ 完成 | 完成双档位 `FAST_TOOL_LLM_*`、`ReviewComplexityRouter`、校验失败自动升级 Strong、CLI/API v2 及 `eval` 阈值扫描接入 | `LLMService` 按 tier 独立缓存 `json_schema` 降级状态；API v2 HITL 恢复同步持久化 `enable_cascade`/`route_threshold` 防 `request_hash` 不一致 |
| 2026-12-07 | 3.5 | ✅ 完成 | 新增 `tests/test_router_cascade.py`，连同 Phase 1/2 及核心测试 29 项全通过 | — |
| 2026-12-07 | 3.6（手环实测） | ✅ 完成 | 智能手环 160 条四组实测完成：`qwen4-max` 全量 ¥0.8910 (95.0% F1)；`t=0.3` ¥0.7000 (-21.4%, 90.0% F1, P95 延迟 -51%)；`t=0.5` ¥0.3780 (-57.6%, 81.0% F1)；`t=0.7` ¥0.2126 (-76.1%, 77.0% F1，高于原 v2 全量 `qwen-plus` 73.6%)；升级救回率 100% (1/1, 5/5, 8/8)，HITL=0 | 发现 `.env` 中 `TOOL_LLM_BASE_URL` 默认指向本地 8002，实跑时显式统一至百炼兼容端点 |
| 2026-12-08 | 3.6（美妆实测） | ✅ 完成 | 美妆爽肤水 160 条四组实测完成：`qwen4-max` 全量 ¥1.0571 (93.6% F1)；`t=0.3` ¥0.9530 (-9.8%, 93.0% F1, P95 延迟 -37%)；`t=0.5` ¥0.7018 (-33.6%, 87.9% F1)；`t=0.7` ¥0.4615 (-56.3%, 83.3% F1, 升级救回 4/4)；全程 HITL=0 | 双品类共 1,280 次实测结果已回填根目录 `README.md` |
