# v3 Phase 2 详细执行计划：Constrained Decoding + Verifier 双保险

> 所属总计划：[v3 总体执行计划](./README.md)  
> 前置依赖：Phase 1 完成（已有可复现的 v2 基线报告与多模型计费）。  
> 阶段目标：**把“JSON 格式与枚举合法性”下推到推理层（Constrained Decoding），让 `contracts.py` Verifier 专注守护“原文偏移对齐与业务语义”**，降低无效 Self-Repair 次数与 Token 损耗。

---

## 一、技术设计细节

### 1. 动态 JSON Schema 合约生成
#### `[MODIFY]` `extract_agent/comparison/contracts.py`
- 新增 `build_facts_json_schema(allowed_aspects: Optional[Iterable[str]] = None) -> dict`：
  - 顶层约束 `{"facts": [...]}`（`additionalProperties: false`）。
  - 单条 fact 约束 6 个必填字段：`aspect`（绑定 `allowed_aspects` 枚举）、`polarity`（`POLARITIES` 枚举）、`target`（`TARGETS` 枚举）、`opinion`、`condition`、`quote`。

### 2. `LLMService` 结构化输出与自动降级
#### `[MODIFY]` `extract_agent/config.py`
- `LLMConfig` 新增 `tool_structured_output_mode: str`（环境变量 `TOOL_LLM_STRUCTURED_OUTPUT`，支持 `"auto" | "json_schema" | "json_object" | "off"`，默认 `"auto"`）。

#### `[MODIFY]` `extract_agent/llm_service/service.py`
- 扩展 `call_tool_with_skill(..., response_format: Optional[Dict[str, Any]] = None)`：
  - `auto` / `json_schema` 模式下优先下发 `response_format={"type": "json_schema", "json_schema": ...}`。
  - **自动降级保护**：遇到不支持 `json_schema` 的 400 错误时，在实例内缓存降级状态，自动回退 `{"type": "json_object"}` 并记录告警，保障零中断。

### 3. 接入 Layer 2 后端与缓存隔离
#### `[MODIFY]` `extract_agent/comparison/backends.py`
- `LLMBackend.extract()` 与 `LLMBackend.repair()` 注入 `build_facts_json_schema(target_aspects)`。
- `backend.identity` 写入 `structured_output_mode`，隔离缓存键。

---

## 二、节点 Checklist

- [x] **2.1** 在 `comparison/contracts.py` 实现 `build_facts_json_schema()` 与枚举动态绑定。
- [x] **2.2** 在 `config.py` 增加 `TOOL_LLM_STRUCTURED_OUTPUT` 配置项与兼容映射。
- [x] **2.3** 在 `llm_service/service.py` 实现 `json_schema` 传递与 400 错误自动降级 `json_object`。
- [x] **2.4** 在 `comparison/backends.py` 接入结构化输出并更新 `backend.identity`。
- [x] **2.5** 新增单元测试 `tests/test_structured_output.py`。
- [ ] **2.6** 在智能手环 + 美妆评测集上运行消融对比（`json_object` vs `json_schema`），记录 Repair 触发率变化。

---

## 三、验收标准

1. `tests/test_structured_output.py` 及全量单测 100% 通过。
2. 不支持 `json_schema` 的端点可无感自动降级，零人工干预。
3. JSON 解析错误与枚举越界引发的 Repair 触发率趋近于 0%。

---

## 四、执行记录与问题追踪

| 日期 | 对应节点 | 状态 | 执行摘要 / 指标变化 | 遇到的问题与解决方案 |
| :--- | :--- | :---: | :--- | :--- |
| 2026-12-07 | 2.1–2.4 | ✅ 完成 | 完成 `build_facts_json_schema`、`TOOL_LLM_STRUCTURED_OUTPUT`、`LLMService` 400 自动降级与 `LLMBackend` 缓存键隔离 | 同步修复了 `call_tool_with_skill` 中 `extra_params.pop` 意外修改调用方 dict 的隐患 |
| 2026-12-07 | 2.5 | ✅ 完成 | 新增 `tests/test_structured_output.py`，连同 `eval` + `llm_retry` 共 26 项单测全部通过 | — |
| YYYY-MM-DD | 2.6 | ⬜ 待开始 | 待与 Phase 1/3 数据一起跑端到端消融对比 | — |
