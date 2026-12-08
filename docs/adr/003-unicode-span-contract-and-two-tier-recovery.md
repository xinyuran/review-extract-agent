# ADR-003：Unicode 字符级 `[start, end)` 硬校验 + 二级纠错恢复（Self-Repair → HITL）

- **状态**：已采纳（v2 落地，v3 叠加 Constrained Decoding 双保险）
- **关联代码**：`comparison/contracts.py`、`comparison/workflow.py`、`llm_service/service.py`

## 背景
让模型直接输出字符下标（如 `start: 12, end: 25`）几乎必然出错；而如果对模型输出的 `quote` 做宽松模糊匹配（如编辑距离阈值），则容易把编造或改写过的句子放行进报表，破坏“可审计性”。

## 决策
1. **不让模型数下标，改由代码按 Unicode 码点硬定位**：模型只输出逐字 `quote`、`opinion`、`condition`，代码在 `validate_facts` 中强制校验：
   - `quote` 必须在原文 `text` 中精确出现且**位置唯一**（不唯一则要求扩展上下文）；
   - `opinion` 与非空 `condition` 必须逐字包含在 `quote` 中；
   - 校验通过后由代码计算精确 `[start, end)` 偏移。
2. **双保险 + 二级纠错**：
   - v3 起先通过 `build_facts_json_schema` 在推理层用 Constrained Decoding 消除 JSON 语法与枚举越界错误（不支持的端点自动降级 `json_object`）；
   - 仍未通过原文合约的样本进入 **Tier-1 定向 Self-Repair**（携带精确报错最多 2 轮）；
   - 修复耗尽后严禁静默丢弃或放行脏数据，强制进入 **Tier-2 LangGraph Interrupt (HITL)** 由人工修正或显式排除。

## 权衡与依据
- 在 160 条真实手环评论消融实验中，该机制实现 **100.0% 原文定位合规率**，Tier-1 Self-Repair 救回 6/9（66.7%）失败样本，仅 1 条进入 HITL，同时 Strict Fact Recall 较 Single-Pass 提升 +7.1pp（相对 +21.1%）。

## 代价与接受条件
- 极少数标点错别字或重复短句会触发 1 轮 Self-Repair（单次额外延迟可控）；换来的是全系统零脏数据入库与前端 100% 精准原文高亮。
