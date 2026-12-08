# ADR-002：克制的双层架构边界 —— Layer 1 放弃 ReAct，Layer 2 使用 LangGraph 状态机

- **状态**：已采纳（v2 落地，v3 延续）
- **关联代码**：`agent/fast_path.py`、`agent/reflector.py`、`comparison/workflow.py`

## 背景
很多 Agent 项目习惯把所有流程统一塞进 ReAct 自主循环或多 Agent 自由对话中。在电商评论分析场景里，“单条评论清洗 → 关键词抽取 → 校验 → 情感分析”是高度确定的固定顺序步骤，而“多商品评论对比”则涉及动态方面发现、分批并发抽取、失败定向修复、人工复核挂起（HITL）与断点恢复。

## 决策
采用明确的双层架构边界：
- **Layer 1（单条评论管线）**：`FastPathExecutor + ResultReflector`，默认跳过 ReAct 循环，按确定性 DAG 顺序执行，并提供 Jieba 离线兜底。
- **Layer 2（多评论决策分析引擎）**：使用 **LangGraph + SQLite Checkpoint** 编排带条件分支、可中断恢复（`interrupt` / `Command(resume)`）与增量缓存的工作流。

## 权衡与依据
- **Layer 1 为什么拒绝 ReAct？** ReAct 每一步都要把历史工具描述和观察结果重新送进模型推理下一步，对固定流水线会白白增加 3–5 倍 Token 消耗和延迟，且引入不必要的工具调用失误。
- **Layer 2 为什么需要 LangGraph？** 多评论批处理存在真实的状态机需求：批量执行到一半失败需要断点续跑、校验失败需要进入 Self-Repair 分支、修复耗尽需要挂起等待人工修正（HITL）再从原节点继续。LangGraph 的 Checkpoint 与 `interrupt` 精准匹配这一需求。

## 代价与接受条件
- 仓库同时维护两套执行心智；在 v3–v4 演进中，Layer 1 定位收敛为“轻量预处理与离线兜底”，核心创新与评测资源全部聚焦在 Layer 2 可验证分析引擎。
