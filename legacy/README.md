# Legacy Modules Archive

本目录保存 `extract_agent` v1 阶段归档的历史模块，仅作架构演进参考，不再参与主线运行与默认测试：

- **`react_agent/`**（`react_loop.py`、`memory.py`、`result_assembler.py`）：早期用于单条评论关键词/情感抽取的 ReAct 循环实现。经第一性原理评审，单条评论的「预处理 → 提取 → 校验 → 情感」属于确定性 DAG，使用 `FastPathExecutor + ResultReflector` 即可覆盖漏词与纠错需求且显著降低延迟与 Token 成本；真正的 Agentic 规划与工具调度已迁移至主线 `comparison/` 多评论分析引擎。
- **`knowledge/`**：早期基于本地 JSON 与硬编码词表的评论者/商品画像及历史对比实验模块。
- **`trajectory/`**：早期 SFT 轨迹导出模块（在缺乏真实微调闭环评测前归档）。
- **`cli_commands/`**（`export.py`、`report.py`）：与上述 `trajectory/`、`knowledge/` 绑定的 CLI 子命令。
- **`tests/`**：上述归档模块对应的历史单元测试。
