# P2 真实评测集标注规范（Annotation Guidelines）

## 1. 目标与样本分层设计

评测集用于定量对比三种方案在真实中文电商评论上的效果：
- **Baseline 1**：`Direct Long-Context LLM`（直接打包评论总结与计数）
- **Baseline 2**：`Single-Pass Fixed Pipeline`（单轮抽取，无自修复与严格拦截）
- **Ours**：`Grounded Agent v2`（动态方面 + 原文字符级硬校验 + 2 轮定向自修复 + DuckDB 确定性聚合）

样本规模：**160 条**真实中文电商评论（两个同品类竞品各 80 条，如智能手环 A vs B），按以下 6 个难例桶分层抽样：

| 桶编号 | 难例类型 | 建议占比 | 检验目标 |
| :--- | :--- | :--- | :--- |
| B1 | 长难句多方面（≥80 字） | 25% | 检验漏抽率（Recall）与多方面拆分 |
| B2 | 正负混合 / 转折句（含“但是/不过/就是/可惜”） | 20% | 检验同评论正负共存与极性判定 |
| B3 | 条件触发型（含“开启/平时/如果/时候/充/用了一周”） | 20% | 检验 `condition` 片段精确抽取 |
| B4 | 对象混淆 / 竞品与旧款对比（含“之前/上一代/以前/老款/对比”） | 15% | 检验 `target`（`reviewed_product` vs `other_product`） |
| B5 | 低分抱怨 / 否定反讽（1-2 星短中评） | 10% | 检验否定与反讽极性判断 |
| B6 | 纯水评 / 无关评论（<25 字） | 10% | 检验不强行编造 Fact 的克制率 |

## 2. 事实合约（Fact Schema）

每条评论标注为 `{"facts": [...]}`，每条 Fact 必须包含以下 6 个字符串字段并通过 `validate_facts` 硬校验：
- `aspect`：严格选自本轮评测方面集合（如智能手环：`["续航", "充电", "佩戴舒适度", "监测准确度", "连接稳定性", "屏幕外观"]`）。
- `polarity`：`positive` / `negative` / `neutral`。
- `target`：`reviewed_product`（本商品）/ `other_product`（旧款或竞品）/ `uncertain`。
- `opinion`：原文中表达观点的连续片段，**必须逐字包含在 `quote` 中**。
- `condition`：原文明示的使用条件连续片段（无则 `""`），**必须逐字包含在 `quote` 中**，禁止脑补。
- `quote`：覆盖观点、条件与必要上下文的原文连续片段，**必须在原文中唯一出现**。

## 3. 半自动标注流程

1. 运行本地抽样脚本生成 `sampled_reviews_160.jsonl`（脱敏：移除用户昵称等隐私字段，仅保留 `product_id / review_id / source / text`）。
2. 使用强模型运行预标注脚本生成初稿，自动过滤并标记未通过 `validate_facts` 的条目。
3. 人工逐条复核（重点检查漏抽的 `aspect`、误判的 `target`、`condition` 是否编造），最终通过 `python -m extract_agent.comparison check --reviews ... --facts ... --aspects ...` 达到 100% 合约通过。
