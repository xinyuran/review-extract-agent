# ADR-004：大小模型级联路由（Model Cascade）与 Eval 驱动受控 Skill 优化

- **状态**：已采纳（v3 落地）
- **关联代码**：`comparison/router.py`、`comparison/workflow.py`、`eval/pricing.py`、`eval/skill_optimizer.py`

## 背景
v2 全量使用强模型（如 `qwen4-max`）在简单水评、单句短评上存在显著算力浪费；同时，手工修改 `skills/*.skill.md` 缺乏系统化的防过拟合门禁，容易出现“修了 3 个 badcase 却导致整体 F1 回退或 Token 膨胀”的问题。

## 决策
1. **零 LLM 成本复杂度分流 + 校验失败自动升级（Model Cascade）**：
   - 引入纯确定性 `ReviewComplexityRouter`（基于长度、分句密度、转折/条件/旧款对比/反讽/追评词、多方面命中数打分），将简单样本分流至 Fast 档（如 `qwen-plus`），复杂样本直达 Strong 档（如 `qwen4-max`）；
   - 当 Fast 档输出未通过 `validate_facts` 合约校验时，Tier-1 Self-Repair **强制升级至 Strong 档**修复（Escalation），以 Verifier 作为天然的质量安全网。
   - 配套多模型精确计费模块 `eval/pricing.py` 与多阈值扫描（`--route-thresholds`），直接输出 Cost–F1 帕累托前沿。
2. **Eval 驱动受控 Skill 优化（Lite GEPA/DSPy）**：
   - 保持 `skills/*.skill.md` 纯 Markdown + YAML 资产透明性，不引入黑盒框架；
   - `eval/skill_optimizer.py` 强制执行“商品分层 `train/val` 切分 → 训练集错题聚类 → 占位符防破坏校验 → 留出集门禁（Val F1 增益达标 + Grounding 不回退 + Token 增幅受控）”，仅输出候选文件与 Unified Diff 供人工审阅合入。

## 权衡与依据
- 相比引入轻量分类模型做 Router，规则特征路由器零延迟、零额外 API 费用、100% 可解释可单测，且有 Verifier 失败自动升级兜底，工程 ROI 最高。
- 相比直接覆写线上 Prompt，留出集门禁 + Unified Diff 人工合入从流程上杜绝了过拟合与占位符破坏事故。

## 代价与接受条件
- 规则词表需要随新垂域（如美妆/服装）小幅维护；多模型级联缓存键需包含 `cascade_threshold` 与 `fast_tool_model` 以隔离缓存（已在 `workflow.py` 与 `backends.py` 中强制实现）。
