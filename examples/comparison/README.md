# 双商品评论对比：开发演示

这是 `review-comparison-v1` 的合成开发案例，用于检查统计、原文定位、范围隔离和持久化。
15 条评论和 24 条事实由助手编写，全部可见；**不是人工 gold、未见测试集或模型质量成绩**。

原关键词 API、历史报告 CLI 与既有提示保持。新入口是 `python -m extract_agent.comparison`。

## 当前验证状态

2026-11-10：20 项专项测试全部通过、零跳过；三类 CLI 演示、独立进程硬退出恢复、人工修正/排除均通过。
这是预置事实的工程验收，真实模型质量和部署尚未验收。证据见 [A02 明细](../../../../docs/progress/A02/2026-11-10-integration-acceptance.md)。

## 文件与输入

| 文件 | 含义 |
| --- | --- |
| `reviews.jsonl` | A/B 各 7 条，C 1 条作为商品范围隔离对照 |
| `facts.json` | 预置开发事实，含否定、混合观点、条件、旧商品、重复片段与 Unicode |
| `cases.json` | 总体比较、条件分析、正反证据三类固定问题与参考计划 |
| `expected.json` | 单独写定的统计预期，检查评论条数与提及次数的区别 |
| `manifest.json` | 版本、验证边界与文件 SHA256 |

评论字段为 `product_id/review_id/source/text`。原文不清洗；`source` 只是引用标识，不会请求该地址。
第一版仅支持充电和续航，最多 1000 条、每条 8000 字符。模型不能生成 SQL 或操作外部系统。

## F 盘环境与检查

后续实验统一使用已建立的 F 盘 uv 项目，Python 固定 3.13.4，依赖以 uv.lock 为准；不在运行时下载或改锁：

```powershell
Set-Location "F:\rxy\opensource-framework\Structured-LLM-Extraction-Framework"
$comparisonUvProject = "F:\rxy\opensource-framework\experiments\review-compare\runtime\uv"
$env:UV_CACHE_DIR = "F:\rxy\opensource-framework\experiments\review-compare\runtime\uv-cache"
uv run --project $comparisonUvProject --locked --offline --no-python-downloads python -B -m unittest -v extract_agent.tests.test_comparison
```

服务器使用 [uv 测试包说明](../../../../experiments/review-compare/active/server-smoke-uv-v2/server-comparison-smoke/README.md)手动初始化；旧 PowerShell pip 安装脚本和环境保留为历史。

只检查输入合约时不需要新依赖，也不调用模型：

```powershell
uv run --project $comparisonUvProject --locked --offline --no-python-downloads python -B -m extract_agent.comparison check --reviews extract_agent/examples/comparison/reviews.jsonl --facts extract_agent/examples/comparison/facts.json
```

## 预置事实演示（零模型调用）

```powershell
uv run --project $comparisonUvProject --locked --offline --no-python-downloads python -B -m extract_agent.comparison run `
  --reviews extract_agent/examples/comparison/reviews.jsonl `
  --question "比较商品A和B在充电、续航方面的评论数量和负面占比。" `
  --backend fixture `
  --facts extract_agent/examples/comparison/facts.json `
  --cases extract_agent/examples/comparison/cases.json `
  --run-id demo-q01 `
  --output "F:\rxy\opensource-framework\experiments\review-compare\active\mvp\runs\demo-q01"
```

第二、第三个问题使用 `cases.json` 中对应文字和新的 run-id/output。输出含 `result.json`、`report.md`、`checkpoints.sqlite`。
重复同一个命令会复用已完成的任务；同 run-id 改变输入、问题或后端身份会拒绝续跑。

## 真实模型入口（尚未验收）

复用现有 `AGENT_LLM_*` 与 `TOOL_LLM_*` 环境配置、LLMService 和 SkillLoader。
先确认现有服务的实际模型 ID、版本、权重身份和新任务能力；不默认把某个 checkpoint 认定为历史 E4。
设置好服务后，将上述命令改为 `--backend llm`，移除 `--facts/--cases`，使用新的 run-id/output。
此模式会真实调用模型。它不能从旧的 8 关键词结果自动补出可靠的对象/观点关系。

模型产生不可定位或歧义引用、非法字段或截断时，任务停在 `needs_review`，不生成数字结论。
在 `result.json` 的 `pending_review` 查看待复核原文及错误，创建如下响应文件，修正或明确排除每个失败键：

```json
{
  "corrections": {},
  "exclude": ["[\"A\", \"001\"]"]
}
```

使用同一命令增加 `--review-response <响应文件路径>` 继续。修正时把相应键放入 corrections，值为完整的 `{"facts": [...]}`。
排除后报告会显示输入量、分析量和排除量；负面占比分母为成功分析条数，不是所有评论。

## 验证边界

- `fixture` 只验证工程链路；真实模型质量需另行标注和任务级对照。
- 引用位置为 Python Unicode 字符偏移 `[start,end)`，不是 UTF-16 或字节偏移。引用存在不保证对象、方面和情感正确。
- 正负观点可在同一评论共存；各极性条数不一定相加等于提及条数。未提及不等于问题不存在。
- 条件按原文短语分组，同义表达暂未合并。
- SQLite checkpoint 面向本地单进程开发，尚未做并发服务验收。已完成节点可复用，未持久化的在途请求可能重试。
- `successful_backend_calls` 统计成功返回的后端调用，不含内部重试/续写或在途失败，不能作完整模型账单。
- 当前受限计划选择商品、方面和展示重点；尚未证明它比固定流程更有效。后续必须比较直接总结、固定流程与受限 Agent。
