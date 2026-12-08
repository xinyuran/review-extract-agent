"""CLI entrypoint: python -m extract_agent.eval"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..comparison.backends import LLMBackend
from .runner import load_subset_keys, run_ablation_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="运行消融评测：Direct LLM vs Single-Pass vs Grounded v2 vs v3 Cascade")
    parser.add_argument("--reviews", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--question-index", type=int, default=0)
    parser.add_argument("--mode", default="all", choices=["all", "direct", "single_pass", "ours", "cascade"])
    parser.add_argument(
        "--route-thresholds",
        nargs="+",
        type=float,
        default=[0.5],
        help="cascade 模式下要扫描的复杂度路由阈值列表（如：--route-thresholds 0.3 0.5 0.7）",
    )
    parser.add_argument(
        "--subset-ids",
        type=Path,
        default=None,
        help="可选：人工复核高难子集文件路径（支持 human_gold_facts.json 字典、review_key 列表或逐行文本）",
    )
    parser.add_argument(
        "--subset-label",
        type=str,
        default="人工复核高难子集",
        help="子集评测报告标题（默认：人工复核高难子集）",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8-sig"))
    q_spec = questions[args.question_index]
    modes = ["direct", "single_pass", "ours", "cascade"] if args.mode == "all" else [args.mode]
    subset_keys = load_subset_keys(args.subset_ids) if args.subset_ids else None

    backend = LLMBackend()
    summary = run_ablation_suite(
        args.reviews,
        args.gold,
        q_spec,
        args.output,
        modes,
        backend,
        route_thresholds=args.route_thresholds,
        subset_keys=subset_keys,
        subset_label=args.subset_label,
    )
    print(summary["report_md"])


if __name__ == "__main__":
    main()
