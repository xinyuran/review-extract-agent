"""CLI entrypoint: python -m extract_agent.eval"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..comparison.backends import LLMBackend
from .runner import run_ablation_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="运行三路消融评测：Direct LLM vs Single-Pass vs Grounded Agent v2")
    parser.add_argument("--reviews", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--question-index", type=int, default=0)
    parser.add_argument("--mode", default="all", choices=["all", "direct", "single_pass", "ours"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8-sig"))
    q_spec = questions[args.question_index]
    modes = ["direct", "single_pass", "ours"] if args.mode == "all" else [args.mode]

    backend = LLMBackend()
    summary = run_ablation_suite(args.reviews, args.gold, q_spec, args.output, modes, backend)
    print(summary["report_md"])


if __name__ == "__main__":
    main()
