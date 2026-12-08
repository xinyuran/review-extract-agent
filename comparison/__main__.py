"""python -m extract_agent.comparison; optional dependencies stay out of existing APIs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contracts import fingerprint, review_key, validate_facts, validate_reviews


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_reviews(path):
    return validate_reviews([
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ])


def main():
    parser = argparse.ArgumentParser(description="多商品评论分析引擎：支持动态方面、自修复、并发缓存、断点续跑与原文证据")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="不调用模型、不依赖 DuckDB/LangGraph，核对输入和预置事实合约")
    check.add_argument("--reviews", required=True, type=Path)
    check.add_argument("--facts", required=True, type=Path)
    check.add_argument("--aspects", help="可选逗号分隔的允许方面列表（不填则使用默认方面）")

    run = commands.add_parser("run")
    run.add_argument("--reviews", required=True, type=Path)
    run.add_argument("--question", required=True)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--run-id", required=True)
    run.add_argument("--backend", required=True, choices=["fixture", "llm"])
    run.add_argument("--facts", type=Path, help="仅 fixture 模式：预置事实")
    run.add_argument("--cases", type=Path, help="仅 fixture 模式：固定问题和计划")
    run.add_argument("--review-response", type=Path, help="人工修正/排除 JSON；同 run_id 续跑")
    run.add_argument("--dynamic-aspects", action="store_true", help="启用抽样动态方面发现")
    run.add_argument("--aspects", help="显式指定逗号分隔的方面列表（如：音质,降噪,续航）")
    run.add_argument("--allow-single-product", action="store_true", help="允许单商品深度诊断及 1..5 商品分析")
    run.add_argument("--max-repair-rounds", type=int, default=None, help="合约校验失败后的自动定向修复轮数（llm 默认 2，fixture 默认 0）")
    run.add_argument("--max-workers", type=int, default=None, help="并发抽取线程数（llm 默认 4，fixture 默认 1）")
    run.add_argument("--cache-path", type=Path, default=None, help="可选 SQLite Fact 增量缓存路径")
    run.add_argument("--cascade", action="store_true", help="启用大小模型级联路由（Fast 首抽 + 失败升级 Strong 修复）")
    run.add_argument("--route-threshold", type=float, default=0.5, help="复杂度路由阈值 [0.0, 1.0]，默认 0.5")

    args = parser.parse_args()
    rows = load_reviews(args.reviews)
    explicit_aspects = [a.strip() for a in args.aspects.split(",") if a.strip()] if getattr(args, "aspects", None) else None

    if args.command == "check":
        facts = read_json(args.facts)
        if set(facts) != {review_key(row) for row in rows}:
            raise ValueError("预置事实与评论覆盖不一致")
        kwargs = {"allowed_aspects": explicit_aspects} if explicit_aspects else {}
        count = sum(len(validate_facts(row, facts[review_key(row)], **kwargs)) for row in rows)
        print(json.dumps({"status": "PASS_CONTRACT_ONLY", "reviews": len(rows), "facts": count,
                          "reviews_sha256": fingerprint(rows), "model_calls": 0}, ensure_ascii=False))
        return

    from .backends import FixtureBackend, LLMBackend
    from .workflow import run_comparison

    if args.backend == "fixture":
        if args.facts is None or args.cases is None:
            parser.error("fixture 模式必须显式提供 --facts 和 --cases")
        backend = FixtureBackend(read_json(args.facts), read_json(args.cases))
        max_repair_rounds = 0 if args.max_repair_rounds is None else args.max_repair_rounds
        max_workers = 1 if args.max_workers is None else args.max_workers
    else:
        if args.facts is not None or args.cases is not None:
            parser.error("llm 模式不接受预置事实或计划")
        backend = LLMBackend()
        max_repair_rounds = 2 if args.max_repair_rounds is None else args.max_repair_rounds
        max_workers = 4 if args.max_workers is None else args.max_workers

    args.output.mkdir(parents=True, exist_ok=True)
    response = read_json(args.review_response) if args.review_response else None
    output = run_comparison(
        rows,
        args.question,
        backend,
        args.output / "checkpoints.sqlite",
        args.run_id,
        response,
        dynamic_aspects=args.dynamic_aspects,
        aspects=explicit_aspects,
        allow_single_product=args.allow_single_product,
        max_repair_rounds=max_repair_rounds,
        max_workers=max_workers,
        cache_path=args.cache_path,
        enable_cascade=args.cascade,
        route_threshold=args.route_threshold,
    )
    output["successful_backend_calls"] = sum(event.get("backend_calls", 0) for event in output["trace"])
    # Completed graph nodes are reusable; an in-flight failed LLM request may be replayed.
    output["backend_call_count_scope"] = "completed backend responses; excludes transport retries, continuations and failed in-flight attempts"
    for name, content in [("result.json", json.dumps(output, ensure_ascii=False, indent=2) + "\n"),
                          ("report.md", output["report"])]:
        destination = args.output / name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(destination)
    print(json.dumps({
        "status": output["status"],
        "backend": args.backend,
        "output": str(args.output),
        "successful_backend_calls": output["successful_backend_calls"],
        "stats": output.get("stats", {}),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
