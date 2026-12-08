"""Orchestrate three-way ablation benchmark and render Markdown + JSON reports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from ..comparison.analytics import compare_products
from ..comparison.contracts import review_key, validate_facts, validate_reviews
from .baselines import run_direct_long_context, run_grounded_agent, run_single_pass_pipeline
from .metrics import (
    compute_evidence_overlap_metrics,
    compute_fact_metrics,
    compute_grounding_rate,
    compute_numerical_accuracy,
    compute_review_level_metrics,
    summarize_cost_and_latency,
)


def load_subset_keys(subset_path: Path) -> Set[str]:
    """Load review_key set from a JSON dict (e.g. human_gold_facts.json), JSON list, or line-delimited text file."""
    text = subset_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return set()
    if subset_path.suffix.lower() != ".json":
        return {line.strip() for line in text.splitlines() if line.strip()}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {line.strip() for line in text.splitlines() if line.strip()}

    if isinstance(parsed, dict):
        return {str(k) for k in parsed.keys()}
    if isinstance(parsed, list):
        keys: Set[str] = set()
        for item in parsed:
            if isinstance(item, str) and item.strip():
                keys.add(item.strip())
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                keys.add(json.dumps([str(item[0]), str(item[1])], ensure_ascii=False))
            elif isinstance(item, dict) and "product_id" in item and "review_id" in item:
                keys.add(review_key(item))
        return keys
    raise ValueError(f"不支持的子集文件格式: {subset_path}")


def evaluate_subset_predictions(
    rows: List[dict],
    gold_facts_by_key: Dict[str, List[dict]],
    run_output: Dict[str, Any],
    subset_keys: Iterable[str],
) -> Dict[str, Any]:
    """Evaluate predictions strictly on a review_key subset (e.g. human-verified hard subset)."""
    key_set = set(subset_keys)
    sub_rows = [row for row in rows if review_key(row) in key_set]
    matched_keys = {review_key(row) for row in sub_rows}
    sub_gold = {k: gold_facts_by_key[k] for k in matched_keys if k in gold_facts_by_key}
    pred_by_key = run_output.get("pred_by_key", {})
    sub_pred = {k: pred_by_key.get(k, []) for k in matched_keys}
    raw_source = run_output.get("raw_pred_by_key", pred_by_key)
    sub_raw = {k: raw_source.get(k, []) for k in matched_keys}

    fact_m = compute_fact_metrics(sub_gold, sub_pred)
    overlap_m = compute_evidence_overlap_metrics(sub_gold, sub_pred)
    review_m = compute_review_level_metrics(sub_gold, sub_pred)
    ground_m = compute_grounding_rate(sub_rows, sub_raw)
    return {
        "mode": run_output["mode"],
        "subset_review_count": len(sub_rows),
        "fact_metrics": {k: v for k, v in fact_m.items() if k != "error_cases"},
        "evidence_overlap_metrics": {k: v for k, v in overlap_m.items() if k != "error_cases"},
        "review_level_metrics": review_m,
        "grounding": ground_m,
    }


def render_subset_markdown(
    subset_results: List[Dict[str, Any]],
    dataset_name: str,
    subset_count: int,
    label: str = "人工复核高难子集",
) -> str:
    lines = [
        f"## {label}独立评测（{subset_count} 条）",
        "",
        f"- 来源评测集：`{dataset_name}`（仅统计 `{label}` 命中的 {subset_count} 条样本）",
        "",
        "| 方案 | Review-Level F1 | Evidence F1 | Span-IoU F1 | 漏抽率 | 原文定位率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in subset_results:
        fm = r["fact_metrics"]
        om = r.get("evidence_overlap_metrics", fm)
        rm = r.get("review_level_metrics", fm)
        gm = r["grounding"]
        lines.append(
            f"| `{r['mode']}` | {rm['f1']:.1%} | {om['f1']:.1%} | {fm['f1']:.1%} | "
            f"{fm['missed_fact_rate']:.1%} | {gm['grounding_rate']:.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_predictions(
    rows: List[dict],
    gold_facts_by_key: Dict[str, List[dict]],
    gold_groups: List[dict],
    run_output: Dict[str, Any],
) -> Dict[str, Any]:
    pred_by_key = run_output.get("pred_by_key", {})
    fact_m = compute_fact_metrics(gold_facts_by_key, pred_by_key)
    overlap_m = compute_evidence_overlap_metrics(gold_facts_by_key, pred_by_key)
    review_m = compute_review_level_metrics(gold_facts_by_key, pred_by_key)
    ground_source = run_output.get("raw_pred_by_key", pred_by_key)
    ground_m = compute_grounding_rate(rows, ground_source)
    num_m = compute_numerical_accuracy(gold_groups, run_output.get("groups", []))
    perf_m = summarize_cost_and_latency(
        run_output.get("latencies_ms", []),
        prompt_tokens=run_output.get("prompt_tokens", 0),
        completion_tokens=run_output.get("completion_tokens", 0),
        usage_by_model=run_output.get("usage_by_model"),
    )
    return {
        "mode": run_output["mode"],
        "fact_metrics": {k: v for k, v in fact_m.items() if k != "error_cases"},
        "evidence_overlap_metrics": {k: v for k, v in overlap_m.items() if k != "error_cases"},
        "review_level_metrics": review_m,
        "grounding": ground_m,
        "numerical": {k: v for k, v in num_m.items() if k != "mismatches"},
        "performance": perf_m,
        "engine_stats": run_output.get("stats", {}),
        "error_cases": fact_m["error_cases"][:20],
        "numerical_mismatches": num_m["mismatches"][:20],
    }


def render_ablation_markdown(results: List[Dict[str, Any]], dataset_name: str, review_count: int) -> str:
    lines = [
        "# 消融评测报告（Ablation Benchmark）",
        "",
        f"- 评测集：`{dataset_name}`（{review_count} 条真实评论）",
        "",
        "| 方案 | Review-Level F1 | Evidence F1 | Span-IoU F1 | 漏抽率 | 原文定位率 | 数字零幻觉率 | P95 延迟 (ms) | 总 Token | 估算成本 (元) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        fm = r["fact_metrics"]
        om = r.get("evidence_overlap_metrics", fm)
        rm = r.get("review_level_metrics", fm)
        gm = r["grounding"]
        nm = r["numerical"]
        pm = r["performance"]
        lines.append(
            f"| `{r['mode']}` | {rm['f1']:.1%} | {om['f1']:.1%} | {fm['f1']:.1%} | "
            f"{fm['missed_fact_rate']:.1%} | {gm['grounding_rate']:.1%} | {nm['numerical_accuracy']:.1%} | "
            f"{pm['p95_ms']:.1f} | {pm['total_tokens']} | {pm['estimated_cost_cny']:.4f} |"
        )
    lines.append("")
    for r in results:
        if r.get("engine_stats"):
            st = r["engine_stats"]
            route_info = ""
            if st.get("fast_routed_count") or st.get("escalated_count"):
                route_info = (
                    f"，路由分布 Fast={st.get('fast_routed_count', 0)} / "
                    f"Strong={st.get('strong_routed_count', 0)}（失败升级 {st.get('escalated_count', 0)}）"
                )
            lines.append(
                f"- `{r['mode']}` 工程统计：自修复成功 {st.get('repair_successes', 0)}/{st.get('repair_attempts', 0)}，"
                f"缓存命中 {st.get('cache_hits', 0)}，最终待复核/排除 {st.get('excluded_count', 0)}{route_info}"
            )
        cbm = (r.get("performance") or {}).get("cost_by_model")
        if cbm:
            breakdown = ", ".join(f"{m}: ¥{c:.4f}" for m, c in cbm.items())
            lines.append(f"- `{r['mode']}` 分模型成本：{breakdown}")
    lines.append("")
    return "\n".join(lines)


def run_ablation_suite(
    reviews_path: Path,
    gold_path: Path,
    question_spec: Dict[str, Any],
    output_dir: Path,
    modes: List[str],
    backend,
    *,
    route_thresholds: List[float] | None = None,
    subset_keys: Optional[Iterable[str]] = None,
    subset_label: str = "人工复核高难子集",
) -> Dict[str, Any]:
    rows = validate_reviews([
        json.loads(line)
        for line in reviews_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ])
    raw_gold = json.loads(gold_path.read_text(encoding="utf-8-sig"))
    aspects = question_spec["aspects"]
    product_ids = question_spec["product_ids"]
    question = question_spec["question"]

    gold_results = {}
    gold_facts_by_key: Dict[str, List[dict]] = {}
    for row in rows:
        if row["product_id"] not in product_ids:
            continue
        k = review_key(row)
        validated = validate_facts(row, raw_gold[k], allowed_aspects=aspects)
        gold_facts_by_key[k] = validated
        gold_results[k] = {"status": "ok", "facts": validated}

    gold_plan = {"status": "ready", "product_ids": product_ids, "aspects": aspects, "focus": "overview"}
    gold_groups = compare_products(
        rows,
        gold_results,
        gold_plan,
        allowed_aspects=aspects,
        allow_single_product=len(product_ids) == 1,
    )["groups"]

    output_dir.mkdir(parents=True, exist_ok=True)
    evaluated: List[Dict[str, Any]] = []
    subset_evaluated: List[Dict[str, Any]] = []
    subset_key_set = set(subset_keys) if subset_keys is not None else None

    def _record(out: Dict[str, Any]) -> None:
        evaluated.append(evaluate_predictions(rows, gold_facts_by_key, gold_groups, out))
        if subset_key_set is not None:
            subset_evaluated.append(evaluate_subset_predictions(rows, gold_facts_by_key, out, subset_key_set))

    if "direct" in modes:
        out = run_direct_long_context(rows, question, aspects, backend.service)
        _record(out)
    if "single_pass" in modes:
        out = run_single_pass_pipeline(rows, product_ids, aspects, backend)
        _record(out)
    if "ours" in modes:
        out = run_grounded_agent(
            rows, question, product_ids, aspects, backend, output_dir / "runs", f"eval-{question_spec['id']}"
        )
        _record(out)
    if "cascade" in modes:
        thresholds = route_thresholds or [0.5]
        for th in thresholds:
            th_tag = str(th).replace(".", "_")
            out = run_grounded_agent(
                rows,
                question,
                product_ids,
                aspects,
                backend,
                output_dir / "runs",
                f"eval-{question_spec['id']}-cascade-{th_tag}",
                enable_cascade=True,
                route_threshold=th,
            )
            _record(out)

    report_md = render_ablation_markdown(evaluated, reviews_path.name, len(rows))
    if subset_key_set is not None and subset_evaluated:
        subset_count = subset_evaluated[0]["subset_review_count"]
        report_md = report_md + "\n" + render_subset_markdown(
            subset_evaluated, reviews_path.name, subset_count, label=subset_label
        )
        (output_dir / "subset_metrics.json").write_text(
            json.dumps(subset_evaluated, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (output_dir / "ablation_report.md").write_text(report_md, encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(evaluated, ensure_ascii=False, indent=2), encoding="utf-8")
    result: Dict[str, Any] = {"results": evaluated, "report_md": report_md}
    if subset_key_set is not None:
        result["subset_results"] = subset_evaluated
    return result
