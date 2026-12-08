"""Human Gold stratified sampling and Silver-vs-Human-Gold agreement analysis.

CLI usage:
  1) Export a stratified hard-case subset for human annotation:
     python -m extract_agent.eval.agreement sample \
       --reviews <reviews.jsonl> --output <human_todo.json> --target-size 60

  2) Measure agreement between Silver (strong LLM) and Human Gold annotations:
     python -m extract_agent.eval.agreement compare \
       --reviews <reviews.jsonl> --silver <silver_facts.json> \
       --human-gold <human_gold_facts.json> --aspects 充电 续航 --output <agreement.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..comparison.contracts import review_key, validate_facts, validate_reviews
from .metrics import (
    compute_evidence_overlap_metrics,
    compute_fact_metrics,
    compute_review_level_metrics,
)

_CONTRAST_MARKERS = ("但是", "不过", "然而", "虽然", "虽说", "可惜", "只是", "反而", "就是")
_CONDITION_MARKERS = ("如果", "只要", "开启", "关闭", "一旦", "前提", "除非", "配合", "当")
_COMPARISON_MARKERS = ("旧款", "上一代", "老款", "对比", "比", "不如", "换了", "以前")
_SARCASM_MARKERS = ("呵呵", "真行", "也就那样", "智商税", "绝了", "无语", "劝退", "服了")


def score_review_hardness(text: str) -> Tuple[float, List[str]]:
    """Deterministic complexity score used to stratify hard cases for human annotation."""
    score = 0.0
    tags: List[str] = []
    if len(text) >= 120:
        score += 2.0
        tags.append("long_text")
    elif len(text) >= 60:
        score += 1.0
        tags.append("medium_text")
    if any(m in text for m in _CONTRAST_MARKERS):
        score += 1.5
        tags.append("contrast")
    if any(m in text for m in _CONDITION_MARKERS):
        score += 1.5
        tags.append("condition")
    if any(m in text for m in _COMPARISON_MARKERS):
        score += 1.5
        tags.append("comparison")
    if any(m in text for m in _SARCASM_MARKERS):
        score += 2.0
        tags.append("sarcasm")
    return round(score, 2), tags


def sample_for_human_annotation(
    rows: List[dict],
    target_size: int = 60,
    hard_ratio: float = 0.7,
    prefill_silver: Optional[Dict[str, dict]] = None,
) -> List[dict]:
    """Deterministically select a product-balanced, hardness-stratified subset for human gold labeling."""
    if target_size <= 0 or not rows:
        return []
    by_product: Dict[str, List[dict]] = {}
    for row in rows:
        by_product.setdefault(row["product_id"], []).append(row)

    product_ids = sorted(by_product)
    per_product_quota = max(1, target_size // len(product_ids))
    remainder = max(0, target_size - per_product_quota * len(product_ids))

    selected: List[dict] = []
    fact_fields = ("aspect", "polarity", "target", "opinion", "condition", "quote")
    for idx, pid in enumerate(product_ids):
        quota = per_product_quota + (1 if idx < remainder else 0)
        group = by_product[pid]
        scored = []
        for row in group:
            s, tags = score_review_hardness(row["text"])
            scored.append((s, review_key(row), tags, row))
        # Sort descending by hardness, deterministic tie-break by review_key
        scored.sort(key=lambda item: (-item[0], item[1]))

        hard_quota = min(len(scored), int(round(quota * hard_ratio)))
        hard_part = scored[:hard_quota]
        rest = scored[hard_quota:]
        easy_quota = min(len(rest), max(0, quota - len(hard_part)))
        if easy_quota > 0 and rest:
            step = len(rest) / easy_quota
            easy_part = [rest[int(i * step)] for i in range(easy_quota)]
        else:
            easy_part = []

        for s, key, tags, row in hard_part + easy_part:
            prefilled_facts: List[dict] = []
            if prefill_silver and key in prefill_silver:
                raw_entry = prefill_silver[key] or {}
                raw_list = raw_entry.get("facts", []) if isinstance(raw_entry, dict) else []
                prefilled_facts = [
                    {f: str(item.get(f, "")) for f in fact_fields}
                    for item in raw_list
                    if isinstance(item, dict)
                ]
            selected.append({
                "review_key": key,
                "product_id": row["product_id"],
                "review_id": row["review_id"],
                "source": row["source"],
                "text": row["text"],
                "hardness_score": s,
                "hardness_tags": tags,
                "facts": prefilled_facts,
            })
    return selected[:target_size]


def finalize_human_annotations(
    rows: List[dict],
    annotated_items: List[dict],
    allowed_aspects: Optional[Iterable[str]] = None,
) -> Dict[str, dict]:
    """Validate reviewed human_todo.json items against source text and convert to {review_key: {facts}}."""
    by_key = {review_key(r): r for r in rows}
    fact_fields = ("aspect", "polarity", "target", "opinion", "condition", "quote")
    result: Dict[str, dict] = {}
    for item in annotated_items:
        key = item.get("review_key") or review_key(item)
        if key not in by_key:
            raise ValueError(f"未在原始评论集中找到样本: {key}")
        clean_facts = [
            {f: str(fc.get(f, "")) for f in fact_fields}
            for fc in (item.get("facts") or [])
        ]
        # Run strict contract validation to catch any quote/opinion/condition typo immediately
        validate_facts(by_key[key], {"facts": clean_facts}, allowed_aspects=allowed_aspects)
        result[key] = {"facts": clean_facts}
    return result


def compute_silver_gold_agreement(
    rows: List[dict],
    silver_raw: Dict[str, dict],
    human_gold_raw: Dict[str, dict],
    allowed_aspects: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Compute multi-granularity agreement between strong-LLM silver and human gold annotations."""
    by_key = {review_key(r): r for r in rows}
    overlap_keys = sorted(set(silver_raw) & set(human_gold_raw) & set(by_key))

    gold_by_key: Dict[str, List[dict]] = {}
    silver_by_key: Dict[str, List[dict]] = {}
    disagreements: List[Dict[str, Any]] = []

    for k in overlap_keys:
        row = by_key[k]
        gold_facts = validate_facts(row, human_gold_raw[k], allowed_aspects=allowed_aspects)
        silver_facts = validate_facts(row, silver_raw[k], allowed_aspects=allowed_aspects)
        gold_by_key[k] = gold_facts
        silver_by_key[k] = silver_facts

        g_tuples = {(f["aspect"], f["polarity"], f["target"]) for f in gold_facts}
        s_tuples = {(f["aspect"], f["polarity"], f["target"]) for f in silver_facts}
        if g_tuples != s_tuples:
            disagreements.append({
                "review_key": k,
                "text": row["text"],
                "human_only": sorted(list(g_tuples - s_tuples)),
                "silver_only": sorted(list(s_tuples - g_tuples)),
            })

    review_m = compute_review_level_metrics(gold_by_key, silver_by_key)
    overlap_m = compute_evidence_overlap_metrics(gold_by_key, silver_by_key)
    span_m = compute_fact_metrics(gold_by_key, silver_by_key, iou_threshold=0.5)

    exact_review_agree = len(overlap_keys) - len(disagreements)
    exact_review_rate = round(exact_review_agree / len(overlap_keys), 4) if overlap_keys else 1.0

    return {
        "evaluated_reviews": len(overlap_keys),
        "exact_review_agreement_rate": exact_review_rate,
        "review_level": review_m,
        "evidence_overlap": {k: v for k, v in overlap_m.items() if k != "error_cases"},
        "span_iou_0_5": {k: v for k, v in span_m.items() if k != "error_cases"},
        "disagreement_count": len(disagreements),
        "disagreements": disagreements[:30],
    }


def _load_jsonl(path: Path) -> List[dict]:
    return validate_reviews([
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="人工金标分层抽样与银标/金标一致率评测")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sample = sub.add_parser("sample", help="按商品与复杂度分层抽样，导出人工精标模板")
    p_sample.add_argument("--reviews", required=True, type=Path)
    p_sample.add_argument("--output", required=True, type=Path)
    p_sample.add_argument("--target-size", type=int, default=60)
    p_sample.add_argument("--hard-ratio", type=float, default=0.7)
    p_sample.add_argument("--prefill-silver", type=Path, default=None, help="可选：预填已有强模型银标 JSON，方便直接审核校对")

    p_fin = sub.add_parser("finalize", help="校验审核后的 human_todo.json 并导出标准 human_gold_facts.json")
    p_fin.add_argument("--reviews", required=True, type=Path)
    p_fin.add_argument("--todo", required=True, type=Path)
    p_fin.add_argument("--aspects", nargs="*", default=None)
    p_fin.add_argument("--output", required=True, type=Path)

    p_cmp = sub.add_parser("compare", help="计算强模型银标与人工金标一致率")
    p_cmp.add_argument("--reviews", required=True, type=Path)
    p_cmp.add_argument("--silver", required=True, type=Path)
    p_cmp.add_argument("--human-gold", required=True, type=Path)
    p_cmp.add_argument("--aspects", nargs="*", default=None)
    p_cmp.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()
    rows = _load_jsonl(args.reviews)

    if args.cmd == "sample":
        prefill = (
            json.loads(args.prefill_silver.read_text(encoding="utf-8-sig"))
            if args.prefill_silver is not None
            else None
        )
        sampled = sample_for_human_annotation(
            rows,
            target_size=args.target_size,
            hard_ratio=args.hard_ratio,
            prefill_silver=prefill,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(sampled, ensure_ascii=False, indent=2), encoding="utf-8")
        prefilled_cnt = sum(1 for item in sampled if item["facts"])
        print(f"已导出 {len(sampled)} 条分层抽样样本至 {args.output}（其中 {prefilled_cnt} 条已预填银标 facts）")
    elif args.cmd == "finalize":
        todo_items = json.loads(args.todo.read_text(encoding="utf-8-sig"))
        finalized = finalize_human_annotations(rows, todo_items, allowed_aspects=args.aspects)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(finalized, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"校验通过！已导出 {len(finalized)} 条人工金标至 {args.output}")
    else:
        silver = json.loads(args.silver.read_text(encoding="utf-8-sig"))
        human_gold = json.loads(args.human_gold.read_text(encoding="utf-8-sig"))
        report = compute_silver_gold_agreement(rows, silver, human_gold, allowed_aspects=args.aspects)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "disagreements"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
