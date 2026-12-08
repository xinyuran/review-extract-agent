"""Quantitative metrics for fact extraction, grounding, numerical accuracy, and cost/latency."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ..comparison.contracts import review_key
from .pricing import estimate_tiered_cost


def _span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    if union <= 0:
        return 0.0
    return inter / union


def _text_overlap_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return min(len(a), len(b)) / max(len(a), len(b))
    set_a, set_b = set(a), set(b)
    return len(set_a & set_b) / len(set_a | set_b)


def _fact_similarity(gold: dict, pred: dict) -> float:
    if ("start" in gold and "end" in gold and "start" in pred and "end" in pred
            and isinstance(gold["start"], int) and isinstance(pred["start"], int)):
        return _span_iou(gold["start"], gold["end"], pred["start"], pred["end"])
    return _text_overlap_ratio(str(gold.get("quote", "")), str(pred.get("quote", "")))


def compute_fact_metrics(
    gold_by_key: Dict[str, List[dict]],
    pred_by_key: Dict[str, List[dict]],
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute Fact Precision, Recall, F1, Missed-Fact Rate, and error cases."""
    tp = 0
    fp = 0
    fn = 0
    error_cases: List[Dict[str, Any]] = []

    all_keys = sorted(set(gold_by_key) | set(pred_by_key))
    for key in all_keys:
        golds = list(gold_by_key.get(key, []))
        preds = list(pred_by_key.get(key, []))
        matched_pred: set[int] = set()

        for g in golds:
            best_idx = -1
            best_score = -1.0
            for idx, p in enumerate(preds):
                if idx in matched_pred:
                    continue
                if (p.get("aspect") == g.get("aspect")
                        and p.get("polarity") == g.get("polarity")
                        and p.get("target", "reviewed_product") == g.get("target", "reviewed_product")):
                    sim = _fact_similarity(g, p)
                    if sim >= iou_threshold and sim > best_score:
                        best_score = sim
                        best_idx = idx
            if best_idx >= 0:
                matched_pred.add(best_idx)
                tp += 1
            else:
                fn += 1
                error_cases.append({"review_key": key, "error_type": "missed_fact", "gold": g})

        for idx, p in enumerate(preds):
            if idx not in matched_pred:
                fp += 1
                error_cases.append({"review_key": key, "error_type": "spurious_fact", "pred": p})

    precision = tp / (tp + fp) if (tp + fp) else (0.0 if fn > 0 else 1.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed_fact_rate": round(1.0 - recall, 4),
        "error_cases": error_cases,
    }


def compute_evidence_overlap_metrics(
    gold_by_key: Dict[str, List[dict]],
    pred_by_key: Dict[str, List[dict]],
    overlap_threshold: float = 0.3,
) -> Dict[str, Any]:
    """Compute Fact Precision/Recall/F1 using relaxed evidence-overlap matching (IoU/text overlap >= threshold)."""
    return compute_fact_metrics(gold_by_key, pred_by_key, iou_threshold=overlap_threshold)


def compute_review_level_metrics(
    gold_by_key: Dict[str, List[dict]],
    pred_by_key: Dict[str, List[dict]],
) -> Dict[str, Any]:
    """Compute review-level (review_key, aspect, polarity, target) set Precision/Recall/F1."""
    gold_set = {
        (k, f.get("aspect"), f.get("polarity"), f.get("target", "reviewed_product"))
        for k, fs in gold_by_key.items()
        for f in fs
    }
    pred_set = {
        (k, f.get("aspect"), f.get("polarity"), f.get("target", "reviewed_product"))
        for k, fs in pred_by_key.items()
        for f in fs
    }
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else (0.0 if fn > 0 else 1.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_grounding_rate(
    rows: List[dict],
    pred_by_key: Dict[str, List[dict]],
) -> Dict[str, Any]:
    """Measure verbatim unique quote grounding rate across predicted facts."""
    by_key = {review_key(r): r for r in rows}
    total = 0
    grounded = 0
    for key, facts in pred_by_key.items():
        text = by_key.get(key, {}).get("text", "")
        for item in facts:
            total += 1
            quote = str(item.get("quote", ""))
            opinion = str(item.get("opinion", ""))
            condition = str(item.get("condition", ""))
            if not quote.strip() or not text:
                continue
            pos = text.find(quote)
            unique = pos >= 0 and text.find(quote, pos + 1) < 0
            opinion_ok = bool(opinion.strip()) and opinion in quote
            cond_ok = (not condition) or (condition in quote)
            if unique and opinion_ok and cond_ok:
                grounded += 1
    rate = grounded / total if total else 1.0
    return {"total_facts": total, "grounded_facts": grounded, "grounding_rate": round(rate, 4)}


def compute_numerical_accuracy(
    gold_groups: List[dict],
    pred_groups: List[dict],
) -> Dict[str, Any]:
    """Compare reported mention/negative/positive counts per (product_id, aspect) against Gold."""
    gold_map = {(g["product_id"], g["aspect"]): g for g in gold_groups}
    pred_map = {(g["product_id"], g["aspect"]): g for g in pred_groups}
    fields = ("mention_reviews", "negative_reviews", "positive_reviews")

    total_cells = 0
    exact_cells = 0
    abs_errors: List[int] = []
    mismatches: List[dict] = []

    for pair, g in gold_map.items():
        p = pred_map.get(pair)
        for field in fields:
            total_cells += 1
            g_val = int(g.get(field, 0))
            p_val = int(p.get(field, -1)) if p is not None and p.get(field) is not None else -1
            if p_val == g_val:
                exact_cells += 1
                abs_errors.append(0)
            else:
                abs_errors.append(abs(g_val - max(0, p_val)))
                mismatches.append({
                    "product_id": pair[0],
                    "aspect": pair[1],
                    "field": field,
                    "gold": g_val,
                    "pred": p_val,
                })

    exact_rate = exact_cells / total_cells if total_cells else 1.0
    mae = sum(abs_errors) / len(abs_errors) if abs_errors else 0.0
    return {
        "total_cells": total_cells,
        "exact_cells": exact_cells,
        "numerical_accuracy": round(exact_rate, 4),
        "hallucination_cells": total_cells - exact_cells,
        "mean_abs_error": round(mae, 3),
        "mismatches": mismatches,
    }


def summarize_cost_and_latency(
    latencies_ms: Iterable[float],
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    price_per_1k_in: float = 0.002,
    price_per_1k_out: float = 0.006,
    usage_by_model: Optional[Mapping[str, Mapping[str, int]]] = None,
    pricing: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    vals = sorted(float(x) for x in latencies_ms)
    if not vals:
        p50 = p95 = total_ms = 0.0
    else:
        total_ms = sum(vals)
        p50 = vals[min(len(vals) - 1, math.floor(0.50 * (len(vals) - 1)))]
        p95 = vals[min(len(vals) - 1, math.ceil(0.95 * (len(vals) - 1)))]

    if usage_by_model:
        tiered = estimate_tiered_cost(
            usage_by_model,
            pricing=pricing,
            fallback=(price_per_1k_in, price_per_1k_out),
        )
        return {
            "total_ms": round(total_ms, 2),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "prompt_tokens": tiered["prompt_tokens"],
            "completion_tokens": tiered["completion_tokens"],
            "total_tokens": tiered["total_tokens"],
            "estimated_cost_cny": tiered["estimated_cost_cny"],
            "cost_by_model": tiered["cost_by_model"],
            "tokens_by_model": tiered["tokens_by_model"],
        }

    cost = (prompt_tokens / 1000.0) * price_per_1k_in + (completion_tokens / 1000.0) * price_per_1k_out
    return {
        "total_ms": round(total_ms, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_cny": round(cost, 4),
    }
