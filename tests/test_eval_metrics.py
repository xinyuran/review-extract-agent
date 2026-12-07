"""Unit tests for P2 evaluation metrics and ablation report rendering."""
from __future__ import annotations

from extract_agent.comparison.contracts import review_key
from extract_agent.eval.metrics import (
    compute_fact_metrics,
    compute_grounding_rate,
    compute_numerical_accuracy,
    summarize_cost_and_latency,
)
from extract_agent.eval.runner import render_ablation_markdown


def test_fact_metrics_precision_recall_f1():
    gold = {
        '["A", "1"]': [
            {"aspect": "续航", "polarity": "negative", "target": "reviewed_product", "start": 0, "end": 10, "quote": "开启监测后掉电很快"},
            {"aspect": "充电", "polarity": "positive", "target": "reviewed_product", "start": 11, "end": 18, "quote": "磁吸充电很快"},
        ]
    }
    pred = {
        '["A", "1"]': [
            {"aspect": "续航", "polarity": "negative", "target": "reviewed_product", "start": 0, "end": 9, "quote": "开启监测后掉电很"},
            {"aspect": "屏幕外观", "polarity": "positive", "target": "reviewed_product", "start": 19, "end": 23, "quote": "外观好看"},
        ]
    }
    res = compute_fact_metrics(gold, pred, iou_threshold=0.5)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["precision"] == 0.5
    assert res["recall"] == 0.5
    assert res["f1"] == 0.5
    assert res["missed_fact_rate"] == 0.5
    assert len(res["error_cases"]) == 2


def test_grounding_rate_detects_hallucinated_and_ambiguous_quotes():
    rows = [
        {"product_id": "A", "review_id": "1", "source": "s1", "text": "续航一般，充电很快，充电很快真的赞。"},
    ]
    key = review_key(rows[0])
    pred = {
        key: [
            # Valid unique quote
            {"quote": "续航一般", "opinion": "一般", "condition": ""},
            # Ambiguous quote ("充电很快" appears twice)
            {"quote": "充电很快", "opinion": "很快", "condition": ""},
            # Fabricated quote
            {"quote": "屏幕很大", "opinion": "很大", "condition": ""},
        ]
    }
    res = compute_grounding_rate(rows, pred)
    assert res["total_facts"] == 3
    assert res["grounded_facts"] == 1
    assert abs(res["grounding_rate"] - 0.3333) < 1e-3


def test_numerical_accuracy_detects_count_hallucinations():
    gold = [
        {"product_id": "A", "aspect": "续航", "mention_reviews": 10, "negative_reviews": 6, "positive_reviews": 4},
    ]
    pred = [
        {"product_id": "A", "aspect": "续航", "mention_reviews": 10, "negative_reviews": 8, "positive_reviews": 4},
    ]
    res = compute_numerical_accuracy(gold, pred)
    assert res["total_cells"] == 3
    assert res["exact_cells"] == 2
    assert res["hallucination_cells"] == 1
    assert len(res["mismatches"]) == 1
    assert res["mismatches"][0]["field"] == "negative_reviews"


def test_cost_latency_and_markdown_rendering():
    perf = summarize_cost_and_latency([100, 200, 300, 1000], prompt_tokens=1000, completion_tokens=500)
    assert perf["p95_ms"] == 1000.0
    assert perf["total_tokens"] == 1500
    assert perf["estimated_cost_cny"] == 0.005

    md = render_ablation_markdown(
        [{
            "mode": "grounded_agent_v2",
            "fact_metrics": {"precision": 0.9, "recall": 0.85, "f1": 0.8743, "missed_fact_rate": 0.15},
            "grounding": {"grounding_rate": 1.0},
            "numerical": {"numerical_accuracy": 1.0},
            "performance": perf,
            "engine_stats": {"repair_successes": 5, "repair_attempts": 6, "cache_hits": 12, "excluded_count": 1},
        }],
        "sampled_reviews_160.jsonl",
        160,
    )
    assert "grounded_agent_v2" in md
    assert "100.0%" in md
    assert "自修复成功 5/6" in md
