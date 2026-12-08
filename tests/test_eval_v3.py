"""Unit tests for v3 Phase 1: tiered pricing, multi-granularity metrics, and silver/gold agreement."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

from extract_agent.comparison.contracts import review_key
from extract_agent.eval.agreement import (
    compute_silver_gold_agreement,
    finalize_human_annotations,
    sample_for_human_annotation,
    score_review_hardness,
)
from extract_agent.eval.baselines import _extract_usage_by_model
from extract_agent.eval.metrics import (
    compute_evidence_overlap_metrics,
    summarize_cost_and_latency,
)
from extract_agent.eval.pricing import (
    estimate_tiered_cost,
    load_pricing_overrides,
    resolve_model_pricing,
)
from extract_agent.eval.runner import (
    evaluate_predictions,
    evaluate_subset_predictions,
    load_subset_keys,
    render_ablation_markdown,
    render_subset_markdown,
)


def test_resolve_model_pricing_exact_prefix_and_override():
    assert resolve_model_pricing("qwen-plus") == (0.0008, 0.0020)
    assert resolve_model_pricing("qwen4-max") == (0.0025, 0.0100)
    assert resolve_model_pricing("qwen-plus-2026-01-01") == (0.0008, 0.0020)
    assert resolve_model_pricing("dashscope/qwen-flash") == (0.0002, 0.0008)
    assert resolve_model_pricing("synthetic-fixture") == (0.0, 0.0)

    with tempfile.TemporaryDirectory() as tmp:
        override_file = Path(tmp) / "pricing.json"
        override_file.write_text(json.dumps({"qwen4-max": {"input": 0.003, "output": 0.012}}), encoding="utf-8")
        overrides = load_pricing_overrides(override_file)
    assert resolve_model_pricing("qwen4-max", pricing=overrides) == (0.003, 0.012)


def test_estimate_tiered_cost_and_summarize_backward_compatible():
    usage_by_model = {
        "qwen-plus": {"prompt_tokens": 10000, "completion_tokens": 2000},
        "qwen4-max": {"prompt_tokens": 2000, "completion_tokens": 1000},
    }
    tiered = estimate_tiered_cost(usage_by_model)
    # qwen-plus: 10*0.0008 + 2*0.002 = 0.008 + 0.004 = 0.012
    # qwen4-max: 2*0.0025 + 1*0.010 = 0.005 + 0.010 = 0.015
    assert tiered["total_tokens"] == 15000
    assert tiered["estimated_cost_cny"] == 0.027
    assert tiered["cost_by_model"]["qwen-plus"] == 0.012
    assert tiered["cost_by_model"]["qwen4-max"] == 0.015

    perf = summarize_cost_and_latency([100.0, 300.0, 200.0], usage_by_model=usage_by_model)
    assert perf["estimated_cost_cny"] == 0.027
    assert perf["p50_ms"] == 200.0
    assert "cost_by_model" in perf

    # Legacy single-rate call still works unchanged
    legacy = summarize_cost_and_latency([50.0], prompt_tokens=1000, completion_tokens=1000)
    assert legacy["estimated_cost_cny"] == 0.008
    assert "cost_by_model" not in legacy


def test_extract_usage_by_model_and_runner_markdown():
    trace = [
        {"operation": "extract", "model": "qwen-plus", "usage": {"prompt_tokens": 500, "completion_tokens": 100}},
        {"operation": "repair", "model": "qwen4-max", "usage": {"prompt_tokens": 600, "completion_tokens": 150}},
        {"operation": "extract", "cache_hit": True},
    ]
    agg = _extract_usage_by_model(trace)
    assert agg["qwen-plus"] == {"prompt_tokens": 500, "completion_tokens": 100}
    assert agg["qwen4-max"] == {"prompt_tokens": 600, "completion_tokens": 150}

    rows = [
        {"product_id": "A", "review_id": "1", "source": "s", "text": "充电很快但是续航一般"},
    ]
    k = review_key(rows[0])
    gold = {
        k: [{
            "aspect": "充电", "polarity": "positive", "target": "reviewed_product",
            "opinion": "充电很快", "condition": "", "quote": "充电很快", "start": 0, "end": 4,
        }],
    }
    pred = {
        k: [{
            "aspect": "充电", "polarity": "positive", "target": "reviewed_product",
            "opinion": "充电很快", "condition": "", "quote": "充电很快但是续航一般", "start": 0, "end": 10,
        }],
    }
    # Span-IoU = 4/10 = 0.4 (<0.5), Evidence-Overlap (>=0.3) matches!
    overlap = compute_evidence_overlap_metrics(gold, pred, overlap_threshold=0.3)
    assert overlap["f1"] == 1.0

    gold_groups = [{"product_id": "A", "aspect": "充电", "mention_reviews": 1, "negative_reviews": 0, "positive_reviews": 1}]
    ev = evaluate_predictions(
        rows,
        gold,
        gold_groups,
        {
            "mode": "grounded_agent_v2",
            "groups": gold_groups,
            "pred_by_key": pred,
            "latencies_ms": [120.0],
            "usage_by_model": agg,
        },
    )
    assert ev["review_level_metrics"]["f1"] == 1.0
    assert ev["evidence_overlap_metrics"]["f1"] == 1.0
    assert ev["fact_metrics"]["f1"] == 0.0
    md = render_ablation_markdown([ev], "demo.jsonl", 1)
    assert "Review-Level F1" in md
    assert "分模型成本" in md


def test_human_annotation_sampling_and_silver_gold_agreement():
    rows = [
        {"product_id": "B1", "review_id": "1", "source": "jd", "text": "很好用"},
        {"product_id": "B1", "review_id": "2", "source": "jd", "text": "质地清爽但是控油一般，如果夏天涂容易脱妆，对比上一代配方真行呵呵" + "很长" * 45},
        {"product_id": "B2", "review_id": "1", "source": "jd", "text": "不刺激"},
        {"product_id": "B2", "review_id": "2", "source": "jd", "text": "虽然不卡粉不过下午暗沉明显，比旧款略差"},
    ]
    score, tags = score_review_hardness(rows[1]["text"])
    assert score >= 5.0
    assert "contrast" in tags and "condition" in tags and "sarcasm" in tags

    sampled = sample_for_human_annotation(rows, target_size=2, hard_ratio=1.0)
    assert len(sampled) == 2
    assert {s["product_id"] for s in sampled} == {"B1", "B2"}
    # Hardest review from each product should be selected first
    assert {s["review_id"] for s in sampled} == {"2"}

    k1 = review_key(rows[0])
    k2 = review_key(rows[3])
    silver = {
        k1: {"facts": []},
        k2: {"facts": [{"aspect": "妆效", "polarity": "negative", "target": "reviewed_product",
                        "opinion": "暗沉明显", "condition": "下午", "quote": "不过下午暗沉明显"}]},
    }
    human_gold = {
        k1: {"facts": []},
        k2: {"facts": [{"aspect": "妆效", "polarity": "negative", "target": "reviewed_product",
                        "opinion": "暗沉明显", "condition": "下午", "quote": "不过下午暗沉明显"}]},
    }
    agr = compute_silver_gold_agreement(rows, silver, human_gold, allowed_aspects=["妆效"])
    assert agr["evaluated_reviews"] == 2
    assert agr["exact_review_agreement_rate"] == 1.0
    assert agr["review_level"]["f1"] == 1.0
    assert agr["disagreement_count"] == 0

    prefilled = sample_for_human_annotation(rows, target_size=2, hard_ratio=1.0, prefill_silver=silver)
    b2_item = [item for item in prefilled if item["product_id"] == "B2"][0]
    assert len(b2_item["facts"]) == 1
    assert b2_item["facts"][0]["aspect"] == "妆效"
    finalized = finalize_human_annotations(rows, [b2_item], allowed_aspects=["妆效"])
    assert k2 in finalized and len(finalized[k2]["facts"]) == 1


def test_subset_slicing_and_markdown_rendering():
    rows = [
        {"product_id": "A", "review_id": "1", "source": "s", "text": "充电很快"},
        {"product_id": "A", "review_id": "2", "source": "s", "text": "续航一般但是充电很快"},
    ]
    k1 = review_key(rows[0])
    k2 = review_key(rows[1])
    gold = {
        k1: [{"aspect": "充电", "polarity": "positive", "target": "reviewed_product",
              "opinion": "充电很快", "condition": "", "quote": "充电很快", "start": 0, "end": 4}],
        k2: [{"aspect": "续航", "polarity": "negative", "target": "reviewed_product",
              "opinion": "续航一般", "condition": "", "quote": "续航一般", "start": 0, "end": 4}],
    }
    pred = {
        k1: gold[k1],
        k2: [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        dict_file = Path(tmp) / "human_gold.json"
        dict_file.write_text(json.dumps({k2: {"facts": []}}, ensure_ascii=False), encoding="utf-8")
        assert load_subset_keys(dict_file) == {k2}

        list_file = Path(tmp) / "ids.json"
        list_file.write_text(json.dumps([["A", "2"]], ensure_ascii=False), encoding="utf-8")
        assert load_subset_keys(list_file) == {k2}

        txt_file = Path(tmp) / "ids.txt"
        txt_file.write_text(f"{k2}\n", encoding="utf-8")
        assert load_subset_keys(txt_file) == {k2}

    sub = evaluate_subset_predictions(
        rows, gold, {"mode": "grounded_agent_v3_cascade(t=0.7)", "pred_by_key": pred}, {k2}
    )
    assert sub["subset_review_count"] == 1
    assert sub["review_level_metrics"]["f1"] == 0.0
    assert sub["fact_metrics"]["missed_fact_rate"] == 1.0

    empty_sub = evaluate_subset_predictions(
        rows, gold, {"mode": "grounded_agent_v3_cascade(t=0.7)", "pred_by_key": pred}, {"non-existent"}
    )
    assert empty_sub["subset_review_count"] == 0

    md = render_subset_markdown([sub], "demo.jsonl", 1, label="人工复核高难子集")
    assert "人工复核高难子集独立评测（1 条）" in md
    assert "grounded_agent_v3_cascade(t=0.7)" in md
