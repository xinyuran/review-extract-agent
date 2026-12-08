"""Evaluation and ablation benchmark suite for Grounded Review Analysis."""
from .agreement import compute_silver_gold_agreement, sample_for_human_annotation, score_review_hardness
from .metrics import (
    compute_evidence_overlap_metrics,
    compute_fact_metrics,
    compute_grounding_rate,
    compute_numerical_accuracy,
    compute_review_level_metrics,
    summarize_cost_and_latency,
)
from .pricing import DEFAULT_MODEL_PRICING_CNY, estimate_tiered_cost, resolve_model_pricing

__all__ = [
    "DEFAULT_MODEL_PRICING_CNY",
    "compute_evidence_overlap_metrics",
    "compute_fact_metrics",
    "compute_grounding_rate",
    "compute_numerical_accuracy",
    "compute_review_level_metrics",
    "compute_silver_gold_agreement",
    "estimate_tiered_cost",
    "resolve_model_pricing",
    "sample_for_human_annotation",
    "score_review_hardness",
    "summarize_cost_and_latency",
]
