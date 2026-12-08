"""Per-model CNY pricing table and tiered cost estimation for multi-model ablation & cascade."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

# Standard unit: CNY per 1,000 tokens (input, output).
# Verified against Alibaba Cloud Bailian (DashScope) standard pay-as-you-go rates.
DEFAULT_MODEL_PRICING_CNY: Dict[str, Tuple[float, float]] = {
    "qwen-flash": (0.0002, 0.0008),
    "qwen3.7-flash": (0.0002, 0.0008),
    "qwen3.8-flash": (0.0002, 0.0008),
    "qwen-turbo": (0.0003, 0.0006),
    "qwen-plus": (0.0008, 0.0020),
    "qwen3.5-plus": (0.0008, 0.0020),
    "qwen4-plus": (0.0008, 0.0020),
    "qwen-max": (0.0025, 0.0100),
    "qwen4-max": (0.0025, 0.0100),
    "qwen-4": (0.0025, 0.0100),
    "deepseek-chat": (0.0020, 0.0080),
    "deepseek-reasoner": (0.0040, 0.0160),
    "synthetic-fixture": (0.0, 0.0),
    "local": (0.0, 0.0),
    "vllm": (0.0, 0.0),
}

DEFAULT_FALLBACK_RATE_CNY: Tuple[float, float] = (0.0020, 0.0060)


def load_pricing_overrides(path: Optional[Path]) -> Dict[str, Tuple[float, float]]:
    """Load optional JSON pricing overrides: {model: [in_per_1k, out_per_1k]} or {in, out}."""
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    overrides: Dict[str, Tuple[float, float]] = {}
    for model_name, spec in raw.items():
        if isinstance(spec, (list, tuple)) and len(spec) == 2:
            overrides[str(model_name).strip().lower()] = (float(spec[0]), float(spec[1]))
        elif isinstance(spec, dict):
            overrides[str(model_name).strip().lower()] = (
                float(spec.get("input", spec.get("in", 0.0))),
                float(spec.get("output", spec.get("out", 0.0))),
            )
    return overrides


def resolve_model_pricing(
    model_name: str,
    pricing: Optional[Mapping[str, Tuple[float, float]]] = None,
    fallback: Tuple[float, float] = DEFAULT_FALLBACK_RATE_CNY,
) -> Tuple[float, float]:
    """Resolve (price_per_1k_in, price_per_1k_out) using exact, prefix, then substring match."""
    table = dict(DEFAULT_MODEL_PRICING_CNY)
    if pricing:
        for k, v in pricing.items():
            table[str(k).strip().lower()] = (float(v[0]), float(v[1]))

    normalized = (model_name or "").strip().lower()
    if not normalized:
        return fallback
    if normalized in table:
        return table[normalized]

    # Longest prefix match first (e.g. "qwen-plus-2025-07-28" -> "qwen-plus")
    prefix_matches = [k for k in table if normalized.startswith(k)]
    if prefix_matches:
        return table[max(prefix_matches, key=len)]

    # Substring match fallback (e.g. "dashscope/qwen-flash" or "local/vllm-qwen")
    sub_matches = [k for k in table if k in normalized]
    if sub_matches:
        return table[max(sub_matches, key=len)]

    return fallback


def estimate_tiered_cost(
    usage_by_model: Mapping[str, Mapping[str, int]],
    pricing: Optional[Mapping[str, Tuple[float, float]]] = None,
    fallback: Tuple[float, float] = DEFAULT_FALLBACK_RATE_CNY,
) -> Dict[str, Any]:
    """Compute exact per-model and total CNY cost from {model: {prompt_tokens, completion_tokens}}."""
    total_prompt = 0
    total_completion = 0
    total_cost = 0.0
    cost_by_model: Dict[str, float] = {}
    tokens_by_model: Dict[str, Dict[str, int]] = {}

    for model_name in sorted(usage_by_model):
        u = usage_by_model[model_name] or {}
        p_tok = int(u.get("prompt_tokens", 0))
        c_tok = int(u.get("completion_tokens", 0))
        rate_in, rate_out = resolve_model_pricing(model_name, pricing=pricing, fallback=fallback)
        model_cost = (p_tok / 1000.0) * rate_in + (c_tok / 1000.0) * rate_out

        total_prompt += p_tok
        total_completion += c_tok
        total_cost += model_cost
        cost_by_model[model_name] = round(model_cost, 6)
        tokens_by_model[model_name] = {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        }

    return {
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "estimated_cost_cny": round(total_cost, 4),
        "cost_by_model": cost_by_model,
        "tokens_by_model": tokens_by_model,
    }
