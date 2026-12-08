"""Unit tests for v3 Phase 3: ReviewComplexityRouter, dual-tier LLMService, and Model Cascade."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from extract_agent.comparison.backends import FixtureBackend, LLMBackend
from extract_agent.comparison.contracts import review_key
from extract_agent.comparison.router import ReviewComplexityRouter
from extract_agent.comparison.workflow import _compute_run_stats
from extract_agent.config import AgentConfig
from extract_agent.eval.runner import render_ablation_markdown
from extract_agent.llm_service.models import SkillPrompt
from extract_agent.llm_service.service import LLMService


def _fake_completion(content: str = '{"facts": []}', model: str = "qwen-plus"):
    msg = SimpleNamespace(content=content, role="assistant", tool_calls=None)
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    return SimpleNamespace(choices=[choice], model=model, usage=usage)


def test_complexity_router_simple_vs_hard_reviews():
    router = ReviewComplexityRouter(threshold=0.5)

    simple = {"text": "充电挺快的，满意"}
    d_simple = router.route(simple, aspects=["充电", "续航"])
    assert d_simple.tier == "fast"
    assert d_simple.score < 0.5

    hard = {
        "text": "充电确实快，但是开启全天心率监测后续航明显掉得快，比上一代旧款还不如，真行呵呵" + "很长" * 40,
    }
    d_hard = router.route(hard, aspects=["充电", "续航", "监测准确度"])
    assert d_hard.tier == "strong"
    assert d_hard.score >= 0.5
    assert "contrast_marker" in d_hard.reasons
    assert "comparison_marker" in d_hard.reasons
    assert "sarcasm_marker" in d_hard.reasons

    # Higher threshold shifts borderline review from strong to fast
    borderline = {"text": "虽然质地清爽但是控油一般"}
    assert ReviewComplexityRouter(threshold=0.2).route(borderline).tier == "strong"
    assert ReviewComplexityRouter(threshold=0.8).route(borderline).tier == "fast"

    with pytest.raises(ValueError):
        ReviewComplexityRouter(threshold=1.5)


def test_llm_service_dual_tier_routing_and_graceful_degradation():
    skill = SkillPrompt(name="comparison_facts", description="test", target="tool", system="sys", user="usr")

    # 1) Dual-tier configured: fast=qwen-plus, strong=qwen4-max
    cfg = AgentConfig()
    cfg.AGENT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg.TOOL_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg.TOOL_LLM_MODEL = "qwen4-max"
    cfg.FAST_TOOL_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg.FAST_TOOL_LLM_MODEL = "qwen-plus"
    svc = LLMService(config=cfg)
    strong_client = MagicMock()
    fast_client = MagicMock()
    strong_client.chat.completions.create.return_value = _fake_completion(model="qwen4-max")
    fast_client.chat.completions.create.return_value = _fake_completion(model="qwen-plus")
    svc._tool_client = strong_client
    svc._fast_tool_client = fast_client

    r_fast = svc.call_tool_with_skill(skill, tier="fast")
    r_strong = svc.call_tool_with_skill(skill, tier="strong")
    assert r_fast.model == "qwen-plus"
    assert r_strong.model == "qwen4-max"
    assert fast_client.chat.completions.create.call_args.kwargs["model"] == "qwen-plus"
    assert strong_client.chat.completions.create.call_args.kwargs["model"] == "qwen4-max"

    # 2) Empty FAST_TOOL_LLM_MODEL degrades gracefully to strong model
    cfg_single = AgentConfig()
    cfg_single.AGENT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg_single.TOOL_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg_single.TOOL_LLM_MODEL = "qwen4-max"
    cfg_single.FAST_TOOL_LLM_MODEL = ""
    svc_single = LLMService(config=cfg_single)
    single_client = MagicMock()
    single_client.chat.completions.create.return_value = _fake_completion(model="qwen4-max")
    svc_single._tool_client = single_client

    r_fallback = svc_single.call_tool_with_skill(skill, tier="fast")
    assert r_fallback.model == "qwen4-max"
    assert single_client.chat.completions.create.call_args.kwargs["model"] == "qwen4-max"


def test_backends_and_stats_and_markdown_cascade_reporting(monkeypatch):
    row = {"product_id": "A", "review_id": "1", "source": "jd", "text": "充电很快"}
    k = review_key(row)
    fx = FixtureBackend({k: {"facts": []}}, [])
    assert fx.extract(row, tier="fast")["model"] == "synthetic-fixture-fast"
    assert fx.extract(row, tier="strong")["model"] == "synthetic-fixture"

    cfg = AgentConfig()
    cfg.AGENT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg.TOOL_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg.TOOL_LLM_MODEL = "qwen4-max"
    cfg.FAST_TOOL_LLM_MODEL = "qwen-plus"
    backend = LLMBackend(config=cfg)
    assert backend.identity["fast_tool_model"] == "qwen-plus"

    seen_tiers = []

    def fake_call_tool(skill_name, variables=None, extra_params=None, response_format=None, tier="strong"):
        seen_tiers.append((skill_name, tier))
        return SimpleNamespace(content='{"facts": []}', model="qwen-plus" if tier == "fast" else "qwen4-max", usage={}, finish_reason="stop")

    monkeypatch.setattr(backend.service, "call_tool", fake_call_tool)
    backend.extract(row, aspects=["充电"], tier="fast")
    backend.repair(row, "{}", "err", aspects=["充电"], tier="strong")
    assert seen_tiers == [("comparison_facts", "fast"), ("comparison_repair", "strong")]

    stats = _compute_run_stats({
        "trace": [
            {"operation": "extract", "cache_hit": False, "route_tier": "fast"},
            {"operation": "repair", "route_tier": "strong", "escalated": True},
            {"operation": "extract", "cache_hit": False, "route_tier": "strong"},
        ],
        "extractions": {
            "k1": {"status": "ok", "repaired": True, "route_tier": "fast", "escalated": True},
            "k2": {"status": "ok", "route_tier": "strong", "escalated": False},
        },
    })
    assert stats["fast_routed_count"] == 1
    assert stats["strong_routed_count"] == 1
    assert stats["escalated_count"] == 1

    md = render_ablation_markdown(
        [{
            "mode": "grounded_agent_v3_cascade(t=0.5)",
            "fact_metrics": {"f1": 0.72, "missed_fact_rate": 0.2},
            "evidence_overlap_metrics": {"f1": 0.80},
            "review_level_metrics": {"f1": 0.85},
            "grounding": {"grounding_rate": 1.0},
            "numerical": {"numerical_accuracy": 1.0},
            "performance": {
                "p95_ms": 420.0,
                "total_tokens": 12000,
                "estimated_cost_cny": 0.025,
                "cost_by_model": {"qwen-plus": 0.010, "qwen4-max": 0.015},
            },
            "engine_stats": stats,
        }],
        "demo.jsonl",
        2,
    )
    assert "路由分布 Fast=1 / Strong=1（失败升级 1）" in md
    assert "qwen-plus: ¥0.0100" in md
    assert "qwen4-max: ¥0.0150" in md
