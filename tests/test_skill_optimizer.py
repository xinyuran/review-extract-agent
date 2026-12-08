"""Unit tests for v3 Phase 4: Eval-driven Skill Optimizer, placeholder guard, and holdout gate."""
from __future__ import annotations

from pathlib import Path
import tempfile

from extract_agent.comparison.contracts import review_key
from extract_agent.eval.skill_optimizer import (
    cluster_error_cases,
    evaluate_holdout_gate,
    optimize_skill,
    stratified_train_val_split,
    validate_candidate_skill,
)

_SAMPLE_SKILL = """---
name: comparison_facts
description: test
target: tool_llm
variables:
  - review
  - aspects
---

## system
从评论中抽取指定方面：{{aspects}}。

## user
方面：{{aspects}}
评论：{{review}}
"""


def test_stratified_split_and_error_clustering():
    rows = [
        {"product_id": "A", "review_id": str(i), "source": "jd", "text": f"评论A-{i}"}
        for i in range(5)
    ] + [
        {"product_id": "B", "review_id": str(i), "source": "jd", "text": f"评论B-{i}"}
        for i in range(5)
    ]
    train, val = stratified_train_val_split(rows, train_ratio=0.6)
    assert len(train) == 6
    assert len(val) == 4
    assert sum(1 for r in train if r["product_id"] == "A") == 3
    assert sum(1 for r in val if r["product_id"] == "B") == 2

    errors = [
        {"review_key": review_key(rows[0]), "error_type": "missed_fact", "gold": {"aspect": "续航", "target": "reviewed_product"}},
        {"review_key": review_key(rows[1]), "error_type": "spurious_fact", "pred": {"aspect": "充电", "target": "other_product"}},
    ]
    summary = cluster_error_cases(errors, rows)
    assert summary["total_errors"] == 2
    assert summary["by_error_type"] == {"missed_fact": 1, "spurious_fact": 1}
    assert summary["by_aspect"]["续航"] == 1


def test_placeholder_guard_and_holdout_gate():
    ok, errs = validate_candidate_skill(_SAMPLE_SKILL, _SAMPLE_SKILL + "\n# extra rule")
    assert ok and not errs

    broken_var = _SAMPLE_SKILL.replace("{{review}}", "REVIEW")
    ok_b, errs_b = validate_candidate_skill(_SAMPLE_SKILL, broken_var)
    assert not ok_b
    assert any("review" in e for e in errs_b)

    base_val = {"review_level_f1": 0.75, "grounding_rate": 1.0, "total_tokens": 1000}
    good_val = {"review_level_f1": 0.78, "grounding_rate": 1.0, "total_tokens": 1100}
    g_ok = evaluate_holdout_gate(base_val, good_val, min_f1_gain=0.01, max_token_growth=0.15)
    assert g_ok["accepted"] is True

    overfit_val = {"review_level_f1": 0.755, "grounding_rate": 1.0, "total_tokens": 1050}
    assert evaluate_holdout_gate(base_val, overfit_val, min_f1_gain=0.01)["accepted"] is False

    bloat_val = {"review_level_f1": 0.80, "grounding_rate": 1.0, "total_tokens": 1500}
    g_bloat = evaluate_holdout_gate(base_val, bloat_val, max_token_growth=0.15)
    assert g_bloat["accepted"] is False
    assert any("Token" in r for r in g_bloat["reasons"])

    bad_ground = {"review_level_f1": 0.80, "grounding_rate": 0.95, "total_tokens": 1000}
    assert evaluate_holdout_gate(base_val, bad_ground)["accepted"] is False


def test_optimize_skill_end_to_end_with_mocks():
    rows = [
        {"product_id": "A", "review_id": str(i), "source": "jd", "text": f"评论{i}"}
        for i in range(6)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        skill_file = tmp_dir / "comparison_facts.skill.md"
        skill_file.write_text(_SAMPLE_SKILL, encoding="utf-8")
        out_dir = tmp_dir / "opt_out"

        def fake_eval(skill_text: str, subset: list[dict]):
            if "IMPROVED" in skill_text:
                return {"review_level_f1": 0.82, "f1": 0.70, "grounding_rate": 1.0, "total_tokens": 1050, "error_cases": []}
            return {
                "review_level_f1": 0.74,
                "f1": 0.62,
                "grounding_rate": 1.0,
                "total_tokens": 1000,
                "error_cases": [{"review_key": review_key(subset[0]), "error_type": "missed_fact", "gold": {"aspect": "续航"}}],
            }

        def fake_proposer(orig: str, err_summary: dict):
            return [
                {"rationale": "损坏模板", "skill_text": "no frontmatter"},
                {"rationale": "补充边界规则", "skill_text": orig + "\n<!-- IMPROVED -->\n"},
            ]

        summary = optimize_skill(skill_file, rows, fake_eval, fake_proposer, out_dir)
        assert summary["candidates"][0]["status"] == "INVALID_TEMPLATE"
        assert summary["candidates"][1]["status"] == "ACCEPTED"
        assert summary["best_accepted"]["index"] == 2
        assert (out_dir / "optimization_report.md").exists()
        assert (out_dir / "candidate_2.diff").exists()
        assert "IMPROVED" in (out_dir / "candidate_2.diff").read_text(encoding="utf-8")
