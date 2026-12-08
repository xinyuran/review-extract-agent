"""Unit tests for v4 Phase 2: standard MCP Server tools, resources, HITL resume, and security checks."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import pytest

from extract_agent.mcp_server import (
    check_facts_contract,
    create_mcp_server,
    read_run_report,
    read_samples_resource,
    resume_hitl_review,
    run_grounded_analysis,
)

_EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples" / "comparison"


def test_mcp_server_registers_expected_tools_and_resources():
    server = create_mcp_server()
    tools = asyncio.run(server.list_tools())
    tool_names = {t.name for t in tools}
    assert tool_names == {"check_facts_contract", "run_grounded_analysis", "resume_hitl_review"}

    resources = asyncio.run(server.list_resources())
    resource_uris = {str(r.uri) for r in resources}
    assert "extract://samples" in resource_uris

    templates = asyncio.run(server.list_resource_templates())
    template_uris = {str(t.uriTemplate) for t in templates}
    assert "extract://runs/{run_id}/report" in template_uris


def test_check_facts_contract_valid_and_invalid():
    reviews_jsonl = (_EXAMPLES_DIR / "reviews.jsonl").read_text(encoding="utf-8-sig")
    facts_json = (_EXAMPLES_DIR / "facts.json").read_text(encoding="utf-8-sig")

    ok = check_facts_contract(reviews_jsonl, facts_json)
    assert ok["valid"] is True
    assert ok["review_count"] == 15
    assert ok["fact_count"] > 0
    assert ok["errors"] == []

    # Fabricated quote must fail deterministically
    bad_facts = json.loads(facts_json)
    first_key = next(iter(bad_facts))
    bad_facts[first_key]["facts"][0]["quote"] = "完全不存在于原文中的编造片段"
    bad = check_facts_contract(reviews_jsonl, json.dumps(bad_facts, ensure_ascii=False))
    assert bad["valid"] is False
    assert len(bad["errors"]) == 1

    # Malformed JSON must be caught gracefully
    malformed = check_facts_contract("not-json", "{}")
    assert malformed["valid"] is False
    assert malformed["errors"]


def test_run_grounded_analysis_demo_and_read_resources(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setenv("EXTRACT_AGENT_MCP_RUNS_DIR", tmp)

        samples_payload = json.loads(read_samples_resource())
        sample_ids = {s["id"] for s in samples_payload["samples"]}
        assert {"demo", "demo_hitl"}.issubset(sample_ids)

        question = samples_payload["samples"][0]["default_question"]
        out = run_grounded_analysis(
            question=question,
            sample_id="demo",
            backend="fixture",
            run_id="mcp-demo-01",
        )
        assert out["run_id"] == "mcp-demo-01"
        assert out["status"] == "completed"
        assert len(out["groups"]) > 0
        assert out["report"]

        report_md = read_run_report("mcp-demo-01")
        assert report_md == out["report"]


def test_run_grounded_analysis_hitl_suspend_and_resume(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setenv("EXTRACT_AGENT_MCP_RUNS_DIR", tmp)

        samples_payload = json.loads(read_samples_resource())
        question = samples_payload["samples"][1]["default_question"]

        suspended = run_grounded_analysis(
            question=question,
            sample_id="demo_hitl",
            backend="fixture",
            run_id="mcp-hitl-01",
        )
        assert suspended["status"] == "needs_review"
        assert len(suspended["pending_reviews"]) == 1
        bad_key = suspended["pending_reviews"][0]["review_key"]

        resumed = resume_hitl_review(
            run_id="mcp-hitl-01",
            corrections_json="{}",
            exclude_keys=[bad_key],
        )
        assert resumed["status"] == "partial"
        assert resumed["stats"]["excluded_count"] == 1
        assert resumed["pending_reviews"] == []
        assert resumed["report"]
        assert read_run_report("mcp-hitl-01") == resumed["report"]


def test_mcp_security_blocks_path_traversal_run_ids(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setenv("EXTRACT_AGENT_MCP_RUNS_DIR", tmp)

        for bad_id in ["../escape", "a/b", "run id with spaces", ""]:
            with pytest.raises(ValueError):
                read_run_report(bad_id)
            with pytest.raises(ValueError):
                resume_hitl_review(bad_id)
