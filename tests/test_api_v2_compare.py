"""Tests for FastAPI v2 comparison SSE streaming, HITL resume, metrics, and Web UI hosting."""
from __future__ import annotations

import json
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from extract_agent.api import app as app_module
from extract_agent.api import compare_routes


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPARE_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(app_module, "_API_KEY", "")
    return TestClient(app_module.app)


def _parse_sse(raw_text: str):
    events = []
    for frame in raw_text.replace("\r\n", "\n").strip().split("\n\n"):
        if not frame.strip():
            continue
        event_type = "message"
        data_lines = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_type = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        if data_lines:
            events.append((event_type, json.loads("\n".join(data_lines))))
    return events


def test_ui_static_assets_and_samples(client):
    resp_ui = client.get("/ui/")
    assert resp_ui.status_code == 200
    assert "Extract Agent" in resp_ui.text

    assert client.get("/ui/app.js").status_code == 200
    assert client.get("/ui/style.css").status_code == 200

    resp_samples = client.get("/api/v2/compare/samples")
    assert resp_samples.status_code == 200
    sample_ids = [s["id"] for s in resp_samples.json()["samples"]]
    assert "demo" in sample_ids
    assert "demo_hitl" in sample_ids


def test_compare_stream_sse_and_status_lookup(client):
    def fake_runner(**kwargs):
        on_event = kwargs.get("on_event")
        if on_event:
            on_event({"type": "plan_ready", "plan": {"status": "ready", "product_ids": ["A", "B"], "aspects": ["充电"], "focus": "overview"}, "selected_count": 14})
            on_event({"type": "extract_progress", "completed": 14, "total": 14, "cache_hits": 2, "repaired": 1, "needs_review": 0})
            on_event({"type": "aggregate_done", "groups": 2, "elapsed_ms": 1.2})
            on_event({"type": "report_ready", "status": "completed"})
        return {
            "run_id": kwargs["run_id"],
            "status": "completed",
            "backend_mode": "fixture",
            "question": kwargs["question"],
            "plan": {"status": "ready", "product_ids": ["A", "B"], "aspects": ["充电"], "focus": "overview"},
            "analysis": {"groups": [], "review_texts": {}, "complete_coverage": True},
            "report": "# 双商品评论对比\n",
            "stats": {"cache_hits": 2, "cache_misses": 12, "repair_attempts": 1, "repair_successes": 1, "needs_review_count": 0},
            "trace": [],
        }

    with patch.object(compare_routes, "_execute_comparison_graph", side_effect=fake_runner):
        resp = client.post(
            "/api/v2/compare/stream",
            json={
                "sample_id": "demo",
                "question": "比较商品A和B在充电、续航方面的评论数量和负面占比。",
                "backend": "fixture",
                "run_id": "sse-test-01",
            },
        )

    assert resp.status_code == 200
    assert resp.headers.get("X-Run-ID") == "sse-test-01"
    events = _parse_sse(resp.text)
    event_types = [t for t, _ in events]
    assert event_types[0] == "start"
    assert "plan_ready" in event_types
    assert "extract_progress" in event_types
    assert "aggregate_done" in event_types
    assert "result" in event_types
    assert event_types[-1] == "done"

    # Lookup persisted run
    get_resp = client.get("/api/v2/compare/sse-test-01")
    assert get_resp.status_code == 200
    body = get_resp.json()
    assert body["status"] == "completed"
    assert body["stats"]["cache_hits"] == 2

    # Metrics endpoint exposes new business metrics
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "compare_cache_hits_total" in metrics_resp.text
    assert "compare_repair_total" in metrics_resp.text
    assert "compare_run_duration_seconds" in metrics_resp.text


def test_hitl_needs_review_and_resume_endpoint(client):
    def fake_runner(**kwargs):
        if kwargs.get("review_response") is None:
            return {
                "run_id": kwargs["run_id"],
                "status": "needs_review",
                "backend_mode": "fixture",
                "question": kwargs["question"],
                "pending_review": [{"failed": {'["A", "001"]': {"error": "引用不在原文"}}, "reviews": []}],
                "report": "# 等待人工复核\n",
                "stats": {"needs_review_count": 1},
                "trace": [],
            }
        return {
            "run_id": kwargs["run_id"],
            "status": "partial",
            "backend_mode": "fixture",
            "question": kwargs["question"],
            "analysis": {"groups": [], "review_texts": {}, "complete_coverage": False},
            "report": "# 双商品评论对比\n",
            "stats": {"needs_review_count": 0, "excluded_count": 1},
            "trace": [],
        }

    with patch.object(compare_routes, "_execute_comparison_graph", side_effect=fake_runner):
        stream_resp = client.post(
            "/api/v2/compare/stream",
            json={
                "sample_id": "demo_hitl",
                "question": "比较商品A和B在充电、续航方面的评论数量和负面占比。",
                "backend": "fixture",
                "run_id": "hitl-test-01",
            },
        )
        assert stream_resp.status_code == 200
        events = _parse_sse(stream_resp.text)
        result_evt = next(data for t, data in events if t == "result")
        assert result_evt["data"]["status"] == "needs_review"

        resume_resp = client.post(
            "/api/v2/compare/hitl-test-01/review",
            json={"corrections": {}, "exclude": ['["A", "001"]']},
        )
        assert resume_resp.status_code == 200
        assert resume_resp.json()["status"] == "partial"


def test_invalid_run_id_and_auth_rules(client, monkeypatch):
    assert client.get("/api/v2/compare/nonexistent-run").status_code == 404
    assert client.get("/api/v2/compare/bad$id!").status_code == 400

    monkeypatch.setattr(app_module, "_API_KEY", "secret-token-123")
    # Static UI remains accessible, API requires key
    assert client.get("/ui/").status_code == 200
    assert client.get("/api/v2/compare/samples").status_code == 401
    assert client.get("/api/v2/compare/samples", headers={"X-API-Key": "secret-token-123"}).status_code == 200
