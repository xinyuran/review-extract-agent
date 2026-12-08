"""Unit tests for v3 Phase 2: Constrained Decoding (json_schema) + auto-fallback to json_object."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from extract_agent.comparison.contracts import POLARITIES, TARGETS, build_facts_json_schema
from extract_agent.config import AgentConfig
from extract_agent.llm_service.models import SkillPrompt
from extract_agent.llm_service.service import LLMService


def _fake_completion(content: str = '{"facts": []}', model: str = "qwen-plus"):
    msg = SimpleNamespace(content=content, role="assistant", tool_calls=None)
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    return SimpleNamespace(choices=[choice], model=model, usage=usage)


def _make_service(mode: str = "auto") -> tuple[LLMService, MagicMock]:
    cfg = AgentConfig()
    cfg.AGENT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg.TOOL_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg.TOOL_LLM_MODEL = "qwen-plus"
    cfg.TOOL_LLM_STRUCTURED_OUTPUT = mode
    svc = LLMService(config=cfg)
    mock_client = MagicMock()
    svc._tool_client = mock_client
    return svc, mock_client


def test_build_facts_json_schema_dynamic_enum_and_unbounded():
    bounded = build_facts_json_schema(["控油", "质地"])
    assert bounded["type"] == "json_schema"
    item_props = bounded["json_schema"]["schema"]["properties"]["facts"]["items"]["properties"]
    assert item_props["aspect"] == {"type": "string", "enum": ["控油", "质地"]}
    assert item_props["polarity"]["enum"] == list(POLARITIES)
    assert item_props["target"]["enum"] == list(TARGETS)
    assert bounded["json_schema"]["strict"] is True

    unbounded = build_facts_json_schema(None)
    unbounded_aspect = unbounded["json_schema"]["schema"]["properties"]["facts"]["items"]["properties"]["aspect"]
    assert unbounded_aspect["type"] == "string"
    assert "enum" not in unbounded_aspect


def test_service_structured_output_modes():
    skill = SkillPrompt(name="comparison_facts", description="test", target="tool", system="sys", user="usr")
    schema = build_facts_json_schema(["充电", "续航"])

    # 1) auto mode sends json_schema directly when supported
    svc, client = _make_service("auto")
    client.chat.completions.create.return_value = _fake_completion()
    resp = svc.call_tool_with_skill(skill, response_format=schema)
    assert resp.content == '{"facts": []}'
    sent_rf = client.chat.completions.create.call_args.kwargs["response_format"]
    assert sent_rf["type"] == "json_schema"
    assert svc._json_schema_supported is True

    # 2) json_object mode downgrades proactively
    svc_obj, client_obj = _make_service("json_object")
    client_obj.chat.completions.create.return_value = _fake_completion()
    svc_obj.call_tool_with_skill(skill, response_format=schema)
    assert client_obj.chat.completions.create.call_args.kwargs["response_format"] == {"type": "json_object"}

    # 3) off mode omits response_format entirely
    svc_off, client_off = _make_service("off")
    client_off.chat.completions.create.return_value = _fake_completion()
    svc_off.call_tool_with_skill(skill, response_format=schema)
    assert "response_format" not in client_off.chat.completions.create.call_args.kwargs


def test_service_auto_fallback_caches_unsupported_endpoint():
    skill = SkillPrompt(name="comparison_facts", description="test", target="tool", system="sys", user="usr")
    schema = build_facts_json_schema(["充电", "续航"])
    svc, client = _make_service("auto")

    # First call fails with 400 json_schema unsupported, then succeeds on json_object fallback
    client.chat.completions.create.side_effect = [
        RuntimeError("Error code: 400 - response_format json_schema is not supported"),
        _fake_completion('{"facts": []}'),
        _fake_completion('{"facts": []}'),
    ]

    resp1 = svc.call_tool_with_skill(skill, response_format=schema)
    assert resp1.content == '{"facts": []}'
    assert svc._json_schema_supported is False
    assert client.chat.completions.create.call_count == 2
    assert client.chat.completions.create.call_args_list[0].kwargs["response_format"]["type"] == "json_schema"
    assert client.chat.completions.create.call_args_list[1].kwargs["response_format"] == {"type": "json_object"}

    # Second call should go straight to json_object without retrying json_schema
    resp2 = svc.call_tool_with_skill(skill, response_format=schema)
    assert resp2.content == '{"facts": []}'
    assert client.chat.completions.create.call_count == 3
    assert client.chat.completions.create.call_args_list[2].kwargs["response_format"] == {"type": "json_object"}


def test_llm_backend_identity_and_extract_passes_schema(monkeypatch):
    from extract_agent.comparison.backends import LLMBackend

    cfg_auto = AgentConfig()
    cfg_auto.AGENT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg_auto.TOOL_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg_auto.TOOL_LLM_STRUCTURED_OUTPUT = "auto"

    cfg_off = AgentConfig()
    cfg_off.AGENT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg_off.TOOL_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg_off.TOOL_LLM_STRUCTURED_OUTPUT = "off"

    b_auto = LLMBackend(config=cfg_auto)
    b_off = LLMBackend(config=cfg_off)
    assert b_auto.identity["structured_output_mode"] == "auto"
    assert b_off.identity["structured_output_mode"] == "off"
    assert b_auto.identity != b_off.identity

    captured = {}

    def fake_call_tool(skill_name, variables=None, extra_params=None, response_format=None, tier="strong"):
        captured["skill_name"] = skill_name
        captured["response_format"] = response_format
        captured["tier"] = tier
        return SimpleNamespace(content='{"facts": []}', model="qwen-plus", usage={}, finish_reason="stop")

    monkeypatch.setattr(b_auto.service, "call_tool", fake_call_tool)
    row = {"product_id": "P1", "review_id": "R1", "source": "jd", "text": "控油不错"}
    b_auto.extract(row, aspects=["控油"])
    assert captured["skill_name"] == "comparison_facts"
    assert captured["response_format"]["type"] == "json_schema"
    assert captured["response_format"]["json_schema"]["schema"]["properties"]["facts"]["items"]["properties"]["aspect"]["enum"] == ["控油"]
