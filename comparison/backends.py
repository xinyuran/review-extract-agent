"""Reuse the existing LLM service; fixtures are explicitly labeled engineering inputs."""
from __future__ import annotations

import json
from typing import Iterable, Optional

from .contracts import ASPECTS, build_facts_json_schema, fingerprint, review_key


class FixtureBackend:
    mode = "fixture"

    def __init__(
        self,
        facts: dict,
        cases: list,
        discovered_aspects: Optional[list[str]] = None,
        repairs: Optional[dict] = None,
    ):
        self.facts = facts
        self.cases = {case["question"]: case["plan"] for case in cases}
        self.discovered_aspects = discovered_aspects
        self.repairs = repairs or {}
        self.identity = {
            "mode": self.mode,
            "fixtures_sha256": fingerprint([facts, cases, discovered_aspects, repairs]),
        }

    @staticmethod
    def response(payload):
        return {"content": json.dumps(payload, ensure_ascii=False), "model": "synthetic-fixture",
                "usage": {}, "backend_calls": 0}

    def discover_aspects(self, question: str, sample_rows: list[dict]):
        aspects = self.discovered_aspects if self.discovered_aspects is not None else list(ASPECTS)
        return self.response({"aspects": aspects})

    def plan(self, question: str, rows: list[dict], aspects: Optional[Iterable[str]] = None):
        return self.response(
            self.cases.get(question, {"status": "unsupported", "reason": "预置模式只支持 cases.json 中的演示问题"})
        )

    def extract(self, row: dict, aspects: Optional[Iterable[str]] = None, tier: str = "strong"):
        resp = self.response(self.facts[review_key(row)])
        if tier == "fast":
            resp["model"] = "synthetic-fixture-fast"
        return resp

    def repair(
        self,
        row: dict,
        raw_output: str,
        error_message: str,
        aspects: Optional[Iterable[str]] = None,
        tier: str = "strong",
    ):
        key = review_key(row)
        if key in self.repairs:
            return self.response(self.repairs[key])
        return {"content": raw_output, "model": "synthetic-fixture", "usage": {}, "backend_calls": 0}


class LLMBackend:
    mode = "llm"

    def __init__(self, config=None):
        from ..llm_service.service import LLMService

        self.service = LLMService(config)
        cfg = self.service.config
        self.identity = {"mode": self.mode, "agent_model": cfg.AGENT_LLM_MODEL,
                         "tool_model": cfg.TOOL_LLM_MODEL,
                         "fast_tool_model": getattr(cfg, "FAST_TOOL_LLM_MODEL", ""),
                         "structured_output_mode": getattr(cfg, "TOOL_LLM_STRUCTURED_OUTPUT", "auto"),
                         "endpoint_sha256": fingerprint([cfg.AGENT_LLM_BASE_URL, cfg.TOOL_LLM_BASE_URL]),
                         "generation": {name: getattr(cfg, name) for name in (
                             "AGENT_LLM_TEMPERATURE", "AGENT_LLM_MAX_TOKENS", "TOOL_LLM_TEMPERATURE",
                             "TOOL_LLM_MAX_TOKENS", "TOOL_LLM_SEED", "TOOL_LLM_FREQUENCY_PENALTY",
                             "TOOL_LLM_REPETITION_PENALTY")}}
        plan_prompt = self.service.load_skill("comparison_plan", question="", products="", aspects="")
        fact_prompt = self.service.load_skill("comparison_facts", review="", aspects="")
        discover_prompt = self.service.load_skill("comparison_discover_aspects", question="", sample_reviews="")
        repair_prompt = self.service.load_skill(
            "comparison_repair", review="", aspects="", raw_output="", error_message=""
        )
        self.identity["prompt_sha256"] = fingerprint([
            plan_prompt.system, plan_prompt.user,
            fact_prompt.system, fact_prompt.user,
            discover_prompt.system, discover_prompt.user,
            repair_prompt.system, repair_prompt.user,
        ])

    @staticmethod
    def response(result):
        return {"content": result.content or "", "model": result.model,
                "usage": result.usage or {}, "finish_reason": result.finish_reason,
                "backend_calls": 1}

    def discover_aspects(self, question: str, sample_rows: list[dict]):
        compact_samples = [
            {"product_id": r["product_id"], "review_id": r["review_id"], "text": r["text"][:400]}
            for r in sample_rows
        ]
        skill = self.service.load_skill(
            "comparison_discover_aspects",
            question=question,
            sample_reviews=json.dumps(compact_samples, ensure_ascii=False),
        )
        return self.response(self.service.call_agent([
            {"role": "system", "content": skill.system},
            {"role": "user", "content": skill.user},
        ]))

    def plan(self, question: str, rows: list[dict], aspects: Optional[Iterable[str]] = None):
        candidate_aspects = list(aspects) if aspects is not None else list(ASPECTS)
        skill = self.service.load_skill(
            "comparison_plan",
            question=question,
            products=json.dumps(sorted({row["product_id"] for row in rows}), ensure_ascii=False),
            aspects=json.dumps(candidate_aspects, ensure_ascii=False),
        )
        return self.response(self.service.call_agent([
            {"role": "system", "content": skill.system},
            {"role": "user", "content": skill.user},
        ]))

    def extract(self, row: dict, aspects: Optional[Iterable[str]] = None, tier: str = "strong"):
        target_aspects = list(aspects) if aspects is not None else list(ASPECTS)
        return self.response(self.service.call_tool(
            "comparison_facts",
            {
                "review": json.dumps(row, ensure_ascii=False),
                "aspects": json.dumps(target_aspects, ensure_ascii=False),
            },
            response_format=build_facts_json_schema(target_aspects),
            tier=tier,
        ))

    def repair(
        self,
        row: dict,
        raw_output: str,
        error_message: str,
        aspects: Optional[Iterable[str]] = None,
        tier: str = "strong",
    ):
        target_aspects = list(aspects) if aspects is not None else list(ASPECTS)
        return self.response(self.service.call_tool(
            "comparison_repair",
            {
                "review": json.dumps(row, ensure_ascii=False),
                "aspects": json.dumps(target_aspects, ensure_ascii=False),
                "raw_output": raw_output,
                "error_message": error_message,
            },
            response_format=build_facts_json_schema(target_aspects),
            tier=tier,
        ))
