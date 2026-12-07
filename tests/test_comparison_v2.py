"""Tests for P1 upgrades: dynamic aspects, self-repair, SQLite FactCache, concurrency, and events."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest

from extract_agent.comparison.backends import FixtureBackend
from extract_agent.comparison.cache import FactCache
from extract_agent.comparison.contracts import (
    review_key,
    validate_aspects,
    validate_facts,
    validate_plan,
    validate_reviews,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/comparison"
HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None
HAS_GRAPH = importlib.util.find_spec("langgraph") is not None


def _v1_fixtures():
    rows = validate_reviews([
        json.loads(line)
        for line in (EXAMPLES / "reviews.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ])
    facts = json.loads((EXAMPLES / "facts.json").read_text(encoding="utf-8"))
    cases = json.loads((EXAMPLES / "cases.json").read_text(encoding="utf-8"))
    return rows, facts, cases


def _dynamic_rows():
    return validate_reviews([
        {
            "product_id": "EarbudX",
            "review_id": "r1",
            "source": "jd://1",
            "text": "地铁通勤开降噪很安静，但戴久了耳朵有点胀痛。",
        },
        {
            "product_id": "EarbudX",
            "review_id": "r2",
            "source": "jd://2",
            "text": "戴着很轻很舒服，不过降噪在公交车上一般。",
        },
        {
            "product_id": "EarbudY",
            "review_id": "r3",
            "source": "jd://3",
            "text": "降噪效果非常出色，佩戴舒适度也满意。",
        },
    ])


def _dynamic_facts(rows):
    return {
        review_key(rows[0]): {
            "facts": [
                {
                    "aspect": "降噪",
                    "polarity": "positive",
                    "target": "reviewed_product",
                    "opinion": "很安静",
                    "condition": "地铁通勤开降噪",
                    "quote": "地铁通勤开降噪很安静",
                },
                {
                    "aspect": "佩戴舒适度",
                    "polarity": "negative",
                    "target": "reviewed_product",
                    "opinion": "耳朵有点胀痛",
                    "condition": "戴久了",
                    "quote": "戴久了耳朵有点胀痛",
                },
            ]
        },
        review_key(rows[1]): {
            "facts": [
                {
                    "aspect": "佩戴舒适度",
                    "polarity": "positive",
                    "target": "reviewed_product",
                    "opinion": "很轻很舒服",
                    "condition": "",
                    "quote": "戴着很轻很舒服",
                },
                {
                    "aspect": "降噪",
                    "polarity": "negative",
                    "target": "reviewed_product",
                    "opinion": "降噪在公交车上一般",
                    "condition": "在公交车上",
                    "quote": "降噪在公交车上一般",
                },
            ]
        },
        review_key(rows[2]): {
            "facts": [
                {
                    "aspect": "降噪",
                    "polarity": "positive",
                    "target": "reviewed_product",
                    "opinion": "非常出色",
                    "condition": "",
                    "quote": "降噪效果非常出色",
                },
                {
                    "aspect": "佩戴舒适度",
                    "polarity": "positive",
                    "target": "reviewed_product",
                    "opinion": "满意",
                    "condition": "",
                    "quote": "佩戴舒适度也满意",
                },
            ]
        },
    }


class DynamicContractAndCacheTests(unittest.TestCase):
    def test_dynamic_aspects_and_single_product_plan(self):
        rows = _dynamic_rows()
        self.assertEqual(validate_aspects(["降噪", "佩戴舒适度"]), ["降噪", "佩戴舒适度"])
        with self.assertRaises(ValueError):
            validate_aspects(["降噪", "降噪"])
        with self.assertRaises(ValueError):
            validate_aspects([])

        plan = {
            "status": "ready",
            "product_ids": ["EarbudX"],
            "aspects": ["降噪", "佩戴舒适度"],
            "focus": "overview",
        }
        with self.assertRaises(ValueError):
            validate_plan(plan, rows, allowed_aspects=None, allow_single_product=False)
        validated = validate_plan(plan, rows, allowed_aspects=None, allow_single_product=True)
        self.assertEqual(validated["aspects"], ["降噪", "佩戴舒适度"])

        facts = _dynamic_facts(rows)
        grounded = validate_facts(rows[0], facts[review_key(rows[0])], allowed_aspects=["降噪", "佩戴舒适度"])
        self.assertEqual(len(grounded), 2)
        self.assertEqual(rows[0]["text"][grounded[0]["start"]:grounded[0]["end"]], "地铁通勤开降噪很安静")

    def test_fact_cache_roundtrip_and_key_isolation(self):
        rows = _dynamic_rows()
        facts = _dynamic_facts(rows)
        grounded = validate_facts(rows[0], facts[review_key(rows[0])], allowed_aspects=["降噪", "佩戴舒适度"])
        with tempfile.TemporaryDirectory() as tmp:
            with FactCache(Path(tmp) / "cache.sqlite") as cache:
                k1 = FactCache.make_key(rows[0], ["降噪", "佩戴舒适度"], {"mode": "fixture"})
                k2 = FactCache.make_key(rows[0], ["佩戴舒适度", "降噪"], {"mode": "fixture"})
                k3 = FactCache.make_key(rows[0], ["降噪"], {"mode": "fixture"})
                self.assertEqual(k1, k2)
                self.assertNotEqual(k1, k3)
                self.assertIsNone(cache.get(k1))
                cache.set(k1, grounded)
                self.assertEqual(cache.get(k1), grounded)


@unittest.skipUnless(HAS_DUCKDB and HAS_GRAPH, "LangGraph/DuckDB not installed")
class WorkflowV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.checkpoint = Path(self.tmp.name) / "state.sqlite"
        self.cache_path = Path(self.tmp.name) / "facts_cache.sqlite"
        from extract_agent.comparison.workflow import run_comparison
        self.run_comparison = run_comparison

    def test_dynamic_aspect_discovery_single_product_and_events(self):
        rows = _dynamic_rows()
        facts = _dynamic_facts(rows)
        question = "分析 EarbudX 的核心优缺点"
        cases = [{
            "question": question,
            "plan": {
                "status": "ready",
                "product_ids": ["EarbudX"],
                "aspects": ["降噪", "佩戴舒适度"],
                "focus": "overview",
            },
        }]
        backend = FixtureBackend(facts, cases, discovered_aspects=["降噪", "佩戴舒适度"])
        events = []

        output = self.run_comparison(
            rows,
            question,
            backend,
            self.checkpoint,
            "dyn-single-01",
            dynamic_aspects=True,
            allow_single_product=True,
            max_workers=2,
            on_event=events.append,
        )

        self.assertEqual(output["status"], "completed")
        self.assertIn("# 单商品评论深度分析", output["report"])
        self.assertEqual(len(output["analysis"]["groups"]), 2)
        self.assertEqual(len(output["analysis"]["polarized_groups"]), 2)
        self.assertIn(review_key(rows[0]), output["analysis"]["review_texts"])

        event_types = [e["type"] for e in events]
        self.assertIn("aspect_discovery_start", event_types)
        self.assertIn("aspects_discovered", event_types)
        self.assertIn("plan_ready", event_types)
        self.assertIn("extract_progress", event_types)
        self.assertIn("aggregate_done", event_types)
        self.assertIn("report_ready", event_types)

    def test_self_repair_recovers_invalid_quote_without_hitl(self):
        rows, facts, cases = _v1_fixtures()
        bad_facts = deepcopy(facts)
        target_key = review_key(rows[0])
        bad_facts[target_key]["facts"][0]["quote"] = "不存在的编造引用"
        backend = FixtureBackend(bad_facts, cases, repairs={target_key: facts[target_key]})
        events = []

        output = self.run_comparison(
            rows,
            cases[0]["question"],
            backend,
            self.checkpoint,
            "repair-ok-01",
            max_repair_rounds=2,
            on_event=events.append,
        )

        self.assertEqual(output["status"], "completed")
        self.assertTrue(output["extractions"][target_key].get("repaired"))
        self.assertEqual(output["stats"]["repair_attempts"], 1)
        self.assertEqual(output["stats"]["repair_successes"], 1)
        self.assertEqual(output["stats"]["needs_review_count"], 0)
        self.assertIn("repair_attempt", [e["type"] for e in events])
        self.assertIn("repair_success", [e["type"] for e in events])

    def test_self_repair_exhaustion_falls_back_to_hitl(self):
        rows, facts, cases = _v1_fixtures()
        bad_facts = deepcopy(facts)
        target_key = review_key(rows[0])
        bad_facts[target_key]["facts"][0]["quote"] = "不存在的编造引用"
        # No repair entry -> repair keeps returning invalid output -> must pause for HITL
        backend = FixtureBackend(bad_facts, cases)

        pending = self.run_comparison(
            rows,
            cases[0]["question"],
            backend,
            self.checkpoint,
            "repair-hitl-01",
            max_repair_rounds=2,
        )
        self.assertEqual(pending["status"], "needs_review")
        self.assertEqual(pending["stats"]["repair_attempts"], 2)
        self.assertEqual(pending["stats"]["repair_successes"], 0)

        resumed = self.run_comparison(
            rows,
            cases[0]["question"],
            backend,
            self.checkpoint,
            "repair-hitl-01",
            review_response={"corrections": {target_key: facts[target_key]}, "exclude": []},
            max_repair_rounds=2,
        )
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["analysis"]["groups"][0]["negative_reviews"], 4)

    def test_fact_cache_and_concurrent_extraction(self):
        rows, facts, cases = _v1_fixtures()
        backend = FixtureBackend(facts, cases)
        call_count = 0
        lock = threading.Lock()
        orig_extract = backend.extract

        def counted_extract(row, aspects=None):
            nonlocal call_count
            with lock:
                call_count += 1
            return orig_extract(row, aspects=aspects)

        backend.extract = counted_extract

        # First run: cold cache, concurrent batch extraction
        first = self.run_comparison(
            rows,
            cases[0]["question"],
            backend,
            self.checkpoint,
            "cache-run-01",
            max_workers=4,
            batch_size=5,
            cache_path=self.cache_path,
        )
        self.assertEqual(first["status"], "completed")
        self.assertEqual(call_count, 14)
        self.assertEqual(first["stats"]["cache_hits"], 0)
        self.assertEqual(first["stats"]["cache_misses"], 14)

        # Second run with a brand-new run_id: should hit 100% SQLite FactCache with 0 extract calls
        second = self.run_comparison(
            rows,
            cases[0]["question"],
            backend,
            self.checkpoint,
            "cache-run-02",
            max_workers=4,
            batch_size=5,
            cache_path=self.cache_path,
        )
        self.assertEqual(second["status"], "completed")
        self.assertEqual(call_count, 14)
        self.assertEqual(second["stats"]["cache_hits"], 14)
        self.assertEqual(second["stats"]["cache_misses"], 0)


if __name__ == "__main__":
    unittest.main()
