"""Engineering checks for evidence, denominators, product scope and persisted recovery."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from extract_agent.comparison.contracts import (
    fingerprint, review_key, validate_facts, validate_plan, validate_review_response, validate_reviews,
)
from extract_agent.comparison.backends import FixtureBackend

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/comparison"
HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None
HAS_GRAPH = importlib.util.find_spec("langgraph") is not None


def fixtures():
    rows = validate_reviews([json.loads(line) for line in (EXAMPLES / "reviews.jsonl").read_text(encoding="utf-8").splitlines()])
    facts = json.loads((EXAMPLES / "facts.json").read_text(encoding="utf-8"))
    cases = json.loads((EXAMPLES / "cases.json").read_text(encoding="utf-8"))
    return rows, facts, cases


def extracted(rows, facts, products=("A", "B")):
    return {review_key(row): {"status": "ok", "facts": validate_facts(row, facts[review_key(row)])}
            for row in rows if row["product_id"] in products}


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.facts, self.cases = fixtures()

    def test_fixture_grounding_and_unicode_positions(self):
        self.assertEqual(len(self.rows), 15)
        self.assertEqual(sum(len(validate_facts(row, self.facts[review_key(row)])) for row in self.rows), 24)
        row = next(row for row in self.rows if row["product_id"] == "B" and row["review_id"] == "007")
        grounded = validate_facts(row, self.facts[review_key(row)])
        for fact in grounded:
            self.assertEqual(row["text"][fact["start"]:fact["end"]], fact["quote"])
        self.assertEqual(grounded[1]["start"], 6)

    def test_duplicate_record_rejected_but_cross_product_id_allowed(self):
        self.assertEqual(len(validate_reviews([self.rows[0], self.rows[7]])), 2)
        with self.assertRaises(ValueError):
            validate_reviews([self.rows[0], self.rows[0]])

    def test_review_fields_reject_invalid_or_extra_data(self):
        for field, value in [("text", ""), ("text", 1), ("source", None), ("instructions", "delete data")]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_reviews([{**self.rows[0], field: value}])

    def test_missing_and_ambiguous_quotes_rejected(self):
        row = self.rows[0]
        payload = deepcopy(self.facts[review_key(row)])
        payload["facts"][0]["quote"] = "模型编造的原文"
        with self.assertRaises(ValueError):
            validate_facts(row, payload)
        repeated = next(row for row in self.rows if row["product_id"] == "A" and row["review_id"] == "007")
        payload = deepcopy(self.facts[review_key(repeated)])
        payload["facts"][0]["quote"] = "充电发热"
        with self.assertRaises(ValueError):
            validate_facts(repeated, payload)

    def test_opinion_and_condition_cannot_be_invented(self):
        for field in ("opinion", "condition"):
            payload = deepcopy(self.facts[review_key(self.rows[0])])
            payload["facts"][0][field] = "高温天气"
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_facts(self.rows[0], payload)

    def test_duplicate_fact_deduplicated_and_other_target_retained(self):
        row = self.rows[0]
        payload = deepcopy(self.facts[review_key(row)])
        payload["facts"].append(payload["facts"][0])
        self.assertEqual(len(validate_facts(row, payload)), 2)
        other = next(row for row in self.rows if row["product_id"] == "A" and row["review_id"] == "005")
        self.assertEqual(validate_facts(other, self.facts[review_key(other)])[0]["target"], "other_product")

    def test_plan_cannot_select_unknown_scope_or_inject_sql(self):
        plan = self.cases[0]["plan"]
        for change in [{"product_ids": ["A", "missing"]}, {"product_ids": ["A", "A"]},
                       {"aspects": ["外观"]}, {"sql": "DROP TABLE reviews"}, {"focus": "delete"}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_plan({**plan, **change}, self.rows)
        self.assertEqual(validate_plan({"status": "unsupported", "reason": "需要两个商品"}, self.rows)["status"], "unsupported")

    def test_review_response_requires_complete_explicit_resolution(self):
        results = extracted(self.rows, self.facts)
        key = review_key(self.rows[0])
        results[key] = {"status": "needs_review", "facts": [], "error": "invalid"}
        with self.assertRaises(ValueError):
            validate_review_response(self.rows, results, {"corrections": {}, "exclude": []})
        fixed = validate_review_response(self.rows, results, {"corrections": {key: self.facts[key]}, "exclude": []})
        self.assertEqual(fixed[key]["status"], "ok")
        excluded = validate_review_response(self.rows, results, {"corrections": {}, "exclude": [key]})
        self.assertEqual(excluded[key]["status"], "excluded")
        with self.assertRaises(ValueError):
            validate_review_response(self.rows, results, {"corrections": {key: self.facts[key]}, "exclude": [key]})


@unittest.skipUnless(HAS_DUCKDB, "DuckDB not installed; query tests are NOT validated")
class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.facts, self.cases = fixtures()
        self.results = extracted(self.rows, self.facts)
        from extract_agent.comparison.analytics import compare_products
        self.compare = compare_products

    def test_all_counts_match_independently_authored_expectations(self):
        result = self.compare(self.rows, self.results, self.cases[0]["plan"])
        expected = json.loads((EXAMPLES / "expected.json").read_text(encoding="utf-8"))
        self.assertEqual(len(result["groups"]), 4)
        for group in result["groups"]:
            for key, value in expected[group["product_id"] + "/" + group["aspect"]].items():
                self.assertEqual(group[key], value, (group["product_id"], group["aspect"], key))
            self.assertEqual(group["analyzed_reviews"], 7)
        self.assertEqual(result["ignored_other_or_uncertain_target_facts"], 1)

    def test_conditions_count_distinct_reviews_not_fact_mentions(self):
        result = self.compare(self.rows, self.results, self.cases[1]["plan"])
        first = result["groups"][0]
        conditions = {entry["condition"]: entry["review_count"] for entry in first["negative_conditions"]}
        self.assertEqual(first["negative_reviews"], 4)
        self.assertEqual(conditions["半小时"], 2)
        self.assertEqual(conditions["一小时"], 1)
        self.assertEqual(first["positive_reviews"], 3)
        self.assertEqual(first["mention_reviews"], 6)

    def test_excluded_and_zero_coverage_have_explicit_denominators(self):
        key = review_key(self.rows[0])
        self.results[key] = {"status": "excluded", "facts": []}
        result = self.compare(self.rows, self.results, self.cases[0]["plan"])
        first = result["groups"][0]
        self.assertEqual((first["total_reviews"], first["analyzed_reviews"], first["negative_reviews"]), (7, 6, 3))
        self.assertEqual(first["negative_share_of_analyzed"], 0.5)
        self.assertFalse(result["complete_coverage"])
        for row in self.rows:
            if row["product_id"] == "A":
                self.results[review_key(row)] = {"status": "excluded", "facts": []}
        first = self.compare(self.rows, self.results, self.cases[0]["plan"])["groups"][0]
        self.assertIsNone(first["negative_share_of_analyzed"])
        self.assertEqual(first["evidence_status"], "no_observed_evidence")

    def test_foreign_missing_or_forged_evidence_rejected(self):
        with self.assertRaises(ValueError):
            self.compare(self.rows, {**self.results, "foreign": {"status": "ok", "facts": []}}, self.cases[0]["plan"])
        key = review_key(self.rows[0])
        self.results[key]["facts"][0]["source"] = "synthetic://forged"
        with self.assertRaises(ValueError):
            self.compare(self.rows, self.results, self.cases[0]["plan"])

    def test_no_mention_is_not_a_zero_problem_claim(self):
        rows = [self.rows[3], self.rows[11]]
        results = {review_key(row): {"status": "ok", "facts": []} for row in rows}
        output = self.compare(rows, results, self.cases[0]["plan"])
        self.assertTrue(all(group["evidence_status"] == "no_observed_evidence" for group in output["groups"]))
        from extract_agent.comparison.analytics import render_report
        report = render_report({"analysis": output, "backend_mode": "fixture", "question": "test"})
        self.assertIn("未提及不等于不存在问题", report)

    def test_product_ids_are_parameters_and_html_is_escaped(self):
        name = "A'); DROP TABLE facts; --"
        rows = [{**row, "product_id": name if row["product_id"] == "A" else row["product_id"]} for row in self.rows]
        payload = {review_key(new): self.facts[review_key(old)] for old, new in zip(self.rows, rows)}
        results = extracted(rows, payload, (name, "B"))
        plan = {**self.cases[0]["plan"], "product_ids": [name, "B"]}
        output = self.compare(rows, results, plan)
        self.assertEqual(output["groups"][0]["negative_reviews"], 4)
        from extract_agent.comparison.analytics import render_report
        report = render_report({"analysis": output, "backend_mode": "fixture", "question": "<script>alert(1)</script>"})
        self.assertNotIn("<script>", report)


@unittest.skipUnless(HAS_DUCKDB and HAS_GRAPH, "LangGraph/DuckDB not installed; persistence tests are NOT validated")
class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.facts, self.cases = fixtures()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.checkpoint = Path(self.tmp.name) / "state.sqlite"
        from extract_agent.comparison.workflow import run_comparison
        self.run_comparison = run_comparison

    def run_case(self, backend, case=0, response=None):
        return self.run_comparison(self.rows, self.cases[case]["question"], backend, self.checkpoint, "test-run", response)

    def test_real_graph_and_duckdb_complete_without_model_calls(self):
        output = self.run_case(FixtureBackend(self.facts, self.cases))
        self.assertEqual(output["status"], "completed")
        self.assertEqual(sum(event.get("backend_calls", 0) for event in output["trace"]), 0)
        self.assertEqual(len(output["extractions"]), 14)
        self.assertIn("未调用模型", output["report"])

    def test_fresh_connection_resumes_after_failure_without_repeating_completed_reviews(self):
        first = FixtureBackend(self.facts, self.cases)
        original = first.extract
        calls = []
        def crash_on_third(row):
            calls.append(review_key(row))
            if len(calls) == 3:
                raise RuntimeError("simulated transport interruption")
            return original(row)
        first.extract = crash_on_third
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            self.run_case(first)
        second = FixtureBackend(self.facts, self.cases)
        resumed, extract = [], second.extract
        def record(row):
            resumed.append(review_key(row))
            return extract(row)
        def unexpected_plan(*args):
            raise AssertionError("completed plan must not be repeated")
        second.plan, second.extract = unexpected_plan, record
        result = self.run_case(second)
        self.assertEqual(result["status"], "completed")
        self.assertFalse(set(calls[:2]) & set(resumed))
        self.assertEqual(len(resumed), 12)
        second.extract = lambda row: self.fail("completed run must not re-extract")
        self.assertEqual(self.run_case(second)["status"], "completed")

    def test_input_identity_changes_rejected(self):
        backend = FixtureBackend(self.facts, self.cases)
        self.run_case(backend)
        with self.assertRaisesRegex(ValueError, "run_id"):
            self.run_case(backend, case=1)

    def test_invalid_evidence_interrupt_then_correction(self):
        facts = deepcopy(self.facts)
        key = review_key(self.rows[0])
        facts[key]["facts"][0]["quote"] = "fabricated"
        backend = FixtureBackend(facts, self.cases)
        pending = self.run_case(backend)
        self.assertEqual(pending["status"], "needs_review")
        self.assertNotIn("analysis", pending)
        with self.assertRaises(ValueError):
            self.run_case(backend, response={"corrections": {}, "exclude": []})
        result = self.run_case(backend, response={"corrections": {key: self.facts[key]}, "exclude": []})
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["analysis"]["groups"][0]["negative_reviews"], 4)
        self.assertEqual(sum(event["operation"] == "extract" for event in result["trace"]), 14)

    def test_truncated_valid_json_requires_review_and_explicit_exclusion(self):
        backend = FixtureBackend(self.facts, self.cases)
        original, key = backend.extract, review_key(self.rows[0])
        def truncated(row):
            result = original(row)
            if review_key(row) == key:
                result["finish_reason"] = "length"
            return result
        backend.extract = truncated
        self.assertEqual(self.run_case(backend)["status"], "needs_review")
        result = self.run_case(backend, response={"corrections": {}, "exclude": [key]})
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["analysis"]["groups"][0]["analyzed_reviews"], 6)

    def test_unsupported_question_does_not_extract(self):
        backend = FixtureBackend(self.facts, self.cases)
        backend.extract = lambda row: self.fail("unsupported plan must not extract")
        output = self.run_comparison(self.rows, "预测下个月销量", backend, self.checkpoint, "unsupported")
        self.assertEqual(output["status"], "unsupported")
        self.assertNotIn("analysis", output)


if __name__ == "__main__":
    unittest.main()
