import json
from types import SimpleNamespace
from unittest.mock import Mock

from extract_agent.knowledge.history import compare_history

CURRENT = {"original_text": "充电盒太大。"}
ROW = {"product_id": "p1", "review_id": "r1", "text": "通话声音清楚。",
       "source": "synthetic://r1", "uri": "viking://resources/review-history/p1/r1/r1.md"}
VALID = json.dumps({"comparisons": [{"current_quote": "充电盒太大。", "relation": "not_found", "evidence": []}]})


def response(content):
    return SimpleNamespace(content=content, finish_reason="stop", usage={"total_tokens": 10})


def test_invalid_json_gets_one_evidence_preserving_retry_and_counts_both_calls():
    generate = Mock(side_effect=[response('{"comparisons":[{"evidence"}]}'), response(VALID)])
    report = compare_history(CURRENT, [ROW], "p1", generate)
    assert report["history_status"] == "ok"
    assert report["generation_attempts"] == 2 and report["usage"]["total_tokens"] == 20
    assert len(report["validation_errors"]) == 1
    assert len(generate.call_args_list[0].args[0]) == 2
    assert len(generate.call_args_list[1].args[0]) == 4
    assert "不能新增事实或来源" in generate.call_args.args[0][-1]["content"]
    assert report["current_result"] == CURRENT


def test_two_invalid_outputs_stop_without_returning_unverified_comparisons():
    generate = Mock(return_value=response("not json"))
    report = compare_history(CURRENT, [ROW], "p1", generate)
    assert generate.call_count == 2
    assert report["history_status"] == "invalid_model_output" and report["comparisons"] == []


def test_generation_failure_preserves_current_result_without_retry_storm():
    generate = Mock(side_effect=TimeoutError("timeout"))
    report = compare_history(CURRENT, [ROW], "p1", generate)
    assert generate.call_count == 1
    assert report["history_status"] == "generation_failed" and report["current_result"] == CURRENT
