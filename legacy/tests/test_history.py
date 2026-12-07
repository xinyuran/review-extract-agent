import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from extract_agent.knowledge.history import compare_history, comparison_messages, render_report, validate_comparisons, validate_id
from extract_agent.knowledge.openviking_history import ARCHIVE_HEADER, OpenVikingHistory, report_with_history

ROW = {"product_id": "p1", "review_id": "r1", "text": "开启降噪后续航四小时。",
       "source": "synthetic://r1", "uri": "viking://resources/review-history/p1/r1/r1.md"}
CURRENT = {"original_text": "关闭降噪后续航八小时。", "keywords": [{"keyword": "续航"}]}


def payload(**changes):
    item = {"current_quote": CURRENT["original_text"], "relation": "different_conditions",
            "evidence": [{"review_id": "r1", "quote": ROW["text"]}]}
    item.update(changes)
    return json.dumps({"comparisons": [item]}, ensure_ascii=False)


def test_report_keeps_current_result_and_binds_quotes_to_source():
    before = copy.deepcopy(CURRENT)
    generate = Mock(return_value=SimpleNamespace(content=payload(), finish_reason="stop", usage={"total_tokens": 12}))
    report = compare_history(CURRENT, [ROW], "p1", generate)
    assert CURRENT == before == report["current_result"]
    report["current_result"]["keywords"].clear()
    assert CURRENT == before
    assert report["comparisons"][0]["evidence"][0]["uri"] == ROW["uri"]
    assert "不能直接判为矛盾" in render_report(report)


@pytest.mark.parametrize("changes", [
    {"current_quote": "没有出现过的事实"},
    {"evidence": [{"review_id": "other", "quote": ROW["text"]}]},
    {"evidence": [{"review_id": "r1", "quote": "续航十二小时"}]},
    {"relation": "consistent", "evidence": []},
    {"relation": "not_found"},
    {"relation": "new_global_problem"},
    {"current_quote": ""},
])
def test_invalid_evidence_is_rejected(changes):
    with pytest.raises(ValueError):
        validate_comparisons(payload(**changes), CURRENT["original_text"], [ROW])


def test_truncated_or_non_json_output_is_never_presented_as_report():
    for content, reason in ((payload(), "length"), ("```json\n{}\n```", "stop")):
        report = compare_history(CURRENT, [ROW], "p1", lambda _: SimpleNamespace(content=content, finish_reason=reason, usage={}))
        assert report["history_status"] == "invalid_model_output" and not report["comparisons"]


def test_no_history_and_service_failure_are_distinct_and_do_not_call_llm():
    generate = Mock()
    report = compare_history(CURRENT, [], "p1", generate)
    assert report["history_status"] == "no_history"
    store = Mock()
    store.find.side_effect = httpx.ConnectError("down")
    failed = report_with_history(CURRENT, "p1", store, generate)
    assert failed["history_status"] == "history_unavailable"
    assert failed["current_result"] == CURRENT
    generate.assert_not_called()


@pytest.mark.parametrize("value", ["..", "../p2", "p1/p2", "p1%2fp2", "p1\n", "", "p" * 65])
def test_path_injection_ids_rejected(value):
    with pytest.raises(ValueError):
        validate_id(value)


def test_cross_product_or_duplicate_evidence_rejected_before_generation():
    for rows in ([{**ROW, "product_id": "p2"}], [ROW, ROW]):
        with pytest.raises(ValueError):
            comparison_messages(CURRENT["original_text"], rows, "p1")


def test_archive_duplicate_is_noop_and_conflict_is_not_overwritten():
    store = OpenVikingHistory()
    row = {k: v for k, v in ROW.items() if k != "uri"}
    body = ARCHIVE_HEADER + json.dumps(row, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    store.request = Mock(return_value=body)
    assert store.archive(row)["status"] == "existing"
    assert store.request.call_count == 1
    with pytest.raises(ValueError, match="拒绝覆盖"):
        store.archive({**row, "text": "新内容"})
    assert all(call.args[0] == "GET" for call in store.request.call_args_list)
    store.close()


def test_retrieval_checks_uri_and_embedded_product_not_only_prefix():
    store = OpenVikingHistory()
    for uri, row in ((ROW["uri"].replace("p1/", "p10/"), ROW), (ROW["uri"], {**ROW, "product_id": "p2"})):
        store.request = Mock(return_value={"resources": [{"uri": uri, "content": ARCHIVE_HEADER + json.dumps(row)}]})
        with pytest.raises(ValueError):
            store.find("p1", "续航")
    store.close()


def test_same_text_different_review_ids_are_not_deduplicated():
    store = OpenVikingHistory()
    rows = [ROW, {**ROW, "review_id": "r2", "uri": ROW["uri"].replace("r1", "r2")}]
    store.request = Mock(return_value={"resources": [{"uri": r["uri"], "content": ARCHIVE_HEADER + json.dumps(r)} for r in rows]})
    assert [r["review_id"] for r in store.find("p1", "续航")] == ["r1", "r2"]
    store.close()


@pytest.mark.parametrize("root", ["viking://resources/a/../b", "viking://resources/a%2fb", "viking://resources/a?query"])
def test_archive_root_rejects_traversal_and_encoded_segments(root):
    with pytest.raises(ValueError):
        OpenVikingHistory(root_uri=root)


def test_archive_does_not_report_success_after_index_queue_error():
    store = OpenVikingHistory()
    request = httpx.Request("GET", "http://127.0.0.1:18393/api/v1/content/read")
    missing = httpx.HTTPStatusError("missing", request=request, response=httpx.Response(404))
    store.request = Mock(side_effect=[missing, {"temp_file_id": "temp"},
        {"status": "success", "errors": [], "queue_status": {"Embedding": {"error_count": 1}}}])
    with pytest.raises(ValueError, match="后台"):
        store.archive({k: v for k, v in ROW.items() if k != "uri"})
    store.close()
