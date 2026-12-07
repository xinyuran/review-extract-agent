import json
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from extract_agent.cli.main import app

runner = CliRunner()


@pytest.fixture
def result_file(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps([{"result": {"original_text": "声音清楚", "keywords": []}}]), encoding="utf-8")
    return path


def test_history_command_preserves_existing_result_and_does_not_archive(result_file):
    store = Mock()
    store.find.return_value = []
    with patch("extract_agent.knowledge.openviking_history.OpenVikingHistory", return_value=store), \
         patch("extract_agent.llm_service.service.LLMService") as service, \
         patch("extract_agent.cli.config_loader.load_config"):
        result = runner.invoke(app, ["report", "history", str(result_file), "--product-id", "p1", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["history_status"] == "no_history"
    assert data["current_result"] == {"original_text": "声音清楚", "keywords": []}
    service.return_value.call_agent.assert_not_called()
    store.archive.assert_not_called()
    store.close.assert_called_once()


def test_history_service_error_keeps_current_result_and_exits_nonzero(result_file):
    import httpx
    store = Mock()
    store.find.side_effect = httpx.ConnectError("not running")
    with patch("extract_agent.knowledge.openviking_history.OpenVikingHistory", return_value=store), \
         patch("extract_agent.llm_service.service.LLMService"), \
         patch("extract_agent.cli.config_loader.load_config"):
        result = runner.invoke(app, ["report", "history", str(result_file), "--product-id", "p1", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.output)["history_status"] == "history_unavailable"
    assert json.loads(result.output)["current_result"]["original_text"] == "声音清楚"


def test_archive_command_sends_original_text_extraction_and_provenance(result_file):
    store = Mock()
    store.archive.return_value = {"status": "created", "uri": "viking://resources/test/p1/r1/r1.md"}
    with patch("extract_agent.knowledge.openviking_history.OpenVikingHistory", return_value=store):
        result = runner.invoke(app, ["report", "archive", str(result_file), "--product-id", "p1", "--review-id", "r1", "--source", "synthetic://test/r1"])
    assert result.exit_code == 0, result.output
    row = store.archive.call_args.args[0]
    assert row["text"] == row["extraction"]["original_text"] == "声音清楚"
    assert row["source"] == "synthetic://test/r1"
    store.close.assert_called_once()


def test_multiple_results_are_rejected_without_silent_first_row_selection(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps([{"result": {"original_text": "a"}}, {"result": {"original_text": "b"}}]))
    result = runner.invoke(app, ["report", "history", str(path), "--product-id", "p1"])
    assert result.exit_code != 0
    assert "单条" in result.output


def test_invalid_product_is_rejected_before_network(result_file):
    with patch("extract_agent.knowledge.openviking_history.OpenVikingHistory") as store:
        result = runner.invoke(app, ["report", "history", str(result_file), "--product-id", "../other"])
    assert result.exit_code != 0
    store.assert_not_called()
