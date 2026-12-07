"""
report 子命令 — 生成知识积累分析报告

支持评论者画像、商品画像、全局概览三种报告。
"""

from typing import Optional
from pathlib import Path
import json

import typer
from rich.console import Console

console = Console()

report_app = typer.Typer(
    name="report",
    help="知识积累分析报告",
    no_args_is_help=True,
)


def _get_knowledge_manager():
    from ...knowledge import KnowledgeManager
    try:
        from ..config_loader import load_config
        cfg = load_config()
        return KnowledgeManager(cfg.KNOWLEDGE_STORE_DIR)
    except Exception:
        return KnowledgeManager()


@report_app.command(name="reviewer")
def report_reviewer(
    reviewer_id: str = typer.Argument(..., help="评论者 ID"),
) -> None:
    """生成评论者分析报告"""
    from ...knowledge.reporter import KnowledgeReporter

    km = _get_knowledge_manager()
    reporter = KnowledgeReporter(km)
    reporter.report_reviewer(reviewer_id)


@report_app.command(name="product")
def report_product(
    product_id: str = typer.Argument(..., help="商品 ID"),
) -> None:
    """生成商品分析报告"""
    from ...knowledge.reporter import KnowledgeReporter

    km = _get_knowledge_manager()
    reporter = KnowledgeReporter(km)
    reporter.report_product(product_id)


@report_app.command(name="summary")
def report_summary() -> None:
    """全局统计概览"""
    from ...knowledge.reporter import KnowledgeReporter

    km = _get_knowledge_manager()
    reporter = KnowledgeReporter(km)
    reporter.report_summary()


def _read_current_result(path: Path) -> dict:
    """Accept a single API result or the CLI's one-record result.json."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, list) and len(data) == 1:
            data = data[0]["result"]
        if not isinstance(data, dict) or not isinstance(data.get("original_text"), str) or not data["original_text"].strip():
            raise ValueError("需要单条结果对象，或仅含一条 result 记录的 CLI JSON")
        return data
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise typer.BadParameter(f"无法读取单条抽取结果：{exc}") from exc


@report_app.command(name="history")
def report_history(
    result_file: Path = typer.Argument(..., exists=True, dir_okay=False, help="已有单条抽取结果 JSON"),
    product_id: str = typer.Option(..., "--product-id", help="商品 ID"),
    history_url: str = typer.Option("http://127.0.0.1:18393", "--history-url", help="本机 OpenViking 地址"),
    history_root: str = typer.Option("viking://resources/review-history", "--history-root", help="评论归档根目录"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="已有 LLM 配置文件"),
    as_json: bool = typer.Option(False, "--json", help="输出包括原抽取结果的完整 JSON"),
) -> None:
    """实验功能：将已有抽取结果与同商品历史比较，附原文引用；不自动归档。"""
    from ...knowledge.history import render_report, validate_id
    from ...knowledge.openviking_history import OpenVikingHistory, report_with_history
    from ...llm_service.service import LLMService
    from ..config_loader import load_config

    current = _read_current_result(result_file)
    try:
        validate_id(product_id)
        store = OpenVikingHistory(history_url, history_root)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        report = report_with_history(current, product_id, store, LLMService(load_config(config_path)).call_agent)
    finally:
        store.close()
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        typer.echo(render_report(report), nl=False)
    if report["history_status"] not in ("ok", "no_history"):
        raise typer.Exit(code=1)


@report_app.command(name="archive")
def archive_review(
    result_file: Path = typer.Argument(..., exists=True, dir_okay=False, help="已有单条抽取结果 JSON"),
    product_id: str = typer.Option(..., "--product-id", help="商品 ID"),
    review_id: str = typer.Option(..., "--review-id", help="该商品下唯一评论 ID"),
    source: str = typer.Option(..., "--source", help="可追溯来源，例如 synthetic://demo/A-001"),
    history_url: str = typer.Option("http://127.0.0.1:18393", "--history-url", help="本机 OpenViking 地址"),
    history_root: str = typer.Option("viking://resources/review-history", "--history-root", help="评论归档根目录"),
) -> None:
    """实验功能：显式归档原文与抽取结果；同 ID 不同内容拒绝覆盖。"""
    import httpx
    from ...knowledge.openviking_history import OpenVikingHistory

    current = _read_current_result(result_file)
    store = None
    try:
        store = OpenVikingHistory(history_url, history_root, timeout=600)
        result = store.archive({"product_id": product_id, "review_id": review_id,
                                "source": source, "text": current["original_text"], "extraction": current})
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        typer.echo(f"归档失败（{type(exc).__name__}）：{exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        if store:
            store.close()
    typer.echo(json.dumps(result, ensure_ascii=False))
