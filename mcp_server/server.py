"""FastMCP server exposing verifiable extraction, DuckDB comparison, and HITL resume."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import uuid

from mcp.server.fastmcp import FastMCP

from ..comparison.backends import FixtureBackend, LLMBackend
from ..comparison.contracts import ASPECTS, review_key, validate_facts, validate_reviews
from ..comparison.workflow import run_comparison

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLES_DIR = _PACKAGE_ROOT / "examples" / "comparison"
_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def get_mcp_runs_root() -> Path:
    root = Path(
        os.getenv("EXTRACT_AGENT_MCP_RUNS_DIR")
        or os.getenv("COMPARE_RUNS_DIR")
        or "extract_agent_output/mcp_runs"
    )
    root.mkdir(parents=True, exist_ok=True)
    return root


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not _SAFE_RUN_ID.match(run_id):
        raise ValueError("run_id 仅允许字母、数字、点、下划线和连字符（1..128 字符）")
    return run_id


def _load_builtin_example():
    reviews = validate_reviews([
        json.loads(line)
        for line in (_EXAMPLES_DIR / "reviews.jsonl").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ])
    facts = json.loads((_EXAMPLES_DIR / "facts.json").read_text(encoding="utf-8-sig"))
    cases = json.loads((_EXAMPLES_DIR / "cases.json").read_text(encoding="utf-8-sig"))
    return reviews, facts, cases


def _parse_reviews_payload(reviews_json: str) -> List[Dict[str, Any]]:
    text = (reviews_json or "").strip()
    if not text:
        raise ValueError("reviews_json 不能为空")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return validate_reviews(rows)
    if not isinstance(parsed, list):
        raise ValueError("reviews_json 必须是 JSON 数组或 JSONL 文本")
    return validate_reviews(parsed)


def _build_backend(backend_mode: str, sample_id: Optional[str]):
    if backend_mode == "fixture":
        reviews, facts, cases = _load_builtin_example()
        if sample_id == "demo_hitl":
            facts = deepcopy(facts)
            first_key = review_key(reviews[0])
            facts[first_key]["facts"][0]["quote"] = "模型编造的无法定位引用片段"
        return FixtureBackend(facts, cases)
    if backend_mode == "llm":
        return LLMBackend()
    raise ValueError(f"不支持的 backend: {backend_mode}（仅支持 fixture 或 llm）")


def _save_run_artifacts(run_dir: Path, meta: Dict[str, Any], output: Dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in [("run_meta.json", meta), ("result.json", output)]:
        target = run_dir / name
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
    if output.get("report"):
        (run_dir / "report.md").write_text(output["report"], encoding="utf-8")


def _summarize_output(run_id: str, output: Dict[str, Any]) -> Dict[str, Any]:
    analysis = output.get("analysis") or {}
    pending_reviews: List[Dict[str, Any]] = []
    for item in output.get("pending_review") or []:
        if isinstance(item, dict):
            reason = item.get("reason", "")
            failed_map = item.get("failed") or {}
            if isinstance(failed_map, dict):
                for key, detail in failed_map.items():
                    pending_reviews.append({
                        "review_key": key,
                        "reason": reason,
                        "error": detail.get("error", "") if isinstance(detail, dict) else str(detail),
                    })
    return {
        "run_id": run_id,
        "status": output.get("status"),
        "plan": output.get("plan"),
        "groups": analysis.get("groups", []),
        "report": output.get("report", ""),
        "stats": output.get("stats", {}),
        "pending_reviews": pending_reviews,
    }


def check_facts_contract(
    reviews_json: str,
    facts_json: str,
    aspects: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """零 LLM 调用：校验评论列表与抽取事实的原文 [start, end) 6 字段硬合约。"""
    try:
        rows = _parse_reviews_payload(reviews_json)
    except Exception as exc:
        return {"valid": False, "review_count": 0, "fact_count": 0, "errors": [f"评论格式错误: {exc}"]}

    try:
        facts_map = json.loads(facts_json)
    except Exception as exc:
        return {"valid": False, "review_count": len(rows), "fact_count": 0, "errors": [f"facts_json 解析失败: {exc}"]}

    if not isinstance(facts_map, dict):
        return {
            "valid": False,
            "review_count": len(rows),
            "fact_count": 0,
            "errors": ["facts_json 必须是以 review_key 为键的 JSON 对象"],
        }

    allowed = aspects if aspects is not None else list(ASPECTS)
    errors: List[str] = []
    total_facts = 0
    for row in rows:
        k = review_key(row)
        if k not in facts_map:
            errors.append(f"{k}: 缺少对应事实记录")
            continue
        try:
            verified = validate_facts(row, facts_map[k], allowed_aspects=allowed)
            total_facts += len(verified)
        except Exception as exc:
            errors.append(f"{k}: {exc}")

    return {
        "valid": len(errors) == 0,
        "review_count": len(rows),
        "fact_count": total_facts,
        "errors": errors,
    }


def run_grounded_analysis(
    question: str,
    reviews_json: Optional[str] = None,
    sample_id: Optional[str] = None,
    backend: str = "fixture",
    enable_cascade: bool = False,
    route_threshold: float = 0.5,
    dynamic_aspects: bool = False,
    aspects: Optional[List[str]] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """运行完整可验证对比分析（支持内置 demo/demo_hitl 零成本演示或自定义评论 + 级联路由）。"""
    safe_run_id = _validate_run_id(run_id or f"mcp-{uuid.uuid4().hex[:10]}")

    if reviews_json is not None and reviews_json.strip():
        rows = _parse_reviews_payload(reviews_json)
    elif sample_id in ("demo", "demo_hitl"):
        rows, _, _ = _load_builtin_example()
    else:
        raise ValueError("请提供 reviews_json，或指定 sample_id（demo / demo_hitl）")

    runs_root = get_mcp_runs_root()
    run_dir = runs_root / safe_run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoints.sqlite"
    cache_path = runs_root / "fact_cache.sqlite"

    engine_backend = _build_backend(backend, sample_id)
    meta = {
        "run_id": safe_run_id,
        "question": question,
        "reviews": rows,
        "backend": backend,
        "sample_id": sample_id,
        "dynamic_aspects": dynamic_aspects,
        "aspects": aspects,
        "enable_cascade": enable_cascade,
        "route_threshold": route_threshold,
        "max_repair_rounds": 0 if backend == "fixture" else 2,
        "max_workers": 1 if backend == "fixture" else 4,
    }
    output = run_comparison(
        rows=rows,
        question=question,
        backend=engine_backend,
        checkpoint_path=checkpoint_path,
        run_id=safe_run_id,
        dynamic_aspects=dynamic_aspects,
        aspects=aspects,
        max_repair_rounds=meta["max_repair_rounds"],
        max_workers=meta["max_workers"],
        cache_path=cache_path,
        enable_cascade=enable_cascade,
        route_threshold=route_threshold,
    )
    _save_run_artifacts(run_dir, meta, output)
    return _summarize_output(safe_run_id, output)


def resume_hitl_review(
    run_id: str,
    corrections_json: str = "{}",
    exclude_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """提交人工修正或排除项，从 SQLite Checkpoint 恢复挂起的 HITL 分析任务。"""
    safe_run_id = _validate_run_id(run_id)
    runs_root = get_mcp_runs_root()
    run_dir = runs_root / safe_run_id
    meta_path = run_dir / "run_meta.json"
    if not meta_path.exists():
        raise ValueError(f"未找到分析任务元数据: {safe_run_id}")

    try:
        corrections = json.loads(corrections_json or "{}")
    except Exception as exc:
        raise ValueError(f"corrections_json 解析失败: {exc}") from exc
    if not isinstance(corrections, dict):
        raise ValueError("corrections_json 必须是 JSON 对象")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checkpoint_path = run_dir / "checkpoints.sqlite"
    cache_path = runs_root / "fact_cache.sqlite"
    engine_backend = _build_backend(meta["backend"], meta.get("sample_id"))

    output = run_comparison(
        rows=meta["reviews"],
        question=meta["question"],
        backend=engine_backend,
        checkpoint_path=checkpoint_path,
        run_id=safe_run_id,
        review_response={"corrections": corrections, "exclude": list(exclude_keys or [])},
        dynamic_aspects=meta.get("dynamic_aspects", False),
        aspects=meta.get("aspects"),
        max_repair_rounds=meta.get("max_repair_rounds", 0),
        max_workers=meta.get("max_workers", 1),
        cache_path=cache_path,
        enable_cascade=meta.get("enable_cascade", False),
        route_threshold=meta.get("route_threshold", 0.5),
    )
    _save_run_artifacts(run_dir, meta, output)
    return _summarize_output(safe_run_id, output)


def read_samples_resource() -> str:
    """列出内置零成本演示样板的元数据。"""
    reviews, _, cases = _load_builtin_example()
    payload = {
        "samples": [
            {
                "id": "demo",
                "title": "双商品充电/续航对比（15 条合成评论 · 零成本演示）",
                "default_question": cases[0]["question"],
                "review_count": len(reviews),
                "backend": "fixture",
            },
            {
                "id": "demo_hitl",
                "title": "人工复核 HITL 演练（注入 1 条非法引用）",
                "default_question": cases[0]["question"],
                "review_count": len(reviews),
                "backend": "fixture",
            },
        ]
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def read_run_report(run_id: str) -> str:
    """按 run_id 读取历史运行的 Markdown 分析报告。"""
    safe_run_id = _validate_run_id(run_id)
    report_path = get_mcp_runs_root() / safe_run_id / "report.md"
    if not report_path.exists():
        raise ValueError(f"未找到 run_id={safe_run_id} 对应的分析报告")
    return report_path.read_text(encoding="utf-8")


def create_mcp_server(*, host: str = "127.0.0.1", port: int = 8001) -> FastMCP:
    server = FastMCP("extract-agent", host=host, port=port)
    server.tool()(check_facts_contract)
    server.tool()(run_grounded_analysis)
    server.tool()(resume_hitl_review)
    server.resource("extract://samples")(read_samples_resource)
    server.resource("extract://runs/{run_id}/report")(read_run_report)
    return server


mcp = create_mcp_server()
