"""FastAPI v2 routes for grounded multi-review comparison with SSE streaming and HITL resume."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import queue
import re
import time
from typing import Any, Dict, List, Optional
import uuid

from fastapi import APIRouter, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from ..comparison.backends import FixtureBackend, LLMBackend
from ..comparison.contracts import review_key, validate_reviews
from .compare_schemas import (
    CompareReviewResumeRequest,
    CompareRunResponse,
    CompareStreamRequest,
)
from .metrics import (
    COMPARE_CACHE_HITS,
    COMPARE_CACHE_MISSES,
    COMPARE_HITL_INTERRUPTS,
    COMPARE_REPAIR_TOTAL,
    COMPARE_RUN_DURATION,
)

logger = logging.getLogger(__name__)

compare_router = APIRouter(prefix="/api/v2/compare", tags=["comparison-v2"])

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLES_DIR = _PACKAGE_ROOT / "examples" / "comparison"
_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def get_runs_root() -> Path:
    root = Path(os.getenv("COMPARE_RUNS_DIR", "extract_agent_output/compare_runs"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _validate_run_id(run_id: str) -> str:
    if not _SAFE_RUN_ID.match(run_id):
        raise HTTPException(status_code=400, detail="run_id 仅允许字母、数字、点、下划线和连字符（1..128 字符）")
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


def _build_backend(backend_mode: str, sample_id: Optional[str]):
    if backend_mode == "fixture":
        reviews, facts, cases = _load_builtin_example()
        if sample_id == "demo_hitl":
            facts = deepcopy(facts)
            first_key = review_key(reviews[0])
            facts[first_key]["facts"][0]["quote"] = "模型编造的无法定位引用片段"
        return FixtureBackend(facts, cases)
    return LLMBackend()


def _execute_comparison_graph(**kwargs) -> Dict[str, Any]:
    from ..comparison.workflow import run_comparison
    return run_comparison(**kwargs)


def _record_compare_metrics(output: Dict[str, Any], duration_sec: float) -> None:
    stats = output.get("stats", {})
    cache_hits = int(stats.get("cache_hits", 0))
    cache_misses = int(stats.get("cache_misses", 0))
    repair_attempts = int(stats.get("repair_attempts", 0))
    repair_successes = int(stats.get("repair_successes", 0))
    repair_failures = max(0, repair_attempts - repair_successes)

    if cache_hits:
        COMPARE_CACHE_HITS.inc(cache_hits)
    if cache_misses:
        COMPARE_CACHE_MISSES.inc(cache_misses)
    if repair_successes:
        COMPARE_REPAIR_TOTAL.labels(outcome="success").inc(repair_successes)
    if repair_failures:
        COMPARE_REPAIR_TOTAL.labels(outcome="failed").inc(repair_failures)
    if output.get("status") == "needs_review":
        COMPARE_HITL_INTERRUPTS.inc()

    status = output.get("status", "unknown")
    COMPARE_RUN_DURATION.labels(status=status).observe(duration_sec)


def _save_run_artifacts(run_dir: Path, meta: Dict[str, Any], output: Dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in [("run_meta.json", meta), ("result.json", output)]:
        target = run_dir / name
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
    if output.get("report"):
        report_path = run_dir / "report.md"
        report_path.write_text(output["report"], encoding="utf-8")


@compare_router.get("/samples")
async def list_samples():
    """返回内置示例数据集与推荐问题，方便前端一键体验。"""
    reviews, _, cases = _load_builtin_example()
    return {
        "samples": [
            {
                "id": "demo",
                "title": "双商品充电/续航对比（15 条合成评论 · 零成本演示）",
                "description": "展示完整规划、抽取、DuckDB 聚合与点击数字高亮原文证据",
                "default_question": cases[0]["question"],
                "questions": [c["question"] for c in cases],
                "review_count": len(reviews),
                "backend": "fixture",
            },
            {
                "id": "demo_hitl",
                "title": "人工复核 HITL 演练（注入 1 条非法引用）",
                "description": "触发原文定位校验拦截，演示在线修正/排除并从 SQLite Checkpoint 恢复",
                "default_question": cases[0]["question"],
                "questions": [c["question"] for c in cases],
                "review_count": len(reviews),
                "backend": "fixture",
            },
        ]
    }


@compare_router.post("/stream")
async def compare_stream(req: CompareStreamRequest, request: Request):
    """流式执行多评论对比分析，通过 SSE 推送实时进度与最终结构化结果。"""
    trace_id = getattr(request.state, "trace_id", str(uuid.uuid4()))
    run_id = _validate_run_id(req.run_id or f"run-{uuid.uuid4().hex[:10]}")

    if req.reviews is not None:
        rows = [item.model_dump() for item in req.reviews]
    elif req.sample_id in ("demo", "demo_hitl"):
        rows, _, _ = _load_builtin_example()
    else:
        raise HTTPException(status_code=400, detail="请提供 reviews 列表，或指定 sample_id（demo / demo_hitl）")

    try:
        rows = validate_reviews(rows)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    run_dir = get_runs_root() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoints.sqlite"
    cache_path = (get_runs_root() / "fact_cache.sqlite") if req.enable_cache else None

    max_repair_rounds = (
        req.max_repair_rounds
        if req.max_repair_rounds is not None
        else (2 if req.backend == "llm" else 0)
    )
    max_workers = (
        req.max_workers
        if req.max_workers is not None
        else (4 if req.backend == "llm" else 1)
    )

    meta = {
        "run_id": run_id,
        "trace_id": trace_id,
        "question": req.question,
        "reviews": rows,
        "backend": req.backend,
        "sample_id": req.sample_id,
        "dynamic_aspects": req.dynamic_aspects,
        "aspects": req.aspects,
        "allow_single_product": req.allow_single_product,
        "max_repair_rounds": max_repair_rounds,
        "max_workers": max_workers,
        "enable_cache": req.enable_cache,
        "enable_cascade": req.enable_cascade,
        "route_threshold": req.route_threshold,
    }

    event_queue: queue.Queue = queue.Queue()

    def _on_event(evt: Dict[str, Any]) -> None:
        event_queue.put(evt)

    def _worker() -> None:
        started = time.perf_counter()
        try:
            event_queue.put({"type": "start", "run_id": run_id, "trace_id": trace_id, "total_reviews": len(rows)})
            backend = _build_backend(req.backend, req.sample_id)
            output = _execute_comparison_graph(
                rows=rows,
                question=req.question,
                backend=backend,
                checkpoint_path=checkpoint_path,
                run_id=run_id,
                dynamic_aspects=req.dynamic_aspects,
                aspects=req.aspects,
                allow_single_product=req.allow_single_product,
                max_repair_rounds=max_repair_rounds,
                max_workers=max_workers,
                cache_path=cache_path,
                enable_cascade=req.enable_cascade,
                route_threshold=req.route_threshold,
                on_event=_on_event,
            )
            elapsed_sec = time.perf_counter() - started
            output["elapsed_ms"] = round(elapsed_sec * 1000, 2)
            output["trace_id"] = trace_id
            _record_compare_metrics(output, elapsed_sec)
            _save_run_artifacts(run_dir, meta, output)
            event_queue.put({"type": "result", "data": output})
        except Exception as exc:
            logger.exception("[%s] comparison stream error", run_id)
            event_queue.put({"type": "error", "content": str(exc)})
        finally:
            event_queue.put({"type": "done", "run_id": run_id})
            event_queue.put(None)

    async def _sse_generator():
        loop = asyncio.get_running_loop()
        task = loop.run_in_executor(None, _worker)
        while True:
            evt = await asyncio.to_thread(event_queue.get)
            if evt is None:
                break
            event_type = evt.get("type", "message")
            yield {"event": event_type, "data": json.dumps(evt, ensure_ascii=False, default=str)}
        if task.done() and task.exception():
            yield {
                "event": "error",
                "data": json.dumps({"type": "error", "content": str(task.exception())}, ensure_ascii=False),
            }

    return EventSourceResponse(
        _sse_generator(),
        headers={"X-Request-ID": trace_id, "X-Run-ID": run_id},
    )


@compare_router.get("/{run_id}", response_model=CompareRunResponse)
async def get_compare_run(run_id: str):
    """查询历史或挂起中的多评论分析任务状态与结果。"""
    run_id = _validate_run_id(run_id)
    result_path = get_runs_root() / run_id / "result.json"
    if not result_path.exists():
        raise HTTPException(status_code=404, detail=f"未找到分析任务: {run_id}")
    data = json.loads(result_path.read_text(encoding="utf-8"))
    return CompareRunResponse(**{k: data.get(k) for k in CompareRunResponse.model_fields if k in data})


@compare_router.post("/{run_id}/review", response_model=CompareRunResponse)
async def resume_compare_review(run_id: str, req: CompareReviewResumeRequest, request: Request):
    """提交人工修正或排除项，从 SQLite Checkpoint 恢复挂起的分析任务。"""
    run_id = _validate_run_id(run_id)
    trace_id = getattr(request.state, "trace_id", str(uuid.uuid4()))
    run_dir = get_runs_root() / run_id
    meta_path = run_dir / "run_meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail=f"未找到分析任务元数据: {run_id}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checkpoint_path = run_dir / "checkpoints.sqlite"
    cache_path = (get_runs_root() / "fact_cache.sqlite") if meta.get("enable_cache", True) else None

    started = time.perf_counter()
    try:
        backend = _build_backend(meta["backend"], meta.get("sample_id"))
        output = await asyncio.to_thread(
            _execute_comparison_graph,
            rows=meta["reviews"],
            question=meta["question"],
            backend=backend,
            checkpoint_path=checkpoint_path,
            run_id=run_id,
            review_response={"corrections": req.corrections, "exclude": req.exclude},
            dynamic_aspects=meta.get("dynamic_aspects", False),
            aspects=meta.get("aspects"),
            allow_single_product=meta.get("allow_single_product", False),
            max_repair_rounds=meta.get("max_repair_rounds", 0),
            max_workers=meta.get("max_workers", 1),
            cache_path=cache_path,
            enable_cascade=meta.get("enable_cascade", False),
            route_threshold=meta.get("route_threshold", 0.5),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("[%s] review resume failed", run_id)
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed_sec = time.perf_counter() - started
    output["elapsed_ms"] = round(elapsed_sec * 1000, 2)
    output["trace_id"] = trace_id
    _record_compare_metrics(output, elapsed_sec)
    _save_run_artifacts(run_dir, meta, output)
    return CompareRunResponse(**{k: output.get(k) for k in CompareRunResponse.model_fields if k in output})
