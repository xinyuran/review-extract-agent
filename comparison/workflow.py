"""Checkpoint each review batch; self-repair or pause on invalid evidence rather than fabricate a report."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import inspect
import json
from pathlib import Path
import time
from typing import Callable, Iterable, Optional, TypedDict

from ..utils.json_parser import extract_json_from_response
from .analytics import compare_products, render_report
from .cache import FactCache
from .router import ReviewComplexityRouter
from .contracts import (
    ASPECTS,
    SCHEMA_VERSION,
    fingerprint,
    review_key,
    validate_aspects,
    validate_facts,
    validate_plan,
    validate_review_response,
    validate_reviews,
)


class ComparisonState(TypedDict, total=False):
    question: str
    reviews: list[dict]
    input_hash: str
    backend_mode: str
    backend_identity: dict
    dynamic_aspects: bool
    allow_single_product: bool
    candidate_aspects: list[str]
    status: str
    plan: dict
    selected: list[dict]
    cursor: int
    extractions: dict
    trace: list[dict]
    analysis: dict
    report: str


def _parse_json_payload(raw: str) -> dict:
    """Parse strict JSON first; fall back to balanced JSON extraction for chatty models."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        extracted = extract_json_from_response(raw)
        if extracted is None:
            raise
        return json.loads(extracted)


def _supports_kwarg(fn: Callable, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


def _stratified_sample(rows: list[dict], per_product: int = 15, max_total: int = 30) -> list[dict]:
    """Deterministic stratified sample across products for dynamic aspect discovery."""
    by_product: dict[str, list[dict]] = {}
    for row in rows:
        by_product.setdefault(row["product_id"], []).append(row)
    selected: list[dict] = []
    for product_id in sorted(by_product):
        group = by_product[product_id]
        if len(group) <= per_product:
            selected.extend(group)
        else:
            step = len(group) / per_product
            selected.extend(group[int(i * step)] for i in range(per_product))
    return selected[:max_total]


def build_graph(
    backend,
    checkpointer,
    *,
    max_repair_rounds: int = 0,
    max_workers: int = 1,
    batch_size: Optional[int] = None,
    fact_cache: Optional[FactCache] = None,
    router: Optional[ReviewComplexityRouter] = None,
    on_event: Optional[Callable[[dict], None]] = None,
):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    effective_workers = max(1, int(max_workers))
    effective_batch = batch_size if batch_size is not None else (1 if effective_workers == 1 else max(4, effective_workers * 2))

    def emit(event: dict) -> None:
        if on_event is not None:
            try:
                on_event(event)
            except Exception:
                pass

    def call(operation, function, *args, **kwargs):
        started = time.perf_counter()
        response = function(*args, **kwargs)
        trace = {"operation": operation, "elapsed_ms": round((time.perf_counter() - started) * 1000, 3), **response}
        return response, trace

    def discover_node(state):
        if state.get("candidate_aspects"):
            return {}
        if not state.get("dynamic_aspects"):
            return {"candidate_aspects": list(ASPECTS)}
        samples = _stratified_sample(state["reviews"])
        emit({"type": "aspect_discovery_start", "sample_count": len(samples)})
        response, trace = call("discover_aspects", backend.discover_aspects, state["question"], samples)
        if response.get("finish_reason") == "length":
            raise ValueError("方面发现输出被截断，未执行分析")
        payload = _parse_json_payload(response["content"])
        if not isinstance(payload, dict) or "aspects" not in payload:
            raise ValueError("方面发现输出必须包含 aspects 字段")
        aspects = validate_aspects(payload["aspects"])
        emit({"type": "aspects_discovered", "aspects": aspects})
        return {"candidate_aspects": aspects, "trace": state["trace"] + [trace]}

    def plan_node(state):
        candidate_aspects = state.get("candidate_aspects") or list(ASPECTS)
        if _supports_kwarg(backend.plan, "aspects"):
            response, trace = call("plan", backend.plan, state["question"], state["reviews"], aspects=candidate_aspects)
        else:
            response, trace = call("plan", backend.plan, state["question"], state["reviews"])
        if response.get("finish_reason") == "length":
            raise ValueError("计划输出被截断，未执行分析")
        allowed = None if state.get("dynamic_aspects") else candidate_aspects
        plan = validate_plan(
            _parse_json_payload(response["content"]),
            state["reviews"],
            allowed_aspects=allowed,
            allow_single_product=bool(state.get("allow_single_product", False)),
        )
        selected = [row for row in state["reviews"] if row["product_id"] in plan.get("product_ids", [])]
        emit({"type": "plan_ready", "plan": plan, "selected_count": len(selected)})
        return {
            "plan": plan,
            "selected": selected,
            "cursor": 0,
            "extractions": {},
            "status": "running" if plan["status"] == "ready" else "unsupported",
            "trace": state["trace"] + [trace],
        }

    def _extract_single(row: dict, plan_aspects: list[str], backend_identity: dict) -> tuple[str, dict, list[dict]]:
        key = review_key(row)
        traces: list[dict] = []

        decision = router.route(row, plan_aspects) if router is not None else None
        initial_tier = decision.tier if decision is not None else "strong"
        cache_identity = (
            {**backend_identity, "cascade_threshold": router.threshold}
            if router is not None
            else backend_identity
        )

        if fact_cache is not None:
            cache_key = FactCache.make_key(row, plan_aspects, cache_identity)
            cached = fact_cache.get(cache_key)
            if cached is not None:
                try:
                    raw_items = [
                        {k: item[k] for k in ("aspect", "polarity", "target", "opinion", "condition", "quote")}
                        for item in cached
                    ]
                    facts = validate_facts(row, {"facts": raw_items}, allowed_aspects=plan_aspects)
                    traces.append({
                        "operation": "extract",
                        "review_key": key,
                        "cache_hit": True,
                        "route_tier": initial_tier,
                        "backend_calls": 0,
                        "elapsed_ms": 0.0,
                    })
                    return key, {"status": "ok", "facts": facts, "cache_hit": True, "route_tier": initial_tier}, traces
                except (ValueError, TypeError, KeyError):
                    pass

        extract_kwargs: dict = {}
        if _supports_kwarg(backend.extract, "aspects"):
            extract_kwargs["aspects"] = plan_aspects
        if _supports_kwarg(backend.extract, "tier"):
            extract_kwargs["tier"] = initial_tier
        response, trace = call("extract", backend.extract, row, **extract_kwargs)
        trace["review_key"] = key
        trace["cache_hit"] = False
        trace["route_tier"] = initial_tier
        if decision is not None:
            trace["route_score"] = decision.score
            trace["route_reasons"] = decision.reasons
        traces.append(trace)

        last_raw = response["content"]
        last_error = ""
        try:
            if response.get("finish_reason") == "length":
                raise ValueError("抽取输出被截断，需要复核")
            facts = validate_facts(row, _parse_json_payload(last_raw), allowed_aspects=plan_aspects)
            if fact_cache is not None:
                fact_cache.set(FactCache.make_key(row, plan_aspects, cache_identity), facts)
            return key, {"status": "ok", "facts": facts, "route_tier": initial_tier}, traces
        except (ValueError, TypeError) as exc:
            last_error = str(exc)

        # Tier-1: Targeted Self-Repair (always escalates fast-tier failures to strong tier)
        repair_attempts = 0
        escalated = initial_tier == "fast" and max_repair_rounds > 0 and hasattr(backend, "repair")
        if max_repair_rounds > 0 and hasattr(backend, "repair"):
            for attempt in range(1, max_repair_rounds + 1):
                repair_attempts = attempt
                emit({
                    "type": "repair_attempt",
                    "review_key": key,
                    "attempt": attempt,
                    "error": last_error,
                    "escalated": escalated,
                })
                repair_kwargs: dict = {}
                if _supports_kwarg(backend.repair, "aspects"):
                    repair_kwargs["aspects"] = plan_aspects
                if _supports_kwarg(backend.repair, "tier"):
                    repair_kwargs["tier"] = "strong"
                rep_resp, rep_trace = call("repair", backend.repair, row, last_raw, last_error, **repair_kwargs)
                rep_trace["review_key"] = key
                rep_trace["attempt"] = attempt
                rep_trace["route_tier"] = "strong"
                rep_trace["escalated"] = escalated
                traces.append(rep_trace)
                last_raw = rep_resp["content"]
                try:
                    if rep_resp.get("finish_reason") == "length":
                        raise ValueError("自修复输出被截断，需要复核")
                    facts = validate_facts(row, _parse_json_payload(last_raw), allowed_aspects=plan_aspects)
                    if fact_cache is not None:
                        fact_cache.set(FactCache.make_key(row, plan_aspects, cache_identity), facts)
                    emit({"type": "repair_success", "review_key": key, "attempt": attempt, "escalated": escalated})
                    return key, {
                        "status": "ok",
                        "facts": facts,
                        "repaired": True,
                        "repair_attempts": attempt,
                        "route_tier": initial_tier,
                        "escalated": escalated,
                    }, traces
                except (ValueError, TypeError) as exc:
                    last_error = str(exc)

        return key, {
            "status": "needs_review",
            "facts": [],
            "error": last_error,
            "raw_output": last_raw,
            "repair_attempts": repair_attempts,
            "route_tier": initial_tier,
            "escalated": escalated,
        }, traces

    def extract_node(state):
        selected = state["selected"]
        cursor = state["cursor"]
        chunk = selected[cursor : cursor + effective_batch]
        plan_aspects = state["plan"]["aspects"]
        backend_identity = state["backend_identity"]

        if len(chunk) <= 1 or effective_workers == 1:
            batch_results = [_extract_single(row, plan_aspects, backend_identity) for row in chunk]
        else:
            with ThreadPoolExecutor(max_workers=min(effective_workers, len(chunk))) as pool:
                futures = [pool.submit(_extract_single, row, plan_aspects, backend_identity) for row in chunk]
                batch_results = [future.result() for future in futures]

        extractions = dict(state["extractions"])
        new_traces: list[dict] = []
        for key, result, item_traces in batch_results:
            extractions[key] = result
            new_traces.extend(item_traces)

        new_cursor = cursor + len(chunk)
        cache_hits = sum(1 for item in extractions.values() if item.get("cache_hit"))
        repaired_count = sum(1 for item in extractions.values() if item.get("repaired"))
        failed_count = sum(1 for item in extractions.values() if item.get("status") == "needs_review")
        fast_count = sum(1 for item in extractions.values() if item.get("route_tier") == "fast")
        strong_count = sum(1 for item in extractions.values() if item.get("route_tier") == "strong")
        escalated_count = sum(1 for item in extractions.values() if item.get("escalated"))
        emit({
            "type": "extract_progress",
            "completed": new_cursor,
            "total": len(selected),
            "cache_hits": cache_hits,
            "repaired": repaired_count,
            "needs_review": failed_count,
            "fast_count": fast_count,
            "strong_count": strong_count,
            "escalated_count": escalated_count,
        })
        return {
            "extractions": extractions,
            "cursor": new_cursor,
            "trace": state["trace"] + new_traces,
        }

    def review_node(state):
        failed = {key: result for key, result in state["extractions"].items() if result["status"] == "needs_review"}
        if not failed:
            return {}
        emit({"type": "needs_review", "failed_count": len(failed), "failed_keys": list(failed)})
        response = interrupt({
            "reason": "部分抽取未通过原文合约",
            "failed": failed,
            "reviews": [row for row in state["selected"] if review_key(row) in failed],
            "response_format": {"corrections": {"review_key": {"facts": []}}, "exclude": []},
        })
        updated = validate_review_response(
            state["selected"],
            state["extractions"],
            response,
            allowed_aspects=state["plan"]["aspects"],
        )
        return {
            "extractions": updated,
            "trace": state["trace"] + [{
                "operation": "human_review",
                "corrected": list(response["corrections"]),
                "excluded": response["exclude"],
                "backend_calls": 0,
            }],
        }

    def analyze_node(state):
        started = time.perf_counter()
        analysis = compare_products(
            state["reviews"],
            state["extractions"],
            state["plan"],
            allowed_aspects=state["plan"]["aspects"],
            allow_single_product=bool(state.get("allow_single_product", False)),
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        emit({"type": "aggregate_done", "groups": len(analysis["groups"]), "elapsed_ms": elapsed_ms})
        return {
            "analysis": analysis,
            "status": "completed" if analysis["complete_coverage"] else "partial",
            "trace": state["trace"] + [{
                "operation": "duckdb_aggregate",
                "backend_calls": 0,
                "elapsed_ms": elapsed_ms,
            }],
        }

    def report_node(state):
        report = render_report(state)
        emit({"type": "report_ready", "status": state.get("status", "completed")})
        return {"report": report}

    graph = StateGraph(ComparisonState)
    for name, node in [
        ("discover_aspects", discover_node),
        ("plan_query", plan_node),
        ("extract_review", extract_node),
        ("review_errors", review_node),
        ("compute", analyze_node),
        ("render", report_node),
    ]:
        graph.add_node(name, node)
    graph.add_edge(START, "discover_aspects")
    graph.add_edge("discover_aspects", "plan_query")
    graph.add_conditional_edges(
        "plan_query",
        lambda state: "extract_review" if state["plan"]["status"] == "ready" else "render",
    )
    graph.add_conditional_edges(
        "extract_review",
        lambda state: "extract_review" if state["cursor"] < len(state["selected"]) else "review_errors",
    )
    graph.add_edge("review_errors", "compute")
    graph.add_edge("compute", "render")
    graph.add_edge("render", END)
    return graph.compile(checkpointer=checkpointer)


def _compute_run_stats(output: dict) -> dict:
    trace = output.get("trace", [])
    extractions = output.get("extractions", {})
    return {
        "cache_hits": sum(1 for item in trace if item.get("operation") == "extract" and item.get("cache_hit")),
        "cache_misses": sum(1 for item in trace if item.get("operation") == "extract" and not item.get("cache_hit")),
        "repair_attempts": sum(1 for item in trace if item.get("operation") == "repair"),
        "repair_successes": sum(1 for item in extractions.values() if item.get("repaired")),
        "needs_review_count": sum(1 for item in extractions.values() if item.get("status") == "needs_review"),
        "excluded_count": sum(1 for item in extractions.values() if item.get("status") == "excluded"),
        "fast_routed_count": sum(1 for item in extractions.values() if item.get("route_tier") == "fast"),
        "strong_routed_count": sum(1 for item in extractions.values() if item.get("route_tier") == "strong"),
        "escalated_count": sum(1 for item in extractions.values() if item.get("escalated")),
    }


def run_comparison(
    rows,
    question,
    backend,
    checkpoint_path,
    run_id,
    review_response=None,
    *,
    dynamic_aspects: bool = False,
    aspects: Optional[Iterable[str]] = None,
    allow_single_product: bool = False,
    max_repair_rounds: int = 0,
    max_workers: int = 1,
    batch_size: Optional[int] = None,
    cache_path: Optional[str | Path] = None,
    enable_cascade: bool = False,
    route_threshold: float = 0.5,
    on_event: Optional[Callable[[dict], None]] = None,
):
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command

    rows = validate_reviews(rows)
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        raise ValueError("分析问题必须为 1..2000 字符")
    if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 128:
        raise ValueError("run_id 必须为 1..128 字符")

    router = ReviewComplexityRouter(threshold=route_threshold) if enable_cascade else None
    explicit_aspects = validate_aspects(list(aspects)) if aspects is not None else None
    request_hash = fingerprint({
        "schema": SCHEMA_VERSION,
        "reviews": rows,
        "question": question,
        "backend": backend.identity,
        "dynamic_aspects": dynamic_aspects,
        "aspects": explicit_aspects,
        "allow_single_product": allow_single_product,
        "enable_cascade": enable_cascade,
        "route_threshold": route_threshold if enable_cascade else None,
    })
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": len(rows) + 30}

    fact_cache = FactCache(cache_path) if cache_path is not None else None
    try:
        with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
            # Only primitive JSON-like state is needed; never enable pickle fallback.
            saver.serde = JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=[])
            graph = build_graph(
                backend,
                saver,
                max_repair_rounds=max_repair_rounds,
                max_workers=max_workers,
                batch_size=batch_size,
                fact_cache=fact_cache,
                router=router,
                on_event=on_event,
            )
            existing = graph.get_state(config)
            if existing.values and existing.values.get("input_hash") != request_hash:
                raise ValueError("相同 run_id 的问题、输入或后端身份已改变；请使用新 run_id")
            pending_review = any(task.interrupts for task in existing.tasks)
            if review_response is not None and not pending_review:
                raise ValueError("当前任务没有等待人工复核")
            if review_response is not None:
                plan_aspects = existing.values.get("plan", {}).get("aspects", ASPECTS)
                validate_review_response(
                    existing.values["selected"],
                    existing.values["extractions"],
                    review_response,
                    allowed_aspects=plan_aspects,
                )
            if existing.values and not existing.next:
                result = {**existing.values, "run_id": run_id}
                result["stats"] = _compute_run_stats(result)
                return result
            if review_response is not None:
                argument = Command(resume=review_response)
            elif existing.values:
                argument = None
            else:
                argument = {
                    "reviews": rows,
                    "question": question,
                    "input_hash": request_hash,
                    "backend_mode": backend.mode,
                    "backend_identity": backend.identity,
                    "dynamic_aspects": dynamic_aspects,
                    "allow_single_product": allow_single_product,
                    "candidate_aspects": explicit_aspects or ([] if dynamic_aspects else list(ASPECTS)),
                    "status": "running",
                    "trace": [],
                }
            output = dict(graph.invoke(argument, config=config, durability="sync"))
            interrupts = output.pop("__interrupt__", ())
            if interrupts:
                output["status"] = "needs_review"
                output["pending_review"] = [item.value for item in interrupts]
                output["report"] = render_report(output)
            output["run_id"] = run_id
            output["stats"] = _compute_run_stats(output)
            return output
    finally:
        if fact_cache is not None:
            fact_cache.close()
