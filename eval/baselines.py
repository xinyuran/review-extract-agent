"""Three-way ablation runners: Direct Long-Context LLM, Single-Pass Pipeline, and Grounded Agent v2."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any, Dict, List

from ..comparison.analytics import compare_products
from ..comparison.contracts import review_key, validate_facts
from ..utils.json_parser import extract_json_from_response


def _extract_usage(trace_or_resp: Any) -> tuple[int, int]:
    if isinstance(trace_or_resp, list):
        p_tok = sum(int((t.get("usage") or {}).get("prompt_tokens", 0)) for t in trace_or_resp)
        c_tok = sum(int((t.get("usage") or {}).get("completion_tokens", 0)) for t in trace_or_resp)
        return p_tok, c_tok
    usage = (trace_or_resp or {}).get("usage") or {}
    return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def _extract_usage_by_model(trace_or_resp: Any) -> Dict[str, Dict[str, int]]:
    """Aggregate prompt/completion tokens keyed by actual model name."""
    items = trace_or_resp if isinstance(trace_or_resp, list) else [trace_or_resp]
    agg: Dict[str, Dict[str, int]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        usage = item.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        if p_tok == 0 and c_tok == 0:
            continue
        model = str(item.get("model") or "unknown")
        bucket = agg.setdefault(model, {"prompt_tokens": 0, "completion_tokens": 0})
        bucket["prompt_tokens"] += p_tok
        bucket["completion_tokens"] += c_tok
    return agg


def run_direct_long_context(
    rows: List[dict],
    question: str,
    aspects: List[str],
    llm_service,
) -> Dict[str, Any]:
    """Baseline 1: Stuff all reviews into a single long-context LLM prompt and ask for counts + quotes."""
    started = time.perf_counter()
    compact_rows = [
        {"product_id": r["product_id"], "review_id": r["review_id"], "text": r["text"]}
        for r in rows
    ]
    system_prompt = (
        "你是电商评论分析助手。请直接阅读全部评论，按要求输出 JSON：\n"
        '{"groups":[{"product_id":"...","aspect":"...","mention_reviews":0,"negative_reviews":0,"positive_reviews":0}],'
        '"cited_facts":[{"product_id":"...","review_id":"...","aspect":"...","polarity":"positive|negative|neutral",'
        '"target":"reviewed_product","opinion":"...","condition":"","quote":"..."}]}\n'
        "只输出 JSON，不要输出其他内容。"
    )
    user_prompt = (
        f"分析问题：{question}\n"
        f"目标方面：{json.dumps(aspects, ensure_ascii=False)}\n"
        f"评论列表（共 {len(rows)} 条）：\n"
        f"{json.dumps(compact_rows, ensure_ascii=False)}"
    )
    resp = llm_service.call_agent([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    raw = resp.content or ""
    parsed: Dict[str, Any] = {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        extracted = extract_json_from_response(raw)
        if extracted:
            parsed = json.loads(extracted)

    pred_by_key: Dict[str, List[dict]] = {}
    for item in parsed.get("cited_facts", []) or []:
        if isinstance(item, dict) and item.get("product_id") and item.get("review_id"):
            k = json.dumps([item["product_id"], str(item["review_id"])], ensure_ascii=False)
            pred_by_key.setdefault(k, []).append(item)

    p_tok, c_tok = _extract_usage({"usage": resp.usage})
    usage_by_model = _extract_usage_by_model({"model": resp.model, "usage": resp.usage})
    return {
        "mode": "direct_long_context",
        "groups": parsed.get("groups", []) or [],
        "pred_by_key": pred_by_key,
        "latencies_ms": [elapsed_ms],
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "usage_by_model": usage_by_model,
    }


def run_single_pass_pipeline(
    rows: List[dict],
    product_ids: List[str],
    aspects: List[str],
    backend,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Baseline 2: Single-pass extraction without self-repair; invalid rows are silently dropped."""
    pred_by_key: Dict[str, List[dict]] = {}
    raw_pred_by_key: Dict[str, List[dict]] = {}
    results: Dict[str, dict] = {}
    latencies_ms: List[float] = []
    p_tok_total = 0
    c_tok_total = 0
    usage_by_model: Dict[str, Dict[str, int]] = {}
    dropped = 0

    selected = [r for r in rows if r["product_id"] in product_ids]
    print(f"[single_pass] 开始并发抽取 {len(selected)} 条评论 (workers={max_workers})...", flush=True)

    def _work(row: dict):
        key = review_key(row)
        t0 = time.perf_counter()
        resp = backend.extract(row, aspects=aspects)
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        p_t, c_t = _extract_usage(resp)
        model_name = str(resp.get("model") or "unknown")
        raw = resp.get("content", "")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            ext = extract_json_from_response(raw)
            payload = json.loads(ext) if ext else {"facts": []}
        raw_facts = payload.get("facts", []) if isinstance(payload, dict) else []
        raw_facts = raw_facts if isinstance(raw_facts, list) else []
        try:
            valid = validate_facts(row, {"facts": raw_facts}, allowed_aspects=aspects)
            return key, elapsed, p_t, c_t, model_name, raw_facts, valid, False
        except (ValueError, TypeError):
            return key, elapsed, p_t, c_t, model_name, raw_facts, [], True

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_work, row) for row in selected]
        for fut in as_completed(futures):
            key, elapsed, p_t, c_t, model_name, raw_facts, valid, is_dropped = fut.result()
            latencies_ms.append(elapsed)
            p_tok_total += p_t
            c_tok_total += c_t
            if p_t or c_t:
                b = usage_by_model.setdefault(model_name, {"prompt_tokens": 0, "completion_tokens": 0})
                b["prompt_tokens"] += p_t
                b["completion_tokens"] += c_t
            raw_pred_by_key[key] = raw_facts
            pred_by_key[key] = valid
            if is_dropped:
                dropped += 1
                results[key] = {"status": "excluded", "facts": []}
            else:
                results[key] = {"status": "ok", "facts": valid}
            done += 1
            if done % 20 == 0 or done == len(selected):
                print(f"[single_pass] 进度 {done}/{len(selected)} (dropped={dropped})", flush=True)

    plan = {"status": "ready", "product_ids": product_ids, "aspects": aspects, "focus": "overview"}
    analysis = compare_products(
        rows,
        results,
        plan,
        allowed_aspects=aspects,
        allow_single_product=len(product_ids) == 1,
    )
    return {
        "mode": "single_pass_pipeline",
        "groups": analysis["groups"],
        "pred_by_key": pred_by_key,
        "raw_pred_by_key": raw_pred_by_key,
        "dropped_reviews": dropped,
        "latencies_ms": latencies_ms,
        "prompt_tokens": p_tok_total,
        "completion_tokens": c_tok_total,
        "usage_by_model": usage_by_model,
    }


def run_grounded_agent(
    rows: List[dict],
    question: str,
    product_ids: List[str],
    aspects: List[str],
    backend,
    work_dir: Path,
    run_id: str,
    *,
    max_repair_rounds: int = 2,
    max_workers: int = 4,
    enable_cascade: bool = False,
    route_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Ours: Grounded Agent v2/v3 with self-repair, SQLite FactCache, optional Model Cascade, and DuckDB aggregation."""
    from ..comparison.workflow import run_comparison

    work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = work_dir / f"{run_id}.sqlite"
    cache_path = work_dir / "eval_fact_cache.sqlite"

    mode_label = f"grounded_agent_v3_cascade(t={route_threshold})" if enable_cascade else "grounded_agent_v2"
    print(
        f"[{mode_label}] 开始分析 {len(rows)} 条评论 "
        f"(workers={max_workers}, repair={max_repair_rounds}, cascade={enable_cascade})...",
        flush=True,
    )
    def _progress(evt: dict):
        if evt.get("type") == "extract_progress":
            print(
                f"[{mode_label}] 抽取进度 {evt['completed']}/{evt['total']} "
                f"(cache_hits={evt['cache_hits']}, repaired={evt['repaired']}, "
                f"fast={evt.get('fast_count', 0)}, escalated={evt.get('escalated_count', 0)}, "
                f"needs_review={evt['needs_review']})",
                flush=True,
            )
    output = run_comparison(
        rows,
        question,
        backend,
        checkpoint,
        run_id,
        aspects=aspects,
        allow_single_product=len(product_ids) == 1,
        max_repair_rounds=max_repair_rounds,
        max_workers=max_workers,
        cache_path=cache_path,
        enable_cascade=enable_cascade,
        route_threshold=route_threshold,
        on_event=_progress,
    )

    # For automated benchmark runs, if any rows still need HITL after self-repair, record them and auto-exclude
    if output.get("status") == "needs_review":
        failed_keys = list((output.get("pending_review") or [{}])[0].get("failed", {}).keys())
        output = run_comparison(
            rows,
            question,
            backend,
            checkpoint,
            run_id,
            review_response={"corrections": {}, "exclude": failed_keys},
            aspects=aspects,
            allow_single_product=len(product_ids) == 1,
            max_repair_rounds=max_repair_rounds,
            max_workers=max_workers,
            cache_path=cache_path,
            enable_cascade=enable_cascade,
            route_threshold=route_threshold,
        )

    pred_by_key = {
        k: v.get("facts", [])
        for k, v in output.get("extractions", {}).items()
        if v.get("status") == "ok"
    }
    latencies_ms = [
        float(t.get("elapsed_ms", 0.0))
        for t in output.get("trace", [])
        if t.get("operation") in ("extract", "repair")
    ]
    trace = output.get("trace", [])
    p_tok, c_tok = _extract_usage(trace)
    usage_by_model = _extract_usage_by_model(trace)
    return {
        "mode": mode_label,
        "groups": (output.get("analysis") or {}).get("groups", []),
        "pred_by_key": pred_by_key,
        "stats": output.get("stats", {}),
        "latencies_ms": latencies_ms,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "usage_by_model": usage_by_model,
    }
