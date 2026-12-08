"""Validate source records and ground extracted facts before aggregation."""
from __future__ import annotations

import hashlib
import json
from typing import Iterable, Optional

SCHEMA_VERSION = "review-analysis-v2"
ASPECTS = ("充电", "续航")
POLARITIES = ("positive", "negative", "neutral")
TARGETS = ("reviewed_product", "other_product", "uncertain")
MAX_DYNAMIC_ASPECTS = 8
MAX_PRODUCTS = 5


def fingerprint(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def review_key(row: dict) -> str:
    return json.dumps([row["product_id"], row["review_id"]], ensure_ascii=False)


def validate_aspects(aspects: list, max_aspects: int = MAX_DYNAMIC_ASPECTS) -> list[str]:
    """Validate a dynamic aspect list (1..max_aspects unique non-empty labels)."""
    if (not isinstance(aspects, list) or not 1 <= len(aspects) <= max_aspects
            or any(not isinstance(value, str) or not value.strip() or len(value.strip()) > 20 for value in aspects)):
        raise ValueError(f"方面列表必须包含 1..{max_aspects} 个 1..20 字符的非空字符串")
    normalized = [value.strip() for value in aspects]
    if len(set(normalized)) != len(normalized):
        raise ValueError("方面列表不能包含重复项")
    return normalized


def build_facts_json_schema(allowed_aspects: Optional[Iterable[str]] = None) -> dict:
    """Build an OpenAI/DashScope/vLLM compatible json_schema response_format for fact extraction."""
    if allowed_aspects is not None:
        normalized_aspects = validate_aspects(list(allowed_aspects))
        aspect_prop: dict = {"type": "string", "enum": normalized_aspects}
    else:
        aspect_prop = {"type": "string", "minLength": 1, "maxLength": 20}

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "review_facts_extraction",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["facts"],
                "properties": {
                    "facts": {
                        "type": "array",
                        "maxItems": 32,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["aspect", "polarity", "target", "opinion", "condition", "quote"],
                            "properties": {
                                "aspect": aspect_prop,
                                "polarity": {"type": "string", "enum": list(POLARITIES)},
                                "target": {"type": "string", "enum": list(TARGETS)},
                                "opinion": {"type": "string"},
                                "condition": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                        },
                    }
                },
            },
        },
    }


def validate_reviews(rows: list) -> list[dict]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= 1000:
        raise ValueError("输入必须包含 1..1000 条评论")
    seen = set()
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"product_id", "review_id", "source", "text"}:
            raise ValueError("评论必须且只能包含 product_id/review_id/source/text")
        if any(not isinstance(value, str) or not value.strip() for value in row.values()):
            raise ValueError("评论字段必须是非空字符串")
        if len(row["text"]) > 8000 or len(row["source"]) > 2000:
            raise ValueError("单条评论最多 8000 字符，source 最多 2000 字符")
        if any(len(row[key]) > 128 for key in ("product_id", "review_id")):
            raise ValueError("商品和评论 ID 最多 128 字符")
        key = review_key(row)
        if key in seen:
            raise ValueError("重复的商品/评论 ID；拒绝重复计数")
        seen.add(key)
        result.append(dict(row))
    return sorted(result, key=review_key)


def validate_plan(
    plan: dict,
    rows: list[dict],
    allowed_aspects: Optional[Iterable[str]] = ASPECTS,
    allow_single_product: bool = False,
) -> dict:
    if not isinstance(plan, dict):
        raise ValueError("分析计划必须为对象")
    if plan.get("status") == "unsupported":
        if set(plan) != {"status", "reason"} or not isinstance(plan["reason"], str) or not plan["reason"].strip():
            raise ValueError("不支持的任务必须提供 reason")
        return plan
    if set(plan) != {"status", "product_ids", "aspects", "focus"} or plan["status"] != "ready":
        raise ValueError("计划字段或状态无效")
    product_ids = plan["product_ids"]
    known_products = {row["product_id"] for row in rows}
    min_products = 1 if allow_single_product else 2
    max_products = MAX_PRODUCTS if allow_single_product else 2
    if (not isinstance(product_ids, list)
            or not min_products <= len(product_ids) <= max_products
            or any(not isinstance(value, str) for value in product_ids)
            or len(set(product_ids)) != len(product_ids)
            or not set(product_ids) <= known_products):
        raise ValueError(
            f"本版必须选择输入中 {min_products}..{max_products} 个不同商品"
            if allow_single_product else "本版必须选择输入中两个不同商品"
        )
    aspects = validate_aspects(plan["aspects"])
    if allowed_aspects is not None:
        allowed_set = set(allowed_aspects)
        if any(value not in allowed_set for value in aspects):
            raise ValueError(f"方面超出允许范围: {sorted(allowed_set)}")
    if plan["focus"] not in ("overview", "conditions", "evidence"):
        raise ValueError("focus 必须为 overview/conditions/evidence")
    return {**plan, "aspects": aspects}


def validate_facts(
    row: dict,
    payload: dict,
    allowed_aspects: Optional[Iterable[str]] = ASPECTS,
) -> list[dict]:
    if not isinstance(payload, dict) or set(payload) != {"facts"}:
        raise ValueError("抽取输出必须且只能包含 facts")
    if not isinstance(payload["facts"], list) or len(payload["facts"]) > 32:
        raise ValueError("每条评论最多 32 条事实")
    allowed_set = set(allowed_aspects) if allowed_aspects is not None else None
    facts, seen = [], set()
    fields = {"aspect", "polarity", "target", "opinion", "condition", "quote"}
    for item in payload["facts"]:
        if not isinstance(item, dict) or set(item) != fields or any(not isinstance(v, str) for v in item.values()):
            raise ValueError("事实字段、类型或数量不符合事实合约")
        aspect = item["aspect"].strip()
        if not aspect or len(aspect) > 20:
            raise ValueError("事实 aspect 必须为 1..20 字符的非空字符串")
        if allowed_set is not None and aspect not in allowed_set:
            raise ValueError(f"事实包含未在计划中的方面: {aspect}")
        if item["polarity"] not in POLARITIES or item["target"] not in TARGETS:
            raise ValueError("事实包含未知情感或评价对象")
        quote = item["quote"]
        start = row["text"].find(quote)
        if not quote.strip() or start < 0:
            raise ValueError("引用不是原文连续片段")
        if row["text"].find(quote, start + 1) >= 0:
            raise ValueError("引用位置不唯一，请提供包含更多上下文的原文")
        if not item["opinion"].strip() or item["opinion"] not in quote:
            raise ValueError("观点必须是引用内的原文片段")
        if item["condition"] and (not item["condition"].strip() or item["condition"] not in quote):
            raise ValueError("条件必须是引用内的原文片段，未说明时留空")
        normalized_item = {**item, "aspect": aspect}
        fact_id = fingerprint({"review": review_key(row), **normalized_item})
        if fact_id in seen:
            continue
        seen.add(fact_id)
        facts.append({**normalized_item, "fact_id": fact_id, "product_id": row["product_id"],
                      "review_id": row["review_id"], "source": row["source"],
                      "start": start, "end": start + len(quote)})
    return facts


def validate_review_response(
    rows: list[dict],
    results: dict,
    response: dict,
    allowed_aspects: Optional[Iterable[str]] = ASPECTS,
) -> dict:
    """Resolve every failed extraction through correction or explicit exclusion."""
    if not isinstance(response, dict) or set(response) != {"corrections", "exclude"}:
        raise ValueError("复核结果需要 corrections 对象和 exclude 列表")
    corrections, excluded = response["corrections"], response["exclude"]
    if (not isinstance(corrections, dict) or not isinstance(excluded, list)
            or any(not isinstance(key, str) for key in excluded) or len(set(excluded)) != len(excluded)):
        raise ValueError("复核字段类型或排除列表无效")
    failed = {key for key, value in results.items() if value["status"] == "needs_review"}
    if set(corrections) & set(excluded) or set(corrections) | set(excluded) != failed:
        raise ValueError("每条待复核评论必须且只能被修正或明确排除")
    by_key = {review_key(row): row for row in rows}
    updated = dict(results)
    for key, payload in corrections.items():
        updated[key] = {
            "status": "ok",
            "facts": validate_facts(by_key[key], payload, allowed_aspects=allowed_aspects),
            "reviewed": True,
            "original_failure": results[key],
        }
    for key in excluded:
        updated[key] = {**results[key], "status": "excluded", "reviewed": True}
    return updated
