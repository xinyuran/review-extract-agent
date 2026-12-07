"""Explicit, product-scoped OpenViking review archives (optional integration)."""
from __future__ import annotations

import json
from urllib.parse import urlsplit

import httpx

from .history import compare_history, validate_history, validate_id

ARCHIVE_HEADER = "# review-history-v1\n"


class OpenVikingHistory:
    def __init__(self, base_url="http://127.0.0.1:18393", root_uri="viking://resources/review-history", timeout=120):
        if not root_uri.startswith("viking://resources/"):
            raise ValueError("需要明确的 resources 子目录")
        for part in root_uri[len("viking://resources/"):].split("/"):
            validate_id(part)
        # shortcut: this experimental client supports local dev servers; add authenticated remote access when needed.
        parsed = urlsplit(base_url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
            raise ValueError("实验历史服务仅支持本机 HTTP 地址")
        self.root_uri = root_uri
        self.client = httpx.Client(base_url=base_url, timeout=timeout, trust_env=False)

    def close(self):
        self.client.close()

    def request(self, method, path, **kwargs):
        response = self.client.request(method, path, **kwargs)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or body.get("status") == "error":
            raise ValueError("OpenViking 返回无效或失败响应")
        return body.get("result", body)

    def archive(self, row: dict) -> dict:
        product_id, review_id = validate_id(row["product_id"]), validate_id(row["review_id"])
        uri = f"{self.root_uri}/{product_id}/{review_id}/{review_id}.md"
        validate_history([{**row, "uri": uri}], product_id)
        body = ARCHIVE_HEADER + json.dumps(row, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        # shortcut: check-then-write assumes one ingestion writer; use conditional creation before concurrent ingestion.
        try:
            existing = self.request("GET", "/api/v1/content/read", params={"uri": uri})
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
        else:
            if existing != body:
                raise ValueError("同一商品/评论 ID 已存在不同内容；拒绝覆盖")
            return {"status": "existing", "uri": uri}
        upload = self.request("POST", "/api/v1/resources/temp_upload",
                              files={"file": (f"{review_id}.md", body.encode(), "text/markdown")})
        result = self.request("POST", "/api/v1/resources", json={
            "temp_file_id": upload["temp_file_id"], "to": f"{self.root_uri}/{product_id}/{review_id}",
            "create_parent": True, "wait": True, "processing_mode": "semantic_and_vectors",
        })
        if result.get("status") != "success" or result.get("errors"):
            raise ValueError("评论归档或索引失败")
        if any(state.get("error_count", 0) for state in result.get("queue_status", {}).values()):
            raise ValueError("评论已存储，但后台摘要或索引任务失败")
        if self.request("GET", "/api/v1/content/read", params={"uri": uri}) != body:
            raise ValueError("归档原文读回不一致")
        return {"status": "created", "uri": uri}

    def find(self, product_id: str, query: str, limit=2) -> list[dict]:
        validate_id(product_id)
        if not isinstance(query, str) or not query.strip() or not 1 <= limit <= 10:
            raise ValueError("需要非空检索文本，limit为1..10")
        prefix = f"{self.root_uri}/{product_id}/"
        result = self.request("POST", "/api/v1/search/find", json={
            "query": query, "target_uri": prefix[:-1], "limit": limit, "level": 2,
            "include_provenance": True, "read_content": True, "score_threshold": 0.0,
        })
        rows = []
        hits = result["resources"]
        if not isinstance(hits, list) or len(hits) > limit:
            raise ValueError("检索结果数量无效")
        for hit in hits:
            uri, content = hit["uri"], hit["content"]
            if not uri.startswith(prefix) or not content.startswith(ARCHIVE_HEADER):
                raise ValueError("检索结果越出商品范围或不是评论归档")
            row = json.loads(content[len(ARCHIVE_HEADER):])
            review_id = validate_id(row["review_id"])
            if uri != f"{prefix}{review_id}/{review_id}.md":
                raise ValueError("评论 ID 与归档 URI 不一致")
            rows.append({**row, "uri": uri})
        validate_history(rows, product_id)
        return rows


def report_with_history(current_result, product_id, store, generate, limit=2):
    validate_id(product_id)
    try:
        rows = store.find(product_id, current_result["original_text"], limit)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        report = compare_history(current_result, [], product_id, generate)
        report.update(history_status="history_unavailable", error=type(exc).__name__)
        return report
    return compare_history(current_result, rows, product_id, generate)
