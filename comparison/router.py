"""Deterministic, explainable review complexity router for Model Cascade (Fast vs Strong tier)."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable, List, Optional

_CLAUSE_SPLIT_RE = re.compile(r"[，。！？；,!?;]+")

_CONTRAST_WORDS = ("但是", "不过", "然而", "虽然", "虽说", "可惜", "只是", "反而", "就是")
_CONDITION_WORDS = ("如果", "只要", "开启", "关闭", "一旦", "前提", "除非", "配合", "平时", "夏天", "冬天")
_COMPARISON_WORDS = ("旧款", "上一代", "老款", "对比", "不如", "换了", "以前", "之前", "竞品", "别家")
_SARCASM_WORDS = ("呵呵", "真行", "也就那样", "智商税", "绝了", "无语", "劝退", "服了", "大冤种")
_FOLLOWUP_WORDS = ("追评", "用了一周", "用了半个月", "使用几天后", "一个月后")


@dataclass(frozen=True)
class RouteDecision:
    tier: str  # "fast" | "strong"
    score: float
    reasons: List[str] = field(default_factory=list)


class ReviewComplexityRouter:
    """Zero-LLM deterministic router separating simple reviews (fast tier) from hard reviews (strong tier)."""

    def __init__(self, threshold: float = 0.5):
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("route threshold 必须在 [0.0, 1.0] 范围内")
        self.threshold = float(threshold)

    def route(
        self,
        row: dict,
        aspects: Optional[Iterable[str]] = None,
    ) -> RouteDecision:
        text = str(row.get("text", "") or "")
        score = 0.0
        reasons: List[str] = []

        text_len = len(text)
        if text_len >= 120:
            score += 0.35
            reasons.append(f"long_text({text_len})")
        elif text_len >= 60:
            score += 0.15
            reasons.append(f"medium_text({text_len})")

        clauses = [c for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
        if len(clauses) >= 6:
            score += 0.15
            reasons.append(f"multi_clause({len(clauses)})")

        if any(w in text for w in _CONTRAST_WORDS):
            score += 0.25
            reasons.append("contrast_marker")

        if any(w in text for w in _CONDITION_WORDS):
            score += 0.20
            reasons.append("condition_marker")

        if any(w in text for w in _COMPARISON_WORDS):
            score += 0.25
            reasons.append("comparison_marker")

        if any(w in text for w in _SARCASM_WORDS):
            score += 0.35
            reasons.append("sarcasm_marker")

        if any(w in text for w in _FOLLOWUP_WORDS):
            score += 0.15
            reasons.append("followup_marker")

        if aspects:
            hits = 0
            for asp in aspects:
                token = str(asp).strip()
                if not token:
                    continue
                # Match full aspect or 2-char prefix stem (e.g., "监测准确度" -> "监测")
                if token in text or (len(token) >= 4 and token[:2] in text):
                    hits += 1
            if hits >= 2:
                score += 0.15
                reasons.append(f"multi_aspect_hits({hits})")

        capped = min(1.0, round(score, 3))
        tier = "strong" if capped >= self.threshold else "fast"
        return RouteDecision(tier=tier, score=capped, reasons=reasons)
