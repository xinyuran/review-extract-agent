"""Pydantic schemas for v2 grounded multi-review comparison API."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ReviewItem(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=128)
    review_id: str = Field(..., min_length=1, max_length=128)
    source: str = Field(..., min_length=1, max_length=2000)
    text: str = Field(..., min_length=1, max_length=8000)


class CompareStreamRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    reviews: Optional[List[ReviewItem]] = Field(
        default=None,
        description="评论列表；若为空且提供 sample_id，则加载内置示例集",
    )
    sample_id: Optional[str] = Field(
        default=None,
        description="内置示例 ID：demo（正常完成）或 demo_hitl（触发 1 条人工复核演示）",
    )
    backend: Literal["fixture", "llm"] = Field(default="fixture")
    run_id: Optional[str] = Field(default=None, max_length=128)
    dynamic_aspects: bool = Field(default=False)
    aspects: Optional[List[str]] = Field(default=None)
    allow_single_product: bool = Field(default=False)
    max_repair_rounds: Optional[int] = Field(default=None, ge=0, le=5)
    max_workers: Optional[int] = Field(default=None, ge=1, le=16)
    enable_cache: bool = Field(default=True)
    enable_cascade: bool = Field(default=False)
    route_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class CompareReviewResumeRequest(BaseModel):
    corrections: Dict[str, Any] = Field(default_factory=dict)
    exclude: List[str] = Field(default_factory=list)


class CompareRunResponse(BaseModel):
    run_id: str
    status: str
    backend_mode: str = "unknown"
    question: str = ""
    plan: Optional[Dict[str, Any]] = None
    analysis: Optional[Dict[str, Any]] = None
    report: str = ""
    stats: Dict[str, Any] = Field(default_factory=dict)
    pending_review: Optional[List[Dict[str, Any]]] = None
    trace: List[Dict[str, Any]] = Field(default_factory=list)
    elapsed_ms: Optional[float] = None
