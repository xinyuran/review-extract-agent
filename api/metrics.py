"""
Prometheus 指标定义与中间件
"""

from prometheus_client import Counter, Histogram, Gauge

REQUEST_COUNT = Counter(
    "agent_requests_total",
    "Total number of analysis requests",
    ["mode", "status"],
)

REQUEST_DURATION = Histogram(
    "agent_request_duration_seconds",
    "Request processing duration in seconds",
    ["mode"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

TOOL_CALLS = Counter(
    "agent_tool_calls_total",
    "Total number of tool invocations",
    ["tool_name", "success"],
)

ACTIVE_REQUESTS = Gauge(
    "agent_active_requests",
    "Number of requests currently being processed",
)

# ---------------------------------------------------------------------------
# Layer 2 多评论对比引擎业务指标 (P3-B)
# ---------------------------------------------------------------------------

COMPARE_CACHE_HITS = Counter(
    "compare_cache_hits_total",
    "Total number of SQLite FactCache hits during multi-review extraction",
)

COMPARE_CACHE_MISSES = Counter(
    "compare_cache_misses_total",
    "Total number of SQLite FactCache misses during multi-review extraction",
)

COMPARE_REPAIR_TOTAL = Counter(
    "compare_repair_total",
    "Total number of targeted self-repair outcomes",
    ["outcome"],
)

COMPARE_HITL_INTERRUPTS = Counter(
    "compare_hitl_interrupts_total",
    "Total number of runs paused for human-in-the-loop review",
)

COMPARE_RUN_DURATION = Histogram(
    "compare_run_duration_seconds",
    "End-to-end duration of multi-review comparison runs in seconds",
    ["status"],
    buckets=(0.1, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0, 180.0),
)
