"""
Layer 1 单条评论确定性抽取引擎（FastPath + 可选代码级/LLM 反思补抽）

架构定位（P0 重构后）：
- 单条评论的「预处理 → 关键词提取 → 原文校验 → 情感分析」本质是确定性 DAG，
  由 FastPathExecutor 稳定执行，再按需通过 ResultReflector 做增量补抽与质量过滤。
- 旧版单条 ReAct 循环与本地画像模块已归档至 legacy/；
  真正需要动态规划与多步推理的多评论对比/归因分析由 comparison/ 引擎承担。
"""

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from ..api.metrics import TOOL_CALLS
from ..config import AgentConfig
from ..tools.base_tool import BaseTool, ToolResult
from ..tools.preprocess_tool import PreprocessTool
from ..tools.keyword_extract_tool import KeywordExtractTool
from ..tools.jieba_extract_tool import JiebaExtractTool
from ..tools.validate_tool import ValidateTool
from ..tools.sentiment_tool import SentimentTool
from ..llm_service import LLMService, SkillLoader
from .reflector import ResultReflector
from .fast_path import FastPathExecutor

logger = logging.getLogger(__name__)

_LLM_POWERED_TOOLS = {"keyword_extract", "sentiment_analyze"}


class ReviewAnalysisAgent:
    """
    Layer 1 单条中文电商评论分析器（确定性管线 + 可选反思补抽）。

    保留对外兼容方法签名（run / run_fast / run_offline / run_stream / run_batch），
    供 CLI、FastAPI v1 接口及底层工具复用。
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        llm_service: LLMService | None = None,
    ):
        self.config = config or AgentConfig()
        self._backend_mode = self.config.get_backend_mode()

        self.llm_service = llm_service or LLMService(
            config=self.config,
            skill_loader=SkillLoader(),
        )

        self.tools: Dict[str, BaseTool] = {}
        self._all_tool_schemas: Dict[str, Dict[str, Any]] = {}
        self._init_tools()

        self.max_steps = self.config.AGENT_MAX_STEPS
        self.timeout = self.config.AGENT_TIMEOUT

        self._fast_path = FastPathExecutor(self._execute_tool)

        self._reflector: Optional[ResultReflector] = None
        if self.config.ENABLE_REFLECTION and self._backend_mode != "offline":
            self._reflector = ResultReflector(
                config=self.config, llm_service=self.llm_service
            )
            logger.info("反思器已启用 (max_rounds=%d)", self.config.REFLECTION_MAX_ROUNDS)

    def _init_tools(self) -> None:
        """注册纯计算工具 + LLM 驱动工具"""
        pure_tools: List[BaseTool] = [
            PreprocessTool(),
            JiebaExtractTool(),
            ValidateTool(),
        ]
        for tool in pure_tools:
            self.tools[tool.name] = tool

        self._keyword_tool: Optional[KeywordExtractTool] = None
        self._sentiment_tool: Optional[SentimentTool] = None
        if self._backend_mode != "offline":
            self._keyword_tool = KeywordExtractTool(self.config, llm_service=self.llm_service)
            self._sentiment_tool = SentimentTool(self.config, llm_service=self.llm_service)
            for t in (self._keyword_tool, self._sentiment_tool):
                self._all_tool_schemas[t.name] = t.to_openai_tool()

        for tool in self.tools.values():
            self._all_tool_schemas[tool.name] = tool.to_openai_tool()

        logger.info(
            "单条分析器初始化完成 (后端=%s)，已注册工具: %s",
            self._backend_mode,
            list(self._all_tool_schemas.keys()),
        )

    def _get_tool_definitions(self) -> List[Dict[str, Any]]:
        return list(self._all_tool_schemas.values())

    # ------------------------------------------------------------------
    # LLM 驱动的工具执行（keyword_extract / sentiment_analyze）
    # ------------------------------------------------------------------

    def _execute_llm_tool(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> ToolResult:
        """通过 LLM Service + Skill 执行关键词提取或情感分析"""
        text = arguments.get("text", "")
        if not text or not text.strip():
            return ToolResult(success=False, error="输入文本为空")

        try:
            if tool_name == "keyword_extract":
                return self._execute_keyword_extract(text, arguments)
            elif tool_name == "sentiment_analyze":
                return self._execute_sentiment_analyze(text)
            else:
                return ToolResult(success=False, error=f"未知 LLM 工具: {tool_name}")
        except Exception as e:
            logger.exception("LLM 工具 %s 执行异常", tool_name)
            return ToolResult(success=False, error=str(e))

    def _execute_keyword_extract(
        self, text: str, arguments: Dict[str, Any]
    ) -> ToolResult:
        return self._keyword_tool.execute(
            text=text,
            max_keywords=arguments.get("max_keywords", self.config.N),
        )

    def _execute_sentiment_analyze(self, text: str) -> ToolResult:
        return self._sentiment_tool.execute(text=text)

    # ------------------------------------------------------------------
    # 统一工具执行入口
    # ------------------------------------------------------------------

    def _execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> ToolResult:
        if tool_name in _LLM_POWERED_TOOLS:
            result = self._execute_llm_tool(tool_name, arguments)
            TOOL_CALLS.labels(tool_name=tool_name, success=str(result.success)).inc()
            return result

        tool = self.tools.get(tool_name)
        if tool is None:
            TOOL_CALLS.labels(tool_name=tool_name, success="False").inc()
            return ToolResult(success=False, error=f"未知工具: {tool_name}")

        try:
            start = time.time()
            result = tool.execute(**arguments)
            elapsed = time.time() - start

            if elapsed > self.config.TOOL_TIMEOUT:
                logger.warning(
                    "工具 %s 执行超时: %.1fs > %ds",
                    tool_name, elapsed, self.config.TOOL_TIMEOUT,
                )

            logger.info(
                "工具 [%s] 执行%s (耗时 %.2fs)",
                tool_name, "成功" if result.success else "失败", elapsed,
            )
            TOOL_CALLS.labels(tool_name=tool_name, success=str(result.success)).inc()
            return result
        except Exception as e:
            logger.exception("工具 %s 执行异常", tool_name)
            TOOL_CALLS.labels(tool_name=tool_name, success="False").inc()
            return ToolResult(success=False, error=str(e))

    # ------------------------------------------------------------------
    # 快速路径（委托给 FastPathExecutor）
    # ------------------------------------------------------------------

    def run_offline(self, comment: str) -> Dict[str, Any]:
        return self._fast_path.run_offline(comment)

    def run_fast(self, comment: str) -> Dict[str, Any]:
        if self._backend_mode == "offline":
            return self._fast_path.run_offline(comment)
        return self._fast_path.run_fast(comment)

    # ------------------------------------------------------------------
    # 主入口（确定性管线 + 可选代码级/LLM 反思补抽）
    # ------------------------------------------------------------------

    def run(
        self,
        comment: str,
        use_fast_path: bool = False,
        reviewer_id: Optional[str] = None,
        product_id: Optional[str] = None,
        product_name: str = "",
        trace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        trace_id = trace_id or str(uuid.uuid4())
        logger.info("[%s] 开始分析评论 (len=%d)", trace_id, len(comment))

        if self._backend_mode == "offline":
            result = self.run_offline(comment)
            result["trace_id"] = trace_id
            return result

        start_time = time.time()
        result = self.run_fast(comment)

        if use_fast_path:
            result["trace_id"] = trace_id
            return result

        agent_trace: List[Dict[str, Any]] = [
            {"step": 1, "type": "pipeline", "content": "执行确定性抽取管线 (preprocess → extract → validate → sentiment)"}
        ]
        reflection_history: List[Dict[str, Any]] = []
        if self._reflector and result.get("analysis_complete"):
            result, reflection_history = self._code_level_reflection(
                result, agent_trace, start_time
            )

        if reflection_history:
            result["reflection"] = {
                "total_rounds": len(reflection_history),
                "final_passed": reflection_history[-1].get("passed", True),
                "history": reflection_history,
            }

        result["trace_id"] = trace_id
        result["agent_trace"] = agent_trace
        result["elapsed_ms"] = round((time.time() - start_time) * 1000, 2)
        result["steps"] = len(agent_trace)
        result["mode"] = "pipeline-reflect" if self._reflector else "fast"

        logger.info("[%s] 分析完成 (elapsed=%.0fms)", trace_id, result["elapsed_ms"])
        return result

    # ------------------------------------------------------------------
    # 流式分析（SSE）
    # ------------------------------------------------------------------

    def run_stream(
        self,
        comment: str,
        trace_id: Optional[str] = None,
        reviewer_id: Optional[str] = None,
        product_id: Optional[str] = None,
        product_name: str = "",
    ):
        """流式执行确定性管线 + 可选反思补抽，yield 结构化事件字典。"""
        trace_id = trace_id or str(uuid.uuid4())
        yield {"type": "start", "trace_id": trace_id}

        if self._backend_mode == "offline":
            for event in self._fast_path.run_offline_stream(comment):
                if event.get("type") == "result":
                    event["data"]["trace_id"] = trace_id
                yield event
            yield {"type": "done"}
            return

        start_time = time.time()
        agent_trace: List[Dict[str, Any]] = []
        result: Optional[Dict[str, Any]] = None

        for event in self._fast_path.run_fast_stream(comment):
            if event.get("type") == "result":
                result = event["data"]
            else:
                yield event

        if result is None:
            result = {
                "original_text": comment,
                "keywords": [],
                "sentiment": None,
                "analysis_complete": False,
            }

        reflection_history: List[Dict[str, Any]] = []
        if self._reflector and result.get("analysis_complete"):
            yield {"type": "reflection_start"}
            result, reflection_history = self._code_level_reflection(
                result, agent_trace, start_time
            )
            yield {"type": "reflection_done", "rounds": len(reflection_history)}

        if reflection_history:
            result["reflection"] = {
                "total_rounds": len(reflection_history),
                "final_passed": reflection_history[-1].get("passed", True),
                "history": reflection_history,
            }

        result["trace_id"] = trace_id
        result["agent_trace"] = agent_trace
        result["elapsed_ms"] = round((time.time() - start_time) * 1000, 2)
        result["steps"] = max(1, len(agent_trace))
        result["mode"] = "pipeline-stream-reflect" if self._reflector else "pipeline-stream"

        yield {"type": "result", "data": result}
        yield {"type": "done"}

    # ------------------------------------------------------------------
    # 代码级反思与增量补抽
    # ------------------------------------------------------------------

    def _get_min_keywords_for_text(self, text: str) -> int:
        length = len(text)
        if length < 20:
            return self.config.REFLECTION_MIN_KEYWORDS_SHORT
        elif length < 60:
            return self.config.REFLECTION_MIN_KEYWORDS_MEDIUM
        elif length < 120:
            return self.config.REFLECTION_MIN_KEYWORDS_LONG
        else:
            return self.config.REFLECTION_MIN_KEYWORDS_XLONG

    @staticmethod
    def _keyword_in_original(keyword: str, original_text: str) -> bool:
        return keyword in original_text

    def _filter_keywords_by_score(self, keywords: List[Dict[str, Any]]) -> tuple:
        threshold = self.config.REFLECTION_SCORE_THRESHOLD
        kept, removed = [], []
        for kw in keywords:
            (kept if kw.get("score", 1.0) >= threshold else removed).append(kw)
        return kept, removed

    def _code_level_reflection(
        self,
        result: Dict[str, Any],
        agent_trace: List[Dict[str, Any]],
        start_time: float,
    ) -> tuple:
        original_text = result.get("original_text", "")
        min_keywords = self._get_min_keywords_for_text(original_text)
        max_rounds = self.config.REFLECTION_MAX_ROUNDS
        threshold = self.config.REFLECTION_SCORE_THRESHOLD
        reflection_history: List[Dict[str, Any]] = []

        keywords = result.get("keywords", [])
        kept_keywords, removed_by_score = self._filter_keywords_by_score(keywords)

        if removed_by_score:
            logger.info(
                "Score 过滤: 移除 %d 个低分关键词 (阈值=%s)",
                len(removed_by_score), threshold,
            )

        result["keywords"] = kept_keywords

        if len(kept_keywords) >= min_keywords:
            logger.info(
                "反思通过 (代码级): %d 个关键词 >= 最低要求 %d",
                len(kept_keywords), min_keywords,
            )
            reflection_history.append({
                "passed": True,
                "type": "code_level",
                "keywords_count": len(kept_keywords),
                "min_required": min_keywords,
                "removed_by_score": [kw.get("keyword", "") for kw in removed_by_score],
                "summary": "关键词数量达标，通过代码级检查",
            })
            return result, reflection_history

        logger.info(
            "关键词不足: %d/%d，启动 LLM 反思补充",
            len(kept_keywords), min_keywords,
        )

        existing_kw_set = {kw.get("keyword", "") for kw in kept_keywords}

        for round_idx in range(max_rounds):
            round_start = time.time()

            try:
                ref = self._reflector.reflect(
                    original_text, kept_keywords, result.get("sentiment", {})
                )
            except Exception as e:
                logger.warning("反思第 %d 轮异常: %s", round_idx + 1, e)
                reflection_history.append({
                    "passed": True,
                    "type": "llm_error",
                    "summary": f"反思异常: {e}",
                    "elapsed_ms": round((time.time() - round_start) * 1000, 2),
                })
                break

            if ref.remove_keywords:
                remove_set = set(ref.remove_keywords)
                kept_keywords = [
                    kw for kw in kept_keywords
                    if kw.get("keyword", "") not in remove_set
                ]
                existing_kw_set = {kw.get("keyword", "") for kw in kept_keywords}

            new_valid_keywords = []
            rejected_keywords = []
            for add_kw in (ref.add_keywords or []):
                kw_text = add_kw.get("keyword", "")
                kw_score = add_kw.get("score", 0.0)

                if kw_text in existing_kw_set:
                    continue
                if kw_score < threshold:
                    rejected_keywords.append(f"{kw_text}(score={kw_score}<{threshold})")
                    continue
                if not self._keyword_in_original(kw_text, original_text):
                    rejected_keywords.append(f"{kw_text}(不在原文中)")
                    continue

                new_valid_keywords.append(add_kw)
                existing_kw_set.add(kw_text)

            if new_valid_keywords:
                kept_keywords.extend(new_valid_keywords)

            reflection_history.append({
                "passed": len(kept_keywords) >= min_keywords,
                "type": "llm_supplement",
                "round": round_idx + 1,
                "keywords_count": len(kept_keywords),
                "min_required": min_keywords,
                "added": [kw.get("keyword", "") for kw in new_valid_keywords],
                "rejected": rejected_keywords,
                "removed": list(ref.remove_keywords or []),
                "summary": ref.summary or "",
                "elapsed_ms": round((time.time() - round_start) * 1000, 2),
            })

            agent_trace.append({
                "step": len(agent_trace) + 1,
                "type": "reflection_supplement",
                "content": (
                    f"第 {round_idx + 1} 轮反思: "
                    f"新增={[kw.get('keyword','') for kw in new_valid_keywords]}, "
                    f"拒绝={rejected_keywords}, "
                    f"当前数量={len(kept_keywords)}/{min_keywords}"
                ),
            })

            if len(kept_keywords) >= min_keywords:
                break
            if not new_valid_keywords:
                break

        kept_keywords.sort(key=lambda kw: kw.get("score", 0), reverse=True)
        result["keywords"] = kept_keywords

        return result, reflection_history

    # ------------------------------------------------------------------
    # 批量分析
    # ------------------------------------------------------------------

    def run_batch(
        self,
        comments: List[str],
        use_fast_path: bool = True,
        max_workers: int = 4,
    ) -> List[Dict[str, Any]]:
        if max_workers <= 1 or len(comments) <= 1:
            results = []
            for i, comment in enumerate(comments):
                logger.info("批量分析 [%d/%d]", i + 1, len(comments))
                result = self.run(comment, use_fast_path=use_fast_path)
                result["batch_index"] = i
                results.append(result)
            return results

        logger.info("批量并发分析 %d 条评论 (max_workers=%d)", len(comments), max_workers)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.run, c, use_fast_path=use_fast_path): i
                for i, c in enumerate(comments)
            }
            results = []
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    result = future.result()
                    result["batch_index"] = idx
                    results.append(result)
                    logger.info("批量分析 [%d/%d] 完成", idx + 1, len(comments))
                except Exception as e:
                    logger.exception("批量分析 [%d/%d] 异常", idx + 1, len(comments))
                    results.append({
                        "batch_index": idx,
                        "analysis_complete": False,
                        "error": str(e),
                        "original_text": comments[idx],
                    })
        return sorted(results, key=lambda x: x["batch_index"])
