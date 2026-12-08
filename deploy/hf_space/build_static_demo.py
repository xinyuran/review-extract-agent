"""Build a zero-backend, forever-free Hugging Face Static Space demo:
- Built-in `demo` and `demo_hitl`: pre-computed from real LangGraph + DuckDB runs (zero API key).
- Built-in `custom_llm`: browser-side BYOK (Bring-Your-Own-Key) live OpenAI-compatible LLM extraction
  with exact Unicode [start, end) contract validation, 1-round targeted self-repair, HITL suspend/resume,
  and deterministic JS aggregation (zero LLM math).
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT.parent))

from extract_agent.comparison.backends import FixtureBackend
from extract_agent.comparison.contracts import review_key, validate_reviews
from extract_agent.comparison.workflow import run_comparison


SPACE_README = """---
title: Extract Agent Demo
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
---

# Extract Agent — Interactive Grounded Extraction & Comparison Demo

- **Zero-Key Instant Demo (`demo` & `demo_hitl`)**: Powered by real pre-computed runs of Extract Agent (LangGraph + Unicode `[start, end)` Span Contract + HITL Checkpoint + DuckDB Deterministic Aggregation).
- **Live BYOK Mode (`上传/粘贴真实评论 + 填入自己的 OpenAI 兼容 API Key`)**: Calls your own OpenAI-compatible endpoint directly from the browser (keys stay in browser memory only), runs strict Unicode `[start, end)` contract validation, targeted self-repair, HITL review, and deterministic aggregation with click-to-highlight evidence.
"""

STATIC_ADAPTER_JS = r"""(() => {
  let staticBundlePromise = null;
  const livePendingRuns = new Map();

  function loadBundle() {
    if (!staticBundlePromise) {
      staticBundlePromise = fetch("./static_data.json").then((r) => r.json());
    }
    return staticBundlePromise;
  }

  function makeSseStream(executor) {
    const encoder = new TextEncoder();
    const stream = new ReadableStream({
      async start(controller) {
        const send = (evt) => {
          const type = evt.type || "message";
          controller.enqueue(encoder.encode(`event: ${type}\ndata: ${JSON.stringify(evt)}\n\n`));
        };
        try {
          await executor(send);
        } catch (err) {
          send({ type: "error", content: err.message || String(err) });
        } finally {
          controller.close();
        }
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream; charset=utf-8" },
    });
  }

  // Exact Unicode code-point span finder matching Python comparison/contracts.py
  function findCodePointSpan(text, quote) {
    const textChars = Array.from(text || "");
    const quoteChars = Array.from(quote || "");
    if (!quoteChars.length) return { count: 0, start: -1, end: -1 };
    let count = 0;
    let firstStart = -1;
    for (let i = 0; i <= textChars.length - quoteChars.length; i++) {
      let ok = true;
      for (let j = 0; j < quoteChars.length; j++) {
        if (textChars[i + j] !== quoteChars[j]) {
          ok = false;
          break;
        }
      }
      if (ok) {
        count++;
        if (firstStart === -1) firstStart = i;
      }
    }
    return { count, start: firstStart, end: firstStart === -1 ? -1 : firstStart + quoteChars.length };
  }

  function validateFactsBrowser(row, payload, allowedAspects) {
    if (!payload || !Array.isArray(payload.facts)) {
      throw new Error("返回 JSON 缺少 facts 数组");
    }
    const allowedSet = new Set(allowedAspects);
    const validPolarities = new Set(["positive", "negative", "neutral"]);
    const validTargets = new Set(["reviewed_product", "other_product", "uncertain"]);
    const verified = [];

    for (let idx = 0; idx < payload.facts.length; idx++) {
      const f = payload.facts[idx] || {};
      const aspect = String(f.aspect || "").trim();
      const polarity = String(f.polarity || "").trim();
      const target = String(f.target || "").trim();
      const opinion = String(f.opinion || "").trim();
      const condition = String(f.condition || "").trim();
      const quote = String(f.quote || "").trim();

      if (!allowedSet.has(aspect)) throw new Error(`事实包含未在计划中的方面: ${aspect}`);
      if (!validPolarities.has(polarity)) throw new Error(`非法 polarity: ${polarity}`);
      if (!validTargets.has(target)) throw new Error(`非法 target: ${target}`);
      if (!opinion || !quote) throw new Error("opinion 与 quote 不能为空");
      if (!quote.includes(opinion)) throw new Error(`opinion 必须是 quote 的连续子串: ${opinion}`);
      if (condition && !quote.includes(condition)) throw new Error(`condition 必须是 quote 的连续子串: ${condition}`);

      const span = findCodePointSpan(row.text, quote);
      if (span.count === 0) throw new Error(`quote 未在原文中找到: ${quote}`);
      if (span.count > 1) throw new Error(`quote 在原文中出现多次，请扩大上下文使其唯一: ${quote}`);

      verified.push({
        product_id: row.product_id,
        review_id: row.review_id,
        aspect,
        polarity,
        target,
        opinion,
        condition,
        quote,
        start: span.start,
        end: span.end,
        source: row.source,
        fact_id: `${row.product_id}:${row.review_id}:${idx}`,
      });
    }
    return verified;
  }

  function aggregateDeterministic(rows, results, productIds, aspects) {
    const groups = [];
    for (const product of productIds) {
      const prodRows = rows.filter((r) => r.product_id === product);
      const total = prodRows.length;
      const analyzed = prodRows.filter((r) => results[JSON.stringify([r.product_id, r.review_id])]?.status === "ok").length;
      const excluded = prodRows.filter((r) => results[JSON.stringify([r.product_id, r.review_id])]?.status === "excluded").length;

      for (const aspect of aspects) {
        const evidence = [];
        const mentionSet = new Set();
        const negSet = new Set();
        const posSet = new Set();
        const neuSet = new Set();
        const condMap = new Map();

        for (const r of prodRows) {
          const k = JSON.stringify([r.product_id, r.review_id]);
          const res = results[k];
          if (!res || res.status !== "ok") continue;
          for (const f of res.facts || []) {
            if (f.aspect !== aspect || f.target !== "reviewed_product") continue;
            evidence.push({ ...f, text: r.text });
            mentionSet.add(r.review_id);
            if (f.polarity === "negative") {
              negSet.add(r.review_id);
              if (f.condition) {
                if (!condMap.has(f.condition)) condMap.set(f.condition, new Set());
                condMap.get(f.condition).add(r.review_id);
              }
            } else if (f.polarity === "positive") {
              posSet.add(r.review_id);
            } else {
              neuSet.add(r.review_id);
            }
          }
        }

        const mention = mentionSet.size;
        const negative = negSet.size;
        const conditions = Array.from(condMap.entries())
          .map(([condition, set]) => ({ condition, negative_reviews: set.size }))
          .sort((a, b) => b.negative_reviews - a.negative_reviews);

        groups.push({
          product_id: product,
          aspect,
          total_reviews: total,
          analyzed_reviews: analyzed,
          excluded_reviews: excluded,
          mention_reviews: mention,
          negative_reviews: negative,
          positive_reviews: posSet.size,
          neutral_reviews: neuSet.size,
          negative_rate: mention > 0 ? Number((negative / mention).toFixed(4)) : null,
          conditions,
          evidence,
        });
      }
    }
    return groups;
  }

  function renderMarkdownReport(question, groups, status) {
    const lines = [
      `# 可验证多评论对比报告（实时 BYOK 模式 · ${status}）`,
      "",
      `- **问题**：${question}`,
      "- **计算方式**：浏览器端严格校验 `[start, end)` 原文合约后确定性聚合（零 LLM 算数）。",
      "",
      "| 商品 | 方面 | 提及 | 负面 | 正面 | 中立 | 负面占比 |",
      "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ];
    for (const g of groups) {
      const rate = g.negative_rate == null ? "N/A" : `${(g.negative_rate * 100).toFixed(1)}%`;
      lines.push(`| ${g.product_id} | ${g.aspect} | ${g.mention_reviews} | ${g.negative_reviews} | ${g.positive_reviews} | ${g.neutral_reviews} | ${rate} |`);
    }
    return lines.join("\n");
  }

  async function callOpenAICompatible(baseUrl, apiKey, model, systemPrompt, userPrompt) {
    const endpoint = `${baseUrl.replace(/\/+$/, "")}/chat/completions`;
    let resp;
    try {
      resp = await origFetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify({
          model,
          temperature: 0,
          response_format: { type: "json_object" },
          messages: [
            { role: "system", content: systemPrompt },
            { role: "user", content: userPrompt },
          ],
        }),
      });
    } catch (netErr) {
      throw new Error(
        `浏览器直连 ${endpoint} 失败（常见原因：该 API 端点未开放浏览器 CORS 或网络不可达）。` +
        `建议改用支持浏览器 CORS 的 OpenAI 兼容端点，或在本地运行 docker compose up 使用完整后端。原始错误: ${netErr.message}`
      );
    }
    if (!resp.ok) {
      const errText = await resp.text().catch(() => resp.statusText);
      throw new Error(`LLM API 返回 HTTP ${resp.status}: ${errText.slice(0, 300)}`);
    }
    const data = await resp.json();
    const content = data?.choices?.[0]?.message?.content || "";
    const cleaned = content.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
    return JSON.parse(cleaned);
  }

  function parseLiveReviewsFromUI(bodyReviews) {
    if (Array.isArray(bodyReviews) && bodyReviews.length > 0) return bodyReviews;
    const pasteEl = document.getElementById("liveReviewsPaste");
    const raw = (pasteEl ? pasteEl.value : "").trim();
    if (!raw) throw new Error("请上传 JSONL 文件或在文本框中粘贴至少 1 条评论");
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const rows = lines.map((line, i) => {
      const obj = JSON.parse(line);
      if (!obj.product_id || !obj.review_id || !obj.text) {
        throw new Error(`第 ${i + 1} 行缺少 product_id / review_id / text`);
      }
      return {
        product_id: String(obj.product_id),
        review_id: String(obj.review_id),
        source: String(obj.source || "user-input"),
        text: String(obj.text),
      };
    });
    return rows;
  }

  async function runLiveByokStream(body, send) {
    const baseUrl = (document.getElementById("byokBaseUrl")?.value || "").trim();
    const model = (document.getElementById("byokModel")?.value || "").trim();
    const apiKey = (document.getElementById("byokApiKey")?.value || "").trim();
    const aspectsRaw = (document.getElementById("byokAspects")?.value || "").trim();

    if (!baseUrl || !model || !apiKey) {
      throw new Error("请填写 Base URL、Model 与 API Key（仅存于当前浏览器内存，不会上传至任何第三方服务器）");
    }

    const rows = parseLiveReviewsFromUI(body.reviews);
    const productIds = Array.from(new Set(rows.map((r) => r.product_id)));
    const aspects = aspectsRaw
      ? aspectsRaw.split(/[,，、\s]+/).map((s) => s.trim()).filter(Boolean)
      : ["充电", "续航"];

    const runId = `live-${Date.now().toString(36)}`;
    const plan = { status: "ready", product_ids: productIds, aspects, focus: "overview" };
    send({ type: "start", run_id: runId, total_reviews: rows.length });
    send({ type: "plan_ready", plan });

    const sysPrompt =
      `你是严格遵守原文锚定合约的评论事实抽取引擎。仅输出合法 JSON 对象 {"facts":[...]}。` +
      `每条 fact 必须包含 6 个字段：aspect(仅限 ${JSON.stringify(aspects)})、` +
      `polarity("positive"|"negative"|"neutral")、target("reviewed_product"|"other_product"|"uncertain")、` +
      `opinion(必须是 quote 的逐字连续子串)、condition(若无前置条件填空字符串""，若有必须是 quote 的逐字连续子串)、` +
      `quote(必须是原评论中唯一出现的逐字连续子串)。若评论未提及上述方面，返回 {"facts":[]}。`;

    const results = {};
    const failed = {};
    let repaired = 0;
    let repairAttempts = 0;

    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      const key = JSON.stringify([row.product_id, row.review_id]);
      const userPrompt = `商品: ${row.product_id}\n评论原文:\n${row.text}`;

      let ok = false;
      let lastError = "";
      try {
        const parsed = await callOpenAICompatible(baseUrl, apiKey, model, sysPrompt, userPrompt);
        const verified = validateFactsBrowser(row, parsed, aspects);
        results[key] = { status: "ok", facts: verified };
        ok = true;
      } catch (err) {
        lastError = err.message || String(err);
        // 1-round targeted self-repair
        repairAttempts++;
        send({ type: "repair_attempt", review_key: key, attempt: 1, error: lastError });
        try {
          const repairPrompt =
            `${userPrompt}\n\n上次抽取未通过原文合约校验，报错：${lastError}\n` +
            `请严格修复并返回合法 JSON {"facts":[...]}，确保 quote 逐字唯一出现在原文中，opinion 和 condition 是 quote 的子串。`;
          const repairedParsed = await callOpenAICompatible(baseUrl, apiKey, model, sysPrompt, repairPrompt);
          const verified = validateFactsBrowser(row, repairedParsed, aspects);
          results[key] = { status: "ok", facts: verified, repaired: true };
          repaired++;
          ok = true;
        } catch (err2) {
          lastError = err2.message || String(err2);
        }
      }

      if (!ok) {
        results[key] = { status: "needs_review", facts: [], error: lastError };
        failed[key] = { error: lastError };
      }

      send({
        type: "extract_progress",
        completed: i + 1,
        total: rows.length,
        cache_hits: 0,
        repaired,
        needs_review: Object.keys(failed).length,
      });
    }

    const stats = {
      cache_hits: 0,
      repair_attempts: repairAttempts,
      repair_successes: repaired,
      needs_review_count: Object.keys(failed).length,
      excluded_count: 0,
    };

    if (Object.keys(failed).length > 0) {
      send({ type: "needs_review", failed_count: Object.keys(failed).length, failed_keys: Object.keys(failed) });
      livePendingRuns.set(runId, { rows, results, plan, question: body.question, stats });
      send({
        type: "result",
        data: {
          run_id: runId,
          status: "needs_review",
          plan,
          stats,
          pending_review: [{ reason: "部分抽取未通过原文合约", failed, reviews: rows }],
          analysis: { groups: [] },
          report: "",
        },
      });
      send({ type: "done", run_id: runId });
      return;
    }

    const t0 = performance.now();
    const groups = aggregateDeterministic(rows, results, productIds, aspects);
    send({ type: "aggregate_done", groups: groups.length, elapsed_ms: Math.round(performance.now() - t0) });
    send({
      type: "result",
      data: {
        run_id: runId,
        status: "completed",
        plan,
        stats,
        analysis: { groups },
        report: renderMarkdownReport(body.question, groups, "completed"),
      },
    });
    send({ type: "done", run_id: runId });
  }

  const origFetch = window.fetch.bind(window);
  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : input.url;

    if (url.endsWith("/api/v2/compare/samples")) {
      const bundle = await loadBundle();
      return new Response(JSON.stringify({ samples: bundle.samples }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.endsWith("/api/v2/compare/stream")) {
      const body = JSON.parse(init.body || "{}");
      if (body.backend === "llm" || document.getElementById("sampleSelect")?.value === "upload") {
        return makeSseStream((send) => runLiveByokStream(body, send));
      }

      const bundle = await loadBundle();
      const sampleId = body.sample_id === "demo_hitl" ? "demo_hitl" : "demo";
      const question = (body.question || "").trim();
      const runs = bundle.runs[sampleId] || {};
      const entry = runs[question] || Object.values(runs)[0];
      if (!entry) {
        return new Response(JSON.stringify({ detail: "未找到匹配的内置示例问题" }), { status: 404 });
      }
      return makeSseStream(async (send) => {
        for (const evt of entry.events) {
          send(evt);
          await new Promise((res) => setTimeout(res, 40));
        }
      });
    }

    const reviewMatch = url.match(/\/api\/v2\/compare\/([^/]+)\/review$/);
    if (reviewMatch) {
      const runId = decodeURIComponent(reviewMatch[1]);
      const body = JSON.parse(init.body || "{}");

      // Handle live BYOK HITL resume
      if (livePendingRuns.has(runId)) {
        const ctx = livePendingRuns.get(runId);
        const byKey = new Map(ctx.rows.map((r) => [JSON.stringify([r.product_id, r.review_id]), r]));
        try {
          for (const k of body.exclude || []) {
            ctx.results[k] = { status: "excluded", facts: [] };
          }
          for (const [k, payload] of Object.entries(body.corrections || {})) {
            const verified = validateFactsBrowser(byKey.get(k), payload, ctx.plan.aspects);
            ctx.results[k] = { status: "ok", facts: verified };
          }
        } catch (err) {
          return new Response(JSON.stringify({ detail: err.message }), { status: 422 });
        }
        const excludedCount = Object.values(ctx.results).filter((r) => r.status === "excluded").length;
        const status = excludedCount > 0 ? "partial" : "completed";
        const groups = aggregateDeterministic(ctx.rows, ctx.results, ctx.plan.product_ids, ctx.plan.aspects);
        ctx.stats.needs_review_count = 0;
        ctx.stats.excluded_count = excludedCount;
        livePendingRuns.delete(runId);
        return new Response(
          JSON.stringify({
            run_id: runId,
            status,
            plan: ctx.plan,
            stats: ctx.stats,
            analysis: { groups },
            report: renderMarkdownReport(ctx.question, groups, status),
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      const bundle = await loadBundle();
      const resumedMap = bundle.hitl_resumes[runId];
      if (!resumedMap) {
        return new Response(JSON.stringify({ detail: `未找到挂起任务: ${runId}` }), { status: 404 });
      }
      const hasCorrections = body.corrections && Object.keys(body.corrections).length > 0;
      const result = hasCorrections ? resumedMap.corrected : resumedMap.excluded;
      return new Response(JSON.stringify(result), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    return origFetch(input, init);
  };

  window.addEventListener("DOMContentLoaded", () => {
    const sampleSelect = document.getElementById("sampleSelect");
    const backendSelect = document.getElementById("backendSelect");
    const byokPanel = document.getElementById("byokPanel");
    if (!sampleSelect || !byokPanel) return;

    const syncByokVisibility = () => {
      const isLive = sampleSelect.value === "upload" || backendSelect?.value === "llm";
      byokPanel.classList.toggle("hidden", !isLive);
      document.getElementById("uploadRow")?.classList.toggle("hidden", !isLive);
    };
    sampleSelect.addEventListener("change", syncByokVisibility);
    backendSelect?.addEventListener("change", syncByokVisibility);
    syncByokVisibility();
  });
})();
"""

BYOK_PANEL_HTML = """      <div id="byokPanel" class="field hidden" style="padding:12px;border:1px solid #d0d7de;border-radius:8px;background:#f8fafc;margin-bottom:12px;">
        <div style="font-weight:600;margin-bottom:8px;">🔑 真实 LLM 体验（BYOK · 浏览器直连你的 OpenAI 兼容端点，Key 仅存于当前页面内存）</div>
        <div class="row-2" style="margin-bottom:8px;">
          <div class="field">
            <label for="byokBaseUrl">Base URL（OpenAI 兼容）</label>
            <input id="byokBaseUrl" type="text" value="https://dashscope.aliyuncs.com/compatible-mode/v1" placeholder="https://api.openai.com/v1" />
          </div>
          <div class="field">
            <label for="byokModel">Model 名称</label>
            <input id="byokModel" type="text" value="qwen-plus" placeholder="qwen-plus / deepseek-chat / gpt-4o-mini" />
          </div>
        </div>
        <div class="row-2" style="margin-bottom:8px;">
          <div class="field">
            <label for="byokApiKey">API Key（绝不上传至任何中转服务）</label>
            <input id="byokApiKey" type="password" placeholder="sk-..." />
          </div>
          <div class="field">
            <label for="byokAspects">待抽取方面（逗号分隔）</label>
            <input id="byokAspects" type="text" value="充电, 续航" placeholder="充电, 续航, 屏幕" />
          </div>
        </div>
        <div class="field">
          <label for="liveReviewsPaste">直接粘贴/编辑 JSONL 评论（也可在上方上传 .jsonl 文件，上传后优先生效）</label>
          <textarea id="liveReviewsPaste" rows="4" style="width:100%;font-family:monospace;font-size:12px;padding:8px;border:1px solid #cbd5e1;border-radius:6px;">{"product_id": "PhoneA", "review_id": "r1", "source": "demo", "text": "充电确实很快，半小时就满了，但开5G打游戏续航掉电很快。"}
{"product_id": "PhoneA", "review_id": "r2", "source": "demo", "text": "续航日常通勤够用，比我之前用的旧款强多了。"}
{"product_id": "PhoneB", "review_id": "r3", "source": "demo", "text": "续航很稳一天一充，不过原装充电器充电速度一般。"}</textarea>
        </div>
      </div>"""


def build_static_space(output_dir: Path) -> None:
    examples_dir = PROJECT_ROOT / "examples" / "comparison"
    web_dir = PROJECT_ROOT / "web"

    reviews = validate_reviews([
        json.loads(line)
        for line in (examples_dir / "reviews.jsonl").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ])
    facts = json.loads((examples_dir / "facts.json").read_text(encoding="utf-8-sig"))
    cases = json.loads((examples_dir / "cases.json").read_text(encoding="utf-8-sig"))

    samples = [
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

    runs: dict = {"demo": {}, "demo_hitl": {}}
    hitl_resumes: dict = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for idx, case in enumerate(cases):
            question = case["question"]

            # 1) Normal demo run
            demo_run_id = f"demo-q{idx + 1}"
            demo_events = [{"type": "start", "run_id": demo_run_id, "total_reviews": len(reviews)}]
            demo_out = run_comparison(
                rows=reviews,
                question=question,
                backend=FixtureBackend(facts, cases),
                checkpoint_path=tmp_path / f"{demo_run_id}.sqlite",
                run_id=demo_run_id,
                on_event=lambda e, evts=demo_events: evts.append(e),
            )
            demo_events.append({"type": "result", "data": demo_out})
            demo_events.append({"type": "done", "run_id": demo_run_id})
            runs["demo"][question] = {"events": demo_events}

            # 2) HITL demo run (inject 1 fabricated quote)
            hitl_run_id = f"demo-hitl-q{idx + 1}"
            bad_facts = deepcopy(facts)
            first_key = review_key(reviews[0])
            bad_facts[first_key]["facts"][0]["quote"] = "模型编造的无法定位引用片段"

            hitl_events = [{"type": "start", "run_id": hitl_run_id, "total_reviews": len(reviews)}]
            cp_excl = tmp_path / f"{hitl_run_id}-excl.sqlite"
            hitl_out = run_comparison(
                rows=reviews,
                question=question,
                backend=FixtureBackend(bad_facts, cases),
                checkpoint_path=cp_excl,
                run_id=hitl_run_id,
                on_event=lambda e, evts=hitl_events: evts.append(e),
            )
            hitl_events.append({"type": "result", "data": hitl_out})
            hitl_events.append({"type": "done", "run_id": hitl_run_id})
            runs["demo_hitl"][question] = {"events": hitl_events}

            if hitl_out.get("status") == "needs_review":
                failed_keys = list((hitl_out.get("pending_review") or [{}])[0].get("failed", {}).keys())
                resumed_excl = run_comparison(
                    rows=reviews,
                    question=question,
                    backend=FixtureBackend(bad_facts, cases),
                    checkpoint_path=cp_excl,
                    run_id=hitl_run_id,
                    review_response={"corrections": {}, "exclude": failed_keys},
                )
                cp_corr = tmp_path / f"{hitl_run_id}-corr.sqlite"
                run_comparison(
                    rows=reviews,
                    question=question,
                    backend=FixtureBackend(bad_facts, cases),
                    checkpoint_path=cp_corr,
                    run_id=hitl_run_id,
                )
                plan_aspects = set((hitl_out.get("plan") or {}).get("aspects") or [])
                corrected_map = {
                    k: {
                        "facts": [
                            f for f in facts[k]["facts"]
                            if not plan_aspects or f.get("aspect") in plan_aspects
                        ]
                    }
                    for k in failed_keys
                    if k in facts
                }
                resumed_corr = run_comparison(
                    rows=reviews,
                    question=question,
                    backend=FixtureBackend(bad_facts, cases),
                    checkpoint_path=cp_corr,
                    run_id=hitl_run_id,
                    review_response={
                        "corrections": corrected_map,
                        "exclude": [k for k in failed_keys if k not in facts],
                    },
                )
                hitl_resumes[hitl_run_id] = {"excluded": resumed_excl, "corrected": resumed_corr}

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "README.md").write_text(SPACE_README, encoding="utf-8")
    (output_dir / "static_data.json").write_text(
        json.dumps({"samples": samples, "runs": runs, "hitl_resumes": hitl_resumes}, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "static_adapter.js").write_text(STATIC_ADAPTER_JS, encoding="utf-8")
    shutil.copy2(web_dir / "style.css", output_dir / "style.css")
    shutil.copy2(web_dir / "app.js", output_dir / "app.js")

    html = (web_dir / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/ui/style.css"', 'href="./style.css"')
    html = html.replace(
        '<script src="/ui/app.js"></script>',
        '<script src="./static_adapter.js"></script>\n  <script src="./app.js"></script>',
    )
    html = html.replace(
        '<a href="/docs" target="_blank" class="link-btn">OpenAPI Docs</a>\n      <a href="/metrics" target="_blank" class="link-btn">Prometheus Metrics</a>',
        '<span class="badge neutral">Live Demo（支持免 Key 演示 + 自填 API Key 实测）</span>',
    )
    html = html.replace(
        '<option value="upload">上传本地 JSONL 评论文件</option>',
        '<option value="upload">真实 LLM 体验：上传/粘贴自定义评论（BYOK）</option>',
    )
    html = html.replace(
        '<div id="uploadRow" class="field hidden">',
        BYOK_PANEL_HTML + '\n\n      <div id="uploadRow" class="field hidden">',
    )
    (output_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Built Static Space (with BYOK live LLM) in {output_dir} ({sum(1 for p in output_dir.rglob('*') if p.is_file())} files)")


if __name__ == "__main__":
    build_static_space(PROJECT_ROOT / "extract_agent_output" / "hf_static_space")
