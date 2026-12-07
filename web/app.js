(() => {
  const state = {
    samples: [],
    uploadedReviews: null,
    currentRunId: null,
    currentResult: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Match Python Unicode code-point [start, end) slicing even with emoji
  function renderHighlightedText(fullText, start, end) {
    const chars = Array.from(fullText || "");
    const s = Math.max(0, Math.min(start, chars.length));
    const e = Math.max(s, Math.min(end, chars.length));
    const before = escapeHtml(chars.slice(0, s).join(""));
    const mid = escapeHtml(chars.slice(s, e).join(""));
    const after = escapeHtml(chars.slice(e).join(""));
    return `${before}<mark class="hl-quote">${mid}</mark>${after}`;
  }

  function getAuthHeaders() {
    const key = $("apiKeyInput").value.trim();
    const headers = { "Content-Type": "application/json" };
    if (key) headers["X-API-Key"] = key;
    return headers;
  }

  function appendEvent(type, detail) {
    const li = document.createElement("li");
    li.innerHTML = `<strong>[${escapeHtml(type)}]</strong> ${escapeHtml(detail)}`;
    const ul = $("eventTimeline");
    ul.appendChild(li);
    ul.scrollTop = ul.scrollHeight;
  }

  function updateStatsPills(stats = {}) {
    const pills = [
      `缓存命中: ${stats.cache_hits ?? 0}`,
      `自动修复: ${stats.repair_successes ?? 0}/${stats.repair_attempts ?? 0}`,
      `待复核: ${stats.needs_review_count ?? 0}`,
    ];
    $("statsPills").innerHTML = pills
      .map((text) => `<span class="badge neutral">${escapeHtml(text)}</span>`)
      .join("");
  }

  async function loadSamples() {
    try {
      const resp = await fetch("/api/v2/compare/samples");
      const data = await resp.json();
      state.samples = data.samples || [];
      if (state.samples.length > 0) {
        $("questionInput").value = state.samples[0].default_question;
        renderQuickQuestions(state.samples[0].questions || []);
      }
    } catch (err) {
      console.error("加载示例失败", err);
    }
  }

  function renderQuickQuestions(questions) {
    const box = $("quickQuestions");
    box.innerHTML = "";
    questions.forEach((q) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = q;
      btn.onclick = () => { $("questionInput").value = q; };
      box.appendChild(btn);
    });
  }

  $("sampleSelect").addEventListener("change", (e) => {
    const val = e.target.value;
    $("uploadRow").classList.toggle("hidden", val !== "upload");
    if (val === "upload") {
      $("backendSelect").value = "llm";
      $("optDynamic").checked = true;
    } else {
      $("backendSelect").value = "fixture";
      const found = state.samples.find((s) => s.id === val);
      if (found) {
        $("questionInput").value = found.default_question;
        renderQuickQuestions(found.questions || []);
      }
    }
  });

  $("fileInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const text = await file.text();
    try {
      const rows = text
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean)
        .map((line) => JSON.parse(line));
      state.uploadedReviews = rows;
      $("uploadInfo").textContent = `已解析 ${rows.length} 条评论（${file.name}）`;
    } catch (err) {
      state.uploadedReviews = null;
      $("uploadInfo").textContent = `JSONL 解析失败: ${err.message}`;
    }
  });

  function renderHitl(output) {
    const pending = (output.pending_review || [])[0];
    if (!pending) return;
    $("hitlSection").classList.remove("hidden");
    const list = $("hitlList");
    list.innerHTML = "";

    const failedMap = pending.failed || {};
    const reviewsByKey = {};
    (pending.reviews || []).forEach((r) => {
      reviewsByKey[JSON.stringify([r.product_id, r.review_id])] = r;
    });

    Object.entries(failedMap).forEach(([key, info]) => {
      const review = reviewsByKey[key] || {};
      const div = document.createElement("div");
      div.className = "hitl-item";
      div.dataset.reviewKey = key;
      const defaultPayload = JSON.stringify({ facts: [] }, null, 2);
      div.innerHTML = `
        <div><strong>${escapeHtml(key)}</strong> · 来源：${escapeHtml(review.source || "")}</div>
        <p class="review-text" style="margin-top:6px;">${escapeHtml(review.text || "")}</p>
        <div class="hitl-error">合约报错：${escapeHtml(info.error || "未知错误")}</div>
        <div class="hitl-actions">
          <label><input type="radio" name="act-${escapeHtml(key)}" value="exclude" checked /> 明确排除此条（从分母中单列）</label>
          <label><input type="radio" name="act-${escapeHtml(key)}" value="correct" /> 手动修正事实 JSON</label>
        </div>
        <textarea class="hitl-textarea hidden">${escapeHtml(defaultPayload)}</textarea>
      `;
      const radios = div.querySelectorAll('input[type="radio"]');
      const ta = div.querySelector("textarea");
      radios.forEach((r) => {
        r.addEventListener("change", () => {
          ta.classList.toggle("hidden", r.value !== "correct" || !r.checked);
        });
      });
      list.appendChild(div);
    });
  }

  function renderEvidence(group, polarityFilter) {
    const items = (group.evidence || []).filter(
      (item) => polarityFilter === "all" || item.polarity === polarityFilter
    );
    const labelMap = { all: "全部提及", negative: "负面", positive: "正面", neutral: "中立" };
    $("evidenceTitle").textContent = `${group.product_id} · ${group.aspect} · ${labelMap[polarityFilter]}`;
    $("evidenceCount").textContent = `${items.length} 条`;

    const reviewTexts = (state.currentResult?.analysis?.review_texts) || {};
    const list = $("evidenceList");
    if (!items.length) {
      list.innerHTML = `<p class="muted">当前筛选下没有可引用的原文事实。</p>`;
      return;
    }

    list.innerHTML = items.map((item) => {
      const rKey = JSON.stringify([item.product_id || group.product_id, item.review_id]);
      const fullText = reviewTexts[rKey] || item.quote;
      const highlighted = reviewTexts[rKey]
        ? renderHighlightedText(fullText, item.start, item.end)
        : `<mark class="hl-quote">${escapeHtml(item.quote)}</mark>`;
      const condBadge = item.condition
        ? `<span class="badge warn">条件: ${escapeHtml(item.condition)}</span>`
        : "";
      return `
        <div class="evidence-card">
          <div class="evidence-meta">
            <span class="badge ${escapeHtml(item.polarity)}">${escapeHtml(item.polarity)}</span>
            <span>评论 ${escapeHtml(item.review_id)}</span>
            <span>偏移 [${item.start}, ${item.end})</span>
            ${condBadge}
            <span>${escapeHtml(item.source || "")}</span>
          </div>
          <p class="review-text">${highlighted}</p>
        </div>
      `;
    }).join("");
  }

  function renderResult(output) {
    state.currentResult = output;
    updateStatsPills(output.stats || {});

    if (output.status === "needs_review") {
      $("resultSection").classList.add("hidden");
      renderHitl(output);
      return;
    }

    $("hitlSection").classList.add("hidden");
    $("resultSection").classList.remove("hidden");

    const badge = $("statusBadge");
    badge.textContent = `${output.status} · ${output.elapsed_ms ?? 0}ms`;
    badge.className = `badge ${output.status === "completed" ? "positive" : "warn"}`;

    const groups = output.analysis?.groups || [];
    const tbody = $("statsTable").querySelector("tbody");
    tbody.innerHTML = "";

    groups.forEach((g, idx) => {
      const share = g.negative_share_of_analyzed != null
        ? `${(g.negative_share_of_analyzed * 100).toFixed(1)}%`
        : "不可计算";
      const tr = document.createElement("tr");
      const numCell = (val, filter, cls = "") =>
        val > 0
          ? `<button type="button" class="num-btn ${cls}" data-g="${idx}" data-f="${filter}">${val}</button>`
          : `<span class="muted">0</span>`;

      tr.innerHTML = `
        <td><strong>${escapeHtml(g.product_id)}</strong></td>
        <td>${escapeHtml(g.aspect)}</td>
        <td>${g.total_reviews}/${g.analyzed_reviews}/${g.excluded_reviews}</td>
        <td>${numCell(g.mention_reviews, "all")}</td>
        <td>${numCell(g.negative_reviews, "negative", "neg")}</td>
        <td>${numCell(g.positive_reviews, "positive", "pos")}</td>
        <td>${numCell(g.neutral_reviews, "neutral")}</td>
        <td>${share}</td>
      `;
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll(".num-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        tbody.querySelectorAll(".num-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderEvidence(groups[Number(btn.dataset.g)], btn.dataset.f);
      });
    });

    // 默认选中第一条有证据的分组
    const firstBtn = tbody.querySelector(".num-btn");
    if (firstBtn) firstBtn.click();

    const condBox = $("conditionsBox");
    condBox.innerHTML = groups
      .filter((g) => (g.negative_conditions || []).length > 0)
      .map((g) => {
        const items = g.negative_conditions
          .map((c) => `${escapeHtml(c.condition || "原文未说明")} (${c.review_count}条)`)
          .join(" · ");
        return `<div class="cond-group"><strong>${escapeHtml(g.product_id)} · ${escapeHtml(g.aspect)} 负面触发条件：</strong>${items}</div>`;
      })
      .join("");
  }

  async function startStream() {
    const sampleVal = $("sampleSelect").value;
    const question = $("questionInput").value.trim();
    if (!question) return alert("请输入分析问题");
    if (sampleVal === "upload" && !state.uploadedReviews) return alert("请先上传有效的 JSONL 评论文件");

    $("runBtn").disabled = true;
    $("progressSection").classList.remove("hidden");
    $("hitlSection").classList.add("hidden");
    $("resultSection").classList.add("hidden");
    $("eventTimeline").innerHTML = "";
    $("progressBar").style.width = "5%";
    updateStatsPills({});

    const payload = {
      question,
      backend: $("backendSelect").value,
      dynamic_aspects: $("optDynamic").checked,
      allow_single_product: $("optSingle").checked,
      enable_cache: $("optCache").checked,
    };
    if (sampleVal === "upload") {
      payload.reviews = state.uploadedReviews;
    } else {
      payload.sample_id = sampleVal;
    }

    try {
      const resp = await fetch("/api/v2/compare/stream", {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || resp.statusText);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() || "";

        for (const frame of frames) {
          let eventType = "message";
          const dataLines = [];
          for (const line of frame.split(/\r?\n/)) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (!dataLines.length) continue;
          const evt = JSON.parse(dataLines.join("\n"));
          handleSseEvent(eventType, evt);
        }
      }
    } catch (err) {
      appendEvent("error", err.message);
      alert(`分析请求失败: ${err.message}`);
    } finally {
      $("runBtn").disabled = false;
    }
  }

  function handleSseEvent(type, evt) {
    if (type === "start") {
      state.currentRunId = evt.run_id;
      $("runIdBadge").textContent = evt.run_id;
      appendEvent("start", `共 ${evt.total_reviews} 条输入评论`);
    } else if (type === "aspects_discovered") {
      appendEvent("aspects", `发现动态方面: ${(evt.aspects || []).join(", ")}`);
    } else if (type === "plan_ready") {
      const p = evt.plan || {};
      appendEvent("plan", `状态=${p.status}，商品=${(p.product_ids || []).join("/")}，方面=${(p.aspects || []).join("/")}`);
    } else if (type === "extract_progress") {
      const pct = evt.total ? Math.round((evt.completed / evt.total) * 85) + 10 : 50;
      $("progressBar").style.width = `${Math.min(95, pct)}%`;
      appendEvent("extract", `${evt.completed}/${evt.total}（缓存命中 ${evt.cache_hits}，自修复 ${evt.repaired}，待复核 ${evt.needs_review}）`);
    } else if (type === "repair_attempt") {
      appendEvent("repair", `${evt.review_key} 第 ${evt.attempt} 轮定向修复: ${evt.error}`);
    } else if (type === "needs_review") {
      appendEvent("needs_review", `共 ${evt.failed_count} 条评论挂起等待人工复核`);
    } else if (type === "aggregate_done") {
      $("progressBar").style.width = "100%";
      appendEvent("duckdb", `聚合完成（${evt.groups} 组，耗时 ${evt.elapsed_ms}ms）`);
    } else if (type === "result") {
      $("progressBar").style.width = "100%";
      renderResult(evt.data);
    } else if (type === "error") {
      appendEvent("error", evt.content || "未知错误");
    }
  }

  $("resumeBtn").addEventListener("click", async () => {
    if (!state.currentRunId) return;
    const corrections = {};
    const exclude = [];
    try {
      document.querySelectorAll("#hitlList .hitl-item").forEach((item) => {
        const key = item.dataset.reviewKey;
        const mode = item.querySelector('input[type="radio"]:checked').value;
        if (mode === "exclude") {
          exclude.push(key);
        } else {
          corrections[key] = JSON.parse(item.querySelector("textarea").value);
        }
      });
    } catch (err) {
      return alert(`修正 JSON 格式错误: ${err.message}`);
    }

    $("resumeBtn").disabled = true;
    try {
      const resp = await fetch(`/api/v2/compare/${encodeURIComponent(state.currentRunId)}/review`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({ corrections, exclude }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || resp.statusText);
      appendEvent("human_review", `复核已提交（修正 ${Object.keys(corrections).length} 条，排除 ${exclude.length} 条），恢复完成`);
      renderResult(data);
    } catch (err) {
      alert(`恢复任务失败: ${err.message}`);
    } finally {
      $("resumeBtn").disabled = false;
    }
  });

  $("runBtn").addEventListener("click", startStream);
  loadSamples();
})();
