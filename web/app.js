(() => {
  const state = {
    q: "",
    mode: "hybrid",
    source: "all",
    days: 0,
    month: "all",
    animated: false,
    hasText: false,
    offset: 0,
    limit: 80,
    total: 0,
    loadingMore: false,
    items: [],
    imageQueryFile: null,
    imageQueryUrl: null,
    similarToId: null,
    lightboxIndex: -1,
    paused: false,
    monthsPopulated: false,
    colCount: 5,
  };

  const $ = (id) => document.getElementById(id);
  const svgIcon = (name, cls = "ico") => `<svg class="${cls}" aria-hidden="true"><use href="#ico-${name}"></use></svg>`;

  const el = {
    searchInput: $("searchInput"),
    searchKbd: $("searchKbd"),
    btnSearch: $("btnSearch"),
    btnClearText: $("btnClearText"),
    imageFileInput: $("imageFileInput"),
    imageQueryChip: $("imageQueryChip"),
    imageQueryPreview: $("imageQueryPreview"),
    clearImageQuery: $("clearImageQuery"),
    modeGroup: $("modeGroup"),
    sourceGroup: $("sourceGroup"),
    daysGroup: $("daysGroup"),
    monthSelect: $("monthSelect"),
    chkAnimated: $("chkAnimated"),
    chkHasText: $("chkHasText"),
    resultMeta: $("resultMeta"),
    gallery: $("gallery"),
    emptyState: $("emptyState"),
    emptyTitle: $("emptyTitle"),
    emptyDesc: $("emptyDesc"),
    emptySetupBtn: $("emptySetupBtn"),
    btnLoadMore: $("btnLoadMore"),
    statusDot: $("statusDot"),
    statusText: $("statusText"),
    statusFill: $("statusFill"),
    statusPill: $("statusPill"),
    btnToggleIndex: $("btnToggleIndex"),
    btnRescan: $("btnRescan"),
    btnTheme: $("btnTheme"),
    brandReset: $("brandReset"),
    lightbox: $("lightbox"),
    lbBackdrop: $("lbBackdrop"),
    lbClose: $("lbClose"),
    lbPrev: $("lbPrev"),
    lbNext: $("lbNext"),
    lbImage: $("lbImage"),
    lbMeta: $("lbMeta"),
    lbOcr: $("lbOcr"),
    lbCopyAuto: $("lbCopyAuto"),
    lbCopyFile: $("lbCopyFile"),
    lbSimilar: $("lbSimilar"),
    lbReveal: $("lbReveal"),
    lbCopyOcr: $("lbCopyOcr"),
    dropOverlay: $("dropOverlay"),
    toast: $("toast"),
  };

  let toastTimer = null;
  function showToast(msg, ms = 2200) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add("hidden"), ms);
  }

  function formatTime(ts) {
    if (!ts) return "-";
    const d = new Date(ts * 1000);
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function formatBytes(bytes) {
    if (!bytes) return "-";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function highlightText(text, query) {
    const safe = escapeHtml(text);
    const q = (query || "").trim();
    if (!q) return safe;
    const parts = q.split(/\s+/).filter((p) => p.length > 0);
    if (!parts.length) return safe;
    const escaped = parts.map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const re = new RegExp(`(${escaped.join("|")})`, "gi");
    return safe.replace(re, "<mark>$1</mark>");
  }

  function computeColCount() {
    const w = el.gallery.clientWidth || window.innerWidth;
    if (w >= 1480) return 6;
    if (w >= 1180) return 5;
    if (w >= 900) return 4;
    if (w >= 600) return 3;
    return 2;
  }

  // Shortest-column balanced masonry (keeps relevance left-to-right)
  let masonryCols = [];
  let masonryHeights = [];

  function resetGallery() {
    el.gallery.innerHTML = "";
    state.colCount = computeColCount();
    masonryCols = [];
    masonryHeights = [];
    for (let i = 0; i < state.colCount; i++) {
      const col = document.createElement("div");
      col.className = "masonry-col";
      el.gallery.appendChild(col);
      masonryCols.push(col);
      masonryHeights.push(0);
    }
  }

  function createCard(item, index) {
    const card = document.createElement("div");
    card.className = "card";
    card.dataset.index = String(index);

    const isLong = item.width > 0 && item.height / item.width > 2.4;
    const badges = [];
    if (item.is_animated) badges.push('<span class="badge gif">GIF</span>');
    if (item.in_emoji && !item.in_pic) badges.push('<span class="badge emoji">表情包</span>');
    if (isLong) badges.push('<span class="badge long">长图</span>');
    if (item.match_type === "both") badges.push('<span class="badge both">文字+画面</span>');
    else if (item.match_type === "ocr" || item.match_type === "ocr_exact") badges.push('<span class="badge ocr">文字命中</span>');

    const snippet = item.ocr_text
      ? `<div class="card-ocr-snippet">${highlightText(item.ocr_text.replace(/\n+/g, " · "), state.q)}</div>`
      : "";

    const simText = item.visual_sim != null && item.match_type !== "recent"
      ? `${(item.visual_sim * 100).toFixed(1)}%`
      : item.month;

    const ratioStyle = item.width > 0 && item.height > 0
      ? `aspect-ratio: ${Math.max(item.width / item.height, 0.52).toFixed(4)}`
      : "aspect-ratio: 1 / 1";

    card.innerHTML = `
      <div class="card-img-wrap" style="${ratioStyle}">
        <img src="${item.thumb_url}" loading="lazy" decoding="async" alt="" />
        <div class="card-badges">${badges.join("")}</div>
        <div class="card-hover-actions">
          <button class="card-act-btn copy" data-act="copy" title="复制到剪贴板，回 QQ 按 Ctrl+V">${svgIcon("copy", "ico ico-xs")}<span>复制</span></button>
          <button class="card-act-btn" data-act="similar" title="查找相似图片">${svgIcon("sparkles", "ico ico-xs")}</button>
          <button class="card-act-btn" data-act="reveal" title="在资源管理器中定位">${svgIcon("folder-open", "ico ico-xs")}</button>
        </div>
      </div>
      <div class="card-footer">
        ${snippet}
        <div class="card-sub">
          <span>${formatTime(item.mtime)}</span>
          <span>${simText}</span>
        </div>
      </div>
    `;

    card.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-act]");
      if (btn) {
        e.stopPropagation();
        const act = btn.dataset.act;
        if (act === "copy") copyImage(item, "auto");
        else if (act === "similar") searchSimilarById(item);
        else if (act === "reveal") revealImage(item);
        return;
      }
      openLightbox(index);
    });

    return card;
  }

  function appendItemsToMasonry(items, startIndex) {
    if (!masonryCols.length) resetGallery();
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      let minIdx = 0;
      for (let c = 1; c < masonryCols.length; c++) {
        const hC = masonryCols[c].offsetHeight || masonryHeights[c];
        const hM = masonryCols[minIdx].offsetHeight || masonryHeights[minIdx];
        if (hC < hM) minIdx = c;
      }
      const card = createCard(item, startIndex + i);
      masonryCols[minIdx].appendChild(card);

      const ratio = item.width > 0 && item.height > 0 ? Math.min(item.height / item.width, 1.92) : 1.0;
      const footerH = item.ocr_text ? 0.32 : 0.16;
      masonryHeights[minIdx] += ratio + footerH;
    }
  }

  function updateLoadMoreButton(canLoadMore) {
    el.btnLoadMore.disabled = false;
    el.btnLoadMore.classList.toggle("hidden", !canLoadMore);
    if (canLoadMore) {
      const totStr = state.total > state.items.length ? `（已显示 ${state.items.length.toLocaleString()} / ${state.total.toLocaleString()}）` : `（已显示 ${state.items.length} 张）`;
      el.btnLoadMore.textContent = `加载更多${totStr}`;
    }
  }

  function appendUniqueItems(fetchedItems) {
    const existingIds = new Set(state.items.map((x) => x.id));
    const fresh = fetchedItems.filter((x) => !existingIds.has(x.id));
    if (fresh.length > 0) {
      const startIdx = state.items.length;
      state.items = state.items.concat(fresh);
      appendItemsToMasonry(fresh, startIdx);
    }
    return fresh.length;
  }

  function rerenderMasonry() {
    resetGallery();
    appendItemsToMasonry(state.items, 0);
  }

  async function runSearch(append = false) {
    if (append && state.loadingMore) return;
    if (!append) {
      state.offset = 0;
    } else {
      state.loadingMore = true;
      el.btnLoadMore.disabled = true;
      el.btnLoadMore.textContent = "加载中...";
    }

    const savedScrollY = append ? window.scrollY : null;

    try {
      if (state.imageQueryFile) {
        const reqLimit = append ? Math.min(200, state.items.length + 60) : 60;
        const fd = new FormData();
        fd.append("file", state.imageQueryFile);
        if (state.source !== "all") fd.append("source", state.source);
        if (state.month !== "all") fd.append("month", state.month);
        if (state.days > 0) fd.append("days", String(state.days));
        if (state.animated) fd.append("animated", "true");
        fd.append("limit", String(reqLimit));

        if (!append) el.resultMeta.textContent = "以图搜图中...";
        const resp = await fetch("/api/search/image", { method: "POST", body: fd });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "搜图失败");
        const fetched = data.items || [];
        state.total = data.total || fetched.length;
        if (append) {
          const added = appendUniqueItems(fetched);
          el.resultMeta.textContent = `以图搜图 · 已展示 ${state.items.length} 张 · ${data.elapsed_ms} ms`;
          updateLoadMoreButton(added > 0 && state.items.length < 200);
        } else {
          state.items = fetched;
          renderResults(data.elapsed_ms, false, "以图搜图");
          updateLoadMoreButton(fetched.length >= reqLimit && reqLimit < 200);
        }
        return;
      }

      if (state.similarToId != null) {
        const reqLimit = append ? Math.min(200, state.items.length + 60) : 60;
        const params = new URLSearchParams({ limit: String(reqLimit) });
        if (state.source !== "all") params.set("source", state.source);
        if (state.animated) params.set("animated", "true");
        if (!append) el.resultMeta.textContent = "查找相似图中...";
        const resp = await fetch(`/api/images/${state.similarToId}/similar?${params}`);
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "相似搜索失败");
        const fetched = data.items || [];
        state.total = data.total || fetched.length;
        if (append) {
          const added = appendUniqueItems(fetched);
          el.resultMeta.textContent = `相似图片 · 已展示 ${state.items.length} 张 · ${data.elapsed_ms} ms`;
          updateLoadMoreButton(added > 0 && state.items.length < 200);
        } else {
          state.items = fetched;
          renderResults(data.elapsed_ms, false, "相似图片");
          updateLoadMoreButton(fetched.length >= reqLimit && reqLimit < 200);
        }
        return;
      }

      const isTextQuery = !!state.q;
      const reqLimit = isTextQuery ? (append ? Math.min(300, state.items.length + state.limit) : state.limit) : state.limit;
      const reqOffset = isTextQuery ? 0 : (append ? state.items.length : 0);
      state.offset = reqOffset;

      const params = new URLSearchParams({
        q: state.q,
        mode: state.mode,
        limit: String(reqLimit),
        offset: String(reqOffset),
      });
      if (state.source !== "all") params.set("source", state.source);
      if (state.month !== "all") params.set("month", state.month);
      if (state.days > 0) params.set("days", String(state.days));
      if (state.animated) params.set("animated", "true");
      if (state.hasText) params.set("has_text", "true");

      if (!append) el.resultMeta.textContent = isTextQuery ? "搜索中..." : "加载中...";

      const resp = await fetch(`/api/search?${params}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "搜索失败");

      const newItems = data.items || [];
      state.total = data.total || 0;
      if (append) {
        const added = appendUniqueItems(newItems);
        if (isTextQuery) {
          el.resultMeta.textContent = `匹配 ${state.total.toLocaleString()} 张（已展示 ${state.items.length} 张）· ${data.elapsed_ms} ms`;
          updateLoadMoreButton(added > 0 && state.items.length < Math.min(300, state.total));
        } else {
          el.resultMeta.textContent = `最新优先 · 已展示 ${state.items.length.toLocaleString()} / ${state.total.toLocaleString()} 张`;
          updateLoadMoreButton(added > 0 && state.items.length < state.total);
        }
      } else {
        state.items = newItems;
        renderResults(data.elapsed_ms, !isTextQuery);
        const canLoadMore = isTextQuery
          ? state.items.length < Math.min(300, state.total)
          : state.items.length < state.total;
        updateLoadMoreButton(canLoadMore);
      }
    } catch (err) {
      showToast(err.message || "加载失败");
      if (append) updateLoadMoreButton(true);
    } finally {
      state.loadingMore = false;
      if (savedScrollY !== null && Math.abs(window.scrollY - savedScrollY) > 120) {
        window.scrollTo({ top: savedScrollY, behavior: "instant" });
      }
    }
  }

  function renderResults(elapsedMs, isRecent, customLabel = "") {
    if (!state.items.length) {
      el.gallery.innerHTML = "";
      el.emptyState.classList.remove("hidden");
      el.btnLoadMore.classList.add("hidden");
      el.resultMeta.textContent = "0 条结果";
      return;
    }

    el.emptyState.classList.add("hidden");
    el.emptySetupBtn?.classList.add("hidden");
    rerenderMasonry();

    if (customLabel) {
      el.resultMeta.textContent = `${customLabel} · ${state.items.length} 张 · ${elapsedMs} ms`;
    } else if (isRecent) {
      el.resultMeta.textContent = `最新优先 · 共 ${state.total.toLocaleString()} 张`;
    } else {
      el.resultMeta.textContent = `匹配 ${state.total.toLocaleString()} 张 · ${elapsedMs} ms`;
    }
  }

  async function copyImage(item, mode = "auto") {
    try {
      const resp = await fetch(`/api/images/${item.id}/copy?mode=${mode}`, { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "复制失败");
      const tip = data.mode_used === "file"
        ? "已复制图片文件（保留动图），回 QQ 按 Ctrl+V 发送"
        : "已复制到剪贴板，回 QQ 按 Ctrl+V 发送";
      showToast(tip, 2400);
    } catch (err) {
      showToast(`复制失败：${err.message}`, 3000);
    }
  }

  async function revealImage(item) {
    try {
      const resp = await fetch(`/api/images/${item.id}/reveal`, { method: "POST" });
      if (!resp.ok) {
        const d = await resp.json();
        throw new Error(d.detail || "无法定位文件");
      }
      showToast("已在资源管理器中定位文件");
    } catch (err) {
      showToast(err.message);
    }
  }

  function setImageQueryChip(previewUrl, labelText = "以图搜图") {
    el.imageQueryPreview.src = previewUrl;
    el.imageQueryChip.querySelector("span").textContent = labelText;
    el.imageQueryChip.classList.remove("hidden");
  }

  function clearImageQuery(triggerSearch = true) {
    if (state.imageQueryUrl) {
      URL.revokeObjectURL(state.imageQueryUrl);
      state.imageQueryUrl = null;
    }
    state.imageQueryFile = null;
    state.similarToId = null;
    el.imageQueryChip.classList.add("hidden");
    el.imageFileInput.value = "";
    if (triggerSearch) runSearch(false);
  }

  function searchByUploadedFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showToast("请粘贴或拖入图片文件");
      return;
    }
    clearImageQuery(false);
    state.imageQueryFile = file;
    state.imageQueryUrl = URL.createObjectURL(file);
    setImageQueryChip(state.imageQueryUrl, "以图搜图");
    runSearch(false);
  }

  function searchSimilarById(item) {
    closeLightbox();
    clearImageQuery(false);
    state.similarToId = item.id;
    setImageQueryChip(item.thumb_url, "相似图");
    runSearch(false);
  }

  function openLightbox(index) {
    if (index < 0 || index >= state.items.length) return;
    state.lightboxIndex = index;
    const item = state.items[index];

    el.lbImage.src = item.full_url;
    el.lbOcr.textContent = item.ocr_text || "（未检测到文字，或尚未完成 OCR 识别）";

    const tierLabel = item.quality_tier === 3 ? "原图 Ori" : item.quality_tier === 2 ? "高清缓存 _720" : "预览缓存 _0";
    const srcLabel = item.in_pic && item.in_emoji ? "群聊图片 + 表情包" : item.in_emoji ? "表情包" : "群聊图片";

    el.lbMeta.innerHTML = `
      <dt>时间</dt><dd>${formatTime(item.mtime)}</dd>
      <dt>来源</dt><dd>${srcLabel}</dd>
      <dt>规格</dt><dd>${item.width || "?"} × ${item.height || "?"} · ${(item.real_format || "").toUpperCase()}${item.is_animated ? " (动图)" : ""}</dd>
      <dt>大小</dt><dd>${formatBytes(item.file_size)} · ${tierLabel}</dd>
      <dt>MD5</dt><dd style="font-family:ui-monospace,Consolas,monospace;font-size:11px">${item.md5}</dd>
    `;

    el.lightbox.classList.remove("hidden");
    el.lbPrev.disabled = index <= 0;
    el.lbNext.disabled = index >= state.items.length - 1;
  }

  function closeLightbox() {
    el.lightbox.classList.add("hidden");
    state.lightboxIndex = -1;
  }

  function updateThemeButton() {
    const isLight = document.body.classList.contains("light");
    el.btnTheme.innerHTML = svgIcon(isLight ? "moon" : "sun");
  }

  function updatePauseButton() {
    el.btnToggleIndex.innerHTML = svgIcon(state.paused ? "play" : "pause");
  }

  async function pollStatus() {
    try {
      const resp = await fetch("/api/status");
      if (!resp.ok) return;
      const st = await resp.json();
      window.QQSearchApp.lastStatus = st;

      if (st.needs_setup) {
        el.statusDot.className = "dot paused";
        el.statusText.textContent = "等待初次配置";
        el.emptyTitle.textContent = "尚未配置 QQ 图片目录";
        el.emptyDesc.textContent = "打开配置向导即可自动检测本机 QQ 目录，几秒开始搜图。";
        el.emptySetupBtn?.classList.remove("hidden");
        if (!window.QQSearchApp.autoWizardOpened) {
          window.QQSearchApp.autoWizardOpened = true;
          window.QQSearchApp.openWizard?.();
        }
        return;
      }

      if (!window.QQSearchApp.defaultModeApplied && st.default_search_mode) {
        window.QQSearchApp.defaultModeApplied = true;
        window.QQSearchApp.setSearchMode(st.default_search_mode, false);
      }

      const s = st.stats || {};
      const total = s.total || 0;
      const embDone = s.embedded || 0;
      const ocrDone = s.ocr_done || 0;
      const pct = total > 0 ? Math.min(100, (((embDone + ocrDone) / 2) / total) * 100) : 0;

      state.paused = !!st.paused;
      updatePauseButton();
      el.statusFill.style.width = `${pct.toFixed(1)}%`;

      el.statusDot.className = "dot";
      if (st.state === "error") {
        el.statusDot.classList.add("err");
        el.statusText.textContent = st.last_error || "索引异常";
      } else if (st.state === "scanning") {
        el.statusDot.classList.add("busy");
        el.statusText.textContent = "正在扫描 QQ 目录...";
      } else if (st.state === "loading_models") {
        el.statusDot.classList.add("busy");
        el.statusText.textContent = "正在加载模型...";
      } else if (st.state === "indexing") {
        el.statusDot.classList.add("busy");
        const embPct = total > 0 ? ((embDone / total) * 100).toFixed(1) : "0.0";
        const ocrPct = total > 0 ? ((ocrDone / total) * 100).toFixed(1) : "0.0";
        const spd = st.embed_rate > 0 && embDone < total
          ? `· ${st.embed_rate}/s`
          : st.ocr_rate > 0 ? `· ${st.ocr_rate}/s` : "";
        el.statusText.textContent = `画面 ${embDone.toLocaleString()}/${total.toLocaleString()} (${embPct}%) · 文字 ${ocrDone.toLocaleString()} (${ocrPct}%) ${spd}`.trim();
      } else if (st.state === "paused") {
        el.statusDot.classList.add("paused");
        el.statusText.textContent = `已暂停 · 画面 ${embDone.toLocaleString()} · 文字 ${ocrDone.toLocaleString()}`;
      } else {
        el.statusDot.classList.add("ok");
        el.statusText.textContent = `已就绪 ${total.toLocaleString()} 张 · 实时监听`;
      }

      if (!state.monthsPopulated && Array.isArray(s.months) && s.months.length > 0) {
        state.monthsPopulated = true;
        const cur = el.monthSelect.value;
        el.monthSelect.innerHTML = '<option value="all">所有月份</option>';
        for (const m of s.months) {
          const opt = document.createElement("option");
          opt.value = m.month;
          opt.textContent = `${m.month} (${m.count})`;
          el.monthSelect.appendChild(opt);
        }
        el.monthSelect.value = cur || "all";
        if (state.items.length === 0 && !state.q) runSearch(false);
      }
    } catch {
      el.statusDot.className = "dot err";
      el.statusText.textContent = "服务未连接";
    }
  }

  // Event bindings
  el.btnSearch.addEventListener("click", () => {
    state.q = el.searchInput.value.trim();
    clearImageQuery(false);
    runSearch(false);
  });

  el.searchInput.addEventListener("input", () => {
    const hasVal = !!el.searchInput.value;
    el.btnClearText.classList.toggle("hidden", !hasVal);
    el.searchKbd?.classList.toggle("hidden", hasVal);
  });

  el.searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      state.q = el.searchInput.value.trim();
      clearImageQuery(false);
      runSearch(false);
    }
  });

  el.btnClearText.addEventListener("click", () => {
    el.searchInput.value = "";
    el.btnClearText.classList.add("hidden");
    el.searchKbd?.classList.remove("hidden");
    state.q = "";
    runSearch(false);
    el.searchInput.focus();
  });

  el.brandReset.addEventListener("click", () => {
    el.searchInput.value = "";
    el.btnClearText.classList.add("hidden");
    el.searchKbd?.classList.remove("hidden");
    state.q = "";
    state.days = 0;
    state.month = "all";
    state.source = "all";
    state.animated = false;
    state.hasText = false;
    el.monthSelect.value = "all";
    el.chkAnimated.checked = false;
    el.chkHasText.checked = false;
    document.querySelectorAll("#sourceGroup .chip").forEach((b) => b.classList.toggle("active", b.dataset.source === "all"));
    document.querySelectorAll("#daysGroup .chip").forEach((b) => b.classList.toggle("active", b.dataset.days === "0"));
    clearImageQuery(true);
  });

  el.imageFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) searchByUploadedFile(file);
  });

  el.clearImageQuery.addEventListener("click", () => clearImageQuery(true));

  el.modeGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-mode]");
    if (!btn) return;
    state.mode = btn.dataset.mode;
    el.modeGroup.querySelectorAll(".chip").forEach((b) => b.classList.toggle("active", b === btn));
    if (state.q) runSearch(false);
  });

  el.sourceGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-source]");
    if (!btn) return;
    state.source = btn.dataset.source;
    el.sourceGroup.querySelectorAll(".chip").forEach((b) => b.classList.toggle("active", b === btn));
    runSearch(false);
  });

  el.daysGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-days]");
    if (!btn) return;
    state.days = Number(btn.dataset.days);
    if (state.days > 0) {
      state.month = "all";
      el.monthSelect.value = "all";
    }
    el.daysGroup.querySelectorAll(".chip").forEach((b) => b.classList.toggle("active", b === btn));
    runSearch(false);
  });

  el.monthSelect.addEventListener("change", () => {
    state.month = el.monthSelect.value;
    if (state.month !== "all") {
      state.days = 0;
      el.daysGroup.querySelectorAll(".chip").forEach((b) => b.classList.toggle("active", b.dataset.days === "0"));
    }
    runSearch(false);
  });

  el.chkAnimated.addEventListener("change", () => {
    state.animated = el.chkAnimated.checked;
    runSearch(false);
  });

  el.chkHasText.addEventListener("change", () => {
    state.hasText = el.chkHasText.checked;
    runSearch(false);
  });

  el.btnLoadMore.addEventListener("click", (e) => {
    e.preventDefault();
    el.btnLoadMore.blur();
    runSearch(true);
  });

  el.btnToggleIndex.addEventListener("click", async () => {
    const ep = state.paused ? "/api/indexer/resume" : "/api/indexer/pause";
    await fetch(ep, { method: "POST" });
    showToast(state.paused ? "已恢复后台历史索引" : "已暂停历史索引（实时新图监控仍运行）");
    pollStatus();
  });

  el.btnRescan.addEventListener("click", async () => {
    await fetch("/api/indexer/rescan", { method: "POST" });
    showToast("开始重新扫描 QQ 图片目录...");
    pollStatus();
  });

  // Theme
  const savedTheme = localStorage.getItem("qq_search_theme");
  if (savedTheme === "light") document.body.classList.add("light");
  updateThemeButton();
  el.btnTheme.addEventListener("click", () => {
    const isLight = document.body.classList.toggle("light");
    localStorage.setItem("qq_search_theme", isLight ? "light" : "dark");
    updateThemeButton();
  });

  // Lightbox controls
  el.lbBackdrop.addEventListener("click", closeLightbox);
  el.lbClose.addEventListener("click", closeLightbox);
  el.lbPrev.addEventListener("click", () => openLightbox(state.lightboxIndex - 1));
  el.lbNext.addEventListener("click", () => openLightbox(state.lightboxIndex + 1));
  el.lbCopyAuto.addEventListener("click", () => {
    const item = state.items[state.lightboxIndex];
    if (item) copyImage(item, "auto");
  });
  el.lbCopyFile.addEventListener("click", () => {
    const item = state.items[state.lightboxIndex];
    if (item) copyImage(item, "file");
  });
  el.lbSimilar.addEventListener("click", () => {
    const item = state.items[state.lightboxIndex];
    if (item) searchSimilarById(item);
  });
  el.lbReveal.addEventListener("click", () => {
    const item = state.items[state.lightboxIndex];
    if (item) revealImage(item);
  });
  el.lbCopyOcr.addEventListener("click", async () => {
    const item = state.items[state.lightboxIndex];
    if (!item || !item.ocr_text) {
      showToast("该图片没有识别到文字");
      return;
    }
    await navigator.clipboard.writeText(item.ocr_text);
    showToast("已复制 OCR 识别文本");
  });

  // Keyboard shortcuts & paste
  document.addEventListener("keydown", (e) => {
    const wizOpen = !document.getElementById("wizardModal")?.classList.contains("hidden");
    const setOpen = !document.getElementById("settingsModal")?.classList.contains("hidden");
    if (wizOpen || setOpen) {
      if (e.key === "Escape") window.QQSearchApp.closeModals?.();
      return;
    }

    if (!el.lightbox.classList.contains("hidden")) {
      if (e.key === "Escape") closeLightbox();
      else if (e.key === "ArrowLeft") openLightbox(state.lightboxIndex - 1);
      else if (e.key === "ArrowRight") openLightbox(state.lightboxIndex + 1);
      else if ((e.key === "c" || e.key === "C") && !e.ctrlKey && !e.metaKey) {
        const item = state.items[state.lightboxIndex];
        if (item) copyImage(item, "auto");
      }
      return;
    }
    if (e.key === "/" && document.activeElement !== el.searchInput && document.activeElement?.tagName !== "INPUT") {
      e.preventDefault();
      el.searchInput.focus();
      el.searchInput.select();
    }
  });

  document.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const it of items) {
      if (it.type.startsWith("image/")) {
        const file = it.getAsFile();
        if (file) {
          e.preventDefault();
          searchByUploadedFile(file);
          return;
        }
      }
    }
  });

  // Drag & drop
  let dragDepth = 0;
  document.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      dragDepth++;
      el.dropOverlay.classList.remove("hidden");
    }
  });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) el.dropOverlay.classList.add("hidden");
  });
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    el.dropOverlay.classList.add("hidden");
    const file = e.dataTransfer?.files?.[0];
    if (file) searchByUploadedFile(file);
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (computeColCount() !== state.colCount && state.items.length > 0) rerenderMasonry();
    }, 150);
  });

  // Public bridge for settings.js
  window.QQSearchApp = {
    lastStatus: null,
    autoWizardOpened: false,
    defaultModeApplied: false,
    svgIcon,
    showToast,
    pollStatus,
    refreshGallery: () => {
      state.monthsPopulated = false;
      runSearch(false);
    },
    setTheme: (theme) => {
      const isLight = theme === "light";
      document.body.classList.toggle("light", isLight);
      localStorage.setItem("qq_search_theme", isLight ? "light" : "dark");
      updateThemeButton();
    },
    getTheme: () => (document.body.classList.contains("light") ? "light" : "dark"),
    setSearchMode: (mode, trigger = false) => {
      if (!["hybrid", "semantic", "ocr"].includes(mode)) return;
      state.mode = mode;
      el.modeGroup.querySelectorAll(".chip").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
      if (trigger && state.q) runSearch(false);
    },
  };

  pollStatus();
  setInterval(pollStatus, 2500);
  runSearch(false);
})();
