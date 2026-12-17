(() => {
  const $ = (id) => document.getElementById(id);
  const app = () => window.QQSearchApp;
  const ico = (name, cls = "ico ico-xs") => `<svg class="${cls}" aria-hidden="true"><use href="#ico-${name}"></use></svg>`;

  const wiz = {
    step: 1,
    env: null,
    sources: [],
    selectedModel: "google/siglip2-so400m-patch14-384",
    hfEndpoint: "https://hf-mirror.com",
    perfPreset: "balanced",
  };

  const setState = {
    settings: null,
    env: null,
    sources: [],
    activeTab: "sources",
  };

  const PERF_PRESETS = {
    quiet: { ocr_workers: 2, embed_batch_size: 16, index_chunk_size: 120, label: "安静省电" },
    balanced: { ocr_workers: 6, embed_batch_size: 32, index_chunk_size: 200, label: "均衡推荐" },
    turbo: { ocr_workers: 10, embed_batch_size: 48, index_chunk_size: 300, label: "全力加速" },
  };

  function esc(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function toast(msg, ms = 2400) {
    app()?.showToast?.(msg, ms);
  }

  async function apiJson(url, opts = {}) {
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `请求失败 (${resp.status})`);
    return data;
  }

  function mergeSources(targetList, incoming) {
    const normKey = (p) => String(p || "").trim().replace(/[\\/]+$/, "").toLowerCase();
    const seen = new Set(targetList.map((s) => normKey(s.path)));
    let added = 0;
    for (const item of incoming) {
      const k = normKey(item.path);
      if (!k || seen.has(k)) continue;
      seen.add(k);
      targetList.push({
        name: item.name || "pic",
        label: item.label || (item.name === "emoji" ? "群聊表情包" : "群聊图片"),
        path: item.path,
        enabled: item.enabled !== false,
      });
      added++;
    }
    return added;
  }

  async function openFolder(target, extra = {}) {
    try {
      await apiJson("/api/system/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target, ...extra }),
      });
    } catch (err) {
      toast(err.message);
    }
  }

  function renderOfflineGuideHtml(env, modelId) {
    if (!env) return "";
    const preset = (env.siglip_presets || []).find((p) => p.id === modelId) || env.siglip_presets?.[0];
    const localDir = preset ? preset.local_dir : `${env.models_root}\\${modelId.split("/").pop()}`;
    const ready = preset ? preset.ready : false;
    const ocrReady = env.ocr_local?.ready;
    const ocrLinks = env.ocr_downloads?.PPOCRV6 || [];

    return `
      <div class="offline-head">
        <span class="offline-title">${ico("download", "ico ico-sm")}<span>手动离线下载指引（弱网 / 校园网推荐）</span></span>
        <span class="status-tag ${ready ? "ok" : "warn"}">${ico(ready ? "check-circle" : "alert")}<span>${ready ? "本地权重已就绪" : "尚未检测到本地权重"}</span></span>
      </div>
      <div style="margin-top:8px;color:var(--text-secondary)">
        <div>1. 如自动下载较慢，可手动下载 <code>model.safetensors</code> 放入 <code>${esc(localDir)}</code>：</div>
        ${preset ? `
          <div style="margin-top:5px;display:flex;gap:14px;flex-wrap:wrap">
            <a href="${esc(preset.mirror_url)}" target="_blank" rel="noopener"><span>国内镜像 (hf-mirror)</span>${ico("external")}</a>
            <a href="${esc(preset.hf_url)}" target="_blank" rel="noopener"><span>HuggingFace 官方</span>${ico("external")}</a>
          </div>` : ""}
        <div style="margin-top:8px">
          2. RapidOCR PP-OCRv6（${ocrReady ? '<span class="status-tag ok">本地已就绪</span>' : "首次运行将自动从国内 ModelScope 下载，也可手动放入 <code>models\\rapidocr</code>"}）：
          <div style="margin-top:4px;display:flex;gap:14px;flex-wrap:wrap">
            ${ocrLinks.map((o) => `<a href="${esc(o.url)}" target="_blank" rel="noopener"><span>${esc(o.filename)}</span>${ico("external")}</a>`).join("")}
          </div>
        </div>
      </div>
      <div class="offline-actions">
        <button type="button" class="mini-btn" data-open-target="siglip" data-model-id="${esc(modelId)}">${ico("folder-open")}<span>打开 SigLIP 目录</span></button>
        <button type="button" class="mini-btn" data-open-target="rapidocr">${ico("folder-open")}<span>打开 OCR 目录</span></button>
        <button type="button" class="mini-btn" data-recheck-env="1">${ico("refresh")}<span>重新检测模型</span></button>
      </div>
    `;
  }

  function renderDetectedAccounts(container, accounts, onApply) {
    if (!accounts || accounts.length === 0) {
      container.classList.remove("hidden");
      container.innerHTML = `<div class="detected-card"><div class="detected-info">未在常见路径自动找到 QQ NT 目录<small>可在 QQ 设置 → 存储管理 查看文件路径，再粘贴到下方输入框或点击「浏览」。</small></div></div>`;
      return;
    }
    container.classList.remove("hidden");
    container.innerHTML = accounts
      .map(
        (a, idx) => `
      <div class="detected-card">
        <div class="detected-info">
          <b>QQ ${esc(a.qq)}</b>
          <small>
            ${a.pic_path ? `群聊图片 (${a.pic_months} 个月)` : ""}
            ${a.pic_path && a.emoji_path ? " · " : ""}
            ${a.emoji_path ? `群聊表情包 (${a.emoji_months} 个月)` : ""}
          </small>
        </div>
        <button type="button" class="primary-btn" data-add-acct="${idx}">一键添加</button>
      </div>`
      )
      .join("");

    container.querySelectorAll("button[data-add-acct]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const a = accounts[Number(btn.dataset.addAcct)];
        const items = [];
        if (a.pic_path) items.push({ name: "pic", label: "群聊图片", path: a.pic_path, enabled: true });
        if (a.emoji_path) items.push({ name: "emoji", label: "群聊表情包", path: a.emoji_path, enabled: true });
        onApply(items);
      });
    });
  }

  function renderSourceList(container, list, onChange) {
    if (!list.length) {
      container.innerHTML = `<div class="source-row"><div class="source-row-main"><div class="source-row-path">暂未添加任何目录，请点击「自动检测」或手动添加。</div></div></div>`;
      return;
    }
    container.innerHTML = list
      .map(
        (s, idx) => `
      <div class="source-row">
        <input type="checkbox" class="toggle-switch" ${s.enabled ? "checked" : ""} data-src-toggle="${idx}" title="启用 / 停用" />
        <div class="source-row-main">
          <div class="source-row-top">
            <span>${esc(s.label)}</span>
            <span class="source-tag ${s.name === "emoji" ? "emoji" : ""}">${s.name === "emoji" ? "表情包" : "群聊图片"}</span>
          </div>
          <div class="source-row-path" title="${esc(s.path)}">${esc(s.path)}</div>
        </div>
        <button type="button" class="mini-btn" data-src-open="${idx}" title="打开目录">${ico("folder-open")}</button>
        <button type="button" class="mini-btn" data-src-del="${idx}" title="移除">${ico("x")}</button>
      </div>`
      )
      .join("");

    container.querySelectorAll("input[data-src-toggle]").forEach((cb) => {
      cb.addEventListener("change", () => {
        list[Number(cb.dataset.srcToggle)].enabled = cb.checked;
        onChange();
      });
    });
    container.querySelectorAll("button[data-src-open]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = list[Number(btn.dataset.srcOpen)];
        openFolder("source", { path: s.path });
      });
    });
    container.querySelectorAll("button[data-src-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        list.splice(Number(btn.dataset.srcDel), 1);
        renderSourceList(container, list, onChange);
        onChange();
      });
    });
  }

  // ==================== Setup Wizard ====================
  async function loadWizardData() {
    const [env, setRes] = await Promise.all([apiJson("/api/system/env"), apiJson("/api/settings")]);
    wiz.env = env;
    const cfg = setRes.settings || {};
    wiz.sources = (cfg.qq_sources || []).map((s) => ({ ...s }));
    wiz.selectedModel = cfg.siglip_model || env.recommended_model;
    wiz.hfEndpoint = cfg.hf_endpoint !== undefined ? cfg.hf_endpoint : "https://hf-mirror.com";
    if (!cfg.setup_completed && !cfg.hf_endpoint) {
      wiz.hfEndpoint = "https://hf-mirror.com";
    }

    const gpuHtml = env.gpu_available
      ? `<div class="env-card-val">${esc(env.gpu_name)}</div><div class="status-tag ok">${ico("check-circle")}<span>CUDA 可用 · ${env.vram_gb} GB 显存</span></div>`
      : `<div class="env-card-val">未检测到 NVIDIA GPU</div><div class="status-tag warn">${ico("alert")}<span>将使用 CPU 模式（建议选 Base 模型）</span></div>`;

    const sigReady = env.current_siglip?.ready;
    const ocrReady = env.ocr_local?.ready;

    $("wizEnvGrid").innerHTML = `
      <div class="env-card"><div class="env-card-label">图形处理器 GPU</div>${gpuHtml}</div>
      <div class="env-card">
        <div class="env-card-label">CPU 与运行环境</div>
        <div class="env-card-val">${env.cpu_count} 逻辑核心 · Python ${esc(env.python)}</div>
        <div class="status-tag ok">${ico("check-circle")}<span>PyTorch ${esc(env.torch || "-")} · ${esc(env.os)}</span></div>
      </div>
      <div class="env-card">
        <div class="env-card-label">视觉模型 SigLIP 2</div>
        <div class="env-card-val">${esc(wiz.selectedModel.split("/").pop())}</div>
        <div class="status-tag ${sigReady ? "ok" : "warn"}">${ico(sigReady ? "check-circle" : "alert")}<span>${sigReady ? `本地已就绪 (${env.current_siglip.size_mb} MB)` : "尚未下载（第 3 步可选自动或手动）"}</span></div>
      </div>
      <div class="env-card">
        <div class="env-card-label">文字识别 RapidOCR</div>
        <div class="env-card-val">PP-OCRv6 中英日多语言</div>
        <div class="status-tag ${ocrReady ? "ok" : "warn"}">${ico(ocrReady ? "check-circle" : "alert")}<span>${ocrReady ? "本地 ONNX 模型已就绪" : "首次运行自动从 ModelScope 下载"}</span></div>
      </div>
    `;

    renderSourceList($("wizSourcesList"), wiz.sources, () => {});
    renderWizardModelCards();
    $("wizHfEndpoint").value = wiz.hfEndpoint === "" ? "" : "https://hf-mirror.com";
    refreshWizardOfflineBox();
  }

  function renderWizardModelCards() {
    const grid = $("wizModelGrid");
    const presets = wiz.env?.siglip_presets || [];
    grid.innerHTML = presets
      .map(
        (p) => `
      <div class="preset-card ${wiz.selectedModel === p.id ? "active" : ""}" data-model="${esc(p.id)}">
        <div class="preset-head">
          <span>${esc(p.name)}</span>
          <span class="status-tag ${p.ready ? "ok" : "warn"}">${p.ready ? `${ico("check-circle")}<span>已就绪</span>` : `<span>${p.size_gb} GB</span>`}</span>
        </div>
        <div class="preset-desc">${esc(p.desc)}</div>
      </div>`
      )
      .join("");

    grid.querySelectorAll(".preset-card").forEach((card) => {
      card.addEventListener("click", () => {
        wiz.selectedModel = card.dataset.model;
        renderWizardModelCards();
        refreshWizardOfflineBox();
      });
    });
  }

  function refreshWizardOfflineBox() {
    const box = $("wizOfflineBox");
    box.innerHTML = renderOfflineGuideHtml(wiz.env, wiz.selectedModel);
    bindOfflineBoxButtons(box, () => loadWizardData());
  }

  function bindOfflineBoxButtons(box, onRecheck) {
    box.querySelectorAll("button[data-open-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openFolder(btn.dataset.openTarget, { model_id: btn.dataset.modelId || "" });
      });
    });
    box.querySelectorAll("button[data-recheck-env]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await onRecheck();
        toast("已重新检测本地模型状态");
      });
    });
  }

  function setWizardStep(step) {
    wiz.step = Math.max(1, Math.min(4, step));
    document.querySelectorAll("#wizStepper .step-item").forEach((item) => {
      const n = Number(item.dataset.step);
      item.classList.toggle("active", n === wiz.step);
      item.classList.toggle("done", n < wiz.step);
    });
    document.querySelectorAll("#wizardModal .wiz-pane").forEach((pane) => {
      pane.classList.toggle("hidden", Number(pane.dataset.step) !== wiz.step);
    });
    $("wizPrevBtn").classList.toggle("hidden", wiz.step === 1);
    $("wizNextBtn").classList.toggle("hidden", wiz.step === 4);
    $("wizFinishBtn").classList.toggle("hidden", wiz.step !== 4);

    if (wiz.step === 4) {
      const enabledSrcs = wiz.sources.filter((s) => s.enabled);
      const perf = PERF_PRESETS[wiz.perfPreset] || PERF_PRESETS.balanced;
      $("wizSummaryBox").innerHTML = `
        <div class="pane-title">配置摘要</div>
        <div style="margin-top:6px;color:var(--text-secondary);line-height:1.7">
          图库目录：<b>${enabledSrcs.length} 个</b>（${enabledSrcs.map((s) => esc(s.label)).join(" + ") || "未选择"}）<br/>
          视觉模型：<code>${esc(wiz.selectedModel)}</code><br/>
          性能档位：<b>${perf.label}</b>（OCR ${perf.ocr_workers} 线程 · GPU Batch ${perf.embed_batch_size}）
        </div>
      `;
    }
  }

  async function openWizard() {
    closeSettings();
    $("wizardModal").classList.remove("hidden");
    setWizardStep(1);
    try {
      await loadWizardData();
    } catch (err) {
      toast(`加载环境信息失败：${err.message}`);
    }
  }

  function closeWizard() {
    $("wizardModal").classList.add("hidden");
  }

  async function runDetectQQ(listContainer, targetSources, sourceListEl) {
    toast("正在扫描本机 QQ NT 目录...");
    try {
      const data = await apiJson("/api/system/detect-qq");
      renderDetectedAccounts(listContainer, data.accounts, (items) => {
        const added = mergeSources(targetSources, items);
        renderSourceList(sourceListEl, targetSources, () => {});
        toast(added > 0 ? `已添加 ${added} 个 QQ 图片目录` : "这些目录已在列表中");
      });
    } catch (err) {
      toast(err.message);
    }
  }

  async function addResolvedPath(rawPath, targetSources, sourceListEl, inputEl) {
    try {
      const res = await apiJson("/api/system/resolve-path", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: rawPath }),
      });
      if (!res.ok) {
        toast(res.error || "路径无效", 3000);
        return;
      }
      const added = mergeSources(targetSources, res.sources || []);
      renderSourceList(sourceListEl, targetSources, () => {});
      if (inputEl) inputEl.value = "";
      if (res.warning) toast(res.warning, 3500);
      else toast(added > 0 ? `已识别并添加 ${added} 个目录` : "该目录已在列表中");
    } catch (err) {
      toast(err.message);
    }
  }

  async function pickFolderAndAdd(targetSources, sourceListEl) {
    toast("请在弹出的 Windows 文件夹窗口中选择目录...");
    try {
      const res = await apiJson("/api/system/pick-folder", { method: "POST" });
      if (res.cancelled || !res.ok) return;
      const resolved = res.resolved || {};
      if (resolved.ok && resolved.sources?.length) {
        const added = mergeSources(targetSources, resolved.sources);
        renderSourceList(sourceListEl, targetSources, () => {});
        toast(resolved.warning || (added > 0 ? `已添加 ${added} 个目录` : "该目录已在列表中"), 2800);
      }
    } catch (err) {
      toast(err.message);
    }
  }

  // ==================== Settings Modal ====================
  function switchSettingsTab(tab) {
    setState.activeTab = tab;
    document.querySelectorAll("#setNav .nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll("#settingsModal .set-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.tab !== tab));
  }

  async function loadSettingsData() {
    const [setRes, env, status] = await Promise.all([
      apiJson("/api/settings"),
      apiJson("/api/system/env"),
      apiJson("/api/status"),
    ]);
    setState.settings = setRes.settings;
    setState.env = env;
    setState.sources = (setRes.settings.qq_sources || []).map((s) => ({ ...s }));
    const cfg = setRes.settings;

    renderSourceList($("setSourcesList"), setState.sources, () => {});

    const sel = $("setSiglipModel");
    if (![...sel.options].some((o) => o.value === cfg.siglip_model)) {
      const opt = document.createElement("option");
      opt.value = cfg.siglip_model;
      opt.textContent = `${cfg.siglip_model}（自定义）`;
      sel.appendChild(opt);
    }
    sel.value = cfg.siglip_model;
    $("setHfEndpoint").value = cfg.hf_endpoint || "";
    $("setOcrVersion").value = cfg.ocr_version || "PPOCRV6";

    const readyIcon = status.model_loaded || env.current_siglip?.ready ? ico("check-circle", "ico ico-sm") : ico("alert", "ico ico-sm");
    const stLabel = status.model_loaded
      ? `SigLIP 2 已加载运行中（设备：${status.device}）`
      : env.current_siglip?.ready
        ? `本地模型权重已就绪（${env.current_siglip.size_mb} MB），待索引或搜索时加载`
        : "尚未检测到当前视觉模型的本地权重";
    $("setModelStatusBanner").innerHTML = `
      <div class="status-banner-row">${readyIcon}<span>${stLabel}</span></div>
      <div style="margin-top:4px;font-size:12px;color:var(--text-secondary)">
        硬件：${env.gpu_available ? `${esc(env.gpu_name)} (${env.vram_gb} GB)` : "CPU 模式"} · 配置文件：<code>${esc(env.config_path)}</code>
      </div>
    `;

    refreshSettingsOfflineBox();

    $("setOcrWorkers").value = String(cfg.ocr_workers || 6);
    $("setOcrWorkersVal").textContent = String(cfg.ocr_workers || 6);
    $("setBatchSize").value = String(cfg.embed_batch_size || 32);
    $("setBatchVal").textContent = String(cfg.embed_batch_size || 32);
    $("setChunkSize").value = String(cfg.index_chunk_size || 200);
    $("setAutoIndex").checked = !!cfg.auto_start_indexing;
    $("setWatchRealtime").checked = !!cfg.watch_realtime;

    const s = status.stats || {};
    $("setMaintInfo").textContent = `当前库共 ${(s.total || 0).toLocaleString()} 张 · 画面向量 ${(s.embedded || 0).toLocaleString()} · 文字 OCR ${(s.ocr_done || 0).toLocaleString()} · 失败 ${(s.embed_failed || 0) + (s.ocr_failed || 0)} 张`;

    $("setDefaultMode").value = cfg.default_search_mode || "hybrid";
    $("setThemeSelect").value = app()?.getTheme?.() || "dark";
    $("setHost").value = cfg.host || "127.0.0.1";
    $("setPort").value = String(cfg.port || 8765);
    $("setRestartHint").classList.add("hidden");
  }

  function refreshSettingsOfflineBox() {
    const box = $("setOfflineBox");
    box.innerHTML = renderOfflineGuideHtml(setState.env, $("setSiglipModel").value);
    bindOfflineBoxButtons(box, () => loadSettingsData());
  }

  async function openSettings(tab = "sources") {
    closeWizard();
    $("settingsModal").classList.remove("hidden");
    switchSettingsTab(tab);
    try {
      await loadSettingsData();
    } catch (err) {
      toast(`加载设置失败：${err.message}`);
    }
  }

  function closeSettings() {
    $("settingsModal").classList.add("hidden");
  }

  async function saveSettingsFromModal() {
    const payload = {
      qq_sources: setState.sources,
      siglip_model: $("setSiglipModel").value,
      hf_endpoint: $("setHfEndpoint").value.trim(),
      ocr_version: $("setOcrVersion").value,
      ocr_workers: Number($("setOcrWorkers").value),
      embed_batch_size: Number($("setBatchSize").value),
      index_chunk_size: Number($("setChunkSize").value) || 200,
      auto_start_indexing: $("setAutoIndex").checked,
      watch_realtime: $("setWatchRealtime").checked,
      default_search_mode: $("setDefaultMode").value,
      host: $("setHost").value.trim() || "127.0.0.1",
      port: Number($("setPort").value) || 8765,
    };

    try {
      const res = await apiJson("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      app()?.setTheme?.($("setThemeSelect").value);
      app()?.setSearchMode?.(payload.default_search_mode, false);
      app()?.pollStatus?.();
      app()?.refreshGallery?.();

      if (res.restart_required && res.restart_reasons?.length) {
        $("setRestartHint").innerHTML = `${ico("alert")}<span>${esc(res.restart_reasons.join("；"))}</span>`;
        $("setRestartHint").classList.remove("hidden");
        toast("设置已保存（部分改动需重启服务生效）", 3200);
      } else {
        closeSettings();
        toast("设置已保存并生效");
      }
    } catch (err) {
      toast(`保存失败：${err.message}`, 3200);
    }
  }

  // ==================== Event Wiring ====================
  $("btnWizard")?.addEventListener("click", openWizard);
  $("emptySetupBtn")?.addEventListener("click", openWizard);
  $("btnSettings")?.addEventListener("click", () => openSettings("sources"));
  $("statusPill")?.addEventListener("click", () => {
    if (app()?.lastStatus?.needs_setup) openWizard();
    else openSettings("perf");
  });

  $("wizBackdrop")?.addEventListener("click", closeWizard);
  $("wizClose")?.addEventListener("click", closeWizard);
  $("wizSkipBtn")?.addEventListener("click", closeWizard);
  $("wizPrevBtn")?.addEventListener("click", () => setWizardStep(wiz.step - 1));
  $("wizNextBtn")?.addEventListener("click", () => {
    if (wiz.step === 2 && wiz.sources.filter((s) => s.enabled).length === 0) {
      toast("请至少添加一个 QQ 图片目录（可点击「自动检测」）", 2600);
      return;
    }
    setWizardStep(wiz.step + 1);
  });

  document.querySelectorAll("#wizStepper .step-item").forEach((item) => {
    item.addEventListener("click", () => setWizardStep(Number(item.dataset.step)));
  });

  $("wizDetectBtn")?.addEventListener("click", () => runDetectQQ($("wizDetectedList"), wiz.sources, $("wizSourcesList")));
  $("wizBrowseBtn")?.addEventListener("click", () => pickFolderAndAdd(wiz.sources, $("wizSourcesList")));
  $("wizAddPathBtn")?.addEventListener("click", () =>
    addResolvedPath($("wizPathInput").value, wiz.sources, $("wizSourcesList"), $("wizPathInput"))
  );

  $("wizPerfGroup")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-perf]");
    if (!btn) return;
    wiz.perfPreset = btn.dataset.perf;
    $("wizPerfGroup").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
  });

  $("wizFinishBtn")?.addEventListener("click", async () => {
    if (wiz.sources.filter((s) => s.enabled).length === 0) {
      setWizardStep(2);
      toast("请先添加至少一个 QQ 图片目录");
      return;
    }
    const perf = PERF_PRESETS[wiz.perfPreset] || PERF_PRESETS.balanced;
    try {
      await apiJson("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          qq_sources: wiz.sources,
          siglip_model: wiz.selectedModel,
          hf_endpoint: $("wizHfEndpoint").value,
          ocr_workers: perf.ocr_workers,
          embed_batch_size: perf.embed_batch_size,
          index_chunk_size: perf.index_chunk_size,
          auto_start_indexing: true,
          watch_realtime: true,
          setup_completed: true,
          start_now: true,
        }),
      });
      closeWizard();
      toast("配置已保存，正在扫描目录并开启后台建索引...", 3000);
      setTimeout(() => {
        app()?.pollStatus?.();
        app()?.refreshGallery?.();
      }, 600);
    } catch (err) {
      toast(`保存失败：${err.message}`, 3200);
    }
  });

  $("setBackdrop")?.addEventListener("click", closeSettings);
  $("setClose")?.addEventListener("click", closeSettings);
  $("setCancelBtn")?.addEventListener("click", closeSettings);
  $("setSaveBtn")?.addEventListener("click", saveSettingsFromModal);

  $("setNav")?.addEventListener("click", (e) => {
    const tab = e.target.closest("button[data-tab]");
    if (tab) switchSettingsTab(tab.dataset.tab);
  });

  $("setDetectBtn")?.addEventListener("click", () => runDetectQQ($("setDetectedList"), setState.sources, $("setSourcesList")));
  $("setBrowseBtn")?.addEventListener("click", () => pickFolderAndAdd(setState.sources, $("setSourcesList")));
  $("setAddPathBtn")?.addEventListener("click", () =>
    addResolvedPath($("setPathInput").value, setState.sources, $("setSourcesList"), $("setPathInput"))
  );
  $("setSiglipModel")?.addEventListener("change", refreshSettingsOfflineBox);

  $("setOcrWorkers")?.addEventListener("input", (e) => {
    $("setOcrWorkersVal").textContent = e.target.value;
  });
  $("setBatchSize")?.addEventListener("input", (e) => {
    $("setBatchVal").textContent = e.target.value;
  });

  $("setRescanBtn")?.addEventListener("click", async () => {
    await apiJson("/api/indexer/rescan", { method: "POST" });
    toast("已开始重新扫描目录");
    app()?.pollStatus?.();
  });

  $("setRetryFailedBtn")?.addEventListener("click", async () => {
    const res = await apiJson("/api/indexer/retry-failed", { method: "POST" });
    toast(res.reset_count > 0 ? `已将 ${res.reset_count} 张失败图片重新加入队列` : "当前没有失败的图片");
    loadSettingsData();
  });

  $("setClearCacheBtn")?.addEventListener("click", async () => {
    const res = await apiJson("/api/system/clear-thumb-cache", { method: "POST" });
    toast(`已清理 ${res.removed} 个缩略图缓存（释放 ${res.freed_mb} MB）`);
  });

  $("setOpenDataBtn")?.addEventListener("click", () => openFolder("data"));
  $("setReopenWizardBtn")?.addEventListener("click", openWizard);

  if (window.QQSearchApp) {
    window.QQSearchApp.openWizard = openWizard;
    window.QQSearchApp.openSettings = openSettings;
    window.QQSearchApp.closeModals = () => {
      closeWizard();
      closeSettings();
    };
  }
})();
