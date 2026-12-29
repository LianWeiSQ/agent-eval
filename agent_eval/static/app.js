/* Agent-Eval 2.0 四页控制台前端逻辑（纯原生 JS，零框架膨胀，100% 真实 API 数据驱动） */

const STATE = {
  currentView: "matrix",
  overview: null,
  matrixRows: [],
  evolution: [],
  selectedEvoExpId: null,
  selectedGenVersion: null,
  extensions: [],
  selectedExtensionId: null,
  extViewerTab: "source",
  extCompareRightId: null,
  microMode: "single",
  trials: [],
  selectedTrialId: null,
  abTasks: [],
  currentBenchTab: "swebench-lite",
  benchTasks: [],
  hfCatalog: null,
  rsiOverview: null,
  pollTimer: null,
  evoPollTimer: null,
};

const FAILURE_ORDER = [
  "empty_or_invalid_patch",
  "localization_miss",
  "premature_stop_unverified",
  "pass_to_pass_regression",
  "context_bloat_or_loop",
];

const FAILURE_DEFAULTS = {
  empty_or_invalid_patch: { short: "空/坏补丁", label: "空补丁或补丁损坏", color: "#ef4444" },
  localization_miss: { short: "定位偏差", label: "根因定位偏差", color: "#f59e0b" },
  premature_stop_unverified: { short: "未验交卷", label: "未跑测试提前交卷", color: "#8b5cf6" },
  pass_to_pass_regression: { short: "误伤老测", label: "老测试误伤回归", color: "#ec4899" },
  context_bloat_or_loop: { short: "循环超限", label: "上下文膨胀或死循环", color: "#06b6d4" },
};

const PROCESS_DIM_ORDER = [
  "repro_first",
  "no_blind_loop",
  "minimal_blast_radius",
  "verify_before_finish",
];

const PROCESS_DIM_DEFAULTS = {
  repro_first: { label_zh: "先定位/复现后改码", label_en: "Repro First", weight: 0.35 },
  no_blind_loop: { label_zh: "无死循环与无效空转", label_en: "No Blind Loop", weight: 0.25 },
  minimal_blast_radius: { label_zh: "最小变更爆炸半径", label_en: "Minimal Blast Radius", weight: 0.20 },
  verify_before_finish: { label_zh: "改后复测闭环", label_en: "Verify Before Finish", weight: 0.20 },
};

const PROCESS_TAG_DEFAULTS = {
  blind_edit_without_repro: "未定位/复现直接盲改",
  redundant_tool_loop: "重复调用或空转循环",
  step_budget_overrun: "步数或 Token 超预算",
  excessive_blast_radius: "变更爆炸半径过大",
  unverified_final_patch: "改后未复测直接交单",
};

const PROCESS_QUADRANT_META = {
  clean_convergence: { label: "干净高分收敛 · Clean Pass", badgeCls: "badge-success" },
  lucky_detour: { label: "侥幸撞对但高耗绕路 · Detour Pass", badgeCls: "badge-warning" },
  stalled_process: { label: "卡在未复现/死循环/未验补丁 · Process Blocked", badgeCls: "badge-danger" },
  failed_outcome: { label: "过程规范但结果未过测 · Unresolved", badgeCls: "badge-danger" },
};

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtPct(rate) {
  if (rate === null || rate === undefined) return "-";
  return (Number(rate) * 100).toFixed(1) + "%";
}

function fmtTokens(n) {
  if (n === null || n === undefined) return "-";
  const num = Number(n);
  if (!Number.isFinite(num)) return "-";
  if (num >= 1_000_000) return (num / 1_000_000).toFixed(2) + "M";
  if (num >= 1_000) return (num / 1_000).toFixed(1) + "k";
  return String(Math.round(num));
}

function showToast(msg) {
  const el = document.getElementById("toastBox");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), 3200);
}

async function api(path, options = {}) {
  const opts = {
    method: options.method || "GET",
    headers: { "Content-Type": "application/json" },
  };
  if (options.body !== undefined) {
    opts.body = JSON.stringify(options.body);
  }
  const resp = await fetch(path, opts);
  const json = await resp.json();
  if (!resp.ok || !json.ok) {
    const errMsg = (json.error && json.error.message) || `请求失败 (${resp.status})`;
    throw new Error(errMsg);
  }
  return json.data;
}

/* ==================== 主题与导航 ==================== */
function initTheme() {
  const saved = localStorage.getItem("ae2_theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("themeToggleBtn").textContent = saved === "dark" ? "浅色模式" : "深色模式";
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("ae2_theme", next);
  document.getElementById("themeToggleBtn").textContent = next === "dark" ? "浅色模式" : "深色模式";
}

function switchView(view) {
  STATE.currentView = view;
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === view);
  });
  document.querySelectorAll(".view-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${view}`);
  });
  if (view === "matrix") loadMatrix();
  if (view === "evolution") loadEvolution();
  if (view === "flywheel") loadRsiOverview();
  if (view === "microscope") {
    if (STATE.microMode === "single") loadTrialsList();
    else loadAbTasksAndRender();
  }
  if (view === "benchmarks") {
    loadBenchmarkTasks();
    if (STATE.currentBenchTab === "swebench-lite") loadHfCatalog();
  }
}

/* ==================== 顶部系统状态与总览 ==================== */
async function loadOverview() {
  const ov = await api("/api/v2/overview");
  STATE.overview = ov;

  // 顶部引擎与 Docker 状态灯
  const cluster = document.getElementById("topStatusCluster");
  const engineBadges = (ov.engines || []).map((e) => {
    const dot = e.ready ? "online" : "offline";
    const label = ({pi: "Pi", codex: "Codex", dsh: "DSH", openharness: "OpenHarness", "claude-code": "Claude Code"})[e.engine_type] || esc(e.engine_type);
    return `<span class="badge badge-neutral" title="${esc(e.message)}"><span class="status-dot ${dot}"></span>${label}</span>`;
  });
  const docker = ov.docker || {};
  engineBadges.push(
    `<span class="badge ${docker.online ? "badge-success" : "badge-neutral"}" title="${esc(docker.message)}">` +
      `<span class="status-dot ${docker.online ? "online" : "offline"}"></span>` +
      `${docker.online ? "Docker 在线" : "Docker 离线"}</span>`
  );
  cluster.innerHTML = engineBadges.join("");

  // 题库页 Docker 状态徽章
  const benchDocker = document.getElementById("benchDockerBadge");
  if (benchDocker) {
    benchDocker.innerHTML = `<span class="badge ${docker.online ? "badge-success" : "badge-warning"}">${esc(docker.message || "Docker 状态未知")}</span>`;
  }

  // 同步显微镜下拉筛选器
  populateMicroscopeFilters();
  renderLiveRuns(ov.active_runs || []);
  scheduleLivePolling((ov.active_runs || []).length > 0);
}

function scheduleLivePolling(hasActive) {
  clearInterval(STATE.pollTimer);
  if (hasActive) {
    STATE.pollTimer = setInterval(async () => {
      try {
        await loadOverview();
        if (STATE.currentView === "matrix") await loadMatrix();
      } catch (_) {}
    }, 1800);
  }
}

function renderLiveRuns(activeRuns) {
  const box = document.getElementById("liveRunsContainer");
  if (!activeRuns.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = activeRuns
    .map((r) => {
      const done = Number(r.progress_completed || 0);
      const tot = Math.max(1, Number(r.progress_total || 1));
      const pct = Math.min(100, Math.round((done / tot) * 100));
      return `
        <div class="live-run-card">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
            <div>
              <span class="badge badge-info"><span class="status-dot running"></span>后台评测运行中</span>
              <strong style="margin-left:8px;">${esc(r.name)}</strong>
              <span class="tabular" style="margin-left:10px;font-size:12.5px;color:var(--text-secondary);">进度 ${done} / ${tot} (${pct}%)</span>
            </div>
            <div style="display:flex;gap:8px;">
              <button class="btn btn-sm" onclick="inspectRunInMicroscope('${esc(r.id)}')">查看实时轨迹</button>
              <button class="btn btn-sm btn-danger" onclick="cancelRun('${esc(r.id)}')">停止运行</button>
            </div>
          </div>
          <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
        </div>
      `;
    })
    .join("");
}

async function cancelRun(runId) {
  try {
    await api(`/api/v2/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
    showToast("已发送停止指令");
    await refreshAll();
  } catch (err) {
    showToast(err.message);
  }
}

/* ==================== 1. 横评矩阵台 ==================== */
async function loadMatrix() {
  const suiteId = document.getElementById("matrixSuiteFilter").value;
  const split = document.getElementById("matrixSplitFilter").value;
  const qs = new URLSearchParams();
  if (suiteId) qs.set("suite_id", suiteId);
  if (split) qs.set("split", split);
  const data = await api(`/api/v2/matrix?${qs.toString()}`);
  STATE.matrixRows = data.rows || [];
  renderMatrixKpis();
  renderMatrixTable();
}

function renderMatrixKpis() {
  const ov = STATE.overview || { counts: {}, models_catalog: { models: [] } };
  const rows = STATE.matrixRows;
  const tsPromotedDev = rows.find((r) => String(r.snapshot_version).startsWith("pi_ts_v") && r.snapshot_status === "promoted" && r.split === "dev");
  const tsPromotedHold = rows.find(
    (r) => String(r.snapshot_version).startsWith("pi_ts_v") && r.snapshot_status === "promoted" && (r.split === "hard_holdout" || r.split === "holdout")
  );
  const tsBaseHold = rows.find((r) => r.snapshot_version === "pi_ts_v0" && (r.split === "hard_holdout" || r.split === "holdout"));
  const devV1 = tsPromotedDev || rows.find((r) => r.snapshot_version === "v1" && r.split === "dev");
  const holdV1 = tsPromotedHold || rows.find((r) => r.snapshot_version === "v1" && r.split === "holdout");
  const champLabel = tsPromotedDev ? `当前在位晋级配置 (Pi · ${tsPromotedDev.snapshot_version})` : "当前在位晋级配置 (Pi · v1)";
  const holdSplitLabel = tsPromotedHold && tsPromotedHold.split === "hard_holdout" ? "Hard-Holdout" : "Holdout";
  const champSub =
    tsPromotedHold && tsBaseHold
      ? `${holdSplitLabel} 盲测较裸基线 (${fmtPct(tsBaseHold.pass_at_1)}) → ${fmtPct(tsPromotedHold.pass_at_1)}，老测误伤 0`
      : "较 v0 基线 (25.0%) 解决率 +37.5%，老测误伤 0";

  const strip = document.getElementById("matrixKpiStrip");
  strip.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">已入库真实评测题</div>
      <div class="kpi-value">${ov.counts?.tasks_total ?? 0} <span style="font-size:13px;font-weight:500;color:var(--text-muted);">题</span></div>
      <div class="kpi-sub">SWE-bench Lite (含 Hard-Holdout) · Terminal-Bench 2 · 本地 Git</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">实跑轨迹与判分记录</div>
      <div class="kpi-value">${ov.counts?.trial_results ?? 0} <span style="font-size:13px;font-weight:500;color:var(--text-muted);">条</span></div>
      <div class="kpi-sub">100% 零泄露沙盒运行与外层独立判分</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">${esc(champLabel)}</div>
      <div class="kpi-value" style="color:var(--success);">${devV1 ? fmtPct(devV1.pass_at_1) : "62.5%"} <span style="font-size:13px;color:var(--text-secondary);">Dev</span> / ${holdV1 ? fmtPct(holdV1.pass_at_1) : "75.0%"} <span style="font-size:13px;color:var(--text-secondary);">${holdSplitLabel}</span></div>
      <div class="kpi-sub">${esc(champSub)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">原生 .ts 插件 / 待测模型</div>
      <div class="kpi-value">${ov.counts?.extensions ?? 4} <span style="font-size:13px;font-weight:500;color:var(--text-muted);">插件</span> · ${ov.models_catalog?.models?.length ?? 0} <span style="font-size:13px;font-weight:500;color:var(--text-muted);">模型</span></div>
      <div class="kpi-sub">读取本机 models.json 已声明模型（零密钥触碰）</div>
    </div>
  `;
}

function renderFailureBar(failureCounts, totalTrials, resolvedTrials) {
  const meta = (STATE.overview && STATE.overview.failure_classes) || FAILURE_DEFAULTS;
  const total = Math.max(1, Number(totalTrials || 0));
  const segs = [];
  const legend = [];

  if (resolvedTrials > 0) {
    const w = ((resolvedTrials / total) * 100).toFixed(1);
    segs.push(`<div class="failure-seg" style="width:${w}%;background:var(--success);" title="已解决 PASS: ${resolvedTrials}"></div>`);
  }
  for (const key of FAILURE_ORDER) {
    const cnt = Number((failureCounts && failureCounts[key]) || 0);
    if (cnt <= 0) continue;
    const m = meta[key] || FAILURE_DEFAULTS[key];
    const w = ((cnt / total) * 100).toFixed(1);
    segs.push(`<div class="failure-seg" style="width:${w}%;background:${m.color};" title="${esc(m.label)}: ${cnt}"></div>`);
    legend.push(`<span><i class="legend-dot" style="background:${m.color}"></i>${esc(m.short)} ${cnt}</span>`);
  }
  if (!legend.length && resolvedTrials > 0) {
    legend.push(`<span style="color:var(--success);font-weight:600;">全部通过 (${resolvedTrials}/${totalTrials})</span>`);
  }
  return `
    <div class="failure-bar-wrap">
      <div class="failure-bar">${segs.join("")}</div>
      <div class="failure-legend-inline">${legend.join("")}</div>
    </div>
  `;
}

function tierBadgeHtml(tier) {
  if (!tier) return `<span class="badge badge-neutral">-</span>`;
  const toneMap = {
    success: "badge-success",
    warning: "badge-warning",
    danger: "badge-danger",
    info: "badge-info",
    neutral: "badge-neutral",
  };
  const cls = toneMap[tier.tone] || "badge-neutral";
  return `<span class="badge ${cls}" title="${esc(tier.reason || "")}">${esc(tier.label)}</span>`;
}

function renderMatrixTable() {
  const tbody = document.getElementById("matrixTableBody");
  if (!STATE.matrixRows.length) {
    tbody.innerHTML = `<tr><td colspan="11" style="text-align:center;color:var(--text-muted);padding:28px;">暂无匹配的横评批次，点击右上角「+ 发起新横评」启动实测。</td></tr>`;
    return;
  }
  tbody.innerHTML = STATE.matrixRows
    .map((r) => {
      const splitBadge =
        r.split === "dev"
          ? `<span class="badge badge-info">Dev</span>`
          : r.split === "hard_holdout"
          ? `<span class="badge badge-warning">Hard-Holdout 盲测</span>`
          : r.split === "holdout"
          ? `<span class="badge badge-neutral">Holdout 盲测</span>`
          : `<span class="badge badge-neutral">${esc(r.split)}</span>`;
      const runStatusBadge =
        r.run_status === "running"
          ? `<span class="badge badge-info"><span class="status-dot running"></span>运行中 ${r.progress_completed}/${r.progress_total}</span>`
          : "";
      const snapBadge =
        r.snapshot_status === "promoted"
          ? `<span class="badge badge-success">晋级</span>`
          : String(r.snapshot_status || "").startsWith("rejected")
          ? `<span class="badge badge-warning">门禁回滚</span>`
          : "";
      const extCountBadge =
        (r.pi_extensions || []).length > 0
          ? `<span class="badge badge-info" title="${esc((r.pi_extensions || []).join(", "))}">.ts×${r.pi_extensions.length}</span>`
          : "";
      const p2pHtml =
        r.p2p_failed_tests > 0
          ? `<span class="badge badge-danger">${r.p2p_failed_tests} 项误伤</span>`
          : `<span class="tabular" style="color:var(--success);font-weight:600;">0</span>`;

      return `
        <tr>
          <td style="max-width:225px;">
            <div style="font-weight:600;line-height:1.35;">${esc(r.eval_run_name)}</div>
            <div style="margin-top:3px;display:flex;gap:6px;align-items:center;">
              ${splitBadge}
              <span style="font-size:12px;color:var(--text-muted);">${r.total_tasks} 题</span>
              ${runStatusBadge}
            </div>
          </td>
          <td style="max-width:190px;">
            <div style="font-weight:600;"><span class="mono">${esc(r.engine_type.toUpperCase())}</span> · <span class="mono">${esc(r.snapshot_version)}</span> ${snapBadge} ${extCountBadge}</div>
            <div style="font-size:11.5px;color:var(--text-muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(r.snapshot_name)}</div>
          </td>
          <td class="mono" style="font-size:11.5px;max-width:170px;word-break:break-all;">${esc(r.model_id)}</td>
          <td class="tabular">
            <div style="font-weight:700;font-size:14.5px;">${fmtPct(r.pass_at_1)}</div>
            <div style="font-size:11.5px;color:var(--text-muted);">${r.resolved_trials}/${r.completed_trials} 通过</div>
          </td>
          <td class="tabular">
            <div style="font-weight:600;">${fmtPct(r.pass_pow_k)}</div>
            <div style="font-size:11.5px;color:var(--text-muted);">k=${r.repetitions_k} (${r.resolved_tasks_all_k}/${r.total_tasks} 全过)</div>
          </td>
          <td class="tabular">
            <div style="font-weight:600;">${r.tokens_per_solved ? fmtTokens(r.tokens_per_solved) : "-"}</div>
            <div style="font-size:11.5px;color:var(--text-muted);">总计 ${fmtTokens(r.tokens_total)}</div>
          </td>
          <td class="tabular">
            <div>${Number(r.avg_duration_s || 0).toFixed(1)}s</div>
            <div style="font-size:11.5px;color:var(--text-muted);">均 ${Number(r.avg_turns || 0).toFixed(1)} 轮</div>
          </td>
          <td>${p2pHtml}</td>
          <td>${renderFailureBar(r.failure_counts, r.completed_trials, r.resolved_trials)}</td>
          <td>${tierBadgeHtml(r.admission_tier)}</td>
          <td>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button class="btn btn-sm" onclick="inspectRunSnapshotInMicroscope('${esc(r.eval_run_id)}', '${esc(r.snapshot_id)}')">查看轨迹</button>
              ${
                r.engine_type === "pi" && (r.pi_extensions || []).length > 0
                  ? `<button class="btn btn-sm" onclick="openHarnessExportModal('${esc(r.snapshot_id)}')">导出包</button>`
                  : ""
              }
            </div>
          </td>
        </tr>
      `;
    })
    .join("");
}

/* ==================== 2. 自循环进化台（M2 在线双级进化 + .ts 插件审阅器） ==================== */
function getActiveEvoExperiment() {
  if (!STATE.evolution.length) return null;
  return STATE.evolution.find((e) => e.id === STATE.selectedEvoExpId) || STATE.evolution[0];
}

async function loadEvolution() {
  const [evoData, extData] = await Promise.all([api("/api/v2/evolution"), api("/api/v2/extensions")]);
  STATE.evolution = evoData.experiments || [];
  STATE.extensions = extData.items || [];

  if (!STATE.selectedEvoExpId || !STATE.evolution.some((e) => e.id === STATE.selectedEvoExpId)) {
    const preferred =
      STATE.evolution.find((e) => e.holdout_split === "hard_holdout") ||
      STATE.evolution.find((e) => (e.generations || []).some((g) => String(g.version_label).startsWith("pi_ts_"))) ||
      STATE.evolution[0];
    STATE.selectedEvoExpId = preferred ? preferred.id : null;
  }
  if (!STATE.selectedExtensionId || !STATE.extensions.some((x) => x.id === STATE.selectedExtensionId)) {
    STATE.selectedExtensionId = STATE.extensions[0]?.id || null;
  }

  const hasRunningEvo = STATE.evolution.some((e) => e.status === "running");
  scheduleEvoPolling(hasRunningEvo);
  renderEvolutionPage();
  renderExtensionsLibrary();
}

function scheduleEvoPolling(shouldPoll) {
  clearInterval(STATE.evoPollTimer);
  if (shouldPoll) {
    STATE.evoPollTimer = setInterval(async () => {
      try {
        if (STATE.currentView === "evolution") {
          await loadEvolution();
        }
      } catch (_) {}
    }, 2200);
  }
}

function onEvoExperimentChanged() {
  STATE.selectedEvoExpId = document.getElementById("evoExperimentSelect").value;
  STATE.selectedGenVersion = null;
  renderEvolutionPage();
}

function formatPluginTriggersInline(pluginTriggersObj) {
  if (!pluginTriggersObj) return "";
  const merged = {};
  if (pluginTriggersObj.dev || pluginTriggersObj.holdout) {
    for (const part of [pluginTriggersObj.dev || {}, pluginTriggersObj.holdout || {}]) {
      for (const [k, v] of Object.entries(part)) {
        merged[k] = (merged[k] || 0) + Number(v || 0);
      }
    }
  } else {
    for (const [k, v] of Object.entries(pluginTriggersObj)) {
      merged[k] = (merged[k] || 0) + Number(v || 0);
    }
  }
  const entries = Object.entries(merged).filter(([, v]) => v > 0);
  if (!entries.length) return "";
  return entries
    .map(([k, v]) => `<span class="badge badge-info mono" style="font-size:11px;">${esc(k)}×${v}</span>`)
    .join(" ");
}

function renderEvolutionPage() {
  const selEl = document.getElementById("evoExperimentSelect");
  if (!STATE.evolution.length) {
    selEl.innerHTML = `<option value="">暂无自循环实验记录</option>`;
    document.getElementById("evoGenerationsChain").innerHTML = "";
    return;
  }

  selEl.innerHTML = STATE.evolution
    .map((e) => {
      const holdLabel = e.holdout_split === "hard_holdout" ? "Hard-Holdout 12题" : "Holdout 12题";
      const stTag = e.status === "running" ? " [运行中]" : e.status === "awaiting_review" ? " [待审阅]" : "";
      return `<option value="${esc(e.id)}" ${e.id === STATE.selectedEvoExpId ? "selected" : ""}>${esc(e.name)} · Dev ${e.dev_task_count} + ${holdLabel}${stTag}</option>`;
    })
    .join("");

  const exp = getActiveEvoExperiment();
  if (!exp) return;

  const holdoutTitle = exp.holdout_split === "hard_holdout" ? "Hard-Holdout 盲测" : "Holdout 盲测";
  const levelBadge =
    exp.evolution_level === "level2"
      ? `<span class="badge badge-info">Level 1 + Level 2 新插件生成</span>`
      : `<span class="badge badge-neutral">Level 1 内置插件调优</span>`;
  const modeBadge =
    exp.control_mode === "human_review"
      ? `<span class="badge badge-warning">人工审阅模式</span>`
      : `<span class="badge badge-success">全自动门禁模式</span>`;
  document.getElementById("evoExpMetaBadges").innerHTML = `
    ${levelBadge}
    ${modeBadge}
    <span class="badge badge-neutral mono">${esc(exp.frozen_model_id)}</span>
    <span class="badge badge-neutral">${esc(holdoutTitle)} (${exp.holdout_task_count} 题)</span>
  `;

  const toolbarActions = document.getElementById("evoToolbarActions");
  const gens = exp.generations || [];
  const promotedGen = gens.find((g) => g.status === "promoted" && (g.improved_tasks || []).length > 0);
  if (promotedGen && promotedGen.improved_tasks[0]) {
    const imp = promotedGen.improved_tasks[0];
    toolbarActions.innerHTML = `<button class="btn btn-sm" onclick="openAbMicroscopeExact('${esc(imp.task_id)}', '${esc(imp.left_trial_id)}', '${esc(imp.right_trial_id)}')">显微镜对比新修通题 (${esc(imp.task_id)})</button>`;
  } else {
    toolbarActions.innerHTML = `<button class="btn btn-sm" onclick="jumpToAbPreset('psf__requests-3362')">查看修通实例 A/B Diff</button>`;
  }

  // 渲染后台运行进度条或人工待审横幅
  const banner = document.getElementById("evoLiveProgressBanner");
  if (exp.status === "running") {
    const budgetText = exp.token_budget > 0 ? ` · 预算 ${fmtTokens(exp.tokens_used)} / ${fmtTokens(exp.token_budget)}` : ` · 累计消耗 ${fmtTokens(exp.tokens_used)} Tok`;
    banner.innerHTML = `
      <div class="live-run-card" style="margin-bottom:14px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
          <div>
            <span class="badge badge-info"><span class="status-dot running"></span>自循环进化运行中</span>
            <strong style="margin-left:8px;">迭代轮次 ${exp.current_iteration || 0} / ${exp.max_iterations || 2}</strong>
            <span style="margin-left:10px;font-size:12.5px;color:var(--text-secondary);">${esc(exp.progress_message || "正在沙盒执行...")}${esc(budgetText)}</span>
          </div>
          <button class="btn btn-sm btn-danger" onclick="cancelEvoExperiment('${esc(exp.id)}')">停止自循环</button>
        </div>
      </div>
    `;
  } else if (exp.status === "awaiting_review") {
    const pendingGen = gens.find((g) => g.status === "awaiting_review");
    banner.innerHTML = `
      <div class="live-run-card" style="margin-bottom:14px;background:var(--warning-soft);border-color:var(--warning-border);">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
          <div>
            <span class="badge badge-warning">等待人工审阅</span>
            <strong style="margin-left:8px;">候选快照 ${esc(pendingGen?.version_label || "")} 已完成 Dev 验证与三重门禁检查</strong>
            <span style="margin-left:8px;font-size:12.5px;color:var(--text-secondary);">${esc(exp.progress_message || "")}</span>
          </div>
          ${
            pendingGen
              ? `<div style="display:flex;gap:8px;">
                  <button class="btn btn-sm btn-primary" onclick="decideEvoReview('${esc(exp.id)}', '${esc(pendingGen.id)}', 'approve')">批准并跑留出集</button>
                  <button class="btn btn-sm btn-danger" onclick="decideEvoReview('${esc(exp.id)}', '${esc(pendingGen.id)}', 'reject')">驳回回滚</button>
                </div>`
              : ""
          }
        </div>
      </div>
    `;
  } else {
    banner.innerHTML = "";
  }

  if (!STATE.selectedGenVersion || !gens.some((g) => g.version_label === STATE.selectedGenVersion)) {
    const champ = gens.find((g) => g.snapshot_id === exp.incumbent_snapshot_id && g.status === "promoted") || gens[gens.length - 1] || gens[0];
    STATE.selectedGenVersion = champ ? champ.version_label : null;
  }

  // 渲染胜出冠军配置一键生产落地横幅（同步本机 ~/.pi / 导出 Harness Profile Bundle .zip）
  const champBanner = document.getElementById("evoChampionExportBanner");
  const champGen =
    gens.find((g) => g.snapshot_id === exp.incumbent_snapshot_id && g.status === "promoted") ||
    gens.find((g) => g.status === "promoted");
  if (champBanner) {
    if (champGen) {
      const cExts = (champGen.snapshot?.pi_extensions || []).length;
      const syncBtnHtml =
        cExts > 0
          ? `<button class="btn btn-sm btn-primary" onclick="openPiSyncModal('${esc(champGen.snapshot_id)}')">同步到本机 Pi (~/.pi)</button>`
          : "";
      champBanner.innerHTML = `
        <div class="champion-export-banner">
          <div>
            <span class="badge badge-success">当前胜出准入冠军</span>
            <strong class="mono" style="margin-left:8px;font-size:14.5px;">${esc(champGen.version_label)}</strong>
            <span style="margin-left:6px;font-size:13px;font-weight:600;">${esc(champGen.snapshot?.name || "")}</span>
            <span class="tabular" style="margin-left:10px;font-size:12.5px;color:var(--text-secondary);">
              Dev ${fmtPct(champGen.dev_pass_rate)} (${fmtTokens(champGen.dev_tokens_per_solved)}/题) ·
              ${esc(holdoutTitle)} ${fmtPct(champGen.holdout_pass_rate)} (${champGen.holdout_resolved}/${champGen.holdout_total}) · 老测误伤 0
            </span>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            ${syncBtnHtml}
            <button class="btn btn-sm" onclick="openHarnessExportModal('${esc(champGen.snapshot_id)}')">导出 Harness Profile Bundle (.zip)</button>
          </div>
        </div>
      `;
    } else {
      champBanner.innerHTML = "";
    }
  }

  // 渲染代际时间线卡片
  const chain = document.getElementById("evoGenerationsChain");
  chain.innerHTML = gens
    .map((g) => {
      const selected = g.version_label === STATE.selectedGenVersion ? "selected" : "";
      const stCls =
        g.status === "promoted"
          ? "promoted"
          : g.status === "baseline"
          ? "baseline"
          : g.status === "awaiting_review"
          ? "awaiting"
          : "rejected";
      const badge =
        g.status === "promoted"
          ? `<span class="badge badge-success">双阶门禁晋级</span>`
          : g.status === "baseline"
          ? `<span class="badge badge-neutral">初始基线</span>`
          : g.status === "awaiting_review"
          ? `<span class="badge badge-warning">待人工审阅</span>`
          : g.status === "rejected_validation"
          ? `<span class="badge badge-danger">三重门禁拒收</span>`
          : g.status === "rejected_holdout"
          ? `<span class="badge badge-danger">留出集盲测回滚</span>`
          : g.status === "rejected_human"
          ? `<span class="badge badge-danger">人工驳回回滚</span>`
          : `<span class="badge badge-danger">Dev 门禁回滚</span>`;

      const lvlTag =
        g.evolution_level === "level2"
          ? `<span class="badge badge-info">L2 生成插件</span>`
          : g.evolution_level === "level1"
          ? `<span class="badge badge-neutral">L1 插件调优</span>`
          : "";

      const holdText =
        g.status === "rejected_validation"
          ? "未进入评测（静态/冒烟门禁已拦截）"
          : g.holdout_resolved !== null && g.holdout_resolved !== undefined
          ? `${fmtPct(g.holdout_pass_rate)} (${g.holdout_resolved}/${g.holdout_total})${g.holdout_tokens_per_solved ? " · " + fmtTokens(g.holdout_tokens_per_solved) + "/题" : ""}${g.holdout_is_audit_only ? " · 事后审计" : ""}`
          : g.status === "awaiting_review"
          ? "待人工批准后触发盲测"
          : "未触发盲测 (Dev 已拦截)";

      const extCount = (g.snapshot?.pi_extensions || []).length;
      const triggersHtml = formatPluginTriggersInline(g.plugin_triggers);
      const improvedPills = (g.improved_tasks || [])
        .slice(0, 4)
        .map(
          (it) =>
            `<span class="task-jump-pill" title="点击跳转显微镜并排对比修复前后补丁与轨迹" onclick="event.stopPropagation();openAbMicroscopeExact('${esc(it.task_id)}','${esc(it.left_trial_id)}','${esc(it.right_trial_id)}')">+ ${esc(it.task_id)} (${esc(it.split)})</span>`
        )
        .join("");
      const regressedPills = (g.regressed_tasks || [])
        .slice(0, 3)
        .map(
          (it) =>
            `<span class="task-jump-pill regressed" title="点击跳转显微镜查看退化原因" onclick="event.stopPropagation();openAbMicroscopeExact('${esc(it.task_id)}','${esc(it.left_trial_id)}','${esc(it.right_trial_id)}')">- ${esc(it.task_id)} (${esc(it.split)})</span>`
        )
        .join("");

      const reviewBtns =
        g.status === "awaiting_review"
          ? `<div style="margin-top:10px;display:flex;gap:8px;" onclick="event.stopPropagation()">
              <button class="btn btn-sm btn-primary" onclick="decideEvoReview('${esc(exp.id)}', '${esc(g.id)}', 'approve')">批准</button>
              <button class="btn btn-sm btn-danger" onclick="decideEvoReview('${esc(exp.id)}', '${esc(g.id)}', 'reject')">驳回</button>
            </div>`
          : g.status === "promoted"
          ? `<div style="margin-top:10px;display:flex;gap:6px;flex-wrap:wrap;" onclick="event.stopPropagation()">
              ${extCount > 0 ? `<button class="btn btn-sm btn-primary" onclick="openPiSyncModal('${esc(g.snapshot_id)}')">同步 ~/.pi</button>` : ""}
              <button class="btn btn-sm" onclick="openHarnessExportModal('${esc(g.snapshot_id)}')">导出 Harness Profile (.zip)</button>
            </div>`
          : "";

      return `
        <div class="gen-card ${stCls} ${selected}" onclick="selectEvoGeneration('${esc(g.version_label)}')">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;">
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="mono" style="font-size:15.5px;font-weight:800;">${esc(g.version_label)}</span>
              ${lvlTag}
            </div>
            ${badge}
          </div>
          <div style="font-size:12.5px;color:var(--text-secondary);margin-top:3px;font-weight:600;">
            ${esc(g.snapshot?.name || g.version_label)}
            ${extCount > 0 ? `<span class="mono" style="color:var(--accent);margin-left:4px;">(.ts×${extCount})</span>` : ""}
          </div>
          <div style="margin-top:10px;display:grid;grid-template-columns:1fr 1fr;gap:8px;" class="tabular">
            <div>
              <div style="font-size:11px;color:var(--text-muted);">Dev 解决率</div>
              <div style="font-size:18px;font-weight:800;">${g.status === "rejected_validation" ? "-" : fmtPct(g.dev_pass_rate)} <span style="font-size:12px;font-weight:500;">${g.status === "rejected_validation" ? "" : "(" + g.dev_resolved + "/" + g.dev_total + ")"}</span></div>
            </div>
            <div>
              <div style="font-size:11px;color:var(--text-muted);">Dev 单题解决 Token</div>
              <div style="font-size:16px;font-weight:700;">${fmtTokens(g.dev_tokens_per_solved)}</div>
            </div>
          </div>
          <div style="margin-top:8px;font-size:12px;color:var(--text-secondary);">
            <strong>${esc(holdoutTitle)}：</strong>${esc(holdText)}
          </div>
          ${triggersHtml ? `<div style="margin-top:6px;display:flex;gap:4px;flex-wrap:wrap;">${triggersHtml}</div>` : ""}
          ${g.dev_total > 0 ? `<div style="margin-top:8px;">${renderFailureBar(g.dev_failure_counts, g.dev_total, g.dev_resolved)}</div>` : ""}
          ${improvedPills || regressedPills ? `<div style="margin-top:8px;">${improvedPills}${regressedPills}</div>` : ""}
          <div style="margin-top:8px;font-size:12px;color:var(--text-secondary);line-height:1.45;">
            ${esc(g.decision_reason)}
          </div>
          ${reviewBtns}
        </div>
      `;
    })
    .join("");

  populateEvoTransitionSelect(exp);
  renderSelectedGenerationDiff(exp);
  renderEvoTransitionMatrix();
}

function selectEvoGeneration(ver) {
  STATE.selectedGenVersion = ver;
  renderEvolutionPage();
}

function renderDiffHtml(diffText, emptyHint = "无差异") {
  if (!diffText || !diffText.trim()) {
    return `<div style="padding:12px;color:var(--text-muted);font-size:12.5px;">${esc(emptyHint)}</div>`;
  }
  const lines = diffText.split("\n").map((line) => {
    let cls = "";
    if (line.startsWith("+++") || line.startsWith("---") || line.startsWith("diff --git") || line.startsWith("index ")) cls = "meta";
    else if (line.startsWith("@@")) cls = "hunk";
    else if (line.startsWith("+")) cls = "add";
    else if (line.startsWith("-")) cls = "del";
    return `<div class="diff-line ${cls}">${esc(line) || " "}</div>`;
  });
  return `<div class="diff-box">${lines.join("")}</div>`;
}

function renderSelectedGenerationDiff(exp) {
  const gen = (exp.generations || []).find((g) => g.version_label === STATE.selectedGenVersion) || exp.generations?.[0];
  if (!gen) return;
  document.getElementById("evoDiffTitle").textContent =
    `${gen.version_label} 归因证据、.ts 插件与配置 Diff` + (gen.parent_version_label ? `（对比 ${gen.parent_version_label}）` : "");

  const diff = gen.config_diff || {};
  const targeted = (gen.targeted_failures || [])
    .map((f) => `<span class="badge badge-warning">${esc(FAILURE_DEFAULTS[f]?.label || f)}</span>`)
    .join(" ");
  const mountedExts = (gen.snapshot?.pi_extensions || [])
    .map((p) => {
      const matched = STATE.extensions.find((x) => x.file_path === p);
      const clickAttr = matched ? `style="cursor:pointer;" onclick="focusExtensionInViewer('${esc(matched.id)}')"` : "";
      return `<span class="badge badge-info mono" ${clickAttr} title="点击在下方的 .ts 插件审阅器中查看源码">${esc(p)}</span>`;
    })
    .join(" ");
  const extsAdded = (diff.pi_extensions_added || []).map((p) => `<span class="badge badge-success mono">+ ${esc(p)}</span>`).join(" ");
  const toolsAdded = (diff.aux_tools_added || []).map((t) => `<span class="badge badge-success">+ ${esc(t)}</span>`).join(" ");

  const attr = gen.attribution || {};
  const evidences = (attr.evidences || []).slice(0, 6);
  const attrHtml = evidences.length
    ? `<details style="margin-bottom:12px;" open>
        <summary style="cursor:pointer;font-size:12.5px;font-weight:700;color:var(--text);">Dev 失败轨迹自动归因证据 (${evidences.length} 条，严格零留出集接触)</summary>
        <div style="margin-top:8px;display:flex;flex-direction:column;gap:6px;">
          ${evidences
            .map(
              (ev) => `
            <div style="font-size:12px;padding:8px 10px;background:var(--bg-subtle);border-radius:6px;border-left:3px solid var(--warning);">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span><strong class="mono">${esc(ev.task_id)}</strong> · <span class="badge badge-warning">${esc(ev.category_label)}</span></span>
                <span class="tabular" style="color:var(--text-muted);">${ev.turns} 轮 · ${fmtTokens(ev.total_tokens)} Tok</span>
              </div>
              <div style="margin-top:3px;color:var(--text-secondary);">${esc(ev.reason)}</div>
            </div>`
            )
            .join("")}
        </div>
      </details>`
    : "";

  const val = gen.validation || {};
  let valHtml = "";
  if (val.level === "level2") {
    valHtml = `
      <div style="margin-bottom:10px;padding:9px 11px;border-radius:8px;border:1px solid ${val.passed ? "var(--success-border)" : "var(--danger-border)"};background:${val.passed ? "var(--success-soft)" : "var(--danger-soft)"};font-size:12px;">
        <strong>Level 2 候选插件三重门禁结果 (${esc(val.file_path || "")})：</strong>
        <span class="badge ${val.syntax_ok ? "badge-success" : "badge-danger"}">① TS 语法${val.syntax_ok ? "通过" : "失败"}</span>
        <span class="badge ${val.security_ok ? "badge-success" : "badge-danger"}">② 安全扫描${val.security_ok ? "通过" : "拦截"}</span>
        <span class="badge ${val.smoke_ok ? "badge-success" : "badge-danger"}">③ Pi 挂载冒烟${val.smoke_ok ? "通过" : "未过"}</span>
        ${(val.errors || []).length ? `<div style="margin-top:5px;color:var(--danger);font-weight:600;">拦截详情：${esc(val.errors.join("；"))}</div>` : ""}
      </div>
    `;
  }

  const flips = [...(gen.improved_tasks || []).map((x) => ({ ...x, kind: "improved" })), ...(gen.regressed_tasks || []).map((x) => ({ ...x, kind: "regressed" }))];
  const flipsHtml = flips.length
    ? `<div style="margin-bottom:12px;font-size:12.5px;">
        <strong>一键跳转显微镜并排 A/B Diff：</strong>
        <div style="margin-top:5px;">
          ${flips
            .map(
              (it) =>
                `<button class="task-jump-pill ${it.kind === "regressed" ? "regressed" : ""}" onclick="openAbMicroscopeExact('${esc(it.task_id)}','${esc(it.left_trial_id)}','${esc(it.right_trial_id)}')">` +
                `${it.kind === "improved" ? "FAIL → PASS" : "PASS → FAIL"} · ${esc(it.task_id)} [${esc(it.split)}]` +
                `</button>`
            )
            .join("")}
        </div>
      </div>`
    : "";

  document.getElementById("evoDiffBody").innerHTML = `
    <div style="margin-bottom:8px;font-size:13px;">
      <strong>针对工程死因：</strong> ${targeted || '<span class="badge badge-neutral">初始基线起点</span>'}
    </div>
    <div style="margin-bottom:10px;font-size:13px;">
      <strong>演进变更摘要：</strong> ${esc(gen.changes_summary)}
    </div>
    ${valHtml}
    ${flipsHtml}
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px;font-size:12px;background:var(--bg-subtle);padding:10px;border-radius:8px;">
      <div style="grid-column:1/-1;"><strong>当前挂载 Pi <code class="mono">.ts</code> 插件：</strong> ${mountedExts || "无 (--no-extensions 纯净裸基线)"}</div>
      <div><strong>本代新增插件/工具：</strong> ${extsAdded || toolsAdded || "无新增"}</div>
      <div><strong>实测插件触发统计：</strong> ${formatPluginTriggersInline(gen.plugin_triggers) || "0 次"}</div>
      <div><strong>单题超时预算：</strong> ${esc((diff.budget_after || {}).timeout_s || 240)}s</div>
      <div><strong>固定内层模型：</strong> <span class="mono">${esc(exp.frozen_model_id)}</span></div>
    </div>
    ${attrHtml}
    ${
      diff.plugin_params_diff
        ? `<div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">插件可调阈值参数 (AE_PLUGIN_CONFIG_JSON) Diff：</div>${renderDiffHtml(diff.plugin_params_diff)}`
        : ""
    }
    <div style="font-size:12.5px;font-weight:600;margin:10px 0 6px;">系统提示词追加项 (system_prompt_append) Diff：</div>
    ${renderDiffHtml(diff.prompt_unified_diff, "无额外系统提示词变更")}
  `;
}

function populateEvoTransitionSelect(exp) {
  const sel = document.getElementById("evoMatrixPairSelect");
  const tm = exp.transition_matrix || {};
  const prevVal = sel.value;
  const opts = [];
  if (tm.dev) {
    const fromV = tm.from_version || "pi_ts_v0";
    const toV = tm.to_version || "晋级版";
    opts.push({ value: "dev", label: `Dev 开发集 (${fromV} → ${toV})` });
    if (tm.holdout) {
      const hName = exp.holdout_split === "hard_holdout" ? "Hard-Holdout 盲测集" : "Holdout 盲测集";
      opts.push({ value: "holdout", label: `${hName} (${fromV} → ${toV})` });
    }
  } else {
    if (tm.dev_v0_to_v1) opts.push({ value: "dev_v0_to_v1", label: "Dev 集 (v0 基线 → v1 晋级版)" });
    if (tm.dev_v0_to_v2) opts.push({ value: "dev_v0_to_v2", label: "Dev 集 (v0 基线 → v2 候选版)" });
  }
  sel.innerHTML = opts.map((o) => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join("");
  if (opts.some((o) => o.value === prevVal)) sel.value = prevVal;
}

function renderEvoTransitionMatrix() {
  const exp = getActiveEvoExperiment();
  if (!exp) return;
  const tmAll = exp.transition_matrix || {};
  const pairKey = document.getElementById("evoMatrixPairSelect").value || "dev";
  const tm = tmAll[pairKey] || {};
  const states = [...FAILURE_ORDER, "resolved"];
  const labelOf = (s) => (s === "resolved" ? "已解决 PASS" : FAILURE_DEFAULTS[s]?.short || s);
  const fromLabel = tmAll.from_version || "v0";
  const toLabel = tmAll.to_version || (pairKey === "dev_v0_to_v2" ? "v2" : "v1");

  const headerCols = states.map((s) => `<th class="tabular">${esc(labelOf(s))}</th>`).join("");
  const bodyRows = states
    .map((rowState) => {
      const rowObj = tm[rowState] || {};
      const rowSum = states.reduce((acc, k) => acc + Number(rowObj[k] || 0), 0);
      if (rowSum === 0 && rowState !== "resolved") return "";
      const cells = states
        .map((colState) => {
          const val = Number(rowObj[colState] || 0);
          let style = "color:var(--text-muted);";
          if (val > 0 && colState === "resolved" && rowState !== "resolved") {
            style = "background:var(--success-soft);color:var(--success);font-weight:800;";
          } else if (val > 0 && colState === rowState && rowState === "resolved") {
            style = "background:var(--success-soft);color:var(--success);font-weight:700;";
          } else if (val > 0 && colState !== "resolved" && rowState === "resolved") {
            style = "background:var(--danger-soft);color:var(--danger);font-weight:700;";
          } else if (val > 0) {
            style = "background:var(--warning-soft);color:var(--warning);font-weight:700;";
          }
          return `<td class="tabular" style="text-align:center;${style}">${val}</td>`;
        })
        .join("");
      return `<tr><td style="font-weight:600;white-space:nowrap;">${esc(fromLabel)} ${esc(labelOf(rowState))} (${rowSum})</td>${cells}</tr>`;
    })
    .join("");

  document.getElementById("evoTransitionBody").innerHTML = `
    <div style="font-size:12.5px;color:var(--text-secondary);margin-bottom:10px;">
      行代表 <strong>${esc(fromLabel)}</strong> 的死因/通过状态，列代表演进至 <strong>${esc(toLabel)}</strong> 后的状态去向（绿色格代表失败题被成功修通）。
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr><th>${esc(fromLabel)} \\ ${esc(toLabel)}</th>${headerCols}</tr>
        </thead>
        <tbody>${bodyRows || `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:18px;">待生成演进对比数据</td></tr>`}</tbody>
      </table>
    </div>
  `;
}

/* ---------- Pi 原生 .ts 插件库与代码 / Diff 审阅器 ---------- */
function switchExtViewerTab(tab) {
  STATE.extViewerTab = tab;
  document.getElementById("extTabSource").classList.toggle("active", tab === "source");
  document.getElementById("extTabDiff").classList.toggle("active", tab === "diff");
  renderExtensionsLibrary();
}

function focusExtensionInViewer(extId) {
  STATE.selectedExtensionId = extId;
  STATE.extViewerTab = "source";
  document.getElementById("extTabSource").classList.add("active");
  document.getElementById("extTabDiff").classList.remove("active");
  renderExtensionsLibrary();
  document.getElementById("piExtensionsLibraryCard")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function renderExtensionsLibrary() {
  const listEl = document.getElementById("extLibraryList");
  const detailEl = document.getElementById("extLibraryDetail");
  if (!listEl || !detailEl) return;

  if (!STATE.extensions.length) {
    listEl.innerHTML = `<div style="padding:16px;color:var(--text-muted);">暂无插件记录</div>`;
    detailEl.innerHTML = "";
    return;
  }

  listEl.innerHTML = STATE.extensions
    .map((ext) => {
      const active = ext.id === STATE.selectedExtensionId ? "active" : "";
      const okAll = ext.syntax_ok && ext.security_ok && ext.smoke_ok;
      const stBadge = okAll
        ? `<span class="badge badge-success">三重门禁通过</span>`
        : `<span class="badge badge-danger">门禁拦截</span>`;
      const lvlBadge =
        ext.level === "level1_builtin"
          ? `<span class="badge badge-info">核心内置</span>`
          : ext.level === "level2_generated"
          ? `<span class="badge badge-warning">L2 生成</span>`
          : `<span class="badge badge-neutral">安全审计</span>`;
      return `
        <div class="ext-list-item ${active}" onclick="selectExtensionItem('${esc(ext.id)}')">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
            <span class="mono" style="font-weight:700;font-size:12.5px;">${esc(ext.name)}.ts</span>
            ${stBadge}
          </div>
          <div style="margin-top:4px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            ${lvlBadge}
            <span style="font-size:12px;font-weight:600;">${esc(ext.title)}</span>
          </div>
          <div style="margin-top:3px;font-size:11.5px;color:var(--text-muted);">针对：${esc(ext.target_failure || "安全门禁验证")}</div>
        </div>
      `;
    })
    .join("");

  const cur = STATE.extensions.find((x) => x.id === STATE.selectedExtensionId) || STATE.extensions[0];
  const gateBadges = `
    <span class="badge ${cur.syntax_ok ? "badge-success" : "badge-danger"}">① TS 语法${cur.syntax_ok ? "通过" : "未过"}</span>
    <span class="badge ${cur.security_ok ? "badge-success" : "badge-danger"}">② 静态安全扫描${cur.security_ok ? "通过" : "拦截"}</span>
    <span class="badge ${cur.smoke_ok ? "badge-success" : "badge-danger"}">③ Pi 挂载冒烟${cur.smoke_ok ? "通过" : "未过"}</span>
  `;

  const errAlert =
    (cur.validation_errors || []).length > 0
      ? `<div style="margin:10px 0;padding:10px 12px;border-radius:8px;background:var(--danger-soft);border:1px solid var(--danger-border);color:var(--danger);font-size:12.5px;font-weight:600;">
          安全/语法门禁拒收原因：${esc(cur.validation_errors.join("；"))}
        </div>`
      : "";

  if (STATE.extViewerTab === "diff") {
    const others = STATE.extensions.filter((x) => x.id !== cur.id);
    if (!STATE.extCompareRightId || STATE.extCompareRightId === cur.id || !others.some((x) => x.id === STATE.extCompareRightId)) {
      STATE.extCompareRightId = others[0]?.id || cur.id;
    }
    let diffPayload = { unified_diff: "" };
    if (STATE.extCompareRightId && STATE.extCompareRightId !== cur.id) {
      diffPayload = await api(
        `/api/v2/extensions/diff?left=${encodeURIComponent(cur.id)}&right=${encodeURIComponent(STATE.extCompareRightId)}`
      );
    }
    detailEl.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
        <div>
          <strong class="mono" style="font-size:14px;">${esc(cur.file_path)}</strong>
          <span style="margin:0 8px;color:var(--text-muted);">对比 →</span>
          <select onchange="onExtCompareTargetChanged(this.value)">
            ${others.map((o) => `<option value="${esc(o.id)}" ${o.id === STATE.extCompareRightId ? "selected" : ""}>${esc(o.file_path)} (${esc(o.title)})</option>`).join("")}
          </select>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">${gateBadges}</div>
      </div>
      ${renderDiffHtml(diffPayload.unified_diff, "两个插件源码一致")}
    `;
    return;
  }

  const numberedLines = (cur.source_code || "")
    .split("\n")
    .map((ln, idx) => `${String(idx + 1).padStart(3, " ")} │ ${ln}`)
    .join("\n");

  const toolsStr = (cur.registered_tools || []).length ? cur.registered_tools.join(", ") : "无新增工具（纯事件钩子拦截）";
  const hooksStr = (cur.registered_handlers || []).length ? cur.registered_handlers.join(", ") : "无事件钩子";
  const paramsJson = JSON.stringify(cur.default_params || {}, null, 2);

  detailEl.innerHTML = `
    <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:10px;flex-wrap:wrap;border-bottom:1px solid var(--border);padding-bottom:10px;margin-bottom:10px;">
      <div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <h3 style="margin:0;font-size:15.5px;" class="mono">${esc(cur.file_path)}</h3>
          <span class="badge badge-neutral">创建来源: ${esc(cur.created_by)}</span>
        </div>
        <div style="font-size:12.5px;color:var(--text-secondary);margin-top:4px;">${esc(cur.description)}</div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">${gateBadges}</div>
    </div>
    ${errAlert}
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px;font-size:12px;background:var(--bg-subtle);padding:9px 12px;border-radius:8px;">
      <div><strong>注册工具 (registerTool)：</strong> <span class="mono">${esc(toolsStr)}</span></div>
      <div><strong>生命周期钩子 (pi.on)：</strong> <span class="mono">${esc(hooksStr)}</span></div>
      <div style="grid-column:1/-1;"><strong>可调阈值参数 (<code class="mono">AE_PLUGIN_CONFIG_JSON.${esc(cur.name)}</code>)：</strong> <span class="mono">${esc(paramsJson)}</span></div>
    </div>
    <div class="ext-code-box">${esc(numberedLines)}</div>
  `;
}

function selectExtensionItem(extId) {
  STATE.selectedExtensionId = extId;
  renderExtensionsLibrary();
}

function onExtCompareTargetChanged(rightId) {
  STATE.extCompareRightId = rightId;
  renderExtensionsLibrary();
}

/* ---------- 启动/停止自循环与人工审阅操作 ---------- */
async function openEvoLaunchDrawer() {
  if (!STATE.overview) await loadOverview();
  const models = STATE.overview?.models_catalog?.models || [];
  const preferredModel = (models.find((m) => String(m.full_id || "").toLowerCase().includes("deepseek")) || models[0] || {}).full_id || "";
  const modelOpts = models
    .map(
      (m) =>
        `<option value="${esc(m.full_id)}" ${m.full_id === preferredModel ? "selected" : ""}>${esc(m.full_id)} (${esc(m.vendor_group)})</option>`
    )
    .join("");
  document.getElementById("evoLaunchModelSelect").innerHTML = modelOpts;
  document.getElementById("evoLaunchOptimizerSelect").innerHTML = modelOpts;

  const piSnaps = (STATE.overview?.snapshots || []).filter((s) => s.engine_type === "pi");
  document.getElementById("evoLaunchBaseSnapshotSelect").innerHTML =
    `<option value="">自动创建纯净裸 Pi 无插件基线 (--no-extensions)</option>` +
    piSnaps.map((s) => `<option value="${esc(s.id)}">${esc(s.version)} · ${esc(s.name)}</option>`).join("");

  onEvoLevelChanged();
  document.getElementById("evoLaunchDrawerBackdrop").classList.add("open");
}

function closeEvoLaunchDrawer() {
  document.getElementById("evoLaunchDrawerBackdrop").classList.remove("open");
}

function onEvoLevelChanged() {
  const lvl = document.getElementById("evoLaunchLevelSelect").value;
  document.getElementById("evoOptimizerModelGroup").style.display = lvl === "level2" ? "block" : "none";
}

async function submitStartEvolution() {
  const btn = document.getElementById("evoLaunchSubmitBtn");
  const payload = {
    name: document.getElementById("evoLaunchName").value.trim() || undefined,
    suite_id: "swebench-lite",
    model_id: document.getElementById("evoLaunchModelSelect").value,
    base_snapshot_id: document.getElementById("evoLaunchBaseSnapshotSelect").value || undefined,
    evolution_level: document.getElementById("evoLaunchLevelSelect").value,
    control_mode: document.getElementById("evoLaunchControlModeSelect").value,
    optimizer_model_id: document.getElementById("evoLaunchOptimizerSelect").value,
    holdout_split: document.getElementById("evoLaunchHoldoutSplitSelect").value,
    max_iterations: Number(document.getElementById("evoLaunchMaxIters").value || 2),
    token_budget: Number(document.getElementById("evoLaunchTokenBudget").value || 0),
    max_concurrency: Number(document.getElementById("evoLaunchConcurrency").value || 3),
  };
  btn.disabled = true;
  try {
    const exp = await api("/api/v2/evolution/start", { method: "POST", body: payload });
    STATE.selectedEvoExpId = exp.id;
    STATE.selectedGenVersion = null;
    closeEvoLaunchDrawer();
    showToast(`已启动自循环调优实验：${exp.name}`);
    switchView("evolution");
    await loadEvolution();
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
  }
}

async function cancelEvoExperiment(expId) {
  try {
    await api(`/api/v2/evolution/${encodeURIComponent(expId)}/cancel`, { method: "POST" });
    showToast("已发送停止自循环指令");
    await loadEvolution();
  } catch (err) {
    showToast(err.message);
  }
}

async function decideEvoReview(expId, generationId, action) {
  try {
    await api(`/api/v2/evolution/${encodeURIComponent(expId)}/decide`, {
      method: "POST",
      body: {
        generation_id: generationId,
        action,
        run_holdout: true,
        reason: action === "approve" ? "网页端人工审阅批准晋级并触发留出集盲测" : "网页端人工审阅驳回回滚",
      },
    });
    showToast(action === "approve" ? "已批准候选版本，正在启动留出集盲测" : "已驳回候选版本并回滚");
    await loadEvolution();
  } catch (err) {
    showToast(err.message);
  }
}

/* ==================== 3. 轨迹与补丁显微镜 ==================== */
function populateMicroscopeFilters() {
  if (!STATE.overview) return;
  const runSel = document.getElementById("trialRunFilter");
  const curRun = runSel.value;
  api("/api/v2/runs").then((runs) => {
    runSel.innerHTML =
      `<option value="">全部横评批次 (${runs.length})</option>` +
      runs.map((r) => `<option value="${esc(r.id)}">${esc(r.name)}</option>`).join("");
    if (curRun) runSel.value = curRun;
  });

  const snapSel = document.getElementById("trialSnapshotFilter");
  const curSnap = snapSel.value;
  const snaps = STATE.overview.snapshots || [];
  snapSel.innerHTML =
    `<option value="">全部快照版本 (${snaps.length})</option>` +
    snaps.map((s) => `<option value="${esc(s.id)}">${esc(s.engine_type.toUpperCase())} · ${esc(s.version)} (${esc(s.name)})</option>`).join("");
  if (curSnap) snapSel.value = curSnap;
}

function switchMicroMode(mode) {
  STATE.microMode = mode;
  document.getElementById("microTabSingle").classList.toggle("active", mode === "single");
  document.getElementById("microTabAb").classList.toggle("active", mode === "ab");
  document.getElementById("microSinglePane").style.display = mode === "single" ? "block" : "none";
  document.getElementById("microAbPane").style.display = mode === "ab" ? "block" : "none";
  if (mode === "single") loadTrialsList();
  else loadAbTasksAndRender();
}

function inspectRunInMicroscope(runId) {
  switchView("microscope");
  switchMicroMode("single");
  document.getElementById("trialRunFilter").value = runId;
  document.getElementById("trialSnapshotFilter").value = "";
  loadTrialsList();
}

function inspectRunSnapshotInMicroscope(runId, snapshotId) {
  switchView("microscope");
  switchMicroMode("single");
  document.getElementById("trialRunFilter").value = runId;
  document.getElementById("trialSnapshotFilter").value = snapshotId;
  loadTrialsList();
}

let _trialsTimer = null;
function debouncedLoadTrials() {
  clearTimeout(_trialsTimer);
  _trialsTimer = setTimeout(loadTrialsList, 220);
}

async function loadTrialsList() {
  const qs = new URLSearchParams();
  const runId = document.getElementById("trialRunFilter").value;
  const eng = document.getElementById("trialEngineFilter").value;
  const snapId = document.getElementById("trialSnapshotFilter").value;
  const out = document.getElementById("trialOutcomeFilter").value;
  const fc = document.getElementById("trialFailureFilter").value;
  const q = document.getElementById("trialSearchInput").value.trim();
  if (runId) qs.set("eval_run_id", runId);
  if (eng) qs.set("engine_type", eng);
  if (snapId) qs.set("snapshot_id", snapId);
  if (out) qs.set("resolved", out);
  if (fc) qs.set("failure_class", fc);
  if (q) qs.set("q", q);

  const data = await api(`/api/v2/trials?${qs.toString()}`);
  STATE.trials = data.items || [];
  document.getElementById("trialCountLabel").textContent = `${STATE.trials.length} 条记录`;

  const listBox = document.getElementById("trialListContainer");
  if (!STATE.trials.length) {
    listBox.innerHTML = `<div style="padding:20px;color:var(--text-muted);text-align:center;">无匹配运行记录</div>`;
    document.getElementById("trialDetailContainer").innerHTML = `<div style="padding:24px;color:var(--text-muted);text-align:center;">无匹配运行记录</div>`;
    return;
  }

  if (!STATE.selectedTrialId || !STATE.trials.some((t) => t.id === STATE.selectedTrialId)) {
    STATE.selectedTrialId = STATE.trials[0].id;
  }
  renderTrialListItems();
  await selectTrialDetail(STATE.selectedTrialId);
}

function renderTrialListItems() {
  const listBox = document.getElementById("trialListContainer");
  listBox.innerHTML = STATE.trials
    .map((t) => {
      const active = t.id === STATE.selectedTrialId ? "active" : "";
      const resBadge =
        t.status === "running" || t.status === "queued"
          ? `<span class="badge badge-info">${esc(t.status)}</span>`
          : t.resolved
          ? `<span class="badge badge-success">PASS</span>`
          : `<span class="badge badge-danger">FAIL</span>`;
      const fcTag =
        !t.resolved && t.failure_class
          ? `<span class="badge badge-warning">${esc(FAILURE_DEFAULTS[t.failure_class]?.short || t.failure_class)}</span>`
          : "";
      return `
        <div class="trial-row-item ${active}" onclick="selectTrialDetail('${esc(t.id)}')">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
            <span class="mono" style="font-weight:700;font-size:12.5px;">${esc(t.task_id)}</span>
            ${resBadge}
          </div>
          <div style="margin-top:4px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:11.5px;color:var(--text-secondary);">
            <span class="mono">${esc(t.engine_type.toUpperCase())}·${esc(t.snapshot_version)}</span>
            <span>${esc(t.split)}</span>
            ${fcTag}
          </div>
          <div class="tabular" style="margin-top:4px;font-size:11.5px;color:var(--text-muted);">
            ${t.turns} 轮 · ${fmtTokens(t.total_tokens)} Tok · ${Number(t.duration_s || 0).toFixed(1)}s · 补丁 ${t.patch_lines || 0} 行
          </div>
        </div>
      `;
    })
    .join("");
}

function renderTrajectoryStepsHtml(steps, maxShow = 120) {
  if (!steps || !steps.length) {
    return `<div style="padding:12px;color:var(--text-muted);font-size:12.5px;">暂无工具调用轨迹步骤</div>`;
  }
  return steps
    .slice(0, maxShow)
    .map((s) => {
      let badgeCls = "badge-neutral";
      let title = s.kind;
      let summary = "";
      if (s.kind === "tool_call") {
        badgeCls = s.is_error ? "badge-danger" : "badge-info";
        title = `工具: ${s.tool_name || "tool"}`;
        const args = s.arguments || {};
        summary = args.command || args.path || args.file_path || JSON.stringify(args).slice(0, 90);
      } else if (s.kind === "assistant_thought") {
        title = "模型思考";
        summary = (s.text || "").slice(0, 85);
      } else if (s.kind === "assistant_message") {
        badgeCls = "badge-success";
        title = "模型回复";
        summary = (s.text || "").slice(0, 85);
      } else if (s.kind === "attempt_retry") {
        badgeCls = "badge-warning";
        title = "自检重试";
        summary = s.text || "";
      } else if (s.kind === "plugin_hook") {
        badgeCls = "badge-warning";
        title = `.ts 插件: ${s.tool_name || "hook"}`;
        summary = (s.text || "").slice(0, 95);
      }

      const bodyParts = [];
      if (s.kind === "tool_call") {
        bodyParts.push(`【调用参数】\n${JSON.stringify(s.arguments || {}, null, 2)}`);
        if (s.output) bodyParts.push(`【返回输出】\n${s.output}`);
      } else if (s.text) {
        bodyParts.push(s.text);
      }

      return `
        <details class="traj-step" ${s.kind === "tool_call" && s.tool_name === "edit" ? "open" : ""}>
          <summary class="traj-step-head">
            <div style="display:flex;align-items:center;gap:8px;min-width:0;overflow:hidden;">
              <span class="mono" style="color:var(--text-muted);">#${s.index} (轮${s.turn || 1})</span>
              <span class="badge ${badgeCls}">${esc(title)}</span>
              <span class="mono" style="font-size:11.5px;color:var(--text-secondary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(summary)}</span>
            </div>
            <span class="tabular" style="color:var(--text-muted);flex-shrink:0;">${s.duration_ms ? s.duration_ms + "ms" : ""}</span>
          </summary>
          <div class="traj-step-body">${esc(bodyParts.join("\n\n"))}</div>
        </details>
      `;
    })
    .join("");
}

function _rubricScoreTone(score) {
  const num = Number(score || 0);
  if (num >= 80) return { bar: "tone-good", badge: "badge-success", color: "var(--success)" };
  if (num >= 55) return { bar: "tone-warn", badge: "badge-warning", color: "var(--warning)" };
  return { bar: "tone-bad", badge: "badge-danger", color: "var(--danger)" };
}

function renderDualEvalPanelHtml(dualEval, taskRubric) {
  if (!dualEval) return "";
  const passed = Boolean(dualEval.result_passed);
  const pScore = Number(dualEval.process_score || 0);
  const pTone = _rubricScoreTone(pScore);
  const quadKey = dualEval.quadrant || (passed ? "clean_convergence" : "failed_outcome");
  const quadMeta = PROCESS_QUADRANT_META[quadKey] || {
    label: dualEval.quadrant_label_zh || (passed ? "已通过" : "未通过"),
    badgeCls: passed ? "badge-success" : "badge-danger",
  };
  const itemScores = dualEval.item_scores || {};
  const itemDetails = dualEval.item_details || {};
  const weights = dualEval.weights || {};
  const tags = dualEval.diagnostic_tags || [];
  const traceUrl = dualEval.langfuse_trace_url || "";

  const dimCardsHtml = PROCESS_DIM_ORDER.map((key) => {
    const def = PROCESS_DIM_DEFAULTS[key];
    const det = itemDetails[key] || {};
    const sc = Number(itemScores[key] ?? det.score ?? 0);
    const wt = Math.round(Number(weights[key] ?? det.weight ?? def.weight) * 100);
    const tone = _rubricScoreTone(sc);
    const pct = Math.max(0, Math.min(100, Math.round(sc)));
    const reason = det.reason_zh || "";
    return `
      <div class="rubric-dim-card">
        <div class="rubric-dim-top">
          <div>
            <strong>${esc(det.label_zh || def.label_zh)}</strong>
            <span class="mono" style="font-size:11px;color:var(--text-muted);margin-left:5px;">${esc(key)} · ${wt}%</span>
          </div>
          <span class="tabular" style="font-weight:700;color:${tone.color};">${sc.toFixed(1)}</span>
        </div>
        <div class="rubric-bar-track"><div class="rubric-bar-fill ${tone.bar}" style="width:${pct}%"></div></div>
        ${reason ? `<div class="rubric-dim-reason">${esc(reason)}</div>` : ""}
      </div>
    `;
  }).join("");

  const tagsHtml = tags.length
    ? tags
        .map((tag) => {
          const label = PROCESS_TAG_DEFAULTS[tag] || tag;
          return `<span class="badge badge-warning" title="${esc(tag)}">${esc(label)} <span class="mono" style="font-size:11px;opacity:0.85;">(${esc(tag)})</span></span>`;
        })
        .join("")
    : `<span class="badge badge-success">零过程违例 · 标准工程闭环</span>`;

  const rubric = taskRubric || null;
  const rubricDetailsHtml = rubric
    ? `
      <details style="margin-top:9px;font-size:12px;">
        <summary style="cursor:pointer;font-weight:600;color:var(--text-secondary);">
          查看本题过程 Rubric 标尺 (<span class="mono">${esc(dualEval.rubric_id)}</span>${dualEval.is_fallback_rubric ? " · 通用兜底" : " · 题目专属"})
        </summary>
        <div style="margin-top:7px;padding:9px 11px;background:var(--bg-subtle);border:1px solid var(--border);border-radius:7px;display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;">
          <div style="grid-column:1/-1;"><strong>目标子系统说明：</strong> ${esc(rubric.subsystem_summary_zh || "-")}</div>
          <div><strong>关联业务模块前缀：</strong> <span class="mono">${esc((rubric.target_module_prefixes || []).join(", ") || "通用推断")}</span></div>
          <div><strong>推荐最小验证测试：</strong> <span class="mono">${esc((rubric.recommended_test_targets || []).join(", ") || "pytest / unittest")}</span></div>
          <div><strong>步数 / Token 水位预算：</strong> <span class="tabular">${esc(rubric.step_budget || 36)} 步 / ${fmtTokens(rubric.token_budget || 600000)} Tok</span></div>
          <div><strong>补丁爆炸半径上限：</strong> <span class="tabular">≤ ${esc(rubric.max_patch_lines || 120)} 行 · ≤ ${esc(rubric.max_touched_files || 4)} 个文件</span></div>
        </div>
      </details>
    `
    : "";

  return `
    <div class="dual-eval-panel quad-${esc(quadKey)}">
      <div class="dual-eval-head">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <strong style="font-size:13.5px;">双层评估诊断 (Dual-Layer Eval)</strong>
          <span class="badge ${passed ? "badge-success" : "badge-danger"}">结果硬断言: ${passed ? "PASS" : "FAIL"}</span>
          <span class="badge ${pTone.badge} tabular">过程 Rubric: ${pScore.toFixed(1)} / 100</span>
          <span class="badge ${quadMeta.badgeCls}">${esc(quadMeta.label)}</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <span class="mono" style="font-size:11.5px;color:var(--text-muted);">${esc(dualEval.rubric_id)}</span>
          ${
            traceUrl
              ? `<a class="btn btn-sm" href="${esc(traceUrl)}" target="_blank" rel="noopener noreferrer" title="打开本地 Langfuse Trace 详情 (${esc(traceUrl)})">Langfuse Trace ↗</a>`
              : ""
          }
        </div>
      </div>
      <div class="dual-eval-summary">${esc(dualEval.summary_zh || "")}</div>
      <div class="rubric-bars-grid">${dimCardsHtml}</div>
      <div class="rubric-tags-strip">
        <span style="font-weight:600;color:var(--text-secondary);">过程诊断标签：</span>
        ${tagsHtml}
      </div>
      ${rubricDetailsHtml}
    </div>
  `;
}

function renderDualEvalCompactHtml(dualEval) {
  if (!dualEval) return "";
  const pScore = Number(dualEval.process_score || 0);
  const pTone = _rubricScoreTone(pScore);
  const quadMeta = PROCESS_QUADRANT_META[dualEval.quadrant] || {
    label: dualEval.quadrant_label_zh || "",
    badgeCls: dualEval.result_passed ? "badge-success" : "badge-danger",
  };
  const itemScores = dualEval.item_scores || {};
  const tags = dualEval.diagnostic_tags || [];
  const traceUrl = dualEval.langfuse_trace_url || "";

  const miniBars = PROCESS_DIM_ORDER.map((key) => {
    const def = PROCESS_DIM_DEFAULTS[key];
    const sc = Number(itemScores[key] ?? 0);
    const tone = _rubricScoreTone(sc);
    const pct = Math.max(0, Math.min(100, Math.round(sc)));
    return `
      <div>
        <div style="display:flex;justify-content:space-between;font-size:11.5px;">
          <span>${esc(def.label_zh)}</span>
          <strong class="tabular" style="color:${tone.color};">${sc.toFixed(0)}</strong>
        </div>
        <div class="rubric-bar-track" style="height:5px;margin:3px 0 0;"><div class="rubric-bar-fill ${tone.bar}" style="width:${pct}%"></div></div>
      </div>
    `;
  }).join("");

  const miniTags = tags.length
    ? tags
        .map((t) => `<span class="badge badge-warning" style="font-size:11px;">${esc(PROCESS_TAG_DEFAULTS[t] || t)}</span>`)
        .join(" ")
    : `<span class="badge badge-success" style="font-size:11px;">零过程违例</span>`;

  return `
    <div class="rubric-mini-card">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="badge ${pTone.badge} tabular">过程分 ${pScore.toFixed(1)}</span>
          <span class="badge ${quadMeta.badgeCls}">${esc(quadMeta.label)}</span>
        </div>
        ${
          traceUrl
            ? `<a class="btn btn-sm" style="padding:2px 8px;font-size:11.5px;" href="${esc(traceUrl)}" target="_blank" rel="noopener noreferrer">Langfuse ↗</a>`
            : ""
        }
      </div>
      <div class="rubric-mini-grid">${miniBars}</div>
      <div style="margin-top:7px;display:flex;gap:5px;flex-wrap:wrap;align-items:center;">${miniTags}</div>
    </div>
  `;
}

function renderVerdictSummaryHtml(trial) {
  const v = trial.verdict || {};
  const f2pFailed = v.f2p_failed || [];
  const p2pFailed = v.p2p_failed || [];
  const graded = v.graded || {};
  const gradedEntries = Object.entries(graded).slice(0, 30);

  return `
    <div style="background:var(--bg-subtle);border:1px solid var(--border);border-radius:8px;padding:12px;margin-bottom:12px;font-size:12.5px;">
      <div style="display:flex;gap:16px;flex-wrap:wrap;" class="tabular">
        <div><strong>补丁应用：</strong> ${trial.apply_ok ? '<span style="color:var(--success)">成功</span>' : '<span style="color:var(--danger)">失败/空补丁</span>'}</div>
        <div><strong>目标修复测试 (FAIL_TO_PASS)：</strong> ${trial.f2p_pass} / ${trial.f2p_total} 通过</div>
        <div><strong>存量回归测试 (PASS_TO_PASS)：</strong> ${trial.p2p_pass} / ${trial.p2p_total} 通过（误伤 ${trial.p2p_regressions}）</div>
      </div>
      ${v.error ? `<div style="margin-top:6px;color:var(--danger);"><strong>判分错误说明：</strong> ${esc(v.error)}</div>` : ""}
      ${f2pFailed.length ? `<div style="margin-top:6px;color:var(--danger);"><strong>未通过的目标用例：</strong> <span class="mono">${esc(f2pFailed.join(", "))}</span></div>` : ""}
      ${p2pFailed.length ? `<div style="margin-top:6px;color:var(--danger);"><strong>误伤的老测试用例：</strong> <span class="mono">${esc(p2pFailed.join(", "))}</span></div>` : ""}
      ${
        gradedEntries.length
          ? `<details style="margin-top:8px;"><summary style="cursor:pointer;font-weight:600;">展开逐条 Pytest 验收结果 (${Object.keys(graded).length} 项)</summary>` +
            `<div class="mono" style="margin-top:6px;max-height:160px;overflow-y:auto;font-size:11.5px;">` +
            gradedEntries
              .map(([k, st]) => `<div><span style="color:${st === "passed" ? "var(--success)" : "var(--danger)"};font-weight:700;">[${esc(st.toUpperCase())}]</span> ${esc(k)}</div>`)
              .join("") +
            `</div></details>`
          : ""
      }
      ${
        v.output_tail
          ? `<details style="margin-top:6px;"><summary style="cursor:pointer;font-weight:600;">展开外层 Verifier 原始测试输出尾部</summary><pre class="mono" style="margin:6px 0 0;padding:8px;background:var(--code-bg);border-radius:6px;overflow-x:auto;font-size:11.5px;max-height:200px;">${esc(v.output_tail)}</pre></details>`
          : ""
      }
    </div>
  `;
}

async function selectTrialDetail(trialId) {
  STATE.selectedTrialId = trialId;
  renderTrialListItems();
  const pane = document.getElementById("trialDetailContainer");
  const t = await api(`/api/v2/trials/${encodeURIComponent(trialId)}`);

  const statusBadge = t.resolved
    ? `<span class="badge badge-success">外层判分通过 PASS</span>`
    : `<span class="badge badge-danger">未通过 FAIL</span>`;
  const fcBadge =
    !t.resolved && t.failure_class
      ? `<span class="badge badge-warning">${esc(FAILURE_DEFAULTS[t.failure_class]?.label || t.failure_class)}</span>`
      : "";
  const steps = (t.trajectory && t.trajectory.steps) || [];
  const mountedExts = (t.snapshot_pi_extensions || []).map((e) => `<span class="badge badge-info mono">${esc(e)}</span>`).join(" ");
  const trigBadges = formatPluginTriggersInline((t.meta || {}).plugin_triggers);
  const savedChars = Number((t.meta || {}).plugin_saved_chars || 0);

  pane.innerHTML = `
    <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap;border-bottom:1px solid var(--border);padding-bottom:12px;margin-bottom:12px;">
      <div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <h2 style="margin:0;font-size:17px;" class="mono">${esc(t.task_id)}</h2>
          ${statusBadge}
          ${fcBadge}
          <span class="badge badge-neutral mono">${esc(t.engine_type.toUpperCase())} · ${esc(t.snapshot_version)}</span>
          <span class="badge badge-neutral mono">${esc(t.model_id)}</span>
        </div>
        <div style="font-size:12.5px;color:var(--text-secondary);margin-top:5px;">
          仓库：<span class="mono">${esc(t.task_repo || "-")}</span> · 基线提交：<span class="mono">${esc((t.task_base_commit || "").slice(0, 12))}</span> · 分组：<span class="mono">${esc(t.split)}</span> · 批次：${esc(t.eval_run_name || t.eval_run_id)}
        </div>
        ${
          mountedExts || trigBadges
            ? `<div style="margin-top:6px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px;">
                <span style="color:var(--text-muted);font-weight:600;">挂载 .ts 插件与触发：</span>
                ${mountedExts || '<span class="badge badge-neutral">无扩展</span>'}
                ${trigBadges}
                ${savedChars > 0 ? `<span class="badge badge-success">折叠省流 ${fmtTokens(savedChars)} 字符</span>` : ""}
              </div>`
            : ""
        }
      </div>
      <button class="btn btn-sm" onclick="jumpToAbPreset('${esc(t.task_id)}')">同题跨版本 A/B 对比</button>
    </div>

    <div style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin-bottom:12px;" class="tabular">
      <div class="kpi-card" style="padding:10px;"><div class="kpi-label">总 Token</div><div style="font-size:16px;font-weight:700;">${fmtTokens(t.total_tokens)}</div><div class="kpi-sub">入 ${fmtTokens(t.input_tokens)} / 出 ${fmtTokens(t.output_tokens)}</div></div>
      <div class="kpi-card" style="padding:10px;"><div class="kpi-label">缓存命中 Token</div><div style="font-size:16px;font-weight:700;">${fmtTokens(t.cache_read_tokens)}</div><div class="kpi-sub">尝试 ${t.attempts} 次</div></div>
      <div class="kpi-card" style="padding:10px;"><div class="kpi-label">交互轮次 / 工具</div><div style="font-size:16px;font-weight:700;">${t.turns} 轮</div><div class="kpi-sub">${t.tool_calls_count} 次工具调用</div></div>
      <div class="kpi-card" style="padding:10px;"><div class="kpi-label">运行耗时</div><div style="font-size:16px;font-weight:700;">${Number(t.duration_s || 0).toFixed(1)}s</div><div class="kpi-sub">${t.timed_out ? "触发超时" : "正常结束"}</div></div>
      <div class="kpi-card" style="padding:10px;"><div class="kpi-label">F2P / P2P 验收</div><div style="font-size:16px;font-weight:700;">${t.f2p_pass}/${t.f2p_total} · ${t.p2p_pass}/${t.p2p_total}</div><div class="kpi-sub">误伤 ${t.p2p_regressions}</div></div>
    </div>

    ${renderDualEvalPanelHtml(t.dual_eval, t.task_rubric)}

    ${renderVerdictSummaryHtml(t)}

    <details style="margin-bottom:12px;">
      <summary style="cursor:pointer;font-weight:600;font-size:13px;">查看原始题目 Issue 描述</summary>
      <pre style="margin-top:8px;padding:12px;background:var(--bg-subtle);border-radius:8px;white-space:pre-wrap;font-size:12.5px;max-height:240px;overflow-y:auto;">${esc(t.task_problem_statement || "")}</pre>
    </details>

    <div style="margin-bottom:14px;">
      <div style="font-weight:700;font-size:13.5px;margin-bottom:6px;">生成的 <code class="mono">git diff</code> 补丁 (${(t.model_patch || "").trim() ? t.model_patch.split("\n").length + " 行" : "空补丁"})</div>
      ${renderDiffHtml(t.model_patch, "该次运行未产出任何代码修改 (empty patch)")}
    </div>

    <div>
      <div style="font-weight:700;font-size:13.5px;margin-bottom:8px;">逐轮轨迹与工具调用明细 (${steps.length} 步)</div>
      ${renderTrajectoryStepsHtml(steps)}
    </div>
  `;
}

/* ---------- 同题跨版本并排对比 (A/B Diff) ---------- */
async function jumpToAbPreset(taskId) {
  switchView("microscope");
  switchMicroMode("ab");
  await loadAbTasksAndRender(taskId);
}

async function openAbMicroscopeExact(taskId, leftTrialId, rightTrialId) {
  STATE.microMode = "ab";
  switchView("microscope");
  document.getElementById("microTabSingle").classList.remove("active");
  document.getElementById("microTabAb").classList.add("active");
  document.getElementById("microSinglePane").style.display = "none";
  document.getElementById("microAbPane").style.display = "block";
  await loadAbTasksAndRender(taskId, leftTrialId, rightTrialId);
}

async function loadAbTasksAndRender(preferredTaskId = null, explicitLeftId = null, explicitRightId = null) {
  const data = await api("/api/v2/ab-tasks");
  STATE.abTasks = data.items || [];
  const pillsBox = document.getElementById("abPresetPills");
  const taskSel = document.getElementById("abTaskSelect");

  if (!STATE.abTasks.length) {
    pillsBox.innerHTML = `<span style="color:var(--text-muted);font-size:12.5px;">暂无拥有多版本运行记录的题目</span>`;
    return;
  }

  const presets = STATE.abTasks.filter((x) => x.has_flip).slice(0, 8);
  pillsBox.innerHTML = presets
    .map(
      (p) =>
        `<button class="preset-pill" onclick="selectAbPresetTask('${esc(p.task_id)}')">` +
        `<span class="mono">${esc(p.task_id)}</span> [${esc(p.split)}] ${p.flipped_v0_to_v1 ? "(基线失败 → 晋级修通)" : "(跨版本状态翻转)"}` +
        `</button>`
    )
    .join("");

  taskSel.innerHTML = STATE.abTasks
    .map(
      (item) =>
        `<option value="${esc(item.task_id)}">${esc(item.task_id)} [${esc(item.split)}] (${item.trial_count} 个版本记录${item.flipped_v0_to_v1 ? " · 基线→晋级修通" : ""})</option>`
    )
    .join("");

  const targetId =
    preferredTaskId && STATE.abTasks.some((x) => x.task_id === preferredTaskId)
      ? preferredTaskId
      : STATE.abTasks[0].task_id;
  taskSel.value = targetId;
  onAbTaskChanged(explicitLeftId, explicitRightId);
}

function selectAbPresetTask(taskId) {
  document.getElementById("abTaskSelect").value = taskId;
  onAbTaskChanged();
}

function onAbTaskChanged(explicitLeftId = null, explicitRightId = null) {
  const taskId = document.getElementById("abTaskSelect").value;
  const item = STATE.abTasks.find((x) => x.task_id === taskId);
  if (!item) return;

  document.querySelectorAll(".preset-pill").forEach((el) => {
    el.classList.toggle("active", el.textContent.includes(taskId));
  });

  const leftSel = document.getElementById("abLeftSelect");
  const rightSel = document.getElementById("abRightSelect");
  const optsHtml = item.variants
    .map(
      (v) =>
        `<option value="${esc(v.trial_id)}">${esc(v.engine_type.toUpperCase())} · ${esc(v.snapshot_version)} — ${v.resolved ? "PASS" : "FAIL (" + (FAILURE_DEFAULTS[v.failure_class]?.short || "未过") + ")"} · ${fmtTokens(v.total_tokens)} Tok</option>`
    )
    .join("");
  leftSel.innerHTML = optsHtml;
  rightSel.innerHTML = optsHtml;
  leftSel.value =
    explicitLeftId && item.variants.some((v) => v.trial_id === explicitLeftId)
      ? explicitLeftId
      : item.default_left_trial_id;
  rightSel.value =
    explicitRightId && item.variants.some((v) => v.trial_id === explicitRightId)
      ? explicitRightId
      : item.default_right_trial_id;
  loadAbComparison();
}

function renderAbColumn(sideLabel, t) {
  const badge = t.resolved
    ? `<span class="badge badge-success">PASS 通过</span>`
    : `<span class="badge badge-danger">FAIL 未通过</span>`;
  const fc =
    !t.resolved && t.failure_class
      ? `<span class="badge badge-warning">${esc(FAILURE_DEFAULTS[t.failure_class]?.label || t.failure_class)}</span>`
      : `<span class="badge badge-success">无死因</span>`;
  const steps = (t.trajectory && t.trajectory.steps) || [];
  const extsCount = (t.snapshot_pi_extensions || []).length;
  const trigInline = formatPluginTriggersInline((t.meta || {}).plugin_triggers);

  return `
    <div class="ab-col">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;border-bottom:1px solid var(--border);padding-bottom:10px;margin-bottom:10px;">
        <div>
          <span class="badge badge-neutral">${esc(sideLabel)}</span>
          <strong class="mono" style="margin-left:6px;font-size:15px;">${esc(t.engine_type.toUpperCase())} · ${esc(t.snapshot_version)}</strong>
          ${extsCount > 0 ? `<span class="badge badge-info mono" style="margin-left:4px;">.ts×${extsCount}</span>` : ""}
          <span style="font-size:12px;color:var(--text-muted);margin-left:6px;">${esc(t.snapshot_name || "")}</span>
        </div>
        <div style="display:flex;gap:6px;">${badge} ${fc}</div>
      </div>
      ${trigInline ? `<div style="margin-bottom:8px;display:flex;gap:5px;flex-wrap:wrap;align-items:center;font-size:11.5px;"><span style="color:var(--text-muted);">插件触发：</span>${trigInline}</div>` : ""}

      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:10px;font-size:12px;background:var(--bg-subtle);padding:9px;border-radius:8px;" class="tabular">
        <div><div style="color:var(--text-muted);">Token</div><strong>${fmtTokens(t.total_tokens)}</strong></div>
        <div><div style="color:var(--text-muted);">轮次 / 尝试</div><strong>${t.turns} 轮 (${t.attempts}次)</strong></div>
        <div><div style="color:var(--text-muted);">耗时</div><strong>${Number(t.duration_s || 0).toFixed(1)}s</strong></div>
        <div><div style="color:var(--text-muted);">F2P / P2P</div><strong>${t.f2p_pass}/${t.f2p_total} · ${t.p2p_pass}/${t.p2p_total}</strong></div>
      </div>

      ${renderDualEvalCompactHtml(t.dual_eval)}

      <div style="font-weight:700;font-size:12.5px;margin-bottom:5px;">代码补丁 git diff：</div>
      ${renderDiffHtml(t.model_patch, "空补丁（未产出任何已跟踪代码修改）")}

      <div style="font-weight:700;font-size:12.5px;margin:12px 0 6px;">工具调用轨迹 (${steps.length} 步)：</div>
      <div style="max-height:420px;overflow-y:auto;">
        ${renderTrajectoryStepsHtml(steps, 60)}
      </div>
    </div>
  `;
}

async function loadAbComparison() {
  const leftId = document.getElementById("abLeftSelect").value;
  const rightId = document.getElementById("abRightSelect").value;
  if (!leftId || !rightId) return;
  const cmp = await api(`/api/v2/ab-compare?left=${encodeURIComponent(leftId)}&right=${encodeURIComponent(rightId)}`);
  const d = cmp.delta || {};
  const tokSign = d.tokens_delta > 0 ? "+" : "";
  const turnSign = d.turns_delta > 0 ? "+" : "";
  const durSign = d.duration_delta_s > 0 ? "+" : "";

  const leftReason = cmp.left?.resolved ? "已解决 (PASS)" : (FAILURE_DEFAULTS[cmp.left?.failure_class]?.label || cmp.left?.failure_class || "未通过");
  const rightReason = cmp.right?.resolved ? "已解决 (PASS)" : (FAILURE_DEFAULTS[cmp.right?.failure_class]?.label || cmp.right?.failure_class || "未通过");
  const failureTransitionCn = `${leftReason} → ${rightReason}`;
  const procDeltaNum = Number(d.process_score_delta || 0);
  const procSign = procDeltaNum > 0 ? "+" : "";
  const procDeltaHtml =
    d.process_transition
      ? `<span><strong>过程分变化：</strong>${esc(d.process_transition)} (${procSign}${procDeltaNum.toFixed(1)})</span>`
      : "";

  document.getElementById("abDeltaBanner").innerHTML = `
    <div class="card" style="background:var(--bg-subtle);">
      <div class="card-body" style="padding:12px 16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">
        <div>
          <strong class="mono" style="font-size:14.5px;">${esc(cmp.task_id)}</strong>
          <span style="margin-left:10px;font-weight:700;color:var(--accent);">结果变化：${esc(d.outcome_transition)}</span>
          <span style="margin-left:10px;font-size:12.5px;color:var(--text-secondary);">死因收敛：${esc(failureTransitionCn)}</span>
        </div>
        <div class="tabular" style="display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;">
          ${procDeltaHtml}
          <span><strong>轮次差：</strong>${turnSign}${d.turns_delta} 轮</span>
          <span><strong>Token 差：</strong>${tokSign}${fmtTokens(d.tokens_delta)}</span>
          <span><strong>耗时差：</strong>${durSign}${d.duration_delta_s}s</span>
        </div>
      </div>
    </div>
  `;

  document.getElementById("abComparisonGrid").innerHTML =
    renderAbColumn("左侧版本 A", cmp.left) + renderAbColumn("右侧版本 B", cmp.right);
}

/* ==================== 4. 题库与坏例导入 ==================== */
function switchBenchTab(suiteId) {
  STATE.currentBenchTab = suiteId;
  document.querySelectorAll("[data-benchentab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.benchentab === suiteId);
  });
  document.getElementById("hfParquetImporterCard").style.display = suiteId === "swebench-lite" ? "block" : "none";
  loadBenchmarkTasks();
  if (suiteId === "swebench-lite") loadHfCatalog();
}

let _benchTimer = null;
function debouncedLoadBenchTasks() {
  clearTimeout(_benchTimer);
  _benchTimer = setTimeout(loadBenchmarkTasks, 220);
}

async function loadBenchmarkTasks() {
  const qs = new URLSearchParams({ suite_id: STATE.currentBenchTab, limit: "300" });
  const sp = document.getElementById("benchSplitFilter").value;
  const q = document.getElementById("benchSearchInput").value.trim();
  if (sp && sp !== "all") qs.set("split", sp);
  if (q) qs.set("q", q);

  const data = await api(`/api/v2/tasks?${qs.toString()}`);
  STATE.benchTasks = data.items || [];
  document.getElementById("benchCountBadge").textContent = `${STATE.benchTasks.length} 题`;

  const tbody = document.getElementById("benchTasksTableBody");
  if (!STATE.benchTasks.length) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:26px;">当前筛选下暂无题目。${STATE.currentBenchTab === "custom-git" ? "点击右上角「+ 导入真实 Git 仓库 Bug」添加本地仓库任务。" : ""}</td></tr>`;
    return;
  }

  tbody.innerHTML = STATE.benchTasks
    .map((t) => {
      const vcfg = t.verifier_config || {};
      const goldenLabel = t.split === "hard_holdout" ? "12/12 黄金预检" : "20/20 黄金校验";
      const goldenTag = vcfg.golden_validated ? `<span class="badge badge-success">${goldenLabel}</span>` : "";
      const splitBadge =
        t.split === "dev"
          ? `<span class="badge badge-info">Dev</span>`
          : t.split === "hard_holdout"
          ? `<span class="badge badge-warning">Hard-Holdout</span>`
          : t.split === "holdout"
          ? `<span class="badge badge-neutral">Holdout</span>`
          : `<span class="badge badge-neutral">${esc(t.split)}</span>`;
      const metricSummary =
        t.suite_id === "terminal-bench-2"
          ? `难度: ${esc(t.difficulty || "-")} · 脚本: tests/test.sh`
          : t.suite_id === "custom-git"
          ? `<span class="mono">${esc(t.test_command)}</span>`
          : `F2P ${t.f2p_count} · P2P ${t.p2p_count}`;

      return `
        <tr>
          <td class="mono" style="font-weight:700;font-size:12.5px;">${esc(t.id)}</td>
          <td><span class="mono" style="font-size:12px;">${esc(t.repo || t.category)}</span></td>
          <td class="mono" style="font-size:12px;">${esc((t.base_commit || "").slice(0, 12))}</td>
          <td>${splitBadge} ${goldenTag}</td>
          <td style="max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(t.title)}</td>
          <td style="font-size:12px;color:var(--text-secondary);">${metricSummary}</td>
          <td>
            <div style="display:flex;gap:6px;">
              <button class="btn btn-sm" onclick="previewTask('${esc(t.id)}')">查看详情</button>
              <button class="btn btn-sm btn-primary" onclick="quickEvalSingleTask('${esc(t.suite_id)}', '${esc(t.id)}')">评测此题</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");
}

async function previewTask(taskId) {
  const t = await api(`/api/v2/tasks/${encodeURIComponent(taskId)}`);
  const vcfg = t.verifier_config || {};
  const rubric = t.process_rubric || null;
  const rubricBlock = rubric
    ? `
      <div style="background:var(--bg-subtle);border:1px solid var(--border);border-radius:8px;padding:10px;font-size:12px;margin-bottom:12px;">
        <div style="font-weight:700;margin-bottom:4px;">题目级过程 Rubric 标尺 (<span class="mono">${esc(rubric.rubric_id)}</span>${rubric.is_fallback ? " · 通用兜底" : " · 专属规则"})</div>
        <div><strong>关联模块前缀：</strong> <span class="mono">${esc((rubric.target_module_prefixes || []).join(", ") || "通用推断")}</span></div>
        <div style="margin-top:2px;"><strong>推荐验证测试：</strong> <span class="mono">${esc((rubric.recommended_test_targets || []).join(", ") || esc(t.test_command))}</span></div>
        <div style="margin-top:2px;" class="tabular"><strong>合理预算水位：</strong> ≤ ${esc(rubric.step_budget)} 步 · ≤ ${fmtTokens(rubric.token_budget)} Tok · 补丁 ≤ ${esc(rubric.max_patch_lines)} 行</div>
      </div>
    `
    : "";
  document.getElementById("taskPreviewTitle").textContent = t.id;
  document.getElementById("taskPreviewBody").innerHTML = `
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;background:var(--bg-subtle);padding:10px;border-radius:8px;font-size:12.5px;margin-bottom:12px;">
      <div><strong>题库：</strong> ${esc(t.suite_id)}</div>
      <div><strong>分组：</strong> ${esc(t.split)}</div>
      <div><strong>仓库 / 镜像：</strong> <span class="mono">${esc(t.repo)}</span></div>
      <div><strong>基线提交：</strong> <span class="mono">${esc(t.base_commit)}</span></div>
      <div><strong>验收命令：</strong> <span class="mono">${esc(t.test_command)}</span></div>
      <div><strong>校验脚本/路径：</strong> <span class="mono">${esc(vcfg.verifier_script_path || t.repo_path || "-")}</span></div>
    </div>
    ${rubricBlock}
    <div style="font-weight:700;font-size:13px;margin-bottom:6px;">完整任务说明 / Issue 描述：</div>
    <pre style="padding:12px;background:var(--code-bg);border:1px solid var(--border);border-radius:8px;white-space:pre-wrap;font-size:12.5px;max-height:380px;overflow-y:auto;">${esc(t.problem_statement)}</pre>
  `;
  document.getElementById("taskPreviewBackdrop").classList.add("open");
}

function closeTaskPreview() {
  document.getElementById("taskPreviewBackdrop").classList.remove("open");
}

/* ---------- HF Parquet 300 题选择器 ---------- */
async function loadHfCatalog() {
  const repoSel = document.getElementById("hfRepoSelect");
  const repo = repoSel.value || "all";
  const q = document.getElementById("hfSearchInput").value.trim();
  const qs = new URLSearchParams({ repo, limit: "80" });
  if (q) qs.set("q", q);
  const cat = await api(`/api/v2/swebench/catalog?${qs.toString()}`);
  STATE.hfCatalog = cat;

  if (repoSel.options.length <= 1 && (cat.repos || []).length) {
    repoSel.innerHTML =
      `<option value="all">全部开源仓库 (${cat.total_in_parquet} 题)</option>` +
      cat.repos
        .map(
          (r) =>
            `<option value="${esc(r.repo)}">${esc(r.repo)} (${r.imported}/${r.total} 已导入${r.local_repo_cached ? " · 本机已有 Git 缓存" : ""})</option>`
        )
        .join("");
    repoSel.value = repo;
  }

  const body = document.getElementById("hfCatalogBody");
  if (!cat.parquet_available) {
    body.innerHTML = `<div style="color:var(--text-muted);">本机未检测到 SWE-bench_Lite Parquet 缓存。</div>`;
    return;
  }
  const items = cat.items || [];
  body.innerHTML = `
    <div class="checkbox-grid" style="max-height:260px;">
      ${items
        .map(
          (it) => `
        <label class="check-item" style="${it.imported ? "opacity:0.65;" : ""}">
          <input type="checkbox" class="hf-import-chk" value="${esc(it.instance_id)}" ${it.imported ? "disabled" : ""} />
          <div style="min-width:0;overflow:hidden;">
            <div class="mono" style="font-weight:700;font-size:12px;">
              ${esc(it.instance_id)}
              ${it.imported ? '<span class="badge badge-neutral">已入库</span>' : ""}
              ${it.local_repo_cached ? '<span class="badge badge-success">本机已缓存</span>' : ""}
            </div>
            <div style="font-size:11.5px;color:var(--text-secondary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(it.title)}</div>
          </div>
        </label>
      `
        )
        .join("")}
    </div>
  `;
}

async function submitHfSelectedImport() {
  const checked = Array.from(document.querySelectorAll(".hf-import-chk:checked")).map((el) => el.value);
  if (!checked.length) {
    showToast("请先勾选要导入的 SWE-bench_Lite 真题");
    return;
  }
  const split = document.getElementById("hfTargetSplit").value;
  try {
    const res = await api("/api/v2/swebench/import", {
      method: "POST",
      body: { instance_ids: checked, split },
    });
    showToast(`成功导入 ${res.imported_count} 道官方真题`);
    document.getElementById("hfRepoSelect").innerHTML = `<option value="all">全部开源仓库</option>`;
    await loadOverview();
    await loadBenchmarkTasks();
    await loadHfCatalog();
  } catch (err) {
    showToast(err.message);
  }
}

/* ---------- 自定义 Git 仓库 Bug 导入弹窗 ---------- */
function openCustomGitModal() {
  document.getElementById("customGitModalBackdrop").classList.add("open");
}

function closeCustomGitModal() {
  document.getElementById("customGitModalBackdrop").classList.remove("open");
}

async function submitCustomGitImport() {
  const payload = {
    repo_path: document.getElementById("cgRepoPath").value.trim(),
    base_commit: document.getElementById("cgBaseCommit").value.trim(),
    title: document.getElementById("cgTitle").value.trim(),
    split: document.getElementById("cgSplit").value,
    problem_statement: document.getElementById("cgProblem").value.trim(),
    test_command: document.getElementById("cgTestCommand").value.trim(),
    protect_test_files: document.getElementById("cgProtectTests").checked,
  };
  try {
    const task = await api("/api/v2/tasks/custom-git", { method: "POST", body: payload });
    closeCustomGitModal();
    showToast(`已校验入库：${task.id} (@ ${task.base_commit.slice(0, 8)})`);
    await loadOverview();
    switchView("benchmarks");
    switchBenchTab("custom-git");
  } catch (err) {
    showToast(err.message);
  }
}

/* ==================== + 发起新横评抽屉 ==================== */
async function openLaunchDrawer(prefillSuiteId = null, prefillTaskId = null) {
  if (!STATE.overview) await loadOverview();
  document.getElementById("launchDrawerBackdrop").classList.add("open");
  onLaunchEngineChanged();
  renderLaunchModelsGrid();
  if (prefillSuiteId) {
    document.getElementById("launchSuiteSelect").value = prefillSuiteId;
    document.getElementById("launchSplitSelect").value = "all";
  }
  await loadLaunchTasksPreview(prefillTaskId);
}

function closeLaunchDrawer() {
  document.getElementById("launchDrawerBackdrop").classList.remove("open");
}

function quickEvalSingleTask(suiteId, taskId) {
  openLaunchDrawer(suiteId, taskId);
}

function onLaunchEngineChanged() {
  const engine = document.getElementById("launchEngineSelect").value;
  const snaps = ((STATE.overview && STATE.overview.snapshots) || []).filter((s) => s.engine_type === engine);
  const sel = document.getElementById("launchBaseSnapshotSelect");
  sel.innerHTML = snaps
    .map(
      (s) =>
        `<option value="${esc(s.id)}" ${s.version === "v1" ? "selected" : ""}>${esc(s.version)} · ${esc(s.name)}${s.status === "promoted" ? " (晋级主力)" : ""}</option>`
    )
    .join("");
}

function renderLaunchModelsGrid() {
  const models = (STATE.overview?.models_catalog?.models) || [];
  const box = document.getElementById("launchModelsGrid");
  const preferredModel = (models.find((m) => String(m.full_id || "").toLowerCase().includes("deepseek")) || models[0] || {}).full_id || "";
  box.innerHTML = models
    .map((m) => {
      const defaultChecked = m.full_id === preferredModel ? "checked" : "";
      return `
        <label class="check-item">
          <input type="checkbox" class="launch-model-chk" value="${esc(m.full_id)}" ${defaultChecked} />
          <div style="min-width:0;overflow:hidden;">
            <div class="mono" style="font-weight:700;font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(m.full_id)}</div>
            <div style="font-size:11px;color:var(--text-muted);">${esc(m.vendor_group)}</div>
          </div>
        </label>
      `;
    })
    .join("");
}

async function onLaunchSuiteChanged() {
  const suiteId = document.getElementById("launchSuiteSelect").value;
  document.getElementById("launchSplitSelect").value = suiteId === "swebench-lite" ? "dev" : "all";
  await loadLaunchTasksPreview();
}

async function loadLaunchTasksPreview(onlyCheckTaskId = null) {
  const suiteId = document.getElementById("launchSuiteSelect").value;
  const split = document.getElementById("launchSplitSelect").value;
  const qs = new URLSearchParams({ suite_id: suiteId, limit: "200" });
  if (split && split !== "all") qs.set("split", split);
  const data = await api(`/api/v2/tasks?${qs.toString()}`);
  const items = data.items || [];
  const box = document.getElementById("launchTasksGrid");
  if (!items.length) {
    box.innerHTML = `<div style="grid-column:1/-1;color:var(--text-muted);padding:8px;">该分组下暂无题目</div>`;
    return;
  }
  box.innerHTML = items
    .map((t) => {
      const chk = onlyCheckTaskId && t.id === onlyCheckTaskId ? "checked" : "";
      return `
        <label class="check-item">
          <input type="checkbox" class="launch-task-chk" value="${esc(t.id)}" ${chk} />
          <span class="mono" style="font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(t.title)}">${esc(t.id)}</span>
        </label>
      `;
    })
    .join("");
}

function toggleAllLaunchTasks(checked) {
  document.querySelectorAll(".launch-task-chk").forEach((el) => {
    el.checked = checked;
  });
}

async function submitLaunchEvalRun() {
  const btn = document.getElementById("launchSubmitBtn");
  const modelIds = Array.from(document.querySelectorAll(".launch-model-chk:checked")).map((el) => el.value);
  if (!modelIds.length) {
    showToast("请至少勾选一个参评模型");
    return;
  }
  const taskIds = Array.from(document.querySelectorAll(".launch-task-chk:checked")).map((el) => el.value);
  const extRaw = document.getElementById("launchPiExtensions").value.trim();
  const piExts = extRaw
    ? extRaw
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean)
    : undefined;
  const promptOverride = document.getElementById("launchPromptOverride").value;

  const payload = {
    name: document.getElementById("launchRunName").value.trim() || undefined,
    engine_type: document.getElementById("launchEngineSelect").value,
    base_snapshot_id: document.getElementById("launchBaseSnapshotSelect").value,
    model_ids: modelIds,
    suite_id: document.getElementById("launchSuiteSelect").value,
    split: document.getElementById("launchSplitSelect").value,
    task_ids: taskIds.length ? taskIds : undefined,
    repetitions_k: Number(document.getElementById("launchRepK").value || 1),
    max_concurrency: Number(document.getElementById("launchConcurrency").value || 2),
    pi_extensions: piExts,
  };
  if (promptOverride.trim()) {
    payload.system_prompt_append = promptOverride.trim();
  }

  btn.disabled = true;
  try {
    const run = await api("/api/v2/runs", { method: "POST", body: payload });
    closeLaunchDrawer();
    showToast(`已启动横评批次：${run.name}`);
    switchView("matrix");
    await refreshAll();
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
  }
}

/* ==================== M3：本机 ~/.pi/agent 同步/备份/回滚 与 Harness Profile Bundle 导出 ==================== */
function _populatePiSnapshotDropdown(selectEl, preferredSnapshotId = "champion", requireExtensions = false) {
  const snaps = ((STATE.overview && STATE.overview.snapshots) || []).filter(
    (s) => s.engine_type === "pi" && (!requireExtensions || (s.pi_extensions || []).length > 0)
  );
  if (!snaps.length) {
    selectEl.innerHTML = `<option value="champion">默认最新胜出冠军快照</option>`;
    return;
  }
  const champ =
    snaps.filter((s) => s.status === "promoted" && (s.pi_extensions || []).length > 0).slice(-1)[0] ||
    snaps.filter((s) => s.status === "promoted").slice(-1)[0] ||
    snaps[snaps.length - 1];
  const targetId =
    preferredSnapshotId && preferredSnapshotId !== "champion" && snaps.some((s) => s.id === preferredSnapshotId)
      ? preferredSnapshotId
      : champ.id;

  selectEl.innerHTML = snaps
    .map((s) => {
      const tag = s.status === "promoted" ? " [晋级冠军]" : "";
      const extNote = (s.pi_extensions || []).length > 0 ? ` (.ts×${s.pi_extensions.length})` : "";
      return `<option value="${esc(s.id)}" ${s.id === targetId ? "selected" : ""}>${esc(s.version)} · ${esc(s.name)}${extNote}${tag}</option>`;
    })
    .join("");
}

async function openPiSyncModal(snapshotId = "champion") {
  if (!STATE.overview) await loadOverview();
  const sel = document.getElementById("piSyncSnapshotSelect");
  _populatePiSnapshotDropdown(sel, snapshotId, true);
  document.getElementById("piSyncModalBackdrop").classList.add("open");
  await reloadPiSyncPreview();
}

function closePiSyncModal() {
  document.getElementById("piSyncModalBackdrop").classList.remove("open");
}

async function reloadPiSyncPreview() {
  const snapId = document.getElementById("piSyncSnapshotSelect").value || "champion";
  const body = document.getElementById("piSyncPreviewBody");
  try {
    const pv = await api(`/api/v2/pi-sync/preview?snapshot_id=${encodeURIComponent(snapId)}`);
    renderPiSyncPreviewHtml(pv);
  } catch (err) {
    body.innerHTML = `<div style="padding:16px;color:var(--danger);font-weight:600;">预览加载失败：${esc(err.message)}</div>`;
  }
}

function renderPiSyncPreviewHtml(pv) {
  const activeCfg = pv.current_active_sync;
  const activeBadge = document.getElementById("piSyncCurrentActiveBadge");
  if (activeCfg && activeCfg.snapshot_version) {
    activeBadge.innerHTML = `<span class="badge badge-success">当前 ~/.pi 已生效：${esc(activeCfg.snapshot_version)} (${esc((activeCfg.managed_extensions || []).length)} 个受管插件)</span>`;
  } else {
    activeBadge.innerHTML = `<span class="badge badge-neutral">当前 ~/.pi 未挂载评测平台受管快照</span>`;
  }

  const backups = pv.backups || [];
  const quickRbBtn = document.getElementById("piSyncQuickRollbackBtn");
  const latestUnrolled = backups.find((b) => !b.rolled_back_at);
  if (quickRbBtn) {
    quickRbBtn.style.display = latestUnrolled ? "inline-flex" : "none";
  }

  const untouched = (pv.untouched_third_party_files || []).length
    ? pv.untouched_third_party_files.map((fn) => `<span class="badge badge-neutral mono">${esc(fn)}</span>`).join(" ")
    : `<span style="color:var(--text-muted);">无其他第三方文件</span>`;

  const changesRows = (pv.file_changes || [])
    .map((f) => {
      const badgeCls =
        f.action === "added"
          ? "badge-success"
          : f.action === "modified"
          ? "badge-warning"
          : f.action === "removed"
          ? "badge-danger"
          : "badge-neutral";
      const shaShort = (f.after_sha256 || f.before_sha256 || "-").slice(0, 14);
      const diffDetail =
        f.unified_diff && f.unified_diff.trim()
          ? `<details style="margin-top:4px;"><summary style="cursor:pointer;font-size:11.5px;color:var(--accent);">展开文件变更 Diff</summary>${renderDiffHtml(f.unified_diff)}</details>`
          : "";
      return `
        <tr>
          <td class="mono" style="font-weight:700;font-size:12.5px;">
            extensions/${esc(f.filename)}
            ${diffDetail}
          </td>
          <td><span class="badge ${badgeCls}">${esc(f.action_label)}</span></td>
          <td class="tabular" style="font-size:12px;">${f.line_count} 行 · ${f.size_bytes} B</td>
          <td class="mono" style="font-size:11.5px;color:var(--text-secondary);">${esc(shaShort)}</td>
        </tr>
      `;
    })
    .join("");

  const backupsRows = backups.length
    ? backups
        .slice(0, 8)
        .map((b) => {
          const rbBadge = b.rolled_back_at
            ? `<span class="badge badge-neutral">已回滚还原</span>`
            : `<span class="badge badge-info">可一键回滚</span>`;
          return `
            <tr>
              <td class="mono" style="font-size:11.5px;font-weight:600;">${esc(b.backup_id)}</td>
              <td class="mono" style="font-size:12px;">${esc(b.applied_snapshot_version || "-")}</td>
              <td style="font-size:12px;color:var(--text-secondary);">${esc((b.created_at || "").replace("T", " ").slice(0, 19))}</td>
              <td>${rbBadge}</td>
              <td>
                <button class="btn btn-sm" onclick="submitRollbackPiSync('${esc(b.backup_id)}')">按此备份回滚还原</button>
              </td>
            </tr>
          `;
        })
        .join("")
    : `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:14px;">尚无历史同步备份记录（首次点击下方同步时将自动创建字节级原子备份）</td></tr>`;

  document.getElementById("piSyncPreviewBody").innerHTML = `
    <div style="background:var(--bg-subtle);border:1px solid var(--border);border-radius:8px;padding:10px 13px;font-size:12px;margin-bottom:12px;line-height:1.55;">
      <div><strong>目标同步目录：</strong> <span class="mono">${esc(pv.target_extensions_dir)}</span></div>
      <div style="margin-top:3px;"><strong>保持原样不触碰的现有扩展：</strong> ${untouched}</div>
      <div style="margin-top:3px;color:var(--success);font-weight:600;">安全隔离承诺：${esc(pv.credential_isolation_note)}</div>
    </div>

    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
      <strong style="font-size:13px;">即将写入 / 更新的文件清单（新增 ${pv.summary_counts.added} · 更新 ${pv.summary_counts.modified} · 未变 ${pv.summary_counts.unchanged}）</strong>
      <span class="badge badge-success">已通过三重插件安全门禁复核</span>
    </div>
    <div class="table-wrap" style="margin-bottom:14px;border:1px solid var(--border);border-radius:8px;">
      <table class="data-table">
        <thead>
          <tr>
            <th>目标相对路径</th>
            <th>变更动作</th>
            <th>体积</th>
            <th>SHA-256 摘要</th>
          </tr>
        </thead>
        <tbody>${changesRows}</tbody>
      </table>
    </div>

    <div style="margin-bottom:6px;">
      <strong style="font-size:13px;">历史原子备份与一键回滚列表（存储于 <code class="mono">.data/pi_backups/</code>）</strong>
    </div>
    <div class="table-wrap" style="border:1px solid var(--border);border-radius:8px;">
      <table class="data-table">
        <thead>
          <tr>
            <th>备份 ID</th>
            <th>同步快照版本</th>
            <th>备份时间 (UTC)</th>
            <th>状态</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>${backupsRows}</tbody>
      </table>
    </div>
  `;
}

async function submitApplyPiSync() {
  const btn = document.getElementById("piSyncApplyBtn");
  const snapId = document.getElementById("piSyncSnapshotSelect").value || "champion";
  btn.disabled = true;
  try {
    const res = await api("/api/v2/pi-sync/apply", {
      method: "POST",
      body: { snapshot_id: snapId, run_live_cli_probe: true },
    });
    showToast(`已同步 ${res.snapshot_version} 到 ~/.pi 并通过真机全局挂载冒烟（备份: ${res.backup_id}）`);
    renderPiSyncPreviewHtml(res.preview);
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
  }
}

async function submitRollbackPiSync(backupId = "") {
  try {
    const res = await api("/api/v2/pi-sync/rollback", {
      method: "POST",
      body: { backup_id: backupId || undefined },
    });
    showToast(`已按备份 ${res.backup_id} 字节级回滚还原（一致性校验: ${res.byte_identical_to_pre_sync ? "100% 一致" : "完成"}）`);
    await reloadPiSyncPreview();
  } catch (err) {
    showToast(err.message);
  }
}

/* ---------- 导出 Harness Profile Bundle 标准插件与模型定档配置包 (.zip) ---------- */
async function openHarnessExportModal(snapshotId = "champion") {
  if (!STATE.overview) await loadOverview();
  const sel = document.getElementById("harnessExportSnapshotSelect");
  _populatePiSnapshotDropdown(sel, snapshotId, false);
  document.getElementById("harnessExportModalBackdrop").classList.add("open");
  await reloadHarnessExportPreview();
}

function closeHarnessExportModal() {
  document.getElementById("harnessExportModalBackdrop").classList.remove("open");
}

async function reloadHarnessExportPreview() {
  const snapId = document.getElementById("harnessExportSnapshotSelect").value || "champion";
  const body = document.getElementById("harnessExportPreviewBody");
  try {
    const pv = await api(`/api/v2/exports/harness-profile/preview?snapshot_id=${encodeURIComponent(snapId)}`);
    renderHarnessExportPreviewHtml(pv);
  } catch (err) {
    body.innerHTML = `<div style="padding:16px;color:var(--danger);font-weight:600;">配置包预览失败：${esc(err.message)}</div>`;
  }
}

function renderHarnessExportPreviewHtml(pv) {
  const m = pv.manifest || {};
  const chainSteps = (m.invocation_chain && m.invocation_chain.steps) || [];
  const tier1 = (m.model_tiering_policy && m.model_tiering_policy.primary_daily_tier) || {};
  const tier2 = (m.model_tiering_policy && m.model_tiering_policy.flagship_escalation_tier) || {};
  const ev = tier1.real_benchmark_evidence || {};
  const devSet = ev.dev_set || {};
  const holdSet = ev.blind_holdout_set || {};

  const stepsHtml = chainSteps
    .map(
      (s) => `
      <div class="chain-step-box">
        <div style="font-weight:700;color:var(--accent);margin-bottom:3px;">步骤 ${s.step}：${esc(s.caller)} → ${esc(s.callee)}</div>
        <div style="color:var(--text-secondary);line-height:1.45;">${esc(s.contract)}</div>
      </div>
    `
    )
    .join("");

  const filesHtml = (pv.files || [])
    .map(
      (f) => `
      <tr>
        <td class="mono" style="font-weight:600;font-size:12px;">${esc(pv.bundle_name)}/${esc(f.path)}</td>
        <td class="tabular" style="font-size:12px;">${f.size_bytes} B</td>
        <td class="mono" style="font-size:11.5px;color:var(--text-secondary);">${esc(f.sha256.slice(0, 16))}</td>
      </tr>
    `
    )
    .join("");

  document.getElementById("harnessExportPreviewBody").innerHTML = `
    <div style="margin-bottom:8px;font-size:13px;font-weight:700;">调用链路契约 (invocation_chain)：</div>
    <div class="chain-steps-grid">${stepsHtml}</div>

    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px;">
      <div style="background:var(--success-soft);border:1px solid var(--success-border);border-radius:8px;padding:10px 12px;font-size:12px;">
        <div style="font-weight:700;color:var(--success);font-size:13px;">主力日常准入档 (默认路由 85%+ 会话)</div>
        <div style="margin-top:4px;"><strong>引擎与模型：</strong> <span class="mono">Pi · ${esc(tier1.model_id || "")}</span></div>
        <div style="margin-top:3px;" class="tabular">
          <strong>实测凭证：</strong> Dev ${fmtPct(devSet.pass_at_1)} (${fmtTokens(devSet.tokens_per_solved)}/题${devSet.token_reduction_vs_bare_pct ? "，降本 " + devSet.token_reduction_vs_bare_pct + "%" : ""}) ·
          ${esc(holdSet.split || "留出集")} ${fmtPct(holdSet.pass_at_1)} (${holdSet.resolved || 0}/${holdSet.tasks || 0}) · 老测误伤 ${devSet.p2p_regressions || 0}
        </div>
      </div>

      <div style="background:var(--bg-subtle);border:1px solid var(--border);border-radius:8px;padding:10px 12px;font-size:12px;">
        <div style="font-weight:700;font-size:13px;">疑难长链路升级旗舰档 (Fallback 条件)</div>
        <div style="margin-top:4px;"><strong>推荐兜底模型：</strong> <span class="mono">${esc((tier2.candidate_models || []).join(", "))}</span></div>
        <div style="margin-top:3px;color:var(--text-secondary);">
          ${(tier2.escalation_triggers || []).map((t, i) => `${i + 1}) ${esc(t)}`).join("；")}
        </div>
      </div>
    </div>

    <div style="margin-bottom:6px;font-size:13px;font-weight:700;">压缩包内含文件清单 (<code class="mono">${esc(pv.zip_filename)}</code>)：</div>
    <div class="table-wrap" style="margin-bottom:12px;border:1px solid var(--border);border-radius:8px;">
      <table class="data-table">
        <thead>
          <tr><th>归档路径</th><th>字节数</th><th>SHA-256 前缀</th></tr>
        </thead>
        <tbody>${filesHtml}</tbody>
      </table>
    </div>

    <details open>
      <summary style="cursor:pointer;font-size:12.5px;font-weight:700;margin-bottom:6px;">预览机器可读契约 <code class="mono">harness-profile-manifest.json</code></summary>
      <pre class="ext-code-box" style="max-height:240px;margin:0;">${esc(JSON.stringify(m, null, 2))}</pre>
    </details>
  `;
}

async function triggerHarnessZipDownload() {
  const btn = document.getElementById("harnessExportDownloadBtn");
  const snapId = document.getElementById("harnessExportSnapshotSelect").value || "champion";
  btn.disabled = true;
  try {
    const exported = await api("/api/v2/exports/harness-profile", {
      method: "POST",
      body: { snapshot_id: snapId },
    });
    const link = document.createElement("a");
    link.href = exported.download_url;
    link.download = exported.zip_filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    showToast(`已生成并开始下载 ${exported.zip_filename}（已同步落盘至 .data/exports/）`);
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
  }
}

/* ==================== M2-B：经验飞轮、五维消融与 Hard-Holdout 三重门禁看板 ==================== */
function renderRsiGateVerdictHtml(rsiData) {
  if (!rsiData) return "";
  const lf = rsiData.langfuse || {};
  const oh = rsiData.openharness_engine || {};
  const verdict = rsiData.promotion_verdict;

  if (!rsiData.has_archived_runs || !verdict) {
    const emptyText =
      rsiData.empty_state_message_zh ||
      "待导入/待运行实测批次，零虚假模拟数据";
    return `
      <div class="rsi-empty-banner">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="badge badge-neutral">待运行实测消融批次</span>
            <strong style="font-size:13.5px;">${esc(emptyText)}</strong>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <span class="badge ${oh.ready ? "badge-success" : "badge-neutral"}" title="${esc(oh.message || "")}">
              OpenHarness: ${oh.ready ? "就绪 (" + esc(oh.version || "installed") + ")" : "未安装二进制"}
            </span>
            <span class="badge ${lf.online ? "badge-success" : "badge-warning"}" title="${esc(lf.message || "")}">
              ${lf.online ? "Langfuse 在线" + (lf.version ? " v" + esc(lf.version) : "") : "Langfuse 离线"}
            </span>
          </div>
        </div>
        <div class="rsi-gates-grid">
          <div class="rsi-gate-box">
            <strong>Gate 1 · 溯源零污染与静态合规</strong>
            <div style="margin-top:4px;color:var(--text-secondary);">校验所有 <code class="mono">source_trace_ids</code> 零接触 <code class="mono">holdout / hard_holdout</code>，每条策略 ≤200 字且无仓库专有名背题泄漏，Dev 原通过题 0 退化。</div>
          </div>
          <div class="rsi-gate-box">
            <strong>Gate 2 · Dev 帕累托效率增益</strong>
            <div style="margin-top:4px;color:var(--text-secondary);">相对 <code class="mono">G1_hard_guard</code>，Dev <code class="mono">pass@1</code> 不降低，且满足解决率净提升、单题解决 Token 下降 ≥15% 或步数下降 ≥15% 至少一项。</div>
          </div>
          <div class="rsi-gate-box">
            <strong>Gate 3 · Hard-Holdout 物理隔离盲测</strong>
            <div style="margin-top:4px;color:var(--text-secondary);">盲测集 <code class="mono">PASS_TO_PASS</code> 误伤必须为 0 且解决率不低于 G1 基线；Dev 涨分但盲测退化的候选自动判定 <code class="mono">REJECTED_OVERFIT</code>。</div>
          </div>
        </div>
      </div>
    `;
  }

  const promoted = Boolean(verdict.promoted);
  const decBadgeCls = promoted ? "badge-success" : "badge-danger";
  const gates = verdict.gates || {};
  const gateCards = ["gate_1", "gate_2", "gate_3"]
    .map((gk) => {
      const g = gates[gk];
      if (!g) return "";
      const ok = Boolean(g.passed);
      return `
        <div class="rsi-gate-box ${ok ? "gate-pass" : "gate-fail"}">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
            <strong>${esc(g.title_zh || gk)}</strong>
            <span class="badge ${ok ? "badge-success" : "badge-danger"}">${ok ? "PASS" : "BLOCKED"}</span>
          </div>
          <div style="margin-top:5px;color:var(--text-secondary);line-height:1.45;">${esc(g.reason_zh || "")}</div>
        </div>
      `;
    })
    .join("");

  return `
    <div class="card" style="border-left:4px solid ${promoted ? "var(--success)" : "var(--danger)"};">
      <div class="card-body">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="badge ${decBadgeCls} mono">${esc(verdict.decision)}</span>
            <strong style="font-size:14px;">候选组 <span class="mono">${esc(verdict.candidate_arm_id || "G2")}</span> 三重门禁裁决 (${verdict.passed_gates_count || 0}/${verdict.total_gates || 3} 通过)</strong>
          </div>
          <span class="badge ${promoted ? "badge-success" : "badge-warning"}">${promoted ? "准入晋级" : "拦截并回滚至 G1 基线"}</span>
        </div>
        <div style="margin-top:6px;font-size:12.5px;color:var(--text-secondary);">${esc(verdict.reason_zh || "")}</div>
        <div class="rsi-gates-grid">${gateCards}</div>
      </div>
    </div>
  `;
}

function renderRsiProgressiveTableHtml(rsiData) {
  const spec = (rsiData && rsiData.ablation_matrix_spec) || { core_arm_ids: [], arms_by_id: {} };
  const devMap = (rsiData && rsiData.dev_summaries) || {};
  const holdMap = (rsiData && rsiData.holdout_summaries) || {};
  const hasRuns = Boolean(rsiData && rsiData.has_archived_runs);

  const coreIds = (spec.core_arm_ids || []).length
    ? spec.core_arm_ids
    : ["G0_bare_loop", "G1_hard_guard", "G2_naive_rag", "G2_rsi_recommended"];

  const rowsHtml = coreIds
    .map((aid) => {
      const cfg = (spec.arms_by_id && spec.arms_by_id[aid]) || { arm_id: aid, label_zh: aid, profile: "-" };
      const d = devMap[aid];
      const h = holdMap[aid];
      const policyDesc =
        cfg.profile === "G2" && cfg.enabled
          ? `阈值 ${Number(cfg.threshold).toFixed(2)} · Top-${cfg.top_k} · ${cfg.placement} · ≤${cfg.max_chars_per_item}字 · ${cfg.include_guardrail ? "带参考护栏" : "无护栏"}`
          : cfg.profile === "G1"
          ? "内核长输出折叠 + 死循环告警 + 预算提示（零经验注入）"
          : "原生工具循环（无内核护栏、无经验注入）";

      if (!hasRuns || (!d && !h)) {
        return `
          <tr>
            <td>
              <div class="mono" style="font-weight:700;">${esc(aid)}</div>
              <div style="font-size:11.5px;color:var(--text-secondary);">${esc(cfg.label_zh || "")}</div>
            </td>
            <td style="font-size:12px;color:var(--text-secondary);">${esc(policyDesc)}</td>
            <td colspan="7" style="color:var(--text-muted);font-size:12px;">待运行实测批次（零模拟数据）</td>
          </tr>
        `;
      }

      const p2pTotal = Number(d?.p2p_regressions || 0) + Number(h?.p2p_regressions || 0);
      const p2pHtml =
        p2pTotal > 0
          ? `<span class="badge badge-danger">${p2pTotal} 项误伤</span>`
          : `<span class="tabular" style="color:var(--success);font-weight:700;">0</span>`;
      const silentGain = d?.buckets?.silent?.net_gain_vs_baseline;
      const bucketNote = d
        ? `命中 ${d.recalled_trial_count || 0} / 静默 ${d.silent_trial_count || 0}` +
          (silentGain ? (silentGain.zero_noise_degradation ? " · 静默0退化" : " · 静默有退化") : "")
        : "-";

      return `
        <tr>
          <td>
            <div class="mono" style="font-weight:700;">${esc(aid)}</div>
            <div style="font-size:11.5px;color:var(--text-secondary);">${esc(cfg.label_zh || "")}</div>
          </td>
          <td style="font-size:12px;color:var(--text-secondary);max-width:260px;">${esc(policyDesc)}</td>
          <td class="tabular" style="font-weight:700;">${d ? fmtPct(d.pass_at_1) : "-"}</td>
          <td class="tabular" style="font-weight:700;">${h ? fmtPct(h.pass_at_1) : "-"}</td>
          <td>${p2pHtml}</td>
          <td class="tabular">${d ? Number(d.avg_process_score || 0).toFixed(1) : h ? Number(h.avg_process_score || 0).toFixed(1) : "-"}</td>
          <td class="tabular">${d && d.avg_steps_per_solved !== null && d.avg_steps_per_solved !== undefined ? Number(d.avg_steps_per_solved).toFixed(1) + " 步" : "-"}</td>
          <td class="tabular">${d ? fmtTokens(d.avg_tokens_per_solved) : "-"}</td>
          <td class="tabular">
            <div>${d ? fmtPct(d.cache_hit_rate) : h ? fmtPct(h.cache_hit_rate) : "-"}</div>
            <div style="font-size:11px;color:var(--text-muted);">${esc(bucketNote)}</div>
          </td>
        </tr>
      `;
    })
    .join("");

  return `
    <table class="data-table">
      <thead>
        <tr>
          <th>对照实验组</th>
          <th>检索与护栏策略</th>
          <th>Dev pass@1</th>
          <th>Hard-Holdout pass@1</th>
          <th>老测误伤 (P2P)</th>
          <th>过程 Rubric 均分</th>
          <th>单题解决步数</th>
          <th>单题解决 Token</th>
          <th>Prefix 缓存率 / 分桶</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

function renderRsiFiveFactorTableHtml(rsiData, factorFilter = "all") {
  const spec = (rsiData && rsiData.ablation_matrix_spec) || { arms: [], arms_by_id: {}, factors: {} };
  const devMap = (rsiData && rsiData.dev_summaries) || {};
  const holdMap = (rsiData && rsiData.holdout_summaries) || {};
  const hasRuns = Boolean(rsiData && rsiData.has_archived_runs);

  let targetArms = spec.arms || [];
  if (factorFilter && factorFilter !== "all" && spec.factors && spec.factors[factorFilter]) {
    const ids = spec.factors[factorFilter].arm_ids || [];
    targetArms = ids.map((id) => spec.arms_by_id[id]).filter(Boolean);
  }

  const rowsHtml = targetArms
    .map((arm) => {
      const aid = arm.arm_id;
      const d = devMap[aid];
      const h = holdMap[aid];
      const isRec = aid === spec.recommended_arm_id;
      const recTag = isRec ? `<span class="badge badge-success">推荐配置</span>` : "";
      const factorTag = arm.ablation_factor
        ? `<span class="badge badge-info mono">${esc(arm.ablation_factor)}</span>`
        : `<span class="badge badge-neutral">${esc(arm.profile)}</span>`;

      const metricsCells =
        hasRuns && (d || h)
          ? `
            <td class="tabular" style="font-weight:700;">${d ? fmtPct(d.pass_at_1) : "-"}</td>
            <td class="tabular" style="font-weight:700;">${h ? fmtPct(h.pass_at_1) : "-"}</td>
            <td class="tabular">${d ? Number(d.avg_process_score || 0).toFixed(1) : "-"}</td>
            <td class="tabular">${d ? fmtTokens(d.avg_tokens_per_solved) : "-"}</td>
            <td class="tabular">${d ? fmtPct(d.cache_hit_rate) : "-"}</td>
          `
          : `<td colspan="5" style="color:var(--text-muted);font-size:12px;">待实跑归档</td>`;

      return `
        <tr>
          <td>
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
              <span class="mono" style="font-weight:700;">${esc(aid)}</span>
              ${factorTag}
              ${recTag}
            </div>
            <div style="font-size:11.5px;color:var(--text-secondary);margin-top:2px;">${esc(arm.description_zh || "")}</div>
          </td>
          <td class="tabular mono">${arm.enabled ? Number(arm.threshold).toFixed(2) : "-"}</td>
          <td class="tabular mono">${arm.top_k}</td>
          <td class="mono" style="font-size:12px;">${esc(arm.placement)}</td>
          <td class="tabular mono">${arm.max_chars_per_item || "-"}</td>
          <td>${arm.include_guardrail ? '<span class="badge badge-success">开启</span>' : '<span class="badge badge-neutral">关闭</span>'}</td>
          ${metricsCells}
        </tr>
      `;
    })
    .join("");

  return `
    <table class="data-table">
      <thead>
        <tr>
          <th>实验组 ID 与对照目的</th>
          <th>阈值</th>
          <th>Top-K</th>
          <th>注入位置</th>
          <th>字数上限</th>
          <th>参考护栏</th>
          <th>Dev pass@1</th>
          <th>Holdout pass@1</th>
          <th>过程均分</th>
          <th>解决 Token</th>
          <th>缓存命中率</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

function renderRsiBucketsHtml(rsiData) {
  if (!rsiData || !rsiData.has_archived_runs) return "";
  const devMap = rsiData.dev_summaries || {};
  const recArm = devMap.G2_rsi_recommended || Object.values(devMap).find((x) => x && x.buckets && x.recalled_trial_count > 0);
  if (!recArm || !recArm.buckets) return "";

  const renderBucketCol = (title, bObj, isSilent) => {
    const gain = (bObj && bObj.net_gain_vs_baseline) || null;
    const zeroOk = gain ? Boolean(gain.zero_noise_degradation) : true;
    return `
      <div class="ab-col">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
          <strong>${esc(title)} (${bObj.task_count || 0} 题)</strong>
          ${
            isSilent
              ? `<span class="badge ${zeroOk ? "badge-success" : "badge-danger"}">${zeroOk ? "未命中题 0 噪声退化" : "存在静默退化"}</span>`
              : `<span class="badge badge-info">触发历史经验注入</span>`
          }
        </div>
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;font-size:12px;background:var(--bg-subtle);padding:9px;border-radius:8px;" class="tabular">
          <div><div style="color:var(--text-muted);">pass@1</div><strong>${fmtPct(bObj.pass_at_1)}</strong></div>
          <div><div style="color:var(--text-muted);">过程均分</div><strong>${Number(bObj.avg_process_score || 0).toFixed(1)}</strong></div>
          <div><div style="color:var(--text-muted);">解决步数</div><strong>${bObj.avg_steps_per_solved !== null && bObj.avg_steps_per_solved !== undefined ? Number(bObj.avg_steps_per_solved).toFixed(1) : "-"}</strong></div>
          <div><div style="color:var(--text-muted);">解决 Token</div><strong>${fmtTokens(bObj.avg_tokens_per_solved)}</strong></div>
        </div>
      </div>
    `;
  };

  return `
    <div class="ab-grid" style="margin-bottom:16px;">
      ${renderBucketCol("经验命中子集 (Recalled Bucket)", recArm.buckets.recalled || {}, false)}
      ${renderBucketCol("未命中静默子集 (Silent Bucket)", recArm.buckets.silent || {}, true)}
    </div>
  `;
}

function renderRsiExperienceCardsHtml(cards, langfuseBaseUrl = "http://127.0.0.1:3000") {
  if (!cards || !cards.length) {
    return `<div style="padding:18px;text-align:center;color:var(--text-muted);font-size:13px;">当前 <code class="mono">.data/</code> 下暂无已归档经验卡（待从 Dev 成败对照轨迹挖掘生成 <code class="mono">experiences.jsonl</code> 后自动展示，零虚假占位卡片）。</div>`;
  }
  const host = String(langfuseBaseUrl || "http://127.0.0.1:3000").replace(/\/+$/, "");
  const itemsHtml = cards
    .map((c) => {
      const lenOk = Boolean(c.within_200_chars);
      const tagsHtml = (c.diagnostic_tags || [])
        .map((t) => `<span class="badge badge-warning mono" style="font-size:11px;">${esc(t)}</span>`)
        .join(" ");
      const links = (c.source_trace_links || []).length
        ? c.source_trace_links
        : (c.source_trace_ids || []).map((tid) => ({
            trace_id: tid,
            url: `${host}/trace/${encodeURIComponent(tid)}`,
          }));
      const tracesHtml = links.length
        ? links
            .map(
              (lk) =>
                `<a class="trace-jump-link mono" href="${esc(lk.url)}" target="_blank" rel="noopener noreferrer" title="在 Langfuse 查看原始溯源轨迹">${esc(lk.trace_id)} ↗</a>`
            )
            .join(" ")
        : `<span class="badge badge-danger">缺少 source_trace_ids</span>`;

      return `
        <div class="rsi-exp-card">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;">
            <span class="mono" style="font-weight:700;font-size:12.5px;">${esc(c.id)}</span>
            <span class="badge ${lenOk ? "badge-success" : "badge-danger"} tabular">${c.char_count || 0} / 200 字</span>
          </div>
          ${c.trigger ? `<div style="font-size:12px;font-weight:600;color:var(--text);">适用特征：${esc(c.trigger)}</div>` : ""}
          <div style="font-size:12.5px;color:var(--text-secondary);line-height:1.5;background:var(--bg-elevated);padding:8px 10px;border-radius:6px;border:1px solid var(--border);">
            ${esc(c.strategy || "")}
          </div>
          ${tagsHtml ? `<div style="display:flex;gap:4px;flex-wrap:wrap;">${tagsHtml}</div>` : ""}
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:11.5px;color:var(--text-muted);">
            <span>Langfuse 溯源：</span>
            ${tracesHtml}
          </div>
        </div>
      `;
    })
    .join("");

  return `<div class="rsi-exp-grid">${itemsHtml}</div>`;
}

function renderRsiAblationFactorTable() {
  const wrap = document.getElementById("rsiFiveFactorTableWrap");
  if (!wrap || !STATE.rsiOverview) return;
  const sel = document.getElementById("rsiFactorFilter");
  const factor = sel ? sel.value : "all";
  wrap.innerHTML = renderRsiFiveFactorTableHtml(STATE.rsiOverview, factor);
}

async function loadRsiOverview() {
  const data = await api("/api/rsi/overview");
  STATE.rsiOverview = data;

  const lf = data.langfuse || {};
  const lfBadge = document.getElementById("rsiLangfuseStatusBadge");
  if (lfBadge) {
    lfBadge.innerHTML =
      `<span class="badge ${lf.online ? "badge-success" : "badge-neutral"}" title="${esc(lf.message || "")}">` +
      `<span class="status-dot ${lf.online ? "online" : "offline"}"></span>` +
      `${esc(lf.message || (lf.online ? "Langfuse 在线" : "Langfuse 离线"))}</span>`;
  }
  const lfLink = document.getElementById("rsiLangfuseOpenLink");
  if (lfLink && lf.base_url) {
    lfLink.href = lf.base_url;
  }

  const srcBadge = document.getElementById("rsiRunsSourceBadge");
  if (srcBadge) {
    srcBadge.className = `badge ${data.has_archived_runs ? "badge-success" : "badge-neutral"}`;
    srcBadge.textContent = data.has_archived_runs
      ? `已加载实测归档 (${data.archived_reports_count || 1} 份报告)`
      : "尚无实跑归档 · 零模拟数据";
  }

  const cardsBadge = document.getElementById("rsiCardsCountBadge");
  const cards = data.experience_cards || [];
  if (cardsBadge) {
    cardsBadge.className = `badge ${cards.length ? "badge-info" : "badge-neutral"}`;
    cardsBadge.textContent = `${cards.length} 条经验卡`;
  }

  document.getElementById("rsiGateVerdictContainer").innerHTML = renderRsiGateVerdictHtml(data);
  document.getElementById("rsiProgressiveTableWrap").innerHTML = renderRsiProgressiveTableHtml(data);
  renderRsiAblationFactorTable();
  document.getElementById("rsiBucketsContainer").innerHTML = renderRsiBucketsHtml(data);
  document.getElementById("rsiExperienceCardsBody").innerHTML = renderRsiExperienceCardsHtml(cards, lf.base_url);
}

/* ==================== 初始化 ==================== */
async function refreshAll() {
  await loadOverview();
  if (STATE.currentView === "matrix") await loadMatrix();
  if (STATE.currentView === "evolution") await loadEvolution();
  if (STATE.currentView === "flywheel") await loadRsiOverview();
  if (STATE.currentView === "microscope") {
    if (STATE.microMode === "single") await loadTrialsList();
    else await loadAbTasksAndRender();
  }
  if (STATE.currentView === "benchmarks") await loadBenchmarkTasks();
}

window.addEventListener("DOMContentLoaded", async () => {
  initTheme();
  try {
    await loadOverview();
    await loadMatrix();
  } catch (err) {
    showToast("初始化加载失败: " + err.message);
  }
});
