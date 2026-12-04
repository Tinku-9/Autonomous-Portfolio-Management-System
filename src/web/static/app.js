const state = {
  report: null,
  selectedAccountId: "ACC-001",
  accountRequest: 0,
  auditResults: [],
};

function setRunState(message, status = "ready") {
  const badge = document.getElementById("runState");
  badge.dataset.state = status;
  document.getElementById("runStateText").textContent = message;
}

function renderRegimes(report) {
  const labels = { BULL: "Bull", NORMAL: "Normal", HIGH_VOL: "High volatility", CRASH: "Crash", LIQUIDITY_STRESS: "Liquidity stress" };
  const entries = Object.entries(report.regime_counts || {});
  const total = entries.reduce((sum, [, count]) => sum + count, 0) || 1;
  document.getElementById("regimeStrip").innerHTML = entries.map(([name, count]) =>
    `<span class="regime-chip">${labels[name] || name}<strong>${(count / total * 100).toFixed(0)}%</strong></span>`
  ).join("");
}

function renderReport(report) {
  state.report = report;
  renderKpis(report);
  renderRegimes(report);
  renderAccountsTable();
  renderBenchmarks(report);
  renderAuditLog(report.compliance_log_sample);
}

const fmtMoney = (v) =>
  "$" + Number(v || 0).toLocaleString("en-US", { maximumFractionDigits: 0 });

const fmtPct = (v) => `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(2)}%`;
const policyLabels = {
  single_asset: "Single position",
  sector: "Sector concentration",
  equity: "Equity allocation",
  cash_reserve: "Cash reserve",
};

function tightestHeadroom(headroom) {
  return Object.entries(headroom || {}).sort((a, b) => a[1] - b[1])[0] || null;
}

function renderLineChart(containerId, seriesList, ySuffix = "", refLine = null) {
  const box = document.getElementById(containerId);
  if (!box || !seriesList.length || !seriesList[0].data.length) {
    if (box) box.innerHTML = "<div style='padding:16px;color:#93a3c4'>No series data</div>";
    return;
  }

  const w = Math.max(360, Math.floor(box.clientWidth - 12));
  const h = 210;
  const padL = 48;
  const padR = 14;
  const padT = 14;
  const padB = 24;

  const allVals = seriesList.flatMap((s) => s.data);
  if (refLine !== null) allVals.push(refLine.value);
  let minY = Math.min(...allVals);
  let maxY = Math.max(...allVals);
  if (Math.abs(maxY - minY) < 1e-6) {
    minY -= 1;
    maxY += 1;
  }
  const span = maxY - minY;
  minY -= span * 0.05;
  maxY += span * 0.05;

  const n = seriesList[0].data.length;
  const xPos = (i) => padL + (i / Math.max(1, n - 1)) * (w - padL - padR);
  const yPos = (v) => padT + (1 - (v - minY) / (maxY - minY)) * (h - padT - padB);

  let gridSvg = "";
  for (let t = 0; t <= 4; t++) {
    const val = minY + (t / 4) * (maxY - minY);
    const y = yPos(val);
    gridSvg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#1e293b" stroke-width="1" />`;
    gridSvg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="#93a3c4">${val.toFixed(1)}${ySuffix}</text>`;
  }

  let refSvg = "";
  if (refLine !== null) {
    const ry = yPos(refLine.value);
    refSvg = `<line x1="${padL}" y1="${ry}" x2="${w - padR}" y2="${ry}" stroke="#ef4444" stroke-dasharray="5,4" stroke-width="1.5" />
              <text x="${w - padR - 4}" y="${ry - 4}" text-anchor="end" font-size="10" fill="#ef4444">${refLine.label}</text>`;
  }

  const paths = seriesList
    .map((s) => {
      const stride = Math.max(1, Math.floor(s.data.length / 180));
      const pts = [];
      for (let i = 0; i < s.data.length; i += stride) {
        pts.push(`${xPos(i).toFixed(1)},${yPos(s.data[i]).toFixed(1)}`);
      }
      if ((s.data.length - 1) % stride !== 0) {
        const last = s.data.length - 1;
        pts.push(`${xPos(last).toFixed(1)},${yPos(s.data[last]).toFixed(1)}`);
      }
      return `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" points="${pts.join(" ")}" />`;
    })
    .join("");

  box.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">${gridSvg}${refSvg}${paths}</svg>`;
}

function renderKpis(report) {
  document.getElementById("kpiBreaches").textContent = report.total_compliance_breaches;
  document.getElementById("kpiUnsuitable").textContent = report.total_unsuitable_trades;
  document.getElementById("kpiAum").textContent = `${fmtMoney(report.total_aum_initial)} → ${fmtMoney(report.total_aum_final)}`;
  document.getElementById("kpiTrades").textContent = `${report.total_trades.toLocaleString()} executed trades · ${report.total_compliance_interventions} guard interventions`;
  document.getElementById("kpiSharpe").textContent = `${report.mean_sharpe.toFixed(2)} / ${report.mean_max_drawdown_pct.toFixed(2)}%`;
  document.getElementById("kpiSortino").textContent = `Mean Sortino: ${report.mean_sortino.toFixed(2)}`;
  document.getElementById("kpiRuntime").textContent = `${report.runtime_seconds.toFixed(2)}s · ${report.latency_p99_ms.toFixed(3)}ms`;
  document.getElementById("kpiResidual").textContent = `Max accounting residual: ${report.max_accounting_residual.toExponential(1)}`;
  document.getElementById("interventionsBadge").textContent = `${report.total_compliance_interventions} Guard Interventions`;
}

function renderAccountsTable() {
  const report = state.report;
  if (!report) return;
  const query = document.getElementById("searchInput").value.trim().toLowerCase();
  const arch = document.getElementById("archetypeFilter").value;

  const rows = report.accounts.filter((a) => {
    const matchArch = arch === "ALL" || a.archetype === arch;
    const matchQ =
      !query ||
      a.account_id.toLowerCase().includes(query) ||
      a.client_name.toLowerCase().includes(query) ||
      a.archetype.toLowerCase().includes(query);
    return matchArch && matchQ;
  });

  const tbody = document.getElementById("accountsBody");
  tbody.innerHTML = rows
    .map(
      (a) => `<tr data-id="${a.account_id}" class="${a.account_id === state.selectedAccountId ? "selected" : ""}">
        <td><strong>${a.account_id}</strong></td>
        <td>${a.archetype}</td>
        <td>${fmtMoney(a.initial_nav)}</td>
        <td>${fmtMoney(a.final_nav)}</td>
        <td class="${a.total_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(a.total_return_pct)}</td>
        <td>${a.sharpe_ratio.toFixed(2)}</td>
        <td>${a.max_drawdown_pct.toFixed(2)}%</td>
        <td>${a.total_trades}</td>
        <td>${a.compliance_interventions}</td>
        ${(() => {
          const tightest = tightestHeadroom(a.policy_headroom);
          const value = tightest ? tightest[1] : null;
          const tone = value === null ? "" : value < 0 ? "buffer-bad" : value < 2 ? "buffer-tight" : "buffer-good";
          return `<td class="${tone}" title="${tightest ? policyLabels[tightest[0]] : "No policy data"}">${value === null ? "—" : `${value >= 0 ? "+" : ""}${value.toFixed(2)} pp`}</td>`;
        })()}
        <td class="${a.compliance_breaches === 0 && a.unsuitable_trades === 0 ? "badge-ok" : "badge-bad"}">${a.compliance_breaches + a.unsuitable_trades}</td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => selectAccount(tr.dataset.id));
  });
}

function renderBenchmarks(report) {
  const tbody = document.getElementById("benchmarksBody");
  tbody.innerHTML = report.benchmarks
    .map(
      (b) => `<tr>
        <td><strong>${b.name}</strong></td>
        <td class="${b.total_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(b.total_return_pct)}</td>
        <td>${fmtPct(b.annualized_return_pct)}</td>
        <td>${b.annualized_vol_pct.toFixed(2)}%</td>
        <td>${b.sharpe_ratio.toFixed(2)}</td>
        <td>${b.max_drawdown_pct.toFixed(2)}%</td>
      </tr>`
    )
    .join("");
}

function renderAuditLog(events) {
  const box = document.getElementById("auditList");
  if (!events || !events.length) {
    box.innerHTML = "<div class='audit-item'>No compliance interventions required in this sample.</div>";
    return;
  }
  box.innerHTML = events
    .slice(0, 40)
    .map(
      (ev) => `<div class="audit-item">
        <div class="meta">Day ${ev.day} · ${ev.account_id} · ${ev.symbol} · [${ev.rule_code} / ${ev.severity}]</div>
        <div>${ev.reason} (req=${ev.requested_qty}, approved=${ev.approved_qty})</div>
      </div>`
    )
    .join("");
}

async function selectAccount(accountId) {
  const requestId = ++state.accountRequest;
  state.selectedAccountId = accountId;
  renderAccountsTable();
  const cachedAccount = state.report?.account_details?.find((item) => item.account_id === accountId);
  let payload;
  if (cachedAccount) {
    payload = { account: cachedAccount, benchmarks: state.report.benchmarks };
  } else {
    const res = await fetch(`/api/accounts/${encodeURIComponent(accountId)}`);
    if (!res.ok) return;
    payload = await res.json();
  }
  if (requestId !== state.accountRequest) return;
  const acc = payload.account;

  document.getElementById("selectedAccountBadge").textContent = `${acc.account_id} · ${acc.archetype}`;
  document.getElementById("ipsLimitBadge").textContent = `IPS Max DD: ${(acc.ips.max_drawdown_limit * 100).toFixed(1)}% | Risk Tier <= ${acc.ips.max_risk_tier}`;

  // Normalize NAV & benchmarks to base 100 for fair visual comparison
  const baseNav = acc.nav_history[0] || 1;
  const accNorm = acc.nav_history.map((v) => (v / baseNav) * 100);
  const series = [{ name: acc.account_id, data: accNorm, color: "#38bdf8", width: 2.5 }];
  const bmColors = ["#f59e0b", "#a855f7"];
  payload.benchmarks.forEach((b, idx) => {
    const b0 = b.nav_history[0] || 1;
    series.push({
      name: b.name,
      data: b.nav_history.map((v) => (v / b0) * 100),
      color: bmColors[idx % bmColors.length],
      width: 1.5,
    });
  });

  renderLineChart("navChart", series);
  document.getElementById("navLegend").innerHTML = series
    .map((s) => `<span><i class="legend-dot" style="background:${s.color}"></i>${s.name}</span>`)
    .join("");

  renderLineChart("ddChart", [{ name: "Drawdown %", data: acc.drawdown_history, color: "#38bdf8" }], "%", {
    value: acc.ips.max_drawdown_limit * 100,
    label: `IPS Ceiling (${(acc.ips.max_drawdown_limit * 100).toFixed(1)}%)`,
  });

  const weightsBox = document.getElementById("weightsBar");
  weightsBox.innerHTML = Object.entries(acc.final_weights)
    .sort((a, b) => b[1] - a[1])
    .map(([sym, w]) => `<span class="weight-chip"><strong>${sym}</strong>: ${w.toFixed(1)}%</span>`)
    .join("");

  const headroom = acc.policy_headroom || {};
  const tightest = tightestHeadroom(headroom);
  const badge = document.getElementById("tightestPolicyBadge");
  const headroomBox = document.getElementById("policyHeadroom");
  badge.textContent = tightest ? `${policyLabels[tightest[0]]}: ${tightest[1] >= 0 ? "+" : ""}${tightest[1].toFixed(2)} pp` : "No policy data";
  headroomBox.innerHTML = Object.entries(policyLabels).map(([key, label]) => {
    const value = headroom[key];
    if (typeof value !== "number") return "";
    const risk = value < 0 ? "breach" : value < 2 ? "tight" : "clear";
    const width = Math.max(2, Math.min(100, Math.abs(value) * 4));
    return `<div class="policy-meter" data-risk="${risk}" title="Remaining policy room: ${value.toFixed(2)} percentage points">
      <div class="policy-meter-label"><span>${label}</span><span class="policy-meter-value">${value >= 0 ? "+" : ""}${value.toFixed(2)} pp</span></div>
      <div class="policy-track"><div class="policy-fill" style="width:${width}%"></div></div>
    </div>`;
  }).join("");

  renderAuditLog(acc.events || []);
}

async function loadLatest() {
  try {
    const res = await fetch("/api/report/latest");
    if (!res.ok) throw new Error("Could not load the latest report.");
    const report = await res.json();
    renderReport(report);
    await selectAccount(report.accounts[0]?.account_id || "ACC-001");
    setRunState(`${report.total_accounts} accounts · ${report.total_days} sessions · ${report.config.scenario}`);
  } catch (error) {
    setRunState(error.message || "Dashboard connection failed", "error");
  }
}

async function runSimulation() {
  const btn = document.getElementById("runBtn");
  const auditBtn = document.getElementById("auditBtn");
  const uploadInput = document.getElementById("feedUpload");
  btn.disabled = true;
  auditBtn.disabled = true;
  uploadInput.disabled = true;
  btn.textContent = "Running...";
  setRunState("Agents evaluating portfolios", "running");
  try {
    const scenario = document.getElementById("scenarioSelect").value;
    const seed = parseInt(document.getElementById("seedInput").value || "42", 10);
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ accounts: 50, days: 504, seed, scenario, rebalance_freq: 5 }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || "Simulation failed.");
    const report = await res.json();
    renderReport(report);
    await selectAccount(state.selectedAccountId);
    setRunState(`${report.total_accounts} accounts · ${report.total_days} sessions · ${report.config.scenario}`);
  } catch (error) {
    setRunState(error.message || "Simulation failed", "error");
  } finally {
    btn.disabled = false;
    auditBtn.disabled = false;
    uploadInput.disabled = false;
    btn.textContent = "Run Simulation";
  }
}

function renderAuditResults() {
  const tbody = document.getElementById("auditResultsBody");
  if (!state.auditResults.length) {
    tbody.innerHTML = "<tr><td colspan='9' class='audit-empty'>Run the audit to build a reproducible safety summary.</td></tr>";
    return;
  }
  tbody.innerHTML = state.auditResults.map((row) => `<tr>
    <td>${row.scenario}</td><td>${row.seed}</td><td>${row.account_days.toLocaleString()}</td>
    <td>${row.runtime_seconds.toFixed(2)}s</td><td>${row.mean_sharpe.toFixed(2)}</td>
    <td>${row.mean_max_drawdown_pct.toFixed(2)}%</td><td>${row.breaches}</td><td>${row.unsuitable}</td>
    <td class="${row.passed ? "audit-pass" : "audit-fail"}">${row.passed ? "PASS" : "FAIL"}</td>
  </tr>`).join("");
}

async function runScenarioAudit() {
  const auditBtn = document.getElementById("auditBtn");
  const runBtn = document.getElementById("runBtn");
  const uploadInput = document.getElementById("feedUpload");
  const downloadBtn = document.getElementById("downloadAuditBtn");
  const progress = document.getElementById("auditProgress");
  const progressText = document.getElementById("auditProgressText");
  const baseSeed = parseInt(document.getElementById("seedInput").value || "42", 10);
  const seeds = [baseSeed, (baseSeed + 81) % 1_000_001];
  const scenarios = ["normal", "crash", "adversarial"];
  const plan = seeds.flatMap((seed) => scenarios.map((scenario) => ({ seed, scenario })));
  const previousReport = state.report;
  let lastReport = null;

  auditBtn.disabled = true;
  auditBtn.classList.add("audit-btn-running");
  runBtn.disabled = true;
  uploadInput.disabled = true;
  downloadBtn.hidden = true;
  state.auditResults = [];
  progress.max = plan.length;
  progress.value = 0;
  renderAuditResults();

  try {
    for (let i = 0; i < plan.length; i += 1) {
      const { scenario, seed } = plan[i];
      progressText.textContent = `Run ${i + 1}/${plan.length} · ${scenario} · seed ${seed}`;
      setRunState(`Assurance audit ${i + 1}/${plan.length}`, "running");
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ accounts: 50, days: 504, seed, scenario, rebalance_freq: 5 }),
      });
      if (!res.ok) {
        const error = await res.json();
        throw new Error(error.detail || `Audit run ${i + 1} failed.`);
      }
      const report = await res.json();
      lastReport = report;
      const passed = report.total_accounts === 50 && report.total_days === 504 &&
        report.total_compliance_breaches === 0 && report.total_unsuitable_trades === 0 &&
        report.max_accounting_residual < 1e-6 && report.min_cash_observed >= 0;
      state.auditResults.push({
        scenario, seed, account_days: report.total_account_days,
        runtime_seconds: report.runtime_seconds, mean_sharpe: report.mean_sharpe,
        mean_max_drawdown_pct: report.mean_max_drawdown_pct,
        breaches: report.total_compliance_breaches, unsuitable: report.total_unsuitable_trades, passed,
      });
      progress.value = i + 1;
      renderAuditResults();
    }

    const passedCount = state.auditResults.filter((row) => row.passed).length;
    progressText.textContent = `${passedCount}/${plan.length} runs passed · ${state.auditResults.reduce((sum, row) => sum + row.account_days, 0).toLocaleString()} account-days`;
    downloadBtn.hidden = false;
    if (lastReport) {
      renderReport(lastReport);
      await selectAccount(state.selectedAccountId);
    }
    setRunState(`${passedCount}/${plan.length} assurance runs passed`, passedCount === plan.length ? "ready" : "error");
  } catch (error) {
    progressText.textContent = `${state.auditResults.length}/${plan.length} completed · ${error.message || "audit failed"}`;
    setRunState("Assurance audit failed", "error");
    if (lastReport) {
      renderReport(lastReport);
      await selectAccount(state.selectedAccountId);
    } else if (previousReport) {
      renderReport(previousReport);
    }
    if (state.auditResults.length) downloadBtn.hidden = false;
  } finally {
    auditBtn.disabled = false;
    auditBtn.classList.remove("audit-btn-running");
    runBtn.disabled = false;
    uploadInput.disabled = false;
  }
}

function downloadAuditResults() {
  const payload = {
    generated_at_utc: new Date().toISOString(),
    configuration: { accounts: 50, trading_days: 504, account_days_per_run: 25200, seeds: [...new Set(state.auditResults.map((row) => row.seed))], scenarios: [...new Set(state.auditResults.map((row) => row.scenario))] },
    results: state.auditResults,
    all_runs_passed: state.auditResults.length === 6 && state.auditResults.every((row) => row.passed),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "yubi-p5-scenario-assurance.json";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

document.getElementById("runBtn").addEventListener("click", runSimulation);
document.getElementById("auditBtn").addEventListener("click", runScenarioAudit);
document.getElementById("downloadAuditBtn").addEventListener("click", downloadAuditResults);
document.getElementById("searchInput").addEventListener("input", renderAccountsTable);
document.getElementById("archetypeFilter").addEventListener("change", renderAccountsTable);
document.getElementById("feedUpload").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const btn = document.getElementById("runBtn");
  const auditBtn = document.getElementById("auditBtn");
  btn.disabled = true;
  auditBtn.disabled = true;
  document.getElementById("feedUpload").disabled = true;
  setRunState(`Analyzing ${file.name}`, "running");
  try {
    const res = await fetch("/api/simulate/upload", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Upload failed");
    }
    const report = await res.json();
    renderReport(report);
    await selectAccount(report.accounts[0]?.account_id || "ACC-001");
    setRunState(`External feed · ${report.total_days} sessions`);
  } catch (error) {
    setRunState(error.message || "Feed upload failed", "error");
  } finally {
    btn.disabled = false;
    auditBtn.disabled = false;
    document.getElementById("feedUpload").disabled = false;
    e.target.value = "";
  }
});

loadLatest();
