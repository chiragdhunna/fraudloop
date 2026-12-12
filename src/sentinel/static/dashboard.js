"use strict";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US");
const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const timeUtc = new Intl.DateTimeFormat("en-GB", {
  hour: "2-digit", minute: "2-digit", timeZone: "UTC", hourCycle: "h23",
});
const eventDate = new Intl.DateTimeFormat("en-GB", {
  day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC",
});
const count = (value) => value == null ? "—" : number.format(value);
const percent = (value, places = 1) => value == null ? "—" : (100 * value).toFixed(places) + "%";
const decimal = (value, places = 3) => value == null ? "—" : value.toFixed(places);
const set = (id, value) => { byId(id).textContent = value; };
const pages = { overview: "Overview", transactions: "Transactions", models: "Model registry", drift: "Drift & feedback" };
const featureLabels = {
  log_amount: "Transaction amount", transactions_1h: "1-hour velocity",
  log_spend_24h: "24-hour spend", log_account_age: "Account age", log_device_age: "Device age",
  log_distance: "Travel distance", merchant_risk: "Merchant risk", cross_border: "Cross-border",
  card_present: "Card present",
};
const gateLabels = {
  minimum_holdout_recall: "Minimum holdout recall",
  holdout_review_capacity: "Holdout review capacity",
  recall_non_regression: "Recall vs. incumbent",
  average_precision_non_regression: "Average precision vs. incumbent",
  policy_cost_non_regression: "Policy cost vs. incumbent",
};
const triggerLabels = { feature_drift: "Feature drift", manual: "Manual", bootstrap: "Bootstrap" };
let state = null;
let loading = false;
let trafficGeometry = null;

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function pill(label, tone = "idle") {
  const node = element("span", label, "pill");
  node.dataset.tone = tone;
  return node;
}

function badge(id, label, tone) {
  const node = byId(id);
  node.dataset.tone = tone;
  if (id === "service-status") node.replaceChildren(element("i"), document.createTextNode(label));
  else node.textContent = label;
}

function nav() {
  const hash = location.hash.slice(1);
  if (hash === "main") return;
  const page = Object.hasOwn(pages, hash) ? hash : "overview";
  for (const node of document.querySelectorAll("[data-page]")) node.hidden = node.id !== page;
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  set("crumb", pages[page]);
  requestAnimationFrame(renderCharts);
}

function writeTable(bodyId, rows, columnCount, message) {
  const target = byId(bodyId);
  if (!rows.length) {
    const cell = element("td", message, "empty");
    cell.colSpan = columnCount;
    const row = element("tr");
    row.append(cell);
    target.replaceChildren(row);
    return;
  }
  target.replaceChildren(...rows.map((cells) => {
    const row = element("tr");
    for (const value of cells) {
      const cell = element("td");
      cell.append(value);
      row.append(cell);
    }
    return row;
  }));
}

function decisionCells(row, includeModel) {
  const cells = [
    element("span", row.event_id, "mono"),
    eventDate.format(new Date(row.event_time)) + " UTC",
    usd.format(row.amount_usd),
    element("span", decimal(row.risk_score, 4), "mono"),
    row.action === "review" ? pill("Review", "warn") : pill("Approve", "good"),
    row.is_fraud === null ? "Pending" : row.is_fraud ? pill("Fraud", "warn") : "Legitimate",
  ];
  if (includeModel) cells.push(element("span", row.model_version, "mono"));
  return cells;
}

function renderTransactions() {
  const decisions = state?.recent ?? [];
  const filter = byId("decision-filter").value;
  const filtered = decisions.filter((row) => filter === "all" || filter === row.action);
  writeTable("overview-decisions", decisions.slice(0, 5).map((row) => decisionCells(row, false)), 6,
    "Score a sample to see the first decision.");
  writeTable("full-decisions", filtered.map((row) => decisionCells(row, true)), 7,
    "No recent decisions match this view.");
}

function pairs(id, values) {
  byId(id).replaceChildren(...values.map(([term, detail]) => {
    const row = element("div");
    row.append(element("dt", term), element("dd", detail));
    return row;
  }));
}

function renderModels() {
  const model = state.model;
  const report = model?.report;
  const evaluation = report?.holdout;
  const passed = Object.values(report?.gates ?? {}).filter(Boolean).length;
  set("champion-version", model?.version ?? "Awaiting a model");
  badge("champion-status", model ? "Active" : "Pending", model ? "good" : "idle");
  set("champion-ap", decimal(evaluation?.average_precision));
  set("champion-threshold", decimal(report?.policy.threshold, 4));
  set("champion-gates", report ? passed + " / " + Object.keys(report.gates).length + " passed" : "—");
  set("run-evidence", report ? model.version + " · " + count(evaluation.rows) + " holdout events" : "Awaiting a training run");
  const gateRows = Object.entries(report?.gates ?? {}).map(([name, status]) => {
    const row = element("li");
    row.append(element("span", gateLabels[name] ?? name), pill(status ? "Pass" : "Fail", status ? "good" : "warn"));
    return row;
  });
  byId("gate-list").replaceChildren(...gateRows);
  pairs("split-facts", report ? [
    ["Train / validation / holdout", ["train", "validation", "holdout"].map((key) => count(report.partitions[key].rows)).join(" / ")],
    ["Holdout logistic AP", decimal(report.linear_baseline.average_precision)],
    ["Holdout precision", percent(evaluation.precision)],
  ] : []);

  const change = state.transition;
  set("activation", change ? "Last activation · " + change.action + " · " + change.version : "Awaiting activation");
  const runs = state.history.map((run) => [
    element("span", run.version, "mono"), triggerLabels[run.trigger] ?? run.trigger,
    pill(run.outcome === "promoted" ? "Promoted" : "Rejected", run.outcome === "promoted" ? "good" : "warn"),
    percent(run.recall), decimal(run.average_precision),
    Object.values(run.gates).filter(Boolean).length + " / " + Object.keys(run.gates).length,
  ]);
  writeTable("run-history", runs, 6, "No evaluations have been registered.");
}

function driftRows(id, drift, emptyText) {
  const target = byId(id);
  if (!drift?.features.length) {
    target.replaceChildren(element("li", emptyText, "empty"));
    return;
  }
  const max = Math.max(drift.threshold * 1.45, ...drift.features.map((row) => row.psi));
  target.replaceChildren(...drift.features.map((feature) => {
    const row = element("li");
    const label = featureLabels[feature.feature] ?? feature.feature;
    const meter = element("meter");
    meter.min = 0;
    meter.max = max;
    meter.low = drift.threshold;
    meter.high = max;
    meter.optimum = 0;
    meter.value = feature.psi;
    meter.setAttribute("aria-label", label + " population stability index");
    row.append(element("span", label), meter, element("output", decimal(feature.psi)));
    return row;
  }));
}

function renderDrift() {
  const window = state.window;
  const drift = state.drift;
  const retraining = state.retraining;
  set("drift-state", { stable: "Stable", shift: "Shift detected", collecting: "Collecting" }[drift.status]);
  set("drift-samples", count(drift.rows) + " recent feature vectors");
  set("drift-limit", "PSI ≥ " + decimal(drift.threshold, 2));
  set("mature-labels", count(retraining.new_mature_labels));
  set("mature-minimum", count(retraining.minimum_new_labels) + " required · " + retraining.minimum_age_hours + "h maturity");
  set("observed-recall", percent(window.feedback.recall));
  set("observed-support", count(window.feedback.true_positives) + " of " + count(window.feedback.fraud) + " labeled fraud cases flagged");
  set("label-coverage", percent(window.scored ? window.labeled / window.scored : null));
  set("label-detail", count(window.labeled) + " of " + count(window.scored) + " recent decisions labeled");
  driftRows("drift-features", drift, "Collecting the minimum number of recent feature vectors.");
  driftRows("previous-drift", state.last_retraining?.drift, "No feedback training run has been evaluated.");
  if (state.last_retraining) {
    set("previous-drift-subtitle", state.last_retraining.version + " · " +
      count(state.last_retraining.new_mature_labels) + " new mature labels");
  }
}

function render() {
  const { window, model, api_latency: latency } = state;
  const evaluation = model?.report.holdout;
  const status = {
    ready: ["Scoring ready", "good"], degraded: ["Model unavailable", "warn"],
    awaiting_model: ["Awaiting model", "warn"],
  }[state.health];
  badge("service-status", ...status);
  set("kpi-scored", count(window.scored));
  set("kpi-window", "Latest " + count(window.capacity) + " decisions");
  set("kpi-review", percent(window.scored ? window.reviewed / window.scored : null, 2));
  set("kpi-reviewed", count(window.reviewed) + " flagged for review");
  set("kpi-recall", percent(evaluation?.recall));
  set("kpi-recall-detail", evaluation
    ? evaluation.true_positives + " of " + evaluation.fraud + " holdout fraud cases"
    : "Champion evaluation cohort");
  set("kpi-latency", latency.p95_ms == null ? "—" : decimal(latency.p95_ms, 1) + " ms");
  set("kpi-latency-detail", latency.requests
    ? "p95 · " + count(latency.requests) + " recent API requests" : "p95 · awaiting API traffic");
  set("updated-at", "Updated " + timeUtc.format(new Date(state.as_of)) + " UTC");
  renderTransactions();
  renderModels();
  renderDrift();
  renderCharts();
}

async function refresh() {
  if (loading) return;
  loading = true;
  byId("refresh").disabled = true;
  try {
    const response = await fetch("/v1/operations", { cache: "no-store" });
    if (!response.ok) throw new Error("HTTP " + response.status);
    state = await response.json();
    render();
    byId("fetch-error").hidden = true;
  } catch {
    badge("service-status", "Connection interrupted", "warn");
    set("fetch-error", state ? "Refresh failed. Showing the last retrieved data." : "Operations data is unavailable.");
    byId("fetch-error").hidden = false;
  } finally {
    loading = false;
    byId("refresh").disabled = false;
  }
}

function chart(id) {
  const canvas = byId(id);
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return null;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = "11px Cascadia Code, Consolas, monospace";
  ctx.fillStyle = "#9aaa9f";
  return { ctx, width, height, left: 42, top: 13, right: width - 10, bottom: height - 26 };
}

function chartEmpty(frame, label) {
  frame.ctx.textAlign = "center";
  frame.ctx.fillText(label, frame.width / 2, frame.height / 2);
}

function grid(frame, yValues, formatter) {
  const { ctx, left, right } = frame;
  ctx.textAlign = "right";
  for (const [value, y] of yValues) {
    ctx.strokeStyle = "#2b3930";
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillText(formatter(value), left - 7, y + 4);
  }
  ctx.setLineDash([]);
}

function line(ctx, points, color, width = 2) {
  ctx.beginPath();
  points.forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineJoin = "round";
  ctx.stroke();
}

function drawTraffic() {
  const frame = chart("traffic-chart");
  if (!frame) return;
  const traffic = state?.traffic ?? [];
  trafficGeometry = null;
  if (!traffic.length) {
    chartEmpty(frame, "Awaiting transaction activity");
    return;
  }
  const { ctx, left, right, top, bottom } = frame;
  const maximum = Math.max(20, Math.ceil(Math.max(...traffic.map((point) => point.scored)) / 40) * 40);
  const x = (index) => left + (right - left) * index / (traffic.length - 1);
  const y = (value) => bottom - (bottom - top) * value / maximum;
  grid(frame, [0, 1, 2, 3, 4].map((step) => [maximum * step / 4, y(maximum * step / 4)]), count);
  const values = traffic.map((point, index) => [x(index), y(point.scored)]);
  const fill = ctx.createLinearGradient(0, top, 0, bottom);
  fill.addColorStop(0, "#7cdda959");
  fill.addColorStop(1, "#7cdda905");
  ctx.beginPath();
  ctx.moveTo(left, bottom);
  for (const [px, py] of values) ctx.lineTo(px, py);
  ctx.lineTo(right, bottom);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  line(ctx, values, "#9cebb6", 2.4);
  line(ctx, traffic.map((point, index) => [x(index), y(point.reviewed)]), "#e4b56d", 1.4);
  const display = frame.width < 420 ? [0, 8, 16, 23] : [0, 4, 8, 12, 16, 20, 23];
  ctx.fillStyle = "#9aaa9f";
  display.forEach((index) => {
    ctx.textAlign = index === 23 ? "right" : index === 0 ? "left" : "center";
    ctx.fillText(timeUtc.format(new Date(traffic[index].hour)), x(index), bottom + 20);
  });
  trafficGeometry = { left, right, x };
}

function drawPrecisionRecall() {
  const frame = chart("pr-chart");
  if (!frame) return;
  const curve = state?.model?.report.precision_recall;
  if (!curve) {
    chartEmpty(frame, "Awaiting model evaluation");
    return;
  }
  const { ctx, left, right, top, bottom } = frame;
  const x = (recall) => left + (right - left) * recall;
  const y = (precision) => bottom - (bottom - top) * precision;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  grid(frame, ticks.map((value) => [value, y(value)]), (value) => percent(value, 0));
  line(ctx, curve.baseline.map(([recall, precision]) => [x(recall), y(precision)]), "#8daba7", 1.6);
  line(ctx, curve.candidate.map(([recall, precision]) => [x(recall), y(precision)]), "#9cebb6", 2.4);
  ticks.forEach((tick) => {
    ctx.textAlign = tick === 1 ? "right" : tick === 0 ? "left" : "center";
    ctx.fillText(percent(tick, 0), x(tick), bottom + 20);
  });
}

function renderCharts() {
  drawTraffic();
  drawPrecisionRecall();
}

const dialogue = byId("sample-dialog");
const form = byId("sample-form");
const output = byId("sample-result");
const scenarios = {
  routine: {
    amount_usd: 41.30, transactions_1h: 1, spend_24h_usd: 101.50, account_age_days: 510,
    device_age_days: 230, distance_km: 8, merchant_risk: 0.16, cross_border: false, card_present: true,
  },
  burst: {
    amount_usd: 7.40, transactions_1h: 17, spend_24h_usd: 98.10, account_age_days: 400,
    device_age_days: 1, distance_km: 63, merchant_risk: 0.91, cross_border: false, card_present: false,
  },
  takeover: {
    amount_usd: 849.90, transactions_1h: 3, spend_24h_usd: 62.62, account_age_days: 320,
    device_age_days: 1, distance_km: 4201, merchant_risk: 0.87, cross_border: true, card_present: false,
  },
};

document.querySelectorAll("[data-open-sample]").forEach((button) => {
  button.addEventListener("click", () => {
    output.hidden = true;
    dialogue.showModal();
  });
});
byId("close-sample").addEventListener("click", () => dialogue.close());
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = byId("submit-sample");
  submit.disabled = true;
  output.hidden = true;
  try {
    const headers = { "Content-Type": "application/json" };
    const token = form.elements.token.value;
    if (token) headers.Authorization = "Bearer " + token;
    const inputs = scenarios[form.elements.scenario.value];
    const response = await fetch("/v1/score", {
      method: "POST", headers,
      body: JSON.stringify({
        ...inputs, event_id: "sample-" + crypto.randomUUID().slice(0, 12),
        event_time: new Date().toISOString(),
      }),
    });
    const decision = await response.json();
    if (!response.ok) {
      if (response.status === 401) byId("token-field").hidden = false;
      throw new Error(typeof decision.detail === "string" ? decision.detail : "Scoring request failed.");
    }
    output.replaceChildren(
      pill(decision.action === "review" ? "Review" : "Approve", decision.action === "review" ? "warn" : "good"),
      element("strong", "Risk score " + decimal(decision.risk_score, 4)),
      element("small", decision.model_version + " · flagging threshold " + decimal(decision.threshold, 4)),
    );
    refresh();
  } catch (error) {
    output.textContent = error.message;
  } finally {
    output.hidden = false;
    submit.disabled = false;
  }
});

byId("traffic-chart").addEventListener("pointermove", (event) => {
  if (!trafficGeometry) return;
  const { left, right, x } = trafficGeometry;
  const rect = event.currentTarget.getBoundingClientRect();
  const pointer = event.clientX - rect.left;
  const index = Math.max(0, Math.min(23, Math.round((pointer - left) * 23 / (right - left))));
  const point = state.traffic[index];
  const tip = byId("traffic-tooltip");
  tip.textContent = timeUtc.format(new Date(point.hour)) + " · " + count(point.scored) +
    " scored · " + count(point.reviewed) + " flagged";
  tip.hidden = false;
  tip.style.top = "3px";
  tip.style.left = Math.max(0, Math.min(x(index), rect.width - tip.offsetWidth)) + "px";
});
byId("traffic-chart").addEventListener("pointerleave", () => { byId("traffic-tooltip").hidden = true; });
byId("decision-filter").addEventListener("change", renderTransactions);
byId("refresh").addEventListener("click", refresh);
window.addEventListener("hashchange", nav);
const resize = new ResizeObserver(renderCharts);
for (const container of document.querySelectorAll(".canvas-wrap")) resize.observe(container);

nav();
refresh();
setInterval(refresh, 20_000);
