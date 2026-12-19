// FairCKD PWA: builds the form from GET /configs and calls POST /compare.
const API = location.origin;
const $ = (id) => document.getElementById(id);
let configs = [];

if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js");

function current() { return configs[+$("config").value]; }

function buildFields() {
  const c = current();
  $("attribute").innerHTML = c.attributes.map((a) => `<option>${a}</option>`).join("");
  $("fields").innerHTML = c.features.map((f) => f.binary
    ? `<label>${f.label}<select name="${f.name}"><option value="">not known</option><option value="0">No</option><option value="1">Yes</option></select></label>`
    : `<label>${f.label}<input name="${f.name}" type="number" step="any" min="${f.min}" max="${f.max}" placeholder="${f.median}" inputmode="decimal"></label>`
  ).join("");
}

function loadMedians() {
  for (const f of current().features) {
    const el = document.querySelector(`[name="${f.name}"]`);
    el.value = f.binary ? String(Math.round(f.median)) : f.median;
  }
}

function card(el, r, title) {
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const max = Math.max(...r.top_factors.map((t) => Math.abs(t.contribution_pp)), 1);
  el.innerHTML = `<h2>${title}</h2><div class="risk ${r.ckd ? "pos" : "neg"}">${pct(r.probability)}</div>
    <strong>${r.decision}</strong>
    <div class="kv"><span>Model</span><b>${r.model}</b><span>Decision threshold</span><b>${pct(r.threshold)}</b>
    <span>Patient group</span><b>${r.group ?? "not determined"}</b><span>Saved as prediction #</span><b>${r.prediction_id ?? "-"}</b></div>
    <h3 style="font-size:.9rem;margin:.4rem 0">Why? (SHAP, percentage points of risk)</h3>
    ${r.top_factors.map((t) => `<div class="bar"><span>${t.feature}</span>
      <i style="width:${(50 * Math.abs(t.contribution_pp) / max).toFixed(1)}%;background:${t.contribution_pp > 0 ? "#9F1D35" : "#0F766E"}"></i>
      <b>${t.contribution_pp > 0 ? "+" : ""}${t.contribution_pp.toFixed(1)}</b></div>`).join("")}`;
}

async function init() {
  try {
    configs = await (await fetch(`${API}/configs`)).json();
  } catch (e) {
    $("status").textContent = "API not reachable - start it with start.bat"; return;
  }
  $("config").innerHTML = configs.map((c, i) => `<option value="${i}">${c.dataset.toUpperCase()} - ${c.feature_set}</option>`).join("");
  const nh = configs.findIndex((c) => c.dataset === "nhanes");
  $("config").value = nh >= 0 ? nh : 0;
  buildFields(); loadMedians();
  $("config").onchange = () => { buildFields(); loadMedians(); };
  $("ex-healthy").onclick = loadMedians;
}

$("patient").onsubmit = async (ev) => {
  ev.preventDefault();
  const c = current(), values = {};
  for (const f of c.features) {
    const v = document.querySelector(`[name="${f.name}"]`).value;
    values[f.name] = v === "" ? null : +v;
  }
  const body = { dataset: c.dataset, feature_set: c.feature_set.split(" (")[0], attribute: $("attribute").value,
                 values, group: $("group").value || null, patient_id: $("pid").value || null };
  $("status").textContent = "Computing (the first request for a setting may take a minute to train the models)...";
  $("go").disabled = true;
  try {
    const r = await fetch(`${API}/compare`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    card($("unfair"), j.unfair, "Unfair model (no mitigation)");
    card($("fair"), j.fair, "Fair model (FairCKD)");
    $("results").hidden = false;
    $("status").textContent = j.unfair.ckd === j.fair.ckd ? "Both models agree."
      : "The two models DISAGREE for this patient: the fair model uses a group-specific threshold.";
  } catch (e) { $("status").textContent = "Error: " + e.message; }
  $("go").disabled = false;
};

init();
