// The page talks to the Flask backend. If you open it from another server (for example VS Code Live Server),
// set API to the backend address, e.g. "http://127.0.0.1:5000".
const API = location.port === "5000" ? "" : "http://127.0.0.1:5000";
const $ = (id) => document.getElementById(id);

async function get(path) {
  const r = await fetch(API + path);
  if (!r.ok) throw new Error(path + " returned " + r.status);
  return r.json();
}

function fmt(x, d = 3) {
  if (typeof x === "boolean") return x ? "yes" : "no";
  if (typeof x !== "number") return String(x ?? "");
  if (x !== 0 && Math.abs(x) < 0.0005) return "<0.001";
  return Number(x.toFixed(d)).toString();
}

function renderModel(m) {
  const c = m.coefficients;
  const terms = m.predictors.map(p => ` ${c[p] >= 0 ? "+" : "-"} ${Math.abs(c[p]).toFixed(2)} x ${p}`).join("");
  equationText = $("equation").textContent = `Rate = ${c.const.toFixed(2)}${terms}`;
  updateMode();
  const pct = (x) => Math.round(x * 100) + "%";
  const cards = [
    [m.r2.toFixed(3), "R-squared", `The model accounts for about ${pct(m.r2)} of the differences in rates between states.`],
    [m.q2.toFixed(3), "Q-squared (leave-one-out)", `The same kind of measure, tested on states left out while fitting: about ${pct(m.q2)}.`],
    [m.rmse_loo.toFixed(1), "RMSE on unseen states", "The typical size of a miss for a left-out state. Smaller is better."],
    [m.rmse_baseline.toFixed(1), "RMSE of the baseline", "The typical miss if we only guessed the average rate."],
    [m.n, "Rows of data", "50 states and D.C."],
    [m.dropped.join(", ") || "none", "Dropped factor", "Left out because its link was not statistically significant (p >= 0.05)."],
  ];
  $("cards").innerHTML = cards.map(([v, l, h]) => `<div class="card"><b>${v}</b><span>${l}</span><p>${h}</p></div>`).join("");
}

function renderTable(title, t, keep) {
  if (keep) t = { columns: t.columns, rows: t.rows.filter(keep) };
  const head = "<tr>" + t.columns.map(h => `<th>${h || "Term"}</th>`).join("") + "</tr>";
  const body = t.rows.map(r => "<tr>" + r.map(v => `<td>${fmt(v)}</td>`).join("") + "</tr>").join("");
  return `<div class="tablewrap"><table><caption>${title}</caption>${head}${body}</table></div>`;
}

async function loadResults() {
  const wanted = [["coefficients_final", "Final model coefficients"], ["validation_summary", "Validation (leave-one-out)"],
                  ["sensitivity_Alaska", "Alaska: price increase and elasticity"], ["policy_all_states", "All 51 rows: predicted fall in the rate (elasticity 4%)"],
                  ["risk_gap_all_states", "Risk gap (our addition): the 8 rows with the largest avoidable predicted rate"],
                  ["risk_gap_benchmark_sensitivity", "Risk gap: does the benchmark choice matter?"],
                  ["uncertainty_Alaska", "Alaska: 95% interval of the fall in the rate (price rise only)"]];
  let html = "";
  for (const [name, title] of wanted) {
    const t = await get("/api/results/" + name);
    // the Alaska table has 33 rows; show a few price increases only (the full table is in the CSV and the paper)
    let keep = name === "sensitivity_Alaska" ? (r) => [0, 20, 50, 100].includes(r[1]) : null;
    if (name === "risk_gap_all_states") { let n = 0; keep = () => n++ < 8; }          // the table is sorted, largest first
    if (name === "uncertainty_Alaska") keep = (r) => [10, 20, 30, 50, 100].includes(r[0]);
    html += renderTable(title, t, keep);
  }
  $("tables").innerHTML = html;
  const figs = [["fig1_predicted_vs_actual.png", "Predicted versus actual rate"], ["fig3_risk_factor_ranking.png", "Standardized coefficients"],
                ["fig2_price_sensitivity.png", "Alaska: sensitivity to price and elasticity"], ["fig4_policy_all_states.png", "Predicted fall in the rate, all rows"],
                ["fig5_risk_gap.png", "Where the avoidable predicted rate comes from (our addition)"], ["fig6_uncertainty.png", "Uncertainty of the policy effect, Alaska (our addition)"]];
  $("figures").innerHTML = figs.map(([f, cap]) => `<figure><img src="${API}/figures/${f}" alt="${cap}"><figcaption>${cap}</figcaption></figure>`).join("");
}

const MODE_HELP = {
  policy: "If cigarettes became more expensive, how would the model's predicted rate change in a state?",
  predict: "What rate does the model predict for a state with these percentages?",
  gap: "How much lower would the predicted rate be if a state did as well as the benchmark, and which factor matters most?",
  scenario: "What if cigarette prices rise and fewer adults are overweight or inactive, all at once?",
};
let equationText = "";
const FORMULA = {
  policy: () => "Using Smoking_new = Smoking x (1 - (e/10) x (P/100)) in " + equationText,
  predict: () => "Using the formula " + equationText,
  gap: () => "Using avoidable = coefficient x max(0, value - benchmark), added over the three factors",
  scenario: () => "Using the price formula, the chosen cuts and " + equationText,
};
const mode = () => $("mode").value;
let stateRows = {};

function updateMode() {
  const m = mode();
  const show = { policyInputs: m === "policy" || m === "scenario", scenarioInputs: m === "scenario",
                 gapInputs: m === "gap", predictInputs: m === "predict" };
  // disabled fields are skipped by the browser's form check, so hidden inputs never block Calculate
  for (const [id, on] of Object.entries(show)) { $(id).hidden = !on; $(id).disabled = !on; }
  $("modeHelp").textContent = MODE_HELP[m];
  // odd pieces of the split are the names shown in pink
  $("formula").replaceChildren(...FORMULA[m]().split(/(Smoking_new = Smoking|Rate(?= =)|avoidable)/)
    .map((t, i) => i % 2 ? Object.assign(document.createElement("mark"), { textContent: t }) : t));
  hideResult();
}

function loadState() {
  // Picking a state fills the three percentages from the data (they are used in the "predict" mode).
  const row = stateRows[$("state").value];
  if (row) { $("smoking").value = row.Smoking; $("overweight").value = row.Overweight; $("inactive").value = row.Inactive; }
}

// The backend text is "Answer: / Calculation Steps: / Summary:", sometimes followed by WARNING lines.
function parseReport(text) {
  const lines = text.split("\n");
  const warnings = lines.filter(l => l.startsWith("WARNING"));
  const body = lines.filter(l => !l.startsWith("WARNING")).join("\n");
  const [, answer = "", steps = "", summary = ""] =
    body.match(/^Answer:\n([\s\S]*?)\nCalculation Steps:\n([\s\S]*?)\nSummary:\n([\s\S]*)$/) || [];
  const [headline = "", ...details] = answer.trim().split("\n").map(l => l.trim());
  return { headline, details: details.join("\n").replace(/ {3,}/g, "\n"), steps: steps.replace(/^ {2}/gm, "").trimEnd(),
           summary: summary.replace(/\s+/g, " ").trim(), warnings };
}

function add(parent, tag, text, className) {
  const el = parent.appendChild(document.createElement(tag));
  if (text) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function resultBox(className) {
  const box = $("result");
  box.replaceChildren(); box.className = className; box.hidden = false;
  return box;
}

function showError(title, message) {
  const box = resultBox("result error");
  add(box, "h2", title); add(box, "p", message);
}

// "Calculation Steps" as bullets: an indented line is a worked line under the step above it,
// and a lower-case line continues the step above (the backend wraps its long paragraphs)
function stepList(text) {
  const ul = document.createElement("ul"); ul.className = "steps";
  let li, sub;
  for (const raw of text.split("\n")) {
    const t = raw.trim();
    if (!t) continue;
    if (li && /^\s/.test(raw)) { sub = sub || li.appendChild(document.createElement("ul")); add(sub, "li", t); }
    else if (li && !sub && /^[a-z]/.test(t)) li.firstChild.textContent += " " + t;
    else { li = add(ul, "li", t); sub = null; }
  }
  return ul;
}

function showResult(j) {
  const r = parseReport(j.text), box = resultBox("result");
  if (!r.headline) { add(box, "div", j.text, "steps"); return; }   // unknown layout: show it as it is
  add(box, "p", "Answer:", "label");
  add(box, "h2", r.headline);
  add(box, "p", r.details, "small");
  r.warnings.forEach(w => add(box, "p", w, "warning"));
  add(box, "hr");
  add(box, "h3", "Calculation Steps:");
  box.appendChild(stepList(r.steps));
  add(box, "h3", "Summary:");
  add(box, "p", r.summary);
}

function hideResult() { $("result").hidden = true; }

async function calculate(event) {
  event.preventDefault();   // the browser has already checked the visible inputs
  const button = event.submitter;
  const body = { mode: mode(), state: $("state").value, price: $("price").value, elasticity: $("elasticity").value,
                 smoking: $("smoking").value, overweight: $("overweight").value, inactive: $("inactive").value,
                 overweight_cut: $("owcut").value, inactive_cut: $("incut").value,
                 quantile: $("quantile").value };
  // edited percentages no longer describe the state, so don't label the result with its name and actual rate
  const row = stateRows[body.state];
  if (body.mode === "predict" && row && [["smoking", "Smoking"], ["overweight", "Overweight"], ["inactive", "Inactive"]]
      .some(([id, f]) => Number(body[id]) !== row[f])) body.state = "";
  if (button) button.disabled = true;
  try {
    const r = await fetch(API + "/api/calculate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (r.ok) showResult(j); else showError("Check your inputs", j.error);
  } catch (e) { showError("Cannot reach the backend", "Start it with: python backend/app.py  (" + e.message + ")"); }
  if (button) button.disabled = false;
  $("result").scrollIntoView({ block: "nearest" });
}

function clearAll() {
  const m = mode();
  $("form").reset();
  $("mode").value = m;   // Clear keeps the chosen calculation
  updateMode();
  $("state").value = "Alaska"; loadState(); hideResult();
}

async function init() {
  try {
    const [health, model, st] = await Promise.all([get("/api/health"), get("/api/model"), get("/api/states")]);
    $("status").textContent = health.data_checks_passed ? "" : "Warning: a data check failed. Confirm that the correct data file is used.";
    $("status").classList.toggle("bad", !health.data_checks_passed);
    renderModel(model);
    $("state").innerHTML = st.states.map(s => `<option>${s}</option>`).join("");
    $("state").value = "Alaska";
    st.rows.forEach(r => { stateRows[r.State] = r; });
    loadState();
    for (const [id, f] of [["smoking", "Smoking"], ["overweight", "Overweight"], ["inactive", "Inactive"]]) {
      const [lo, hi] = st.observed_ranges[f];
      $(id + "Help").textContent = `In the data: ${lo}% to ${hi}%.`;
    }
    await loadResults();
  } catch (e) {
    $("status").textContent = "Cannot reach the backend. Start it with: python backend/app.py  (" + e.message + ")";
    $("status").classList.add("bad");
  }
}

$("mode").addEventListener("change", updateMode);
$("state").addEventListener("change", loadState);
$("form").addEventListener("input", hideResult);   // an old result must not sit under new inputs
$("form").addEventListener("submit", calculate);
$("clear").addEventListener("click", clearAll);
updateMode();
init();
