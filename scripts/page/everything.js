// ---- the top of the start page: one button that starts, one that stops, and on which PCs and graphics cards each model lies right now.
// "loaded" of "status --json" comes from scripts/cli/cli_loaded.py.

// what runs and can be stopped from here: every server but this web page
const startedHere = () => Object.keys(state.services).filter(n => (spec.servers[n] || {}).web !== false && runs(state.services[n]));

// what "Start all" starts: the cluster if the pool has a model that would load or waits to be asked for, else Qwen4 by its next step
function startPlan() {
  const models = state.pool.models, pool = !runs(state.services.pool) && (models.some(m => m.state === "loads with the server") || (models.length && state.pool.auto));
  if (pool) return { text: "Starts the cluster: " + models.filter(m => m.state !== "not loaded").map(m => m.name).join(", ") + (state.pool.pcs ? ", one model over all PCs" : "") + ".",
    act: () => run(cmd("start"), ["pool"]) };
  if (running() || pooled() || clusterOn()) return { text: "", act: null };
  const next = nextStep();
  return next.act && !next.off ? { text: next.text || "Starts Qwen4 on this PC.", act: () => nextStep().act() } : { text: next.text, act: null };
}

async function stopAll() {
  const names = startedHere();
  if (!confirm("Stop everything that runs (" + names.join(", ") + ")? Running answers are cut off.")) return;
  for (const name of names) if (!await run(cmd("stop"), [name], { sure: true })) return;
}

// one graphics card that holds a part of a model
function cardRow(p) {
  const held = p.mib ? (p.mib / 1024).toFixed(1) + " of " + Math.round(p.total / 1024) + " GB" : "";
  const what = [held, p.share === null ? "" : p.share + " % of the layers"].filter(Boolean).join(" · ");
  return el("div", { className: "holds" }, el("div", { className: "line" }, el("span", { className: "name", textContent: p.pc }), el("span", { textContent: short(p.card) || "card not named" }),
    el("span", { className: "dim", textContent: what })), p.share !== null ? meter(p.share) : p.mib ? meter(100 * p.mib / p.total) : null); // a split: all bars are layers
}

const short = card => (card || "").replace("NVIDIA ", "").replace("GeForce ", "");

function loadedModel(m) {
  const cards = m.parts.length, pcs = new Set(m.parts.map(p => p.pc)).size;
  const where = !cards ? (m.state === "loading" ? "No graphics card holds it yet" : "nvidia-smi names no card for it") : "On " + plural(cards, "graphics card") + (cards > 1 ? " at once" : "") + (pcs > 1 ? ", " + pcs + " PCs" : "");
  return el("div", { className: "device" }, el("div", { className: "line" }, el("span", { className: "name", textContent: m.name }), badge(m.state), el("span", { className: "dim", textContent: where })),
    ...m.parts.map(cardRow));
}

function paintEverything() {
  const names = startedHere(), plan = startPlan(), loaded = state.loaded || [];
  redraw($("everythingactions"), [names, plan.text, Boolean(plan.act)], () => [button("Start all", plan.act, "main", !plan.act, plan.text), button("Stop all", stopAll, "danger", !names.length)]);
  const outside = state.cluster.state !== "off" && !state.cluster.ours ? " A cluster that was started somewhere else is stopped there." : "";
  $("everythingnote").textContent = (plan.act ? plan.text : names.length ? "Running: " + names.map(n => n === "pool" ? "cluster" : n).join(", ") + "." : plan.text) + outside;
  redraw($("loaded"), loaded, () => loaded.length ? loaded.map(loadedModel) : dim("No model is loaded."));
}

// one model over several PCs ("cluster pcs"), set from the start page
function paintPcs() {
  const pcs = state.pool.pcs;
  $("pcsnow").textContent = pcs ? "One model over several PCs: files on " + pcs.files + (pcs.helpers.length ? ", helpers " + pcs.helpers.join(", ") : "") + "."
    : "Every model runs on one PC. Enter other PCs to spread one model over their cards.";
  $("pcsoff").hidden = !pcs;
  for (const b of $("pcsform").querySelectorAll("button")) b.disabled = busy;
}

$("pcsform").onsubmit = event => {
  event.preventDefault();
  const names = event.target.elements.pcs.value.trim().split(/[\s,]+/).filter(Boolean);
  if (names.length) run(cmd("pool pcs"), names);
};
$("pcsoff").onclick = () => run(cmd("pool pcs"), ["off"]);
