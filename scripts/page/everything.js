// ---- the top of the start page: one button that starts, one that stops, and on which PCs and graphics cards each model lies right now, and how fast it is.
// "loaded" of "status --json" comes from scripts/cli/cli_loaded.py.

// what runs and can be stopped from here: every server but this web page
const startedHere = () => Object.keys(state.services).filter(n => (spec.servers[n] || {}).web !== false && runs(state.services[n]));

// a pool that this tool did not start (a systemd service, say): it runs, so nothing here has to start it
const poolElsewhere = () => clusterOn() && !state.cluster.ours && state.cluster.kind === "pool";

// what "Start all" starts: the cluster if the pool has a model that would load or waits to be asked for, else Qwen4 by its next step
function startPlan() {
  const models = state.pool.models, pool = !poolElsewhere() && !runs(state.services.pool) && (models.some(m => m.state === "loads with the server") || (models.length && state.pool.auto));
  if (pool) return { text: "Starts the cluster: " + models.filter(m => m.state !== "not loaded").map(m => m.name).join(", ") + (state.pool.pcs ? ", one model over all PCs" : "") + ".",
    act: () => run(cmd("start"), ["pool"]) };
  if (running() || pooled() || clusterOn()) return { text: "", act: null };
  const next = nextStep();
  return next.act && !next.off ? { text: next.text || "Starts Qwen4 on this PC.", act: () => nextStep().act() } : { text: next.text, act: null };
}

async function stopAll() {
  const names = startedHere();
  if (!confirm("Stop everything that runs (" + names.map(shown).join(", ") + ")? Running answers are cut off.")) return;
  const left = [];  // one that does not stop must not keep the others running
  for (const name of names) if (!await run(cmd("stop"), [name], { sure: true })) left.push(shown(name) + ": " + output.text.trim().split("\n").pop().replace(/^bun-engine: /, ""));
  if (left.length) tell("Not stopped. " + left.join(" "), true);
}

const short = card => (card || "").replace("NVIDIA ", "").replace("GeForce ", "");
const held = p => p.mib ? (p.mib / 1024).toFixed(1) + " of " + Math.round(p.total / 1024) + " GB" : "";

// the cards that hold a model. Divided over several ("cluster pcs"): one bar in as many parts, as large as each card's share of the layers
function cardsOf(parts) {
  if (parts.length > 1 && parts.every(p => p.share !== null)) {
    const colors = i => "part" + (i % 4 + 1);
    return [el("div", { className: "split", aria: { role: "img", label: "Share of the layers: " + parts.map(p => p.pc + " " + p.share + " %").join(", ") } }, ...parts.map((p, i) => {
      const part = el("i", { className: colors(i), title: p.pc + ": " + p.share + " %" });
      part.style.flex = p.share + " 1 0";
      return part;
    })), el("div", { className: "legend" }, ...parts.map((p, i) => el("span", {}, el("i", { className: colors(i) }), el("b", { textContent: p.pc }), [short(p.card) || "card not named", p.share + " %", held(p)].filter(Boolean).join(", "))))];
  }
  return parts.map(p => el("div", { className: "holds" }, el("div", { className: "line" }, el("span", { className: "name", textContent: p.pc }), el("span", { textContent: short(p.card) || "card not named" }),
    el("span", { className: "dim", textContent: [held(p), p.share === null ? "" : p.share + " % of the layers"].filter(Boolean).join(", ") })), p.mib ? meter(100 * p.mib / p.total) : p.share !== null ? meter(p.share) : null));
}

// one model: where it lies, and, if the cluster knows it, how fast it reads and writes
function loadedModel(m, device) {
  const cards = m.parts.length, pcs = new Set(m.parts.map(p => p.pc)).size;
  const where = !cards ? (m.state === "loading" ? "No graphics card holds it yet" : "nvidia-smi names no card for it") : "On " + plural(cards, "graphics card") + (cards > 1 ? " at once" : "") + (pcs > 1 ? ", " + pcs + " PCs" : "");
  return el("div", { className: "device" }, el("div", { className: "line" }, el("span", { className: "name", textContent: m.name }), badge(m.state), el("span", { className: "dim", textContent: where })),
    ...cardsOf(m.parts), ...(device ? deviceLine(device, deviceNow(device)) : []));
}

// the models that are loaded here, then what else the cluster has (a model on another PC, a server elsewhere)
function rows() {
  const loaded = state.loaded || [], devices = clusterOn() ? state.cluster.devices : [];
  const others = devices.filter(d => !loaded.some(m => m.name === d.name));
  return [...loaded.map(m => loadedModel(m, devices.find(d => d.name === m.name))), ...others.map(d => deviceRow(d, deviceNow(d)))];
}

// what stands under the two buttons: what "Start all" would do, or what runs
function everythingNote(plan, names) {
  const c = state.cluster;
  if (plan.act) return plan.text;
  const text = names.length ? "Running: " + names.map(shown).join(", ") + "." : plan.text;
  return [text, clusterOn() && !c.ours ? "The cluster was started outside of this page: it is used as it is, and stopped where it was started." : "",
    c.older ? "It is an earlier version: update bun-engine there and start it again." : "", clusterOn() && c.kind === "split" ? "All cards compute one answer together." : ""].filter(Boolean).join(" ");
}

const loaded = () => Boolean(running() || (state.loaded || []).length);

function paintEverything() {
  const names = startedHere(), plan = startPlan(), c = state.cluster, on = clusterOn();
  redraw($("everythingactions"), [names, plan.text, Boolean(plan.act)], () => [button("Start all", plan.act, "main", !plan.act, plan.text), button("Stop all", stopAll, "danger", !names.length)]);
  const at = on ? (c.state === "empty" ? "no model loaded" : CLUSTER_WORDS[c.state].toLowerCase()) : loaded() ? "running" : "off";
  $("clusterstate").textContent = at;
  $("clusterstate").className = on ? (c.state === "empty" ? "loading" : c.state) : loaded() ? "ready" : "off";
  $("everythingnote").textContent = everythingNote(plan, names);
  $("everythingnote").hidden = !$("everythingnote").textContent;
  $("clusteraddress").hidden = !on;
  if (on) $("clusteraddress").firstElementChild.textContent = c.url;
  const several = on && c.devices.filter(d => d.state === "ready").length > 1, sum = key => c.devices.reduce((all, d) => all + (deviceNow(d)[key] || 0), 0);
  $("clustersum").replaceChildren(...(several ? [rateCell("Input", sum("input"), 0), rateCell("Output", sum("output"), 0), el("span", { className: "dim", textContent: "together now" })] : []));
  const list = rows();
  $("loaded").replaceChildren(...(list.length ? list : [dim("No model is loaded.")]));
  paintPcTimes();
}
$("clusteraddress").lastElementChild.onclick = () => copy($("clusteraddress").firstElementChild.textContent);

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
