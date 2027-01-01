// ---- "Start a cluster" (page Cluster): every option and variable that "start cluster" takes, from the table "cluster_start" of "help --json"
// (scripts/cli/cli_cluster_start.py). This file names none of them; scripts/web.py checks each value again. What is set is remembered like
// Qwen4's settings: in this browser, until the cluster is started with something else, in a terminal or from another device.
const CLUSTER_SAVED = "bun-engine-cluster";
let clusterKind = "", clusterSet = {}, clusterBase = null, clusterLeft = [], clusterDrawn = [];  // clusterSet: {kind: {field: value}}

const kindOf = id => spec.cluster_start.find(k => k.id === id) || spec.cluster_start[0];
const clusterValues = id => clusterSet[id] || (clusterSet[id] = {});
const manyWords = (f, value) => f.many ? value.split(/\s+/) : [value];
const lastCluster = () => {
  const s = state.services.cluster;
  return s && s.typed ? s.typed.filter(w => w !== "--no-wait") : null;
};

// the rule of scripts/web.py, to say it before the server does
function clusterFits(f, value) {
  if (f.type === "flag") return value === true;
  if (typeof value !== "string") return false;
  if (f.type === "choice") return f.choices.some(c => c.value === value);
  if (f.type === "text") return manyWords(f, value).length <= Math.max(f.many, 1) && manyWords(f, value).every(w => new RegExp("^(?:" + f.form + ")$").test(w));
  return (f.type === "int" ? /^\d{1,9}$/ : /^\d{1,9}(\.\d{1,6})?$/).test(value) && Number(value) >= f.low && Number(value) <= f.high;
}

// {env: ["NAME=value"], words}: what "start cluster" gets, as scripts/web.py builds it
function clusterWords(kind) {
  const values = clusterValues(kind.id), env = [], words = [];
  for (const f of kind.fields) {
    const value = values[f.id];
    if (!value) { words.push(...(f.always ? [f.flag] : f.required ? [f.flag, "[USER@]PC"] : [])); continue; }
    if (f.type === "flag") words.push(...f.words);
    else if (f.env) env.push(f.env + "=" + quote(value));
    else if (f.type === "choice") words.push(...(f.choices.find(c => c.value === value) || { words: [] }).words);
    else words.push(...manyWords(f, value).flatMap(w => [f.flag, w]));
  }
  return { env, words: [...kind.lead, ...(words.length ? words : kind.bare)] };
}

// the field and value that the words from words[at] on stand for: [field, value, how many words], or null
function clusterHit(kind, words, at) {
  const same = list => list.length && list.every((w, n) => words[at + n] === w), next = words[at + 1];
  for (const f of kind.fields.filter(f => !f.env)) {
    if (f.type === "flag" && words[at] === f.words[0]) return [f, true, same(f.words) ? f.words.length : 1];  // "--download" without "--yes"
    const choice = f.type === "choice" && f.choices.find(c => same(c.words));
    if (choice) return [f, choice.value, choice.words.length];
    if (f.flag !== words[at] || f.type === "flag" || f.type === "choice") continue;
    if (next !== undefined && !next.startsWith("-") && clusterFits(f, next)) return [f, next, 2];
    if (f.always && (next === undefined || next.startsWith("-"))) return [f, "", 1];
  }
  return null;
}

// the other way round: settings from the words with which the cluster was started. left: what the card has no field for
function clusterFromWords(typed) {
  const words = typed.flatMap(w => /^--[\w-]+=/.test(w) ? [w.slice(0, w.indexOf("=")), w.slice(w.indexOf("=") + 1)] : [w]);
  const flags = id => kindOf(id).fields.map(f => f.flag || (f.words || [])[0]).filter(Boolean), llama = flags("llama").filter(f => !flags("rusting").includes(f));
  const kind = kindOf(words.includes("--deepseek") ? "deepseek" : words.includes("--llama") || words.some(w => llama.includes(w)) ? "llama" : "rusting");
  const values = {}, left = [];
  for (let i = 0; i < words.length; i++) {
    if (words[i] === "--") { left.push(...words.slice(i)); break; }
    if (kind.lead.includes(words[i])) continue;
    if (kind.bare.length && kind.bare.every((w, n) => words[i + n] === w)) { i += kind.bare.length - 1; continue; }
    const hit = clusterHit(kind, words, i);
    if (!hit) { left.push(words[i]); continue; }
    const [f, value, length] = hit;
    if (value) values[f.id] = f.many && values[f.id] ? values[f.id] + " " + value : value;
    i += length - 1;
  }
  return { kind: kind.id, values, left };
}

// takes the words of a start that this browser did not make; the variables of the shell are not in them, so those set here stay
function clusterFollow() {
  const typed = lastCluster(), now = JSON.stringify(typed);
  if (now === clusterBase) return false;
  clusterBase = now;
  if (!typed) return false;
  const read = clusterFromWords(typed), kept = kindOf(read.kind).fields.filter(f => f.env && clusterValues(read.kind)[f.id]);
  clusterSet[read.kind] = { ...Object.fromEntries(kept.map(f => [f.id, clusterValues(read.kind)[f.id]])), ...read.values };
  clusterKind = read.kind;
  clusterLeft = read.left;
  return true;
}

function clusterSave() {
  try { localStorage.setItem(CLUSTER_SAVED, JSON.stringify({ kind: clusterKind, set: clusterSet, base: clusterBase, left: clusterLeft })); } catch (e) { /* no storage */ }
}

function clusterRemember() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(CLUSTER_SAVED) || "null"); } catch (e) { /* nothing saved */ }
  clusterKind = kindOf(saved && saved.kind).id;
  clusterBase = saved ? saved.base : null;
  clusterLeft = saved && saved.left || [];
  for (const kind of spec.cluster_start) {  // a field that an update removed is forgotten
    const had = saved && saved.set && saved.set[kind.id] || {};
    clusterSet[kind.id] = Object.fromEntries(kind.fields.filter(f => had[f.id]).map(f => [f.id, had[f.id]]));
  }
  clusterFollow();
}

function clusterChanged() {
  clusterSave();
  paint();
}

// one setting. It is built once, so that what is typed stays
function clusterField(kind, f) {
  const id = "cluster-" + kind.id + "-" + f.id, usual = f.type === "int" || f.type === "float" || f.type === "text" ? "Left empty: " + f.default + "." : "";
  const help = el("p", { className: "dim", id: id + "-help", textContent: [f.help, usual].filter(Boolean).join(" ") });
  const input = f.type === "flag" ? el("input", { id, type: "checkbox", aria: { role: "switch" } })
    : f.type === "choice" ? el("select", { id }, ...f.choices.map(c => el("option", { value: c.value, textContent: c.value ? c.label : "Usual: " + c.label })))
    : el("input", { id, type: "text", autocomplete: "off", autocapitalize: "off", spellcheck: false, inputMode: f.type === "text" ? "text" : "decimal", className: f.type === "text" ? "long" : "" });
  input.setAttribute("aria-describedby", help.id);
  input.oninput = input.onchange = () => {
    const value = f.type === "flag" ? input.checked : input.value.trim();
    if (value) clusterValues(kind.id)[f.id] = value;
    else delete clusterValues(kind.id)[f.id];
    clusterChanged();
  };
  const typed = f.type !== "flag" && f.type !== "choice";
  const node = el("div", { className: "feature" }, el("label", { htmlFor: id, textContent: f.label }), typed ? el("span", { className: "unit" }, input) : input, help);
  const update = () => {
    const value = clusterValues(kind.id)[f.id];
    if (f.type === "flag") input.checked = Boolean(value);
    else if (document.activeElement !== input) input.value = value || "";
    input.classList.toggle("wrong", Boolean(value) && !clusterFits(f, value));
    input.disabled = busy;
  };
  return { f, node, update };
}

function buildCluster() {
  clusterRemember();
  const pick = el("select", { id: "cluster-kind" }, ...spec.cluster_start.map(k => el("option", { value: k.id, textContent: k.label })));
  pick.onchange = () => { clusterKind = pick.value; clusterLeft = []; clusterChanged(); };
  clusterDrawn = spec.cluster_start.map(kind => {
    const all = kind.fields.map(f => clusterField(kind, f)), part = rare => all.filter(s => s.f.rare === rare).map(s => s.node);
    const box = el("div", { className: "features" }, dim(kind.help), ...part(false), el("details", {}, el("summary", { textContent: "More" }), el("div", { className: "features" }, ...part(true))));
    return { kind, all, box };
  });
  $("clusterfields").replaceChildren(el("div", { className: "feature" }, el("label", { htmlFor: "cluster-kind", textContent: "Kind of cluster" }), pick), ...clusterDrawn.map(d => d.box));
}

// why the cluster cannot be started with what is set; "" if nothing speaks against it here
function clusterAgainst(kind) {
  const values = clusterValues(kind.id), wrong = kind.fields.find(f => values[f.id] && !clusterFits(f, values[f.id])), missing = kind.fields.find(f => f.required && !values[f.id]);
  if (wrong) return wrong.label + ": this value is not possible.";
  if (missing) return missing.label + ": it is needed.";
  for (const f of kind.fields.filter(f => f.bars && values[f.id])) {
    const barred = kind.fields.filter(g => g.id in f.bars && values[g.id] && !new RegExp("^(?:" + f.bars[g.id] + ")$").test(values[g.id]));
    if (barred.length) return "Not together with \"" + f.label + "\": " + barred.map(g => g.label).join(", ") + ". Leave that at its usual setting.";
  }
  return "";
}

async function clusterStart(dry) {
  const kind = kindOf(clusterKind), values = { ...clusterValues(kind.id) }, asks = kind.fields.find(f => f.confirm && values[f.id]);
  if (!dry && asks && !confirm(asks.confirm)) return;
  const done = await run(cmd("start"), ["cluster"], { options: dry ? { "dry-run": true } : {}, cluster: { kind: kind.id, values } });
  if (dry && done) view("What would run", output.text);
}

function paintClusterStart() {
  if (clusterFollow()) clusterSave();
  const kind = kindOf(clusterKind), service = state.services.cluster, on = runs(service), why = clusterAgainst(kind);
  $("cluster-kind").value = kind.id;
  $("cluster-kind").disabled = busy;
  for (const d of clusterDrawn) {
    d.box.hidden = d.kind.id !== kind.id;
    d.all.forEach(s => s.update());
  }
  const { env, words } = clusterWords(kind);
  $("clusterruns").textContent = [...env, "bun-engine start cluster", ...words.map(quote)].join(" ");
  $("clusterstartnote").textContent = [why || (on ? "The cluster runs. Stop it to start it with other settings." : ""),
    clusterLeft.length ? "It was last started with more than this card holds, which a start from here leaves out: " + clusterLeft.join(" ") : ""].filter(Boolean).join(" ");
  redraw($("clustergo"), [why, on, Boolean(service)], () => [button("Start cluster", () => clusterStart(false), "main", Boolean(why) || on),
    button("Check without starting", () => clusterStart(true), "", Boolean(why)),
    on ? button("Stop", () => run(cmd("stop"), ["cluster"]), "danger") : null,
    service ? button("Log", () => showLog("cluster")) : null,
    button("Back to the usual settings", () => { delete clusterSet[kind.id]; clusterLeft = []; clusterChanged(); })]);
}
