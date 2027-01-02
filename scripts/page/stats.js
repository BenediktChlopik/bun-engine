// ---- "Statistics": every figure of the engines, the pool and the other servers, as "bun-engine stats --json" gives them (cli_stats.py). Asked every
// five seconds, and only while this page is shown and the browser looks at it. The curves are made of what was seen since the page was opened.
let statsRead = 0, statsBusy = false, statsFound = null;
const statsCurves = {}, statsClosed = new Set();

function statsValue(value, unit) {
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value !== "number") return String(value) + (unit ? " " + unit : "");
  if (unit === "B") return value >= 1e6 ? size(value) : count(value) + " B";
  if (unit === "s" && value >= 90) return since(Math.round(value));
  const number = Number.isInteger(value) ? count(value) : Math.abs(value) >= 100 ? count(value) : String(Number(value.toPrecision(3)));
  return number + (unit ? " " + unit : "");
}

// one line in a box, scaled from 0 to its own highest value
function spark(label, values, unit) {
  const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg"), line = document.createElementNS(NS, "polyline");
  const top = Math.max(...values, 0) || 1, step = values.length > 1 ? 100 / (values.length - 1) : 0;
  line.setAttribute("points", values.map((v, i) => (values.length > 1 ? i * step : 100) + "," + (38 - 36 * Math.max(0, v) / top).toFixed(1)).join(" "));
  line.setAttribute("vector-effect", "non-scaling-stroke");
  svg.setAttribute("viewBox", "0 0 100 40");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", label + ", highest " + statsValue(Math.max(...values), unit));
  svg.append(line);
  return el("div", { className: "spark" }, el("div", { className: "line" }, el("span", { className: "grow", textContent: label }),
    el("b", { textContent: statsValue(values[values.length - 1], unit) })), svg, dim("highest " + statsValue(Math.max(...values), unit)));
}

function statsGroup(id, title, children) {
  const box = el("details", { open: !statsClosed.has(id), ontoggle: e => statsClosed[e.target.open ? "delete" : "add"](id) }, el("summary", { textContent: title }), ...children);
  return box;
}

const statsLines = rows => rows.map(r => el("div", { className: "stat" }, el("span", { textContent: r.label, title: r.id }), el("b", { textContent: statsValue(r.value, r.unit) })));

// the requests that the engine itself keeps: one point each; the two speeds are computed from its tokens and times
function statsRequests(id, requests) {
  if (!requests.length) return null;
  const curve = (key, label, unit) => {
    const values = requests.map(r => r[key]).filter(v => typeof v === "number");
    return values.length ? spark(label, values, unit) : null;
  };
  const columns = [["at", "When"], ["system_tokens", "System"], ["prompt_tokens", "Prompt"], ["cached_tokens", "Cached"], ["completion_tokens", "Reply"],
    ["prefill_ms", "Reading ms"], ["decode_ms", "Writing ms"], ["read_tok_s", "Read tok/s"], ["write_tok_s", "Write tok/s"], ["finish", "Ended"]];
  const known = new Set(columns.map(c => c[0]));
  for (const r of requests) for (const k of Object.keys(r)) if (!known.has(k)) { known.add(k); columns.push([k, k.replace(/_/g, " ")]); }
  const cell = (k, v) => v === null || v === undefined ? "–" : k === "at" ? new Date(1000 * v).toLocaleTimeString() : typeof v === "number" ? statsValue(v, "") : v;
  return statsGroup(id + "/requests", "Last requests (" + requests.length + ")", [
    el("div", { className: "sparks" }, curve("read_tok_s", "Reading speed, computed", "tok/s"), curve("write_tok_s", "Writing speed, computed", "tok/s"),
      curve("prompt_tokens", "Prompt length", "tokens"), curve("completion_tokens", "Reply length", "tokens")),
    el("div", { className: "wide" }, el("table", {}, el("tr", {}, ...columns.map(c => el("th", { textContent: c[1] }))),
      ...requests.slice(-10).reverse().map(r => el("tr", {}, ...columns.map(([k]) => el("td", { textContent: cell(k, r[k]) }))))))]);
}

const STATS_WORDS = { ok: "answers", "needs key": "wants a key, which this page does not send", "not switched on": "not switched on in this server",
  busy: "busy, did not answer in time", "not ready": "not ready" };

function statsSource(s) {
  const groups = {};
  for (const r of s.rows) (groups[r.group] = groups[r.group] || []).push(r);
  const curves = s.rows.filter(r => statsCurves[s.id + "/" + r.id]).map(r => spark(r.label, statsCurves[s.id + "/" + r.id], r.unit));
  const addresses = Object.entries(s.addresses || {}).filter(([, what]) => what !== "ok").map(([page, what]) => dim(page + ": " + (STATS_WORDS[what] || what)));
  return el("section", { className: "card" },
    el("div", { className: "line head" }, el("h3", { textContent: s.title }), s.state ? badge(s.state === "answers" ? "ready" : s.state) : null),
    ...addresses, s.state === "no answer" ? el("p", { className: "bad", textContent: "This server runs but answers at none of its addresses: no figures." }) : null,
    curves.length ? statsGroup(s.id + "/curves", "Live curves", [el("div", { className: "sparks" }, ...curves)]) : null,
    statsRequests(s.id, s.requests || []),
    ...Object.entries(groups).map(([title, rows]) => statsGroup(s.id + "/" + title, title + " (" + rows.length + ")", statsLines(rows))));
}

function drawStats() {
  const { sources, records } = statsFound;
  redraw($("statsbody"), [statsFound, statsCurves], () => [
    sources.length ? null : el("p", { className: "card" }, "No engine or server is running, so there are no engine figures. Start one on the page Start; this page then fills by itself."),
    ...sources.map(statsSource),
    el("h3", { textContent: "Written down by the tool" }),
    ...records.filter(r => r.rows.length).map(statsSource),
    records.every(r => r.rows.length) ? null : dim("Nothing written down yet: " + records.filter(r => !r.rows.length).map(r => r.title).join("; ") + ".")]);
}

async function loadStats() {
  statsBusy = true;
  try {
    statsFound = JSON.parse(await read("stats", [], { json: true }));
    const now = new Set();
    for (const s of statsFound.sources) for (const r of s.rows) {
      if (!r.chart || typeof r.value !== "number") continue;
      const id = s.id + "/" + r.id, list = statsCurves[id] || (statsCurves[id] = []);
      now.add(id);
      list.push(r.value);
      if (list.length > 120) list.shift();
    }
    for (const id of Object.keys(statsCurves)) if (!now.has(id)) delete statsCurves[id];  // its server stopped
    $("statsnote").textContent = "Read at " + new Date().toLocaleTimeString() + ", every 5 s while this page is open. No chat text and no keys are shown.";
    drawStats();
  } catch (e) {
    $("statsnote").textContent = "Not read: " + e.message;
  }
  statsRead = Date.now();
  statsBusy = false;
}

function paintStats() {
  if (document.body.dataset.at !== "stats") { statsRead = 0; return; }
  if (!statsBusy && !document.hidden && Date.now() - statsRead > 4500) loadStats();
}
