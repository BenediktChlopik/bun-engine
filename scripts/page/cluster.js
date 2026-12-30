// ---- what the cluster's PCs and cards do right now: how fast each of them reads (input) and writes (output). everything.js draws it.
// "cluster" of "status --json" (scripts/cli/cli_cluster.py) also knows a pool that was started somewhere else.
const clusterOn = () => ["ready", "loading", "empty"].includes(state.cluster.state);
const CLUSTER_WORDS = { ready: "Running", loading: "Loading", empty: "Running, no model is loaded", off: "Off" };

function rateCell(what, rate, last) {
  return el("div", { className: "rate " + (what === "Input" ? "reading" : "writing") + (rate ? "" : " still") }, el("b", { textContent: rate ? speed(rate) : last ? speed(last) : "–" }),
    el("span", { textContent: what + " tok/s" + (!rate && last ? ", last" : "") }));
}

// what one PC or card does: {input, output: tokens per second now or null, line, share}
function deviceNow(d) {
  if (!d.live) return { input: null, output: null, line: "", share: null };
  const now = doing("cluster " + d.name, d.live);
  return { input: now.kind === "reading" ? now.rate : null, output: now.kind === "writing" ? now.rate : null, line: now.kind === "idle" ? "Waiting for a question" : now.line, share: now.share };
}

function deviceLine(d, now) {
  const last = (d.live || {}).last || {}, s = d.sums, done = s && s.requests ? plural(s.requests, "request") + (s.failed ? " (" + s.failed + " not completed)" : "") + ", " + count(s.prompt) + " tokens in, " + count(s.written) + " out" : "";
  return [d.state === "ready" ? el("div", { className: "rates" }, rateCell("Input", now.input, last.read_rate), rateCell("Output", now.output, last.write_rate)) : null,
    [now.line, d.live && d.live.ctx && d.live.window ? "window " + count(d.live.window) + " of " + count(d.live.ctx) : "", done].some(Boolean)
      ? dim([now.line, d.live && d.live.ctx && d.live.window ? "window " + count(d.live.window) + " of " + count(d.live.ctx) : "", done].filter(Boolean).join(", ")) : null,
    now.share == null ? null : meter(now.share, true)];
}

function deviceRow(d, now) {
  return el("div", { className: "device" + (d.state === "ready" ? "" : " away") },
    el("div", { className: "line" }, el("span", { className: "name", textContent: d.name }), badge(d.state === "ready" ? now.input || now.output ? "active" : "ready" : d.state), el("span", { className: "dim", textContent: [d.card, d.where].filter(Boolean).join(", ") })),
    ...deviceLine(d, now));
}
