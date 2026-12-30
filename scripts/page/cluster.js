// ---- the cluster on the start page: the pool as a whole. Which PC or card works right now, and how fast each of them reads (input) and writes (output).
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

function deviceRow(d, now) {
  const last = (d.live || {}).last || {}, s = d.sums, done = s && s.requests ? plural(s.requests, "request") + (s.failed ? " (" + s.failed + " not completed)" : "") + ", " + count(s.prompt) + " tokens in, " + count(s.written) + " out" : "";
  const text = [now.line, d.live && d.live.ctx && d.live.window ? "window " + count(d.live.window) + " of " + count(d.live.ctx) : "", done].filter(Boolean).join(" · ");
  return el("div", { className: "device" + (d.state === "ready" ? "" : " away") },
    el("div", { className: "line" }, el("span", { className: "name", textContent: d.name }), badge(d.state === "ready" ? now.input || now.output ? "active" : "ready" : d.state), el("span", { className: "dim", textContent: [d.card, d.where].filter(Boolean).join(", ") })),
    d.state === "ready" ? el("div", { className: "rates" }, rateCell("Input", now.input, last.read_rate), rateCell("Output", now.output, last.write_rate)) : null,
    text ? dim(text) : null, now.share == null ? null : meter(now.share, true));
}

function paintCluster() {
  const c = state.cluster, on = clusterOn(), rows = c.devices.map(d => [d, deviceNow(d)]), there = c.devices.filter(d => d.state === "ready"), split = c.kind === "split";
  const models = state.pool.models.length > 0, sum = key => rows.reduce((all, [, now]) => all + (now[key] || 0), 0);
  $("clusterstate").textContent = CLUSTER_WORDS[c.state] || c.state;
  $("clusterstate").className = c.state === "empty" ? "loading" : c.state;
  redraw($("clusteractions"), [on, c.ours, c.state, models, split], () => on
    ? [c.ours ? button("Stop cluster", () => run(cmd("stop"), [split ? "cluster" : "pool"]), "danger small") : null]
    : [models ? button("Start cluster", () => run(cmd("start"), ["pool"]), "main small", false, "Starts the pool: all its models and PCs behind one address") : button("Set up", () => { location.hash = "#/pool"; }, "small")]);
  $("clusternote").textContent = !on ? (models ? "Starts the models of this PC and joins them with the other PCs behind one address: " + c.url : "Several PCs or cards behind one address. Add their models on the Pool page first.")
    : [there.length + " of " + c.devices.length + " active", c.url, c.ours ? "" : "Started outside of this page, so it is stopped there too",
      c.older ? "It is an earlier version: update bun-engine there and start it again, then the figures and the log of every PC show here" : "", split ? "All cards compute the same answer together, so there is one speed" : ""].filter(Boolean).join(". ") + ".";
  const show = on && rows.filter(([d]) => d.state === "ready").length > 1;
  $("clustersum").replaceChildren(...(show ? [rateCell("Input", sum("input"), 0), rateCell("Output", sum("output"), 0), el("span", { className: "dim", textContent: "together now" })] : []));
  $("clusterdevices").replaceChildren(...rows.map(([d, now]) => deviceRow(d, now)));
}
