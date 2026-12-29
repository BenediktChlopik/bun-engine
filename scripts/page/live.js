// ---- what an engine does right now ("live" of a server or a model): reading or writing, how fast, how full its window is
const written = {};  // per engine: the tokens written so far, at the last moments the page asked
const trace = [];  // Qwen4's speed in the last two minutes: [what it did, tokens per second]

// tokens per second of the running answer, from what was written in the last ten seconds
function writing(id, live) {
  let list = written[id] || [];
  if (live.state !== "writing" || live.written === undefined) { delete written[id]; return live.write_rate || null; }
  if (list.length && live.written < list[list.length - 1][1]) list = [];  // another answer
  if (!list.length || live.at > list[list.length - 1][0]) list.push([live.at, live.written]);
  while (list.length > 2 && live.at - list[0][0] > 10) list.shift();
  written[id] = list;
  const [t0, n0] = list[0], [t1, n1] = list[list.length - 1];
  return t1 - t0 >= 1 ? (n1 - n0) / (t1 - t0) : live.write_rate || null;
}

const speed = v => v < 10 ? v.toFixed(1) : String(Math.round(v));

// what the engine does, in words: the number (or null), what it is, and a line below
function doing(id, live) {
  const chats = live.chats > 1 ? ", " + live.chats + " chats" : "", last = live.last || {};
  if (live.state === "reading") {
    const done = live.read || 0, all = live.to_read || 0, left = live.read_rate && all > done ? (all - done) / live.read_rate : 0;
    return { kind: "reading", rate: live.read_rate || null, share: all ? 100 * done / all : null,
      line: "Reading " + (all ? count(done) + " of " + (live.guess || "") + count(all) + " new tokens" + (left ? ", " + (live.guess || "") + since(Math.round(left)) + " left" : "")
        : done ? count(done) + " tokens" : live.prompt ? "a prompt of " + count(live.prompt) + " tokens" : "the prompt") + chats };
  }
  if (live.state === "writing") return { kind: "writing", rate: writing(id, live), line: "Writing" + (live.written ? ", " + count(live.written) + " tokens so far" : "") + chats };
  if (live.state === "busy") return { kind: "busy", rate: null, line: "Busy: it does not answer right now" };
  const rates = [last.write_rate && "wrote " + speed(last.write_rate) + " tok/s", last.read_rate && "read " + speed(last.read_rate) + " tok/s"].filter(Boolean);
  return { kind: "idle", rate: null, line: rates.length ? "Waiting. The last answer: " + rates.join(", ") : "Waiting for a question" };
}

function windowView(live) {
  if (!live.ctx || !live.window) return [];
  const share = 100 * live.window / live.ctx;
  return [dim("Window: " + count(live.window) + " of " + count(live.ctx) + " tokens (" + (share < 1 ? "<1" : Math.round(share)) + " %)"), meter(share)];
}

function liveView(id, live) {
  if (!live) return [];
  const now = doing(id, live);
  return [el("p", { textContent: now.line + (now.rate ? " at " + speed(now.rate) + " tok/s" : "") }), now.share == null ? null : meter(now.share, true), ...windowView(live)].filter(Boolean);
}

// one bar for every two seconds. Reading is some ten times as fast as writing, so the height counts powers of ten
function traceView() {
  const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 60 44");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Speed over the last two minutes; reading is blue, writing is green");
  trace.forEach(([kind, rate], i) => {
    const high = rate ? Math.max(3, Math.min(44, 44 * Math.log10(rate + 1) / 3)) : 2, bar = document.createElementNS(NS, "rect");
    for (const [k, v] of Object.entries({ x: 60 - trace.length + i, y: 44 - high, width: .7, height: high, class: rate ? kind : "idle" })) bar.setAttribute(k, v);
    svg.append(bar);
  });
  return svg;
}

// one measuring point for each look at the state, not for each drawing of the page
function sample(live) {
  if (!live) { trace.length = 0; return; }
  const now = doing("qwen", live);
  trace.push([now.kind, now.rate]);
  if (trace.length > 60) trace.shift();
}

function qwenLive(live) {
  if (!live) return [];
  const now = doing("qwen", live);
  return [now.rate || trace.some(t => t[1]) ? el("div", { className: "now" }, el("b", { textContent: now.rate ? speed(now.rate) : "–" }), el("span", { textContent: "tok/s" }), traceView()) : null,
    el("p", { textContent: now.line }), now.share == null ? null : meter(now.share, true), ...windowView(live)].filter(Boolean);
}
