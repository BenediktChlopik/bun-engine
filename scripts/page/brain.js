// ---- "Inside": what the models do while they compute. Only measured numbers: which experts Qwen4 picked at which layer (RustingStrata's
// "expert_map", counted since its start) and the vector an embedding model gives a text. A layer the engine does not read stays hatched.
const brain = { before: null, now: null, delta: null, glow: null, from: null, since: 0, history: [], frame: 0, built: false, vectors: [] };

const sum = list => list.reduce((a, b) => a + b, 0);
// from dark over violet and orange to nearly white
function fire(v) {
  const stops = [[14, 17, 28], [58, 28, 110], [150, 42, 118], [232, 96, 50], [255, 190, 60], [255, 250, 215]];
  const x = Math.max(0, Math.min(1, v)) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), t = x - i;
  return stops[i].map((c, k) => c + (stops[i + 1][k] - c) * t);
}

// one pixel for each cell, then scaled up without smoothing
function cells(canvas, cols, rows, colour) {
  const small = document.createElement("canvas");
  small.width = cols;
  small.height = rows;
  const c = small.getContext("2d"), image = c.createImageData(cols, rows);
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) image.data.set([...colour(x, y), 255], 4 * (y * cols + x));
  c.putImageData(image, 0, 0);
  const to = canvas.getContext("2d");
  to.imageSmoothingEnabled = false;
  to.clearRect(0, 0, canvas.width, canvas.height);
  to.drawImage(small, 0, 0, canvas.width, canvas.height);
}

function bars(canvas, values, colour) {
  const c = canvas.getContext("2d"), top = Math.max(1e-9, ...values), w = canvas.width / Math.max(1, values.length);
  c.clearRect(0, 0, canvas.width, canvas.height);
  values.forEach((v, i) => {
    const h = canvas.height * v / top;
    c.fillStyle = "rgb(" + fire(.25 + .7 * v / top).map(Math.round) + ")";
    if (colour) c.fillStyle = colour(v);
    c.fillRect(i * w, canvas.height - h, Math.max(1, w - .5), h);
  });
}

// one measuring point for each look at the state
function sampleBrain(live) {
  const map = live && live.experts;
  if (!map) { brain.now = brain.before = brain.delta = brain.glow = null; brain.history.length = 0; return; }
  const same = brain.now && brain.now.n_expert === map.n_expert && brain.now.layers.length <= map.layers.length;
  brain.before = same ? brain.now : null;
  brain.now = map;
  const delta = map.layers.map((row, l) => row.map((n, e) => brain.before ? Math.max(0, n - ((brain.before.layers[l] || [])[e] || 0)) : 0));
  const top = Math.max(1, ...delta.map(r => Math.max(0, ...r)));
  brain.from = brain.glow;
  brain.glow = delta.map((row, l) => row.map((n, e) => Math.max(Math.log1p(n) / Math.log1p(top), .6 * (((brain.from || [])[l] || [])[e] || 0))));
  brain.delta = delta;
  brain.since = performance.now();
  brain.history.push(delta.map(row => row.filter(Boolean).length));
  if (brain.history.length > 120) brain.history.shift();
}

function buildBrain() {
  const canvas = (w, h, label) => el("canvas", { width: w, height: h, aria: { label, role: "img" } });
  const panel = (title, node) => el("div", { className: "panel" }, el("h4", { textContent: title }), node);
  const ui = brain.ui = {
    tiles: el("div", { className: "gauges" }), map: canvas(1200, 560, "Experts picked at each layer"), water: canvas(600, 240, "Experts used per layer over time"),
    popular: canvas(600, 110, "Picks per expert, all layers"), layers: canvas(600, 110, "Experts used per layer"), hot: el("ol", { className: "hot" }),
    tip: dim("Point at a cell."), none: dim("Nothing to show: this needs Qwen4 on RustingStrata, started after the last update, and a layer whose experts are not all on the card."),
  };
  ui.map.onpointermove = event => {
    if (!brain.now) return;
    const box = ui.map.getBoundingClientRect(), e = Math.floor((event.clientX - box.left) / box.width * brain.now.n_expert),
      l = Math.floor((event.clientY - box.top) / box.height * brain.now.layers.length), row = brain.now.layers[l];
    ui.tip.textContent = !row || !row.length ? "Layer " + l + ": its choice is not read." : "Layer " + l + ", expert " + e + ": " + count(((brain.delta || [])[l] || [])[e] || 0)
      + " picks since the last look, " + count(row[e] || 0) + " since the start.";
  };
  ui.charts = el("div", {}, ui.tiles, panel("Layers (down) × experts (across): bright = picked just now, blue = picked often", el("div", {}, ui.map, ui.tip)),
    el("div", { className: "panels" }, panel("The last four minutes: experts used per layer", ui.water), panel("Hottest experts right now", ui.hot),
      panel("Picks per expert since the start, all layers", ui.popular), panel("Experts used per layer right now", ui.layers)));
  $("experts").append(ui.none, ui.charts);

  $("vectorform").onsubmit = async event => {
    event.preventDefault();
    const text = $("vectorform").elements.text.value, model = $("vectorform").elements.model.value.trim();
    $("vectorview").replaceChildren(dim("Computing …"));
    try {
      const ran = await api("/api/run", { command: cmd("embeddings vector").words, args: [], options: { stdin: true, json: true, ...(model ? { model } : {}) }, input: text });
      if (ran.code) throw new Error(ran.output.trim().split("\n").pop().replace(/^bun-engine: /, ""));
      const got = JSON.parse(ran.output);
      brain.vectors.unshift({ ...got, text });
      brain.vectors.length = Math.min(brain.vectors.length, 6);
      vectorView();
    } catch (e) {
      $("vectorview").replaceChildren(el("p", { className: "bad", textContent: "No vector: " + e.message }));
    }
  };
  brain.built = true;
}

function vectorView() {
  const [now] = brain.vectors, v = now.vector, cols = 64, rows = Math.ceil(v.length / cols), top = Math.max(1e-9, ...v.map(Math.abs));
  const canvas = (w, h, label) => el("canvas", { width: w, height: h, aria: { label, role: "img" } });
  // below zero blue, above orange; the stronger, the brighter
  const signed = x => { const t = Math.sqrt(Math.abs(x) / top), c = x < 0 ? [70, 150, 255] : [255, 150, 50]; return c.map((k, i) => Math.round([14, 17, 28][i] * (1 - t) + k * t)); };
  const grid = canvas(1200, 12 * rows, "The vector, one cell a number"), hist = canvas(600, 110, "How the numbers are spread"), strongest = canvas(600, 110, "Sizes of the numbers, largest first");
  cells(grid, cols, rows, (x, y) => y * cols + x < v.length ? signed(v[y * cols + x]) : [14, 17, 28]);
  const bins = new Array(61).fill(0);
  for (const x of v) bins[Math.round(30 + 30 * x / top)]++;
  bars(hist, bins);
  bars(strongest, v.map(Math.abs).sort((a, b) => b - a));
  const strips = brain.vectors.map(one => {
    const strip = canvas(1200, 22, "Vector of: " + one.text.slice(0, 60)), most = Math.max(1e-9, ...one.vector.map(Math.abs));
    cells(strip, one.vector.length, 1, x => { const n = one.vector[x], t = Math.sqrt(Math.abs(n) / most); return (n < 0 ? [70, 150, 255] : [255, 150, 50]).map(k => Math.round(k * t)); });
    const like = one.model === now.model && one.vector.length === v.length ? sum(one.vector.map((x, i) => x * v[i])) : null;
    return el("div", {}, dim((like === null ? "other model" : "similarity " + like.toFixed(3)) + " · " + one.text.slice(0, 90)), strip);
  });
  const tile = (big, small) => el("div", {}, el("b", { textContent: big }), el("span", { textContent: small }));
  $("vectorview").replaceChildren(
    el("div", { className: "gauges" }, tile(now.model, "model"), tile(count(v.length), "dimensions"), tile(count(now.tokens), "tokens read"), tile(now.ms + " ms", "time"),
      tile(top.toFixed(3), "largest number"), tile(count(v.filter(x => x > 0).length), "above zero")),
    grid, el("div", { className: "panels" }, el("div", { className: "panel" }, el("h4", { textContent: "Spread of the numbers" }), hist),
      el("div", { className: "panel" }, el("h4", { textContent: "Sizes, largest first" }), strongest)),
    el("h4", { textContent: "Your last texts as barcodes, compared with the newest" }), ...strips);
}

function drawMap(mix) {
  const m = brain.now, rows = m.layers.length, most = Math.max(1, ...m.layers.map(r => Math.max(0, ...r)));
  cells(brain.ui.map, m.n_expert, rows, (e, l) => {
    const row = m.layers[l];
    if (!row || !row.length) return (e + l) % 4 < 2 ? [34, 38, 48] : [22, 25, 33];
    const old = (((brain.from || [])[l] || [])[e]) || 0, glow = old + (((brain.glow || [])[l] || [])[e] - old || 0) * mix;
    const base = Math.sqrt((row[e] || 0) / most), hot = fire(glow);
    return glow > .03 ? hot : [14 + 20 * base, 17 + 70 * base, 28 + 150 * base];
  });
}

// the new picture fades in; only while the page is looked at
function animateBrain() {
  cancelAnimationFrame(brain.frame);
  const step = () => {
    const mix = Math.min(1, (performance.now() - brain.since) / 900);
    if (!brain.now) return;
    drawMap(mix);
    if (mix < 1 && document.body.dataset.at === "inside") brain.frame = requestAnimationFrame(step);
  };
  step();
}

function paintBrain() {
  if (!brain.built) buildBrain();
  if (document.body.dataset.at !== "inside") return;
  const ui = brain.ui, m = brain.now, live = (state.services[running()] || pooled() || {}).live;
  ui.none.hidden = Boolean(m);
  ui.charts.hidden = !m;
  if (!m) return;
  animateBrain();
  const read = m.layers.filter(r => r.length), used = (brain.delta || []).map(r => r.filter(Boolean).length), picks = sum((brain.delta || []).map(sum));
  const each = 3 * m.n_embd * m.n_ff, active = m.k * each * read.length, all = m.n_expert * each * read.length, woken = sum(used) * each;
  const giga = n => (n / 1e9).toFixed(2) + " G";
  const tile = (big, small) => el("div", {}, el("b", { textContent: big }), el("span", { textContent: small }));
  const now = live ? doing("qwen", live) : { kind: "idle", rate: null };
  ui.tiles.replaceChildren(
    tile(now.kind, "right now"), tile(now.rate ? speed(now.rate) : "–", "tokens per second"),
    tile(giga(active), "active expert parameters per token, watched layers"), tile(giga(all), "expert parameters in these layers"),
    tile((100 * m.k / m.n_expert).toFixed(1) + " %", m.k + " of " + m.n_expert + " experts per layer"),
    tile(giga(woken), "parameters touched since the last look"), tile(count(sum(used)), "experts awake since the last look"),
    tile(count(picks), "picks since the last look"), tile(read.length + " / " + m.layers.length, "layers watched"),
    tile(live && live.ctx ? Math.round(100 * (live.window || 0) / live.ctx) + " %" : "–", "window full"));

  const w = ui.water.getContext("2d"), rows = m.layers.length;
  cells(ui.water, 120, rows, (x, y) => { const row = brain.history[brain.history.length - 120 + x]; return fire(row ? Math.sqrt((row[y] || 0) / m.n_expert) * 1.4 : 0); });
  w.fillStyle = "#929cad";
  w.fillText("now →", ui.water.width - 36, 12);
  const totals = new Array(m.n_expert).fill(0);
  for (const row of read) row.forEach((n, e) => { totals[e] += n; });
  bars(ui.popular, totals);
  bars(ui.layers, m.layers.map((_, l) => used[l] || 0));
  const hot = [];
  (brain.delta || []).forEach((row, l) => row.forEach((n, e) => { if (n) hot.push([n, l, e]); }));
  ui.hot.replaceChildren(...hot.sort((a, b) => b[0] - a[0]).slice(0, 12).map(([n, l, e]) => {
    const line = el("li", { textContent: "layer " + l + " · expert " + e + " · " + count(n) });
    line.style.setProperty("--share", Math.round(100 * n / hot[0][0]) + "%");
    return line;
  }));
}
