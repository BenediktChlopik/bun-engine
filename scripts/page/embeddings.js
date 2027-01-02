// ---- "Embeddings": the two small models, how a program connects, and what uses the embeddings. The databases are in vectors.js; the row of the embedding
// model, with Start, Stop and its log, is a server's row like every other (more.js).

// the embedding model's files, and an embedding server that "start" here did not start: the context diet starts one of its own if none answers
function paintEmbedModel() {
  const server = spec.servers.embed, here = (state.qwen4.others || {}).embed, other = !runs(state.services.embed) && state.foreign.includes(server.port);
  redraw($("embedfile"), [here, other, fetching()], () => [
    el("div", { className: "line" }, el("span", { className: "grow", textContent: "Qwen3-Embedding-0.6B (640 MB), on the processor: " + (here ? "on this PC" : "not ready on this PC") }),
      here ? null : button("Get", () => job("get", "embed"), "", fetching())),
    other ? dim("A server on port " + server.port + " answers that was not started here, such as the one the context diet starts for itself.") : null]);
}

// the reranker: whoever uses it starts it; "start rerank" and "stop rerank" run it on its own (the row under "Servers of the further models")
function paintRerank() {
  const here = state.qwen4.extras.rerank, diet = state.services.diet, on = runs(diet) && (diet.typed || []).includes("--rerank");
  redraw($("rerankfile"), [here, on, fetching()], () => [
    el("div", { className: "line" }, el("span", { className: "grow", textContent: "Qwen3-Reranker-0.6B (" + size(spec.qwen4.extras.rerank.bytes) + "), on the processor: " + (here ? "on this PC" : "not on this PC") + (on ? ", the context diet runs with it" : "") }),
      here ? null : button("Get", () => job("download", "rerank"), "", fetching())),
    el("p", { className: "dim" }, "The context diet starts it by itself (switch \"Rerank what was found\" under ", el("a", { href: "#/settings", textContent: "Settings" }),
      "), and so does the cluster for an agent that has it. For your own programs: Start under \"Servers of the further models\". Needs \"llama build\".")]);
}

// -> [what, how, whether it was tried with the real model, the example]; KEY and NAME stay words: a key is shown only by its database, on demand
function connections() {
  const embed = state.services.embed, diet = state.services.diet;
  const vectors = runs(embed) ? embed.url : "http://127.0.0.1:" + spec.servers.embed.port + spec.servers.embed.path;
  const base = (runs(diet) ? diet.url : "http://127.0.0.1:" + spec.servers.diet.port + spec.servers.diet.path) + "/sources/NAME";
  const ask = (path, body) => "curl -s " + base + path + " -H 'Authorization: Bearer KEY' -d '" + body + "'";
  const port = n => spec.servers[n].port;
  const remote = "ssh -N " + ["embed", "diet"].map(n => "-L " + port(n) + ":127.0.0.1:" + port(n)).join(" ") + " USER@SERVER";
  return [
    ["From another network (SSH)", "Run this on your PC at home, then use the addresses below there. SERVER needs to be reachable by SSH (VPN or router). For a tool of yours that the model asks, add -R 9000:127.0.0.1:9000. With bun-engine at home: bin/bun-engine tunnel USER@SERVER.",
     "No: never run between two networks.", remote],
    ["Vectors for texts", "The embedding model's own server. No key.", "No: tried on a CPU with a small stand-in model only.",
      "curl -s " + vectors + " -H 'Content-Type: application/json' -d '{\"input\":[\"hello\"]}'"],
    ["Write and delete", "Needs the running context diet and the key of the database (\"Key for tools\" above).", "No: stand-ins only.",
      ask("", "{\"source\":\"app.py\",\"text\":\"def start(): ...\"}") + "\ncurl -s -X DELETE '" + base + "?source=app.py' -H 'Authorization: Bearer KEY'"],
    ["…/search", "The pieces that fit a question, by meaning and shared words.", "No: stand-ins only. How well the right text is found is not measured.",
      ask("/search", "{\"query\":\"how is it started?\",\"k\":3}")],
    ["…/jepa", "Guesses what comes next: a ridge heuristic, not a trained JEPA. \"ready\": false until it has learned from enough chats.", "No: stand-ins only. Better answers are not measured.",
      ask("/jepa", "{\"texts\":[\"older\",\"newest\"],\"query\":\"how is it started?\"}")],
  ];
}

function paintConnections() {
  const list = connections();
  redraw($("connections"), list, () => list.map(([name, how, tried, example]) => el("div", { className: "item" },
    el("div", { className: "line" }, el("span", { className: "name", textContent: name }), button("Copy", () => copy(example), "small push")),
    dim(how), el("pre", { textContent: example }), dim("Tried with the real model: " + tried))));
}

// what uses the embeddings: [name, what it does, where its switch is: text and [page, its name], real model]. The facts are those of docs/
const USERS = [
  ["Context diet", "Finds the passages of an older chat that fit the question.", ["Start it and set its switches under ", ["settings", "Settings"], " (Beside Qwen4); for one agent, pick it as the profile there."], "No: stand-ins for both models."],
  ["Sources of agents and the diet", "What fits a question from your databases goes in front of it.", ["Each database above has its switch. Per agent: ", ["settings", "Settings"], ", pick it as the profile, Context, \"Sources\"."], "No: stand-ins only."],
  ["Memory across chats", "Uses no embeddings: earlier chats are found by words only.", ["Switch: ", ["settings", "Settings"], " (Beside Qwen4, context diet), or an agent as the profile there."], "No: stand-ins only."],
  ["Reranker", "A second small model, not an embedding: puts the best found passages first.", ["Switch \"Rerank what was found\": ", ["settings", "Settings"], " (Beside Qwen4), or an agent as the profile there."], "No. Its time on a processor is not measured."],
  ["Thinking in circles (thoughts)", "Notices the same thought in new words. Only counts without \"--act\".", ["A server to start under ", ["settings", "Settings"], " or ", ["agents", "Agents"], "."], "No: stand-ins for both models. Its threshold is a guess."],
  ["JEPA order", "Moves what the databases found by a guess of your next question. A heuristic, not a trained JEPA.", ["Switch: ", ["settings", "Settings"], " (Beside Qwen4, context diet), or an agent as the profile there."], "No: stand-ins only. Better answers are not measured."],
  ["JEPA listener", "Listens while two models of the cluster talk and notices repetition.", ["No switch on this web page. In a terminal: bin/bun-engine cluster talk TOPIC (--no-jepa: without it)."], "No: stand-ins only."],
];

function paintUsers() {
  redraw($("embedusers"), 0, () => USERS.map(([name, what, where, tried]) => el("div", { className: "item" }, el("span", { className: "name", textContent: name }), dim(what),
    el("p", { className: "dim" }, ...where.map(w => typeof w === "string" ? w : el("a", { href: "#/" + w[0], textContent: w[1] }))), dim("Tried with the real model: " + tried))));
}

// ---- every model of the tool's catalogue (cli_embeddings.py): read when the page is shown, after a command, and every ten seconds
let embedRead = 0, embedFound = null;

async function loadCatalog() {
  embedRead = Date.now();
  try {
    embedFound = JSON.parse(await read("embeddings", [], { json: true }));
  } catch (e) {
    $("embednote").textContent = e.message;
    return;
  }
  paintCatalog();
}

async function embedRun(words, args, options) {
  if (await run(cmd(words), args, options ? { options } : {})) await loadCatalog();
}

function catalogRow(m) {
  const state = m.running ? "running" : m.here ? "downloaded" : m.startable ? "not downloaded" : m.name === "bm25" ? "built in" : "not usable";
  const files = m.startable && m.name !== "bm25";
  return el("div", { className: "item" },
    el("div", { className: "line" }, el("span", { className: "name", textContent: m.name }), badge(state), m.chosen ? badge("chosen") : null,
      el("span", { className: "dim", textContent: [m.title, m.bytes ? size(m.bytes) : ""].filter(Boolean).join(", ") })),
    dim("License: " + m.license + (m.note ? ". " + m.note : "")),
    el("div", { className: "line" },
      files && !m.here ? button("Download", () => job("download", m.name), "small", fetching()) : null,
      files && m.here && m.choosable && !m.chosen ? button("Use", () => embedRun("embeddings use", [m.name]), "small", false, "the model that the pool, the diet and the databases take") : null,
      files && m.here ? button("Measure", () => job("embedbench", "", { extra: "" }).then(loadCatalog), "small") : null,
      files && m.here ? button("Tune", () => job("embedtune", m.name), "small", false, "the fastest threads and batch size") : null,
      files && m.here ? button("Add to the cluster", () => run(cmd("pool add"), [m.name]), "small", false, "a request that names this model starts it") : null,
      files && m.here && !m.running ? button("Delete", () => embedRun("embeddings delete", [m.name]), "small danger") : null),
    m.tuned ? dim("Tuned: " + m.tuned.threads + " threads" + (m.tuned.batch ? ", batch " + m.tuned.batch : "") + ", " + m.tuned.texts_per_second + " texts/s") : null);
}

function paintCatalog() {
  if (!embedFound) return;
  const { categories, models, again } = embedFound;
  $("embednote").textContent = again;
  paintKinds();
  redraw($("embedlist"), [models, fetching()], () => Object.entries(categories).flatMap(([id, title]) =>
    [el("h4", { textContent: title }), ...models.filter(m => m.category === id).map(catalogRow)]));
  choices($("embedtry").elements.model, models.filter(m => m.startable && m.running).map(m => m.name));
  const results = models.flatMap(m => m.bench);
  redraw($("embedresults"), results, () => results.length ? el("div", { style: "overflow-x:auto" }, el("table", {},
    el("tr", {}, ...["Model", "On", "Load s", "Texts/s", "Tokens/s", "RAM MiB", "Card MiB", "Right text first", "In the first three", "When"].map(t => el("th", { textContent: t }))),
    ...results.map(r => el("tr", {}, ...[r.model, r.where, r.load_seconds, r.texts_per_second, r.tokens_per_second || "?", r.ram_mib || "?", r.vram_mib || "-",
      r.hit_first + " of " + r.questions, r.hit_three + " of " + r.questions, r.at].map(t => el("td", { textContent: t })))))) : dim("Nothing measured yet."));
}

$("embedbenchall").onclick = () => job("embedbench").then(loadCatalog);
$("embedcheck").onclick = async () => { if (!busy) { await run(cmd("embeddings check"), []); view("Check of the servers", output.text); } };
$("embedtry").onsubmit = async event => {
  event.preventDefault();
  const form = event.target.elements, input = form.query.value.replace(/\n/g, " ") + "\n" + form.texts.value;
  const options = { stdin: true, json: true, ...(form.model.value ? { model: form.model.value } : {}) };
  try {
    const got = await api("/api/run", { command: cmd("embeddings compare").words, args: [], options, input });
    if (got.code) throw new Error(got.output.trim().split("\n").pop().replace(/^bun-engine: /, ""));
    const found = JSON.parse(got.output);
    $("embedhits").replaceChildren(dim(found.how + ", " + found.model), ...found.hits.map(h => el("div", { className: "line" },
      el("span", { className: "name", textContent: h.score }), el("span", { className: "grow", textContent: h.text }))));
  } catch (e) {
    $("embedhits").replaceChildren(el("p", { className: "bad", textContent: e.message }));
  }
};

// the engine at the top: the Sentence Transformers default, and the other engine (llama.cpp) named clearly
function paintEngine() {
  redraw($("embedengine"), 0, () => [
    el("div", { className: "engine default" },
      el("div", { className: "line" }, el("span", { className: "name grow", textContent: "Sentence Transformers" }), badge("default")),
      dim("The embeddings engine, on the processor. Once: \"embed --engine st --setup\" (PyTorch, a few GB). It brings llama.cpp's embedding tricks together \u2014 pooling, normalising, reranking, token vectors, base64 and Matryoshka.")),
    el("div", { className: "engine other" },
      el("div", { className: "line" }, el("span", { className: "name grow", textContent: "llama.cpp" }), badge("other engine")),
      dim("The other engine. Used with \"embed --engine llama\", and by itself when Sentence Transformers is not set up, the model is multimodal, or the model is a GGUF-only file.")),
  ]);
}

// one model from each of the five kinds, each with its own accent (style.css .kind-*). The whole catalogue is the list further down.
const KINDS = [
  ["dense", "Dense", "One vector a text, nearest by meaning. The everyday kind.", "Sentence Transformers, or llama.cpp"],
  ["sparse", "Sparse", "Matches on the words themselves (BM25). Good for names and exact terms.", "built in, no model"],
  ["multi", "Multi-vector", "A vector a token, matched by MaxSim (late interaction). Finer, larger.", "Sentence Transformers, or llama.cpp"],
  ["multimodal", "Multimodal", "Text and pictures in one space.", "llama.cpp only"],
  ["rerank", "Reranker", "Not an embedding: reads the question and a text together and puts the best first.", "Sentence Transformers, or llama.cpp"],
];

function paintKinds() {
  if (!embedFound) return;
  const { models } = embedFound;
  redraw($("embedkinds"), [models, fetching()], () => KINDS.map(([id, title, what, engine]) => {
    const list = models.filter(m => m.category === id);
    const rep = list.find(m => m.chosen) || list.find(m => m.startable) || list[0];
    const mark = !rep ? "" : rep.running ? "running" : rep.here ? "downloaded" : rep.startable ? "not downloaded" : rep.name === "bm25" ? "built in" : "not usable";
    return el("div", { className: "kind kind-" + id },
      el("div", { className: "line" }, el("span", { className: "tag grow", textContent: title }), mark ? badge(mark) : null),
      dim(what),
      rep ? el("div", { className: "line" }, el("span", { className: "name grow", textContent: rep.name }),
        rep.startable && !rep.here && rep.name !== "bm25" ? button("Get", () => job("download", rep.name), "small", fetching()) : null) : null,
      dim("Engine: " + engine));
  }));
}

function paintEmbeddings() {
  if (document.body.dataset.at !== "embeddings") { embedRead = 0; return; }
  if (Date.now() - embedRead > 10000) loadCatalog();
  paintEngine();
  paintEmbedModel();
  paintRerank();
  paintConnections();
  paintUsers();
}
