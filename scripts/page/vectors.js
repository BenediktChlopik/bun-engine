// ---- "Embeddings": your sources as databases of embeddings (scripts/cli/cli_sources.py). This page only runs "bun-engine sources ...". Texts and questions
// go to the command's standard input; names and texts of a database are put in as text, never as markup.
const vectorBoxes = new Map();  // "name kind": { node, update } of one database; built once, so that what is typed stays
let vectorsRead = 0;  // when the list was last read; 0: read it at the next paint
const FILE_MOST = 2 * 1024 * 1024;
const CONTEXT_WARN = "A context database gets the questions and answers of your chats, not encrypted, on this PC. Switch it on?";

// a command that changes something: the list is read again after it
function vectorRun(c, args, more = {}) {
  vectorsRead = 0;
  return run(c, args, more);
}

function vectorHit(h) {
  return el("div", { className: "item" }, el("p", { className: "dim", textContent: h.score.toFixed(2) + " · " + h.source }), el("pre", { textContent: h.text }));
}

function vectorSearch(name) {
  const input = el("input", { className: "grow", required: true, placeholder: "a question, as you would ask the model", autocomplete: "off", aria: { label: "Search " + name } });
  const found = el("div", {}), form = el("form", { className: "line" }, input, el("button", { type: "submit", textContent: "Search" }));
  form.onsubmit = async event => {
    event.preventDefault();
    found.replaceChildren(dim("Searching …"));
    try {
      const got = JSON.parse((await api("/api/run", { command: cmd("sources search").words, args: [name], options: { stdin: true, json: true }, input: input.value })).output);
      const how = { meaning: "by meaning and words", words: "by words only: no embedding model runs, or there are no vectors yet", tool: "as the tool says" }[got.by];
      found.replaceChildren(dim(plural(got.hits.length, "hit") + ", " + how), ...got.hits.map(vectorHit));
    } catch (e) {
      found.replaceChildren(el("p", { className: "bad", textContent: "Not searched: " + e.message }));
    }
  };
  return el("div", {}, el("h4", { textContent: "Search" }), form, found);
}

function vectorSettings(name) {
  const field = (label, hint, step) => el("label", {}, label, el("input", { type: "number", step, placeholder: hint, aria: { label: label + ", " + name } }));
  const hits = field("Hits", "8", "1"), least = field("From score", "0.55", "any"), tokens = field("Tokens at most", "no limit of its own", "1");
  const kind = el("select", { aria: { label: "What goes into " + name } }, el("option", { value: "main", textContent: "Main: only what you put in" }),
    el("option", { value: "context", textContent: "Context: from chats, may be wrong" }));
  const sparse = el("select", { aria: { label: "Order of what is found in " + name } }, el("option", { value: "none", textContent: "Order: meaning and shared words" }),
    el("option", { value: "bm25", textContent: "Order: meaning and BM25" }));
  const multi = el("select", { aria: { label: "Order by token vectors in " + name } }, el("option", { value: "none", textContent: "No token vectors" }),
    el("option", { value: "colbert", textContent: "Order: token vectors (ColBERT, MaxSim)" }));
  const vform = el("select", { aria: { label: "Vectors for the search in " + name } }, el("option", { value: "full", textContent: "Vectors: full" }),
    el("option", { value: "int8", textContent: "Vectors: int8, a quarter of the RAM" }), el("option", { value: "binary", textContent: "Vectors: binary first, faster" }));
  const share = field("Per cent of the window at most", "no limit of its own", "1"), weight = field("Priority (1 to 10)", "1", "1");
  const choice = (what, options) => el("select", { aria: { label: what + ", " + name } }, ...options.map(([value, textContent]) => el("option", { value, textContent })));
  const mode = choice("Which hits", [["default", "Hits: as the diet is set"], ["best", "Hits: always the best ones"], ["near", "Hits: only near enough"]]);
  const rerank = choice("Reranker", [["on", "Reranker: if the diet runs it"], ["off", "Reranker: not for this one"]]);
  const form = el("form", { className: "line" }, kind, sparse, vform, multi, mode, rerank, hits, least, tokens, share, weight, el("button", { type: "submit", textContent: "Save settings" }));
  const inputs = [hits, least, tokens, share, weight].map(l => l.querySelector("input"));
  form.onsubmit = event => {
    event.preventDefault();
    const [h, l, t, p, w] = inputs.map(i => i.value.trim() || "default");
    if (kind.value === "context" && kind.dataset.saved !== "context" && !confirm(CONTEXT_WARN)) return;
    for (const i of inputs) i.blur();
    kind.blur();
    vectorRun(cmd("sources set"), [name], { options: { kind: kind.value, hits: h, least: l, tokens: t, sparse: sparse.value, vectors: vform.value, multi: multi.value, share: p, weight: w, mode: mode.value, rerank: rerank.value } });
  };
  const update = s => {
    kind.dataset.saved = s.role;
    if (form.contains(document.activeElement)) return;
    kind.value = s.role;
    sparse.value = s.sparse || "none";
    vform.value = s.vectors || "full";
    multi.value = s.multi || "none";
    mode.value = s.mode || "default";
    rerank.value = s.rerank || "on";
    [s.hits, s.least, s.tokens, s.share, s.weight].forEach((v, i) => { inputs[i].value = v === null ? "" : v; });
  };
  return { node: el("div", {}, el("h4", { textContent: "Settings" }), form, dim("Token vectors need the server embed-colbert and the running context diet, which makes them. Never tried with the real model."), dim("Empty: as usual. \"From score\" is how similar a found piece has to be to the question: higher gives fewer, closer pieces; it does not make answers right. Priority N: N pieces in each turn. All databases together get at most the diet's common budget. The search below shows hits and their scores.")), update };
}

// files as the browser reads them: only UTF-8 text goes on
async function vectorFiles(name, picker, said) {
  const files = [...picker.files];
  picker.value = "";
  const left = [];
  for (const file of files) {
    let text;
    try {
      if (file.size > FILE_MOST) throw new Error("larger than 2 MiB");
      text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
    } catch (e) {
      left.push(file.name + " (" + (file.size > FILE_MOST ? e.message : "not text") + ")");
      continue;
    }
    said.textContent = "Writing " + file.name + " …";
    if (!await vectorRun(cmd("sources put"), [name], { options: { doc: file.name, stdin: true }, input: text })) left.push(file.name);
  }
  said.textContent = left.length ? "Not written: " + left.join(", ") : plural(files.length, "file") + " written";
}

function vectorFill(name) {
  const doc = el("input", { required: true, placeholder: "name of the document, such as notes.md", autocomplete: "off", aria: { label: "Document name" } });
  const text = el("textarea", { required: true, rows: 5, placeholder: "Text", aria: { label: "Text of the document" } });
  const picker = el("input", { type: "file", multiple: true }), said = el("p", { className: "dim", aria: { live: "polite" } });
  const form = el("form", {}, doc, text, el("div", { className: "line" }, el("button", { type: "submit", className: "main", textContent: "Write text" }),
    el("label", { className: "filepick" }, "Add text files", picker)));
  form.onsubmit = async event => {
    event.preventDefault();
    if (await vectorRun(cmd("sources put"), [name], { options: { doc: doc.value.trim(), stdin: true }, input: text.value })) form.reset();
  };
  picker.onchange = () => vectorFiles(name, picker, said);
  return el("div", {}, el("h4", { textContent: "Add" }), form, said, dim("A document with the same name is replaced."));
}

function vectorDocuments(name) {
  const list = el("div", {});
  const open = async doc => view(name + " · " + doc, JSON.parse(await read("sources show", [name], { doc, json: true })).text);
  const row = d => el("div", { className: "line" }, el("span", { className: "grow", textContent: d.doc }), el("span", { className: "dim", textContent: plural(d.pieces, "piece") + ", " + count(d.characters) + " characters" }),
    button("View", () => open(d.doc).catch(e => tell(e.message, true)), "small"),
    button("Delete", () => confirm("Delete the document " + d.doc + " from " + name + "?") && vectorRun(cmd("sources drop"), [name], { options: { doc: d.doc } }), "small danger"));
  const load = async () => {
    try {
      const got = JSON.parse(await read("sources show", [name], { json: true }));
      list.replaceChildren(...(got.length ? got.slice(0, 200).map(row) : [dim("Empty")]), ...(got.length > 200 ? [dim("and " + (got.length - 200) + " more: bin/bun-engine sources show " + name)] : []));
    } catch (e) {
      list.replaceChildren(dim(e.message));
    }
  };
  return { node: el("div", {}, el("h4", { textContent: "Documents" }), list), load };
}

// the key is read only when it is asked for, and does not go through run(): it is not to stand in the page's log
function vectorKey(name) {
  const shown = el("input", { readOnly: true, className: "grow", placeholder: "not shown", aria: { label: "Key of " + name } });
  const call = async c => {
    try {
      const got = await api("/api/run", { command: c.words, args: [name] });
      if (got.code) throw new Error(got.output.trim());
      shown.value = got.output.trim().split("\n").pop().replace(/^key\s*:\s*/, "");
    } catch (e) {
      tell(e.message, true);
    }
  };
  return el("div", {}, el("h4", { textContent: "Key for tools" }), el("div", { className: "line" }, shown, button("Show", () => call(cmd("sources key")), "small"),
    button("Copy", () => shown.value && copy(shown.value), "small"),
    button("New key", () => confirm("A new key for " + name + "? Tools that use the old one stop working.") && call(cmd("sources renew")), "small danger")));
}

let lastPut = {};  // {database: pieces in the last request}, numbers only

function vectorBox(s, port) {
  const { name, kind } = s, pushed = kind === "pushed";
  const summary = el("span", { className: "dim" }), flip = el("input", { type: "checkbox", aria: { role: "switch" } }), address = el("code", {});
  flip.onchange = async () => { if (!await vectorRun(flip.checked ? cmd("sources on") : cmd("sources off"), [name])) flip.checked = !flip.checked; };
  const settings = vectorSettings(name), documents = pushed ? vectorDocuments(name) : null;
  const http = pushed ? el("p", { className: "dim" }, "HTTP (needs the key): ", address, " · also …/search and …/jepa (docs/vectors.md)") : null;
  const node = el("details", { className: "card" }, el("summary", {}, el("b", { textContent: name }), " ", summary),
    el("label", { className: "toggle" }, flip, el("span", { textContent: "The model gets what fits from this database" })),
    pushed ? vectorFill(name) : dim("Asked at " + s.url), vectorSearch(name), documents && documents.node, settings.node, pushed ? vectorKey(name) : null, http,
    el("div", { className: "line" }, button("Delete database", () => vectorRun(cmd("sources remove"), [name]), "danger")));
  let filled = "", seen = s;
  const fill = () => {
    const now = seen.documents + "/" + seen.pieces;
    if (node.open && documents && now !== filled) { filled = now; documents.load(); }
  };
  node.ontoggle = fill;
  const update = (next, changed) => {
    seen = next;
    flip.checked = next.on;
    summary.textContent = (next.on ? "" : "off · ") + (next.role === "context" ? "context, from chats · " : "main · ") + (pushed ? plural(next.documents, "document") + ", " + plural(next.pieces, "piece") + (next.pending ? ", " + next.pending + " without a vector yet" : "") : "a tool that is asked")
      + (lastPut[name] ? " · " + plural(lastPut[name], "piece") + " in the last request" : "");
    address.textContent = "http://127.0.0.1:" + port + "/v1/sources/" + name;
    settings.update(next);
    if (changed) filled = "";  // a document may have been replaced by one as long
    fill();
  };
  return { node, update };
}

// connections (bun-engine sources access...): any number of programs and tools, each with its own key, to any number of databases
const accessBox = el("div", {});

async function loadAccess(names) {
  if (!accessBox.isConnected) $("vectorlist").after(accessBox);
  if (accessBox.contains(document.activeElement)) return;
  let got;
  try {
    got = JSON.parse(await read("sources access", [], { json: true }));
  } catch (e) {
    return accessBox.replaceChildren(dim(e.message));
  }
  const save = (name, boxes, more = {}) => vectorRun(cmd("sources access-set"), [name], { options: Object.assign({ sources: boxes.filter(b => b.checked).map(b => b.value).join(",") || "," }, more) });
  const limits = c => [["tokens", "Tokens at most", "common budget"], ["share", "Per cent of the window at most", "no limit"], ["least", "Lowest similarity", "as each database"], ["hits", "Hits per database", "as each database"]]
    .map(([id, label, hint]) => [id, el("input", { type: "number", step: "any", placeholder: hint, value: c[id] == null ? "" : c[id], aria: { label: label + ", " + c.name } }), label]);
  const pick = has => names.map(n => el("input", { type: "checkbox", value: n, checked: has.includes(n) }));
  const ticks = boxes => el("div", { className: "line" }, ...boxes.map(b => el("label", { className: "check" }, b, b.value)));
  const one = c => {
    const boxes = pick(c.sources), shown = el("input", { readOnly: true, className: "grow", placeholder: "not shown", aria: { label: "Key of " + c.name } });
    const key = async () => {  // not through run(): a key is not to stand in the page's log
      const r = await api("/api/run", { command: cmd("sources access-key").words, args: [c.name] });
      shown.value = r.code ? "" : r.output.trim().split("\n").pop().replace(/^key\s*:\s*/, "");
    };
    const own = limits(c), rerank = el("input", { type: "checkbox", checked: c.rerank !== "off" });
    const more = () => Object.assign(Object.fromEntries(own.map(([id, input]) => [id, input.value.trim() || "default"])), { rerank: rerank.checked ? "on" : "off" });
    return el("details", { className: "card" }, el("summary", {}, el("b", { textContent: c.name }), " ", el("span", { className: "dim", textContent: plural(c.sources.length, "database") })),
      ticks(boxes), el("div", { className: "line" }, ...own.map(([, input, label]) => el("label", {}, label, input)), el("label", { className: "check" }, rerank, "Reranker (if the diet runs it)")),
      el("div", { className: "line" }, button("Save", () => save(c.name, boxes, more()), "small"), shown, button("Show key", () => key().catch(e => tell(e.message, true)), "small"),
        button("New key", () => confirm("A new key for " + c.name + "? The old one stops working.") && vectorRun(cmd("sources access-renew"), [c.name]), "small danger"),
        button("Delete", () => confirm("Delete the connection " + c.name + "?") && vectorRun(cmd("sources access-remove"), [c.name]), "small danger")));
  };
  const name = el("input", { required: true, placeholder: "name of a program or tool", autocomplete: "off", aria: { label: "Name of the new connection" } }), fresh = pick([]);
  const form = el("form", {}, name, ticks(fresh), el("button", { type: "submit", textContent: "Add connection" }));
  form.onsubmit = event => { event.preventDefault(); name.blur(); save(name.value.trim(), fresh); };
  accessBox.replaceChildren(el("h3", { textContent: "Connections" }),
    dim("A program or tool with its own key uses the ticked databases only: over HTTP, and in chats through the context diet. Agents of the cluster tick theirs on the page Agents. An outside search tool is a database itself (\"Asked at\", this PC only)."),
    ...got.map(one), form);
}

async function loadVectors(changed) {
  vectorsRead = Date.now();
  let got;
  try {
    got = JSON.parse(await read("sources list", [], { json: true }));
  } catch (e) {
    $("vectorsnone").textContent = e.message;
    return;
  }
  try { lastPut = (JSON.parse(await read("sources inserted", [], { json: true })) || {}).by || {}; } catch (e) { lastPut = {}; }
  const keep = new Set(got.sources.map(s => s.name + " " + s.kind));
  for (const [id, box] of vectorBoxes) if (!keep.has(id)) { box.node.remove(); vectorBoxes.delete(id); }
  for (const s of got.sources) {
    const id = s.name + " " + s.kind;
    if (!vectorBoxes.has(id)) { vectorBoxes.set(id, vectorBox(s, got.port)); $("vectorlist").append(vectorBoxes.get(id).node); }
    vectorBoxes.get(id).update(s, changed);
  }
  $("vectorsnone").textContent = got.sources.length ? "" : "No database yet.";
  loadAccess(got.sources.map(s => s.name));
}

// read when the page is opened, after a command, and every ten seconds while it is shown
function paintVectors() {
  if (document.body.dataset.at !== "embeddings") { vectorsRead = 0; return; }
  const diet = state.services.diet, on = runs(diet);
  $("vectorsnow").textContent = on ? "The context diet runs" + (diet.url ? " at " + diet.url : "") + ": tools reach the databases there, and its model gets what fits."
    : "The context diet does not run: no tool reaches a database over HTTP and no new vectors are made. Start it on the page Tools, or: bin/bun-engine start diet --url http://127.0.0.1:8080/v1";
  for (const b of $("vectors").querySelectorAll("button")) b.disabled = busy;
  if (!busy && Date.now() - vectorsRead > 10000) loadVectors(!vectorsRead);
}

$("vectornew").onsubmit = async event => {
  event.preventDefault();
  const { database, url, kind } = event.target.elements;
  if (kind.value === "context" && !confirm(CONTEXT_WARN)) return;
  const options = Object.assign({ kind: kind.value }, url.value.trim() ? { url: url.value.trim() } : {});
  if (await vectorRun(cmd("sources add"), [database.value.trim()], { options })) event.target.reset();
};
