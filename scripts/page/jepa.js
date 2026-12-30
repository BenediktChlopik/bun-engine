// ---- JEPA: what uses it, what is there on this PC, and the chapters of the documents ("bun-engine jepa --json", scripts/cli/cli_jepa.py)
let jepaSeen = "";
const opened = new Set();  // the parts that stay open when they are drawn again

// **bold**, `code` and [text](address) of the documents, as nodes; anything else stays the text it is
function inline(text) {
  const out = [], mark = /\*\*(.+?)\*\*|`([^`]+)`|\[((?:[^[\]]|\[[^\]]*\])*)\]\((https?:\/\/[^)\s]+)\)|(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])/g;
  let at = 0;
  for (const m of text.matchAll(mark)) {
    out.push(text.slice(at, m.index), m[1] ? el("b", {}, ...inline(m[1])) : m[2] ? el("code", { textContent: m[2] }) : m[4] ? el("a", { href: m[4], target: "_blank", rel: "noopener noreferrer" }, ...inline(m[3])) : el("em", {}, ...inline(m[5])));
    at = m.index + m[0].length;
  }
  return [...out, text.slice(at)].filter(x => x !== "");
}

function table(rows) {
  const long = rows.some(r => r.slice(1).some(c => c.length > 60));
  const row = (cells, tag) => el("tr", {}, ...cells.map(c => el(tag, {}, ...inline(c))));
  return el("div", { className: "table" }, el("table", { className: long ? "long" : "" }, el("thead", {}, row(rows[0], "th")), el("tbody", {}, ...rows.slice(1).map(r => row(r, "td")))));
}

function block(b) {
  if (b.h) return el("h3", {}, ...inline(b.h));
  if (b.p) return el("p", {}, ...inline(b.p));
  if (b.code) return el("pre", { textContent: b.code });
  if (b.table) return table(b.table);
  if (b.tasks) return el("ul", { className: "tasks" }, ...b.tasks.map(([done, text]) => el("li", {}, el("span", { textContent: done ? "☑" : "☐", aria: { label: done ? "done" : "open" } }), el("span", {}, ...inline(text)))));
  return el(b.steps ? "ol" : "ul", {}, ...(b.steps || b.list).map(text => el("li", {}, ...inline(text))));
}

function jepaPart(p) {
  const buttons = el("div", { className: "line" }), box = el("div", { className: "text" }, el("p", { textContent: p.help }),
    el("p", { className: "dim" }, el("b", { textContent: "Tried: " }), p.proof + ". ", el("b", { textContent: "On this PC: " }), p.now.text + "."), p.now.table ? table(p.now.table) : null, buttons);
  const ready = {};
  for (const x of jepaData.parts) ready[x.id] = ready[x.id === "listener" ? "ear" : x.id] = x.now.ready;
  const forms = [];
  for (const a of p.actions) {
    if (a.until && ready[a.until] || a.after && !ready[a.after]) continue;
    const go = name => job(a.job, name || a.name, a.words ? { extra: a.words.join(" ") } : {});
    if (!a.ask) { buttons.append(button(a.label, () => go())); continue; }
    const input = el("input", { className: "grow", placeholder: a.hint, required: true, aria: { label: a.ask } }), form = el("form", { className: "line" }, input, el("button", { type: "submit", textContent: a.label, disabled: busy }));
    form.onsubmit = event => { event.preventDefault(); go(input.value.trim()); };
    forms.push(form);
  }
  buttons.before(...forms);
  if (!buttons.childElementCount) buttons.remove();
  return el("details", { className: "group", open: opened.has(p.id), ontoggle: event => opened[event.target.open ? "add" : "delete"](p.id) },
    el("summary", {}, el("b", { textContent: p.label }), el("span", { className: p.now.ready ? "set" : "", textContent: p.now.text.split(/[;,]/)[0] })), box);
}

let jepaData = null;

async function loadJepa() {
  try {
    jepaData = JSON.parse(await read("jepa", [], { json: true }));
  } catch (e) {
    $("jepashort").textContent = e.message;
    return;
  }
  $("jepashort").textContent = jepaData.short;
  redraw($("jepaparts"), jepaData.parts, () => jepaData.parts.map(jepaPart));
  if (!$("jepachapters").childElementCount) $("jepachapters").replaceChildren(...jepaData.chapters.map(c => {
    const node = el("details", { className: "group" }, el("summary", {}, el("b", { textContent: c.label })));
    node.ontoggle = () => {  // built when it is opened: there is much of it
      if (node.open && node.childElementCount === 1) node.append(el("div", { className: "text" }, ...c.blocks.map(block), el("p", {}, el("a", { href: c.url, target: "_blank", rel: "noopener noreferrer", textContent: "The document" }))));
    };
    return node;
  }));
}

// read again when a job or a server has begun or ended, or a file has come, and every ten seconds while the page is shown; not while somebody types there
function paintJepa() {
  const now = JSON.stringify([Object.values(state.jobs).map(j => [j.kind, j.state]), Object.entries(state.services).map(([n, s]) => [n, s.state]), state.qwen4.extras,
    document.body.dataset.at === "jepa" && Math.floor(Date.now() / 10000)]);
  if (now === jepaSeen || $("jepaparts").contains(document.activeElement)) return;
  jepaSeen = now;
  loadJepa();
}
