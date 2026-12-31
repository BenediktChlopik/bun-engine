// ---- J-Space: what was built of it, what is there on this PC, and what is missing ("bun-engine jspace --json", scripts/cli/cli_jspace.py)
let jspaceSeen = "", jspaceData = null;
const jspaceOpened = new Set();

function jspacePart(p) {
  const box = el("div", { className: "text" }, el("p", { textContent: p.help }),
    el("p", { className: "dim" }, el("b", { textContent: "Tried: " }), p.proof + ". ", el("b", { textContent: "On this PC: " }), p.now.text + "."), el("pre", { textContent: p.code }));
  for (const a of p.actions || []) {
    const input = el("input", { className: "grow", placeholder: a.hint, required: true, aria: { label: a.ask } }), form = el("form", { className: "line" }, input, el("button", { type: "submit", textContent: a.label, disabled: busy }));
    form.onsubmit = event => { event.preventDefault(); job(a.job, input.value.trim()); };
    box.append(form);
  }
  return el("details", { className: "group", open: jspaceOpened.has(p.id), ontoggle: event => jspaceOpened[event.target.open ? "add" : "delete"](p.id) },
    el("summary", {}, el("b", { textContent: p.label }), el("span", { className: p.now.ready ? "set" : "", textContent: p.now.text.split(/[;(]/)[0] })), box);
}

async function loadJSpace() {
  try {
    jspaceData = JSON.parse(await read("jspace", [], { json: true }));
  } catch (e) {
    $("jspaceshort").textContent = e.message;
    return;
  }
  $("jspaceshort").textContent = jspaceData.short;
  redraw($("jspaceparts"), jspaceData.parts, () => jspaceData.parts.map(jspacePart));
  redraw($("jspacemissing"), jspaceData.missing, () => el("div", { className: "text" }, el("h3", { textContent: "Not built (issue #120)" }),
    el("ul", {}, ...jspaceData.missing.map(x => el("li", { textContent: x }))), el("p", {}, el("a", { href: jspaceData.url, target: "_blank", rel: "noopener noreferrer", textContent: "The document" }))));
}

// read again as the JEPA page does: after a job or a server changed, and every ten seconds while shown; not while somebody types there
function paintJSpace() {
  const now = JSON.stringify([Object.values(state.jobs).map(j => [j.kind, j.state]), Object.entries(state.services).map(([n, s]) => [n, s.state]),
    document.body.dataset.at === "jspace" && Math.floor(Date.now() / 10000)]);
  if (now === jspaceSeen || $("jspaceparts").contains(document.activeElement)) return;
  jspaceSeen = now;
  loadJSpace();
}
