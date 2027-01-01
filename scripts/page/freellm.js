// ---- FreeLLM: free models of providers on the internet behind a proxy on this PC (#144, "bun-engine freellm"). Off until a provider is switched on and has a
// key. A key goes to the server in the body of a request, never in an address or a command, and never comes back: of the saved keys the page learns
// the labels, how many there are and what the last check said. Only on the PC itself (web.py).
// Names that a provider or its answers send are put in as text, never as markup.
const freellmRows = new Map();  // id: { node, update }; built once, so that a key that is being typed stays
let freellmGot = null, freellmAsked = 0;

async function freellmLoad() {
  freellmAsked = Date.now();
  try {
    freellmGot = await api("/api/freellm");
    freellmPaint();
  } catch (e) {
    $("freellmstate").textContent = e.message;
    $("freellmstate").className = "bad";
  }
}

async function freellmDo(body) {
  $("freellmsaid").textContent = "…";
  $("freellmsaid").className = "dim";
  try {
    const got = await api("/api/freellm", body);
    $("freellmsaid").textContent = got.message.replace(/bun-engine: /g, "") || "Done";
    $("freellmsaid").className = got.ok ? "dim" : "bad";
  } catch (e) {
    $("freellmsaid").textContent = e.message;
    $("freellmsaid").className = "bad";
  }
  freellmLoad();
}

function freellmKeys(id, p) {
  // the saved keys of a provider: label and what the last check said, each with its own Check and Remove. The key itself is never here
  return p.saved.map(k => {
    const c = k.checked;
    const said = el("span", { className: c && !c.ok ? "bad" : "dim", textContent: c ? (c.ok ? "checked " : "failed ") + c.at + ": " + c.said : "not checked" });
    const check = button("Check", () => freellmDo({ do: "check", provider: id, label: k.label }));
    check.disabled = !p.on;
    check.title = p.on ? "Sends the key, and nothing else, to " + p.host : "Switch the provider on first";
    const remove = button("Remove key", () => confirm("Remove the key \"" + k.label + "\" of " + p.title + " from this PC?")
      && freellmDo({ do: "remove", provider: id, label: k.label }), "danger");
    return el("div", { className: "line" }, el("span", { textContent: "Key \"" + k.label + "\"" }), said, check, remove);
  });
}

function freellmRow(id) {
  const name = el("strong", {}), said = el("span", { className: "dim" }), note = el("p", { className: "dim" }), last = el("p", { className: "dim" });
  const cost = el("p", { className: "dim" }), terms = el("p", { className: "dim" });
  const page = el("a", { target: "_blank", rel: "noreferrer", textContent: "Keys at the provider" });
  const onoff = el("button", { type: "button" }), keys = el("div", {}), several = el("p", { className: "dim" });
  const label = el("input", { type: "text", name: "label", maxLength: 24, autocomplete: "off", spellcheck: false, placeholder: "label (optional)" });
  const field = el("input", { type: "password", name: "key", className: "grow", autocomplete: "off", spellcheck: false });
  const save = el("button", { type: "submit", textContent: "Save key" });
  const form = el("form", { className: "line" }, label, field, save);
  form.onsubmit = event => {
    event.preventDefault();
    const key = field.value.trim(), as = label.value.trim();
    field.value = label.value = "";  // not left standing on the screen
    if (key) freellmDo({ do: "key", provider: id, key, label: as });
  };
  const node = el("div", { className: "item" }, el("div", { className: "line" }, name, said, onoff), note, cost, terms, page, keys, form, several, last);
  const update = p => {
    const count = p.saved.length;
    name.textContent = p.title;
    said.textContent = (p.on ? "on since " + p.on : "off") + " · " + (count > 1 ? count + " keys saved" : count ? "key saved" : "no key") + " · " + p.host;
    note.textContent = p.note;
    note.hidden = !p.note;
    page.href = p.keys;
    cost.textContent = "Cost: " + p.cost;
    redraw(terms, [p.says, p.terms], () => ["Terms, read on " + freellmGot.terms_read + ": " + p.says + ". ",
      ...p.terms.map((url, i) => el("a", { href: url, target: "_blank", rel: "noreferrer", textContent: "[source " + (i + 1) + "] " }))]);
    redraw(keys, [p.saved, p.on], () => freellmKeys(id, p));
    label.setAttribute("aria-label", "A label of your choice for this key of " + p.title);
    field.setAttribute("aria-label", "Your key of " + p.title);
    field.placeholder = count ? "a further key of " + p.title : "your own key of " + p.title;
    save.textContent = count ? "Add key" : "Save key";
    form.hidden = count >= freellmGot.most;
    several.textContent = count > 1 ? "Tried in this order; the next one when one is refused or over its limit. Limits hold per account: see above." : "";
    several.hidden = count < 2;
    last.textContent = [p.rests && "Waiting: " + p.rests, p.last && "Last: " + p.last].filter(Boolean).join(" · ");
    last.hidden = !last.textContent;
    onoff.textContent = p.on ? "Switch off" : "Switch on";
    onoff.className = p.on ? "" : "main";
    onoff.onclick = () => (p.on || confirm("Switch " + p.title + " on?\n\nPrompts, code, file contents and tool results that you ask of FreeLLM may then go to " + p.host
      + ". Read its terms on training, storage and country first: the summary here is short and not legal advice.")) && freellmDo({ do: p.on ? "off" : "on", provider: id });
  };
  return { node, update };
}

function freellmUse(usage) {
  const table = (title, rows) => {
    if (!rows.length) return dim(title + ": nothing");
    const cells = (tag, values) => el("tr", {}, ...values.map(v => el(tag, { textContent: v })));
    const all = el("table", {}, cells("th", ["Provider", "Key", "Model", "Who", "Requests", "Tokens read", "Tokens written"]),
      ...rows.map(r => cells("td", [r.provider, r.key === "-" ? "–" : r.key, r.model, r.agent, r.requests, r.counted ? r.read : "–", r.counted ? r.written : "–"])));
    return el("div", { className: "text" }, el("h4", { textContent: title }), el("div", { className: "table" }, all));
  };
  return [table("Today", usage.today), table("All together", usage.total)];
}

function freellmPaint() {
  const got = freellmGot;
  if (!got || !spec || !state) return;
  const server = state.services.freellm, ready = got.providers.some(p => p.on && p.key), joined = got.cluster;
  const built = { ok: "built", old: "has to be built again", missing: "not built yet (needs Go)" }[got.built];
  $("freellmstate").textContent = "Proxy: " + built + " · server: " + (server ? server.state : "off") + " · cluster: "
    + (joined ? "model \"" + joined.name + "\", " + joined.chats + " chats at once" + (joined.wait ? ", waits up to " + joined.wait + " s" : "") + (joined.for ? ", for " + joined.for.join(", ") : "") : "not in it");
  $("freellmstate").className = "dim";
  redraw($("freellmdo"), [got.built, Boolean(server), ready, Boolean(joined)], () => [
    got.built === "ok" ? null : button("Build the proxy", () => job("freellm"), "main"),
    server ? button("Stop", () => run(cmd("stop"), ["freellm"]).then(freellmLoad), "danger")
      : button("Start", () => run(cmd("start"), ["freellm"]).then(freellmLoad), "main", got.built !== "ok" || !ready),
    joined ? button("Take out of the cluster", () => freellmDo({ do: "uncluster" })) : null]);
  $("freellmcluster").hidden = !ready;
  for (const p of got.providers) {
    let row = freellmRows.get(p.id);
    if (!row) {
      freellmRows.set(p.id, row = freellmRow(p.id));
      $("freellmproviders").append(row.node);
    }
    row.update(p);
  }
  redraw($("freellmuse"), got.usage, () => freellmUse(got.usage));
}

$("freellmcluster").onsubmit = event => {
  event.preventDefault();
  const fields = event.target.elements;
  freellmDo({ do: "cluster", chats: fields.chats.value, for: fields.people.value.trim(), wait: fields.wait.value });
};

// while the tab is open: what the proxy and the counts say now
const freellmOpen = () => location.hash === "#/freellm";
addEventListener("hashchange", () => { if (freellmOpen()) freellmLoad(); });
setInterval(() => { if (freellmOpen() && state && Date.now() - freellmAsked >= 5000) freellmLoad(); }, 1000);
