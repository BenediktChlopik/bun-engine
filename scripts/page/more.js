// ---- the other models, the pool and the tools. Nothing here names a command: servers, buttons and forms are made from the tool's table.
const SHOWN_STATE = ["version", "services", "pool", "cards", "pc_cards", "cluster", "chats", "loaded", "foreign", "autostart", "jobs", "qwen4", "nightshift", "nightshift_lossy", "autoupdate", "releases", "telemetry metrics", "telemetry logs", "telemetry send", "tuneupdate", "voice"];  // of "status --json"; anything new is listed as it is
const serverRows = {}, modelLive = {};

const offered = () => spec.commands.filter(c => c.web && !c.own);
const source = c => c.args.length ? c.args[0].from : null;  // whether it names a server, a model or a card pool
const inRows = (c, from) => source(c) === from && !c.pick && !c.options.some(o => o.required);  // a button beside each of them
const choosable = c => c.options.filter(o => o.web);
const hasFields = c => c.args.length > 0 || choosable(c).length > 0 || Boolean(c.extra);
const isForm = c => source(c) === null ? hasFields(c) && !c.reads
  : source(c) !== "servers" ? !inRows(c, source(c)) || choosable(c).some(o => !o.button) || Boolean(c.extra)
  : !inRows(c, "servers");
const style = c => c.danger ? "danger" : c.when === "stopped" || c.when === "unloaded" ? "main" : "";
const plain = () => offered().filter(c => source(c) === null && (!hasFields(c) || c.reads));  // needs nothing: just a button
const inPool = c => c.words[0] === "pool";
// a description: its first sentence, the rest behind it
function about(text) {
  const at = text.indexOf(". ");
  if (at < 0 || text.length < 90) return el("small", { className: "about", textContent: text });
  return el("details", { className: "about" }, el("summary", { textContent: text.slice(0, at + 1) }), el("small", { textContent: text.slice(at + 2) }));
}
const shown = name => name === "pool" ? "cluster" : name;  // the tool shows the pool's words as "cluster"
const badge = text => el("span", { className: "badge " + text.split(" ")[0], textContent: text });
const simple = c => button(c.label, () => c.reads ? view(c.label, "…", () => read(c.words.join(" "))) : run(c, []), style(c), false, c.help);

// ---- fields, as the table describes them
function choices(select, names) {
  if (select.dataset.names === JSON.stringify(names)) return;
  if (select.tagName === "FIELDSET") {
    const ticked = [...select.querySelectorAll("input:checked")].map(i => i.value);
    select.replaceChildren(...names.map(n => el("label", { className: "check" }, el("input", { type: "checkbox", value: n, checked: ticked.includes(n) }), n)));
  } else {
    const picked = select.value;
    select.replaceChildren(el("option", { value: "", textContent: "–" }), ...names.map(n => el("option", { value: n, textContent: n })));
    select.value = names.includes(picked) ? picked : "";
  }
  select.dataset.names = JSON.stringify(names);
}

// a list to pick from: fixed, or of the servers, models or card pools there are. Several of them: a box to tick for each
function picker(name, from, required = false, multiple = false) {
  if (multiple) {
    const box = el("fieldset", { className: "checks" });
    box.dataset.from = from;
    box.dataset.name = name;
    return box;
  }
  const select = el("select", { name, required });
  if (Array.isArray(from)) choices(select, from);
  else select.dataset.from = from;
  return select;
}

function labelled(o) {
  const input = o.value === null ? el("input", { type: "checkbox", name: o.name }) : o.choices ? picker(o.name, o.choices, o.required)
    : el("input", { name: o.name, placeholder: o.hint || o.value, required: o.required });
  return o.value === null ? el("label", { className: "check" }, input, o.label || o.name) : el("label", {}, o.label || o.name, input);
}

// what was typed for a command, out of the row or form it belongs to
function values(c, box) {
  const options = {};
  for (const o of choosable(c)) {
    const node = box.querySelector('[name="' + o.name + '"]');
    if (!node) continue;
    if (o.value === null) { if (node.checked) options[o.name] = true; }
    else if (node.value.trim()) options[o.name] = node.value.trim();
  }
  const extra = box.querySelector('[name="--"]');
  return { options, extra: c.extra && extra ? extra.value : "" };
}

// ---- a form for a command that needs more than a name
function form(c) {
  const f = el("form", { id: "form-" + c.words.join("-") });
  c.args.forEach((a, i) => {
    const input = a.from ? picker("arg" + i, a.from, a.required, a.many) : el("input", { name: "arg" + i, required: a.required, placeholder: a.hint });
    const name = a.name[0] + a.name.slice(1).toLowerCase();
    f.append(input.tagName === "FIELDSET" ? input : el("label", {}, name, input));
  });
  for (const o of choosable(c)) f.append(labelled(o));
  if (c.extra) f.append(el("label", { className: "wide" }, c.extra === "engine" ? "Options of the engine" : "Options", el("input", { name: "--", placeholder: c.extra === "engine" ? "--ctx 16384" : "" })));
  f.append(el("div", {}, el("button", { type: "submit", className: c.danger ? "danger" : "main", textContent: c.label, title: c.help })));
  f.onsubmit = async event => {
    event.preventDefault();
    const args = c.args.flatMap((a, i) => {
      if (a.many && a.from) return [...f.querySelectorAll('[data-name="arg' + i + '"] input:checked')].map(x => x.value);
      const value = f.elements["arg" + i].value.trim();
      return !value ? [] : a.many ? value.split(/\s+/) : [value];
    });
    if (args.length < c.args.filter(a => a.required).length) return tell("Tick at least one", true);
    if (await run(c, args, values(c, f))) f.reset();
  };
  return f;
}

// ---- servers: one row each, built once, so that typed options stay while the state is refreshed
function serverRow(name, server) {
  const commands = offered().filter(c => inRows(c, "servers") && !c.reads);
  const box = el("div", { className: "line" }), fields = el("div", { className: "line" }), more = el("details", {}, el("summary", { textContent: "Options" }), fields);
  if (server.options && commands.some(c => c.extra === "server")) fields.append(el("input", { className: "grow", name: "--", placeholder: server.options, aria: { label: "Options for " + name } }));
  const seen = new Set();
  for (const o of commands.flatMap(choosable)) {
    if (o.button || seen.has(o.name) || (o.needs && !server[o.needs])) continue;
    seen.add(o.name);
    fields.append(labelled(o));
  }
  const rare = el("span", { className: "line" }), all = el("div", { style: "display:grid;gap:8px" }, box, more);
  fields.append(rare);
  return { box: all, buttons: box, rare };
}

// the buttons of one server: [what changes it and its log, behind "Options": the extra buttons of options (a dry run) and the start with the PC]
function serverButtons(name, box) {
  const server = spec.servers[name], s = state.services[name], auto = name in (state.autostart ? state.autostart.servers : {}), every = offered().filter(c => inRows(c, "servers"));
  const withPC = every.filter(c => c.when === (auto ? "autostart" : "not autostart")).map(c => button(c.label, () => run(c, [name], c.extra ? values(c, box) : {}), "", false, c.help));
  const commands = every.filter(c => !(c.when || "").endsWith("autostart"));
  const noModel = server.models && !state.pool.models.some(m => m.state !== "not loaded");
  const one = c => button(c.label, () => c.reads ? showLog(name) : run(c, [name], values(c, box)), style(c), c.when === "stopped" ? runs(s) || noModel : c.when === "started" ? !s : false, c.help);
  const more = commands.filter(c => !c.reads).flatMap(c => choosable(c).filter(o => o.button && (!o.needs || server[o.needs])).map(o => button(o.button, async () => {
    const typed = values(c, box);
    typed.options[o.name] = true;
    if (await run(c, [name], typed)) view(o.button + ": " + name, output.text);
  }, "", false, o.label)));
  const forPool = server.models ? plain().filter(inPool).map(simple) : [];
  return [[...commands.filter(c => !c.reads).map(one), ...forPool, ...commands.filter(c => c.reads).map(one)], [...more, ...withPC]];
}

function buildMore() {
  for (const [name, server] of Object.entries(spec.servers)) {
    if (server.web === false || name === spec.qwen4.servers[0]) continue;
    const info = el("span", { className: "dim" }), mark = el("span", { className: "line" }), live = el("div", { style: "display:grid;gap:6px" }), row = serverRow(name, server);
    const item = el("div", { className: "item" }, el("div", { className: "line" }, el("span", { className: "name", textContent: shown(name), title: server.help }), mark, info),
      dim(spec.qwen4.others.about[name] || server.help), live, row.box);
    const home = name === "embed" ? "embedserver" : name.startsWith("embed-") || name === "rerank" ? "embedservers" : server.models ? "poolhead" : server.usual ? "servers" : "rare";  // the server of the pool's models heads the pool section
    $(home).append(item);
    serverRows[name] = { ...row, info, mark, live };
  }
  for (const c of offered().filter(isForm)) {
    if (inPool(c) && ["group", "mode"].includes(c.words[1])) $("poolforms").append(form(c));
    else $(inPool(c) ? "modelforms" : "otherforms").append(el("details", { open: c.pick }, el("summary", { textContent: c.label, title: c.help }), form(c)));
  }
}

// what is pressed rarely, behind "More". It stays open when the row is drawn again
const openMenus = new Set();
function menu(id, ...buttons) {
  const node = el("details", { className: "menu", open: openMenus.has(id), ontoggle: e => openMenus[e.target.open ? "add" : "delete"](id) }, el("summary", { textContent: "More" }), el("div", {}, ...buttons));
  return buttons.some(Boolean) ? node : null;
}

// "pool keep": a model that never makes room for one that somebody asks for. Only where models are started on request
function keepButton(m) {
  if (!state.pool.auto) return null;
  return button(m.keep ? "May make room again" : "Keep loaded", () => run(cmd("pool keep"), [m.name], { options: m.keep ? { not: true } : {} }));
}

// the first button of a row loads or unloads; the rest stands behind "More"
function modelRow(m) {
  const loaded = m.state !== "not loaded", where = [m.pool ? "card pool " + m.pool : "", m.gpus.length ? "GPU " + m.gpus.join(",") : ""].filter(Boolean);
  const all = offered().filter(c => inRows(c, "models") && (c.when === "loaded" ? loaded : c.when === "unloaded" ? !loaded : true)), main = all.find(c => c.when);
  const press = c => button(c.label, () => run(c, [m.name]), style(c) + (c === main ? " small" : ""), false, c.help);
  const extra = all.flatMap(c => choosable(c).filter(o => o.button).map(o => button(o.button, () => run(c, [m.name], { options: { [o.name]: true } }), "", false, o.label)));
  modelLive[m.name] = el("div", { style: "display:grid;gap:6px" }, ...liveView("model " + m.name, m.live));
  return el("div", { className: "item" }, el("div", { className: "line" }, el("span", { className: "name", textContent: m.name }), badge(m.state), m.keep ? badge("kept") : null,
    el("span", { className: "dim", textContent: [m.engine, m.variant, ...where].filter(Boolean).join(", ") }),
    el("span", { className: "line push" }, main ? press(main) : null, menu("model " + m.name, ...extra, ...all.filter(c => c !== main && !c.danger).map(press), keepButton(m), ...all.filter(c => c.danger).map(press)))),
    m.why ? dim("Waits: " + m.why) : m.state === "not loaded" && state.pool.auto ? dim("A request starts it.") : null, modelLive[m.name]);
}

// ---- the switch in the header: several chats at once. For the pool's models if the pool runs or is all there is, else for the next start of the one Qwen4
function paintSeveral() {
  const c = state.pool.chats, forPool = c.has && (runs(state.services.pool) || !running()), [label, told] = $("several").children, input = label.firstChild;
  const on = forPool ? c.set !== 1 : Boolean(chosen.users);
  $("several").hidden = false;
  input.checked = on;
  input.disabled = busy;
  input.onchange = () => {
    if (forPool) return run(cmd("pool chats"), [input.checked ? "auto" : "1"]);
    if (input.checked) chosen.users = "2"; else delete chosen.users;
    changed();
    paintSeveral();
  };
  told.textContent = forPool && c.most ? count(c.busy) + " now, room for " + c.open + (c.most > c.open ? ", up to " + c.most : "")
    : on ? (forPool ? "2 or more for each model" : chosen.users + (running() ? " from the next start on" : "")) : "One after the other";
}

function paintMore() {
  const { services, pool } = state, auto = state.autostart || { servers: {} };
  for (const [name, row] of Object.entries(serverRows)) {
    const s = services[name];
    row.live.replaceChildren(...(s && s.state === "loading" && s.last ? [dim("Loading: " + s.last)] : liveView("server " + name, s && s.live)));
    row.info.textContent = runs(s) ? s.url + ", up " + since(s.up) + (s.terminal ? ", in a terminal" : "") : s ? s.last : spec.servers[name].models ? pool.file : "";
    const states = [s ? s.state : "off", name in auto.servers, busy, pool.models.map(m => m.state)];
    redraw(row.mark, states, () => [badge(states[0]), states[1] ? badge("with the PC") : null]);
    if (row.buttons.dataset.from !== JSON.stringify(states)) {
      row.buttons.dataset.from = JSON.stringify(states);
      const [main, rare] = serverButtons(name, row.box);
      row.buttons.replaceChildren(...main);
      row.rare.replaceChildren(...rare);
    }
  }
  for (const m of pool.models) if (modelLive[m.name]) modelLive[m.name].replaceChildren(...liveView("model " + m.name, m.live));
  const names = { servers: Object.keys(spec.servers).filter(n => spec.servers[n].web !== false), models: pool.models.map(m => m.name), gpu_pools: Object.keys(pool.gpu_pools) };
  for (const select of document.querySelectorAll("select[data-from], fieldset[data-from]")) if (names[select.dataset.from]) choices(select, names[select.dataset.from]);
  for (const b of document.querySelectorAll(".tools form button")) b.disabled = busy;

  redraw($("otherbuttons"), 0, () => plain().filter(c => !inPool(c)).map(c => el("div", { className: "file" }, el("span", {}, c.label, about(c.help)), simple(c))));
  $("moresection").hidden = !$("otherbuttons").childElementCount && !$("otherforms").childElementCount;
  redraw($("models"), { ...pool, models: pool.models.map(m => ({ ...m, live: null })) }, () => pool.models.length ? pool.models.map(modelRow) : dim("No models yet."));
  redraw($("poolauto"), [pool.auto, pool.models.length], () => {
    const input = el("input", { type: "checkbox", checked: Boolean(pool.auto), disabled: busy, aria: { role: "switch" } }), auto = pool.auto || { idle: 60, wait: 600 };
    input.onchange = () => run(cmd("pool auto"), [input.checked ? "on" : "off"]);
    return [el("label", { className: "toggle" }, input, el("span", { textContent: "Start models on request" })),
      about("A request for a model that is not loaded waits, and the cluster starts it as soon as there is room. It goes beside the others if they fit. One that nobody has asked for " + since(auto.idle) + " makes room; no running answer is cut off.")];
  });
  redraw($("gpupools"), pool.gpu_pools, () => names.gpu_pools.map(n => {
    const g = pool.gpu_pools[n];
    return el("div", { className: "line item" }, el("span", { className: "name", textContent: n }), el("span", { className: "dim", textContent: "GPU " + g.gpus.join(",") + (g.vram ? ", " + g.vram + " MiB per card" : "") }),
      ...offered().filter(c => inRows(c, "gpu_pools")).map(c => button(c.label, () => run(c, [n]), style(c), false, c.help)));
  }));
  const on = Object.keys(serverRows).filter(n => runs(services[n]) && !spec.qwen4.servers.includes(n)), more = Object.entries(state).filter(([k]) => !SHOWN_STATE.includes(k)).map(([k, v]) => k + ": " + (typeof v === "string" ? v : JSON.stringify(v)));
  $("elsestate").textContent = [on.length ? "Running: " + on.map(shown).join(", ") : "", ...more].filter(Boolean).join(". ");
}
