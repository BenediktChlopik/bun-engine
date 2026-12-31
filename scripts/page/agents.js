// ---- the agents of the pool: names with settings of their own. Which settings there are, and what a profile starts with, comes from the tool
// (scripts/pool/pools_agents.py); this file only draws them. Each one opens as a form in its own card.
let editing = null;  // the name of the agent whose form is open, "" for a new one, null for none

const agentNamed = name => state.pool.agents.find(a => a.name === name);
const option = name => name.replaceAll("_", "-");

function agentField(f, now) {
  const value = now[f.name], id = "agent-" + f.name;
  const input = f.kind === "long" ? el("textarea", { rows: 5, maxLength: 20000 }) : f.kind === "lines" ? el("textarea", { rows: 2 }) : f.kind === "flag" ? el("input", { type: "checkbox" })
    : f.kind === "choice" ? el("select", {}, ...f.choices.map(([v, text]) => el("option", { value: v, textContent: text })))
    : f.kind === "model" ? el("select", { required: true }, ...state.pool.models.map(m => el("option", { value: m.name, textContent: m.name })))
    : el("input", { type: "text", autocomplete: "off", spellcheck: false, inputMode: f.kind === "number" ? "decimal" : "text" });
  Object.assign(input, { id, name: f.name });
  if (f.kind === "user" && state.pool.people.length) input.setAttribute("list", "people");
  if (f.kind === "model" && value && !state.pool.models.some(m => m.name === value)) input.append(el("option", { value, textContent: value + " (not in the cluster)" }));
  if (f.kind === "flag") input.checked = Boolean(value);
  else if (value !== undefined) input.value = f.kind === "json" ? JSON.stringify(value) : f.kind === "lines" ? value.join("\n") : f.kind === "names" ? value.join(", ") : value;
  const help = f.help ? dim(f.help) : null;
  if (help) { help.id = id + "-help"; input.setAttribute("aria-describedby", help.id); }
  if (f.kind === "flag") return el("div", { className: "wide" }, el("label", { className: "check" }, input, f.label), help);
  return el("div", { className: ["long", "json", "lines", "names"].includes(f.kind) || f.name === "about" ? "wide" : "" }, el("label", { htmlFor: id }, f.label + (f.unit ? " (" + f.unit + ")" : ""), input), help);
}

function agentForm(name, now) {
  const fields = spec.agents.fields.filter(f => !f.hidden), box = el("form", { className: "agent" });
  const draw = values => {
    const typed = box.elements.title ? box.elements.title.value : name;
    const title = el("input", { name: "title", required: true, value: typed, maxLength: 64, pattern: "[^\\s\\/:?#%,\\-][^\\s\\/:?#%,]*", autocomplete: "off", spellcheck: false, readOnly: Boolean(name), title: "No spaces and none of / : ? # % ," });
    const start = name ? null : el("div", { className: "wide line" }, el("span", { className: "dim", textContent: "Start from:" }), ...Object.entries(spec.agents.kinds).map(([kind, set]) => {
      const kept = () => Object.fromEntries(["model", "user"].map(k => [k, box.elements[k].value]).filter(([, v]) => v));
      return button(kind, () => draw({ ...set, ...kept() }), "small", false, set.about);
    }));
    box.replaceChildren(...[start, el("div", { className: "wide" }, el("label", {}, "Name", title), dim("Programs use it as the \"model\", and it is a part of the address.")),
      ...fields.filter(f => !f.more).map(f => agentField(f, values)),
      el("details", { className: "wide", open: fields.some(f => f.more && values[f.name] !== undefined) }, el("summary", { textContent: "More settings" }), el("div", { className: "fields" }, ...fields.filter(f => f.more).map(f => agentField(f, values)))),
      el("datalist", { id: "people" }, ...state.pool.people.map(p => el("option", { value: p }))),
      el("div", { className: "wide line" }, el("button", { type: "submit", className: "main", textContent: "Save" }), button("Cancel", () => { editing = null; paintAgents(); }))].filter(Boolean));
  };
  draw(now);
  box.onsubmit = async event => {
    event.preventDefault();
    const agent = box.elements.title.value.trim(), options = { anew: true };  // the form holds all of it: what is empty is gone
    if (!name && agentNamed(agent)) return tell("There is an agent " + agent + " already", true);
    if (name && agentNamed(name).set.start) options.start = JSON.stringify(agentNamed(name).set.start);  // set on the Settings page
    for (const f of fields) {
      const input = box.elements[f.name], value = f.kind === "flag" ? input.checked : f.kind === "lines" ? input.value.replace(/^\n+|\n+$/g, "") : input.value.trim();
      if (value) options[option(f.name)] = f.kind === "number" ? value.replace(",", ".") : value;
    }
    if (await run(cmd("pool agent"), [agent], { options })) { editing = null; paintAgents(); }
  };
  return box;
}

// what an agent does differently, in a line
function agentLine(set) {
  const choice = (name, value) => (spec.agents.fields.find(f => f.name === name).choices.find(c => c[0] === value) || ["", value])[1].toLowerCase();
  return [set.priority && "priority", set.preserve && (set.preserve === "on" ? "keeps earlier thinking" : "drops earlier thinking"), set.thinking && "thinking " + choice("thinking", set.thinking), set.temperature !== undefined && "temperature " + set.temperature, set.max_tokens && "at most " + count(set.max_tokens) + " tokens",
    set.no_tools && "no tools", set.allowed_tools && "only " + plural(set.allowed_tools.length, "tool"), set.images === "off" && "no pictures", set.language && "answers in " + set.language, set.format === "json" && "answers in JSON",
    set.max_seconds && "at most " + set.max_seconds + " s", set.day_tokens && count(set.day_tokens) + " tokens a day", set.fixed && "wins over the program", set.usual && "for everything " + set.user + " asks"].filter(Boolean).join(", ");
}

function agentRow(a) {
  const open = editing === a.name, set = a.set, off = Boolean(set.off);
  return el("div", { className: "item" },
    el("div", { className: "line" }, el("span", { className: "name", textContent: a.name }), badge(a.state), set.priority ? el("span", { className: "badge priority", textContent: "priority" }) : null, el("span", { className: "dim", textContent: set.model })),
    set.about ? el("p", { textContent: set.about }) : null, agentLine(set) ? dim(agentLine(set)) : null,
    open ? agentForm(a.name, set) : el("div", { className: "line" }, button("Connect", () => connectTo(a.name), "small"), button("Edit", () => { editing = a.name; paintAgents(); }, "small"),
      menu("agent " + a.name, button("Start settings", () => { location.hash = "#/settings"; showProfile(a.name); }, "", false, "All settings of the page Settings, kept with this agent"),
        button(off ? "Switch on" : "Switch off", () => run(cmd("pool agent"), [a.name], { options: off ? { without: "off" } : { off: true } })),
        button("Remove", () => confirm("Remove the agent " + a.name + "?") && run(cmd("pool agent"), [a.name], { options: { remove: true } }), "danger"))));
}

// one profile of each usual kind for every name that is typed
function peopleForm() {
  const names = el("input", { name: "people", required: true, placeholder: "anna, ben", autocomplete: "off", spellcheck: false, value: state.pool.people.join(", ") });
  const box = el("form", { className: "people" }, el("div", { className: "wide" }, el("label", {}, "Names", names), dim("Each person gets two: one to chat, one for code. Change them as you like afterwards.")),
    el("div", { className: "wide" }, el("button", { type: "submit", textContent: "Add profiles" })));
  box.onsubmit = event => {
    event.preventDefault();
    const people = names.value.split(/[\s,]+/).filter(Boolean).join(",");
    if (people) run(cmd("pool agents"), [], { options: { for: people } });
  };
  return el("details", { open: !state.pool.agents.length }, el("summary", { className: "quiet", textContent: "Profiles for several people" }), box);
}

// ---- the chat mode of each Qwen4 ("pool chatmode"): the model's, so of all its agents
const MODES = [["normal", "Normal"], ["endless", "Endless"], ["daily", "Daily (all day)"]];

function paintModes() {
  const models = state.pool.models.filter(m => m.mode);
  $("chatmodes").hidden = !models.length;
  redraw($("moderows"), [models.map(m => [m.name, m.mode, m.split, m.state]), busy], () => models.map(m => {
    const pick = el("select", { id: "mode-" + m.name, disabled: busy }, ...MODES.map(([v, text]) => el("option", { value: v, textContent: text, disabled: v === "daily" && m.split })));
    pick.value = m.mode;
    pick.onchange = async () => {
      if (!await run(cmd("pool chatmode"), [pick.value, m.name], { sure: confirm("Set " + m.name + " to " + pick.selectedOptions[0].textContent + "? A running model starts anew.") })) pick.value = m.mode;
    };
    return el("div", { className: "line" }, el("label", { htmlFor: pick.id, className: "name", textContent: m.name }), pick, m.split ? dim("over several PCs: no daily mode") : null);
  }));
}

// ---- everything a program needs, in one text to copy ("pool connect"). The key is read only when the text is asked for, never with the state
let connectFor = "", connectShown = null;

function connectTo(name) {
  connectFor = name;
  $("connectkey").value = "";
  $("connectperson").value = "";
  connectShown = null;
  paintConnect();
  $("connect").scrollIntoView({ behavior: "smooth" });
}

function paintConnect() {
  const { agents, models, people } = state.pool;
  const names = [...agents.map(a => a.name), ...models.map(m => m.name)];
  $("connect").hidden = !names.length;
  if (!names.length) return;
  if (!names.includes(connectFor)) connectFor = names[0];
  redraw($("connectwho"), names, () => names.map(n => el("option", { value: n, textContent: n })));
  $("connectwho").value = connectFor;
  const owner = (agentNamed(connectFor) || { set: {} }).set.user;
  if (!$("connectperson").value) $("connectperson").value = owner || "me";
  $("keysave").disabled = $("keymake").disabled = busy;
  $("keyremove").disabled = busy || !people.includes($("connectperson").value.trim());
  const sign = JSON.stringify([connectFor, $("connectkey").value, people, agents.map(a => [a.name, a.url, a.set.user])]);
  if (sign === connectShown || location.hash !== "#/agents") return;
  connectShown = sign;
  const typed = $("connectkey").value.trim();
  api("/api/run", { command: cmd("pool connect").words, args: [connectFor], options: typed ? { key: typed } : {} })
    .then(got => { if (sign === connectShown) $("connecttext").value = got.output.trim(); })
    .catch(e => { connectShown = null; $("connecttext").value = String(e.message); });
}

async function removeKey() {
  const person = $("connectperson").value.trim();
  if (!confirm("Remove the key of " + person + "? Programs that use it are turned away.")) return;
  if (await run(cmd("pool key"), [person], { options: { remove: true } })) { connectShown = null; paintConnect(); }
}

// not through run(): the command line with the key is not to stand in the page's log
async function saveKey(typed) {
  const person = $("connectperson").value.trim(), had = state.pool.people.includes(person);
  if (!person) return tell("Whose key is it? Enter a name", true);
  if (had && !confirm("Replace the key of " + person + "? Programs that use the old one stop working.")) return;
  if (!had && !state.pool.people.length && !confirm("This is the first key: from the next start of the cluster on every program needs one. Save it?")) return;
  try {
    const got = await api("/api/run", { command: cmd("pool key").words, args: typed ? [person, typed] : [person], options: {} });
    tell(got.output.trim().replace(/^bun-engine: /, ""), got.code !== 0);
    if (got.code === 0) { $("connectkey").value = ""; connectShown = null; }
    refresh();
  } catch (e) {
    tell(e.message, true);
  }
}
$("connectwho").onchange = () => connectTo($("connectwho").value);
$("connectkey").onchange = () => paintConnect();
$("keysave").onclick = () => $("connectkey").value.trim() ? saveKey($("connectkey").value.trim()) : tell("Enter a key first, or press Make one", true);
$("keymake").onclick = () => saveKey("");
$("connectcopy").onclick = () => copy($("connecttext").value);
$("connectperson").oninput = () => { $("keyremove").disabled = busy || !state.pool.people.includes($("connectperson").value.trim()); };
$("keyremove").onclick = () => removeKey();
addEventListener("hashchange", () => { connectShown = null; if (state) paintConnect(); });

function paintAgents() {
  paintModes();
  paintConnect();
  const { agents, models, people } = state.pool, place = $("agentlist");
  $("agentsnote").textContent = "Names at the cluster's address with settings of their own, sharing the loaded model. " + (!models.length ? "The cluster has no model yet: add one on the page Cluster."
    : !runs(state.services.pool) ? "The cluster is off; they answer once it runs." : people.length ? "Each person needs their key." : "No keys are set, so every program on this PC can use every agent.");
  // an open form stays as it is while the state is read again or a value is refused: what somebody types must not vanish
  const section = $("agents"), form = section.querySelector("form.agent");
  if (form && editing !== null && section.dataset.editing === editing) {
    for (const b of form.querySelectorAll("button")) b.disabled = busy;
    return;
  }
  section.dataset.editing = editing;
  redraw(place, [agents, models.map(m => m.name), people, editing], () => {
    const groups = [...new Set(agents.map(a => a.set.user || ""))].sort();
    return groups.map(user => el("section", { className: "card" }, el("h3", { textContent: user || "For everybody" }), ...agents.filter(a => (a.set.user || "") === user).map(agentRow)));
  });
  redraw($("agentnew"), [editing, models.map(m => m.name), people, agents.length], () => !models.length ? null : editing === "" ? el("section", { className: "card" }, el("h3", { textContent: "New agent" }), agentForm("", {}))
    : el("section", { className: "card" }, el("div", { className: "line" }, button("New agent", () => { editing = ""; paintAgents(); }, "main")), peopleForm()));
}

// ---- the Settings page for one profile: "Global" is how Qwen4 starts and the default, as it always was. An agent has all of the same settings of its own;
// until it is saved with its own, it has those of Global. The page is the one of qwen4.js: its values (chosen, model, further) are swapped in place.
let profile = "";  // "" is Global, else the name of an agent
let kept = null;   // Global's values while an agent is shown

const startOf = () => ({ chosen: Object.fromEntries(Object.entries(chosen).filter(([, v]) => v)), model, further: further.trim() });

function swapIn(to) {
  for (const k of Object.keys(chosen)) delete chosen[k];
  Object.assign(chosen, to.chosen || {});
  model = to.model || "";
  further = to.further || "";
  $("further").value = further;
}

function showProfile(next) {
  if (next === profile) return;
  if (!profile) kept = startOf();
  const own = next && agentNamed(next) && agentNamed(next).set.start;
  profile = next;
  seenStart = null;
  swapIn(profile ? own || kept : kept);
  save();
  paint();
}

const savedStart = () => ((agentNamed(profile) || { set: {} }).set.start || null);
let seenStart = null;  // the shown agent's own settings as last looked at, as text
const sorted = (k, x) => x && typeof x === "object" && !Array.isArray(x) ? Object.fromEntries(Object.entries(x).sort()) : x;
const whole = s => ({ chosen: s.chosen || {}, model: s.model || "", further: s.further || "" });  // the tool leaves out what is empty
const samePlace = (a, b) => JSON.stringify(whole(a), sorted) === JSON.stringify(whole(b), sorted);

function paintProfile() {
  const { agents } = state.pool, pick = $("profilepick");
  if (profile && !agentNamed(profile)) showProfile("");
  if (profile) {  // saved anew, in a terminal or from another device: shown, unless there are unsaved changes here
    const now = JSON.stringify(savedStart(), sorted);
    if (seenStart !== null && seenStart !== now && samePlace(startOf(), JSON.parse(seenStart) || kept)) {
      swapIn(savedStart() || kept);
      setTimeout(paint);  // the settings above were drawn already
    }
    seenStart = now;
  }
  redraw(pick, [agents.map(a => [a.name, a.set.user])], () => [el("option", { value: "", textContent: "Global (how Qwen4 starts, and the default)" }), ...agents.map(a => el("option", { value: a.name, textContent: a.name + (a.set.user ? " (" + a.set.user + ")" : "") }))]);
  pick.value = profile;
  pick.closest(".line").hidden = !agents.length;
  const own = profile ? savedStart() : null, differs = profile && !samePlace(startOf(), own || kept);
  $("profilesave").hidden = $("profilecopy").hidden = !profile;
  $("profilesave").disabled = busy || !differs;
  $("profilecopy").disabled = busy || !profile || samePlace(startOf(), kept) && !own;
  $("profilenote").textContent = profile ? (own ? "These are the settings of the agent " + profile + (differs ? ", with changes that are not saved." : ".") : "The agent " + profile + " has the settings of Global" + (differs ? ", with changes that are not saved." : " until you save its own."))
    + " Starting Qwen4 is on Global." : "";
}
$("profilepick").onchange = () => showProfile($("profilepick").value);
$("profilesave").onclick = () => run(cmd("pool agent"), [profile], { options: { start: JSON.stringify(startOf()) } });
$("profilecopy").onclick = () => { swapIn(kept); save(); paint(); };
