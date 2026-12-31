// ---- the agents of the pool: names with settings of their own. Which settings there are, and what a profile starts with, comes from the tool
// (scripts/pool/pools_agents.py); this file only draws them. Their settings are on the page Settings (agentset.js).
let editing = null;  // "" while the form for a new agent is open, else null

const agentNamed = name => state.pool.agents.find(a => a.name === name);
const option = name => name.replaceAll("_", "-");

// a new agent: its name, what it starts from and which model; everything else is on the page Settings, where the agent is the profile
function newAgentForm() {
  const name = el("input", { name: "title", required: true, maxLength: 64, pattern: "[^\\s\\/:?#%,\\-][^\\s\\/:?#%,]*", autocomplete: "off", spellcheck: false, title: "No spaces and none of / : ? # % ," });
  const kind = el("select", { name: "kind" }, el("option", { value: "", textContent: "Nothing: the model as it is" }), ...Object.entries(spec.agents.kinds).map(([k, set]) => el("option", { value: k, textContent: k + ": " + set.about })));
  const model = el("select", { name: "model", required: true }, ...state.pool.models.map(m => el("option", { value: m.name, textContent: m.name })));
  const user = el("input", { name: "user", autocomplete: "off", spellcheck: false, placeholder: "everybody" });
  user.setAttribute("list", "people");
  const labelled = (text, input, help) => el("div", { className: "wide" }, el("label", {}, text, input), help ? dim(help) : null);
  const box = el("form", { className: "agent" }, labelled("Name", name, "Programs use it as the \"model\", and it is a part of the address."), labelled("Start from", kind), labelled("Model", model), labelled("Belongs to", user),
    el("div", { className: "wide line" }, el("button", { type: "submit", className: "main", textContent: "Add and set up" }), button("Cancel", () => { editing = null; paintAgents(); })));
  box.onsubmit = async event => {
    event.preventDefault();
    const agent = name.value.trim(), options = { model: model.value };
    if (agentNamed(agent)) return tell("There is an agent " + agent + " already", true);
    if (kind.value) options.kind = kind.value;
    if (user.value.trim()) options.user = user.value.trim();
    if (await run(cmd("pool agent"), [agent], { options })) { editing = null; paintAgents(); editAgent(agent); }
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
  const set = a.set, off = Boolean(set.off);
  return el("div", { className: "item" },
    el("div", { className: "line" }, el("span", { className: "name", textContent: a.name }), badge(a.state), set.priority ? el("span", { className: "badge priority", textContent: "priority" }) : null, el("span", { className: "dim", textContent: set.model })),
    set.about ? el("p", { textContent: set.about }) : null, agentLine(set) ? dim(agentLine(set)) : null,
    el("div", { className: "line" }, button("Connect", () => connectTo(a.name), "small"), button("Edit", () => editAgent(a.name), "small", false, "Its settings, on the page Settings"),
      menu("agent " + a.name, button(off ? "Switch on" : "Switch off", () => run(cmd("pool agent"), [a.name], { options: off ? { without: "off" } : { off: true } })),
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
  redraw($("people"), people, () => people.map(p => el("option", { value: p })));
  redraw(place, [agents, models.map(m => m.name), people], () => {
    const groups = [...new Set(agents.map(a => a.set.user || ""))].sort();
    return groups.map(user => el("section", { className: "card" }, el("h3", { textContent: user || "For everybody" }), ...agents.filter(a => (a.set.user || "") === user).map(agentRow)));
  });
  redraw($("agentnew"), [editing, models.map(m => m.name), people, agents.length], () => !models.length ? null : editing === "" ? el("section", { className: "card" }, el("h3", { textContent: "New agent" }), newAgentForm())
    : el("section", { className: "card" }, el("div", { className: "line" }, button("New agent", () => { editing = ""; paintAgents(); }, "main")), peopleForm()));
}

