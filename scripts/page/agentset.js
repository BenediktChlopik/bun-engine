// ---- the Settings page for one profile: "Engine start (shared)" is how Qwen4 starts, the same for everything that asks it. "Defaults for agents" is what every
// agent gets ("pool defaults"), and an agent has what it says itself. Both have the sub-tabs of the fields of scripts/pool/pools_agents.py; Qwen4's own
// settings are only on the engine's page, as a whole model has them.
const DEFAULTS = " defaults";  // no agent's name has a space
let profile = "";  // "" is the engine, DEFAULTS, else the name of an agent
const AGENT_TABS = [["behaviour", "Behaviour"], ["sampling", "Sampling"], ["limits", "Limits"], ["rights", "Rights"], ["context", "Context"], ["jepa", "JEPA & J-Space"]];
const drafts = {};  // {agent: {setting: what was typed here and is not saved}}

const agentFields = () => spec.agents.fields.filter(f => f.group && (profile !== DEFAULTS || inherits(f)));
// what is saved for the profile that is shown
const savedSet = () => profile === DEFAULTS ? state.pool.defaults : agentNamed(profile).set;

// can the defaults of the agents ("pool defaults") give this setting?
const inherits = f => !spec.agents.own_only.includes(f.name);
const byDefault = name => profile === DEFAULTS ? undefined : state.pool.defaults[name];

// a saved value as the input holds it; "" is "as the defaults say", a flag is then "on" or "off"
function shownValue(f, value) {
  if (f.kind === "flag") return !inherits(f) ? Boolean(value) : value === undefined ? "" : value ? "on" : "off";
  if (f.kind === "sources" && value && !value.length) return "-";  // none, though the defaults have some
  if (value === undefined) return "";
  if (f.kind === "jlens") return value.layers.join(",") + (value.top ? " top " + value.top : "");
  return f.kind === "json" ? JSON.stringify(value) : f.kind === "lines" ? value.join("\n") : f.kind === "names" || f.kind === "sources" ? value.join(", ") : String(value);
}

const typedValue = (f, input) => f.kind === "flag" && input.type === "checkbox" ? input.checked : f.kind === "lines" ? input.value.replace(/^\n+|\n+$/g, "") : input.value.trim();

// what the agent gets: its own value, else the default
function effective(values) {
  const out = {};
  for (const f of agentFields()) {
    const own = values[f.name], usual = inherits(f) ? byDefault(f.name) : undefined;
    out[f.name] = f.kind === "flag" ? own === true || own === "on" || own === "" && Boolean(usual) : own === "-" ? "" : own || (usual === undefined ? "" : shownValue(f, usual));
  }
  return out;
}

// why a switch cannot be used with what the agent has now, or ""
function unavailable(f, now) {
  if (profile === DEFAULTS) return "";  // each agent has a model and sources of its own
  if (f.name === "route") return state.pool.models.some(m => m.name === now.model && m.engine === "external") ? "" : "Only for an agent whose model is FreeLLM.";
  if (f.name === "jepa") return state.pool.no_jepa || (now.sources ? "" : "Needs a source: tick one under Context.");
  if (f.name !== "jlens") return "";
  const m = state.pool.models.find(m => m.name === now.model);
  return m ? m.no_jlens : "The model is not in the cluster.";
}

// a switch that the defaults can give has three states
const threeWay = f => el("select", {}, ...[["", profile === DEFAULTS ? "Not set (off)" : "Default (" + (byDefault(f.name) ? "on" : "off") + ")"], ["on", "On"], ["off", "Off"]].map(([v, text]) => el("option", { value: v, textContent: text })));

function agentField(f, now) {
  const value = now[f.name], id = "agent-" + f.name, usual = inherits(f) ? byDefault(f.name) : undefined;
  const input = f.kind === "long" ? el("textarea", { rows: 5, maxLength: 20000 }) : f.kind === "lines" ? el("textarea", { rows: 3 }) : f.kind === "flag" ? inherits(f) ? threeWay(f) : el("input", { type: "checkbox" })
    : f.kind === "choice" ? el("select", {}, ...f.choices.map(([v, text]) => el("option", { value: v, textContent: text })))
    : f.kind === "model" ? el("select", {}, ...state.pool.models.map(m => el("option", { value: m.name, textContent: m.engine === "external" ? m.name + " (extern, internet)" : m.name })))
    : f.kind === "sources" ? el("input", { type: "hidden" })
    : el("input", { type: "text", autocomplete: "off", spellcheck: false, inputMode: f.kind === "number" ? "decimal" : "text" });
  Object.assign(input, { id, name: f.name });
  if (f.kind === "user") input.setAttribute("list", "people");
  if (f.kind === "model" && value && !state.pool.models.some(m => m.name === value)) input.append(el("option", { value, textContent: value + " (not in the cluster)" }));
  if (input.type === "checkbox") input.checked = Boolean(value);
  else input.value = value === undefined ? "" : value;
  if (usual !== undefined && ["number", "text", "long", "lines", "names", "json", "jlens"].includes(f.kind)) input.placeholder = "Default: " + shownValue(f, usual);
  if (usual !== undefined && f.kind === "choice") input.options[0].textContent = "Default: " + (f.choices.find(c => c[0] === usual) || ["", usual])[1];
  const help = f.help ? dim(f.help) : null;
  if (help) { help.id = id + "-help"; input.setAttribute("aria-describedby", help.id); }
  input.oninput = input.onchange = () => draft(f, input);
  const got = effective(now), why = unavailable(f, got), need = why ? el("p", { className: "dim need", textContent: why }) : null;
  if (why) input.disabled = !got[f.name];  // what is on can still be switched off
  if (input.type === "checkbox") return el("div", { className: "feature agentfield" }, el("label", { className: "check" }, input, f.label), help, need);
  if (f.kind === "sources") return sourceTicks(f, input, help);
  return el("div", { className: "feature agentfield" }, el("label", { htmlFor: id }, f.label + (f.unit ? " (" + f.unit + ")" : "")), input, help, need);
}

// what is kept outside the pool file, for one agent: whether Claude never looks at its answers ("cluster judge skip"), and whether Voice asks it
function elsewhere(name) {
  const skipped = state.pool.judge_skip, box = el("input", { type: "checkbox", checked: skipped.includes(name), disabled: busy });
  box.onchange = async () => {
    const next = box.checked ? [...skipped, name] : skipped.filter(n => n !== name);
    if (!await run(cmd("pool judge"), ["skip", next.join(",") || "off"])) box.checked = skipped.includes(name);
  };
  const voice = state.voice.settings, used = voice.model === name && voice.engine === agentNamed(name).url;
  const use = button(used ? "Voice asks this agent" : "Use for Voice", () => run(cmd("voice save"), [], { options: { engine: agentNamed(name).url, model: name } }), "small", used);
  return el("div", { className: "elsewhere" },
    el("div", { className: "feature agentfield" }, el("label", { className: "check" }, box, "Claude never looks at this agent"), dim("Its answers are not kept for Claude Confidence and not sent. Saved at once.")),
    el("div", { className: "feature agentfield" }, el("div", { className: "line" }, use), dim("One agent answers all that is said; there is no voice per agent. A running voice takes it after a restart. With keys, voice needs VOICE_ENGINE_KEY.")));
}

// one tick for each source of "bun-engine sources"; the hidden input holds the names that are ticked
function sourceTicks(f, input, help) {
  const picked = input.value.split(",").map(x => x.trim()).filter(x => x && x !== "-"), known = state.pool.sources, usual = byDefault(f.name);
  const all = [...known, ...picked.filter(n => !known.some(s => s.name === n)).map(name => ({ name, gone: true }))];
  const boxes = all.map(s => el("input", { type: "checkbox", value: s.name, checked: picked.includes(s.name) }));
  for (const box of boxes) box.onchange = () => {
    input.value = [...picked.filter(n => boxes.some(b => b.value === n && b.checked)), ...boxes.filter(b => b.checked && !picked.includes(b.value)).map(b => b.value)].join(", ") || (usual && usual.length ? "-" : "");
    draft(f, input);
  };
  const ticks = all.map((s, i) => el("label", { className: "check" }, boxes[i], s.name + (s.gone ? " (no such source)" : s.on ? "" : " (off)")));
  const back = usual && usual.length ? button("As the default: " + usual.join(", "), () => { input.value = ""; for (const b of boxes) b.checked = false; draft(f, input); }, "small") : null;
  return el("div", { className: "feature agentfield" }, el("b", { textContent: f.label }), input, ...ticks, all.length ? null : dim("No source yet: in a terminal, bin/bun-engine sources add NAME"), back, help);
}

// what differs from the saved agent is kept until it is saved, also while another agent is looked at
function draft(f, input) {
  const mine = drafts[profile] || (drafts[profile] = {}), value = typedValue(f, input);
  if (value === shownValue(f, savedSet()[f.name])) delete mine[f.name];
  else mine[f.name] = value;
  if (!Object.keys(mine).length) delete drafts[profile];
  paintProfile();
}

function buildAgentTabs() {
  const tabs = AGENT_TABS.map(([group, label], n) => {
    const at = drawnSettings.length, box = el("div", { className: "features" }), now = el("span");
    const tab = el("button", { type: "button", onclick: () => pickGroup(at), hidden: true }, el("span", { textContent: label }), now);
    const card = el("section", { className: "card group agentset", hidden: true }, el("h3", { textContent: "Agents: " + label }), box);
    const caption = n ? null : el("span", { className: "setname agentcaption", textContent: "Agent settings", hidden: true });
    drawnSettings.push({ agent: true, group, all: [], now, tab, card, box, caption });
    $("settings").append(card);
    return [caption, tab];
  });
  $("cats").prepend(...tabs.flat().filter(Boolean));
}

// the fields of the shown agent; drawn anew only when it is another one or was changed elsewhere, so that typing is not lost
function paintAgentTabs() {
  if (!profile) return;
  const set = savedSet(), values = {};
  for (const f of agentFields()) values[f.name] = (drafts[profile] || {})[f.name] ?? shownValue(f, set[f.name]);
  for (const d of drawnSettings.filter(d => d.agent)) {
    const fields = agentFields().filter(f => f.group === d.group);
    const got = effective(values);
    const hangs = d.group === "jepa" ? [got.model, got.sources, state.pool.models.map(m => m.no_jlens), state.pool.no_jepa] : d.group === "behaviour" ? [got.model] : null;  // what greys a switch
    const sign = JSON.stringify([profile, fields.map(f => set[f.name]), state.pool.defaults, state.pool.models.map(m => m.name), state.pool.sources, hangs]);
    if (d.box.dataset.from !== sign) {
      d.box.dataset.from = sign;
      d.box.replaceChildren(...fields.map(f => agentField(f, values)));
    }
    if (d.group === "behaviour" && profile !== DEFAULTS) {
      d.box.querySelector(".elsewhere")?.remove();
      d.box.append(elsewhere(profile));
    }
    const n = fields.filter(f => !["model", "user", "about"].includes(f.name) && values[f.name]).length;
    d.now.textContent = n ? plural(n, "setting") : "";
    d.now.className = n ? "set" : "";
  }
}

// on Global a search also says that agents have such a setting
function paintAgentFind(wanted) {
  const found = !profile && wanted && state.pool.agents.length ? agentFields().filter(f => (f.label + " " + f.help).toLowerCase().includes(wanted)) : [];
  $("agenthint").hidden = !found.length;
  if (found.length) $("agenthint").textContent = "Settings of agents, too: " + found.map(f => f.label).slice(0, 4).join(", ") + (found.length > 4 ? ", …" : "") + ". Pick an agent under Profile.";
}

function showProfile(next) {
  if (next === profile) return;
  const was = profile;
  profile = next;
  if (!profile && drawnSettings[groupAt].agent) pickGroup(0);
  else if (profile && !was) pickGroup(drawnSettings.findIndex(d => d.agent));
  else findSettings();
  paint();
}

// "Edit" of the page Agents
function editAgent(name) {
  location.hash = "#/settings";
  showProfile(name);
}

// Qwen4's settings that a request can carry, as the fields of an agent: {name: value}
function asFields(picked) {
  const got = {}, thinking = { none: "off", low: "low", medium: "medium", high: "high" }[picked.effort];
  if (thinking) got.thinking = thinking;
  if (/^\d+$/.test(picked.budget || "")) got.thinking_budget = picked.budget;
  if (picked.earlier) got.preserve = picked.earlier === "keep" ? "on" : "off";
  if (picked.guard) got.loop = picked.guard;
  if (/^[0-5](\.\d+)?$/.test(picked.countterm || "")) got.count_multiplier = picked.countterm;
  return got;
}

// what can be taken over, once: into the defaults, what this browser has picked for Qwen4; into an agent, what was kept with it ("start", which did
// nothing). Never over a setting that is there already
const TAKEN = "bun-engine-defaults-taken";
function takeOver() {
  if (!profile) return null;
  const defaults = profile === DEFAULTS;
  try { if (defaults && localStorage.getItem(TAKEN)) return null; } catch (e) { /* no storage */ }
  const picked = defaults ? chosen : (savedSet().start || {}).chosen || {}, set = savedSet();
  const found = Object.entries(asFields(picked)).filter(([name]) => set[name] === undefined);
  if (!found.length) return null;
  return { text: (defaults ? "Take over this browser's values: " : "Take over the values kept for Qwen4: ") + found.map(([n, v]) => n.replaceAll("_", " ") + " " + v).join(", "),
    options: Object.fromEntries(found.map(([n, v]) => [option(n), v])), defaults };
}

async function doTakeOver() {
  const got = takeOver();
  if (!got || !await run(cmd(got.defaults ? "pool defaults" : "pool agent"), got.defaults ? [] : [profile], { options: got.options })) return;
  try { if (got.defaults) localStorage.setItem(TAKEN, "1"); } catch (e) { /* asked again next time */ }
}

const PROFILE_NOTES = {
  "": "How Qwen4 starts. It holds for the whole model and everything that asks it; a change counts after a restart. What each agent does differently is under its own name.",
  [DEFAULTS]: "What every agent gets that says nothing of its own. Nothing restarts.",
};

function paintProfile() {
  const { agents } = state.pool, pick = $("profilepick");
  if (profile && profile !== DEFAULTS && !agentNamed(profile)) showProfile("");
  paintAgentTabs();
  redraw(pick, [agents.map(a => [a.name, a.set.user])], () => [el("option", { value: "", textContent: "Engine start (shared)" }), el("option", { value: DEFAULTS, textContent: "Defaults for agents" }),
    ...agents.map(a => el("option", { value: a.name, textContent: a.name + (a.set.user ? " (" + a.set.user + ")" : "") }))]);
  pick.value = profile;
  pick.closest(".line").hidden = false;
  $("whatruns").hidden = Boolean(profile) && !$("find").value;
  const offer = takeOver(), differs = Boolean(drafts[profile]);
  $("profilesave").hidden = !profile;
  $("profilesave").textContent = profile === DEFAULTS ? "Save the defaults" : "Save for this agent";
  $("profilesave").disabled = busy || !differs;
  $("profilecopy").hidden = !offer;
  $("profilecopy").textContent = offer ? offer.text : "";
  $("profilecopy").disabled = busy;
  $("profilenote").textContent = (PROFILE_NOTES[profile] || "The settings of the agent " + profile + ". What is not set here comes from \"Defaults for agents\".") + (differs ? " There are changes that are not saved." : "");
}

// all of the profile goes to the tool: what is empty is gone
async function saveAgent() {
  const name = profile, defaults = name === DEFAULTS, set = savedSet(), mine = drafts[name] || {}, options = { anew: true }, off = [];
  for (const f of spec.agents.fields.filter(f => f.name !== "start" && (!defaults || inherits(f)))) {
    let value = mine[f.name] ?? shownValue(f, set[f.name]);
    const none = Array.isArray(set[f.name]) && !set[f.name].length && mine[f.name] === undefined;  // switched off in a terminal: it stays
    if (value === "off" && f.kind === "flag" || value === "-" && f.kind === "sources" || none) { off.push(option(f.name)); continue; }
    if (value === "on" && f.kind === "flag") value = true;
    if (value === "" || value === false) continue;
    if (f.kind === "number") value = value.replace(",", ".");
    if (f.kind === "lines") value = JSON.stringify(value.split("\n").filter(Boolean));  // spaces in a stop word stay
    options[option(f.name)] = value;
  }
  if (off.length) options.disable = off.join(",");
  const start = set.start;  // not shown any more, and not lost
  if (start) options.start = JSON.stringify(start);
  const sure = mine.chat_mode === undefined || confirm("A new chat mode can start the model anew, which ends running answers. Save?");
  const saved = defaults ? await run(cmd("pool defaults"), [], { options, sure }) : await run(cmd("pool agent"), [name], { options, sure });
  if (saved) { delete drafts[name]; paintProfile(); }
}
$("profilepick").onchange = () => showProfile($("profilepick").value);
$("profilesave").onclick = saveAgent;
$("profilecopy").onclick = doTakeOver;
