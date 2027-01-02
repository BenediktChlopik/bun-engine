// ---- the Settings page for one profile: "Global" is how Qwen4 starts and the default, as it always was. An agent has all of the same settings of its own;
// until it is saved with its own, it has those of Global. The page is the one of qwen4.js: its values (chosen, model, further) are swapped in place.
// Beside them an agent has sub-tabs of its own (instructions, sampling, limits, rights, context, JEPA and J-Space), drawn from the fields of scripts/pool/pools_agents.py.
let profile = "";  // "" is Global, else the name of an agent
let kept = null;   // Global's values while an agent is shown
const AGENT_TABS = [["behaviour", "Behaviour"], ["sampling", "Sampling"], ["limits", "Limits"], ["rights", "Rights"], ["context", "Context"], ["jepa", "JEPA & J-Space"]];
const drafts = {};  // {agent: {setting: what was typed here and is not saved}}

const agentFields = () => spec.agents.fields.filter(f => f.group);

// can the defaults of the agents ("pool defaults") give this setting?
const inherits = f => !spec.agents.own_only.includes(f.name);
const byDefault = name => state.pool.defaults[name];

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
  if (f.name === "route") return state.pool.models.some(m => m.name === now.model && m.engine === "external") ? "" : "Only for an agent whose model is FreeLLM.";
  if (f.name === "jepa") return state.pool.no_jepa || (now.sources ? "" : "Needs a source: tick one under Context.");
  if (f.name !== "jlens") return "";
  const m = state.pool.models.find(m => m.name === now.model);
  return m ? m.no_jlens : "The model is not in the cluster.";
}

// a switch that the defaults can give has three states
const threeWay = f => el("select", {}, ...[["", "Default (" + (byDefault(f.name) ? "on" : "off") + ")"], ["on", "On"], ["off", "Off"]].map(([v, text]) => el("option", { value: v, textContent: text })));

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
  if (value === shownValue(f, agentNamed(profile).set[f.name])) delete mine[f.name];
  else mine[f.name] = value;
  if (!Object.keys(mine).length) delete drafts[profile];
  paintProfile();
}

function buildAgentTabs() {
  const tabs = AGENT_TABS.map(([group, label], n) => {
    const at = drawnSettings.length, box = el("div", { className: "features" }), now = el("span");
    const tab = el("button", { type: "button", onclick: () => pickGroup(at), hidden: true }, el("span", { textContent: label }), now);
    const card = el("section", { className: "card group agentset", hidden: true }, el("h3", { textContent: "Agent: " + label }), box);
    const caption = n ? null : el("span", { className: "setname", textContent: "This agent", hidden: true });
    drawnSettings.push({ agent: true, group, all: [], now, tab, card, box, caption });
    $("settings").append(card);
    return [caption, tab];
  });
  $("cats").prepend(...tabs.flat().filter(Boolean), el("span", { className: "setname", id: "qwencaption", textContent: "Qwen4: for the model, not per agent", hidden: true }));
}

// the fields of the shown agent; drawn anew only when it is another one or was changed elsewhere, so that typing is not lost
function paintAgentTabs() {
  if (!profile) return;
  const set = agentNamed(profile).set, values = {};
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
    if (d.group === "behaviour") {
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
  const own = next && agentNamed(next) && agentNamed(next).set.start, was = profile;
  profile = next;
  seenStart = null;
  swapIn(profile ? own || kept : kept);
  if (!profile && drawnSettings[groupAt].agent) pickGroup(0);
  else if (profile && !was) pickGroup(drawnSettings.findIndex(d => d.agent));
  else findSettings();
  save();
  paint();
}

// "Edit" of the page Agents
function editAgent(name) {
  location.hash = "#/settings";
  showProfile(name);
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
  paintAgentTabs();
  $("qwencaption").hidden = !profile;
  redraw(pick, [agents.map(a => [a.name, a.set.user])], () => [el("option", { value: "", textContent: "Global (how Qwen4 starts, and the default)" }), ...agents.map(a => el("option", { value: a.name, textContent: a.name + (a.set.user ? " (" + a.set.user + ")" : "") }))]);
  pick.value = profile;
  pick.closest(".line").hidden = !agents.length;
  $("whatruns").hidden = Boolean(drawnSettings[groupAt] && drawnSettings[groupAt].agent) && !$("find").value;
  const own = profile ? savedStart() : null, differs = profile && (Boolean(drafts[profile]) || !samePlace(startOf(), own || kept));
  $("profilesave").hidden = $("profilecopy").hidden = !profile;
  $("profilesave").disabled = busy || !differs;
  $("profilecopy").disabled = busy || !profile || samePlace(startOf(), kept) && !own;
  $("profilenote").textContent = profile ? (own ? "These are the settings of the agent " + profile : "The agent " + profile + " has the settings of Global for Qwen4" + (differs ? "" : " until you save its own"))
    + (differs ? ", with changes that are not saved." : ".") + " Starting Qwen4 is on Global. The Qwen4 settings are only kept with the agent and change nothing in the cluster: they hold for a whole model, as Fast mode, the precision of the chat memory, guessing words ahead and the window do. What an agent has of its own is in the tabs under \"This agent\"." : "";
}

// all of the agent goes to the tool: what is empty is gone
async function saveAgent() {
  const name = profile, set = agentNamed(name).set, mine = drafts[name] || {}, options = { anew: true }, off = [];
  for (const f of spec.agents.fields.filter(f => f.name !== "start")) {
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
  const start = set.start || !samePlace(startOf(), kept) ? startOf() : null;  // an agent without its own keeps following Global
  if (start) options.start = JSON.stringify(start);
  const sure = mine.chat_mode === undefined || confirm("A new chat mode can start the model anew, which ends running answers. Save?");
  if (await run(cmd("pool agent"), [name], { options, sure })) { delete drafts[name]; paintProfile(); }
}
$("profilepick").onchange = () => showProfile($("profilepick").value);
$("profilesave").onclick = saveAgent;
$("profilecopy").onclick = () => { swapIn(kept); save(); paint(); };
