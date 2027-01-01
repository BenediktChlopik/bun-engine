// ---- Qwen4: its state, its files, its settings and tuning. The settings are the table "qwen4" of "help --json" (scripts/cli/cli_qwen4.py);
// this file draws whatever stands there and names none of them, except the four that change the command itself: MODEL, ENGINE, PC and CARDS.
const [ENGINE, PC, CARDS] = ["engine", "pc", "cards"], SAVED = "bun-engine-qwen4";
let chosen = {}, model = "", wanted = null, further = "", base = null, tune = {}, drawnSettings = [], listed = null;  // wanted: a file from a link that is not here yet

const items = () => spec.qwen4.groups.flatMap(g => g.items);
const running = () => spec.qwen4.servers.find(n => runs(state.services[n])) || null;
// Qwen4 as a model of the pool, if it runs there and not as a server of its own
const pooled = () => running() ? null : state.pool.models.find(m => m.name.startsWith("qwen") && ["ready", "loading"].includes(m.state)) || null;
const runs = service => Boolean(service && service.state !== "stopped");
const choiceOf = (item, id) => (item.id === CARDS ? cardChoices(item) : item.choices).find(c => c.id === id);
const plural = (n, word) => n + " " + word + (n === 1 ? "" : "s");

// the cards of this PC as choices; "many" stands for several of them, whatever they are
function cardChoices(item) {
  const cards = state ? state.cards : [];
  return [...item.choices, ...cards.map(c => ({ id: "gpu" + c.index, label: "Only " + c.name + (cards.length > 1 ? " (" + c.index + ")" : ""), words: ["--main", c.index] })),
    ...(cards.length > 1 ? [{ id: "many", label: "All " + cards.length, words: ["--cards", "all"] }] : [])];
}

// ---- which settings do not go together
const isSet = (item, store) => item.choices ? Boolean(store[item.id]) : Boolean(store[item.id]);
const nameOf = (item, store) => [item.id, item.choices ? item.id + ":" + store[item.id] : item.id];
const refuses = (item, choice) => (choice && choice.no && choice.no.length ? choice.no : item.no) || [];

// why a setting (or one of its choices) cannot be taken now; "" if it can
function against(item, choice, store, list) {
  if (list === tune.items) {
    const other = list.find(o => o !== item && isSet(o, store) && clash(item, choice, o, store));
    return other ? "Not together with: " + other.label : "";
  }
  if (store[ENGINE] && item.id !== ENGINE && !item.every && !(item.llama && store[ENGINE] === "llama")) return "Only on the standard engine";
  if (store[PC] && item.id !== PC && !item.pc) return "Not with a second PC";
  if (item.wants === PC && !store[PC]) return "Only with a second PC";
  if (item.wants && item.wants !== PC && !store[PC]) {
    const [id, wanted] = item.wants.split(":");
    if (store[id] !== wanted) return "Only with several cards";
  }
  const other = list.find(o => o !== item && isSet(o, store) && clash(item, choice, o, store));
  return other ? "Not together with: " + other.label : "";
}

function clash(item, choice, other, store) {
  const mine = [item.id, item.id + ":" + (choice ? choice.id : "")], theirs = nameOf(other, store);
  const otherChoice = other.choices ? choiceOf(other, store[other.id]) : null;
  return refuses(item, choice).some(n => theirs.includes(n)) || refuses(other, otherChoice).some(n => mine.includes(n));
}

// ---- which model: what is picked; else the usual one, if it is here; else one that is here. Nothing is fetched as long as something can be started
const wholeOnes = () => state.qwen4.models.filter(m => m.qwen4 && m.whole);
const modelNow = () => model || (wholeOnes().some(m => m.model === state.qwen4.usual) || !wholeOnes().length ? state.qwen4.usual : wholeOnes()[0].model);
// {name, whole, bytes, link, file} of a model: a file on this PC, or one that can be fetched
function modelOf(word) {
  const here = state.qwen4.models.find(m => m.qwen4 && m.model === word), offer = [...spec.qwen4.offers, ...(wanted ? [wanted] : [])].find(o => o.model === word);
  return here && here.whole ? here : { ...offer, ...(here || {}), bytes: offer ? offer.bytes : 0, link: (here || offer || {}).link || "", name: (here || offer || {}).name || word, whole: false };
}
const toFetch = o => o.bytes ? size(o.bytes - (state.qwen4.table && o.bytes > TABLE ? TABLE : 0)) : "";  // the n-gram table is fetched once
const TABLE = 11520258240;
const pickModel = word => { model = word === state.qwen4.usual && wholeOnes().some(m => m.model === word) ? "" : word; changed(); };
const fetching = () => (state.jobs.download || {}).state === "running";

// ---- the words for the command
const quote = w => /^[\w@%+=:,./-]+$/.test(w) ? w : "'" + w.replace(/'/g, "'\\''") + "'";
const valueOk = item => new RegExp("^(?:" + item.form + ")$").test(chosen[item.id] ?? tune.store[item.id] ?? "");

function wordsOf(item, store) {
  if (!isSet(item, store)) return [];
  if (item.choices) return (choiceOf(item, store[item.id]) || { words: [] }).words;
  return item.words || [item.flag, (item.prefix || "") + store[item.id].trim()];
}

function split(text) {  // what was typed as further options: before and behind "--"
  const parts = (" " + text + " ").split(" -- ");
  return [parts[0].trim(), parts.slice(1).join(" -- ").trim()];
}

// {server, extra}: what "start" gets. wrong: a value that its own rule does not allow
function command() {
  const all = items(), used = all.filter(i => isSet(i, chosen) && !against(i, i.choices ? choiceOf(i, chosen[i.id]) : null, chosen, all));
  const goesBehind = i => Boolean(i.after || (i.sets && chosen[PC]));  // with two PCs "--set" goes on to "rusting run" behind "--"
  const first = used.filter(i => i.id === PC), before = [...first, ...used.filter(i => i.id !== PC && !goesBehind(i))].flatMap(i => wordsOf(i, chosen));
  const [more, behind] = split(further), after = [...used.filter(goesBehind).flatMap(i => wordsOf(i, chosen)).map(quote), behind].filter(Boolean);
  const now = modelNow(), own = !chosen[ENGINE] && now !== state.qwen4.usual ? ["--model", now] : [];
  const text = [...[...before, ...own].map(quote), more, ...(after.length ? ["--", ...after] : [])].filter(Boolean).join(" ");
  return { server: chosen[PC] ? spec.qwen4.servers[spec.qwen4.servers.length - 1] : spec.qwen4.servers[0], extra: text, wrong: used.find(i => i.form && !valueOk(i)) };
}

// the other way round: settings from the words with which it was started
function fromWords(words) {
  const at = words.indexOf("--"), sides = at < 0 ? [words, []] : [words.slice(0, at), words.slice(at + 1)], rest = [[], []], store = {};
  let file = "";
  sides.forEach((side, behind) => {
    side = side.flatMap(w => /^--[\w-]+=/.test(w) ? [w.slice(0, w.indexOf("=")), w.slice(w.indexOf("=") + 1)] : [w]).map(w => w === "--parallel" ? "--users" : w);
    const known = items().filter(i => i.sets || Boolean(i.after) === Boolean(behind));
    for (let i = 0; i < side.length; i++) {
      if (side[i] === "--no-wait") continue;
      if (side[i] === "--model" && !behind) { file = side[++i] || ""; continue; }
      const same = list => list && list.length && list.every((w, n) => side[i + n] === w);
      const hit = known.map(item => {
        const c = item.choices && (item.id === CARDS ? cardChoices(item) : item.choices).find(x => same(x.words));
        // a second "--helper", or a value this field cannot hold ("--split lanes"), stays as it was typed, behind "Further options"
        const pre = item.prefix || "", valued = item.flag === side[i] && side[i + 1] !== undefined && side[i + 1].startsWith(pre) && store[item.id] === undefined && (!item.form || new RegExp("^(?:" + item.form + ")$").test(side[i + 1].slice(pre.length)));
        return c ? [item, c.id, c.words.length] : same(item.words) ? [item, true, item.words.length] : valued ? [item, side[i + 1].slice(pre.length), 2] : null;
      }).find(Boolean);
      if (!hit) { rest[behind].push(quote(side[i])); continue; }
      store[hit[0].id] = hit[1];
      i += hit[2] - 1;
    }
  });
  return { chosen: store, model: file, further: [rest[0].join(" "), rest[1].length ? "-- " + rest[1].join(" ") : ""].filter(Boolean).join(" ") };
}

const lastWords = () => {
  const s = state.services[running()] || spec.qwen4.servers.map(n => state.services[n]).find(x => x && x.typed);
  // a cluster of DeepSeek or llama.cpp is not Qwen4's to take over: its settings are on the page Cluster (clusterstart.js)
  return s && s.typed && !(s === state.services.cluster && clusterFromWords(s.typed).kind !== "rusting") ? s.typed.filter(w => w !== "--no-wait") : null;
};

// what was picked in this browser counts until Qwen4 is started with something else, from another device for example
function remembered() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(SAVED) || "null"); } catch (e) { /* nothing saved */ }
  const last = lastWords(), now = JSON.stringify(last);
  if (saved && (saved.base === now || !last)) return { ...saved, base: now };
  return { ...(last ? fromWords(last) : { chosen: {}, model: "", further: "" }), base: now };
}

function save() {
  if (profile) return;  // an agent's settings are saved with the agent (agentset.js)
  try { localStorage.setItem(SAVED, JSON.stringify({ chosen, model, wanted, further, base })); } catch (e) { /* no storage */ }
}

function changed() {
  save();
  paint();
}

// is what runs started with something else than what is picked?
function pending() {
  const name = running();
  if (profile || !name || !lastWords()) return false;
  const now = command(), was = fromWords(lastWords()), tidy = o => JSON.stringify(Object.entries(o).filter(([, v]) => v).sort());
  return now.server !== name && !(name === "rusting" && now.server === "qwen") || tidy(was.chosen) !== tidy(chosen) || (was.model || state.qwen4.usual) !== modelNow() || was.further.trim() !== further.trim();
}

// ---- one setting: a list, a switch or a value. It is built once, so what is typed stays; update() follows the rest
function setting(item, store, list, change, idp = "") {
  if (item.fixed) return { item, node: el("div", { className: "feature" }, el("b", { textContent: item.label }), dim(item.help)), update: () => {} };
  const id = "set-" + idp + (list === tune.items ? "tune-" : "") + item.id, help = el("p", { className: "dim", id: id + "-help" }), need = el("div", { className: "need" }), label = el("label", { htmlFor: id, textContent: item.label });
  const parts = [label];
  let input;
  if (item.choices) {
    input = el("select", { id });
    input.onchange = () => { store[item.id] = input.value; change(); };
  } else if (item.words) {
    input = el("input", { id, type: "checkbox", aria: { role: "switch" } });
    input.onchange = () => { store[item.id] = input.checked; change(); };
  } else {
    input = el("input", { id, placeholder: item.hint, autocomplete: "off", autocapitalize: "off", spellcheck: false, inputMode: /^[\d.]+$/.test(item.hint) ? "decimal" : "text", className: /^\d*$/.test(item.hint) ? "" : "long" });
    input.oninput = () => { store[item.id] = input.value.trim(); change(); };
  }
  input.setAttribute("aria-describedby", help.id);
  parts.push(input.tagName === "INPUT" && !item.words ? el("span", { className: "unit" }, input, item.unit) : input, help, need);
  const node = el("div", { className: "feature" }, ...parts);

  const update = () => {
    const value = store[item.id], choice = item.choices ? choiceOf(item, value || "") || item.choices[0] : null, why = against(item, choice && choice.id ? choice : null, store, list);
    if (item.choices) {
      const every = item.id === CARDS ? cardChoices(item) : item.choices;
      redraw(input, every.map(c => [c.id, c.label, against(item, c, store, list)]), () => every.map(c => {
        const no = c.id && !why ? against(item, c, store, list) : "";
        return el("option", { value: c.id, textContent: c.label + (no ? "  (" + no[0].toLowerCase() + no.slice(1) + ")" : ""), disabled: Boolean(no) });
      }));
      input.value = value || "";
    } else if (item.words) input.checked = Boolean(value);
    else if (document.activeElement !== input) input.value = value || "";
    if (item.form) input.classList.toggle("wrong", Boolean(value) && !new RegExp("^(?:" + item.form + ")$").test(value));
    input.disabled = Boolean(why);
    help.textContent = why || [item.help, choice && choice.help].filter(Boolean).join(" ");
    const wanted = (choice && choice.needs) || (item.words && value ? item.needs : null), extra = wanted && !state.qwen4.extras[wanted] ? spec.qwen4.extras[wanted] : null;
    redraw(need, extra, () => extra ? getExtra(extra) : null);
  };
  return { item, node, update };
}

function getExtra(extra, short = false) {
  const [kind, name] = extra.job;
  return button("Get" + (short ? "" : " " + extra.label) + (extra.bytes ? " (" + size(extra.bytes) + ")" : ""), () => job(kind, name, { extra: extra.extra }));
}

// the usual ones first, the others behind "More"
function settingList(list, store, change) {
  const all = list.map(i => setting(i, store, list === tune.items ? list : items(), change)), rare = all.filter(s => s.item.rare), often = all.filter(s => !s.item.rare);
  const box = el("div", { className: "features" }, ...often.map(s => s.node));
  if (rare.length) box.append(el("details", {}, el("summary", { textContent: "More" }), el("div", { className: "features" }, ...rare.map(s => s.node))));
  return { all, box };
}

// ---- built once from the table
function buildQwen() {
  ({ chosen, model, wanted = null, further, base } = remembered());
  $("settings").replaceChildren(...spec.qwen4.groups.map((g, at) => {
    const { all, box } = settingList(g.items, chosen, changed), now = el("span"), last = g.items.some(i => i.id === ENGINE);
    if (last) {
      const input = el("input", { value: further, className: "grow", id: "further", autocomplete: "off", autocapitalize: "off", spellcheck: false, placeholder: "--set NAME=VALUE" });
      input.oninput = () => { further = input.value; changed(); };
      box.append(el("div", { className: "feature" }, el("label", { htmlFor: "further", textContent: "Further options" }), dim("Everything else that \"start qwen\" takes, as in the terminal."), el("div", { className: "need line" }, input)));
    }
    const tab = el("button", { type: "button", onclick: () => pickGroup(at) }, el("span", { textContent: g.label }), now), card = el("section", { className: "card group" }, el("h3", { textContent: (g.set ? g.set + ": " : "") + g.label }), box);
    drawnSettings.push({ all, now, last, tab, card, set: g.set || "" });
    return card;
  }));
  // groups of one set, such as "Our switches", stand under its name
  $("cats").replaceChildren(...drawnSettings.flatMap((d, at) => d.set && d.set !== (drawnSettings[at - 1] || {}).set ? [el("span", { className: "setname", textContent: d.set }), d.tab] : [d.tab]));
  buildAgentTabs();
  pickGroup(0);
  tune = { items: spec.qwen4.tune, store: {} };
  const { all, box } = settingList(tune.items, tune.store, () => paint()), about = el("div", { className: "dim" }), go = el("div", { className: "line" });
  tune = { ...tune, all, about, go };
  $("tunepanel").append(about, box, go);
  buildBeside();
  buildManage();
}

// ---- the settings, one kind at a time; a search goes through all of them
let groupAt = 0;

function pickGroup(at) {
  groupAt = at;
  $("find").value = "";
  findSettings();
  if (state) paintProfile();  // "What will run" is not for an agent's own tabs
}

function findSettings() {
  const wanted = $("find").value.trim().toLowerCase();
  drawnSettings.forEach(({ tab, card, agent, caption }, at) => {
    if (agent) {  // only while an agent is the profile
      tab.hidden = !profile;
      if (caption) caption.hidden = !profile;
      if (!profile) { card.hidden = true; return; }
    }
    let found = 0;
    for (const node of card.querySelectorAll(".feature")) {
      const hit = !wanted || node.textContent.toLowerCase().includes(wanted);
      node.classList.toggle("unfound", !hit);
      if (hit) found++;
      if (hit && wanted && node.closest("details")) node.closest("details").open = true;
    }
    for (const title of card.querySelectorAll("h4")) title.classList.toggle("unfound", Boolean(wanted));
    card.hidden = wanted ? !found : at !== groupAt;
    tab.setAttribute("aria-pressed", String(!wanted && at === groupAt));
  });
  paintAgentFind(wanted);
}

// ---- the top panel: the model and the few settings that matter most, in one overview.
// It names nothing of its own: model, "users" and "vision" share the same store as the full Settings below, so both stay in step.
let manage = null;
const itemById = id => items().find(i => i.id === id);

function buildManage() {
  const modelSel = el("select", { id: "manage-model", aria: { label: "Model" } });
  modelSel.onchange = () => pickModel(modelSel.value);
  const modelHelp = dim(""), modelField = el("div", { className: "feature" }, el("label", { htmlFor: "manage-model", textContent: "Model" }), modelSel, modelHelp);

  const usersItem = itemById("users"), visionItem = itemById("vision");
  const usersCtl = usersItem ? setting(usersItem, chosen, items(), changed, "top-") : null;
  const visionCtl = visionItem ? setting(visionItem, chosen, items(), changed, "top-") : null;

  // Thinking on/off: no flag (the model reasons as the program asks) vs. "--reasoning-effort none"
  const thinkIn = el("input", { id: "manage-think", type: "checkbox", aria: { role: "switch" } });
  thinkIn.onchange = () => { if (thinkIn.checked) delete chosen.effort; else chosen.effort = "none"; changed(); };
  const thinkField = el("div", { className: "feature" }, el("label", { htmlFor: "manage-think", textContent: "Thinking" }), thinkIn, dim("Let the model reason before it answers."));

  // Optimize: open the tuning for this model and number of chats
  const optBtn = button("Optimize", () => {
    if (chosen.users && tune.store) tune.store.chats = chosen.users;
    location.hash = "#/models";
    $("tunepanel").hidden = false;
    $("tuning").setAttribute("aria-expanded", "true");
    setTimeout(() => $("tunepanel").scrollIntoView({ behavior: "smooth", block: "nearest" }), 50);  // the page is shown first
    paint();
  }, "small", false, "Find faster settings for this model and number of chats at once");
  const optField = el("div", { className: "feature" }, el("label", { textContent: "Faster" }), optBtn, dim("Measures settings and keeps the quickest."));

  $("manage").replaceChildren(modelField, ...(usersCtl ? [usersCtl.node] : []), thinkField, ...(visionCtl ? [visionCtl.node] : []), optField);
  manage = { modelSel, modelHelp, usersCtl, thinkIn, visionCtl };
}

function paintManage() {
  if (!manage) return;
  // what is here, then what can be fetched: so the list is never empty, and what is picked is what the green button starts or fetches
  const here = wholeOnes(), now = modelNow(), it = modelOf(now), rest = [...spec.qwen4.offers, ...(wanted ? [wanted] : [])].filter(o => !here.some(m => m.model === o.model));
  if (!it.whole && !rest.some(o => o.model === now)) rest.push({ model: now, name: it.name, bytes: it.bytes });
  const option = (m, text) => el("option", { value: m.model, textContent: text }), group = (label, list) => el("optgroup", { label }, ...list);
  redraw(manage.modelSel, [here.map(m => [m.model, m.name]), rest.map(o => [o.model, toFetch(o)])], () => [here.length ? group("On this PC", here.map(m => option(m, m.name))) : null,
    rest.length ? group("Can be fetched", rest.map(o => option(o, o.name + (toFetch(o) ? " (" + toFetch(o) + ")" : "")))) : null]);
  manage.modelSel.value = now;
  manage.modelHelp.textContent = it.whole ? "" : fetching() ? "Not here yet. It can start when the download is done." : "Not on this PC yet: the button below fetches it.";
  if (manage.usersCtl) {
    manage.usersCtl.update();
    manage.usersCtl.node.hidden = Boolean(pooled());  // the cluster's number is the switch above
  }
  if (manage.visionCtl) manage.visionCtl.update();
  manage.thinkIn.checked = chosen.effort !== "none";
  manage.thinkIn.disabled = busy;
  // what the closed "Start options" say: model, chats, thinking, and how much else is not as usual
  const more = items().filter(i => !["users", "effort"].includes(i.id) && isSet(i, chosen)).length + (further.trim() ? 1 : 0);
  $("summary").textContent = "Start options: " + [it.name, chosen.users && !pooled() ? plural(Number(chosen.users), "chat") : "", chosen.effort === "none" ? "thinking off" : "thinking on", more ? plural(more, "other change") : ""].filter(Boolean).join(", ") + ".";
}

// ---- the files
function paintFiles() {
  const q = state.qwen4, here = q.models.filter(m => m.qwen4), other = q.models.filter(m => !m.qwen4), now = modelNow(), offers = spec.qwen4.offers.filter(o => !here.some(m => m.model === o.model));
  const on = state.services.other;  // its file has "Stop" instead of "Start"
  redraw($("files"), [here, other, now, offers.map(o => [o.model, toFetch(o)]), fetching(), runs(on) && on.typed], () => [
    ...here.map(m => {
      const input = el("input", { type: "radio", name: "model", checked: m.model === now, disabled: !m.whole });
      input.onchange = () => pickModel(m.model);
      return el("label", { className: "file" }, input, el("span", {}, m.name, el("small", { textContent: [m.bytes ? size(m.bytes) : "", m.from, m.whole ? "" : m.link ? "not finished" : "not finished, or without its second part"].filter(Boolean).join(", ") })),
        m.whole || fetching() || !m.link ? null : button("Go on", () => getModel(m)));
    }),
    ...offers.map(o => el("div", { className: "file" }, el("span", {}, o.name, el("small", { textContent: toFetch(o) + ", " + o.about })), button("Get", () => getModel(o), "", fetching()))),
    ...other.map(otherFile)]);
}

// fetches a model and picks it, so that "Start" means this one afterwards
async function getModel(m, kind = "download") {
  if (!await job(kind, m.link, { options: m.file ? { file: m.file } : {} })) return;
  if (!spec.qwen4.offers.some(o => o.model === m.model)) wanted = { name: m.name, model: m.model, bytes: m.bytes, link: m.link, file: m.file, about: m.about || "" };
  model = m.model;
  changed();
}

async function findFiles(link) {
  const box = $("found");
  box.hidden = false;
  box.replaceChildren(dim("Asking Hugging Face …"));
  try {
    listed = { link, ...JSON.parse(await read("hf", [link], { json: true })) };
    paintFound();
  } catch (e) {
    listed = null;
    box.replaceChildren(el("p", { className: "bad", textContent: e.message }));
  }
}

function paintFound() {
  if (!listed) return;
  const f = listed, one = b => el("div", { className: "file" }, el("span", {}, b.name, el("small", { textContent: size(b.bytes) + (b.best ? ", made for small cards" : "") + (b.newer ? ", here in an earlier version" : b.here ? ", here" : b.fetch < b.bytes ? ", " + size(b.fetch) + " to fetch" : "") })),
    b.newer ? button("Update", () => job("download", f.repo, { options: { file: b.name, new: true } }), "", b.fetch > f.free, b.fetch > f.free ? "Too little room on the disk" : "The old file stays until the new one is here and checked") :
    b.here ? null : button("Get", () => f.qwen4 ? getModel({ name: b.name, model: b.model, bytes: b.bytes, link: f.repo, file: b.name }) : job("download", f.repo, { options: { file: b.name } }), b.best ? "main" : "", b.fetch > f.free, b.fetch > f.free ? "Too little room on the disk" : ""));
  const list = [...f.builds.filter(b => b.best), ...f.builds.filter(b => !b.best)];
  $("found").replaceChildren(el("p", { textContent: f.repo + ". " + (f.qwen4 ? "Qwen4: it runs with everything on this page." : "Not a Qwen4 (" + (f.architecture || "unknown") + "): " + (spec.qwen4.others.runs.includes(f.architecture)
    ? "RustingStrata runs it: fetch a file, then Start it in the list above." : "it can be fetched, but this page cannot start it.")) }),
    f.login ? el("p", { className: "dim" }, "Its owner wants you to accept terms first, with your own account: ", el("a", { href: "https://huggingface.co/" + f.repo, target: "_blank", rel: "noreferrer", textContent: "open its page" }), ". Then save your token under Hugging Face login below.") : "",
    list.length ? el("div", { className: "rows" }, ...list.map(one)) : el("p", { textContent: "No GGUF file there. Look for a repository with GGUF in its name." }),
    dim(size(f.free) + " free on the disk. A download goes on in the background, also after a stop."));
}

// ---- tuning
function paintTune() {
  const name = running(), here = state.jobs.work, all = items();
  tune.all.forEach(s => s.update());
  redraw(tune.about, [state.qwen4.tuned, modelNow()], () => [el("p", { textContent: "For " + modelOf(modelNow()).name + ". " + "It tries settings one after the other and keeps what is faster. A stopped run goes on where it was." }),
    el("p", { textContent: state.qwen4.tuned ? "So far: " + state.qwen4.tuned : "Not tuned yet on this PC." })]);
  const wrong = tune.items.find(i => i.form && isSet(i, tune.store) && !new RegExp("^(?:" + i.form + ")$").test(tune.store[i.id]));
  const busyNow = here && here.state === "running", reason = !state.qwen4.engine ? "The engine has to be built first." : !modelOf(modelNow()).whole ? "The model has to be fetched first." : wrong ? wrong.label + ": this value is not possible." : busyNow ? "Not beside: " + here.title : name === "cluster" ? "Stop the two PCs first." : "";
  redraw(tune.go, [reason, name], () => [button(name ? "Stop Qwen4 and tune" : "Start tuning", startTuning, "main", Boolean(reason)), el("span", { className: "dim", textContent: reason || (name ? "Qwen4 starts again afterwards." : "") })]);
  function startTuning() {
    const words = [...tune.items.filter(i => isSet(i, tune.store) && !against(i, i.choices ? choiceOf(i, tune.store[i.id]) : null, tune.store, tune.items)).flatMap(i => wordsOf(i, tune.store)),
      ...all.filter(i => i.tune && isSet(i, chosen)).flatMap(i => wordsOf(i, chosen)), ...(modelNow() !== state.qwen4.usual ? ["--model", modelNow()] : [])];
    if (words.includes("--lossy") && !confirm("Answers can differ: this tuning also takes settings that change what the model writes, where faster. Start it?")) return;
    job("tune", "", { extra: words.map(quote).join(" "), options: name ? { restart: true } : {} });
  }
}

// ---- the top: state, and the one next step
function nextStep() {
  if (profile) return { text: "These are the settings of the agent " + profile + ". Qwen4 starts with those of Global.", label: "" };
  const q = state.qwen4, name = running(), s = state.services[name], jobs = state.jobs, now = command();
  const card = Object.values(jobs).find(j => j.state === "running" && j.card);
  if (name) return pending() ? { text: "Your changes count after a restart.", label: "Restart with the changes", kind: "main", act: restart, bar: true } : { text: "", label: "" };
  if (pooled()) return { text: "Runs in the cluster as \"" + pooled().name + "\". Its settings are those of the cluster, on the page Cluster.", label: "" };
  if (card) return { text: card.title + ". Qwen4 can start when that is done.", label: "" };
  if (now.wrong) return { text: now.wrong.label + ": this value is not possible.", label: "Start Qwen4", kind: "main", off: true };
  if (!chosen[ENGINE] && !chosen[PC]) {
    const it = modelOf(modelNow()), missing = !it.whole;
    if (fetching() && (missing || jobs.download.kind === "setup")) return { text: "Qwen4 can start when this is done.", label: "" };
    if ((jobs.work || {}).state === "running" && jobs.work.kind === "build" && !q.engine) return { text: "Qwen4 can start when the engine is built.", label: "" };
    if (missing && !it.link) return { text: it.name + " is not on this PC. Pick another model.", label: "Start Qwen4", kind: "main", off: true };
    const what = it.name + (toFetch(it) ? " (" + toFetch(it) + ")" : "");
    if (missing) return { text: q.engine ? "Fetches " + what + "." : "Fetches " + what + " and builds the engine (several minutes).", label: q.engine ? "Get " + it.name : "Set up Qwen4", kind: "main", act: () => getModel(it, q.engine ? "download" : "setup") };
    if (!q.engine) return { text: "The model is here. The engine has to be built once, which takes several minutes.", label: "Build the engine", kind: "main", act: () => job("build") };
  }
  if (clusterOn()) return { text: "The cluster above already answers. Qwen4 beside it needs room of its own on the card.", label: "Start Qwen4", kind: "", act: start };
  return { text: s && s.last || "", label: "Start Qwen4", kind: "main", act: start, bar: true };
}

const start = () => run(cmd("start"), [command().server], { extra: command().extra });
async function restart() {
  if (await run(cmd("stop"), [running()], { sure: true })) await start();
}

function paintTop() {
  const name = running(), s = name ? state.services[name] : pooled() && { ...pooled(), url: state.pool.url }, live = s && s.live, ended = !s && spec.qwen4.servers.map(n => state.services[n]).find(Boolean), next = nextStep();
  const words = { ready: "Ready", loading: "Loading", failed: "Failed", broken: "Failed" };
  $("qwen").hidden = Boolean(pooled());  // then the card above says all of it
  $("qwenstate").textContent = s ? words[s.state] || s.state : ended ? "Ended by itself" : "Off";
  $("qwenstate").className = s ? s.state : ended ? "failed" : "";
  $("live").replaceChildren(...(s && s.state === "loading" ? [el("p", { className: "dim", textContent: s.last || "Loading the model …" })] : s ? qwenLive(live) : []));
  $("address").hidden = !s;
  if (s) $("address").firstElementChild.textContent = s.url;
  const text = next.text || (ended && ended.last) || "";
  $("next").textContent = text;
  $("next").hidden = !text;
  const log = name || spec.qwen4.servers.find(n => state.services[n]);
  redraw($("actions"), [name, next.label, next.off, log, s && s.state], () => [
    next.label ? button(next.label, () => nextStep().act(), next.kind, next.off) : null,
    name ? button("Stop", () => run(cmd("stop"), [name]), "danger") : null,
    log ? button("Log", () => showLog(log)) : null,
    name && s.state === "ready" ? button("Where the time went", () => showDay(log)) : null]);
  const auto = state.autostart || { servers: {} }, first = spec.qwen4.servers[0], can = state.qwen4.engine && !chosen[PC];
  $("withpc").hidden = !can && !(first in auto.servers);
  $("withpc").firstElementChild.checked = first in auto.servers;
  $("withpc").firstElementChild.disabled = busy;
  paintBar();
}

// the bar at the bottom: the next step, wherever the page is scrolled to
function paintBar() {
  const name = running(), next = nextStep(), away = !$("qwen").hidden && $("qwen").getBoundingClientRect().bottom < 60 && next.bar;
  $("bar").hidden = !away || !next.label;
  $("bar").firstElementChild.textContent = name ? next.text : "Qwen4 is off";
  Object.assign($("bar").lastElementChild, { textContent: next.label, disabled: busy || Boolean(next.off) });
}

const showLog = name => view("Log of " + name, "", () => read("logs", [name], { lines: "300" }));
const showDay = name => view("Where the time went", "Counting …", () => read("logs", [name], { day: true }));

// ---- work in the background
function paintJobs() {
  const waiting = state.pool.models.filter(m => m.state === "waiting");
  redraw($("jobs"), [state.jobs, waiting.map(m => [m.name, m.why, m.asked])], () => [...waiting.map(m => el("div", { className: "job stopped" },
    el("b", { textContent: m.name + " starts as soon as there is room" }), dim((m.asked ? plural(m.asked, "request") + " waiting. " : "") + (m.why ? m.why[0].toUpperCase() + m.why.slice(1) + "." : "")),
    el("div", { className: "line" }, button("Do not wait", () => run(cmd("pool unload"), [m.name]))))), ...Object.entries(state.jobs).map(([lane, j]) => {
    const going = j.state === "running", ready = { done: "Done", failed: "Did not work", stopped: "Stopped" }[j.state], far = going && j.total ? [meter(100 * j.done / j.total, true),
      dim((j.unit === "GB" ? j.done.toFixed(1) + " of " + j.total.toFixed(1) + " GB" : j.done + " of about " + plural(j.total, "try").replace("trys", "tries")) + (j.left ? ", about " + since(60 * j.left) + " left" : ""))] : [];
    return el("div", { className: "job " + j.state }, el("b", { textContent: j.title }), ...far, el("p", { className: "dim", textContent: (ready ? ready + " after " : "For ") + since(j.seconds) + (j.last ? ". " + j.last : "") }),
      j.terminal ? null : el("div", { className: "line" }, button("Output", () => view(j.title, "", () => read("job log", [lane]))),
        button(going ? "Stop" : "Close", () => run(cmd("job stop"), [lane]), going ? "danger" : "")));
  })]);
}

// ---- what stands beside Qwen4
function buildBeside() {
  $("beside").append(...spec.qwen4.beside.map(b => {
    const act = el("div", { className: "line" }), lossy = el("input", { type: "checkbox" }), form = b.fields ? dietForm(b.fields) : null;
    const node = el("div", { className: "file" }, el("span", {}, b.label, about(b.help), b.lossy ? el("label", { className: "check" }, lossy, "Also settings with which answers can differ") : null, form && form.node,
      b.shows ? el("div", { className: "line" }, ...b.shows.map(words => button(cmd(words).label, () => read(words).then(text => view(b.label, text)).catch(e => tell(e.message, true)), "small"))) : null), act);
    const startJob = (more = "") => {
      if (lossy.checked && !confirm("Answers can differ: this tuning also takes settings that change what the model writes, where faster. Start it?")) return;
      job(b.job, "", { options: b.restart ? { restart: true } : {}, extra: [more, lossy.checked ? "--lossy" : ""].filter(Boolean).join(" ") });
    };
    b.update = () => {
      if (form) form.update();
      if (b.switch) {
        const s = b.switch === "nightshift" ? { on: state.nightshift, note: state.nightshift && (state.jobs.night || {}).state === "running" ? "running" : "" } : b.words ? { on: state[b.switch] } : state[b.switch];
        const [word, ...more] = b.words || [b.switch];
        return redraw(act, [s.on, s.note], () => el("label", { className: "toggle" },
          el("input", { type: "checkbox", aria: { role: "switch" }, checked: s.on, onchange: e => run(cmd(word), [...more, e.target.checked ? "on" : "off"]) }),
          el("span", { textContent: (s.on ? "On" : "Off") + (s.note ? ", " + s.note : "") })));
      }
      const jobNow = b.job && Object.entries(state.jobs).find(([, j]) => j.kind === b.job && j.state === "running"), on = b.server ? runs(state.services[b.server]) : Boolean(jobNow);
      const extra = b.needs && !state.qwen4.extras[b.needs] ? spec.qwen4.extras[b.needs] : null, ready = b.once && b.needs && !extra;
      redraw(act, [on, extra, ready, jobNow && jobNow[0]], () => extra && b.server ? getExtra(extra, true) : ready ? el("span", { className: "dim", textContent: "Ready" })
        : on ? button("Stop", () => b.server ? run(cmd("stop"), [b.server], { sure: true }) : run(cmd("job stop"), [jobNow[0]]), "danger")
        : [button(b.once ? (extra ? "Set up" : "Run") : "Start", () => form ? startDiet(form) : b.server ? run(cmd("start"), [b.server]) : startJob()),
          b.also ? button(b.also.label, () => startJob(b.also.extra)) : null]);
    };
    return node;
  }));
}

function paintQwen() {
  const last = JSON.stringify(lastWords());
  if (base !== last) {  // started anew, in a terminal or from another device: its settings count, unless they are what is picked here
    if (lastWords() && running()) {
      const fresh = fromWords(lastWords());
      if (!profile) swapIn(fresh);
      else {  // they are Global's: an agent without settings of its own shows them, too
        if (!savedStart() && samePlace(startOf(), kept)) swapIn(fresh);
        kept = fresh;
      }
    }
    base = last;
    save();
  }
  paintTop();
  paintJobs();
  paintFiles();
  paintOthers();
  paintVoice();
  paintManage();
  for (const { all, now, last: engineGroup } of drawnSettings.filter(d => !d.agent)) {
    all.forEach(s => s.update());
    const set = all.filter(s => isSet(s.item, chosen)).map(s => s.item.choices ? s.item.label + ": " + (choiceOf(s.item, chosen[s.item.id]) || { label: "" }).label : s.item.words ? s.item.label : s.item.label + ": " + chosen[s.item.id]);
    if (engineGroup && further.trim()) set.push(further.trim());
    now.textContent = set.length > 1 ? plural(set.length, "change") : set[0] || "Usual";
    now.className = set.length ? "set" : "";
  }
  if (!$("tunepanel").hidden) paintTune();
  const now = command();
  $("whatruns").querySelector("code").textContent = ["bun-engine start", now.server, now.extra].filter(Boolean).join(" ");
  $("dryrun").disabled = busy;
  spec.qwen4.beside.forEach(b => b.update());
}

$("address").lastElementChild.onclick = () => copy($("address").firstElementChild.textContent);
$("copyrun").onclick = () => copy($("whatruns").querySelector("code").textContent);
$("dryrun").onclick = async () => {
  const now = command();
  if (await run(cmd("start"), [now.server], { extra: now.extra, options: { "dry-run": true } })) view("What would run", output.text);
};
$("find").oninput = findSettings;
$("usual").onclick = () => {
  for (const k of Object.keys(chosen)) delete chosen[k];
  further = $("further").value = "";
  changed();
};
$("withpc").firstElementChild.onchange = event => run(cmd(event.target.checked ? "autostart" : "autostart off"), [spec.qwen4.servers[0]], event.target.checked ? { extra: command().extra } : {});
$("bar").lastElementChild.onclick = () => nextStep().act();
$("link").onsubmit = event => {
  event.preventDefault();
  findFiles(event.target.elements.link.value.trim() || spec.qwen4.repo);
};
$("tuning").onclick = () => {
  $("tunepanel").hidden = !$("tunepanel").hidden;
  $("tuning").setAttribute("aria-expanded", String(!$("tunepanel").hidden));
  paint();
};
