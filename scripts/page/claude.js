// ---- Claude: Claude Confidence, Claude's look at what the local models answer ("bun-engine cluster judge", scripts/cli/cli_judge.py). All text of
// chats and of Claude is put in as text, never as markup
let claudeSeen = "", claudeData = null;
const claudeOpened = new Set();

const judgeRun = async (...words) => { await run(cmd("pool judge"), words); claudeSeen = ""; paintClaude(); };
const when = at => new Date(at * 1000).toLocaleString();
const spent = s => count(s.calls) + " calls (" + s.failed + " failed, " + s.unknown + " unknown): in " + count(s.input) + ", cache write " + count(s.cache_write)
  + ", cache read " + count(s.cache_read) + ", out " + count(s.output) + (s.usd ? ", " + s.usd.toFixed(6) + " $ by list price" : "");

function claudeFold(id, title, ...children) {
  return el("details", { className: "group", open: claudeOpened.has(id), ontoggle: event => claudeOpened[event.target.open ? "add" : "delete"](id) },
    el("summary", {}, title), el("div", { className: "text" }, ...children));
}

function claudeField(label, value, save, hint) {
  const input = el("input", { value: String(value), aria: { label }, inputMode: "decimal", autocomplete: "off" });
  const form = el("form", { className: "line" }, el("span", { className: "grow", textContent: label + (hint ? " (" + hint + ")" : "") }), input, el("button", { type: "submit", textContent: "Save", disabled: busy }));
  form.onsubmit = event => { event.preventDefault(); save(input.value.trim()); };
  return form;
}

// one of the models with a known price; by: "check_model", "answer_model" or "chat_model"
function claudeModel(d, label, by) {
  const pick = el("select", { aria: { label }, disabled: busy },
    ...Object.entries(d.prices).map(([m, [input, output]]) => el("option", { value: m, textContent: m + " (" + input + " $ in, " + output + " $ out per million)" })));
  pick.value = d.config[by];
  pick.onchange = () => judgeRun("set", by, pick.value);
  return el("div", { className: "line" }, el("span", { className: "grow", textContent: label }), pick);
}

function claudeSettings(d) {
  const c = d.config, api = c.route === "api";
  const owner = el("select", { aria: { label: "Owner (whose pool key is yours)" }, disabled: busy }, el("option", { value: "", textContent: "not named" }),
    ...d.people.map(p => el("option", { value: p, textContent: p })));
  owner.value = c.owner;
  owner.onchange = () => judgeRun(...(owner.value ? ["owner", owner.value] : ["owner"]));
  return el("div", { className: "text" },
    el("h3", { textContent: "Claude Confidence is " + (c.on ? "on" : "off") }),
    el("p", {}, el("b", { textContent: "Way now: " }), d.way + "."),
    el("p", { className: api ? "bad" : "dim", textContent: d.sends }),
    el("div", { className: "line" }, button(c.on ? "Switch off" : "Switch on", () => (c.on || confirm(d.sends)) && judgeRun(c.on ? "off" : "on"), c.on ? "" : "main"),
      button(api ? "Use the subscription" : "Use the API", () => (api || confirm("API: requests of ALL people who use the pool are sent to Anthropic, and it costs money. Go on?")) && judgeRun("route", api ? "abo" : "api"))),
    api ? el("p", { textContent: "API key: " + (d.key ? "found" : "missing. Put it into the file " + d.key_file + " (chmod 600) or into ANTHROPIC_API_KEY. This page never takes or shows it.") })
      : el("p", { textContent: d.claude ? "The claude CLI is installed; you log it in yourself." : "The claude CLI was not found." }),
    !api && d.people.length ? el("div", { className: "line" }, el("span", { className: "grow", textContent: "Your own pool key" }), owner) : null,
    api ? el("div", { className: "line" }, el("span", { className: "grow", textContent: "Automatic checks: " + (c.auto ? "every " + c.every + "th answer" : "off") }),
      button(c.auto ? "Automatic off" : "Automatic on", () => judgeRun("auto", c.auto ? "off" : "on"))) : el("p", { className: "dim", textContent: d.share_note }),
    api ? claudeModel(d, "Model of the checks", "check_model") : null,
    claudeModel(d, "Model of Claude's answer", "answer_model"),
    claudeFold("limits", "Limits",
      claudeField("Calls a day", c.per_day, v => judgeRun("set", "per_day", v)),
      api ? claudeField("Check every Nth answer", c.every, v => judgeRun("set", "every", v)) : null,
      api ? claudeField("Check also on", c.also, v => judgeRun("also", v || "off"), "length, tool, loop, by commas") : null,
      el("p", { className: "dim" }, "Agents never looked at: " + (c.not_agents.replaceAll(",", ", ") || "none") + ". Set it for an agent on ", el("a", { href: "#/settings", textContent: "Settings" }), ", picked as the profile."),
      api ? claudeField("Dollars a month", c.usd_month, v => judgeRun("set", "usd_month", v)) : null,
      claudeField("Tokens a day", c.day_tokens, v => judgeRun("set", "day_tokens", v), "0: no limit"),
      claudeField("Tokens a month", c.month_tokens, v => judgeRun("set", "month_tokens", v), "0: no limit")));
}

function claudeUsage(d) {
  const windows = d.usage ? Object.entries(d.usage.windows) : [];
  const groups = [["by_model", "By model"], ["by_route", "By way"], ["by_why", "By occasion"], ["by_agent", "By agent"]];
  return el("div", { className: "text" }, el("h3", { textContent: "Usage of the checks (their own limit: 1 % of the subscription a day)" }),
    d.paused ? el("p", { className: "bad", textContent: "No calls now: " + d.paused }) : null,
    d.config.route === "abo" ? el("div", {},
      el("p", { textContent: windows.length ? "Your whole subscription (also Remote Control and everything else), as claude -p /usage said on " + when(d.usage.at) + ":" : "The subscription's usage was not read yet." }),
      ...windows.map(([name, percent]) => el("div", {}, el("p", { textContent: name + ": " + percent + " % used; seen to move during today's checks: " + (d.taken[name] || 0) + " %" }), meter(percent))),
      button("Read usage now", () => judgeRun("usage"))) : null,
    el("p", {}, el("b", { textContent: "Today: " }), spent(d.sums.today)),
    el("p", {}, el("b", { textContent: "This month: " }), spent(d.sums.month)),
    claudeFold("sums", "This month in detail", ...groups.flatMap(([key, title]) => [el("b", { textContent: title }),
      ...Object.entries(d.sums[key]).map(([name, s]) => el("p", { textContent: name + ": " + spent(s) }))])),
    el("p", { className: "dim", textContent: "Dollars are computed from the list prices of " + d.prices_of + ". " }, el("a", { href: d.url, target: "_blank", rel: "noopener noreferrer", textContent: "The document" })));
}

function claudeCandidate(c) {
  return el("div", { className: "line" }, el("span", { className: "grow", textContent: "#" + c.request + " " + c.model_local + ": " + c.question }),
    button("Check with Claude", () => job("judgecheck", c.id), "", Boolean(c.refused), c.refused || ""));
}

function claudeCheck(c) {
  const got = c.verdict, tokens = c.tokens;
  const title = when(c.at) + "  #" + c.request + "  " + (c.error ? "failed" : got ? (got.ok ? "ok " : "not ok ") + got.note + "/5" : c.kind === "answer" ? "answer" : "running");
  return claudeFold(c.id, title,
    got ? el("p", { textContent: got.grund }) : null, c.reply ? el("pre", { textContent: c.reply }) : null, c.error ? el("p", { className: "bad", textContent: c.error }) : null,
    el("p", { className: "dim", textContent: c.model + " by " + (c.route === "api" ? "API" : "subscription" + (c.cli ? ", CLI " + c.cli : "")) + ", " + (c.why === "button" ? "button" : c.why === "sample" ? "automatic" : "automatic (" + c.why + ")") + ". Tokens: "
      + (tokens ? "in " + tokens.input + ", cache write " + tokens.cache_write + ", cache read " + tokens.cache_read + ", out " + tokens.output : "unknown")
      + (c.usd == null ? "" : ", " + c.usd.toFixed(6) + " $ by list price") + ". The verdict is about this excerpt only." }),
    el("b", { textContent: "Sent text" }), el("pre", { textContent: c.sent }),
    c.kind === "check" ? button("Get Claude's answer (" + claudeData.config.answer_model + ")", () => job("judgeanswer", c.id), "", Boolean(c.refused), c.refused || "") : null);
}

// Claude Code's own Remote Control ("bun-engine claude-remote status --json", scripts/cli/cli_remote.py): the link is only ever shown here
function claudeRemote(r) {
  const folder = el("input", { className: "grow", value: r.directory, aria: { label: "Folder" }, autocomplete: "off", spellcheck: false });
  const start = el("form", { className: "line" }, folder, el("button", { type: "submit", textContent: "Start Remote Control", disabled: busy || !r.claude }));
  start.onsubmit = async event => {
    event.preventDefault();
    if (!confirm(r.may + " Start?")) return;
    await run(cmd("claude-remote on"), folder.value.trim() ? [folder.value.trim()] : []);
    claudeSeen = ""; paintClaude();
  };
  return el("div", { className: "text" }, el("h3", { textContent: "Remote Control is " + (r.on ? "on" : "off") }),
    el("p", { className: "bad", textContent: r.may }), el("p", { textContent: r.counts }),
    r.on ? el("div", {}, el("p", { textContent: "Folder: " + r.directory + ". Since " + when(r.since) + "." }),
      r.url ? el("p", {}, el("a", { href: r.url, target: "_blank", rel: "noopener noreferrer", textContent: "Open the session on claude.ai" }))
        : el("p", { textContent: "No link was printed yet: look at the session list at claude.ai/code." }),
      button("Stop", async () => { await run(cmd("claude-remote off"), []); claudeSeen = ""; paintClaude(); }, "danger"))
      : el("div", {}, start, el("p", { className: "dim", textContent: r.first }), r.claude ? null : el("p", { className: "bad", textContent: "The claude CLI was not found." }),
        r.said.length ? el("pre", { textContent: r.said.join("\n") }) : null));
}

// a chat with Claude, if switched on: the conversation stays in this tab of the browser only
const claudeTalk = [];
let claudeWay = "abo";

async function claudeSay(text, note) {
  claudeTalk.push({ role: "user", content: text });
  note.textContent = "Claude is answering …";
  try {
    const got = await api("/api/run", { command: "pool claude-chat".split(" "), args: [claudeWay], options: { stdin: true }, input: JSON.stringify(claudeTalk) });
    if (got.code) throw new Error(got.output.trim().split("\n").pop().replace(/^bun-engine: /, ""));
    const said = JSON.parse(got.output), t = said.tokens;
    claudeTalk.push({ role: "assistant", content: said.reply,
      used: (t ? "Tokens: in " + t.input + ", cache write " + t.cache_write + ", cache read " + t.cache_read + ", out " + t.output : "Tokens unknown") + (said.usd == null ? "" : ", " + said.usd.toFixed(6) + " $ by list price") });
  } catch (e) {
    claudeTalk.pop();
    tell(e.message, true);
  }
  claudeSeen = ""; claudeChatPaint(claudeData);
}

function claudeChatPaint(d) {
  const c = d.config, ways = ["abo", "api"].filter(w => c["chat_" + w]);
  if (!ways.includes(claudeWay)) claudeWay = ways[0] || "abo";
  redraw($("claudechat"), [c.chat_abo, c.chat_api, c.chat_model, c.chat_per_day, c.chat_usd_month, d.chat, claudeTalk.length], () => {
    const pick = el("select", { aria: { label: "Way of the chat" } }, ...ways.map(w => el("option", { value: w, textContent: "claude-" + w })));
    pick.value = claudeWay;
    pick.onchange = () => { claudeWay = pick.value; };
    const input = el("textarea", { rows: 3, required: true, aria: { label: "Your message" }, placeholder: "Ask Claude" }), note = dim("");
    const form = el("form", {}, input, el("div", { className: "line" }, pick, el("button", { type: "submit", textContent: "Send", className: "main" }),
      button("New chat", () => { claudeTalk.length = 0; claudeChatPaint(d); })), note);
    form.onsubmit = event => { event.preventDefault(); form.querySelector("[type=submit]").disabled = true; claudeSay(input.value.trim(), note); };
    return el("div", { className: "text" }, el("h3", { textContent: "Chat with Claude" }),
      el("p", { textContent: "Also a model of the cluster's OpenAI address: \"claude-abo\" and \"claude-api\". Only when chosen by name; never in place of a local model. No tools." }),
      ...["abo", "api"].map(w => el("div", { className: "line" }, el("span", { className: "grow", textContent: "claude-" + w + ": " + (c["chat_" + w] ? "on" : "off") }),
        button(c["chat_" + w] ? "Switch off" : "Switch on", () => (c["chat_" + w] || confirm(d.chat_sends[w])) && judgeRun("chat", w, c["chat_" + w] ? "off" : "on")))),
      claudeModel(d, "Model of the chat", "chat_model"),
      el("p", { className: "dim", textContent: "In the cluster's OpenAI address each model also has its own name by the API: " + Object.keys(d.prices).map(m => m.replace("claude", "claude-api")).join(", ") + "." }),
      el("p", {}, el("b", { textContent: "Chats this month (not part of the checks' limits): " }), spent(d.chat)),
      claudeFold("chatlimits", "Chat limits", claudeField("Chat calls a day", c.chat_per_day, v => judgeRun("set", "chat_per_day", v)),
        claudeField("Chat dollars a month (API)", c.chat_usd_month, v => judgeRun("set", "chat_usd_month", v))),
      ...claudeTalk.map(m => el("div", {}, el("b", { textContent: m.role === "user" ? "You" : "Claude" }), el("pre", { textContent: m.content }), m.used ? dim(m.used) : null)),
      ways.length ? form : null);
  });
}

async function loadClaude() {
  try {
    const remote = JSON.parse(await read("claude-remote status", [], { json: true }));
    redraw($("clauderemote"), remote, () => claudeRemote(remote));
    claudeData = JSON.parse(await read("pool judge-status", [], { json: true }));
  } catch (e) {
    $("claudeshort").textContent = e.message;
    return;
  }
  const d = claudeData;
  claudeChatPaint(d);
  redraw($("claudesettings"), [d.config, d.way, d.key, d.claude, d.people, d.share_note], () => claudeSettings(d));
  redraw($("claudeusage"), [d.usage, d.taken, d.sums, d.paused, d.config.route], () => claudeUsage(d));
  redraw($("claudeanswers"), d.candidates, () => el("div", { className: "text" }, el("h3", { textContent: "Latest answers" }),
    d.candidates.length ? null : dim(d.config.on ? "None yet: answers of the cluster appear here." : "Switch Claude Confidence on to keep the latest answers here."), ...d.candidates.map(claudeCandidate)));
  redraw($("claudechecks"), d.checks, () => el("div", { className: "text" }, el("h3", { textContent: "Checks (kept for 7 days)" }),
    d.checks.length ? null : dim("None yet."), ...d.checks.map(claudeCheck)));
}

// read again as the J-Space page does, but only while it is shown or after a job changed
function paintClaude() {
  if (document.body.dataset.at !== "claude") return;
  const now = JSON.stringify([Object.values(state.jobs).map(j => [j.kind, j.state]), Math.floor(Date.now() / 10000), claudeSeen === ""]);
  if (now === claudeSeen || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName) && $("claude").contains(document.activeElement)) return;
  claudeSeen = now;
  loadClaude();
}
