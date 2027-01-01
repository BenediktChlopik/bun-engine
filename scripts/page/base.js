// The page: what every part of it uses. It names no server and no option by itself: all of that comes from the tool ("bun-engine help --json").
// The key comes with the link ("#...") the first time. This browser remembers it, so that later the bare address is enough.
// ("#/name" is a page of this page and no key: nav.js)
let key = location.hash.startsWith("#/") ? "" : location.hash.slice(1);
try {
  if (key) {
    localStorage.setItem("bun-engine-key", key);
    history.replaceState(null, "", location.pathname);  // not in the address bar, where a screenshot would show it
  } else key = localStorage.getItem("bun-engine-key") || "";
} catch (e) { /* no storage: the link with the key is needed each time */ }
const $ = id => document.getElementById(id);
let busy = false, spec = null, state = null;

// everything from the server is put in as text, never as markup
function el(tag, props = {}, ...children) {
  const { aria, ...rest } = props, node = Object.assign(document.createElement(tag), rest);
  for (const [k, v] of Object.entries(aria || {})) node.setAttribute(k === "role" ? k : "aria-" + k, v);
  node.append(...children.filter(c => c !== null && c !== undefined && c !== ""));
  return node;
}
const dim = text => el("p", { className: "dim", textContent: text });

function button(text, click, kind = "", off = false, title = "") {
  return el("button", { type: "button", textContent: text, onclick: click, className: kind, disabled: busy || off, title });
}

// puts nodes into a place only if what they are made from has changed: a button replaced under the finger would swallow the tap
function redraw(place, from, make) {
  const now = JSON.stringify([busy, from]);
  if (place.dataset.from === now) return;
  place.dataset.from = now;
  place.replaceChildren(...[make()].flat().filter(Boolean));
}

async function api(path, body) {
  const options = { headers: { "X-Bun-Key": key } };
  if (body) Object.assign(options, { method: "POST", body: JSON.stringify(body), headers: { "X-Bun-Key": key, "Content-Type": "application/json" } });
  const response = await fetch(path, options);
  const value = await response.json();
  if (response.status === 401) $("keyform").hidden = false;
  if (!response.ok) throw new Error(value.error || response.statusText);
  return value;
}

const cmd = words => spec.commands.find(c => c.web && c.words.join(" ") === words);

// runs a command that only shows something and gives back its output
async function read(words, args = [], options = {}) {
  const got = await api("/api/run", { command: words.split(" "), args, options });
  if (got.code) throw new Error(got.output.trim().split("\n").pop().replace(/^bun-engine: /, ""));
  return got.output;
}

// ---- what a command answered: a line where the thumb is, all of it in the viewer
let output = { title: "", text: "" }, gone = 0;

function tell(text, bad = false) {
  const lines = text.trim().split("\n");
  $("told").hidden = false;
  $("told").className = bad ? "bad" : "";
  $("told").firstChild.textContent = lines[bad ? lines.length - 1 : 0].replace(/^bun-engine: /, "").replace(/\.? See: bun-engine .*/, "");  // the page shows that itself
  clearTimeout(gone);
  if (!bad) gone = setTimeout(() => { $("told").hidden = true; }, 8000);
}

let watched = null;  // what the viewer shows, read again every two seconds while it is open

function view(title, text, again = null) {
  $("viewertitle").textContent = title;
  $("viewer").lastElementChild.textContent = text;
  watched = again;
  if (!$("viewer").open) $("viewer").showModal();
  if (again) look();
}

async function look() {
  const pre = $("viewer").lastElementChild, end = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
  try {
    const text = await watched();
    if (pre.textContent === text) return;
    pre.textContent = text;
    if (end) pre.scrollTop = pre.scrollHeight;
  } catch (e) {
    pre.textContent = e.message;
  }
}

async function run(c, args, { options = {}, extra = "", sure, cluster, input } = {}) {
  // sure: true = asked already; false = asked and declined, so nothing runs; left out = the command's own question, if it has one
  if (busy || sure === false || (c.confirm && !sure && !confirm(c.confirm.replace("{0}", args.join(" "))))) return false;
  busy = true;
  paint();
  tell([c.label, ...args].join(" ") + " …");
  let ok = false;
  try {
    const got = await api("/api/run", { command: c.words, args, options, extra, cluster, input });  // cluster: clusterstart.js
    output = { title: got.command, text: got.output };
    ok = got.code === 0;
    tell(got.output || "Done", !ok);
  } catch (e) {
    output = { title: "bun-engine " + c.words.join(" "), text: String(e.message) };
    tell(e.message, true);
  }
  busy = false;
  await refresh();
  return ok;
}

const job = (kind, name, more = {}) => run(cmd("job start"), name ? [kind, name] : [kind], more);

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    tell("Copied");
  } catch (e) {  // a page without https may not use the clipboard, as with the address of the home network
    view("Copy this", text);
  }
}

const count = n => Math.round(n).toLocaleString("en-US");
const size = bytes => bytes >= 1e9 ? (bytes / 1e9).toFixed(1) + " GB" : Math.round(bytes / 1e6) + " MB";
const since = s => s < 90 ? s + " s" : s < 5400 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1) + " h";

function meter(share, go = false) {
  const fill = el("i");
  fill.style.width = Math.max(0, Math.min(100, share)) + "%";
  return el("div", { className: "meter" + (go ? " go" : "") }, fill);
}
