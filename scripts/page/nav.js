// ---- the pages: the address ends in "#/name" (web.html: data-page), the sidebar is the menu, and at its foot stands what Qwen4 does.
// Which page is shown is a matter of the style sheet alone; this file only says where the reader is.
const PAGES = [...document.querySelectorAll("#side a[data-to]")].map(a => a.dataset.to);

function show() {
  const hash = location.hash.slice(2), wanted = hash === "vectors" ? "embeddings" : hash === "tools" ? "settings" : hash, at = PAGES.includes(wanted) ? wanted : "start";
  document.body.dataset.at = at;
  for (const a of document.querySelectorAll("#side a[data-to]")) {
    if (a.dataset.to === at) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  const name = document.querySelector('#side a[data-to="' + at + '"] span').textContent;
  $("pagename").textContent = name;
  document.title = (at === "start" ? "" : name + " · ") + "bun-engine";
  if ($("side").matches(":popover-open")) $("side").hidePopover();
  scrollTo(0, 0);
  if (at === "inside" && spec && state) paintBrain();
  if (spec && state) { if (at !== "settings") showProfile(""); paintBar(); }  // an agent's settings are looked at on the Settings page only
}

function paintSide() {
  const name = running(), s = name ? state.services[name] : pooled(), going = Object.values(state.jobs).filter(j => j.state === "running");
  const [kind, text] = s ? (s.state === "ready" ? ["ready", "Qwen4 is ready"] : s.state === "loading" ? ["loading", "Qwen4 is loading"] : ["failed", "Qwen4 failed"]) : state.cluster.state === "ready" ? ["ready", "Cluster is running"] : state.cluster.state === "loading" ? ["loading", "Cluster is loading"] : ["off", "Qwen4 is off"];
  $("sidestate").textContent = text;
  $("sidestate").className = kind;
  $("jobcount").textContent = going.length;
  $("jobcount").hidden = !going.length;
}

// dark unless this browser was switched to light
function paintLight(light) {
  document.documentElement.classList.toggle("light", light);
  $("light").checked = light;
}
try { paintLight(localStorage.getItem("bun-engine-light") === "1"); } catch (e) { /* no storage: dark */ }
$("light").onchange = () => {
  paintLight($("light").checked);
  try { localStorage.setItem("bun-engine-light", $("light").checked ? "1" : "0"); } catch (e) { /* for this visit only */ }
};

$("side").onclick = event => { if (event.target.closest("a") && $("side").matches(":popover-open")) $("side").hidePopover(); };
show();
