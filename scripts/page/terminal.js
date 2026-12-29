// ---- the terminal under the start button: the logs of all models in one, live ("bun-engine logs all")
const TINTS = ["#8ab4ff", "#c99bff", "#7fd8e8", "#ff9a94"], KEPT = 2000;  // lines
let places = "", lastName = "", reading = false;
const tints = {};

// the banner's colors: Qwen4 green, Muse amber; the others as they come
function tint(name) {
  const plainName = name.replace(/^pool:/, "");
  if (plainName.startsWith("qwen") || spec.qwen4.servers.includes(name)) return "#6ee7a8";
  if (plainName.startsWith("muse")) return "#ffc069";
  return tints[name] = tints[name] || TINTS[Object.keys(tints).length % TINTS.length];
}

function addLines(lines) {
  const box = $("lines"), end = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  if (lines.length && box.querySelector("p")) box.replaceChildren();
  box.append(...lines.map(([name, text]) => {
    const node = el("div", {}, name === lastName ? null : el("b", { textContent: name }), text);
    node.style.setProperty("--of", tint(name));
    lastName = name;
    return node;
  }));
  while (box.childElementCount > KEPT) box.firstChild.remove();
  if (!box.childElementCount) box.append(el("p", { textContent: "No model has written anything today. Lines appear here as soon as one starts." }));
  if (end) box.scrollTop = box.scrollHeight;
  $("newest").hidden = end || !lines.length && $("newest").hidden;
}

async function readLines() {
  if (reading || document.hidden || !spec || !$("terminal").open) return;
  reading = true;
  try {
    const got = JSON.parse(await read("logs all", [], places ? { json: true, from: places } : { json: true, lines: "80" }));
    places = got.places;
    addLines(got.lines);
  } catch (e) { /* the page says at the top when the web server does not answer; the next look goes on from the same place */ }
  reading = false;
}

$("terminal").ontoggle = () => {
  try { sessionStorage.setItem("bun-engine-terminal", $("terminal").open ? "1" : ""); } catch (e) { /* no storage */ }
  readLines();
};
$("lines").onscroll = () => { const box = $("lines"); if (box.scrollHeight - box.scrollTop - box.clientHeight < 40) $("newest").hidden = true; };
$("newest").onclick = () => { $("lines").scrollTop = $("lines").scrollHeight; };
try { $("terminal").open = sessionStorage.getItem("bun-engine-terminal") === "1"; } catch (e) { /* no storage */ }
setInterval(readLines, 1000);
