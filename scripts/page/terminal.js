// ---- the terminal under the start button: the logs of all models in one, live ("bun-engine logs all")
const TINTS = ["#8ab4ff", "#c99bff", "#7fd8e8", "#ff9a94"], KEPT = 6000, WHOLE = 40000;  // lines
let places = "", lastName = "", reading = false, allLines = false;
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
    if (/: (input|output) [\d,]+ tok/.test(text)) node.className = "sum";  // the line that ends a request: input, output and their speeds
    node.style.setProperty("--of", tint(name));
    lastName = name;
    return node;
  }));
  while (box.childElementCount > (allLines ? WHOLE : KEPT)) box.firstChild.remove();
  if (!box.childElementCount) box.append(el("p", { textContent: "No model has written anything today. Lines appear here as soon as one starts." }));
  if (end) box.scrollTop = box.scrollHeight;
  $("newest").hidden = end || !lines.length && $("newest").hidden;
}

async function readLines() {
  if (reading || document.hidden || !spec || !$("terminal").open) return;
  reading = true;
  const all = allLines;
  try {
    const got = JSON.parse(await read("logs all", [], places ? { json: true, from: places } : { json: true, lines: allLines ? String(WHOLE) : "1000" }));
    if (all === allLines) {  // else "Whole log" was pressed meanwhile: the next look brings it
      places = got.places;
      addLines(got.lines);
    }
  } catch (e) { /* the page says at the top when the web server does not answer; the next look goes on from the same place */ }
  reading = false;
}

$("terminal").ontoggle = () => {
  try { sessionStorage.setItem("bun-engine-terminal", $("terminal").open ? "1" : ""); } catch (e) { /* no storage */ }
  readLines();
};
$("wholelog").onclick = () => {  // from the first line on, as far as a browser can show it
  allLines = true;
  places = lastName = "";
  $("lines").replaceChildren();
  $("wholelog").hidden = true;
  if (!reading) readLines();
};
$("onlysums").onchange = () => { $("lines").classList.toggle("sums", $("onlysums").checked); $("lines").scrollTop = $("lines").scrollHeight; };
$("lines").onscroll = () => { const box = $("lines"); if (box.scrollHeight - box.scrollTop - box.clientHeight < 40) $("newest").hidden = true; };
$("newest").onclick = () => { $("lines").scrollTop = $("lines").scrollHeight; };
try { $("terminal").open = sessionStorage.getItem("bun-engine-terminal") === "1"; } catch (e) { /* no storage */ }
setInterval(readLines, 1000);
