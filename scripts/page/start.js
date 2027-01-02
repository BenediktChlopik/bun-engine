// ---- show the state, every two seconds
function paint() {
  if (!spec || !state) return;
  paintCards();
  const auto = state.autostart || { servers: {}, told: "" };
  const unknown = state.foreign.filter(port => !clusterOn() || !state.cluster.url.includes(":" + port + "/"));  // the cluster has a place of its own
  problem(auto.told ? auto.told : Object.keys(auto.servers).length && !auto.works ? "Nothing starts with the PC yet. In a terminal: bun-engine web install"
    : unknown.length ? "A server that was not started with bun-engine answers on port " + unknown.join(", ") + ". It is left alone: stop it where it was started." : "");
  paintEverything();
  paintOverview();
  paintPcs();
  paintQwen();
  paintBrain();
  paintClaude();
  paintVectors();
  paintEmbeddings();
  paintStats();
  paintChats();
  paintMore();
  paintClusterStart();
  paintAgents();
  paintProfile();
  paintSeveral();
  paintSide();
}

// every graphics card, top right: this PC's, then those of the other PCs that the user named (cli_cards.py)
function paintCards() {
  const others = state.pc_cards || [];
  const card = (c, pc, away) => el("div", { className: away ? "away" : "", title: away ? "last known" : "" },
    (pc ? pc + ": " : "") + c.name.replace("NVIDIA ", "").replace("GeForce ", "") + "  " + c.used.replace(" MiB", "") + " of " + c.total.replace("MiB", "MB")
      + (away ? ", not reachable" : c.busy ? ", used by " + c.busy : ""), meter(100 * parseInt(c.used, 10) / parseInt(c.total, 10) || 0));
  const far = others.flatMap(p => p.cards.length ? p.cards.map(c => card(c, p.pc, p.state === "away"))
    : [el("div", { className: "away" }, p.pc + ": " + (p.state === "away" ? "not reachable" : p.state === "asked" ? "asking …" : "no NVIDIA card"))]);
  $("cards").classList.toggle("several", others.length > 0);
  redraw($("cards"), [state.cards, others], () => [...state.cards.map(c => card(c, others.length ? "This PC" : "", false)), ...far]);
}

function problem(text) {
  $("problem").textContent = text;
  $("problem").hidden = !text;
}

// the tool was updated while the page was open: load the page again (once per version, never in a loop)
function updated(version) {
  if (version === spec.version) return false;
  let tried = null;
  try {
    tried = sessionStorage.getItem("bun-engine-version");
    sessionStorage.setItem("bun-engine-version", version);
  } catch (e) { /* no storage: load again */ }
  return tried !== version;
}

async function refresh() {
  try {
    const first = !spec;
    if (first) spec = await api("/api/spec");
    const next = await api("/api/state");
    if (updated(next.version)) return location.reload();
    state = next;
    sample((state.services[running()] || pooled() || {}).live);
    sampleBrain((state.services[running()] || pooled() || {}).live);
    if (first) { buildQwen(); buildMore(); buildCluster(); }
    paint();
  } catch (e) {
    problem(e.message.includes("fetch") ? "The web server does not answer. In a terminal: bun-engine web (always there: bun-engine web install)" : e.message);
  }
}

const [, details, away] = $("told").children;
details.onclick = () => { $("told").hidden = true; view(output.title, output.text); };
away.onclick = () => { $("told").hidden = true; };
$("viewer").querySelector("button").onclick = () => $("viewer").close();
$("viewer").onclick = event => { if (event.target === $("viewer")) $("viewer").close(); };
addEventListener("scroll", () => { if (spec && state) paintBar(); }, { passive: true });

$("keyform").onsubmit = event => {
  event.preventDefault();
  const typed = event.target.elements.key.value.trim();
  location.hash = typed.slice(typed.indexOf("#") + 1);  // the whole link works too; the page then loads again
};

if (!key) {
  problem("This browser does not know the key yet. Open the link that \"bun-engine web\" prints, or type it here.");
  $("keyform").hidden = false;
} else {
  let waiting = false;
  const again = async () => {
    if (document.hidden || waiting) return;  // also while a button's command runs: a terminal may change things
    waiting = true;
    await refresh();
    if ($("viewer").open && watched) await look();
    waiting = false;
  };
  again();
  setInterval(again, 2000);
  document.addEventListener("visibilitychange", again);  // back on this tab: at once
}
// another page of this page, or another key
window.onhashchange = () => location.hash.startsWith("#/") ? show() : location.reload();
