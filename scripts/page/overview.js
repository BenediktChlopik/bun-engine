// ---- the start page, for the cluster at work: every chat that is answered right now with its own speed, and every graphics card with what it does.
// "chats" of "status --json" (scripts/cli/cli_chats.py), the cards of this and the other PCs, and "loaded" with where each model lies.

const BUSY_CARD = 10;  // percent of utilization from which a card counts as computing
const pcName = pc => pc.replace(/^.*@/, "").replace(/:.*$/, "");  // "me@laptop:dir" -> "laptop", as the cards of the other PCs are named
const gigabytes = mib => (parseInt(mib, 10) / 1024 || 0).toFixed(1);
const named = engine => spec.servers[engine] ? shown(engine) : engine;

// a chat's own tokens per second, or null if nobody counts them for it alone
function chatSpeed(c) {
  const pool = c.id !== undefined;  // the pool counted this chat itself; else it is what the engine says
  if (c.state === "reading") return c.read_rate || (c.read && !pool ? writing("read " + c.key, { state: "writing", written: c.read, at: c.at }) : null);  // from how far it came
  if (pool) return c.rate;
  return c.written === undefined ? c.write_rate || null : writing("chat " + c.key, { state: "writing", written: c.written, at: c.at, write_rate: c.write_rate });
}

// what one engine writes for all its chats together, where it does not count each one
const together = list => {
  const c = list.find(x => x.all_written !== undefined);
  return c ? writing("all " + c.engine, { state: "writing", written: c.all_written, at: c.at }) : null;
};

// [{pc, name, index, used, total, util, busy: another program, away: why nothing is known}]
function allCards() {
  const here = state.cards.map(c => ({ ...c, pc: "this PC" }));
  const far = (state.pc_cards || []).flatMap(p => p.cards.length ? p.cards.map(c => ({ ...c, pc: p.pc, away: p.state === "away" ? "not reachable" : "" }))
    : [{ pc: p.pc, name: "", away: p.state === "away" ? "not reachable" : p.state === "asked" ? "asking …" : "no NVIDIA card" }]);
  return [...here, ...far];
}

// [{model, part}]: the models that lie on this card
function modelsOn(c) {
  // a pool only says "other PC" for a copy there: it is this card's, if no other card of the other PCs has the same name
  const alone = c.pc !== "this PC" && allCards().filter(x => x.pc !== "this PC" && x.name && short(x.name) === short(c.name)).length === 1;
  const here = p => p.pc === "this PC" ? c.pc === "this PC" && (p.index === undefined || p.index === c.index) : p.pc === "other PC" ? alone : pcName(p.pc) === c.pc;
  const same = p => here(p) && short(p.card) === short(c.name);
  return (state.loaded || []).flatMap(m => m.parts.filter(same).map(part => ({ model: m, part })));
}

// what one model does right now, in words, with the speed of all its chats
function modelDoes(m, chats) {
  const mine = chats.filter(c => c.engine === m.name), spread = m.parts.length > 1;
  const words = ["writing", "reading", "working"].flatMap(kind => {
    const list = mine.filter(c => c.state === kind);
    if (!list.length) return [];
    const own = list.map(chatSpeed).filter(v => v !== null), rate = own.length ? own.reduce((a, b) => a + b, 0) : kind === "writing" ? together(list) : null;
    return [(kind === "working" ? "answering" : kind) + (rate ? " " + speed(rate) + " tok/s" : "")];
  });
  return words.length ? words.join(", ") + (spread ? " (all its cards together)" : "") : "waiting";
}

function cardBadge(c, models, chats) {
  if (c.away) return el("span", { className: "badge failed", textContent: c.away });
  if (c.busy) return el("span", { className: "badge failed", textContent: "used by " + c.busy });
  const asked = models.some(x => chats.some(chat => chat.engine === x.model.name)), computes = c.util === undefined ? asked : parseInt(c.util, 10) >= BUSY_CARD;
  // a model over several cards: only the one that computes right now is "computing"
  const [kind, text] = computes ? ["ready", "computing"] : asked ? ["loading", "waits for its turn"] : models.length ? ["loading", "waiting"] : ["", "free"];
  return el("span", { className: "badge " + kind, textContent: text });
}

function cardTile(c, chats) {
  const models = c.name ? modelsOn(c) : [], head = el("div", { className: "line" }, el("span", { className: "name", textContent: (c.pc === "this PC" ? "This PC" : c.pc) }), cardBadge(c, models, chats));
  if (!c.name) return el("div", { className: "tile away" }, head);
  const use = parseInt(c.util, 10), used = parseInt(c.used, 10), total = parseInt(c.total, 10);
  return el("div", { className: "tile" + (c.away ? " away" : "") }, head, el("span", { className: "dim", textContent: short(c.name) }),
    ...(isNaN(use) ? [] : [el("span", { className: "figure", textContent: "Computing " + use + " %" }), meter(use, true)]),
    el("span", { className: "figure", textContent: "Memory " + gigabytes(used) + " of " + Math.round(total / 1024) + " GB" }), meter(100 * used / total || 0),
    ...models.map(x => el("p", {}, el("b", { textContent: named(x.model.name) }), (x.part.share === null || x.part.share === undefined ? "" : ", " + x.part.share + " % of the layers") + ": " + modelDoes(x.model, chats))));
}

function chatRow(c) {
  const rate = chatSpeed(c), many = c.chats > 1;
  const share = c.state === "reading" && c.to_read ? 100 * (c.read || 0) / c.to_read : null;
  const line = [c.state === "reading" && c.read !== undefined ? "Read " + count(c.read) + (c.to_read ? " of " + (c.guess || "") + count(c.to_read) : "") + " tokens" : "",
    c.state === "writing" && c.written ? count(c.written) + " tokens so far" : "",
    c.since === undefined ? "" : "for " + since(c.since), c.where && c.where !== c.model && c.where !== c.engine ? "on " + c.where : ""].filter(Boolean).join(", ");
  return el("div", { className: "device" }, el("div", { className: "line" }, el("span", { className: "name", textContent: (many ? c.chats + " chats, " : "") + named(c.model) }),
    el("span", { className: "badge " + (c.state === "reading" ? "priority" : "ready"), textContent: c.state === "working" ? "answering" : c.state }),
    rate ? el("div", { className: "rate " + (c.state === "reading" ? "reading" : "writing") }, el("b", { textContent: speed(rate) }), el("span", { textContent: "tok/s" + (many ? " together" : "") })) : null),
    line ? dim(line) : null, share === null ? null : meter(share, true));
}

// "3 chats now. 1 model on 3 graphics cards of 2 PCs."
function atOnce(chats) {
  const loaded = state.loaded || [], number = chats.reduce((all, c) => all + (c.chats || 1), 0);
  const parts = loaded.flatMap(m => m.parts), cards = new Set(parts.map(p => pcName(p.pc) + " " + p.card + " " + (p.index || ""))).size, pcs = new Set(parts.map(p => pcName(p.pc))).size;
  const where = cards ? " on " + plural(cards, "graphics card") + (pcs > 1 ? " of " + pcs + " PCs" : "") : "";
  const models = !loaded.length ? "No model is loaded." : loaded.length === 1 ? "1 model" + where + "." : loaded.length + " models side by side" + where + ".";
  return (number ? plural(number, "chat") : "No chat") + " now. " + models;
}

function paintOverview() {
  const chats = state.chats || [];
  const summary = atOnce(chats);
  if ($("atonce").textContent !== summary) $("atonce").textContent = summary;  // a screen reader says it anew only when it changed
  const rows = chats.map(chatRow), untold = chats.filter(c => c.all_written !== undefined);
  for (const engine of new Set(untold.map(c => c.engine))) {
    const rate = together(untold.filter(c => c.engine === engine));
    rows.push(dim(named(engine) + " writes " + (rate ? speed(rate) + " tok/s" : "") + " for these chats together: it does not count each one. Through the cluster's server (Start all) each is counted."));
  }
  $("chatlist").replaceChildren(...rows);
  const tiles = allCards().map(c => cardTile(c, chats));
  $("cardlist").replaceChildren(...(tiles.length ? tiles : [dim("No NVIDIA graphics card found.")]));
}
