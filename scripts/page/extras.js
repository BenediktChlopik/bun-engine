// ---- "Settings" (Beside Qwen4): the switches of the context diet (spec.qwen4.beside, fields from scripts/cli/cli_diet_fields.py), and "Embeddings": the memory across chats
// ("bun-engine sources chats"). Everything that comes from a chat is put in as text.

// -> { node, words(): what goes behind "start diet", or null if a warning was refused }
function dietForm(fields) {
  const url = el("input", { placeholder: "the model that runs", autocomplete: "off", spellcheck: false, aria: { label: "The model's address" } });
  const rows = fields.map(f => {
    const input = el("input", f.type === "flag" ? { type: "checkbox" } : { type: "number", step: "any", placeholder: f.hint });
    const label = f.type === "flag" ? el("label", { className: "check" }, input, f.label) : el("label", {}, f.label, input);
    const need = el("span", {});
    return { f, input, need, node: el("div", { className: "feature" }, label, dim(f.help), need) };
  });
  const inserted = el("p", { className: "dim" });
  let readAt = 0;
  const node = el("details", {}, el("summary", { className: "quiet", textContent: "Switches" }),
    el("label", {}, "The model's address", url), el("div", { className: "features" }, ...rows.map(r => r.node)),
    el("h4", { textContent: "Put into the last request" }), inserted);
  // numbers only, read while the switches are open
  const showInserted = async () => {
    if (!node.open || Date.now() - readAt < 5000) return;
    readAt = Date.now();
    try {
      const got = JSON.parse(await read("sources inserted", [], { json: true }));
      const part = (name, x) => name + ": " + x.pieces + " pieces, about " + x.tokens + " tokens";
      inserted.textContent = !got ? "Nothing yet." : new Date(got.at * 1000).toLocaleString() + " · " + [part("databases", got.databases), part("memory", got.memory), part("passages of the chat", got.passages)].join(" · ")
        + (got.share ? " · area " + got.share + " % of " + got.window + " tokens" + (got.window_known ? "" : " (window not known: assumed)") : "");
    } catch (e) { inserted.textContent = e.message; }
  };
  node.addEventListener("toggle", () => { readAt = 0; showInserted(); });
  const address = () => {
    const s = state.services[running()] || pooled(), found = (s && s.url) || (runs(state.services.pool) && state.services.pool.url) || "";
    return url.value.trim() || (found ? found.replace(/\/(v1)?\/?$/, "") + "/v1" : "");
  };
  const words = () => {
    const out = address() ? ["--url", address()] : [];
    const sizes = Object.fromEntries(rows.filter(r => r.f.of && r.input.value.trim()).map(r => [r.f.of, r.input.value.trim()]));
    for (const r of rows) {
      if (r.f.type === "flag" && r.input.checked) {
        if (r.f.warn && !confirm(r.f.warn)) return null;
        out.push(sizes[r.f.flag] ? r.f.flag + "=" + sizes[r.f.flag] : r.f.flag);
      } else if (r.f.type === "number" && !r.f.of && r.input.value.trim()) out.push(r.f.flag, r.input.value.trim());  // one with "of" goes with its flag, above
    }
    return out;
  };
  // a file that a switch needs and that is not here yet: a button fetches it
  const update = () => {
    showInserted();
    rows.filter(r => r.f.needs).forEach(r => redraw(r.need, state.qwen4.extras[r.f.needs], () => state.qwen4.extras[r.f.needs] ? null : getExtra(spec.qwen4.extras[r.f.needs])));
  };
  return { node, words, update };
}

function startDiet(form) {
  const words = form.words();
  if (words) run(cmd("start"), ["diet"], { extra: words.map(quote).join(" ") });
}

// ---- the memory across chats
let chatsRead = 0;

async function loadChats() {
  chatsRead = Date.now();
  let got;
  try {
    got = JSON.parse(await read("sources chats", ["list"], { json: true }));
  } catch (e) {
    $("chatsnone").textContent = e.message;
    return;
  }
  const act = (what, id, sure) => { if (confirm(sure)) { chatsRead = 0; run(cmd("sources chats"), id ? [what, id] : [what]); } };
  const show = async id => view("Chat " + id, await read("sources chats", ["show", id]));
  $("chatrows").replaceChildren(...got.slice(0, 200).map(c => el("div", { className: "line" },
    el("span", { className: "grow", textContent: c.title || "(no title)" }),
    el("span", { className: "dim", textContent: new Date(c.last * 1000).toLocaleString() + " · " + plural(c.turns, "question") + (c.owner ? " · " + c.owner : "") + (c.agent ? " · only agent " + c.agent : "") }),
    button("View", () => show(c.id).catch(e => tell(e.message, true)), "small"),
    button("Delete", () => act("delete", c.id, "Delete this chat from the memory? This cannot be undone."), "small danger"))));
  $("chatsnone").textContent = got.length > 200 ? "and " + (got.length - 200) + " more: bin/bun-engine sources chats list" : got.length ? "" : "Nothing is kept.";
  $("chatsforget").hidden = !got.length;
  $("chatsforget").onclick = () => act("forget", "", "Delete every chat of the memory, of all people? This cannot be undone.");
}

function paintChats() {
  if (document.body.dataset.at !== "embeddings") { chatsRead = 0; return; }
  $("chatsforget").disabled = busy;
  if (!busy && Date.now() - chatsRead > 10000) loadChats();
}
