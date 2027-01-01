// ---- "Models": what runs beside Qwen4 (spec.qwen4.others, from scripts/cli/cli_catalog.py). Muse, voice, embeddings, DeepSeek and Flash-Next are fetched and
// started here; of the others that RustingStrata runs, "Show files" lists what their repository holds, and a file that is here starts with "Start"

// a file on this PC that is no Qwen4: on RustingStrata if the engine reads its kind
function otherFile(m) {
  const runsIt = spec.qwen4.others.runs.includes(m.arch), s = state.services.other, on = runs(s) && (s.typed || []).includes(m.model);
  const note = runsIt ? "runs on RustingStrata, without Qwen4's switches" : "bun-engine start FILE runs it on llama.cpp";
  return el("div", { className: "file" }, el("span", {}, m.name, el("small", { textContent: size(m.bytes) + ", " + m.from + ", " + note })),
    !runsIt || !m.whole ? null : on ? button("Stop", () => run(cmd("stop"), ["other"], { sure: true }), "danger")
      : button("Start", () => run(cmd("start"), ["other"], { extra: "--other " + quote(m.model) })));
}

function paintOthers() {
  const { ready, more } = spec.qwen4.others, here = state.qwen4.others || {}, short = state.qwen4.short || {};
  const typed = (state.services.other || {}).typed || [];  // "other" is one server for several files
  const small = state.qwen4.extras.rerank, rerank = () => el("div", { className: "file" }, el("span", {}, "Reranker: Qwen3-Reranker-0.6B", el("small", { textContent: size(spec.qwen4.extras.rerank.bytes) + ", orders what the context diet finds (its switch is under Tools)" })),
    small ? el("span", { className: "dim", textContent: "Here" }) : button("Get", () => job("download", "rerank"), "", fetching()));
  redraw($("others"), [here, short, typed, ready.map(m => runs(state.services[m.server])), fetching(), small], () => [...ready.map(m => {
    const file = m.server === "other", on = runs(state.services[m.server]) && (!file || typed.includes(m.key));
    const full = !here[m.key] && short[m.key], room = full ? "too little room on the disk: " + size(full[0]) + " to fetch, " + size(full[1]) + " free" : "";
    return el("div", { className: "file" }, el("span", {}, m.name, el("small", { textContent: [size(m.bytes), m.about, on ? "running" : "", room].filter(Boolean).join(", ") })),
      on ? button("Stop", () => run(cmd("stop"), [m.server], { sure: true }), "danger")
        : here[m.key] ? button("Start", () => run(cmd("start"), [m.server], file ? { extra: "--other " + m.key } : {}))
          : button("Get", () => (m.bytes < 20e9 || confirm("Fetch " + size(m.bytes) + " to this PC?")) && job("get", m.key), "", fetching() || Boolean(full), room));
  }), rerank()]);
  redraw($("moreothers"), 0, () => [...more.map(m => el("div", { className: "file" }, el("span", {}, m.name, el("small", { textContent: m.about + ", " + m.repo })),
    button("Show files", () => { findFiles(m.repo); $("found").scrollIntoView({ behavior: "smooth", block: "nearest" }); }))),
    dim("Also Hy4-flash, Raon-1, SenseNova-Loop and Flint: paste the link of a GGUF file above. None of these was tried here.")]);
}
