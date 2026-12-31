// ---- "Voice": the whole voice stack in one place. What it needs and whether it is here (state.voice), its settings (spec.voice.fields, the table of
// scripts/cli/cli_voice.py, kept by "voice save"), installing it as a job ("get voice"), start, stop and log. Below, to try it: the sound goes through
// this web server to "start voice" on this PC (scripts/servers/voice.py), which writes down what was said; the model that runs answers. A live
// microphone only where the browser gives one (this PC or https); elsewhere the phone's own recorder, or a recording from a file.
const voiceTalk = [];                        // what was said, for the model
const voiceMic = { recorder: null, stream: null, busy: false };
const voiceLive = window.isSecureContext && Boolean(navigator.mediaDevices && window.MediaRecorder);
const voiceFields = {};                      // setting: its input
let voiceChanged = false;                    // something was typed and not saved yet
const VOICE_SECONDS = 300;                   // the longest recording that is sent
const AT_THIS_PC = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);

const voiceSay = text => { $("voicestate").textContent = text; };
function voiceBubble(who, text) {
  const p = el("p", { className: "said " + who, textContent: text });
  $("voicesaid").append(p);
  p.scrollIntoView({ block: "nearest" });
  return p;
}

// ---- settings
function voiceField(f) {
  const input = f.choices.length ? el("select", { name: f.id }, ...f.choices.map(([value, textContent]) => el("option", { value, textContent })))
    : el("input", { name: f.id, placeholder: f.hint, autocomplete: "off", spellcheck: false, aria: { label: f.label } });
  input.setAttribute("autocapitalize", "off");
  input.oninput = input.onchange = () => { voiceChanged = true; showVoiceFields(); paintVoice(); };
  voiceFields[f.id] = input;
  return el("label", {}, f.label, input, f.note ? el("small", { textContent: f.note }) : null);
}

function buildVoice() {
  for (const f of spec.voice.fields) (f.rare ? $("voicerare").lastElementChild : $("voicefields")).append(voiceField(f));
  $("voiceterms").querySelector("a").href = spec.voice.terms;
  if (state.voice.ready) $("voicesettings").open = false;  // set up already: the settings are looked at only when asked for
}

// a setting that belongs to another one shows only with it
function showVoiceFields() {
  for (const f of spec.voice.fields) if (f.only) voiceFields[f.id].parentElement.hidden = voiceFields[f.only[0]].value !== f.only[1];
}

const voiceValues = () => Object.fromEntries(Object.entries(voiceFields).map(([name, input]) => [name, input.value.trim()]));

async function saveVoice() {
  const ok = await run(cmd("voice save"), [], { options: voiceValues() });
  if (ok) voiceChanged = false;
  paintVoice();
  return ok;
}

// what was never saved is saved first: install and start then mean what the form shows
const voiceKept = async () => (!voiceChanged && state.voice.saved) || saveVoice();
const installVoice = async () => { if (await voiceKept()) await job("get", "voice"); };
const startVoice = async () => { if (await voiceKept() && state.voice.ready) await run(cmd("start"), ["voice"]); };
const stopVoice = () => run(cmd("stop"), ["voice"], { sure: true });
const restartVoice = async () => { if (await voiceKept() && state.voice.ready && await stopVoice()) await run(cmd("start"), ["voice"]); };

// ---- state: the server, the parts, the one next step
function voiceNext(v, on) {
  if (voiceChanged) return "Not saved yet.";
  if (fetching() && state.jobs.download.title.endsWith("voice")) return "Installing: the progress is shown above. It goes on when this page is closed.";
  if (on) return v.restart ? "Your changes count after a restart." : "";
  return v.ready ? "Everything is here. Start it." : "Parts are missing. Install fetches them once.";
}

function paintVoiceHead(v, s) {
  const on = runs(s), words = { ready: "Running", loading: "Starting …", failed: "Failed", stopped: "Ended by itself" };
  $("voicenow").textContent = s ? words[s.state] || s.state : "Off";
  $("voicenow").className = !s ? "" : s.state === "stopped" ? "failed" : s.state;
  const next = [voiceNext(v, on), s && s.state !== "ready" ? s.last : ""].filter(Boolean).join(" ");
  $("voicenext").textContent = next;
  $("voicenext").hidden = !next;
  redraw($("voiceactions"), [on, Boolean(s), v.ready, v.restart, voiceChanged, fetching()], () => [
    !v.ready ? button("Install", installVoice, "main", fetching()) : !on ? button("Start", startVoice, "main")
      : v.restart || voiceChanged ? button(voiceChanged ? "Save and restart" : "Restart", restartVoice, "main") : null,
    on ? button("Stop", stopVoice, "danger") : null,
    s ? button("Log", () => showLog("voice")) : null]);
}

function paintVoiceParts(v) {
  const llm = state.services[running()] || pooled(), ready = Boolean(llm && llm.state === "ready");
  const row = (label, note, mark) => el("div", { className: "file" }, el("span", {}, label, el("small", { textContent: note })), el("span", { className: "badge " + mark, textContent: mark }));
  redraw($("voiceparts"), [v.parts, ready], () => [...v.parts.map(p => row(p.label, p.note, p.ready ? "ready" : "missing")),
    row("Chat model", ready ? "the model that answers" : "start it on the page Start", ready ? "ready" : "off")]);
  $("voiceterms").hidden = voiceFields.tts.value !== "neutts-mini" || (v.parts.find(p => p.id === "voice") || {}).ready;
}

function paintVoice() {
  const v = state.voice, s = state.services.voice, on = runs(s);
  if (!Object.keys(voiceFields).length) buildVoice();
  if (!voiceChanged) for (const [name, input] of Object.entries(voiceFields)) if (document.activeElement !== input) input.value = v.settings[name];
  showVoiceFields();
  paintVoiceHead(v, s);
  paintVoiceParts(v);
  $("voicesave").disabled = busy;
  $("voicepage").hidden = !on;
  if (!on) return;
  $("voicelive").hidden = !AT_THIS_PC || s.state !== "ready";
  $("voicelive").querySelector("a").href = s.url;
  if (!voiceLive) voicePhone(); else $("voicehint").hidden = true;
}

// where this page gets no live microphone: "start voice --lan" has a page of its own with https, its link stands in that server's log
async function voicePhone() {
  let link = null;
  try {
    link = ((await read("logs", ["voice"])).match(/phone\s*:\s*(https:\S+)/g) || []).pop();
  } catch (e) { /* no log yet */ }
  redraw($("voicehint"), [link], () => ["The browser gives this page no live microphone (only this PC itself or https does). Record with the phone's recorder here, or ",
    link ? el("a", { href: link.replace(/^phone\s*:\s*/, ""), textContent: "talk on the https page", target: "_blank", rel: "noreferrer" })
      : button("open the https page for phones", async () => { if (await run(cmd("stop"), ["voice"], { sure: true })) await run(cmd("start"), ["voice"], { extra: "--lan" }); }, "small"),
    link ? ". It warns once: this PC made its certificate." : ". It opens port 8443 in your home network, with a key."]);
  $("voicehint").hidden = false;
}

// 16 kHz, one channel, 16 bit: from whatever the browser recorded or the file holds
async function voiceSound(blob) {
  const context = new OfflineAudioContext(1, 1, 16000), sound = await context.decodeAudioData(await blob.arrayBuffer());
  const length = Math.min(sound.length, VOICE_SECONDS * sound.sampleRate), all = new Int16Array(length);
  const channels = Array.from({ length: sound.numberOfChannels }, (_, i) => sound.getChannelData(i));
  for (let i = 0; i < length; i++) all[i] = Math.max(-1, Math.min(1, channels.reduce((sum, c) => sum + c[i], 0) / channels.length)) * 32767;
  const bytes = new Uint8Array(all.buffer);
  let text = "";
  for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
  return { sound: btoa(text), rate: sound.sampleRate };
}

// the answer's sound, piece after piece. The browser allows sound only after a tap: the context is made there
const voicePlay = { context: null, next: 0 };
function voiceOpen() {
  if (!$("voicealoud").checked) return;
  voicePlay.context = voicePlay.context || new AudioContext();
  if (voicePlay.context.state === "suspended") voicePlay.context.resume();
}

function voiceHear(base64, rate) {
  const context = voicePlay.context, sound = new Int16Array(Uint8Array.from(atob(base64), c => c.charCodeAt(0)).buffer);
  if (!context || !sound.length) return;
  const buffer = context.createBuffer(1, sound.length, rate), out = buffer.getChannelData(0), part = context.createBufferSource();
  for (let i = 0; i < sound.length; i++) out[i] = sound[i] / 32768;
  part.buffer = buffer;
  part.connect(context.destination);
  voicePlay.next = Math.max(voicePlay.next, context.currentTime + 0.05);
  part.start(voicePlay.next);
  voicePlay.next += buffer.duration;
}

// one turn: what was heard, then the answer piece by piece (a line of JSON each)
async function voiceTurn(body) {
  if (voiceMic.busy) return;
  voiceMic.busy = true;
  voiceSay("understanding …");
  let answer = null, heard = "";
  try {
    const r = await fetch("api/voice", { method: "POST", headers: { "X-Bun-Key": key, "Content-Type": "application/json" }, body: JSON.stringify({ ...body, talk: voiceTalk, mute: !$("voicealoud").checked }) });
    if (!r.ok) throw new Error((await r.json()).error);
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "", end = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const x of lines.filter(Boolean).map(line => JSON.parse(line))) {
        if ("heard" in x) {
          heard = x.heard;
          if (heard) voiceBubble("user", heard);
          voiceSay(heard ? "thinking …" : "Nothing was understood. Speak a little louder or closer.");
        } else if (x.text) {
          answer = answer || voiceBubble("assistant", "");
          answer.textContent += x.text;
        } else if (x.sound) voiceHear(x.sound, x.rate);
        else if (x.error) throw new Error(x.error);
        else if (x.done) end = x;
      }
    }
    if (heard && answer) voiceTalk.push({ role: "user", content: heard }, { role: "assistant", content: answer.textContent });
    if (end) voiceSay("first word after " + end.first_word + " s");
  } catch (e) {
    voiceSay(e.message);
  }
  voiceMic.busy = false;
}

async function voiceSend(blob) {
  try {
    await voiceTurn(await voiceSound(blob));
  } catch (e) {
    voiceSay("This recording cannot be read by the browser.");
  }
}

async function voiceRecord() {
  voiceOpen();
  if (voiceMic.recorder) return voiceMic.recorder.stop();
  try {
    voiceMic.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (e) {
    return voiceSay(e.name === "NotAllowedError" ? "The microphone is not allowed. Allow it in the browser's settings of this page." : e.message);
  }
  const pieces = [], recorder = new MediaRecorder(voiceMic.stream), limit = setTimeout(() => recorder.stop(), VOICE_SECONDS * 1000);
  recorder.ondataavailable = event => pieces.push(event.data);
  recorder.onstop = () => {
    clearTimeout(limit);
    voiceMic.stream.getTracks().forEach(t => t.stop());
    voiceMic.recorder = null;
    $("voicerecord").textContent = "Speak";
    $("voicerecord").setAttribute("aria-pressed", false);
    voiceSend(new Blob(pieces, { type: recorder.mimeType }));
  };
  recorder.start();
  voiceMic.recorder = recorder;
  $("voicerecord").textContent = "Stop and send";
  $("voicerecord").setAttribute("aria-pressed", true);
  voiceSay("I am listening …");
}

$("voicerecord").hidden = !voiceLive;
$("voicefile").hidden = voiceLive;
$("voiceform").onsubmit = event => {
  event.preventDefault();
  saveVoice();
};
$("voicerecord").onclick = voiceRecord;
$("voicefile").querySelector("input").onchange = event => {
  voiceOpen();
  const file = event.target.files[0];
  event.target.value = "";
  if (file) voiceSend(file);
};
$("voicetyped").onsubmit = event => {
  event.preventDefault();
  voiceOpen();
  const text = $("voicetext").value.trim();
  $("voicetext").value = "";
  if (text) voiceTurn({ text });  // it comes back as "heard"
};
$("voiceclear").onclick = () => { voiceTalk.length = 0; $("voicesaid").textContent = ""; voiceSay(""); };
