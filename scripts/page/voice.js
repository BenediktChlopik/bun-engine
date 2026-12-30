// ---- "Voice": try the voice assistant here. The sound goes through this web server to "start voice" on this PC (scripts/servers/voice.py): Parakeet
// writes down what was said, the model that runs answers in text. A live microphone only where the browser gives one (this PC or https); elsewhere the
// phone's own recorder, or a recording from a file.
const voiceTalk = [];                        // what was said, for the model
const voiceMic = { recorder: null, stream: null, busy: false };
const voiceLive = window.isSecureContext && Boolean(navigator.mediaDevices && window.MediaRecorder);
const VOICE_SECONDS = 300;                   // the longest recording that is sent

const voiceSay = text => { $("voicestate").textContent = text; };
function voiceBubble(who, text) {
  const p = el("p", { className: "said " + who, textContent: text });
  $("voicesaid").append(p);
  p.scrollIntoView({ block: "nearest" });
  return p;
}

function paintVoice() {
  const here = (state.qwen4.others || {}).voice, on = runs(state.services.voice);
  redraw($("voicesetup"), [here, on, fetching()], () => on ? [dim("The voice assistant runs."), button("Stop", () => run(cmd("stop"), ["voice"], { sure: true }), "danger")]
    : here ? [dim("The voice assistant is off."), button("Start", () => run(cmd("start"), ["voice"]), "main")]
      : [dim("Not fetched yet: speech recognition (Parakeet, 25 languages) and a German voice, about 555 MB, both on the processor."), button("Get", () => job("get", "voice"), "main", fetching())]);
  $("voiceuse").hidden = !on;
  if (on && !voiceLive) voicePhone(); else $("voicehint").hidden = true;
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

// one turn: what was heard, then the answer piece by piece (a line of JSON each)
async function voiceTurn(body) {
  if (voiceMic.busy) return;
  voiceMic.busy = true;
  voiceSay("understanding …");
  let answer = null, heard = "";
  try {
    const r = await fetch("api/voice", { method: "POST", headers: { "X-Bun-Key": key, "Content-Type": "application/json" }, body: JSON.stringify({ ...body, talk: voiceTalk, mute: true }) });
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
        } else if (x.error) throw new Error(x.error);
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
$("voicerecord").onclick = voiceRecord;
$("voicefile").querySelector("input").onchange = event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) voiceSend(file);
};
$("voicetyped").onsubmit = event => {
  event.preventDefault();
  const text = $("voicetext").value.trim();
  $("voicetext").value = "";
  if (text) voiceTurn({ text });  // it comes back as "heard"
};
$("voiceclear").onclick = () => { voiceTalk.length = 0; $("voicesaid").textContent = ""; voiceSay(""); };
