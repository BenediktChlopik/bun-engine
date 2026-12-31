"use strict";
// The talk: the page finds out when somebody speaks, sends what was said, and plays the answer while it is made. Speaking interrupts the answer.
const $ = id => document.getElementById(id);
const key = location.hash.slice(1);
const talk = [];           // what was said, for the model
let now = null;            // the turn that runs: {stop, bubble, text}
const headers = () => Object.assign({"Content-Type": "application/json"}, key ? {"Authorization": "Bearer " + key} : {});
const state = text => { $("state").textContent = text; };
function trouble(text) { $("error").hidden = !text; $("error").textContent = text || ""; }

function bubble(who, text) {
  const p = document.createElement("p");
  p.className = "said " + who;
  p.textContent = text;
  $("said").append(p);
  $("said").scrollTop = $("said").scrollHeight;
  return p;
}

// ---- playing
const player = {
  context: null, next: 0, parts: new Set(), log: [],
  open() { this.context = this.context || new AudioContext(); if (this.context.state === "suspended") this.context.resume(); },
  add(base64, rate) {
    const bytes = Uint8Array.from(atob(base64), c => c.charCodeAt(0)), sound = new Int16Array(bytes.buffer);
    if (!sound.length) return;
    const buffer = this.context.createBuffer(1, sound.length, rate), out = buffer.getChannelData(0);
    for (let i = 0; i < sound.length; i++) out[i] = sound[i] / 32768;
    const part = this.context.createBufferSource();
    part.buffer = buffer;
    part.connect(this.context.destination);
    part.onended = () => this.parts.delete(part);
    this.next = Math.max(this.next, this.context.currentTime + 0.05);
    part.start(this.next);
    this.log = this.log.filter(p => p.at + p.samples.length / p.rate > this.context.currentTime - 10);
    this.log.push({at: this.next, samples: sound, rate});
    this.next += buffer.duration;
    this.parts.add(part);
  },
  get busy() { return this.parts.size > 0; },
  hold() { if (this.context) this.context.suspend(); },
  go() { if (this.context) this.context.resume(); },
  quiet() { for (const p of this.parts) { p.onended = null; p.stop(); } this.parts.clear(); this.log = []; this.next = 0; this.go(); },
  echo(seconds, since) {  // what was played in the `seconds` that end now; nothing was played since it was held, `since` seconds ago
    if (!this.log.length) return null;
    const rate = this.log[this.log.length - 1].rate, all = new Int16Array(Math.round(seconds * rate)), from = this.context.currentTime + since - seconds;
    const end = Math.min(all.length, Math.round((this.context.currentTime - from) * rate));
    for (const p of this.log) {
      const at = Math.round((p.at - from) * rate);
      for (let i = Math.max(0, -at); i < p.samples.length && at + i < end; i++) all[at + i] = p.samples[i];
    }
    return {agent: base64(all), agent_rate: rate};
  }
};

// ---- a turn
function interrupt() {
  if (now) {
    now.stop.abort();
    if (now.text) talk.push({role: "assistant", content: now.text});  // as far as it came
    now = null;
  }
  player.quiet();
}

async function turn(body) {
  const mine = {stop: new AbortController(), bubble: null, text: ""};
  trouble("");
  player.open();
  if (body.text) { interrupt(); now = mine; }
  try {
    const r = await fetch("voice/turn", {method: "POST", headers: headers(), body: JSON.stringify(Object.assign({talk}, body)), signal: mine.stop.signal});
    if (!r.ok) throw new Error((await r.json()).error.message);
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const line of lines) if (line && take(mine, JSON.parse(line)) === false) return;
    }
    if (now === mine) {
      if (mine.text) talk.push({role: "assistant", content: mine.text});
      now = null;
    }
  } catch (e) {
    if (e.name === "AbortError") return;
    if (now === mine) now = null;
    player.go();
    trouble(e.message);
  }
}

function take(mine, x) {
  if ("heard" in x) {
    if (!x.heard) { player.go(); listening(); return false; }  // a cough or a door: the answer goes on
    if (now !== mine) { interrupt(); now = mine; }
    talk.push({role: "user", content: x.heard});
    bubble("user", x.heard);
    state("thinking ...");
  } else if (now !== mine) return false;
  else if (x.text) {
    mine.text += x.text;
    mine.bubble = mine.bubble || bubble("assistant", "");
    mine.bubble.textContent = mine.text;
    $("said").scrollTop = $("said").scrollHeight;
  } else if (x.sound) player.add(x.sound, x.rate);
  else if (x.error) trouble(x.error);
  else if (x.done) state("first sound after " + x.first_sound + " s");
}

// ---- the microphone
const FRAME = 0.02;                                   // seconds of one piece from mic.js
const mic = {on: false, floor: 0.005, loud: 0, still: 0, before: [], said: null, smart: false, asked: 0, over: 0, pause: 0, louder: 1};
const listening = () => state(mic.on ? "listening" : "ready");

function hear(piece) {
  let sum = 0;
  for (const x of piece) sum += x * x;
  const level = Math.sqrt(sum / piece.length), playing = player.busy;
  $("level").firstElementChild.style.width = Math.min(100, level * 600) + "%";
  const speaks = level > mic.louder * Math.max(0.008, mic.floor * (playing ? 5 : 3));  // over its own voice from the speaker: louder
  if (!mic.said) {
    if (!speaks) mic.floor += 0.02 * (level - mic.floor);
    mic.before.push(piece);
    if (mic.before.length > 0.9 / FRAME) mic.before.shift();   // keeps a short first word, such as Stopp, and the pause after it
    mic.loud = speaks ? mic.loud + 1 : Math.max(0, mic.loud - 1);
    if (mic.loud >= (playing ? 0.2 : 0.08) / FRAME) {
      mic.said = mic.before.splice(0);
      mic.still = 0;
      mic.over = playing ? mic.said.length : 0;   // where the answer was held, if one was playing
      player.hold();
      state("I hear you ...");
    }
    return;
  }
  mic.said.push(piece);
  mic.still = speaks ? 0 : mic.still + 1;
  if (speaks) mic.asked++;   // an answer that is still on its way is out of date
  const wait = mic.pause || (mic.smart ? 2 : 0.8);   // with DuplexTurn a finished sentence is sent sooner, an unfinished one later
  if (mic.still >= wait / FRAME || mic.said.length >= 60 / FRAME) finish();
  else if (mic.smart && mic.still === Math.round(0.2 / FRAME)) judge();
}

function finish() {
  const said = mic.said;
  mic.said = null;
  mic.loud = 0;
  state("understanding ...");
  turn(packed(said, mic.context.sampleRate));
}

async function judge() {
  const asked = ++mic.asked, said = mic.said;
  const echo = mic.over ? player.echo(said.length * FRAME, (said.length - mic.over) * FRAME) : null;
  try {
    const r = await fetch("voice/judge", {method: "POST", headers: headers(), body: JSON.stringify(Object.assign(packed(said, mic.context.sampleRate), echo))});
    const x = await r.json();
    if (!r.ok || asked !== mic.asked || mic.said !== said) return;
    if (x.backchannel) { mic.said = null; mic.loud = 0; player.go(); listening(); }   // "mhm": the answer goes on
    else if (x.complete) finish();
  } catch (e) { /* no answer: the longer pause ends the turn */ }
}

function base64(samples) {
  const bytes = new Uint8Array(samples.buffer);
  let text = "";
  for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
  return btoa(text);
}

function packed(pieces, rate) {
  const all = new Int16Array(pieces.length * pieces[0].length);
  pieces.forEach((p, i) => p.forEach((x, j) => { all[i * p.length + j] = Math.max(-1, Math.min(1, x)) * 32767; }));
  return {sound: base64(all), rate};
}

async function listen() {
  if (!navigator.mediaDevices) throw new Error("The browser gives the microphone only to this PC itself (http://127.0.0.1) or over https: start voice --lan");
  player.open();
  mic.stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1}});
  mic.context = new AudioContext();
  await mic.context.audioWorklet.addModule("mic.js");
  const node = new AudioWorkletNode(mic.context, "mic", {numberOfOutputs: 0});
  node.port.onmessage = e => { if (mic.on) hear(e.data); };
  mic.context.createMediaStreamSource(mic.stream).connect(node);
  mic.on = true;
}

function deaf() {
  mic.on = false;
  mic.said = null;
  mic.before = [];
  if (mic.stream) mic.stream.getTracks().forEach(t => t.stop());
  if (mic.context) mic.context.close();
  mic.stream = mic.context = null;
  interrupt();
}

$("talk").onclick = async () => {
  trouble("");
  if (mic.on) deaf();
  else try { await listen(); } catch (e) { deaf(); trouble(e.name === "NotAllowedError" ? "The microphone is not allowed. Allow it in the browser's settings of this page." : e.message); }
  $("talk").setAttribute("aria-pressed", mic.on);
  $("talk").textContent = mic.on ? "Stop" : "Start talking";
  $("level").hidden = !mic.on;
  listening();
};
$("typed").onsubmit = e => {
  e.preventDefault();
  const text = $("text").value.trim();
  $("text").value = "";
  if (text) turn({text});
};
$("clear").onclick = () => { interrupt(); talk.length = 0; $("said").textContent = ""; trouble(""); listening(); };

fetch("voice/state", {headers: headers()}).then(async r => {
  const x = await r.json();
  if (!r.ok) throw new Error(x.error.message);
  mic.smart = x.turn === "duplexturn";
  mic.pause = x.pause || 0;
  mic.louder = x.louder || 1;
  state(x.model ? x.model + ", voice " + x.voice : "no model answers yet: bun-engine start qwen");
}).catch(e => trouble(e.message));
