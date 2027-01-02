#!/usr/bin/env python3
"""A realtime voice server for programs that speak OpenAI's Realtime protocol: ws://127.0.0.1:8084/v1/realtime (issue #152). It puts a WebSocket in front of
the parts of "bin/bun-engine voice": its ear (speech to text), the model that runs, and its voice. No further model, and the card stays with the chat model.

  voice setup, download voice   once, as for "voice"; the saved settings of "voice save" count here too
  start duplex                  the server; stop duplex, status, logs duplex

  --engine URL     the model's address (http://127.0.0.1:8080/v1). A pool or "serve" that wants a key: VOICE_ENGINE_KEY in the environment
  --port N         8084. It listens on this PC only, there is no switch for the network
  --pause SECONDS  the silence that ends a turn (0.5), until a session sets its own

Talking over the answer ends it (barge-in): turn detection "server_vad", with the Silero detector of the ear. Audio both ways: PCM, 16 bit, mono, 24000 Hz.
This is a chain of three steps, not a speech model: it hears a turn, then writes, then speaks sentence by sentence. Tools (function calls), images, G.711 and
WebRTC are not there. A headset or the client's echo cancelling is needed, or the answer interrupts itself. What is said is neither kept nor logged."""
import argparse
import base64
import hashlib
import json
import os
import queue
import socket
import struct
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import cli_voice as kept  # noqa: E402
import front  # noqa: E402  who may ask, and how a refusal looks
import ports  # noqa: E402
import voice  # noqa: E402  the ear, the mouth and the model behind them
import voice_extras as extras  # noqa: E402
import voice_models as models  # noqa: E402

RATE = 24000                      # samples a second of the protocol's PCM, both ways
BYTES_MS = RATE * 2 // 1000       # bytes of one millisecond
BLOCK = 768 * 2                   # bytes the turn detector gets at once: 32 ms, 512 samples for it
MOST = 24 * 2**20                 # bytes of one message of a client
MOST_AUDIO = 300 * RATE * 2       # bytes of one turn: 5 minutes
MOST_ITEMS = 200                  # pieces of the talk that are kept
MOST_PARTS = 16                   # parts of one typed message
MOST_TEXT = 100_000               # characters of instructions or of one typed message
MOST_JOBS = 16                    # work that waits in one session
MOST_SESSIONS = 4
PIECE = 200 * BYTES_MS            # sound of one event of the answer
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"  # RFC 6455
FORMAT = {"type": "audio/pcm", "rate": RATE}


def say(*a):
    print(*a, flush=True)


def new_id(kind):
    return "%s_%s" % (kind, uuid.uuid4().hex[:24])


# ---- WebSocket (RFC 6455), the server's side

class Closed(Exception):
    def __init__(self, code=1000):
        super().__init__(code)
        self.code = code


class WebSocket:
    def __init__(self, rfile, connection):
        self.rfile, self.connection, self.lock = rfile, connection, threading.Lock()

    def read(self, n):
        data = self.rfile.read(n)
        if len(data) != n:
            raise Closed(1006)
        return data

    def send(self, opcode, data):
        n = len(data)
        head = bytes([0x80 | opcode]) + (bytes([n]) if n < 126 else b"\x7e" + struct.pack(">H", n) if n < 2**16 else b"\x7f" + struct.pack(">Q", n))
        with self.lock:
            self.connection.sendall(head + data)

    def receive(self):
        """the next text message. Raises Closed at the end, and for what breaks the rules"""
        message, begun = bytearray(), False  # one buffer: many tiny fragments cost no more than their bytes
        while True:
            first, second = self.read(2)
            done, opcode, n = first & 0x80, first & 0x0F, second & 0x7F
            if first & 0x70 or not second & 0x80 or opcode >= 8 and (n > 125 or not done):  # a client masks every frame
                raise Closed(1002)
            if n > 125:
                n = int.from_bytes(self.read(2 if n == 126 else 8), "big")
            if len(message) + n > MOST:
                raise Closed(1009)
            mask = self.read(4)
            data = (int.from_bytes(self.read(n), "big") ^ int.from_bytes((mask * (n // 4 + 1))[:n], "big")).to_bytes(n, "big")
            if opcode == 8:
                raise Closed(1000)
            if opcode == 9:
                self.send(10, data)
            elif opcode == 10:
                continue
            elif opcode == (0 if begun else 1):
                begun = True
                message += data
                if done:
                    try:
                        return message.decode()
                    except UnicodeDecodeError:
                        raise Closed(1007) from None
            else:
                raise Closed(1003 if opcode == 2 else 1002)


# ---- sound

def floats(pcm):
    import numpy as np
    return np.frombuffer(pcm[:len(pcm) // 2 * 2], "<i2").astype("float32") / 32768


def to_protocol(pcm, rate):
    """the sound of a voice, 16 bit, at the protocol's rate"""
    if rate == RATE:
        return pcm
    return (models.to_rate(floats(pcm), rate, RATE).clip(-1, 1) * 32767).astype("<i2").tobytes()


class Detector:
    """Silero, the detector of the ear: is there speech in this block?"""

    def __init__(self, threshold):
        import sherpa_onnx
        file = models.MODELS + "/" + models.DETECTOR
        c = sherpa_onnx.VadModelConfig()
        c.silero_vad.model = file if os.path.isfile(file) else extras.tiny_folder() + "/silero_vad.onnx"  # TinyASR brings its own
        c.silero_vad.threshold, c.silero_vad.min_speech_duration, c.silero_vad.min_silence_duration = threshold, 0.1, 0.1
        c.sample_rate = models.HEARS
        self.vad = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=60)

    def speech(self, block):
        """block: 512 floats at 16000 Hz"""
        self.vad.accept_waveform(block)
        while not self.vad.empty():  # its own cut into segments is not used
            self.vad.pop()
        return self.vad.is_speech_detected()


# ---- one talk

class Response:
    def __init__(self, auto, after, instructions, modalities):
        """auto: the turn detector asked for it. after: the item it answers"""
        self.id, self.auto, self.after = new_id("resp"), auto, after
        self.instructions, self.modalities = instructions, modalities
        self.stop, self.reason, self.hang = threading.Event(), None, None

    def cancel(self, reason):
        if not self.stop.is_set():
            self.reason = reason
            self.stop.set()
            if self.hang:
                self.hang.close()  # the model's writer sees a client that hung up, and ends


def words_of(item):
    return " ".join(p.get("text") or p.get("transcript") or "" for p in item["content"]).strip()


class Session:
    """reads the client's events in the thread that calls run(); hearing and answering happen in one further thread, one after the other, so that sound
    is listened to while an answer is spoken"""

    def __init__(self, house, socket_, came, detector=Detector, pause=0.5):
        self.house, self.ws, self.came, self.make_detector = house, socket_, came, detector
        self.id, self.conversation = new_id("sess"), new_id("conv")
        self.instructions = voice.TELL % voice.NAMES.get(house.language, house.language)
        self.modalities, self.transcription = ["audio"], None
        self.usual = {"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 300, "silence_duration_ms": int(pause * 1000),
                      "create_response": True, "interrupt_response": True}
        self.turns, self.detector = dict(self.usual), None
        self.lock = threading.RLock()
        self.items, self.sentences, self.cut = [], {}, {}  # the talk; of an answer's item: [(ms where its sound begins, sentence)], and where it was cut off
        self.responses, self.jobs = [], queue.Queue()      # asked for and not done
        self.audio, self.pending, self.before = bytearray(), bytearray(), []
        self.heard, self.speaking, self.quiet = 0, None, 0  # bytes of sound so far; the item of the turn that is spoken; ms without speech in it
        self.model = house.engine.wanted or house.engine.model() or "bun-engine"

    # -- what is sent

    def send(self, kind, **fields):
        try:
            self.ws.send(1, json.dumps(dict({"event_id": new_id("event"), "type": kind}, **fields)).encode())
        except OSError:  # the client is gone; the reader notices it, too
            with self.lock:
                for r in self.responses:
                    r.cancel("client_cancelled")

    def error(self, message, code="invalid_value", event=None, kind="invalid_request_error"):
        self.send("error", error={"type": kind, "code": code, "message": message, "param": None, "event_id": event})

    def describe(self):
        return {"type": "realtime", "object": "realtime.session", "id": self.id, "model": self.model, "output_modalities": self.modalities,
                "instructions": self.instructions, "tools": [], "tool_choice": "none", "max_output_tokens": 1000,
                "audio": {"input": {"format": FORMAT, "transcription": self.transcription, "noise_reduction": None, "turn_detection": self.turns},
                          "output": {"format": FORMAT, "voice": self.house.mouth().name}}}

    # -- the talk

    def index(self, item_id):
        return next((i for i, item in enumerate(self.items) if item["id"] == item_id), None)

    def add(self, item, after=None):
        """puts it behind `after`, else at the end, and says so"""
        with self.lock:
            at = self.index(after)
            at = len(self.items) if at is None else at + 1
            self.items.insert(at, item)
            previous = self.items[at - 1]["id"] if at else None
            while len(self.items) > MOST_ITEMS:
                gone = self.items.pop(0)["id"]
                self.sentences.pop(gone, None)
                self.cut.pop(gone, None)
            self.send("conversation.item.added", previous_item_id=previous, item=item)
            if item["status"] == "completed":
                self.send("conversation.item.done", previous_item_id=previous, item=item)

    def kept(self, item_id):
        """what of an answer was heard: the sentences whose sound began before it was cut off"""
        with self.lock:
            return " ".join(text.strip() for start, text in self.sentences.get(item_id, []) if start < self.cut.get(item_id, float("inf")))

    # -- sound that comes in

    def append(self, data):
        if not self.turns:
            if len(self.audio) + len(data) > MOST_AUDIO:
                raise ValueError("the input audio buffer is full: %d minutes at most" % (MOST_AUDIO // (RATE * 2 * 60)))
            self.heard += len(data)
            self.audio += data
            return
        if self.detector is None:
            self.detector = self.make_detector(self.turns["threshold"])
        self.pending += data
        at = 0
        while len(self.pending) - at >= BLOCK:
            block = bytes(self.pending[at:at + BLOCK])
            at += BLOCK
            self.listen(block, self.detector.speech(models.to_rate(floats(block), RATE)))
        del self.pending[:at]

    def listen(self, block, speech):
        """the turn detection: where a turn begins and where it ends"""
        self.heard += len(block)
        if not self.speaking:
            self.before.append(block)
            del self.before[:-(self.turns["prefix_padding_ms"] * BYTES_MS // BLOCK + 1)]
            if not speech:
                return
            self.speaking, self.quiet = new_id("item"), 0
            self.audio = bytearray(b"".join(self.before))
            self.before = []
            self.send("input_audio_buffer.speech_started", audio_start_ms=(self.heard - len(self.audio)) // BYTES_MS, item_id=self.speaking)
            if self.turns["interrupt_response"]:
                with self.lock:
                    for r in self.responses:
                        r.cancel("turn_detected")
            return
        self.audio += block
        self.quiet = 0 if speech else self.quiet + len(block) // BYTES_MS
        if self.quiet >= self.turns["silence_duration_ms"] or len(self.audio) >= MOST_AUDIO:
            self.send("input_audio_buffer.speech_stopped", audio_end_ms=self.heard // BYTES_MS, item_id=self.speaking)
            create = self.turns["create_response"]
            item_id = self.commit(self.speaking)
            if item_id and create:
                self.ask(Response(True, item_id, None, self.modalities))

    def commit(self, item_id=None):
        """the sound so far becomes a message of the user; its item's id"""
        pcm = bytes(self.audio[:len(self.audio) // 2 * 2])
        self.audio, self.speaking, self.before = bytearray(), None, []
        if len(pcm) < 100 * BYTES_MS:
            return self.error("the input audio buffer holds less than 100 ms", "input_audio_buffer_commit_empty")
        if self.jobs.qsize() >= MOST_JOBS:
            return self.error("too much is waiting to be heard or answered", "too_busy")
        item = {"id": item_id or new_id("item"), "object": "realtime.item", "type": "message", "status": "completed", "role": "user",
                "content": [{"type": "input_audio", "transcript": None}]}
        with self.lock:
            self.send("input_audio_buffer.committed", previous_item_id=self.items[-1]["id"] if self.items else None, item_id=item["id"])
            self.add(item)
        self.jobs.put((self.transcribe, item, pcm))
        return item["id"]

    def transcribe(self, item, pcm):
        began = time.monotonic()
        try:
            text = self.house.ear.hear(floats(pcm), RATE)
        except Exception as e:  # the ears' errors have many kinds; the talk goes on
            say("not heard: %s: %s" % (type(e).__name__, e))
            return self.send("conversation.item.input_audio_transcription.failed", item_id=item["id"], content_index=0,
                             error={"type": "server_error", "code": None, "message": "the sound could not be heard; see the server's log", "param": None})
        say("heard: %.1f s of sound in %.2f s" % (len(pcm) / (RATE * 2), time.monotonic() - began))
        item["content"][0]["transcript"] = text
        if self.transcription is not None:
            self.send("conversation.item.input_audio_transcription.completed", item_id=item["id"], content_index=0, transcript=text)

    # -- answering

    def ask(self, response):
        with self.lock:
            self.responses.append(response)
        self.jobs.put((self.respond, response))

    def done(self, response):
        with self.lock:
            if response in self.responses:
                self.responses.remove(response)

    def messages(self, response):
        """what the model gets. None: there is nothing new to answer"""
        with self.lock:
            at = self.index(response.after)
            pieces = [{"role": i["role"], "content": words_of(i)} for i in self.items[:None if at is None else at + 1] if words_of(i)]
        system = [response.instructions or self.instructions] + [p["content"] for p in pieces if p["role"] == "system"]
        pieces = [p for p in pieces if p["role"] != "system"]
        if response.auto and (not pieces or pieces[-1]["role"] != "user"):
            return None  # a noise without a word, and nothing else is open
        out = []
        for p in voice.talk(pieces, self.house.a.steady_talk):
            if out and out[-1]["role"] == p["role"]:  # some chat templates want the roles in turn
                out[-1]["content"] += "\n" + p["content"]
            else:
                out.append(p)
        return [{"role": "system", "content": "\n".join(system)}] + out

    def respond(self, response):
        messages = None if response.auto and response.stop.is_set() else self.messages(response)  # the user went on before it began
        if messages is None:
            return self.done(response)
        Answer(self, response).run(messages)

    # -- the client's events

    def update(self, session):
        """session.update: everything is checked first, then everything is taken"""
        def obj(value, name):
            if value is not None and not isinstance(value, dict):
                raise ValueError("%s must be an object" % name)
            return value or {}

        session = obj(session, "session")
        if session.get("type", "realtime") != "realtime":
            raise ValueError("only sessions of type \"realtime\"")
        instructions = session.get("instructions", self.instructions)
        if not isinstance(instructions, str) or len(instructions) > MOST_TEXT:
            raise ValueError("instructions: text of up to %d characters" % MOST_TEXT)
        modalities = self.modalities_of(session.get("output_modalities", self.modalities))
        audio = obj(session.get("audio"), "session.audio")
        inp, out = obj(audio.get("input"), "session.audio.input"), obj(audio.get("output"), "session.audio.output")
        for side in (inp, out):
            f = obj(side.get("format"), "format")
            if f and (f.get("type") != "audio/pcm" or f.get("rate", RATE) != RATE):
                raise ValueError("audio is only {\"type\": \"audio/pcm\", \"rate\": %d}" % RATE)
        transcription = inp.get("transcription", self.transcription)
        if transcription is not None:
            obj(transcription, "transcription")
        turns = self.turns
        if "turn_detection" in inp:
            turns = None
            if inp["turn_detection"] is not None:
                given = obj(inp["turn_detection"], "turn_detection")
                if given.get("type", "server_vad") not in ("server_vad", "semantic_vad"):
                    raise ValueError("turn_detection.type: server_vad")
                turns = dict(self.turns or self.usual)  # "semantic_vad" is answered with what is really done: "server_vad"
                for name, low, high in (("threshold", 0.01, 0.99), ("prefix_padding_ms", 0, 5000), ("silence_duration_ms", 100, 10000)):
                    value = given.get(name, turns[name])
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                        raise ValueError("turn_detection.%s: %s to %s" % (name, low, high))
                    turns[name] = value if name == "threshold" else int(value)
                for name in ("create_response", "interrupt_response"):
                    value = given.get(name, turns[name])
                    if not isinstance(value, bool):
                        raise ValueError("turn_detection.%s: true or false" % name)
                    turns[name] = value
        if not turns or self.turns and turns["threshold"] != self.turns["threshold"]:
            self.detector = None
        if not turns:
            self.speaking, self.before = None, []
            self.pending = bytearray()
        self.instructions, self.modalities, self.transcription, self.turns = instructions, modalities, transcription, turns
        if session.get("tools"):
            say("a client offers tools: they are not used")
        self.send("session.updated", session=self.describe())

    @staticmethod
    def modalities_of(value):
        if value not in (["audio"], ["text"]):
            raise ValueError("output_modalities: [\"audio\"] or [\"text\"]")
        return value

    def create_item(self, given, previous):
        if not isinstance(given, dict) or given.get("type") != "message" or given.get("role") not in ("user", "assistant", "system"):
            raise ValueError("only items of type \"message\" with the role user, assistant or system")
        content, sound = [], None
        parts = given.get("content") if isinstance(given.get("content"), list) else []
        if len(parts) > MOST_PARTS:  # empty ones cost no characters, but RAM
            raise ValueError("a message has up to %d parts" % MOST_PARTS)
        for part in parts:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind in ("input_text", "output_text", "text") and isinstance(part.get("text"), str) and len(part["text"]) <= MOST_TEXT:
                content.append({"type": kind, "text": part["text"]})
            elif kind == "input_audio" and given["role"] == "user" and isinstance(part.get("audio"), str) and sound is None:
                sound = base64.b64decode(part["audio"], validate=True)
                if not 100 * BYTES_MS <= len(sound) <= MOST_AUDIO:
                    raise ValueError("input_audio: 100 ms to %d minutes" % (MOST_AUDIO // (RATE * 2 * 60)))
                content.insert(0, {"type": "input_audio", "transcript": None})
            else:
                raise ValueError("content of a message: input_text or output_text, or one input_audio of the user")
        if not content or sum(len(p.get("text", "")) for p in content) > MOST_TEXT:
            raise ValueError("a message needs content, up to %d characters of text" % MOST_TEXT)
        item_id = given.get("id") or new_id("item")
        if not isinstance(item_id, str) or len(item_id) > 64 or self.index(item_id) is not None:
            raise ValueError("item.id: a new id of up to 64 characters")
        if self.jobs.qsize() >= MOST_JOBS:
            raise ValueError("too much is waiting to be heard or answered")
        item = {"id": item_id, "object": "realtime.item", "type": "message", "status": "completed", "role": given["role"], "content": content}
        self.add(item, previous)
        if sound is not None:
            self.jobs.put((self.transcribe, item, sound))

    def event(self, ev):
        kind = ev.get("type")
        if kind == "input_audio_buffer.append":
            if not isinstance(ev.get("audio"), str):
                raise ValueError("\"audio\" is base64 of 16 bit PCM")
            self.append(base64.b64decode(ev["audio"], validate=True))
        elif kind == "input_audio_buffer.commit":
            self.commit(self.speaking)
        elif kind == "input_audio_buffer.clear":
            self.audio, self.pending, self.before, self.speaking = bytearray(), bytearray(), [], None
            self.send("input_audio_buffer.cleared")
        elif kind == "session.update":
            self.update(ev.get("session"))
        elif kind == "conversation.item.create":
            self.create_item(ev.get("item"), ev.get("previous_item_id"))
        elif kind == "response.create":
            r = ev.get("response") or {}
            if not isinstance(r, dict) or r.get("conversation", "auto") != "auto" or "input" in r:
                raise ValueError("only responses of the session's own conversation")
            instructions = r.get("instructions")
            if instructions is not None and (not isinstance(instructions, str) or len(instructions) > MOST_TEXT):
                raise ValueError("instructions: text of up to %d characters" % MOST_TEXT)
            modalities = self.modalities_of(r.get("output_modalities", self.modalities))
            with self.lock:
                if any(not r.stop.is_set() for r in self.responses):  # a cancelled one may still be closing
                    return self.error("an answer is under way already", "conversation_already_has_active_response", ev.get("event_id"))
                self.ask(Response(False, self.items[-1]["id"] if self.items else None, instructions, modalities))
        elif kind == "response.cancel":
            with self.lock:
                found = [r for r in self.responses if ev.get("response_id") in (None, r.id)]
                for r in found:
                    r.cancel("client_cancelled")
            if not found:
                self.error("no answer is under way", "response_cancel_not_active", ev.get("event_id"))
        elif kind in ("conversation.item.truncate", "conversation.item.delete", "conversation.item.retrieve"):
            with self.lock:
                at = self.index(ev.get("item_id"))
                if at is None:
                    raise ValueError("no such item")
                item = self.items[at]
                if kind == "conversation.item.retrieve":
                    return self.send("conversation.item.retrieved", item=item)
                if kind == "conversation.item.delete":
                    del self.items[at]
                    return self.send("conversation.item.deleted", item_id=item["id"])
                end = ev.get("audio_end_ms")
                if item["role"] != "assistant" or not isinstance(end, int) or end < 0:
                    raise ValueError("truncate takes an answer and \"audio_end_ms\"")
                self.cut[item["id"]] = end
                if item["content"] and item["content"][0]["type"] == "output_audio":  # else it is still being made, and cut when it is done
                    item["content"][0]["transcript"] = self.kept(item["id"])
                self.send("conversation.item.truncated", item_id=item["id"], content_index=0, audio_end_ms=end)
        else:
            self.error("this server does not know the event \"%s\"" % str(kind)[:80], "unknown_event", ev.get("event_id"))

    def run(self):
        worker = threading.Thread(target=self.work, daemon=True)
        worker.start()
        try:
            self.send("session.created", session=self.describe())
            while True:
                text = self.ws.receive()
                ev = None
                try:
                    ev = json.loads(text)
                    if not isinstance(ev, dict):
                        raise ValueError("an event is a JSON object")
                    self.event(ev)
                except (ValueError, TypeError, RecursionError) as e:
                    self.error(str(e)[:300], event=ev.get("event_id") if isinstance(ev, dict) else None)
        finally:
            with self.lock:
                for r in self.responses:
                    r.cancel("client_cancelled")
            self.jobs.put(None)

    def work(self):
        while job := self.jobs.get():
            try:
                job[0](*job[1:])
            except Exception as e:  # never the end of the thread: the session would go silent
                say("a step failed: %s: %s" % (type(e).__name__, e))
                self.error("a step failed; see the server's log", "server_error", kind="server_error")
                if isinstance(job[1], Response):
                    self.done(job[1])


class Answer:
    """one response from its first event to "response.done" """

    def __init__(self, session, response):
        self.session, self.response, self.send = session, response, session.send
        self.item = {"id": new_id("item"), "object": "realtime.item", "type": "message", "status": "in_progress", "role": "assistant", "content": []}
        self.where = {"response_id": response.id, "output_index": 0}
        self.here = dict(self.where, item_id=self.item["id"], content_index=0)
        self.aloud = "audio" in response.modalities
        self.mouth, self.text, self.sent, self.status, self.details = None, "", 0, "completed", None  # sent: bytes of sound
        self.began, self.first = time.monotonic(), None

    def describe(self, status, output):
        return {"object": "realtime.response", "id": self.response.id, "status": status, "status_details": self.details, "output": output,
                "conversation_id": self.session.conversation, "output_modalities": self.response.modalities, "max_output_tokens": 1000,
                "audio": {"output": {"format": FORMAT, "voice": self.mouth.name if self.mouth else None}}, "metadata": None}

    def part(self, text):
        return {"type": "audio", "transcript": text} if self.aloud else {"type": "text", "text": text}

    def run(self, messages):
        self.send("response.created", response=self.describe("in_progress", []))
        self.send("response.output_item.added", item=self.item, **self.where)
        self.session.add(self.item, self.response.after)
        self.send("response.content_part.added", part=self.part(""), **self.here)
        self.make(messages)
        self.finish()

    def make(self, messages):
        """the model writes, and each sentence is spoken as soon as it is whole"""
        response, house, rest = self.response, self.session.house, ""
        watched, response.hang = socket.socketpair()  # what the model's writer watches in place of the client's connection
        if response.stop.is_set():
            response.hang.close()
        try:
            self.mouth = house.mouth() if self.aloud else None
            for piece in house.engine.write(watched, messages, self.session.came):
                if response.stop.is_set():
                    break
                self.text, rest = self.text + piece, rest + piece
                self.send("response.output_audio_transcript.delta" if self.aloud else "response.output_text.delta", delta=piece, **self.here)
                whole, rest = voice.cut(rest)
                for sentence in whole:
                    self.read_aloud(sentence)
            self.read_aloud(rest)
        except Exception as e:  # the model or the voice fails: this answer is lost, the talk goes on
            say("no answer: %s: %s" % (type(e).__name__, e))
            self.status, self.details = "failed", {"type": "failed", "error": {"type": "server_error", "code": "server_error"}}
            self.session.error(str(e) if isinstance(e, front.NoAnswer) else "the answer failed; see the server's log", "server_error", kind="server_error")
        finally:
            response.hang.close()
            watched.close()
        if response.stop.is_set():
            self.status, self.details = "cancelled", {"type": "cancelled", "reason": response.reason}

    def read_aloud(self, sentence):
        words, stop = voice.spoken(sentence), self.response.stop
        if not (self.mouth and words) or stop.is_set():
            return
        sounds, begun = self.mouth.speak(words), False
        try:
            for sound in sounds:
                data = to_protocol(sound, self.mouth.rate)
                for at in range(0, len(data), PIECE):
                    if stop.is_set():
                        return
                    if not begun:
                        begun = True
                        with self.session.lock:
                            self.session.sentences.setdefault(self.item["id"], []).append((self.sent // BYTES_MS, sentence))
                    piece = data[at:at + PIECE]
                    self.first = self.first or time.monotonic() - self.began
                    self.send("response.output_audio.delta", delta=base64.b64encode(piece).decode(), **self.here)
                    self.sent += len(piece)
        finally:
            getattr(sounds, "close", lambda: None)()  # the voice is free again at once

    def finish(self):
        """what stays in the talk, and the closing events"""
        session, item = self.session, self.item
        with session.lock:
            text = self.text
            if self.aloud and (self.status != "completed" or item["id"] in session.cut):
                text = session.kept(item["id"])
            item["content"] = [{"type": "output_audio", "transcript": text} if self.aloud else {"type": "output_text", "text": text}]
            item["status"] = "completed" if self.status == "completed" else "incomplete"
            at = session.index(item["id"])
            previous = session.items[at - 1]["id"] if at else None
        if self.aloud:
            self.send("response.output_audio.done", **self.here)
            self.send("response.output_audio_transcript.done", transcript=text, **self.here)
        else:
            self.send("response.output_text.done", text=text, **self.here)
        self.send("response.content_part.done", part=self.part(text), **self.here)
        self.send("conversation.item.done", previous_item_id=previous, item=item)
        self.send("response.output_item.done", item=item, **self.where)
        session.done(self.response)  # before "response.done": the client may ask for the next one at once
        self.send("response.done", response=self.describe(self.status, [item]))
        say("an answer: %s, first sound after %.2f s, all after %.1f s, %d characters" % (self.status, self.first or 0, time.monotonic() - self.began, len(text)))


# ---- the server

class Handler(BaseHTTPRequestHandler):
    """/health and the WebSocket /v1/realtime. As the other servers without a key: programs on this PC, no web page of another site"""
    protocol_version = "HTTP/1.1"
    timeout = 60
    house, free, pause, detector = None, None, 0.5, Detector

    def log_message(self, *a):
        pass

    def do_GET(self):
        if front.shut(self, True):
            return
        path = urlsplit(self.path).path
        if path == "/health":
            body = b'{"status": "ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if path != "/v1/realtime":
            return front.refuse(self, 404, "not here: the WebSocket is /v1/realtime")
        h = self.headers
        key = h.get("Sec-WebSocket-Key", "").strip()
        if (h.get("Upgrade", "").lower() != "websocket" or "upgrade" not in h.get("Connection", "").lower()
                or h.get("Sec-WebSocket-Version") != "13" or len(key) != 24 or not key.isascii()):
            return front.refuse(self, 400, "this is a WebSocket (version 13)")
        if not self.free.acquire(blocking=False):
            return front.refuse(self, 503, "%d talks run already" % MOST_SESSIONS, "server_error")
        try:
            self.talk(key)
        finally:
            self.free.release()

    def talk(self, key):
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode())
        if "realtime" in [p.strip() for p in self.headers.get("Sec-WebSocket-Protocol", "").split(",")]:  # a browser wants one of its own back
            self.send_header("Sec-WebSocket-Protocol", "realtime")
        self.end_headers()
        self.close_connection = True
        self.connection.settimeout(None)  # a talk may be quiet for long; a client that is gone is noticed by the next line
        front.watch_peer(self.connection)
        ws = WebSocket(self.rfile, self.connection)
        say("a talk began")
        code = 1000
        try:
            Session(self.house, ws, front.forwarded(self.client_address[0], self.headers)["X-Forwarded-For"], self.detector, self.pause).run()
        except Closed as e:
            code = e.code
        except OSError:
            code = 1006
        if code != 1006:
            try:
                ws.send(8, struct.pack(">H", code))
            except OSError:
                pass
        say("a talk ended (%d)" % code)


def options(argv):
    ap = argparse.ArgumentParser(prog="bin/bun-engine duplex", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=ports.DUPLEX)
    ap.add_argument("--engine", default="http://127.0.0.1:%d/v1" % ports.ENGINE)
    ap.add_argument("--model")
    ap.add_argument("--stt", choices=("parakeet", "tinyasr"), default="parakeet")
    ap.add_argument("--language", default="de")
    ap.add_argument("--hear")
    ap.add_argument("--voice", "--tts", dest="voice", choices=("auto", "thorsten", "neutts", "neutts-mini", "voxtream3"), default="auto")
    ap.add_argument("--speaker")
    ap.add_argument("--reference")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--rest", type=float, default=10)
    ap.add_argument("--pause", type=float, default=0)
    ap.add_argument("--steady-talk", action=argparse.BooleanOptionalAction, default=True)
    ap.set_defaults(what="serve", turn="silence", bridge=False, sensitivity="normal")  # of "voice": not used here
    saved = [w for w in kept.words("serve") if w.split("=")[0] in ap._option_string_actions]  # the others are the page's own (--lan, --bridge, ...)
    a = ap.parse_args(saved + argv)
    if not 0 <= a.pause <= 10:
        ap.error("--pause: 0.1 to 10 seconds")
    return a


def serve(a):
    house = voice.open_house(a)
    handler = type("Handler", (Handler,), {"house": house, "free": threading.BoundedSemaphore(MOST_SESSIONS), "pause": max(a.pause or 0.5, 0.1)})
    try:
        server = voice.Server(("127.0.0.1", a.port), handler)  # this PC only, also with Q4_HOST
    except OSError as e:
        models.die("port %d: %s" % (a.port, e.strerror))
    say("duplex  : ws://127.0.0.1:%d/v1/realtime (hears and speaks on the processor; the model is at %s)" % (a.port, a.engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    argv = sys.argv[1:]
    if argv[:1] == ["serve"]:
        del argv[0]
    a = options(argv)
    models.in_venv(os.path.abspath(__file__))
    serve(a)


if __name__ == "__main__":
    main()
