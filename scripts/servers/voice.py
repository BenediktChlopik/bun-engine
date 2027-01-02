#!/usr/bin/env python3
"""Talk with the model that runs on this PC: microphone -> text -> model -> voice. Hearing and speaking run on the processor and take no memory of
the card, so they fit beside Qwen4 on a 6 GB card (issue #92). A page in the browser; "bin/bun-engine voice ...".

  voice setup             its own Python environment in runs/voice (about 250 MB)
  download voice          the ear (Parakeet, 25 languages, 488 MB) and the German voice (Thorsten, 67 MB), checked by SHA-256
  start voice             the page: http://127.0.0.1:8083. The microphone works there, on this PC
  voice measure           how long hearing and speaking take on this PC, and the RAM: runs/measure/voice.md

  Other parts, each chosen (issue #109, scripts/servers/voice_extras.py); give the same ones to "voice setup", "download voice" and "start voice":
  --stt tinyasr    hears with TinyASR: smaller, built here with Rust. --hear de,en: its languages (the answer's and English)
  --tts neutts-mini | voxtream3   speaks with NeuTTS Mini 1, or VoXtream3 (needs PyTorch; --reference FILE.wav: the voice it copies)
  --turn duplexturn   DuplexTurn-Nano says whether your sentence is finished, and whether a "mhm" over the answer is an interruption
  --bridge         a short phrase ("Einen Moment.") at once, while the model starts its answer
  --steady-talk    on. A talk beyond 40 pieces keeps 40 to 59 of them, the old ones leave 20 at a time, so that the model does not read it all again
                   at every turn. --no-steady-talk: the last 40

  voice save --tts neutts-mini ...   keeps settings (runs/voice/settings.json), also the page "Voice" of "bin/bun-engine web". What is saved is the
                  standard of every "voice" command from then on; what you type wins

  --engine URL     the model's address (http://127.0.0.1:8080/v1). A pool or "serve" that wants a key: VOICE_ENGINE_KEY in the environment
  --model NAME     for a pool with several models. Without: the first one it names
  --voice V        the same as --tts. thorsten, or neutts: the voices of "start speak" on this PC. auto (as it starts): neutts if it runs, else thorsten
  --language de    what it answers in, and what a lone "Ja" is taken for. Another language than German needs "start speak"
  --lan            for the phone, too: also https://THIS-PC:8443, with a key in the link. A browser gives the microphone only to HTTPS; the certificate
                   is made here (openssl), so the phone warns once
  --rest MINUTES   without a word for so long, the ear leaves the RAM (850 MB) and is back in seconds (10; 0: it stays)
  --threads N      processor threads of the ear (0: half of them, 4 at most)
  --speaker NAME   the voice of NeuTTS Mini 1 (German: jonas, lena, felix)
  --pause SECONDS  the silence that ends your turn on the page (0.8; with DuplexTurn 2). --sensitivity low|normal|high: how loud you have to speak

For other programs, as OpenAI has it: POST /v1/audio/transcriptions (a recording: WAV, FLAC, OGG, MP3), POST /v1/audio/speech ("pcm" or "wav").
Nothing leaves this PC, recordings are not kept, and what is said is not written into the log."""
import argparse
import base64
import http.client
import io
import json
import os
import re
import resource
import ssl
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import cli_voice as kept  # noqa: E402  the saved settings
import front  # noqa: E402  who may ask, and how a refusal looks
import ports  # noqa: E402  every standard port, in one place
import voice_extras as extras
import voice_models as models  # noqa: E402  the ear and the mouth

ROOT = models.ROOT
PAGE = ROOT + "/scripts/voice/"
PARTS = {"/": ("index.html", "text/html; charset=utf-8"), "/voice.js": ("voice.js", "text/javascript"), "/mic.js": ("mic.js", "text/javascript")}
MOST = 24 * 2**20    # bytes of one request
SECONDS = 1800       # the longest recording
LOUDER = {"low": 2.0, "normal": 1.0, "high": 0.6}  # how much louder than usual speech has to be, for the page
NAMES = {"de": "German", "en": "English", "fr": "French", "es": "Spanish", "it": "Italian", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese"}
TELL = ("You are a voice assistant. What you write is read aloud, and what the user says comes from speech recognition: a word can be wrong, so think of what was meant. "
        "Answer in %s, the way people talk: one to three short sentences. No lists, no headings, no code, no links, no emoji. If more is needed, say the main point and offer the rest.")


def say(*a):
    print(*a, flush=True)


# ---- the model's text, made ready for a voice

# a sentence ends here. Not after a number ("am 23. Januar") and not after one letter or a short form ("z. B.", "ca. 3")
END = re.compile(r"""(?:(?<![\s.(]\w)(?<!\d)(?<!\bca)(?<!\bbzw)(?<!\bDr)(?<!\bNr)(?<!\busw)\.|[!?…:]|[。！？])["'”“»)]*(?=\s)|\n+""")


def cut(text, least=12):
    """(the sentences that are complete, the rest)"""
    out, start = [], 0
    for m in END.finditer(text):
        if len(text[start:m.end()].strip()) >= least:
            out.append(text[start:m.end()])
            start = m.end()
    return out, text[start:]


def spoken(text):
    """what of a sentence is to be read aloud: without the marks of Markdown, addresses and emoji"""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^\s*(?:[-*•]|#{1,6}|>)\s+", "", text, flags=re.M)
    text = re.sub(r"[*_`#|~]+|[\u2190-\u2bff\ufe0f\U0001f000-\U0001faff]", "", text)
    text = " ".join(text.split())
    return text if any(c.isalnum() for c in text) else ""


# ---- the model behind it

class Engine:
    """the OpenAI address of a model on this PC"""

    def __init__(self, url, model=None):
        u = urlsplit(url)
        self.host, self.port, self.base, self.wanted = u.hostname, u.port or (443 if u.scheme == "https" else 80), u.path.rstrip("/"), model
        self.kind = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        key = os.environ.get("VOICE_ENGINE_KEY")
        self.headers = dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + key} if key else {}))

    def model(self):
        """its name; None: nobody answers"""
        c = self.kind(self.host, self.port, timeout=3)
        try:
            c.request("GET", self.base + "/models", headers=self.headers)
            r = c.getresponse()
            names = [m["id"] for m in json.loads(r.read())["data"] if not m.get("external")] if r.status == 200 else []
            return self.wanted or (names[0] if names else None)
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            return None
        finally:
            c.close()

    def write(self, connection, messages, came=None):
        """the pieces of its answer. Ends early if the browser hangs up: closing the connection then stops the engine. came: the addresses the browser
        came from (front.forwarded): a server behind keeps your sources and memory from another device"""
        name = self.model()
        if not name:
            raise front.NoAnswer("no model answers at port %d. Start one: bin/bun-engine start qwen" % self.port)
        c = self.kind(self.host, self.port, timeout=600)
        try:
            c.request("POST", self.base + "/chat/completions", json.dumps({"model": name, "messages": messages, "stream": True, "max_tokens": 1000,
                                                                          "chat_template_kwargs": {"enable_thinking": False}}), dict(self.headers, **{"X-Forwarded-For": came or "unknown"}))
            r = front.answer_for(connection, c)
            if r is None:
                return
            if r.status != 200:
                raise front.NoAnswer("the model refuses: %s" % r.read(400).decode(errors="replace"))
            while line := r.readline():
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                part = json.loads(line[5:])
                if part.get("error"):
                    raise front.NoAnswer("the model stopped: %s" % str(part["error"])[:300])
                text = ((part.get("choices") or [{}])[0].get("delta") or {}).get("content")
                if text:
                    yield text
                if front.gone(connection):
                    return
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise front.NoAnswer("the model does not answer: %s" % e) from e
        finally:
            c.close()


class NeuTTS:
    """the voices of "bun-engine speak", on its own port"""
    name, rate = "neutts", 24000

    def __init__(self, language):
        self.language = language

    @staticmethod
    def runs():
        c = http.client.HTTPConnection("127.0.0.1", ports.SPEAK, timeout=1)
        try:
            c.request("GET", "/health")
            return c.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            c.close()

    def speak(self, text):
        c = http.client.HTTPConnection("127.0.0.1", ports.SPEAK, timeout=60)
        try:
            c.request("POST", "/v1/audio/speech", json.dumps({"input": text[:4000], "language": self.language, "response_format": "pcm"}), {"Content-Type": "application/json"})
            r, odd = c.getresponse(), b""
            if r.status != 200:
                raise RuntimeError("speak refuses: %s" % r.read(300).decode(errors="replace"))
            while data := r.read1(65536):
                data = odd + data
                odd = data[len(data) // 2 * 2:]
                if len(data) > 1:
                    yield data[:len(data) // 2 * 2]
        finally:
            c.close()


class House:
    """what the server has: the ear, the voices, the model"""

    def __init__(self, a):
        self.language, self.which, self.engine = a.language, a.voice, Engine(a.engine, a.model)
        self.a, self.ear = a, ear(a, int(a.rest * 60))
        self.own, self.lock = None, threading.Lock()
        self.judge = extras.Turn(a.threads) if a.turn == "duplexturn" else None
        self.phrases, self.said = {}, 0  # the bridge phrases of each voice

    def listening(self):
        """what the page's microphone needs beside the usual: the turn detector, the pause, how loud speech has to be"""
        out = {"turn": "duplexturn"} if self.judge else {}
        if self.a.pause:
            out["pause"] = self.a.pause
        if self.a.sensitivity != "normal":
            out["louder"] = LOUDER[self.a.sensitivity]
        return out

    def mouth(self):
        if self.which == "neutts" or self.which == "auto" and NeuTTS.runs():
            return NeuTTS(self.language)
        with self.lock:
            if self.own is None:
                self.own = own_mouth(self.a)
        return self.own

    def bridge(self, mouth):
        """the next bridge phrase in this voice, or nothing"""
        with self.lock:
            if mouth.name not in self.phrases:
                self.phrases[mouth.name] = extras.bridge_sounds(mouth, self.language)
            ready = self.phrases[mouth.name]
            if not ready:
                return None
            self.said += 1
            return ready[self.said % len(ready)]

    def turn(self, connection, body, send, came=None):
        """one turn of the talk: what was heard, the answer's text, and its sound as it is made. send(dict) returns when the browser has it"""
        began, first = time.monotonic(), None
        heard = body.get("text")
        if heard is None:
            sound, rate = recording(body)
            heard = self.ear.hear(sound, rate)
        took = time.monotonic() - began
        send({"heard": heard, "seconds": round(took, 2)})
        if not heard:
            return
        mouth, text, rest, word = None if body.get("mute") is True else self.mouth(), "", "", None  # "mute": the answer as text only
        messages = [{"role": "system", "content": TELL % NAMES.get(self.language, self.language)}] + talk(body.get("talk"), self.a.steady_talk) + [{"role": "user", "content": heard}]

        if mouth and self.a.bridge and (phrase := self.bridge(mouth)):
            send({"sound": base64.b64encode(phrase).decode(), "rate": mouth.rate, "bridge": True})

        def read_aloud(sentence):
            nonlocal first
            if mouth and (words := spoken(sentence)):
                for sound in mouth.speak(words):
                    first = first or time.monotonic() - began
                    send({"sound": base64.b64encode(sound).decode(), "rate": mouth.rate})

        for piece in self.engine.write(connection, messages, came):
            word = word or time.monotonic() - began
            text, rest = text + piece, rest + piece
            send({"text": piece})
            whole, rest = cut(rest)
            for sentence in whole:
                read_aloud(sentence)
        read_aloud(rest)
        send({"done": True, "first_word": round(word or 0, 2), "first_sound": round(first or 0, 2)})
        say("a turn: heard in %.2f s, first word after %.2f s, first sound after %.2f s, all after %.1f s, %d characters, %s"
            % (took, word or 0, first or 0, time.monotonic() - began, len(text), mouth.name if mouth else "text only"))


def talk(messages, steady=False):
    """what was said before, from the page: the last 40 pieces. steady (--steady-talk, on unless --no-steady-talk): the last 40 to 59, the old ones leave 20 at a time:
    the engine keeps what it has read only as long as the start of the talk stays the same, and one piece less at every turn makes it read all of it again"""
    if messages is None:
        return []
    if not isinstance(messages, list) or not all(isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) for m in messages):
        raise ValueError("\"talk\" is a list of messages of user and assistant")
    return [{"role": m["role"], "content": m["content"]} for m in messages[max(0, (len(messages) - 40) // 20 * 20) if steady else -40:]]


def recording(body):
    """(sound, rate) of a turn: 16 bit samples, as the page sends them"""
    import numpy as np
    rate = body.get("rate")
    if not isinstance(body.get("sound"), str) or not isinstance(rate, int) or not 8000 <= rate <= 192000:
        raise ValueError("a turn has \"text\", or \"sound\" (16 bit, base64) and its \"rate\"")
    data = base64.b64decode(body["sound"], validate=True)
    return np.frombuffer(data[:len(data) // 2 * 2], "<i2").astype("float32") / 32768, rate


def form_file(kind, data):
    """the field "file" of a form (multipart/form-data)"""
    m = re.search(r'boundary="?([^";]+)', kind)
    for part in data.split(b"--" + m[1].encode()) if m else []:
        head, _, content = part.partition(b"\r\n\r\n")
        if re.search(rb'name="?file"?[;\r\n]', head + b"\r\n"):
            return content.removesuffix(b"\r\n")
    raise ValueError("send the recording as the field \"file\" of a form")


def ear(a, rest):
    if a.stt == "tinyasr":
        return extras.TinyEar(extras.heard_languages(a.language, a.hear), a.threads, rest)
    return models.Ear(a.language, a.threads, rest)


def own_mouth(a):
    """the voice that speaks in this server, or in a process of its own"""
    if a.voice == "neutts-mini":
        return extras.NeuTTSMini(a.language, a.speaker)
    if a.voice == "voxtream3":
        return extras.VoXtream(a.language, a.reference or extras.reference_file(), a.threads)
    return models.Mouth()


def missing(a):
    """the files the chosen parts still need"""
    thorsten = a.voice in ("auto", "thorsten", "neutts")
    gone = models.missing(a.stt == "parakeet", thorsten)
    if a.stt == "tinyasr":
        gone += extras.tiny_missing(extras.heard_languages(a.language, a.hear))
    if a.turn == "duplexturn":
        gone += extras.duplex_missing()
    if a.voice == "neutts-mini":
        gone += extras.neutts_missing()
    if a.voice == "voxtream3" and not os.path.isfile(a.reference or extras.reference_file()):
        gone.append(a.reference or extras.reference_file())
    return gone


def chosen(a):
    """the options that "voice setup" and "download voice" need again"""
    tts = a.voice if a.what == "serve" else a.tts  # "start voice" may name a voice that needs nothing fetched
    words = (["--stt", a.stt] if a.stt != "parakeet" else []) + (["--tts", tts] if tts in ("neutts-mini", "voxtream3") else []) + (["--turn", a.turn] if a.turn != "silence" else [])
    return (words + (["--language", a.language] if a.language != "de" else []) + (["--hear", a.hear] if a.hear else [])) if words else []


def prepare(a):
    """"voice setup" and "download voice" for the chosen parts"""
    if a.what == "setup":
        models.setup()
        extras.setup(a, models.VENV + "/bin/python")
        return say(" ".join(["ready: next bin/bun-engine download voice"] + chosen(a)))
    voxtream = a.tts == "voxtream3"  # its reference voice is Thorsten's
    models.download(a.stt == "parakeet", a.tts in (None, "thorsten") or voxtream)
    if chosen(a):
        models.in_venv(os.path.abspath(__file__))
        extras.download(a)
    say(" ".join(["next: bin/bun-engine start voice"] + chosen(a)))


# ---- the server

class Handler(BaseHTTPRequestHandler):
    """the page, /voice/state, /voice/turn and OpenAI's two addresses. key: asked for at the door for the network, empty on this PC"""
    timeout = 60
    house, key = None, ""

    def log_message(self, *a):
        pass

    def send(self, code, kind, data):
        self.send_response(code)
        for name, value in (("Content-Type", kind), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                            ("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def shut(self):
        """turned away: a page of another site on this PC's door; anybody without the key, and anybody from the internet, on the network's door"""
        if not self.key:
            return front.shut(self, True)
        import web
        if not web.at_home(self.client_address[0]):
            front.refuse(self, 403, "only from the home network")
        elif urlsplit(self.path).path not in PARTS and not front.key_name(self.headers, {self.key: "owner"}):
            front.refuse(self, 401, "the key is missing: use the link that \"bun-engine logs voice\" shows")
        else:
            return False
        return True

    def do_GET(self):
        path = urlsplit(self.path).path
        if self.shut():
            return
        if path in PARTS:
            with open(PAGE + PARTS[path][0], "rb") as f:
                return self.send(200, PARTS[path][1], f.read())
        if path == "/health":
            return self.send(200, "application/json", b'{"status": "ok"}')
        if path == "/voice/state":
            threading.Thread(target=self.house.ear.load, daemon=True).start()  # somebody is about to speak
            state = {"model": self.house.engine.model(), "voice": self.house.mouth().name, "language": self.house.language}
            return self.send(200, "application/json", json.dumps(dict(state, **self.house.listening())).encode())
        front.refuse(self, 404, "not here")

    def do_POST(self):
        path, kind, n = urlsplit(self.path).path, self.headers.get("Content-Type", ""), self.headers.get("Content-Length", "")
        if self.shut():
            return
        form = path == "/v1/audio/transcriptions"
        if path not in ("/voice/turn", "/voice/judge", "/v1/audio/speech", "/v1/audio/transcriptions"):
            return front.refuse(self, 404, "not here")
        if not n.isdigit() or int(n) > MOST or kind.split(";")[0].strip() != ("multipart/form-data" if form else "application/json"):
            return front.refuse(self, 400, "send %s, up to %d MB" % ("a form with the recording" if form else "JSON", MOST // 2**20))
        data = self.rfile.read(int(n))
        try:
            if form:
                return self.transcribe(*models.read_wav(io.BytesIO(form_file(kind, data))))
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ValueError("not a JSON object")
            {"/v1/audio/speech": self.speech, "/voice/judge": self.judge}.get(path, self.turn)(body)
        except ValueError as e:
            front.refuse(self, 400, str(e))
        except OSError:  # the browser hung up
            pass

    def transcribe(self, sound, rate):
        if len(sound) > SECONDS * rate:
            raise ValueError("longer than %d minutes" % (SECONDS // 60))
        began = time.monotonic()
        text = self.house.ear.hear(sound, rate)
        say("heard: %.1f s of sound in %.2f s" % (len(sound) / rate, time.monotonic() - began))
        self.send(200, "application/json", json.dumps({"text": text}).encode())

    def judge(self, body):
        """at a short pause: is the sentence finished, and is it only a "mhm" over the answer? (--turn duplexturn)"""
        if not self.house.judge:
            return front.refuse(self, 404, "not here")
        sound, rate = recording(body)
        played = () if body.get("agent") is None else recording({"sound": body["agent"], "rate": body.get("agent_rate")})
        self.send(200, "application/json", json.dumps(self.house.judge.judge(sound, rate, *played)).encode())

    def speech(self, body):
        text, fmt = body.get("input"), body.get("response_format") or "wav"
        if not isinstance(text, str) or not spoken(text) or len(text) > 4096 or fmt not in ("wav", "pcm"):
            raise ValueError("\"input\" is the text, up to 4096 characters; \"response_format\" is wav or pcm")
        mouth = self.house.mouth()
        whole, rest = cut(text)
        sound = b"".join(b for s in whole + [rest] if spoken(s) for b in mouth.speak(spoken(s)))
        if fmt == "wav":
            out = io.BytesIO()
            with wave.open(out, "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(mouth.rate)
                f.writeframes(sound)
            sound = out.getvalue()
        self.send(200, "audio/wav" if fmt == "wav" else "audio/pcm", sound)

    def turn(self, body):
        """the answer is a line of JSON for each thing that happens"""
        if not (body.get("text") is None or isinstance(body["text"], str) and body["text"].strip()):
            raise ValueError("\"text\" is empty")
        talk(body.get("talk"))
        if body.get("text") is None:
            recording(body)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(what):
            self.wfile.write(json.dumps(what).encode() + b"\n")
            self.wfile.flush()

        try:
            self.house.turn(self.connection, body, send, front.forwarded(self.client_address[0], self.headers)["X-Forwarded-For"])
        except front.NoAnswer as e:
            send({"error": str(e)})
        except RuntimeError as e:  # a voice that fails
            say("a turn failed: %s" % e)
            send({"error": str(e)})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # a browser that does not trust the certificate yet, or hung up: no traceback for that
        if not isinstance(sys.exc_info()[1], OSError):
            super().handle_error(request, client_address)


def certificate(folder):
    """(certificate, key) for the network's door, made once on this PC"""
    import web
    cert, key = folder + "/cert.pem", folder + "/cert.key"
    if not (os.path.isfile(cert) and os.path.isfile(key)):
        os.makedirs(folder, exist_ok=True)
        names = ",".join("DNS:" + n for n in sorted(web.NAMES | {"localhost"}))
        old = os.umask(0o077)
        try:
            subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "825", "-subj", "/CN=bun-engine voice",
                            "-addext", "subjectAltName=" + names, "-keyout", key, "-out", cert], check=True, capture_output=True, text=True)
        except FileNotFoundError:
            models.die("--lan needs the program openssl, for the certificate")
        except subprocess.CalledProcessError as e:
            models.die("openssl made no certificate: %s" % e.stderr[-400:])
        finally:
            os.umask(old)
    return cert, key


def network_door(house, port):
    import web
    import web_service
    folder = ROOT + "/runs/voice/lan"
    key = web.key_of(folder + "/page.key")
    door = Server(("0.0.0.0", port), type("Handler", (Handler,), {"house": house, "key": key}))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(*certificate(folder))
    door.socket = context.wrap_socket(door.socket, server_side=True, do_handshake_on_connect=False)  # each visitor's own thread shakes hands
    threading.Thread(target=door.serve_forever, daemon=True).start()
    for url in web_service.addresses(port):
        say("phone   : %s/#%s   (it warns once: the certificate is this PC's own)" % (url.replace("http://", "https://"), key))


def open_house(a):
    """the ear, the voice and the model of the chosen parts, loaded; also for "duplex" (duplex.py)"""
    if gone := missing(a):
        models.die("not here: %s. First: bin/bun-engine download voice %s" % (", ".join(gone), " ".join(chosen(a))))
    if a.language != "de" and a.voice == "thorsten":
        models.die("the voice \"thorsten\" speaks German. Other languages: bin/bun-engine start speak, then --voice neutts")
    if a.voice == "neutts-mini" and a.language not in extras.NEUTTS_LANGUAGES:
        models.die("NeuTTS Mini 1 speaks %s" % ", ".join(extras.NEUTTS_LANGUAGES))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # what is not downloaded is not fetched while it serves
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    house = House(a)
    mouth = house.mouth()       # a broken file shows now
    if a.bridge:
        house.bridge(mouth)     # the phrases are made before the first turn
    house.ear.load()
    return house


def serve(a):
    house = open_house(a)
    try:
        server = Server(("127.0.0.1", a.port), type("Handler", (Handler,), {"house": house}))  # this PC only, also with Q4_HOST
        if a.lan:
            network_door(house, a.lan_port)
    except OSError as e:
        models.die("port %d or %d: %s" % (a.port, a.lan_port, e.strerror))
    say("voice   : http://127.0.0.1:%d (hears and speaks on the processor; the model is at %s)" % (a.port, a.engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


# ---- measuring

TEXTS = ("Wie wird das Wetter morgen in Hamburg?", "Der Termin ist am dreiundzwanzigsten Januar um halb neun, vergiss das nicht.",
         "Erkläre mir bitte, wie eine Grafikkarte mit sechs Gigabyte Speicher ein so großes Modell laufen lassen kann.")


def measure(a):
    import numpy as np
    began = time.monotonic()
    a.language = "de"
    hears, mouth = ear(a, 0), own_mouth(a)
    hears.load()
    lines = ["# Hearing and speaking on this PC", "", "Ear %s, voice %s. Loaded in %.1f s; the ear has %d threads." % (a.stt, mouth.name, time.monotonic() - began, hears.threads), "",
             "| Sound (s) | To speak it (s) | To hear it (s) | Said | Heard |", "|---:|---:|---:|---|---|"]
    for text in TEXTS * a.repeat:
        start = time.monotonic()
        sound = np.frombuffer(b"".join(mouth.speak(text)), "<i2").astype("float32") / 32768
        middle = time.monotonic()
        heard = hears.hear(sound, mouth.rate)
        lines.append("| %.1f | %.2f | %.2f | %s | %s |" % (len(sound) / mouth.rate, middle - start, time.monotonic() - middle, text, heard))
    lines += ["", "Most memory of this process: %.0f MB. The card is not used." % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
              "The voice is a clear one without noise: a real microphone is harder. While a model writes, both are slower."]
    folder = os.environ.get("MEASURE_DIR", ROOT + "/runs/measure")
    os.makedirs(folder, exist_ok=True)
    with open(folder + "/voice.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    say("\n".join(lines) + "\n\nwritten to %s/voice.md" % folder)


def options(what):
    ap = argparse.ArgumentParser(prog="bin/bun-engine voice" + ("" if what == "serve" else " " + what), description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stt", choices=("parakeet", "tinyasr"), default="parakeet")
    ap.add_argument("--language", default="de")
    ap.add_argument("--hear", help="the languages TinyASR listens for, such as de,en")
    if what in ("serve", "measure"):
        ap.add_argument("--threads", type=int, default=0)
        ap.add_argument("--reference", help="VoXtream3: a recording of the voice it copies (only with the speaker's permission)")
        ap.add_argument("--speaker", help="the voice of NeuTTS Mini 1")
    if what == "measure":
        ap.add_argument("--repeat", type=int, default=1)
        ap.add_argument("--voice", "--tts", dest="voice", choices=("thorsten", "neutts-mini", "voxtream3"), default="thorsten")
    if what in ("setup", "download"):
        ap.add_argument("--tts", "--voice", dest="tts", choices=("thorsten", "neutts-mini", "voxtream3"))
    if what in ("serve", "setup", "download"):
        ap.add_argument("--turn", choices=("silence", "duplexturn"), default="silence")
    if what == "serve":
        ap.add_argument("--port", type=int, default=ports.VOICE)
        ap.add_argument("--engine", default="http://127.0.0.1:%d/v1" % ports.ENGINE)
        ap.add_argument("--model")
        ap.add_argument("--voice", "--tts", dest="voice", choices=("auto", "thorsten", "neutts", "neutts-mini", "voxtream3"), default="auto")
        ap.add_argument("--bridge", action=argparse.BooleanOptionalAction, default=False)
        ap.add_argument("--steady-talk", action=argparse.BooleanOptionalAction, default=True)
        ap.add_argument("--pause", type=float, default=0)
        ap.add_argument("--sensitivity", choices=tuple(LOUDER), default="normal")
        ap.add_argument("--rest", type=float, default=10)
        ap.add_argument("--lan", action=argparse.BooleanOptionalAction, default=False)
        ap.add_argument("--lan-port", type=int, default=ports.VOICE_LAN)
    return ap


def main():
    argv = sys.argv[1:]
    what = argv.pop(0) if argv and not argv[0].startswith("-") else "serve"
    if what not in ("serve", "setup", "download", "measure"):
        models.die("voice [setup | measure | save] [--engine URL] [--stt parakeet|tinyasr] [--tts auto|thorsten|neutts|neutts-mini|voxtream3] [--turn silence|duplexturn] [--bridge]")
    a = options(what).parse_args(kept.words(what) + argv)
    a.what = what
    if what in ("setup", "download"):
        return prepare(a)
    models.in_venv(os.path.abspath(__file__))
    return serve(a) if what == "serve" else measure(a)


if __name__ == "__main__":
    main()
