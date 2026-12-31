#!/usr/bin/env python3
"""scripts/servers/voice.py without its models: a stand-in for the ear, the mouth and the model behind it. Where sentences are cut, what is read aloud, a
turn over HTTP, hanging up, who is let in (this PC, and the network's door with key and https), refusals, and the download's checksum. The chosen parts of voice_extras.py (issue #109):
bridge phrases, the turn judge and the language of TinyASR's files, with stand-ins for TinyASR, NeuTTS Mini 1, VoXtream3 and DuplexTurn.
Whether the real ear understands a real microphone is not tested here. Needs numpy.

usage: python3 tests/checks/voice_check.py"""
import base64
import gzip
import hashlib
import http.client
import http.server
import io
import json
import os
import ssl
import sys
import tarfile
import tempfile
import threading
import time
import types
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import voice  # noqa: E402
import voice_extras as extras  # noqa: E402
import voice_models as models  # noqa: E402

failed = []


def check(what, ok, *more):
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "".join("\n     " + str(m)[:1500] for m in more)), flush=True)
    if not ok:
        failed.append(what)


ANSWER = "Das geht **gut**. Der Termin ist am 23. Januar, z. B. um neun. Siehe [hier](https://x.de/a)! Und noch"
seen, closed = [], threading.Event()


class Model(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        data = b'{"data": [{"id": "qwen4"}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.append(body)
        last = body["messages"][-1]["content"]
        self.send_response(500 if last == "broken" else 200)
        self.end_headers()
        if last == "broken":
            return
        try:
            for i in range(0, len(ANSWER), 7):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": ANSWER[i:i + 7]}}]}).encode() + b"\n\n")
            while last == "endless":
                self.wfile.write(b'data: {"choices": [{"delta": {"content": "Noch ein ganzer Satz. "}}]}\n\n')
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            closed.set()


class Ear:
    def load(self):
        pass

    def hear(self, sound, rate):
        return "Wie geht das?" if abs(sound).max() > 0.1 else ""


class Mouth:
    name, rate = "thorsten", 22050
    said = []

    def speak(self, text):
        self.said.append(text)
        yield b"\1\0" * 100


def text_checks():
    whole, rest = voice.cut(ANSWER)
    check("sentences: not cut after a number, a single letter or before the end", whole == ["Das geht **gut**.", " Der Termin ist am 23. Januar, z. B. um neun.", " Siehe [hier](https://x.de/a)!"] and rest == " Und noch", whole, rest)
    check("sentences: a dot at the very end waits for what follows", voice.cut("Das ist wohl Version 3.") == ([], "Das ist wohl Version 3."))
    check("read aloud: no Markdown, address or emoji", voice.spoken("## **Hallo** `du` 😀 https://x.de/y\n- [Welt](http://a.b)") == "Hallo du Welt", voice.spoken("## **Hallo** `du` 😀 https://x.de/y\n- [Welt](http://a.b)"))
    check("read aloud: nothing left is nothing", voice.spoken("--- ** 🎉") == "")


def ask(port, method, path, body=None, headers=None, tls=False):
    c = http.client.HTTPSConnection("127.0.0.1", port, timeout=20, context=ssl._create_unverified_context()) if tls else http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body), dict({"Content-Type": "application/json"}, **(headers or {})))
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def up(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]


def turns(port):
    import numpy as np
    loud = base64.b64encode((np.sin(np.arange(4800) / 5) * 9000).astype("<i2").tobytes()).decode()
    code, data = ask(port, "POST", "/voice/turn", {"sound": loud, "rate": 48000, "talk": [{"role": "user", "content": "Hallo"}, {"role": "assistant", "content": "Ja?"}]})
    lines = [json.loads(x) for x in data.splitlines()]
    check("a turn: what was heard, the text, the sound, the end", code == 200 and lines[0]["heard"] == "Wie geht das?" and "".join(x.get("text", "") for x in lines) == ANSWER
          and sum("sound" in x for x in lines) == 4 and lines[-1].get("done"), data)
    check("... read aloud sentence by sentence, without marks", Mouth.said == ["Das geht gut.", "Der Termin ist am 23. Januar, z. B. um neun.", "Siehe hier!", "Und noch"], Mouth.said)
    sent = seen[-1]
    check("... the model gets the talk so far, the way to speak, and does not think first", [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"] and "German" in sent["messages"][0]["content"]
          and sent["model"] == "qwen4" and sent["chat_template_kwargs"] == {"enable_thinking": False}, sent)
    many = len(seen)
    code, data = ask(port, "POST", "/voice/turn", {"sound": base64.b64encode(b"\0\0" * 4800).decode(), "rate": 48000})
    check("nobody spoke: the model is not asked", code == 200 and json.loads(data)["heard"] == "" and len(seen) == many, data)
    code, data = ask(port, "POST", "/voice/turn", {"text": "broken"})
    check("a model that refuses is said", code == 200 and b"refuses" in data, data)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request("POST", "/voice/turn", json.dumps({"text": "endless"}), {"Content-Type": "application/json"})
    r = c.getresponse()
    r.readline()
    r.close()
    c.close()
    check("hanging up stops the model", closed.wait(10))


def refusals(port):
    for what, body in (("no sound", {}), ("a rate of 1", {"sound": "AAAA", "rate": 1}), ("no base64", {"sound": "!", "rate": 16000}), ("a talk with a system message", {"text": "x", "talk": [{"role": "system", "content": "x"}]}),
                       ("empty text", {"text": " "}), ("a list", [])):
        code, data = ask(port, "POST", "/voice/turn", body)
        check("refused: " + what, code == 400 and b"error" in data, code, data)
    check("refused: a page of another site", ask(port, "POST", "/voice/turn", {"text": "x"}, {"Origin": "https://evil.example"})[0] == 403 and ask(port, "GET", "/voice/state", headers={"Host": "evil.example"})[0] == 403)
    check("refused: a form that a page elsewhere could send without asking", ask(port, "POST", "/voice/turn", {"text": "x"}, {"Content-Type": "text/plain"})[0] == 400)
    check("refused: a request that is too large", ask(port, "POST", "/voice/turn", b"", {"Content-Length": "99999999"})[0] == 400)


def openai(port):
    code, data = ask(port, "POST", "/v1/audio/speech", {"input": "Guten Morgen. Wie geht es?"})
    with wave.open(io.BytesIO(data)) as f:
        check("/v1/audio/speech: a WAV", code == 200 and f.getframerate() == 22050 and f.getnframes() == 200, f.getparams())
    form = b'--xx\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n--xx\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\nSOUND\r\n--xx--\r\n'
    check("/v1/audio/transcriptions: the recording is found in the form", voice.form_file("multipart/form-data; boundary=xx", form) == b"SOUND")
    try:
        voice.form_file("multipart/form-data", form)
        check("... a form without a boundary is refused", False)
    except ValueError:
        check("... a form without a boundary is refused", True)


class Judge:
    """stands in for DuplexTurn-Nano: a finished sentence if the sound ends quiet, a "mhm" if something was played"""

    def predict(self, user, played):
        done = float(abs(user[-160:]).max()) < 0.01
        return {"eou": [0.9, 0.05, 0.05] if done else [0.1, 0.8, 0.1], "bargein": [0.0, 1.0, 0.0] if played is not None else [1.0, 0.0, 0.0]}


class Lines:
    """stands in for NeuTTS Mini 1: the package "neutts" with a model that says two pieces"""
    def __init__(self, language, telemetry):
        self.sample_rate, self.asked = 24000, (language, telemetry)

    def infer_stream(self, text, speaker, language):
        self.said = (text, speaker, language)
        yield from ([0.5, -2.0], [0.0])


WORKER = """import struct, sys
def send(d=b""):
    sys.stdout.buffer.write(struct.pack("<I", len(d)) + d); sys.stdout.flush()
send()
for line in sys.stdin:
    for n in (1, 2, 3):
        send(line.encode()[:4] * n)
    send()
"""


def extra_checks(house, port):
    import numpy as np
    plain = ask(port, "POST", "/voice/judge", {"sound": "AAAA", "rate": 16000})
    check("without --turn duplexturn there is no judge", plain[0] == 404, plain)
    house.judge = extras.Turn(model=Judge())
    state = json.loads(ask(port, "GET", "/voice/state")[1])
    quiet = base64.b64encode(b"\0\0" * 4800).decode()
    loud = base64.b64encode((np.sin(np.arange(4800) / 5) * 9000).astype("<i2").tobytes()).decode()
    a = ask(port, "POST", "/voice/judge", {"sound": quiet, "rate": 48000})
    b = ask(port, "POST", "/voice/judge", {"sound": loud, "rate": 48000, "agent": loud, "agent_rate": 24000})
    check("the judge: finished, or a \"mhm\" over the answer; the page is told it has one", state.get("turn") == "duplexturn" and json.loads(a[1]) == {"complete": True, "backchannel": False}
          and json.loads(b[1]) == {"complete": False, "backchannel": True}, state, a, b)
    check("... and refuses nonsense", ask(port, "POST", "/voice/judge", {"sound": loud, "rate": 48000, "agent": 5, "agent_rate": 1})[0] == 400)
    house.judge, house.a.bridge = None, True
    lines = [json.loads(x) for x in ask(port, "POST", "/voice/turn", {"text": "Hallo"})[1].splitlines()]
    check("--bridge: a ready phrase comes before the model's first word, then the answer's sound", lines[1].get("bridge") and lines[1].get("sound") and "text" in lines[2]
          and sum("sound" in x for x in lines) == 5, lines[:3])
    many = len(Mouth.said)
    lines = [json.loads(x) for x in ask(port, "POST", "/voice/turn", {"text": "Hallo"})[1].splitlines()]
    check("... made once and kept, and not for an answer as text only", len(Mouth.said) == many + 4 and b'"sound"' not in ask(port, "POST", "/voice/turn", {"text": "x", "mute": True})[1])
    house.a.bridge = False


def part_checks(d):
    check("TinyASR: the model file of a language, and the languages it listens for", extras.tiny_file("de") == "fr-de.tzf" and extras.tiny_file("en") == "en-es-it-pt.tzf"
          and extras.heard_languages("de") == ["de", "en"] and extras.heard_languages("de", "de, fr") == ["de", "fr"]
          and extras.tiny_files(["de", "en"]) == ["fr-de.tzf", "en-es-it-pt.tzf", "silero_vad.onnx", "tinylid.bin"] and extras.tiny_files(["de", "fr"]) == ["fr-de.tzf", "silero_vad.onnx", "tinylid.bin"])
    import numpy as np
    tone, hush = (np.sin(np.arange(32000) / 5) * 0.3).astype("float32"), np.zeros(8000, "float32")
    parts = extras.stretches(np.concatenate([tone, hush, tone, hush, tone[:4000]]))
    check("... cut at pauses, so that each part's language is found; a short rest stays with the part before", len(parts) == 2 and 32000 < parts[0][1] < 40000 and parts[1] == (parts[0][1], 84000), parts)
    sys.modules["neutts"] = types.SimpleNamespace(NeuTTSMini=Lines)
    mouth = extras.NeuTTSMini("de")
    sound = b"".join(mouth.speak("Hallo"))
    check("NeuTTS Mini 1: German voice jonas, 16 bit, no telemetry", sound == b"\xff\x3f\x01\x80\0\0" and mouth.model.said == ("Hallo", "jonas", "de") and mouth.model.asked == ("de", False), sound, mouth.model.said)
    del sys.modules["neutts"]
    with open(d + "/worker.py", "w") as f:
        f.write(WORKER)
    vox = extras.VoXtream("de", "", command=[sys.executable, d + "/worker.py"])
    first = list(vox.speak("a"))
    half = vox.speak("b")
    next(half)
    half.close()  # the browser hung up in the middle of a sentence
    check("VoXtream3's process: sound in pieces, and a sentence cut off leaves nothing behind", [len(x) for x in first] == [4, 8, 12] and list(vox.speak("c")) == first, first)
    vox.worker.terminate()
    vox.worker.wait()
    a = voice.options("serve").parse_args(["--stt", "tinyasr", "--tts", "neutts-mini", "--turn", "duplexturn", "--bridge"])
    check("the selectors: --stt, --tts (the same as --voice), --turn, --bridge; the defaults stay", (a.stt, a.voice, a.turn, a.bridge) == ("tinyasr", "neutts-mini", "duplexturn", True)
          and voice.options("serve").parse_args([]).__dict__.items() >= {"stt": "parakeet", "voice": "auto", "turn": "silence", "bridge": False}.items(), a)
    a.what = "serve"
    check("... and the download that the start asks for has the same words", voice.chosen(a) == ["--stt", "tinyasr", "--tts", "neutts-mini", "--turn", "duplexturn"], voice.chosen(a))
    gone = voice.missing(a)
    check("... what they still need is named, not Parakeet or Thorsten", any("tinyasr" in f for f in gone) and any("duplexturn" in f for f in gone) and not any("parakeet" in f or "thorsten" in f for f in gone), gone)


def door(house, d):
    voice.ROOT = d
    port = voice.ports.VOICE_LAN + 20000
    try:
        voice.network_door(house, port)
    except SystemExit as e:
        return check("the network's door", "openssl" in str(e), e)  # not on this PC
    with open(d + "/runs/voice/lan/page.key") as f:
        key = f.read().strip()
    check("the network's door: https, the page without a key, everything else with it", ask(port, "GET", "/", tls=True)[0] == 200 and ask(port, "GET", "/voice/state", tls=True)[0] == 401
          and ask(port, "POST", "/voice/turn", {"text": "x"}, {"Authorization": "Bearer wrong"}, tls=True)[0] == 401 and ask(port, "GET", "/voice/state", headers={"Authorization": "Bearer " + key}, tls=True)[0] == 200)
    check("... the certificate's key is for the owner only", os.stat(d + "/runs/voice/lan/cert.key").st_mode & 0o077 == 0)


def files(d):
    models.MODELS, models.SOURCE = d + "/models", "file://%s/hub/" % d
    os.makedirs(d + "/hub")
    os.makedirs(d + "/models")
    with tarfile.open(d + "/hub/a.tar.bz2", "w:bz2") as tar:
        tar.addfile(tarfile.TarInfo("a/tokens.txt"))
    with gzip.open(d + "/hub/b.tzf.gz", "wb") as f:
        f.write(b"model")
    with open(d + "/hub/b.tzf.gz", "rb") as f:
        models.fetch("b.tzf.gz", "", hashlib.sha256(f.read()).hexdigest(), source="file://%s/hub/" % d, folder=d)
    with open(d + "/b.tzf", "rb") as f:
        check("download: a .gz is unpacked", f.read() == b"model" and not os.path.exists(d + "/b.tzf.gz.part"))
    with open(d + "/hub/a.tar.bz2", "rb") as f:
        good = hashlib.sha256(f.read()).hexdigest()
    models.fetch("a.tar.bz2", "", good)
    check("download: unpacked", os.listdir(d + "/models") == ["a"] and os.path.isfile(d + "/models/a/tokens.txt"), os.listdir(d + "/models"))
    try:
        models.fetch("a.tar.bz2", "", "0" * 64)
        check("download: a wrong checksum ends it", False)
    except SystemExit:
        check("download: a wrong checksum ends it, and what was there stays", sorted(os.listdir(d + "/models")) == ["a", "a.tar.bz2.wrong"])


def through_web(port):
    """the page "Voice" of "bun-engine web": /api/voice goes on to the voice server"""
    import web
    real, key = web.ports.VOICE, "k" * 20
    web.ports.VOICE = port
    try:
        page = up(http.server.ThreadingHTTPServer(("127.0.0.1", 0), web.handler(key)))
        said = len(Mouth.said)
        code, data = ask(page, "POST", "/api/voice", {"text": "Hallo", "mute": True}, {"X-Bun-Key": key})
        lines = [json.loads(x) for x in data.splitlines()]
        check("the web page: the answer as text only", code == 200 and "".join(x.get("text", "") for x in lines) == ANSWER and not any("sound" in x for x in lines)
              and lines[-1].get("done") and len(Mouth.said) == said, data)
        check("... not without the key", ask(page, "POST", "/api/voice", {"text": "x"}, {"X-Bun-Key": "wrong"})[0] == 401 and ask(page, "GET", "/api/voice")[0] == 401)
        web.ports.VOICE = 1
        check("... and it says when the voice server is not there", ask(page, "POST", "/api/voice", {"text": "x"}, {"X-Bun-Key": key})[0] == 503)
    finally:
        web.ports.VOICE = real


def main():
    try:
        import numpy  # noqa: F401
    except ImportError:
        return print("left out: numpy is not here")
    text_checks()
    engine = up(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model))
    voice.NeuTTS.runs = staticmethod(lambda: False)
    house = voice.House(types.SimpleNamespace(language="de", voice="auto", engine="http://127.0.0.1:%d/v1" % engine, model=None, threads=1, rest=0,
                                                stt="parakeet", hear=None, turn="silence", bridge=False, reference=None))
    house.ear, house.own = Ear(), Mouth()
    port = up(voice.Server(("127.0.0.1", 0), type("Handler", (voice.Handler,), {"house": house})))
    code, data = ask(port, "GET", "/")
    check("the page and its code are served", code == 200 and b"<title>" in data and all(ask(port, "GET", p)[0] == 200 for p in ("/voice.js", "/mic.js", "/health")))
    check("... and nothing else", ask(port, "GET", "/index.html")[0] == 404 and ask(port, "GET", "/../voice.js")[0] == 404)
    check("the state names the model and the voice", json.loads(ask(port, "GET", "/voice/state")[1]) == {"model": "qwen4", "voice": "thorsten", "language": "de"})
    turns(port)
    refusals(port)
    openai(port)
    through_web(port)
    extra_checks(house, port)
    with tempfile.TemporaryDirectory() as d:
        part_checks(d)
        door(house, d)
        files(d)


main()
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)
