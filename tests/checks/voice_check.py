#!/usr/bin/env python3
"""scripts/servers/voice.py without its models: a stand-in for the ear, the mouth and the model behind it. Where sentences are cut, what is read aloud, a
turn over HTTP, hanging up, who is let in (this PC, and the network's door with key and https), refusals, and the download's checksum. The chosen parts of voice_extras.py (issue #109):
bridge phrases, the turn judge and the language of TinyASR's files, with stand-ins for TinyASR, NeuTTS Mini 1, VoXtream3 and DuplexTurn. The settings
of the web page "Voice" (cli_voice.py): kept, taken by "voice", refused, which parts are here, and what the page may run.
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
import subprocess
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
import cli_voice as kept  # noqa: E402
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


def history_checks():
    """a long talk: with --steady-talk (the usual) its start stays the same over many turns, so the engine does not read it again"""
    said = [{"role": ("user", "assistant")[i % 2], "content": str(i)} for i in range(200)]
    check("--no-steady-talk: the model gets the last 40 pieces", all(voice.talk(said[:n]) == said[:n][-40:] for n in range(0, 201, 2)) and not voice.options("serve").parse_args(["--no-steady-talk"]).steady_talk)
    kept_of = [voice.talk(said[:n], True) for n in range(0, 201, 2)]
    check("--steady-talk is on unless turned off; a short talk goes on whole", voice.options("serve").parse_args([]).steady_talk and kept_of[20] == said[:40])
    check("a long one keeps at least the last 40 pieces and under 60", all(k == said[2 * i - len(k):2 * i] and min(2 * i, 40) <= len(k) < 60 for i, k in enumerate(kept_of)))
    moved = sum(bool(a) and a[0] != b[0] for a, b in zip(kept_of, kept_of[1:]))
    check("... its start moves every tenth turn, not every turn, and is always the user's", moved == 8 and all(k[0]["role"] == "user" for k in kept_of[1:]), moved)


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
    other = extras.NeuTTSMini("de", "lena")
    list(other.speak("Hallo"))
    check("... or the voice that was chosen", other.model.said == ("Hallo", "lena", "de"), other.model.said)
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
          and voice.options("serve").parse_args([]).__dict__.items() >= {"stt": "parakeet", "voice": "auto", "turn": "silence", "bridge": False, "steady_talk": True}.items(), a)
    a.what = "serve"
    check("... and the download that the start asks for has the same words", voice.chosen(a) == ["--stt", "tinyasr", "--tts", "neutts-mini", "--turn", "duplexturn"], voice.chosen(a))
    gone = voice.missing(a)
    check("... what they still need is named, not Parakeet or Thorsten", any("tinyasr" in f for f in gone) and any("duplexturn" in f for f in gone) and not any("parakeet" in f or "thorsten" in f for f in gone), gone)


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


def refused(changes):
    try:
        kept.save(changes)
        return ""
    except ValueError as e:
        return str(e)


def settings_checks(d):
    kept.FILE = d + "/kept/settings.json"
    check("nothing saved: \"voice\" takes nothing over, the page starts with NeuTTS Mini 1", kept.words("serve") == [] and kept.saved() == {} and kept.settings()["tts"] == "neutts-mini")
    kept.save({"pause": "1.2", "sensitivity": "high", "lan": "on", "speaker": "lena"})
    a = voice.options("serve").parse_args(kept.words("serve"))
    check("saved settings are what \"start voice\" takes", (a.voice, a.pause, a.sensitivity, a.lan, a.bridge, a.speaker, a.stt) == ("neutts-mini", 1.2, "high", True, False, "lena", "parakeet"), a)
    a = voice.options("serve").parse_args(kept.words("serve") + ["--tts", "thorsten", "--no-lan"])
    check("... and what is typed wins", (a.voice, a.lan) == ("thorsten", False), a)
    usual = voice.options("serve").parse_args(kept.words("serve")).steady_talk and "--steady-talk" not in kept.words("serve")
    kept.save({"steady-talk": "off"})
    off = kept.words("serve")
    check("long talks: on as usual, \"off\" is kept, and what is typed wins", usual and "--no-steady-talk" in off and not voice.options("serve").parse_args(off).steady_talk
          and voice.options("serve").parse_args(off + ["--steady-talk"]).steady_talk, off)
    kept.save({"steady-talk": "on"})
    for what in ("setup", "download", "measure"):
        voice.options(what).parse_args(kept.words(what))
    check("... \"get voice\" fetches Thorsten first, as the way back without a login", kept.steps() == [["voice", "setup"], ["download", "voice", "--tts", "thorsten"], ["download", "voice"]], kept.steps())
    with open(kept.FILE) as f:
        before = f.read()
    for why, changes in (("Thorsten in English", {"tts": "thorsten", "language": "en"}), ("an unknown language of NeuTTS", {"language": "pl"}),
                         ("a model address on the internet", {"engine": "http://8.8.8.8/v1"}), ("... by name", {"engine": "https://example.com/v1"}),
                         ("... as a number", {"engine": "http://134744072/v1"}), ("a password in the address", {"engine": "http://me:x@127.0.0.1/v1"}),
                         ("an option as a value", {"speaker": "--lan"}), ("a recording that is not there", {"tts": "voxtream3", "reference": d + "/no.wav"})):
        check("refused: " + why, refused(changes))
    with open(kept.FILE) as f:
        check("... and nothing of it is kept", f.read() == before)
    check("an address of this PC or the home network is taken", all(kept.home_address(u) for u in ("http://127.0.0.1:8080/v1", "http://localhost:8000/v1", "http://192.168.1.5/v1", "http://gaming.local:8000/v1")))
    with open(kept.FILE, "w") as f:
        json.dump({"tts": "thorsten", "rest": "many", "other": "x"}, f)
    check("a value that does not fit is left out", kept.saved() == {"tts": "thorsten"}, kept.saved())
    with open(kept.FILE, "w") as f:
        f.write("not JSON")
    check("... and a broken file is as none", kept.saved() == {})
    os.remove(kept.FILE)
    main_checks()


def main_checks():
    """voice.main() itself puts the saved words before what is typed"""
    got, real, argv = [], voice.prepare, sys.argv
    voice.prepare = got.append
    try:
        kept.save({"stt": "tinyasr", "tts": "auto", "language": "en"})
        sys.argv = ["voice.py", "download", "--language", "fr"]
        voice.main()
    finally:
        voice.prepare, sys.argv = real, argv
    check("\"download voice\" takes what is saved, typed words win", got and (got[0].stt, got[0].tts, got[0].language) == ("tinyasr", None, "fr"), got)
    os.remove(kept.FILE)


def parts_checks(d):
    saved_places = models.VENV, models.MODELS, os.environ.get("HF_HUB_CACHE")
    models.VENV, models.MODELS, os.environ["HF_HUB_CACHE"] = d + "/venv", d + "/ears", d + "/hub-cache"
    try:
        here = lambda: {p["id"]: p["ready"] for p in kept.parts(kept.settings())}
        check("status of each part: nothing is here", here() == {"program": False, "ear": False, "voice": False} and not kept.installed(), here())
        for name in ("sherpa_onnx-2.0.4", "numpy-2.1", "soundfile-0.13", "neutts-2.1.0"):
            os.makedirs("%s/lib/python3.13/site-packages/%s.dist-info" % (models.VENV, name))
        touch(models.VENV + "/bin/python")
        for name in (models.EAR + "/encoder.int8.weights", models.EAR + "/tokens.txt", models.DETECTOR):
            touch(models.MODELS + "/" + name)
        check("... program and Parakeet, the voice not yet", here() == {"program": True, "ear": True, "voice": False}, here())
        for name in ("neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf"):
            touch(d + "/hub-cache/models--neuphonic--neutts-mini-1/snapshots/abc/" + name)
        check("... NeuTTS Mini 1 in Hugging Face's cache: all is here", all(here().values()) and kept.info()["ready"], here())
        check("... Thorsten needs no NeuTTS", kept.voice_part(dict(kept.settings(), tts="thorsten"))["ready"] is False and not extras.neutts_missing())
        kept.save({"turn": "duplexturn"})
        check("... a turn detector is a part of its own", here()["turn"] is False and kept.installed() is False, here())
        os.utime(kept.FILE, (2e9, 2e9))
        check("saved after the start: a restart is due", kept.info(started=1e9)["restart"] and not kept.info()["restart"])
        os.remove(kept.FILE)
    finally:
        models.VENV, models.MODELS = saved_places[0], saved_places[1]
        os.environ.pop("HF_HUB_CACHE")
        if saved_places[2] is not None:
            os.environ["HF_HUB_CACHE"] = saved_places[2]


def page_checks(d):
    """what the web page gets and may run: the tool's own table, and "voice save" with every field"""
    import web
    env = dict(os.environ, VOICE_SETTINGS=d + "/tool.json", BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=d + "/pools.json")
    tool = lambda *w: subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *w], env=env, capture_output=True, text=True, timeout=60)
    spec = json.loads(tool("help", "--json").stdout)
    values = {f["id"]: f["default"] for f in spec["voice"]["fields"]}
    args, reads, why = web.command({"command": ["voice", "save"], "options": dict(values, language="en")}, spec)
    check("the web page may save every setting of its form", not why and not reads and args[:2] == ["voice", "save"] and len(args) == 2 + len(values), why, args)
    r = tool(*args)
    state = json.loads(tool("status", "--json").stdout)
    check("\"voice save\" keeps them, and \"status --json\" tells them with each part", r.returncode == 0 and state["voice"]["settings"]["language"] == "en" and state["voice"]["saved"]
          and [p["id"] for p in state["voice"]["parts"]] == ["program", "ear", "voice"], r.stdout + r.stderr, state.get("voice"))
    r = tool("voice", "save", "--tts=thorsten")
    check("... a refusal is one plain line", r.returncode != 0 and "speaks German only" in r.stderr and "Traceback" not in r.stderr, r.stderr)


def listening_checks(house, port):
    house.a.pause, house.a.sensitivity = 1.2, "high"
    state = json.loads(ask(port, "GET", "/voice/state")[1])
    check("the page's microphone learns the pause and how loud speech has to be", state.get("pause") == 1.2 and state.get("louder") == 0.6, state)
    house.a.pause, house.a.sensitivity = 0, "normal"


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


def seen_by_voice():
    """(port, list) of a server in the voice server's place: the addresses that each request says it came from"""
    came = []

    class Seen(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            came.append(self.headers.get("X-Forwarded-For"))
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        do_POST = do_GET

    return up(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Seen)), came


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
        web.ports.VOICE, came = seen_by_voice()
        ask(page, "GET", "/api/voice", headers={"X-Bun-Key": key})
        ask(page, "POST", "/api/voice", {"text": "x"}, {"X-Bun-Key": key, "X-Forwarded-For": "192.168.1.9"})
        check("... the voice server learns which device asks (web --lan: another device is not this PC)", came == ["127.0.0.1", "192.168.1.9, 127.0.0.1"], came)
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
    history_checks()
    engine = up(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model))
    voice.NeuTTS.runs = staticmethod(lambda: False)
    house = voice.House(types.SimpleNamespace(language="de", voice="auto", engine="http://127.0.0.1:%d/v1" % engine, model=None, threads=1, rest=0,
                                                stt="parakeet", hear=None, turn="silence", bridge=False, steady_talk=True, reference=None,
                                                speaker=None, pause=0, sensitivity="normal"))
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
    listening_checks(house, port)
    with tempfile.TemporaryDirectory() as d:
        settings_checks(d)
        parts_checks(d)
        page_checks(d)
        part_checks(d)
        door(house, d)
        files(d)


main()
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)
