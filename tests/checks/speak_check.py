#!/usr/bin/env python3
"""scripts/servers/speak.py without neutts, its model or a network.

Stand-ins take the places of neutts, soundfile and huggingface_hub, and a small script that of the environment's Python. They follow the
interface of neutts 2.0.1; whether the real model speaks is not tested here.
"""
import io
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
sys.dont_write_bytecode = True
import speak  # noqa: E402

LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

LOG = """
import json, os
def log(*a):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps(a) + "\\n")
"""
FAKES = {
    "fakelog.py": LOG,
    "neutts/__init__.py": "from .neutts_mini import NeuTTSMini\n",
    "neutts/neutts_mini.py": """
import os
from fakelog import log
_VOICES = {"amelia": {"language": "en"}, "jonas": {"language": "de"}}

class NeuTTSMini:
    SPEAKERS = tuple(_VOICES)

    def __init__(self, backbone_repo, language="en", n_threads=0, neural_engine="background", telemetry=None):
        log("open", backbone_repo, language, n_threads, neural_engine, telemetry, os.environ.get("NEUTTS_TELEMETRY"),
            os.environ.get("HF_HUB_OFFLINE"))

    def add_voice(self, name, audio, transcript, language=None):
        log("add_voice", name, os.path.basename(audio), transcript, language)

    def warmup(self):
        log("warmup")

    def infer_stream(self, text, speaker=None, language=None):
        if language == "xx":
            raise ValueError("Unsupported language 'xx'.")
        log("speak", text, speaker, language)
        return (chunk for chunk in ([0.5] * 2400, [], [-2.0] * 2400))
""",
    "soundfile.py": """
class SoundFile:
    def __init__(self, out, mode, samplerate, channels, format, subtype=None):
        self.out, self.kind = out, "%s %s %d %d" % (format, subtype, samplerate, channels)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def buffer_write(self, data, dtype):
        self.out.write(("%s %s %d" % (self.kind, dtype, len(data))).encode())
""",
    "huggingface_hub/__init__.py": """
import os
from fakelog import log
from .errors import HfHubHTTPError

def snapshot_download(repo, revision, allow_patterns, local_dir):
    log("download", repo, revision, allow_patterns, local_dir)
    if os.environ.get("FAKE_REFUSE"):
        raise HfHubHTTPError(401)
    for name in allow_patterns:
        path = os.path.join(local_dir, name.replace("*", "sys.dic"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
""",
    "huggingface_hub/errors.py": """
class HfHubHTTPError(Exception):
    def __init__(self, status):
        self.response = type("Response", (), {"status_code": status})
""",
}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ok = True

    def check(name, cond, got=""):
        nonlocal ok
        print("[%s] %s%s" % ("PASS" if cond else "FAIL", name, "" if cond else ": " + str(got)))
        ok &= bool(cond)

    text = "Version 3.5 ist da. Gut so!\nZweite Zeile ohne Punkt"
    check("pieces: short text stays one call", speak.pieces(text, 300) == [" ".join(text.split())], speak.pieces(text, 300))
    check("pieces: cut at sentence ends, not inside 3.5", speak.pieces(text, 30) == ["Version 3.5 ist da. Gut so!", "Zweite Zeile ohne Punkt"],
          speak.pieces(text, 30))
    long = speak.pieces("Ein Satz, " * 100, 120)
    check("pieces: a long sentence at its commas, nothing lost", max(map(len, long)) <= 120 and " ".join(long).split() == ("Ein Satz, " * 100).split(), long)
    check("pieces: a word without end, and Chinese", speak.pieces("a" * 700, 300) == ["a" * 300, "a" * 300, "a" * 100]
          and speak.pieces("你好。再见。", 4) == ["你好。", "再见。"], speak.pieces("你好。再见。", 4))
    check("pieces: nothing to speak", speak.pieces(" ... !\n--", 300) == [], speak.pieces(" ... !\n--", 300))

    with tempfile.TemporaryDirectory() as d:
        for name, code in FAKES.items():
            os.makedirs(os.path.dirname("%s/fake/%s" % (d, name)), exist_ok=True)
            with open("%s/fake/%s" % (d, name), "w") as f:
                f.write(code)
        os.makedirs(d + "/venv/bin")
        with open(d + "/venv/bin/python", "w") as f:
            f.write('#!/bin/sh\nPYTHONPATH=%s PYTHONDONTWRITEBYTECODE=1 exec %s "$@"\n' % (shlex.quote(d + "/fake"), shlex.quote(sys.executable)))
        os.chmod(d + "/venv/bin/python", 0o755)
        env = {k: v for k, v in os.environ.items() if k not in ("SPEAK_IN_VENV", "HF_HUB_OFFLINE", "NEUTTS_TELEMETRY")}
        env = {k: v for k, v in env.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}  # never the token of whoever runs this
        env.update(HF_TOKEN_PATH=d + "/token", SPEAK_VENV=d + "/venv", SPEAK_MODEL=d + "/model", SPEAK_VOICES=d + "/voices", FAKE_LOG=d + "/log", MEASURE_DIR=d + "/measure",
                   BUN_ENGINE_STATE=d + "/state", PYTHONDONTWRITEBYTECODE="1", CARDS="0")

        def tool(*args, **more):
            return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *args], env=dict(env, **more), capture_output=True, text=True, timeout=60)

        def calls(kind):
            try:
                with open(d + "/log") as f:
                    return [x[1:] for x in map(json.loads, f) if x[0] == kind]
            except OSError:
                return []

        def out(r):
            return r.stdout + r.stderr

        r = tool("speak", SPEAK_VENV=d + "/none")
        check("without the environment: says to set it up", r.returncode != 0 and "speak setup" in r.stderr, out(r))
        r = tool("speak")
        check("without the model: says to download it", r.returncode != 0 and "download neutts" in r.stderr and not calls("open"), out(r))
        r = tool("download", "neutts", FAKE_REFUSE="1")
        check("terms not accepted: says where, and how to log in", r.returncode != 0 and "huggingface.co/neuphonic/neutts-mini-1" in r.stderr
              and "bin/bun-engine hf login" in r.stderr, out(r))
        r = tool("download", "neutts")
        got = calls("download")[-1] if calls("download") else []
        check("download: the pinned commit, two model files and config.json", r.returncode == 0 and got == [
            speak.REPO, speak.REVISION, ["config.json", "neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf"], d + "/model"], (got, out(r)))
        r, r2 = tool("download", "neutts-clone"), tool("download", "neutts-japanese")
        check("download: cloning and Japanese on their own", r.returncode == 0 and r2.returncode == 0 and os.path.isfile(d + "/model/japanese/sys.dic")
              and [c[2] for c in calls("download")[-2:]] == [[speak.ENCODER_FILE], ["japanese/*"]], out(r) + out(r2))
        check("download: an unknown name is refused", tool("download", "neutts-x").returncode != 0)

        os.makedirs(d + "/voices")
        for name, data in (("bene.de.wav", ""), ("bene.de.txt", "Hallo, das bin ich.\n"), ("stumm.wav", "")):
            with open(d + "/voices/" + name, "w") as f:
                f.write(data)

        port = free_port()
        url = "http://127.0.0.1:%d" % port
        with open(d + "/server.log", "w") as log:
            server = subprocess.Popen([sys.executable, ROOT + "/bin/bun-engine", "speak", "--port", str(port), "--threads", "2"], env=env,
                                      stdout=log, stderr=log, start_new_session=True)

        def ask(body, path="/v1/audio/speech", **headers):
            data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
            req = urllib.request.Request(url + path, data, dict({"Content-Type": "application/json"}, **headers))
            try:
                with LOCAL.open(req, timeout=20) as r:
                    return r.status, r.headers, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.headers, e.read()

        def said():
            return calls("speak")[-1]

        try:
            end = time.time() + 30
            while True:
                try:
                    status = ask(None, "/health")[0]
                    break
                except OSError:
                    if time.time() > end or server.poll() is not None:
                        with open(d + "/server.log") as f:
                            raise SystemExit("[FAIL] the server did not start:\n" + f.read())
                    time.sleep(0.1)
            check("ready, on this PC, with no usage report and offline", status == 200 and calls("open") == [
                [d + "/model", "en", 2, "off", False, "0", "1"]] and calls("warmup"), calls("open"))
            voices = json.loads(ask(None, "/v1/audio/voices")[2])["voices"]
            check("voices: the built-in ones and the recording with its words", [(v["id"], v["language"], v["cloned"]) for v in voices] == [
                ("amelia", "en", False), ("jonas", "de", False), ("bene", "de", True)]
                and calls("add_voice") == [["bene", "bene.de.wav", "Hallo, das bin ich.", "de"]], voices)
            with open(d + "/server.log") as f:
                started = f.read()
            check("a recording without words is left out, and permission is asked for", "stumm.wav is left out" in started and "permission" in started, started)

            status, headers, data = ask({"input": "Guten Morgen.", "voice": "jonas", "response_format": "wav"})
            with wave.open(io.BytesIO(data)) as w:
                shape = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes())
                first = w.readframes(1)
            check("wav: 24 kHz, 16 bit, one channel", status == 200 and headers["Content-Type"] == "audio/wav" and shape == (24000, 1, 2, 4800)
                  and first == (16383).to_bytes(2, "little", signed=True), (status, shape, first))
            check("the voice's language is the text's", said() == ["Guten Morgen.", "jonas", "de"], said())
            status, headers, data = ask({"input": "Hello there.", "response_format": "pcm"})
            check("pcm: sent in chunks, too loud is cut off", status == 200 and headers["Transfer-Encoding"] == "chunked" and len(data) == 9600
                  and data[-2:] == (-32767).to_bytes(2, "little", signed=True), (status, len(data)))
            check("no voice: the server's language", said() == ["Hello there.", None, "en"], said())
            status, headers, data = ask({"input": "Hallo.", "voice": "alloy", "language": "de"})
            check("mp3 by default, and \"alloy\" means no choice", status == 200 and headers["Content-Type"] == "audio/mpeg"
                  and data == b"MP3 None 24000 1 int16 9600" and said() == ["Hallo.", None, "de"], (status, data, said()))
            status, headers, data = ask({"input": "Hallo.", "voice": "bene", "response_format": "opus"})
            check("a cloned voice, as opus", status == 200 and data == b"OGG OPUS 24000 1 int16 9600" and said() == ["Hallo.", "bene", "de"], (status, data))
            before = len(calls("speak"))
            status, _, data = ask({"input": "Das ist ein Satz. " * 40, "response_format": "pcm", "voice": "jonas"})
            parts = [c[0] for c in calls("speak")[before:]]
            check("long text: several calls, their audio in one answer", status == 200 and len(parts) == 3 and len(data) == 3 * 9600
                  and max(map(len, parts)) <= 300 and " ".join(parts) == ("Das ist ein Satz. " * 40).strip(), (len(data), parts))

            before = len(calls("speak"))
            bad = [b"{", b"[1]", {"input": ""}, {"input": "..."}, {"input": "x" * 4097}, {"input": "a", "voice": "nobody"},
                   {"input": "a", "response_format": "aac"}, {"input": "a", "speed": 2}, {"input": "a", "language": "xx"}]
            got = [ask(b) for b in bad]
            check("bad requests: 400 with the reason", all(s == 400 and json.loads(x)["error"]["message"] for s, _, x in got)
                  and len(calls("speak")) == before, [(s, x) for s, _, x in got])
            check("JSON only, so another web page cannot make it talk", ask({"input": "a"}, **{"Content-Type": "text/plain"})[0] == 400)
            check("another name for this PC is turned away", ask({"input": "a"}, Host="example.com")[0] == 403
                  and ask(None, "/v1/audio/voices", Host="example.com")[0] == 403 and ask(None, "/nothing")[0] == 404)
            with open(d + "/server.log") as f:
                log = f.read()
            check("the log has times, not the text", "the first after" in log and "Guten Morgen" not in log and "Traceback" not in log, log)
        finally:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()

        r = tool("speak", "measure", "--repeat", "2")
        report = open(d + "/measure/speak.md").read() if r.returncode == 0 else ""
        check("measure: both languages, twice, with the memory", r.returncode == 0 and report.count("\n| de |") == 2 and report.count("\n| en |") == 2
              and "Most memory" in report, out(r))

        def engine(*args):
            return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *args], env=env, capture_output=True, text=True, timeout=120)

        port = free_port()
        try:
            r = engine("start", "speak", "--port", str(port), "--language", "de")
            check("bun-engine start speak", r.returncode == 0 and "ready   : http://127.0.0.1:%d/v1/audio/speech" % port in r.stdout
                  and calls("open")[-1][1] == "de", out(r))
            r = engine("status")
            check("bun-engine status shows it", r.returncode == 0 and "speak" in r.stdout and "/v1/audio/speech" in r.stdout, out(r))
        finally:
            r = engine("stop", "speak")
        check("bun-engine stop speak", r.returncode == 0 and "stopped" in r.stdout, out(r))
    print("[%s] speak" % ("PASS" if ok else "FAIL"))
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
