#!/usr/bin/env python3
"""Text to speech with NeuTTS Mini 1 on the processor, as an OpenAI-compatible server on this PC; "bin/bun-engine speak ...".

  speak setup                      its own Python environment in runs/speak with neutts (about 125 MB)
  download neutts                  the model, about 80 MB (first: accept its terms on Hugging Face and log in there)
  download neutts-clone            to clone voices, about 50 MB more
  download neutts-japanese         the dictionary Japanese needs, 107 MB
  speak [--port 8082] [--language en] [--voice NAME] [--threads N]     the server
  speak measure [--repeat 3]       time to the first audio, speed and memory on this PC: runs/measure/speak.md

The server: POST /v1/audio/speech {"input": TEXT, "voice": NAME, "language": "de", "response_format": "mp3"|"wav"|"flac"|"opus"|"pcm"},
GET /v1/audio/voices, GET /health. "pcm" (16 bit, 24 kHz, one channel) is sent as it is made. It listens on 127.0.0.1 only, never
downloads anything and sends no usage report.

Cloned voices: a recording NAME.wav (NAME.de.wav: in German) and its exact words in NAME.txt (NAME.de.txt) in models/speak/voices.
Clone a voice only with the speaker's permission.
"""
import argparse
import array
import io
import json
import os
import re
import resource
import subprocess
import sys
import time
import warnings
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports  # noqa: E402  every standard port, in one place (scripts/tools/ports.py)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VENV = os.environ.get("SPEAK_VENV", ROOT + "/runs/speak/venv")
MODEL = os.environ.get("SPEAK_MODEL", ROOT + "/models/speak/neutts-mini-1")
VOICES = os.environ.get("SPEAK_VOICES", ROOT + "/models/speak/voices")

VERSION = "2.0.1"                                       # neutts on PyPI
REPO = "neuphonic/neutts-mini-1"
REVISION = "0d00c58515ae2063ef41a9781a64005a0bab6ed0"   # the model commit that neutts 2.0.1 names
MODEL_FILES = ("neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf")
ENCODER_FILE = "neutts-voice-encoder-q8_0.gguf"
DOWNLOADS = {"neutts": ("config.json",) + MODEL_FILES, "neutts-clone": (ENCODER_FILE,), "neutts-japanese": ("japanese/*",)}

RATE = 24000
MAX_INPUT = 4096  # characters, as OpenAI's limit
FORMATS = {"mp3": ("audio/mpeg", "MP3", None), "flac": ("audio/flac", "FLAC", None), "opus": ("audio/ogg", "OGG", "OPUS"),
           "wav": ("audio/wav", None, None), "pcm": ("audio/pcm", None, None)}
# one call of the model speaks at most 30 seconds, so longer text goes to it in pieces; a sentence ends at these
SENTENCE = re.compile(r".*?(?:[.!?…]+[\"'”’)\]]*(?=\s)|[。！？]+[」』”’）]*|\n+|$)\s*", re.S)


def say(*a):
    print(*a, flush=True)


def die(message):
    sys.exit("speak: " + message)


# ---- the environment and the files

def in_venv():
    """neutts is installed in an environment of its own: start again with its Python"""
    if os.environ.get("SPEAK_IN_VENV"):
        return
    python = VENV + "/bin/python"
    if not os.path.isfile(python):
        die("not set up yet: bin/bun-engine speak setup")
    sys.stdout.flush()
    os.execve(python, [python, os.path.abspath(__file__)] + sys.argv[1:], dict(os.environ, SPEAK_IN_VENV="1"))


def setup():
    python = VENV + "/bin/python"
    if not os.path.isfile(python):
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    subprocess.run([python, "-m", "pip", "install", "neutts==" + VERSION], check=True)
    say("ready: next bin/bun-engine download neutts")


def download(what):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        snapshot_download(REPO, revision=REVISION, allow_patterns=list(DOWNLOADS[what]), local_dir=MODEL)
    except HfHubHTTPError as e:
        if e.response is None or e.response.status_code not in (401, 403):
            raise
        die("Hugging Face refuses the download. Accept the terms at https://huggingface.co/%s with your own account, then log in once:\n"
            "  %s/bin/hf auth login     (a token with read access)" % (REPO, VENV))
    missing = [f for f in DOWNLOADS[what] if not f.endswith("*") and not os.path.isfile("%s/%s" % (MODEL, f))]
    if what == "neutts-japanese" and not os.path.isfile(MODEL + "/japanese/sys.dic"):
        missing = ["japanese/sys.dic"]
    if missing:
        die("not in %s after the download: %s" % (MODEL, ", ".join(missing)))
    say("downloaded into %s" % MODEL)


# ---- the model

def pieces(text, limit):
    """the text in pieces short enough for one call: whole sentences where they fit"""
    out, now = [], ""
    for sentence in SENTENCE.findall(text):
        while len(sentence) > limit:  # one sentence too long: at its last comma or space that still fits
            cut = max(sentence.rfind(c, 0, limit) for c in ",;:，、； \n")
            cut = cut + 1 if cut > 0 else limit
            out += [now, sentence[:cut]]
            now, sentence = "", sentence[cut:]
        if len(now) + len(sentence) > limit:
            out.append(now)
            now = ""
        now += sentence
    out.append(now)
    return [" ".join(p.split()) for p in out if any(c.isalnum() for c in p)]


def pcm16(samples):
    """floats from -1 to 1 as 16 bit, little-endian"""
    values = samples.tolist() if hasattr(samples, "tolist") else samples
    out = array.array("h", [32767 if x >= 1 else -32767 if x <= -1 else int(x * 32767) for x in values])
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def encode(pcm, fmt):
    out = io.BytesIO()
    if fmt == "wav":
        with wave.open(out, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(pcm)
    else:
        import soundfile  # comes with neutts

        _, kind, subtype = FORMATS[fmt]
        with soundfile.SoundFile(out, "w", samplerate=RATE, channels=1, format=kind, subtype=subtype) as f:
            f.buffer_write(pcm, dtype="int16")
    return out.getvalue()


class Speaker:
    """the model and its voices"""

    def __init__(self, language, voice=None, threads=0):
        missing = [f for f in MODEL_FILES if not os.path.isfile("%s/%s" % (MODEL, f))]
        if missing:
            die("no model in %s (%s): bin/bun-engine download neutts" % (MODEL, ", ".join(missing)))
        os.environ["NEUTTS_TELEMETRY"] = "0"  # no usage report
        os.environ["HF_HUB_OFFLINE"] = "1"    # the server downloads nothing
        warnings.simplefilter("always")       # "the audio stopped at the 30 s limit" belongs in the log every time
        import neutts
        from neutts import neutts_mini

        try:
            self.tts = neutts.NeuTTSMini(MODEL, language=language, n_threads=threads, neural_engine="off", telemetry=False)
        except (OSError, RuntimeError, ValueError) as e:
            die("the model did not load: %s" % e)
        self.language = language
        built_in = getattr(neutts_mini, "_VOICES", {})
        self.voices = {n: (built_in.get(n, {}).get("language"), False) for n in self.tts.SPEAKERS}  # name -> (language, cloned)
        self.add_cloned()
        if voice and voice not in self.voices:
            die("no voice \"%s\"; there are: %s" % (voice, ", ".join(self.voices)))
        self.voice = voice

    def add_cloned(self):
        if not os.path.isdir(VOICES):
            return
        for file in sorted(os.listdir(VOICES)):
            if not file.lower().endswith(".wav"):
                continue
            stem = file[:-4]
            name, dot, language = stem.rpartition(".")
            if not dot or not re.fullmatch(r"[a-z]{2}(-[A-Z]{2})?", language):
                name, language = stem, self.language
            try:
                with open("%s/%s.txt" % (VOICES, stem), encoding="utf-8") as f:
                    words = f.read().strip()
                self.tts.add_voice(name, "%s/%s" % (VOICES, file), words, language=language)
            except (OSError, ValueError, RuntimeError) as e:
                say("voice %s is left out: %s" % (file, e))
                if not os.path.isfile(MODEL + "/" + ENCODER_FILE):
                    say("to clone voices: bin/bun-engine download neutts-clone")
                continue
            self.voices[name] = (language, True)

    def request(self, body):
        """(pieces of the text, voice or None, language, format) of a request's JSON, or ValueError"""
        if not isinstance(body, dict):
            raise ValueError("the body is not a JSON object")
        text, voice, language = body.get("input"), body.get("voice"), body.get("language")
        fmt = body.get("response_format") or "mp3"
        if not isinstance(text, str) or len(text) > MAX_INPUT:
            raise ValueError("\"input\" is the text, up to %d characters" % MAX_INPUT)
        if isinstance(voice, dict):
            voice = voice.get("id")
        if voice in (None, "", "default", "alloy"):  # "alloy": what OpenAI clients send when nobody chose
            voice = self.voice
        if voice is not None and (not isinstance(voice, str) or voice not in self.voices):
            raise ValueError("no voice \"%s\"; there are: %s" % (voice, ", ".join(self.voices)))
        if language is not None and not isinstance(language, str):
            raise ValueError("\"language\" is a code such as \"de\"")
        if not isinstance(fmt, str) or fmt not in FORMATS:
            raise ValueError("\"response_format\" is one of " + ", ".join(FORMATS))
        if body.get("speed") not in (None, 1, 1.0) or body.get("stream_format") not in (None, "audio"):
            raise ValueError("\"speed\" and \"stream_format\": \"sse\" are not supported")
        language = language or (self.voices[voice][0] if voice else None) or self.language
        parts = pieces(text, 120 if language[:2].lower() in ("ja", "ko", "zh") else 300)
        if not parts:
            raise ValueError("\"input\" has nothing to speak")
        return parts, voice, language, fmt

    def chunks(self, parts, voice, language):
        """the audio as it is made, 16 bit"""
        for part in parts:
            stream = self.tts.infer_stream(part, voice, language)
            try:
                for chunk in stream:
                    if len(chunk):
                        yield pcm16(chunk)
            finally:
                stream.close()


# ---- the server

def handler(speaker):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60  # a client that stops reading is dropped, or it would hold the model

        def log_message(self, *a):
            pass

        def send(self, code, kind, data):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def answer(self, code, value):
            self.send(code, "application/json", json.dumps(value).encode())

        def refuse(self, code, text):
            self.close_connection = True  # an unread body must not be taken for the next request
            self.answer(code, {"error": {"message": text, "type": "invalid_request_error" if code < 500 else "server_error"}})

        def local(self):
            """the name the client used has to be this PC: a foreign name that resolves to 127.0.0.1 is turned away"""
            try:
                return urlsplit("//" + self.headers.get("Host", "")).hostname in ("127.0.0.1", "localhost", "::1")
            except ValueError:
                return False

        def do_GET(self):
            if not self.local():
                return self.refuse(403, "use http://127.0.0.1")
            path = urlsplit(self.path).path
            if path == "/health":
                return self.answer(200, {"status": "ok"})
            if path == "/v1/models":
                return self.answer(200, {"object": "list", "data": [{"id": "neutts-mini-1", "object": "model"}]})
            if path == "/v1/audio/voices":
                return self.answer(200, {"voices": [{"id": n, "language": lang, "cloned": cloned} for n, (lang, cloned) in speaker.voices.items()]})
            self.refuse(404, "not here")

        def do_POST(self):
            if not self.local():
                return self.refuse(403, "use http://127.0.0.1")
            n = self.headers.get("Content-Length", "")
            if urlsplit(self.path).path != "/v1/audio/speech":
                return self.refuse(404, "not here")
            # JSON only: a web page elsewhere cannot send that to this PC without asking first, and nothing here says yes
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json" or not n.isdigit() or int(n) > 65536:
                return self.refuse(400, "send JSON with Content-Type: application/json")
            began = time.time()
            try:
                parts, voice, language, fmt = speaker.request(json.loads(self.rfile.read(int(n))))
                chunks = speaker.chunks(parts, voice, language)
                audio = next(chunks, b"")  # what is wrong with a request shows before the first audio
            except (ValueError, FileNotFoundError) as e:
                return self.refuse(400, str(e))
            except Exception as e:
                say("speech failed: %s: %s" % (type(e).__name__, e))
                return self.refuse(500, str(e))
            if not audio:
                return self.refuse(500, "the model made no audio")
            first, size = time.time() - began, len(audio)
            try:
                if fmt == "pcm":
                    self.send_response(200)
                    self.send_header("Content-Type", FORMATS[fmt][0])
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while audio:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(audio), audio))
                        audio = next(chunks, b"")
                        size += len(audio)
                    self.wfile.write(b"0\r\n\r\n")
                else:
                    pcm = audio + b"".join(chunks)
                    size = len(pcm)
                    self.send(200, FORMATS[fmt][0], encode(pcm, fmt))
            except Exception as e:  # the client is gone, or the model failed behind the first audio
                self.close_connection = True  # without the last chunk the client sees that it is cut short
                say("speech cut short: %s: %s" % (type(e).__name__, e))
                return
            finally:
                chunks.close()
            # the text itself stays out of the log
            say("speech: %d characters, %s, %s: %.1f s of audio in %.1f s, the first after %.2f s"
                % (sum(map(len, parts)), voice or "default voice", language, size / 2 / RATE, time.time() - began, first))

    return Handler


def serve(a):
    class Server(ThreadingHTTPServer):
        daemon_threads = True

    speaker = Speaker(a.language, a.voice, a.threads)
    speaker.tts.warmup()  # a broken file shows now, and the first request does not pay for the first voice
    try:
        server = Server(("127.0.0.1", a.port), handler(speaker))  # this PC only, also with Q4_HOST
    except OSError as e:
        die("port %d: %s" % (a.port, e.strerror))
    cloned = [n for n, (_, c) in speaker.voices.items() if c]
    say("speech on http://127.0.0.1:%d/v1/audio/speech (CPU)" % a.port)
    say("voices: " + ", ".join(speaker.voices))
    if cloned:
        say("cloned: %s. Clone a voice only with the speaker's permission." % ", ".join(cloned))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


# ---- measuring

TEXTS = (("de", "jonas", "Die Sonne ging langsam über den Bergen auf, und im Tal begann ein neuer Tag. "
                        "Niemand ahnte, wie viel sich bis zum Abend ändern würde."),
         ("en", "amelia", "The sun rose slowly over the mountains, and a new day began in the valley. "
                         "Nobody guessed how much would change before the evening."))


def measure(a):
    began = time.time()
    speaker = Speaker(a.language, threads=a.threads)
    speaker.tts.warmup()
    lines = ["# NeuTTS Mini 1 on this PC", "", "Loaded in %.1f s; %s threads." % (time.time() - began, a.threads or "automatic"), "",
             "| Language | Run | First audio (s) | Audio (s) | Time (s) | Times real time |", "|---|---:|---:|---:|---:|---:|"]
    for language, voice, text in TEXTS:
        for run in range(1, a.repeat + 1):
            start, first, size = time.time(), None, 0
            for chunk in speaker.chunks(pieces(text, 300), voice, language):
                first = first if first is not None else time.time() - start
                size += len(chunk)
            took, seconds = time.time() - start, size / 2 / RATE
            lines.append("| %s | %d | %.2f | %.1f | %.2f | %.1f |" % (language, run, first or 0, seconds, took, seconds / took if took else 0))
    lines += ["", "Most memory of this process: %.0f MB." % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
              "Threads and other programs running change these numbers."]
    folder = os.environ.get("MEASURE_DIR", ROOT + "/runs/measure")
    os.makedirs(folder, exist_ok=True)
    with open(folder + "/speak.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    say("\n".join(lines))
    say("\nwritten to %s/speak.md" % folder)


def main():
    argv = sys.argv[1:]
    what = argv.pop(0) if argv and not argv[0].startswith("-") else "serve"
    if what not in ("serve", "setup", "download", "measure"):
        die("speak [setup | measure] [--port N] [--language de] [--voice NAME] [--threads N]")
    ap = argparse.ArgumentParser(prog="bin/bun-engine speak" + ("" if what == "serve" else " " + what))
    if what == "download":
        ap.add_argument("what", choices=sorted(DOWNLOADS))
    if what in ("serve", "measure"):
        ap.add_argument("--language", default="en", help="of text without a voice and without \"language\" (de, en, fr, es, ...)")
        ap.add_argument("--threads", type=int, default=0, help="processor threads (0: neutts picks)")
    if what == "serve":
        ap.add_argument("--port", type=int, default=ports.SPEAK)
        ap.add_argument("--voice", help="for requests that name none")
    if what == "measure":
        ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args(argv)
    if what == "setup":
        return setup()
    in_venv()
    if what == "download":
        return download(a.what)
    return serve(a) if what == "serve" else measure(a)


if __name__ == "__main__":
    main()
