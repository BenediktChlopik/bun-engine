"""The page "Voice" of the web page and what stands behind it: what can be set (FIELDS), the file that keeps it, and which parts of the voice stack
are on this PC. "bin/bun-engine voice" takes what is saved here as its standard (scripts/servers/voice.py); what is typed wins. "voice save" writes it.
Needs nothing installed."""
import glob
import ipaddress
import json
import os
import re
from urllib.parse import urlsplit

import voice_extras as extras
import voice_models as models

FILE = os.environ.get("VOICE_SETTINGS") or models.ROOT + "/runs/voice/settings.json"
TERMS = "https://huggingface.co/neuphonic/neutts-mini-1"  # accepted by the user, on Hugging Face, with their own account
LANGUAGES = (("de", "German"), ("en", "English"), ("fr", "French"), ("es", "Spanish"), ("it", "Italian"), ("pt", "Portuguese"),
             ("nl", "Dutch"), ("pl", "Polish"), ("ko", "Korean"), ("zh", "Chinese"), ("ja", "Japanese"))
OFF_ON = (("off", "Off"), ("on", "On"))


def field(name, label, default="", choices=(), hint="", form="", note="", rare=False, only=None):
    """one setting; its name is the option of "voice save" and of "voice". choices: [(value, words)], else a text that fits `form` ("": the usual);
    rare: behind "More"; only: (name, value) of the setting that it belongs to"""
    return {"id": name, "label": label, "default": default, "choices": [list(c) for c in choices], "hint": hint, "form": form, "note": note,
            "rare": rare, "only": list(only) if only else None}


FIELDS = [
    field("tts", "Voice that speaks", "neutts-mini", (("neutts-mini", "NeuTTS Mini 1 (new, login once)"), ("thorsten", "Thorsten (German, no login)"),
                                                     ("auto", "Thorsten, or \"speak\" if that runs"), ("voxtream3", "VoXtream3 (needs PyTorch, not for commercial use)"))),
    field("language", "Language of the answers", "de", LANGUAGES),
    field("speaker", "Which NeuTTS voice", hint="jonas, lena, felix", form=r"[a-z]{1,30}", note="Empty: the usual one of the language.", only=("tts", "neutts-mini")),
    field("pause", "Silence that ends your turn (seconds)", hint="0.8", form=r"0\.[3-9]\d?|[1-4](\.\d\d?)?", note="On the live page. Empty: 0.8, with DuplexTurn 2."),
    field("sensitivity", "Microphone", "normal", (("low", "Loud voice only (noisy room)"), ("normal", "Normal"), ("high", "Also a quiet voice")), note="On the live page."),
    field("bridge", "Say \"One moment\" while the model starts", "off", OFF_ON),
    field("turn", "Who says that you are done", "silence", (("silence", "A pause"), ("duplexturn", "DuplexTurn-Nano (never tried with its model)"))),
    field("stt", "Speech recognition", "parakeet", (("parakeet", "Parakeet (25 languages)"), ("tinyasr", "TinyASR (smaller; built here, needs git and Rust)"))),
    field("hear", "TinyASR listens for", hint="de,en", form=r"[a-z]{2,3}(,[a-z]{2,3}){0,5}", only=("stt", "tinyasr")),
    field("lan", "Also for the phone (home network, https, with a key)", "off", OFF_ON),
    field("rest", "Unload the recognition after (minutes of silence)", hint="10", form=r"\d{1,4}", note="0: it stays in the RAM.", rare=True),
    field("steady-talk", "Long talks: forget the oldest 20 pieces at a time", "on", OFF_ON, rare=True,
          note="On: the model gets 40 to 59 pieces and reads the talk anew only now and then. Off: the last 40, read anew at every turn."),
    field("threads", "Processor threads of the recognition", hint="automatic", form=r"\d{1,2}", rare=True),
    field("engine", "Address of the chat model", hint="http://127.0.0.1:8080/v1", note="This PC or your home network. A key for it: VOICE_ENGINE_KEY.", rare=True),
    field("model", "Model name (for a cluster with several)", hint="the first one", form=r"[\w./:-]{1,100}", rare=True),
    field("reference", "VoXtream3: recording of the voice it copies (.wav on this PC)", note="Only with the speaker's permission.", rare=True, only=("tts", "voxtream3")),
]
BY_NAME = {f["id"]: f for f in FIELDS}
# which settings each word of "voice" takes (scripts/servers/voice.py)
TAKES = {"serve": tuple(BY_NAME), "setup": ("stt", "language", "hear", "turn", "tts"), "download": ("stt", "language", "hear", "turn", "tts"),
         "measure": ("stt", "language", "hear", "threads", "reference", "tts", "speaker")}


def home_address(text):
    """an http address of this PC or of the home network, without a password in it: what is said goes there"""
    u = urlsplit(text)
    try:
        u.port  # noqa: B018  a port that is no number raises here
    except ValueError:
        return False
    host = u.hostname or ""
    if u.scheme not in ("http", "https") or u.username or u.password or u.query or re.search(r"\s", text):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return bool(re.fullmatch(r"[a-z][a-z0-9-]*(\.local|\.lan|\.home\.arpa|\.fritz\.box)?", host))  # localhost and names of the home network
    return ip.is_private or ip.is_loopback or ip in ipaddress.ip_network("100.64.0.0/10")


def fits(f, value):
    """is this a value of the field at all?"""
    if f["choices"]:
        return value in [c[0] for c in f["choices"]]
    if value == "":
        return True
    if f["id"] == "engine":
        return home_address(value)
    if f["id"] == "reference":
        return value.lower().endswith(".wav") and value.isprintable()
    return bool(re.fullmatch(f["form"], value))


def saved():
    """{name: value} of the file, {} without one. A value that no longer fits is left out"""
    try:
        with open(FILE, encoding="utf-8") as f:
            got = json.load(f)
        return {k: v for k, v in got.items() if k in BY_NAME and isinstance(v, str) and fits(BY_NAME[k], v)}
    except (OSError, ValueError, AttributeError):
        return {}


def settings():
    return dict({f["id"]: f["default"] for f in FIELDS}, **saved())


def wrong(values):
    """why these settings do not go together, "" if they do"""
    for name, value in values.items():
        if not fits(BY_NAME[name], value):
            return "%s: \"%s\" is not possible" % (BY_NAME[name]["label"], value[:60])
    tts, language = values["tts"], values["language"]
    if tts == "thorsten" and language != "de":
        return "the voice Thorsten speaks German only. Pick NeuTTS Mini 1 for this language"
    if tts == "neutts-mini" and language not in extras.NEUTTS_LANGUAGES:
        return "NeuTTS Mini 1 speaks %s" % ", ".join(extras.NEUTTS_LANGUAGES)
    if tts == "voxtream3" and values["reference"] and not os.path.isfile(values["reference"]):
        return "no such recording on this PC: " + values["reference"]
    if values["stt"] == "tinyasr":
        try:
            for one in extras.heard_languages(language, values["hear"]):
                extras.tiny_file(one)
        except ValueError as e:
            return str(e)
    return ""


def save(changes):
    """writes all settings, with these changes; ValueError: nothing is written"""
    values = dict(settings(), **{k: v.strip() for k, v in changes.items()})
    if why := wrong(values):
        raise ValueError(why)
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE + ".new", "w", encoding="utf-8") as f:
        json.dump(values, f, indent=1)
    os.replace(FILE + ".new", FILE)


def words(what):
    """the saved settings as options of "voice WHAT"; they stand before what is typed, so that typed words win"""
    out = []
    for name, value in saved().items():
        if name not in TAKES[what] or value == "" or name in ("bridge", "lan") and value != "on" or name == "steady-talk" and value == "on":
            continue  # on/off: only what differs from the usual becomes a word
        if name == "tts" and value == "auto" and what != "serve":
            continue  # "download" and "measure" know no "auto"
        out.append("--" + name if name in ("bridge", "lan") else "--no-" + name if name == "steady-talk" else "--%s=%s" % (name, value))
    return out


# ---- what is on this PC

def package(name, venv=None):
    """is the Python package installed in the environment of the voice?"""
    return bool(glob.glob("%s/lib/python*/site-packages/%s-*.dist-info" % (glob.escape(venv or models.VENV), name)))


def part(name, label, ready, note=""):
    return {"id": name, "label": label, "ready": bool(ready), "note": note}


def voice_part(values):
    tts = values["tts"]
    if tts == "neutts-mini":
        return part("voice", "Voice: NeuTTS Mini 1", package("neutts") and not extras.neutts_missing(), "about 80 MB, on the processor")
    if tts == "voxtream3":
        ready = os.path.isfile(extras.VOXTREAM_VENV + "/bin/python") and package("voxtream", extras.VOXTREAM_VENV) and os.path.isfile(values["reference"] or extras.reference_file())
        return part("voice", "Voice: VoXtream3", ready, "with PyTorch, some GB")
    return part("voice", "Voice: Thorsten", package("piper_tts") and not models.missing(False, True), "67 MB, German, on the processor")


def parts(values):
    """every part that these settings need, and whether it is here"""
    program = os.path.isfile(models.VENV + "/bin/python") and all(package(p) for p in ("sherpa_onnx", "numpy", "soundfile"))
    out = [part("program", "Program", program, "its own Python packages in runs/voice")]
    if values["stt"] == "tinyasr":
        out.append(part("ear", "Hearing: TinyASR", not extras.tiny_missing(extras.heard_languages(values["language"], values["hear"])), "built on this PC"))
    else:
        out.append(part("ear", "Hearing: Parakeet", not models.missing(True, False), "488 MB, on the processor"))
    out.append(voice_part(values))
    if values["turn"] == "duplexturn":
        out.append(part("turn", "Turn detector: DuplexTurn-Nano", package("duplexturn") and not extras.duplex_missing(), "21 MB"))
    return out


def installed():
    """for "get" and "status": can "start voice" run? Without saved settings: the standard of the command line, Parakeet and Thorsten"""
    if saved():
        return all(p["ready"] for p in parts(settings()))
    return os.path.isdir(os.environ.get("VOICE_MODELS", models.MODELS) + "/" + models.EAR)


def steps():
    """the words of this tool that "get voice" runs. With NeuTTS, Thorsten comes first: he needs no login and stays as the way back"""
    fallback = [["download", "voice", "--tts", "thorsten"]] if saved().get("tts") == "neutts-mini" else []
    return [["voice", "setup"]] + fallback + [["download", "voice"]]


def info(started=None):
    """for "status --json". started: since when the voice server runs; restart: something was saved after that"""
    values, have = settings(), saved()
    got = parts(values)
    changed = bool(started and have and os.path.getmtime(FILE) > started)
    return {"settings": values, "saved": bool(have), "parts": got, "ready": all(p["ready"] for p in got), "restart": changed}


def table():
    """for "help --json": what the page builds its form from"""
    return {"fields": FIELDS, "terms": TERMS}
