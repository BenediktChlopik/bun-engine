"""bin/bun-engine: J-Space in one place ("jspace", and the web page's section of that name), issue #120.

PARTS are the things that were built, each with how far it was tried and what is there on this PC; NOT_BUILT is what the issue asks for and is
not there. "jspace convert" turns a lens of torch into ours, "jspace read" asks the running Qwen4 with "jlens" and prints the readout."""

import glob
import importlib.util
import json
import os
import struct
import urllib.error
import urllib.request

from cli_base import alive, die, load, ROOT, RUSTING, say

DOC = "https://github.com/BenediktChlopik/bun-engine/blob/main/docs/rustingstrata.md#rusting-jlens"
LENSES = ROOT + "/runs/jlens"
IN_SHORT = ("J-Space is what a model is about to say at a point inside it; the J-Lens reads it as a list of tokens after a chosen layer. "
            "It only reads, it does not change an answer. Never run here with a real model, a real lens or a graphics card.")
# "proof": how far a part has been tried. "actions": jobs (cli_jobs.py); ask: what their field is for
PARTS = [
    {"id": "start", "label": "Start Qwen4 with a lens (--jlens FILE)", "proof": "with a tiny model and a made-up lens, on the CPU and a simulated card",
     "help": "Loads a lens file in our format. Off unless given. One chat on one card: not with several chats, several cards, two PCs or DeepSeek. "
             "Set it under Settings, More options. It needs an engine built with patches 68 and 69.",
     "code": "bin/bun-engine start qwen --jlens runs/jlens/NAME.bin"},
    {"id": "api", "label": "The API field \"jlens\"", "proof": "with a tiny model and a made-up lens, on the CPU and a simulated card",
     "help": "A request on /v1/chat/completions names 1 to 8 layers and, if wanted, how many tokens (1 to 50, 8 unless set). The reply then carries, for each token "
             "after the first, the likeliest tokens at those layers. With streaming they come in the last piece. Such a reply is slow (computed on the CPU) and written without drafts.",
     "code": "{\"messages\": [...], \"jlens\": {\"layers\": [20, 30], \"top\": 5}}"},
    {"id": "read", "label": "Read a short reply here", "proof": "with a stand-in server only",
     "help": "Sends your text to the running Qwen4 with \"jlens\" and writes the answer's tokens and what the lens read into the log under Tasks. "
             "It reads the middle layer of the lens file (in a terminal: --layers 20,30).",
     "code": "bin/bun-engine jspace read \"Why is the sky blue?\"",
     "actions": [{"job": "jlensread", "label": "Read", "ask": "Question", "hint": "Why is the sky blue?"}]},
    {"id": "convert", "label": "Convert a lens of torch (.pt)", "proof": "with made-up files only, never with a published lens",
     "help": "Turns a .pt file into our flat file in runs/jlens, without torch and without running code from it. Needs numpy. No lens is downloaded for you. "
             "That a lens fitted elsewhere reads the same point of this engine is not verified.",
     "code": "bin/bun-engine jspace convert /path/lens.pt",
     "actions": [{"job": "jlensconvert", "label": "Convert", "ask": "Path of the .pt file on the PC", "hint": "/home/me/Downloads/lens.pt"}]},
]
NOT_BUILT = [
    "Looking at the Neuronpedia demo: yours to do in a browser.",
    "A small Qwen with a ready-made lens on the RTX 3060: not run.",
    "A hallucination signal for the orchestrator from a small checker model: not built.",
    "EVOKE (a llama.cpp fork that uses the signal to pick what leaves the context): not built.",
]


def lens_files():
    return sorted(glob.glob(glob.escape(LENSES) + "/*.bin"))


def served():
    """(the running Qwen4 on RustingStrata or None, the lens it was started with or None)"""
    for name in ("qwen", "rusting"):
        if alive(name):
            typed = (load(name) or {}).get("typed") or []
            for i, word in enumerate(typed):
                if word == "--jlens" and i + 1 < len(typed):
                    return name, typed[i + 1]
                if word.startswith("--jlens="):
                    return name, word.split("=", 1)[1]
            return name, None
    return None, None


def jspace_info():
    """{part: {"text", "ready"}}: what can be seen on this PC without trying it"""
    built = os.path.isfile(RUSTING + "/target/release/rustingstrata")
    server, lens = served()
    many = len(lens_files())
    now = "Qwen4 is not running" if not server else "Qwen4 runs with a lens" if lens else "Qwen4 runs without a lens"
    engine = "the engine is built (whether after patches 68 and 69 is not checked)" if built else "the engine is not built"
    return {"start": {"text": "%s; %d lens file%s in runs/jlens" % (engine, many, "" if many == 1 else "s"), "ready": built and many > 0},
            "api": {"text": now, "ready": bool(lens)}, "read": {"text": now, "ready": bool(lens)},
            "convert": {"text": "numpy is there" if importlib.util.find_spec("numpy") else "numpy is missing", "ready": bool(importlib.util.find_spec("numpy"))}}


def jspace_overview(as_json=False):
    info = jspace_info()
    if as_json:
        return print(json.dumps({"short": IN_SHORT, "parts": [dict(p, now=info[p["id"]]) for p in PARTS], "missing": NOT_BUILT, "url": DOC}))
    say(IN_SHORT)
    for p in PARTS:
        say("\n%s\n  %s\n  tried   : %s\n  this PC : %s\n  how     : %s" % (p["label"], p["help"], p["proof"], info[p["id"]]["text"], p["code"]))
    say("\nNot built (issue #120):\n" + "\n".join("  - " + x for x in NOT_BUILT) + "\n\nMore: docs/rustingstrata.md")


def jspace_convert(source):
    import jlens_convert
    source = os.path.abspath(os.path.expanduser(source))
    out = LENSES + "/" + os.path.splitext(os.path.basename(source))[0] + ".bin"
    if os.path.exists(out):
        die("%s is there already: move or delete it first" % out)
    os.makedirs(LENSES, exist_ok=True)
    try:
        ids, rows, cols = jlens_convert.convert(source, out)
    except (jlens_convert.Refused, OSError, jlens_convert.zipfile.BadZipFile) as e:
        die("not converted: %s" % e)
    say("%s: %d layers (%d to %d), %d x %d\nUse it: bin/bun-engine start qwen --jlens %s" % (out, len(ids), ids[0], ids[-1], rows, cols, out))


def middle_layer(lens):
    """the middle one of the layers in a lens file's header"""
    try:
        with open(os.path.expanduser(lens) if os.path.isabs(os.path.expanduser(lens)) else os.path.join(ROOT, lens), "rb") as f:
            head = f.read(20)
            if head[:8] != b"BEJLENS1":
                return None
            n = struct.unpack("<I", head[8:12])[0]
            ids = sorted(struct.unpack("<%dI" % n, f.read(4 * n))) if 0 < n <= 1024 else []
            return ids[len(ids) // 2] if ids else None
    except (OSError, struct.error):
        return None


def readout_lines(reply):
    """the reply of the server as lines: each token, then what each layer read"""
    message = reply["choices"][0]["message"]
    out = ["answer  : %s" % (message.get("content") or "")]
    for step in message.get("jlens") or []:
        out.append("token   : %r" % step["text"])
        out += ["  layer %-3d %s" % (l["layer"], "  ".join("%r %.1f" % (t["text"], t["logit"]) for t in l["top"])) for l in step["layers"]]
    if not message.get("jlens"):
        out.append("jlens   : the server sent no readout")
    return out


def jspace_read(text, layers=None, port=None):
    server, lens = served()
    port = port or (load(server) or {}).get("port") if server else port
    if not port:
        die("Qwen4 has to run for this: bun-engine start qwen --jlens FILE")
    try:
        asked = [int(x) for x in layers.split(",")] if layers else [middle_layer(lens) if lens else None]
    except ValueError:
        die("--layers: numbers with commas, such as 20,30")
    asked = [20 if x is None else x for x in asked]
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": 12, "temperature": 0, "reasoning_effort": "none", "jlens": {"layers": asked, "top": 5}}
    request = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % int(port), json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=3600) as answer:
            reply = json.load(answer)
    except urllib.error.HTTPError as e:
        die("the server refused (%d): %s" % (e.code, e.read().decode(errors="replace")[:400]))
    except (OSError, ValueError) as e:
        die("no answer from the server: %s" % e)
    say("\n".join(readout_lines(reply)))
