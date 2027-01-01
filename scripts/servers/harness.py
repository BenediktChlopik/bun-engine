#!/usr/bin/env python3
"""A second web interface: CPM-o Desktop of OpenBMB (Apache 2.0), an agent with chat, voice, camera, tools and tasks in the background, with
bun-engine's model as the one that does the tasks (issue #82, docs/harness.md).

  harness.py build          fetch it at the commit PIN below, put patches/cpm-o-desktop on it, compile (Node.js 22)
  harness.py run [options]  start it, on 127.0.0.1 only; "bin/bun-engine start harness" does the same in the background

Its repository names commits with SHA-256, ours with SHA-1: it cannot be a submodule like the engines, so its commit is written here. It is a
fork in the same way: our changes are patch files in patches/cpm-o-desktop/ (none so far), LICENSE and NOTICE stay as they are.

Everything it makes is below runs/harness (BUN_ENGINE_HARNESS: another folder): src/ the compiled copy, home/ its settings and data.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401
import engines  # noqa: E402
import ports  # noqa: E402

ROOT = os.path.dirname(script_folders.HERE)
NAME = "cpm-o-desktop"  # patches/<NAME>
URL = "https://github.com/OpenBMB/CPM-o-Desktop"
PIN = "b34d39eaea3c580027c039e7b34ff0aea9b5a8ee75aea51d5f62bb7059a4835a"  # main on 30 December 2026
NODE = 22  # the oldest version it is released with
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # a proxy of the shell is not asked about this PC


def die(text):
    raise SystemExit("harness: " + text)


def say(text):
    print(text, flush=True)


def folder():
    return os.path.abspath(os.environ.get("BUN_ENGINE_HARNESS") or ROOT + "/runs/harness")


# ---- build

def node_version():
    """the major version of the Node.js on the PATH, 0 without one"""
    if not shutil.which("node"):
        return 0
    got = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip().lstrip("v")
    return int(got.split(".")[0]) if got.split(".")[0].isdigit() else 0


def need_node():
    if node_version() < NODE:
        die("needs Node.js %d or newer (NixOS: nix-shell -p nodejs_%d; other Linux: https://nodejs.org/en/download)" % (NODE, NODE))


def wanted():
    """what the compiled copy has to be made of"""
    return PIN + " " + engines.digest(NAME)


def built():
    try:
        with open(folder() + "/built") as f:
            made = f.read()
    except OSError:
        return False
    return made == wanted() and all(os.path.isfile("%s/src/%s" % (folder(), x)) for x in ("packages/admin-server/dist/desktop.js", "apps/admin-web/dist/index.html"))


def fetch(src):
    """src = the commit PIN with our patches"""
    if not os.path.exists(src + "/.git"):  # engines.checkout would make a SHA-1 repository, which cannot take it
        os.makedirs(src, exist_ok=True)
        engines.git(src, "init", "-q", "--object-format=sha256")
    engines.checkout(NAME, src, commit=PIN, url=os.environ.get("HARNESS_URL") or URL)


def build():
    need_node()
    pnpm = ["corepack", "pnpm"] if shutil.which("corepack") else ["pnpm"]
    if not shutil.which(pnpm[0]):
        die("needs pnpm (it comes with Node.js as \"corepack\"; NixOS: nix-shell -p nodejs_%d pnpm)" % NODE)
    src = folder() + "/src"
    if os.path.exists(folder() + "/built"):
        os.remove(folder() + "/built")
    fetch(src)
    env = dict(os.environ, COREPACK_ENABLE_DOWNLOAD_PROMPT="0")
    env.setdefault("ONNXRUNTIME_NODE_INSTALL", "skip")  # no CUDA libraries for its wake word: the card belongs to the model
    for words in (["install", "--frozen-lockfile"], ["-r", "build"]):
        say("harness: pnpm " + " ".join(words))
        if subprocess.call(pnpm + words, cwd=src, env=env):
            die("pnpm %s failed, see above" % " ".join(words))
    with open(folder() + "/built", "w") as f:
        f.write(wanted())
    say("harness: built. Start it: bin/bun-engine start harness")


# ---- run

def models(url):
    """the names of the models behind this OpenAI address, None if nothing answers"""
    try:
        with LOCAL.open(url + "/models", timeout=3) as r:
            return [str(m["id"]) for m in json.load(r)["data"] if not m.get("external")]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def brain_of(url, model):
    """(address, model, note): the model that does the tasks. Without --brain the pool, then the engine of "start", whichever answers"""
    tried = [url.rstrip("/")] if url else ["http://127.0.0.1:%d/v1" % p for p in (ports.POOL, ports.ENGINE)]
    for address in tried:
        names = models(address)
        if names is not None:
            chat = [n for n in names if n.startswith("qwen")] or names
            return address, model or (chat[0] if chat else "qwen4"), ""
    note = "nothing answers there yet: start a model (bin/bun-engine start qwen) before you give it a task"
    return tried[-1], model or "qwen4", note


def settings(old, brain, model, voice, queue):
    """its config file: what this command decides, and what was there beside it. A key in this file cannot be changed on its settings page,
    so the voice server is only written when it was named here"""
    new = dict(old)
    new["brain"] = dict(old.get("brain") or {}, endpoint=brain, model=model)
    adapter = {k: v for k, v in (old.get("o5-adapter") or {}).items() if k not in ("backendWsUrl", "queueGate")}
    if voice:
        adapter.update(backendWsUrl=voice, queueGate=queue)
    new.pop("o5-adapter", None)
    if adapter:
        new["o5-adapter"] = adapter
    return new


def write_settings(file, brain, model, voice, queue):
    try:
        with open(file) as f:
            old = json.load(f)
    except FileNotFoundError:
        old = {}
    except ValueError:
        die("%s is not JSON; mend it or remove it" % file)
    with open(file, "w") as f:
        json.dump(settings(old, brain, model, voice, queue), f, indent=2)
        f.write("\n")


def port_free(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def environment(home, port, voice):
    env = dict(os.environ, CPMO_HOME=home, CPM_CONFIG_FILE=home + "/config.json", CPM_DESKTOP_PORT=str(port),
               CPM_WEB_DIST=folder() + "/src/apps/admin-web/dist")
    env.setdefault("BRAIN_API_KEY", "local")  # it wants one; our engines on this PC ask for none
    if not voice:  # its speech recognition (about 230 MB, fetched 3 seconds after the start) is of use with a voice only
        env.setdefault("CPM_ASR_AUTO_DOWNLOAD", "0")
    return env


def run(a):
    if a.voice and not a.voice.startswith(("ws://", "wss://")):
        die("--voice is a WebSocket address, ws://... or wss://...")
    brain, model, note = brain_of(a.brain, a.model)
    home = folder() + "/home"
    say("tasks   : %s at %s" % (model, brain))
    if note:
        say("note    : " + note)
    say("voice   : %s" % (a.voice or "none named: there is no chat until one is set, here (--voice) or on its settings page"))
    say("page    : http://127.0.0.1:%d/ (this PC only)" % a.port)
    say("data    : %s" % home)
    if a.dry_run:
        return
    if not built():
        die("not built, or the version changed: bin/bun-engine harness build")
    need_node()
    if not port_free(a.port):  # it would take another port without a word
        die("port %d is taken; choose another one with --port" % a.port)
    os.makedirs(home, mode=0o700, exist_ok=True)
    write_settings(home + "/config.json", brain, model, a.voice, a.queue)
    program = folder() + "/src/packages/admin-server/dist/desktop.js"  # the entry that listens on 127.0.0.1 and checks Host and Origin
    os.execvpe("node", ["node", program], environment(home, a.port, a.voice))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bun-engine harness", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="verb", required=True)
    sub.add_parser("build", help="fetch and compile it (Node.js %d)" % NODE)
    r = sub.add_parser("run", help="start it in this terminal")
    r.add_argument("--port", type=int, default=ports.HARNESS)
    r.add_argument("--brain", metavar="URL", help="OpenAI address of the model for the tasks (default: the pool, else the engine of \"start\")")
    r.add_argument("--model", metavar="NAME", help="its name there (default: asked from the address)")
    r.add_argument("--voice", metavar="URL", help="WebSocket address of a MiniCPM-o 5.5 server")
    r.add_argument("--queue", action="store_true", help="the voice server has a waiting line (ModelBest's platform); a server of your own has none")
    r.add_argument("--dry-run", action="store_true", help="only say what would be started")
    a = ap.parse_args(argv)
    if a.verb == "build":
        build()
    else:
        run(a)


if __name__ == "__main__":
    main()
