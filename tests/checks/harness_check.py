#!/usr/bin/env python3
"""Check of the second web interface (scripts/servers/harness.py, "bun-engine harness") without Node.js, network or a model: a made-up repository with
SHA-256 names takes the place of CPM-o Desktop, a small server that of our model and a script that of "node". A few seconds."""
import http.server
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for name in ("servers", "tools", ""):
    sys.path.insert(0, os.path.join(ROOT, "scripts", name))
import engines  # noqa: E402
import harness  # noqa: E402

bad = 0
PIN = harness.PIN  # the real one: the programs started below have it


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:900]), flush=True)


class Models(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "muse"}, {"id": "qwen4-35b"}]}).encode())


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tool(env, *words):
    r = subprocess.run([sys.executable, ROOT + "/scripts/servers/harness.py", *words], capture_output=True, text=True, env=env, timeout=60)
    return r.returncode, r.stdout + r.stderr


def brain():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/v1" % server.server_port
    check("the Qwen4 of the named address is taken", harness.brain_of(url + "/", None) == (url, "qwen4-35b", ""), harness.brain_of(url + "/", None))
    check("--model wins", harness.brain_of(url, "muse")[1] == "muse")
    nobody = "http://127.0.0.1:%d/v1" % free_port()
    got = harness.brain_of(nobody, None)
    check("nothing answers: said, and started anyway", got[:2] == (nobody, "qwen4") and "start a model" in got[2], got)
    return url


def settings():
    mine = {"ui": {"theme": "dark"}, "brain": {"temperature": 0.2, "model": "old"}, "o5-adapter": {"voice": "a", "backendWsUrl": "ws://old"}}
    got = harness.settings(mine, "http://here/v1", "qwen4", "ws://new/v1/realtime", False)
    check("the settings file: ours set, the rest kept", got["ui"] == {"theme": "dark"} and got["brain"] == {"temperature": 0.2, "model": "qwen4", "endpoint": "http://here/v1"}
          and got["o5-adapter"] == {"voice": "a", "backendWsUrl": "ws://new/v1/realtime", "queueGate": False}, got)
    got = harness.settings(mine, "http://here/v1", "qwen4", None, False)
    check("without --voice the address is free for its settings page", got["o5-adapter"] == {"voice": "a"}, got)
    check("nothing to say about the voice: no section", "o5-adapter" not in harness.settings({}, "u", "m", None, False))


def repository(folder):
    """a stand-in for CPM-o Desktop: one commit, named with SHA-256 as there, and one patch of ours that goes on it"""
    os.makedirs(folder)
    me = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")

    def git(*words):
        return subprocess.run(["git", "-C", folder, *words], check=True, capture_output=True, env=me).stdout.decode()

    git("init", "-q", "--object-format=sha256")
    with open(folder + "/LICENSE", "w") as f:
        f.write("Apache\n")
    git("add", "LICENSE")
    git("commit", "-qm", "one")
    patch = os.path.dirname(folder) + "/01.patch"
    with open(patch, "w") as f:
        f.write("--- a/LICENSE\n+++ b/LICENSE\n@@ -1 +1,2 @@\n Apache\n+ours\n")
    return git("rev-parse", "HEAD").strip(), patch


def fetched(d):
    harness.PIN, patch = repository(d + "/upstream")
    engines.patches = lambda name, local=True: [patch]
    os.environ["HARNESS_URL"] = d + "/upstream"
    harness.fetch(d + "/copy")
    with open(d + "/copy/LICENSE") as f:
        check("a SHA-256 repository is fetched at its commit, with our patch", len(harness.PIN) == 64 and f.read() == "Apache\nours\n", harness.PIN)


def started(d, url):
    env = dict(os.environ, BUN_ENGINE_HARNESS=d + "/h", BRAIN_API_KEY="")
    env.pop("CPM_ASR_AUTO_DOWNLOAD", None)
    port = str(free_port())
    code, text = tool(env, "run", "--brain", url, "--port", port, "--dry-run")
    check("--dry-run says it and makes nothing", code == 0 and "qwen4-35b at " + url in text and "no chat until" in text and not os.path.exists(d + "/h"), text)
    code, text = tool(env, "run", "--brain", url, "--port", port)
    check("not built: refused, with the command", code and "harness build" in text, text)
    code, text = tool(env, "run", "--brain", url, "--voice", "http://x")
    check("--voice has to be a WebSocket address", code and "ws://" in text, text)
    for file in ("src/packages/admin-server/dist/desktop.js", "src/apps/admin-web/dist/index.html"):
        os.makedirs(os.path.dirname(d + "/h/" + file), exist_ok=True)
        open(d + "/h/" + file, "w").close()
    with open(d + "/h/built", "w") as f:
        f.write("%s %s" % (PIN, engines.digest(harness.NAME)))
    with open(d + "/node", "w") as f:
        f.write('#!/bin/sh\n[ "$1" = --version ] && { echo v22.0.0; exit; }\necho "PROGRAM $1"; env | grep -E "^(CPM|BRAIN)" | sort\n')
    os.chmod(d + "/node", 0o755)
    env["PATH"] = d + ":" + env["PATH"]
    env.pop("BRAIN_API_KEY")
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        code, text = tool(env, "run", "--brain", url, "--port", str(taken.getsockname()[1]))
    check("a taken port: refused, not another one", code and "is taken" in text, text)
    code, text = tool(env, "run", "--brain", url, "--port", port)
    check("the entry that listens on this PC only is started, with our folders", code == 0 and "PROGRAM %s/h/src/packages/admin-server/dist/desktop.js" % d in text
          and "CPMO_HOME=%s/h/home" % d in text and "CPM_DESKTOP_PORT=" + port in text and "BRAIN_API_KEY=local" in text, text)
    check("without a voice no speech models are fetched", "CPM_ASR_AUTO_DOWNLOAD=0" in text, text)
    with open(d + "/h/home/config.json") as f:
        check("its settings name our model", json.load(f) == {"brain": {"endpoint": url, "model": "qwen4-35b"}})
    check("only its owner reads its data", os.stat(d + "/h/home").st_mode & 0o77 == 0)
    code, text = tool(env, "run", "--brain", url, "--port", port, "--voice", "ws://127.0.0.1:1/v1/realtime")
    check("with a voice: the app's own way with speech models", code == 0 and "CPM_ASR_AUTO_DOWNLOAD" not in text, text)


def main():
    url = brain()
    settings()
    with tempfile.TemporaryDirectory() as d:
        real = engines.patches
        fetched(d)
        engines.patches = real
        started(d, url)
    print("harness_check: %s" % ("%d FAILED" % bad if bad else "all passed"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
