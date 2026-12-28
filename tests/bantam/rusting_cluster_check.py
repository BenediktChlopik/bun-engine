#!/usr/bin/env python3
"""bin/bun-engine cluster --deepseek with stand-ins for ssh, sshfs, the engine and nvidia-smi: what runs where, and that all of it ends.
No network, no GPU, no model. What the two engines compute together is checked by patch 28's own test (tests/deepseek_synthetic.rs)."""
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
ENGINE = '''#!%s
import os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
print(" ".join(args) + " card=" + os.environ.get("CUDA_VISIBLE_DEVICES", ""), file=open(os.environ["LOG"], "a"), flush=True)
if args[0] == "rpc-worker":
    if os.environ.get("WORKER_FAILS"):
        sys.exit("error: no card")
    print("[12:00:00] listening on 127.0.0.1:50052", file=sys.stderr, flush=True)
    time.sleep(60)
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a): pass
host, port = args[args.index("--addr") + 1].split(":")
HTTPServer((host, int(port)), H).serve_forever()
''' % sys.executable
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def script(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o755)


with tempfile.TemporaryDirectory() as d:
    home, state, log = d + "/home", d + "/state", d + "/log"
    os.makedirs(home + "/models with space")
    os.makedirs(d + "/bin")
    os.symlink(ROOT, home + "/bun-engine")
    for name in (MODEL, "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"):
        open(home + "/models with space/" + name, "w").close()
    script(d + "/engine", ENGINE)
    script(d + "/bin/nvidia-smi", "#!/bin/sh\necho '0, NVIDIA GeForce GTX 1660, 6144'\n")
    # the other PC is this one, seen from its home folder; ssh hands its last argument to a shell there
    script(d + "/bin/ssh", '#!/bin/sh\necho "ssh $*" >> "$LOG"\nfor last; do :; done\ncd "$HOME" && exec sh -c "$last"\n')
    script(d + "/bin/sshfs", '#!/bin/sh\necho "sshfs $*" >> "$LOG"\ncase "$1" in *missing*) exit 1;; esac\ncd "$HOME" && cp "${1#*:}"/* "$2"\n')
    script(d + "/bin/fusermount3", '#!/bin/sh\necho "fusermount3 $*" >> "$LOG"\nrm -f "$2"/*\n')
    env = dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], HOME=home, RUSTING_DIR=state, RUSTING_BIN=d + "/engine", LOG=log, IN_NIX_SHELL="1")
    env.pop("DEEPSEEK_DIR", None)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    base = [ROOT + "/bin/bun-engine", "cluster", "--deepseek", "me@laptop", "--dir", "models with space", "--port", port]

    def run(*more, **extra):
        open(log, "w").close()
        r = subprocess.run(base + list(more), env=dict(env, **extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        return r.returncode, r.stdout, open(log).read()

    code, out, did = run("--dry-run", "--layers", "8", Q4_HOST="0.0.0.0")
    check("--dry-run: shows the three commands and starts none", code == 0 and not did and all(x in out for x in ("mount   : sshfs", "here    : ", "there   : ssh")), out)
    check("--layers and Q4_HOST reach the commands", "--split 8,32" in out and "-L 0.0.0.0:%s:127.0.0.1:%s" % (port, port) in out, out)
    check("... and the engine there answers under this PC's names (#46)", "env STRATA_ALLOWED_HOSTS=" in out, out)
    code, out, did = run("--layers", "9", "--dry-run")
    check("a layer where the model cannot be cut is refused", code != 0 and "invalid choice" in out, out)
    code, out, did = run("--copy", home + "/models with space", "--dry-run")
    check("--copy: no mount, the worker reads the copy", code == 0 and "mount" not in out and "/models with space/" + MODEL in out, out)

    code, out, did = run("--dir", "missing")
    check("a folder that is not there is named, and nothing starts", code != 0 and "sshfs does not reach" in out and "rpc-worker" not in did, out + did)
    code, out, did = run(WORKER_FAILS="1")
    check("a worker that ends stops everything, unmounted", code != 0 and "worker on this PC did not start" in out and "serve" not in did and "fusermount3 -u" in did, out + did)

    open(log, "w").close()
    p = subprocess.Popen(base, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    out = ""
    for line in p.stdout:
        out += line
        if line.startswith("ready"):
            break
    did = open(log).read()
    check("both engines run and the API answers here", "ready   : http://127.0.0.1:%s/v1" % port in out, out + did)
    worker = next((x for x in did.splitlines() if x.startswith("rpc-worker")), "")
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("this PC: a worker on 127.0.0.1 with the mounted model", "--addr 127.0.0.1:50052 --model %s/other-pc/%s card=0" % (state, MODEL) in worker, did)
    check("the other PC: the model and the Engram table of its folder, and the worker", "--model %s/models with space/%s" % (home, MODEL) in serve
          and "--ple %s/models with space/" % home in serve and "--rpc 127.0.0.1:50052" in serve, did)
    os.killpg(p.pid, signal.SIGINT)
    rest = p.communicate(timeout=60)[0]
    did = open(log).read()
    left = subprocess.run(["pgrep", "-f", d + "/engine"], stdout=subprocess.PIPE, text=True).stdout
    check("Ctrl-C ends both engines and unmounts", p.returncode == 0 and not left and "fusermount3 -u" in did, rest + did + left)
    check("no engine is left", not left, left)

sys.exit("rusting_cluster_check: %d failed" % len(failed) if failed else 0)
