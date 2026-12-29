#!/usr/bin/env python3
"""bin/bun-engine pool tune with three stand-in PCs: a GTX 1660 here, an RTX 2060 and an RTX 3060 behind a stand-in for ssh. Their engines only wait as long as
such a card would need, 40 times as fast. No GPU, no model, no network."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def script(path, text):
    with open(path, "w") as f:
        f.write("#!/bin/sh\n" + text)
    os.chmod(path, 0o755)


CARDS = {"1660": (150, 30, 1.0), "2060": (400, 36, 1.0), "3060": (900, 60, 1.9)}  # tok/s: reads, writes; what two chats write together, against one


def serve(args):
    """the stand-in for the engine"""
    reads, writes, gain = CARDS[os.environ["TEST_CARD"]]
    fast = 40
    chats = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1
    places, lock, at_work = threading.Semaphore(chats), threading.Lock(), []
    print("args: " + " ".join(args), flush=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            new = len(body["messages"][-1]["content"]) // 4  # the chat before it was read already
            with places:
                with lock:
                    at_work.append(1)
                time.sleep(new / reads / fast)
                n = body["max_tokens"]
                for i in range(8):
                    share = 1 if len(at_work) == 1 else gain / len(at_work)
                    time.sleep(n / 8 / (writes * share) / fast)
                    self.wfile.write(b"data: %s\n\n" % json.dumps({"choices": [{"delta": {"content": "word " * (n // 8)}}]}).encode())
                    self.wfile.flush()
                with lock:
                    at_work.pop()
            self.wfile.write(b"data: %s\n\ndata: [DONE]\n\n" % json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}], "timings": {"predicted_n": n}}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--addr") + 1].split(":")[1])), H)
    server.daemon_threads = True
    server.serve_forever()


if "--serve" in sys.argv:
    serve(sys.argv[sys.argv.index("--serve") + 1:])

sys.path[:0] = [ROOT + "/scripts/pool"]
import pool_tune  # noqa: E402
from rusting_tune_tries import newest_patch  # noqa: E402

old = {"mean": 50, "total": 60, "wait": 5}
gain = lambda noise=0.02, **new: pool_tune.better(dict(old, **new), old, noise)
check("a gain: answers sooner, or more in total", gain(mean=45) and gain(total=66))
check("... not within what two equal runs differ by, nor at the cost of the others", not gain(mean=49) and not gain(noise=0.12, mean=45) and not gain(mean=45, total=50)
      and not gain(total=70, mean=60) and not gain(total=70, wait=9))


def pc(d, name, card, tuned):
    """a folder that looks like one PC: its nvidia-smi, its settings, its copy of this repository"""
    home = "%s/%s" % (d, name)
    os.makedirs(home + "/bin")
    os.makedirs(home + "/rusting")
    os.makedirs(home + "/bun-engine/bin")
    for part in ("scripts", "patches", "third_party", "benchmarks"):
        os.symlink("%s/%s" % (ROOT, part), "%s/bun-engine/%s" % (home, part))
    script(home + "/bun-engine/bin/bun-engine", 'if [ "$2" = tune ]; then echo "$*" >> %s/tuned-alone; echo trying; %s; exit 0; fi\nexec %s/bin/bun-engine "$@"\n' % (
        home, "printf '#!/usr/bin/env bash\\n# x   (card: NVIDIA GeForce %s)   (patches up to %d)\\n exec bin/bun-engine rusting run --mtp 1 \"$@\"\\n' > %s/rusting/start-tuned.sh"
        % (card, newest_patch(), home), ROOT))
    script(home + "/bin/nvidia-smi", 'case "$*" in *index,name*) echo "0, NVIDIA GeForce %s, 6144";; *index,memory.free*) echo "0, $(cat %s/free)";; *index,memory.used*) echo "0, 100";; '
           '*index,memory.total*) echo "0, 6144";; *) echo "NVIDIA GeForce %s, 6144";; esac\n' % (card, home, card))
    with open(home + "/free", "w") as f:
        f.write("6000")
    if tuned:
        with open(home + "/rusting/start-tuned.sh", "w") as f:
            f.write("#!/usr/bin/env bash\n# x   (card: NVIDIA GeForce %s)   (patches up to %d)\n exec bin/bun-engine rusting run --mtp 2 --threads 5 \"$@\"\n" % (card, newest_patch()))
    return home


with tempfile.TemporaryDirectory() as d:
    here, _, _ = pc(d, "here", "GTX 1660 SUPER", True), pc(d, "laptop", "RTX 2060", False), pc(d, "gaming", "RTX 3060", True)
    os.makedirs(d + "/bin")
    script(d + "/server", 'exec "%s" "%s" --serve "$@"\n' % (sys.executable, os.path.abspath(__file__)))
    with open(d + "/model.gguf", "w") as f:
        f.write("x")
    # ssh ... USER@PC LINE: runs the line with that PC's own programs, card and settings
    script(d + "/bin/ssh", 'for x; do host=$line; line=$x; done; pc=${host#me@}; [ -d "%s/$pc" ] || { echo "ssh: no such PC" >&2; exit 255; }\n'
           'case $pc in laptop) c=2060;; *) c=3060;; esac\nexport HOME=%s/$pc RUSTING_DIR=%s/$pc/rusting TEST_CARD=$c PATH="%s/$pc/bin:$PATH"\ncd "$HOME" && exec bash -c "$line"\n' % (d, d, d, d))
    env = dict(os.environ, PATH="%s/bin:%s/bin:%s" % (d, here, os.environ["PATH"]), RUSTING_DIR=here + "/rusting", TEST_CARD="1660", RUSTING_BIN=d + "/server", RUSTING_MODEL=d + "/model.gguf",
               POOL_TUNE_DIR=d + "/state", POOL_TUNE_PACE="0.025", BUN_ENGINE_STATE=d + "/cli", BUN_ENGINE_POOLS=d + "/pools.json", XDG_CACHE_HOME=d + "/cache", PYTHONDONTWRITEBYTECODE="1", BUN_ENGINE_WAIT="60")

    def tune(*args):
        r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "pool", "tune", *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        return r.returncode, r.stdout

    both = ("laptop=me@laptop", "gaming=me@gaming")
    code, out = tune()
    check("without PCs: says how to name them", code != 0 and "laptop=me@" in out, out)
    code, out = tune("laptop=me@laptop", "gaming=me@nowhere", "--dry-run")
    check("a PC that does not answer is left out, with the reason", code == 0 and "gaming  : LEFT OUT: ssh: no such PC" in out and "laptop  : NVIDIA GeForce RTX 2060" in out and "never tuned" in out, out)
    with open(d + "/gaming/free", "w") as f:
        f.write("2000")
    code, out = tune(*both, "--dry-run")
    check("... and so is one on whose card somebody plays", code == 0 and "LEFT OUT: its card is in use (2000 of 6144 MiB free)" in out, out)
    with open(d + "/gaming/free", "w") as f:
        f.write("6000")

    with open(d + "/pools.json", "w") as f:
        json.dump({"pools": {"qwen": {"engine": "rusting", "gpus": [0]}, "laptop": {"url": "http://laptop:8080"}, "gaming": {"url": "http://gaming:8080"},
                             "all": {"among": ["gaming", "laptop", "qwen"]}}}, f)
    code, out = tune(*both)
    alone = {n: os.path.exists("%s/%s/tuned-alone" % (d, n)) for n in ("here", "laptop", "gaming")}
    check("only the PC that was never tuned is tuned alone first", code == 0 and alone == {"here": False, "laptop": True, "gaming": False} and "[laptop] trying" in out, out)
    best = json.load(open(d + "/state/best.json")) if code == 0 else {}
    check("the card that gains from two chats at once gets them, the others do not", best.get("finished") and best["settings"]["chats"]["gaming"] >= 2 and best["settings"]["chats"]["laptop"] == 1, out)
    check("the pool is better than at the start", "at the start" in out and "two equal runs differ" in out and out.count("kept: ") >= 1, out)
    cfg = json.load(open(d + "/pools.json"))
    check("the result is in the pool file, the one before is kept", cfg.get("spread", {}).get("chats", {}).get("gaming", 0) >= 2 and "spread" not in json.load(open(d + "/pools.json.bak")), cfg)
    speeds = json.load(open(d + "/cli/pool.state.json.speed"))
    check("... and the pool starts with the speeds of the PCs", set(speeds) == {"qwen", "laptop", "gaming"} and speeds["gaming"][1] > speeds["qwen"][1], speeds)
    log = open(d + "/state/laptop.log").read()
    check("each engine runs with what was found on its own PC", "--mtp 1" in log and "--mtp 2" in open(d + "/state/qwen.log").read(), log)
    check("it says how to start the other PC", "bin/bun-engine start rusting --users" in out, out)
    r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "pool"], env=env, capture_output=True, text=True)
    check("the pool file is still one that the pool takes", r.returncode == 0 and "gaming" in r.stdout, r.stdout + r.stderr)

    began = time.time()
    code, out = tune()
    check("the same again: remembers the PCs and measures nothing twice", code == 0 and time.time() - began < 15 and "best    :" in out and "[laptop]" not in out, out)

    env["POOL_TUNE_PACE"] = "0.2"
    p = subprocess.Popen([sys.executable, ROOT + "/bin/bun-engine", "pool", "tune", "--fresh"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    for line in p.stdout:
        if line.startswith("start   :"):
            break
    time.sleep(3)
    p.send_signal(signal.SIGINT)
    rest = p.communicate(timeout=120)[0]
    left = subprocess.run(["pgrep", "-f", os.path.abspath(__file__) + " --serve"], capture_output=True, text=True).stdout.split()
    check("Ctrl-C ends every engine, also on the other PCs", p.returncode == 130 and "goes on from here" in rest and not left, rest + str(left))

print("%d failed" % len(failed))
sys.exit(bool(failed))
