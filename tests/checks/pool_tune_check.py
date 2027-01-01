#!/usr/bin/env python3
"""bin/bun-engine cluster tune with three stand-in PCs: a GTX 1660 here, an RTX 2060 and an RTX 3060 behind a stand-in for ssh. Their engines only wait as long as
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

plain, boxed = pool_tune.Pc("far", "me@far", "bun-engine"), pool_tune.Pc("tower", "root@tower", "bun-engine")
boxed.box, boxed.ip = ("engine", "/work/repo"), "172.17.0.9"  # no ssh here: its container's address is known
check("a PC in a Docker container: every line runs in it with docker exec, in its repository", boxed.command("exec bin/bun-engine rusting tune --quick")[-1].startswith("docker exec -it -e Q4_HOST=0.0.0.0 engine bash -c ")
      and "cd /work/repo && " in boxed.command("x")[-1] and "bun-engine rusting tune --quick" in boxed.command("exec bin/bun-engine rusting tune --quick")[-1], boxed.command("x"))
check("... and the port of an engine goes to the container's address, not to the PC's own", "127.0.0.1:5555:172.17.0.9:5555" in boxed.command("x", 5555) and "-L" not in boxed.command("x"), boxed.command("x", 5555))
check("... while another PC and this one stay as they were", plain.command("x", 5555)[-1].startswith("cd bun-engine && ") and "127.0.0.1:5555:127.0.0.1:5555" in plain.command("x", 5555)
      and "docker" not in " ".join(plain.command("x", 5555)) and pool_tune.Pc("here", None, None).command("x") == ["bash", "-c", "x"], plain.command("x", 5555))


old = {"pools": {"here": {"engine": "rusting", "args": ["--set", "STRATA_SK=4", "--threads", "3"], "env": {"BUN_ENGINE_LOSSY": "STRATA_SK=4"}}}}
pool_tune.for_this_pc(old, "here", 2)
check("without --lossy, what an earlier run with it wrote into the pool file goes out, what else stands there stays",
      old["pools"]["here"]["args"] == ["--threads", "3"] and old["pools"]["here"]["env"] == {}, old)


def mark(start):
    """the start file at START as "rusting tune --lossy" writes it, with a setting that changes answers"""
    return """sed -i "s/^# x .*/&   (--lossy)/; s/^ exec/BUN_ENGINE_LOSSY='STRATA_SK=4' exec/; s/ run --mtp / run --set STRATA_SK=4 --mtp /" %s""" % start


def pc(d, name, card, tuned):
    """a folder that looks like one PC: its nvidia-smi, its settings, its copy of this repository"""
    home = "%s/%s" % (d, name)
    os.makedirs(home + "/bin")
    os.makedirs(home + "/rusting")
    os.makedirs(home + "/bun-engine/bin")
    for part in ("scripts", "patches", "third_party", "benchmarks"):
        os.symlink("%s/%s" % (ROOT, part), "%s/bun-engine/%s" % (home, part))
    script(home + "/bun-engine/bin/bun-engine", 'if [ "$2" = tune ]; then echo "$*" >> %s/tuned-alone; echo trying; %s; case "$*" in *--lossy*) %s;; esac; exit 0; fi\nexec %s/bin/bun-engine "$@"\n' % (
        home, "printf '#!/usr/bin/env bash\\n# x   (card: NVIDIA GeForce %s)   (patches up to %d)\\n exec bin/bun-engine rusting run --mtp 1 \"$@\"\\n' > %s/rusting/start-tuned.sh"
        % (card, newest_patch(), home), mark(home + "/rusting/start-tuned.sh"), ROOT))
    script(home + "/bin/nvidia-smi", 'case "$*" in *compute-apps*) [ "$(cat %s/free)" -lt 3000 ] && echo "/work/rustingstrata, 4000";; *index,name*) echo "0, NVIDIA GeForce %s, 6144";; *index,memory.free*) echo "0, $(cat %s/free)";; *index,memory.used*) echo "0, 100";; '
           '*index,memory.total*) echo "0, 6144";; *) echo "NVIDIA GeForce %s, 6144";; esac\n' % (home, card, home, card))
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
           '[ -f "%s/$pc/broken" ] && { cat "%s/$pc/broken"; echo "Connection to $pc closed." >&2; exit 2; }\n'
           'case $pc in laptop) c=2060;; *) c=3060;; esac\nexport HOME=%s/$pc RUSTING_DIR=%s/$pc/rusting TEST_CARD=$c PATH="%s/$pc/bin:$PATH"\ncd "$HOME" && exec bash -c "$line"\n' % (d, d, d, d, d, d))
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
    with open(d + "/gaming/broken", "w") as f:
        f.write("python3: can't open file 'scripts/pool/pool_tune_pc.py'\n")
    code, out = tune(*both, "--dry-run")
    check("the reason is what went wrong there, not ssh's \"Connection closed\"", "gaming  : LEFT OUT: python3: can't open file" in out, out)
    os.remove(d + "/gaming/broken")
    with open(d + "/gaming/free", "w") as f:
        f.write("2000")
    code, out = tune(*both, "--dry-run")
    check("--dry-run keeps a PC whose card is only in use just now, and says why the tune would leave it out and who holds it", code == 0 and "LEFT OUT" not in out
          and "gaming  : NVIDIA GeForce RTX 3060" in out and "its card is in use (2000 of 6144 MiB free; on it: rustingstrata (4000 MiB))" in out and "needs no stop" in out, out)
    code, out = tune("gaming=me@gaming")
    check("... and the tune itself leaves it out, with the reason", code != 0 and "gaming  : LEFT OUT: its card is in use" in out, out)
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
    one = best.get("one_pc", {})
    check("the same work also runs on the fastest PC alone, and is compared", one.get("pc") == "gaming" and "gaming alone:" in out and "times as much" in out, out)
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

    # gaming now in a Docker container: a stand-in for docker that runs the line in the PC's own repository and logs what it was asked
    script(d + "/gaming/bin/docker", 'echo "$*" >> "$HOME/docker.log"\nif [ "$1" = inspect ]; then echo 127.0.0.1; exit 0; fi\nshift\nwhile [ "$1" != box ]; do shift; done\nshift\nexec "$@"\n')
    os.remove(d + "/gaming/rusting/start-tuned.sh")  # never tuned: the first phase goes through docker, too
    code, out = tune(*both, "--docker", "me@gaming=box:%s/gaming/bun-engine" % d, "--fresh")
    steps = open(d + "/gaming/docker.log").read() if os.path.exists(d + "/gaming/docker.log") else ""
    check("in a Docker container, all phases: the card is asked, tuned alone and then used together, each by docker exec",
          code == 0 and "gaming  : NVIDIA GeForce RTX 3060" in out and "[gaming] trying" in out and "pool_tune_pc.py about" in steps and "rusting tune --quick" in steps
          and "pool_tune_pc.py serve" in steps and "inspect -f" in steps and json.load(open(d + "/state/best.json")).get("finished"), out + steps)
    seen = steps.count("exec -it")
    code, out = tune("--dry-run")
    check("... and the PC stays in its container the next time, without saying so again", code == 0 and open(d + "/gaming/docker.log").read().count("exec -it") > seen, out)
    code, out = tune(*both, "--docker", "me@gaming=box:relative", "--dry-run")
    check("a wrong --docker is refused with an example", code != 0 and "USER@ADDRESS=CONTAINER:/REPOSITORY" in out, out)
    code, out = tune(*both, "--cluster", "--dry-run")
    check("--cluster does not go into a container", code != 0 and "does not go into a Docker container" in out, out)
    os.remove(d + "/state/docker.json")
    script(d + "/gaming/bin/docker", "echo 'Error: No such object: box' >&2; exit 1\n")
    code, out = tune(*both, "--docker", "me@gaming=box:%s/gaming/bun-engine" % d, "--dry-run")
    check("a container that does not answer leaves its PC out, with the reason", code == 0 and "gaming  : LEFT OUT: the container box on me@gaming: Error: No such object" in out, out)
    os.remove(d + "/state/docker.json")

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

    env["POOL_TUNE_PACE"] = "0.025"
    subprocess.run(mark(here + "/rusting/start-tuned.sh"), shell=True, check=True)  # this PC: tuned with --lossy already, its real tuner would run otherwise
    engines = lambda: "".join(open("%s/state/%s.log" % (d, n)).read() for n in ("laptop", "qwen"))
    code, out = tune(*both, "--lossy", "--fresh")
    again = all("--lossy" in open("%s/%s/tuned-alone" % (d, n)).read() for n in ("laptop", "gaming"))
    check("--lossy: PCs tuned without it are tuned again, and it says which answers can differ", code == 0 and again and "tuned without --lossy" in out
          and "answers : laptop: can differ from the usual ones with STRATA_SK=4" in out and "STRATA_SK=4" in engines(), out + engines())
    code, out = tune(*both, "--fresh")
    check("without --lossy again: the engines run without those settings", code == 0 and "STRATA_SK=4" not in engines() and "can differ" not in out, out + engines())

    about = lambda: subprocess.run([sys.executable, ROOT + "/scripts/pool/pool_tune_pc.py", "about"], env=env, capture_output=True, text=True, timeout=60).stdout
    before = about()
    subprocess.run("sed -i 's/^# x/# so far, the run is not finished: x/' %s/rusting/start-tuned.sh" % here, shell=True, check=True)
    after = about()
    check("a --lossy tuning that was cut short does not count: it goes on the next time", '"lossy": true' in before and '"lossy": false' in after, before + after)

print("%d failed" % len(failed))
sys.exit(bool(failed))
