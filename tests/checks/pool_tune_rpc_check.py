#!/usr/bin/env python3
"""bin/bun-engine cluster tune for one model over all PCs ("cluster pcs"): the real "cluster --rusting" with stand-ins for ssh, sshfs, nvidia-smi and the engine.
The engine only waits, and is faster with 3 chats, pieces of 1024 tokens and more layers on the third PC (with TEST_FIRST: with the third PC first), so it is
known what has to come out. No GPU, no model, no network.
It takes some 180 starts of the cluster: the parts that do not build on each other run two at once, each in a folder of its own. Each setting is measured
once here (POOL_TUNE_RUNS) and the start again only at the end (POOL_TUNE_AGAIN), or it would take longer than a check may: several runs, their median and
spread, and the start between the tries are in pool_tune_runs_check.py."""
import concurrent.futures
import glob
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
QWEN = "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
CHATS = {1: 1.0, 2: 1.4, 3: 2.1, 4: 1.1, 5: 1.1, 6: 1.1, 7: 1.1, 8: 1.1}  # what so many write together, against one alone
PIECES = {256: 0.6, 512: 1.0, 1024: 1.6, 2048: 1.6}  # how fast a prompt is read, against pieces of 512 tokens
TIMES = ("[12:00:00] rpc-times: 64 tokens written, 100.0 ms each (10.0 tok/s). Per token:\n"
         "[12:00:00] rpc-times:   this PC: 12.0 ms without waiting for a worker; CPU experts 3.0 ms; drive: 0.0 ms stalled, 0.00 MB read; 0 pages swapped in\n"
         "[12:00:00] rpc-times:   worker 127.0.0.1:50052: computes 20.0 ms, network 5.0 ms, does nothing for 80.0 ms; CPU experts 1.0 ms; drive: 0.0 ms stalled, 0.00 MB read; 2 pages swapped in")
failed, said = [], threading.Lock()


def check(name, ok, note=""):
    with said:
        print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)[-4000:]), flush=True)
    if not ok:
        failed.append(name)


def script(path, text):
    with open(path, "w") as f:
        f.write("#!/bin/sh\n" + text)
    os.chmod(path, 0o755)


def engine(args):
    """the stand-in for RustingStrata, both its server and its worker"""
    flag = lambda name, usual: args[args.index(name) + 1] if name in args else usual
    stages = ["STRATA_RPC_STAGES=%s" % os.environ["STRATA_RPC_STAGES"]] if os.environ.get("STRATA_RPC_STAGES") else []
    stages += ["STRATA_SK=4"] if os.environ.get("STRATA_SK") == "4" else []  # "cluster tune --lossy"
    print(" ".join(args + stages), file=open(os.environ["LOG"], "a"), flush=True)
    on, of = {"gaming": (1500, 1500), "laptop": (1800, 2500)}.get(os.environ.get("THERE"), (1200, 2000))  # experts on the card, of its layers
    print("[12:00:00] GPU memory: 900 MB for weights and state (KV 9 MB for 9 tokens, prefill 9 MB); plus %d of %d experts on the GPU in %d MB" % (on, of, on),
          file=sys.stderr if args[0] == "rpc-worker" else sys.stdout, flush=True)
    if args[0] == "rpc-worker":
        print("[12:00:00] listening on 127.0.0.1:50052", file=sys.stderr, flush=True)
        time.sleep(600)
    fast, chats, piece = float(os.environ.get("TEST_FAST", 40)), int(flag("--parallel", 1)), int(flag("--chunk", 512))
    if piece == 2048 and os.environ.get("TEST_NO_2048"):
        sys.exit("error: out of memory for pieces of 2048 tokens")
    split = [int(x) for x in flag("--split", "50,50").split(",")]
    layers = {41: 1.0, 49: 1.25}.get(split[1], 0.8) if len(split) == 3 else 0.8  # with three PCs only 49 % on the third one is better
    if len(split) == 3 and not flag("--rpc", "").startswith("127.0.0.1:50052,"):  # the third PC computes the first layers
        layers = (1.6 if split[0] == 58 else 1.4) if os.environ.get("TEST_FIRST") else 0.5
    if os.environ.get("TEST_LOSSY") and os.environ.get("STRATA_SK") == "4":  # a kernel that rounds differently is faster
        layers *= 1.5
    if os.environ.get("TEST_ALONE") and os.environ.get("STRATA_RPC_HANDOVER"):  # writing on one PC alone is faster
        layers = 2.5
    places, at_work, lock = threading.Semaphore(chats), [], threading.Lock()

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
            n = body["max_tokens"]
            with places:
                time.sleep(len(body["messages"][-1]["content"]) / 4 / (100 * layers * PIECES[piece]) / fast)
                with lock:
                    at_work.append(1)
                for _ in range(8):
                    time.sleep(n / 8 / (40 * layers * CHATS[len(at_work)] / len(at_work)) / fast)
                    self.wfile.write(b"data: %s\n\n" % json.dumps({"choices": [{"delta": {"content": "word " * (n // 8)}}]}).encode())
                    self.wfile.flush()
                with lock:
                    at_work.pop()
            if os.environ.get("STRATA_RPC_TIMES"):  # patch 71: as the engine that writes says it, while it writes
                print(TIMES, flush=True)
            self.wfile.write(b"data: %s\n\ndata: [DONE]\n\n" % json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}], "timings": {"predicted_n": n}}).encode())

    host, port = flag("--addr", "").split(":")
    server = ThreadingHTTPServer((host, int(port)), H)
    server.daemon_threads = True
    server.serve_forever()


if "--engine" in sys.argv:
    engine(sys.argv[sys.argv.index("--engine") + 1:])


def stand_ins(d):
    """a folder with the three PCs: this one (GTX 1660), "laptop" (RTX 2060, the files) and "gaming" (RTX 3060), all this PC seen through a stand-in for ssh"""
    home = d + "/home"
    for folder in (home + "/q4", d + "/bin"):
        os.makedirs(folder)
    os.symlink(ROOT, home + "/bun-engine")
    for name in (QWEN, QWEN.replace("00001", "00002")):
        open(home + "/q4/" + name, "w").close()
    script(d + "/engine", 'exec "%s" "%s" --engine "$@"\n' % (sys.executable, os.path.abspath(__file__)))
    # sleep: the tuner looks at what each PC uses every 0.05 s here (POOL_TUNE_PACE), which alone would keep a processor core busy
    script(d + "/bin/nvidia-smi", "case \"$*\" in *compute-apps*) exit;; *power.draw*) sleep 0.2; case \"$THERE\" in gaming) echo '150, 90, 9000, 12288, 1500, 70, P2';; laptop) echo '60, 90, 5900, 6144, 1500, 70, P2';; *) echo '80, 90, 5900, 6144, 1500, 70, P2';; esac; exit;; esac\n"
           "case \"$THERE\" in gaming) name='NVIDIA GeForce RTX 3060'; mib=12288;; laptop) name='NVIDIA GeForce RTX 2060'; mib=6144;; *) name='NVIDIA GeForce GTX 1660'; mib=6144;; esac\n"
           'case "$*" in *index,name*) echo "0, $name, $mib";; *index,memory.total*) echo "0, $mib";; *index,memory.free*) echo "0, 6000";; *index,memory.used*) echo "0, 100";; '
           '*index*) echo "0, $name, $mib";; *) echo "$name, $mib";; esac\n')
    script(d + "/bin/ssh", 'for last; do :; done\ncase "$*" in *me@gaming*) there=gaming; export SHARE_DIR="$HOME/share-gaming";; *) there=laptop;; esac\n'
           'cd "$HOME" && THERE=$there RUSTING_RAM_KB=16000000 RUSTING_AVAIL_KB=${RUSTING_AVAIL_KB:-15000000} exec sh -c "$last"\n')
    script(d + "/bin/sshfs", 'cd "$HOME" && for f in "${1#*:}"/*; do ln -s "$f" "$2/${f##*/}"; done\n')
    script(d + "/bin/fusermount3", 'rm -f "$2"/*\n')
    return home


def pool_file(d, **entry):
    with open(d + "/pools.json", "w") as f:
        json.dump({"pcs": {"files": "me@laptop", "helpers": ["me@gaming"]}, "pools": {"qwen": dict({"engine": "rusting", "gpus": [0]}, **entry)}}, f)


def read(file):
    try:
        with open(file) as f:
            return f.read()
    except OSError:
        return ""


def environment(d, home):
    env = dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], HOME=home, RUSTING_DIR=d + "/rusting", RUSTING_BIN=d + "/engine", LOG=d + "/engine.log", IN_NIX_SHELL="1",
               BUN_ENGINE_FREE_GIB="60", POOL_PCS=d + "/pcs.json", RUSTING_MODEL=home + "/q4/" + QWEN, RUSTING_RAM_GIB="16", POOLS_RAM_GIB="16", POOL_TUNE_DIR=d + "/state",
               BUN_ENGINE_STATE=d + "/cli", BUN_ENGINE_POOLS=d + "/pools.json", XDG_CACHE_HOME=d + "/cache", POOL_TUNE_PACE="0.025", POOL_TUNE_RUNS="1", POOL_TUNE_AGAIN="1000", BUN_ENGINE_WAIT="60", PYTHONDONTWRITEBYTECODE="1")
    for name in ("QUANT_NAME", "THERE", "SHARE_DIR", "Q4_HOST"):
        env.pop(name, None)
    return env


def left(d):
    """engines of this run's stand-in that still run (all of them have a file of its folder D among their words)"""
    return subprocess.run(["pgrep", "-f", "%s --engine .*%s/" % (os.path.abspath(__file__), d)], capture_output=True, text=True).stdout.split()


def whole_search(d, tune):
    """the first slice, the rest of the search, and then nothing more to measure"""
    best = lambda: json.loads(read(d + "/state/best.json") or "{}")
    log = lambda: read(d + "/engine.log").splitlines()
    servers = lambda: [x for x in log() if x.startswith("serve")]
    before = read(d + "/pools.json")
    code, out = tune("--dry-run")
    check("--dry-run: says over which PCs and what would be tried, and starts nothing", code == 0 and "me@gaming (helper)" in out and "me@laptop (model files)" in out
          and "chats at once" in out and "cluster --rusting me@laptop --helper me@gaming" in out and not log() and not os.path.exists(d + "/state/best.json"), out)
    code, out = tune("--minutes", "0.0001")
    check("a slice of --minutes: the start is measured, nothing more is tried, and it says so", code == 0 and len(servers()) == 1 and "minutes are used up" in out
          and best().get("finished") is False and read(d + "/pools.json") == before, out + read(d + "/state/rpc.log"))
    check("... and no engine is left, on any PC", not left(d), left(d))
    code, out = tune(TEST_NO_2048="1", STRATA_RPC_TIMES="1")
    found = best()
    want = found.get("settings") or {}
    check("right after the start: what worked with three PCs, then three stages, also with STRATA_RPC_STAGES=2", "--split 28,33,39" in servers()[1] and "--parallel 6" in servers()[1]
          and "STRATA_RPC_STAGES=1" in servers()[1] and "STRATA_RPC_STAGES=1" in servers()[2] and "STRATA_RPC_STAGES=2" in servers()[3], servers()[:5])
    check("... where the time of a token goes is said in one line for each PC", "per token: 100.0 ms" in out and "me@laptop  itself 12.0" in out
          and "this PC    computes 20.0, does nothing 80.0, network 5.0" in out, out)
    check("... one chat alone also without drafting, with the card's clock and state", "without drafting" in out and "1500 MHz (lowest 1500), 70 C, P2" in out, out)
    check("the next slice goes on and tries everything", code == 0 and found.get("finished") is True and len(servers()) > 10, out)
    check("... and keeps what is faster: 3 chats, pieces of 1024 tokens, 49 % of the layers on the third PC", want.get("users") == 3 and want.get("chunk") == 1024
          and want.get("without") == [] and (want.get("split") or ",,").split(",")[1] == "49", "%s\n%s" % (found, out))
    check("... no PC was left out in any try", all("--rpc 127.0.0.1:50052 " not in x for x in servers()) and "without me@" not in out, servers())
    check("... the third PC as the first one was tried, and the layers by speed and memory: the first PC gets what it computes while both others do",
          any("--rpc 127.0.0.1:50053,127.0.0.1:50052 " in x for x in servers()) and any("--split 28,68,4" in x for x in servers())
          and any("--split 58,15,27" in x for x in servers()), servers())
    check("... the layers by what each card holds are said and tried: by speed within the room, and every card equally full",
          "room for experts on the cards: this PC 1200, me@gaming 4276, me@laptop 1800; the model has 6000" in out
          and any("--split 20,50,30" in x for x in servers()) and any("--split 16,59,25" in x for x in servers()), "%s\n%s" % (out, servers()))
    check("... the start is measured once more at the end, to see drift", "again   : the start once more" in out and found.get("again"), out[-3000:])
    check("... up to 8 chats were tried", all(any("--parallel %d" % n in x for x in servers()) for n in (3, 4, 6, 8)), servers())
    check("... each try says how fast one chat writes alone and what each card drew", "one chat alone writes" in out
          and "watts under load: this PC 80, me@gaming 150, me@laptop 60" in out and "experts on its card: 1800 of 2500" in out, out)
    kept = glob.glob(d + "/state/rpc-failed-*.log")
    check("... a setting that does not start is said, its log is kept, and the search goes on", "failed:" in out and "out of memory" in out and "log of this try" in out
          and any("out of memory" in read(x) for x in kept), "%s\n%s" % (kept, out))
    cfg = json.loads(read(d + "/pools.json"))
    check("the result is in the model's entry of the pool file, the one before is kept", cfg["pools"]["qwen"].get("over_pcs") == dict({k: v for k, v in want.items() if v}, pcs=["me@laptop", "me@gaming"])
          and json.loads(read(d + "/pools.json.bak")) == json.loads(before), cfg)
    n, written = len(servers()), read(d + "/pools.json")
    code, out = tune(TEST_NO_2048="1")  # what failed once gets one more chance
    again = len(servers())
    code2, out2 = tune(TEST_NO_2048="1")
    check("again: nothing is measured twice; what failed gets one more chance and no third", code == 0 == code2 and again == n + 1 and len(servers()) == again
          and best().get("finished") is True and best().get("settings") == want and read(d + "/pools.json") == written, out + out2)


def first_wins(d, tune, env):
    """the third PC in front is what is faster: kept, written into the pool file, and the pool starts the model so"""
    pool_file(d)
    code, out = tune("--fresh", TEST_FIRST="1")
    found = json.loads(read(d + "/state/best.json") or "{}").get("settings") or {}
    entry = json.loads(read(d + "/pools.json"))["pools"]["qwen"].get("over_pcs", {})
    r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "cluster", "plan", d + "/pools.json"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    # the stand-in is as fast with every division that gives the first PC its 58 % ("lanes"); with one run each, chance may keep another one of them
    split = str(found.get("split"))
    check("the third PC first is kept when it is faster, with its layers", code == 0 and found.get("first") == "me@gaming" and (split == "lanes" or split.startswith("58,"))
          and entry.get("first") == "me@gaming" and "--first me@gaming" in r.stdout and "--split %s" % split in r.stdout and not left(d), "%s\n%s\n%s" % (out, entry, r.stdout))


def writing_alone(d, home, tune, env):
    """the PC with the files writing alone (--hand-over): kept when faster, with what to do when its RAM is short; not measured while it is short"""
    pool_file(d)
    code, out = tune("--fresh", TEST_ALONE="1")
    found = json.loads(read(d + "/state/best.json") or "{}").get("settings") or {}
    entry = json.loads(read(d + "/pools.json"))["pools"]["qwen"].get("over_pcs", {})
    r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "cluster", "plan", d + "/pools.json"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    check("writing alone is kept when it is faster, with the split for a start where the RAM is short", code == 0 and found.get("handover") is True and entry.get("handover") is True
          and found.get("other_split") and "writes alone" in out and "--hand-over" in r.stdout and "--else-split %s" % found["other_split"] in r.stdout and not left(d),
          "%s\n%s\n%s" % (out, entry, r.stdout))
    model = home + "/q4/" + QWEN
    os.truncate(model, 6 << 30)  # sparse: the PC with the files (a 6 GB card) then needs about 2 GiB of RAM for it
    pool_file(d)
    open(env["LOG"], "w").close()
    code, out = tune("--fresh", TEST_ALONE="1", RUSTING_AVAIL_KB="3000000")
    state = json.loads(read(d + "/state/rpc-state.json") or "{}")
    found = json.loads(read(d + "/state/best.json") or "{}").get("settings") or {}
    check("with too little RAM free there it is not measured, said so, and not counted as failed", code == 0 and "has too little RAM free for --hand-over" in out and "would stay in its RAM, where 2.9 are free" in out
          and not found.get("handover") and not any("handover" in x for x in list(state.get("tries", {"handover": []})) + list(state.get("failed", {})) if state["tries"].get(x))
          and not left(d), out)
    open(env["LOG"], "w").close()
    code, out = tune(TEST_ALONE="1")
    found = json.loads(read(d + "/state/best.json") or "{}").get("settings") or {}
    check("... and the same command tries it again when there is room", code == 0 and found.get("handover") is True and not left(d), out)
    os.truncate(model, 0)


def helper_busy(d, home, tune, env):
    """a game on the third PC: before the start, and in the middle of a try"""
    hold = home + "/share-gaming/hold/pause"
    os.makedirs(os.path.dirname(hold), exist_ok=True)
    playing = lambda: open(hold, "w").write('{"text": "a game is on", "until": null}')
    pool_file(d)
    before = read(d + "/pools.json")
    playing()
    code, out = tune("--fresh")
    best = json.loads(read(d + "/state/best.json") or "{}")
    check("a helper with a game at the start: not a measurement, said so; nothing kept or written", code == 0 and "not measured: a helper did not take part" in out
          and "a game is on" in out and best.get("finished") is False and best.get("settings") is None and read(d + "/pools.json") == before and not left(d), out)
    os.remove(hold)
    open(env["LOG"], "w").close()
    p = subprocess.Popen([sys.executable, ROOT + "/bin/bun-engine", "cluster", "tune", "--fresh", "--fill", "1200"], env=dict(env, TEST_FAST="6"), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    watchdog = threading.Timer(200, os.killpg, (p.pid, signal.SIGKILL))
    watchdog.start()
    until = time.time() + 60
    while "serve " not in read(env["LOG"]) and time.time() < until:
        time.sleep(0.2)
    time.sleep(2)
    playing()
    out = p.communicate(timeout=220)[0]
    watchdog.cancel()
    os.remove(hold)
    time.sleep(1)
    check("a game that starts during a try: that try does not count, and the slice ends", p.returncode == 0 and "not measured: a helper did not take part" in out
          and "best.json" not in out and read(d + "/pools.json") == before and not left(d), out + str(left(d)))


def during_a_try(d, env, sign):
    """starts the tuner, sends it SIGN while the engines run: (exit code, output)"""
    open(env["LOG"], "w").close()
    p = subprocess.Popen([sys.executable, ROOT + "/bin/bun-engine", "cluster", "tune", "--fresh", "--fill", "1200"], env=dict(env, TEST_FAST="6"), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    watchdog = threading.Timer(120, os.killpg, (p.pid, signal.SIGKILL))
    watchdog.start()
    until = time.time() + 60
    while "serve " not in read(env["LOG"]) and time.time() < until:
        time.sleep(0.2)
    time.sleep(2)
    p.send_signal(sign)
    out = p.communicate(timeout=120)[0]
    watchdog.cancel()
    return p.returncode, out


def interrupted(d, env):
    code, out = during_a_try(d, env, signal.SIGINT)
    check("Ctrl-C: ends with 130, and every engine on every PC ends with it", code == 130 and "goes on from here" in out and not left(d) and not os.listdir(d + "/rusting/other-pc"),
          out + str(left(d)))
    code, out = during_a_try(d, env, signal.SIGKILL)
    until = time.time() + 30
    while left(d) and time.time() < until:
        time.sleep(0.2)
    check("a tuner that is killed takes the engines with it", code == -signal.SIGKILL and not left(d), out + str(left(d)))
    for pid in left(d):
        os.kill(int(pid), signal.SIGKILL)  # a failed try leaves none behind


def by_hand(d, tune, env):
    """what the pool starts with an earlier result, and what was typed into the pool file"""
    def plan():
        r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "cluster", "plan", d + "/pools.json"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        return r.returncode, r.stdout

    found = {"pcs": ["me@laptop", "me@gaming"], "users": 3, "split": "14,49,37", "chunk": 1024}
    pool_file(d, over_pcs=found)
    code, out = plan()
    check("the pool starts the model with what was found", code == 0 and all(x in out for x in ("--helper me@gaming", "--split 14,49,37", "--chunk 1024", "--users 3", "up to 3 chats")), out)
    pool_file(d, over_pcs=dict(found, split="40,60", without=["me@gaming"]))
    code, out = plan()
    check("a result that leaves a PC out does not count: every PC computes, and it is said", code == 0 and "--helper me@gaming" in out and "--split 40,60" not in out
          and "leaves a PC out and is not used" in out, out)
    code, out = tune("--dry-run")
    check("... --dry-run says that a run would take it out, and changes nothing", code == 0 and "takes it out" in out and "over_pcs" in read(d + "/pools.json"), out)
    pool_file(d, over_pcs=dict(found, stages=2))
    code, out = plan()
    check("a result with STRATA_RPC_STAGES=2 starts so", code == 0 and "--stages" in out and "--set STRATA_RPC_STAGES=2" in out, out)
    r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "cluster", "--rusting", "me@laptop", "--helper", "me@gaming", "--dry-run"], env=dict(env, STRATA_RPC_TIMES="1"),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    check("STRATA_RPC_TIMES reaches the PC that writes, which ssh gives no variable", r.returncode == 0 and "STRATA_RPC_TIMES=1 bin/bun-engine rusting run" in r.stdout.replace("\'", ""), r.stdout)
    pool_file(d, over_pcs=dict(found, pcs=["me@laptop"]))
    code, out = plan()
    check("a result found with other PCs does not count", code == 0 and "--users" not in out and "up to 4 chats" in out and "--split" not in out and "--helper me@gaming" in out, out)
    pool_file(d, chats=2, args=["--split", "30,40,30"], over_pcs=dict(found, without=["me@gaming"]))
    code, out = plan()
    check("\"chats\" and --split typed by hand win over what was found", code == 0 and "--split 30,40,30" in out and "--helper me@gaming" in out and "--users 2" in out
          and "14,49,37" not in out, out)
    code, out = tune("--dry-run")
    check("... and the tuner does not try them", code == 0 and "not tried: how many chats" in out and "not tried: how the layers" in out and "pieces of a prompt" in out
          and "without each helper" not in out and "chats at once," not in out, out)
    pool_file(d, chats=4)
    code, out = tune("--dry-run")
    check("\"chats\": 4: every try has 4 long chats, as many as are answered at once", code == 0 and "with 4 long chats" in out, out)
    pool_file(d, over_pcs=dict(found, handover=True, other_split="20,40,40"))
    code, out = plan()
    check("a result with writing alone starts so, with the other split beside it", code == 0 and "--hand-over" in out and "--else-split 20,40,40" in out, out)
    pool_file(d, args=["--split", "30,40,30"], over_pcs=dict(found, handover=True, other_split="20,40,40"))
    code, out = plan()
    check("... but not where --split was typed by hand", code == 0 and "--hand-over" not in out and "--else-split" not in out, out)
    pool_file(d, args=["--kv-store", "off"])
    code, out = plan()
    check("--kv-store in \"args\" is an option of the cluster, not of the engine", code == 0 and "--kv-store off" in out and "-- --kv-store" not in out, out)
    pool_file(d, over_pcs={"users": "many"})
    code, out = plan()
    check("an \"over_pcs\" that cannot be read is named", code != 0 and "remove it" in out, out)
    pool_file(d)
    code, out = tune("--copies", "--dry-run")
    check("--copies: the tuner for copies as before", code != 0 and "which PCs?" in out, out)
    code, out = tune("--cluster")
    check("an option that is for copies says so", code != 0 and "add --copies" in out, out)


def lossy(d, tune, env):
    """--lossy: a switch with which answers can differ is kept where faster, named, used by the pool's start, and gone after a tuning without it"""
    pool_file(d)
    open(env["LOG"], "w").close()
    code, out = tune("--fresh", "--lossy", TEST_LOSSY="1")
    entry = lambda: json.loads(read(d + "/pools.json"))["pools"]["qwen"].get("over_pcs", {})
    plan = lambda: subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "cluster", "plan", d + "/pools.json"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120).stdout
    said = plan()
    check("--lossy: the faster switch that changes answers is kept, on every PC, and the result says so", code == 0 and entry().get("lossy", {}).get("STRATA_SK") == "4"
          and "answers can differ from the usual ones with: STRATA_SK=4" in out and "STRATA_SK=4" in read(env["LOG"]) and not left(d), "%s\n%s" % (out, entry()))
    check("... and the pool starts the model with it and warns", "--lossy-set STRATA_SK=4" in said and "warning : qwen: answers can differ" in said, said)
    open(env["LOG"], "w").close()
    code, out = tune(TEST_LOSSY="1")
    check("a tuning without --lossy tries none of them and takes the kept one out", code == 0 and "lossy" not in entry() and "STRATA_SK" not in out
          and "STRATA_SK=4" not in read(env["LOG"]) and "--lossy-set" not in plan(), "%s\n%s" % (out, entry()))


def no_drop(d, tune):
    """no try leaves a PC out; --allow-drop measures without one and only says it; an earlier result that left one out goes (#134)"""
    sys.path.insert(0, ROOT + "/scripts")
    import script_folders  # noqa: F401
    import pool_tune as P
    import pool_tune_rpc as R
    gone = {}
    for allowed in (False, True):
        labels = []

        class T:
            a = type("A", (), {"allow_drop": allowed, "compare": True, "lossy": False, "dry_run": False})
            helpers, best, pcs, extra, kept = ["one", "two"], dict(R.START), {"files": "three"}, {}, []
            go = lambda self, label, waits=False, **change: labels.append((label, change)) and False
            measure = lambda self, label, config: labels.append((label, config)) and None
            names = lambda self, config: []
            room = layers = lambda self, config: None
        R.tries(T(), {"split"} if not allowed else {"split", "first"}, 4)
        gone[allowed] = [x for x in labels if x[1].get("without")]
    check("no try leaves a PC out; --allow-drop measures without each and without all helpers", not gone[False] and len(gone[True]) == 3, gone)
    old = {"pcs": ["me@laptop", "me@gaming"], "without": ["me@gaming"]}
    pool_file(d, over_pcs=old)
    code, out = tune("--fresh", "--minutes", "0.0001")
    cfg = json.loads(read(d + "/pools.json"))
    check("... an earlier result that left one out goes before anything is measured, the file before is kept", code == 0 and "over_pcs" not in cfg["pools"]["qwen"]
          and "left out me@gaming" in out and json.loads(read(d + "/pools.json.bak"))["pools"]["qwen"]["over_pcs"] == old and not left(d), "%s\n%s" % (out, cfg))
    open(d + "/engine.log", "w").close()
    code, out = tune("--fresh", "--allow-drop")
    best = json.loads(read(d + "/state/best.json") or "{}")
    check("--allow-drop: measured without the helper and said; neither best.json's settings nor the pool file leave it out", code == 0 and "advice  : without me@gaming" in out
          and any("--rpc 127.0.0.1:50052 " in x for x in read(d + "/engine.log").splitlines()) and best["settings"].get("without") == [] and "me@gaming" in best.get("dropped", {})
          and "without" not in read(d + "/pools.json") and not left(d), "%s\n%s" % (out[-4000:], best))
    code, out = tune("--keep-all", "--dry-run")
    code2, out2 = tune("--keep-all", "--allow-drop", "--dry-run")
    check("--keep-all is still taken, also beside --allow-drop", code == 0 == code2 and "without each helper" not in out and "without each helper" in out2, out + out2)


def bench_load(d):
    """bin/bun-engine bench --load: the tune's work against what runs, through the pool's own address"""
    import pools
    port = pools.users.free_port()
    env = dict(os.environ, LOG=d + "/engine.log", TEST_FAST="400")
    proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--engine", "serve", "--addr", "127.0.0.1:%d" % port], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    door = pools.gate(("127.0.0.1", 0), {"qwen": port}, {"qwen": True}, True, ready={"qwen"}, among={"all": ["qwen"]})
    door.RequestHandlerClass.desk.book.say = lambda *_, **__: None
    threading.Thread(target=door.serve_forever, daemon=True).start()
    try:
        time.sleep(1)
        r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "bench", "--load", "http://127.0.0.1:%d/v1" % door.server_address[1], "--fill", "1200"],
                           env=dict(os.environ, BUN_ENGINE_STATE=d + "/cli3", POOL_TUNE_PACE="0.025"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        check("bench --load: the same work against what runs, twice, with the three figures", r.returncode == 0 and "6 long chats" in r.stdout and '"all"' in r.stdout
              and r.stdout.count("a short question waits") == 3 and "mean    :" in r.stdout, r.stdout)
    finally:
        door.shutdown()
        door.server_close()
        proc.kill()


def the_job(d):
    """the web page's job while the cluster runs: the pool stops for it and starts again"""
    os.environ.update(BUN_ENGINE_STATE=d + "/cli2", BUN_ENGINE_POOLS=d + "/pools.json")
    sys.path.insert(0, ROOT + "/scripts")
    import script_folders  # noqa: F401
    import cli_jobs
    cli_jobs.alive = lambda name: [1] if name == "pool" else []
    cli_jobs.load = lambda name: {"port": 8123, "typed": []} if name == "pool" else None
    steps = [(s["words"], s.get("always", False)) for s in cli_jobs.steps_of("pooltune", "", [], True)]
    check("the job \"pooltune\" with --restart: stops the cluster, tunes, starts it again also after an error",
          steps == [(["stop", "pool"], False), (["pool", "tune"], False), (["start", "pool", "--no-wait"], True)], steps)
    try:
        cli_jobs.steps_of("pooltune", "", [], False)
        said = ""
    except SystemExit as e:
        said = str(e)
    check("... and without it says what to add", "--restart" in said, said)


def part(*steps):
    """these steps one after the other, with stand-ins, a pool file and a state of their own"""
    with tempfile.TemporaryDirectory() as d:
        home = stand_ins(d)
        env = environment(d, home)
        pool_file(d)

        def tune(*args, **more):
            fill = [] if "--dry-run" in args or "--cluster" in args else ["--fill", "1200"]
            r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "cluster", "tune", *args, *fill], env=dict(env, **more), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=600)
            return r.returncode, r.stdout

        for step in steps:
            step(d, home, tune, env)


def main():
    parts = [[lambda d, home, tune, env: whole_search(d, tune)],
             [lambda d, home, tune, env: first_wins(d, tune, env)],
             [writing_alone],
             [helper_busy, lambda d, home, tune, env: interrupted(d, env), lambda d, home, tune, env: by_hand(d, tune, env)],
             [lambda d, home, tune, env: lossy(d, tune, env)]]
    # two, not all: the parts measure times of fractions of a second, and with all five at once on two threads each took longer and the check of the third PC first failed
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for done in [pool.submit(part, *steps) for steps in parts]:
            done.result()  # a part that broke off fails the check
    part(lambda d, home, tune, env: no_drop(d, tune), lambda d, home, tune, env: bench_load(d))
    part(lambda d, home, tune, env: the_job(d))  # by itself: it changes the environment of this process
    print("%d failed" % len(failed))
    sys.exit(bool(failed))


main()
