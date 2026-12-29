#!/usr/bin/env python3
"""Check of several chats at once in the pool (scripts/pool/pools_chats.py, issue #59): how many places a model gets, how they open and close, a pool with stand-ins for the engines and for
nvidia-smi. No engine, no card, no model. Half a minute."""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:900]), flush=True)


def stand_in(a):
    """an engine that is ready at once and takes "seconds" for an answer"""
    class Engine(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def do_POST(self):
            time.sleep(json.loads(self.rfile.read(int(self.headers["Content-Length"]))).get("seconds", 0))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'data: {"choices": [{"delta": {"content": "hello"}}]}\n\ndata: [DONE]\n\n')
    http.server.ThreadingHTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), Engine).serve_forever()


def numbers():
    """how many places a model gets, and what of its options stays"""
    import pools
    import pools_chats as P
    import pools_plan
    import rusting_options as R
    check("what fits a card is what the engine took on the simulated one", [R.chats_fit(*x) for x in ((6144, 262144), (12288, 262144, "q8"), (12288, 131072, "q8"), (12288, 65536, "q8"))] == [3, 1, 2, 5])
    check("2 on a small card, up to 4 above, 2 beside another big model", [P.by_itself(m, 262144, g, a) for m, g, a in ((6144, 15, True), (6144, 64, True), (12288, 23, True), (12288, 64, False))] == [2, 2, 4, 2])
    pools_plan.ram_gib = lambda: 31.0
    pools_plan.rusting_tuned = lambda cards: []
    phys = [(0, [i]) for i in range(8)]

    def job(m, **top):
        return pools.plan({"pools": {"q": dict({"engine": "rusting", "gpus": [0]}, **m)}, **top}, {0: 12288, 1: 6144}, 0, phys)[0][0]
    words = lambda *a, **k: " ".join(job(*a, **k)["cmd"]).split("rusting run ")[1]
    check("by itself: so many places, and the draft layer for a chat that writes alone", "--parallel 4 --mtp 1" in words({}) and "--parallel 2 --mtp 1" in words({"gpus": [1]}), words({}))
    check("\"chats\": for all, for one model, \"--parallel\" of one's own before both", [job(*x[:1], **x[1])["chats"] for x in (({}, {"chats": 1}), ({"chats": 3}, {"chats": 1}), ({"args": ["--parallel", "6"], "chats": 3}, {}))] == [1, 3, 6]
          and "--parallel" not in words({}, chats=1))
    check("what only one chat can use, and Muse, stay with one", [job({"args": a})["chats"] for a in (["--specfit"], ["--muse"], ["--dflash", "x"])] == [1, 1, 1])
    pools_plan.rusting_tuned = lambda cards: ["--mtp", "2", "--specfit", "--chunk", "1024", "--set", "STRATA_CACHE_DRAFT=2", "--set", "STRATA_QSA_PAR=1"]
    check("tuned for one chat: the drafts that only one can use are left out, the rest stays", all(x in words({}) for x in ("--chunk 1024", "--parallel 4", "--mtp 1", "STRATA_QSA_PAR=1")) and "--specfit" not in words({})
          and "CACHE_DRAFT" not in words({}), words({}))
    pools_plan.rusting_tuned = lambda cards: ["--mtp", "0"]
    check("... no draft layer where the tuning found it slower", "--mtp 0" in words({}), words({}))
    for m in ({"chats": 0}, {"chats": 9}, {"chats": "x"}, {"engine": "strata", "chats": 2}, {"args": ["--muse"], "chats": 2}):
        try:
            job(m)
            check("refused: %s" % m, False)
        except SystemExit as e:
            check("refused: %s" % m, '"chats" is' in str(e), e)


def places():
    """they open when somebody comes and there is RAM, and close after a while"""
    import pools_chats as P
    free, said = [9.0], []
    p = P.Places(lambda: free[0], lambda text, flush: said.append(text))
    p.follow("q", 6, 262144, 31)
    check("2 are open at first, a third chat opens 4, a fifth 6", p.may("q", 1) and p.shown("q", 1)["open"] == 2 and p.may("q", 2) and p.shown("q", 2)["open"] == 4 and p.may("q", 4) and p.shown("q", 4) == {"busy": 4, "open": 6, "most": 6}
          and said == ["chats   : q now answers up to 4 at once", "chats   : q now answers up to 6 at once"], said)
    check("with all of them open further requests go to the engine's own queue", p.may("q", 9))
    p.follow("q", 4, 262144, 31)
    free[0] = 1.5
    check("no RAM for two more windows: the third chat has to wait, the second not", p.may("q", 1) and not p.may("q", 2))
    free[0] = 9
    now, P.time.monotonic = P.time.monotonic, lambda: 1e9
    p.may("q", 2)
    p.calm({"q": 3})
    P.time.monotonic = lambda: 1e9 + 100
    p.calm({"q": 1})
    early = p.shown("q", 1)["open"]
    P.time.monotonic = lambda: 1e9 + 121
    p.calm({"q": 1})
    check("two minutes with at most two chats: two places again", early == 4 and p.shown("q", 1)["open"] == 2)
    P.time.monotonic = now
    p.there("far", 2)
    p.calm({})
    check("a server on another PC says its number itself", p.shown("far", 1) == {"busy": 1, "open": 2, "most": 2} and p.full("far", 2) and not p.full("far", 1) and p.may("far", 5))


def pool(d):
    """the whole pool: two cards, a Qwen4 on each, one name for both; the second starts when the first is full"""
    os.makedirs(d + "/bin")
    with open(d + "/bin/nvidia-smi", "w") as f:
        f.write("#!/bin/sh\ncase \"$*\" in *memory.used,memory.total*) echo '0, 100, 6144'; echo '1, 100, 6144';; *index,name,memory.total*) echo '0, NVIDIA GeForce GTX 1660, 6144'; echo '1, NVIDIA GeForce RTX 2060, 6144';; "
                "*) echo '0, 6144'; echo '1, 6144';; esac\n")
    os.chmod(d + "/bin/nvidia-smi", 0o755)
    port = __import__("users").free_port()
    file = d + "/pools.json"
    with open(file, "w") as f:
        json.dump({"port": port, "auto": {"idle": 1, "wait": 20}, "pools": {"a": {"engine": "rusting", "gpus": [0]}, "b": {"engine": "rusting", "gpus": [1], "off": True}, "all": {"among": ["a", "b"]}}}, f)
    env = dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=file, POOLS_RAM_GIB="64", RUSTING_DIR=d + "/rusting", USERS_FILE=d + "/users.json", BUN_ENGINE_STOP_WAIT="3",
               POOLS_LAUNCH="%s %s --stand-in" % (sys.executable, os.path.abspath(__file__)), POOLS_BEAT="0.3")
    cli = lambda *a: subprocess.run([ROOT + "/bin/bun-engine", *a], capture_output=True, text=True, env=env, timeout=90)
    state = lambda: json.loads(cli("status", "--json").stdout)["pool"]
    done = []

    def ask(seconds, model="all"):
        r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps({"model": model, "stream": True, "seconds": seconds, "messages": [{"role": "user", "content": "%s" % time.time()}]}).encode())
        done.append(LOCAL.open(r, timeout=60).read())

    started = cli("start", "pool")
    try:
        check("the pool starts", started.returncode == 0, started.stdout + started.stderr)
        both = [threading.Thread(target=ask, args=(6,)) for _ in range(3)]
        for t in both:
            t.start()
            time.sleep(0.3)
        until, seen = time.time() + 12, {}
        while time.time() < until and not (seen := {m["name"]: m["chats"] for m in state()["models"]}).get("b"):
            time.sleep(0.3)
        now = state()["chats"]
        check("both places of the only model are taken: the next model of the name starts beside it, and the pool has 4 places", seen.get("b") and now["most"] == 4 and now["busy"] >= 2, (seen, now))
        for t in both:
            t.join()
        check("every chat got its answer", len(done) == 3 and all(b"hello" in x for x in done), done)
        time.sleep(1)  # the pool writes down what runs three times a second
        r = cli("pool", "chats")
        check("\"pool chats\" says what holds", r.returncode == 0 and "a          0 now, 2 of 2 places open" in r.stdout and "set     : auto" in r.stdout, r.stdout + r.stderr)
        r = cli("pool", "chats", "1")
        end = time.time() + 15
        while time.time() < end and state()["chats"]["most"] != 2:
            time.sleep(0.3)
        check("\"pool chats 1\": one after the other again, the models start anew", r.returncode == 0 and state()["chats"] == {"set": 1, "has": True, "busy": 0, "open": 2, "most": 2}, (r.stdout + r.stderr, state()["chats"]))
        r = cli("pool", "chats", "3", "a")
        with open(file) as f:
            check("... or a number for one model", r.returncode == 0 and json.load(f)["pools"]["a"]["chats"] == 3, r.stdout + r.stderr)
        r = cli("pool", "chats", "12")
        check("... a wrong one is refused", r.returncode != 0 and "1 to 8" in r.stderr, r.stderr)
    finally:
        cli("stop", "pool")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stand-in"]:
        stand_in(sys.argv[2:])
    numbers()
    places()
    with tempfile.TemporaryDirectory() as folder:
        pool(folder)
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)
