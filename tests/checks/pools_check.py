#!/usr/bin/env python3
"""Check of scripts/pool/pools.py without GPUs, boards or models: the plan, and "up" with small stand-in servers. python3 tests/checks/pools_check.py"""
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/../../scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path

if sys.argv[1:2] == ["--fake"]:  # a stand-in engine: says which pool it is and what it was given
    args = sys.argv[2:]
    port = int(args[args.index("--port") + 1])

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, value):
            data = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send({"status": "ok"})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send({"args": args, "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"), "cpus": sorted(os.sched_getaffinity(0))})

    HTTPServer(("127.0.0.1", port), Fake).serve_forever()

import pools  # noqa: E402
import pools_plan  # noqa: E402  the parts of pools.py: a name is replaced in the file that has it
import pools_server  # noqa: E402

PHYS = [(0, [i]) for i in range(8)]
failed = 0


def check(name, ok, *notes):
    global failed
    failed += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "".join("\n" + str(n) for n in notes)))


def pools_plan_error(cfg):
    try:
        pools_plan.check_spread(cfg)
    except SystemExit as e:
        return e


def refused(cfg, text, gpus=(0, 1), boards=4):
    try:
        pools.plan({"pools": cfg}, {g: 6144 for g in gpus}, boards, PHYS)
    except SystemExit as e:
        return text in str(e)
    return False


jobs, _ = pools.plan({"pools": {"a": {"engine": "cluster", "gpus": [0], "boards": 2, "cores": 3}, "b": {"engine": "muse", "gpus": [1], "boards": 1},
                                "c": {"engine": "board", "boards": 1}}}, {0: 6144, 1: 6144}, 4, PHYS)
a, b, c = jobs
check("boards are handed out one after the other", [j["boards"] for j in jobs] == [[0, 1], [2], [3]]
      and b["env"]["BUN_ENGINE_FPGA"] == "--fpga --fpga-first 2" and "--fpga-first 3" in c["env"]["EXTRA_ARGS"])
check("every pool sees only its GPU", [a["env"]["CUDA_VISIBLE_DEVICES"], b["env"]["CUDA_VISIBLE_DEVICES"], c["env"]["CUDA_VISIBLE_DEVICES"]] == ["0", "1", ""])
cpus = [set(j["cpus"].split(",")) for j in jobs]
check("no core is in two pools, none is lost", sum(map(len, cpus)) == 8 == len(set().union(*cpus)) and a["cores"] == 3)
two, _ = pools.plan({"pools": {"qwen": {"engine": "strata", "gpus": [0]}, "qwen2": {"engine": "strata", "gpus": [1]}}}, {0: 6144, 1: 6144}, 0, PHYS)
check("two Strata models share one setup, each with its own instance", [j["env"]["STRATA_INSTANCE"] for j in two] == ["qwen", "qwen2"])
one, _ = pools.plan({"pools": {"qwen": {"engine": "strata", "gpus": [0]}, "b": {"like": "qwen"}, "c": {"like": "qwen"}}}, {0: 6144}, 0, PHYS)
check("copies make one server with that many users", len(one) == 1 and "--parallel 3" in " ".join(one[0]["cmd"]) and one[0]["spec"]["copies"] == 2)
check("a copy of a model that is not loaded is refused", refused({"a": {"engine": "muse", "gpus": [0], "off": True}, "b": {"like": "a"}}, "is a copy of"))
file = {"port": 1, "pools": {"q": {"engine": "rusting", "gpus": [1], "args": ["--mtp", "1", "--ctx", "65536", "--", "--x"], "env": {"QUANT_NAME": "UD-IQ2_XXS", "STRATA_X": "1"}},
                             "s": {"engine": "strata", "gpus": [0]}, "c": {"like": "s"}, "m": {"engine": "muse", "gpus": [2], "args": ["--strata", "--ctx", "8192"]},
                             "r": {"engine": "rusting", "gpus": [2], "args": ["--muse", "--ctx", "4096"], "off": True},
                             "far": {"url": "http://a:1"}, "off": {"engine": "rusting", "gpus": [2], "args": ["--mtp", "1"], "off": True}}}
before = json.dumps(file)
new, notes = pools.on_llama(file)
jobs = {j["name"]: j for j in pools.plan(new, {0: 6144, 1: 6144, 2: 12288}, 0, PHYS)[0]}
check("--llama: every Qwen4 on llama.cpp with the settings of \"start qwen --llama\", its own window and quant kept", set(jobs) == {"q", "s", "m"}
      and jobs["q"]["cmd"][-7:] == ["cluster", "--llama", "--mtp", "--ctx", "65536", "--port", "{port}"] and jobs["q"]["env"]["QUANT_NAME"] == "UD-IQ2_XXS" and "STRATA_X" not in jobs["q"]["env"]
      and jobs["s"]["cmd"][-7:] == ["--users", "2", "--mtp", "--ctx", "262144", "--port", "{port}"] and jobs["q"]["env"]["CUDA_VISIBLE_DEVICES"] == "1")
check("... Muse too, servers elsewhere stay, the file is untouched", new["pools"]["r"] == {"engine": "muse", "gpus": [2], "off": True, "args": ["--ctx", "4096"]} and jobs["m"]["cmd"][-5:] == ["muse", "--ctx", "8192", "--port", "{port}"] and new["pools"]["far"] == {"url": "http://a:1"} and json.dumps(file) == before)
check("... and what is left out is said, for loaded models", notes == ["q: on llama.cpp now, without --mtp 1 -- --x STRATA_X=1"])
check("the standard engine of the pool is RustingStrata", pools.STANDARD == "rusting" == pools.ENGINES[0] and {p["engine"] for p in pools.EXAMPLE["pools"].values()} == {"rusting"})
pools_plan.rusting_tuned = lambda cards: ["--mtp", "1", "--", "--x"]
one, _ = pools.plan({"pools": {"qwen": {"engine": "rusting", "gpus": [1]}, "b": {"like": "qwen"}}}, {0: 6144, 1: 6144}, 0, PHYS)
alone, _ = pools.plan({"pools": {"qwen": {"engine": "rusting", "gpus": [1]}}}, {0: 6144, 1: 6144}, 0, PHYS)
check("RustingStrata: its card, its cores, the tuned options, two chats at once, and copies on the same server",
      " ".join(one[0]["cmd"]).endswith("rusting run --main 1 --threads 8 --parallel 2 --mtp 1 --port {port} -- --x") and one[0]["chats"] == 2 and one[0]["env"]["RUSTING_INSTANCE"] == "qwen"
      and "CUDA_VISIBLE_DEVICES" not in one[0]["env"] and len(one) == 1 and pools.stays(alone[0], one[0]))
two, _ = pools.plan({"pools": {"a": {"engine": "rusting", "gpus": [0], "args": ["--threads", "3"]}, "b": {"engine": "rusting", "gpus": [1], "args": ["--ctx", "65536"]}}}, {0: 6144, 1: 6144}, 0, PHYS)
check("... own options win over the tuned ones; two cards, two servers", [" ".join(j["cmd"]).split("rusting run ")[1] for j in two]
      == ["--main 0 --parallel 2 --mtp 1 --threads 3 --port {port}", "--main 1 --threads 4 --parallel 2 --mtp 1 --ctx 65536 --port {port}"])
import tempfile  # noqa: E402
with tempfile.NamedTemporaryFile("w") as start:  # as "rusting tune --lossy" writes it
    start.write("#!/usr/bin/env bash\n# x (--lossy)\nBUN_ENGINE_LOSSY='STRATA_SK=4; --tail-skip 6' exec x rusting run \"$@\"\n")
    start.flush()
    real, pools_plan.tuned_file = pools_plan.tuned_file, lambda cards: start.name
    marked, warned = pools.plan({"pools": {"qwen": {"engine": "rusting", "gpus": [1]}}}, {0: 6144, 1: 6144}, 0, PHYS)
    pools_plan.tuned_file = real
check("a PC tuned with --lossy: the model says which answers can differ; --tail-skip not with two chats at once",
      marked[0]["env"]["BUN_ENGINE_LOSSY"] == "STRATA_SK=4" and any("answers can differ" in w and "STRATA_SK=4" in w for w in warned), marked[0]["env"], warned)
own, rest = {"--kv": "int8"}, []
got = pools_plan.add_lossy({"STRATA_SK": "4", "--kv": "q4", "--short": "128"}, own, rest, 2)
check("... and what \"cluster tune --lossy\" found for a split model is put in, what was typed wins",
      got == (["--lossy-set", "STRATA_SK=4"], ["STRATA_SK=4", "--short 128"]) and own == {"--kv": "int8"} and rest == ["--short", "128"], got, own, rest)
wide, _ = pools.plan({"pools": {"a": {"engine": "rusting", "gpus": [1, 0]}}}, {0: 6144, 1: 6144}, 0, PHYS)
check("... or one model on both cards, in the order given", " ".join(wide[0]["cmd"]).split("rusting run ")[1].startswith("--cards 1,0 ") and refused({"a": {"engine": "rusting"}}, "needs a GPU"))
jobs, _ = pools.plan({"pools": {"s": {"engine": "strata", "gpus": [1, 0]}}}, {0: 6144, 1: 6144}, 0, PHYS)
check("strata gets its cards by number", "--main 1 --helpers 0" in " ".join(jobs[0]["cmd"]) and "CUDA_VISIBLE_DEVICES" not in jobs[0]["env"])
jobs, _ = pools.plan({"pools": {"m": {"engine": "muse", "gpus": [1], "args": ["--strata"], "model": "/m.gguf"}, "c": {"like": "m"}}}, {0: 6144, 1: 6144}, 0, PHYS)
j = jobs[0]
check("muse on Strata: its own run config, the card as for llama.cpp, copies as users", j["env"]["STRATA_INSTANCE"] == "m" and j["env"]["CUDA_VISIBLE_DEVICES"] == "1"
      and j["cmd"][-6:] == ["muse", "--users", "2", "--strata", "--port", "{port}"] and j["env"]["MUSE_MODEL"] == "/m.gguf")
check("muse on Strata takes no share of a card and no board", refused({"a": {"engine": "muse", "gpus": [0], "vram": 3000, "args": ["--strata"]}}, "--strata")
      and refused({"a": {"engine": "muse", "gpus": [0], "boards": 1, "args": ["--strata"]}}, "--strata"))
check("a GPU in two pools is refused", refused({"a": {"engine": "muse", "gpus": [0]}, "b": {"engine": "cluster", "gpus": [0]}}, "GPU 0 is in"))
jobs, warn = pools.plan({"gpu_pools": {"half": {"gpus": [0], "vram": 3000}}, "pools": {"a": {"engine": "muse", "gpus": "half"}, "b": {"engine": "cluster", "gpus": "half"}}},
                        {0: 6144}, 0, PHYS)
check("two models share a GPU by memory", all("--vram CUDA0=3000" in " ".join(j["cmd"]) and j["env"]["CUDA_VISIBLE_DEVICES"] == "0" for j in jobs)
      and any("share GPU 0" in w for w in warn))
pools_plan.ram_gib = lambda: 15.6
check("little RAM for two models is warned about", any("too little" in w for w in pools.plan({"pools": {"a": {"engine": "muse", "gpus": [0]}, "b": {"engine": "muse", "gpus": [1]}}}, {0: 6144, 1: 6144}, 0, PHYS)[1]))
both = lambda *args: pools.plan({"pools": {"a": {"engine": "strata", "gpus": [0], "args": list(args)}, "b": {"engine": "strata", "gpus": [1], "args": list(args)}}}, {0: 6144, 1: 6144}, 0, PHYS)[1]
check("two Qwen4 on Strata: warned about their own copies only with --ram all", not any("own copy" in w for w in both()) and any("own copy" in w for w in both("--ram", "all")))
check("more memory than the card has is refused", refused({"a": {"engine": "muse", "gpus": [0], "vram": 4000}, "b": {"engine": "muse", "gpus": [0], "vram": 4000}}, "has 6144 MiB"))
check("an unknown gpu_pool is refused", refused({"a": {"engine": "muse", "gpus": "nope"}}, "no gpu_pool"))
check("a missing GPU is refused", refused({"a": {"engine": "muse", "gpus": [5]}}, "no GPU 5"))
own = lambda **more: pools.plan({"pools": {"own": dict({"engine": "fpga", "model": "/m.gguf", "args": ["--no-lock-weights"]}, **more), "b": {"engine": "muse", "gpus": [0]}}}, {0: 6144}, 2, PHYS)[0][0]
job = own()
check("the fpga engine without boards runs on the CPU alone", [job["env"][k] for k in ("BACKEND", "MODEL", "EXTRA_ARGS", "CARDS")] == ["host", "/m.gguf", "--no-lock-weights", "0"] and job["cmd"][-1] == "fg")
job = own(boards=2)
check("the fpga engine with boards uses them", [job["env"][k] for k in ("BACKEND", "MODEL", "CARDS")] == ["fpga", "/m.gguf", "2"] and "--fpga-first 0" in job["env"]["EXTRA_ARGS"])
# a chat mode for each agent (patch 77)
os.environ.pop("RUSTING_SHELF", None)
def moded(*asked, **p):
    cfg = {"pools": {"qwen": dict({"engine": "rusting", "gpus": [1]}, **p)}, "agents": {"a%d" % i: {"model": "qwen", "chat_mode": m} for i, m in enumerate(asked)}}
    job = pools.plan(cfg, {0: 6144, 1: 6144}, 0, PHYS)[0][0]
    return " ".join(job["cmd"]), job["env"]
cmd, env = moded("endless")
check("an agent with a chat mode: the model takes modes, requests without one keep the model's; no shelf without \"daily\"",
      "--chat-modes normal " in cmd and "--shelf" not in cmd and "STRATA_SHELF_ONLY_DAILY" not in env and "--chat-modes" not in moded()[0], cmd)
cmd, env = moded("daily", "normal", args=["--endless"])
check("... a \"daily\" one brings a shelf, for such chats alone", "--chat-modes endless --shelf 8 " in cmd and env.get("STRATA_SHELF_ONLY_DAILY") == "1", cmd, env)
cmd, env = moded("daily", args=["--shelf", "20"])
check("... the user's own shelf stays as it is", "--shelf 20" in cmd and "--shelf 8" not in cmd and "STRATA_SHELF_ONLY_DAILY" not in env, cmd, env)
check("... none for a model that is typed with --plain, --stages or --hand-over", not any("--chat-modes" in moded("daily", args=[x])[0] for x in ("--plain", "--stages", "--hand-over")))
found = {"pcs": ["me@files", "me@old"], "handover": True, "stages": True, "split": "20,10,10"}
split = lambda modes: " ".join(pools_plan.over_pcs({"files": "me@files", "helpers": ["me@old"]}, {"engine": "rusting", "gpus": [0], "over_pcs": found}, [0, 1], 4, modes)[1])
check("... over several PCs: the modes, no shelf, and neither --hand-over nor --stages that \"cluster tune\" found", "--chat-modes normal" in split(("normal", True))
      and not any(x in split(("normal", True)) for x in ("--shelf", "--hand-over", "--stages", "--else-split")) and "--hand-over" in split(None), split(("normal", True)), split(None))
check("the fpga engine takes no graphics card", refused({"a": {"engine": "fpga", "gpus": [0]}}, "takes no GPU"))
job = pools.plan({"pools": {"own": {"engine": "fpga", "boards": 1}, "q": {"engine": "rusting", "gpus": [0], "boards": 2}}}, {0: 6144}, 3, PHYS)[0][1]
check("RustingStrata gets the boards that are left", " --boards 2 " in " ".join(job["cmd"]) and job["env"]["BUN_ENGINE_FPGA"].endswith("--fpga-first 1"))
check("too many boards are refused", refused({"a": {"engine": "board", "boards": 3}}, "3 board(s) asked", boards=2))
check("too many cores are refused", refused({"a": {"engine": "muse", "gpus": [0], "cores": 9}}, "not enough"))
check("a mistyped setting is refused", refused({"a": {"engine": "muse", "gpu": [0]}}, "unknown setting gpu"))

# up: two stand-ins behind one address
port = pools.users.free_port()
with tempfile.TemporaryDirectory() as tmp:
    path = tmp + "/pools.json"
    with open(path, "w") as f:
        json.dump({"port": port, "pools": {"one": {"engine": "muse", "gpus": [0]}, "two": {"engine": "cluster", "gpus": [1]}}}, f)
    with open(tmp + "/nvidia-smi", "w") as f:
        f.write("#!/bin/sh\necho 0\necho 1\n")
    os.chmod(tmp + "/nvidia-smi", 0o755)
    env = dict(os.environ, PATH=tmp + ":" + os.environ["PATH"], USERS_FILE=tmp + "/none", POOLS_LAUNCH="%s %s --fake" % (sys.executable, os.path.abspath(__file__)))
    if len(pools.dual.cores()) < 2:
        print("skip  up: needs two physical cores")
    else:
        p = subprocess.Popen([sys.executable, HERE + "/../../scripts/pool/pools.py", "up", path], env=env, stdout=subprocess.PIPE, text=True)
        try:
            url = "http://127.0.0.1:%d" % port

            def post(model):
                req = urllib.request.Request(url + "/v1/chat/completions", json.dumps({"model": model}).encode(), {"Content-Type": "application/json"})
                try:
                    return 200, json.load(urllib.request.urlopen(req, timeout=10))
                except urllib.error.HTTPError as e:
                    return e.code, {}

            got = (0, {})
            for _ in range(100):
                try:
                    if post("one")[0] == 200 and post("two")[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(.1)
            one, two = post("one")[1], post("two")[1]
            check("the model name picks the pool", one.get("args", [None])[0] == "muse" and two.get("args", [None])[0] == "cluster")
            check("the pools run on different cores and GPUs", not set(one["cpus"]) & set(two["cpus"]) and (one["gpus"], two["gpus"]) == ("0", "1"))
            check("an unknown model is a 404", post("three")[0] == 404)
            check("both are listed", [m["id"] for m in json.load(urllib.request.urlopen(url + "/v1/models"))["data"]] == ["one", "two"])
        finally:
            p.send_signal(signal.SIGINT)
            out = p.communicate(timeout=60)[0]
        check("Ctrl-C stops everything", p.returncode == 0 and "stopping all pools" in out)

# a server on another PC, and a name for several of them
check("remote: its address is read, nothing is started for it", pools.servers_of({"pools": {"l": {"url": "http://192.168.1.20:8080/v1"}}}) == {"l": (False, "192.168.1.20", 8080, "", "")}
      and pools.plan({"pools": {"l": {"url": "http://pc:8080"}, "both": {"among": ["l"]}}}, {0: 6144}, 0, PHYS)[0] == [])
check("remote and among: mistakes are named", refused({"l": {"url": "192.168.1.20"}}, "is the address") and refused({"l": {"url": "http://a", "gpus": [0]}}, "has only")
      and refused({"b": {"among": ["x"]}}, "in the file") and refused({"b": {"among": ["b"]}}, "in the file"))
s, chat = pools.Spread(), [{"role": "user", "content": "x" * 40000}]
long, more, other = s.marks({"messages": chat}), s.marks({"messages": chat + [{"role": "user", "content": "go on"}]}), s.marks({"messages": [{"role": "user", "content": "hi"}]})
check("among: the first one, and while it writes the next one", s.order(["a", "b"], other) == ["a", "b"] and (s.begin("a", long), s.order(["a", "b"], other))[1] == ["b", "a"])
check("among: a long chat goes on where it was read, also behind a reply that runs there; the system prompt alone does not bind",
      s.order(["b", "a"], more) == ["a", "b"] and pools.Spread.marks({"system": "s"})[1:] == [])
s.end("a")
f, short = pools.Spread(), pools.Spread.marks({"messages": [{"role": "user", "content": "hi"}]})
for _ in range(9):  # an RTX 3060 beside two cards of 6 GB
    f.learn("3060", 0, 3000), f.learn("3060", 1, 280)
    for n in ("1660", "2060"):  # measured too, as slow as assumed
        f.learn(n, 0, f.READS), f.learn(n, 1, f.WRITES)
check("among: the faster card first, also behind one reply that runs there, but not behind two; a long new chat goes where it is read faster",
      f.order(["1660", "3060"], short)[0] == "3060" and (f.begin("3060", short), f.order(["1660", "2060", "3060"], short)[0])[1] == "3060"
      and (f.begin("3060", short), f.order(["1660", "2060", "3060"], short)[0])[1] == "1660" and f.order(["1660", "3060"], long)[0] == "3060")
r = pools.Spread(settings={"rule": "left", "chats": {"b": 2}})
huge = pools.Spread.marks({"messages": [{"role": "user", "content": "y" * 90000}]})
ticket = r.begin("a", huge)
w = pools.Spread()
w.speed["a"] = [1000, 100]
w.begin("a", long)
said = w.words(["b", "a"], more)
check("the log can say why: seconds expected, who holds the chat, who is busy, whose speed is only assumed", said.startswith("b ") and "speed not measured" in said.split(", a ")[0]
      and "has " in said and "% of the chat" in said and "1 at work" in said, said)
check('"spread": rule "left" sees that a server still reads a long prompt, the usual one counts it as one reply', r.order(["a", "b"], short) == ["b", "a"]
      and (r.begin("b", short), r.begin("b", short), r.begin("b", short), r.order(["a", "b"], short))[3] == ["b", "a"]
      and (r.follow(None), r.order(["a", "b"], short))[1] == ["a", "b"] and (r.end("a", ticket), r.work["a"], r.busy["a"])[1:] == ([], 0))
r = pools.Spread(settings={"rule": "left", "chats": {"b": 2}})
for name in "ab":
    r.begin(name, long)
check('... and "chats" says who takes two at once', r.order(["a", "b"], short) == ["b", "a"])
s = pools.Spread(settings={"short": "b"})
s.speed = {"a": [1000, 100], "b": [500, 50]}
tiny, big = pools.Spread.marks({"messages": [{"role": "user", "content": "hi"}]}), pools.Spread.marks({"messages": [{"role": "user", "content": "x" * 9000}]})
first = (s.order(["a", "b"], tiny), s.order(["a", "b"], big), s.order(["b"], big))
s.begin("b", tiny)
check('"spread": "short" keeps a server for short questions: they go there while it is free, long ones last', first == (["b", "a"], ["a", "b"], ["b"]) and s.order(["a", "b"], tiny) == ["a", "b"]
      and "kept free" in s.words(["a", "b"], tiny), first)
bad = lambda s: "spread" in str(pools_plan_error({"pools": {}, "spread": s}))
check("... a mistyped one is refused", bad({"rule": "x"}) and bad({"chats": {"a": 0}}) and bad([]) and not bad({"rule": "left", "chats": {"a": 2}}))
w = pools.Spread().watch("a", long)
w.start -= 10
w.add(b'data: {"choices": [{"delta": {"role": "assistant", "content": ""}}]}')
early = w.first
w.add(b'data: {"choices": [{"delta": {"content": "x"}}]}')
w.first -= 5
w.start -= 5
w.add(b'data: {"choices": [{"delta": {"content": "%s"}}]}' % (b"y" * 1000))
w.end()
check("among: how fast a server reads and writes comes from its streamed answer, from the first word on", early is None and 2000 < w.spread.speed["a"][0] < 2100 and 130 < w.spread.speed["a"][1] < 136, w.spread.speed)
check("among: a server that already writes is not measured", (f.watch("3060", short), f.watch("1660", short) is not None) == (None, True))

# one chat after the other, and only the first PC has been measured, as fast
s = pools.Spread()
s.speed["laptop"] = [3000, 200]
names = ["laptop", "1660", "3060"]
check("among: a PC whose speed was never measured gets a new chat, although the measured one is fast", s.order(names, short) == ["1660", "3060", "laptop"], s.order(names, short))
check("... a chat that was read stays where it was read", (s.note("laptop", long), s.order(names, more))[1][0] == "laptop")
for _ in range(s.TRIES):
    s.note("1660", short)
check("... one that showed nothing for a few requests counts with the assumed speed again", s.order(names, short) == ["3060", "laptop", "1660"], s.order(names, short))
check("... with nothing measured the order of the list decides", pools.Spread().order(names, short) == names)


class Health(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        code, said = self.server.says
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(said).encode())


health = ThreadingHTTPServer(("127.0.0.1", 0), Health)
threading.Thread(target=health.serve_forever, daemon=True).start()
got = []
for health.says in ((200, {"status": "ok", "slots": 2}), (503, {"status": "degraded", "slots": 2}), (503, {"status": "loading"}), (500, {})):
    got.append(pools_server.probe((False, "127.0.0.1", health.server_port, "", "")))
health.shutdown()
health.server_close()
got.append(pools_server.probe((False, "127.0.0.1", health.server_port, "", "")))
check("among: a PC whose last request failed (503 \"degraded\") is still asked; else why a PC is not", got[:4] == [(2, ""), (2, ""), (0, "is still loading"), (0, "answers /health with HTTP 500")]
      and got[4][0] == 0 and got[4][1].startswith("does not answer"), got)

class Answer:
    """an engine's streamed answer without an engine: the pieces, then an error or the end"""
    def __init__(self, status, *pieces):
        self.status, self.pieces = status, list(pieces)

    def getheader(self, name, usual=None):
        return "text/event-stream"

    def read1(self, n):
        piece = self.pieces.pop(0) if self.pieces else b""
        if isinstance(piece, Exception):
            raise piece
        return piece


class Line:
    """the connection to one of them; asked: the requests it got"""
    def __init__(self, answer, asked):
        self.answer, self.asked = answer, asked

    def request(self, method, path, data, headers):
        self.asked.append(json.loads(data))

    def close(self):
        pass


def said(text):
    return b'data: {"choices": [{"delta": {"content": "%s"}}]}\n\n' % text


def through(*answers, native=None):
    """what a client gets when servers a, b, ... behind one name answer like this, and what each was asked. Nothing is started.
    native: the servers are on this PC, and their engines go on in an unfinished reply like this"""
    import io
    names, asked = "abc"[:len(answers)], []
    ports = {n: i + 1 if native else (False, n, 1, "", "") for i, n in enumerate(names)}
    door = pools.gate(("127.0.0.1", 0), ports, dict.fromkeys(names, True), True, among={"all": list(names)})
    door.server_close()
    h = door.RequestHandlerClass.__new__(door.RequestHandlerClass)
    body = json.dumps({"model": "all", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
    h.path, h.headers, h.rfile, h.wfile, h.connection = "/v1/chat/completions", {"Content-Length": str(len(body))}, io.BytesIO(body), io.BytesIO(), None
    h.request_version, h.requestline, h.client_address = "HTTP/1.0", "", ("", 0)
    before = pools_server.connect, pools.users.answer_for
    if native:
        door.RequestHandlerClass.desk.native.update(dict.fromkeys(names, native))
    at = lambda where: where - 1 if native else names.index(where[1])
    pools_server.connect, pools.users.answer_for = lambda where: Line(answers[at(where)], asked), lambda connection, line: line.answer
    try:
        h.do_POST()
    finally:
        pools_server.connect, pools.users.answer_for = before
    return h.wfile.getvalue().partition(b"\r\n\r\n")[2], asked


DONE = b"data: [DONE]\n\n"
GAME = b'data: {"error": {"message": "the pool qwen does not answer yet", "type": "server_error", "code": 503}}\n\n'
got, asked = through(Answer(503), Answer(200, said(b"yes"), DONE))
check("among: a PC whose card is taken by a game is skipped", got == said(b"yes") + DONE and len(asked) == 2, got)
for how, last in (("a game takes the card", GAME), ("the network breaks", ConnectionResetError()), ("it ends in the middle of a line", b'data: {"choi')):
    got, asked = through(Answer(200, said(b"one "), last), Answer(200, said(b"two"), DONE))
    check("among: %s while it writes, the next one goes on where it stopped" % how, got == said(b"one ") + said(b"two") + DONE
          and [m["content"] for m in asked[1]["messages"]][:2] == ["hi", "one "], got, asked)
thought = b'data: {"choices": [{"delta": {"reasoning_content": "hm"}}]}\n\n'
got, asked = through(Answer(200, thought, said(b"one "), GAME), Answer(200, said(b"two"), DONE), native="thinking")
check("among: an engine that goes on in a reply gets the unfinished one", got == thought + said(b"one ") + said(b"two") + DONE and asked[1]["messages"][1:]
      == [{"role": "assistant", "content": "one ", "reasoning_content": "hm"}] and asked[1]["continue_final_message"] is True
      and asked[1]["add_generation_prompt"] is False and "chat_template_kwargs" not in asked[1], got, asked)
got, asked = through(Answer(200, thought, GAME), Answer(200, said(b"two"), DONE), native="thinking")
check("among: ... also inside its thoughts", asked[1]["messages"][1:] == [{"role": "assistant", "content": "", "reasoning_content": "hm"}], asked)
got, asked = through(Answer(200, thought, GAME), Answer(200, said(b"two"), DONE), native="answer")
check("among: an engine that cannot begins anew after thoughts alone", asked[1] == asked[0], asked)
pair = Answer(200, said(b"two"), DONE)


class Refuses(Line):
    def request(self, method, path, data, headers):
        super().request(method, path, data, headers)
        if "continue_final_message" in self.asked[-1]:
            self.answer = Answer(400)
        elif len(self.asked) > 1:
            self.answer = pair


line, Line = Line, Refuses
got, asked = through(Answer(200, said(b"one"), GAME), Answer(200), native="thinking")
Line = line
check("among: a server that refuses the unfinished reply is asked for the rest with a new message", len(asked) == 3 and got == said(b"one") + said(b"two") + DONE
      and "continue_final_message" in asked[1] and asked[2]["messages"][-1]["role"] == "user" and "continue_final_message" not in asked[2], got, asked)
got, asked = through(Answer(200, said(b"one"), b"data: [DONE]"), Answer(200))
check("among: a complete answer is not continued, also without a last line end", got == said(b"one") + b"data: [DONE]" and len(asked) == 1, got)
got, asked = through(Answer(200, b'data: {"error": {"message": "context full", "code": 400}}\n\n'), Answer(200))
check("among: an error of the engine itself is passed on", b"context full" in got and len(asked) == 1, got)
got, asked = through(Answer(200, b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}\n\n', GAME), Answer(200))
check("among: a tool call that breaks off ends with an error", b"cannot be continued" in got and len(asked) == 1, got)
desk = pools.Desk({"a": 1, "b": 2}, {"a": True, "b": False}, {"later"}, {"copy": "a"}, {}, {"a"}, {}, {"all": ["b", "a", "copy"]}, None)
hi = {"messages": [{"role": "user", "content": "hi"}]}
check("which servers a name asks", desk.route("copy", hi) == ("copy", [("a", 1)], None) and desk.route("all", hi)[1] == [("a", 1)] and desk.route("b", hi)[1] == [("b", 2)])
check("... and which names it refuses", [desk.route(n, hi)[0] for n in ("later", "nobody", "")] == [503, 404, 404])
with tempfile.TemporaryDirectory() as d:
    pools.Spread(d + "/speed").learn("a", 1, 400)
    check("among: the speeds are known after a restart, and a broken file does no harm", pools.Spread(d + "/speed").speed == {"a": [1000.0, 200.0]}
          and (open(d + "/speed", "w").write("[1"), pools.Spread(d + "/speed").speed)[1] == {})
check("among: a short chat does not wait", (s.begin("b", other), s.order(["b", "a"], pools.Spread.marks({"messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": "you"}]})))[1] == ["a", "b"])


class There(BaseHTTPRequestHandler):
    """the server on the other PC"""
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        for _ in range(body.get("silent", 0)):  # tenths of a second before it says anything, as while it reads a prompt
            time.sleep(.1)
            if select.select([self.connection], [], [], 0)[0]:
                self.server.left = True
                return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"there": body["model"], "key": self.headers.get("Authorization")}).encode())


def there(port):
    server = ThreadingHTTPServer(("127.0.0.1", port), There)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


note = pools.plain_http("far", "192.168.1.20", 8080, "k")
check("a server on another PC without encryption: said, with the way through SSH", "its key and the chats" in note and "ssh -N -L 8080:127.0.0.1:8080 192.168.1.20" in note
      and "the chats can be read" in pools.plain_http("far", "192.168.1.20", 8080, ""), note)

with tempfile.TemporaryDirectory() as tmp:
    path, port, far = tmp + "/pools.json", pools.users.free_port(), pools.users.free_port()
    with open(path, "w") as f:
        json.dump({"port": port, "pools": {"here": {"engine": "muse", "gpus": [0]}, "laptop": {"url": "http://127.0.0.1:%d" % far, "model": "qwen", "key": "k"}, "both": {"among": ["laptop", "here"]}}}, f)
    with open(tmp + "/nvidia-smi", "w") as f:
        f.write("#!/bin/sh\necho 0, 6144\n")
    os.chmod(tmp + "/nvidia-smi", 0o755)
    env = dict(os.environ, PATH=tmp + ":" + os.environ["PATH"], USERS_FILE=tmp + "/none", POOLS_LAUNCH="%s %s --fake" % (sys.executable, os.path.abspath(__file__)))
    p = subprocess.Popen([sys.executable, HERE + "/../../scripts/pool/pools.py", "up", path], env=env, stdout=subprocess.PIPE, text=True)
    url = "http://127.0.0.1:%d" % port

    def post(model, **more):
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(dict({"model": model}, **more)).encode(), {"Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=20))
        except (urllib.error.HTTPError, OSError) as e:
            return {"code": getattr(e, "code", 0)}

    def until(ok, seconds=20):
        end = time.time() + seconds
        while time.time() < end:
            if ok():
                return True
            time.sleep(.2)
        return False

    try:
        check("among: without the other PC this one answers", until(lambda: "args" in post("both")) and post("laptop").get("code") == 503)
        server = there(far)
        check("remote: it answers as soon as the other PC does, under its name there and with its key", until(lambda: post("laptop") == {"there": "qwen", "key": "Bearer k"}))
        check("among: the first of the list answers", post("both:high") == {"there": "qwen:high", "key": "Bearer k"})
        start = subprocess.run([sys.executable, HERE + "/../../bin/bun-engine", "start", "pool"], env=dict(env, BUN_ENGINE_POOLS=path, BUN_ENGINE_STATE=tmp + "/cli"), capture_output=True, text=True, timeout=60)
        check("start pool while a pool started elsewhere answers: it says so instead of \"port is taken\"", start.returncode != 0 and "started outside bun-engine" in start.stderr, start.stdout + start.stderr)
        listed = json.load(urllib.request.urlopen(url + "/v1/models"))["data"]
        check("among: listed with the others", [m["id"] for m in listed] == ["laptop", "here", "both"])
        check("... and each says what it is: a server on another PC, a model of this one, a name for both", [(m["kind"], m["state"], m.get("among")) for m in listed]
              == [("remote", "ready", None), ("model", "ready", None), ("group", "ready", ["laptop", "here"])])
        with socket.create_connection(("127.0.0.1", port)) as s:
            data = json.dumps({"model": "laptop", "silent": 200}).encode()
            s.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Length: %d\r\n\r\n%s" % (len(data), data))
            time.sleep(1)
        check("a program hangs up before the answer begins: the server behind the pool hears of it", until(lambda: getattr(server, "left", False), 5))
        server.shutdown()
        server.server_close()
        check("among: the other PC is gone, the same request is answered here", "args" in post("both"))
    finally:
        p.send_signal(signal.SIGINT)
        p.communicate(timeout=60)

print("%d failed" % failed)
sys.exit(1 if failed else 0)
