#!/usr/bin/env python3
"""bin/bun-engine pool example | plan [FILE] | up [FILE]       several models at once, each on its own part of the PC

A virtual hardware pool is a part of the PC with one model on it: GPUs, FPGA boards and CPU cores. One command and one address run all of
them; underneath, every model has its own server process. Boards and cores are never in two pools. A GPU is in two pools only if each takes a
fixed part of its memory ("vram"): then both models compute on it in turns. All pools share the RAM's bandwidth and the PCIe bus.

  example   print a configuration to start from: bin/bun-engine pool example > runs/pools.json
  plan      check the configuration against this PC and show every command, start nothing
  up        start all pools and one address for all of them (default http://127.0.0.1:8000/v1); "model" in a request picks the pool.
            Ctrl-C stops everything. A pool that ends on its own is reported and answers 503; the others keep running.
In the background, and with single models loaded and unloaded while it runs: bin/bun-engine (start pool, pool load|unload|swap).

FILE (default runs/pools.json):
  {"port": 8000,
   "gpu_pools": {"GPUPOOL": {"gpus": [0, 1], "vram": 3000}},     optional names for groups of cards ("vram": MiB on each card)
   "pools": {"NAME": {"engine": "strata | rusting | cluster | muse | ternary | fpga | embed | speak",
                                          (fpga: bun-engine's own engine, the ternary AitherZeal, on "boards", or without them on the CPU;
                                          board: the same, only with boards)
                      "gpus": [0],        cards as nvidia-smi counts (strata: the first one computes the model), or "GPUPOOL"
                      "vram": 3000,       MiB that this model may use on each of its cards (cluster and muse only)
                      "boards": 2,        FPGA boards (cluster, muse, rusting, fpga), handed out in the order of the file
                      "cores": 4,         physical CPU cores (default: an equal part of what is left)
                      "args": [],         further options of that engine
                      "off": false,       true: in the file, but not loaded (it takes no GPU, board or core)
                      "model": "",        muse, fpga: a GGUF file; ternary: a file or org/repo
                      "remote": "",       http://HOST:8100 of another PC that runs the same model while nobody needs its card (there: bin/bun-engine
                                          share). Requests go there first; this PC's model answers when it is busy, off or already has one
                      "env": {}},
             "NAME2": {"like": "NAME"}}}   a copy: its own name in requests, but the server of NAME answers it, as one more of its parallel
                      users. No second model in memory. NAME then gets "--parallel" (strata) or "--users" (cluster, muse: they share the
                      window equally), for itself and every loaded copy. rusting: they take turns, which keeps its MTP drafts
                      ("args": ["--parallel", "2"] answers at the same time instead)
Other people in the network (Q4_HOST=address) need a key: bin/bun-engine users add NAME
"""
import hmac
import http.client
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/scripts")
import dual   # noqa: E402  cores(), cpu_list(), busy(), healthy(), stop()
import remote  # noqa: E402  the same model on another PC
import users  # noqa: E402  keys, free_port()

LAUNCH = shlex.split(os.environ.get("POOLS_LAUNCH", "")) or [ROOT + "/bin/bun-engine"]  # the tests replace these two
BOARD = shlex.split(os.environ.get("POOLS_BOARD_LAUNCH", "")) or [ROOT + "/scripts/start_server.sh"]
ENGINES = ("strata", "rusting", "cluster", "muse", "ternary", "board", "fpga", "embed", "speak")
GPU_ENGINES, BOARD_ENGINES = ("strata", "rusting", "cluster", "muse", "ternary", "embed"), ("cluster", "muse", "board", "fpga", "rusting")
SMALL = ("embed", "speak")  # under 1 GB of RAM or so: they do not count as a further model
GENERATE = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/embeddings", "/v1/audio/speech")
EXAMPLE = {"port": 8000, "gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}}, "pools": {
    "qwen": {"engine": "strata", "gpus": "big"},
    "qwen2": {"engine": "strata", "gpus": "small"},
}}


def die(text):
    raise SystemExit("pools: " + text)


def number(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def rusting_tuned(cards):
    """the options that "rusting tune" found fastest, for a model without options of its own on these cards"""
    import rusting_tune
    out, words = [], rusting_tune.tuned_options()
    same = len(cards) > 1 and [w for flag, w in zip(words, words[1:]) if flag == "--cards"][-1:] == [",".join(map(str, cards))]
    while words and words[0] != "--":
        word = words.pop(0)
        if word.split("=")[0] in ("--port", "--main", "--cards") + (() if same else ("--split",)):  # the pool says where
            words[:1] = [] if "=" not in word else words[:1]
        else:
            out.append(word)
    return out + words


def keeps_copy(args):
    """does "strata run" with these options hold its own copy of all experts?"""
    return "all" in [v for k, v in zip(args, args[1:]) if k == "--ram"][-1:] or "--ram=all" in args


def ram_gib():
    """0 if unknown"""
    try:
        with open("/proc/meminfo") as f:
            return next((int(x.split()[1]) / 2**20 for x in f if x.startswith("MemTotal:")), 0)
    except OSError:
        return 0


def this_pc():
    """({GPU number: MiB} or None if nvidia-smi does not answer, boards found, physical cores)"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        gpus = {int(a): int(b) for a, b in (x.split(",") for x in r.stdout.splitlines() if x.strip())} if r.returncode == 0 else None
    except (OSError, ValueError):
        gpus = None
    boards = 0
    base = "/sys/bus/pci/devices"
    for d in os.listdir(base) if os.path.isdir(base) else []:
        try:
            boards += open("%s/%s/vendor" % (base, d)).read().strip() == "0x1172" and open("%s/%s/device" % (base, d)).read().strip() == "0xe003"
        except OSError:
            pass
    return gpus, boards, dual.cores()


def read(path):
    try:
        with open(path) as f:
            cfg = json.load(f)
    except OSError:
        die("no %s: bin/bun-engine pool example > runs/pools.json" % path)
    except ValueError as e:
        die("%s is not JSON: %s" % (path, e))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("pools"), dict) or (not cfg["pools"] and not os.environ.get("POOLS_STATE")):
        die('%s needs "pools": {"NAME": {...}}' % path)
    return cfg


def plan(cfg, gpus, boards, phys):
    """[{name, engine, port, env, cmd}], or die; port 0 is replaced by "up" """
    pools = cfg["pools"]
    used_gpu, next_board, warnings = {}, 0, []
    groups = cfg.get("gpu_pools", {})
    for name, g in groups.items():
        if not isinstance(g, dict) or set(g) - {"gpus", "vram"} or not g.get("gpus"):
            die('gpu_pools: %s needs "gpus" and may have "vram"' % name)
    for name, p in pools.items():
        if not isinstance(p.get("off", False), bool):
            die('%s: "off" is true or false' % name)
    pools = {n: dict(p) for n, p in pools.items() if not p.get("off")}
    copies = {}  # {loaded model: its loaded copies}
    for name, base in [(n, p["like"]) for n, p in pools.items() if "like" in p]:
        if set(pools[name]) - {"like", "off"} or not name or ":" in name or "/" in name:
            die('%s: a copy has only "like" and "off", and its name no ":" or "/"' % name)
        if not isinstance(base, str) or base not in pools or "like" in pools[base]:
            die('%s is a copy of "%s": that model has to be in the file, loaded, and no copy itself' % (name, base))
        if pools[base].get("engine") not in ("strata", "rusting", "cluster", "muse"):
            die("%s: only strata, rusting, cluster and muse answer several users" % name)
        copies.setdefault(base, []).append(name)
        del pools[name]
    for name, p in pools.items():
        if isinstance(p.get("gpus"), str):
            if p["gpus"] not in groups:
                die('%s: no gpu_pool "%s"' % (name, p["gpus"]))
            g = groups[p["gpus"]]
            p["gpus"] = g["gpus"]
            if "vram" in g:
                p.setdefault("vram", g["vram"])
    for name, p in pools.items():
        if not name or ":" in name or "/" in name:
            die('"%s": a pool name must not be empty or contain ":" or "/"' % name)
        unknown = set(p) - {"engine", "gpus", "vram", "boards", "cores", "args", "model", "env", "off", "remote"}
        if unknown:
            die("%s: unknown setting %s" % (name, ", ".join(sorted(unknown))))
        engine = p.get("engine")
        if engine not in ENGINES:
            die("%s: engine must be one of %s" % (name, ", ".join(ENGINES)))
        if not isinstance(p.get("gpus", []), list) or not all(map(number, p.get("gpus", []))) or not number(p.get("boards", 0)):
            die('%s: "gpus" is a list of card numbers, "boards" a number' % name)
        if not isinstance(p.get("args", []), list) or not all(isinstance(a, str) for a in p.get("args", [])):
            die('%s: "args" is a list of strings' % name)
        if "--port" in p.get("args", []):
            die('%s: no "--port" in "args", the pools get their ports themselves' % name)
        if "remote" in p and (engine in SMALL or not remote.split(p["remote"])):
            die('%s: "remote" is http://ADDRESS:PORT of the other PC, for a model that writes text' % name)
        if p.get("gpus") and engine not in GPU_ENGINES:
            die("%s: the %s engine takes no GPU" % (name, engine))
        if p.get("boards") and engine not in BOARD_ENGINES:
            die("%s: the %s engine takes no board" % (name, engine))
        if engine in ("strata", "rusting", "cluster", "muse") and not p.get("gpus"):
            die("%s: the %s engine needs a GPU" % (name, engine))
        if engine == "board" and not p.get("boards"):
            die('%s: the board engine needs "boards"' % name)
        if engine == "ternary" and not p.get("model"):
            die('%s: the ternary engine needs "model" (bin/bun-engine ternary list)' % name)
        if engine == "embed" and len(p.get("gpus", [])) > 1:
            die("%s: the embed engine takes one GPU or none" % name)
        if "vram" in p and (engine not in ("cluster", "muse") or not number(p["vram"]) or p["vram"] < 500 or "--vram" in p.get("args", [])):
            die('%s: "vram" is a number of MiB (at least 500), for cluster and muse, and not together with "--vram"' % name)
        if "--strata" in p.get("args", []) and (engine != "muse" or "vram" in p or p.get("boards")):
            die('%s: "--strata" is for the muse engine, on a card of its own ("vram" and "boards" are for llama.cpp)' % name)
        for g in p.get("gpus", []):
            if gpus is not None and g not in gpus:
                die("%s: this PC has no GPU %d (it has %s)" % (name, g, ", ".join(map(str, gpus)) or "none"))
            others = used_gpu.setdefault(g, [])
            if others and not ("vram" in p and all("vram" in pools[o] for o in others)):
                die('GPU %d is in %s and in %s: give both a "vram" to share it' % (g, others[0], name))
            others.append(name)
    for g, names in used_gpu.items():
        total = sum(pools[n].get("vram", 0) for n in names)
        if gpus is not None and total > gpus.get(g, total):
            die("GPU %d has %d MiB, %s ask for %d" % (g, gpus[g], " and ".join(names), total))
        if len(names) > 1:
            warnings.append("%s share GPU %d: each is slower while the other one computes" % (" and ".join(names), g))
    big = [n for n, p in pools.items() if p["engine"] not in SMALL]
    if len(big) > 1 and 0 < ram_gib() < 24:
        warnings.append("%.0f GB of RAM is too little for %d models at once: expect swapping or a failed start" % (ram_gib(), len(big)))
    own = [n for n, p in pools.items() if p["engine"] == "fpga"]
    if own and 0 < ram_gib() < 30:
        warnings.append("%s: the fpga engine reads a model file of 23.5 GB and wants 32 GB of RAM; this PC has %.0f GB" % (" and ".join(own), ram_gib()))
    if gpus is None:
        warnings.append("nvidia-smi does not answer: GPU numbers not checked")
    asked = sum(p.get("boards", 0) for p in pools.values())
    if asked > boards:
        die("%d board(s) asked for, this PC has %d" % (asked, boards))
    # Strata reads the experts from the model file (--ram file), which Linux keeps in RAM once for all models of that file
    qwen = [n for n, p in pools.items() if p["engine"] == "cluster" or p["engine"] == "strata" and keeps_copy(p.get("args", []))]
    if len(qwen) > 1 and 0 < ram_gib() < 48:
        warnings.append("%s: every Qwen4 model may keep its own copy of about 14 GB of expert weights in RAM; this PC has %.0f GB" % (" and ".join(qwen), ram_gib()))

    fixed = {n: p["cores"] for n, p in pools.items() if "cores" in p}
    if not all(number(c) and c > 0 for c in fixed.values()):
        die('"cores" is a number of at least 1')
    free, others = len(phys) - sum(fixed.values()), len(pools) - len(fixed)
    if free < others:
        die("%d physical cores are not enough: %d are given away, %d pool(s) still need at least one" % (len(phys), sum(fixed.values()), others))

    host, out, start = "127.0.0.1", [], 0
    share = [free // others + (i < free % others) for i in range(others)] if others else []
    for name, p in pools.items():
        engine, n = p["engine"], fixed.get(name) or share.pop(0)
        part, start = phys[start:start + n], start + n
        mine, cards = p.get("gpus", []), p.get("boards", 0)
        env = {"CARDS": str(cards), "THREADS": str(len(part)), "Q4_HOST": host, "HOST": host,
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(map(str, mine))}
        if cards:
            env["BUN_ENGINE_FPGA"] = "--fpga --fpga-first %d" % next_board
        args = list(p.get("args", [])) or (rusting_tuned(mine) if engine == "rusting" else [])
        if name in copies and engine != "rusting":
            many = "--parallel" if engine == "strata" else "--users"
            if many in args:
                die('%s has copies: they set "%s", take it out of "args"' % (name, many))
            args = [many, str(1 + len(copies[name]))] + args
        if "vram" in p:  # the cards of a pool are CUDA0, CUDA1, ... for its server
            args = ["--vram", ",".join("CUDA%d=%d" % (i, p["vram"]) for i in range(len(mine)))] + args
        cut = args.index("--") if "--" in args else len(args)
        head, tail = args[:cut], args[cut:]
        if engine == "strata":  # it picks its cards itself, by the numbers of nvidia-smi
            env["STRATA_INSTANCE"] = name  # one setup serves several models: each writes its own config and log
            del env["CUDA_VISIBLE_DEVICES"]
            cmd = LAUNCH + ["strata", "run", "--main", str(mine[0]), "--helpers", ",".join(map(str, mine[1:])) or "none"] + head + ["--port", "{port}"] + tail
        elif engine == "rusting":  # it hides the other cards from the engine itself
            env["RUSTING_INSTANCE"] = name  # what its server writes: a folder for each
            del env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"]
            few = [] if any(x.split("=")[0] == "--threads" for x in args) else ["--threads", str(len(part))]
            cmd = LAUNCH + ["rusting", "run"] + (["--cards", ",".join(map(str, mine))] if len(mine) > 1 else ["--main", str(mine[0])]) + (["--boards", str(cards)] if cards else []) + few + head + ["--port", "{port}"] + tail
        elif engine in ("cluster", "muse"):
            cmd = LAUNCH + [engine] + head + ["--port", "{port}"] + tail
            if engine == "muse" and p.get("model"):
                env["MUSE_MODEL"] = p["model"]
            if "--strata" in head:  # Muse on Strata: like the strata engine, its own run config and log
                env["STRATA_INSTANCE"] = name
        elif engine == "embed":  # on the CPU unless a card is named; it sets the variables of the card itself
            del env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"]
            cmd = LAUNCH + ["embed"] + (["--gpu", str(mine[0])] if mine else []) + head + ["--port", "{port}"] + tail
        elif engine == "speak":
            cmd = LAUNCH + ["speak", "--threads", str(len(part))] + head + ["--port", "{port}"] + tail
        elif engine == "ternary":
            cmd = LAUNCH + ["ternary", "run", p["model"]] + head + (tail or ["--"]) + ["--host", host, "--port", "{port}"]
        else:
            env.update(BACKEND="fpga", GPU="0", NUMA="off", PORT="{port}", PREFILL_THREADS=str(sum(len(c) for _, c in part)),
                       EXTRA_ARGS=" ".join(["--fpga-first", str(next_board)] + args))
            env.pop("BUN_ENGINE_FPGA", None)
            env["FPGA_IMAGES"] = os.environ.get("FPGA_IMAGES") or ROOT + "/runs/fpga-images-rebal"
            cmd = BOARD + ["fg"]
            if not cards:  # the same server, on the CPU alone
                env.update(BACKEND="host", EXTRA_ARGS=" ".join(args))
                del env["FPGA_IMAGES"]
            if p.get("model"):
                env["MODEL"] = p["model"]
        env.update({k: str(v) for k, v in p.get("env", {}).items()})
        next_board += cards
        out.append({"name": name, "engine": engine, "gpus": mine, "boards": list(range(next_board - cards, next_board)),
                    "cpus": dual.cpu_list(part), "cores": len(part), "env": env, "cmd": cmd,
                    "spec": dict({k: v for k, v in p.items() if k != "remote"}, copies=len(copies.get(name, [])) if engine != "rusting" else 0)})  # another number of copies restarts the server
    return out, warnings


def show(jobs, warnings):
    for w in warnings:
        print("warning : " + w)
    for j in jobs:
        print("%-8s: %s, GPU %s, board %s, %d core(s)" % (j["name"], j["engine"], ",".join(map(str, j["gpus"])) or "-",
                                                         ",".join(map(str, j["boards"])) or "-", j["cores"]))
        print("          %s taskset -c %s %s" % (" ".join("%s=%s" % (k, shlex.quote(v)) for k, v in j["env"].items()), j["cpus"], shlex.join(j["cmd"])))


def copies_of(cfg):
    """{name of a loaded copy: the model whose server answers it}"""
    return {n: p["like"] for n, p in cfg["pools"].items() if "like" in p and not p.get("off")}


def remotes_of(cfg):
    return {n: p["remote"] for n, p in cfg["pools"].items() if p.get("remote") and not p.get("off")}


def gate(address, ports, alive, open_door, off=(), like=None, far=None, ready=(), running=None, only=None, about=dict):
    """one address for all pools; ports: {name: port}, alive: {name: bool}, off: names that are not loaded, like: {copy: model}, far: {name: remote.Remote},
    ready: names that answer, running: {name: requests at work}. up() changes them while it serves. only: every request is for this model;
    about(): more for /health"""
    like, far, running = {} if like is None else like, {} if far is None else far, {} if running is None else running
    counting = threading.Lock()

    def count(name, n):
        with counting:
            running[name] = running.get(name, 0) + n

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # the answer ends with the connection, so a stream needs no chunk framing
        timeout = 600

        def log_message(self, *a):
            pass

        def answer(self, code, value):
            data = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def refuse(self, code, text):
            self.answer(code, {"error": {"message": text, "type": "invalid_request_error"}})

        def allowed(self):
            if open_door:
                return True
            given = self.headers.get("x-api-key") or (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
            return any(hmac.compare_digest(given.encode(), k.encode()) for k in users.load_keys())

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                return self.answer(200, {"status": "ok", **about(), "pools": {**alive, **{c: alive.get(m, False) for c, m in dict(like).items()}}})
            if not self.allowed():
                return self.refuse(401, "unknown key")
            if path != "/v1/models":
                return self.refuse(404, "not available here")
            self.answer(200, {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "pool"} for n, on in {**alive, **{c: alive.get(m) for c, m in dict(like).items()}}.items() if on or like.get(n, n) in far and far[like.get(n, n)].state == "ready"]})

        def do_POST(self):
            if not self.allowed():
                return self.refuse(401, "unknown key")
            if self.path.split("?")[0] not in GENERATE:
                return self.refuse(404, "not available here")
            n = self.headers.get("Content-Length", "")
            if not n.isdigit() or int(n) > users.MAX_BODY:
                return self.refuse(413, "a Content-Length of at most %d bytes is needed" % users.MAX_BODY)
            data = self.rfile.read(int(n))
            try:
                body = json.loads(data)
                model = body.get("model") or ""
                name = only or model.split(":")[0]  # "name:high" keeps its suffix for the engine
            except (ValueError, AttributeError):
                return self.refuse(400, "not a JSON object")
            known, copies = dict(ports), dict(like)
            known.update({copy: known[base] for copy, base in copies.items() if base in known})
            if not name and len(known) == 1:
                name = next(iter(known))
            if name in off:
                return self.refuse(503, "the pool %s is not loaded" % name)
            if name not in known:
                return self.refuse(404, '"model" must be one of: ' + ", ".join(known))
            base, path = copies.get(name, name), self.path.split("?")[0]
            other, started = far.get(base), False
            if other and path in remote.TEXT and other.first(body, running.get(base, 0) if base in ready else None):
                left = other.answer(self, self.path, body)
                if not left:
                    return
                body, started = left
                if body is None:
                    return self.fail(started, "the answer broke off on the other PC and cannot be continued: ask again")
                data = json.dumps(body).encode()
            if not alive.get(base):
                return self.fail(started, "the pool %s is not running" % name)
            count(base, 1)
            try:
                self.relay(known[name], data, started, name)
            finally:
                count(base, -1)

        def head(self, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.end_headers()

        def fail(self, started, text):
            if not started:
                return self.refuse(503, text)
            try:  # the client is reading a stream already
                self.wfile.write(b"data: %s\n\n" % json.dumps({"error": {"message": text, "type": "server_error", "code": 503}}).encode())
            except OSError:
                pass

        def relay(self, port, data, started, name):
            upstream = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
            try:
                upstream.request("POST", self.path, data, {"Content-Type": "application/json"})
                r = upstream.getresponse()
                if started and r.status != 200:
                    return self.fail(True, "the pool %s refuses to go on (HTTP %d)" % (name, r.status))
                if not started:
                    self.head(r.getheader("Content-Type", "application/json"), r.status)
                while chunk := r.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client is gone; closing our side stops the engine's answer
            except (OSError, http.client.HTTPException):
                self.fail(started, "the pool %s does not answer yet" % name)
            finally:
                upstream.close()

    class Server(ThreadingHTTPServer):
        daemon_threads = True

    return Server(address, Handler)


def proc_stat(pid):
    """the fields of /proc/PID/stat behind the name (state, parent, group, ... [19]: start time), or None"""
    try:
        with open("/proc/%s/stat" % pid) as f:
            return f.read().rsplit(") ", 1)[1].split()
    except OSError:
        return None


def group(pid):
    """the processes that still run in the group of one model (its server and what that started)"""
    return [e for e in os.listdir("/proc") if e.isdigit() and (f := proc_stat(e)) and int(f[2]) == pid and f[0] != "Z"]


def end(procs, patience=90):
    """stop models with everything they started (the board server parks its conversation on disk first, hence the long wait)"""
    for sig, wait in ((signal.SIGTERM, patience), (signal.SIGKILL, 10)):
        for p in procs:
            if group(p.pid):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass
        until = time.time() + wait
        while time.time() < until:
            for p in procs:
                p.poll()
            if not any(group(p.pid) for p in procs):
                return
            time.sleep(0.1)


def stays(running, new):
    """True if a running model can stay as it is: the same settings and boards, and no core to give up (more cores would need a restart,
    so it keeps the ones it has). Which cores it got does not matter."""
    return running["spec"] == new["spec"] and running["boards"] == new["boards"] and running["cores"] <= new["cores"]


def up(cfg, jobs, path):
    port, host = cfg.get("port", 8000), os.environ.get("Q4_HOST", "127.0.0.1")
    open_door = not users.load_keys()
    if open_door and host not in ("127.0.0.1", "localhost", "::1"):
        die("make keys before you open this to the network: bin/bun-engine users add NAME")
    state = os.environ.get("POOLS_STATE")  # bin/bun-engine: write here what runs, and re-read FILE on SIGHUP
    ports, alive, off = {}, {}, {n for n, p in cfg["pools"].items() if p.get("off")}
    like, far, models, ready = copies_of(cfg), {}, {}, set()  # models: {name: {"job", "proc", "start"}}
    door = gate((host, port), ports, alive, open_door, off, like, far, ready)  # first, so that a busy port shows before a model is loaded

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    wanted = []
    if state:
        signal.signal(signal.SIGHUP, lambda *_: wanted.append(1))
    elif signal.getsignal(signal.SIGHUP) == signal.SIG_DFL:  # a closed terminal must not leave the models behind
        signal.signal(signal.SIGHUP, interrupted)
    seq, error, written = 0, None, None

    def publish():
        nonlocal written
        if not state:
            return
        now = {"pid": os.getpid(), "seq": seq, "error": error, "models": {n: {
            "state": "ended" if not alive[n] else "ready" if n in ready else "loading",
            "pid": m["proc"].pid, "start": m["start"], "cores": m["job"]["cores"], **({"remote": far[n].state} if n in far else {})} for n, m in models.items()}}
        if now != written:
            with open(state + ".tmp", "w") as f:
                json.dump(now, f)
            os.replace(state + ".tmp", state)
            written = now

    def load(job):
        name, free = job["name"], users.free_port()
        while free in ports.values():
            free = users.free_port()
        fill = str(free)
        env = dict(os.environ, **{k: v.replace("{port}", fill) for k, v in job["env"].items()})
        cmd = ["taskset", "-c", job["cpus"]] + [a.replace("{port}", fill) for a in job["cmd"]]
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)  # Ctrl-C reaches only this script
        ports[name], alive[name] = free, True
        models[name] = {"job": job, "proc": proc, "start": int(proc_stat(proc.pid)[19])}
        ready.discard(name)
        publish()

    def other_pcs():
        want = remotes_of(cfg)
        for n in [n for n in far if want.get(n) != far[n].url]:
            far.pop(n).closed = True
        for n in set(want) - set(far):
            far[n] = remote.Remote(n, want[n])

    def change(jobs):
        """make what runs match the file: stop what is gone, changed or ended, then start what is missing"""
        new = {j["name"]: j for j in jobs}
        keep = {n for n, m in models.items() if n in new and alive[n] and stays(m["job"], new[n])}
        leave = [n for n in models if n not in keep]
        for n in leave:
            alive[n] = False
            print("stopping: %s" % n, flush=True)
        end([models[n]["proc"] for n in leave])
        for n in leave:
            ready.discard(n)
            del models[n], ports[n], alive[n]
        phys = dual.cores()
        held = {int(c) for n in keep for c in models[n]["job"]["cpus"].split(",")}
        for n, job in new.items():
            if n not in keep:
                part = [c for c in phys if not held & set(c[1])][:job["cores"]]
                held.update(c for _, cpus in part for c in cpus)
                load(dict(job, cpus=dual.cpu_list(part)))

    try:
        for j in jobs:
            load(j)
        other_pcs()
        threading.Thread(target=door.serve_forever, daemon=True).start()
        print("address : http://%s:%d/v1, models: %s" % (host, port, ", ".join(ports)), flush=True)
        while state or any(alive.values()):  # under bun-engine the address stays up with nothing loaded
            if wanted:
                wanted.clear()
                try:
                    cfg = read(path)
                    jobs, warnings = plan(cfg, *this_pc())
                except SystemExit as e:
                    error = str(e)
                    print(error, flush=True)
                else:
                    error = None
                    show(jobs, warnings)
                    off.clear()
                    off.update(n for n, p in cfg["pools"].items() if p.get("off"))
                    like.clear()
                    like.update(copies_of(cfg))
                    change(jobs)
                    other_pcs()
                seq += 1
            for name, m in models.items():
                if alive[name] and m["proc"].poll() is not None:
                    alive[name] = False
                    ready.discard(name)
                    print("pools: %s ended (exit code %d); the others keep running" % (name, m["proc"].returncode), flush=True)
                elif alive[name] and name not in ready and dual.healthy(ports[name]):
                    ready.add(name)
                    print("ready   : %s" % name, flush=True)
            publish()
            time.sleep(1 if not state else 0.3)
        die("every pool has ended")
    except KeyboardInterrupt:
        print("stopping all pools", flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        end([m["proc"] for m in models.values()])


def main():
    argv = sys.argv[1:]
    if argv == ["example"]:
        print(json.dumps(EXAMPLE, indent=2))
    elif argv[:1] in (["plan"], ["up"]) and len(argv) <= 2:
        path = argv[1] if len(argv) == 2 else ROOT + "/runs/pools.json"
        cfg = read(path)
        jobs, warnings = plan(cfg, *this_pc())
        show(jobs, warnings)
        if argv[0] == "up":
            up(cfg, jobs, path)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
