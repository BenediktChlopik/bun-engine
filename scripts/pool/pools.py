#!/usr/bin/env python3
"""bin/bun-engine pool example | plan [--llama] [FILE] | up [--llama] [FILE]       several models at once, each on its own part of the PC

A virtual hardware pool is a part of the PC with one model on it: GPUs, FPGA boards and CPU cores. One command and one address run all of
them; underneath, every model has its own server process. Boards and cores are never in two pools. A GPU is in two pools only if each takes a
fixed part of its memory ("vram"): then both models compute on it in turns. All pools share the RAM's bandwidth and the PCIe bus.

  example   print a configuration to start from: bin/bun-engine pool example > runs/pools.json
  plan      check the configuration against this PC and show every command, start nothing
  up        start all pools and one address for all of them (default http://127.0.0.1:8000/v1); "model" in a request picks the pool.
            Ctrl-C stops everything. A pool that ends on its own is reported and answers 503; the others keep running.
  --llama   this time every Qwen4 and Muse of the file runs on llama.cpp instead, Qwen4 with the settings of "start qwen --llama"
            and the window of the file; options that only the other engine knows are left out. The file stays as it is
In the background, and with single models loaded and unloaded while it runs: bin/bun-engine (start pool, pool load|unload|swap).

FILE (default runs/pools.json):
  {"port": 8000,
   "gpu_pools": {"GPUPOOL": {"gpus": [0, 1], "vram": 3000}},     optional names for groups of cards ("vram": MiB on each card)
   "pools": {"NAME": {"engine": "rusting | strata | cluster | muse | ternary | fpga | embed | speak",
                                          (rusting = RustingStrata, the standard: Qwen4, or Muse with "args": ["--muse"]; strata: Qwen4;
                                          on llama.cpp: cluster = Qwen4, muse = Muse;
                                          fpga: bun-engine's own engine, the ternary AitherZeal, on "boards", or without them on the CPU;
                                          board: the same, only with boards)
                      "gpus": [0],        cards as nvidia-smi counts (strata: the first one computes the model), or "GPUPOOL"
                      "vram": 3000,       MiB that this model may use on each of its cards (cluster and muse only)
                      "boards": 2,        FPGA boards (cluster, muse, rusting, fpga), handed out in the order of the file
                      "cores": 4,         physical CPU cores (default: an equal part of what is left)
                      "args": [],         further options of that engine
                      "off": false,       true: in the file, but not loaded (it takes no GPU, board or core)
                      "model": "",        Muse, fpga: a GGUF file; ternary: a file or org/repo
                      "remote": "",       http://HOST:8100 of another PC that runs the same model while nobody needs its card (there: bin/bun-engine
                                          share). Requests go there first; this PC's model answers when it is busy, off or already has one
                      "env": {}},
             "NAME2": {"like": "NAME"},   a copy: its own name in requests, but the server of NAME answers it, as one more of its parallel
                      users. No second model in memory. NAME then gets "--parallel" (strata) or "--users" (cluster, muse: they share the
                      window equally), for itself and every loaded copy. rusting: they take turns, which keeps its MTP drafts
                      ("args": ["--parallel", "2"] answers at the same time instead)
             "FAR": {"url": "http://192.168.1.20:8080"}     a server on another PC ("Q4_HOST=0.0.0.0 bin/bun-engine start rusting" there): it
                      answers through this address like a model here. "model": its name there, if that PC runs a pool, and "key": a key of that
                      pool. Nothing of it runs on this PC. For a PC on which somebody plays: "remote" above
             "BOTH": {"among": ["FAR", "NAME"]}}}     a name for several of them: each request goes to the one that knows the chat, else to the
                      one with the fewest requests, in this order. One that does not answer is left out. Two chats then write at the same time
Other people in the network (Q4_HOST=address) need a key: bin/bun-engine users add NAME
"""
import collections
import hashlib
import http.client
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports as standard  # noqa: E402  every standard port, in one place (scripts/tools/ports.py); "ports" is a name of its own here
import dual   # noqa: E402  cores(), cpu_list(), busy(), healthy(), stop()
import engine_choice  # noqa: E402  the settings of Qwen4 on llama.cpp
import ram  # noqa: E402
import remote  # noqa: E402  the same model on another PC
import users  # noqa: E402  keys, free_port(), hung-up clients
import front  # noqa: E402  what the servers in front of an engine share

LAUNCH = shlex.split(os.environ.get("POOLS_LAUNCH", "")) or [ROOT + "/bin/bun-engine"]  # the tests replace these two
BOARD = shlex.split(os.environ.get("POOLS_BOARD_LAUNCH", "")) or [ROOT + "/scripts/start_server.sh"]
STANDARD = "rusting"  # the engine of a Qwen4 in the pool, if nobody names another one
ENGINES = (STANDARD, "strata", "cluster", "muse", "ternary", "board", "fpga", "embed", "speak")
GPU_ENGINES, BOARD_ENGINES = ("strata", "rusting", "cluster", "muse", "ternary", "embed"), ("cluster", "muse", "board", "fpga", "rusting")
SMALL = ("embed", "speak")  # under 1 GB of RAM or so: they do not count as a further model
GENERATE = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/embeddings", "/v1/audio/speech")
EXAMPLE = {"port": standard.POOL, "gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}}, "pools": {
    "qwen": {"engine": STANDARD, "gpus": "big"},
    "qwen2": {"engine": STANDARD, "gpus": "small"},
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


def llama_args(words=()):
    """the options of Qwen4 on llama.cpp ("cluster"): those of "start qwen --llama", then these"""
    usual = list(engine_choice.ENGINES["qwen"]["llama.cpp"][1][1:])
    if any(w.split("=")[0] == "--ctx" for w in words):
        del usual[usual.index("--ctx"):usual.index("--ctx") + 2]
    return usual + list(words)


def is_muse(p):
    """is this entry of the file Muse, on whatever engine?"""
    return p.get("engine") == "muse" or p.get("engine") == "rusting" and "--muse" in p.get("args", [])


def on_llama(cfg):
    """--llama: (the same file with every model that writes text on llama.cpp, what that leaves out)"""
    models, notes = dict(cfg["pools"]), []
    for name, p in models.items():
        args = p.get("args", [])
        if p.get("engine") == "muse":
            models[name] = dict(p, args=[a for a in args if a not in ("--strata", "--glimmer15")])
        elif p.get("engine") in ("rusting", "strata"):
            words, window, i = args[:args.index("--")] if "--" in args else args, [], 0
            while i < len(words):
                n = 2 if words[i] == "--ctx" else 1 if words[i].startswith("--ctx=") else 0
                window += words[i:i + n]
                i += n or 1
            quant = {k: v for k, v in p.get("env", {}).items() if k == "QUANT_NAME"}
            muse = is_muse(p)
            left = [a for a in args if a not in window and a != "--muse"] + ["%s=%s" % x for x in p.get("env", {}).items() if x[0] not in quant]
            models[name] = dict({k: v for k, v in p.items() if k not in ("args", "env")}, engine="muse" if muse else "cluster", args=window if muse else llama_args(window), **({"env": quant} if quant else {}))
            if left and not p.get("off"):
                notes.append("%s: on llama.cpp now, without %s" % (name, " ".join(left)))
    return dict(cfg, pools=models), notes


def keeps_copy(args):
    """does "strata run" with these options hold its own copy of all experts?"""
    return "all" in [v for k, v in zip(args, args[1:]) if k == "--ram"][-1:] or "--ram=all" in args


def ram_gib():
    """0 if unknown"""
    return ram.total()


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


def plain_http(name, host, port, key):
    """the note about a server on another PC that is reached without encryption"""
    return ("note    : %s is reached without encryption (http): %s can be read by whoever is in that network. Outside a network you trust, use "
            "https, or an SSH tunnel: ssh -N -L %d:127.0.0.1:%d %s, and \"url\": \"http://127.0.0.1:%d\"" % (name, "its key and the chats" if key else "the chats", port, port, host, port))


def servers_of(cfg):
    """{name of a loaded entry with a "url": (https?, host, port, key, model there)}, or die"""
    out = {}
    for name, p in cfg["pools"].items():
        if "url" not in p or p.get("off"):
            continue
        if set(p) - {"url", "key", "model", "off"}:
            die('%s: a server on another PC has only "url", "key", "model" and "off"' % name)
        found = re.fullmatch(r"(https?)://(\[[0-9A-Fa-f:]+\]|[^/:\s]+)(?::(\d+))?(?:/v1)?/?", str(p.get("url", "")))
        if not found:
            die('%s: "url" is the address of the server there, like http://192.168.1.20:8080' % name)
        if not all(isinstance(p.get(k, ""), str) for k in ("key", "model")):
            die('%s: "key" and "model" are texts' % name)
        out[name] = (found[1] == "https", found[2].strip("[]"), int(found[3] or (443 if found[1] == "https" else 80)), p.get("key", ""), p.get("model", ""))
    return out


def groups_of(cfg):
    """{name: the names behind it} of the loaded "among" entries, or die"""
    out, pools = {}, cfg["pools"]
    for name, p in pools.items():
        if "among" not in p or p.get("off"):
            continue
        if set(p) - {"among", "off"} or not isinstance(p["among"], list) or not p["among"]:
            die('%s: "among" is a list of names, with nothing else beside it' % name)
        for n in p["among"]:
            if n not in pools or "among" in pools[n]:
                die('%s stands for "%s": that has to be in the file, and no "among" itself' % (name, n))
        out[name] = [n for n in p["among"] if not pools[n].get("off")]
    return out


def good_name(name):
    return bool(name) and ":" not in name and "/" not in name


def loaded_pools(cfg):
    """({name: its settings} of every model that gets a server here, {model: its loaded copies}), with the cards of its GPU pool, or die"""
    groups = cfg.get("gpu_pools", {})
    for name, g in groups.items():
        if not isinstance(g, dict) or set(g) - {"gpus", "vram"} or not g.get("gpus"):
            die('gpu_pools: %s needs "gpus" and may have "vram"' % name)
    for name, p in cfg["pools"].items():
        if not isinstance(p.get("off", False), bool):
            die('%s: "off" is true or false' % name)
    away, spread = servers_of(cfg), groups_of(cfg)
    for name in [*away, *spread]:
        if not good_name(name):
            die('"%s": a name must not be empty or contain ":" or "/"' % name)
    pools = {n: dict(p) for n, p in cfg["pools"].items() if not p.get("off") and n not in away and n not in spread}
    copies = {}
    for name, base in [(n, p["like"]) for n, p in pools.items() if "like" in p]:
        if set(pools[name]) - {"like", "off"} or not good_name(name):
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
    return pools, copies


def check_settings(name, p):
    """die if the settings of a model do not fit its engine"""
    if not good_name(name):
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
        die('%s: "vram" is a number of MiB (at least 500), for llama.cpp (cluster, muse; pool add --llama), and not together with "--vram"' % name)
    if "--strata" in p.get("args", []) and (engine != "muse" or "vram" in p or p.get("boards")):
        die('%s: "--strata" is for the muse engine, on a card of its own ("vram" and "boards" are for llama.cpp)' % name)


def check_cards(pools, gpus):
    """checks every model's settings and that no card is given away twice, or die; warnings about shared cards"""
    used, warnings = {}, []
    for name, p in pools.items():
        check_settings(name, p)
        for g in p.get("gpus", []):
            if gpus is not None and g not in gpus:
                die("%s: this PC has no GPU %d (it has %s)" % (name, g, ", ".join(map(str, gpus)) or "none"))
            others = used.setdefault(g, [])
            if others and not ("vram" in p and all("vram" in pools[o] for o in others)):
                die('GPU %d is in %s and in %s: give both a "vram" to share it' % (g, others[0], name))
            others.append(name)
    for g, names in used.items():
        total = sum(pools[n].get("vram", 0) for n in names)
        if gpus is not None and total > gpus.get(g, total):
            die("GPU %d has %d MiB, %s ask for %d" % (g, gpus[g], " and ".join(names), total))
        if len(names) > 1:
            warnings.append("%s share GPU %d: each is slower while the other one computes" % (" and ".join(names), g))
    return warnings


def check_pc(pools, gpus, boards):
    """is there enough RAM and are there enough boards? Warnings, or die"""
    ram, warnings = ram_gib(), []
    big = [n for n, p in pools.items() if p["engine"] not in SMALL]
    if len(big) > 1 and 0 < ram < 24:
        warnings.append("%.0f GB of RAM is too little for %d models at once: expect swapping or a failed start" % (ram, len(big)))
    own = [n for n, p in pools.items() if p["engine"] == "fpga"]
    if own and 0 < ram < 30:
        warnings.append("%s: the fpga engine reads a model file of 23.5 GB and wants 32 GB of RAM; this PC has %.0f GB" % (" and ".join(own), ram))
    if gpus is None:
        warnings.append("nvidia-smi does not answer: GPU numbers not checked")
    asked = sum(p.get("boards", 0) for p in pools.values())
    if asked > boards:
        die("%d board(s) asked for, this PC has %d" % (asked, boards))
    # Strata reads the experts from the model file (--ram file), which Linux keeps in RAM once for all models of that file
    qwen = [n for n, p in pools.items() if p["engine"] == "cluster" or p["engine"] == "strata" and keeps_copy(p.get("args", []))]
    if len(qwen) > 1 and 0 < ram < 48:
        warnings.append("%s: every Qwen4 model may keep its own copy of about 14 GB of expert weights in RAM; this PC has %.0f GB" % (" and ".join(qwen), ram))
    return warnings


def share_cores(pools, phys):
    """{name: its part of the physical cores}: "cores" of the file, the rest equally, or die"""
    fixed = {n: p["cores"] for n, p in pools.items() if "cores" in p}
    if not all(number(c) and c > 0 for c in fixed.values()):
        die('"cores" is a number of at least 1')
    free, others = len(phys) - sum(fixed.values()), len(pools) - len(fixed)
    if free < others:
        die("%d physical cores are not enough: %d are given away, %d pool(s) still need at least one" % (len(phys), sum(fixed.values()), others))
    share = [free // others + (i < free % others) for i in range(others)] if others else []
    parts, start = {}, 0
    for name in pools:
        n = fixed.get(name) or share.pop(0)
        parts[name], start = phys[start:start + n], start + n
    return parts


def launch(name, p, part, first_board, copies):
    """(environment, command) of a model's server on these cores; {port} is replaced by "up". first_board: its first FPGA board, copies: how many"""
    engine, host = p["engine"], "127.0.0.1"
    mine, cards = p.get("gpus", []), p.get("boards", 0)
    env = {"CARDS": str(cards), "THREADS": str(len(part)), "Q4_HOST": host, "HOST": host,
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(map(str, mine))}
    if cards:
        env["BUN_ENGINE_FPGA"] = "--fpga --fpga-first %d" % first_board
    args = list(p.get("args", [])) or (rusting_tuned(mine) if engine == "rusting" else [])
    if copies and engine != "rusting":
        many = "--parallel" if engine == "strata" else "--users"
        if many in args:
            die('%s has copies: they set "%s", take it out of "args"' % (name, many))
        args = [many, str(1 + copies)] + args
    if "vram" in p:  # the cards of a pool are CUDA0, CUDA1, ... for its server
        args = ["--vram", ",".join("CUDA%d=%d" % (i, p["vram"]) for i in range(len(mine)))] + args
    cut = args.index("--") if "--" in args else len(args)
    head, tail = args[:cut], args[cut:]
    behind = head + ["--port", "{port}"] + tail
    if engine == "strata":  # it picks its cards itself, by the numbers of nvidia-smi
        env["STRATA_INSTANCE"] = name  # one setup serves several models: each writes its own config and log
        del env["CUDA_VISIBLE_DEVICES"]
        cmd = LAUNCH + ["strata", "run", "--main", str(mine[0]), "--helpers", ",".join(map(str, mine[1:])) or "none"] + behind
    elif engine == "rusting":  # it hides the other cards from the engine itself
        env["RUSTING_INSTANCE"] = name  # what its server writes: a folder for each
        del env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"]
        few = [] if any(x.split("=")[0] == "--threads" for x in args) else ["--threads", str(len(part))]
        if is_muse(p) and p.get("model"):
            env["MUSE_MODEL"] = p["model"]
        cmd = LAUNCH + ["rusting", "run"] + (["--cards", ",".join(map(str, mine))] if len(mine) > 1 else ["--main", str(mine[0])]) + (["--boards", str(cards)] if cards else []) + few + behind
    elif engine in ("cluster", "muse"):
        cmd = LAUNCH + [engine] + behind
        if engine == "muse" and p.get("model"):
            env["MUSE_MODEL"] = p["model"]
        if "--strata" in head:  # Muse on Strata: like the strata engine, its own run config and log
            env["STRATA_INSTANCE"] = name
    elif engine == "embed":  # on the CPU unless a card is named; it sets the variables of the card itself
        del env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"]
        cmd = LAUNCH + ["embed"] + (["--gpu", str(mine[0])] if mine else []) + behind
    elif engine == "speak":
        cmd = LAUNCH + ["speak", "--threads", str(len(part))] + behind
    elif engine == "ternary":
        cmd = LAUNCH + ["ternary", "run", p["model"]] + head + (tail or ["--"]) + ["--host", host, "--port", "{port}"]
    else:
        env.update(BACKEND="fpga", GPU="0", NUMA="off", PORT="{port}", PREFILL_THREADS=str(sum(len(c) for _, c in part)),
                   EXTRA_ARGS=" ".join(["--fpga-first", str(first_board)] + args))
        env.pop("BUN_ENGINE_FPGA", None)
        env["FPGA_IMAGES"] = os.environ.get("FPGA_IMAGES") or ROOT + "/runs/fpga-images-rebal"
        cmd = BOARD + ["fg"]
        if not cards:  # the same server, on the CPU alone
            env.update(BACKEND="host", EXTRA_ARGS=" ".join(args))
            del env["FPGA_IMAGES"]
        if p.get("model"):
            env["MODEL"] = p["model"]
    env.update({k: str(v) for k, v in p.get("env", {}).items()})
    return env, cmd


def plan(cfg, gpus, boards, phys):
    """[{name, engine, port, env, cmd}], or die; port 0 is replaced by "up" """
    pools, copies = loaded_pools(cfg)
    warnings = check_cards(pools, gpus) + check_pc(pools, gpus, boards)
    parts, out, board = share_cores(pools, phys), [], 0
    for name, p in pools.items():
        part, cards, many = parts[name], p.get("boards", 0), len(copies.get(name, []))
        env, cmd = launch(name, p, part, board, many)
        out.append({"name": name, "engine": p["engine"], "gpus": p.get("gpus", []), "boards": list(range(board, board + cards)),
                    "cpus": dual.cpu_list(part), "cores": len(part), "env": env, "cmd": cmd,
                    "spec": dict({k: v for k, v in p.items() if k != "remote"}, copies=many if p["engine"] != "rusting" else 0)})  # another number of copies restarts the server
        board += cards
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


class Spread:
    """Who answers for a name that stands for several servers: the one that will be done first, by our estimate. That counts what it has to read of
    this chat (nothing it has read before), the replies that run there, and how fast it reads and writes, measured on its own streamed answers.
    So an RTX 3060 beside a GTX 1660 gets more of the chats, also a second one while the first is written, if that is still sooner. Before
    anything is measured all count as equally fast, and the order of the list decides."""
    READS = 1000  # characters a second: about 300 tokens, what a 6 GB card reads
    WRITES = 100  # characters a second: about 30 tokens
    REPLY = 2000  # characters of a usual reply: 20 seconds at WRITES
    LEAST = 4000, 400  # characters: less read or written says nothing about the speed
    WORDS = re.compile(rb'"(?:content|reasoning_content|text|thinking|delta|partial_json|arguments)"\s*:\s*"((?:[^"\\]|\\.)+)"')

    def __init__(self, file=None):
        """file: keeps the speeds for the next start"""
        self.lock, self.busy, self.seen, self.file = threading.Lock(), collections.Counter(), {}, file
        self.speed = {}  # {server: [characters read a second, written a second]}
        try:
            with open(file or os.devnull) as f:
                self.speed = {str(n): [float(r), float(w)] for n, (r, w) in json.load(f).items() if r > 0 and w > 0}
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    @staticmethod
    def marks(body):
        """[(hash of the chat up to here, its characters)], one after each message"""
        chat = body.get("messages") or body.get("input") or body.get("prompt") or []
        out, h, n = [], hashlib.sha256(), 0
        for part in [[body.get("system"), body.get("tools")]] + (chat if isinstance(chat, list) else [chat]):
            text = json.dumps(part, sort_keys=True)
            h.update(text.encode())
            n += len(text)
            out.append((h.hexdigest(), n))
        return out

    def known(self, name, marks):
        seen = self.seen.get(name, ())
        return max((n for h, n in marks[1:] if h in seen), default=0)  # the system prompt alone binds no chat to a server

    def order(self, names, marks):
        with self.lock:
            def takes(n):
                reads, writes = self.speed.get(n, (self.READS, self.WRITES))
                return (self.busy[n] + 1) * self.REPLY / writes + (marks[-1][1] - self.known(n, marks)) / reads
            return sorted(names, key=takes)

    def watch(self, name, marks):
        """a Stopwatch for an answer that starts now, or None: only a server that does nothing else shows how fast it is"""
        with self.lock:
            return Stopwatch(self, name, marks[-1][1] - self.known(name, marks)) if not self.busy[name] else None

    def learn(self, name, which, value):
        """one measured speed (which: 0 reading, 1 writing); a third of it counts, so that one odd answer does not decide"""
        usual = (self.READS, self.WRITES)[which]
        value = min(max(value, usual / 20), usual * 50)
        with self.lock:
            now = self.speed.setdefault(name, [self.READS, self.WRITES])
            now[which] += (value - now[which]) / 3
            if self.file:
                try:
                    with open(self.file + ".new", "w") as f:
                        json.dump(self.speed, f)
                    os.replace(self.file + ".new", self.file)
                except OSError:
                    pass

    def begin(self, name, marks):
        with self.lock:
            self.busy[name] += 1
            seen = self.seen.setdefault(name, collections.OrderedDict())
            for h, _ in marks[1:]:
                seen[h] = seen.pop(h, True)
            while len(seen) > 5000:
                seen.popitem(last=False)

    def end(self, name):
        with self.lock:
            self.busy[name] -= 1


NO_REST = "the answer broke off on the other PC and cannot be continued: ask again"


def cut_off(line):
    """is this line of a stream the pool of another PC saying that its model is gone (Handler.fail)?"""
    if not line.startswith(b'data: {"error"'):
        return False
    try:
        return json.loads(line[5:])["error"].get("code") == 503
    except (ValueError, AttributeError, TypeError):
        return False


class Stopwatch:
    """how fast one server reads and writes, from the pieces of a streamed answer"""

    def __init__(self, spread, name, unread):
        self.spread, self.name, self.unread, self.start, self.first, self.written = spread, name, unread, time.monotonic(), None, 0

    def add(self, piece):
        words = sum(map(len, Spread.WORDS.findall(piece)))
        if not words:
            return
        if self.first is None:  # what comes before the first word is reading
            self.first = time.monotonic()
        else:
            self.written += words

    def end(self):
        """the answer is complete"""
        if self.first is None:
            return
        took = self.first - self.start, time.monotonic() - self.first
        for which, much in enumerate((self.unread, self.written)):
            if much >= Spread.LEAST[which] and took[which] > 0:
                self.spread.learn(self.name, which, much / took[which])


def connect(where, timeout=3600):
    """an open connection to a server: a port of this PC, or an entry of servers_of()"""
    if isinstance(where, int):
        c = http.client.HTTPConnection("127.0.0.1", where, timeout=timeout)
    else:
        c = (http.client.HTTPSConnection if where[0] else http.client.HTTPConnection)(where[1], where[2], timeout=5)  # a PC that sleeps does not refuse
    c.connect()
    c.sock.settimeout(timeout)
    return c


def answers(where):
    """does the server on another PC answer?"""
    c = None
    try:
        c = connect(where, 5)
        c.request("GET", "/health")
        return c.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        if c:
            c.close()


def remotes_of(cfg):
    return {n: p["remote"] for n, p in cfg["pools"].items() if p.get("remote") and not p.get("off")}


class Pieces:
    """a streamed answer on its way to the client. With `heard` only whole lines go on: another server could not complete a line that broke off"""

    def __init__(self, heard):
        self.heard, self.half = heard, b""

    def add(self, chunk):
        """what of it goes to the client now. OSError: the server says that its model is gone"""
        if not self.heard:
            return chunk
        *lines, self.half = (self.half + chunk).split(b"\n")
        for line in lines:
            if cut_off(line):
                raise OSError("its model is gone")
            self.heard.add(line + b"\n")
            self.heard.done |= line.startswith((b'data: {"error"', b"event: error"))  # its own error: another server would say the same
        return b"".join(line + b"\n" for line in lines)

    def end(self):
        """the server closed: what is left for the client. OSError: the answer is not complete"""
        if not self.heard:
            return b""
        if self.half:  # no line end behind the last line
            self.heard.add(self.half)
        if not self.heard.done:
            raise OSError("the answer broke off")
        return self.half


def for_server(where, body, data):
    """(headers, data) of a request to this server: on another PC with its key and its name for the model"""
    headers = {"Content-Type": "application/json"}
    if not isinstance(where, int):
        if where[3]:
            headers["Authorization"] = "Bearer " + where[3]
        if where[4]:
            data = json.dumps(dict(body, model=":".join([where[4]] + str(body.get("model") or "").split(":")[1:]))).encode()
    return headers, data


class Desk:
    """what the address of the pools knows: which name is answered by which servers. The arguments are those of gate()"""

    def __init__(self, ports, alive, off, like, far, ready, running, among, speeds):
        self.ports, self.alive, self.off, self.ready = ports, alive, off, ready
        self.like, self.far, self.running, self.among = [{} if x is None else x for x in (like, far, running, among)]
        self.lock, self.spread = threading.Lock(), Spread(speeds)

    def count(self, name, n):
        with self.lock:
            self.running[name] = self.running.get(name, 0) + n

    def answering(self):
        """{every name: does it answer?}"""
        out = {**self.alive, **{c: self.alive.get(m, False) for c, m in dict(self.like).items()}}
        return {**out, **{n: any(out.get(x) for x in names) for n, names in dict(self.among).items()}}

    def there(self, name):
        """does the other PC of this model (remote.py) take requests?"""
        base = dict(self.like).get(name, name)
        return base in self.far and self.far[base].state == "ready"

    def route(self, name, body):
        """(name, [(server, where it is)] in the order they are asked, marks of the chat if they share the name), or (code, why not)"""
        known, copies, groups, now = dict(self.ports), dict(self.like), dict(self.among), self.answering()
        known.update({copy: known[base] for copy, base in copies.items() if base in known})
        if not name and len(known) == 1:
            name = next(iter(known))
        if name in self.off:
            return 503, "the pool %s is not loaded" % name
        if name not in known and name not in groups:
            return 404, '"model" must be one of: ' + ", ".join([*known, *groups])
        if name not in groups:
            server = copies.get(name, name)
            return name, [(server, known[server])], None
        try:
            marks = self.spread.marks(body)
        except (TypeError, ValueError):
            return 400, "not a chat"
        there = dict.fromkeys(copies.get(n, n) for n in groups[name] if n in known and (now.get(n) or self.there(n)))
        return name, [(s, known[s]) for s in self.spread.order(list(there), marks)], marks


class Handler(BaseHTTPRequestHandler):
    """one request at the address of the pools. gate() makes a class of it with these four"""
    desk = open_door = only = about = None
    protocol_version = "HTTP/1.0"  # the answer ends with the connection, so a stream needs no chunk framing
    timeout = 600

    def setup(self):
        users.watch_peer(self.request)
        super().setup()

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
        return self.open_door or front.key_name(self.headers, users.load_keys()) is not None

    def do_GET(self):
        path = self.path.split("?")[0]
        if front.shut(self, self.open_door, refuse=type(self).refuse):
            return None
        if path == "/health":
            return self.answer(200, {"status": "ok", **self.about(), "pools": self.desk.answering()})
        if not self.allowed():
            return self.refuse(401, "unknown key")
        if path != "/v1/models":
            return self.refuse(404, "not available here")
        self.answer(200, {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "pool"} for n, on in self.desk.answering().items() if on or self.desk.there(n)]})

    def read_body(self):
        """(the name it asks for, the request, its bytes), or None: refused"""
        if front.shut(self, self.open_door, refuse=type(self).refuse):
            return None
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
            name = self.only or model.split(":")[0]  # "name:high" keeps its suffix for the engine
        except (ValueError, AttributeError):
            return self.refuse(400, "not a JSON object")
        return name, body, data

    def do_POST(self):
        got = self.read_body()
        if not got:
            return
        name, body, data = got
        way = self.desk.route(name, body)
        if len(way) == 2:
            return self.refuse(*way)
        (name, servers, marks), spread, started = way, self.desk.spread, False
        for i, (server, where) in enumerate(servers):
            watch = spread.watch(server, marks) if marks and body.get("stream") else None  # before begin(), which counts the chat as read
            if marks:
                spread.begin(server, marks)
            try:
                left = self.turn(server, where, name, body, data, i + 1 < len(servers), started, watch)
            finally:
                if marks:
                    spread.end(server)
            if not left:
                return
            if left[0] is not body:
                data = json.dumps(left[0]).encode()
            body, started = left
        self.fail(started, "the pool %s is not running" % name)

    def turn(self, server, where, name, body, data, more, started, watch=None):
        """the request goes to this server, or first to the other PC that has the same model. None: done; else what the next server is to do:
        (request, has the client got a part of the answer?). more: there is a next one"""
        desk = self.desk
        other = desk.far.get(server)
        if other and not started and self.path.split("?")[0] in remote.TEXT and other.first(body, desk.running.get(server, 0) if server in desk.ready else None):
            left = other.answer(self, self.path, body)
            if not left:
                return None
            body, started = left
            if body is None:
                return self.fail(started, NO_REST)
            data, watch = json.dumps(body).encode(), None
        if not desk.alive.get(server):
            return (body, started) if more else self.fail(started, "the pool %s is not running" % name)
        desk.count(server, 1)
        try:
            return self.relay(server, where, data, started, name, body, more, watch)
        finally:
            desk.count(server, -1)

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

    def send(self, data):
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except OSError:
            raise remote.ClientGone

    def relay(self, server, where, data, started, name, body, more, watch=None):
        """the answer of that server goes to the client. None: done; else as turn(): it is not there, or its answer broke off (a game on that PC,
        the network) and the next server goes on with it"""
        headers, data = for_server(where, body, data)
        path, upstream = self.path.split("?")[0], None
        # what the client has got of a streamed answer, so that another server can go on with it
        heard = remote.Heard(path) if more and body.get("stream") is True and path in remote.TEXT else None
        try:
            upstream = connect(where)
            upstream.request("POST", self.path, data, headers)
            r = users.answer_for(self.connection, upstream)
            if not r:
                return None
            if more and (r.status in (429, 502, 503) or started and r.status != 200):  # its model is not there (a game, still loading) or it is full
                return body, started
            if started and r.status != 200:
                return self.fail(True, "the pool %s refuses to go on (HTTP %d)" % (name, r.status))
            if r.status != 200:
                heard = watch = None
            if not started:
                try:
                    self.head(r.getheader("Content-Type", "application/json"), r.status)
                except OSError:
                    raise remote.ClientGone
                started = True
            pieces = Pieces(heard)
            while chunk := r.read1(65536):
                chunk = pieces.add(chunk)
                self.send(chunk)
                if watch:
                    watch.add(chunk)
            if last := pieces.end():
                self.send(last)
            if watch:
                watch.end()
        except remote.ClientGone:
            return None  # closing our side stops the engine's answer
        except (OSError, http.client.HTTPException):
            return self.broke_off(server, where, name, body, more, started, heard)
        finally:
            if upstream:
                upstream.close()
        return None

    def broke_off(self, server, where, name, body, more, started, heard):
        """the server is not there or stopped in the middle: as relay()"""
        if heard and heard.done:
            return None
        if not isinstance(where, int) and not (heard and heard.steps):
            self.desk.alive[server] = False  # until it answers again (up)
        if more and not started:
            return body, False
        if not heard:
            return self.fail(started, "the pool %s does not answer yet" % name)
        rest = heard.rest(body)
        if rest is None:
            return self.fail(True, NO_REST)
        print("%-8s: broke off, the next one goes on" % server, flush=True)
        return rest, True


class Server(ThreadingHTTPServer):
    daemon_threads = True


def gate(address, ports, alive, open_door, off=(), like=None, far=None, ready=(), running=None, only=None, about=dict, among=None, speeds=None):
    """one address for all pools; ports: {name: port, or an entry of servers_of()}, alive: {name: bool}, off: names that are not loaded, like: {copy: model},
    far: {name: remote.Remote}, ready: names that answer, running: {name: requests at work}, among: {name: the names behind it}. up() changes them while
    it serves. speeds: a file that keeps how fast they are. only: every request is for this model; about(): more for /health"""
    desk = Desk(ports, alive, off, like, far, ready, running, among, speeds)
    return Server(address, type("Gate", (Handler,), {"desk": desk, "open_door": open_door, "only": only, "about": staticmethod(about)}))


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


class Running:
    """the models that run for a file, and what their address (gate) reads while it serves"""

    def __init__(self, cfg, state):
        """state: a file that says what runs, for bin/bun-engine, or None"""
        self.cfg, self.state, self.written = cfg, state, None
        self.ports, self.alive, self.models, self.ready, self.far = {}, {}, {}, set(), {}  # models: {name: {"job", "proc", "start"}}
        self.off, self.like, self.among, self.elsewhere = set(), {}, {}, {}
        self.seq, self.error = 0, None
        self.names()
        self.other_servers()

    def names(self):
        """the names of the file that need no server of their own"""
        for have, want in ((self.off, {n for n, p in self.cfg["pools"].items() if p.get("off")}), (self.like, copies_of(self.cfg)), (self.among, groups_of(self.cfg))):
            have.clear()
            have.update(want)

    def forget_servers(self):
        """servers on other PCs that are no longer in the file"""
        new = servers_of(self.cfg)
        for n in [n for n in self.elsewhere if n not in new]:
            del self.elsewhere[n], self.ports[n], self.alive[n]

    def other_servers(self):
        """servers on other PCs that the file names now; whether they answer look() finds out"""
        new = servers_of(self.cfg)
        for n in new:
            self.alive.setdefault(n, False)
        self.elsewhere.update(new)
        self.ports.update(new)

    def other_pcs(self):
        """PCs that have the same model as one here ("remote")"""
        want = remotes_of(self.cfg)
        for n in [n for n in self.far if want.get(n) != self.far[n].url]:
            self.far.pop(n).closed = True
        for n in set(want) - set(self.far):
            self.far[n] = remote.Remote(n, want[n])

    def look(self):
        """do the servers on other PCs answer? For a thread of its own"""
        while True:
            for name, where in dict(self.elsewhere).items():
                now = answers(where)
                if self.elsewhere.get(name) == where:
                    if now != self.alive.get(name):
                        print("%s: %s on %s:%d" % ("ready   " if now else "away    ", name, where[1], where[2]), flush=True)
                    self.alive[name] = now
            time.sleep(5)

    def publish(self):
        if not self.state:
            return
        now = {"pid": os.getpid(), "seq": self.seq, "error": self.error, "models": {n: {
            "state": "ended" if not self.alive[n] else "ready" if n in self.ready else "loading",
            "pid": m["proc"].pid, "start": m["start"], "engine": m["job"]["engine"], "cores": m["job"]["cores"], "port": self.ports.get(n),
            **({"remote": self.far[n].state} if n in self.far else {})}
            for n, m in self.models.items()},
            "far": {n: "ready" if self.alive[n] else "away" for n in dict(self.elsewhere)}}
        if now != self.written:
            with open(self.state + ".tmp", "w") as f:
                json.dump(now, f)
            os.replace(self.state + ".tmp", self.state)
            self.written = now

    def load(self, job):
        name, free = job["name"], users.free_port()
        while free in [x if isinstance(x, int) else x[2] for x in self.ports.values()]:
            free = users.free_port()
        fill = str(free)
        env = dict(os.environ, **{k: v.replace("{port}", fill) for k, v in job["env"].items()})
        cmd = ["taskset", "-c", job["cpus"]] + [a.replace("{port}", fill) for a in job["cmd"]]
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)  # Ctrl-C reaches only this script
        self.ports[name], self.alive[name] = free, True
        self.models[name] = {"job": job, "proc": proc, "start": int(proc_stat(proc.pid)[19])}
        self.ready.discard(name)
        self.publish()

    def change(self, jobs):
        """make what runs match the file: stop what is gone, changed or ended, then start what is missing"""
        new = {j["name"]: j for j in jobs}
        keep = {n for n, m in self.models.items() if n in new and self.alive[n] and stays(m["job"], new[n])}
        leave = [n for n in self.models if n not in keep]
        for n in leave:
            self.alive[n] = False
            print("stopping: %s" % n, flush=True)
        end([self.models[n]["proc"] for n in leave])
        for n in leave:
            self.ready.discard(n)
            del self.models[n], self.ports[n], self.alive[n]
        held = {int(c) for n in keep for c in self.models[n]["job"]["cpus"].split(",")}
        phys = dual.cores()
        for n, job in new.items():
            if n not in keep:
                part = [c for c in phys if not held & set(c[1])][:job["cores"]]
                held.update(c for _, cpus in part for c in cpus)
                self.load(dict(job, cpus=dual.cpu_list(part)))

    def read_again(self, path, llama):
        """the file changed. One that does not fit changes nothing but the error in the state"""
        try:
            cfg, jobs, warnings = planned(path, llama)
        except SystemExit as e:
            self.error = str(e)
            print(self.error, flush=True)
        else:
            self.cfg, self.error = cfg, None
            show(jobs, warnings)
            self.names()
            self.forget_servers()  # before change(): a model may take over the name
            self.change(jobs)
            self.other_servers()  # behind it: and the other way round
            self.other_pcs()
        self.seq += 1

    def check(self):
        """which models ended, which are ready?"""
        for name, m in self.models.items():
            if self.alive[name] and m["proc"].poll() is not None:
                self.alive[name] = False
                self.ready.discard(name)
                print("pools: %s ended (exit code %d); the others keep running" % (name, m["proc"].returncode), flush=True)
            elif self.alive[name] and name not in self.ready and dual.healthy(self.ports[name]):
                self.ready.add(name)
                print("ready   : %s" % name, flush=True)


def up(cfg, jobs, path, llama=False):
    port, host = cfg.get("port", standard.POOL), os.environ.get("Q4_HOST", "127.0.0.1")
    open_door = not users.load_keys()
    if open_door and host not in ("127.0.0.1", "localhost", "::1"):
        die("make keys before you open this to the network: bin/bun-engine users add NAME")
    state = os.environ.get("POOLS_STATE")  # bin/bun-engine: write here what runs, and re-read FILE on SIGHUP
    run = Running(cfg, state)
    for name, (tls, there, its_port, key, _) in run.elsewhere.items():
        if not tls and there not in ("127.0.0.1", "localhost", "::1"):
            print(plain_http(name, there, its_port, key), flush=True)
    door = gate((host, port), run.ports, run.alive, open_door, run.off, run.like, run.far, run.ready, among=run.among,
                speeds=state + ".speed" if state else None)  # first, so that a busy port shows before a model is loaded

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    wanted = []
    if state:
        signal.signal(signal.SIGHUP, lambda *_: wanted.append(1))
    elif signal.getsignal(signal.SIGHUP) == signal.SIG_DFL:  # a closed terminal must not leave the models behind
        signal.signal(signal.SIGHUP, interrupted)
    try:
        for j in jobs:
            run.load(j)
        run.other_pcs()
        threading.Thread(target=door.serve_forever, daemon=True).start()
        threading.Thread(target=run.look, daemon=True).start()
        print("address : http://%s:%d/v1, models: %s" % (host, port, ", ".join([*run.ports, *run.among])), flush=True)
        while state or run.elsewhere or any(run.alive.values()):  # under bun-engine the address stays up with nothing loaded
            if wanted:
                wanted.clear()
                run.read_again(path, llama)
            run.check()
            run.publish()
            time.sleep(1 if not state else 0.3)
        die("every pool has ended")
    except KeyboardInterrupt:
        print("stopping all pools", flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        end([m["proc"] for m in run.models.values()])


def planned(path, llama):
    """(what the file says, the servers for it, warnings), or die"""
    cfg, notes = on_llama(read(path)) if llama else (read(path), [])
    jobs, warnings = plan(cfg, *this_pc())
    return cfg, jobs, notes + warnings


def main():
    argv = sys.argv[1:]
    llama = "--llama" in argv[1:]
    argv = argv[:1] + [a for a in argv[1:] if a != "--llama"]
    if argv == ["example"]:
        print(json.dumps(EXAMPLE, indent=2))
    elif argv[:1] in (["plan"], ["up"]) and len(argv) <= 2:
        path = argv[1] if len(argv) == 2 else ROOT + "/runs/pools.json"
        cfg, jobs, warnings = planned(path, llama)
        show(jobs, warnings)
        if argv[0] == "up":
            up(cfg, jobs, path, llama)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
