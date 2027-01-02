"""The pool, its plan: the pool file read and checked against this PC, and the command of every model's server.
A part of pools.py, which is the file to start and to import."""

import json
import os
import re
import shlex
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import embed_models
import ports as standard
import dual
import engine_choice
import pools_agents
import pools_chats
import qwen4_files
import ram
import remote
from rusting_options import CLUSTER_CHATS
from rusting_tuned import LOSSY, marks_of, without, written

LAUNCH = shlex.split(os.environ.get("POOLS_LAUNCH", "")) or [ROOT + "/bin/bun-engine"]  # the tests replace these two
BOARD = shlex.split(os.environ.get("POOLS_BOARD_LAUNCH", "")) or [ROOT + "/scripts/start_server.sh"]
STANDARD = "rusting"  # the engine of a Qwen4 in the pool, if nobody names another one
ENGINES = (STANDARD, "strata", "cluster", "muse", "ternary", "board", "fpga", "embed", "speak")
GPU_ENGINES, BOARD_ENGINES = ("strata", "rusting", "cluster", "muse", "ternary", "embed"), ("cluster", "muse", "board", "fpga", "rusting")
SMALL = ("embed", "speak")  # these engines write no text; with a small model they do not count as a further model (small())
SMALL_FILE = 2e9  # bytes; an embedding model with larger files (Qwen3-Embedding 4B and 8B) counts like any other model
GENERATE = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/embeddings", "/v1/rerank", "/embedding", "/v1/audio/speech")
EXAMPLE = {"port": standard.POOL, "gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}}, "pools": {
    "qwen": {"engine": STANDARD, "gpus": "big"},
    "qwen2": {"engine": STANDARD, "gpus": "small"},
}}


def die(text):
    raise SystemExit("pools: " + text)


def number(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def tuned_file(cards):
    """the start file of "rusting tune" for these cards, or None"""
    import rusting_tune
    names = {c[0]: c[1] for c in rusting_tune.R.cards()}
    return rusting_tune.tuned_for([names.get(n, "") for n in cards])


def differs(cfg, p):
    """the settings of a model of the pool file with which its answers can differ, as written; "" without"""
    if split(cfg, p):
        return "; ".join(written(*x) for x in found_for(cfg["pcs"], p).get("lossy", {}).items())
    if p.get("engine") == "rusting" and not p.get("args"):
        return "; ".join(marks_of(tuned_file(p.get("gpus", []))))
    return str(p.get("env", {}).get(LOSSY, ""))


def rusting_tuned(cards):
    """the options that "rusting tune" found fastest on these cards, for a model without options of its own; [] if it tuned only other cards"""
    import rusting_tune
    file = tuned_file(cards)
    out, words = [], rusting_tune.tuned_options(file) if file else []
    same = len(cards) > 1 and [w for flag, w in zip(words, words[1:]) if flag == "--cards"][-1:] == [",".join(map(str, cards))]
    while words and words[0] != "--":
        word = words.pop(0)
        if word.split("=")[0] in ("--port", "--main", "--cards") + (() if same else ("--split",)):  # the pool says where
            words[:1] = [] if "=" not in word else words[:1]
        else:
            out.append(word)
    return out + words


def within(args, cores):
    """tuned options for a model that has only a part of the CPU: no more threads than its cores, or the models would take them from each other"""
    for i, word in enumerate(args):
        if word == "--":
            break
        value = word[10:] if word.startswith("--threads=") else args[i + 1] if word == "--threads" and i + 1 < len(args) else ""
        if value.isdigit() and int(value) > cores:
            return args[:i] + args[i + (1 if "=" in word else 2):]  # launch() then says how many
    return args


def llama_args(words=()):
    """the options of Qwen4 on llama.cpp ("cluster"): those of "start qwen --llama", then these"""
    usual = [w for w in engine_choice.ENGINES["qwen"]["llama.cpp"][1][1:] if w != "--llama"]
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


def check_pcs(cfg):
    """die if "pcs" (the other PCs over which a model is split, "cluster pcs") cannot be read"""
    pcs = cfg.get("pcs")
    if pcs is None:
        return
    ok = lambda x: isinstance(x, str) and re.fullmatch(r"([\w.-]+@)?[\w.][\w.-]*", x)
    if not isinstance(pcs, dict) or set(pcs) - {"files", "helpers", "repo"} or not ok(pcs.get("files")) or not isinstance(pcs.get("helpers", []), list) or not all(map(ok, pcs.get("helpers", []))):
        die('"pcs" is {"files": "[USER@]PC with the model files", "helpers": ["[USER@]PC", ...], "repo": "bun-engine"}: bin/bun-engine cluster pcs')
    if len({pcs["files"], *pcs.get("helpers", [])}) != 1 + len(pcs.get("helpers", [])):
        die('"pcs": each PC stands there once')
    if not isinstance(pcs.get("repo", ""), str) or pcs.get("repo", "x").startswith("-"):
        die('"pcs": "repo" is the folder of this repository on those PCs')


def split(cfg, p):
    """is this model computed by all PCs together, its layers divided (RPC)? "pcs" in the file makes that the rule for a Qwen4 on RustingStrata.
    "rpc": false keeps a model on this PC; "remote" keeps it as a copy on each of two PCs; boards compute on this PC alone"""
    p = cfg.get("pools", {}).get(p.get("like"), p)
    return bool(cfg.get("pcs") and p.get("engine") == STANDARD and not is_muse(p) and "--deepseek" not in p.get("args", [])
                and p.get("rpc", True) and "remote" not in p and not p.get("boards") and "url" not in p and "among" not in p)


def no_jlens(cfg, name):
    """why replies of this model cannot be read with a J-Lens ("jlens" of an agent), as the pool file has it; "" if they can"""
    p = cfg["pools"].get(name)
    if p is None:
        return "the model %s is not in the cluster" % name
    if "among" in p or "url" in p:
        return "%s is %s: whether it runs with a lens is not known here" % (name, "a name for several models" if "among" in p else "a server of its own")
    p = cfg["pools"].get(p.get("like"), p)
    args = p.get("args", [])
    words = {w.split("=")[0] for w in args}
    if p.get("engine") != STANDARD or is_muse(p) or "--deepseek" in words:
        return "only Qwen4 on RustingStrata takes a J-Lens, and %s is not that" % name
    if "--jlens" not in words:
        return "%s runs without --jlens (the option is one of the model: --jlens FILE)" % name
    if split(cfg, p) or "remote" in p or "--rpc" in words:
        return "%s uses several PCs: a J-Lens reads on one card only" % name
    cards = pools_chats.value(args, "--cards") or ""
    gpus = p.get("gpus", [])
    gpus = cfg.get("gpu_pools", {}).get(gpus, {}).get("gpus", []) if isinstance(gpus, str) else gpus
    if len(gpus) > 1 or "--split" in words or cards == "all" or "," in cards:
        return "%s uses several cards: a J-Lens reads on one card only" % name
    if (pools_chats.value(args, "--parallel") or "1") != "1":
        return "%s answers several chats at once (--parallel): a J-Lens reads one chat" % name
    return ""


def found_for(pcs, p):
    """what "cluster tune" found for this split model (its "over_pcs"), if it was found with these PCs. One that leaves a PC out (an earlier version
    wrote such) does not count: every PC computes (#134)"""
    found = p.get("over_pcs", {})
    return found if pcs and not found.get("without") and found.get("pcs") == [pcs["files"], *pcs.get("helpers", [])] else {}


def add_lossy(lossy, own, rest, chats):
    """puts what "cluster tune --lossy" found into the options of "cluster --rusting" (own) and of the engine behind "--" (rest): gives (more options,
    the settings with which answers can differ). What was typed wins"""
    more, marks = [], []
    for name, value in lossy.items():
        if name.startswith("STRATA_"):
            more += ["--lossy-set", "%s=%s" % (name, value)]
        elif name in own or name in rest or name == "--tail-skip" and chats > 1:  # the engine does not take that one with --parallel
            continue
        elif name == "--kv":
            own[name] = value
        else:
            rest += [name, value]
        marks.append(written(name, value))
    return more, marks


def over_pcs(pcs, p, part, chats, modes=None):
    """(environment, command, chats at once) of a split model: "cluster --rusting" from this PC. The other PCs need SSH, this repository and the files.
    What stands in "args" wins over what "cluster tune" found"""
    args = list(p.get("args", []))
    cut = args.index("--") if "--" in args else len(args)
    words, tail = args[:cut], args[cut:]
    own, rest = {}, []
    while words:
        word = words.pop(0)
        flag, eq, value = word.partition("=")
        if flag in ("--ctx", "--chunk", "--kv", "--split", "--first", "--model", "--users", "--parallel", "--kv-store", "--copy"):
            own["--users" if flag == "--parallel" else flag] = value if eq else words.pop(0) if words else ""
        elif word in ("--endless", "--stages"):
            own[word] = None
        else:
            rest.append(word)
    env = {k: str(v) for k, v in p.get("env", {}).items()}
    if "QUANT_NAME" in env and "--model" not in own:  # the other PCs do not see this PC's variables
        own["--model"] = qwen4_files.asked_as(env["QUANT_NAME"])
    chats = int(own["--users"]) if str(own.get("--users", "")).isdigit() else chats
    if chats:  # None: nobody says a number, "cluster --rusting" takes CLUSTER_CHATS, fewer where the memory does not suffice
        own["--users"] = str(chats)
    found, helpers = found_for(pcs, p), pcs.get("helpers", [])
    if modes:  # the agents of this model have chat modes; over several PCs there is no shelf for "daily" ones
        own["--chat-modes"] = modes[0]
    typed = own.keys() & {"--split", "--endless"} or {"--hand-over", "--hand-over-always"} & set(rest)
    alone = bool(found.get("handover")) and not typed and not modes  # the PC with the files writes alone; where it cannot hold the model then, the other split
    if "--split" not in own:  # a typed one has a number for every PC
        if found.get("split"):
            own["--split"] = found["split"]
        if found.get("first") in helpers:
            own.setdefault("--first", found["first"])
        if found.get("stages") and helpers and not (alone or modes) and "--endless" not in own and not {"--hand-over", "--hand-over-always"} & set(rest):
            own["--stages"] = None
            if found["stages"] == 2 and not any("STRATA_RPC_STAGES" in x for x in rest + tail):
                rest += ["--set", "STRATA_RPC_STAGES=2"]  # patch 73
    if alone:
        own["--hand-over"] = None
        if found.get("other_split"):
            own["--else-split"] = found["other_split"]
    each = [w for key, flag in (("threads", "--threads-on"), ("margin", "--margin-on")) for pc, n in found.get(key, {}).items()
            if pc in ("this PC", pcs["files"], *helpers) for w in (flag, "%s=%d" % ("here" if pc == "this PC" else pc, n))]
    if own.get("--chunk") == "dynamic":  # for one PC alone ("pool tune" may have written it); all PCs read pieces of one size
        del own["--chunk"]
    if found.get("chunk"):
        own.setdefault("--chunk", str(found["chunk"]))
    if chats == 1 and not {"--mtp", "--mtp-model", "--spec", "--spec-type", "--dflash", "--draft-model"} & {w.split("=")[0] for w in [*own, *rest, *tail]}:
        rest += [w for pair in found.get("drafts", {}).items() for w in pair]  # with more chats the engine does not draft over several PCs
    switches, marks = add_lossy(found.get("lossy", {}), own, rest, chats)
    each += switches
    if marks:
        env[LOSSY] = "; ".join(marks)
    cmd = LAUNCH + ["cluster", "--rusting", pcs["files"]] + [w for h in helpers for w in ("--helper", h)]
    cmd += ["--repo", pcs["repo"]] if pcs.get("repo") else []
    cmd += ["--main", str(p["gpus"][0])] + [w for flag, value in own.items() for w in ([flag] if value is None else [flag, value])] + each + ["--port", "{port}"]
    cmd += ["--"] + rest + tail if rest or tail else []
    host = "127.0.0.1"
    return dict({"THREADS": str(len(part)), "Q4_HOST": host, "HOST": host, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, **env), cmd, chats or CLUSTER_CHATS


def keeps_copy(args):
    """does "strata run" with these options hold its own copy of all experts?"""
    return "all" in [v for k, v in zip(args, args[1:]) if k == "--ram"][-1:] or "--ram=all" in args


def embed_bytes(p):
    """the size of the files of the model that an entry of the embed engine loads, 0 if unknown"""
    args, known = p.get("args", []), embed_models.every()
    name = next((v for k, v in zip(args, args[1:]) if k == "--model"), None) or embed_models.chosen()
    entry = known.get(name, {})
    return entry.get("bytes", 0) + entry.get("mmproj", (None, 0))[1]


def small(p):
    """does this model need so little RAM that it does not count as a further one?"""
    engine = p.get("engine")
    return engine in SMALL and (engine != "embed" or embed_bytes(p) < SMALL_FILE)


def ram_gib():
    """0 if unknown"""
    return float(os.environ.get("POOLS_RAM_GIB") or ram.total())  # the tests: another PC's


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
        die("no %s: bin/bun-engine cluster example > runs/pools.json" % path)
    except ValueError as e:
        die("%s is not JSON: %s" % (path, e))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("pools"), dict) or (not cfg["pools"] and not os.environ.get("POOLS_STATE")):
        die('%s needs "pools": {"NAME": {...}}' % path)
    return cfg


def plain_http(name, host, port, key):
    """the note about a server on another PC that is reached without encryption"""
    return ("note    : %s is reached without encryption (http): %s can be read by whoever is in that network. Outside a network you trust, use "
            "https, or an SSH tunnel: ssh -N -L %d:127.0.0.1:%d %s, and \"url\": \"http://127.0.0.1:%d\"" % (name, "its key and the chats" if key else "the chats", port, port, host, port))


class External(tuple):
    """an entry of servers_of() that stands for providers on the internet (FreeLLM, #144): asked only by programs of this PC, only by name. people: who
    may, where the pool asks for keys. wait: seconds a request may wait when they say 503 with Retry-After (0: none)"""

    def __new__(cls, where, people, wait=0):
        self = tuple.__new__(cls, where)
        self.people, self.wait = tuple(people), wait
        return self


def external_of(name, p):
    """the entry "external": "freellm" of a pool file, or die"""
    if set(p) - {"url", "external", "model", "chats", "for", "off", "wait"} or p["external"] != "freellm":
        die('%s: "external" is "freellm", with "url", "model", "chats", "for", "wait" and "off" beside it (bun-engine freellm cluster writes it)' % name)
    found = re.fullmatch(r"http://127\.0\.0\.1:(\d+)/?", str(p.get("url", "")))
    if not found:
        die('%s: the proxy listens on this PC only, its "url" is http://127.0.0.1:PORT' % name)
    people = p.get("for", [])
    if not isinstance(p.get("model", ""), str) or not isinstance(people, list) or not all(isinstance(x, str) for x in people):
        die('%s: "model" is a text, "for" a list of the names of keys' % name)
    if type(p.get("chats", 1)) is not int or not 1 <= p.get("chats", 1) <= 8:
        die('%s: "chats" is a whole number from 1 to 8' % name)
    if type(p.get("wait", 0)) is not int or not 0 <= p.get("wait", 0) <= 600:
        die('%s: "wait" is a whole number of seconds, 0 to 600' % name)
    import freellm
    return External((False, "127.0.0.1", int(found[1]), freellm.token(), p.get("model") or "auto"), people, p.get("wait", 0))


def servers_of(cfg):
    """{name of a loaded entry with a "url": (https?, host, port, key, model there)}, or die"""
    out = {}
    for name, p in cfg["pools"].items():
        if "url" not in p or p.get("off"):
            continue
        if "external" in p:
            out[name] = external_of(name, p)
            continue
        if set(p) - {"url", "key", "model", "off", "chats"}:
            die('%s: a server on another PC has only "url", "key", "model", "chats" and "off"' % name)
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
            if "external" in pools[n]:
                die('%s stands for "%s", which is on the internet: no name may send a request there that does not say so' % (name, n))
        out[name] = [n for n in p["among"] if not pools[n].get("off")]
    return out


def check_spread(cfg):
    """die if "spread" (how the names behind an "among" share the requests, Spread in pools_server.py) says something else than it can"""
    s = cfg.get("spread", {})
    if not isinstance(s, dict) or set(s) - {"rule", "chats", "short"} or s.get("rule", "usual") not in ("usual", "left") or not isinstance(s.get("short", ""), str):
        die('"spread" has a "rule", usual or left, "chats", and "short": the name that is kept free for short questions')
    if not isinstance(s.get("chats", {}), dict) or not all(number(n) and n > 0 for n in s.get("chats", {}).values()):
        die('"spread": "chats" is how many chats each name takes at once, like {"laptop": 2}')


def check_auto(cfg):
    """die if "auto" (models are started on request, pools_demand.py) or what a model says about it cannot be read"""
    auto = cfg.get("auto", False)
    if not isinstance(auto, (dict, bool)) or isinstance(auto, dict) and (set(auto) - {"idle", "wait"} or not all(number(v) for v in auto.values())):
        die('"auto" is true, false or {"idle": seconds, "wait": seconds}')
    for name, p in cfg["pools"].items():
        if not all(isinstance(p.get(k, False), bool) for k in ("keep", "wanted")):
            die('%s: "keep" and "wanted" are true or false' % name)


def check_chats(cfg):
    """die if "chats" (how many each Qwen4 answers at once, pools_chats.py) is no number from 1 to 8"""
    for name, p in [("the pool file", cfg), *cfg["pools"].items()]:
        if "chats" in p and (not number(p["chats"]) or not 0 < p["chats"] < 9):
            die('%s: "chats" is how many are answered at once, 1 to 8' % name)
        for k in ("queue", "burst"):
            if k in p and (type(p[k]) is not int or not 0 <= p[k] <= 64):
                die('%s: "%s" is a whole number from 0 to 64' % (name, k))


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


def check_found(name, p):
    """die if "over_pcs" (what "cluster tune" found for a split model) cannot be read"""
    found = p.get("over_pcs", {})
    texts = lambda x: isinstance(x, list) and all(isinstance(y, str) for y in x)
    each = lambda x: isinstance(x, dict) and all(number(v) and v > 0 for v in x.values())  # {PC: threads, or MB of its card kept free}
    ok = {"pcs": texts, "without": texts, "split": lambda x: isinstance(x, str), "handover": lambda x: isinstance(x, bool), "other_split": lambda x: isinstance(x, str), "first": lambda x: isinstance(x, str), "users": lambda x: number(x) and 0 < x < 9, "chunk": lambda x: number(x) and x >= 64,
          "drafts": lambda x: isinstance(x, dict) and all(k in ("--mtp", "--spec-type", "--spec-draft-n-max") and isinstance(v, str) and re.fullmatch(r"[\w-]+", v) for k, v in x.items()),
          "threads": each, "margin": each, "stages": lambda x: isinstance(x, bool) or x == 2,
          "lossy": lambda x: isinstance(x, dict) and all(re.fullmatch(r"STRATA_\w+|--(kv|tail-skip|short)", k) and isinstance(v, str) and re.fullmatch(r"[\w.,]+", v) for k, v in x.items())}
    if not isinstance(found, dict) or not all(k in ok and ok[k](v) for k, v in found.items()):
        die('%s: "over_pcs" is written by "cluster tune" and cannot be read: remove it' % name)


def check_settings(name, p):
    """die if the settings of a model do not fit its engine"""
    if not good_name(name):
        die('"%s": a pool name must not be empty or contain ":" or "/"' % name)
    unknown = set(p) - {"engine", "gpus", "vram", "boards", "cores", "args", "model", "env", "off", "remote", "keep", "wanted", "chats", "rpc", "over_pcs", "queue", "burst"}
    if unknown:
        die("%s: unknown setting %s" % (name, ", ".join(sorted(unknown))))
    check_found(name, p)
    engine = p.get("engine")
    if engine not in ENGINES:
        die("%s: engine must be one of %s" % (name, ", ".join(ENGINES)))
    if not isinstance(p.get("gpus", []), list) or not all(map(number, p.get("gpus", []))) or not number(p.get("boards", 0)):
        die('%s: "gpus" is a list of card numbers, "boards" a number' % name)
    if not isinstance(p.get("args", []), list) or not all(isinstance(a, str) for a in p.get("args", [])):
        die('%s: "args" is a list of strings' % name)
    if "chats" in p and (engine != "rusting" or is_muse(p)):
        die('%s: "chats" is for Qwen4 on RustingStrata; elsewhere: "args": ["--users", "2"]' % name)
    for k in ("queue", "burst"):
        if k in p and (type(p[k]) is not int or not 0 <= p[k] <= 64):
            die('%s: "%s" is a whole number from 0 to 64 (requests the front server lets wait before 429; 0: off)' % (name, k))
    if not isinstance(p.get("rpc", True), bool):
        die('%s: "rpc" is true or false' % name)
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
    big = [n for n, p in pools.items() if not small(p)]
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


def with_modes(head, env, p, modes):
    """the options of "rusting run" for a model whose agents have chat modes. "daily" chats need the shelf; where the user asked for none, it is
    there for them alone (STRATA_SHELF_ONLY_DAILY, patch 77), so that no other chat goes onto the disk"""
    theirs = {x.split("=")[0] for x in head} & {"--shelf", "--smooth"} or "RUSTING_SHELF" in {**os.environ, **p.get("env", {})}
    head = head + ["--chat-modes", modes[0]]
    if modes[1] and not theirs:
        env["STRATA_SHELF_ONLY_DAILY"] = "1"
        head += ["--shelf", "8"]
    return head


def launch(name, p, part, first_board, copies, shared=False, chats=None, modes=None):
    """(environment, command, chats it answers at once) of a model's server on these cores; {port} is replaced by "up". first_board: its first FPGA board, copies: how many,
    shared: other models have cores of this PC too, chats: (args) -> how many at once"""
    engine, host = p["engine"], "127.0.0.1"
    mine, cards = p.get("gpus", []), p.get("boards", 0)
    env = {"CARDS": str(cards), "THREADS": str(len(part)), "Q4_HOST": host, "HOST": host,
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(map(str, mine))}
    if cards:
        env["BUN_ENGINE_FPGA"] = "--fpga --fpga-first %d" % first_board
    args = list(p.get("args", []))
    marks = []
    if not args and engine == "rusting":
        args = rusting_tuned(mine)
        args = within(args, len(part)) if shared else args
        marks = marks_of(tuned_file(mine))
    tuned, many = args != p.get("args", []), chats(args) if chats else 1
    if marks:
        if many > 1:  # the engine does not take that one with --parallel
            args, marks = without(args, ["--tail-skip 6"]), [x for x in marks if not x.startswith("--tail-skip")]
        env.update({LOSSY: "; ".join(marks)} if marks else {})
    if engine == "rusting" and many > 1 and pools_chats.value(args, "--parallel") is None:
        args = pools_chats.for_several(args, many) if tuned or not args else pools_chats.beside(args, many)
    if copies and engine != "rusting":
        many = "--parallel" if engine == "strata" else "--users"
        if many in args:
            die('%s has copies: they set "%s", take it out of "args"' % (name, many))
        args = [many, str(1 + copies)] + args
    if "vram" in p:  # the cards of a pool are CUDA0, CUDA1, ... for its server
        args = ["--vram", ",".join("CUDA%d=%d" % (i, p["vram"]) for i in range(len(mine)))] + args
    cut = args.index("--") if "--" in args else len(args)
    head, tail = args[:cut], args[cut:]
    if modes:
        head = with_modes(head, env, p, modes)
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
        cmd = LAUNCH + ([engine, "--llama"] if engine == "cluster" else [engine]) + behind  # "cluster" without --llama goes over the PCs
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
    return env, cmd, many if engine == "rusting" else pools_chats.chats_of({}, p, cmd, None)


def plan(cfg, gpus, boards, phys):
    """[{name, engine, port, env, cmd}], or die; port 0 is replaced by "up" """
    check_spread(cfg)
    check_auto(cfg)
    check_chats(cfg)
    check_pcs(cfg)
    try:
        notes = pools_agents.check(cfg)
    except pools_agents.Wrong as e:
        die(str(e))
    pools, copies = loaded_pools(cfg)
    for name, a in pools_agents.of(cfg).items():
        if "jlens" in a and a["model"] in cfg["pools"] and (why := no_jlens(cfg, a["model"])):
            notes.append("agent %s: its requests are refused, J-Space cannot be used: %s" % (name, why))
    warnings = notes + check_cards(pools, gpus) + check_pc(pools, gpus, boards)
    parts, out, board = share_cores(pools, phys), [], 0
    together = [n for n, p in pools.items() if split(cfg, p)]
    if len(together) > 1:
        die('one model at a time runs over all PCs, not %s: load one ("cluster switch NAME"), or give the others "rpc": false to run on this PC alone' % " and ".join(together))
    for name, p in pools.items():
        part, cards, many = parts[name], p.get("boards", 0), len(copies.get(name, []))
        alone = sum(not small(q) for q in pools.values()) < 2
        modes = pools_agents.modes(cfg, name)
        if name in together:
            env, cmd, chats = over_pcs(cfg["pcs"], p, part, p.get("chats") or cfg.get("chats") or found_for(cfg["pcs"], p).get("users"), modes)
            env["RUSTING_INSTANCE"] = name
        else:
            env, cmd, chats = launch(name, p, part, board, many, len(pools) > 1, lambda args: pools_chats.chats_of(cfg, p, args, gpus, alone, ram_gib()), modes)
        out.append({"name": name, "engine": p["engine"], "split": name in together, "gpus": p.get("gpus", []), "boards": list(range(board, board + cards)),
                    "cpus": dual.cpu_list(part), "cores": len(part), "env": env, "cmd": cmd, "chats": chats,
                    "spec": dict({k: v for k, v in p.items() if k not in ("remote", "keep", "wanted")}, copies=many if p["engine"] != "rusting" else 0, chats=chats,
                                 pcs=cfg["pcs"] if name in together else None)})  # another number of chats or copies restarts the server
        board += cards
    warnings += ['%s: the result of "cluster tune" in the pool file leaves a PC out and is not used: every PC computes. The next "cluster tune" takes it out' % n
                 for n in together if pools[n].get("over_pcs", {}).get("without")]
    warnings += ["%s: answers can differ from the usual ones (tuned with --lossy): %s" % (j["name"], j["env"][LOSSY]) for j in out if j["env"].get(LOSSY)]
    return out, warnings


def show(jobs, warnings):
    for w in warnings:
        print("warning : " + w)
    for j in jobs:
        print("%-8s: %s%s, GPU %s, board %s, %d core(s)%s" % (j["name"], j["engine"], " over all PCs (RPC)" if j.get("split") else "", ",".join(map(str, j["gpus"])) or "-",
                                                           ",".join(map(str, j["boards"])) or "-", j["cores"],
                                                           ", up to %d chats at once" % j["chats"] if j["chats"] > 1 else ""))
        print("          %s taskset -c %s %s" % (" ".join("%s=%s" % (k, shlex.quote(v)) for k, v in j["env"].items()), j["cpus"], shlex.join(j["cmd"])))
