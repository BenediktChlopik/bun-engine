"""bin/bun-engine: the commands of the pool, in the order of the help text and of the buttons."""

import getpass
import os
import shutil
import sys

import embed_models
from cli_base import alive, before_dashes, die, engine_choice, load, ON_GPU, path, POOLS, pools_module, rel, ROOT, RUSTING, say, server_runs
import cli_judge
from cli_build import become, env
from cli_fetch import models
from cli_table import arg, command, NO_WAIT, opt
from cli_pool import apply, base_of, cards_of, checked, config, note_missing, numbers, on_request, overview, pool_info, save, start_pool, url_of


@command("pool", "card pools, models and what is loaded", web=False)
def pool_list(names, got, extra):
    overview()


def qwen_on(gpus, llama):
    """a Qwen4 of the pool: on its standard engine, or with --llama on llama.cpp"""
    return {"engine": "cluster", "gpus": gpus, "args": pools_module().llama_args()} if llama else {"engine": pools_module().STANDARD, "gpus": gpus}


def muse_on(gpus, llama, args=()):
    """the same for Muse; args: for llama.cpp"""
    return {"engine": "muse", "gpus": gpus, "args": list(args)} if llama else {"engine": pools_module().STANDARD, "gpus": gpus, "args": ["--muse"]}


def mode_pools(mode, order, llama):
    """the models of a mode; order: the cards of this PC, the fastest first"""
    if mode == "bundled":  # both in the file, one loaded: it gets every card. bun-engine cluster switch changes over
        return {"qwen": qwen_on(order if llama else order[::-1], llama),  # RustingStrata: the last card also computes the output and the drafts
                "muse": dict(muse_on(order, llama, ["--ctx", "262144"]), off=True)}
    return {"muse": muse_on(order[:1], llama, ["--ctx", "16384"]),  # two models: the window stays small for the RAM
            "qwen": qwen_on(order[1:2], llama)}


@command("pool pcs", "one model over several PCs (RPC): the PC with the model files, then helpers; off: every model on this PC again. Without a word: what holds",
         args=[arg("PC", hint="me@laptop me@gaming", many=True, required=False)], options=[opt("repo", "DIR", "Folder of this repository there", hint="bun-engine"), NO_WAIT],
         own=True, label="Set PCs")
def pool_pcs(names, got, extra):
    cfg = config()
    if not names:
        pcs = cfg.get("pcs")
        if not pcs:
            return say("pcs     : none: every model runs on this PC alone. Several PCs: bun-engine cluster pcs me@laptop [me@gaming ...]")
        say("files   : %s" % pcs["files"])
        say("helpers : %s" % (", ".join(pcs.get("helpers", [])) or "none"))
        return say("over all: %s" % (", ".join(n for n, m in cfg["pools"].items() if pools_module().split(cfg, m)) or "no model of the file (a Qwen4 on RustingStrata would)"))
    if names == ["off"]:
        cfg.pop("pcs", None)
    else:
        cfg["pcs"] = dict({"files": names[0], "helpers": names[1:]}, **({"repo": got["repo"]} if "repo" in got else {}))
        say("pcs     : %s has the model files%s. \"ssh PC true\" has to work without a question; on each: this repository, \"rusting build\" and the model files" % (names[0], "".join(", %s helps" % n for n in names[1:])))
    apply(cfg, waits="no-wait" not in got)


@command("pool mode", "write the pool for this PC: per-card = one card for each model, bundled = all cards for one model at a time",
         args=[arg("MODE", hint="per-card or bundled")], options=[opt("engine", "rusting", "Only Qwen4, on this engine", hint="rusting"), opt("llama", label="on llama.cpp"), NO_WAIT], label="Set mode", confirm="Replace the pool file with the mode {0}?")
def pool_mode(names, got, extra):
    mode = names[0]
    if mode not in ("per-card", "bundled"):
        die("pool mode per-card, or pool mode bundled")
    if got.get("engine", "rusting") != "rusting":
        die("pool mode --engine: only rusting (Qwen4 on every card); without it Muse and Qwen4 share the cards")
    if "engine" in got and "llama" in got:
        die("--engine rusting or --llama, not both")
    pools_module()
    import strata
    cards = strata.cards()
    if not cards:
        die("nvidia-smi finds no card")
    if mode == "per-card" and len(cards) < 2:
        die("one card only: run one model alone (bun-engine start muse, or start qwen)")
    cfg = config()
    old = bool(cfg["pools"])
    order = [c[0] for c in cards]
    if "engine" in got:  # Qwen4 alone
        order = order[::-1] if mode == "bundled" else order
        cfg["pools"] = {"qwen": {"engine": "rusting", "gpus": order}} if mode == "bundled" else {"qwen%s" % (i + 1 if i else ""): {"engine": "rusting", "gpus": [n]} for i, n in enumerate(order)}
        if mode == "per-card":  # one name for all of them, the fastest first
            cfg["pools"]["all"] = {"among": list(cfg["pools"])}
    else:
        cfg["pools"] = mode_pools(mode, order, "llama" in got)
    cfg["gpu_pools"] = {}
    _, warnings = checked(cfg)
    if old:
        shutil.copyfile(POOLS, POOLS + ".bak")
        say("kept    : the pool file from before as %s.bak" % rel(POOLS))
    say("mode    : %s" % mode)
    for name, m in cfg["pools"].items():
        if "among" in m:
            say("          %-5s whichever of %s will be done first" % (name, ", ".join(m["among"])))
            continue
        say("          %-5s GPU %s%s" % (name, ",".join(map(str, m["gpus"])), "   (in the file, not loaded: bun-engine cluster switch %s)" % name if m.get("off") else ""))
    say("engine  : %s" % ("llama.cpp" if "llama" in got else "RustingStrata (llama.cpp instead: pool mode %s --llama)" % mode))
    note_missing(cfg["pools"].values())
    for w in warnings:
        say("note    : %s" % w)
    apply(cfg, waits="no-wait" not in got)


@command("pool group", "name a group of cards, or change it", args=[arg("NAME", hint="big")],
         options=[opt("gpus", "0[,1]", "Cards", required=True, hint="0 or 0,1"), opt("vram", "MiB", "VRAM per card, MiB", hint="all"), NO_WAIT],
         label="Add or change")
def pool_group(names, got, extra):
    cfg, name = config(), names[0]
    g = {"gpus": numbers(got["gpus"], "--gpus")}
    if "vram" in got:
        g["vram"] = numbers(got["vram"], "--vram")[0]
    gpus_here = pools_module().this_pc()[0]
    for card in g["gpus"]:
        if gpus_here is not None and card not in gpus_here:
            die("this PC has no GPU %d (it has %s)" % (card, ", ".join(map(str, gpus_here)) or "none"))
    say("%s: pool %s, GPU %s" % ("changed" if name in cfg["gpu_pools"] else "added  ", name, got["gpus"]))
    cfg["gpu_pools"][name] = g
    apply(cfg, waits="no-wait" not in got)


@command("pool ungroup", "remove a group of cards", args=[arg("NAME", "gpu_pools")], options=[NO_WAIT], confirm="Remove the card pool {0}?",
         danger=True)
def pool_ungroup(names, got, extra):
    cfg, name = config(), names[0]
    if name not in cfg["gpu_pools"]:
        die("no pool \"%s\"" % name)
    users = [n for n, m in cfg["pools"].items() if m.get("gpus") == name]
    if users:
        die("pool %s is used by %s: remove that first (bun-engine cluster remove NAME)" % (name, ", ".join(users)))
    del cfg["gpu_pools"][name]
    say("removed : pool %s" % name)
    apply(cfg, waits="no-wait" not in got)


@command("pool reload", "take over a runs/pools.json edited by hand", options=[NO_WAIT], label="Reload file")
def pool_reload(names, got, extra):
    apply(config(), waits="no-wait" not in got, write=False)


def usual_engine(name):
    """the engine of a model that is added under this name, if --engine does not say"""
    if name in embed_models.SERVED or embed_models.startable(embed_models.every().get(name, {})):
        return "embed"
    return {"muse": "muse", "embed": "embed", "speak": "speak", "fpga": "fpga", "aitherzeal": "fpga"}.get(name) or (pools_module().STANDARD if name.startswith("qwen") else None)


def add_copy(cfg, name, got, extra):
    """pool add NAME --like OTHER: one more name for the server of that model"""
    if set(got) - {"like", "off", "no-wait"} or extra:
        die("--like takes no other settings: the copy runs on the server of that model")
    m = {"like": got["like"]}
    if got["like"] not in cfg["pools"]:
        die("no model \"%s\" to copy" % got["like"])
    base = {k: v for k, v in cfg["pools"][got["like"]].items() if k != "off"}
    checked({"gpu_pools": cfg["gpu_pools"], "pools": {got["like"]: base, name: m}})
    if got.get("off"):
        m["off"] = True
    else:
        cfg["pools"][got["like"]].pop("off", None)
    cfg["pools"][name] = m
    say("added   : model %s, a copy of %s%s" % (name, got["like"], ", not loaded" if got.get("off") else ""))
    return apply(cfg, [got["like"]], "no-wait" not in got)


def add_elsewhere(cfg, name, got, extra):
    """pool add NAME --url URL | --among A,B: nothing that runs on this PC"""
    m = {"among": got["among"].split(",")} if "among" in got else {"url": got["url"], **{k: got[k] for k in ("key", "model") if k in got}}
    if set(got) - ({"among"} if "among" in got else {"url", "key", "model"}) - {"off", "no-wait"} or extra:
        die("--among takes no other settings" if "among" in got else "--url takes only --key and --model beside it")
    if got.get("off"):
        m["off"] = True
    cfg["pools"][name] = m
    checked(cfg)
    say("added   : %s, %s" % (name, "a name for " + " and ".join(m["among"]) if "among" in m else "the server at " + m["url"]))
    return apply(cfg, waits="no-wait" not in got)


def engine_of(cfg, name, got, extra):
    """(the engine of a new model, the words for it): what was asked for, else what its name says, and llama.cpp where only that can do it"""
    if got.get("engine") in ("llama", "llama.cpp"):
        del got["engine"]
        got["llama"] = True
    engine = got.get("engine") or ("strata" if "label" in got else usual_engine(name))  # files of one's own are a matter of Strata's setup
    if "llama" in got:
        if "engine" in got or engine not in (None, "muse", pools_module().STANDARD):
            die("--llama is Qwen4 or Muse on llama.cpp; it goes with no --engine, and not with the name %s" % name)
        engine = engine if engine == "muse" else "cluster"
        extra = extra if engine == "muse" else pools_module().llama_args(extra)
    elif engine == "muse" and "engine" not in got:
        theirs = [x for x in ("--vram", "--boards") if x[2:] in got or x[2:] in cfg["gpu_pools"].get(got.get("pool"), {})] + engine_choice().foreign(before_dashes(extra), muse=True)
        if theirs:
            say("engine  : llama.cpp, because of %s" % " ".join(theirs))
        else:
            engine, extra = pools_module().STANDARD, ["--muse"] + extra
    if engine == "embed" and name != "embed" and "--model" not in extra:  # "cluster add bge-m3": the model of that name
        model = embed_models.SERVED.get(name, name)
        if model in embed_models.every():
            extra = ["--model", model] + extra
    if not engine:
        die("which engine? --engine %s; Qwen4 on llama.cpp: --llama" % ", ".join(pools_module().ENGINES))
    return engine, extra


def cards_and_boards(cfg, name, m, engine, got):
    """where a new model runs: the pool or the cards that were named, else the first card no loaded model is on; the boards of this PC for an engine that wants them"""
    if engine in ("board", "fpga") and "boards" not in got:
        found = pools_module().this_pc()[1]
        if not found and engine == "board":
            die("%s needs an FPGA board in the pool, and this PC has none; on the CPU: --engine fpga" % name)
        if found:
            got["boards"] = str(found)
    if "pool" in got and "gpus" in got:
        die("--pool or --gpus, not both")
    if "pool" in got:
        if got["pool"] not in cfg["gpu_pools"]:
            die("no pool \"%s\": bun-engine cluster group %s --gpus 0" % (got["pool"], got["pool"]))
        m["gpus"] = got["pool"]
    elif "gpus" in got:
        m["gpus"] = numbers(got["gpus"], "--gpus")
    elif engine in ("muse", "strata", "rusting", "cluster"):
        here = list(pools_module().this_pc()[0] or [])
        busy = set().union(*(cards_of(cfg, other) for other in cfg["pools"].values() if not other.get("off")))
        if here:  # the first card no loaded model is on; all taken: the first one, and the plan says what to do
            m["gpus"] = [next((c for c in here if c not in busy), here[0])]


@command("pool add", "add a model to the pool and load it: muse, qwen..., a .gguf file", args=[arg("MODEL", hint="muse")],
         options=[opt("like", "NAME", "Copy of (shares that model, as one more user)", hint="qwen"),
                  opt("url", "URL", "A server on another PC", hint="http://192.168.1.20:8080"), opt("key", "KEY", "Key of the pool there", hint="none"),
                  opt("among", "A,B", "A name for several: a free one of them answers", hint="laptop,qwen"), opt("engine", "E", "Engine", choices="engines"), opt("llama", label="on llama.cpp"), opt("pool", "P", "Card pool", choices="gpu_pools"),
                  opt("gpus", "0[,1]", "Cards (without a pool)", hint="0 or 0,1"), opt("vram", "MiB", "VRAM per card, MiB", hint="all"),
                  opt("cores", "N", "CPU cores", hint="equal part"), opt("boards", "N", "FPGA boards", hint="none"),
                  opt("model", "FILE", "Model file (muse, fpga) or repo (ternary)", hint="default"),
                  opt("quant", "Q", "Qwen4 quant", hint="UD-IQ3_XXS"), opt("label", "NAME", "Own Qwen4 files (strata setup --label)", hint="none"),
                  opt("off", label="add without loading it"), opt("local", label="on this PC only, not over all PCs"), opt("card", "0[,1]", web=False), opt("board", "N", web=False), NO_WAIT],
         extra="engine", label="Add model")
def model_add(names, got, extra):
    cfg, name = config(), names[0]
    for new, old in (("card", "gpus"), ("board", "boards")):
        if new in got:
            if old in got:
                die("--%s or --%s, not both" % (new, old))
            got[old] = got.pop(new)
    if name.endswith(".gguf"):  # a ternary file, as "bun-engine start FILE.gguf" takes it
        got.setdefault("engine", "ternary")
        got.setdefault("model", name)
        name = os.path.basename(name)[:-5].lower()
    if name in cfg["pools"]:
        die("there is a model \"%s\" already: bun-engine cluster remove %s first" % (name, name))
    if "like" in got:
        return add_copy(cfg, name, got, extra)
    if "url" in got or "among" in got:
        return add_elsewhere(cfg, name, got, extra)
    engine, extra = engine_of(cfg, name, got, extra)
    m = {"engine": engine}
    cards_and_boards(cfg, name, m, engine, got)
    for key in ("vram", "cores", "boards"):
        if key in got:
            m[key] = numbers(got[key], "--" + key)[0]
    if "model" in got:
        m["model"] = os.path.abspath(got["model"]) if os.path.exists(got["model"]) else got["model"]
    if "quant" in got:
        if engine not in ("strata", "rusting", "cluster"):
            die("--quant is for the Qwen4 engines strata, rusting and cluster")
        m["env"] = {"QUANT_NAME": got["quant"]}
    if "label" in got:
        if engine != "strata":
            die("--label is for the strata engine")
        extra = ["--label", got["label"]] + extra
    if extra:
        m["args"] = extra
    if "local" in got:
        m["rpc"] = False
    checked({"gpu_pools": cfg["gpu_pools"], "pools": {name: m}})  # the model by itself, also with --off
    if got.get("off"):
        m["off"] = True
    cfg["pools"][name] = m
    say("added   : model %s (%s)%s" % (name, "llama.cpp" if engine == "cluster" else engine, ", not loaded" if got.get("off") else ""))
    note_missing([m])
    apply(cfg, [name], "no-wait" not in got,
          hint="To have it in the file without loading it: add --off. Then: bun-engine cluster switch %s" % name)


def models_named(names):
    cfg = config()
    for name in names:
        if name not in cfg["pools"]:
            die("no model \"%s\" (there: %s)" % (name, ", ".join(cfg["pools"]) or "none; bun-engine cluster add ..."))
    return cfg


def load_models(cfg, names, waits, switching=False, leave=()):
    bases, leave = [base_of(cfg, n) for n in names], list(leave)
    for name in [*names, *bases]:  # a copy needs the model it is a copy of
        for key in ("off", "wanted"):
            cfg["pools"].get(name, {}).pop(key, None)
    if switching:
        mine = cards_of(cfg, cfg["pools"][bases[0]])
        split = pools_module().split
        one = split(cfg, cfg["pools"][bases[0]])  # one model at a time runs over all PCs
        for name, m in cfg["pools"].items():
            if base_of(cfg, name) != bases[0] and (mine & cards_of(cfg, m) or one and split(cfg, m)):
                leave.append(name)
                if not m.get("off"):
                    m["off"] = True
    apply(cfg, list(dict.fromkeys([*bases, *names])), waits, hint="To load it in place of the other one: bun-engine cluster switch %s\nTo start it when there is room: bun-engine cluster load %s --when-free" % (names[0], names[0]), leave=leave)


@command("pool load", "load models while the pool runs; the others keep running", args=[arg("NAME", "models", many=True)],
         options=[opt("when-free", label="start it as soon as there is room, without taking any away from others", button="Load when there is room"), NO_WAIT], when="unloaded")
def model_load(names, got, extra):
    cfg = models_named(names)
    if "when-free" not in got:
        return load_models(cfg, names, "no-wait" not in got)
    for name in names:
        m = cfg["pools"][name]
        if {"url", "among"} & set(m):
            die("%s does not run on this PC" % name)
        if m.get("off"):
            m["wanted"] = True
        else:
            say("loaded  : %s, or it is as soon as the pool runs" % name)
    apply(cfg, waits=False)
    say("waits   : %s. It starts as soon as there is room; no other model is stopped for it. See: bun-engine cluster; not any more: bun-engine cluster unload %s" % (", ".join(names), names[0]))


@command("pool auto", "on: a request for a model that is not loaded waits, and the model is started as soon as there is room; off: it is refused at once. Without a word: what holds",
         args=[arg("ON|OFF", hint="on", required=False)], options=[opt("idle", "SECONDS", "Without a question for so long, a model makes room", hint="60"), opt("wait", "SECONDS", "A request waits at most", hint="600"), NO_WAIT],
         own=True)
def pool_auto(names, got, extra):
    cfg = config()
    if not names and not got.keys() & {"idle", "wait"}:
        return say("requests: they %s" % ("start models (pool auto off: no longer)" if cfg.get("auto") else "start no model (pool auto on)"))
    if names and names[0] not in ("on", "off"):
        die("pool auto on, or pool auto off")
    if names == ["off"]:
        cfg.pop("auto", None)
        say("off     : a request for a model that is not loaded is refused at once")
    else:
        for line in on_request(cfg, *(numbers(got[k], "--" + k)[0] if k in got else None for k in ("idle", "wait"))):
            say(line)
        say("on      : a request for a model that is not loaded waits until it is started; one that nobody asked for %d s makes room" % cfg["auto"]["idle"])
    if not cfg["pools"]:
        say("note    : no model is in the pool yet: bun-engine get qwen, then bun-engine cluster auto on")
    apply(cfg, waits=False)


@command("pool chats", "how many chats each Qwen4 of the pool answers at once: auto (2 on a card of 8 GB or less, up to 4 above, as many as fit; one model over several PCs: 4), or 1 to 8. With a NAME only that model. "
         "Without a word: what holds", args=[arg("NUMBER", hint="auto", required=False), arg("NAME", "models", required=False)], options=[NO_WAIT], own=True)
def pool_chats(names, got, extra):
    cfg = config()
    if not names:
        info = pool_info()
        for m in info["models"]:
            if m["chats"]:
                say("chats   : %-10s %d now, %d of %d places open" % (m["name"], m["chats"]["busy"], m["chats"]["open"], m["chats"]["most"]))
        return say("set     : %s%s" % (cfg.get("chats", "auto"), "".join(", %s %d" % (n, m["chats"]) for n, m in cfg["pools"].items() if "chats" in m)))
    many = None if names[0] == "auto" else int(names[0]) if names[0].isdigit() and 0 < int(names[0]) < 9 else die("pool chats auto, or a number from 1 to 8")
    if len(names) > 1:
        models_named(names[1:])  # or it ends here
        places = [cfg["pools"][names[1]]]
    else:  # for all: what single models said is gone
        places = [cfg, *cfg["pools"].values()]
    for x in places:
        x.pop("chats", None)
    if many:
        places[0]["chats"] = many
    say("chats   : %s%s" % (names[1] + " answers " if len(names) > 1 else "each Qwen4 answers ", "%d at once" % many if many else "as many at once as fit its card and the RAM, 2 at least"))
    if server_runs("pool"):
        say("note    : a model whose number changes starts again; its chats are read anew once")
    apply(cfg, waits=False)


@command("pool keep", "this model never makes room for another one that somebody asks for (pool auto); --not: it may again", args=[arg("NAME", "models")],
         options=[opt("not", label="it may make room again"), NO_WAIT], own=True, label="Keep loaded")
def model_keep(names, got, extra):
    cfg = models_named(names)
    m = cfg["pools"][base_of(cfg, names[0])]
    m.pop("keep", None)
    if "not" not in got:
        m["keep"] = True
    say("%s: %s" % ("may go " if "not" in got else "stays  ", names[0]))
    apply(cfg, waits=False)


@command("pool use", "run exactly these models: load them and unload all others", args=[arg("NAME", "models", many=True)], options=[NO_WAIT],
         label="Run these", confirm="Run only {0} and unload every other model?", pick=True)
def model_use(names, got, extra):
    cfg = models_named(names)
    keep = set(names) | {base_of(cfg, n) for n in names}
    for name, m in cfg["pools"].items():
        if name not in keep:
            m["off"] = True
            m.pop("wanted", None)
    load_models(cfg, names, "no-wait" not in got, leave=[n for n in cfg["pools"] if n not in keep])


@command("pool unload", "unload models; they stay in the file", args=[arg("NAME", "models", many=True)], options=[NO_WAIT], when="loaded")
def model_unload(names, got, extra):
    cfg = models_named(names)
    for name, m in cfg["pools"].items():
        if name in names or m.get("like") in names:  # without its model a copy answers nothing
            m["off"] = True
            m.pop("wanted", None)
    apply(cfg, waits="no-wait" not in got, leave=[n for n, m in cfg["pools"].items() if n in names or m.get("like") in names])


@command("pool switch", "load NAME in place of the models on its cards", args=[arg("NAME", "models")], options=[NO_WAIT],
         label="Switch to this", confirm="Load {0} and unload the models on its cards?")
def model_switch(names, got, extra):
    load_models(models_named(names), names, "no-wait" not in got, switching=True)


@command("pool swap", "unload OLD, then load NEW in its place", args=[arg("OLD", hint="muse"), arg("NEW", hint="qwen")], options=[NO_WAIT],
         label="Swap")
def pool_swap(names, got, extra):
    old, new = names
    cfg = models_named([old])
    if old == new:
        die("swap a model for another one")
    if new not in cfg["pools"]:  # not in the file yet: it takes over the cards of OLD
        engine = usual_engine(new)
        if engine not in ("muse", pools_module().STANDARD):
            die("no model \"%s\": bun-engine cluster add %s --engine ... --off first" % (new, new))
        gpus = cfg["pools"][base_of(cfg, old)].get("gpus")
        cfg["pools"][new] = (muse_on if engine == "muse" else qwen_on)(gpus, False)
        note_missing([cfg["pools"][new]])
    if base_of(cfg, old) == base_of(cfg, new):
        die("%s and %s are one model" % (old, new))
    for name, m in cfg["pools"].items():
        if name == old or m.get("like") == old:
            m["off"] = True
    load_models(cfg, [new], "no-wait" not in got, leave=[n for n, m in cfg["pools"].items() if n == old or m.get("like") == old])


@command("pool remote", "another PC answers first for NAME while its card is free (there: bun-engine start share); off: no longer",
         args=[arg("NAME", "models"), arg("URL", hint="http://192.168.1.20:8100")], options=[opt("key", "KEY", "Key"), NO_WAIT], label="Other PC", web=False)
def pool_remote(names, got, extra):
    name, url = names if len(names) == 2 else die("pool remote NAME http://ADDRESS:8100 | off")
    cfg, remote = models_named([name]), pools_module().remote
    m, url = cfg["pools"][base_of(cfg, name)], url.rstrip("/").removesuffix("/v1")
    if url == "off":
        m.pop("remote", None)
        say("removed : the other PC of %s" % name)
        return apply(cfg, waits="no-wait" not in got)
    url = url if "://" in url else "http://" + url
    if not remote.split(url):
        die("the address looks like http://192.168.1.20:8100")
    key = got.get("key") or remote.load_keys().get(url)
    try:
        now = remote.ask(url, "/health")[1]
        if remote.ask(url, "/v1/models", key)[0] == 401:
            key = getpass.getpass("key of the other PC (there: bun-engine users list): ") if sys.stdin.isatty() and "key" not in got else None
            if not key or remote.ask(url, "/v1/models", key)[0] == 401:
                die("the other PC does not take this key. There: bun-engine users add main-pc; here: add --key KEY")
        say("answers : %s, its card is %s" % (url, {"ready": "free", "busy": "needed for something else"}.get(now.get("card"), now.get("card"))))
    except OSError as e:
        say("note    : %s does not answer now (%s); it is used as soon as it does" % (url, e))
    if key:
        remote.save_key(url, key)
    m["remote"] = url
    apply(cfg, waits="no-wait" not in got)


@command("pool remove", "take a model out of the file", args=[arg("NAME", "models")], options=[NO_WAIT],
         confirm="Remove {0} from the pool file?", danger=True)
def model_remove(names, got, extra):
    cfg = models_named(names)
    copies = [n for n, m in cfg["pools"].items() if m.get("like") == names[0]]
    if copies:
        die("%s has copies (%s): remove them first" % (names[0], ", ".join(copies)))
    fronts = [n for n, m in cfg["pools"].items() if names[0] in m.get("among", [])]
    if fronts:
        die("%s stands behind %s: remove that first" % (names[0], ", ".join(fronts)))
    del cfg["pools"][names[0]]
    say("removed : model %s" % names[0])
    apply(cfg, waits="no-wait" not in got)


@command("pool tune", "try settings for the cluster and keep what is faster in total: the one model over all PCs (\"cluster pcs\"), or copies on several PCs",
         args=[arg("NAME=USER@PC", many=True, required=False)],
         options=[opt("people", "N", "Long chats at once", hint="PCs + 1"), opt("fill", "N", "Tokens each hands over", hint="6000"), opt("minutes", "N", "No new try after, minutes", hint="0"),
                  opt("repo", "DIR", "This repository on the other PCs", hint="bun-engine"), opt("free-mib", "PC=MIB", "This much free memory on a PC's card is enough (a desktop keeps the rest)", hint="3060=9000"), opt("docker", "USER@PC=CONTAINER:/REPO", "A PC whose engine runs in a Docker container; several: with commas"),
                  opt("copies", label="copies, each PC its own model, also with \"cluster pcs\""), opt("no-alone", label="without tuning each PC first"),
                  opt("cluster", label="also two PCs as one model"), opt("compare", label="one model over all PCs: also each PC alone, and say which is fastest"),
                  opt("allow-drop", label="also measure without a PC or card; such a result is only said, never written"),
                  opt("keep-all", label="never leave out a PC or card (the standard now)"),
                  opt("not-here", label="this PC only measures"), opt("fresh", label="forget earlier results"),
                  opt("lossy", label="also settings with which answers can differ; the result and every start say which"),
                  opt("dry-run", label="only say what would be tried")], web=False)
def pool_tune(names, got, extra):
    busy = [n for n in (*ON_GPU, "pool") if alive(n)]
    if busy and "dry-run" not in got:
        die("the cards have to be free: bun-engine stop %s   (on the other PCs, too)" % " ".join(dict.fromkeys(busy)))
    for key in ("people", "fill"):
        if key in got:
            numbers(got[key], "--" + key)
    words = [x for k, v in got.items() for x in (["--" + k] if v is True else ["--" + k, v])]
    become([sys.executable, ROOT + "/scripts/pool/pool_tune.py", *names, *words, "--file", POOLS, "--speeds", path("pool", "state.json") + ".speed"])


def talk_sides(names):
    """two models that answer: [(name, address, model)], the address of "embed" or None, and what "talk" has to say about it"""
    cfg, small = config(), pools_module().SMALL
    chats = lambda: [n for n, m in cfg["pools"].items() if not m.get("off") and cfg["pools"][base_of(cfg, n)].get("engine") not in small and "external" not in m]
    alone = next((n for n in ("rusting", "qwen", "cluster", "bantam", "muse") if server_runs(n)), None)
    if not chats() and not names and alone and not server_runs("pool"):  # no pool, but a server: it speaks for both
        url = load(alone)["url"] + "/v1"
        sides = [(alone + "-a", url, alone), (alone + "-b", url, alone)]
        ear = (load("embed")["url"] + "/v1", "embed") if server_runs("embed") else None
        return sides, ear, "the running server \"%s\" speaks for both" % alone
    if not cfg["pools"]:
        if names:
            die("the pool is empty; without --with it is set up by itself")
        if not os.path.isfile(RUSTING + "/target/release/rustingstrata") and not env("RUSTING_BIN"):
            die("the pool is empty, and RustingStrata is not built: bun-engine rusting build\nor take another engine: bun-engine cluster add qwen --engine strata, or --llama")
        cards_here = list(pools_module().this_pc()[0] or []) or die("nvidia-smi finds no card")
        cfg["pools"] = {"qwen": {"engine": "rusting", "gpus": cards_here[:1], "chats": 1}, "qwen2": {"like": "qwen"}}
        if models()["embed"][1] and len(pools_module().dual.cores()) > 1:
            cfg["pools"]["embed"] = {"engine": "embed", "cores": 1}
        checked(cfg)
        save(cfg)
        say("added   : %s to %s: one loaded Qwen4 on RustingStrata with two names" % (", ".join(cfg["pools"]), rel(POOLS)))
    elif not chats() and not names:
        die("no model of the pool is loaded: bun-engine cluster load NAME")
    for name in names:
        if name not in chats():
            die("no loaded model \"%s\" to talk with (there: %s)" % (name, ", ".join(chats()) or "none"))
    if not server_runs("pool"):
        start_pool(True)
    two = names or sorted(chats(), key=lambda n: pools_module().is_muse(m := cfg["pools"][base_of(cfg, n)]) or m["engine"] not in ("rusting", "strata", "cluster"))[:2]  # Qwen4 first
    url = url_of(cfg) + "/v1"
    sides = [(n, url, n) for n in two] if len(two) > 1 else [("%s-a" % two[0], url, two[0]), ("%s-b" % two[0], url, two[0])]
    ear = next((n for n, m in cfg["pools"].items() if m.get("engine") == "embed" and not m.get("off")), None)
    ear = (url, ear) if ear else (load("embed")["url"] + "/v1", "embed") if server_runs("embed") else None
    return sides, ear, "one model speaks for both" if len(two) < 2 else ""


@command("pool judge", "Claude Confidence: Claude checks answers of the local models. on, off, auto, also, skip, route abo|api, owner, set, preview, check, answer, show, usage, resume",
         args=[arg("ACTION", required=False), arg("VALUE", required=False, many=True)], own=True)
def pool_judge(names, got, extra):
    cli_judge.act(names)


@command("pool judge-status", "Claude Confidence: settings, checks and the tokens they took", options=[opt("json", label="as JSON")], reads=True, own=True)
def pool_judge_status(names, got, extra):
    cli_judge.overview("json" in got)


@command("pool claude-chat", "one turn of a chat with Claude, by your subscription (abo) or your API key (api); off unless \"cluster judge chat abo|api on\"",
         args=[arg("WAY", hint="abo | api")], options=[opt("stdin", label="the conversation as JSON from standard input")], reads=True, own=True)
def pool_claude_chat(names, got, extra):
    cli_judge.chat(names[0], sys.stdin.read() if "stdin" in got else "")


@command("pool talk", "two models of the pool talk with each other in vectors (RustingStrata), JEPA listens in between; an empty pool gets two Qwen4 names",
         args=[arg("TOPIC", many=True, required=False, hint="Should this PC get a second card?")],
         options=[opt("task", label="a task: one works, the other reviews, a result in the end"), opt("continue", label="the last talk goes on"),
                  opt("join", label="say something after each message", web=False), opt("turns", "N", "Messages", hint="8"), opt("words", "N", "Words per message", hint="120"), opt("with", "A,B", "Which two models", hint="qwen,qwen2"),
                  opt("role-a", "TEXT", "What the first one does", hint="brings ideas"), opt("role-b", "TEXT", "What the second one does", hint="examines them"),
                  opt("text", label="pass messages on as text"), opt("mix", "PERCENT", "Prediction in the vectors, %", hint="what the check found"),
                  opt("check", label="only check again whether the vectors are understood"), opt("no-jepa", label="without the listener"),
                  opt("no-sources", label="without your sources"), opt("sources-jepa", label="JEPA's guess orders your sources")], web=False)
def pool_talk(names, got, extra):
    two = got["with"].split(",") if "with" in got else []
    if two and len(two) != 2:
        die("--with wants two names: --with qwen,qwen2")
    if "check" in got and names or not names and not {"check", "continue"} & set(got):
        die("a topic is needed: bun-engine cluster talk \"Tea or coffee?\"; or --check without one")
    for key in ("turns", "words", "mix"):
        if key in got:
            numbers(got[key], "--" + key)
    if int(got.get("mix", 0)) > 100:
        die("--mix is a percentage")
    sides, ear, note = talk_sides(two)
    say("talk    : %s and %s%s" % (sides[0][0], sides[1][0], " (%s)" % note if note else ""))
    cmd = [sys.executable, ROOT + "/scripts/pool/talk.py"]
    for side in sides:
        cmd += ["--side", *side]
    if "role-b" in got and "role-a" not in got:
        got["role-a"] = ""
    cmd += ["--role=" + got[k] for k in ("role-a", "role-b") if k in got]
    cmd += ["--%s=%s" % (k, got[k]) for k in ("turns", "words") if k in got]
    if "mix" in got:
        cmd.append("--mix=%g" % (int(got["mix"]) / 100))
    cmd += ["--" + k for k in ("text", "check", "task", "continue", "join", "no-sources", "sources-jepa") if k in got]
    if "check" in got:
        become(cmd)
    if "no-jepa" in got:
        say("jepa    : off")
    elif ear:
        cmd += ["--encoder", *ear]
    else:
        say("jepa    : off, it needs the small model \"embed\": bun-engine get embed, then bun-engine cluster add embed --cores 1")
    become(cmd + ["--", " ".join(names)])  # so that Ctrl-C reaches it alone


@command("swarm", "a task for several small models of the pool: a router names the roles, their models answer, a judge makes one answer; off until the pool file has a \"swarm\" part",
         args=[arg("TASK", many=True, hint="Write a function and say in German what it does")],
         options=[opt("role", "A,B", "These roles, without asking the router", hint="code,translate"), opt("tokens", "N", "Longest answer of each model", hint="800")], web=False)
def swarm(names, got, extra):
    cfg = config()
    sys.path.insert(0, ROOT + "/scripts/pool")
    import swarm as S
    try:
        S.setup(cfg)
    except S.SwarmError as e:
        die(str(e))
    if "tokens" in got:
        numbers(got["tokens"], "--tokens")
    if not server_runs("pool"):
        die("the pool does not run: bun-engine start pool")
    cmd = [sys.executable, ROOT + "/scripts/pool/swarm.py", "--url", url_of(cfg) + "/v1", "--pools", POOLS]
    cmd += ["--%s=%s" % (k, got[k]) for k in ("role", "tokens") if k in got]
    become(cmd + ["--", " ".join(names)])
