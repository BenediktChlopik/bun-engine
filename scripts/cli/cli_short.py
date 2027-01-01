"""bin/bun-engine: the short commands (issue #77): status, get, start, stop, logs, bench (and "pool", in cli_pool_commands.py).
MODEL stands for the server or engine behind it; the longer words still work."""

import os
import sys

import ports
from cli_base import alive, before_dashes, die, engine_choice, load, ON_GPU, POOLS, say, server_runs, SERVERS, TOOL
from cli_build import become, call, env, need_submodule, python
from cli_fetch import models
from cli_table import COMMANDS, terminal
from cli_start import free_to_start, launch_command, note_server, PICKED, TYPED
from cli_pool import cards_now, config, save, start_pool
from cli_commands import port_of, refuse_card_job
from cli_jobs import night_gives_way
from cli_pool_commands import load_models, models_named

ALIASES = {"aitherzeal": "bantam"}  # a model's name for the server that runs it
CHATS = ("muse", "qwen")  # the two that can run side by side in the pool
NOW = {"strata": "start qwen --engine strata", "rusting": "start qwen", "muse": "start muse --llama", "run": "start aitherzeal",
       "cluster": "start cluster", "ternary": "start FILE.gguf", "embed": "start embed", "speak": "get speak, start speak",
       "fpga": "start fpga", "web": "start", "download": "get MODEL", "hardware": "status", "measure": "bench MODEL --report",
       "worker": "start --lend ADDRESS"}  # what "note" says to whoever types an old word


def get_link(link, args):
    import hugging_face
    build, new = option(args, "--file"), "--new" in args
    if [a for a in args if a != "--new"]:
        die("get LINK takes only --file BUILD and --new")
    if hugging_face.parse(link)[0] == hugging_face.UNSLOTH:
        need_submodule()  # its files lie in that folder, which has to be there first
    hugging_face.get(link, build or "", new)


def get(args):
    yes = "--yes" in args
    args = [a for a in args if a != "--yes"]
    known = models()
    if not args or args[0].startswith("-"):
        for name, (what, there, _) in known.items():
            say("%-10s %-9s %s" % (name, "installed" if there else "-", what))
        return say("get one with: bun-engine get MODEL")
    name, more = args[0], args[1:]
    if "/" in name:  # a link of Hugging Face, or OWNER/REPO (issue #58)
        return get_link(name, more)
    if name not in known:
        die("get what? %s, or a link of Hugging Face (other files: bun-engine download NAME)" % ", ".join(known))
    what, _, steps = known[name]
    if set(more) - {"--dry-run"}:
        die("get %s takes only --dry-run and --yes" % name)
    say("%s\n%s" % (what, "\n".join("step    : bun-engine " + " ".join(x) for x in steps) or "nothing to do, it is installed"))
    if more or not steps:
        return
    if not yes:
        if not sys.stdin.isatty():
            die("get asks before it downloads; without a terminal: bun-engine get %s --yes" % name)
        if input("download and prepare? [y/N] ").strip().lower() not in ("y", "yes"):
            die("nothing done")
    for step in steps:
        call([sys.executable, TOOL] + step)


def bench(args):
    """tok/s of a running server; --report: all measuring steps; --tune: keep the fastest settings; --check: same answers as before tuning?
    --load: the work of "cluster tune" and its three figures (pool_tune_bench.py)"""
    report, tune, answers, work = "--report" in args, "--tune" in args, "--check" in args, "--load" in args
    args = [a for a in args if a not in ("--report", "--tune", "--check", "--load")]
    name = ALIASES.get(args[0], args[0]) if args and args[0] in [*SERVERS, *ALIASES] else None
    more = args[1:] if name else args
    if report + tune + answers + work > 1:
        die("one of --report, --tune, --check and --load")
    if answers:
        if name not in (None, "qwen", "rusting"):
            die("bench --check is for qwen and rusting")
        become([sys.executable, TOOL, "rusting", "check"] + more)
    if report:
        if name not in ("muse", "qwen", "rusting"):
            die("bench --report what? muse, qwen or rusting")
        python("measure.py", [name] + more)
    if tune:
        if name in ("qwen", "rusting"):
            become([sys.executable, TOOL, "rusting", "tune"] + more)
        if name not in (None, "cluster"):
            die("bench --tune is for qwen, rusting and cluster")
        python("tune.py", more)
    if not any(a.startswith("http") for a in more):
        chat = [n for n in ([name] if name else ["muse", "qwen", "rusting", "bantam", "cluster", "ternary", "fpga", "pool"]) if alive(n)]
        if name and not chat:
            die("%s is not running: bun-engine start %s" % (name, name))
        if chat:
            more = [load(chat[0])["url"]] + more
    python("pool_tune_bench.py" if work else "bench_tps.py", more)


def option(args, flag):
    """takes "flag VALUE" or "flag=VALUE" out of the words before "--"; returns the value"""
    for i, word in enumerate(args):
        if word == "--":
            break
        if word == flag:
            if i + 1 >= len(args):
                die("%s wants a value" % flag)
            value = args[i + 1]
            del args[i:i + 2]
            return value
        if word.startswith(flag + "="):
            del args[i]
            return word.split("=", 1)[1]
    return None


def start_several(names, args):
    """"start A B": chat models share the pool, the others are servers of their own"""
    if set(args) - {"--no-wait"}:
        die("several models at once take only --no-wait; set options with one model at a time")
    chats = [n for n in names if n in CHATS]
    if len(chats) < 2:
        chats = []
    others = [n for n in names if n not in chats]
    if any(n not in SERVERS or n in ("pool", "web") for n in others):
        die("start what? muse, qwen, embed, speak")
    if chats:
        if not config()["pools"]:
            call([sys.executable, TOOL, "pool", "mode", "per-card"])
        cfg = models_named(chats)
        if not alive("pool") and cfg.get("port", ports.POOL) == ports.POOL:  # one address for "start": the port of one model (#108)
            free_to_start("pool", ports.ENGINE)  # says who holds it
            cfg["port"] = ports.ENGINE
            save(cfg)
            say("note    : the models answer on port %d, as one alone does (\"port\" in %s; it was %d)" % (ports.ENGINE, POOLS, ports.POOL))
        load_models(cfg, chats, "--no-wait" not in args)
        if not alive("pool"):
            start_pool("--no-wait" not in args)
    for name in others:
        call([sys.executable, TOOL, "start", name] + args)


def choose_engine(name, args, gpu):
    """--engine, --llama, --users and --lora of "start"; puts another engine than the usual one into PICKED. Returns the engine's options"""
    own = name in ("door", "thoughts", "ahead")  # their --engine is the address of the server behind them, and stays with them
    engine, users, lora = None if own else option(args, "--engine"), option(args, "--users"), option(args, "--lora")
    what = {"qwen": "qwen", "muse": "muse --fast" if "--fast" in before_dashes(args) else "muse"}.get(name)
    c = engine_choice()
    engine = {"llama": "llama.cpp"}.get(engine, engine)
    if what and "--llama" in before_dashes(args):
        if engine not in (None, "llama.cpp"):
            die("--engine or --llama, not both")
        args.remove("--llama")
        engine = "llama.cpp"
    if users is not None and (not users.isdigit() or int(users) < 1 or name not in ("qwen", "rusting", "muse", "cluster")):
        die("--users N is for qwen, rusting, muse and cluster")
    if engine is not None and not what:
        die("--engine is for qwen and muse")
    if lora is not None:
        if name not in ("qwen", "cluster") or engine not in (None, "llama.cpp", "tandem"):
            die("--lora is for qwen on llama.cpp; for Strata the adapter is merged into the model (docs/lora.md)")
        if not os.path.isfile(lora):
            die("no such file: " + lora)
        engine = (engine or "llama.cpp") if name == "qwen" else None
    if engine is not None:
        found = c.by_engine(what, engine)
        if not found:
            die("--engine for %s: %s" % (what, ", ".join(short for short, _, _ in c.ENGINES[what].values())))
    else:
        entry, found = None, None
        words = [x.split("=")[0] for x in before_dashes(args) if x.startswith("-")]
        if what == "muse --fast":  # not on RustingStrata: llama.cpp, or Strata if that was measured to be faster and no option says otherwise
            if "--" not in args and set(words) <= {"--ctx", "--port", "--no-wait", "--dry-run", "--foreground", "--fast"}:
                entry = c.chosen(what, cards_now(), gpu)
            engine = entry["engine"] if entry else "llama.cpp"
        elif what:
            theirs = c.foreign(before_dashes(args), muse=what == "muse") + (["--users"] if what == "muse" and users not in (None, "1") else [])
            if what == "muse" and env("CARDS", "0") != "0":  # FPGA boards for its layers: only llama.cpp has them
                theirs.append("CARDS=" + env("CARDS"))
            if theirs:  # an option that only the engine before knows
                engine = "llama.cpp" if what == "muse" else "strata"
                say("engine  : %s, because of %s" % (engine, " ".join(theirs)))
            elif (entry := c.chosen(what, cards_now(), gpu)) and entry["engine"] != "rusting":
                say("note    : %s was faster on this PC (bun-engine status); to take it: --engine %s" % (entry["engine"], entry["engine"]))
            if what == "muse" and not theirs:
                users = None  # one, which is all it answers at a time
        found = c.by_engine(what, engine) if engine else None
    if found:
        words, more = list(found[0]), found[1]
        if what == "muse --fast":
            args = [a for a in args if a != "--fast"]
        if "--ctx" in words and any(a.split("=")[0] == "--ctx" for a in before_dashes(args)):  # said by the user: not twice
            del words[words.index("--ctx"):words.index("--ctx") + 2]
        PICKED[name] = (words, engine)
        os.environ.update(more)
    if users is not None:
        args = ["--parallel" if PICKED.get(name, (SERVERS[name]["run"],))[0][0] in ("strata", "rusting") else "--users", users] + args
    if lora is not None:
        args = args + ([] if "--" in args else ["--"]) + ["--lora", os.path.abspath(lora)]
    return args


def start_with_keys(name, keys, args):
    """"start MODEL --keys FILE": the model behind the pool's address, which asks for the keys of "bun-engine users" """
    keys = os.path.abspath(keys)
    if not os.path.isfile(keys):
        die("no such file: %s (make it with: USERS_FILE=%s bun-engine users add NAME)" % (keys, keys))
    if name not in ("qwen", "muse", "embed", "speak"):
        die("--keys is for qwen, muse, embed and speak")
    if set(args) - {"--no-wait"}:
        die("--keys takes no further options; set them with: bun-engine cluster add %s -- OPTIONS" % name)
    if alive("pool"):
        die("the pool is running already. First: bun-engine stop pool")
    os.environ["USERS_FILE"] = keys
    tool = [sys.executable, TOOL, "pool"]
    if name not in config()["pools"]:
        call(tool + ["add", name, "--off"])
    call(tool + ["use", name])
    start_pool("--no-wait" not in args)


def other_file(args):
    """the words of "start other": the FILE that is typed alone is the engine's --other"""
    if args and args[0].endswith(".gguf"):
        args = ["--other", os.path.abspath(args[0])] + args[1:]
    elif args and args[0] in ("flash-next-iq2xs", "flash-next-iq3xxs"):  # "download NAME" fetched it
        args = ["--other"] + args
    if not any(a == "--other" or a.startswith("--other=") for a in args):
        die("start other what? bun-engine start other FILE.gguf")
    return args


def six(argv, typed=False):
    """rewrites what the six commands allow into what the table of commands takes; None: it is done here"""
    verb, args = argv[0], argv[1:]
    if verb in ("logs", "stop"):
        args = [ALIASES.get(a, a) for a in args]
        if {"llama", "llama.cpp", "strata"} & set(args):
            die("Qwen4 runs under its own name on every engine but \"rusting\": bun-engine %s qwen" % verb)
    if verb == "stop" and args and all(a in SERVERS for a in args):
        for name in args:
            if name in CHATS and not load(name) and server_runs("pool") and name in config()["pools"]:
                call([sys.executable, TOOL, "pool", "unload", name])
            else:
                COMMANDS[[c["words"] for c in COMMANDS].index(["stop"])]["run"]([name], {}, [])
        return None
    if verb != "start" or {"-h", "--help"} & set(args):
        return [verb] + args
    lend = option(args, "--lend")
    if lend is not None:
        return ["worker", lend] + args
    if args and args[0] in ("llama", "llama.cpp", "strata"):  # by the engine, as "start rusting": Qwen4 on it
        args = ["qwen", "--engine", "strata" if args[0] == "strata" else "llama.cpp"] + args[1:]
    names = []
    while args and not args[0].startswith("-") and (args[0] in SERVERS or args[0] in ALIASES or args[0].endswith(".gguf")):
        names.append(ALIASES.get(args[0], args[0]))
        args = args[1:]
        if names[0] in ("ternary", "other"):  # its MODEL follows
            break
    if not names:
        if not args or args[0].partition("=")[0] == "--port":
            return ["web"] + args
        return [verb] + args
    if len(names) > 1:
        return start_several(names, args)
    name = names[0]
    if name.endswith(".gguf"):
        name, args = "ternary", [os.path.abspath(name)] + args
    if name == "other":
        args = other_file(args)
    if name == "share":  # its options are its own, --engine and --gpu too
        TYPED[name] = [w for w in args if w not in ("--no-wait", "--foreground")]  # "autoupdate" and jobs start it again with them
        return ["start", name] + args
    keys = option(args, "--keys")
    if keys is not None:
        return start_with_keys(name, keys, args)
    TYPED[name] = [w for w in args if w not in ("--no-wait", "--foreground")]
    gpu = option(args, "--gpu") if SERVERS.get(name, {}).get("run", [""])[0] != "embed" else None  # "embed" takes it itself
    several = gpu is not None and (gpu == "all" or "," in gpu and all(x.isdigit() for x in gpu.split(",")))
    if gpu is not None and not gpu.isdigit() and not several:
        die("--gpu wants the card's number")
    args = choose_engine(name, args, gpu)
    if gpu is not None:
        engine = PICKED.get(name, (SERVERS[name].get("run") or [""],))[0][0]
        if several and engine != "rusting":
            die("--gpu 0,1 is for RustingStrata (start rusting, or --engine rusting). Strata: start qwen -- without --gpu it uses every card")
        if name == "qwen" and engine == "strata":
            args = ["--main", gpu, "--helpers", "none"] + args
        elif engine == "rusting":  # its launcher picks the card itself
            args = ["--cards" if several else "--main", gpu] + args
        else:
            os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu)
    if "--foreground" in args:
        args.remove("--foreground")
        port = option(args, "--port")
        cmd = launch_command(name, args, port_of({} if port is None else {"port": port}, name))
        if typed:
            if name in ON_GPU:
                night_gives_way()
            note_server(["start", name, "--foreground"] + ([] if port is None else ["--port", port]), name, refuse_card_job)
        become(cmd)
    return ["start", name] + args


terminal("get", "download and prepare a model: [MODEL], or a LINK of Hugging Face [--file BUILD] [--new: also in place of an earlier version]; without it the list", get)
terminal("bench", "tok/s of a running server: [MODEL] [--report | --tune | --check | --load]", bench)
