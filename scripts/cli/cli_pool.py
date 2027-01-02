"""bin/bun-engine, the pool: runs/pools.json says which models there are, scripts/pool/pools.py runs them. Also what "status" shows of
servers, models and cards."""

import glob
import importlib.util
import json
import os
import shlex
import signal
import subprocess
import sys
import time

import kept_logs
import pools_judge
import ports
import embed_models
from cli_base import (
    address, alive, die, endpoint, engine_choice, forget, health, live_module, load, one_at_a_time, path, pool_state, POOLS, pools_module,
    rel, ROOT, RUSTING, say, server_runs, SERVERS, signal_server, STATE, STOP_WAIT, tail)
from cli_build import env
from cli_fetch import models
from cli_start import free_to_start, settle, spawn, wait


def config():
    try:
        with open(POOLS) as f:
            cfg = json.load(f)
    except FileNotFoundError:
        cfg = {"port": ports.POOL}
    except ValueError as e:
        die("%s is not JSON: %s" % (rel(POOLS), e))
    cfg.setdefault("gpu_pools", {})
    cfg.setdefault("pools", {})
    return cfg


def save(cfg):
    os.makedirs(os.path.dirname(POOLS), exist_ok=True)
    with open(POOLS + ".tmp", "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(POOLS + ".tmp", POOLS)


def checked(cfg, hint=""):
    """the plan for this PC, or the reason why it does not work; nothing is started or written"""
    pools = pools_module()
    try:
        return pools.plan(cfg, *pools.this_pc())
    except SystemExit as e:
        text = str(e).removeprefix("pools: ")
        die(text + ("\n" + hint if hint and text.startswith("GPU ") else ""))


def url_of(cfg):
    return address(cfg.get("port", ports.POOL))


def log_of(name):
    """the log of a model of the pool, as path() and tail() want it"""
    return "pool-" + pools_module().log_name(name)


def report(names):
    """say which of the models came up; end with the log if one did not"""
    models = pool_state()["models"]
    for n in names:
        if models[n]["state"] == "ready":
            say("ready   : %s" % n)
    failed = [n for n in names if models[n]["state"] == "ended"]
    if failed:
        say("\n".join(tail(log_of(failed[0]), 15)))
        die("%s did not start; the lines above are the end of %s. It stays in the file: bun-engine cluster unload %s"
            % (", ".join(failed), rel(path(log_of(failed[0]), "log")), failed[0]))


def loaded_all(names, s):
    state = pool_state(s)
    return state is not None and all(state["models"].get(n, {}).get("state") != "loading" for n in names)


def door_elsewhere(cfg):
    """a note if the front door runs but does not lead to this cluster: then requests do not wait for it while it starts anew, and the night shift cannot run"""
    port = cfg.get("port", ports.POOL)
    if cfg.get("pcs") and alive("door") and not any(x.endswith((":%d" % port, ":%d/v1" % port)) for x in shlex.split(load("door")["command"])):
        say("note    : the front door leads elsewhere, not to the cluster. For requests that wait, and for the night shift: bin/bun-engine stop door, "
            "then bin/bun-engine start door")


def start_pool(waits, llama=False):
    cfg = config()
    if not cfg["pools"]:  # every model that is here, started when somebody asks for it
        for line in on_request(cfg):
            say(line)
        if not cfg["pools"]:
            die("no models yet: bun-engine cluster add qwen")
        save(cfg)
    if llama:  # this time; the pool server does the same to what it reads
        cfg, notes = pools_module().on_llama(cfg)
        for n in notes:
            say("note    : " + n)
    jobs, _ = checked(cfg)
    note_missing(jobs)
    later = cfg.get("auto") or any(m.get("wanted") for m in cfg["pools"].values())
    if not jobs and not pools_module().servers_of(cfg) and not later:
        die("no model is loaded: bun-engine cluster load NAME   (or: bun-engine cluster auto on, then a request starts them)")
    with one_at_a_time():
        free_to_start("pool", cfg.get("port", ports.POOL))
        door_elsewhere(cfg)
        for old in glob.glob(glob.escape(STATE) + "/pool-*.log"):  # of the models that ran the last time
            kept_logs.keep(old)
            if os.path.isfile(old):
                os.remove(old)
        p, s = spawn("pool", [sys.executable, ROOT + "/scripts/pool/pools.py", "up"] + ["--llama"] * llama + [POOLS], cfg.get("port", ports.POOL), POOLS_STATE=path("pool", "state.json"), POOLS_LOGS=STATE)
    names = [j["name"] for j in jobs]
    if not names:
        wait("pool", lambda: pool_state(s) is not None, lambda: p.poll() is not None, s)
        return say("address : %s/v1; %s\nstop    : bun-engine stop pool" % (s["url"], "a model starts when somebody asks for it, or as soon as there is room: %s" % ", ".join(
            n for n, m in cfg["pools"].items() if "url" not in m) if later else "only servers on other PCs answer there"))
    if not waits:
        settle("pool", p, s)
        say("starting: pool (%s). See: bun-engine status, bun-engine logs pool -f" % ", ".join(names))
        return
    say("starting: pool with %s (log: %s)" % (", ".join(names), rel(path("pool", "log"))))
    exited = lambda: p.poll() is not None
    seconds = wait("pool", lambda: loaded_all(names, s), exited, s)
    state = pool_state(s)
    if all(state["models"][n]["state"] == "ended" for n in names):  # nothing came up: leave nothing behind
        signal_server("pool", s, signal.SIGTERM)
        p.wait(STOP_WAIT * 6)
        forget("pool")
        say("\n".join(x for n in names for x in tail(log_of(n), 15)))
        die("no model of the pool started; the lines above are the end of %s" % ", ".join(rel(path(log_of(n), "log")) for n in names))
    report(names)
    say("address : %s/v1 (after %.0f s); \"model\" in a request picks one\nstop    : bun-engine stop pool" % (s["url"], seconds))


def on_request(cfg, idle=None, wait=None):
    """sets "auto" in the pool file's settings, and puts every model that is on this PC into it, not loaded. Returns what to say about it"""
    now = cfg.get("auto") if isinstance(cfg.get("auto"), dict) else {}
    cfg["auto"] = {**{"idle": 60, "wait": 600}, **now, **{k: v for k, v in (("idle", idle), ("wait", wait)) if v is not None}}
    here, there, said = models(), cfg["pools"], []
    cards = list(pools_module().this_pc()[0] or [])
    for name, m in (("qwen", {"engine": "rusting", "gpus": cards[:1]}), ("muse", {"engine": "rusting", "gpus": cards[1:2] or cards[:1], "args": ["--muse"]}),
                    ("embed", {"engine": "embed", "cores": 1}), ("speak", {"engine": "speak"}),
                    *((m, {"engine": "embed", "cores": 1, "args": ["--model", m]}) for s, m in embed_models.SERVED.items() if s != "embed")):
        if name not in there and here[name][1] and (cards or "gpus" not in m):
            there[name] = dict(m, off=True)
            said.append("added   : %s%s" % (name, ", GPU %d" % m["gpus"][0] if "gpus" in m else ""))
    return said


def note_missing(models):
    if any(m.get("engine") == "rusting" for m in models) and not env("RUSTING_BIN") and not os.path.isfile(RUSTING + "/target/release/rustingstrata"):
        say("note    : RustingStrata is not built yet: bun-engine rusting build (or on llama.cpp: --llama)")


def apply(cfg, asked=(), waits=True, hint="", write=True, leave=()):
    """check the file, save it, and have a running pool server follow it. asked, leave: the models that the user wants loaded, and unloaded: that goes
    before what requests have started (pool auto)"""
    checked(cfg, hint)
    if write:
        save(cfg)
    if not alive("pool"):
        say("saved   : %s. Start the pool with: bun-engine start pool" % rel(POOLS))
        return
    s = load("pool")
    if not server_runs("pool"):
        die("the pool server is gone: bun-engine stop pool, then bun-engine start pool")
    gone = lambda: not server_runs("pool")
    wait("pool", lambda: pool_state(s) is not None, gone)  # it takes the signal from now on
    before = pool_state(s)
    with open(path("pool", "state.json") + ".asked", "w") as f:
        json.dump({"load": list(asked), "unload": list(leave)}, f)
    os.kill(s["pid"], signal.SIGHUP)
    wait("pool", lambda: pool_state(s)["seq"] > before["seq"], gone)
    after = pool_state(s)
    if after["error"]:
        die("the pool server did not take it over: " + after["error"].removeprefix("pools: "))
    old, new = before["models"], after["models"]
    for n in old:
        if n not in new:
            say("unloaded: %s" % n)
    started = [n for n in new if new[n]["pid"] != old.get(n, {}).get("pid")]
    for n in started:
        if n in old and n not in asked and old[n]["state"] != "ended":
            say("note    : %s is restarted: its settings or its share of the CPU cores changed" % n)
    if not started:
        return
    if not waits:
        say("loading : %s in the background. See: bun-engine status" % ", ".join(started))
        return
    say("loading : %s" % ", ".join(started))
    wait("pool", lambda: loaded_all(started, s), gone)
    report(started)


def numbers(text, what):
    if not all(x.isdigit() for x in text.split(",")):
        die("%s wants a number%s" % (what, "s like 0 or 0,1" if what == "--gpus" else ""))
    return [int(x) for x in text.split(",")]


def base_of(cfg, name):
    """the model whose server answers for this name: itself, or what it is a copy of"""
    return cfg["pools"].get(name, {}).get("like", name)


def cards_of(cfg, model):
    model = cfg["pools"].get(model.get("like"), model)
    g = model.get("gpus", [])
    return set(cfg["gpu_pools"].get(g, {}).get("gpus", []) if isinstance(g, str) else g)


def variant(model):
    """which files of its engine a model runs, if not the usual ones"""
    args = model.get("args", [])
    label = args[args.index("--label") + 1] if "--label" in args[:-1] else ""
    return " ".join(x for x in ("llama.cpp" if model.get("engine") == "cluster" else "", model.get("env", {}).get("QUANT_NAME"), label) if x)


def mode_of(m):
    """the chat mode of a model of the pool file ("pool chatmode"): normal, endless or daily; None: it has no modes (only a Qwen4 on RustingStrata has)"""
    args = m.get("args", [])
    if m.get("engine") != "rusting" or {"--muse", "--deepseek", "--plain"} & set(args):
        return None
    return "daily" if "--smooth" in args else "endless" if "--endless" in args else "normal"


def pool_info():
    """the pool file and what the pool server does with each model of it"""
    cfg, pools = config(), pools_module()
    running = server_runs("pool")
    now = (pool_state(load("pool")) or {}) if running else {}
    live, far = now.get("models", {}), now.get("far", {})
    models = []
    for name, m in cfg["pools"].items():
        of, waits = base_of(cfg, name), now.get("waiting", {}).get(name)
        off = name in now.get("out", []) or m.get("off") and name not in now.get("on", [])
        if off and waits:
            state = "waiting"
        elif off:
            state = "not loaded"
        elif not running:
            state = "loads with the server"
        elif "url" in m:
            state = {"ready": "ready", "away": "does not answer"}.get(far.get(name), "not applied")
        elif "among" in m:
            state = "a name for " + ", ".join(m["among"])
        elif of in live:
            state = "failed" if live[of]["state"] == "ended" else live[of]["state"]
        else:
            state = "not applied"
        base = cfg["pools"].get(of, m)
        if live.get(of, {}).get("engine", base.get("engine")) != base.get("engine"):  # start pool --llama
            base = dict(base, engine=live[of]["engine"])
            m = base if of == name else m
        models.append({"name": name, "engine": base.get("engine") or ("among" if "among" in m else "external" if "external" in m else "server"),
                       "variant": "copy of " + of if of != name else "the internet, through " + m["url"] if "external" in m else m.get("url") or variant(m),
                       "remote": m.get("remote"), "far": live.get(name, {}).get("remote") or "asked when the pool runs",
                       "pool": base.get("gpus") if isinstance(base.get("gpus"), str) else None,
                       "gpus": sorted(cards_of(cfg, m)), "state": state, "why": waits["why"] if off and waits else "", "asked": waits["asked"] if waits else 0, "keep": bool(m.get("keep")),
                       "mode": mode_of(m) if of == name and "url" not in m and "among" not in m else None, "split": bool(pools.split(cfg, m)), "trim": trim_of(m),
                       "no_jlens": pools.no_jlens(cfg, name),
                       "chats": (now.get("places", {}).get(name) or live.get(name, {}).get("chats")) if state == "ready" else None,
                       "live": live_module().of("http://127.0.0.1:%d" % live[name]["port"]) if state == "ready" and live.get(name, {}).get("port") else None})
    return {"file": rel(POOLS), "url": load("pool")["url"] + "/v1" if running else None, "gpu_pools": cfg["gpu_pools"], "models": models, "pcs": cfg.get("pcs"), "auto": pools_module().settings(cfg),
            "chats": chats_now(cfg, models), "agents": agents_now(cfg, models, running), "defaults": cfg.get("agent_defaults", {}), "judge_skip": [n for n in pools_judge.config()["not_agents"].split(",") if n],
            "people": sorted(set(pools_module().users.load_keys().values())),
            "sources": sources_now(), "no_jepa": "" if importlib.util.find_spec("numpy") else "Needs numpy on this PC."}


def agents_now(cfg, models, running):
    """the agents of the pool file: their settings, their address, and what their model does"""
    states, base = {m["name"]: m["state"] for m in models}, url_of(cfg)
    return [{"name": n, "set": a, "url": "%s/agents/%s/v1" % (base, n),
             "state": "off" if a.get("off") else "no model" if a.get("model") not in states else states[a["model"]] if running else "pool is off"} for n, a in cfg.get("agents", {}).items()]


def trim_of(m):
    """is thinking that looped hidden from this model? "off" only where its pool file says so"""
    args = m.get("args", [])
    return "off" if "--trim-loops=off" in args or any(a == "--trim-loops" and b == "off" for a, b in zip(args, args[1:])) else "on"


def sources_now():
    """[{"name", "on"}] of "bun-engine sources", for the ticks of an agent"""
    import diet_sources
    return [{"name": n, "on": bool(s.get("on"))} for n, s in sorted(diet_sources.registry().items())]


def chats_now(cfg, models):
    """several chats at once: {"set": the number of the pool file or "auto", "has": is there a model it counts for, and over all models that answer "busy", "open", "most"}"""
    there = [m["chats"] for m in models if m["chats"]]
    return {"set": cfg.get("chats", "auto"), "has": any(m.get("engine") == "rusting" and "--muse" not in m.get("args", []) for m in cfg["pools"].values()),
            **{k: sum(c[k] for c in there) for k in ("busy", "open", "most")}}


def overview():
    info = pool_info()
    say("file    : %s" % info["file"])
    say("server  : %s" % (info["url"] or "not running (bun-engine start pool)"))
    if info["auto"]:
        say("requests: they start models; one that nobody asked for %d s makes room, a request waits up to %d s" % (info["auto"]["idle"], info["auto"]["wait"]))
    if info["chats"]["most"] > 1:
        say("chats   : %(busy)d now, %(open)d places open, up to %(most)d (bun-engine cluster chats)" % info["chats"])
    for name, g in info["gpu_pools"].items():
        say("pool  %-10s GPU %s%s" % (name, ",".join(map(str, g.get("gpus", []))), ", %d MiB per card" % g["vram"] if "vram" in g else ""))
    for m in info["models"]:
        where = "pool %s" % m["pool"] if m["pool"] else "GPU %s" % (",".join(map(str, m["gpus"])) or "-")
        what = {"failed": "failed (bun-engine logs pool)", "not applied": "not applied: bun-engine cluster reload", "not loaded": "not loaded, a request starts it" if info["auto"] else "not loaded",
                "waiting": "waits%s: %s" % (" (%d request%s)" % (m["asked"], "" if m["asked"] == 1 else "s") if m["asked"] else "", m["why"] or "for its turn")}.get(m["state"], m["state"])
        say("model %-10s %-8s %-16s %s%s" % (m["name"], m["engine"], where, what, "  (%s)" % m["variant"] if m["variant"] else ""))
        if m["remote"]:
            say("      %-10s first: %s, %s" % ("", m["remote"], {"ready": "its card is free", "busy": "its card is needed there"}.get(m["far"], m["far"])))
    for a in info["agents"]:
        say("agent %-16s %-10s %s%s" % (a["name"], a["set"]["model"], a["state"], ", for %s" % a["set"]["user"] if a["set"].get("user") else ""))
    if not info["models"]:
        say("no models yet: bun-engine cluster add qwen")


def gone(name, seconds):
    end = time.time() + seconds
    while alive(name):
        if time.time() > end:
            return False
        time.sleep(0.1)
    return True


def since(seconds):
    return "%.0f s" % seconds if seconds < 90 else "%.0f min" % (seconds / 60) if seconds < 5400 else "%.1f h" % (seconds / 3600)


def service_info(name):
    """a server that bun-engine started (running or ended), or None"""
    s = load(name)
    if not s:
        return None
    got = {"url": endpoint(name, s["url"]), "port": s["port"], "pid": s["pid"], "up": round(time.time() - s["time"]), "engine": s.get("engine"), "typed": s.get("typed"),
           "terminal": bool(s.get("terminal"))}
    if s.get("differs"):  # started with settings of "tune --lossy"
        got["differs"] = s["differs"]
    if s.get("terminal") and not alive(name):
        return None  # its end stood in its terminal
    if name == "pool" and alive(name) and not server_runs(name):
        return dict(got, state="broken")
    if not alive(name):
        return dict(got, state="stopped", last=next((x for x in reversed(tail(name, 5)) if x.strip()), "")[:150])
    models = (pool_state(s) or {"models": {}})["models"] if name == "pool" else {}
    if any(m["state"] == "loading" for m in models.values()):
        return dict(got, state="loading")
    if models and all(m["state"] == "ended" for m in models.values()):
        return dict(got, state="failed")
    if health(s["url"], SERVERS[name].get("page", "")) != "ready":  # its last line shows that something happens
        return dict(got, state="loading", last=next((x for x in reversed(tail(name, 5)) if x.strip()), "")[:150])
    return dict(got, state="ready", live=live_module().of(s["url"]) if SERVERS[name]["path"] == "/v1" and name not in ("pool", "freellm") else None)


def gpu_cards():
    try:
        found = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []
    return [dict(zip(("index", "name", "used", "total", "util"), (x.strip() for x in line.split(",", 4)))) for line in found]


def cards_now():
    return ["%s, %s" % (c["index"], c["name"]) for c in gpu_cards()]


def engine_lines():
    """for "status": what "start" would take, and why"""
    c = engine_choice()
    for what, entry in c.read().items():
        if what not in c.ENGINES or "measured" not in entry:
            continue
        if entry.get("cards") != c.names(cards_now()):
            yield "%s: measured with other cards" % what
        else:
            yield "%s: %s, the fastest of %s (writes / reads, tok/s; %s)" % (what, entry["engine"], "; ".join(
                "%s %.0f / %.0f" % (n, m["gen"], m["prompt"]) for n, m in entry["measured"].items()), entry.get("time", "?"))
