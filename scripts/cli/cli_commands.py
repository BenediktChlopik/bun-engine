"""bin/bun-engine: the commands start, stop, status, autostart, hardware, logs and web, in the order of the help text and of the buttons."""

import glob
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

import cli_autoupdate
import cli_voice
import kept_logs
import ports
from cli_base import (
    address, alive, boot, die, endpoint, forget, health, live_module, load, ON_GPU, one_at_a_time, path, POOLS, port_words, read_json, rel, ROOT, say,
    server_runs, SERVERS, service_module, signal_server, STATE, STOP_WAIT, taken, TOOL, write_state)
from cli_build import become, script_path
from cli_fetch import installed
from cli_engines import ENGINES
from cli_table import arg, command, NO_WAIT, opt, version
from cli_start import free_to_start, launch_command, PICKED, pool_differs, settle, spawn, start_web, TYPED, url_of_server, wait, web_link, web_ready
import cli_cards
import cli_times
import cli_judge
from pools_judge import config as judge_config
from cli_pool import engine_lines, gpu_cards, note_missing, pool_info, service_info, since, start_pool
from cli_chats import chats_now, with_games
from cli_cluster import cluster_info, cluster_words, other_pcs
from cli_loaded import loaded_info
from cli_logs import gather, places_from, places_text, pool_logs, show_all
from cli_jobs import card_job, job_info, JOBS, job_words, night_gives_way, nightshift_lossy, nightshift_on
from cli_qwen4 import qwen4_info


def port_of(got, name):
    text = got.get("port")
    if text is None:
        return SERVERS[name]["port"]
    if not text.isdigit() or not 0 < int(text) < 65536:
        die("--port wants a number")
    return int(text)


def refuse_card_job(name, got):
    if name in ON_GPU and "dry-run" not in got and (job := card_job()):
        how = "end it in its terminal" if job.get("terminal") else "bun-engine job stop %s" % JOBS.get(job.get("kind"), {}).get("lane", "work")
        die("%s needs the card for itself. Wait for it, or: %s" % (job["title"], how))


@command("start", "start a server in the background; returns when it answers", args=[arg("SERVER", "servers")],
         options=[opt("port", "N", "port", web=False), NO_WAIT, opt("llama", label="on llama.cpp this time", needs="llama"), opt("dry-run", label="only show the plan", button="Check", needs="dry_run")],
         extra="server", when="stopped")
def start(names, got, extra):
    name, waits = names[0], "no-wait" not in got
    if name in ON_GPU and "dry-run" not in got and night_gives_way() and not extra and alive(name) and ("port" not in got or port_of(got, name) == load(name)["port"]):
        return say("%s: the night shift has started it again, it runs" % name)
    refuse_card_job(name, got)
    if name == "pool":
        if extra or set(got) - {"no-wait", "llama"}:
            die("start pool takes only --llama and --no-wait; models and port are in %s (bun-engine cluster add ...)" % rel(POOLS))
        TYPED[name] = ["--llama"] * ("llama" in got)  # a job that stops the pool starts it again with it
        return start_pool(waits, "llama" in got)
    if "llama" in got and name == "cluster":
        extra = ["--llama"] + extra
    elif "llama" in got:
        die("--llama is for qwen, muse, cluster and pool")
    port = port_of(got, name)
    if name == "web":
        if extra or set(got) - {"port"}:
            die("start web [--port N]")
        service = service_module().installed(STATE)
        return start_web(service["port"] if service and "port" not in got else port)
    cut = extra.index("--") if "--" in extra else len(extra)
    if name == "ternary" and all(x.startswith("-") for x in extra[:cut]):
        die("start ternary MODEL: \"bun-engine ternary list\" names them")
    ours = (["--dry-run"] if "dry-run" in got else []) + extra[:cut]
    opts = ours + extra[cut:]
    if {"--dry-run", "--plan-compare", "-h", "--help"} & set(ours):  # these only print: nothing to put in the background
        become(launch_command(name, opts, port))
    with one_at_a_time():
        refuse_card_job(name, got)  # it may have begun meanwhile
        free_to_start(name, port)
        if PICKED.get(name, (SERVERS[name]["run"],))[0][:1] == ["rusting"]:
            note_missing([{"engine": "rusting"}])
        p, s = spawn(name, launch_command(name, opts, port), port, url=url_of_server(name, port))
    if not waits:
        settle(name, p, s)
        say("starting: %s. See: bun-engine status, bun-engine logs %s -f" % (name, name))
        return
    say("starting: %s (log: %s)" % (name, rel(path(name, "log"))))
    seconds = wait(name, lambda: p.poll() is None and health(s["url"], SERVERS[name].get("page", "")) == "ready", lambda: p.poll() is not None and not alive(name), s)
    say("ready   : %s after %.0f s\nstop    : bun-engine stop %s" % (endpoint(name, s["url"]), seconds, name))


@command("stop", "stop a server and what it started; without a name all of them", args=[arg("SERVER", "servers", required=False)],
         confirm="Stop {0}?", danger=True, when="started")
def stop(names, got, extra):
    service = service_module().installed(STATE)
    everything = not names
    names = names or [n for n in SERVERS if (s := load(n)) and not (n == "web" and service) and (alive(n) or not s.get("terminal"))]
    if not names:
        say("nothing to stop")
    if everything and service and server_runs("web"):
        say("web    stays, it is a service (bun-engine stop web)")
    with one_at_a_time():
        for name in names:
            stop_one(name, service)


def stop_one(name, service):
    s = load(name)
    if name == "web" and service:  # systemd would start it again
        service_module().stop()
        forget(name)
        say("web    stopped until the next restart of the PC, or: bun-engine start web")
        return
    if not s:
        port = SERVERS[name]["port"]
        mine = any((load(n) or {}).get("port") == port and alive(n) for n in SERVERS)
        say("%-6s not running%s" % (name, "" if mine or not taken(url_of_server(name, port)) else ". Port %d is held by %s" % (port, port_words(port))))
        return
    if not alive(name):
        forget(name)
        say("%-6s had already stopped by itself (bun-engine logs %s)" % (name, name))
        return
    write_state(name, dict(s, stopping=True))  # a "start" that waits for it says so, and not that it failed
    # the pool server stops its models itself; only if it is gone, their groups are asked directly
    signal_server(name, s, signal.SIGTERM, all_of_it=not server_runs(name))
    if not ended(name, s, STOP_WAIT * (6 if name == "pool" else 1)):
        say("%-6s does not end by itself; killing it" % name)
        signal_server(name, s, signal.SIGKILL)
        if not ended(name, s, 10):
            die("%s still runs (process %s)" % (name, ", ".join(map(str, alive(name)))))
    forget(name)
    say("%-6s stopped" % name)


def ended(name, s, seconds):
    """waits until nothing of it runs. What the server left behind when it ended is asked to end, too"""
    end, asked = time.time() + seconds, False
    while alive(name):
        if not asked and not server_runs(name):
            signal_server(name, s, signal.SIGTERM)
            asked = True
        if time.time() > end:
            return False
        time.sleep(0.1)
    return True


def releases_info():
    """for "status" and the page"""
    import releases
    return {"on": releases.on(), "note": ""}


def opt_ins():
    """for "status" and the page: the switches of "telemetry" (with "send") and "tuneupdate", all off unless switched on"""
    import telemetry
    import telemetry_send
    import tune_values
    return {"telemetry metrics": telemetry.info("metrics"), "telemetry logs": telemetry.info("logs"), "telemetry send": telemetry_send.info(),
            "tuneupdate": tune_values.info()}


def pc_times(services):
    """for the web page: where the time of a token went on each PC, from the logs of what runs now and of the night's cluster tuning"""
    pcs = (read_json(POOLS) or {}).get("pcs") or {}
    logs = []
    split = services.get("cluster")
    if split and split["state"] != "stopped":
        logs.append(("the cluster, running now", STATE + "/cluster.log", split.get("typed") or [], pcs.get("files", "")))
    if "pool" in services and services["pool"]["state"] != "stopped":
        for f in sorted(glob.glob(glob.escape(STATE) + "/pool-*.log")):
            logs.append(("model %s, running now" % os.path.basename(f)[len("pool-"):-len(".log")], f, [], pcs.get("files", "")))
    logs.append(("cluster tuning", (os.environ.get("POOL_TUNE_DIR") or ROOT + "/runs/pool-tune") + "/rpc-times.log", [], ""))
    return cli_times.info(logs)


@command("status", "what runs, where, since when", options=[opt("json", label="as JSON")], web=False)
def status(names, got, extra):
    services = {name: info for name in SERVERS if (info := service_info(name))}
    held = {i["port"] for i in services.values() if i["state"] != "stopped"}
    usual = {s["port"] for s in SERVERS.values()} | {(read_json(POOLS) or {}).get("port", ports.POOL)}
    foreign = [port for port in sorted(usual - held) if health(address(port))]
    cards = gpu_cards()
    cluster = cluster_info(services, cards)
    if "json" in got:
        chats = chats_now(services, cluster)
        far = cli_cards.shown(STATE + "/cards.json", other_pcs(services), every=cli_cards.BUSY_EVERY if chats else cli_cards.EVERY)
        return say(json.dumps({"version": version(), "services": services, "pool": pool_info(), "cards": with_games(cards), "pc_cards": far, "cluster": cluster, "pc_times": pc_times(services), "chats": chats, "loaded": loaded_info(services, cards, cluster), "foreign": foreign, "autostart": autostart_info(),
                               "jobs": job_info(), "nightshift": nightshift_on(), "nightshift_lossy": nightshift_lossy(), "autoupdate": cli_autoupdate.info(), "releases": releases_info(), **opt_ins(), "qwen4": qwen4_info(),
                               "voice": cli_voice.info(load("voice")["time"] if alive("voice") else None)}))
    for name, i in services.items():
        if i["state"] == "broken":
            say("%-6s %-8s the pool server is gone, its models still run: bun-engine stop pool" % (name, "broken"))
        elif i["state"] == "stopped":
            say("%-6s %-8s it ended by itself; bun-engine logs %s%s" % (name, "stopped", name, "\n       " + i["last"] if i["last"] else ""))
        else:
            say("%-6s %-8s %-36s process %d, up %s%s%s" % (name, i["state"], i["url"], i["pid"], since(i["up"]), ", engine " + i["engine"] if i["engine"] else "",
                                                          ", in a terminal" if i.get("terminal") else ""))
            if i.get("live"):
                say("       %s" % live_module().words(i["live"]))
            if i.get("differs"):
                say("       answers can differ from the usual ones (tuned with --lossy): %s" % "; ".join(i["differs"]))
            if name == "pool":
                for model, marks in pool_differs():
                    say("       %-10s answers can differ from the usual ones (tuned with --lossy): %s" % (model, marks))
                for m in pool_info()["models"]:
                    if m["state"] != "not loaded":
                        say("       %-10s %s%s" % (m["name"], m["state"], ": " + live_module().words(m["live"]) if m["live"] else ""))
    if cluster["state"] != "off" and cluster["kind"] != "split" and not cluster["ours"]:
        say("\n".join(cluster_words(cluster)))
    elif all(i["state"] == "stopped" for i in services.values()):
        say("nothing is running")
    for info in job_info().values():
        say("job     : " + job_words(info))
    if judge_config()["on"]:
        say("claude  : " + cli_judge.words())
    for port in foreign:
        if cluster["state"] == "off" or not cluster["url"].endswith(":%d/v1" % port):
            say("note   : a server on port %d answers that was not started with bun-engine: %s" % (port, port_words(port)))
    for c in cards:
        say("card %s : %s, %s of %s in use" % (c["index"], c["name"], c["used"], c["total"]))
    auto = autostart_info()
    if auto["servers"]:
        say("with PC : %s%s" % (", ".join(" ".join([n] + v) for n, v in auto["servers"].items()), "" if auto["works"] else "  (needs: bun-engine web install)"))
    if auto["told"]:
        say("          " + auto["told"])
    say("models  : %s" % installed())
    say("engines : %s" % ", ".join("%s %s" % (n, "built" if e["built"]() else "ready-made" if e.get("ready", bool)() else "-") for n, e in ENGINES.items()))
    for line in engine_lines():
        say("engine  : " + line)
    sys.stdout.flush()
    subprocess.call([sys.executable, script_path("hardware.py")])


# ---- servers that start with the PC. The web page's service (web install) runs "autostart run" once after every start of the PC.

AUTOSTART = STATE + "/autostart.json"  # {"servers": {name: its options}, "boot": the start of the PC that was served, "trying": name, "told": what came of it}


def autostart_read():
    return dict({"servers": {}, "boot": "", "trying": None, "told": ""}, **(read_json(AUTOSTART) or {}))


def autostart_write(auto):
    os.makedirs(STATE, exist_ok=True)
    with open(AUTOSTART + ".new", "w") as f:
        json.dump(auto, f, indent=1)
        f.flush()
        os.fsync(f.fileno())  # "trying" has to be on the disk if the PC hangs next
    os.replace(AUTOSTART + ".new", AUTOSTART)


def autostart_info():
    auto = autostart_read()
    return {"servers": auto["servers"], "told": auto["told"], "trying": auto["trying"], "works": bool(service_module().installed(STATE))}


@command("autostart", "start this server with the PC from now on, with these options (needs \"web install\"); starts nothing now", args=[arg("SERVER", "servers")],
         options=[opt("llama", label="on llama.cpp", needs="llama")], extra="server", label="Start with the PC", when="not autostart")
def autostart(names, got, extra):
    name = names[0]
    if name == "web":
        die("that is \"bun-engine web install\"")
    if name == "pool" and extra:
        die("the pool takes no options; its models are in %s" % rel(POOLS))
    auto = autostart_read()
    # this start of the PC counts as served: the server starts with the next one
    auto.update(boot=boot(), told="")
    auto["servers"][name] = (["--llama"] if "llama" in got else []) + extra
    autostart_write(auto)
    say("%-6s starts with the PC from now on%s" % (name, ", with " + shlex.join(auto["servers"][name]) if auto["servers"][name] else ""))
    if not service_module().installed(STATE):
        say("note    : the web page's service does it, and that is not there yet: bun-engine web install")
    others = [n for n in auto["servers"] if n != name and n in ON_GPU]
    if name in ON_GPU and others:
        say("note    : %s too; together they have to fit the card" % ", ".join(others))


@command("autostart off", "do not start this server with the PC any more; a running one goes on", args=[arg("SERVER", "servers")], label="Do not start with the PC", when="autostart")
def autostart_off(names, got, extra):
    auto = autostart_read()
    if auto["servers"].pop(names[0], None) is None:
        die("%s does not start with the PC" % names[0])
    auto["told"] = ""
    autostart_write(auto)
    say("%-6s does not start with the PC any more" % names[0])


@command("autostart run", "what the service does once after a start of the PC", web=False)
def autostart_run(names, got, extra):
    auto = autostart_read()
    if auto["boot"] == boot() or not auto["servers"]:
        return
    if auto["trying"]:  # the PC went down while this one was loading: once more could end the same way, again and again
        auto.update(boot=boot(), trying=None, told="%s was not started with the PC: the PC went down while it was loading the last time. By hand: bun-engine start %s" % (auto["trying"], auto["trying"]))
        autostart_write(auto)
        return say(auto["told"])
    auto["boot"] = boot()
    if shutil.which("nvidia-smi"):  # the driver can be later than this
        end = time.time() + float(os.environ.get("BUN_ENGINE_DRIVER_WAIT", 60))
        while subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode and time.time() < end:
            time.sleep(2)
    failed = []
    for name, options in list(auto["servers"].items()):
        if alive(name):
            continue
        auto["trying"] = name
        autostart_write(auto)
        r = subprocess.run([sys.executable, TOOL, "start", name] + options, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        say((r.stdout + r.stderr).strip())
        now = autostart_read()  # it may have been changed in the meantime
        now.update(boot=boot(), trying=None)
        if r.returncode:
            failed.append("%s did not start with the PC: %s" % (name, ((r.stderr or r.stdout).strip().splitlines() or ["no message"])[-1][:200]))
        now["told"] = " ".join(failed)
        autostart_write(now)
        auto = now


@command("hardware", "what limits this PC: PCIe width, RAM speed, temperatures, free disk, and whether the embedding servers work; no root needed", options=[opt("json", label="as JSON")],
         reads=True)
def hardware(names, got, extra):
    code = subprocess.call([sys.executable, script_path("hardware.py")] + (["--json"] if "json" in got else []))
    if "json" not in got:
        import cli_embeddings  # it stands above this file; imported here, so that its commands keep their place in the help
        cli_embeddings.doctor()
    sys.exit(code)


@command("logs", "the output of a server, also after it ended (-f: keep showing it; --day: where its time went)", args=[arg("SERVER", "servers", required=False)],
         options=[opt("follow", short="f", web=False), opt("lines", "N", "lines", short="n"),
                  opt("day", label="where the time went: reading prompts or writing, what the cache saved, long reads and why")], label="Log", when="started", reads=True)
def logs(names, got, extra):
    follow, name, n = "follow" in got, names[0] if names else None, got.get("lines", "40")
    if not n.isdigit():
        die("-n wants a number")
    n = int(n)
    if name == "web" and service_module().installed(STATE):
        sys.exit(service_module().show_log(n, follow))
    # each model of the pool has a log of its own; a running pool is also what "logs" without a name shows, with what it does right now
    if "day" not in got and (name == "pool" and (pool_logs() or server_runs("pool")) or name is None and server_runs("pool")):
        return show_all(n, follow, "pool")
    have = [x for x in SERVERS if os.path.isfile(path(x, "log"))]
    name = name or max(have, key=lambda x: os.path.getmtime(path(x, "log")), default=None)
    if name not in have:
        die("no log yet: nothing was started%s" % (" as " + name if name else ""))
    if "day" in got:  # from the lines that Strata and RustingStrata write for every request (issue #48)
        logs_of = [path(name, "log")] + (list(pool_logs().values()) if name == "pool" else [])
        sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "benchmarks", "server_day.py")] + kept_logs.with_kept(logs_of)))
    with open(path(name, "log"), errors="replace") as f:
        lines = f.read().splitlines(True)
        sys.stdout.write("".join(lines[-n:] if n else []))
        sys.stdout.flush()
        try:
            while follow:
                more = f.read()
                if more:
                    sys.stdout.write(more)
                    sys.stdout.flush()
                else:
                    time.sleep(0.3)
        except KeyboardInterrupt:
            pass


@command("logs all", "the output of all models in one, with the name before each line (-f: keep showing it)",
         options=[opt("follow", short="f", web=False), opt("lines", "N", "lines of each", short="n"), opt("json", label="as JSON"), opt("from", "PLACES", "only what is new since then")], reads=True, own=True)
def logs_all(names, got, extra):
    if not got.get("lines", "40").isdigit():
        die("-n wants a number")
    n = int(got.get("lines", "40"))
    if "json" in got:
        new, places = gather(places_from(got.get("from", "")), n)
        return say(json.dumps({"lines": new, "places": places_text(places)}))
    if not show_all(n, "follow" in got):
        say("no model has written anything today")


@command("web", "this tool as a web page on this PC; prints its link", options=[opt("port", "N", "port")], web=False)
def web(names, got, extra):
    service = service_module().installed(STATE)
    if not got and service:
        return web_ready() if server_runs("web") else start_web(service["port"])
    if not got and server_runs("web"):
        return say("web     : %s\nstop    : bun-engine stop web" % web_link(load("web")["url"]))
    start_web(port_of(got, "web"))


@command("web install", "the web page as a systemd service of your user: always there under the same address, also after a restart of the PC and after a crash; again with other options: changes it",
         options=[opt("port", "N", "port"), opt("lan", label="for the phone and other devices in the home network, too"), opt("dry-run", label="only show the service file")], web=False)
def web_install(names, got, extra):
    service, port = service_module(), port_of(got, "web")
    if "dry-run" in got:
        return say(service.unit(STATE, port, "lan" in got))
    service.usable()
    old = service.installed(STATE)
    if server_runs("web") and not old:
        stop(["web"], {}, [])
    end = time.time() + 5  # a page that was just stopped may hold its port for a moment longer
    while (not old or old["port"] != port) and taken("http://127.0.0.1:%d" % port):
        if time.time() < end:
            time.sleep(0.2)
            continue
        die("port %d is taken by %s (bun-engine web install --port N)" % (port, port_words(port)))
    web_link("")
    forget("web")
    service.install(STATE, port, "lan" in got, say)
    web_ready()
    for line in service.notes(port, "lan" in got):
        say("note    : " + line)


@command("web uninstall", "ends the web page's service and removes it; the servers it started keep running", web=False)
def web_uninstall(names, got, extra):
    if not service_module().installed(STATE):
        die("the web page is not a service here")
    service_module().uninstall(STATE)
    forget("web")
    say("web    is no service any more. By hand: bun-engine web")
