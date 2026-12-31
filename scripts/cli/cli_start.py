"""bin/bun-engine: starting a server in the background and waiting until it answers; the web page's own start."""

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time

import ports
from cli_base import (
    address, alive, boot, die, forget, groups, health, LAUNCH, load, ON_GPU, path, POOLS, read_json, READY_WAIT, rel, ROOT, RUSTING, say, server_runs,
    SERVERS, service_module, signal_group, stat, STATE, STRATA, tail, taken)

PICKED = {}  # {server: (words, engine)} where "start" does not take the usual engine (choose_engine)
TYPED = {}  # {server: the options as they were typed}: the web page shows them, and a job that stops the server starts it again with them


def door_engine(options):
    """what "start door" adds to its options: the door leads to port 8080, but to the cluster's port if the cluster is what runs here, or if it is set up to
    run a model over several PCs ("cluster pcs") and nothing else runs on 8080"""
    if {x.split("=")[0] for x in options} & {"--engine", "-h", "--help"} or any(alive(n) and load(n)["port"] == ports.ENGINE for n in ON_GPU):
        return []
    cfg = read_json(POOLS) or {}
    if not alive("pool") and not cfg.get("pcs"):
        return []
    url = address(load("pool")["port"] if alive("pool") else cfg.get("port", ports.POOL))
    say("door    : for the cluster at %s (another engine: --engine URL)" % url)
    return ["--engine", url]


def launch_command(name, options, port):
    if name == "door":
        options = options + door_engine(options)
    words = PICKED.get(name, (SERVERS[name]["run"],))[0]
    base = LAUNCH + words
    folder = STRATA if words[:1] == ["strata"] else RUSTING
    tuned = folder + "/start-tuned.sh"
    users = next((options[i + 1] if x == "--parallel" else x[11:] for i, x in enumerate(options) if x == "--parallel" and i + 1 < len(options) or x.startswith("--parallel=")), "1")
    if words[:1] == ["rusting"] and users not in ("0", "1"):  # the settings for one user have drafts, which several do not get
        tuned = folder + "/start-tuned-users.sh"
    if name in ("qwen", "rusting") and words[:2] in (["strata", "run"], ["rusting", "run"]) and os.path.isfile(tuned):
        with open(tuned) as f:
            text = f.read()
        line = next((x for x in text.splitlines() if " exec " in x or x.startswith("exec ")), "")
        if "--" not in shlex.split(line):  # behind "--" our --port would go to the engine instead
            base = ["bash", tuned] + words[2:]
            say("%-8s: with the settings of %s" % (name, rel(tuned)))
            if folder == RUSTING:
                seen = re.search(r"\(patches up to (\d+)\)", text)
                newer = sum(int(f[:2]) > int(seen[1] if seen else 0) for f in os.listdir(ROOT + "/patches/rustingstrata") if re.match(r"\d\d-.*\.patch$", f))
                if not seen or newer:
                    say("note    : they were found %s, and an old size of the prompt's pieces or an old number of drafts stays in force. New ones, about an hour with --quick: "
                        "bin/bun-engine rusting tune --quick.   Without them: remove %s" % ("before %d newer patch%s" % (newer, "" if newer == 1 else "es") if seen else
                        "by an older version", rel(tuned)))
        else:
            say("note    : %s has engine options behind \"--\", so it is not used here" % rel(tuned))
    return base + ["--port", str(port)] + options


def pool_answers(port):
    """is what listens there a pool of ours?"""
    from cli_cluster import ask  # cli_cluster imports this file
    return isinstance((ask(address(port), "/health") or {}).get("pools"), dict)


def free_to_start(name, port):
    if alive(name):
        die("%s is already running. First: bun-engine stop %s" % (name, name))
    if taken(address(port)):
        holder = next((n for n in SERVERS if (load(n) or {}).get("port") == port and alive(n)), "another program")
        if name == "pool" and holder == "another program" and pool_answers(port):
            die("a pool already answers at %s, started outside bun-engine (by a systemd service of yours?). It is used as it is, nothing has to be started; "
                "stop it where it was started (systemctl --user stop NAME)" % address(port))
        die("port %d is taken by %s. Stop it, or choose another port" % (port, holder))
    for other in ON_GPU:
        if name in ON_GPU and other != name and alive(other):
            say("note    : %s is running too; the models then all have to fit the card" % other)
    if name in ("muse", "pool") and os.environ.get("MUSE_MODEL"):
        say("note    : MUSE_MODEL is set: %s" % os.environ["MUSE_MODEL"])


def spawn(name, cmd, port, url=None, **env):
    os.makedirs(STATE, exist_ok=True)
    forget(name)
    with open(path(name, "log"), "w") as log:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                             env=dict(os.environ, PYTHONUNBUFFERED="1", **env))
    s = {"pid": p.pid, "start": stat(p.pid)[2], "boot": boot(), "port": port, "url": url or address(port), "time": time.time(), "command": shlex.join(cmd),
         "engine": PICKED.get(name, (None, None))[1], "typed": TYPED.get(name)}
    with open(path(name, "json"), "w") as f:
        json.dump(s, f, indent=1)
    return p, s


def wait(name, done, exited):
    """until done(); ends with the server's last lines if exited()"""
    began = told = time.time()
    try:
        while True:
            if exited():
                for group in groups(name, load(name)):
                    signal_group(group, signal.SIGKILL)
                forget(name)
                say("\n".join(tail(name, 15)) or "(no output)")
                die("%s did not start; the lines above are the end of %s" % (name, rel(path(name, "log"))))
            if done():
                return time.time() - began
            if time.time() - began > READY_WAIT:
                die("%s is not ready after %.0f s. It keeps running: bun-engine logs %s -f, or bun-engine stop %s" % (name, READY_WAIT, name, name))
            if time.time() - told >= 30:
                told = time.time()
                say("loading : %.0f s ..." % (told - began))
            time.sleep(0.2)
    except KeyboardInterrupt:
        say("\n%s keeps loading in the background. See: bun-engine status; end it: bun-engine stop %s" % (name, name))
        sys.exit(130)


# ---- the web page: scripts/web.py serves it, and every button on it runs this tool

def web_link(url):
    """the page's address with its key; the key stays the same, so a bookmark keeps working"""
    from web import key_of
    return "%s/#%s" % (url, key_of(STATE + "/web.key"))


def start_web(port):
    service = service_module()
    if service.installed(STATE):
        if port != service.installed(STATE)["port"]:
            die("the web page is a service on port %d. Another port: bun-engine web install --port %d" % (service.installed(STATE)["port"], port))
        service.start(STATE)
        return web_ready()
    free_to_start("web", port)
    web_link("")  # the key exists before the server reads it
    url = "http://127.0.0.1:%d" % port  # this PC only, also with Q4_HOST
    p, s = spawn("web", [sys.executable, ROOT + "/scripts/web.py", "--port", str(port), "--key-file", STATE + "/web.key"], port, url=url)
    wait("web", lambda: p.poll() is None and health(url) == "ready", lambda: p.poll() is not None)
    say("web     : %s\nstop    : bun-engine stop web" % web_link(url))
    say("note    : only this PC can open it. From another one: ssh -L %d:127.0.0.1:%d USER@THIS-PC, then the same link" % (port, port))
    say("note    : always there, also after a restart of the PC: bun-engine web install (for the phone, too: --lan)")


def web_ready():
    """waits for the service and prints where the page is"""
    service = service_module()
    port = service.installed(STATE)["port"]
    end = time.time() + 20
    while not (health("http://127.0.0.1:%d" % port) == "ready" and server_runs("web")):
        if time.time() > end:
            say(service.log(15))
            die("the web page does not answer yet; the lines above are the end of its log. systemd keeps trying: bun-engine logs web")
        time.sleep(0.2)
    say("web     : %s" % web_link("http://127.0.0.1:%d" % port))
    if service.installed(STATE)["lan"]:
        for url in service.addresses(port):
            say("network : %s" % web_link(url))
        if sys.stdout.isatty():
            say(service.qr(web_link(service.addresses(port)[0])))
    say("service : bun-engine-web, starts by itself. Off for now: bun-engine stop web; for good: bun-engine web uninstall")
