"""bin/bun-engine: starting a server in the background and waiting until it answers; the web page's own start."""

import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import time

import kept_logs
import embed_models
import ports
from rusting_tuned import marks_of
from cli_base import (
    address, alive, boot, die, forget, health, LAUNCH, load, MARK, ON_GPU, one_at_a_time, path, POOLS, port_words, read_json, READY_WAIT, rel, ROOT, RUSTING,
    say, server_runs, SERVERS, service_module, signal_server, stat, STATE, STRATA, tail, taken, TOOL, write_state)

GRACE = float(os.environ.get("BUN_ENGINE_GRACE", 3))  # seconds "--no-wait" watches that the server does not die at once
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


# ---- what "rusting tune" and "strata tune" found

DRAFTS = ("--mtp", "--draft-min-p", "--draft-skip", "--fast")  # tuned options that a typed --dflash does not go with


def blocking(options):
    """the tuned options that would stand against what is typed: "rusting run" refuses the two together"""
    typed = options[:options.index("--")] if "--" in options else options
    if any(w.split("=")[0] == "--dflash" for w in typed):
        return DRAFTS
    off = "--mtp=0" in typed or any(x == "--mtp" and y == "0" for x, y in zip(typed, typed[1:]))
    return ("--draft-min-p", "--draft-skip") if off else ()


def without_options(words, names):
    """WORDS (of a start file) without these options and their values"""
    out, skip = [], False
    for word in words:
        if word.startswith("--") or word == "$@":
            skip = word.split("=")[0] in names
        if not skip:
            out.append(word)
    return out


def rusting_names(words):
    """the card or cards that "rusting run" takes with these options, as a start file notes them ("A + B"); None: nobody can tell"""
    import rusting_files
    import rusting_options
    found = rusting_files.cards()
    if not found:
        return None
    try:
        a = rusting_options.run_parser("run").parse_known_args(words[:words.index("--")] if "--" in words else words)[0]
        rusting_options.join_free(a, found)
        return " + ".join(c[1] for c in rusting_options.picked(a, found))
    except SystemExit:  # options that the start itself refuses, or a card that is not there
        return None


def noted_card(file):
    """the card that a start file says it was tuned on, None: it does not say"""
    try:
        with open(file) as f:
            found = re.search(r"\(card: ([^)]*)\)", f.read().splitlines()[1])
    except (OSError, IndexError):
        return None
    return found[1] if found else None


def tuned_file(words, options, path):
    """(the start file for the card that this start takes, None), or (None, the card that PATH was tuned on). Without nvidia-smi: PATH"""
    if words[:1] == ["strata"]:
        import strata
        gpus = strata.cards()
        asked = next((y for x, y in zip(options, options[1:]) if x == "--main"), None)
        name = next((g[1] for g in gpus if asked is None or str(g[0]) == asked), None)
        card = noted_card(path)
        return (path, None) if not name or not card or card == name else (None, card)
    import rusting_tune_tries
    names = rusting_names(options)
    if names is None:
        return path, None
    if path.endswith("-users.sh"):
        file = path if noted_card(path) in (None, names, rusting_names(rusting_tune_tries.tuned_options(path) + options)) else None
    else:  # the file for this card, or the last one if it names these cards with its own --cards or --main
        file = rusting_tune_tries.tuned_for([names], path) or rusting_tune_tries.tuned_for([rusting_names(rusting_tune_tries.tuned_options(path) + options)], path)
    return (file, None) if file else (None, noted_card(path))


def tuned_command(file, words, options):
    """the command that starts with the settings of FILE, None: it cannot be used. Says what it does"""
    with open(file) as f:
        text = f.read()
    line = next((x for x in text.splitlines() if " exec " in x or x.startswith("exec ")), "")
    if "--" in shlex.split(line):  # behind "--" our --port would go to the engine instead
        say("note    : %s has engine options behind \"--\", so it is not used here" % rel(file))
        return None
    say("%-8s: with the settings of %s" % (words[0] if words[0] == "strata" else "rusting", rel(file)))
    run = file
    tuned = shlex.split(line)
    kept = without_options(tuned, blocking(options))
    if kept != tuned:
        say("note    : left out of them, as they do not go with what you typed: %s" % " ".join(w for w in tuned if w.split("=")[0] in blocking(options)))
        at = kept.index("exec")
        again = ["%s=%s" % (k, shlex.quote(v)) for k, v in (w.split("=", 1) for w in kept[:at])] + ["exec"] + [shlex.quote(w) for w in kept[at + 1:-1]] + ['"$@"']
        os.makedirs(STATE, exist_ok=True)
        run = STATE + "/" + os.path.basename(file)
        with open(run, "w") as f:
            f.write("\n".join(text.splitlines()[:2] + [" " + " ".join(again), ""]))
    if marks_of(file):
        say("note    : answers can differ from the usual ones (tuned with --lossy): %s" % "; ".join(marks_of(file)))
    if words[:1] == ["rusting"]:
        seen = re.search(r"\(patches up to (\d+)\)", text)
        newer = sum(int(f.split("-")[0]) > int(seen[1] if seen else 0) for f in os.listdir(ROOT + "/patches/rustingstrata") if re.match(r"\d+-.*\.patch$", f))
        if not seen or newer:
            say("note    : they were found %s, and an old size of the prompt's pieces or an old number of drafts stays in force. New ones, about an hour with --quick: "
                "bin/bun-engine rusting tune --quick.   Without them: remove %s" % ("before %d newer patch%s" % (newer, "" if newer == 1 else "es") if seen else
                "by an older version", rel(file)))
    return ["bash", run] + words[2:]


def tuned_base(words, options):
    """the command of "start" with tuned settings, None: without them"""
    folder = STRATA if words[:1] == ["strata"] else RUSTING
    path = folder + "/start-tuned.sh"
    users = next((options[i + 1] if x == "--parallel" else x[11:] for i, x in enumerate(options) if x == "--parallel" and i + 1 < len(options) or x.startswith("--parallel=")), "1")
    if words[:1] == ["rusting"] and users not in ("0", "1"):  # the settings for one user have drafts, which several do not get
        path = folder + "/start-tuned-users.sh"
    if not os.path.isfile(path):
        return None
    if "--plain" in options:
        say("note    : --plain: without the settings of %s" % rel(path))
        return None
    file, other = tuned_file(words, words[2:] + options, path)
    if not file:
        say("note    : %s was tuned on another card (%s), so it is not used here. For this one: bin/bun-engine %s tune" % (rel(path), other, words[0]))
        return None
    return tuned_command(file, words, options)


def launch_command(name, options, port):
    if name == "door":
        options = options + door_engine(options)
    words = PICKED.get(name, (SERVERS[name]["run"],))[0]
    base = LAUNCH + words
    if name in ("qwen", "rusting") and words[:2] in (["strata", "run"], ["rusting", "run"]):
        base = tuned_base(words, options) or base
    if name == "pool":
        for model, marks in pool_differs():
            say("note    : %s: answers can differ from the usual ones (tuned with --lossy): %s" % (model, marks))
    return base + ["--port", str(port)] + options


def pool_differs():
    """[(model of the pool file, its settings with which answers can differ)]"""
    import pools_plan
    cfg = read_json(POOLS) or {}
    found = ((n, pools_plan.differs(cfg, m)) for n, m in cfg.get("pools", {}).items() if not m.get("off"))
    return [(n, marks) for n, marks in found if marks]


def tuned_with(cmd):
    """the settings of the tuned start file that CMD runs with which answers can differ"""
    return marks_of(cmd[1]) if cmd[:1] == ["bash"] and len(cmd) > 1 else []


def pool_answers(port):
    """is what listens there a pool of ours?"""
    from cli_cluster import ask  # cli_cluster imports this file
    return isinstance((ask(address(port), "/health") or {}).get("pools"), dict)


def url_of_server(name, port):
    """where it answers: some listen on 127.0.0.1 whatever Q4_HOST says"""
    return "http://127.0.0.1:%d" % port if name == "web" or SERVERS[name].get("local") else address(port)


def free_to_start(name, port):
    """ends with a reason if the server or its port is in use. The caller holds one_at_a_time() until what it starts is written down"""
    url = url_of_server(name, port)
    if alive(name):
        die("%s is already running. First: bun-engine stop %s" % (name, name))
    # also one that is still loading and does not listen yet
    holder = next((n for n in SERVERS if (load(n) or {}).get("port") == port and alive(n)), None)
    if holder:
        die("port %d is taken by %s. Stop it (bun-engine stop %s), or choose another port" % (port, holder, holder))
    if taken(url):
        if name == "pool" and pool_answers(port):
            die("a pool already answers at %s, started outside bun-engine (by a systemd service of yours?). It is used as it is, nothing has to be started; "
                "stop it where it was started (systemctl --user stop NAME)" % url)
        die("port %d is taken by %s" % (port, port_words(port)))
    for other in ON_GPU:
        if name in ON_GPU and other != name and alive(other):
            say("note    : %s is running too; the models then all have to fit the card" % other)
    if name in ("muse", "pool") and os.environ.get("MUSE_MODEL"):
        say("note    : MUSE_MODEL is set: %s" % os.environ["MUSE_MODEL"])


def spawn(name, cmd, port, url=None, **env):
    os.makedirs(STATE, exist_ok=True)
    forget(name)
    mark = None if name == "web" else secrets.token_hex(8)  # what the page starts is not the page's
    env = dict(os.environ, PYTHONUNBUFFERED="1", **env)
    env.pop(MARK, None)
    if mark:
        env[MARK] = mark
    if name not in ("web", "harness", "freellm"):  # the log of "harness" holds what an agent wrote, that of "freellm" what providers said
        import telemetry
        telemetry.keep_before_overwrite(name, path(name, "log"))  # only if "telemetry metrics" is on
    kept_logs.keep(path(name, "log"))
    with open(path(name, "log"), "w") as log:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, env=env)
    s = {"pid": p.pid, "start": stat(p.pid)[2], "boot": boot(), "port": port, "url": url or url_of_server(name, port), "time": time.time(), "command": shlex.join(cmd),
         "engine": PICKED.get(name, (None, None))[1], "typed": TYPED.get(name), "mark": mark, "environment": environment_note(env)}
    if tuned_with(cmd):
        s["differs"] = tuned_with(cmd)
    write_state(name, s)
    if name != "web":  # the page's server asks for updates itself
        keep_updating()
    return p, s


def environment_note(env):
    """what a restart by "autoupdate" has to know: the names of the variables and the folder, and values only of settings that are never keys (an engine's
    launcher may rewrite those). All other values stay in the running process"""
    import night
    plain = set(night.CARRY) | set(service_module().SETTINGS) | {"Q4_BIN", "Q4_DISPLAY_MIB"}
    return {"names": sorted(env), "kept": {k: env[k] for k in plain - {"HF_TOKEN"} if k in env}, "cwd": os.getcwd()}


def keep_updating():
    """starts "autoupdate watch" beside a server, so that a PC without the web page updates by itself, too. A further one ends at once"""
    if os.environ.get("BUN_ENGINE_AUTOUPDATE") == "0":
        return
    cmd = [sys.executable, TOOL, "autoupdate", "watch"]
    try:
        with open("/proc/self/cgroup") as f:
            in_service = f.read().strip().endswith(".service")
    except OSError:
        in_service = False
    if in_service and shutil.which("systemd-run") and os.environ.get("XDG_RUNTIME_DIR"):  # apart from that service, or stopping it would end the update
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "--collect"] + cmd
    env = dict({k: v for k, v in os.environ.items() if k not in (MARK, "BUN_ENGINE_JOB")}, BUN_ENGINE_INTERNAL="1")
    try:
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, env=env)
    except OSError as error:
        say("note    : updates by themselves are not watched for here: %s" % error)


# ---- a server that somebody runs in a terminal: written down as one of "start", so that "status", "stop" and the web page see it

def terminal_server(argv):
    """which server these words run in this terminal, or None. A further word is work of its own ("voice download", "share status"), not a server"""
    words = argv[:argv.index("--")] if "--" in argv else argv
    if {"-h", "--help", "--dry-run", "--plan-compare", "--worker", "--free"} & set(words):  # the last two: the other PC's part of a cluster
        return None
    first, rest = words[0], words[1:]
    if first in ("rusting", "strata"):
        if rest[:1] == ["cluster"]:
            return "cluster"
        return next((n for n in ("muse", "deepseek", "other") if "--" + n in words), "qwen") if rest[:1] == ["run"] else None
    # the word that runs it is there: what follows is its own ("ternary run MODEL", "pool up FILE")
    for run, name in ((["llama", "run"], "cluster"), (["cluster", "run"], "cluster"), (["glimmer15", "run"], "muse"), (["ternary", "run"], "ternary"),
                      (["harness", "run"], "harness"), (["freellm", "run"], "freellm"), (["pool", "up"], "pool"), (["fpga", "run"], "fpga"), (["share", "run"], "share")):
        if words[:len(run)] == run:
            return name
    # the name alone runs it, with options only; "speak", "voice" and "duplex" also take "serve" for that
    if rest and not (rest[0].startswith("-") or first in ("speak", "voice", "duplex") and rest[0] == "serve"):
        return None
    if first == "fpga":
        return "fpga" if rest else None
    if first == "run":
        return "bantam"
    if first == "embed" and "--model" in rest[:-1]:  # a further embedding model has a server of its own name
        model = rest[rest.index("--model") + 1]
        return next((s for s, m in embed_models.SERVED.items() if model in (m, s) or embed_models.MODELS.get(model, {}).get("like") == m), "embed")
    return first if first in ("muse", "embed", "speak", "voice", "duplex", "diet", "door", "thoughts") else None


def port_typed(name, words):
    for i, word in enumerate(words):
        if word == "--":
            break
        value = words[i + 1] if word == "--port" and i + 1 < len(words) else word[7:] if word.startswith("--port=") else ""
        if value.isdigit():
            return int(value)
    if name == "pool":
        return (read_json(POOLS) or {}).get("port", ports.POOL)
    if name == "fpga" and os.environ.get("PORT", "").isdigit():
        return int(os.environ["PORT"])
    return SERVERS[name]["port"]


def note_server(argv, name=None, refuse=None):
    """before this process turns into a server: refused like "start" if it runs or its port is in use, else written down.
    refuse: (name, options) of what else speaks against it"""
    name = name or terminal_server(argv)
    if not name:
        return
    port = port_typed(name, argv)
    try:
        with one_at_a_time():
            if refuse:
                refuse(name, {})
            free_to_start(name, port)
            forget(name)
            os.environ[MARK] = mark = secrets.token_hex(8)
            if name == "pool":
                os.environ["POOLS_STATE"] = path("pool", "state.json")  # "cluster load" reaches it then
            kept_logs.keep(path(name, "log"))
            with open(path(name, "log"), "w") as log:
                log.write("%s runs in a terminal (process %d): its output is there\n" % (name, os.getpid()))
            write_state(name, {"pid": os.getpid(), "start": stat(os.getpid())[2], "boot": boot(), "port": port, "url": url_of_server(name, port), "time": time.time(),
                               "command": shlex.join(["bun-engine"] + argv), "engine": "strata" if argv[0] == "strata" else None, "typed": None, "mark": mark, "terminal": True})
            keep_updating()
    except OSError as error:  # a state folder that cannot be written must not stop the server
        say("note    : \"status\" and the web page will not see this server: %s" % error)


# ---- waiting for it

def ended_elsewhere(name, s):
    """True: "stop" took this server, from another terminal or from the web page"""
    now = load(name)
    return not now or now["pid"] != s["pid"] or bool(now.get("stopping"))


def wait(name, done, exited, s=None):
    """until done(); ends with the server's last lines if exited(), and says so if somebody stopped it meanwhile. s: the state of the server waited for"""
    began = told = time.time()
    s = s or load(name)
    try:
        while True:
            if ended_elsewhere(name, s):
                die("%s was stopped while it was loading (\"stop\" in another terminal, or on the web page)" % name)
            if exited():
                failed(name, s)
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


def failed(name, s):
    """the server died while it started: what it left is ended and forgotten, and its last lines are the message"""
    with one_at_a_time():
        if ended_elsewhere(name, s):
            die("%s was stopped while it was loading (\"stop\" in another terminal, or on the web page)" % name)
        signal_server(name, s, signal.SIGKILL)
        forget(name)
    lines = tail(name, 15)
    say("\n".join(lines) or "(no output)")
    why = next((x.strip()[:200] for x in reversed(lines) if x.strip()), "no output")
    die("%s did not start (%s); the lines above are the end of %s" % (name, why, rel(path(name, "log"))))


def settle(name, p, s):
    """for "--no-wait" (the web page): a server that dies at once is an error, not a start"""
    end = time.time() + GRACE
    while time.time() < end and not ended_elsewhere(name, s):
        if p.poll() is not None and not alive(name):
            failed(name, s)
        if health(s["url"], SERVERS[name].get("page", "")) == "ready":
            return
        time.sleep(0.1)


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
    with one_at_a_time():
        free_to_start("web", port)
        web_link("")  # the key exists before the server reads it
        url = "http://127.0.0.1:%d" % port  # this PC only, also with Q4_HOST
        p, s = spawn("web", [sys.executable, ROOT + "/scripts/web.py", "--port", str(port), "--key-file", STATE + "/web.key"], port, url=url)
    wait("web", lambda: p.poll() is None and health(url) == "ready", lambda: p.poll() is not None, s)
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
