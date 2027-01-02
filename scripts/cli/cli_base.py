"""What every part of bin/bun-engine uses: where things are, the table of servers, which of them run, and their addresses.

The parts, in the order in which they build on each other (each one only uses those above it):

  cli_base.py           this file: also which processes are a server's, the lock for "one start or stop at a time", and who holds a port
  cli_build.py          where llama.cpp and the boards' files are, running a program, building
  cli_run.py            the servers that run in this terminal: run, cluster, muse, embed, worker, fpga run
  cli_fetch.py          download, and the list of models of "get" and "status"
  cli_update.py         "update": the new state built beside what runs, and taken only when it works
  cli_engines.py        the table of engines (ENGINES) and the commands made from it
  cli_qwen4.py          Qwen4's features in plain words, for the web page, and what "status" says about its files
  cli_embeddings.py     "embeddings": the embedding and reranker models, for the terminal and the web page "Embeddings"
  cli_cluster_start.py  every option of a cluster start, for the web page's card "Start a cluster"
  cli_jepa.py           everything about JEPA here, for "jepa" and the web page
  cli_jspace.py         J-Space: what was built, converting a lens and reading a reply, for "jspace" and the web page
  cli_judge.py          Claude Confidence (pools_judge.py): what "cluster judge" and the web page "Claude" show and set
  cli_remote.py         Claude Code's Remote Control, for "claude-remote" and the web page "Claude"
  cli_voice.py          the voice assistant's settings, their file and which parts are here, for the web page "Voice" and "voice save"
  cli_table.py          the table of commands (@command), the parser, "help --json" for the web page
  cli_start.py          a server in the background, and the web page's own start
  cli_cards.py          the graphics cards of the other PCs, asked over SSH in the background, for the web page's header
  cli_times.py          where the time of a token went on each PC of a cluster, read from the logs, for the web page
  cli_pool.py           the pool file, the pool server, what "status" shows
  cli_cluster.py        the pool as a whole: which PC or card works, and how fast, also if it was started elsewhere
  cli_logs.py           the output of all models in one
  cli_jobs.py           work in the background: downloads, building, tuning, measuring
  cli_idle.py           whether this PC may be updated now: which servers are unused
  cli_autoupdate.py     updates by themselves while this PC is unused
  cli_stats.py          "stats": every figure of the engines and servers, for the web page "Statistics"
  cli_commands.py       start, stop, status, autostart, hardware, logs, web
  cli_agents.py         pool agent, pool agents
  cli_pool_commands.py  pool, pool add | load | use | swap | remote | talk | ...
  cli_job_commands.py   job start | stop | log, hf LINK, jepa, jspace
  cli_terminal.py       the commands that run in this terminal: rusting, llama, strata, fpga, muse, download, ...
  cli_short.py          get, bench, and what start, stop and logs understand in place of a server's name
  cli_help.py           the help texts
  cli_main.py           reads the words and runs the command

A new server is an entry in SERVERS here; a new command is a function with @command in one of the files called ..._commands.py, or a row in
cli_terminal.py. Parser, help text and web page follow from these tables."""

import contextlib
import fcntl
import json
import os
import shlex
import socket
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # this file is in scripts/cli/

import embed_models
import ports

STATE = os.environ.get("BUN_ENGINE_STATE") or ROOT + "/runs/cli"
TOOL = ROOT + "/bin/bun-engine"  # this tool, for what it starts again as a process of its own
LAUNCH = shlex.split(os.environ.get("BUN_ENGINE_LAUNCH", "")) or [sys.executable, TOOL]  # the tests replace it
STRATA = os.environ.get("STRATA_DIR") or ROOT + "/runs/strata"
STRATA_OWN = STRATA + "/own/build/strata"  # "strata build"; scripts/launchers/strata_lookup.py
RUSTING = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
POOLS = os.path.abspath(os.environ.get("BUN_ENGINE_POOLS") or ROOT + "/runs/pools.json")
READY_WAIT = float(os.environ.get("BUN_ENGINE_WAIT", 1800))  # seconds a start waits for the server
STOP_WAIT = float(os.environ.get("BUN_ENGINE_STOP_WAIT", 20))  # seconds a server has to end by itself (the pool: 6 times that)
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # a proxy of the shell is not asked about this PC
MARK = "BUN_ENGINE_SERVER"  # in the environment of every server and of all it starts, so that "stop" also finds what left its process group


# MiniCPM-o 5.5: its text part alone (a qwen35moe, which RustingStrata runs as "other" model), OpenBMB's own file; "download minicpm-o" fetches it
MINICPM_O = ROOT + "/models/minicpm-o/MiniCPM-o-5_5-Q4_K_M.gguf"

# The servers. "run": the command of this tool that is started; "path": of the API; "gpu": it wants the card; "options": it takes further ones (the
# text is the example in the web page's field); "dry_run": it can show its plan only; "models": it serves the models of the pool file; "llama": --llama puts it on llama.cpp;
# "web": False = the web page does not start or stop it; "usual": it has a place of its own there, the others are behind "More servers";
# "page": it has no /health and is ready when this path answers; "local": it listens on 127.0.0.1 whatever Q4_HOST says.
SERVERS = {
    "muse": {"run": ["rusting", "run", "--muse"], "usual": True, "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--ctx 16384", "dry_run": True, "llama": True,
             "help": "Muse Glimmer on RustingStrata; with --llama, or with an option of \"bun-engine muse\" (--fast, --dflash, --glimmer15, ...), on llama.cpp"},
    "qwen": {"run": ["rusting", "run"], "usual": True, "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--mtp 1", "dry_run": True, "llama": True,
             "help": "Qwen4 on RustingStrata; options as for \"bun-engine rusting run\", with runs/rusting/start-tuned.sh of \"rusting tune\". --llama: on llama.cpp; --engine strata: on Strata"},
    "rusting": {"run": ["rusting", "run"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--mtp 1", "dry_run": True,
                "help": "the same as qwen, under the name of its engine"},
    "deepseek": {"run": ["rusting", "run", "--deepseek"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--ctx 8192", "dry_run": True,
                 "help": "DeepSeek-V4.1-Flash (214 GB) on RustingStrata; first \"get deepseek\""},
    "other": {"run": ["rusting", "run"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--other FILE.gguf",
              "help": "another model on RustingStrata: start other FILE.gguf, a file of \"bun-engine get LINK\", without Qwen4's switches"},
    "minicpm-o": {"run": ["rusting", "run", "--other", MINICPM_O], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--ctx 16384", "dry_run": True,
                  "help": "MiniCPM-o 5.5 (21.2 GB), text only, on RustingStrata; first \"get minicpm-o\". Never run with the model"},
    "bantam": {"run": ["run"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--quant UD-IQ3_XXS", "dry_run": True,
               "help": "llama.cpp, with the FPGA boards if there are any; options as for \"bun-engine run\""},
    "cluster": {"run": ["cluster", "run"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--ctx 32768", "dry_run": True,
                "help": "one model on several GPUs and the boards; options as for \"bun-engine cluster\""},
    "ternary": {"run": ["ternary", "run"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "a model of ternary list",
                "help": "a ternary GGUF on llama.cpp: start ternary MODEL (\"bun-engine ternary list\" names them)"},
    "fpga": {"run": ["fpga", "run"], "port": ports.ENGINE, "path": "/v1", "options": "options of bun-engine-server", "dry_run": True,
             "help": "bun-engine's own engine (C++, host/), the fourth engine: the ternary AitherZeal on the FPGA boards, or without them on the CPU; wants 32 GB of RAM"},
    "embed": {"run": ["embed"], "port": ports.EMBED, "path": "/v1/embeddings", "options": "--gpu 0",
              "help": "embeddings: Sentence Transformers by default, llama-server if it is not set up or cannot serve the model; options as for \"bun-engine embed\""},
    # the further models of scripts/tools/embed_models.py, each on a port of its own, so that several run side by side
    **{s: {"run": ["embed", "--model", m], "port": embed_models.MODELS[m]["port"], "path": embed_models.path_of(embed_models.MODELS[m]), "options": "--gpu 0",
           "help": "%s%s; first \"download %s\"" % ("reranker " if s == "rerank" else "embeddings of ", embed_models.MODELS[m]["title"], embed_models.MODELS[m].get("download", m))}
       for s, m in embed_models.SERVED.items() if s != "embed"},
    "speak": {"run": ["speak"], "port": ports.SPEAK, "path": "/v1/audio/speech", "local": True, "options": "--language de",
              "help": "text to speech (NeuTTS Mini 1) on the CPU; options as for \"bun-engine speak\""},
    "voice": {"run": ["voice"], "port": ports.VOICE, "path": "/", "local": True, "options": "--lan",
              "help": "talk with the model that runs: a page with the microphone; hears and speaks on the CPU; settings on the web page \"Voice\", options as for \"bun-engine voice\""},
    "duplex": {"run": ["duplex"], "port": ports.DUPLEX, "path": "/v1/realtime", "local": True, "ws": True, "options": "--pause 0.8",
               "help": "the voice for programs that speak OpenAI's Realtime protocol: ws://127.0.0.1:8084/v1/realtime, on this PC only; parts and settings of \"voice\" (\"bun-engine duplex -h\")"},
    "harness": {"run": ["harness", "run"], "port": ports.HARNESS, "path": "/", "page": "/", "local": True, "options": "--voice ws://127.0.0.1:8066/v1/realtime",
                "dry_run": True, "help": "CPM-o Desktop, a second web interface: an agent with voice and tasks (first: \"harness build\", needs Node.js 22)"},
    "pool": {"port": ports.POOL, "path": "/v1", "gpu": True, "models": True, "llama": True, "help": "the models of runs/pools.json behind one address"},
    "share": {"run": ["share", "run"], "port": ports.SHARE, "path": "/v1", "gpu": True, "options": "--engine strata",
              "help": "this PC's card for the pool of another PC, only while no game or other program here needs it (\"bun-engine help share\")"},
    "diet": {"run": ["diet"], "port": ports.DIET, "path": "/v1", "options": "--on me@laptop --url http://127.0.0.1:8080/v1", "dry_run": True,
             "help": "long chats, shortened to what fits the question, in front of a model that runs already (\"bun-engine help diet\")"},
    "door": {"run": ["door"], "port": ports.DOOR, "path": "/v1", "options": "--wait 300 --preserve on",
             "help": "one address that is always there: requests wait while the engine behind it loads or restarts (\"bun-engine help door\")"},
    "thoughts": {"run": ["thoughts"], "port": ports.THOUGHTS, "path": "/v1", "options": "--act",
                 "help": "notices thinking that goes in circles in other words, in front of a model that runs; needs \"start embed\" (\"bun-engine help thoughts\")"},
    "ahead": {"run": ["rusting", "ahead"], "port": ports.AHEAD, "path": "/v1", "options": "--files ~/code/my-project",
              "help": "reads tool results early, in front of a RustingStrata that runs already (\"bun-engine rusting ahead -h\"); never run against the engine"},
    "freellm": {"run": ["freellm", "run"], "port": ports.FREELLM, "path": "/v1", "local": True,
                "help": "free models of providers on the internet behind one address; what is asked there leaves this PC (off until you switch one on: \"bun-engine freellm\")"},
    "web": {"port": ports.WEB, "path": "/", "web": False, "help": "the web page"},
}
ON_GPU = tuple(n for n, s in SERVERS.items() if s.get("gpu"))


# the servers that can stand in front of the cluster, for the page Agents: none of them is a setting of an agent. {url}: the cluster's address without /v1
FRONT = [
    {"server": "diet", "label": "Context diet", "extra": "--url {url}/v1", "help": "Shortens long chats and adds your sources, for every program that uses its address. Started here without switches; with them: page Tools."},
    {"server": "door", "label": "Front door", "extra": "--engine {url}", "help": "Requests wait while the cluster loads or restarts."},
    {"server": "thoughts", "label": "Thinking in circles", "extra": "--engine {url}", "help": "Notices the same thought in new words (only counts). Needs Embeddings."},
    {"server": "ahead", "label": "Reading ahead", "extra": "--engine {url}", "help": "Reads tool results early. Made for RustingStrata alone; never run against the engine."},
    {"server": "embed", "label": "Embeddings", "extra": "", "help": "Finds text by its meaning: for diet and sources. Start it before the cluster."},
]


def say(*a):
    print(*a, flush=True)


def die(message):
    sys.exit("bun-engine: " + message)


def path(name, kind):
    return "%s/%s.%s" % (STATE, name, kind)


def rel(file):
    short = os.path.relpath(file, ROOT)
    return file if short.startswith("..") else short


def read_json(file):
    try:
        with open(file) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# ---- processes: every server is started in a process group of its own, so that "stop" also ends what it started.
# The pool server starts one more group per model and lists them in pool.state.json.

def boot():
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return ""


def stat(pid):
    """(state, process group, start time) of a process, or None"""
    try:
        with open("/proc/%d/stat" % pid) as f:
            text = f.read()
    except OSError:
        return None
    rest = text[text.rindex(")") + 2:].split()
    return rest[0], int(rest[2]), int(rest[19])


def members(pid, start):
    """the processes that still run in a started group. A number that now belongs to another program does not count."""
    leader = stat(pid)
    if leader and leader[2] != start:
        return []
    return [int(e) for e in os.listdir("/proc") if e.isdigit() and (got := stat(int(e))) and got[1] == pid and got[0] != "Z"]


def load(name):
    return read_json(path(name, "json"))


def write_state(name, s):
    os.makedirs(STATE, exist_ok=True)
    file = path(name, "json")
    with open(file + ".new", "w") as f:  # "status" reads at any moment
        json.dump(s, f, indent=1)
    os.replace(file + ".new", file)


def pool_state(s=None):
    """what the pool server says it runs, if it is the one of s"""
    state = read_json(path("pool", "state.json"))
    return state if state and (s is None or state["pid"] == s["pid"]) else None


def groups(name, s):
    found = [(s["pid"], s["start"])]
    if name == "pool":
        found += [(m["pid"], m["start"]) for m in (pool_state(s) or {"models": {}})["models"].values()]
    return found


def same_process(pid, start):
    got = stat(pid)
    return bool(got and got[2] == start and got[0] != "Z")


def marked(mark):
    """the processes that carry a server's mark, in whatever group or session they are"""
    if not mark:
        return []
    wanted, found = ("%s=%s" % (MARK, mark)).encode(), []
    for e in os.listdir("/proc"):
        if e.isdigit() and int(e) != os.getpid():
            try:
                with open("/proc/%s/environ" % e, "rb") as f:
                    if wanted in f.read().split(b"\0"):
                        found.append(int(e))
            except OSError:
                pass
    return [p for p in found if (got := stat(p)) and got[0] != "Z"]


def leader(s):
    """the started process itself, or what it left in its group. A server that runs in a terminal shares its group with others: only itself"""
    if s.get("terminal"):
        return [s["pid"]] if same_process(s["pid"], s["start"]) else []
    return members(s["pid"], s["start"])


def alive(name):
    """the processes of a started server that still run"""
    s = load(name)
    if not s or s["boot"] != boot():
        return []
    found = leader(s) + [p for group in groups(name, s)[1:] for p in members(*group)]
    return sorted(set(found + marked(s.get("mark"))))


def server_runs(name):
    s = load(name)
    return bool(s and s["boot"] == boot() and leader(s))


def signal_server(name, s, sig, all_of_it=True):
    """to a server's own processes, and to nothing else: never to the group of a terminal. all_of_it: False = only the server itself, it ends its own"""
    if not s or s["boot"] != boot():
        return
    own, terminal = groups(name, s), s.get("terminal")
    if terminal:
        send(s["pid"], s["start"], sig)
    else:
        signal_group(own[0], sig)
    if all_of_it:
        for group in own[1:]:
            signal_group(group, sig)
    # in a terminal there is no group of its own to signal: the mark says what belongs to it (the pool ends its models itself)
    if all_of_it or terminal and name != "pool":
        for pid in marked(s.get("mark")):
            send(pid, (stat(pid) or (0, 0, -1))[2], sig)


def send(pid, start, sig):
    if same_process(pid, start):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


# ---- one start or stop at a time, over all terminals and the web page. The system takes the lock back when its holder ends, however it ends

held = [0, None]  # how deep this process is inside, and the file


@contextlib.contextmanager
def one_at_a_time():
    if not held[0]:
        os.makedirs(STATE, exist_ok=True)
        held[1] = os.open(STATE + "/lock", os.O_RDONLY | os.O_CREAT, 0o644)  # to read is enough for a lock, also after "sudo" made the file
        told = time.time() + 2
        while True:
            try:
                fcntl.flock(held[1], fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if told and time.time() > told:
                    told = 0
                    say("waiting : another bun-engine is starting or stopping a server")
                time.sleep(0.1)
    held[0] += 1
    try:
        yield
    finally:
        held[0] -= 1
        if not held[0]:
            os.close(held[1])


def forget(name):
    for file in [path(name, "json")] + ([path(name, "state.json")] if name == "pool" else []):
        if os.path.isfile(file):
            os.remove(file)


# ---- the server's address

def address(port):
    host = os.environ.get("Q4_HOST") or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    return "http://%s:%d" % ("[%s]" % host if ":" in host else host, port)


def health(url, page=""):
    """"ready", "loading" or None (nothing answers). page: a server without /health is ready when this path answers"""
    try:
        with LOCAL.open(url + (page or "/health"), timeout=3) as r:
            if page:
                return "ready"
            got = json.load(r)
        return "ready" if got.get("status") == "ok" and got.get("loaded", True) else "loading"
    except urllib.error.HTTPError:
        return "loading"
    except (OSError, ValueError):
        return None


def taken(url):
    host, port = url[len("http://"):].rsplit(":", 1)
    try:
        socket.create_connection((host.strip("[]"), int(port)), timeout=2).close()
        return True
    except OSError:
        return False


def port_holder(port):
    """(pid, its name, it carries a mark of ours) of who listens on this port; None: not to be seen (another user, a container)"""
    sockets = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                rows = [line.split() for line in f.read().splitlines()[1:]]
        except OSError:
            continue
        sockets |= {"socket:[%s]" % x[9] for x in rows if x[3] == "0A" and int(x[1].rsplit(":", 1)[1], 16) == port}
    for e in os.listdir("/proc") if sockets else []:
        try:
            if not e.isdigit() or not any(os.readlink("/proc/%s/fd/%s" % (e, fd)) in sockets for fd in os.listdir("/proc/%s/fd" % e)):
                continue
            with open("/proc/%s/cmdline" % e, "rb") as f:
                words = f.read().decode(errors="replace").split("\0")
            with open("/proc/%s/environ" % e, "rb") as f:
                ours = any(x.startswith(MARK.encode() + b"=") for x in f.read().split(b"\0"))
        except OSError:
            continue
        name = os.path.basename(words[0])  # not the other words: they can hold a key
        if name.startswith("python"):
            name = next((os.path.basename(w) for w in words[1:] if w.endswith(".py") or w.endswith("/bun-engine")), name)
        return int(e), name, ours
    return None


def port_words(port):
    """who has the port, and what to do about it. Another program's process is never touched"""
    got = port_holder(port)
    if not got:
        return "another program that cannot be seen from here (another user's, or a container). It is left alone: stop it where it was started, or choose another port"
    if got[2]:
        return "process %d (%s), left over from an earlier start of bun-engine. End it (kill %d), or choose another port" % (got[0], got[1], got[0])
    return "another program: process %d (%s). It is left alone: stop it where it was started, or choose another port" % got[:2]


def endpoint(name, url):
    return ("ws" + url[4:] if SERVERS[name].get("ws") else url) + SERVERS[name]["path"]


def tail(name, n):
    try:
        with open(path(name, "log"), errors="replace") as f:
            return f.read().splitlines()[-n:]
    except OSError:
        return []


def engines():
    import engines
    return engines


def qwen4_files():
    import qwen4_files
    return qwen4_files


def service_module():
    import web_service
    return web_service


def binaries_module():
    import binaries
    return binaries


def pools_module():
    import pools
    return pools


def signal_group(group, sig):
    if members(*group):
        try:
            os.killpg(group[0], sig)
        except ProcessLookupError:
            pass


def live_module():
    import live
    return live


def engine_choice():
    import engine_choice
    return engine_choice


def before_dashes(args):
    return args[:args.index("--")] if "--" in args else args
