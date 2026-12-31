"""What every part of bin/bun-engine uses: where things are, the table of servers, which of them run, and their addresses.

The parts, in the order in which they build on each other (each one only uses those above it):

  cli_base.py           this file
  cli_build.py          where llama.cpp and the boards' files are, running a program, building
  cli_run.py            the servers that run in this terminal: run, cluster, muse, embed, worker, fpga run
  cli_fetch.py          download, and the list of models of "get" and "status"
  cli_engines.py        the table of engines (ENGINES) and the commands made from it
  cli_qwen4.py          Qwen4's features in plain words, for the web page, and what "status" says about its files
  cli_jepa.py           everything about JEPA here, for "jepa" and the web page
  cli_voice.py          the voice assistant's settings, their file and which parts are here, for the web page "Voice" and "voice save"
  cli_table.py          the table of commands (@command), the parser, "help --json" for the web page
  cli_start.py          a server in the background, and the web page's own start
  cli_cards.py          the graphics cards of the other PCs, asked over SSH in the background, for the web page's header
  cli_pool.py           the pool file, the pool server, what "status" shows
  cli_cluster.py        the pool as a whole: which PC or card works, and how fast, also if it was started elsewhere
  cli_logs.py           the output of all models in one
  cli_jobs.py           work in the background: downloads, building, tuning, measuring
  cli_commands.py       start, stop, status, autostart, hardware, logs, web
  cli_agents.py         pool agent, pool agents
  cli_pool_commands.py  pool, pool add | load | use | swap | remote | talk | ...
  cli_job_commands.py   job start | stop | log, hf LINK, jepa
  cli_terminal.py       the commands that run in this terminal: rusting, llama, strata, fpga, muse, download, ...
  cli_short.py          get, bench, and what start, stop and logs understand in place of a server's name
  cli_help.py           the help texts
  cli_main.py           reads the words and runs the command

A new server is an entry in SERVERS here; a new command is a function with @command in one of the files called ..._commands.py, or a row in
cli_terminal.py. Parser, help text and web page follow from these tables."""

import json
import os
import shlex
import socket
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # this file is in scripts/cli/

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
    "bantam": {"run": ["run"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--quant UD-IQ3_XXS", "dry_run": True,
               "help": "llama.cpp, with the FPGA boards if there are any; options as for \"bun-engine run\""},
    "cluster": {"run": ["cluster", "run"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "--ctx 32768", "dry_run": True,
                "help": "one model on several GPUs and the boards; options as for \"bun-engine cluster\""},
    "ternary": {"run": ["ternary", "run"], "port": ports.ENGINE, "path": "/v1", "gpu": True, "options": "a model of ternary list",
                "help": "a ternary GGUF on llama.cpp: start ternary MODEL (\"bun-engine ternary list\" names them)"},
    "fpga": {"run": ["fpga", "run"], "port": ports.ENGINE, "path": "/v1", "options": "options of bun-engine-server", "dry_run": True,
             "help": "bun-engine's own engine (C++, host/), the fourth engine: the ternary AitherZeal on the FPGA boards, or without them on the CPU; wants 32 GB of RAM"},
    "embed": {"run": ["embed"], "port": ports.EMBED, "path": "/v1/embeddings", "options": "--gpu 0",
              "help": "embeddings; options as for \"bun-engine embed\""},
    "speak": {"run": ["speak"], "port": ports.SPEAK, "path": "/v1/audio/speech", "options": "--language de",
              "help": "text to speech (NeuTTS Mini 1) on the CPU; options as for \"bun-engine speak\""},
    "voice": {"run": ["voice"], "port": ports.VOICE, "path": "/", "options": "--lan",
              "help": "talk with the model that runs: a page with the microphone; hears and speaks on the CPU; settings on the web page \"Voice\", options as for \"bun-engine voice\""},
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
    "web": {"port": ports.WEB, "path": "/", "web": False, "help": "the web page"},
}
ON_GPU = tuple(n for n, s in SERVERS.items() if s.get("gpu"))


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


def pool_state(s=None):
    """what the pool server says it runs, if it is the one of s"""
    state = read_json(path("pool", "state.json"))
    return state if state and (s is None or state["pid"] == s["pid"]) else None


def groups(name, s):
    found = [(s["pid"], s["start"])]
    if name == "pool":
        found += [(m["pid"], m["start"]) for m in (pool_state(s) or {"models": {}})["models"].values()]
    return found


def alive(name):
    """the processes of a started server that still run"""
    s = load(name)
    if not s or s["boot"] != boot():
        return []
    return [p for group in groups(name, s) for p in members(*group)]


def server_runs(name):
    """the started process itself (or what it left in its group)"""
    s = load(name)
    return bool(s and s["boot"] == boot() and members(s["pid"], s["start"]))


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


def endpoint(name, url):
    return url + SERVERS[name]["path"]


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
