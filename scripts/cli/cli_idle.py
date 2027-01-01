"""bin/bun-engine autoupdate: may this PC be updated now? A server that runs does not speak against it while it is unused and can be started again.

Unused means: no connection to its port (and none from another PC to any port of its processes), an engine says that it is idle, the front door has no request,
and none of this for QUIET seconds. What has no time of the last request of its own is watched for it ("autoupdate watch", cli_autoupdate.py).
What cannot be told counts as in use: harness (its agents work by themselves), an engine that does not say what it does (it wants a key), a server in a
terminal (it could not be started again), and whatever is not watched."""

import json
import os
import re
import shutil
import time

from cli_base import alive, health, live_module, load, MARK, pool_state, read_json, server_runs, SERVERS, service_module, STATE, STRATA
from cli_jobs import job_name, LANES, terminal_info

QUIET = float(os.environ.get("BUN_ENGINE_UPDATE_QUIET") or 900)  # seconds without any use before a server may be stopped for an update
WATCH = STATE + "/autoupdate.watch.json"  # {"at": the watcher's last look, "used": the last time it saw a server in use}
STALE = 60  # seconds without a look: nobody watches
# engines and their helpers, however they were started: in a terminal, or by another PC
PROGRAMS = ("rustingstrata", "llama-server", "llama-cli", "tandem-server", "rpc-server", "ggml-rpc-server", "strata", "bun-engine-server", "glimmer_runner")
LOAD = 15  # % of the card's full speed from which something runs on it, as "share" counts
ENGINE_SERVERS = ("muse", "qwen", "rusting", "deepseek", "other", "minicpm-o", "bantam", "cluster", "ternary", "fpga")  # they have to say "idle" themselves
UNTELLABLE = ("harness",)
GATES = ("pool", "share")  # one gate (pools_server.py): its /health says how long nobody asked
NEVER = "nobody can tell that it is unused: "


def running():
    """{name: state} of the servers that run here, without the web page: that one goes on through an update"""
    return {name: load(name) for name in SERVERS if name != "web" and alive(name)}


def unit_of(pid):
    """the systemd service of the user whose main process PID is (as "share unit" makes one); "": none. Not the service of a terminal it was typed in"""
    try:
        with open("/proc/%d/cgroup" % pid) as f:
            found = re.search(r"/user@\d+\.service/.*?([^/\n]+\.service)$", f.read(), re.M)
        with open("/proc/self/cgroup") as f:
            ours = f.read()
    except OSError:
        return ""
    if not found or "/" + found[1] in ours or not shutil.which("systemctl"):  # in our own service: stopping it would end this update
        return ""
    r = service_module().systemctl("show", "-p", "MainPID", "--value", found[1], fails=False)
    return found[1] if r.returncode == 0 and r.stdout.strip() == str(pid) else ""


# ---- connections

def tcp():
    """[(local address, local port, remote address, state, inode)] of every TCP socket, addresses as the kernel writes them"""
    rows = []
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                for line in f.read().splitlines()[1:]:
                    x = line.split()
                    rows.append((x[1].split(":")[0], int(x[1].split(":")[1], 16), x[2], x[3], x[9]))
        except (OSError, ValueError, IndexError):
            continue
    return rows


def this_pc(address):
    """is that address of the kernel's table a loopback one?"""
    address = address.split(":")[0]
    return address == "00000000000000000000000001000000" or (len(address) == 8 or "FFFF0000" in address) and address.endswith("7F")


def sockets_of(pid):
    try:
        return {os.readlink("/proc/%d/fd/%s" % (pid, fd))[8:-1] for fd in os.listdir("/proc/%d/fd" % pid)}
    except OSError:
        return set()


def connections(found):
    """{(name, local, remote)}: what is open to these servers' ports, and from other PCs to any port that their processes listen on"""
    rows, out = tcp(), set()
    for name, s in found.items():
        mine = set().union(*map(sockets_of, alive(name)))
        listens = {port for _, port, _, state, inode in rows if state == "0A" and inode in mine}
        for local, port, remote, state, _ in rows:
            if state in ("01", "08") and (port == s["port"] or port in listens and not this_pc(remote)):  # open, or only the other side has closed
                out.add((name, "%s:%d" % (local, port), remote))
    return out


def open_now(found):
    """the servers with a connection that lasts: the same one a second later. A look at /health is over by then"""
    first = connections(found)
    if not first:
        return []
    time.sleep(1)
    return sorted({name for name, *_ in first & connections(found)})


# ---- one server

def environment(s):
    """(the variables that "start" gave the server, "") or (None, why they cannot be restored). Nothing that its launcher added is among them. Values that
    could be keys are read from the running process and only held in memory"""
    noted = s.get("environment")
    if not noted:
        return None, "it was started before this version, so its settings cannot be restored: stop and start it once"
    try:
        with open("/proc/%d/environ" % s["pid"], "rb") as f:
            its = dict(x.split("=", 1) for x in f.read().decode(errors="surrogateescape").split("\0") if "=" in x)
    except OSError:
        return None, "its settings cannot be read back from it"
    its.update(noted["kept"])
    names = [n for n in noted["names"] if n not in (MARK, "BUN_ENGINE_JOB", "_", "SHLVL", "PWD", "OLDPWD")]  # a shell's own
    lost = [n for n in names if n not in its]
    if lost:
        return None, "these settings cannot be read back from it: %s" % ", ".join(lost)
    return {n: its[n] for n in names}, ""


def state_reason(name, s):
    """"" if the server by its own account is unused and can be started again, else why not"""
    if name in UNTELLABLE:
        return "%s runs; %sits agents work by themselves" % (name, NEVER)
    if s.get("terminal") and not unit_of(s["pid"]):
        return "%s runs in a terminal, so it could not be started again as it was" % name
    why = "" if s.get("terminal") else environment(s)[1]
    if why:
        return "%s runs; %s" % (name, why)
    if health(s["url"], SERVERS[name].get("page", "")) != "ready":
        return "%s is loading, or does not answer" % name
    if name in ENGINE_SERVERS:
        got = live_module().of(s["url"])
        if not got:
            return "%s runs; %sit does not say what it does (does it want a key?)" % (name, NEVER)
        return "" if got["state"] == "idle" else "%s is at work" % name
    if name == "door":
        got = door_says(s)
        return "%s runs; %sit does not answer" % (name, NEVER) if not got else "%s has requests" % name if got["running"] or got["waiting"] else ""
    if name in GATES and gate_quiet(s) is None:
        return "%s runs; %sit does not say when it was last asked" % (name, NEVER)
    if name == "share" and share_card() not in ("waiting", "ready"):  # "busy": a game by its own list, "share pause" or "play"
        return "share is not free: a game or a pause holds its card, or its model is loading"
    if name == "pool" and any(m["state"] == "loading" for m in (pool_state(s) or {"models": {}})["models"].values()):
        return "a model of the pool is loading"
    return ""


def gate_quiet(s):
    """seconds since "pool" or "share" was last asked, by its /health; None: it does not say"""
    try:
        got = live_module().ask(s["url"] + "/health")
    except live_module().Silent:
        return None
    return got.get("quiet") if isinstance(got, dict) else None


def door_says(s):
    import door
    return door.Quiet(s["url"]).ask()


def share_card():
    import share
    return (share.current() or {}).get("card")


def last_asked(name, s):
    """when the server was last asked, as far as it says it itself; else when it was started"""
    try:
        if name == "door":
            return max(s["time"], time.time() - door_says(s)["quiet"])
        if name in GATES:
            return max(s["time"], time.time() - (gate_quiet(s) or 0))
        if name in ENGINE_SERVERS:  # RustingStrata says it; the others are watched
            return max(s["time"], live_module().ask(s["url"] + "/api/stats")["recent"][-1]["at"])
    except (live_module().Silent, KeyError, IndexError, TypeError):
        pass
    return s["time"]


def servers_reason(found):
    """"" if all of them may be stopped for an update"""
    watched = read_json(WATCH) or {}
    if time.time() - watched.get("at", 0) > STALE:
        return "%s runs, and nothing has watched it long enough to know that it is unused" % ", ".join(found)
    for name, s in found.items():
        why = state_reason(name, s)
        if why:
            return why
    used = open_now(found)
    if used:
        return "%s has a connection open" % ", ".join(used)
    if time.time() - max([watched.get("used", time.time())] + [last_asked(n, s) for n, s in found.items()]) < QUIET:
        return "%s was in use in the last %g minutes" % (", ".join(found), QUIET / 60)
    return ""


# ---- the rest of the PC

def engine_process(session, ours):
    """the name of an engine that runs, not one of our servers' and not of our own build; "": none"""
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid() or int(pid) in ours:
            continue
        try:
            if session and os.getsid(int(pid)) == session:
                continue
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                words = f.read().decode(errors="replace").split("\0")[:2]
        except OSError:
            continue
        name = os.path.basename(words[0])
        if name in PROGRAMS or any(w.startswith(STRATA + "/") for w in words):
            return name
    return ""


def card_in_use(ours):
    """why a graphics card is not free; "": it is, or there is none. What our own unused servers hold on it does not count; a desktop neither, so that the
    answer is the same before and after they are stopped"""
    import share
    lines = share.nvidia("--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits")
    if lines is None:
        return "nvidia-smi does not answer" if shutil.which("nvidia-smi") else ""
    for line in lines:
        try:
            card, used, load_ = (float(x) for x in line.split(","))
        except ValueError:
            return "nvidia-smi does not say how busy the card is"
        clock = share.speed(int(card))
        if load_ * clock >= LOAD:  # a desktop on an idling card does not count
            return "the graphics card is in use"
        programs = share.on_card(int(card))
        if programs is None:
            if ours or used >= share.BIG:
                return "nvidia-smi does not say which programs use the card"
            continue
        for pid, cores, memory, name in programs:
            if pid not in ours and share.last(name) not in share.DESKTOP and (memory >= share.BIG or cores * clock >= LOAD):
                return "the graphics card is in use (%s)" % (share.last(name) or "?")
    return ""


def busy(session=None):
    """why nothing may be updated now; "": the PC is free. session: of our own build, which does not count"""
    found = running()
    ours = {pid for name in found for pid in alive(name)}
    if any(lane != "update" and alive(job_name(lane)) for lane in LANES) or set(terminal_info()) - {"terminal-%d" % p for p in ours | {os.getpid()}}:
        return "a job or a command of bun-engine runs"
    program = engine_process(session, ours)
    if program:
        return "%s runs" % program
    if "pool" in found and not server_runs("pool"):
        return "the pool server is gone, its models still run"
    import share
    game = share.game([])
    if game:
        return "%s runs" % game
    return card_in_use(ours) or (servers_reason(found) if found else "")


def note(used):
    """what the watcher saw"""
    os.makedirs(STATE, exist_ok=True)
    with open(WATCH + ".new", "w") as f:
        json.dump({"at": time.time(), "used": used}, f)
    os.replace(WATCH + ".new", WATCH)


def watched():
    """does a watcher look?"""
    return time.time() - (read_json(WATCH) or {}).get("at", 0) <= STALE
