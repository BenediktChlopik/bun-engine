"""bin/bun-engine: work that takes minutes to hours and goes on in the background: downloads, building the engine, tuning, measuring ("job").

A job is a process group of its own, as a server is, so it goes on when the web page or the terminal is closed. Its lane says what it may run beside:
one job at a time in each lane. State and output: runs/cli/job-LANE.json and .log. The process that runs the steps writes the state, nobody else."""

import glob
import json
import os
import shutil
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

from cli_base import alive, boot, die, forget, groups, LAUNCH, load, ON_GPU, path, POOLS, read_json, ROOT, say, SERVERS, signal_group, stat, STATE, STOP_WAIT, TOOL
from cli_logs import plain
from cli_pool import gone
from code_commit import code_commit

LANES = ("download", "work", "talk", "night", "later", "update")
# KIND: lane, what it says while it runs, the words of this tool ({0}: the name it was given), and what it needs: "card" = no model may run
# beside it, "server" = Qwen4 has to run, "door" = the front door too. "options": words behind "--" are passed on; "name": it takes one word or text ({name} in the words)
JOBS = {
    "setup": {"lane": "download", "title": "Setting up Qwen4"},
    "download": {"lane": "download", "title": "Fetching {0}"},
    "get": {"lane": "download", "title": "Setting up {0}", "name": True},
    "build": {"lane": "work", "title": "Building the engine", "words": ["rusting", "build"], "options": True},
    "freellm": {"lane": "work", "title": "Building the FreeLLM proxy", "words": ["freellm", "build"]},
    "tune": {"lane": "work", "title": "Tuning Qwen4", "words": ["rusting", "tune"], "needs": "card", "options": True},
    "check": {"lane": "work", "title": "Checking that the tuned settings leave the answers unchanged", "words": ["rusting", "check"], "needs": "card", "options": True},
    "pooltune": {"lane": "work", "title": "Tuning all PCs of the cluster together", "words": ["pool", "tune"], "needs": "card", "options": True},
    "bench": {"lane": "work", "title": "Measuring the speed", "words": ["bench", "{server}"], "needs": "server"},
    "stratatune": {"lane": "work", "title": "Tuning Strata", "words": ["strata", "tune"], "needs": "card", "options": True},
    "llamatune": {"lane": "work", "title": "Tuning llama.cpp", "words": ["llama", "tune"], "needs": "card", "options": True},
    "unlock": {"lane": "work", "title": "GPU unlock: measuring what it could bring", "words": ["unlock", "measure"], "needs": "card"},
    "load": {"lane": "work", "title": "Measuring how busy this PC is", "words": ["rusting", "load", "--port", "{port}"], "needs": "server"},
    "embedbench": {"lane": "work", "title": "Measuring embeddings", "words": ["embeddings", "bench"], "options": True},
    "embedtune": {"lane": "work", "title": "Tuning the embedding model {0}", "words": ["embeddings", "tune", "{name}"], "name": True, "options": True},
    "math": {"lane": "work", "title": "Setting up the mathematics tool", "words": ["math", "setup"]},
    "mathbench": {"lane": "work", "title": "Asking Qwen4 twelve questions in mathematics, with and without the tool", "words": ["math", "bench", "--url", "http://127.0.0.1:{port}"], "needs": "server"},
    "formula": {"lane": "work", "title": "Integrating {0}", "words": ["math", "integrate", "{name}"], "name": True},
    "jepasteps": {"lane": "work", "title": "Comparing thinking in vectors with written thinking", "words": ["rusting", "tune", "--jepa"]},
    "arm": {"lane": "work", "title": "Running the simulated arm", "words": ["research_notes/jepa_vla/jepa_vla.py", "all", "--out", "runs/jepa_vla"]},
    "jlensconvert": {"lane": "work", "title": "Converting the lens {0}", "words": ["jspace", "convert", "{name}"], "name": True},
    "jlensread": {"lane": "work", "title": "Reading a reply with the J-Lens", "words": ["jspace", "read", "{name}"], "name": True, "needs": "server"},
    "talk": {"lane": "talk", "title": "Two models talk: {0}", "words": ["pool", "talk", "{name}"], "name": True, "options": True},
    "judgecheck": {"lane": "talk", "title": "Claude checks an answer", "words": ["pool", "judge", "check", "{name}"], "name": True},
    "judgeanswer": {"lane": "talk", "title": "Claude answers", "words": ["pool", "judge", "answer", "{name}"], "name": True},
    "talkcheck": {"lane": "talk", "title": "Checking whether the vectors are understood", "words": ["pool", "talk", "--check"]},
    "night": {"lane": "night", "title": "Tuning and testing while nobody asks", "words": ["night", "--tests", "--server", "{server}", "--door", "http://127.0.0.1:{door}"], "needs": "door"},
    "later": {"lane": "later", "title": "Doing the tasks for later", "words": ["later", "run", "--stay"], "needs": "door"},
    "autoupdate": {"lane": "update", "title": "Updating bun-engine", "words": ["autoupdate", "run"]},
    "tuneupdate": {"lane": "update", "title": "Trying recommended tuning values", "words": ["tuneupdate", "run"], "needs": "card"},
}
# Jobs that only fetch or build: they give way to whatever else runs. Not one that measures or tunes (its numbers would be other), and not one that starts
# servers: they would keep the low priority
LOW = ("setup", "download", "get", "build", "jlensconvert", "math")
QWEN = ("qwen", "rusting")  # the servers that are Qwen4 on RustingStrata
# "[12/75, about 40 min left] ..." of the tuner, "[3.10/17.21 GB, about 9 min left] FILE" of a download
STEP = re.compile(r"\[([\d.]+)/([\d.]+)( GB)?(?:, about (\d+) min left)?\]\s*([^\r\n]*)")


def job_name(lane):
    return "job-" + lane


def write_job(lane, job):
    os.makedirs(STATE, exist_ok=True)
    file = path(job_name(lane), "json")
    with open(file + ".new", "w") as f:
        json.dump(job, f, indent=1)
    os.replace(file + ".new", file)


def qwen_running():
    """the Qwen4 server that runs, or None"""
    return next((n for n in QWEN if alive(n)), None)


def night_server():
    """what the night shift stops and starts again: Qwen4, or else the cluster (night.py says whether a model of it is one over several PCs)"""
    return qwen_running() or ("pool" if alive("pool") or pool_service() else None)


def pool_service():
    """the cluster (or pool) that a systemd service of your own runs with "pool up", and no "start" of this tool: {"pid", "unit", "file"}, or None"""
    try:
        with open("/proc/self/cgroup") as f:
            ours = f.read()
        pids = [x for x in os.listdir(PROC) if x.isdigit()]
    except OSError:
        return None
    for pid in pids:
        try:
            with open("%s/%s/cmdline" % (PROC, pid), "rb") as f:
                words = [w for w in f.read().decode(errors="replace").split("\0") if w]
            at = next((i for i, w in enumerate(words) if os.path.basename(w) == "pools.py"), None)
            if at is None or words[at + 1:at + 2] != ["up"]:
                continue
            cwd = os.readlink("%s/%s/cwd" % (PROC, pid))
            if os.path.realpath(os.path.join(cwd, words[at])) != os.path.realpath(ROOT + "/scripts/pool/pools.py") or "--llama" in words:
                continue
            with open("%s/%s/cgroup" % (PROC, pid)) as f:
                found = re.search(r"/user@\d+\.service/.*?([^/\n]+\.service)$", f.read(), re.M)
        except OSError:
            continue
        if found and "/" + found[1] not in ours and shutil.which("systemctl"):  # not our own service: stopping it would end the night
            file = words[at + 2] if len(words) > at + 2 else POOLS
            return {"pid": int(pid), "unit": found[1], "file": os.path.join(cwd, file)}
    return None


def below(pid):
    """did the process pid start this one, directly or through others?"""
    here = os.getppid()
    while here > 1 and here != pid:
        try:
            with open("/proc/%d/stat" % here) as f:
                here = int(f.read().rsplit(") ", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return False
    return here == pid


def night_has_card():
    """True: the night shift (a job, or in a terminal) has stopped the server to tune or test. Not so for what it starts itself: the "start" that brings the
    server back, and the ones of its tests"""
    by = (read_json(STATE + "/night.json") or {}).get("holder")
    got = by and stat(by["pid"])
    return bool(got and got[2] == by["start"] and got[0] != "Z" and not below(by["pid"]))


def night_gives_way():
    """what you start goes first: asks the night shift to end its run, and waits until its server is back. True: it had the card"""
    if os.environ.get("BUN_ENGINE_JOB") or not night_has_card():
        return False
    with open(STATE + "/night.yield", "w"):
        pass
    say("night   : the night shift has the card: its run ends and the server comes back first")
    end = time.monotonic() + NIGHT_WAIT
    while night_has_card() and time.monotonic() < end:
        time.sleep(0.2)
    return True


PROC = "/proc"  # a test sets another


def card_job():
    """the running job that needs the card for itself, or None. Not asked by the job itself, when it starts the server again"""
    if os.environ.get("BUN_ENGINE_JOB"):
        return None
    for lane in ("work", "update"):
        job = load(job_name(lane))
        if job and JOBS.get(job["kind"], {}).get("needs") == "card" and alive(job_name(lane)):
            return job
    if night_has_card():
        return {"kind": "night", "title": JOBS["night"]["title"]}
    return next((i for i in terminal_info().values() if i["card"]), None)  # "rusting tune" typed by somebody


def start_again(name):
    """the words that start a running server again as it was started"""
    s = load(name)
    typed = [w for w in s.get("typed") or [] if w != "--no-wait"]
    own = name == "pool" or s["port"] == SERVERS[name]["port"] or any(w.split("=")[0] == "--port" for w in typed)  # the pool's port stands in its file
    port = [] if own else ["--port", str(s["port"])]
    return ["start", name, "--no-wait"] + port + typed


def steps_of(kind, name, extra, restart):
    """[{"words", "always": also after a stop or an error}] of a job that runs commands of this tool; ends with a reason if it cannot run now"""
    needs, server = JOBS[kind].get("needs"), night_server() if kind == "night" else qwen_running()
    if needs in ("server", "door") and not server:
        die("Qwen4 has to run for this: bun-engine start qwen" + ("   (or the cluster: bun-engine start cluster)" if kind == "night" else ""))
    if needs == "door" and not alive("door"):
        die("this needs the front door before Qwen4: bun-engine start door")
    given = {"server": server, "port": (load(server) or {}).get("port") if server else "", "name": name, "door": (load("door") or {}).get("port")}
    words = [w.format(**given) for w in JOBS[kind]["words"]] + extra
    if needs != "card":
        return [{"words": words}]
    busy = [n for n in ON_GPU if alive(n)]
    if not busy:
        return [{"words": words}]
    if kind == "pooltune" and busy == ["pool"]:  # the cluster: the pool stops for it and starts again
        server = "pool"
    if restart and busy == [server] and load(server).get("terminal"):
        die("%s runs in a terminal, so it could not be started again as it was. Stop it first" % server)
    if not restart or busy != [server]:
        die("this needs the card for itself, and %s runs. Stop it first%s" % (", ".join(busy), ", or add --restart: then it is stopped and started again afterwards" if busy == [server] else ""))
    return [{"words": ["stop", server]}, {"words": words}, {"words": start_again(server), "always": True}]


# The quiet hours: one switch for tuning and testing, on until somebody says off (runs/cli/nightshift.off), and one whole run for each state of the repository
def nightshift_on():
    return not os.path.exists(STATE + "/nightshift.off")


def switch_nightshift(on):
    os.makedirs(STATE, exist_ok=True)
    if not on:
        open(STATE + "/nightshift.off", "w").close()
        return
    for name in ("nightshift.off", "nightshift.tried"):  # switched on again: also what did not work is tried once more
        if os.path.exists(STATE + "/" + name):
            os.remove(STATE + "/" + name)


def nightshift_lossy():
    """does its tuning also take settings with which answers can differ? Until "nightshift lossy off" (night.py reads the same file)"""
    return not os.path.exists(STATE + "/nightshift.lossy-off")


def switch_nightshift_lossy(on):
    os.makedirs(STATE, exist_ok=True)
    if not on:
        open(STATE + "/nightshift.lossy-off", "w").close()
    elif not nightshift_lossy():
        os.remove(STATE + "/nightshift.lossy-off")
    if os.path.exists(STATE + "/nightshift.tried"):  # due again: with the other settings
        os.remove(STATE + "/nightshift.tried")


def nightshift_runs():
    return bool(alive(job_name("night")))


def nightshift_tried():
    """True: the run of this commit was through, or did not work"""
    try:
        with open(STATE + "/nightshift.tried") as f:
            done = f.read().strip()
    except OSError:
        return False
    return done == code_commit(ROOT)  # "unknown" where git cannot be read, as night.py writes it


def start_nightshift():
    """starts it if it is on, due, and Qwen4 or the cluster runs behind the front door; says nothing otherwise: it is asked every minute"""
    server = night_server()
    if not nightshift_on() or not server or not alive("door") or nightshift_runs() or nightshift_tried():
        return
    steps = steps_of("night", server, [], False)
    if subprocess.run([sys.executable, TOOL] + steps[0]["words"] + ["--dry-run"], stdin=subprocess.DEVNULL, capture_output=True).returncode:
        return  # not an engine that the night shift knows how to start again, or the door leads elsewhere
    start_job("night", JOBS["night"]["title"], steps)


def start_job(kind, title, steps, watch=(), total=0):
    """starts the steps in the background. watch: files that grow to total bytes, for a download that does not say how far it is"""
    lane, name = JOBS[kind]["lane"], job_name(JOBS[kind]["lane"])
    if alive(name):
        die("not beside this: %s. It is still running (bun-engine job stop %s)" % (load(name)["title"], lane))
    write_job(lane, {"kind": kind, "title": title, "steps": steps, "watch": list(watch), "total": total, "time": time.time(), "pid": 0, "start": 0, "boot": ""})
    with open(path(name, "log"), "w") as log:
        p = subprocess.Popen([sys.executable, TOOL, "job", "run", lane], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                             env=dict(os.environ, PYTHONUNBUFFERED="1"))
    end = time.time() + 10
    while not load(name)["pid"] and p.poll() is None and time.time() < end:
        time.sleep(0.05)
    say("started : %s. See: bun-engine job; stop: bun-engine job stop %s" % (title, lane))


def lowered(kind):
    """(what stands before the command of a step, what the new process does before it starts)"""
    if kind not in LOW:
        return [], None
    idle = shutil.which("ionice")  # best effort, the last of its levels: "idle" could stand still for hours beside a busy disk
    return [idle, "-c", "2", "-n", "7"] if idle else [], lambda: os.nice(10)


def run_job(lane):
    """the job's own process: one step after the other, then what came of it"""
    job, stopped = load(job_name(lane)), []
    signal.signal(signal.SIGINT, lambda *_: stopped.append(True))  # the step gets it too and ends as with Ctrl-C; this process writes down what came of it
    job.update(pid=os.getpid(), start=stat(os.getpid())[2], boot=boot())
    write_job(lane, job)
    code = 0
    for step in job["steps"]:
        if (code or stopped) and not step.get("always"):
            continue
        say("$ %s%s" % ("" if step["words"][0].endswith(".py") else "bun-engine ", shlex.join(step["words"])))
        first = step["words"][0]  # LAUNCH: the checks put a stand-in there. A .py file is a program of this repository, not a word of this tool
        tool = LAUNCH if first == "rusting" else [sys.executable] if first.endswith(".py") else [sys.executable, TOOL]
        before, first_of_all = lowered(job["kind"])
        got = subprocess.call(before + tool + step["words"], stdin=subprocess.DEVNULL, cwd=ROOT, env=dict(os.environ, BUN_ENGINE_JOB="1"), preexec_fn=first_of_all)
        code = code or got
    job.update(ended=time.time(), code=code, stopped=bool(stopped))
    write_job(lane, job)
    sys.exit(1 if code else 0)


def stop_job(lane):
    """ends a running job as Ctrl-C would, and gives its last step (a server that comes back) the time it needs; a finished one is forgotten"""
    name = job_name(lane)
    job = load(name)
    if not job:
        return say("nothing to stop in this lane: " + lane)
    if not alive(name):
        forget(name)
        return say("forgotten: " + job["title"])
    for sign, seconds in ((signal.SIGINT, 3 * STOP_WAIT), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        for group in groups(name, job):
            signal_group(group, sign)
        if gone(name, seconds):
            job = load(name)
            if not job.get("ended"):
                write_job(lane, dict(job, ended=time.time(), code=1, stopped=True))
            return say("stopped : %s. What is done so far is kept; the same job goes on from there" % job["title"])
    die("%s does not end (process %d)" % (job["title"], job["pid"]))


def last_lines(name, size=6000):
    """the end of a job's output, with a line that was written over and over as its last form"""
    try:
        with open(path(name, "log"), "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(f.tell() - size, 0))
            text = f.read().decode(errors="replace")
    except OSError:
        return []
    return [line for x in text.split("\n") if (line := plain(x))]


def on_disk(file):
    try:
        return min(os.stat(file).st_blocks * 512, os.path.getsize(file))
    except OSError:
        return 0


# what somebody types in a terminal and may take minutes: the page lists it with the jobs, so that both show the same
LONG = ("download", "get", "measure", "bench", "idletest", "fieldtest", "featuretest", "night", "cardtest", "quality", "switchbench", "update", "tandem", "cpu-speed", "lora", "trunk4", "split-model", "pack", "layers")
LONG_SECOND = ("build", "tune", "setup", "check", "load", "run", "download", "now")  # "rusting tune", "math setup", "rusting run", ...


CARD_WORDS = ("rusting tune", "rusting check", "strata tune", "strata check", "llama tune", "cardtest", "tuneupdate now")  # they need the card for themselves
CARD_TOOLS = CARD_WORDS + ("measure", "fieldtest", "featuretest", "switchbench")  # typed by you, they end a run of the night shift first
NIGHT_WAIT = float(os.environ.get("NIGHT_WAIT", 900))  # seconds for the night shift to bring its server back; the tests take less


def note_terminal(words):
    """writes down that this process runs "bun-engine words"; nothing has to take it away again: job_info() does, once the process is gone"""
    second = words[1] if len(words) > 1 and words[1] in LONG_SECOND and words[0] not in ("job", "autostart", "web", "share") else ""
    if not (words[0] in LONG or second) or {"-h", "--help", "--dry-run"} & set(words):
        return
    if " ".join([words[0], second]).strip() in CARD_TOOLS and not {"--list", "--switches"} & set(words):  # these two start nothing
        night_gives_way()
    me = stat(os.getpid())
    if not me:
        return
    try:
        os.makedirs(STATE, exist_ok=True)
        with open(path("terminal-%d" % os.getpid(), "json"), "w") as f:  # the command words only: what follows them may hold a key
            json.dump({"pid": os.getpid(), "start": me[2], "boot": boot(), "time": time.time(), "words": " ".join([words[0], second]).strip()}, f)
    except OSError:
        pass  # a state folder that cannot be written must not stop the command


def terminal_info():
    """{name: as job_info()} of what runs in a terminal now"""
    out = {}
    for file in sorted(glob.glob(glob.escape(STATE) + "/terminal-*.json")):
        s = read_json(file)
        try:
            now = stat(s["pid"])
            if s["boot"] != boot() or not now or now[2] != s["start"] or now[0] == "Z":
                os.remove(file)
                continue
            out["terminal-%d" % s["pid"]] = {"kind": "terminal", "title": "In a terminal: bun-engine " + s["words"], "state": "running", "card": s["words"] in CARD_WORDS, "seconds": round(time.time() - s["time"]),
                                             "last": "", "terminal": True}
        except (OSError, KeyError, TypeError):
            continue  # half written, or gone in this moment
    return out


def job_info():
    """{lane: {"kind", "title", "state": running | done | failed | stopped, "card": it needs the card for itself, "seconds", "last", "done", "total", "unit", "left": minutes}} for "status" and the page"""
    out = {}
    for lane in LANES:
        name = job_name(lane)
        job = load(name)
        if not job or "kind" not in job:
            continue
        runs, lines = alive(name), last_lines(name)
        if not runs and job["steps"][-1].get("always"):  # what the job itself said last, not the server that came back after it
            back = "$ bun-engine " + shlex.join(job["steps"][-1]["words"])
            lines = lines[:lines.index(back)] if back in lines else lines
        state = "running" if runs else "stopped" if job.get("stopped") else "done" if job.get("code") == 0 else "failed"
        info = {"kind": job["kind"], "title": job["title"], "state": state, "card": JOBS.get(job["kind"], {}).get("needs") == "card" or lane == "night" and runs and night_has_card(), "seconds": round((job.get("ended") or time.time()) - job["time"]),
                "last": lines[-1][:300] if lines else ""}
        step = next((m for x in reversed(lines) if (m := STEP.search(x))), None)
        if step:
            info.update(done=float(step[1]), total=float(step[2]), unit="GB" if step[3] else "tries", left=int(step[4]) if step[4] else None, last=(step[5] or info["last"])[:300] if runs else info["last"])
        elif job["watch"]:
            info.update(done=round(sum(map(on_disk, job["watch"])) / 1e9, 3), total=round(job["total"] / 1e9, 3), unit="GB", left=None)
        out[lane] = info
    return dict(out, **terminal_info())


def job_words(info):
    """one line about a job"""
    far = " %g of %g %s%s" % (info["done"], info["total"], info["unit"], ", about %d min left" % info["left"] if info.get("left") else "") if info["state"] == "running" and info.get("total") else ""
    return "%s: %s%s%s" % (info["title"], info["state"], far, "\n          " + info["last"] if info["last"] else "")

