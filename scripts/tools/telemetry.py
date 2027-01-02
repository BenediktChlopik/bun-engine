"""bin/bun-engine telemetry (issue #126, step 1): measurements and logs that you may send to the project. Nothing in this file sends anything: sending by
itself is telemetry_send.py, off unless you switch it on.

Two switches, both off: "telemetry metrics on" (numbers and fixed words) and "telemetry logs on" (lines of logs). "telemetry show" prints what a package would
hold, "telemetry export" writes it to runs/cli/telemetry/. What is not on the list here is not taken: no line of a log is copied, each one that is known is written
anew from the numbers in it (read_line), and all others are only counted. So no chat, prompt, answer, file, key, name, address or path of yours can be in it.
While "metrics" is on, the numbers of a server's log are also kept before a new start overwrites it."""
import gzip
import io
import json
import os
import platform
import re
import subprocess
import tarfile
import time
import uuid

import tune_values

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE = os.environ.get("BUN_ENGINE_STATE") or ROOT + "/runs/cli"
RUSTING = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
SWITCHES, HISTORY = STATE + "/telemetry.json", STATE + "/telemetry-history.jsonl"
NEXT = STATE + "/telemetry-next.json"  # the file that telemetry_send.py sends next
KINDS = ("metrics", "logs")
MOST_BYTES, MOST_REQUESTS, MOST_LINES, MOST_STARTS = 2 << 20, 500, 2000, 100

CLOCK = re.compile(r"^(?:\x1b\[[\d;]*m)*\[(\d\d:\d\d:\d\d)\]")
DONE = re.compile(r"done: key=\S* model=\S* prompt=(\d+) tok \((\d+) cached\) -> (\d+) tok in (\d+(?:\.\d+)?) s, decode (\d+(?:\.\d+)?) tok/s, prefill (\d+(?:\.\d+)?) tok/s(.*)")
STRATA = re.compile(r"\[strata\] request prompt (\d+) cached (\d+) output (\d+) prompt_read (\d+) ms total (\d+) ms prefill (\d+(?:\.\d+)?) tok/s decode (\d+(?:\.\d+)?) tok/s")
EXPERTS, FINISH = re.compile(r", experts (\d{1,3})% on the card"), re.compile(r"finish=(stop|length|tool_calls|content_filter|error|abort)\b")
LEFT = re.compile(r"the client left: (\d+) of (\d+) prompt tokens read")
PANIC = re.compile(r"panicked at (?:\S*?/)?(src/[A-Za-z0-9_/]+\.rs:\d+:\d+)")
COMPILE = re.compile(r"^\s*Compiling ([A-Za-z0-9_-]+) v(\d+\.\d+\.\d+)")
CODE, BUILT = re.compile(r"^(error|warning)\[(E\d{4})\]"), re.compile(r"^\s*Finished .* in ((?:\d+m )?\d+(?:\.\d+)?s)\s*$")
REFUSED = re.compile(r"\brefused with HTTP ([45]\d\d)\b")  # a line of the pool's log: what an engine or provider refused with, not the pool itself
EXITED = re.compile(r"\b(?:ended(?: while it was loading)? \(exit code|it ended with) (-?\d{1,3})\b")  # a server that ended by itself; below 0: a signal
FAULTS = [(re.compile(r"tool check off for this request"), "tool check failed"), (re.compile(r"out of (?:video )?memory", re.I), "out of memory"), (re.compile(r"CUDA_ERROR_[A-Z_]{1,40}"), None),
          (re.compile(r"fallen off the bus|device (?:is )?lost", re.I), "graphics card lost"), (re.compile(r"No space left on device"), "disk full"),
          (re.compile(r"^warning : without \S+: "), "a helper was left out"), (re.compile(r"^back    : \S+ is free again"), "a helper is back")]


# ---- the two switches

def settings():
    try:
        with open(SWITCHES) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def on(kind):
    return settings().get(kind) is True


def switch(kind, yes):
    """a file that waits to be sent was made for the switches as they were: it goes"""
    got = dict(settings(), **{kind: bool(yes)})
    got.setdefault("id", uuid.uuid4().hex)  # random: says only that two packages come from one installation, and is what a deletion would name
    os.makedirs(STATE, exist_ok=True)
    with open(SWITCHES + ".new", "w") as f:
        json.dump(got, f)
    os.replace(SWITCHES + ".new", SWITCHES)
    if os.path.exists(NEXT):
        os.remove(NEXT)


def info(kind):
    """for "status" and the page"""
    return {"on": on(kind), "note": ""}


# ---- the only things a line of a log can become

def request(line):
    """the numbers of a line that ends a request, or None"""
    m = DONE.search(line)
    if m:
        got = {"prompt": int(m[1]), "cached": int(m[2]), "out": int(m[3]), "write_s": float(m[4]), "write_rate": float(m[5]), "read_rate": float(m[6])}
        experts, finish = EXPERTS.search(m[7]), FINISH.search(m[7])
        return dict(got, **({"experts_on_card_pct": int(experts[1])} if experts else {}), **({"finish": finish[1]} if finish else {}))
    m = STRATA.search(line)
    if m:
        return {"prompt": int(m[1]), "cached": int(m[2]), "out": int(m[3]), "write_s": (int(m[5]) - int(m[4])) / 1000, "write_rate": float(m[7]),
                "read_rate": float(m[6])}
    return None


def read_line(line):
    """(what kind, the data, the line written anew) for a line that is known, else None"""
    got = request(line)
    if got:
        return "request", got, "done: " + " ".join("%s=%s" % x for x in got.items())
    m = LEFT.search(line)
    if m:
        return "left", None, "the client left: %d of %d prompt tokens read" % (int(m[1]), int(m[2]))
    m = REFUSED.search(line)
    if m:
        return "refused", m[1], "refused with HTTP " + m[1]
    m = PANIC.search(line)
    if m:
        return "panic", m[1], "panicked at " + m[1]
    m = EXITED.search(line)
    if m:
        word = "ended with " + ("signal %d" % -int(m[1]) if int(m[1]) < 0 else "exit code %d" % int(m[1]))
        return "fault", word, "error: " + word
    for pattern, word in FAULTS:
        m = pattern.search(line)
        if m:
            return "fault", word or m[0], "error: " + (word or m[0])
    if "loop guard:" in line:
        return "loop", None, "loop guard"
    m = COMPILE.search(line)
    if m:
        return "build", None, "Compiling %s v%s" % (m[1], m[2])
    m = CODE.search(line)
    if m:
        return "build", None, "%s[%s]" % (m[1], m[2])
    m = BUILT.search(line)
    return ("build", None, "Finished in " + m[1]) if m else None


def digest(text):
    """(the numbers of a log, its known lines written anew)"""
    numbers = {"requests": [], "client_left": 0, "loop_guard": 0, "faults": {}, "refused": {}, "panics": []}
    lines, left_out = [], 0
    for line in text.splitlines():
        got = read_line(line)
        if not got:
            left_out += bool(line.strip())
            continue
        kind, data, anew = got
        clock = CLOCK.match(line)
        lines.append(("[%s] " % clock[1] if clock else "") + anew)
        if kind == "request":
            numbers["requests"].append(dict(data, **({"at": clock[1]} if clock else {})))
        elif kind in ("fault", "refused"):
            got = numbers["faults" if kind == "fault" else "refused"]
            got[data] = got.get(data, 0) + 1
        elif kind == "panic":
            numbers["panics"].append(data)
        elif kind in ("left", "loop"):
            numbers["client_left" if kind == "left" else "loop_guard"] += 1
    numbers["requests"] = numbers["requests"][-MOST_REQUESTS:]
    numbers["panics"] = numbers["panics"][-20:]
    return numbers, (["(%d other lines left out)" % left_out] if left_out else []) + lines[-MOST_LINES:]


def tail(file):
    try:
        with open(file, "rb") as f:
            f.seek(max(os.path.getsize(file) - MOST_BYTES, 0))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def keep_before_overwrite(name, file):
    """a start overwrites the server's log: its numbers are kept first, if "metrics" is on. It must never stop a start"""
    if not on("metrics"):
        return
    try:
        numbers, _ = digest(tail(file))
        if not (numbers["requests"] or numbers["faults"] or numbers["panics"]):
            return
        entry = dict(numbers, server=name, ended=int(os.path.getmtime(file)), requests=numbers["requests"][-50:])
        old = tail(HISTORY).splitlines()[-(MOST_STARTS - 1):]
        with open(HISTORY + ".new", "w") as f:
            f.write("".join(x + "\n" for x in old + [json.dumps(entry)]))
        os.replace(HISTORY + ".new", HISTORY)
    except OSError:
        pass


# ---- what the metrics are made of

def output(cmd):
    try:
        r = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def system():
    """"nixos 25.05", kernel "7.3.7": nothing else of the names that a system carries"""
    got = {}
    try:
        with open("/etc/os-release") as f:
            got = dict(x.strip().split("=", 1) for x in f if "=" in x)
    except OSError:
        pass
    word = lambda k: (re.fullmatch(r'"?([a-z0-9._-]{1,30})"?', got.get(k, "")) or [None, None])[1]
    kernel = re.match(r"\d+\.\d+(\.\d+)?", platform.release())
    return {"os": " ".join(x for x in (word("ID"), word("VERSION_ID")) if x) or None, "kernel": kernel[0] if kernel else None}


def machine():
    import hardware
    cpu, memory = hardware.cpu(), hardware.memory()
    driver = re.match(r"\d+(\.\d+)+$", (output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines() or [""])[0])
    number = lambda x: None if x is None else round(x)
    return dict(system(), cpu=(cpu["model"] or "")[:80] or None, cores=cpu["cores"], threads=cpu["threads"], ram_gib=number(memory["gib"]),
                gpus=[{"name": g["name"][:60], "mib": number(g["mib"]), "used_mib": number(g["used"])} for g in hardware.gpus()],
                driver=driver[0] if driver else None)


def engine_commit():
    """the recorded commit of RustingStrata, 12 characters"""
    words = output(["git", "-C", ROOT, "ls-tree", "HEAD", "third_party/rustingstrata"]).split()
    return words[2][:12] if len(words) > 2 else None


def model_name(file):
    """the quant of a Qwen4 file by Unsloth's naming; "other" for every other name, which could be anything"""
    m = re.search(r"Qwen4-35B-A3B-(.+)-00001-of-00002\.gguf$", file or "")
    return m[1] if m and tune_values.QUANT.fullmatch(m[1]) else "other"


def bun_state():
    import rusting as R
    from rusting_tune_tries import newest_patch, tuned_options
    from rusting_tuned import settings_of
    tuned = settings_of(tuned_options())
    import known_good
    return {"commit": output(["git", "-C", ROOT, "rev-parse", "--short=12", "HEAD"]) or None, "engine": engine_commit(), "patches": newest_patch(),
            "release": known_good.release_for(known_good.current_commit()),
            "model": model_name(R.model()), "tuned": {k: v for k, v in tuned.items() if tune_values.allowed(k, v)}}


def json_lines(file):
    out = []
    for line in tail(file).splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return [x for x in out if isinstance(x, dict)]


def updates():
    """how long compiling took, and when an update of itself worked"""
    builds = json_lines(os.environ.get("BUN_ENGINE_BUILD_TIMES") or ROOT + "/runs/build-times.jsonl")[-20:]
    builds = [{"program": b.get("program"), "ok": b.get("ok") is True, "seconds": b.get("seconds")} for b in builds
              if b.get("program") in ("rustingstrata", "llama-server") and isinstance(b.get("seconds"), (int, float))]
    try:
        with open(STATE + "/autoupdate.json") as f:
            auto = json.load(f)
        auto = {"updated": int(auto.get("updated") or 0), "failed": bool(auto.get("failed"))}
    except (OSError, ValueError, TypeError, AttributeError):
        auto = None
    return {"builds": builds, "autoupdate": auto}


# ---- the package

def logs_of(names):
    """[(label, file)]: only logs whose name this tool gave. The models of the pool are named by the user, so they are only counted"""
    found = [(n, "%s/%s.log" % (STATE, n)) for n in names]
    try:
        pools = sorted(x for x in os.listdir(STATE) if x.startswith("pool-") and x.endswith(".log"))
    except OSError:
        pools = []
    found += [("pool-model-%d" % (i + 1), STATE + "/" + x) for i, x in enumerate(pools)]
    return [(label, file) for label, file in found if os.path.isfile(file)]


def package(names):
    """(metrics or None, {label: lines}): what "show" prints and "export" writes. names: of servers and jobs whose logs count"""
    metrics, logs = None, {}
    digests = {label: digest(tail(file)) for label, file in logs_of(names)}
    if on("metrics"):
        import known_good
        metrics = {"format": 1, "created": time.strftime("%Y-%m-%d %H:%M"), "id": settings()["id"], "hardware": machine(), "state": bun_state(),
                   "logs": {label: numbers for label, (numbers, _) in digests.items() if any(numbers.values())},
                   "known_good": known_good.summary(),
                   "earlier_starts": json_lines(HISTORY), "updates": updates()}
    if on("logs"):
        logs = {label: lines for label, (_, lines) in digests.items() if lines}
    return metrics, logs


def shown(names):
    metrics, logs = package(names)
    out = []
    if metrics:
        out += ["==== metrics.json ====", json.dumps(metrics, indent=1)]
    for label, lines in logs.items():
        out += ["==== logs/%s.log ====" % label] + lines
    return "\n".join(out)


def export(names):
    """writes the package and gives its path; None: both switches are off, nothing was written"""
    if not any(map(on, KINDS)):
        return None
    metrics, logs = package(names)
    files = [("metrics.json", json.dumps(metrics, indent=1))] if metrics else []
    files += [("logs/%s.log" % label, "\n".join(lines) + "\n") for label, lines in logs.items()]
    os.makedirs(STATE + "/telemetry", exist_ok=True)
    path = STATE + "/telemetry/telemetry-%s.tar.gz" % time.strftime("%Y%m%d-%H%M%S")
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw) as zipped, tarfile.open(fileobj=zipped, mode="w") as tar:
        for name, text in files:
            data = text.encode()
            entry = tarfile.TarInfo("telemetry/" + name)  # no user or group name, no time of the file
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return path
