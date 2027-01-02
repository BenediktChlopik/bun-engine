"""bin/bun-engine telemetry, sending by itself (issue #126, step 2): its part beside telemetry.py. Off unless you say "telemetry send on".

It is a git push with the access that this checkout has already, only to "origin": no address, account or token of its own. What goes out is one file,
telemetry.json, with what telemetry.package() has filtered as the switches "metrics" and "logs" allow, on a branch of this installation, telemetry/RANDOM-ID.
The branch holds nothing else; its commits name no person, PC or time zone. Only git's object commands are used, so your folder, index and branches stay as
they are. Never main, never forced, never a question for a password. Without write access there is only a note. The next file waits in
runs/cli/telemetry-next.json: "telemetry preview" prints it, and exactly its bytes are pushed. At most MOST bytes.

It goes as soon as there is something that has not gone yet: at most one push in APART seconds, what comes meanwhile goes together, and after a failure the
pause doubles, up to PAUSE. It runs in a process of its own, with a low priority, one at a time. Who asks: the web page's server every minute, and the process
beside a running server (Asker), as soon as a log was written. Tried with a repository on the same PC as "origin" only."""
import contextlib
import fcntl
import glob
import hashlib
import json
import os
import re
import signal
import subprocess
import time

import telemetry

ROOT = telemetry.ROOT  # the checkout whose "origin" is pushed to; the checks put one of their own here
NEXT, SENT, NOTES = telemetry.NEXT, telemetry.STATE + "/telemetry-sent.json", telemetry.STATE + "/telemetry-send.json"
FILE = "telemetry.json"
MOST = 1 << 20  # bytes of one file
APART = 60  # seconds from one push to the next
PAUSE = 3600  # seconds: the longest pause after failures
TIMEOUT = 120  # seconds for one git command
NOBODY, MAIL = "bun-engine telemetry", "telemetry@invalid"
NO_ACCESS = ("denied", "error: 401", "error: 403", "authentication failed", "could not read username", "could not read password", "permission",
             "terminal prompts disabled", "protected branch", "hook declined", "read-only")


class Refused(Exception):
    """why nothing went out, in words of our own: what git says can hold an address with a password in it"""


class Stopped(Refused):
    """you switched meanwhile: no failure, so nothing has to wait longer for it"""


def notes():
    try:
        with open(NOTES) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def put(path, data):
    """the whole file or nothing of it"""
    os.makedirs(telemetry.STATE, exist_ok=True)
    new = "%s.%d" % (path, os.getpid())
    with open(new, "wb") as f:
        f.write(data)
    os.replace(new, path)


def keep(**changes):
    put(NOTES, json.dumps(dict(notes(), **changes)).encode())


def read(path):
    try:
        with open(path, "rb") as f:
            return f.read(MOST + 1)
    except OSError:
        return b""


def drop(path):
    with contextlib.suppress(OSError):
        os.remove(path)


def switch(yes):
    telemetry.switch("send", yes)
    if yes:
        keep(tried=0, failures=0, looked=0, stamp="")  # what did not work is tried again


def branch():
    """telemetry/RANDOM-ID of this installation; "" before a switch was ever turned"""
    ident = telemetry.settings().get("id")
    return "telemetry/" + ident if isinstance(ident, str) and re.fullmatch(r"[0-9a-f]{32}", ident) else ""


def why_not():
    """why nothing goes out with the switches as they are; "": something may"""
    if not telemetry.on("send"):
        return "sending is off"
    if not any(map(telemetry.on, telemetry.KINDS)):
        return "\"metrics\" and \"logs\" are both off, so there is nothing to send"
    return "" if branch() else "the settings hold no id: switch it on again"


def info():
    """for "status" and the page"""
    on = telemetry.on("send")
    return {"on": on, "note": why_not() or str(notes().get("note", "")) if on else ""}


# ---- the file that goes out

def shorten(x):
    """every long list at half its length, from the newest end"""
    if isinstance(x, dict):
        return {k: shorten(v) for k, v in x.items()}
    if isinstance(x, list):
        return [shorten(v) for v in (x[-(len(x) // 2):] if len(x) > 10 else x)]
    return x


def build(names):
    """the bytes of the file, at most MOST of them; None: nothing there or it cannot be made that small"""
    metrics, logs = telemetry.package(names)
    if not metrics and not logs:
        return None
    body = dict({"format": 1}, **({"metrics": metrics} if metrics else {}), **({"logs": logs} if logs else {}))
    for _ in range(12):
        data = (json.dumps(body, indent=1) + "\n").encode()
        if len(data) <= MOST:
            return data
        body = shorten(body)
    return None


def allowed(data):
    """does the file hold only what the switches allow now? One that was being built while a switch went off does not"""
    try:
        body = json.loads(data)
        return all(telemetry.on(kind) for kind in telemetry.KINDS if kind in body)
    except (ValueError, TypeError):
        return False


def waiting(names):
    """the file that goes out next: the one that waits, else a new one, which then waits"""
    data = read(NEXT)
    if 0 < len(data) <= MOST and allowed(data):
        return data
    before = telemetry.settings()
    data = build(names)
    if not data or telemetry.settings() != before or not allowed(data):
        return None  # nothing there, or switched meanwhile
    put(NEXT, data)
    return data


# ---- is there anything new

def fingerprint(data):
    """the same for two files that tell the same: without when it was made, the card memory in use and how many unknown lines were left out"""
    body = json.loads(data)
    metrics = body.get("metrics") or {}
    metrics.pop("created", None)
    for gpu in (metrics.get("hardware") or {}).get("gpus") or []:
        gpu.pop("used_mib", None)
    for label, lines in (body.get("logs") or {}).items():
        body["logs"][label] = [x for x in lines if not x.endswith("other lines left out)")]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def stamp(names):
    """what the file is made from, without reading it: the switches, and size and time of the logs and of the notes of builds and updates"""
    files = [file for _, file in telemetry.logs_of(names)]
    files += [telemetry.HISTORY, os.environ.get("BUN_ENGINE_BUILD_TIMES") or telemetry.ROOT + "/runs/build-times.jsonl", telemetry.STATE + "/autoupdate.json",
              os.environ.get("BUN_ENGINE_KNOWN_GOOD") or telemetry.ROOT + "/runs/known-good.jsonl"]
    got = [json.dumps(telemetry.settings(), sort_keys=True)]
    for file in files:
        with contextlib.suppress(OSError):
            seen = os.stat(file)
            got.append("%s %d %d" % (file, seen.st_size, seen.st_mtime_ns))
    return hashlib.sha256("\n".join(got).encode()).hexdigest()


# ---- git

def environment():
    """nothing may ask for anything, and a commit names nobody"""
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR", "GIT_NAMESPACE")}
    now = "@%d +0000" % time.time()
    env.update(GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="", SSH_ASKPASS="", SSH_ASKPASS_REQUIRE="never", GCM_INTERACTIVE="never", LC_ALL="C",
               GIT_AUTHOR_NAME=NOBODY, GIT_AUTHOR_EMAIL=MAIL, GIT_AUTHOR_DATE=now, GIT_COMMITTER_NAME=NOBODY, GIT_COMMITTER_EMAIL=MAIL, GIT_COMMITTER_DATE=now)
    if "GIT_SSH" not in env:  # your own ssh command stays, with no questions
        own = env.get("GIT_SSH_COMMAND") or git(env, "config", "core.sshCommand")[1]
        env["GIT_SSH_COMMAND"] = (own or "ssh") + " -o BatchMode=yes"
    return env


def git(env, *args, data=None):
    """(exit code, what it printed, what it complained). Without a terminal, and ended with all it started if it takes too long"""
    command = ["git", "-C", ROOT, "-c", "commit.gpgsign=false", "-c", "push.gpgsign=false", "-c", "push.recursesubmodules=no", "-c", "credential.interactive=false", *args]
    p = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL if data is None else subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True)
    try:
        out, err = p.communicate(data, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return 1, "", "timed out"
    return p.returncode, out.decode(errors="replace").strip(), err.decode(errors="replace")


def must(env, *args, data=None):
    code, out, err = git(env, *args, data=data)
    if not code:
        return out
    if any(word in err.lower() for word in NO_ACCESS):
        raise Refused("this PC has no write access to origin (git could not log in or may not push)")
    word = next(a for a in args if a in ("ls-remote", "fetch", "hash-object", "mktree", "commit-tree", "push"))
    raise Refused("\"git %s\" did not work (no network, or origin cannot be reached or did not take it)" % word)


def push(data, name, still):
    """DATA as telemetry.json in a new commit on the branch NAME of origin. still(): asked just before the push"""
    env = environment()
    top = git(env, "rev-parse", "--show-toplevel")[1]
    if not top or os.path.realpath(top) != os.path.realpath(ROOT):  # never the repository of a folder around this one
        raise Refused("this folder is not a git checkout")
    if git(env, "remote", "get-url", "origin")[0]:
        raise Refused("this checkout has no remote \"origin\"")
    ref = "refs/heads/" + name
    tip = next((x.split()[0] for x in must(env, "ls-remote", "origin", ref).splitlines() if x.split()[1:] == [ref]), None)
    if tip and git(env, "cat-file", "-e", tip + "^{commit}")[0]:
        must(env, "-c", "core.hooksPath=/dev/null", "fetch", "-q", "--no-tags", "--no-recurse-submodules", "--no-write-fetch-head", "origin", ref)
    blob = must(env, "hash-object", "-w", "--no-filters", "--stdin", data=data)
    tree = must(env, "mktree", data=("100644 blob %s\t%s\n" % (blob, FILE)).encode())
    commit = must(env, "commit-tree", tree, *(["-p", tip] if tip else []), "-m", "telemetry")
    if not still():
        raise Stopped("stopped: switched off or changed meanwhile")
    must(env, "push", "-q", "--no-verify", "--no-follow-tags", "origin", commit + ":" + ref)  # no hook of yours; no "+", no --force: only added to


# ---- one try

@contextlib.contextmanager
def only_one():
    """False: another process is sending"""
    os.makedirs(telemetry.STATE, exist_ok=True)
    with open(telemetry.STATE + "/telemetry-send.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def later(backoff=True):
    """seconds until the next push may be tried: APART after the last one, and twice as long after each failure in a row"""
    got, now = notes(), time.time()
    failures = got.get("failures", 0) if backoff else 0
    return max(0.0, min(max(got.get("tried", 0), got.get("sent", 0)), now) + min(APART * 2 ** min(failures, 10), PAUSE) - now)


def held_back(names):
    """for a try that comes by itself: waits for its turn, at most APART seconds, so that what comes meanwhile goes along. Why there is none, else \"\" """
    got = notes()
    if got.get("stamp") == stamp(names):
        return "nothing new to send"
    pause = max(later(), min(got.get("looked", 0), time.time()) + APART - time.time())
    if pause > APART:
        return "waits after a failure"
    time.sleep(max(0.0, pause))
    return why_not()  # switched meanwhile


def attempt(names):
    """what was sent, as a line; None: nothing that has not gone already"""
    before, name = telemetry.settings(), branch()  # what you had switched when this try began
    seen = stamp(names)
    keep(looked=time.time())
    if os.path.isfile(NEXT) and fingerprint(read(NEXT) or b"{}") == notes().get("content"):
        drop(NEXT)  # a copy that "preview" made of what has gone already: it must not hold back newer data
    old = os.path.isfile(NEXT)  # made earlier: what came since then is not in it and goes next time
    data = waiting(names)
    if not data or fingerprint(data) == notes().get("content"):
        drop(NEXT)
        keep(stamp="" if old else seen)
        return None
    keep(tried=time.time())  # before: a try that hangs or dies counts too
    unchanged = lambda: telemetry.settings() == before and not why_not() and os.path.isfile(NEXT)  # a switch removes the waiting file
    push(data, name, unchanged)
    keep(sent=time.time(), failures=0, content=fingerprint(data), stamp="" if old else seen)
    put(SENT, data)
    if read(NEXT) == data:
        drop(NEXT)
    return "sent %d bytes to the branch %s of origin" % (len(data), name)


def send(names, auto=False):
    """one try, if one may be made; what happened, as a line. auto: it came by itself. It raises nothing"""
    try:
        with only_one() as mine:
            why = why_not() or ("" if mine else "another process is sending")
            if not why and auto:
                os.nice(10)  # git inherits it: the engine comes first
                why = held_back(names)
            elif not why and later(backoff=False):
                why = "not again so soon: at most one push a minute"
            if why:
                return why
            try:
                said = attempt(names)
            except Stopped as e:
                said = "not sent: %s" % e
            except Refused as e:
                keep(failures=notes().get("failures", 0) + 1)
                said = "not sent: %s" % e
            if said is None:
                return "nothing new to send"
            said += " (%s)" % time.strftime("%Y-%m-%d %H:%M")
            keep(note=said)
            return said
    except Exception as error:  # whatever it is, nothing else may suffer from it
        with contextlib.suppress(Exception):
            keep(failures=notes().get("failures", 0) + 1, tried=time.time())
        return "did not work (%s)" % type(error).__name__


# ---- who asks

def logs_written():
    """when a log here was last written; cheap enough to look every few seconds. Not the logs that never go"""
    times = [0]
    for file in glob.glob(glob.escape(telemetry.STATE) + "/*.log"):
        if os.path.basename(file) not in ("web.log", "harness.log", "freellm.log"):
            with contextlib.suppress(OSError):
                times.append(os.path.getmtime(file))
    return max(times)


class Asker:
    """for a process that looks often: starts COMMAND ("telemetry send auto") when a log was written, and else once in APART seconds. Never two at once"""

    def __init__(self, command):
        self.command, self.job, self.seen, self.asked = command, None, None, 0

    def look(self):
        if self.job and self.job.poll() is None or not telemetry.on("send") or later() > APART:
            return
        written = logs_written()
        if written != self.seen or time.time() - self.asked >= APART:
            self.seen, self.asked = written, time.time()
            self.job = subprocess.Popen(self.command, stdin=subprocess.DEVNULL)
