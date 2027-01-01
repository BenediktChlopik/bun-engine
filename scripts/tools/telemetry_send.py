"""bin/bun-engine telemetry, sending by itself (issue #126, step 2): its part beside telemetry.py. Off unless you say "telemetry send on".

It is a git push with the access that this checkout has already, only to "origin": no address, account or token of its own. What goes out is one file,
telemetry.json, with what telemetry.package() has filtered as the switches "metrics" and "logs" allow, on a branch of this installation, telemetry/RANDOM-ID.
The branch holds nothing else; its commits name no person, PC or time zone. Only git's object commands are used, so your folder, index and branches stay as
they are. Never main, never forced, never a question for a password. Without write access there is only a note. The next file waits in
runs/cli/telemetry-next.json: "telemetry preview" prints it, and exactly its bytes are pushed. At most MOST bytes and once a day. It runs in a process of
its own. Tried with a repository on the same PC as "origin" only."""
import contextlib
import fcntl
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
APART = 86400  # seconds between two tries, and between two that arrived
TIMEOUT = 120  # seconds for one git command
NOBODY, MAIL = "bun-engine telemetry", "telemetry@invalid"
NO_ACCESS = ("denied", "error: 401", "error: 403", "authentication failed", "could not read username", "could not read password", "permission",
             "terminal prompts disabled", "protected branch", "hook declined", "read-only")


class Refused(Exception):
    """why nothing went out, in words of our own: what git says can hold an address with a password in it"""


def notes():
    try:
        with open(NOTES) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def keep(**changes):
    os.makedirs(telemetry.STATE, exist_ok=True)
    new = "%s.%d" % (NOTES, os.getpid())
    with open(new, "w") as f:
        json.dump(dict(notes(), **changes), f)
    os.replace(new, NOTES)


def switch(yes):
    telemetry.switch("send", yes)
    if yes:
        keep(tried=0)  # what did not work is tried again; what arrived still counts for the day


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
    try:
        with open(NEXT, "rb") as f:
            data = f.read(MOST + 1)
        if 0 < len(data) <= MOST and allowed(data):
            return data
    except OSError:
        pass
    before = telemetry.settings()
    data = build(names)
    if not data or telemetry.settings() != before or not allowed(data):
        return None  # nothing there, or switched meanwhile
    os.makedirs(telemetry.STATE, exist_ok=True)
    new = "%s.%d" % (NEXT, os.getpid())
    with open(new, "wb") as f:
        f.write(data)
    os.replace(new, NEXT)
    return data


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
        raise Refused("stopped: switched off or changed meanwhile")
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


def due():
    got = notes()
    return time.time() - max(got.get("tried", 0), got.get("sent", 0)) >= APART


def attempt(names):
    before, name = telemetry.settings(), branch()  # what you had switched when this try began
    data = waiting(names)
    if not data:
        return "nothing to send yet"
    keep(tried=time.time())  # before: a try that hangs or dies counts too
    unchanged = lambda: telemetry.settings() == before and not why_not() and os.path.isfile(NEXT)  # a switch removes the waiting file
    push(data, name, unchanged)
    keep(sent=time.time())
    with contextlib.suppress(OSError):
        os.replace(NEXT, SENT)
    return "sent %d bytes to the branch %s of origin" % (len(data), name)


def send(names):
    """one try, if one may be made; what happened, as a line. It raises nothing"""
    try:
        with only_one() as mine:
            why = why_not() or ("" if mine else "another process is sending")
            if why:
                return why
            if not due():
                return "not again so soon: at most once a day"
            try:
                said = attempt(names)
            except Refused as e:
                said = "not sent: %s" % e
            said += " (%s)" % time.strftime("%Y-%m-%d %H:%M")
            keep(note=said)
            return said
    except Exception as error:  # whatever it is, nothing else may suffer from it
        return "did not work (%s)" % type(error).__name__
