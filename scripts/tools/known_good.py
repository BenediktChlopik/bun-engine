"""bin/bun-engine known-good: which version actually ran on this card, and which ran on someone else's, so an update that fails can fall back to one that works.

A version here is the commit of bun-engine that a build is made of (the same across machines; it pins the RustingStrata commit and the patches, and a GitHub
release is named after it, nightly-DATE-COMMIT). "ran" is stronger than "it compiled" (runs/build-times.jsonl) and stronger than "it answered once" (the
autoupdate restart test): a server served for at least RUN_OK_SECONDS with no panic, no CUDA fault, no lost card and no out-of-memory in its log.

Nothing here sends anything or touches your branches. What this machine learned is runs/known-good.jsonl; what other machines learned is read from the
telemetry/RANDOM branches on origin that "telemetry send" already pushes (scripts/tools/telemetry_send.py), through git's read-only object commands only, and
only the short list that telemetry.package() puts there. It names no person, PC or path. Off the telemetry path it still works from this machine's own record.
"""
import contextlib
import json
import os
import platform
import re
import subprocess
import time

import telemetry

ROOT = telemetry.ROOT
STATE = telemetry.STATE
PATH = os.environ.get("BUN_ENGINE_KNOWN_GOOD") or ROOT + "/runs/known-good.jsonl"
WATCH = STATE + "/known-good.watch.json"  # when the running version first looked healthy, per (commit, card)
FILE = "telemetry.json"  # the one file a telemetry/RANDOM branch holds (telemetry_send.FILE)
RUN_OK_SECONDS = float(os.environ.get("BUN_ENGINE_RUN_OK_SECONDS") or 1800)  # half an hour served with no fault counts as run-ok
MOST = 400  # lines kept in and read from the record
SHARED = 12  # how many run-ok versions this machine tells the others about
HEX40 = re.compile(r"[0-9a-f]{40}")


# ---- git, read only, never a question for a password

def _git(*args, timeout=30):
    """(exit code, what it printed) of a read-only git command in ROOT; (1, "") if git is missing or takes too long"""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        r = subprocess.run(["git", "-C", ROOT, *args], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return r.returncode, r.stdout.strip()


def current_commit():
    """the 40-hex bun-engine commit a build here is made of, or None"""
    code, out = _git("rev-parse", "HEAD")
    return out if not code and HEX40.fullmatch(out) else None


def engine_commit():
    """the RustingStrata commit this version records, for the record only (the key is the bun-engine commit); "" without one"""
    code, out = _git("ls-tree", "HEAD", "third_party/rustingstrata")
    words = out.split()
    return words[2] if not code and len(words) > 2 and HEX40.fullmatch(words[2]) else ""


def card():
    """the model name of the first GPU, the card a version ran on; "" without one"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return ((r.stdout.splitlines() or [""])[0].strip() if r.returncode == 0 else "")[:60]


def release_of(commit):
    """the nightly release tag made of COMMIT, or None; needs "gh" with a login here, so it is asked only when a version becomes run-ok"""
    if not commit:
        return None
    try:
        import releases
        return next((r.get("tag_name") for r, c in releases.checked() if c == commit), None)
    except Exception:  # gh missing, no login, no network: the commit alone is enough
        return None


# ---- the record of this machine

def _lines(path=PATH, most=MOST):
    out = []
    try:
        with open(path) as f:
            for line in f:
                with contextlib.suppress(ValueError):
                    got = json.loads(line)
                    if isinstance(got, dict):
                        out.append(got)
    except OSError:
        return []
    return out[-most:]


def record(commit, card_name, ran_seconds, ok, release=None, engine=None):
    """append one line to runs/known-good.jsonl. A run-ok line is written at most once per (commit, card); a failed one is always kept"""
    if not commit:
        return
    if ok and any(e.get("commit") == commit and e.get("card") == card_name and e.get("ok") for e in _lines()):
        return
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "commit": commit, "engine": engine or engine_commit(),
             "release": release if release is not None else release_of(commit), "card": card_name,
             "ran_seconds": round(ran_seconds), "ok": bool(ok), "pc": platform.node()}
    with contextlib.suppress(OSError):
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        with open(PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")


def local_good(card_name=None):
    """the commits that ran on this card, newest first, no repeats"""
    card_name = card() if card_name is None else card_name
    seen, out = set(), []
    for e in reversed(_lines()):
        c = e.get("commit")
        if e.get("ok") and e.get("card") == card_name and HEX40.fullmatch(c or "") and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def release_for(commit):
    """the release name this machine wrote down for COMMIT, without asking GitHub; None if it knows none"""
    return next((e.get("release") for e in reversed(_lines()) if e.get("commit") == commit and e.get("release")), None)


def summary():
    """this machine's run-ok versions for "telemetry": commit, release, card and when, newest first; no pc, name or path"""
    out, seen = [], set()
    for e in reversed(_lines()):
        c = e.get("commit")
        if e.get("ok") and HEX40.fullmatch(c or "") and c not in seen:
            seen.add(c)
            out.append({"commit": c, "release": e.get("release"), "card": e.get("card"), "time": e.get("time")})
        if len(out) >= SHARED:
            break
    return out


# ---- what other machines learned, from the telemetry branches on origin

def _my_branch():
    ident = telemetry.settings().get("id")
    return ident if isinstance(ident, str) and re.fullmatch(r"[0-9a-f]{32}", ident) else ""


def _remote_branches():
    code, out = _git("ls-remote", "origin", "refs/heads/telemetry/*", timeout=60)
    if code:
        return []
    return [line.split("\t")[1] for line in out.splitlines()
            if len(line.split("\t")) == 2 and line.split("\t")[1].startswith("refs/heads/telemetry/")]


def _known_good_on(ref):
    """the known_good list that the telemetry.json on REF holds; [] if it cannot be read. Only FETCH_HEAD is touched"""
    if _git("fetch", "-q", "--depth", "1", "--no-tags", "--no-recurse-submodules", "origin", ref, timeout=120)[0]:
        return []
    code, out = _git("cat-file", "blob", "FETCH_HEAD:" + FILE, timeout=30)
    if code:
        return []
    with contextlib.suppress(ValueError, TypeError, AttributeError):
        body = json.loads(out)
        return (body.get("metrics") or {}).get("known_good") or []
    return []


def elsewhere_good(card_name=None):
    """the commits that ran on this card on other machines, newest first, read from the telemetry/RANDOM branches on origin"""
    card_name = card() if card_name is None else card_name
    mine = _my_branch()
    found = []
    for ref in _remote_branches():
        if mine and ref.endswith("/" + mine):  # our own branch: local_good() already has it, and fresher
            continue
        for e in _known_good_on(ref):
            if isinstance(e, dict) and e.get("card") == card_name and HEX40.fullmatch(e.get("commit") or ""):
                found.append((e.get("time") or "", e["commit"]))
    found.sort(reverse=True)
    seen, out = set(), []
    for _, c in found:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


# ---- the choice

def candidates(card_name=None, avoid=()):
    """commits known to have run on this card, best first: someone else's newest, then this machine's. The caller still checks each against origin/main"""
    card_name = card() if card_name is None else card_name
    avoid, seen, out = set(avoid), set(), []
    for c in elsewhere_good(card_name) + local_good(card_name):
        if c not in avoid and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def pick(card_name=None, avoid=()):
    """the single best commit to fall back to, or None"""
    return next(iter(candidates(card_name, avoid)), None)


# ---- run-ok is noticed by the autoupdate watcher (cli_autoupdate.watch)

def _watch_state():
    try:
        with open(WATCH) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _set_watch(state):
    with contextlib.suppress(OSError):
        os.makedirs(STATE, exist_ok=True)
        new = "%s.%d" % (WATCH, os.getpid())
        with open(new, "w") as f:
            json.dump(state, f)
        os.replace(new, WATCH)


def _faulted(numbers):
    return bool(numbers.get("panics")) or bool(numbers.get("faults"))


def mark_if_healthy(names, now=None):
    """called once a minute by the autoupdate watcher: when the running version has served RUN_OK_SECONDS with no fault, write it down as run-ok (once).
    A fault writes a failed line and starts the clock again. Silent and cheap: it must never disturb a server, so it raises nothing the caller has to catch"""
    now = time.time() if now is None else now
    commit, card_name = current_commit(), card()
    if not commit:
        return
    logs = telemetry.logs_of(names)
    if not logs:
        return
    faulted = any(_faulted(telemetry.digest(telemetry.tail(file))[0]) for _, file in logs)
    state, key = _watch_state(), commit + " " + card_name
    if faulted:
        if state.get("key") == key and not state.get("failed"):
            record(commit, card_name, now - state.get("since", now), ok=False)
        _set_watch({"key": key, "since": now, "failed": True})
    elif state.get("key") != key:
        _set_watch({"key": key, "since": now, "failed": False})
    elif not state.get("done") and now - state.get("since", now) >= RUN_OK_SECONDS:
        record(commit, card_name, now - state.get("since", now), ok=True)
        _set_watch(dict(state, done=True))
