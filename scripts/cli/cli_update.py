"""bin/bun-engine update: the new state is built beside what runs, and taken only when every build has worked and starts.

The newest commit is checked out in runs/update/tree (a git worktree) and RustingStrata and llama.cpp are built there, RustingStrata into next/ beside its
usual folder, so this checkout and its programs stay as they are. Only when all of them start are code and programs moved over, together. A build that does
not work changes nothing. The other engines are built in place afterwards, and so is everything on a PC with changes of its own (cli_engines.py, update)."""

import contextlib
import fcntl
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

from cli_base import binaries_module, die, engines, one_at_a_time, POOLS, read_json, ROOT, RUSTING, say, STATE
from cli_build import env, LLAMA, own_cmake_options, PLUGIN

UPDATES = ROOT + "/runs/update"
TREE = UPDATES + "/tree"  # the new state, checked out
NEXT = RUSTING + "/next"  # its RustingStrata; kept, so that the next one is compiled on top of it
BESIDE = {"rusting": "rusting", "llama": "llama.cpp"}  # engine word: its name in scripts/binaries.py, which knows where the programs are
LOOK = float(env("BUN_ENGINE_UPDATE_LOOK") or 5)  # seconds between two looks whether the PC is still free


class Stopped(SystemExit):
    """the PC is wanted for something else"""

    def __init__(self, why):
        super().__init__("update  : stopped: %s. Nothing was changed; what is compiled so far is kept" % why)
        self.why = why


def git(*args, folder=ROOT, timeout=None, alone=False):
    """(its status, what it said); alone: in a session of its own, so that Ctrl-C in the terminal does not reach it"""
    try:
        r = subprocess.run(["git", "-C", folder, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, start_new_session=alone)
    except (OSError, subprocess.SubprocessError) as error:
        return 1, str(error)
    return r.returncode, (r.stdout if r.returncode == 0 else r.stderr).strip()


def recorded():
    """how the last updates ended, typed or by themselves: {"last", "error", "pcs"}; "status" and the page show it"""
    return read_json(STATE + "/update.json") or {}


def record(**changes):
    """None: forgotten"""
    os.makedirs(STATE, exist_ok=True)
    new = "%s/update.json.%d" % (STATE, os.getpid())
    with open(new, "w") as f:
        json.dump({k: v for k, v in dict(recorded(), **changes).items() if v is not None}, f)
    os.replace(new, STATE + "/update.json")


def reached(commit):
    """what record(last=...) says of an update that worked"""
    return "%s on %s" % (commit[:10], time.strftime("%Y-%m-%d %H:%M"))


def stageable(name):
    """can this engine be built beside? Not one that runs a program or a source of your own, or a llama.cpp with cmake switches of your own"""
    if name == "llama" and own_cmake_options():
        return False  # a build beside would not have them
    return name in BESIDE and not any(os.environ.get(x) for x in binaries_module().ENGINES[BESIDE[name]]["own"])


def own_changes():
    """what is yours in this checkout and would be missing in a build of the new state; "": nothing"""
    if git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")[1]:
        return "this checkout has changes of your own"
    if git("ls-files", "--others", "--exclude-standard", "--", "bin", "scripts", "patches")[1]:
        return "this checkout has files of your own"
    e = engines()
    for name in e.PATCHED:
        folder = ROOT + "/third_party/" + name
        state = e.state_of(folder) if os.path.exists(folder + "/.git") else None
        if state and e.held_tree(folder, state["tree"]) != state["tree"]:
            return "third_party/%s has edits of your own" % name
    return ""


def coming():
    """after a "git fetch": the commit of the upstream branch; "": there is none, "git pull" then says why"""
    code, target = git("rev-parse", "--verify", "-q", "@{u}")
    return "" if code else target


def other_engines(target):
    """the engines of which TARGET brings another version than this checkout has"""
    code, base = git("merge-base", "HEAD", target) if target else (1, "")
    e = engines()
    return [] if code else [n for n in e.PATCHED if e.pin_at(n, base) != e.pin_at(n, target)]


def possible(names, target):
    """(TARGET, "") if it can be built beside what runs, or (None, why it goes the old way); why "": there is nothing to say"""
    if not target or not any(map(stageable, names)) or target == git("rev-parse", "HEAD")[1] or git("merge-base", "--is-ancestor", "HEAD", target)[0]:
        return None, ""
    why = own_changes()
    return (None, why) if why else (target, "")


@contextlib.contextmanager
def only_one():
    os.makedirs(UPDATES, exist_ok=True)
    with open(UPDATES + "/lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            die("an update runs already")
        yield


def stage(target):
    """runs/update/tree at that commit"""
    if os.path.exists(TREE + "/.git") and git("rev-parse", "--git-dir", folder=TREE)[0] == 0:
        code, said = git("checkout", "-q", "--force", "--detach", target, folder=TREE)
    else:
        git("worktree", "prune")
        code, said = git("worktree", "add", "-q", "--force", "--detach", TREE, target)
    if code:
        die("update: the new state could not be checked out beside this one: %s" % said)


def beside_env():
    """for a build in runs/update/tree: it leaves third_party/ alone, and asks the same PCs and reads the same switches as this checkout"""
    return dict(os.environ, BUN_ENGINE_SYNC="0", BUN_ENGINE_STAGED="1", BUN_ENGINE_INTERNAL="1", BUN_ENGINE_STATE=STATE, BUN_ENGINE_POOLS=POOLS,
                POOL_PCS=os.environ.get("POOL_PCS") or ROOT + "/runs/pool-pcs.json", RUSTING_DIR=NEXT, BUN_ENGINE_BUILD_TIMES=binaries_module().TIMES)


def watched(cmd, stop):
    """runs cmd at the lowest priority, and ends it with all it started as soon as stop() names a reason"""
    p = subprocess.Popen(cmd, env=beside_env(), start_new_session=True, preexec_fn=lambda: os.nice(19))
    try:
        while True:
            try:
                return p.wait(LOOK)
            except subprocess.TimeoutExpired:
                why = stop(p.pid)  # its session: what it runs itself does not count
                if why:
                    raise Stopped(why)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)


def run_build(words, engine, stop):
    """bun-engine WORDS of the new state"""
    cmd = [sys.executable, TREE + "/bin/bun-engine"] + words
    if os.path.exists("/etc/NIXOS") and not env("IN_NIX_SHELL"):
        cmd = ["nix-shell", TREE + "/" + binaries_module().ENGINES[engine]["shell"], "--run", shlex.join(cmd)]
    why = stop and stop(None)
    if why:
        raise Stopped(why)
    if watched(cmd, stop) if stop else subprocess.call(cmd, env=beside_env()):
        die("update: \"%s\" did not work (message above). Nothing was changed: the old code and the old programs stay" % " ".join(words))


def there(name, key):
    """is the program here made of that source already, and does it start?"""
    b = binaries_module()
    note = b.read_note(name)
    return bool(note) and note["key"] == key and not b.starts(b.program(name))


def made_of(file):
    try:
        with open(file + ".made-of") as f:
            return f.read().strip()
    except OSError:
        return ""


def build_rusting(target, stop):
    """[(what was built, where it belongs, the program to try: "" the file itself, None nothing)]"""
    b, out = binaries_module(), []
    key, usual, second = b.key_at("rusting", target), RUSTING + "/target/release", RUSTING + "/target-any/release/rustingstrata"
    if not there("rusting", key):
        run_build(["rusting", "build"], "rusting", stop)
        made = NEXT + "/target/release"
        if (b.read_note("rusting", made) or {}).get("key") != key:
            die("update: the build left no program of the new state in %s. Nothing was changed" % made)
        out += [(made + "/rustingstrata", usual + "/rustingstrata", ""), (made + "/" + b.NOTE, usual + "/" + b.NOTE, None)]
    if os.path.isfile(second) and made_of(second) != key:  # the second build, for every CPU, follows the source too
        run_build(["rusting", "build", "--any-cpu"], "rusting", stop)
        made = NEXT + "/target-any/release/rustingstrata"
        out += [(made, second, ""), (made + ".made-of", second + ".made-of", None)]
    return out


def build_llama(options, target, stop):
    b = binaries_module()
    if not options and there("llama.cpp", b.key_at("llama.cpp", target)):
        return []
    git("submodule", "update", "--init", "third_party/bantam", folder=TREE)
    plugin = TREE + "/build-bantam/libggml-bun-engine.so"
    remove(plugin)  # one that an earlier update left there fits an earlier llama.cpp
    kept = ["--rtx20"] if b.has_sm75({"note": b.read_note("llama.cpp")}) and "--rtx20" not in options else []  # what you chose stays
    run_build(["llama", "build"] + kept + options, "llama.cpp", stop)
    out = [(TREE + "/runs/llama.cpp/build/bin", LLAMA + "/build/bin", "llama-server")]
    if os.path.isfile(plugin):
        out.append((plugin, PLUGIN, None))
    elif os.path.isfile(PLUGIN):
        say("note    : no FPGA plugin came with this build, and the old one is of the old llama.cpp: it goes. With boards: bin/bun-engine llama build --again")
        out.append((None, PLUGIN, None))
    return out


def remove(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.lexists(path):
        os.remove(path)


def prepare(source, dest, program):
    """copies a file or folder beside DEST and, where PROGRAM names one, sees that it starts from there. SOURCE None: DEST is to go"""
    if source is None:
        return None, dest
    new = dest + ".next"
    remove(new)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copytree(source, new, symlinks=True) if os.path.isdir(source) else shutil.copy2(source, new)
    why = "" if program is None else binaries_module().starts(new + ("/" + program if program else ""))
    if why:
        remove(new)
        die("update: the new build does not start here: %s. Nothing was changed: the old code and the old programs stay" % why)
    return new, dest


def put(new, dest):
    """the prepared one in place of the old one; a program that runs keeps its file"""
    if new is None:
        return remove(dest)
    if not os.path.isdir(new):
        return os.replace(new, dest)
    old = dest + ".old"
    remove(old)
    if os.path.exists(dest):
        os.rename(dest, old)
    os.rename(new, dest)
    remove(old)


def here():
    """where this checkout stands: (commit, branch)"""
    return git("rev-parse", "HEAD")[1], git("symbolic-ref", "-q", "HEAD")[1]


def moved(seen, target):
    """why the checkout may not go to TARGET any more (seen: here() before the builds); "": it may"""
    if here() != seen or git("merge-base", "--is-ancestor", "HEAD", target)[0]:
        return "its commit or branch is another one now"
    return own_changes()


@contextlib.contextmanager
def uninterrupted():
    """Ctrl-C, "kill" and a closed terminal wait until this is through; then they take effect"""
    came = []
    before = {s: signal.signal(s, lambda number, _: came.append(number)) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)
    if came:
        signal.raise_signal(came[0])


def move(ready, names, target):
    """the checkout to TARGET, then the prepared programs into place"""
    code, said = git("merge", "--ff-only", "-q", target, alone=True)
    if code:
        die("update: git could not move this checkout: %s. Nothing was changed" % said)
    try:
        for new, dest in ready:
            put(new, dest)
    except OSError as error:
        die("update: the code is new now, but not all of its programs are in place (%s). Build them: %s"
            % (error, " and ".join("bin/bun-engine %s build" % n for n in names)))


def switch_over(made, names, target, seen, stop):
    """every program is tried first; then code and programs move together, if the checkout is still as it was"""
    ready = []
    try:
        for source, dest, program in made:
            ready.append(prepare(source, dest, program))
        with one_at_a_time():  # no server starts between the code and the programs
            why = stop and stop(None)
            if why:
                raise Stopped(why)
            why = moved(seen, target)
            if why:
                die("update: this checkout changed while it was building: %s. Nothing was changed; \"update\" again takes it from there" % why)
            with uninterrupted():
                move(ready, names, target)
    finally:
        for new, _ in ready:
            if new:
                remove(new)


def beside(names, options, target, stop=None):
    """builds NAMES (of BESIDE) as TARGET has them, and only then moves this checkout and their programs there.
    stop(session): why the PC is wanted now, or ""; None: an update that somebody typed goes through"""
    with only_one():
        seen = here()
        if names:
            stage(target)
        made = []
        for name in names:
            made += build_rusting(target, stop) if name == "rusting" else build_llama(options, target, stop)
        switch_over(made, names, target, seen, stop)
    say("update  : the code is at %s now%s" % (target[:10], ", with the programs built from it" if made else "; the programs here fit it already"))
