"""bin/bun-engine autoupdate: updates that come by themselves while this PC is unused. Off until "autoupdate on" (since 1 January 2027; a PC that
had already updated itself by then goes on until "autoupdate off").

Asked every minute ("autoupdate auto") by the web page's server, and by "autoupdate watch", a small process that runs beside every server started here
(cli_start.keep_updating), so that a PC without the web page updates too; there is no service or timer of its own. It looks once an hour and updates at most
once a day, only to the commit of the newest GitHub release (made only after the checks passed), and only while nothing here is in use (cli_idle.py). It never
takes another version of an engine: that waits for "bin/bun-engine update --new-engine". A game or a request that comes meanwhile ends the build. How it
builds and switches: cli_update.py. Unused servers go on during the build and the switch, and are then started again as they were; if one does not come up
with the new state, the old code and programs come back."""

import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import cli_idle
import cli_update
from cli_base import alive, binaries_module, one_at_a_time, read_json, RUSTING, say, service_module, STATE, TOOL
from cli_build import LLAMA, PLUGIN
from cli_engines import ENGINES, other_pcs, update_others
from cli_jobs import job_name, JOBS, start_again, start_job
from cli_start import keep_updating

NOTES = STATE + "/autoupdate.json"
EVERY = float(os.environ.get("BUN_ENGINE_UPDATE_EVERY") or 3600)  # seconds between two looks
APART = 86400  # seconds between two updates: the night shift tunes anew after each
MINUTE = float(os.environ.get("NIGHT_MINUTE", 60))  # seconds between two questions of the watcher; the checks take less
OLD = cli_update.UPDATES + "/old"  # the programs from before, until the servers run again


def notes():
    return read_json(NOTES) or {}


def keep(**changes):
    os.makedirs(STATE, exist_ok=True)
    new = "%s.%d" % (NOTES, os.getpid())  # the watcher, the page and the job write
    with open(new, "w") as f:
        json.dump(dict(notes(), **changes), f)
    os.replace(new, NOTES)


def on():
    """off unless switched on. Without a choice of its own, only a PC that has already updated itself goes on: it did so while "on" was the standard"""
    n = notes()
    return os.environ.get("BUN_ENGINE_AUTOUPDATE") != "0" and bool(n.get("on", "updated" in n))


def switch(yes):
    keep(on=yes, checked=0, failed=None, note="")  # switched on again: also what did not work is tried once more
    if yes and cli_idle.running():
        keep_updating()


def info():
    """for "status" and the page"""
    n = notes()
    down = [name for name, _ in n.get("pending") or [] if not alive(name)]
    if down and not alive(job_name("update")):
        return {"on": on(), "note": "NOT running since an interrupted update: %s (bin/bun-engine start NAME, with your settings)" % ", ".join(down)}
    r = cli_update.recorded()
    said = [n.get("note", "")] + ["%s: %s" % (what, r[key]) for key, what in (("last", "last update"), ("error", "last failure"), ("pcs", "other PCs")) if r.get(key)]
    return {"on": on(), "note": "; ".join(x for x in said if x)}


def releases_info():
    import releases
    return {"on": releases.on(), "note": ""}


def released_elsewhere():
    """the newest checked release as a PC that you named knows it: this one has no login of "gh" """
    b = binaries_module()
    for pc in b.known():
        if b.trusted(pc):
            continue
        try:
            r = subprocess.run(b.ssh(pc, "rusting", "python3 scripts/binaries.py released"), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        found = next((x[9:].strip() for x in r.stdout.splitlines() if x.startswith("released=") and len(x.strip()) == 49), "")
        if found:
            return found
    return None


def behind():
    """the engines whose program here is not known to be made of this checkout's source ("git pull" without a build, or no note beside it): a build could
    bring another engine version"""
    b, out = binaries_module(), []
    for name, e in ENGINES.items():
        if e["built"]() and cli_update.stageable(name):
            note = b.read_note(cli_update.BESIDE[name])
            if not note or note["key"] != b.wanted(cli_update.BESIDE[name]):
                out.append(name)
    return out


def new_engine(commit):
    """why COMMIT is for you to take: it brings another version of an engine, which never comes by itself; "": it does not. cli_update.beside() does not ask"""
    other = cli_update.other_engines(commit)
    return "waits for you: another version of %s comes with it; \"bin/bun-engine update --new-engine\" takes it" % ", ".join(other) if other else ""


def due():
    """(the commit to update to, ""), or (None, what is to be said instead)"""
    git = cli_update.git
    os.environ["GIT_TERMINAL_PROMPT"] = "0"  # nobody is there to type a password, also for what the update starts
    if git("rev-parse", "--abbrev-ref", "HEAD")[1] != "main":
        return None, "waits: this checkout is not on main"
    if git("fetch", "-q", "origin", "main", timeout=120)[0]:
        return None, "waits: \"git fetch\" did not work"
    import releases
    commit = releases.newest() or released_elsewhere()
    if not commit or git("cat-file", "-e", commit + "^{commit}")[0] or git("merge-base", "--is-ancestor", commit, "origin/main")[0]:
        return None, "waits: no release with passed checks is known (it needs \"gh\" with a login, here or on a PC you named)"
    if git("merge-base", "--is-ancestor", commit, "HEAD")[0] == 0:
        return None, "up to date with the newest checked release"
    if git("merge-base", "--is-ancestor", "HEAD", commit)[0]:
        return None, "waits: this checkout has commits of its own"
    own = cli_update.own_changes()
    if own:
        return None, "waits: " + own
    why = new_engine(commit)
    if why:
        return None, why
    old = behind()
    if old:
        return None, "waits for you: the program of %s here is not made of this code; %s builds it" % (
            ", ".join(old), ", ".join("\"bin/bun-engine %s build\"" % n for n in old))
    if commit == notes().get("failed"):
        return None, "%s did not work (%s); the next release is tried" % (commit[:10], notes().get("error", ""))
    return commit, ""


def recovery_commit():
    """when no newer checked release can be taken and the last update failed: the newest version known to have run on this card (someone else's
    first, then this machine's), even an older one; "" if none fits or one would bring another engine version (that still waits for
    "update --new-engine"). The switch itself (take -> restart -> go_back) is unchanged and still undoes a bad start"""
    if not notes().get("failed"):
        return ""
    import known_good
    git = cli_update.git
    if git("rev-parse", "--abbrev-ref", "HEAD")[1] != "main" or cli_update.own_changes():
        return ""
    head = git("rev-parse", "HEAD")[1]
    for commit in known_good.candidates(avoid={notes().get("failed"), head}):
        if git("cat-file", "-e", commit + "^{commit}")[0] or git("merge-base", "--is-ancestor", commit, "origin/main")[0]:
            continue
        if new_engine(commit):  # another engine version never comes by itself; "update --new-engine" is the deliberate step
            continue
        return commit
    return ""


# ---- the servers around the switch

def started_as(name, s):
    """how a running server is started again: (words, its environment, its folder), or (None, the systemd service whose main process it is, None).
    The environment None: it cannot be restored, so the server is left alone"""
    if s.get("terminal"):
        return None, cli_idle.unit_of(s["pid"]) or None, None
    words = [w for w in start_again(name) if w != "--no-wait"]  # waits until it answers: that is the test of the new state
    env = cli_idle.environment(s)[0]
    return words, env, (s.get("environment") or {}).get("cwd")


def start(plan):
    """starts what was stopped, engines first; the names that did not come up. A process of its own each: a "job stop" must not end it"""
    failed = []
    for name, words, env, folder in sorted(plan, key=lambda x: x[0] not in cli_idle.ENGINE_SERVERS + ("pool", "share")):
        if alive(name):
            continue
        say("autoupdate: starting %s again" % name)
        if words is None:
            service_module().systemctl("start", env, fails=False)
            time.sleep(5)
            ok = service_module().systemctl("is-active", env, fails=False).returncode == 0
        else:
            folder = folder if folder and os.path.isdir(folder) else None
            ok = subprocess.run([sys.executable, TOOL] + words, env=env, cwd=folder, stdin=subprocess.DEVNULL, start_new_session=True).returncode == 0
        if not ok:
            failed.append(name)
    return failed


def stop(plan):
    for name, words, env, _ in sorted(plan, key=lambda x: x[0] in cli_idle.ENGINE_SERVERS + ("pool", "share")):  # what stands in front first
        if words is None:
            service_module().systemctl("stop", env, fails=False)
        else:
            subprocess.run([sys.executable, TOOL, "stop", name], env=env, stdin=subprocess.DEVNULL, start_new_session=True)


def programs():
    """what a switch replaces (cli_update.py)"""
    usual, second = RUSTING + "/target/release/rustingstrata", RUSTING + "/target-any/release/rustingstrata"
    return [usual, os.path.dirname(usual) + "/" + binaries_module().NOTE, second, second + ".made-of", LLAMA + "/build/bin", PLUGIN]


def set_aside():
    """[(place, its copy)]: the programs as they are now, as further names of the same files where that works"""
    def link(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)

    cli_update.remove(OLD)
    os.makedirs(OLD)
    kept = []
    for i, place in enumerate(programs()):
        copy = "%s/%d" % (OLD, i)
        if os.path.isdir(place):
            shutil.copytree(place, copy, symlinks=True, copy_function=link)
        elif os.path.isfile(place):
            link(place, copy)
        else:
            continue
        kept.append((place, copy))
    return kept


def go_back(commit, kept):
    """the code and the programs as they were before the switch; the programs that could not be put back. Only where still_there() says so"""
    code, said = cli_update.git("reset", "-q", "--keep", commit)
    if code:
        say("autoupdate: git could not go back to %s: %s" % (commit[:10], said))
    lost = []
    for place, copy in kept:
        try:
            cli_update.remove(place + ".back")
            shutil.move(copy, place + ".back")  # the programs may lie on another file system: the old one is there whole before the new one goes
            cli_update.put(place + ".back", place)
        except OSError as error:
            say("autoupdate: %s could not be put back: %s" % (place, error))
            lost.append(place)
    cli_update.git("submodule", "update", "--init", "third_party/bantam")
    return lost


def still_there(commit):
    """may the update to COMMIT still be taken back? Only while the checkout is as it left it: not after a commit, another update or a change of yours"""
    return cli_update.here() == (commit, "refs/heads/main") and not cli_update.own_changes()


@contextlib.contextmanager
def alone():
    """waits until nothing here is in use and no other update runs, and keeps other updates out meanwhile"""
    while True:
        why = cli_idle.busy()  # a request that came since the switch is let through; until then the servers run as they did
        if not why:
            lock = cli_update.only_one()
            try:
                lock.__enter__()
                break
            except SystemExit as error:
                why = str(error)
        keep(note="updated; the servers start again when unused: " + why)
        time.sleep(float(os.environ.get("BUN_ENGINE_UPDATE_LOOK") or 5))
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def restart(commit, old, kept):
    """after the switch from OLD to COMMIT: the unused servers are started again as they were; if one does not come up, the old code and programs come back"""
    with alone():
        plan = [(name,) + started_as(name, s) for name, s in cli_idle.running().items()]
        plan = [x for x in plan if x[2] is not None]  # never without its settings
        # they come back first. Not SIG_IGN: they would inherit it, and "stop" would not end them
        signals = {sig: signal.signal(sig, lambda *_: None) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:  # "pending": should this process be killed now, this says what is down. No environment: it may hold keys
            keep(restarting=True, pending=[[name, env if words is None else None] for name, words, env, _ in plan])
            stop(plan)
            failed = start(plan)
            if failed and not still_there(commit):
                raise SystemExit("autoupdate: %s did not start. The checkout has changed meanwhile, so nothing is taken back" % ", ".join(failed))
            if failed:
                stop(plan)
                lost = go_back(old, kept)
                left = start(plan)
                raise SystemExit("autoupdate: %s did not start with the new state. The old code is back%s%s" % (
                    ", ".join(failed), ", but not: %s" % ", ".join(lost) if lost else " with its programs",
                    "; NOT running: %s (bun-engine start NAME)" % ", ".join(left) if left else ""))
        finally:
            keep(restarting=False, pending=[x for x in notes().get("pending") or [] if not alive(x[0])])
            for sig, handler in signals.items():
                signal.signal(sig, handler)


def take(names, commit):
    """the update itself: built beside and switched (cli_update.py), then the servers started again"""
    old = cli_update.git("rev-parse", "HEAD")[1]
    kept = set_aside()
    try:  # the last question is asked at the moment of the switch: is the PC still unused, and still no other engine version?
        cli_update.beside(names, [], commit, stop=lambda session: cli_idle.busy(session) or new_engine(commit))
        cli_update.git("submodule", "update", "--init", "third_party/bantam")  # the launcher of llama.cpp, before anything starts with it
        if cli_update.git("diff", "--quiet", old, commit, "--", "bin", "scripts", "patches", "third_party")[0]:  # documents only: nothing to restart
            restart(commit, old, kept)
    finally:
        cli_update.remove(OLD)


def bring_back():
    """after an update that was killed while it started the servers again. A systemd service is started; a server of "start" is not, because its settings
    went with its process: "autoupdate" names it until it runs"""
    down = []
    for name, unit in notes().get("pending") or []:
        if alive(name):
            continue
        if unit:
            service_module().systemctl("start", unit, fails=False)
        else:
            down.append([name, None])
    keep(pending=down)


# ---- when

def auto():
    """asked every minute by the web page's server and by "autoupdate watch": starts the job if an update is due"""
    n, now = notes(), time.time()
    if n.get("pending") and not alive(job_name("update")):  # also if switched off meanwhile: what was stopped comes back
        try:
            with cli_update.only_one():  # not while an update is at it
                bring_back()
        except SystemExit:
            return
    if not on():
        return
    if cli_idle.running() and not cli_idle.watched():
        keep_updating()  # servers that were started by an older version, or whose watcher ended
    if alive(job_name("update")):
        return
    if now - n.get("checked", 0) < EVERY or now - n.get("updated", 0) < APART and not n.get("others"):
        return
    why = cli_idle.busy()
    if why:
        return keep(note="waits: " + why)
    commit, why = (None, n.get("note", "")) if now - n.get("updated", 0) < APART else due()
    keep(checked=now, note=why)
    if commit or n.get("others"):
        with one_at_a_time():
            start_job("autoupdate", JOBS["autoupdate"]["title"], [{"words": ["autoupdate", "run"]}])


def watch():
    """runs while a server does: sees when it is in use, and asks for an update every minute. Where "telemetry send" is on, it also asks for that when a log
    was written, so that a PC without the web page sends too. One at a time: a further one ends at once"""
    import known_good
    import telemetry
    import telemetry_send
    os.makedirs(STATE, exist_ok=True)
    with open(STATE + "/autoupdate.watch.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        sources = [__file__, cli_idle.__file__, telemetry_send.__file__]
        sender = telemetry_send.Asker([sys.executable, TOOL, "telemetry", "send", "auto"])
        stamp = [os.stat(f).st_mtime_ns for f in sources]
        used, asked, alone, job, marked = time.time(), 0, 0, None, 0.0
        while (on() or telemetry.on("send")) and alone < 4:
            found = cli_idle.running()
            alone = 0 if found or alive(job_name("update")) else alone + 1  # a restart takes a moment
            if cli_idle.open_now(found):
                used = time.time()
            cli_idle.note(used)
            if time.time() - asked >= MINUTE and (job is None or job.poll() is not None):  # beside, not in between: the looks go on
                asked, job = time.time(), subprocess.Popen([sys.executable, TOOL, "autoupdate", "auto"], stdin=subprocess.DEVNULL)
            sender.look()
            if found and time.time() - marked >= MINUTE:  # has the running version served long enough, on the card, with no fault?
                marked = time.time()
                with contextlib.suppress(Exception):
                    known_good.mark_if_healthy(list(found))
            time.sleep(min(4, MINUTE))
            if [os.stat(f).st_mtime_ns for f in sources if os.path.exists(f)] != stamp:  # updated: start again with the new code
                os.execv(sys.executable, [sys.executable, TOOL, "autoupdate", "watch"])


def bring_others(commit):
    """the PCs of "cluster pcs" to COMMIT, the checked release that this PC took, through the way of "update --pcs"; what did not work is kept per PC and shown"""
    pcs = other_pcs()
    try:
        keep(others=bool(pcs) and update_others(pcs, False, commit) and commit, checked=time.time())
    except (SystemExit, OSError, subprocess.SubprocessError) as error:
        keep(others=False)
        cli_update.record(pcs=str(error)[:300])


def run():
    """the job: one update to the newest checked release, if one is due and the PC is still free"""
    if not on():
        return say("autoupdate: off")
    keep(restarting=False)  # from a job that was killed
    why = cli_idle.busy()
    commit, said = (None, "waits: " + why) if why else due()
    if not commit and not why:
        back = recovery_commit()
        if back:
            commit, said = back, "a version that ran on this card is tried after the last failure: %s" % back[:10]
    if not commit:
        keep(note=said)
        if not why and notes().get("others"):  # a PC was busy or away the last time
            bring_others(notes()["others"])
        return say("autoupdate: " + said)
    built = [n for n, e in ENGINES.items() if e["built"]()]
    names = [n for n in built if cli_update.stageable(n)]
    try:
        take(names, commit)
    except cli_update.Stopped as stopped:
        keep(note="stopped, goes on later: %s" % stopped.why)
        raise
    except (SystemExit, OSError, subprocess.SubprocessError) as error:
        keep(failed=commit, error=str(error)[:300], note="the update to %s did not work; the old state stays (bun-engine job log update)" % commit[:10])
        cli_update.record(error="%s (%s)" % (str(error)[:300], time.strftime("%Y-%m-%d %H:%M")))
        raise
    rest = [n for n in built if n not in names]
    cli_update.record(last=cli_update.reached(commit), error=None)
    keep(updated=time.time(), failed=None, note="updated to %s%s" % (
        cli_update.reached(commit), "; not built by itself: %s (bun-engine NAME build)" % ", ".join(rest) if rest else ""))
    say("autoupdate: " + notes()["note"])
    bring_others(commit)
