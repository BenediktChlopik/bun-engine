#!/usr/bin/env python3
"""bin/bun-engine share run | status | pause [MINUTES] | resume | play COMMAND | unit       this PC's graphics card for the pool of another PC,
as long as nobody here needs it. Linux, NVIDIA.

  run      loads the model while the card is free and gives the card back as soon as a game (or another program) wants it: the model is ended, its
           video memory, RAM and CPU threads are free again. When the game is over the model comes back by itself.
           In the background: bin/bun-engine start share. Options:
             --engine E     rusting (default: Qwen4; Muse with "-- --muse"), strata (Qwen4) or muse (Muse on llama.cpp);  the engine's own options
                            go behind "--"
             --gpu N        the card as nvidia-smi counts (default: the one with the most memory)
             --port N       8100. The address of this PC in the network goes into Q4_HOST, and then a key is needed (bin/bun-engine users add NAME)
             --after MIN    so many minutes without a game before the model is loaded again (2)
             --grace S      a running answer may take so many seconds to finish when a game starts (5); after that the other PC goes on with it
             --load PCT     another program needs the card if it uses this share of its full speed (15)
             --game NAME    this program always counts as a game (can be given several times);  --ignore NAME: this one never does
             --dry-run      shows the command and what uses the card now, starts nothing
  status   what the card does, and why
  pause    keep the card free, for MINUTES or until "resume"
  play     free the card first, then start COMMAND: as launch options of a game in Steam: /PATH/TO/bun-engine/bin/bun-engine share play %command%
  unit     prints a systemd user service that starts "run" at login

What counts as "needed": a game started by Steam, Lutris or umu (Heroic, Bottles) from its first second; a program with 1.5 GB of video memory; a program
that uses --load of the card, slowed-down clock included, so that a desktop on an idling card does not count. The desktop itself never does.
"""
import argparse
import ctypes
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports as standard  # noqa: E402  every standard port, in one place (scripts/tools/ports.py); "ports" is a name of its own here
import dual   # noqa: E402
import pools  # noqa: E402
import users  # noqa: E402

DIR = os.environ.get("SHARE_DIR") or ROOT + "/runs/share"
DESKTOP = {"xorg", "xwayland", "gnome-shell", "mutter", "kwin_x11", "kwin_wayland", "plasmashell", "sway", "hyprland", "niri", "river", "cosmic-comp", "picom", "weston",
           "xfwm4", "cinnamon", "marco", "budgie-wm", "steam", "steamwebhelper"}
BIG = 1500  # MiB of video memory with which a program counts as a game before it draws anything
# programs that may hold as much without being one; they count by their load only
BROWSERS = ("firefox", "chrome", "chromium", "brave", "vivaldi", "opera", "electron", "discord", "code", "spotify", "obs", "thunderbird")
LAUNCHERS = ("lutris-wrapper", "umu-run")
ENGINES = {"strata": "qwen", "rusting": "qwen", "muse": "muse"}


def say(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def nvidia(*args):
    """the lines nvidia-smi prints, or None"""
    try:
        r = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.splitlines() if r.returncode == 0 else None


def on_card(card):
    """[(process, % of the card's cores, MiB, name)] of every program on the card, or None if nvidia-smi does not say"""
    lines, head, found = nvidia("pmon", "-i", str(card), "-c", "1", "-s", "um"), None, []
    for line in lines or []:
        words = line.lstrip("# ").split()
        if line.startswith("#"):
            head = head or (words if "pid" in words else None)  # the columns differ between drivers
        elif head and len(words) >= len(head) and words[head.index("pid")].isdigit():
            of = lambda k: int(words[head.index(k)]) if k in head and words[head.index(k)].isdigit() else 0
            found.append((int(words[head.index("pid")]), of("sm"), of("fb"), " ".join(words[len(head) - 1:])))
    return found if head else None


def speed(card):
    """the clock now as a part of the highest: 20 % of a card that idles at 210 MHz is next to nothing"""
    try:
        now, most = (float(x) for x in nvidia("-i", str(card), "--query-gpu=clocks.sm,clocks.max.sm", "--format=csv,noheader,nounits")[0].split(","))
        return min(1, now / most)
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return 1


def best_card():
    try:
        return max((int(m), -int(i)) for i, m in (x.split(",") for x in nvidia("--query-gpu=index,memory.total", "--format=csv,noheader,nounits")))[1] * -1
    except (TypeError, ValueError):
        raise SystemExit("share: nvidia-smi does not answer: is the NVIDIA driver installed?")


def words_of(pid):
    try:
        with open("/proc/%s/cmdline" % pid, "rb") as f:
            return f.read().decode(errors="replace").rstrip("\0").split("\0")
    except OSError:
        return []


def last(word):
    return re.split(r"[/\\]", word)[-1].lower()


def game(names):
    """a game that runs, by the way it was started: long before it draws anything. None: there is none"""
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        words = words_of(pid)
        if "SteamLaunch" in words[:4] and (app := next((w for w in words if w.startswith("AppId=")), None)):
            return "a Steam game (%s)" % app
        for w in words[:3]:  # an interpreter may come first
            if last(w).split(":")[0] in LAUNCHERS or last(w) in names:
                return last(w).split(":")[0]
    return None


def holds():
    """a file per "pause" and per game started with "play"; the text of one that still counts, or None"""
    for name in os.listdir(DIR + "/hold") if os.path.isdir(DIR + "/hold") else []:
        file = "%s/hold/%s" % (DIR, name)
        try:
            with open(file) as f:
                h = json.load(f)
            if "pid" in h:
                live = (pools.proc_stat(h["pid"]) or [None] * 20)[19] == h["start"]
            else:
                live = h.get("until") is None or time.time() < h["until"]
        except (OSError, ValueError, KeyError):
            continue
        if live:
            return h["text"]
        os.unlink(file)
    return None


def hold(name, **h):
    os.makedirs(DIR + "/hold", exist_ok=True)
    with open("%s/hold/.%s" % (DIR, name), "w") as f:
        json.dump(h, f)
    os.replace("%s/hold/.%s" % (DIR, name), "%s/hold/%s" % (DIR, name))


def is_store(pid):
    """kv_store.py (#122): the chats it keeps are on the card only while nobody else wants it, and it goes on from RAM"""
    return any(last(w) == "kv_store.py" for w in words_of(pid)[:4])


def claimed():
    """for such a store beside a "share" on this PC: that one loads or runs its model, so the card is its own"""
    s = current()
    return "\"share\"" if s and s["pid"] != os.getpid() and s.get("card") in ("loading", "ready") else None


def store_leaves(card, seconds=15):
    """before a model is loaded: the store has given its video memory back, or the model would be planned for a full card"""
    end = time.time() + seconds
    while time.time() < end and any(mib >= 300 and is_store(pid) for pid, _, mib, _ in on_card(card) or []):
        time.sleep(.3)


class Watch(threading.Thread):
    """looks who else needs the card; .why: None or what for"""

    def __init__(self, o, ours):
        super().__init__(daemon=True)
        self.o, self.ours, self.why, self.hot, self.looked, self.blind = o, ours, None, {}, 0, False

    def programs(self):
        """name of a program that needs the card by its load or its memory"""
        now, seen = time.time(), on_card(self.o.gpu)
        if seen is None:
            if not self.blind:
                self.blind = True
                say("nvidia-smi does not list the programs on card %d: only games of Steam, Lutris and umu, --game, \"share play\" and \"share pause\" free it" % self.o.gpu)
            return None
        mine, clock = self.ours(), None
        for pid, cores, memory, name in seen:
            name = last(name) or "?"
            if pid in mine or name in DESKTOP or name in self.o.ignore or is_store(pid):
                continue
            light = any(b in name for b in BROWSERS)
            if cores >= self.o.load and clock is None:
                clock = speed(self.o.gpu)
            before, times, _ = self.hot.get(pid, (0, 0, None))
            if cores >= self.o.load and cores * clock >= self.o.load:
                times += 1
            elif memory >= BIG and not light:
                times = 2
            elif now - before > (600 if memory >= 300 and not light else 30):  # a game in its menu, or paused
                self.hot.pop(pid, None)
                continue
            else:
                self.hot[pid] = (before, times, name)
                continue
            self.hot[pid] = (now, times, name)
        here = {pid for pid, *_ in seen}
        self.hot = {p: h for p, h in self.hot.items() if p in here}
        return next((name for _, times, name in self.hot.values() if times >= 2), None)  # twice in a row: no short peak

    def look(self):
        why = holds() or claimed() or game(self.o.game)
        if not why and time.time() - self.looked >= (10 if self.why else self.o.every):  # asking the driver costs a game a little, so rarely then
            why = self.programs()
            self.looked = time.time()
        elif not why and self.why and any(times >= 2 for _, times, _ in self.hot.values()):
            return  # known from the last look
        self.why = why

    def run(self):
        while True:
            try:
                self.look()
            except Exception as e:  # must not end: the card would never be freed again
                say("watch: %s: %s" % (type(e).__name__, e))
            time.sleep(3 if self.why else 1)


def options(argv):
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(prog="bin/bun-engine share run", add_help=False, allow_abbrev=False)
    ap.add_argument("--engine", choices=sorted(ENGINES), default=pools.STANDARD)
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--port", type=int, default=standard.SHARE)
    ap.add_argument("--after", type=float, default=2)
    ap.add_argument("--grace", type=float, default=5)
    ap.add_argument("--load", type=float, default=15)
    ap.add_argument("--every", type=float, default=3, help=argparse.SUPPRESS)
    for k in ("--game", "--ignore"):
        ap.add_argument(k, action="append", default=[], type=str.lower)
    ap.add_argument("--dry-run", action="store_true")
    o = ap.parse_args(argv[:cut])
    o.args = argv[cut + 1:]
    if o.gpu is None:
        o.gpu = best_card()
    return o


def with_us():
    """in the new engine: it gets SIGTERM if this script is killed, or it would keep the card with nobody to watch"""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def write(state):
    os.makedirs(DIR, exist_ok=True)
    with open(DIR + "/state.json.tmp", "w") as f:
        json.dump(state, f)
    os.replace(DIR + "/state.json.tmp", DIR + "/state.json")


def current():
    """what a running "share run" says, or None"""
    try:
        with open(DIR + "/state.json") as f:
            s = json.load(f)
        return s if (pools.proc_stat(s["pid"]) or [None] * 20)[19] == s["start"] else None
    except (OSError, ValueError, KeyError):
        return None


def card_now(o):
    """--dry-run: what is on the card, and whether the model would be loaded"""
    for pid, cores, memory, program in on_card(o.gpu) or []:
        say("on card %d: %-20s process %d, %d %% of the cores, %d MiB" % (o.gpu, program, pid, cores, memory))
    watch = Watch(o, set)
    watch.programs()
    time.sleep(min(3, o.every))
    return say("the card is %s" % ("needed by " + why if (why := holds() or game(o.game) or watch.programs()) else "free: the model would be loaded"))


def tell_address(host, port, name, open_door):
    say("address: http://%s:%d   on the PC with the pool: bin/bun-engine cluster remote %s http://%s:%d%s" % (host, port, name, host, port, "" if open_door else " --key KEY"))
    if host in ("127.0.0.1", "localhost", "::1"):
        say("note: only this PC can reach it. For the network: Q4_HOST=THIS-PC'S-ADDRESS bin/bun-engine start share")


def run(argv):
    os.environ.setdefault("STRATA_SHELF_END", "0")  # with --shelf: a game does not wait until the last words are on the SSD
    o = options(argv)
    name, host = "muse" if "--muse" in o.args else ENGINES[o.engine], os.environ.get("Q4_HOST") or "127.0.0.1"
    model = {"engine": o.engine, "gpus": [o.gpu], **({"args": o.args} if o.args else {})}
    (job,), warnings = pools.plan({"pools": {name: model}}, *pools.this_pc())
    pools.show([job], warnings)
    if o.dry_run:
        return card_now(o)
    open_door = not users.load_keys()
    if open_door and host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("share: make a key before you open this to the network: bin/bun-engine users add main-pc")
    if current():
        raise SystemExit("share: it runs already (bin/bun-engine share status)")
    card, proc, alive, ports, at_work = "waiting", None, {name: False}, {name: 0}, {}
    door = pools.gate((host, o.port), ports, alive, open_door, only=name, running=at_work, about=lambda: {"card": card, "slots": job["chats"]})
    threading.Thread(target=door.serve_forever, daemon=True).start()

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)

    def now(state, text):
        nonlocal card
        card = state
        write({"pid": os.getpid(), "start": pools.proc_stat(os.getpid())[19], "card": card, "text": text, "since": time.time(), "gpu": o.gpu, "engine": o.engine})
        say("card %d: %s" % (o.gpu, text))

    watch = Watch(o, lambda: {int(p) for p in pools.group(proc.pid)} if proc else set())
    watch.look()
    watch.start()
    tell_address(host, o.port, name, open_door)
    free_from, failed = 0, 0  # when the card may be used again
    now("waiting", "looking whether it is free")
    try:
        while True:
            why = watch.why
            if why and card != "busy":
                alive[name] = False  # no new requests
                began = time.time()
                if proc:
                    now("freeing", "%s wants it" % why)
                    while at_work.get(name) and time.time() - began < o.grace and proc.poll() is None:
                        time.sleep(.1)
                    pools.end([proc], 3)
                    proc = None
                now("busy", "free for %s%s" % (why, "" if card == "waiting" else ", after %.1f s" % (time.time() - began)))
            elif not why and card == "busy":
                free_from = time.time() + 60 * o.after
                now("waiting", "nobody needs it any more; the model comes back in %g minutes" % o.after)
            elif not why and card == "waiting" and time.time() >= free_from:
                now("loading", "free, loading %s (%s)" % (name, o.engine))  # said first: a store on this PC leaves the card for it
                store_leaves(o.gpu)
                ports[name] = users.free_port()
                env = dict(os.environ, **{k: v.replace("{port}", str(ports[name])) for k, v in job["env"].items()})
                proc = subprocess.Popen(["taskset", "-c", job["cpus"]] + [a.replace("{port}", str(ports[name])) for a in job["cmd"]], env=env, start_new_session=True, preexec_fn=with_us)
            elif card == "loading" and dual.healthy(ports[name]):
                failed, alive[name] = 0, True
                now("ready", "%s answers" % name)
            if proc and proc.poll() is not None:
                alive[name] = False
                pools.end([proc], 3)
                failed, code, proc = failed + 1, proc.returncode, None
                wait = min(1800, 30 * 2 ** failed)
                free_from = time.time() + wait
                now("waiting", "the engine ended (exit code %s), see above; once more in %d s" % (code, wait))
            time.sleep(.2)
    except KeyboardInterrupt:
        say("ending")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if proc:
            pools.end([proc], 5)
        if os.path.exists(DIR + "/state.json"):
            os.unlink(DIR + "/state.json")


def status():
    s = current()
    if not s:
        print("share does not run (bin/bun-engine start share)")
    else:
        print("card %d : %s, for %d min (%s)" % (s["gpu"], s["text"], (time.time() - s["since"]) / 60, s["engine"]))
    if h := holds():
        print("held   : %s" % h)


def play(cmd):
    """must start the game whatever happens"""
    if not cmd:
        raise SystemExit("share play COMMAND")
    try:
        if current():
            pid = os.getpid()  # stays the same: this process becomes the game
            hold("play-%d" % pid, pid=pid, start=pools.proc_stat(pid)[19], text=last(cmd[0]))
            until = time.time() + 20
            while time.time() < until and (s := current()) and s["card"] != "busy":
                time.sleep(.1)
    except Exception as e:
        print("share: %s" % e, file=sys.stderr)
    os.execvp(cmd[0], cmd)


UNIT = """[Unit]
Description=bun-engine: the graphics card for the pool of another PC while nobody plays

[Service]
Environment=Q4_HOST=%s
Environment=PATH=%s
ExecStart=%s/bin/bun-engine share run%s
Restart=on-failure
RestartSec=30
TimeoutStopSec=30

[Install]
WantedBy=default.target
"""


def main():
    verb, args = (sys.argv[1:] or [""])[0], sys.argv[2:]
    if verb == "run":
        run(args)
    elif verb == "status":
        status()
    elif verb == "pause" and (not args or len(args) == 1 and args[0].isdigit()):
        hold("pause", until=time.time() + 60 * int(args[0]) if args else None, text="pause")
        print("the card stays free %s" % ("for %s minutes" % args[0] if args else "until: bin/bun-engine share resume"))
    elif verb == "resume":
        if os.path.exists(DIR + "/hold/pause"):
            os.unlink(DIR + "/hold/pause")
        print("the card is shared again, unless a game needs it")
    elif verb == "play":
        play(args)
    elif verb == "unit":
        print(UNIT % (os.environ.get("Q4_HOST") or "127.0.0.1", os.environ["PATH"], ROOT, " " + shlex.join(args) if args else ""), end="")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
