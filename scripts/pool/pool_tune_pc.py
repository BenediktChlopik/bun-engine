#!/usr/bin/env python3
"""The part of "bin/bun-engine cluster tune" that runs on each PC of the pool (scripts/pool/pool_tune.py starts it there, on other PCs through SSH).

  about                        what this PC has, as one line of JSON
  serve --port N --users N     Qwen4 on RustingStrata with the settings that "rusting tune" found here, for so many chats at once
  serve ... --lossy            also with those of them with which answers can differ ("cluster tune --lossy"); without: they are left out
  ... --model X --ctx N --kv X (behind the others) the model, window and window format of the cluster ("cluster tune --compare")
"""
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import rusting as R  # noqa: E402
import rusting_tune as T  # noqa: E402
from rusting_tune_tables import SO_FAR  # noqa: E402
from rusting_tune_tries import newest_patch, own_lists  # noqa: E402
from rusting_tuned import LOSSY, marks_of, without  # noqa: E402

PID = R.STATE + "/pool-tune.pid"
MARK = "pool-tune: "  # in front of the JSON, because a login on another PC may print more


def usual_card():
    """(number, name, MiB) of the card that a start takes"""
    use = R.picked(R.run_parser("run").parse_args([]), R.cards())
    return use[0] if use else (0, "", 0)


def free_mib(card):
    """MiB of a card that nobody uses, or None"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return {int(a): int(b) for a, b in (x.split(",") for x in r.stdout.splitlines() if x.strip())}.get(card)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def on_card(card):
    """[[program, MiB]] of the programs that compute on a card; [] where nvidia-smi lists none (a container, a desktop's drawing)"""
    try:
        r = subprocess.run(["nvidia-smi", "-i", str(card), "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        said = [x.rsplit(",", 1) for x in r.stdout.splitlines() if "," in x]
        return [[os.path.basename(name.strip())[:40], int(mib)] for name, mib in said]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def start_file(users, card):
    """(variables, run options) of a start file of "rusting tune" on this PC, ({}, []) without one"""
    path = T.tuned_for([card[1]]) if users == 1 else T.START_USERS
    try:
        with open(path or os.devnull) as f:
            words = shlex.split(f.read().splitlines()[2])[:-1]  # without "$@"
        at = words.index("exec")
        return dict(w.split("=", 1) for w in words[:at]), words[words.index("run", at) + 1:]
    except (OSError, IndexError, ValueError):
        return {}, []


def settings(users, card, lossy=False):
    """(variables, run options as {args, set, extra}) for so many chats at once; lossy: with the settings with which answers can differ"""
    env, words = start_file(users, card)
    if users > 1 and not words:  # "rusting tune --quick" does not look for them: those for one chat, without what only one can use
        env, words = start_file(1, card)
    if not lossy:
        words = without(words, env.pop(LOSSY, "").split("; "))
    config = T.start_config(words)[1]
    if users > 1:
        config = T.for_several(config, users)
        config["args"].pop("--tail-skip", None)  # the engine does not take it with --parallel
    return env, config


def about():
    card = usual_card()
    file = T.tuned_for([card[1]])
    seen, text = None, ""
    if file:
        with open(file) as f:
            text = f.read()
        seen = re.search(r"\(patches up to (\d+)\)", text)
    out = {"card": card[1], "index": card[0], "mib": card[2], "free": free_mib(card[0]), "on_card": on_card(card[0]), "ram": round(R.ram_gib(), 1), "built": os.path.isfile(R.BIN), "model": os.path.isfile(R.model()),
           "tuned": bool(file), "patches": int(seen[1]) if seen else 0, "newest": newest_patch(), "settings": T.command(settings(1, card)[1]),
           "lossy": "(--lossy)" in text and SO_FAR not in text,  # a run that was cut goes on
           "differs": marks_of(file)}
    print(MARK + json.dumps(out), flush=True)


def before_me():
    """ends the server of the try before, if it is still there: its memory on the card is needed"""
    try:
        with open(PID) as f:
            pid, start = f.read().split()
    except (OSError, ValueError):
        return
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):
        until = time.time() + wait
        if started(pid) == start:
            os.kill(int(pid), sig)
        while started(pid) == start and time.time() < until:
            time.sleep(0.2)


def started(pid):
    """when a process started, by the kernel's clock: with its number this names it for good"""
    try:
        with open("/proc/%s/stat" % pid) as f:
            words = f.read().rsplit(") ", 1)[1].split()
        return None if words[0] == "Z" else words[19]
    except (OSError, IndexError):
        return None


def serve(port, users, lossy=False, options=()):
    before_me()
    os.makedirs(R.STATE, exist_ok=True)
    with open(PID, "w") as f:
        f.write("%d %s" % (os.getpid(), started(os.getpid())))  # the engine keeps this number: every step from here on is an exec
    more, config = settings(users, usual_card(), lossy)
    cmd = T.LAUNCH + T.command(config, port)
    cut = cmd.index("--") if "--" in cmd else len(cmd)  # behind "--" the engine reads: these are for "rusting run"
    cmd[cut:cut] = options
    print("start   : %s" % shlex.join(cmd), flush=True)
    os.execvpe(cmd[0], cmd, dict(own_lists(), RUSTING_INSTANCE="tune", **more))


def main(argv):
    lossy, argv = "--lossy" in argv, [x for x in argv if x != "--lossy"]
    options = []
    while len(argv) > 2 and argv[-2] in ("--model", "--ctx", "--kv"):
        options, argv = argv[-2:] + options, argv[:-2]
    if "--model" in options:
        R.use_model(options[options.index("--model") + 1])  # "about" then says whether this file is here
    if argv == ["about"]:
        about()
    elif len(argv) == 5 and argv[0] == "serve" and argv[1::2] == ["--port", "--users"] and argv[2].isdigit() and argv[4].isdigit():
        serve(int(argv[2]), int(argv[4]), lossy, options)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
