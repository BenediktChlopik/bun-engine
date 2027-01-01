"""A game always wins: "cluster --rusting" and the PCs that are not helpers.

The PC with the model files runs the engine; guard() runs there beside it and kills the engine the moment somebody needs the card. While that PC is
busy or off, local_round() lets this PC run the engine with the helpers, from its own copy of the model files."""
import argparse
import os
import signal
import subprocess
import sys
import threading
import time


def ours_on_card():
    """processes of a cluster engine or worker on this PC: never counted as the program that needs the card"""
    found = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                words = f.read().decode(errors="replace").split("\0")
        except OSError:
            continue
        if os.path.basename(words[0]) == "rustingstrata" and ("rpc-worker" in words or "--rpc" in words):
            found.add(int(pid))
    return found


def end_now():
    """SIGKILL: the video memory is free at once. Nothing is lost that a new start does not bring back"""
    for pid in ours_on_card():
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def eyes(card):
    """share's watch that does not count the cluster's own engine"""
    import share
    return share.Watch(argparse.Namespace(gpu=card, game=[], ignore=["rustingstrata"], load=15, every=3), ours_on_card)


def guard(card, busy_code):
    """runs beside the engine until a game, "share play" or "share pause": kills the engine, says why, ends with BUSY_CODE"""
    w = eyes(card)
    while True:
        w.look()
        if w.why:
            end_now()
            print("busy: %s" % w.why, flush=True)
            for _ in range(10):  # an engine that was just starting
                time.sleep(0.3)
                end_now()
            sys.exit(busy_code)
        time.sleep(0.5)


def listen_guard(cmd, pc, busy):
    """starts guard() on PC through CMD; what it says goes into BUSY[PC]"""
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)

    def read():
        for line in child.stdout:
            at = line.find("busy: ")
            if at >= 0:
                busy[pc] = line[at + 6:].strip()
    threading.Thread(target=read, daemon=True).start()
    return child


def watch_other(c, a, busy):
    """guard() on A.other, beside the engine there"""
    x = c.helper(a, a.other)
    cmd = c.ssh(x, c.there(x, "python3 scripts/launchers/rusting_cluster.py --guard"), False)
    return listen_guard([cmd[0], "-tt", *cmd[1:]], a.other, busy)  # -tt: it ends there when this connection does


def taken_over(c, a, away, busy, here):
    """after the engine ended: True if it was a game on this PC or on A.other, or A.other is off. The next start is without that PC"""
    if here and here.why:
        return True
    why = busy.get(a.other) or c.look_at(a, a.other)
    if why:
        away[a.other] = why
        print("game    : %s on %s: this PC takes over" % (why, a.other), flush=True)
    return bool(why)


def local_round(c, a, use, away, told, here):
    """C: rusting_cluster. This PC runs the engine with the helpers that are free, without A.other. True: start again (a PC left or came back)"""
    b = argparse.Namespace(**vars(a))
    b.helper = [x for x in a.helper if x not in away]
    b.mark = {c.MARK: os.urandom(8).hex()}
    others = [c.helper(b, pc) for pc in b.helper]
    folder = os.path.abspath(b.copy) if b.copy else None
    c.rusting.use_model(b.model)
    theirs = [c.ask(x) for x in others]
    name = os.path.basename(c.rusting.model())
    model = "%s/%s" % (folder, name) if folder else c.rusting.model()
    os.path.isfile(model) or c.rusting.die("no file %s on this PC: without %s the cluster needs its own copy of the model" % (model, b.other))
    cards = [t.get("card", "") for t in theirs] + [use[0][1]]
    least = lambda *x: min((v for v in x if v), default=0)
    own = use[0][2]
    size, ram = least(own, *(t.get("mib") for t in theirs)), least(c.rusting.ram_gib(), *(t.get("ram") for t in theirs))
    users = b.users or 1  # as many chats as with that PC; this PC keeps them in its RAM
    flags, switches = c.rusting.rpc_settings(b.ctx * users, size, ram, b.chunk, cards, own)
    flags = [(f, b.kv if f == "--kv" and b.kv else v) for f, v in flags] + ([("--kv", b.kv)] if b.kv and "--kv" not in dict(flags) else [])
    window = [x for flag, value in flags if flag != "--chunk" for x in (flag, value)]
    helpers = []
    for i, (x, t) in enumerate(zip(others, theirs)):
        set_there = dict(c.rusting.rpc_settings(b.ctx * users, size, ram, b.chunk, [t.get("card", "")], t.get("mib", 0))[1], **c.kernel_env(flags, x.other), **b.mark)
        helpers.append(c.helper_tunnel(b, x, i, ["env", *("%s=%s" % (k, os.environ.get(k, v)) for k, v in set_there.items()),
                                                 "python3", "scripts/launchers/rusting_cluster.py", "--worker", t.get("model") or "<its model file>", *window]))
    run = [c.rusting.ROOT + "/bin/bun-engine", "rusting", "run", "--port", str(b.port), "--ctx", str(b.ctx), "--chunk", str(b.chunk), "--main", str(use[0][0])]
    run += ["--rpc", ",".join("127.0.0.1:%d" % (c.PORT + 1 + i) for i in range(len(helpers)))] if helpers else []
    run += ["--kv", dict(flags)["--kv"]] if "--kv" in dict(flags) else []
    run += ["--parallel", str(users)] if users > 1 else []
    run += ["--model", b.model] if b.model else []
    run += b.more
    env = dict(os.environ, **{k: v for k, v in switches.items() if k not in os.environ})
    env.update({"RUSTING_MODEL": model} if folder else {})
    print("without : %s: this PC runs the engine, with %s" % (b.other, ", ".join(b.helper) or "no helper"), flush=True)
    children, busy, engine = [], {}, None
    try:
        for pc, cmd in helpers:
            children.append(subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True))
            if not c.listening(children[-1], children[-1].stdout, pc, busy):
                time.sleep(1)
                if pc in busy or children[-1].poll() == c.BUSY:
                    away[pc] = busy.get(pc, "a game")
                    return True
                c.rusting.die("the worker on %s did not start" % pc)
        engine = subprocess.Popen(run, env=env, start_new_session=True)
        children.append(engine)
        threading.Thread(target=c.tell_ready, args=("http://127.0.0.1:%d/v1" % b.port, engine), daemon=True).start()
        if c.watched(a, away, children, busy, here):
            return True
        time.sleep(2)  # the helper's word may come after the engine failed
        for child, (pc, _) in zip(children, helpers):
            if pc in busy or child.poll() == c.BUSY:
                away[pc] = busy.get(pc, "a game")
                print("game    : %s on %s: it is left out until it is over" % (away[pc], pc), flush=True)
                return True
        c.rusting.die("the engine on this PC or a worker ended")
    except KeyboardInterrupt:
        print("stopping", flush=True)
        return False
    finally:
        was = [(s, signal.signal(s, lambda *_: told.append(1))) for s in (signal.SIGINT, signal.SIGTERM)]
        if here and here.why:
            end_now()
        c.rusting_stream.stop(children[::-1])
        end_now()
        line = "python3 scripts/launchers/rusting_cluster.py --end-run " + b.mark[c.MARK]
        c.end_there([(pc, c.ssh(c.helper(b, pc), c.there(c.helper(b, pc), line), False)) for pc, _ in helpers])
        for s, handler in was:
            signal.signal(s, handler)
