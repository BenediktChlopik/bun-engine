#!/usr/bin/env python3
"""DeepSeek V4.1 Flash on two PCs with RustingStrata, started from the one without the files.

usage: bin/bun-engine cluster --deepseek [USER@]OTHER_PC [options]
       The other PC has the 214 GB on its SSD ("bin/bun-engine download deepseek" there), computes most layers and the answers. This PC
       computes the first layers with its card and RAM: as many as fit there, because it reads their weights from the other PC over the
       network. Everything goes through SSH: no port is opened, and the API is on this PC (Q4_HOST, 127.0.0.1).
       --repo DIR    this repository on the other PC, from its home folder on (bun-engine)
       --dir DIR     the model's folder on the other PC (default: models/deepseek in its repository)
       --copy DIR    a copy of the five model files on this PC, to read from instead of over the network (104 GB; not the Engram table)
       --layers N    layers for this PC: 1, 2, 8, 14 or 20 of 40 (default: what fits its RAM and card)
       --main N      this PC's card, as nvidia-smi counts        --port N   of the API (8080)
       --ctx N       window in tokens (32768)                    --dry-run  only show the commands
Both PCs: the same commit of this repository, "bin/bun-engine rusting build", wired Ethernet. This PC: sshfs, and an SSH key for the other one.
Ctrl-C stops both.
"""
import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

import rusting
from launchlib import DEEPSEEK_FILES

FIRST = DEEPSEEK_FILES[0][0]
PORT = 50052  # of the worker, on 127.0.0.1 of both PCs


def parser():
    ap = argparse.ArgumentParser(prog="bin/bun-engine cluster --deepseek", usage=__doc__, allow_abbrev=False)
    ap.add_argument("other")
    ap.add_argument("--repo", default="bun-engine")
    ap.add_argument("--dir")
    ap.add_argument("--copy")
    ap.add_argument("--layers", type=int, choices=(1, 2, 8, 14, 20))
    ap.add_argument("--main", type=int)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def commands(a):
    """(mount or None, folder of the model here, worker, ssh)"""
    there = a.dir or a.repo.rstrip("/") + "/models/deepseek"
    here = os.path.abspath(a.copy) if a.copy else rusting.STATE + "/other-pc"
    mount = None if a.copy else ["sshfs", "%s:%s" % (a.other, there), here, "-o", "ro,reconnect,kernel_cache,ServerAliveInterval=15"]
    worker = [rusting.BIN, "rpc-worker", "--backend", "cuda", "--device", "0", "--addr", "127.0.0.1:%d" % PORT, "--model", here + "/" + FIRST]
    run = ["bin/bun-engine", "rusting", "run", "--deepseek", "--port", str(a.port), "--ctx", str(a.ctx), "--", "--rpc", "127.0.0.1:%d" % PORT]
    if a.layers:
        run += ["--split", "%d,%d" % (a.layers, 40 - a.layers)]
    # the requests come through SSH with the name of this PC, which the engine there must know
    names = ["env"] + ["%s=%s" % x for x in rusting.network(os.environ.get("Q4_HOST") or "127.0.0.1").items()]
    line = " ".join(map(shlex.quote, (names if names[1:] else []) + run))
    # the folder may be given from the home folder on; bin/bun-engine wants all of it
    script = "%s cd %s && if [ -e /etc/NIXOS ] && [ -z \"$IN_NIX_SHELL\" ]; then exec nix-shell shell-rusting.nix --run %s; else exec %s; fi" % (
        "DEEPSEEK_DIR=$(cd %s && pwd) && export DEEPSEEK_DIR &&" % shlex.quote(there), shlex.quote(a.repo), shlex.quote("exec " + line), line)
    ssh = ["ssh", "-tt", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-R", "127.0.0.1:%d:127.0.0.1:%d" % (PORT, PORT),
           "-L", "%s:%d:127.0.0.1:%d" % (os.environ.get("Q4_HOST", "127.0.0.1"), a.port, a.port), a.other, script]
    return mount, here, worker, ssh


def listening(worker):
    """pass the worker's messages on; true once it waits for the other PC"""
    ready = threading.Event()

    def read():
        for line in worker.stderr:
            print("[here ] " + line.rstrip(), flush=True)
            if "listening on " in line:
                ready.set()

    threading.Thread(target=read, daemon=True).start()
    while not ready.wait(0.2):
        if worker.poll() is not None:
            return False
    return True


def tell_ready(url, ssh):
    while ssh.poll() is None:
        try:
            urllib.request.urlopen(url + "/models", timeout=5).read()
            return print("ready   : %s" % url, flush=True)
        except OSError:
            time.sleep(2)


def cluster(argv):
    a = parser().parse_args(argv)
    if a.other.startswith("-"):
        rusting.die("the other PC first, such as me@192.168.1.20")
    mount, here, worker, ssh = commands(a)
    use = rusting.picked(argparse.Namespace(main=a.main, cards=None), rusting.cards())
    env = rusting.card_env(use, dict(os.environ))
    for name, cmd in (("mount  ", mount), ("here   ", worker), ("there  ", ssh)):
        if cmd:
            print("%s : %s" % (name, " ".join(map(shlex.quote, cmd))), flush=True)
    if a.dry_run:
        return
    os.path.isfile(rusting.BIN) or rusting.die("not built yet: bin/bun-engine rusting build")
    mounted = False
    children = []
    try:
        if mount and not os.path.ismount(here):
            shutil.which("sshfs") or rusting.die("no sshfs (NixOS: nix-shell shell-rusting.nix brings it; Ubuntu: apt install sshfs)")
            os.makedirs(here, exist_ok=True)
            subprocess.run(mount).returncode == 0 or rusting.die("sshfs does not reach the folder: does \"ssh %s\" work, and is --dir right?" % a.other)
            mounted = True
        os.path.isfile(here + "/" + FIRST) or rusting.die("no %s in %s: \"bin/bun-engine download deepseek\" on the other PC, or --dir" % (FIRST, a.copy or (mount and mount[1])))
        # in a session of their own: Ctrl-C reaches this script alone, which then ends them in order
        children.append(subprocess.Popen(worker, env=env, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True))
        listening(children[0]) or rusting.die("the worker on this PC did not start")
        children.append(subprocess.Popen(ssh, stdin=subprocess.DEVNULL))
        threading.Thread(target=tell_ready, args=("http://127.0.0.1:%d/v1" % a.port, children[1]), daemon=True).start()
        while all(c.poll() is None for c in children):
            time.sleep(0.5)
        rusting.die("the worker on this PC ended" if children[0].poll() is not None else "the other PC ended the engine or the connection")
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for c in reversed(children):
            if c.poll() is None:
                c.terminate()
                try:
                    c.wait(20)
                except subprocess.TimeoutExpired:
                    c.kill()
                    c.wait()
        if mounted:
            subprocess.run([shutil.which("fusermount3") or "fusermount", "-u", here])


if __name__ == "__main__":
    cluster(sys.argv[1:])
