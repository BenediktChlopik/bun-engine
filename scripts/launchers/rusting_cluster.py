#!/usr/bin/env python3
"""One model on two PCs with RustingStrata, started from the PC without the model files.

usage: bin/bun-engine cluster --rusting [USER@]OTHER_PC [options]       Qwen4 (the file of "rusting run"; --model NAME: another one)
       bin/bun-engine cluster --deepseek [USER@]OTHER_PC [options]      DeepSeek V4.1 Flash ("bin/bun-engine download deepseek" there)
       The other PC has the model on its SSD, computes the last layers and the answers. This PC computes the first layers with its card
       and RAM, and reads their weights from the other PC over the network, once. Everything goes through SSH: no port is opened, and
       the API is on this PC (Q4_HOST, 127.0.0.1).
       --repo DIR    this repository on the other PC, from its home folder on (bun-engine)
       --dir DIR     the model's folder on the other PC (default: where its "rusting run" finds the model; DeepSeek: models/deepseek)
       --copy DIR    a copy of the model files on this PC, to read from instead of over the network (Qwen4: both files, 27 or 28 GB: the
                     engine opens the one with the n-gram table too; DeepSeek: the five model files, 104 GB, without the Engram table)
       --main N      this PC's card, as nvidia-smi counts        --port N   of the API (8080)
       --ctx N       window of a chat in tokens (Qwen4 262144, DeepSeek 32768)   --dry-run  only show the commands, ask the other PC nothing
       -- OPTIONS    after all of these: more options for "rusting run" on the other PC, such as --set NAME=VALUE
     Qwen4:
       --model NAME  another file than UD-IQ3_XXS, as "rusting run --model" takes it: a quant of Unsloth, or "abliterated" (Qwen4 that
                     refuses less, by SC117: a GSQ-RCO IQ3_XXS file of 15.5 GB, which leaves both PCs more RAM)
       --download    fetch that file on the other PC first if it is not there ("bin/bun-engine download NAME" through SSH; it asks before,
                     --yes: it does not). The files go to the other PC's disk, none to this one's. Not with --dir
       --users N     chats at once (2), each with the whole window. While two or more write, both PCs compute all the time: one works
                     on the step of some chats, the other on the step of the rest. A chat that writes alone goes through one PC after
                     the other, without drafts; with --users 1 it drafts (MTP)
       --split A,B   layers for this PC and for the other one, in percent (default: by the speed of the two cards)
       --chunk N     tokens of a prompt that a PC reads at once (512). While one PC reads a piece, the other reads the next one
       --kv X        how both PCs store the window: q4, q8 or f16 (default: as "rusting run" does for the smaller of the two cards and
                     RAMs: q4 in RAM on 6 GB with less than 24 GB of RAM). Each PC stores only the window of its own layers
       --endless     a chat may grow longer than its window: at three quarters each attention layer keeps what was looked at most, on both PCs
                     beside the chat (patch 47, docs/long-chats.md; never run)
     DeepSeek:
       --layers N    layers for this PC: 1, 2, 8, 14 or 20 of 40 (default: what fits its RAM and card)
Both PCs: the same commit of this repository, "bin/bun-engine rusting build", wired Ethernet. This PC: sshfs, and an SSH key for the
other one (check: "ssh OTHER_PC true" asks for nothing). Ctrl-C stops both. If one PC or the network fails, everything stops: start again.
Never run on two real PCs.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports as standard  # every standard port, in one place (scripts/tools/ports.py); "ports" is a name of its own here

import binaries
import qwen4_files
import rusting
from launchlib import DEEPSEEK_FILES, gpu_speed

PORT = standard.WORKER  # of the worker, on 127.0.0.1 of both PCs
NIX = "if [ -e /etc/NIXOS ] && [ -z \"$IN_NIX_SHELL\" ]; then exec nix-shell shell-rusting.nix --run %s; else %s; fi"


def parser(deepseek):
    ap = argparse.ArgumentParser(prog="bin/bun-engine cluster --" + ("deepseek" if deepseek else "rusting"), usage=__doc__, allow_abbrev=False)
    ap.add_argument("other")
    ap.add_argument("--repo", default="bun-engine")
    ap.add_argument("--dir")
    ap.add_argument("--copy")
    ap.add_argument("--main", type=int)
    ap.add_argument("--port", type=int, default=standard.ENGINE)
    ap.add_argument("--ctx", type=int, default=32768 if deepseek else 262144)
    ap.add_argument("--dry-run", action="store_true")
    if deepseek:
        ap.add_argument("--layers", type=int, choices=(1, 2, 8, 14, 20))
    else:
        ap.add_argument("--users", type=int, default=2)
        ap.add_argument("--model")
        ap.add_argument("--download", action="store_true")
        ap.add_argument("--yes", action="store_true")
        ap.add_argument("--kv", choices=("q4", "q8", "f16"))
        ap.add_argument("--split")
        ap.add_argument("--endless", action="store_true")
        ap.add_argument("--chunk", type=int, default=rusting.RPC_CHUNK)
    return ap


def there(a, line):
    """the shell command for the other PC: LINE in its repository, inside nix-shell on NixOS"""
    return "cd %s && " % shlex.quote(a.repo) + NIX % (shlex.quote(line), line)


def started(run):
    """the line that starts the engine on the other PC. The requests come through SSH with the name of this PC, which the engine there must know (#46)"""
    names = ["%s=%s" % x for x in rusting.network(os.environ.get("Q4_HOST") or "127.0.0.1").items()]
    return "exec " + " ".join(map(shlex.quote, (["env"] + names if names else []) + run))


def ssh(a, script, forward):
    ports = ["-R", "127.0.0.1:%d:127.0.0.1:%d" % (PORT, PORT), "-L", "%s:%d:127.0.0.1:%d" % (os.environ.get("Q4_HOST") or "127.0.0.1", a.port, a.port)]
    return ["ssh", *(["-tt", "-o", "ExitOnForwardFailure=yes", *ports] if forward else ["-o", "BatchMode=yes"]), "-o", "ServerAliveInterval=15", a.other, script]


def ask(a):
    """what the other PC says about itself: {"commit", "model", "card": its name, "mib": of its memory, "ram": GiB}"""
    line = ("echo commit=$(git rev-parse HEAD); echo model=$(bin/bun-engine rusting model%s); " % (" " + shlex.quote(a.model) if getattr(a, "model", None) else "") +
            "echo card=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -n 1); "
            "python3 scripts/binaries.py here rusting 2>/dev/null; "
            "echo ram=${RUSTING_RAM_KB:-$(grep MemTotal /proc/meminfo | tr -dc 0-9)}")
    try:
        r = subprocess.run(ssh(a, there(a, line), False), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        rusting.die("the other PC did not answer within 10 minutes")
    said = dict(x.strip().split("=", 1) for x in r.stdout.splitlines() if "=" in x)
    if r.returncode or not said.get("model"):
        rusting.die("the other PC does not answer as expected: does \"ssh %s true\" ask for nothing, and is this repository in %s there (--repo)?" % (a.other, a.repo))
    name, _, mib = said.get("card", "").rpartition(", ")
    said.update(card=name, mib=int(mib) if mib.strip().isdigit() else 0, ram=int(said["ram"]) / 2**20 if said.get("ram", "").isdigit() else 0)
    return said


def mounting(a, folder, here):
    # follow_symlinks: the n-gram table is often a link to a file in another folder (Bantam's layout for every UD quant), and the engine opens it
    return None if a.copy else ["sshfs", "%s:%s" % (a.other, folder), here, "-o", "ro,reconnect,kernel_cache,follow_symlinks,ServerAliveInterval=15"]


def fetch_there(a):
    """--download: the model's files go to the other PC, which keeps them; nothing of them is stored on this one"""
    name = a.model or qwen4_files.asked_as(os.environ.get("QUANT_NAME", "UD-IQ3_XXS"))
    line = "bin/bun-engine download " + shlex.quote(name)
    if a.dir:
        rusting.die("--download puts the model where the other PC's \"rusting run\" looks for it: not together with --dir")
    print("download: on %s, in its folder %s: %s" % (a.other, a.repo, line), flush=True)
    if a.dry_run:
        return
    if not a.yes:
        sys.stdin.isatty() or rusting.die("--download asks before it fetches up to 28 GB; without a terminal add --yes")
        if input("          fetch it there, if it is not there yet? [y/N] ").strip().lower() not in ("y", "yes"):
            rusting.die("nothing fetched")
    if subprocess.call(ssh(a, there(a, line), False), stdin=subprocess.DEVNULL):
        rusting.die("the download on the other PC failed (above): nothing was started")


def qwen(a, use):
    """the plan for Qwen4: {"mount", "here", "file", "worker", "env", "ssh"}"""
    if a.users < 1 or a.chunk < 64:
        rusting.die("--users is 1 or more, --chunk 64 or more")
    here = os.path.abspath(a.copy) if a.copy else rusting.STATE + "/other-pc"
    rusting.use_model(a.model)
    if a.download:
        fetch_there(a)
    said = {} if a.dry_run else ask(a)
    if said.get("commit") and said["commit"] != commit():
        print("warning : the other PC has another commit of this repository (%s, here %s): \"git pull\" and \"rusting build\" on both" % (said["commit"][:7], commit()[:7]), flush=True)
    if said.get("build"):  # the engine is compiled on one of the two
        binaries.two("%s:%s" % (a.other, a.repo), binaries.answer("build=" + said["build"]))
    name = os.path.basename(said.get("model") or rusting.model())
    folder = a.dir or (os.path.dirname(said["model"]) if said.get("model") else "<its model folder>")
    split = a.split
    if not split and use and said.get("card"):  # by the speed of the two cards: with several chats each PC then needs about as long for its layers
        mine, its = gpu_speed(use[0][1]), gpu_speed(said["card"])
        if mine and its:
            split = "%d,%d" % (round(100 * mine / (mine + its)), 100 - round(100 * mine / (mine + its)))
            print("layers  : %s %% here (%s), the rest there (%s); --split A,B sets it" % (split.split(",")[0], use[0][1], said["card"]), flush=True)
    # both engines need the same --kv: what "rusting run" takes for the smaller of the two cards and of the two RAMs
    own = min((c[2] for c in use), default=0)
    least = lambda *x: min((v for v in x if v), default=0)
    flags, switches = rusting.rpc_settings(a.ctx * a.users, least(own, said.get("mib")), least(rusting.ram_gib(), said.get("ram")), a.chunk, [c[1] for c in use], own)
    flags = [(f, a.kv if f == "--kv" and a.kv else v) for f, v in flags] + ([("--kv", a.kv)] if a.kv and "--kv" not in dict(flags) else [])
    env = {k: v for k, v in switches.items() if k not in os.environ}
    worker = [rusting.BIN, "rpc-worker", "--backend", "cuda", "--device", "0", "--addr", "127.0.0.1:%d" % PORT, "--model", here + "/" + name]
    worker += [x for flag, value in flags if flag != "--chunk" for x in (flag, value)]
    run = ["bin/bun-engine", "rusting", "run", "--rpc", "127.0.0.1:%d" % PORT, "--port", str(a.port), "--ctx", str(a.ctx), "--chunk", str(a.chunk)]
    run += ["--kv", dict(flags)["--kv"]] if "--kv" in dict(flags) else []
    run += ["--parallel", str(a.users)] if a.users > 1 else []
    run += ["--split", split] if split else []
    run += ["--endless"] if a.endless else []
    run += ["--model", a.model] if a.model and not a.dir else []  # with --dir the file is named below
    run += a.more
    # --dir: the folder may be given from the home folder on; the engine there wants all of it
    first = "RUSTING_MODEL=$(cd %s && pwd)/%s && export RUSTING_MODEL && " % (shlex.quote(a.dir), shlex.quote(name)) if a.dir else ""
    script = first + there(a, started(run))
    return {"mount": mounting(a, folder, here), "here": here, "file": name, "worker": worker, "env": env, "ssh": ssh(a, script, True),
            "missing": "no %%s in %s: is the model on the other PC (\"bin/bun-engine download %s\" there, or --download here), or --dir right?"
                       % (a.copy or folder, a.model or qwen4_files.asked_as(os.environ.get("QUANT_NAME", "UD-IQ3_XXS")))}


def deepseek(a, use):
    if not a.dry_run:
        binaries.remember("%s:%s" % (a.other, a.repo))
        binaries.refresh("rusting")
    folder = a.dir or a.repo.rstrip("/") + "/models/deepseek"
    here = os.path.abspath(a.copy) if a.copy else rusting.STATE + "/other-pc"
    first = DEEPSEEK_FILES[0][0]
    worker = [rusting.BIN, "rpc-worker", "--backend", "cuda", "--device", "0", "--addr", "127.0.0.1:%d" % PORT, "--model", here + "/" + first]
    run = ["bin/bun-engine", "rusting", "run", "--deepseek", "--rpc", "127.0.0.1:%d" % PORT, "--port", str(a.port), "--ctx", str(a.ctx)]
    run += ["--split", "%d,%d" % (a.layers, 40 - a.layers)] if a.layers else []
    run += a.more
    # the folder may be given from the home folder on; bin/bun-engine wants all of it
    script = "DEEPSEEK_DIR=$(cd %s && pwd) && export DEEPSEEK_DIR && " % shlex.quote(folder) + there(a, started(run))
    return {"mount": mounting(a, folder, here), "here": here, "file": first, "worker": worker, "env": {}, "ssh": ssh(a, script, True),
            "missing": "no %%s in %s: \"bin/bun-engine download deepseek\" on the other PC, or --dir" % (a.copy or folder)}


def commit():
    try:
        return subprocess.run(["git", "-C", rusting.ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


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


def tell_ready(url, link):
    while link.poll() is None:
        try:
            urllib.request.urlopen(url + "/models", timeout=5).read()
            return print("ready   : %s" % url, flush=True)
        except OSError:
            time.sleep(2)


def unmount(here):
    subprocess.run([shutil.which("fusermount3") or "fusermount", "-u", here])


def mount(a, p):
    """the other PC's folder as P["here"]; true if this call mounted it"""
    here = p["here"]
    if os.path.ismount(here):
        try:
            os.listdir(here)
            return False  # of a run that still goes on, or that ended without unmounting: it serves
        except OSError:  # the connection of an earlier run is gone
            unmount(here)
    shutil.which("sshfs") or rusting.die("no sshfs (NixOS: nix-shell shell-rusting.nix brings it; Ubuntu: apt install sshfs)")
    os.makedirs(here, exist_ok=True)
    subprocess.run(p["mount"]).returncode == 0 or rusting.die("sshfs does not reach the folder: does \"ssh %s true\" work, and is --dir right?" % a.other)
    return True


def cluster(argv):
    cut = argv.index("--") if "--" in argv else len(argv)
    argv, more = argv[:cut], argv[cut + 1:]
    ds = "--deepseek" in argv
    a = parser(ds).parse_args([x for x in argv if x not in ("--deepseek", "--rusting")])
    a.more = more
    if a.other.startswith("-"):
        rusting.die("the other PC first, such as me@192.168.1.20")
    use = rusting.picked(argparse.Namespace(main=a.main, cards=None), rusting.cards())
    p = (deepseek if ds else qwen)(a, use)
    env = rusting.card_env(use, dict(os.environ, **p["env"]))
    if p["env"]:
        print("env     : %s" % " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in p["env"].items()))
    for name, cmd in (("mount  ", p["mount"]), ("here   ", p["worker"]), ("there  ", p["ssh"])):
        if cmd:
            print("%s : %s" % (name, " ".join(map(shlex.quote, cmd))), flush=True)
    if a.dry_run:
        return
    os.path.isfile(rusting.BIN) or rusting.die("not built yet: bin/bun-engine rusting build")
    mounted = False
    children = []
    try:
        mounted = bool(p["mount"]) and mount(a, p)
        os.path.isfile(p["here"] + "/" + p["file"]) or rusting.die(p["missing"] % p["file"])
        # in a session of their own: Ctrl-C reaches this script alone, which then ends them in order
        children.append(subprocess.Popen(p["worker"], env=env, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True))
        listening(children[0]) or rusting.die("the worker on this PC did not start")
        children.append(subprocess.Popen(p["ssh"], stdin=subprocess.DEVNULL))
        threading.Thread(target=tell_ready, args=("http://127.0.0.1:%d/v1" % a.port, children[1]), daemon=True).start()
        while all(c.poll() is None for c in children):
            time.sleep(0.5)
        rusting.die("the worker on this PC ended" if children[0].poll() is not None else
                    "the other PC ended the engine or the connection (at once: is port %d or %d taken there, by an engine of an earlier run?)" % (PORT, a.port))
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
            unmount(p["here"])


if __name__ == "__main__":
    cluster(sys.argv[1:])
