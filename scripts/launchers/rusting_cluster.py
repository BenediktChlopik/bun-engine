#!/usr/bin/env python3
"""One model on two or more PCs with RustingStrata, started from the PC without the model files.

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
       --docker USER@PC=CONTAINER:/REPO   a PC whose engine runs only in a Docker container (an Unraid host): its worker then runs through "docker exec"; remembered in runs/cluster-docker.json, so "cluster tune" and the night shift use it too
       --helper [USER@]PC   one more PC that computes layers in the middle, between this PC's and the other one's; give it once for each.
                     It needs this repository in --repo. Without the model's files it reads its layers over the network, once, as this PC does:
                     through this PC, with sshfs there; nothing is stored on its disk, and it needs no SSH key for the other PC. With the files
                     on its own disk it reads those (--download fetches them there, after asking, if they fit). A PC of --docker needs them.
                     Never run: not on real PCs, and the engine itself with two workers and Qwen4 is untested. Only the first worker,
                     this PC, computes while the other PC does; the helpers compute one after the other while both wait. With helpers,
                     one chat does not compute a guessed token ahead (patch 38). Measure with and without.
                     A helper on which a game runs, or that does not answer, is left out; when it is free again and nobody
                     is asking, the cluster starts anew with it.
       --model NAME  another file than UD-IQ3_XXS, as "rusting run --model" takes it: a quant of Unsloth, or "abliterated" (Qwen4 that
                     refuses less, by SC117: a GSQ-RCO IQ3_XXS file of 15.5 GB, which leaves both PCs more RAM)
       --download    fetch that file on the other PC first if it is not there ("bin/bun-engine download NAME" through SSH; it asks before,
                     --yes: it does not). The files go to the other PC's disk, none to this one's. Not with --dir
       --other NAME  Qwen3.8-Flash-Next instead: flash-next-iq2xs or flash-next-iq3xxs ("bin/bun-engine download NAME" on the other PC, or
                     --download here; another folder there: --dir). One chat, 8192 tokens without --ctx, none of Qwen4's switches, nothing of
                     "rusting tune", no store, no --stages, --hand-over or --endless. Never run, also not the engine with this model over a network
       --users N     chats at once (4; 3 or 2 where the memory seems too small for more), each with the whole window. While two or more write, both PCs compute all the time: one works
                     on the step of some chats, the other on the step of the rest. A chat that writes alone goes through one PC after
                     the other, without drafts; with --users 1 it drafts (MTP)
       --direct      the other PC reaches each helper through SSH by itself, so that the helper's data goes over the network once and not through
                     this PC. Off unless asked for. It needs "ssh [USER@]PC true" on the other PC (the --helper's name, as given here) to ask for
                     nothing: your key and SSH settings there, none are made or changed. A helper that it does not reach so goes through this PC.
                     Never run with real ssh
       --first PC    that helper computes the first layers instead of this PC: only the first one works while the others do, so it is best
                     the fastest card. Without it (a game on it, no answer): this PC, as usual
       --split A,B   layers for this PC and for the other one, in percent (default: by the speed of the cards). With helpers one number
                     for each, in the order of the layers: the --first one if given, this PC, the helpers in the order given, the other
                     PC (--split 22,41,37; with --hand-over: the helpers, this PC, the other PC). "--split lanes": the first PC gets as much as it can compute while all others compute,
                     by the speed and the memory of the cards. "--split memory": by the speed of the cards, but none gets more layers than it holds with their
                     experts (by the memory of the cards); the rest goes to those with room
       --chunk N     tokens of a prompt that a PC reads at once (512). While one PC reads a piece, the other reads the next one
       --kv X        how both PCs store the window: q4, q8 or f16 (default: as "rusting run" does for the smaller of the two cards and
                     RAMs: q4 in RAM on 6 GB with less than 24 GB of RAM). Each PC stores only the window of its own layers
       --hand-over   the other PC loads all layers and writes alone, as fast as by itself; a prompt of 2048 tokens or more
                     (STRATA_RPC_HANDOVER=N: of N) is read by all PCs at the same time, each its layers of another piece, and then their
                     part of the window goes to the other PC once (patch 60). Make the other PC the one with the fastest card. It holds
                     the whole model then, so a game there stops answers, and it is not watched for one. Not with --endless.
                     Where its card and free RAM cannot hold the model (all of it has to stay there), this is left off and the start says
                     why: from the drive it wrote 2 to 6 tok/s. "--hand-over-always": as asked for, whatever it holds
       --else-split A,B  the --split of a start where --hand-over is left off ("cluster tune" finds one for each of the two)
      --stages      with a --helper, three PCs or more: a step of the chats, or a piece of a prompt, goes from one PC to the next while the other
                     PCs work on others (patch 66). The same answers. Writing gains from 3 chats on. Not with --endless or --hand-over. Never run
                     on real PCs; "cluster tune" tries it
       --tuned X     off: nothing of what "rusting tune" found. Default: each PC takes the settings of its own card that work with several PCs;
                     those for one chat (drafts, the lent prompt buffer) only with --users 1, on the PC that writes. The start says which are on, and why others not,
                     and warns where answers can differ (settings of "rusting tune --lossy" or "cluster tune --lossy")
       --lossy-set NAME=VALUE   a switch for every PC with which answers can differ, such as STRATA_SK=4 ("cluster tune --lossy" writes these)
       --endless     a chat may grow longer than its window: at three quarters each attention layer keeps what was looked at most, on both PCs
                     beside the chat (patch 47, docs/long-chats.md; never run)
       --chat-modes M  a request may name "chat_mode": normal, endless or daily; M: the mode of one that names none (patch 77, the pool sets it
                     for a model whose agents have a mode). The model is loaded as with --endless, so not with --hand-over or --stages
       --trim-loops X  off: earlier thinking that looped is shown to the model again as it was (default: left out, as "rusting run" does)
       --kv-store [USER@]PC|off   one more PC that only keeps, on its card and in its RAM, the chats put aside that no longer fit in the
                     engine's RAM. By itself: a PC with an RTX 3060 that an earlier cluster named and that does not compute in this one (not a
                     helper, not the other PC, not one whose card "share" or the pool uses). It computes nothing and needs no model, only this
                     repository. A game there takes the card, not the chats in its RAM; the loss of that PC stops nothing: its chats are read
                     again. Not with --hand-over, and only if all engines of the cluster have patch 70. Never run on real PCs
     DeepSeek:
       --helper [USER@]PC   one more PC that computes layers in the middle, as for Qwen4 (--docker too); give it once for each. Without
                     the five model files (104 GB) in its models/deepseek it reads its layers over the network, through this PC, with
                     sshfs there. The PCs compute one after the other, so this adds memory and no speed. Never run on real PCs
       --layers N    layers for this PC, on two PCs: 1, 2, 8, 14 or 20 of 40 (default: what fits its RAM and card)
       --split A,B,C  instead: the layers of this PC, of each helper in the order given and of the other PC, such as 8,12,20. The model
                     can be cut before layers 1, 2, 8, 14 and 20 only; the nearest is taken. Default: by what fits each PC
Both PCs: the same commit of this repository, "bin/bun-engine rusting build", wired Ethernet. This PC: sshfs, and an SSH key for the
other one (check: "ssh OTHER_PC true" asks for nothing). Ctrl-C stops both. If one PC or the network fails, everything stops: start again.
Never run on two real PCs.
"""
import argparse
import functools
import json
import os
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports as standard  # every standard port, in one place (scripts/tools/ports.py); "ports" is a name of its own here

import binaries
import qwen4_files
import rusting
import rusting_cluster_guard as guarding
import rusting_drive
import rusting_handover
import rusting_stream
import rusting_tuned
from rusting_cluster_links import MARK, direct, end_leftovers, end_run, end_there, port_free, wait_free, without_noise  # noqa: F401
from launchlib import DEEPSEEK_FILES, FLASH_NEXT, gpu_speed

PORT = standard.WORKER  # of the worker, on 127.0.0.1 of both PCs
STORE = standard.KVSTORE  # of the store for chats put aside (--kv-store), on 127.0.0.1 of its PC, this one and the other one
STORE_CARD = "RTX 3060"  # the card of a PC that keeps the store without --kv-store
DOCKER = {}  # a PC whose engine runs only in a Docker container (an Unraid host): {"root@192.0.2.10": ("bun-qwen4", "/work/repo")}
DOCKER_FILE = os.environ.get("CLUSTER_DOCKER") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/runs/cluster-docker.json"
ADDRESS = "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}"


def docker_known(given):
    """--docker USER@PC=CONTAINER:/REPO, and what was given before (runs/cluster-docker.json); fills DOCKER. A PC then runs its worker through "docker exec" in that container"""
    try:
        with open(DOCKER_FILE, encoding="utf-8") as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    for text in given:
        pc, _, rest = text.partition("=")
        box, _, repo = rest.partition(":")
        if not (pc and box and repo.startswith("/")):
            rusting.die("--docker is USER@PC=CONTAINER:/REPO, such as root@192.0.2.10=bun-qwen4:/work/repo (not %r)" % text)
        known[pc] = [box, repo]
    if given:
        try:
            with open(DOCKER_FILE, "w", encoding="utf-8") as f:
                json.dump(known, f, indent=1)
        except OSError:
            pass
    DOCKER.update({pc: tuple(v) for pc, v in known.items()})


def box_address(pc, dry_run=False):
    """the address of the container on its host, which the tunnel to a helper there ends at"""
    if dry_run:
        return "<ip of %s>" % DOCKER[pc][0]
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", pc, "docker inspect -f %s %s" % (shlex.quote(ADDRESS), shlex.quote(DOCKER[pc][0]))],
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=60)
    ip = r.stdout.strip()
    if r.returncode or not ip:
        rusting.die("no address of the container %s on %s: is it running (docker ps)?" % (DOCKER[pc][0], pc))
    return ip
# for --split lanes, Qwen4 35B as UD-IQ3_XXS (rough, from the engine's plan of the video memory, docs/two-pcs.md): 40 layers of about 400 MiB each with
# their experts, and about 1400 MiB of a card go to the kept margin, the buffers and the chats
LAYERS, LAYER_MIB, CARD_OTHER = 40, 400, 1400
NAMED = ("lanes", "memory")  # what --split takes in place of numbers
NIX = "if [ -e /etc/NIXOS ] && [ -z \"$IN_NIX_SHELL\" ]; then exec nix-shell shell-rusting.nix --run %s; else %s; fi"


def piece(value):
    """--chunk: a size. "dynamic" (from pools.json or a tuned start of one PC) would end the start: all PCs read pieces of one size"""
    if value != "dynamic":
        return int(value)
    print("chunk   : all PCs read pieces of one size: %d, not \"dynamic\"" % rusting.RPC_CHUNK, flush=True)
    return rusting.RPC_CHUNK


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
    ap.add_argument("--helper", action="append", default=[], metavar="[USER@]PC")
    ap.add_argument("--docker", action="append", default=[], metavar="USER@PC=CONTAINER:/REPO")
    if deepseek:
        ap.add_argument("--layers", type=int, choices=(1, 2, 8, 14, 20))
        ap.add_argument("--split")
    else:
        ap.add_argument("--users", type=int)
        ap.add_argument("--model")
        ap.add_argument("--other", dest="flash", choices=tuple(FLASH_NEXT))  # dest: "other" is the other PC
        ap.add_argument("--download", action="store_true")
        ap.add_argument("--yes", action="store_true")
        ap.add_argument("--kv", choices=("q4", "q8", "f16"))
        ap.add_argument("--split")
        ap.add_argument("--first", metavar="[USER@]PC")
        ap.add_argument("--direct", action="store_true")
        ap.add_argument("--endless", action="store_true")
        ap.add_argument("--chat-modes", choices=("normal", "endless", "daily"))
        ap.add_argument("--hand-over", action="store_const", const="auto")
        ap.add_argument("--hand-over-always", dest="hand_over", action="store_const", const="always")
        ap.add_argument("--else-split")  # the --split where --hand-over is left off ("cluster tune" found both)
        ap.add_argument("--stages", action="store_true")
        ap.add_argument("--tuned", choices=("on", "off"), default="on")
        ap.add_argument("--lossy-set", action="append", default=[], type=on_every, metavar="NAME=VALUE")  # "cluster tune --lossy"
        ap.add_argument("--trim-loops", choices=("on", "off"))
        ap.add_argument("--kv-store", metavar="[USER@]PC|off")
        ap.add_argument("--chunk", type=piece, default=rusting.RPC_CHUNK)
        for flag in ("--threads-on", "--margin-on"):  # one PC's CPU threads and MB of its card kept free ("cluster tune" tries them)
            ap.add_argument(flag, action="append", default=[], type=on_one, metavar="PC=N")
    ap.set_defaults(mark={})  # one_round() gives each start its own
    return ap


def for_flash(a, ctx_typed):
    """--other NAME: what was only made or measured for Qwen4 is refused where it was asked for by name, and is off where it would come by itself"""
    wrong = [flag for flag, asked in (("--model", a.model), ("--users above 1", (a.users or 1) > 1), ("--kv-store", a.kv_store not in (None, "off")), ("--stages", a.stages),
                                      ("--hand-over", a.hand_over), ("--endless", a.endless), ("--chat-modes", a.chat_modes), ("--trim-loops", a.trim_loops), ("--lossy-set", a.lossy_set),
                                      ("--split " + str(a.split), a.split in NAMED)) if asked]  # "lanes" and "memory" count Qwen4's 40 layers
    if wrong:
        rusting.die("not together with --other: %s" % ", ".join(wrong))
    a.users, a.kv_store, a.tuned = 1, "off", "off"
    a.ctx = a.ctx if ctx_typed else rusting.OTHER_WINDOW


def on_every(text):
    """NAME=VALUE of --lossy-set, a switch of the engine for every PC"""
    name, eq, value = text.partition("=")
    if not (eq and value and name.startswith("STRATA_") and name.replace("_", "").isalnum()):
        raise argparse.ArgumentTypeError("STRATA_NAME=VALUE, not %r" % text)
    return text


def on_one(text):
    """"PC=N" of --threads-on and --margin-on. PC: "here" for this one, else as --helper or the other PC names it"""
    pc, eq, n = text.rpartition("=")
    if not (eq and pc and n.isdigit()):
        raise argparse.ArgumentTypeError("PC=NUMBER, such as me@192.168.1.20=6, not %r" % text)
    return pc, int(n)


def on(a, pc, words):
    """WORDS of an engine with what --threads-on and --margin-on say for PC: in place of the same option, else added"""
    out = list(words)
    for flag, given in (("--threads", a.threads_on), ("--vram-margin", a.margin_on)):
        value = dict(given).get(pc)
        if value is None:
            continue
        if flag in out:
            out[out.index(flag) + 1] = str(value)
        else:
            out += [flag, str(value)]
    return out


def there(a, line):
    """the shell command for the other PC: LINE in its repository, inside nix-shell on NixOS"""
    if a.other in DOCKER:  # no Nix, no engine on the host: in the container, whose worker listens on all its addresses so that the host reaches it
        box, repo = DOCKER[a.other]
        return "docker exec -i -e RPC_ADDR=0.0.0.0 %s bash -c %s" % (shlex.quote(box), shlex.quote("cd %s && %s" % (shlex.quote(repo), line)))
    return "cd %s && " % shlex.quote(a.repo) + NIX % (shlex.quote(line), line)


def started(run, switches=()):
    """the line that starts the engine on the other PC. The requests come through SSH with the name of this PC, which the engine there must know (#46).
    SWITCHES: NAME=VALUE for that engine"""
    names = ["%s=%s" % x for x in rusting.network(os.environ.get("Q4_HOST") or "127.0.0.1").items()] + list(switches)
    return "exec " + " ".join(map(shlex.quote, (["env"] + names if names else []) + run))


def ssh(a, script, forward, workers=1):
    """forward: the connection that runs the engine there; it reaches the WORKERS of this PC (ports PORT, PORT+1, ...) and hands the API back"""
    ports = [x for n in range(workers) if PORT + n not in getattr(a, "direct_ports", ()) for x in ("-R", "127.0.0.1:%d:127.0.0.1:%d" % (PORT + n, PORT + n))]
    ports += ["-R", "127.0.0.1:%d:127.0.0.1:%d" % (STORE, STORE)] if getattr(a, "store", None) else []  # the engine there reaches the store through this PC
    ports += ["-L", "%s:%d:127.0.0.1:%d" % (os.environ.get("Q4_HOST") or "127.0.0.1", a.port, a.port)]
    return ["ssh", *(["-tt", "-o", "ExitOnForwardFailure=yes", *ports] if forward else ["-o", "BatchMode=yes"]), "-o", "ServerAliveInterval=15", a.other, script]


def tunnel(pc, port, script, dest="127.0.0.1", remote=PORT):
    """the connection to a helper or to the store: it runs the worker or the store there, which this PC reaches at PORT. DEST, REMOTE: where that listens
    there (DEST: a container's address)"""
    return ["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-L", "127.0.0.1:%d:%s:%d" % (port, dest, remote),
            "-o", "ServerAliveInterval=15", pc, script]


def helper(a, pc):
    """the same questions and downloads for a helper as for the other PC: A with PC in its place"""
    return argparse.Namespace(**dict(vars(a), other=pc))


def deepseek_found():
    """for ask(): where DeepSeek's first file is on that PC, and have=1 if all five model files are there (a helper needs no Engram table)"""
    files = [file for file, _, _ in DEEPSEEK_FILES[:-1]]
    return ("d=${DEEPSEEK_DIR:-$PWD/models/deepseek}; echo \"model=$d/%s\"; h=1; for f in %s; do [ -f \"$d/$f\" ] && [ ! -e \"$d/$f.aria2\" ] || h=; done; "
            "[ $h ] && echo have=1; " % (files[0], " ".join(files)))


def ask(a, found=None):
    """what the other PC says about itself: {"commit", "model", "have": the file is there, "card": its name, "mib": of its memory, "ram": GiB}.
    FOUND: the shell words that say "model" and "have" (default: Qwen4's file, as "rusting run" finds it there)"""
    found = found or ("m=$(bin/bun-engine rusting model%s); echo \"model=$m\"; [ -f \"$m\" ] && [ ! -e \"$m.aria2\" ] && echo have=1; "
                      % "".join(" " + shlex.quote(x) for x in (getattr(a, "flash", None) or getattr(a, "model", None),) if x))
    line = ("echo commit=$(git rev-parse HEAD); " + found +
            "echo card=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -n 1); "
            "python3 scripts/binaries.py here rusting 2>/dev/null; command -v sshfs >/dev/null && echo sshfs=1; python3 scripts/launchers/rusting_tuned.py 2>/dev/null; "
            "echo ram=${RUSTING_RAM_KB:-$(grep MemTotal /proc/meminfo | tr -dc 0-9)}; "
            "echo avail=${RUSTING_AVAIL_KB:-$(grep MemAvailable /proc/meminfo | tr -dc 0-9)}; echo size=$(stat -L -c %s \"$m\" 2>/dev/null); "
            "python3 scripts/launchers/rusting_drive.py \"$m\" 2>/dev/null; true")  # a PC on an older commit has no rusting_drive.py
    try:
        r = subprocess.run(ssh(a, there(a, line), False), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        rusting.die("the other PC did not answer within 10 minutes")
    said = dict(x.strip().split("=", 1) for x in r.stdout.splitlines() if "=" in x)
    if r.returncode or not said.get("model"):
        rusting.die("%s does not answer as expected: does \"ssh %s true\" ask for nothing, and is this repository in %s there (--repo)?"
                    % ("the helper " + a.other if a.other in getattr(a, "helper", ()) else "the other PC", a.other, a.repo))
    name, _, mib = said.get("card", "").rpartition(", ")
    number = lambda key: int(said[key]) if said.get(key, "").isdigit() else 0
    said.update(card=name, mib=int(mib) if mib.strip().isdigit() else 0, ram=number("ram") / 2**20, avail=number("avail") / 2**20, size=number("size"))
    return said


def mounting(a, folder, here):
    # follow_symlinks: the n-gram table is often a link to a file in another folder (Bantam's layout for every UD quant), and the engine opens it
    return None if a.copy else ["sshfs", "%s:%s" % (a.other, folder), here, "-o", "ro,reconnect,kernel_cache,follow_symlinks,ServerAliveInterval=15"]


def fetch_there(a):
    """--download: the model's files go to the other PC, which keeps them; nothing of them is stored on this one"""
    name = getattr(a, "flash", None) or a.model or qwen4_files.asked_as(os.environ.get("QUANT_NAME", "UD-IQ3_XXS"))
    line = "bin/bun-engine download " + shlex.quote(name)
    if a.dir:
        rusting.die("--download puts the model where the other PC's \"rusting run\" looks for it: not together with --dir")
    print("download: on %s, in its folder %s: %s" % (a.other, a.repo, line), flush=True)
    if a.dry_run:
        return
    if not a.yes:
        sys.stdin.isatty() or rusting.die("--download asks before it fetches up to %d GB; without a terminal add --yes" % (76 if getattr(a, "flash", None) else 28))
        if input("          fetch it there, if it is not there yet? [y/N] ").strip().lower() not in ("y", "yes"):
            rusting.die("nothing fetched")
    if subprocess.call(ssh(a, there(a, line), False), stdin=subprocess.DEVNULL):
        if a.other in a.helper:  # its disk is too full, for example
            return print("warning : the download on %s failed (above)" % a.other, flush=True)
        rusting.die("the download on the other PC failed (above): nothing was started")


def lanes(cards, mib, layers=LAYERS):
    """percent of the layers for each card, in the order of the layers. The first one computes while the others do, one after the other, so a step
    takes as long as the longer of the two: these are the whole layers that make that shortest and still fit on the cards. None: a card without a
    known speed. A card holds (its memory - CARD_OTHER) / LAYER_MIB layers; if all of them together hold too few, that limit is dropped"""
    speeds = [gpu_speed(c) for c in cards]
    if not all(speeds):
        return None
    room = [max(int((m - CARD_OTHER) / LAYER_MIB), 1) if m else layers for m in mib]
    if sum(room) < layers:
        room = [layers] * len(cards)

    def rest(n):
        """the others' layers for N of them in all: the fastest first"""
        got = [0] * len(cards)
        for i in sorted(range(1, len(cards)), key=lambda i: -speeds[i]):
            got[i] = max(min(n, room[i] - 1) + 1, 1)  # every PC computes one layer at least
            n -= got[i] - 1
        return got if n <= 0 else None

    best = None
    for first in range(1, min(room[0], layers - len(cards) + 1) + 1):
        got = rest(layers - first - (len(cards) - 1))
        if got:
            got[0] = first
            took = max(first / speeds[0], sum(x / s for x, s in zip(got[1:], speeds[1:])))
            if not best or took < best[0]:
                best = took, got
    if not best:
        return None
    parts = [round(100 * x / layers) for x in best[1][:-1]]
    return parts + [100 - sum(parts)]


def by_memory(cards, mib, layers=LAYERS):
    """percent of the layers for each card: by speed, but none gets more than it holds with their experts (the others are computed by the CPU, which
    is slower); what one cannot hold goes to those with room, again by speed. All cards together too small: by their room. None: a card without a
    known speed or memory"""
    speeds = [gpu_speed(c) for c in cards]
    if not all(speeds) or not all(mib):
        return None
    room = [max((m - CARD_OTHER) // LAYER_MIB, 1) for m in mib]
    got, left, free = [0.0] * len(cards), layers, set(range(len(cards)))
    while free:
        weight = speeds if sum(room) >= layers else room
        share = {i: left * weight[i] / sum(weight[j] for j in free) for i in free}
        full = [i for i in free if share[i] > room[i]] if sum(room) >= layers else []
        for i in full or list(free):
            got[i] = room[i] if full else share[i]
            left -= got[i]
            free.remove(i)
    parts = [round(100 * x / layers) for x in got[:-1]]
    return parts + [100 - sum(parts)]


def shares(a, use, said, order, cards, memory):
    """--split, or the layers by "--split lanes", "--split memory" or by the speed of the cards, or None. CARDS, MEMORY: this PC, the helpers, the other PC;
    ORDER: their numbers in the order of their layers"""
    split = None if a.split in NAMED else a.split
    if not split and use and said.get("card"):
        rule = {"lanes": lanes, "memory": by_memory}.get(a.split)
        parts = rule([cards[i] for i in order], [memory[i] for i in order]) if rule else None
        speeds = [gpu_speed(cards[i]) for i in order]
        if not parts and all(speeds):  # by the speed of the cards: with several chats each PC then needs about as long for its layers
            parts = [round(100 * x / sum(speeds)) for x in speeds[:-1]]
            parts.append(100 - sum(parts))
        if parts:
            split = ",".join(map(str, parts))
            if a.helper:
                where = ["here"] + ["on " + x for x in a.helper] + ["on " + a.other]
                print("layers  : %s; --split sets it" % ", ".join("%d %% %s (%s)" % (x, where[i], cards[i]) for x, i in zip(parts, order)), flush=True)
            else:
                print("layers  : %d %% here (%s), the rest there (%s); --split A,B sets it" % (parts[0], cards[0], cards[1]), flush=True)
    return split


def host_of(pc):
    return pc.rpartition("@")[2]


def has_store():
    """is patch 70, the engine's side of the store, in the engine of this PC?"""
    try:
        with open(rusting.BIN, "rb") as f:
            return b"STRATA_KV_STORE" in f.read()
    except OSError:
        return False


def has_store_there(x):
    """(patch 70 is in the engine of that PC, the store's port is free there)"""
    try:
        r = subprocess.run(ssh(x, there(x, "python3 scripts/launchers/rusting_cluster.py --has-store"), False), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return False, True
    return "kvstore=1" in r.stdout, "taken=1" not in r.stdout


def pool_hosts():
    """the hosts of the pool's addresses ("cluster add --url", "cluster remote"): PCs that you let compute, so their cards are taken"""
    try:
        with open(binaries.POOLS) as f:
            models = json.load(f)["pools"].values()
        return {urllib.parse.urlsplit(u).hostname for m in models for u in (m.get("url"), m.get("remote")) if u}
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return set()


def named_before(computing):
    """[(PC, its repository there)] of the PCs that earlier clusters named (runs/pool-pcs.json) and whose hosts are not in COMPUTING. No other PC is ever asked"""
    try:
        with open(binaries.PCS) as f:
            named = [x.partition(":") for x in json.load(f) if isinstance(x, str) and not x.startswith("-")]
    except (OSError, ValueError):
        return []
    found = {host_of(pc): (pc, repo or "bun-engine") for pc, _, repo in named}
    return [x for host, x in found.items() if host not in computing and x[0] not in DOCKER]


def probe(x):
    """what the PC of X says that could keep the store: {"card": its name, "old": its repository has no store, "shares": "share" runs there}; None: no answer"""
    line = ("cd %s && echo card=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) && { test -f scripts/servers/kv_store.py || echo old=1; "
            "python3 scripts/servers/share.py status 2>/dev/null | grep -q '^card ' && echo shares=1; true; }" % shlex.quote(x.repo))
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", x.other, line], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return None
    said = dict(row.strip().split("=", 1) for row in r.stdout.splitlines() if "=" in row)
    return said if r.returncode == 0 and "card" in said else None


def without_store(why):
    print("store   : none: %s" % why, flush=True)


def store_for(a, cluster_pcs):
    """the PC that keeps the chats put aside that no longer fit in RAM, as A with that PC as .other, or None after a line that says why. CLUSTER_PCS: A for
    each PC of the cluster but this one. Whatever is missing, the cluster starts as it would without a store"""
    if a.kv_store == "off":
        return None
    if a.hand_over:
        return without_store("not with --hand-over (untested)")
    computing = {host_of(pc) for pc in [a.other, *getattr(a, "computing", a.helper)]}  # also a helper that is left out now
    if a.kv_store:
        if host_of(a.kv_store) in computing:
            return without_store("%s computes in this cluster, so it keeps no chats" % a.kv_store)
        if a.kv_store in DOCKER:
            return without_store("a PC of --docker cannot keep them")
        candidates = [helper(a, a.kv_store)]
    else:
        candidates = [argparse.Namespace(**dict(vars(a), other=pc, repo=repo)) for pc, repo in named_before(computing)]
    if a.dry_run:
        if a.kv_store:
            return candidates[0]
        if candidates:
            print("store   : --dry-run asks no PC; a start looks for an %s on %s" % (STORE_CARD, ", ".join(x.other for x in candidates)), flush=True)
        return None
    nobody = "no other PC with an %s is known (--kv-store [USER@]PC names one)" % STORE_CARD
    if not candidates:
        return without_store(nobody)
    if not has_store():
        return without_store("the engine here is without patch 70 (\"bin/bun-engine rusting build\")")
    file = rusting.STATE + "/store-cards.json"  # {PC: its card}, so that a 3060 PC that is off at a start is still waited for
    try:
        with open(file) as f:
            cards = dict(json.load(f))
    except (OSError, ValueError, TypeError):
        cards = {}
    found, why, pool = None, [], pool_hosts()
    for x in candidates:
        if not a.kv_store and host_of(x.other) in pool:
            why.append("%s answers for the pool" % x.other)
            continue
        said = probe(x)
        if said:
            cards[x.other] = said["card"]
        if not a.kv_store and STORE_CARD not in cards.get(x.other, ""):
            why += [] if said else ["%s does not answer" % x.other]
        elif said and "old" in said:
            why.append("%s has no kv_store.py yet (\"git pull\" there)" % x.other)
        elif said and "shares" in said and not a.kv_store:
            why.append("%s shares its card" % x.other)
        else:  # also one that does not answer now: the store is started once it does
            found = x
            break
    os.makedirs(rusting.STATE, exist_ok=True)
    with open(file, "w") as f:
        json.dump(cards, f)
    if not found:
        return without_store("; ".join(why) or nobody)
    for x in cluster_pcs:
        patched, free = has_store_there(x)
        if not patched:
            return without_store("the engine on %s is without patch 70 (\"bin/bun-engine rusting build\")" % x.other)
        if x.other == a.other and not free:  # the connection to the engine there would fail as a whole on it
            return without_store("port %d is taken on %s" % (STORE, x.other))
    if a.kv_store:
        binaries.remember("%s:%s" % (found.other, found.repo))  # the next start finds it by itself
    return found


def with_store(a, cluster_pcs, over):
    """sets a.store (see store_for); with one, OVER tells the engine where it is, and this returns (its PC, the command that runs it there)"""
    if a.kv_store and a.kv_store.startswith("-"):
        rusting.die("--kv-store is [USER@]PC or off, not %r" % a.kv_store)
    a.store = store_for(a, cluster_pcs)
    if not a.store:
        return None
    over.append("STRATA_KV_STORE=127.0.0.1:%d" % STORE)
    return a.store, tunnel(a.store.other, STORE, there(a.store, "exec python3 scripts/servers/kv_store.py --port %d" % STORE), remote=STORE)


def straight(a):
    """--direct: {port of a worker: (where it listens as seen from that helper, [USER@]PC)} for the helpers that the other PC reaches through SSH by itself"""
    if not a.direct:
        return {}
    if a.other in DOCKER:
        print("warning : --direct: the engine on %s runs in a container, which has no SSH key: the helpers go through this PC" % a.other, flush=True)
        return {}
    got = {}
    for i, x in enumerate(helper(a, pc) for pc in a.helper):
        line = "ssh -o BatchMode=yes -o ConnectTimeout=5 %s true" % shlex.quote(x.other)
        try:
            reached = a.dry_run or subprocess.run(ssh(a, line, False), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=60).returncode == 0
        except subprocess.TimeoutExpired:
            reached = False
        if reached:
            got[PORT + 1 + i] = (box_address(x.other, a.dry_run) if x.other in DOCKER else "127.0.0.1", x.other)
        else:
            print("warning : --direct: \"%s\" on %s does not work without a question, so %s goes through this PC" % (line, a.other, x.other), flush=True)
    return got


def engine_words(a, order, flags, split, taken):
    """the command of the engine on the other PC. ORDER: the PCs in the order of their layers; TAKEN: what "rusting tune" found for that PC"""
    run = ["bin/bun-engine", "rusting", "run", "--rpc", ",".join("127.0.0.1:%d" % (PORT + i) for i in order[:-1]), "--port", str(a.port), "--ctx", str(a.ctx), "--chunk", str(a.chunk)]
    run += ["--kv", dict(flags)["--kv"]] if "--kv" in dict(flags) else []
    run += ["--parallel", str(a.users)] if a.users > 1 else []
    run += ["--split", split] if split else []
    run += ["--endless"] if a.endless else []
    run += ["--chat-modes", a.chat_modes] if a.chat_modes else []
    run += ["--trim-loops", a.trim_loops] if a.trim_loops else []
    run += ["--model", a.model] if a.model and not a.dir else []  # with --dir the file is named below
    run += ["--other", a.flash] if a.flash else []
    run += on(a, a.other, rusting_tuned.options(taken)) + a.more
    a.direct_ports = straight(a)  # ssh() then leaves out its own way to those workers
    if a.direct_ports:
        forwards = [str(w) for port, (dest, pc) in sorted(a.direct_ports.items()) for w in (port, dest, pc)]
        run = ["python3", "scripts/launchers/rusting_cluster.py", "--direct", *forwards, "--", *run]
    return run


def cache_words(a, others, memory, order, split, flags):
    """["--cache-ram", MB] for the engine where all PCs have the room for more than its own 4096 MB (#148), else nothing. OTHERS: what the other PC and
    the helpers said; MEMORY, ORDER: as in shares(). With --hand-over "rusting run" sees to it itself; in a pool, another model may come beside it"""
    given = any(x.split("=")[0] == "--cache-ram" for x in a.more)
    if given or a.hand_over or a.flash or "--plain" in a.more or os.environ.get("RUSTING_INSTANCE"):
        return []
    said = others[0]
    pcs = [(*rusting.ram_now(), memory[0]), *((t.get("ram"), t.get("avail"), t.get("mib")) for t in others[1:] + [said])]
    mb = rusting.cluster_cache([pcs[i] for i in order], split, a.ctx * a.users, dict(flags).get("--kv", "f16"), said.get("size"))
    if not mb:
        return []
    print("ram     : chats put aside get %d MB of RAM, each PC its layers' part (yours wins: -- --cache-ram MB)" % mb, flush=True)
    return ([] if "--" in a.more else ["--"]) + ["--cache-ram", str(mb)]


def kernel_env(flags, pc=None):
    """what keeps the CUDA kernels of a PC's engine from being compiled more often than needed. A worker compiles them when it starts, before it has
    taken its "--kv", and again when the other PC connects: with STRATA_KV (of FLAGS) the first are already those of the second, one compile instead of
    two. PC in a Docker container: the cache goes into the repository there, which stays when the container is made anew (its ~/.cache does not)"""
    env = {"STRATA_KV": dict(flags)["--kv"]} if "--kv" in dict(flags) else {}
    if pc in DOCKER:
        env["STRATA_CUBIN_CACHE_DIR"] = DOCKER[pc][1].rstrip("/") + "/runs/rusting/cubins"
    return env


def qwen(a, use):
    """the plan for Qwen4: {"mount", "here", "file", "worker", "env", "ssh"}"""
    if a.users is not None and a.users < 1 or a.chunk < 64:
        rusting.die("--users is 1 or more, --chunk 64 or more")
    named_once(a)
    if a.split and a.split not in NAMED and a.helper and len(a.split.split(",")) != len(a.helper) + 2:
        rusting.die("--split with %d helper(s) is %d numbers: the --first one if given, this PC, the helpers, the other PC" % (len(a.helper), len(a.helper) + 2))
    if a.hand_over and (a.endless or a.chat_modes or a.split == "lanes"):  # with modes, too, chats outgrow the window
        rusting.die("--hand-over does not work with --endless or --chat-modes, and \"--split lanes\" is for writing without it")
    if a.stages and (not a.helper or a.endless or a.chat_modes or a.hand_over):
        rusting.die("--stages is for three PCs or more (--helper), and not with --endless, --chat-modes or --hand-over")
    others = [helper(a, pc) for pc in a.helper]
    here = os.path.abspath(a.copy) if a.copy else rusting.STATE + "/other-pc"
    rusting.use_model(a.model)
    if a.download:
        for x in [a] + others:
            fetch_there(x)
    said = {} if a.dry_run else ask(a)
    theirs = [{} if a.dry_run else ask(x) for x in others]  # the helpers
    other_commit(["the other PC", *a.helper], [said] + theirs)
    for x, t in zip([a] + others, [said] + theirs):
        if t.get("build"):  # the engine is compiled on one of them
            binaries.two("%s:%s" % (x.other, x.repo), binaries.answer("build=" + t["build"]))
    wanted = a.flash or a.model or qwen4_files.asked_as(os.environ.get("QUANT_NAME", "UD-IQ3_XXS"))  # the NAME for "download"
    name = os.path.basename(rusting.flash_next_file(a.flash) if a.flash else said.get("model") or rusting.model())
    lacking = rusting_stream.without_files(others, theirs, name, DOCKER, wanted)
    folder = a.dir or (os.path.dirname(said["model"]) if said.get("model") else "<its model folder>")
    # the PCs in the order of their layers: 0 is this one, then the helpers, the last is the one with the files; --first puts a helper in front
    names = ["this PC", *a.helper, a.other]
    cards = [use[0][1] if use else "", *(t.get("card", "") for t in theirs), said.get("card", "")]
    memory = [use[0][2] if use else 0, *(t.get("mib", 0) for t in theirs), said.get("mib", 0)]
    first = 1 + a.helper.index(a.first) if a.first else 0
    order = [first] + [i for i in range(len(names)) if i != first]
    for x, t in zip([a] + others, [said] + theirs):
        if t.get("drive"):
            print("drive   : %s: %s" % (x.other, rusting_drive.words(t["drive"])), flush=True)
    # all engines need the same --kv: what "rusting run" takes for the smallest of the cards and of the RAMs
    own = min((c[2] for c in use), default=0)
    least = lambda *x: min((v for v in x if v), default=0)
    size, ram = least(own, *(t.get("mib") for t in theirs + [said])), least(rusting.ram_gib(), *(t.get("ram") for t in theirs + [said]))
    a.users = a.users or rusting.cluster_chats(a.ctx, a.kv, size, ram, len(names), said.get("size", 0))
    # Flash-Next: the engine's own window and no switches, on every PC
    settings = (lambda *_: ([("--chunk", str(a.chunk))], {})) if a.flash else rusting.rpc_settings
    flags, switches = settings(a.ctx * a.users, size, ram, a.chunk, [c[1] for c in use], own)
    flags = [(f, a.kv if f == "--kv" and a.kv else v) for f, v in flags] + ([("--kv", a.kv)] if a.kv and "--kv" not in dict(flags) else [])
    if a.hand_over:
        order = rusting_handover.order_for(a, said, order, dict(flags).get("--kv", "f16"))
    split = shares(a, use, said, order, cards, memory)
    if not a.dry_run:
        placed([names[i] for i in order], [cards[i] for i in order], split)
        print('log     : "[here]" = this PC (%s), "on this machine" = %s (%s)' % (cards[0] or "?", a.other, cards[-1] or "?"), flush=True)
    tuned, differ = rusting_tuned.settle(a, names, cards[0], theirs + [said])
    env = {k: v for k, v in dict(switches, **rusting_tuned.switches(tuned[0]), **kernel_env(flags)).items() if k not in os.environ}
    window = [x for flag, value in flags if flag != "--chunk" for x in (flag, value)]
    helpers = []
    for i, (x, t) in enumerate(zip(others, theirs)):  # each worker has the switches for its own card; yours of this PC count there too
        set_there = settings(a.ctx * a.users, size, ram, a.chunk, [t.get("card", "")], t.get("mib", 0))[1]
        set_there.update(rusting_tuned.switches(tuned[1 + i]), **kernel_env(flags, x.other), **a.mark)
        helpers.append(helper_tunnel(a, x, i, ["env", *("%s=%s" % (k, os.environ.get(k, v)) for k, v in set_there.items()),
                                               "python3", "scripts/launchers/rusting_cluster.py", "--worker", rusting_stream.MARK + name if x.other in lacking else t.get("model") or "<its model file>",
                                               *on(a, x.other, window)]))
    worker = [rusting.BIN, "rpc-worker", "--backend", "cuda", "--device", "0", "--addr", "127.0.0.1:%d" % PORT, "--model", here + "/" + name]
    worker += on(a, "here", window)
    run = engine_words(a, order, flags, split, tuned[-1]) + cache_words(a, [said] + theirs, memory, order, split, flags)
    # --dir: the folder may be given from the home folder on; the engine there wants all of it
    first = "RUSTING_MODEL=$(cd %s && pwd)/%s && export RUSTING_MODEL && " % (shlex.quote(a.dir), shlex.quote(name)) if a.dir else ""
    if a.dir and a.flash:  # its name is looked up in FLASH_NEXT_DIR there
        first = "FLASH_NEXT_DIR=$(cd %s && pwd) && export FLASH_NEXT_DIR && " % shlex.quote(a.dir)
    over = ["STRATA_RPC_HANDOVER=" + os.environ.get("STRATA_RPC_HANDOVER", "1")] if a.hand_over else []
    over += (["STRATA_RPC_STAGES=1"] if a.stages else []) + ["%s=%s" % x for x in os.environ.items() if x[0] == "STRATA_RPC_TIMES"]  # ssh hands no variable on
    over += rusting_tuned.told(differ)
    over += ["%s=%s" % x for x in kernel_env([], a.other).items() if x[0] not in os.environ] + ["%s=%s" % x for x in a.mark.items() if a.other in DOCKER]  # it stays in its container too
    store = with_store(a, [a] + others, over)  # asked last: by now every PC has the engine it starts with
    if a.hand_over:
        print("hand-over: long prompts are read by all PCs, answers are written on %s alone" % a.other, flush=True)
    return {"mount": mounting(a, folder, here), "here": here, "file": name, "worker": worker, "env": env, "helpers": helpers,
            "streams": [rusting_stream.commands(a.other, x.other, folder, functools.partial(there, x)) for x in others if x.other in lacking],
            "store": store, "ssh": ssh(a, first + there(a, started(run, over)), True, 1 + len(others)),
            "missing": "no %%s in %s: is the model on the other PC (\"bin/bun-engine download %s\" there, or --download here), or --dir right?"
                       % (a.copy or folder, wanted)}


def placed(pcs, cards, split):
    """for "status" and the web page (cli_loaded.py): the PCs in the order of their layers, the card of each, and its percent of the layers"""
    given = [float(x) for x in split.split(",")] if split and len(split.split(",")) == len(pcs) else []
    parts = [round(100 * x / sum(given)) for x in given] if sum(given) > 0 else [None] * len(pcs)
    os.makedirs(rusting.STATE, exist_ok=True)
    with open(rusting.STATE + "/placed.json", "w") as f:
        json.dump({"pid": os.getpid(), "parts": [{"pc": p, "card": c, "share": s} for p, c, s in zip(pcs, cards, parts)]}, f)


def named_once(a):
    if any(x.startswith("-") for x in a.helper) or len(set(a.helper + [a.other])) != len(a.helper) + 1:
        rusting.die("--helper names one more PC each, such as me@192.168.1.30: not the other PC, and none twice")


def other_commit(pcs, answers):
    """PCS: how each is called in the message; ANSWERS: what ask() got from them"""
    for pc, t in zip(pcs, answers):
        if t.get("commit") and t["commit"] != commit():
            print("warning : %s has another commit of this repository (%s, here %s): \"git pull\" and \"rusting build\" on both" % (pc, t["commit"][:7], commit()[:7]), flush=True)


def helper_tunnel(a, x, i, words):
    """(PC, the connection that runs the worker of the I-th helper X there; WORDS: its model file and the window's options)"""
    line = "exec " + " ".join(map(shlex.quote, words))
    return x.other, tunnel(x.other, PORT + 1 + i, there(x, line), box_address(x.other, a.dry_run) if x.other in DOCKER else "127.0.0.1")


def deepseek(a, use):
    """the plan for DeepSeek V4.1 Flash, as qwen() gives it: the layers go this PC, the helpers, the other PC"""
    named_once(a)
    if a.layers and (a.helper or a.split):
        rusting.die("--layers is for two PCs: --split says the layers of each, and is not given with it")
    numbers = a.split.split(",") if a.split else []
    if a.split and (len(numbers) != len(a.helper) + 2 or not all(x.strip().isdigit() and int(x) > 0 for x in numbers)):
        rusting.die("--split is %d numbers here, in the order of the layers: this PC, each helper, the other PC" % (len(a.helper) + 2))
    if not a.dry_run:
        binaries.remember("%s:%s" % (a.other, a.repo))
        binaries.refresh("rusting")
    others = [helper(a, pc) for pc in a.helper]
    theirs = [{} if a.dry_run else ask(x, deepseek_found()) for x in others]
    other_commit(a.helper, theirs)
    for x, t in zip(others, theirs):
        if t.get("build"):
            binaries.two("%s:%s" % (x.other, x.repo), binaries.answer("build=" + t["build"]))
    folder = a.dir or a.repo.rstrip("/") + "/models/deepseek"
    here = os.path.abspath(a.copy) if a.copy else rusting.STATE + "/other-pc"
    first = DEEPSEEK_FILES[0][0]
    lacking = rusting_stream.without_files(others, theirs, first, DOCKER, "deepseek")
    helpers = [helper_tunnel(a, x, i, [*(["env", *("%s=%s" % m for m in a.mark.items())] if a.mark else []), "python3", "scripts/launchers/rusting_cluster.py", "--worker",
                                       rusting_stream.MARK + first if x.other in lacking else t.get("model") or "<its model file>"])
               for i, (x, t) in enumerate(zip(others, theirs))]
    worker = [rusting.BIN, "rpc-worker", "--backend", "cuda", "--device", "0", "--addr", "127.0.0.1:%d" % PORT, "--model", here + "/" + first]
    rpc = ",".join("127.0.0.1:%d" % (PORT + i) for i in range(1 + len(others)))
    run = ["bin/bun-engine", "rusting", "run", "--deepseek", "--rpc", rpc, "--port", str(a.port), "--ctx", str(a.ctx)]
    run += ["--split", "%d,%d" % (a.layers, 40 - a.layers)] if a.layers else ["--split", a.split] if a.split else []
    run += a.more
    mark = ["%s=%s" % x for x in a.mark.items() if a.other in DOCKER]
    # the folder may be given from the home folder on; bin/bun-engine wants all of it
    script = "DEEPSEEK_DIR=$(cd %s && pwd) && export DEEPSEEK_DIR && " % shlex.quote(folder) + there(a, started(run, mark))
    return {"mount": mounting(a, folder, here), "here": here, "file": first, "worker": worker, "env": {}, "helpers": helpers,
            "streams": [rusting_stream.commands(a.other, x.other, folder, functools.partial(there, x)) for x in others if x.other in lacking],
            "ssh": ssh(a, script, True, 1 + len(others)),
            "missing": "no %%s in %s: \"bin/bun-engine download deepseek\" on the other PC, or --dir" % (a.copy or folder)}


def commit():
    try:
        return subprocess.run(["git", "-C", rusting.ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def listening(worker, messages, pc="here ", busy=None, word="listening on "):
    """pass the worker's messages on; true once it waits for the other PC (says WORD)"""
    ready = threading.Event()

    def read():
        for line in messages:
            print("[%s] %s" % (pc, line.rstrip()), flush=True)
            if busy is not None and line.startswith("busy: "):
                busy[pc] = line[6:].strip()
            if word in line:
                ready.set()

    threading.Thread(target=read, daemon=True).start()
    while not ready.wait(0.2):
        if worker.poll() is not None:
            return False
    return True


def loaded(url):
    """does the engine behind URL (.../v1) say on /health that its model is loaded? It listens, and answers /v1/models, many minutes before that"""
    try:
        with urllib.request.urlopen(url.removesuffix("/v1") + "/health", timeout=5) as r:
            got = json.load(r)
        return got.get("status", "ok") == "ok" and got.get("loaded", True) is not False
    except (OSError, ValueError, AttributeError):  # 503 while it loads is an OSError too
        return False


def tell_ready(url, link):
    while link.poll() is None:
        if loaded(url):
            return print("ready   : %s" % url, flush=True)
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


BUSY = 75  # how a helper ends on whose card a game runs
LOOK = float(os.environ.get("CLUSTER_LOOK") or 30)  # seconds between two looks at a helper that is left out
BACK = float(os.environ.get("CLUSTER_BACK") or 120)  # seconds it has to be free before it is taken back


def watch(card):
    """the eyes of "share": a game of Steam, Lutris or umu, "share play" or "pause", a program with much video memory or load; .why says which"""
    import share
    return share.Watch(argparse.Namespace(gpu=card, game=[], ignore=[], load=15, every=3), lambda: set())


def free_as_helper():
    """on a helper, before the cluster counts on it: ends with 0, or with BUSY and a line "busy: WHY" otherwise"""
    w = watch(rusting.picked(argparse.Namespace(main=None, cards=None), rusting.cards())[0][0])
    w.look()
    if not w.why:  # a program that only computes counts when it is seen twice
        time.sleep(1)
        w.looked = 0
        w.look()
    if w.why:
        print("busy: %s" % w.why, flush=True)
        sys.exit(BUSY)


def look_at(a, pc):
    """why the helper PC cannot take part now, or None"""
    x = helper(a, pc)
    try:
        r = subprocess.run(ssh(x, there(x, "python3 scripts/launchers/rusting_cluster.py --free"), False), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "it does not answer"
    why = next((line[6:].strip() for line in r.stdout.splitlines() if line.startswith("busy: ")), None)
    return None if r.returncode == 0 else why if r.returncode == BUSY and why else "it does not answer (ssh, this repository in %s there, the engine's card)" % x.repo


def store_room(port):
    """GiB that the store behind PORT of this PC can still take, by its STAT, or None"""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(struct.pack("<4sB16sQ", b"BKV1", 4, b"", 0))
            with s.makefile("rb") as f:
                status, _ = struct.unpack("<BQ", f.read(9))
                total, used = struct.unpack("<QQ", f.read(16))
    except (OSError, struct.error):
        return None
    return (total - used) / 2**30 if status == 0 else None


class Store:
    """the store on the PC of A (A.other), run through CMD. It is beside the cluster, not a part of it: its end stops and restarts nothing. It is started again once
    its PC has answered for BACK seconds, whether or not somebody is asking or playing there"""

    def __init__(self, a, cmd):
        self.a, self.cmd, self.child = a, cmd, None
        self.over, self.lock = threading.Event(), threading.Lock()
        threading.Thread(target=self.keep, daemon=True).start()

    def keep(self):
        while True:
            with self.lock:
                if self.over.is_set():
                    return
                self.child = subprocess.Popen(self.cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                              start_new_session=True)
            why = self.listen(self.child)
            if self.over.is_set():
                return
            print("store   : gone: %s" % why, flush=True)
            since = None
            while since is None or time.monotonic() - since < BACK:
                if self.over.wait(LOOK):
                    return
                away = (look_at(self.a, self.a.other) or "").startswith("it does not answer")  # a game there does not matter to the store
                since = None if away else since or time.monotonic()

    def listen(self, child):
        """pass its messages on until it ends; why it did. Its room changes while it runs: it is said again when a game takes the card or gives it back"""
        last = ""
        for line in child.stdout:
            line = line.rstrip()
            last = line or last
            print("[store] %s" % line, flush=True)
            where = (line.partition(" (")[2].removesuffix(")") if "listening on " in line else
                     "RAM only" if line.startswith("card freed for ") else "card and RAM" if line == "card taken back" else None)
            if where:
                room = store_room(STORE)
                print("store   : there, %s for chats put aside (%s)" % ("room of unknown size" if room is None else "%.1f GiB more" % room, where), flush=True)
        code = child.wait()
        return last or "it ended with %d" % code

    def stop(self):
        with self.lock:
            self.over.set()
        if self.child:
            rusting_stream.stop([self.child])


def idle(port):
    """does nobody ask the engine right now?"""
    import live
    try:
        got = live.of("http://127.0.0.1:%d" % port)
    except live.Silent:
        return False
    return not got or got.get("state") == "idle" and not got.get("chats")


def serve_as_helper(argv):
    """on a helper, run through the connection of tunnel(): MODEL_FILE and the window's options. Runs the worker, and ends it when a game starts"""
    file, window = argv[0], argv[1:]
    if file.startswith(rusting_stream.MARK):
        file = rusting_stream.HERE + "/" + file[len(rusting_stream.MARK):]
    use = rusting.picked(argparse.Namespace(main=None, cards=None), rusting.cards())
    os.path.isfile(rusting.BIN) or rusting.die("not built yet: bin/bun-engine rusting build")
    os.path.isfile(file) or rusting.die("no file " + file)
    env = rusting.card_env(use, dict(os.environ))
    if os.environ.get("RPC_ADDR"):  # in a container (there() sets it); elsewhere the worker ends with its connection
        end_leftovers(os.environ["RPC_ADDR"], PORT)  # before the card is looked at: it would hold that too
    elif not wait_free(PORT):  # one that just ended may still hold it
        print("leftover: port %d is still taken" % PORT, flush=True)
    w = watch(use[0][0])
    w.look()
    if w.why:
        print("busy: %s" % w.why, flush=True)
        sys.exit(BUSY)
    import share
    sys.stdout.flush()
    child = subprocess.Popen([rusting.BIN, "rpc-worker", "--backend", "cuda", "--device", "0", "--addr", "%s:%d" % (os.environ.get("RPC_ADDR") or "127.0.0.1", PORT), "--model", file, *window],
                             env=env, preexec_fn=share.with_us)  # it ends with this script, also if the connection is cut
    w.ours = lambda: {child.pid}
    w.start()
    while child.poll() is None:
        if w.why:
            print("busy: %s" % w.why, flush=True)  # said before the worker ends, so that the other side knows why its engine fails
            child.kill()  # at once: the game gets the video memory now
            child.wait()
            sys.exit(BUSY)
        time.sleep(0.5)
    sys.exit(child.returncode)


def cluster(argv):
    if argv[:1] == ["--worker"] and len(argv) > 1:
        return serve_as_helper(argv[1:])
    if argv[:1] == ["--end-run"] and len(argv) == 2:
        return end_run(argv[1])
    if argv[:1] == ["--direct"] and "--" in argv:
        return direct(argv[1:])
    if argv == ["--free"]:
        return free_as_helper()
    if argv == ["--guard"]:
        return guarding.guard(rusting.picked(argparse.Namespace(main=None, cards=None), rusting.cards())[0][0], BUSY)
    if argv == ["--has-store"]:
        return print("kvstore=%d\ntaken=%d" % (has_store(), not port_free(STORE)))
    cut = argv.index("--") if "--" in argv else len(argv)
    argv, more = argv[:cut], argv[cut + 1:]
    ds = "--deepseek" in argv
    a = parser(ds).parse_args([x for x in argv if x not in ("--deepseek", "--rusting")])
    a.more = more
    if not ds and a.flash:
        for_flash(a, any(x.split("=")[0] == "--ctx" for x in argv))
    docker_known(getattr(a, "docker", []))
    if a.other.startswith("-") or any(x.startswith("-") for x in getattr(a, "helper", ())):
        rusting.die("the other PC first, such as me@192.168.1.20")
    if not ds and a.first and a.first not in a.helper:
        rusting.die("--first names one of the --helper PCs, not %s" % a.first)
    use = rusting.picked(argparse.Namespace(main=a.main, cards=None), rusting.cards())
    away = {}  # the PCs that are left out now: {PC: why}
    # with its own copy of the model, this PC can take over from the PC that runs the engine (a game there, or it is off)
    spare = not ds and not a.dry_run and bool(a.copy) and os.path.isdir(a.copy)
    here = guarding.eyes(use[0][0]) if use and not a.dry_run else None
    if here:
        here.start()
    if not a.dry_run:
        for pc in [*getattr(a, "helper", ()), *([a.other] if spare else [])]:
            why = look_at(a, pc)
            if why:
                away[pc] = why
                print("warning : without %s: %s" % (pc, why), flush=True)

    told = []  # a signal to stop was heard: nothing starts anew

    def interrupted(*_):
        signal.signal(signal.SIGTERM, lambda *_: told.append(1))  # one is enough: a second one must not cut the stopping short
        told.append(1)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)  # "stop" and the pool end the engine this way: the workers and the mount must go with it
    try:
        while not told:
            if here and here.why:  # a game on this PC: nothing of ours stays on its card
                print("game    : %s on this PC: the model is ended until it is over" % here.why, flush=True)
                guarding.end_now()
                since = None
                while since is None or time.monotonic() - since < BACK:
                    time.sleep(1)
                    since = None if here.why else since or time.monotonic()
            if a.other in away:
                again = guarding.local_round(sys.modules[__name__], a, use, away, told, here)
            else:
                again = one_round(a, ds, use, away, told, here, spare)
            if not again:
                break
            print("again   : the cluster starts anew, without %s" % (", ".join(away) or "nobody"), flush=True)
    except KeyboardInterrupt:
        print("stopping", flush=True)


def watched(a, away, children, busy, here=None):
    """wait while everything runs; look now and then at the helpers that are left out. True: one is free again and nobody asks"""
    free, looked = {}, time.monotonic()
    while all(c.poll() is None for c in children) and not busy:
        time.sleep(0.5)
        if here and here.why:
            return True
        if not away or time.monotonic() - looked < LOOK:
            continue
        for pc in away:
            if look_at(a, pc):
                free.pop(pc, None)
            else:
                free.setdefault(pc, time.monotonic())
        looked = time.monotonic()
        back = [pc for pc, since in free.items() if looked - since >= BACK]
        if back and idle(a.port):
            for pc in back:
                print("back    : %s is free again" % pc, flush=True)
                del away[pc]
            return True
    return False


def end_round(a, helpers, engine):
    """after the connections are closed: ends by name what this start ran on the helpers whose workers were started, and an engine in a container"""
    if engine:
        engine.said.join(5)  # its last words
    pcs = helpers + ([a.other] if engine and a.other in DOCKER else []) if a.mark else []
    line = "python3 scripts/launchers/rusting_cluster.py --end-run " + a.mark.get(MARK, "")
    end_there([(pc, ssh(helper(a, pc), there(helper(a, pc), line), False)) for pc in pcs])


def why_ended(a, children, helpers, flows):
    """which part of the cluster ended, when no game did"""
    for c, (pc, _) in zip(children[1:-1], helpers):
        if c.poll() is not None:
            return "the worker on %s or the connection to it ended" % pc
    if any(c.poll() is not None for c in flows):
        return "the connection through which a helper reads the model ended"
    if children[0].poll() is not None:
        return "the worker on this PC ended"
    return "the other PC ended the engine or the connection (at once: is port %d or %d taken there, by an engine of an earlier run?)" % (PORT, a.port)


def one_round(a, ds, use, away, told, here=None, spare=False):
    """the cluster with the helpers that are not away, until it ends. True: a helper left or came back, start it again. TOLD: gets the signals that
    arrive while it stops"""
    b = argparse.Namespace(**vars(a))
    b.helper = [x for x in a.helper if x not in away]
    b.computing = list(a.helper)  # one that is left out for now computes again later: it keeps no store
    b.split = a.split if not away or a.split in NAMED else None  # its numbers are for all of them
    if not ds:
        b.else_split = a.else_split if not away or a.else_split in NAMED else None
        b.first = a.first if a.first in b.helper else None
    b.mark = {} if a.dry_run else {MARK: os.urandom(8).hex()}  # by which the engines of this start are ended with it
    p = (deepseek if ds else qwen)(b, use)
    a.download = False  # once is enough
    env = rusting.card_env(use, dict(os.environ, **p["env"]))
    if p["env"]:
        print("env     : %s" % " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in p["env"].items()))
    helpers = p.get("helpers", [])
    streams = p.get("streams", [])
    for name, cmd in (("mount  ", p["mount"]), ("here   ", p["worker"]), *(("network", cmd) for _, *both in streams for cmd in both), *(("helper ", cmd) for _, cmd in helpers), ("store  ", p["store"][1] if p.get("store") else None), ("there  ", p["ssh"])):
        if cmd:
            print("%s : %s" % (name, " ".join(map(shlex.quote, cmd))), flush=True)
    if a.dry_run:
        return False
    os.path.isfile(rusting.BIN) or rusting.die("not built yet: bin/bun-engine rusting build")
    mounted, store, engine, guard = False, None, None, None  # guard: beside the engine on the other PC
    children, flows, busy = [], [], {}  # flows: the connections through which helpers read the model

    def left(n):
        """the helper that ended because of a game, if one did"""
        for c, (pc, _) in zip(children[1:], helpers[:n]):
            if pc in busy or c.poll() == BUSY:
                away[pc] = busy.get(pc, "a game")
                print("game    : %s on %s: it is left out until it is over" % (away[pc], pc), flush=True)
                return True
        return False

    try:
        mounted = bool(p["mount"]) and mount(a, p)
        os.path.isfile(p["here"] + "/" + p["file"]) or rusting.die(p["missing"] % p["file"])
        wait_free(PORT) or print("warning : port %d is still taken on this PC" % PORT, flush=True)  # a worker that just ended may still hold it
        # in a session of their own: Ctrl-C reaches this script alone, which then ends them in order
        children.append(subprocess.Popen(p["worker"], env=env, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True))
        listening(children[0], children[0].stderr) or rusting.die("the worker on this PC did not start")
        rusting_stream.start(streams, flows, listening)
        for pc, cmd in helpers:
            children.append(subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True))
            if not listening(children[-1], children[-1].stdout, pc, busy):
                time.sleep(1)
                if left(len(children) - 1):
                    return True
                rusting.die("the worker on %s did not start" % pc)
        store = Store(*p["store"]) if p.get("store") else None  # not one of the children: nothing waits for it
        guard = guarding.watch_other(sys.modules[__name__], b, busy) if spare else None
        children.append(engine := without_noise(p["ssh"]))
        threading.Thread(target=tell_ready, args=("http://127.0.0.1:%d/v1" % a.port, children[-1]), daemon=True).start()
        stopped = watched(a, away, children + flows, busy, here)
        if stopped and b.other not in busy:
            return True
        time.sleep(2)  # a game: the engine may fail before the helper's word is here
        if spare and guarding.taken_over(sys.modules[__name__], b, away, busy, here):
            return True
        if left(len(helpers)):
            return True
        rusting.die(why_ended(a, children, helpers, flows))
    except KeyboardInterrupt:
        print("stopping", flush=True)
        return False
    finally:
        # Ctrl-C or "stop" again must not leave workers behind (a killed parent sends its SIGTERM once for each of its threads)
        was = [(s, signal.signal(s, lambda *_: told.append(1))) for s in (signal.SIGINT, signal.SIGTERM)]
        if here and here.why:
            guarding.end_now()
        rusting_stream.stop(children[::-1] + flows[::-1] + ([guard] if guard else []))
        if store:
            store.stop()
        if mounted:
            unmount(p["here"])
        end_round(b, [pc for pc, _ in helpers[:max(len(children) - 1, 0)]], engine)  # last: "stop" kills a cluster that waits long for a PC
        for s, handler in was:
            signal.signal(s, handler)


if __name__ == "__main__":
    cluster(sys.argv[1:])
