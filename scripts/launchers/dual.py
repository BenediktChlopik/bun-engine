#!/usr/bin/env python3
"""bin/bun-engine dual [--strata] [--board-port N] [--board-cores N] [--dry-run] [cluster options, e.g. --ctx 32768 --mtp]

Two independent servers instead of one shared model, so that GPUs and boards never wait for each other:
  GPU server     bin/bun-engine cluster without boards, port 8080 (--port). --strata: Strata instead, with the settings that
                 "strata tune" found, or else as "strata run" starts it; the other options are then those of "strata run"
  board server   scripts/start_server.sh on CARDS boards with AitherZeal, port 8081 (--board-port)
One chat does not get faster. It pays off when two requests run at the same time, e.g. a chat and a background agent.
Every physical CPU core belongs to one server only (--board-cores, default half). Ctrl-C stops both.
Measure: bin/bun-engine bench http://127.0.0.1:8080 --with http://127.0.0.1:8081
"""
import glob
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports  # every standard port, in one place (scripts/tools/ports.py)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GPU = shlex.split(os.environ.get("DUAL_GPU_LAUNCH", "")) or [ROOT + "/bin/bun-engine", "cluster", "--llama"]  # the tests replace both
TUNED = (os.environ.get("STRATA_DIR") or ROOT + "/runs/strata") + "/start-tuned.sh"
BOARD = shlex.split(os.environ.get("DUAL_BOARD_LAUNCH", "")) or [ROOT + "/scripts/start_server.sh", "fg"]
# pinned experts + margin (cluster.py), working set of the board server (docs/server.md), its n-gram table in the page cache
RAM_GIB = 18 + 12 + 13


def say(text):
    print(text, flush=True)


def cores():
    """[(NUMA node, [logical CPUs])], one entry per physical core that this process may use"""
    allowed, found = os.sched_getaffinity(0), {}
    for line in subprocess.run(["lscpu", "-p=cpu,core,socket,node"], capture_output=True, text=True, check=True).stdout.splitlines():
        if not line.startswith("#"):
            cpu, core, sock, node = line.split(",")
            if int(cpu) in allowed:
                found.setdefault((int(sock or 0), int(core)), (int(node or 0), []))[1].append(int(cpu))
    return [found[k] for k in sorted(found)]


def board_node():
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        try:
            if open(d + "/vendor").read().strip() == "0x1172" and open(d + "/device").read().strip() == "0xe003":
                return max(0, int(open(d + "/numa_node").read()))
        except (OSError, ValueError):
            pass
    return 0


def split(all_cores, n, node):
    """(GPU server's cores, board server's cores): the boards get cores of their own socket first"""
    ranked = sorted(all_cores, key=lambda c: c[0] != node)
    return ranked[n:], ranked[:n]


def cpu_list(part):
    return ",".join(map(str, sorted(c for _, cpus in part for c in cpus)))


def busy(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def healthy(port):
    try:
        got = json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2))
        return got.get("status") == "ok" and got.get("loaded", True) is not False  # Strata: up, but still loading
    except Exception:
        return False


def stop(procs):
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(90)  # the board server parks its conversation on disk first
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def options(argv):
    """(the numbers that were given, --dry-run, the command of the GPUs' server, the words for it)"""
    argv, rest = list(argv), []
    if "-h" in argv or "--help" in argv:
        raise SystemExit(__doc__)
    opt, dry, gpu = {"--port": ports.ENGINE, "--board-port": ports.EMBED, "--board-cores": 0}, False, GPU
    while argv:
        k = argv.pop(0)
        if k == "--":
            rest += [k] + argv
            break
        if k in opt:
            if not argv or not argv[0].isdigit():
                raise SystemExit("dual: a number is missing at " + k)
            opt[k] = int(argv.pop(0))
        elif k == "--dry-run":
            dry = True
        elif k == "--strata":
            gpu = [TUNED] if os.path.exists(TUNED) else [ROOT + "/bin/bun-engine", "strata", "run"]
        else:
            rest.append(k)
    return opt, dry, gpu, rest


def serve(jobs):
    """both servers until one of them ends or somebody stops this script, which then stops both in order"""
    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    procs, ready = [], set()
    try:
        for name, p, env, cmd in jobs:
            # own session: Ctrl-C reaches only this script, which then stops both in order
            procs.append(subprocess.Popen(cmd, env=dict(os.environ, **env), start_new_session=True))
        while True:
            for (name, p, _, _), proc in zip(jobs, procs):
                if proc.poll() is not None:
                    raise SystemExit("dual: the server for the %s ended (exit code %d); stopping the other one" % (name, proc.returncode))
                if name not in ready and healthy(p):
                    ready.add(name)
                    say("ready   : %s, port %d" % (name, p))
            time.sleep(1)
    except KeyboardInterrupt:
        say("stopping both servers")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop(procs)


def main():
    opt, dry, gpu, rest = options(sys.argv[1:])
    port, board_port = opt["--port"], opt["--board-port"]
    cards = os.environ.get("CARDS", "0")
    if cards == "0":
        raise SystemExit("dual: no board (CARDS=0); without boards use bin/bun-engine cluster")
    if port == board_port:
        raise SystemExit("dual: both servers on port %d" % port)
    phys = cores()
    n = opt["--board-cores"] or len(phys) // 2
    if not 0 < n < len(phys):
        raise SystemExit("dual: %d physical core(s) cannot be shared as %d for the boards and the rest for the GPUs" % (len(phys), n))
    for p in (port, board_port):
        if not dry and busy(p):
            raise SystemExit("dual: port %d is in use" % p)

    gpu_part, board_part = split(phys, n, board_node())
    host = os.environ.get("Q4_HOST", "127.0.0.1")
    gpu_env = dict(CARDS="0", THREADS=str(len(gpu_part)))
    images = os.environ.get("FPGA_IMAGES") or ROOT + "/runs/fpga-images-rebal"
    try:
        fitted = json.load(open(images + "/board.json"))
    except (OSError, ValueError):
        fitted = {}
        if "DUAL_BOARD_LAUNCH" not in os.environ:
            if not dry and not os.path.isdir(images):
                raise SystemExit("dual: no images for the boards in %s: CARDS=%s bin/bun-engine fpga pack" % (images, cards))
            say("note    : the images are not from \"bin/bun-engine fpga pack\", which fits the boards' share of the work to this CPU")
    if fitted and str(fitted.get("cards")) != cards:
        raise SystemExit("dual: the images are for %s board(s): CARDS=%s bin/bun-engine fpga pack" % (fitted.get("cards"), cards))
    logical = sum(len(c) for _, c in board_part)
    # NUMA=off: start_server.sh would otherwise bind to the whole socket and undo the split
    board_env = dict(CARDS=cards, BACKEND="fpga", GPU="0", NUMA="off", HOST=host, PORT=str(board_port),
                     THREADS=str(logical if fitted.get("all_threads") else n), PREFILL_THREADS=str(logical))
    jobs = [("GPUs", port, gpu_env, ["taskset", "-c", cpu_list(gpu_part)] + gpu + ["--port", str(port)] + rest),
            ("boards", board_port, board_env, ["taskset", "-c", cpu_list(board_part)] + BOARD)]
    ram = int(re.search(r"MemTotal:\s+(\d+)", open("/proc/meminfo").read())[1]) / 2**20
    if ram < RAM_GIB:
        say("warning : %.0f GiB of RAM; both servers want about %d GiB, with less they read from disk and get slow" % (ram, RAM_GIB))
    for name, p, env, cmd in jobs:
        say("%-8s: http://%s:%d/v1, %s physical cores" % (name, host, p, env["THREADS"]))
        say("command : %s %s" % (" ".join("%s=%s" % kv for kv in env.items()), shlex.join(cmd)))
    if not dry:
        serve(jobs)


if __name__ == "__main__":
    main()
