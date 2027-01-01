#!/usr/bin/env python3
"""The connections and the ends of a cluster: a port that a worker of an earlier start still holds, the workers that a cluster ends by name when it
stops, "--direct" (the PC that runs the engine reaches a helper through SSH by itself) and what ssh says about an API that does not answer yet.
A part of rusting_cluster.py."""
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports as standard  # every standard port, in one place (scripts/tools/ports.py)

import rusting

HOLD = 15  # seconds a worker of an earlier start, or its connection, gets to let go of the port
MARK = "BUN_ENGINE_CLUSTER_RUN"  # in the environment of the engines of one start of a cluster, so that its end ends them and no others
# ssh's words for a forward whose far end does not listen. On the connection to the engine that is the API, before and after the engine listens
NOISE = re.compile(r"channel \d+: open failed: connect failed: Connection refused\s*$")


def port_free(port, ip="127.0.0.1"):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as the engine's own: a connection of an earlier run that is just closing does not count
        try:
            s.bind((ip, port))
        except OSError:
            return False
    return True


def wait_free(port, ip="127.0.0.1", wait=HOLD):
    """true once a worker can listen on IP:PORT, false if it still cannot after WAIT seconds"""
    until = time.monotonic() + wait
    while not port_free(port, ip):
        if time.monotonic() > until:
            return False
        time.sleep(0.2)
    return True


def established(port, tables=("/proc/net/tcp", "/proc/net/tcp6"), state="01"):
    """whether a TCP connection to PORT of this PC is open (state "0A": whether somebody listens there)"""
    for table in tables:
        try:
            with open(table) as f:
                rows = [x.split() for x in f.read().splitlines()[1:]]
        except OSError:
            continue
        if any(len(r) > 3 and r[1].endswith(":%04X" % port) and r[3] == state for r in rows):
            return True
    return False


def words_of(pid, what="cmdline"):
    try:
        with open("/proc/%s/%s" % (pid, what), "rb") as f:
            return f.read().decode(errors="replace").split("\0")
    except OSError:
        return None


def left_workers(addr):
    """the process numbers of engine workers of this checkout that were started for ADDR (IP:PORT). "docker exec" hands no signal on, so the worker of a cluster whose
    connection ended stays in its container, and the next start cannot listen (issue #101: ten starts in a row failed)"""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        words = words_of(pid) or []
        if rusting.BIN in words[:2] and "rpc-worker" in words and addr in words:
            found.append(int(pid))
    return found


def marked(mark):
    """the engines of this checkout (rpc-worker or serve) that carry MARK=mark"""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        words = words_of(pid) or []
        if rusting.BIN in words[:2] and ("rpc-worker" in words or "serve" in words) and "%s=%s" % (MARK, mark) in (words_of(pid, "environ") or []):
            found.append(int(pid))
    return found


def alive(pid, was):
    """whether PID, whose command line was WAS, has not ended yet. While a process ends, its command line is empty already and it may still hold its port"""
    now = words_of(pid)
    if now is None or now not in (was, [""]):
        return False
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rpartition(") ")[2][:1] != "Z"
    except OSError:
        return False


def end_processes(pids, ports=(), wait=HOLD):
    """SIGTERM to PIDS, then wait until they are gone and PORTS ((ip, port)) are free; SIGKILL to those that are not after WAIT seconds.
    False if something is left"""
    was = {pid: words_of(pid) for pid in pids}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, words in was.items():
            if words and alive(pid, words):
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
        until = time.monotonic() + wait
        while time.monotonic() < until:
            if not any(words and alive(pid, words) for pid, words in was.items()) and all(port_free(port, ip) for ip, port in ports):
                return True
            time.sleep(0.2)
    return False


def end_leftovers(ip, port, wait=HOLD):
    """before a worker starts in a container: ends those of an earlier start that nobody is connected to, and waits until the port can be taken"""
    until = time.monotonic() + wait
    while established(port):  # of a cluster that ended a moment ago: its connection is still closing
        if time.monotonic() > until:
            return print("leftover: somebody is still connected to port %d after %d s: nothing is ended" % (port, wait), flush=True)
        time.sleep(0.2)
    left = left_workers("%s:%d" % (ip, port))
    for pid in left:
        print("leftover: the worker of an earlier start still holds port %d, ended (process %d)" % (port, pid), flush=True)
    if not end_processes(left, [(ip, port)], wait):
        print("leftover: port %d is still taken, by a program that is no worker of this repository or does not end" % port, flush=True)


def end_run(mark):
    """on a PC of a cluster that has stopped ("--end-run MARK"): ends its engines that still run. "docker exec" does not do that by itself"""
    end_processes(marked(mark)) or sys.exit(1)


def end_there(commands, wait=45):
    """[(PC, the command that runs "--end-run" there)], all at once"""
    def one(pc, cmd):
        try:
            failed = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=wait, start_new_session=True).returncode
        except (OSError, subprocess.TimeoutExpired):
            failed = True
        if failed:
            print("warning : %s was not told to end its engine: if the next start says the port is taken, end \"rustingstrata\" there" % pc, flush=True)

    threads = [threading.Thread(target=one, args=x) for x in commands]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def direct(argv):
    """on the PC that runs the engine: "--direct PORT DEST [USER@]PC ... -- ENGINE COMMAND". For each helper an SSH forward from 127.0.0.1:PORT of this PC to
    its worker at DEST, then this process becomes the engine. With this PC's own SSH key and settings; the forwards end with the engine"""
    import share
    cut = argv.index("--")
    spec, run = argv[:cut], argv[cut + 1:]
    for port, dest, pc in zip(spec[::3], spec[1::3], spec[2::3]):
        if pc.startswith("-") or not wait_free(int(port)):  # the connection of an earlier start may still be closing
            rusting.die("--direct: %s" % ("not a PC: " + pc if pc.startswith("-") else "port %s is taken on this PC" % port))
        child = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                                  "-L", "127.0.0.1:%s:%s:%d" % (port, dest, standard.WORKER), pc], stdin=subprocess.DEVNULL, preexec_fn=share.with_us)
        until = time.monotonic() + 30
        while not established(int(port), state="0A"):
            if child.poll() is not None or time.monotonic() > until:
                rusting.die("--direct: no SSH connection from this PC to %s (above)" % pc)
            time.sleep(0.1)
        print("direct  : the engine reaches %s through SSH from its own PC" % pc, flush=True)
    sys.stdout.flush()
    os.execvp(run[0], run)


def without_noise(cmd):
    """starts CMD, the connection to the engine, and hands on what it says on stderr without NOISE: "cluster tune" took such a line for why a start failed"""
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")  # in this session: a closed terminal ends it

    def read():
        for line in child.stderr:
            if not NOISE.match(line):
                print(line, end="", file=sys.stderr, flush=True)

    child.said = threading.Thread(target=read, daemon=True)
    child.said.start()
    return child
