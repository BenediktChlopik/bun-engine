#!/usr/bin/env python3
"""A helper of "cluster --rusting" without the model's files reads its layers from the PC that has them, once, as the PC that starts the cluster
does (#113). Nothing is stored on its disk.

The helper needs no key for the PC with the files: the starting PC connects to both and joins the two connections. On one side runs the SFTP server
that every SSH server has, read-only; on the other sshfs, which speaks SFTP through its standard input and output ("passive") and shows the folder
below runs/. Run on the helper, by the cluster: rusting_stream.py FOLDER_OF_THE_MODEL"""
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)

import rusting

MARK = "stream:"  # before a file's name in the helper's worker command: it is in HERE
HERE = rusting.STATE + "/stream"
READY = "model files over the network"
# the server's place differs: what sshd uses itself (NixOS), then Debian and Ubuntu, Arch, Fedora. -R: read-only
SERVER = ("s=$(sed -n 's/^[Ss]ubsystem[[:space:]]*sftp[[:space:]]*\\([^[:space:]]*\\).*/\\1/p' /etc/ssh/sshd_config 2>/dev/null | head -n 1); "
          "for x in \"$s\" /usr/lib/openssh/sftp-server /usr/lib/ssh/sftp-server /usr/libexec/openssh/sftp-server /usr/libexec/sftp-server; do "
          "case \"$x\" in /*) [ -x \"$x\" ] && exec \"$x\" -R;; esac; done; echo 'no sftp-server found on this PC' >&2; exit 1")


def connection(pc, script):
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", pc, script]


def commands(other, pc, folder, there):
    """(PC, the command that hands the files out on OTHER, the one that shows FOLDER of it on the helper PC). THERE: makes a line of the repository
    there a script. What a shell or nix-shell prints there must not get among the data: it goes to the messages, and only sshfs has the real output"""
    line = "python3 scripts/launchers/rusting_stream.py %s >&3" % shlex.quote(folder)
    return pc, connection(other, SERVER), connection(pc, "exec 3>&1 1>&2; " + there(line))


def without_files(others, answers, name, docker, download):
    """the helpers that do not have the file NAME, as they said themselves; ends if one of them cannot read it over the network either"""
    lacking = [(x.other, t) for x, t in zip(others, answers) if t and (not t.get("have") or os.path.basename(t["model"]) != name)]
    for pc, t in lacking:
        get = "\"bin/bun-engine download %s\" there, or --download here" % download
        if pc in docker:
            rusting.die("no %s on %s, and a Docker container cannot mount it over the network: %s" % (name, pc, get))
        if not t.get("sshfs"):
            rusting.die("no %s on %s. It can read it over the network with sshfs, which is not there either (Ubuntu: apt install sshfs). Or: %s" % (name, pc, get))
        print("network : %s has no %s: it reads its layers from the PC with the files, once, through this one" % (pc, name), flush=True)
    return [pc for pc, _ in lacking]


def start(streams, running, listening):
    """starts STREAMS (from commands()) one after the other and adds their processes to RUNNING; LISTENING: passes the messages of one on"""
    import share
    ends = {"start_new_session": True, "preexec_fn": share.with_us}  # Ctrl-C reaches the launcher alone; both end with it, also if it is killed
    for pc, give, take in streams:
        source = subprocess.Popen(give, stdin=subprocess.PIPE, stdout=subprocess.PIPE, **ends)
        running.append(source)
        running.append(subprocess.Popen(take, stdin=source.stdout, stdout=source.stdin, stderr=subprocess.PIPE, text=True, errors="replace", **ends))
        source.stdin.close()  # only the two of them hold the ends now: when one stops, the other does
        source.stdout.close()
        if not listening(running[-1], running[-1].stderr, pc, word=READY):
            rusting.die("%s cannot read the model over the network (above). \"bin/bun-engine download\" there, or --download here, puts it on its disk" % pc)


def stop(processes, wait=20):
    for c in processes:
        if c.poll() is None:
            c.terminate()
            try:
                c.wait(wait)
            except subprocess.TimeoutExpired:
                c.kill()
                c.wait()


def unmount():
    tool = shutil.which("fusermount3") or shutil.which("fusermount") or rusting.die("no fusermount: install fuse3")
    subprocess.run([tool, "-u", "-z", HERE], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def show(folder):
    """on the helper: FOLDER as HERE until the connection ends"""
    import share
    unmount()  # of a run that was cut off
    os.makedirs(HERE, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    child = subprocess.Popen(["sshfs", "cluster:" + folder, HERE, "-f", "-o", "passive,ro,kernel_cache,follow_symlinks"], preexec_fn=share.with_us)
    # this script must not keep the connection open when sshfs has ended
    for fd in (0, 1):
        os.dup2(2, fd)
    try:
        while child.poll() is None:
            try:
                if os.listdir(HERE):
                    print(READY + ", in " + HERE, file=sys.stderr, flush=True)
                    child.wait()
            except OSError:  # not yet
                pass
            time.sleep(0.2)
        sys.exit(child.returncode)
    finally:
        stop([child], 5)  # sshfs takes its folder away itself
        try:
            os.listdir(HERE)  # empty, or already that of a new start: not to be touched
        except OSError:
            unmount()


if __name__ == "__main__":
    show(sys.argv[1])
