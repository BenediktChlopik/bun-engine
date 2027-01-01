#!/usr/bin/env python3
"""bin/bun-engine cluster --rusting and --deepseek with stand-ins for ssh, sshfs, the engine and nvidia-smi: what runs where, and that all
of it ends. No network, no GPU, no model. What the two engines compute together is checked by the engine's own tests with our patches
(tests/rpc.rs through tests/standin_cuda/run.py for Qwen4, tests/deepseek_synthetic.rs for DeepSeek)."""
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
QWEN = "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
ENGINE = '''#!%s
import os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
print(" ".join(args) + " card=" + os.environ.get("CUDA_VISIBLE_DEVICES", "") + " " + " ".join("=".join(x) for x in sorted(os.environ.items()) if x[0].startswith("STRATA_")),
      file=open(os.environ["LOG"], "a"), flush=True)
if os.environ.get("HOLDS"):  # a worker that takes its port; "stubborn": SIGTERM does not end it
    import signal, socket
    if os.environ["HOLDS"] == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    host, port = args[args.index("--addr") + 1].split(":")
    held = socket.create_server((host, int(port)))
    print("held", flush=True)
    time.sleep(60)
if os.environ.get("SLOW_END"):  # an engine that needs a moment to let go of its card
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (time.sleep(2), os._exit(0)))
if args[0] == "rpc-worker":
    if os.environ.get("WORKER_FAILS"):
        sys.exit("error: no card")
    print("[12:00:00] listening on 127.0.0.1:50052", file=sys.stderr, flush=True)
    time.sleep(60)
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a): pass
host, port = args[args.index("--addr") + 1].split(":")
HTTPServer((host, int(port)), H).serve_forever()
''' % sys.executable
failed = []


# a stand-in for kv_store.py on its PC: a game takes the card and gives it back (one STAT after each line), then it ends
STORE = '''#!%s
import socket, struct, sys
s = socket.create_server(("127.0.0.1", 50070))
for line, gib in (("listening on 127.0.0.1:50070, 11.0 GiB for chats put aside (card and RAM)", 11),
                  ("card freed for a game: 0 chats stay in RAM", 8), ("card taken back", 11)):
    print(line, flush=True)
    c = s.accept()[0]
    c.recv(29)
    c.sendall(struct.pack("<BQQQ", 0, 16, gib << 30, 0))
    c.close()
sys.exit("error: the stand-in ends")
''' % sys.executable


# a stand-in for "ssh -N -L 127.0.0.1:PORT:...": it listens on PORT until it is ended
FORWARD = '''#!%s
import signal, socket, sys
host, port = sys.argv[sys.argv.index("-L") + 1].split(":")[:2]
s = socket.create_server((host, int(port)))
signal.pause()
''' % sys.executable


def memory_split():
    """by_memory of the launcher for a few sets of cards"""
    code = ("import sys, json; sys.path[:0] = [%r]; import script_folders; from rusting_cluster import by_memory as m; "
            "print(json.dumps([m(['GTX 1660', 'RTX 3060', 'RTX 2060'], [6144, 12288, 6144]), m(['GTX 1660', 'GTX 1660', 'RTX 3060'], [6144, 6144, 12288]), "
            "m(['RTX 2060', 'RTX 2060'], [6144, 6144]), m(['GTX 1660', 'unknown'], [6144, 6144])]))") % os.path.join(ROOT, "scripts")
    return json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout or "null")


def drive_words():
    """rusting_drive.slow() for a made-up table of mounts and two made-up drives"""
    import tempfile as t
    sys.path[:0] = [os.path.join(ROOT, "scripts", "launchers")]
    import rusting_drive
    with t.TemporaryDirectory() as d:
        mounts = [("8:1", "/", "ext4", "/dev/sda1"), ("8:16", "/disk", "xfs", "/dev/sdb"), ("0:40", "/win", "fuseblk", "/dev/sdc1"),
                  ("0:41", "/mnt/user", "fuse.shfs", "shfs"), ("0:42", "/net my", "cifs", "//nas/models")]
        with open(d + "/mountinfo", "w") as f:
            f.writelines("1 0 %s / %s rw - %s %s rw\n" % (device, point.replace(" ", "\\040"), kind, source) for device, point, kind, source in mounts)
        for device, spins in (("8:1", "0"), ("8:16", "1")):
            os.makedirs(d + "/dev/block/%s/queue" % device)
            script(d + "/dev/block/%s/queue/rotational" % device, spins + "\n")
        return [rusting_drive.slow(p, d + "/mountinfo", d) for p in ("/home/m.gguf", "/disk/m.gguf", "/win/m.gguf", "/mnt/user/m.gguf", "/net my/m.gguf")]


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def gone(words, wait=10):
    """no process with these words in its command line runs any more, at the latest after WAIT seconds"""
    end = time.time() + wait
    while subprocess.run(["pgrep", "-f", words], stdout=subprocess.DEVNULL).returncode == 0:
        if time.time() > end:
            return False
        time.sleep(0.1)
    return True


def started(log):
    """[(process number, its environment)] of everything that this check started with that log"""
    found = []
    for e in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open("/proc/%s/environ" % e, "rb") as f:
                words = f.read().split(b"\0")
        except OSError:
            continue
        if ("LOG=" + log).encode() in words:
            found.append((int(e), words))
    return found


def settled(log, wait=30):
    """waits until no process carries the mark of a cluster that this check started: what ends with the launcher ("PR_SET_PDEATHSIG") ends a moment
    later, and the next start would say "already running" on a busy PC"""
    end = time.time() + wait
    while time.time() < end and any(x.startswith(b"BUN_ENGINE_SERVER=") for _, words in started(log) for x in words):
        time.sleep(0.1)


def end_all(log, late):
    """a cluster that does not get ready: ends all that was started for it, so that the check fails with what was said and does not hang (900 s on GitHub)"""
    late.append(1)
    for pid, _ in started(log):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def free_port():
    """a port that nobody holds now. A fixed one lies in the range from which programs get theirs, and two runs of this check then wait for each other's"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def script(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o755)


with tempfile.TemporaryDirectory() as d:
    home, state, log = d + "/home", d + "/state", d + "/log"
    os.makedirs(home + "/models with space")
    os.makedirs(home + "/q4")
    os.makedirs(d + "/bin")
    os.symlink(ROOT, home + "/bun-engine")
    for name in (MODEL, "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"):
        open(home + "/models with space/" + name, "w").close()
    for name in (QWEN, QWEN.replace("00001", "00002")):
        open(home + "/q4/" + name, "w").close()
    script(d + "/engine", ENGINE)
    script(d + "/store", STORE)
    script(d + "/forward", FORWARD)
    # this PC has a GTX 1660 (or CARD_HERE), the other one an RTX 2060
    script(d + "/bin/nvidia-smi", "#!/bin/sh\nif [ \"$THERE\" = gaming ]; then card='NVIDIA GeForce RTX 3060, 12288'; elif [ -n \"$THERE\" ]; then card='NVIDIA GeForce RTX 2060, 6144'; else card=${CARD_HERE:-NVIDIA GeForce GTX 1660, 6144}; fi\n"
           "case \"$*\" in *index*) echo \"0, $card\";; *) echo \"$card\";; esac\n")
    # the other PC is this one, seen from its home folder; ssh hands its last argument to a shell there
    # ssh takes no environment along: the mark of the server here must not be on the processes "there", or "already running" counts one that still ends
    script(d + "/bin/ssh", '#!/bin/sh\nunset BUN_ENGINE_SERVER\necho "ssh $*" >> "$LOG"\nfor last; do :; done\ncase "$*" in "-N "*) exec "' + d + '/forward" "$@";; *"ConnectTimeout=5 me@gaming true") [ -n "$NO_DIRECT" ] && exit 255;; "-tt "*"rusting run"*) [ -n "$NOISY" ] && printf "channel 2: open failed: connect failed: Connection refused\\nchannel 3: open failed: other words\\n" >&2;; esac\ncase "$last" in *"test -f scripts/servers/kv_store.py"*) last=$(printf %s "$last" | sed "s|test -f scripts/servers/kv_store.py|true|");; esac\ncase "$last" in *sftp-server*) exec cat;; *"kv_store.py --port"*) exec "' + d + '/store";; *"bun-engine download"*) [ -n "$FULL_DISK" ] && case "$*" in *me@gaming*) exit 1;; *) exit 0;; esac;; esac\ncase "$*" in *me@gaming*) there=gaming; export SHARE_DIR="$HOME/share-gaming"; export RUSTING_DIR="$RUSTING_DIR-gaming"; [ -n "$GAMING_EMPTY" ] && export RUSTING_MODEL="/nowhere/${RUSTING_MODEL##*/}";; *) there=1;; esac\ncd "$HOME" && export THERE=$there RUSTING_RAM_KB=${RAM_THERE_KB:-16000000} RUSTING_AVAIL_KB=${AVAIL_THERE_KB:-14000000} || exit 1\ncase "$SURVIVES $last" in "1 "*"--worker"*) setsid sh -c "$last" & wait; exit;; esac\nexec sh -c "$last"\n')
    script(d + "/bin/sshfs", '#!/bin/sh\necho "sshfs $*" >> "$LOG"\ncase "$1" in *missing*) exit 1;; esac\n[ -n "$NO_READING" ] && [ "$THERE" = gaming ] && exit 1\ncd "$HOME" && cp "${1#*:}"/* "$2"\n# "passive": it stays until the connection ends\ncase "$*" in *passive*) trap "rm -f \\"$2\\"/*; exit 0" TERM; exec 3<&0; cat <&3 > /dev/null & wait; rm -f "$2"/*;; esac\n')
    script(d + "/bin/fusermount3", '#!/bin/sh\necho "fusermount3 $*" >> "$LOG"\nrm -f "$2"/*\n')
    env = dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], HOME=home, RUSTING_DIR=state, RUSTING_BIN=d + "/engine", LOG=log, IN_NIX_SHELL="1", BUN_ENGINE_FREE_GIB="60", POOL_PCS=d + "/pcs.json",
               RUSTING_MODEL=home + "/q4/" + QWEN, RUSTING_RAM_GIB="16",
               BUN_ENGINE_STATE=d + "/cli")  # its own: a "cluster" of another check, or a real one here, is none of this
    env.pop("DEEPSEEK_DIR", None)
    port = str(free_port())

    def run(*words, **extra):
        open(log, "w").close()
        r = subprocess.run([ROOT + "/bin/bun-engine", "cluster", "--port", port, *words], env=dict(env, **extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        return r.returncode, r.stdout, open(log).read()

    def live(*words, **extra):
        """start it, wait until the API answers, press Ctrl-C: (what it printed, what ran, the engines that are left)"""
        open(log, "w").close()
        p = subprocess.Popen([ROOT + "/bin/bun-engine", "cluster", "--port", port, *words], env=dict(env, **extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        out, late = "", []
        watchdog = threading.Timer(200, end_all, (log, late))
        watchdog.start()
        for line in p.stdout:
            out += line
            if line.startswith("ready"):
                break
        watchdog.cancel()
        if late:
            check("a cluster is ready within 200 s: " + " ".join(words), False, out + open(log).read())
        did = open(log).read()
        os.killpg(p.pid, signal.SIGINT)
        out += p.communicate(timeout=60)[0]
        settled(log)
        return out, did + "\nafter Ctrl-C:\n" + open(log).read()[len(did):], subprocess.run(["pgrep", "-f", d + "/engine"], stdout=subprocess.PIPE, text=True).stdout, p.returncode

    # DeepSeek
    ds = ("--deepseek", "me@laptop", "--dir", "models with space")
    code, out, did = run(*ds, "--dry-run", "--layers", "8", Q4_HOST="0.0.0.0")
    check("deepseek --dry-run: shows the three commands and starts none", code == 0 and not did and all(x in out for x in ("mount   : sshfs", "here    : ", "there   : ssh")), out)
    check("deepseek: --layers and Q4_HOST reach the commands", "--split 8,32" in out and "-L 0.0.0.0:%s:127.0.0.1:%s" % (port, port) in out, out)
    # quoted when a name needs it, as an IPv6 address does: env STRATA_ALLOWED_HOSTS=a,b or env 'STRATA_ALLOWED_HOSTS=a,[fe80::1]'
    check("... and the engine there answers under this PC's names (#46)", "env" in out and "STRATA_ALLOWED_HOSTS=" in out, out)
    code, out, did = run(*ds, "--layers", "9", "--dry-run")
    check("deepseek: a layer where the model cannot be cut is refused", code != 0 and "invalid choice" in out, out)
    code, out, did = run(*ds, "--copy", home + "/models with space", "--dry-run")
    check("deepseek --copy: no mount, the worker reads the copy", code == 0 and "mount" not in out and "/models with space/" + MODEL in out, out)
    code, out, did = run("--deepseek", "me@laptop", "--dir", "missing")
    check("deepseek: a folder that is not there is named, and nothing starts", code != 0 and "sshfs does not reach" in out and "rpc-worker" not in did, out + did)
    code, out, did = run(*ds, WORKER_FAILS="1")
    check("deepseek: a worker that ends stops everything, unmounted", code != 0 and "worker on this PC did not start" in out and "serve" not in did and "fusermount3 -u" in did, out + did)
    out, did, left, code = live(*ds)
    worker = next((x for x in did.splitlines() if x.startswith("rpc-worker")), "")
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("deepseek: both engines run and the API answers here", "ready   : http://127.0.0.1:%s/v1" % port in out, out + did)
    check("deepseek, this PC: a worker on 127.0.0.1 with the mounted model", "--addr 127.0.0.1:50052 --model %s/other-pc/%s card=0" % (state, MODEL) in worker, did)
    check("deepseek, the other PC: the model and the Engram table of its folder, and the worker", "--model %s/models with space/%s" % (home, MODEL) in serve
          and "--ple %s/models with space/" % home in serve and "--rpc 127.0.0.1:50052" in serve, did)
    check("deepseek: Ctrl-C ends both engines and unmounts", code == 0 and not left and "fusermount3 -u" in did, out + did + left)
    # a third PC computes layers in the middle
    both = "--rpc 127.0.0.1:50052,127.0.0.1:50053"
    code, out, did = run(*ds, "--helper", "me@gaming", "--split", "8,12,20", "--dry-run")
    check("deepseek --helper --dry-run: two workers for the engine, the layers as given, nothing asked", code == 0 and not did and "helper  : ssh" in out
          and both in out and "--split 8,12,20" in out, out + did)
    for words, word in ((("--split", "8,32"), "3 numbers"), (("--layers", "8"), "--layers is for two PCs")):
        code, out, did = run(*ds, "--helper", "me@gaming", *words, "--dry-run")
        check("deepseek --helper %s is refused" % words[0], code != 0 and word in out, out)
    files = home + "/ds-gaming"
    os.makedirs(files)
    for i in range(5):
        open(files + "/" + MODEL.replace("00001", "%05d" % (i + 1)), "w").close()
    for name, folder, path in (("its own files", files, files + "/" + MODEL), ("the network", home + "/nothing", state + "-gaming/stream/" + MODEL)):
        out, did, left, code = live(*ds, "--helper", "me@gaming", DEEPSEEK_DIR=folder)
        workers = [x for x in did.splitlines() if x.startswith("rpc-worker")]
        serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
        check("deepseek --helper from %s: two workers and the engine run, and Ctrl-C ends all three" % name, len(workers) == 2 and both in serve
              and any("--model %s card=0" % path in x for x in workers) and "ready   : " in out and code == 0 and not left, out + did + left)

    # Qwen4
    q = ("--rusting", "me@laptop")
    code, out, did = run(*q, "--dry-run")
    check("rusting --dry-run: shows the commands, starts nothing and asks the other PC nothing", code == 0 and not did and "<its model folder>" in out and "--parallel 4" in out
          and "--kv q4 --kv-host all" in out and "STRATA_KV_STEPS=1" in out and "STRATA_PF_LEND" not in out, out + did)
    code, out, did = run(*q, "--other", "flash-next-iq3xxs", "--dry-run")
    there = out.split("there   : ")[-1]
    check("rusting --other: Flash-Next over the network, one chat of 8192 tokens, none of Qwen4's switches", code == 0 and not did and "--other flash-next-iq3xxs" in there
          and "--ctx 8192 --chunk 512" in there and "Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" in out and "--parallel" not in out and "--kv" not in out
          and "STRATA_" not in out, out + did)
    r = subprocess.run([sys.executable, ROOT + "/scripts/launchers/rusting.py", "run", "--other", "flash-next-iq3xxs", "--rpc", "127.0.0.1:50052", "--ctx", "8192", "--chunk", "512",
                        "--split", "40,60", "--dry-run"], capture_output=True, text=True, timeout=60)
    check("... the engine there takes the worker, and of the network switches only that it ends with it", r.returncode == 0 and "--rpc 127.0.0.1:50052" in r.stdout
          and "--chunk 512" in r.stdout and "--split 40,60" in r.stdout and "STRATA_RPC_EXIT=1" in r.stdout and "STRATA_RPC_AHEAD" not in r.stdout, r.stdout + r.stderr)
    check("... what is Qwen4's is refused", all(run(*q, "--other", "flash-next-iq2xs", "--dry-run", *x)[0] != 0 for x in
          (("--users", "4"), ("--kv-store", "me@gaming"), ("--endless",), ("--split", "memory"))))
    code, out, did = run(*q, "--dry-run", RUSTING_RAM_GIB="7.5")
    code2, out2, _ = run(*q, "--dry-run", "--users", "4", RUSTING_RAM_GIB="7.5")
    check("rusting: with too little RAM for four chats fewer are taken, and it is said; a typed number wins", code == 0 == code2 and "--parallel 3" in out
          and "chats   : 3 at once, not 4" in out and "--parallel 4" in out2 and "chats   :" not in out2, out + out2)
    code, out, did = run(*q, "--dry-run", "--", "--set", "STRATA_RPC_HISTORY=0", "--threads", "6")
    check("rusting: what follows \"--\" goes to \"rusting run\" on the other PC", code == 0 and "--parallel 4 --set STRATA_RPC_HISTORY=0 --threads 6" in out, out)
    code, out, did = run(*q, "--dry-run", "--users", "1", "--split", "40,60", "--ctx", "32768", "--chunk", "512")
    check("rusting: --users 1 leaves the drafts on, --split, --ctx and --chunk reach the other PC; a short window stays on the card",
          code == 0 and "--parallel" not in out and "--split 40,60" in out and "--ctx 32768 --chunk 512" in out and "--kv-host" not in out, out)
    code, out, did = run(*q, "--dry-run", "--chunk", "dynamic")
    check("rusting: --chunk dynamic (as one PC alone uses it) becomes the size all PCs read", code == 0 and "--chunk 512" in out and "read pieces of one size" in out, out)
    code, out, did = run(*q, "--dry-run", "--threads-on", "here=5", "--margin-on", "me@laptop=256", "--threads-on", "me@laptop=7")
    lines = {x.split(":")[0].strip(): x for x in out.splitlines() if ":" in x}
    check("rusting: --threads-on and --margin-on reach the engine of that PC only", code == 0 and "--threads 5" in lines.get("here", "") and "--threads 7" in lines.get("there", "")
          and "--vram-margin 256" in lines.get("there", "") and "--threads 7" not in lines.get("here", "") and "--vram-margin" not in lines.get("here", ""), out)
    code, out, did = run(*q, "--dry-run", "--helper", "me@gaming", "--stages")
    lines = {x.split(":")[0].strip(): x for x in out.splitlines() if ":" in x}
    check("rusting: --stages switches the engine of the other PC on, with three PCs", code == 0 and "STRATA_RPC_STAGES=1" in lines.get("there", "") and "STAGES" not in lines.get("helper", ""), out)
    code, out, did = run(*q, "--dry-run", "--stages")
    code2, out2, _ = run(*q, "--dry-run", "--helper", "me@gaming", "--stages", "--endless")
    check("rusting: --stages is refused with two PCs only, and with --endless", code != 0 != code2 and "three PCs or more" in out and "three PCs or more" in out2, out + out2)
    code, out, did = run(*q, "--dry-run", "--endless")
    check("rusting: --endless reaches the engine that has the answers", code == 0 and "--parallel 4 --endless" in out, out)
    code, out, did = run(*q, "--dry-run", "--chat-modes", "normal")
    code2, out2, _ = run(*q, "--dry-run", "--helper", "me@gaming", "--stages", "--chat-modes", "normal")
    check("rusting: --chat-modes reaches it too, and not together with --stages", code == 0 != code2 and "--chat-modes normal" in out and "--chat-modes or --hand-over" in out2, out + out2)
    code, out, did = run("--rusting", "me@laptop", "--repo", "nowhere")
    check("rusting: an other PC that does not answer is named, and nothing starts", code != 0 and "does not answer as expected" in out and "rpc-worker" not in did, out + did)
    out, did, left, code = live(*q)
    asked = next((x for x in did.splitlines() if x.startswith("ssh -o BatchMode=yes")), "")
    worker = next((x for x in did.splitlines() if x.startswith("rpc-worker")), "")
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("rusting: both engines run and the API answers here", "ready   : http://127.0.0.1:%s/v1" % port in out, out + did)
    check("rusting: the other PC is asked for its model and card first", "rusting model" in asked and "sshfs me@laptop:%s/q4 " % home in did, did)
    check("rusting: links in the model's folder are followed, as the one to the n-gram table of an Unsloth quant", "follow_symlinks" in did, did)
    check("rusting: the faster card gets more layers, and it is said", "layers  : 36 % here (NVIDIA GeForce GTX 1660), the rest there (NVIDIA GeForce RTX 2060)" in out and "--split 36,64" in serve, out + did)
    check("rusting, this PC: a worker with the mounted model and the window in RAM", "--addr 127.0.0.1:50052 --model %s/other-pc/%s --kv q4 --kv-host all card=0" % (state, QWEN) in worker, did)
    check("rusting, this PC: the worker has our switches for a small card, and none that is the main engine's", "STRATA_SAVED_HOST=1" in worker and "STRATA_KV_STEPS=1" in worker
          and not any(x in worker for x in ("STRATA_RPC_AHEAD", "STRATA_PF_LEND", "STRATA_KEEP_TURNS")), did)
    check("rusting, the other PC: its own file, the worker, four chats, fixed pieces, the window in RAM", "--model %s/q4/%s" % (home, QWEN) in serve and "--rpc 127.0.0.1:50052" in serve
          and "--parallel 4" in serve and "--chunk 512" in serve and "--kv q4" in serve and "--kv-host all" in serve and "--cache-ram" not in serve and "--mtp" not in serve, did)
    check("rusting, the other PC: the next piece of a prompt goes to this PC ahead, and its engine ends when this PC is lost", "STRATA_RPC_AHEAD=1" in serve and "STRATA_RPC_EXIT=1" in serve
          and "STRATA_RPC_HISTORY=1" in serve and not any(x in serve for x in ("STRATA_PF_LEND", "STRATA_PARALLEL_DRAFTS", "STRATA_KEEP_TURNS")), did)
    check("rusting: Ctrl-C ends both engines and unmounts", code == 0 and not left and "fusermount3 -u" in did, out + did + left)
    out, did, left, code = live(*q, "--copy", home + "/q4")
    worker = next((x for x in did.splitlines() if x.startswith("rpc-worker")), "")
    check("rusting --copy: no mount, the worker reads the copy", "\nsshfs " not in did and "--model %s/q4/%s" % (home, QWEN) in worker and not left, out + did)
    code, out, did = run(*q, "--copy", home + "/q4", "--dry-run", CARD_HERE="NVIDIA GeForce RTX 3060, 12288")
    check("rusting --dry-run with a 12 GB card here: nothing is known of the other PC, so the window as for 12 GB", code == 0 and "--kv q8" in out and "--kv-host" not in out, out)
    out, did, left, code = live(*q, "--copy", home + "/q4", CARD_HERE="NVIDIA GeForce RTX 3060, 12288")
    worker = next((x for x in did.splitlines() if x.startswith("rpc-worker")), "")
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("rusting, a large card here and a small one there: both engines get what the small one needs, our switches only the small one",
          "--kv q4 --kv-host all" in worker and "STRATA_KV_STEPS=1" in worker and "--kv q4" in serve and "--kv-host all" in serve and not left, out + did)
    out, did, left, code = live(*q, "--copy", home + "/q4", "--kv", "q8", "--users", "1", RUSTING_RAM_GIB="64", RAM_THERE_KB="16000000")
    worker = next((x for x in did.splitlines() if x.startswith("rpc-worker")), "")
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("rusting --kv q8 --users 1: both engines store the window that way, and one chat drafts", "--kv q8 --kv-host all" in worker and "--kv q8" in serve and "--mtp 1" in serve
          and "--parallel" not in serve and not left, out + did)
    out, did, left, code = live(*q, "--copy", home + "/q4", RUSTING_RAM_GIB="64", RAM_THERE_KB="16000000")
    worker = next((x for x in did.splitlines() if x.startswith("rpc-worker")), "")
    check("rusting, much RAM here and little there: the window of both as the PC with less needs it", "--kv q4 --kv-host all" in worker and not left, out + did)
    # a third PC computes layers in the middle
    three = (*q, "--helper", "me@gaming", "--copy", home + "/q4")
    code, out, did = run(*three, "--dry-run")
    check("rusting --helper --dry-run: a connection to each PC, two workers for the engine, nothing asked", code == 0 and not did and "helper  : ssh" in out
          and "127.0.0.1:50053:127.0.0.1:50052" in out and "--rpc 127.0.0.1:50052,127.0.0.1:50053" in out, out + did)
    out, did, left, code = live(*three)
    workers = [x for x in did.splitlines() if x.startswith("rpc-worker")]
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("rusting --helper: two workers and the engine run, and the API answers here", len(workers) == 2 and "ready   : http://127.0.0.1:%s/v1" % port in out, out + did)
    check("rusting --helper: the layers go by the speed of three cards, in the order this PC, helper, other PC", "--split 22,41,37" in serve
          and "22 %% here (NVIDIA GeForce GTX 1660), 41 %% on me@gaming (NVIDIA GeForce RTX 3060), 37 %% on me@laptop" % () in out, out + did)
    gaming = next((x for x in workers if "--model %s/q4/%s --kv" % (home, QWEN) in x and x.count("card=0") and "STRATA_RPC_AHEAD" not in x), "")
    check("rusting --helper: its worker reads its own file, stores the window as the others do, and gets worker switches only", gaming and "--kv q4 --kv-host all" in gaming
          and "STRATA_PF_LEND" not in gaming, did)
    check("rusting --helper: the engine reaches both workers, through this PC", "--rpc 127.0.0.1:50052,127.0.0.1:50053" in serve
          and "-R 127.0.0.1:50053:127.0.0.1:50053" in did and "-L 127.0.0.1:50053:127.0.0.1:50052" in did, did)
    check("rusting --helper: Ctrl-C ends all three", code == 0 and not left, out + did + left)
    # without the files there it reads them over the network, through this PC (#113)
    out, did, left, code = live(*three, GAMING_EMPTY="1")
    began = did.partition("\nafter Ctrl-C:")[0]
    stream = state + "-gaming/stream"
    check("rusting --helper: a helper without the model reads its layers over the network", "network : me@gaming has no " + QWEN in out and "ready   : " in out
          and any("--model %s/%s --kv" % (stream, QWEN) in x for x in began.splitlines() if x.startswith("rpc-worker")), out + did)
    check("... from the PC with the files, read-only, without a key on the helper", "sshfs cluster:%s/q4 %s -f -o passive,ro," % (home, stream) in began
          and any("me@laptop s=" in x and "sftp-server -R" not in x for x in began.splitlines()) and '"$x" -R' in began, did)
    # the script "there" sees a moment later than the launcher that the connection is gone, then it ends too
    check("... and Ctrl-C ends all of it, with nothing left on the helper", code == 0 and not left and not os.listdir(stream)
          and not subprocess.run(["pgrep", "-f", "sshfs cluster:" + home], stdout=subprocess.PIPE, text=True).stdout
          and gone("rusting_stream.py " + home), out + did + left)
    code, out, did = run(*three, GAMING_EMPTY="1", NO_READING="1")
    check("rusting --helper: one that cannot read over the network either is named, and no engine starts there", code != 0
          and "me@gaming cannot read the model over the network" in out and len([x for x in did.splitlines() if x.startswith(("rpc-worker", "serve"))]) == 1, out + did)
    code, out, did = run(*three, "--download", "--yes", GAMING_EMPTY="1", FULL_DISK="1", NO_READING="1")
    check("rusting --helper --download: a disk that is too full there is no end, it goes on over the network", "the download on me@gaming failed" in out
          and "network : me@gaming has no" in out, out)
    ask = "import sys, types; sys.path[:0] = [%r, %r]; import rusting_stream as r; r.without_files([types.SimpleNamespace(other='pc')], [{'model': '/x/m', 'sshfs': %%r}], 'm', %%r, 'NAME')" % (
        ROOT + "/scripts", ROOT + "/scripts/launchers")
    for name, sshfs, docker, word in (("in a container", "1", {"pc": 1}, "Docker container"), ("without sshfs", None, {}, "apt install sshfs")):
        r = subprocess.run([sys.executable, "-c", ask % (sshfs, docker)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        check("rusting --helper %s and without the model: it says what to do" % name, r.returncode != 0 and word in r.stdout and "download NAME" in r.stdout, r.stdout)
    code, out, did = run(*three, "--split", "40,60", "--dry-run")
    check("rusting: --split memory gives no card more layers than it holds: 6, 12 and 6 GB get 25, 47 and 28 %", memory_split() == [[25, 47, 28], [26, 26, 48], [50, 50], None], memory_split())
    check("rusting --helper: --split needs one number for each PC", code != 0 and "3 numbers" in out, out)
    code, out, did = run(*q, "--helper", "me@laptop", "--dry-run")
    check("rusting --helper: the other PC is not a helper as well", code != 0 and "none twice" in out, out)
    # a game on the helper: it is left out, and taken back when the game is over
    hold = home + "/share-gaming/hold/pause"
    os.makedirs(os.path.dirname(hold))

    def playing(on):
        if on:
            with open(hold, "w") as f:
                f.write('{"text": "a game is on", "until": null}')
        else:
            os.remove(hold)

    playing(True)
    out, did, left, code = live(*three)
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("rusting --helper: a helper on which a game runs is left out from the start", "without me@gaming: a game is on" in out and "--rpc 127.0.0.1:50052 " in serve
          and "--split 36,64" in serve and sum(x.startswith("rpc-worker") for x in did.splitlines()) == 1 and not left, out + did + left)
    playing(False)
    open(log, "w").close()
    p = subprocess.Popen([ROOT + "/bin/bun-engine", "cluster", "--port", port, *three], env=dict(env, CLUSTER_LOOK="1", CLUSTER_BACK="2"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    watchdog = threading.Timer(90, end_all, (log, []))
    watchdog.start()
    out, ready = "", []
    for line in p.stdout:
        out += line
        if line.startswith("ready"):
            ready.append(next((x for x in reversed(open(log).read().splitlines()) if x.startswith("serve")), ""))
            if len(ready) == 3:
                break
            playing(len(ready) == 1)
    did = open(log).read()
    os.killpg(p.pid, signal.SIGTERM)  # as "stop" and the pool end it
    out += p.communicate(timeout=60)[0]
    watchdog.cancel()
    left = subprocess.run(["pgrep", "-f", d + "/engine"], stdout=subprocess.PIPE, text=True).stdout
    both = "--rpc 127.0.0.1:50052,127.0.0.1:50053 "
    check("rusting --helper: a game that starts on the helper restarts the cluster without it", len(ready) == 3 and both in ready[0] and both not in ready[1]
          and "game    : a game is on on me@gaming" in out, out + did)
    check("rusting --helper: when the game is over the helper is taken back", len(ready) == 3 and both in ready[2] and "back    : me@gaming is free again" in out, out + did)
    check("rusting --helper: SIGTERM ends all engines too", p.returncode == 0 and not left, out + left)
    # a second SIGTERM while the first one is being obeyed (a tuner that is killed sends one for each of its threads)
    open(log, "w").close()
    p = subprocess.Popen([ROOT + "/bin/bun-engine", "cluster", "--port", port, *three], env=dict(env, SLOW_END="1"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    watchdog = threading.Timer(90, end_all, (log, []))
    watchdog.start()
    out = ""
    for line in p.stdout:
        out += line
        if line.startswith("ready"):
            break
    os.kill(p.pid, signal.SIGTERM)
    for line in p.stdout:
        out += line
        if line.startswith("stopping"):
            break
    os.kill(p.pid, signal.SIGTERM)
    try:
        out += p.communicate(timeout=30)[0]
    except subprocess.TimeoutExpired:
        out += "(engines that still run hold the output open)"
    watchdog.cancel()
    left = subprocess.run(["pgrep", "-f", d + "/engine"], stdout=subprocess.PIPE, text=True).stdout
    check("rusting --helper: a second SIGTERM does not cut the stopping short", p.returncode == 0 and "Traceback" not in out and not left, out + left)
    for pid in left.split():
        os.kill(int(pid), signal.SIGKILL)  # this check's own engines: a failed try leaves none behind
    # a worker that "docker exec" left running is ended before the next one starts
    left_port = free_port()
    old = subprocess.Popen([d + "/engine", "rpc-worker", "--addr", "0.0.0.0:%d" % left_port], env=dict(env, LOG=log), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    other = subprocess.Popen([d + "/engine", "rpc-worker", "--addr", "127.0.0.1:%d" % left_port], env=dict(env, LOG=log), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path[:0] = [%r]; import script_folders; import rusting_cluster as c; c.end_leftovers('0.0.0.0', %d)" % (os.path.join(ROOT, "scripts"), left_port)],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    check("a helper in a container ends the worker that an earlier start left there, and no other", r.returncode == 0 and "leftover: " in r.stdout and old.wait(10) is not None
          and other.poll() is None, r.stdout)
    other.kill()
    other.wait()
    # chats put aside on one more PC (#122): an engine with patch 70, and one PC with an RTX 3060 that an earlier cluster named, taken only with --kv-store
    script(d + "/engine70", ENGINE + "# STRATA_KV_STORE\n")
    with open(d + "/store-pcs.json", "w") as f:
        json.dump(["me@gaming:bun-engine"], f)
    bare = lambda out: "".join(x for x in out.splitlines(True) if not x.startswith("store   : "))
    way, name = "-R 127.0.0.1:50070:127.0.0.1:50070 ", "env STRATA_KV_STORE=127.0.0.1:50070 "
    plain, off, chosen = (run(*q, "--dry-run", *x)[1] for x in ((), ("--kv-store", "off"), ("--kv-store", "me@gaming")))
    check("rusting --kv-store: a connection to that PC, the way to it and its name for the engine; without it and with \"off\" the commands are as before",
          way in chosen and name in chosen and "-L 127.0.0.1:50070:127.0.0.1:50070" in chosen and "kv_store.py --port 50070" in chosen
          and bare(plain) == bare(off) == bare(chosen.replace(way, "").replace(name, "")) and "50070" not in plain + off, plain + off + chosen)
    none = [run(*q, "--dry-run", "--kv-store", *x) for x in (("me@laptop",), ("me@gaming", "--helper", "me@gaming"), ("me@gaming", "--hand-over"))]
    check("rusting --kv-store on a PC that computes, or with --hand-over: one line, and the cluster starts without",
          all(code == 0 and "store   : none: " in out and "STRATA_KV_STORE" not in out for code, out, _ in none), none)
    stored = dict(env, POOL_PCS=d + "/store-pcs.json", CLUSTER_LOOK="1", CLUSTER_BACK="1")
    words = (*q, "--copy", home + "/q4")
    asked = (*words, "--kv-store", "me@gaming")
    out, did, left, code = live(*words, POOL_PCS=d + "/store-pcs.json", RUSTING_BIN=d + "/engine70")
    check("rusting without --kv-store: no store, also with a known 3060 PC", "store   : " not in out and "STRATA_KV_STORE" not in did and "kv_store.py" not in did
          and "me@gaming" not in did and not left, out + did)
    out, did, left, code = live(*asked, POOL_PCS=d + "/store-pcs.json")
    check("rusting with an engine without patch 70: no store, it says so, and no other PC is asked for one",
          "store   : none: the engine here is without patch 70" in out and "STRATA_KV_STORE" not in did and "me@gaming" not in did and not left, out + did)
    out, did, left, code = live(*asked, "--helper", "me@gaming", POOL_PCS=d + "/store-pcs.json", RUSTING_BIN=d + "/engine70")
    check("rusting: a PC that is a helper computes and keeps no store", "store   : none: me@gaming computes in this cluster" in out
          and "STRATA_KV_STORE" not in did and "kv_store.py" not in did and not left, out + did)
    with socket.create_server(("127.0.0.1", 50070)):
        out, did, left, code = live(*asked, POOL_PCS=d + "/store-pcs.json", RUSTING_BIN=d + "/engine70")
    check("rusting: with the store's port taken on the other PC the cluster starts without it, and says so", "store   : none: port 50070 is taken on me@laptop" in out
          and "ready   : " in out and "STRATA_KV_STORE" not in did and not left, out + did)
    open(log, "w").close()
    p = subprocess.Popen([ROOT + "/bin/bun-engine", "cluster", "--port", port, *asked], env=dict(stored, RUSTING_BIN=d + "/engine70"),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    watchdog = threading.Timer(60, end_all, (log, []))
    watchdog.start()
    out = ""
    for line in p.stdout:
        out += line
        if out.count("store   : there, 11.0 GiB more") >= 3 and "ready   : " in out:
            break
    running, did = p.poll() is None, open(log).read()
    os.killpg(p.pid, signal.SIGINT)
    out += p.communicate(timeout=30)[0]
    watchdog.cancel()
    left = subprocess.run(["pgrep", "-f", d + "/(engine|store)"], stdout=subprocess.PIPE, text=True).stdout
    check("rusting --kv-store: that PC keeps the store; a game there changes its room only; its end is no \"again\", it is started again, Ctrl-C ends it",
          running and name in did and "8.0 GiB more for chats put aside (RAM only)" in out and "store   : gone: " not in out.partition("card taken back")[0]
          and "store   : gone: error: the stand-in ends" in out and out.count("store   : there, 11.0 GiB more for chats put aside (card and RAM)") >= 3 and "again   : " not in out
          and sum(x.startswith("serve") for x in did.splitlines()) == 1 and p.returncode == 0 and not left, out + did + left)
    # --hand-over: the PC that writes has to hold the model; a 16 GB file (sparse) on a 12 GB card
    on_gaming = ("--rusting", "me@gaming", "--helper", "me@laptop", "--copy", home + "/q4", "--hand-over")
    os.truncate(home + "/q4/" + QWEN, 16 << 30)
    served = lambda did: next((x for x in did.splitlines() if x.startswith("serve")), "")
    out, did, left, code = live(*on_gaming)
    check("rusting --hand-over: the PC that writes holds the model, so it writes alone", "STRATA_RPC_HANDOVER=1" in served(did) and "answers are written on me@gaming alone" in out and not left, out + did)
    check("... and the chats put aside there leave the model its RAM, as on one PC", "--cache-ram" in served(did), did)
    out, did, left, code = live(*on_gaming, AVAIL_THERE_KB="9800000")
    check("... with too little RAM free there it is left off, and the start says why", "hand-over: off for this start, me@gaming cannot hold the model" in out
          and "GiB of the model" in out and "STRATA_RPC_HANDOVER" not in served(did) and "--split 22,38,40" in served(did) and not left, out + did)
    out, did, left, code = live(*on_gaming, "--split", "20,30,50", AVAIL_THERE_KB="9800000")
    check("... and the numbers of --split, given in the order of reading, stay with their PCs", "--split 30,20,50" in served(did) and not left, out + did)
    out, did, left, code = live(*on_gaming, "--split", "20,30,50", "--else-split", "10,30,60", AVAIL_THERE_KB="9800000")
    check("... unless --else-split says which split that start gets", "--split 10,30,60" in served(did) and not left, out + did)
    out, did, left, code = live(*on_gaming, "--hand-over-always", AVAIL_THERE_KB="9800000")
    check("... --hand-over-always does it anyway", "STRATA_RPC_HANDOVER=1" in served(did) and not left, out + did)
    os.truncate(home + "/q4/" + QWEN, 0)
    check("the cluster names a model that lies where reading is slow", [bool(x) for x in drive_words()] == [False, True, True, True, True], drive_words())
    os.makedirs(home + "/elsewhere")
    os.rename(home + "/q4/" + QWEN, home + "/elsewhere/" + QWEN)
    out, did, left, code = live(*q, "--dir", "elsewhere")
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("rusting --dir: that folder of the other PC, given from its home folder on", "sshfs me@laptop:elsewhere " in did and "--model %s/elsewhere/%s" % (home, QWEN) in serve and not left, out + did)

    # another file of Qwen4, by its name: SC117's abliterated GSQ-RCO IQ3_XXS
    ABL = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"
    there = home + "/abl/GSQ-RCO-IQ3_XXS-abliterated"
    os.makedirs(there)
    for name in (ABL, ABL.replace("00001", "00002")):
        open(there + "/" + name, "w").close()
    code, out, did = run(*q, "--model", "abliterated", "--download", "--dry-run")
    check("rusting --model abliterated --download --dry-run: shows the download on the other PC and the file both engines would load, and does nothing",
          code == 0 and not did and "download: on me@laptop, in its folder bun-engine: bin/bun-engine download abliterated" in out and "other-pc/" + ABL in out
          and "rusting run --rpc" in out and "--model abliterated" in out, out + did)
    out, did, left, code = live(*q, "--model", "abliterated", Q4_MODELS=home + "/abl")
    asked = next((x for x in did.splitlines() if x.startswith("ssh -o BatchMode=yes")), "")
    worker = next((x for x in did.splitlines() if x.startswith("rpc-worker")), "")
    serve = next((x for x in did.splitlines() if x.startswith("serve")), "")
    check("rusting --model abliterated: the other PC is asked for that file, its folder is mounted, and both engines load it", "rusting model abliterated" in asked
          and "sshfs me@laptop:%s " % there in did and "--model %s/other-pc/%s" % (state, ABL) in worker and "--model %s/%s" % (there, ABL) in serve and not left, out + did)
    code, out, did = run(*q, "--model", "abliterated", "--download", Q4_MODELS=home + "/abl")
    check("rusting --download: it asks first; without a terminal it wants --yes, and the other PC is not touched", code != 0 and "--yes" in out and not did, out + did)
    code, out, did = run(*q, "--model", "abliterated", "--download", "--yes", "--dir", "abl")
    check("rusting --download does not go together with --dir", code != 0 and "not together with --dir" in out and not did, out + did)
    script(d + "/bin/aria2c", "#!/bin/sh\necho \"aria2c $*\" >> \"$LOG\"\nexit 1\n")
    code, out, did = run(*q, "--model", "abliterated", "--download", "--yes", Q4_MODELS=home + "/fetch")
    lines = did.splitlines()
    check("rusting --download --yes: the other PC fetches the file from its maker's repository into its own folder, before anything else",
          lines and "bin/bun-engine download abliterated" in lines[0] and any(x.startswith("aria2c") and "-d %s/fetch/GSQ-RCO-IQ3_XXS-abliterated" % home in x
          and "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF/resolve/main/" + ABL in x for x in lines), out + did)
    check("... and a download that fails starts nothing", code != 0 and "the download on the other PC failed" in out and "sshfs" not in did and "rpc-worker" not in did, out + did)

    os.rename(home + "/elsewhere/" + QWEN, home + "/q4/" + QWEN)

    # a port that an earlier start still holds (#129)
    def holder(addr, holds="1", mark="", words=("rpc-worker",)):
        h = subprocess.Popen([d + "/engine", *words, "--addr", addr], env=dict(env, LOG=log, HOLDS=holds, BUN_ENGINE_CLUSTER_RUN=mark), stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True)
        h.stdout.readline()
        return h

    def links(code):
        r = subprocess.run([sys.executable, "-c", "import sys, socket, threading, time; sys.path[:0] = [%r]; import script_folders; import rusting_cluster_links as c\n" % os.path.join(ROOT, "scripts") + code],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        return r.returncode, r.stdout

    stubborn, closing, connected, kept = (free_port() for _ in range(4))
    old = holder("127.0.0.1:%d" % stubborn, "stubborn")
    rc, out = links("c.end_leftovers('127.0.0.1', %d, 2); print(c.port_free(%d))" % (stubborn, stubborn))
    check("a left worker that does not end on SIGTERM gets SIGKILL, and its port is free after the clean-up", rc == 0 and out.endswith("True\n") and old.wait(10) == -signal.SIGKILL, out)
    # the port is held by what is no worker (or one whose command line is gone already): waited for, not ended
    rc, out = links("s = socket.create_server(('127.0.0.1', %d)); threading.Timer(2, s.close).start(); t = time.time(); c.end_leftovers('127.0.0.1', %d, 10); "
                    "print(c.port_free(%d), time.time() - t > 1.5)" % (closing, closing, closing))
    check("... the clean-up returns only once a worker can listen", rc == 0 and out == "True True\n", out)
    old = holder("127.0.0.1:%d" % connected)
    busy = "s = socket.create_connection(('127.0.0.1', %d)); "
    rc, out = links(busy % connected + "threading.Timer(2, s.close).start(); c.end_leftovers('127.0.0.1', %d, 10)" % connected)
    check("... while a connection is still open it waits and looks again", rc == 0 and "leftover: the worker" in out and old.wait(10) is not None, out)
    old = holder("127.0.0.1:%d" % kept)
    rc, out = links(busy % kept + "c.end_leftovers('127.0.0.1', %d, 1)" % kept)
    check("... and one that somebody stays connected to is left alone", rc == 0 and "nothing is ended" in out and old.poll() is None, out)
    old.kill()
    old.wait()
    mine, serving = holder("127.0.0.1:%d" % free_port(), mark="aa"), holder("127.0.0.1:%d" % free_port(), mark="aa", words=("serve",))
    others = holder("127.0.0.1:%d" % free_port(), mark="bb")
    r = subprocess.run([sys.executable, ROOT + "/scripts/launchers/rusting_cluster.py", "--end-run", "aa"], env=env, timeout=60)
    check("--end-run ends the engines of that start, and no other", r.returncode == 0 and mine.wait(10) is not None and serving.wait(10) is not None and others.poll() is None)
    others.kill()
    others.wait()
    out, did, left, code = live(*three, SURVIVES="1")
    check("rusting --helper: Ctrl-C ends a helper's worker by name, also one that outlives its connection", "--end-run " in did.partition("\nafter Ctrl-C:")[2]
          and code == 0 and not left and "was not told" not in out, out + did + left)
    for pid in left.split():
        os.kill(int(pid), signal.SIGKILL)

    # --direct: the other PC reaches the helper through its own SSH
    code, out, did = run(*three, "--direct", "--dry-run")
    there_line = out.split("there   : ")[-1]
    check("rusting --direct --dry-run: the way to the helper starts on the other PC, and this PC hands none there", code == 0 and not did
          and "--direct 50053 127.0.0.1 me@gaming -- bin/bun-engine rusting run --rpc 127.0.0.1:50052,127.0.0.1:50053" in there_line
          and "-R 127.0.0.1:50052:" in there_line and "-R 127.0.0.1:50053:" not in there_line and "--direct" not in run(*three, "--dry-run")[1], out)
    out, did, left, code = live(*three, "--direct")
    check("rusting --direct: the engine gets its own SSH forward, and Ctrl-C ends it", "ssh -N -o BatchMode=yes" in did and "-L 127.0.0.1:50053:127.0.0.1:50052 me@gaming" in did
          and "-R 127.0.0.1:50053:" not in did and "ready   : " in out and code == 0 and not left and gone(d + "/forward"), out + did + left)
    out, did, left, code = live(*three, "--direct", NO_DIRECT="1")
    check("rusting --direct: a helper that the other PC cannot reach without a question goes through this PC, and it is said", "me@gaming goes through this PC" in out
          and "-R 127.0.0.1:50053:127.0.0.1:50053" in did and "ssh -N" not in did and "ready   : " in out and code == 0 and not left, out + did + left)
    out, did, left, code = live(*q, "--copy", home + "/q4", NOISY="1")
    check("rusting: ssh's word that the API there does not listen yet is not passed on, other lines of ssh are", "Connection refused" not in out
          and "channel 3: open failed: other words" in out and "ready   : " in out and not left, out + did + left)

sys.exit("rusting_cluster_check: %d failed" % len(failed) if failed else 0)
