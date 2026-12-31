#!/usr/bin/env python3
"""Start and stop, from terminals and from the web page at once: both see the same servers, a port or a server is taken only once, a stop ends
all of a server and nothing else. Against stand-ins (those of cli_check.py) and our own door. python3 tests/checks/start_stop_check.py"""
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/tests/checks")
from cli_check import free_port, link_key, page_of, running, taken  # noqa: E402

TOOL = [sys.executable, ROOT + "/bin/bun-engine"]
# a server that starts a process in a session of its own, which a signal to the server's group does not reach
OWN_SESSION = """import subprocess, sys, time
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
open(%r, "w").write(str(p.pid))
time.sleep(120)
"""
ok = True


def check(name, cond, got=""):
    global ok
    print("%s %s%s" % ("ok  " if cond else "FAIL", name, "" if cond else ": " + str(got)[-900:]), flush=True)
    ok &= bool(cond)


def until(done, seconds=20):
    end = time.time() + seconds
    while not done() and time.time() < end:
        time.sleep(0.1)
    return done()


class Here:
    """a state folder of its own, and the tool in it"""

    def __init__(self, d):
        self.d, self.opened = d, []
        self.env = {k: v for k, v in os.environ.items() if k not in ("Q4_HOST", "MUSE_MODEL", "BUN_ENGINE_INTERNAL", "BUN_ENGINE_JOB", "BUN_ENGINE_SERVER")}
        self.env.update(BUN_ENGINE_LAUNCH=shlex.join([sys.executable, ROOT + "/tests/checks/cli_check.py", "--serve"]), BUN_ENGINE_STATE=d + "/state",
                        BUN_ENGINE_POOLS=d + "/pools.json", STRATA_DIR=d + "/strata", RUSTING_DIR=d + "/rusting", STARTS=d + "/starts",
                        BUN_ENGINE_STOP_WAIT="3", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")

    def cli(self, *args, **more):
        return subprocess.run(TOOL + list(args), env=dict(self.env, **more), capture_output=True, text=True, timeout=120)

    def behind(self, *args, **more):
        """in a terminal of its own that stays"""
        p = subprocess.Popen(TOOL + list(args), env=dict(self.env, **more), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        self.opened.append(p)
        return p

    def services(self):
        return json.loads(self.cli("status", "--json").stdout)["services"]

    def state(self, name):
        return self.services().get(name, {}).get("state")

    def file(self, name, value=None):
        if value is not None:
            os.makedirs(self.d + "/state", exist_ok=True)
            with open(self.d + "/state/" + name, "w") as f:
                json.dump(value, f)
        with open(self.d + "/state/" + name) as f:
            return json.load(f)

    def end(self):
        self.cli("stop")
        for p in self.opened:
            if p.poll() is None:
                p.kill()
            p.wait()


def starts_and_ports(h):
    for n in range(3):
        all_at_once = [h.behind("start", "muse", "--port", free_port(), "--no-wait") for _ in range(6)]
        out = [(p.communicate(timeout=60)[0], p.returncode) for p in all_at_once]
        check("six starts at once, round %d: one server, the others are told" % n, sum(code == 0 for _, code in out) == 1 and sum("already running" in x for x, _ in out) == 5, out)
        h.cli("stop")

    with open(h.d + "/slow.sh", "w") as f:
        f.write("sleep 30\n")
    port = free_port()
    h.cli("start", "muse", "--port", port, "--no-wait", BUN_ENGINE_LAUNCH="sh %s/slow.sh" % h.d, BUN_ENGINE_GRACE="0")
    r = h.cli("start", "embed", "--port", port, "--no-wait")
    check("a port is refused while its server still loads and does not listen", r.returncode != 0 and "taken by muse" in r.stderr, r.stdout + r.stderr)
    h.cli("stop")

    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = str(other.getsockname()[1])
        r = h.cli("start", "muse", "--port", port)
        check("a foreign program on the port: named with its process, and left alone", r.returncode != 0 and "process %d" % os.getpid() in r.stderr and "left alone" in r.stderr
              and taken(port), r.stdout + r.stderr)

    port = free_port()
    for i in range(2):
        r = h.cli("start", "muse", "--port", port)
        check("the same port again right after a stop (%d)" % i, r.returncode == 0, r.stdout + r.stderr)
        h.cli("stop")


def waiting(h):
    p = h.behind("start", "muse", "--port", free_port(), STANDIN="loading")
    until(lambda: h.state("muse") == "loading")
    h.cli("stop", "muse")
    out = p.communicate(timeout=60)[0]
    check("stopped while a terminal waits for it: it says so, and no traceback", p.returncode != 0 and "was stopped while it was loading" in out and "Traceback" not in out, out)
    r = h.cli("start", "muse", "--port", free_port(), "--no-wait", STANDIN="fail")
    check("--no-wait: a server that dies at once is an error", r.returncode != 0 and "did not start" in r.stderr and "not even attention" in r.stderr, r.stdout + r.stderr)

    with open(h.d + "/own.py", "w") as f:
        f.write(OWN_SESSION % (h.d + "/own.pid"))
    h.cli("start", "muse", "--port", free_port(), "--no-wait", BUN_ENGINE_LAUNCH=shlex.join([sys.executable, h.d + "/own.py"]), BUN_ENGINE_GRACE="0")
    until(lambda: os.path.exists(h.d + "/own.pid") and open(h.d + "/own.pid").read())
    with open(h.d + "/own.pid") as f:
        own = int(f.read())
    os.kill(h.file("muse.json")["pid"], signal.SIGKILL)
    r = h.cli("stop", "muse")
    check("stop ends what a dead server left in a session of its own", not running(own), r.stdout + r.stderr)


def card_is_taken(h):
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    with open("/proc/%d/stat" % holder.pid) as f:
        start = int(f.read().rsplit(") ", 1)[1].split()[19])
    h.file("night.json", {"server": "qwen", "port": 1, "options": [], "env": {}, "holder": {"pid": holder.pid, "start": start}})
    r = h.cli("start", "muse", "--port", free_port(), "--no-wait", NIGHT_WAIT="2")
    check("while the night shift has the card, it is asked to make way; no start as long as it does not",
          r.returncode != 0 and "job stop night" in r.stderr and os.path.exists(h.d + "/state/night.yield"), r.stdout + r.stderr)
    holder.kill()
    holder.wait()
    r = h.cli("start", "muse", "--port", free_port(), "--no-wait")
    check("... and again once it is gone, also if its note stayed", r.returncode == 0, r.stdout + r.stderr)
    h.cli("stop")
    os.remove(h.d + "/state/night.json")

    lock = subprocess.Popen([sys.executable, "-c", "import fcntl, os, sys, time; f = os.open(sys.argv[1], os.O_RDONLY | os.O_CREAT); fcntl.flock(f, fcntl.LOCK_EX); "
                                                  "print(1, flush=True); time.sleep(60)", h.d + "/state/lock"], stdout=subprocess.PIPE)
    lock.stdout.readline()
    p = h.behind("start", "muse", "--port", free_port(), "--no-wait")
    time.sleep(3)
    check("a start waits for another start or stop", p.poll() is None and not os.path.exists(h.d + "/state/muse.json"))
    lock.kill()
    lock.wait()
    out = p.communicate(timeout=60)[0]
    check("... and goes on when that one was killed", p.returncode == 0 and "waiting :" in out, out)
    h.cli("stop")


def terminals_and_page(h):
    """our own door as the server in a terminal; the page's buttons over HTTP"""
    web = free_port()
    r = h.cli("web", "--port", web)
    key = link_key(r)[1]
    get, run = page_of("http://127.0.0.1:" + web)

    def seen():
        return json.loads(get("/api/state", key)[1])["services"]

    port = free_port()
    door = h.behind("door", "--port", port, "--engine", "http://127.0.0.1:1")
    until(lambda: taken(port))
    s = seen().get("door", {})
    check("a server in a terminal: the page sees it, with its port", s.get("terminal") and s["port"] == int(port) and s["state"] == "ready", s)
    r = h.cli("door", "--port", free_port(), "--engine", "http://127.0.0.1:1")
    check("... a second one in a terminal is refused", r.returncode != 0 and "already running" in r.stderr, r.stdout + r.stderr)
    code, got = run(key, "start", "door")
    check("... and one from the page", got["code"] != 0 and "already running" in got["output"], got)
    code, got = run(key, "stop", "door")
    check("... the page stops it", got["code"] == 0 and until(lambda: door.poll() is not None) and not taken(port) and "door" not in seen(), got)

    door = h.behind("door", "--port", port, "--engine", "http://127.0.0.1:1")
    until(lambda: taken(port))
    door.send_signal(signal.SIGINT)
    door.wait(30)
    check("Ctrl-C in the terminal: gone from the page", "door" not in seen(), seen())

    # as from a script: the server shares its group with the shell, which must not be touched
    shell = subprocess.Popen(["sh", "-c", "%s door --port %s --engine http://127.0.0.1:1 & echo $!; sleep 60" % (shlex.join(TOOL), port)], env=h.env,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    h.opened.append(shell)
    inside = int(shell.stdout.readline())
    until(lambda: taken(port))
    code, got = run(key, "stop", "door")
    check("... one that shares its group: only it ends, the shell goes on", got["code"] == 0 and until(lambda: not running(inside)) and shell.poll() is None, got)
    os.killpg(shell.pid, signal.SIGKILL)

    muse = free_port()
    p = h.behind("start", "muse", "--port", muse, STANDIN="loading")
    check("a start in a terminal: the page shows it loading", until(lambda: seen().get("muse", {}).get("state") == "loading"), seen())
    code, got = run(key, "stop", "muse")
    out = p.communicate(timeout=60)[0]
    check("... stop on the page ends it, and the terminal says so", got["code"] == 0 and "was stopped" in out and "muse" not in seen() and not taken(muse), (got, out))
    code, got = run(key, "start", "muse", extra="--port " + muse)
    check("a start from the page: the terminal sees it", got["code"] == 0 and until(lambda: h.state("muse") == "ready"), got)
    r = h.cli("stop", "muse")
    check("... and stops it: gone from the page", r.returncode == 0 and "muse" not in seen() and not taken(muse), r.stdout + r.stderr)

    h.file("voice.json", {"pid": 1, "start": 0, "boot": "", "port": int(muse)})
    sys.path.insert(0, ROOT + "/scripts")
    import web as page_server
    page_server.STATE = h.d + "/state"
    check("the page's Voice goes to the port that \"start voice\" was given", page_server.voice_port() == int(muse), page_server.voice_port())
    os.remove(h.d + "/state/voice.json")


def words_of_work(h):
    """only what starts a server is written down as one: every other word of a command beside it is not"""
    sys.path.insert(0, ROOT + "/scripts")
    import script_folders  # noqa: F401  every folder of scripts/ is on the import path
    from cli_start import terminal_server
    work = ["share " + x for x in ("status", "pause", "resume", "play game", "unit", "--gpu 0")] + ["share", "fpga", "fpga build", "rusting build", "rusting tune",
            "rusting model", "strata setup", "harness build", "pool plan", "ternary list", "voice -h", "cluster run --dry-run", "cluster run --worker x"]
    for script, tool in (("voice", "voice"), ("speak", "speak")):  # the words their scripts know, read from them
        with open(ROOT + "/scripts/servers/%s.py" % script) as f:
            known = re.search(r"if what not in \(([^)]*)\)", f.read())
        work += ["%s %s" % (tool, w) for w in re.findall(r'"(\w+)"', known[1]) if w != "serve"]
    work += ["voice save --tts neutts-mini", "speak download neutts"]
    wrong = [w for w in work if terminal_server(w.split())]
    check("words that start no server are not taken for one (%d)" % len(work), not wrong, wrong)
    serving = {"voice": "voice", "voice serve": "voice", "voice --lan": "voice", "speak --port 1": "speak", "share run": "share", "door --port 1": "door",
               "embed": "embed", "run --quant X": "bantam", "muse --fast": "muse", "fpga --port 1": "fpga", "ternary run m.gguf": "ternary", "rusting run": "qwen"}
    wrong = {w: terminal_server(w.split()) for w, name in serving.items() if terminal_server(w.split()) != name}
    check("... and those that do are", not wrong, wrong)

    port = free_port()
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    with open("/proc/%d/stat" % holder.pid) as f, open("/proc/sys/kernel/random/boot_id") as b:
        start, boot = int(f.read().rsplit(") ", 1)[1].split()[19]), b.read().strip()
    before = {"pid": holder.pid, "start": start, "boot": boot, "port": int(port), "url": "http://127.0.0.1:" + port, "time": time.time(), "command": "voice"}
    for name in ("voice", "speak"):
        h.file(name + ".json", before)
    # a word or option that the script does not know ends them before anything is fetched
    for words in (["voice", "save"], ["voice", "download", "--no-such"], ["voice", "setup", "--no-such"], ["speak", "download", "nothing"]):
        r = h.cli(*words, VOICE_SETTINGS=h.d + "/voice-settings.json", VOICE_IN_VENV="1", SPEAK_IN_VENV="1", VOICE_MODELS=h.d + "/models")
        check("\"%s\" while voice and speak run: not refused, their state stays" % " ".join(words), "already running" not in r.stdout + r.stderr
              and h.file("voice.json") == before and h.file("speak.json") == before, r.stdout + r.stderr)
    holder.kill()
    holder.wait()
    for name in ("voice", "speak"):
        os.remove(h.d + "/state/%s.json" % name)


def main():
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(d + "/no-cards")
        with open(d + "/no-cards/nvidia-smi", "w") as f:
            f.write("#!/bin/sh\nexit 127\n")
        os.chmod(d + "/no-cards/nvidia-smi", 0o755)
        h = Here(d)
        h.env["PATH"] = d + "/no-cards:" + h.env["PATH"]
        try:
            starts_and_ports(h)
            waiting(h)
            card_is_taken(h)
            terminals_and_page(h)
            words_of_work(h)
        finally:
            h.end()
    print("%s start_stop" % ("ok  " if ok else "FAIL"))
    sys.exit(not ok)


if __name__ == "__main__":
    main()
