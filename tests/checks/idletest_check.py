#!/usr/bin/env python3
"""benchmarks/idletest.py ("idletest", "idletest pool" and "idletest cluster", also with one model split over several PCs) with a stand-in server, nvidia-smi and ssh.
No GPU, no model, no second PC."""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/benchmarks")
import sampler  # noqa: E402
import idletest  # noqa: E402

# a GTX 1660 that draws 30 of 120 W and is FAKE_UTIL % busy; dmon: 3 + 2 MB/s over PCIe
SMI = """#!/bin/sh
case "$1" in
dmon) printf '# gpu rxpci txpci\\n# Idx MB/s MB/s\\n 0 3 2\\n' ;;
pmon) printf '# gpu pid type sm mem enc dec command\\n# Idx # C/G %% %% %% %% name\\n 0 12 C 12 3 - - rustingstrata\\n 0 7 G 2 0 - - Xorg\\n' ;;
*) echo "0, ${FAKE_UTIL:-90}, 40, 5120, 6144, 30.00, 120.00" ;;
esac
"""
# the other PC: its card rests. "asleep" does not answer
SSH = """#!/bin/sh
while [ "$1" = -o ]; do shift 2; done
[ "$1" = me@asleep ] && { echo "ssh: connect to host asleep: No route to host" >&2; exit 255; }
FAKE_UTIL=0 exec sh -c "$2"
"""
# docker exec -i CONTAINER python3 - ...: says which container, then runs it here
DOCKER = """#!/bin/sh
echo "$3" >> "$BOXES"
shift 3
exec "$@"
"""

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def server(quiet=None):
    """RustingStrata as one that writes, with one chat of four, and a pool with two models. quiet: as a pool that nobody has asked for so many seconds"""
    seen = {"cpu": 10.0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = {"status": "ok", "pools": {"qwen": True, "muse": False}, **({} if quiet is None else {"quiet": quiet})}
            if self.path == "/api/stats":
                seen["cpu"] += 0.05
                body = {"state": "generating", "live_prompt": 100, "live_tokens": 5, "busy": 1, "slots": 4, "cpu_secs": seen["cpu"], "cpu_prefill_secs": 1.0, "recent": []}
            data = json.dumps(body).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d" % s.server_port


def parts():
    row = {"cpu": 0.1, "cards": {"0": {"util": 2}}}
    check("a resting card is at rest, a working one at work", not idletest.at_work(row) and idletest.at_work(dict(row, cards={"0": {"util": 2}, "1": {"util": 50}})))
    check("without a card the CPU decides", idletest.at_work({"cpu": 0.5, "cards": {}}) and not idletest.at_work({"cpu": 0.1, "cards": {}}))
    check("an engine that says it writes is at work, also with a resting card", idletest.at_work(dict(row, state="writing")))
    card = {"util": 14, "watts": 41, "watts_max": 170}  # the RTX 3060 of #101
    loop = dict(row, cards={"0": card}, asked=False)
    check("while nobody asks, a busy card that hardly draws power is not at work", not idletest.at_work(loop) and not idletest.at_work(dict(loop, asked=None, state="idle")))
    check("... it is where somebody asks, nobody can say, it draws much (a game) or does not tell its power", idletest.at_work(dict(loop, asked=True)) and idletest.at_work(dict(loop, asked=None))
          and idletest.at_work(dict(loop, cards={"0": dict(card, watts=120)})) and idletest.at_work(dict(loop, cards={"0": dict(card, watts=None)})))
    check("power not drawn, and none if the card does not tell", idletest.undrawn({"watts": 30, "watts_max": 120}) == 0.75 and idletest.undrawn({"watts": None, "watts_max": 120}) is None)
    check("watts that are not told do not count in the mean", idletest.mean([None, 10, 20]) == 15 and idletest.mean([None]) is None)


def cluster(d, run, read, url):
    """one model over several PCs ("pcs" in the pool file)"""
    with open(d + "/pools.json", "w") as f:
        json.dump({"pools": {"qwen": {"engine": "rusting", "gpus": [0]}, "muse": {"engine": "rusting", "gpus": [0], "args": ["--muse"], "off": True}},
                   "pcs": {"files": "me@laptop", "helpers": ["me@gaming", "me@asleep"]}}, f)
    check("the PCs of the split model are watched without being named, every address once, with the login of the cluster",
          idletest.other_pcs() == ["me@laptop", "me@gaming", "me@asleep", "root@192.0.2.10"], idletest.other_pcs())
    check("... and the loaded model that they compute together is known", idletest.split_models(["qwen", "muse"]) == ["qwen"])
    p = run("cluster", "--minutes", "0.05", "--every", "0.3", "--url", url)
    text = read("REPORT-pool.md") if p.returncode == 0 else ""
    check("\"idletest cluster\": this PC and every PC of the cluster", p.returncode == 0 and all("## %s\n" % x in text for x in ("this PC", "me@laptop", "me@gaming", "root@192.0.2.10"))
          and "me@asleep (ssh: connect to host asleep" in text, p.stdout + p.stderr + text)
    check("... the report says that it is one model and what each PC does in it", "qwen is one model split over several PCs" in text
          and "it runs the cluster and computes the first layers" in text.split("## me@laptop")[0] and "has the model files and computes the last layers" in text.split("## me@laptop")[1].split("##")[0]
          and "a helper that computes layers in the middle" in text.split("## me@gaming")[1].split("##")[0] and "In the split model" not in text.split("## root@192.0.2.10")[1], text)


def unasked(run, read):
    """nobody asks the pool: the busy card of the stand-in draws 30 of 120 W"""
    p = run("pool", "--minutes", "0.05", "--every", "0.3", "--url", server(quiet=500), "me@laptop")
    text = read("REPORT-pool.md") if p.returncode == 0 else ""
    check("nobody asks: a card that is busy at little power counts as at rest, on every PC", "At work 0 % of the time" in text.split("## this PC")[1].split("##")[0]
          and "PCs at work at the same time: none 100 %" in text, p.stdout + p.stderr + text)
    check("... the report says so, with what computed on the card and its free video memory", "was busy in 100 % of the looks in which nobody asked the model, but drew only 30 of 120 W" in text
          and "Computing on it then: rustingstrata 12 %, Xorg 2 %." in text and "Card 0: at the fullest 1.0 of 6.0 GB of video memory were free." in text, text)


def whole():
    with tempfile.TemporaryDirectory() as d:
        for name, text in (("nvidia-smi", SMI), ("ssh", SSH), ("docker", DOCKER)):
            with open(os.path.join(d, name), "w") as f:
                f.write(text)
            os.chmod(os.path.join(d, name), 0o755)
        env = dict(os.environ, PATH=d + os.pathsep + os.environ["PATH"], IDLETEST_DIR=d + "/out", BUN_ENGINE_POOLS=d + "/pools.json", POOL_PCS=d + "/pcs.json", POOL_TUNE_DIR=d + "/tune", BOXES=d + "/boxes")
        url = server()

        def run(*args):
            return subprocess.run([sys.executable, ROOT + "/benchmarks/idletest.py", *args], env=env, capture_output=True, text=True, timeout=300)

        def read(name):
            with open(d + "/out/" + name) as f:
                return f.read()

        os.environ["PATH"] = env["PATH"]
        got = sampler.cards()
        check("the sampler reads power, memory and PCIe of a card", got["0"]["watts"] == 30 and got["0"]["vram_total"] == 6144 and got["0"]["pcie"] == 5, got)
        check("... and what computes on a busy one", got["0"].get("computing") == {"rustingstrata": 12, "Xorg": 2}, got)
        p = run("--minutes", "0.05", "--every", "0.3", "--url", url)
        check("this PC: a report", p.returncode == 0 and os.path.isfile(d + "/out/REPORT.md"), p.stdout + p.stderr)
        text = read("REPORT.md")
        check("this PC: what is left of card, CPU, RAM, SSD and network", all(x in text for x in (
            "| card 0: power not drawn | - | 90 of 120 W (75 %) | 90 of 120 W (75 %) |", "card 0: video memory free | - | 1.0 of 6.0 GB", "card 0: PCIe in use | - | 5 MB/s",
            "CPU idle", "RAM free", "SSD idle", "network in use", "swap in use")), text)
        check("this PC: time at work, free chat places and the CPU's own work", "At work 100 % of the time" in text and "1.0 of 4 chat places" in text and "computed experts" in text, text)
        p = run("pool", "--minutes", "0.05", "--every", "0.3", "--url", url, "me@laptop", "me@asleep:dir")
        check("pool: a report of both PCs", p.returncode == 0, p.stdout + p.stderr)
        text = read("REPORT-pool.md")
        check("pool: the loaded model, each PC and the sleeping one", "(qwen)" in text and "## this PC" in text and "## me@laptop" in text
              and "## me@asleep" not in text and "me@asleep (ssh: connect to host asleep: No route to host)" in text, text)
        check("pool: how many PCs work at once", "PCs at work at the same time: none 0 %, 1 100 %, 2 0 % of the time." in text
              and "50 % was at rest" in text, text)
        check("the samples are kept", set(json.loads(read("REPORT-pool.json"))["pcs"]) == {"this PC", "me@laptop"})
        check("pool: nothing about a split model without one", "split" not in read("REPORT-pool.md"))
        with open(d + "/pcs.json", "w") as f:
            json.dump(["me@laptop:bun"], f)
        with open(d + "/pools.json", "w") as f:  # the pool file knows the server with the container by its address only
            json.dump({"pools": {"small": {"url": "http://192.0.2.10:8991"}, "tunnel": {"url": "http://127.0.0.1:8992"}}}, f)
        os.makedirs(d + "/tune")
        with open(d + "/tune/pcs.json", "w") as f:
            json.dump({"laptop": "me@laptop", "tower": "root@192.0.2.10"}, f)
        with open(d + "/tune/docker.json", "w") as f:
            json.dump({"root@192.0.2.10": ["bun-qwen4", "/work/repo"]}, f)
        idletest.binaries.PCS, idletest.binaries.POOLS, idletest.TUNED = d + "/pcs.json", d + "/pools.json", d + "/tune"
        check("without names: every PC once, with its user name", idletest.other_pcs() == ["me@laptop", "root@192.0.2.10"], idletest.other_pcs())
        check("the container that pool tune was told is found", idletest.reach("root@192.0.2.10") == ("root@192.0.2.10", "bun-qwen4")
              and idletest.reach("me@laptop") == ("me@laptop", None) and idletest.reach("me@nas=box:/work/repo") == ("me@nas", "box"))
        p = run("pool", "--minutes", "0.05", "--every", "0.3", "--url", url, "--not-here", "root@192.0.2.10", "me@nas=box:/work/repo")
        boxes = sorted(read("../boxes").split())
        check("pool: the sampler runs in the containers", p.returncode == 0 and boxes == ["box", "bun-qwen4"] and "## me@nas" in read("REPORT-pool.md"), p.stdout + p.stderr)
        cluster(d, run, read, url)
        unasked(run, read)
        p = run("--url", "http://127.0.0.1:1")
        check("no running model: says what to start", p.returncode == 1 and "nothing answers" in p.stderr and "start qwen" in p.stderr, p.stderr)


parts()
whole()
sys.exit("%d failed" % len(failed) if failed else 0)
