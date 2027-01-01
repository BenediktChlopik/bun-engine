#!/usr/bin/env python3
"""bin/bun-engine swarm with a stand-in for the pool: who is asked what, and what happens when somebody does not answer. No GPU, no model.
python3 tests/checks/swarm_check.py"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path

tmp = tempfile.TemporaryDirectory()
D = tmp.name
os.environ.update(BUN_ENGINE_STATE=D + "/state", BUN_ENGINE_POOLS=D + "/pools.json", USERS_FILE=D + "/no-users", SWARM_DIR=D + "/swarm", HOME=D)
import cli_base  # noqa: E402  after the environment: it reads it once
import swarm as S  # noqa: E402

ok = True


def check(name, good, got=""):
    global ok
    ok &= bool(good)
    print("%s %s%s" % ("ok  " if good else "FAIL", name, "" if good else ": %r" % (got,)))


class Pool(BaseHTTPRequestHandler):
    """one address for all models; route: what the router says, broken: models that answer 500, silent: models that answer nothing"""
    seen, route, broken, silent = [], "code, translate", set(), set()
    meet = None  # a barrier: two workers must be inside a request at the same time

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(body)
        model, text = body["model"], body["messages"][-1]["content"]
        if Pool.meet and model in ("coder", "tongue"):
            try:
                Pool.meet.wait(20)
            except threading.BrokenBarrierError:
                model = "not at once"
        if model in Pool.broken or model == "not at once":
            self.send_response(500)
            self.end_headers()
            return self.wfile.write(b"out of memory")
        reply = Pool.route if model == "small" else "" if model in Pool.silent else "FINAL" if model == "big" else "<think>hm</think>from %s" % model
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())


server = ThreadingHTTPServer(("127.0.0.1", 0), Pool)
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d/v1" % server.server_port
CFG = {"port": server.server_port, "gpu_pools": {}, "pools": {n: {} for n in ("small", "coder", "tongue", "big")},
       "swarm": {"router": "small", "judge": "big", "roles": {"code": {"model": "coder", "about": "writes program code", "system": "You program."},
                                                             "translate": {"model": "tongue", "about": "translates"}}}}


def refused(call, word):
    try:
        call()
    except S.SwarmError as e:
        return word in str(e)
    return False


# ---- the pool file

check("without \"swarm\" in the pool file it is off", refused(lambda: S.setup({"pools": {}}), "off"))
for what, part in (("an unknown setting", dict(CFG["swarm"], speed=1)), ("no role", {"roles": {}}), ("an unknown model", dict(CFG["swarm"], judge="nobody")),
                   ("a role without a model", {"roles": {"code": {"about": "x"}}}), ("a name with spaces", {"roles": {"a b": {"model": "coder"}}})):
    check("refused: " + what, refused(lambda: S.setup(dict(CFG, swarm=part)), ""), part)
swarm = S.setup(CFG)

# ---- router, workers, judge

Pool.meet = threading.Barrier(2)
said = []
got = S.run(URL, swarm, "Write f and explain it in German", tokens=99, show=said.append)
Pool.meet = None
asked = {b["model"]: b for b in Pool.seen}
check("the router sees the roles and the task", "code: writes program code" in asked["small"]["messages"][0]["content"] and "Write f" in asked["small"]["messages"][0]["content"] and asked["small"]["temperature"] == 0, asked.get("small"))
check("each worker gets the whole task and its own system text, both at once", asked["coder"]["messages"] == [{"role": "system", "content": "You program."}, {"role": "user", "content": "Write f and explain it in German"}]
      and asked["tongue"]["messages"] == [{"role": "user", "content": "Write f and explain it in German"}] and asked["coder"]["max_tokens"] == 99 and all("answer" in r for r in got["workers"]), (asked, got))
judged = asked["big"]["messages"][0]["content"]
check("the judge gets the task and every answer, without the thinking", "Write f" in judged and "from coder" in judged and "from tongue" in judged and "<think>" not in judged, judged)
check("... and its answer is the result", got["answer"] == "FINAL" and any("FINAL" in x for x in said) and [r["role"] for r in got["workers"]] == ["code", "translate"], got)

Pool.seen.clear()
got = S.run(URL, swarm, "t", ["translate", "translate"], show=said.append)
check("--role: the router is not asked", [b["model"] for b in Pool.seen] == ["tongue", "big"] and got["router"] is None, Pool.seen)
check("... an unknown role is named", refused(lambda: S.route(URL, swarm, "t", ["sing"]), "no role \"sing\""))
for reply in ("I would take code, but not translate.", "", "sing"):
    Pool.seen.clear()
    Pool.route = reply
    check("a router that does not just name roles: nobody works (%r)" % reply, refused(lambda: S.run(URL, swarm, "t", show=said.append), "") and [b["model"] for b in Pool.seen] == ["small"], Pool.seen)
Pool.route = "`Code`."
check("... marks around a name do not matter", S.route(URL, swarm, "t") == ["code"])
Pool.route = "code, translate"
check("without a router: --role is needed", refused(lambda: S.route(URL, dict(swarm, router=None), "t"), "--role"))

Pool.broken = {"coder"}
said.clear()
got = S.run(URL, swarm, "t", show=said.append)
check("a worker that fails is named, the others go on", "error" in got["workers"][0] and got["answer"] == "FINAL" and any("failed" in x for x in said) and "from coder" not in Pool.seen[-1]["messages"][0]["content"], (got, said))
Pool.broken, Pool.silent = {"coder"}, {"tongue"}
Pool.seen.clear()
check("no worker answers: no judge", refused(lambda: S.run(URL, swarm, "t", show=said.append), "no worker answered") and "big" not in [b["model"] for b in Pool.seen], Pool.seen)
Pool.broken, Pool.silent = {"big"}, set()
said.clear()
got = S.run(URL, swarm, "t", show=said.append)
check("the judge fails: the answers of the workers are shown", "error" in got and "answer" not in got and "from coder" in said[-1] and "from tongue" in said[-1], said)
Pool.broken = set()
got = S.run(URL, dict(swarm, judge=None), "t", show=said.append)
check("without a judge: the answers themselves", "answer" not in got and "error" not in got and "from tongue" in said[-1], said)

# ---- the command


def cli(*args):
    return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "swarm", *args], env=os.environ, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)


def write(cfg):
    with open(D + "/pools.json", "w") as f:
        json.dump(cfg, f)


write({"pools": {}})
r = cli("hello")
check("command: off by default", r.returncode and "off" in r.stderr, r.stderr)
write(CFG)
Pool.seen.clear()
r = cli("hello")
check("command: without a running pool nothing is asked or started", r.returncode and "start pool" in r.stderr and not Pool.seen and not os.path.exists(D + "/state/pool.json"), r.stderr)
cli_base.write_state("pool", {"boot": cli_base.boot(), "terminal": True, "pid": os.getpid(), "start": cli_base.stat(os.getpid())[2]})  # this check plays the pool
before = open(D + "/pools.json").read()
r = cli("say", "--tokens", "-1")
check("command: a wrong number is refused", r.returncode and "--tokens" in r.stderr and not Pool.seen, r.stderr)
r = cli("Write", "f", "--role", "code", "--tokens", "50")
kept = os.listdir(D + "/swarm") if os.path.isdir(D + "/swarm") else []
check("command: task, --role and --tokens arrive", r.returncode == 0 and "FINAL" in r.stdout and Pool.seen[0]["model"] == "coder" and Pool.seen[0]["messages"][-1]["content"] == "Write f"
      and Pool.seen[0]["max_tokens"] == 50, r.stdout + r.stderr)
check("... the run is kept, the pool file stays as it was", len(kept) == 1 and json.load(open(D + "/swarm/" + kept[0]))["answer"] == "FINAL" and open(D + "/pools.json").read() == before, kept)
Pool.broken = {"big"}
r = cli("Write f")
check("command: a failed judge ends with an error, the answers are there", r.returncode == 1 and "from coder" in r.stdout and len(os.listdir(D + "/swarm")) == 2, r.stdout + r.stderr)

server.shutdown()
tmp.cleanup()
sys.exit(0 if ok else 1)
