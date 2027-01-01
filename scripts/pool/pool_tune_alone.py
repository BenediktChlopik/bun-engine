"""A part of pool_tune_rpc.py: "cluster tune --compare". Is one card alone faster than all PCs together (issue #127, A6)? Every PC that has the model's files
runs the whole model by itself, with what its "rusting tune" found, and gets the same work as the PCs together: with 1 chat at once and with as many as the
cluster takes. At the end it says which way is the fastest, also if that leaves PCs out. It changes nothing in the pool file for that."""

import shlex
import signal
import subprocess
import threading

import pool_tune as P
import pool_tune_load as load
import pool_tune_runs as stat
import pool_tune_use
import pools
import pools_chats
import rusting_cluster

SAME_FOR_ALL = ("--model", "--ctx", "--kv")  # of the cluster's command: the PC that runs alone gets them too
ALONE = 128  # tokens that one chat writes while nobody else does


def words_of(job):
    """[--model X, --ctx N, ...] as the cluster's command has them"""
    cmd = job["cmd"][:job["cmd"].index("--") if "--" in job["cmd"] else len(job["cmd"])]
    return [x for flag in SAME_FOR_ALL if flag in cmd[:-1] for x in (flag, cmd[cmd.index(flag) + 1])]


def pcs_of(t, job):
    """{name: Pc} of all PCs of the cluster"""
    rusting_cluster.docker_known([])  # what "cluster --docker" was told
    P.DOCKER.update(rusting_cluster.DOCKER)
    P.Pc.lossy, words = t.a.lossy, "".join(" " + shlex.quote(x) for x in words_of(job))
    repo = t.pcs.get("repo") or "bun-engine"
    out = {"this PC": P.Pc("this PC", None, None), **{x: P.Pc(x, x, repo) for x in [*t.helpers, t.pcs["files"]]}}
    for pc in out.values():
        pc.words = words
    return out


def able(t, job):
    """those that can run the model alone; says why the others are not measured"""
    every = pcs_of(t, job)
    P.at_once(lambda p: p.has.update(p.ask()), list(every.values()))
    out = {}
    for name, pc in every.items():
        why = pc.problem()
        if why:
            P.say("note    : %s is not measured alone: %s" % (name, why))
        else:
            out[name] = pc
    return out


class Single(P.Server):
    """the whole model on one PC, for one try"""

    def __init__(self, pc, users):
        self.port, self.file, self.stop_with = pools.users.free_port(), "%s/alone-%s.log" % (P.STATE, pc.name), signal.SIGTERM
        line = "exec python3 scripts/pool/pool_tune_pc.py serve --port %d --users %d%s%s" % (self.port, users, " --lossy" if pc.lossy else "", pc.words)
        with open(self.file, "w") as log:
            self.proc = subprocess.Popen(pc.command(line, self.port), cwd=P.ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


def once(t, config, end):
    """the work once on one PC alone; END stops the server"""
    server = Single(t.singles[config["alone"]], config["users"])
    failed = True
    try:
        why = server.ready()
        got = {"error": why} if why else work(t, server, config)
        if not why and server.proc.poll() is not None:
            got = {"error": "the server on %s ended in the middle   (%s)" % (config["alone"], server.file)}
        failed = "error" in got
    finally:
        end(server)
    if failed:
        got["error"] += "   (log of this try: %s)" % stat.keep_log(server.file)
    return got


def work(t, server, config):
    """the load that the PCs together get, through the same kind of address"""
    name, pc = config["alone"], t.singles[config["alone"]]
    door = pools.gate(("127.0.0.1", 0), {name: server.port}, {name: True}, True, ready={name}, among={"all": [name]})
    desk = door.RequestHandlerClass.desk
    desk.places.follow(name, config["users"], pools_chats.window(t.job_cmd))
    desk.book.say = desk.places.say = lambda *_, **__: None
    threading.Thread(target=door.serve_forever, daemon=True).start()
    meter, port = None, door.server_address[1]
    try:
        try:
            stat.warm_up(port, t.a.fill)
            ask = [{"role": "user", "content": "Alone %s. Count the stations of a railway line." % t.prompts}]
            alone, undrafted = load.ask(port, ask, ALONE), load.ask(port, ask, ALONE, extra=stat.NO_DRAFTS)
        except Exception as e:  # what a server that does not answer as it should does
            return {"error": "%s: %s" % (type(e).__name__, e)}
        meter = pool_tune_use.Meter({name: (pc.to, pc.has.get("index", 0))})
        got = load.day(port, t.prompts, t.a.people, t.a.fill)
        if "error" not in got:
            t.seen(config, alone, undrafted, meter.stop())
            meter = None
        return got
    finally:
        if meter:
            meter.stop()
        door.shutdown()
        door.server_close()


def measure(t, config):
    """the runs of one way, or None: it failed, or the time is up before all are there"""
    got = t.runs(config, stat.RUNS)
    if "error" in got[-1]:
        P.say("          failed: %s" % got[-1]["error"])
        return None
    if len(got) < stat.RUNS:
        t.cut = True
        return None
    P.say("          %s" % stat.told(got))
    return got


def compare(t, job):
    """every PC that can, alone; what came of it is in t.extra["alone"] = {name: its better number of chats}"""
    t.job_cmd, t.singles = job["cmd"], able(t, job)
    found = t.extra["alone"] = {}
    for name, pc in t.singles.items():
        for users in sorted({1, job["chats"]}):
            config = dict({"alone": name, "users": users}, **({"own_lossy": True} if t.a.lossy else {}))
            if t.over() and len(t.saved.data["tries"].get(t.key(config), [])) < stat.RUNS:
                t.cut = True
                return
            t.count += 1
            P.say("try %-4d: %s alone (%s), %d chat(s) at once" % (t.count, name, pc.has["card"], users))
            got = measure(t, config)
            if got and (name not in found or gain(stat.median(got), found[name]) > 2):
                found[name] = dict(stat.median(got), users=users, runs=got)


def gain(new, old):
    """2 for two equal ones, more for the faster one: by the time for an answer and by what is written in a second"""
    return old["mean"] / new["mean"] + new["total"] / old["total"]


def advice(t):
    """which way is the fastest of all that was measured"""
    found = t.extra.get("alone")
    if not found:
        return
    faster = [n for n in found if stat.clearly(found[n]["runs"], t.kept)]
    if faster:
        name = max(faster, key=lambda n: gain(found[n], t.result))
        P.say("advice  : %s alone, %d chat(s) at once, is faster than the PCs together: %s\n          How to run it so: docs/pools.md, \"Three whole copies\". The pool file keeps the best of the PCs together."
              % (name, found[name]["users"], P.told(found[name])))
    else:
        P.say("advice  : no PC alone was faster than the PCs together (measured alone: %s)" % ", ".join(found))
    if len(found) > 1:
        P.say("          each PC with its own copy would together write at most %.1f tok/s: the figures alone added up, not measured together (\"cluster tune --copies\" does that)"
              % sum(x["total"] for x in found.values()))
