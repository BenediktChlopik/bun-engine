#!/usr/bin/env python3
"""bin/bun-engine cluster example | plan [--llama] [FILE] | up [--llama] [FILE]       several models at once, each on its own part of the PC

A virtual hardware pool is a part of the PC with one model on it: GPUs, FPGA boards and CPU cores. One command and one address run all of
them; underneath, every model has its own server process. Boards and cores are never in two pools. A GPU is in two pools only if each takes a
fixed part of its memory ("vram"): then both models compute on it in turns. All pools share the RAM's bandwidth and the PCIe bus.

  example   print a configuration to start from: bin/bun-engine cluster example > runs/pools.json
  plan      check the configuration against this PC and show every command, start nothing
  up        start all pools and one address for all of them (default http://127.0.0.1:8000/v1); "model" in a request picks the pool.
            Ctrl-C stops everything. A pool that ends on its own is reported and answers 503; the others keep running.
  --llama   this time every Qwen4 and Muse of the file runs on llama.cpp instead, Qwen4 with the settings of "start qwen --llama"
            and the window of the file; options that only the other engine knows are left out. The file stays as it is
In the background, and with single models loaded and unloaded while it runs: bin/bun-engine (start pool, pool load|unload|swap).

FILE (default runs/pools.json):
  {"port": 8000,
   "gpu_pools": {"GPUPOOL": {"gpus": [0, 1], "vram": 3000}},     optional names for groups of cards ("vram": MiB on each card)
   "pools": {"NAME": {"engine": "rusting | strata | cluster | muse | ternary | fpga | embed | speak",
                                          (rusting = RustingStrata, the standard: Qwen4, or Muse with "args": ["--muse"]; strata: Qwen4;
                                          on llama.cpp: cluster = Qwen4, muse = Muse;
                                          fpga: bun-engine's own engine, the ternary AitherZeal, on "boards", or without them on the CPU;
                                          board: the same, only with boards)
                      "gpus": [0],        cards as nvidia-smi counts (strata: the first one computes the model), or "GPUPOOL"
                      "vram": 3000,       MiB that this model may use on each of its cards (cluster and muse only)
                      "boards": 2,        FPGA boards (cluster, muse, rusting, fpga), handed out in the order of the file
                      "cores": 4,         physical CPU cores (default: an equal part of what is left)
                      "args": [],         further options of that engine
                      "off": false,       true: in the file, but not loaded (it takes no GPU, board or core)
                      "chats": 2,         a Qwen4 on RustingStrata: so many chats at once, 1 to 8. Without it (one model over several PCs: 4) 2 on a card of 8 GB or less and up to 4 above, as
                                          many as fit ("bin/bun-engine cluster chats", scripts/pool/pools_chats.py). Beside "pools": for all of them
                      "wanted": false,    true, with "off": it is started as soon as there is room, without taking any away ("pool load NAME --when-free")
                      "keep": false,      true: it never makes room for another model that somebody asks for ("auto")
                      "model": "",        Muse, fpga: a GGUF file; ternary: a file or org/repo
                      "remote": "",       http://HOST:8100 of another PC that runs the same model while nobody needs its card (there: bin/bun-engine
                                          share). Requests go there first; this PC's model answers when it is busy, off or already has one
                      "rpc": true,        false: with "pcs" (below) this model stays on this PC
                      "over_pcs": {},     written by "cluster tune" for a model over all PCs: chats at once, pieces of a prompt, division of the layers,
                                          CPU threads and card room of each PC
                      "env": {}},
             "NAME2": {"like": "NAME"},   a copy: its own name in requests, but the server of NAME answers it, as one more of its parallel
                      users. No second model in memory. NAME then gets "--parallel" (strata) or "--users" (cluster, muse: they share the
                      window equally), for itself and every loaded copy. rusting: they share its "chats"
             "FAR": {"url": "http://192.168.1.20:8080"}     a server on another PC ("Q4_HOST=0.0.0.0 bin/bun-engine start rusting" there): it
                      answers through this address like a model here. "model": its name there, if that PC runs a pool, and "key": a key of that
                      pool. "chats": how many it is given at once, in place of what its server says (a pool and "share" say it, else 1). Nothing of it runs
                      on this PC. For a PC on which somebody plays: "remote" above
             "BOTH": {"among": ["FAR", "NAME"]}}}     a name for several of them: each request goes to the one that knows the chat, else to the
                      one with the fewest requests, in this order. One that does not answer is left out. Two chats then write at the same time
"agents": {"anna-coder": {"model": "NAME", "user": "anna", "system": "You ...", "thinking": "high", "temperature": 0.6}} beside "pools": names that answer with settings of
their own, also at http://127.0.0.1:8000/agents/anna-coder/v1 ("bin/bun-engine cluster agent", scripts/pool/pools_agents.py)
"pcs": {"files": "me@laptop", "helpers": ["me@gaming"]} beside "pools" ("bin/bun-engine cluster pcs"): a Qwen4 on RustingStrata is then one model over all
these PCs, its layers divided among their cards (RPC, "cluster --rusting"), one such model at a time. "files": the PC with the model files. A helper on which
a game runs, or that does not answer, is left out. Copies on several PCs stay what they were: "url", "remote" and "among".
"auto": true, or {"idle": 60, "wait": 600} beside "pools" ("bin/bun-engine cluster auto on"): a request for a model that is not loaded waits, and the model
is started as soon as there is room, beside the others if they fit. If one is in the way that nobody has asked for "idle" seconds, it makes room. After "wait"
seconds the request is refused with the reason. How "room" is judged: scripts/pool/pools_demand.py.
Other people in the network (Q4_HOST=address) need a key: bin/bun-engine users add NAME
"""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)

# Its parts: pools_plan.py (the pool file, checked against this PC, and the commands), pools_server.py (the one address in front of the models),
# pools_members.py (the servers on other PCs), pools_demand.py (models that are started when somebody asks for them), pools_agents.py (names with settings of their own) and pools_log.py (the log of the requests).
# Here: starting and ending the models' servers, and the words of the command line. Others take names from this file (pools.NAME); they are passed on below.

import ports as standard
import dual
import kept_logs
import pools_agents
import pools_chats
import pools_judge_capture
import pools_log
import remote
import users
from pools_demand import decide, Demand, settings  # noqa: F401  settings: for bin/bun-engine
from pools_plan import die, EXAMPLE, groups_of, no_jlens, on_llama, plain_http, plan, read, ROOT, servers_of, show, this_pc
from pools_server import copies_of, Desk, Handler, probe, remotes_of, Server

# what others take from this file by its name
from pools_plan import ENGINES, is_muse, llama_args, ram_gib, rusting_tuned, SMALL, split, STANDARD  # noqa: F401
from pools_server import connect, Spread  # noqa: F401


def gate(address, ports, alive, open_door, off=(), like=None, far=None, ready=(), running=None, only=None, about=dict, among=None, speeds=None, spread=None, demand=None):
    """one address for all pools; ports: {name: port, or an entry of servers_of()}, alive: {name: bool}, off: names that are not loaded, like: {copy: model},
    far: {name: remote.Remote}, ready: names that answer, running: {name: requests at work}, among: {name: the names behind it}. up() changes them while
    it serves. speeds: a file that keeps how fast they are, spread: how requests are given to them. only: every request is for this model; about(): more for /health;
    demand: models on request (pools_demand.Demand)"""
    desk = Desk(ports, alive, off, like, far, ready, running, among, speeds, spread, demand)
    return Server(address, type("Gate", (Handler,), {"desk": desk, "open_door": open_door, "only": only, "about": staticmethod(about)}))


def proc_stat(pid):
    """the fields of /proc/PID/stat behind the name (state, parent, group, ... [19]: start time), or None"""
    try:
        with open("/proc/%s/stat" % pid) as f:
            return f.read().rsplit(") ", 1)[1].split()
    except OSError:
        return None


def group(pid):
    """the processes that still run in the group of one model (its server and what that started)"""
    return [e for e in os.listdir("/proc") if e.isdigit() and (f := proc_stat(e)) and int(f[2]) == pid and f[0] != "Z"]


def end(procs, patience=90):
    """stop models with everything they started (the board server parks its conversation on disk first, hence the long wait)"""
    for sig, wait in ((signal.SIGTERM, patience), (signal.SIGKILL, 10)):
        for p in procs:
            if group(p.pid):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass
        until = time.time() + wait
        while time.time() < until:
            for p in procs:
                p.poll()
            if not any(group(p.pid) for p in procs):
                return
            time.sleep(0.1)


def stays(running, new):
    """True if a running model can stay as it is: the same settings and boards, and no core to give up (more cores would need a restart,
    so it keeps the ones it has). Which cores it got does not matter."""
    return running["spec"] == new["spec"] and running["boards"] == new["boards"] and running["cores"] <= new["cores"]


def listens(port):
    """is something listening there? A busy engine does, one that is being started anew does not yet"""
    try:
        socket.create_connection(("127.0.0.1", port), 2).close()
        return True
    except ConnectionRefusedError:
        return False
    except OSError:
        return True


def log_name(name):
    """a model's name as a part of a file's name"""
    return re.sub(r"[^\w.-]", "_", name)


class Running:
    """the models that run for a file, and what their address (gate) reads while it serves"""

    def __init__(self, cfg, state):
        """state: a file that says what runs, for bin/bun-engine, or None"""
        self.file, self.on, self.out = cfg, set(), set()  # what the file says; models that a request started, and those that made room for one
        self.demand, self.desk = Demand(cfg), None
        self.cfg, self.state, self.written = self.with_names(), state, None
        self.ports, self.alive, self.models, self.ready, self.far = {}, {}, {}, set(), {}  # models: {name: {"job", "proc", "start"}}
        self.off, self.like, self.among, self.elsewhere = set(), {}, {}, {}
        self.seq, self.error = 0, None
        self.names()
        self.other_servers()

    def with_names(self, more=(), less=()):
        """the pool file as it holds now: with what requests started and what made room for them; more, less: and with these, without those"""
        on, out, pools = self.on | set(more), (self.out | set(less)) - set(more), {}
        for n, p in self.file["pools"].items():
            pools[n] = {k: v for k, v in p.items() if k != "wanted" and (k != "off" or n not in on or n in less)}
            if n in out:
                pools[n]["off"] = True
        for p in pools.values():
            if "like" in p and pools.get(p["like"], {}).get("off"):  # a copy without its model
                p["off"] = True
        return dict(self.file, pools=pools)

    def names(self):
        """the names of the file that need no server of their own"""
        for have, want in ((self.off, {n for n, p in self.cfg["pools"].items() if p.get("off")}), (self.like, copies_of(self.cfg)), (self.among, groups_of(self.cfg))):
            have.clear()
            have.update(want)

    def forget_servers(self):
        """servers on other PCs that are no longer in the file"""
        new = servers_of(self.cfg)
        for n in [n for n in self.elsewhere if n not in new]:
            del self.elsewhere[n], self.ports[n], self.alive[n]

    def other_servers(self):
        """servers on other PCs that the file names now; whether they answer look() finds out"""
        new = servers_of(self.cfg)
        for n in new:
            self.alive.setdefault(n, False)
        self.elsewhere.update(new)
        self.ports.update(new)

    def other_pcs(self):
        """PCs that have the same model as one here ("remote")"""
        want = remotes_of(self.cfg)
        for n in [n for n in self.far if want.get(n) != self.far[n].url]:
            self.far.pop(n).closed = True
        for n in set(want) - set(self.far):
            self.far[n] = remote.Remote(n, want[n])

    def look(self):
        """do the servers on other PCs answer? For a thread of its own"""
        while True:
            for name, where in dict(self.elsewhere).items():
                slots, why = probe(where)
                now = bool(slots)
                if self.elsewhere.get(name) == where:
                    if now:  # a proxy to the internet names no number of places: the file does
                        self.desk.places.there(name, self.cfg["pools"].get(name, {}).get("chats", slots))
                    if now != self.alive.get(name) or why and why != self.desk.away.get(name):  # also one that never answered
                        print("%s: %s on %s:%d%s" % ("ready   " if now else "away    ", name, where[1], where[2], ", it " + why if why else ""), flush=True)
                    self.alive[name], self.desk.away[name] = now, why
                    if cut := self.desk.flights.asked(name, why):
                        print("gone    : %s, %d waiting request%s taken from it" % (name, cut, "s" * (cut != 1)), flush=True)
            time.sleep(5)

    def publish(self):
        if not self.state:
            return
        now = {"pid": os.getpid(), "seq": self.seq, "error": self.error, "models": {n: {
            "state": "ended" if not self.alive[n] else "ready" if n in self.ready else "loading",
            "pid": m["proc"].pid, "start": m["start"], "engine": m["job"]["engine"], "cores": m["job"]["cores"], "port": self.ports.get(n),
            "chats": self.desk.places.shown(n, self.desk.running.get(n, 0)), **({"remote": self.far[n].state} if n in self.far else {})}
            for n, m in self.models.items()},
            "far": {n: "ready" if self.alive[n] else "away" for n in dict(self.elsewhere)},
            "places": {n: self.desk.places.shown(n, self.desk.running.get(n, 0)) for n in dict(self.elsewhere) if self.alive.get(n)},
            "auto": bool(self.demand.auto), "waiting": self.demand.shown(), "on": sorted(self.on), "out": sorted(self.out)}
        if now != self.written:
            with open(self.state + ".tmp", "w") as f:
                json.dump(now, f)
            os.replace(self.state + ".tmp", self.state)
            self.written = now

    def load(self, job):
        name, free = job["name"], users.free_port()
        while free in [x if isinstance(x, int) else x[2] for x in self.ports.values()]:
            free = users.free_port()
        fill = str(free)
        env = dict(os.environ, **{k: v.replace("{port}", fill) for k, v in job["env"].items()})
        cmd = ["taskset", "-c", job["cpus"]] + [a.replace("{port}", fill) for a in job["cmd"]]
        logs = os.environ.get("POOLS_LOGS")  # "start pool": a log for each model, so that one can tell whose line it is
        log = "%s/pool-%s.log" % (logs, log_name(name)) if logs else None
        if log:
            kept_logs.keep(log)  # a model that is loaded anew: what it wrote before stays for "logs --day"
        out = open(log, "w") if log else None
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=out, start_new_session=True)  # Ctrl-C reaches only this script
        if out:
            out.close()
        self.ports[name], self.alive[name] = free, True
        self.desk.places.follow(name, job["chats"], pools_chats.window(job["cmd"]),
                                queue=(self.cfg.get("pools") or {}).get(name, {}).get("queue", self.cfg.get("queue")),
                                burst=(self.cfg.get("pools") or {}).get(name, {}).get("burst", self.cfg.get("burst")))
        (self.desk.split.add if job.get("split") else self.desk.split.discard)(name)
        self.desk.pcs[name] = 1 + len(self.cfg["pcs"].get("helpers", [])) if job.get("split") else 1
        (self.desk.mute.add if job["engine"] in SMALL else self.desk.mute.discard)(name)
        self.desk.native[name] = remote.goes_on(job)
        self.desk.spread.forget(name)
        self.models[name] = {"job": job, "proc": proc, "start": int(proc_stat(proc.pid)[19])}
        self.ready.discard(name)
        self.publish()

    def cores_for(self, job, others):
        """the job on cores that none of these models has. If they hold all of them, on some of theirs: nobody is stopped for a core"""
        taken, phys = {int(c) for n in others for c in self.models[n]["job"]["cpus"].split(",")}, dual.cores()
        free = [c for c in phys if not taken & set(c[1])]
        part = free[:job["cores"]] if len(free) >= job["cores"] or not self.demand.auto else (free + [c for c in reversed(phys) if c not in free])[:job["cores"]]
        return dict(job, cpus=dual.cpu_list(part))

    def leave(self, names):
        """these models make room for one that somebody waits for"""
        gone = [n for n in names if n not in self.models or not self.alive[n] or self.desk.close(n)]
        for n in gone:
            print("room    : %s ends for another model" % n, flush=True)
            self.ready.discard(n)
        end([self.models[n]["proc"] for n in gone if n in self.models])
        for n in gone:
            if n in self.models:
                del self.models[n], self.ports[n], self.alive[n]
            self.on.discard(n)
            if not self.file["pools"][n].get("off"):
                self.out.add(n)
            elif self.file["pools"][n].get("wanted"):  # back in the queue
                self.demand.wish(n)
        self.cfg = self.with_names()
        self.names()

    def serve(self):
        """starts what somebody waits for, as far as there is room"""
        for name, asked, waited in self.demand.turn():
            base = self.demand.like.get(name, name)
            if base in self.models and self.alive[base] and base not in self.ready:
                self.demand.say(name, "it is loading")
                continue
            what, more = decide(self, name, not asked, waited)
            if what == "wait":
                self.demand.say(name, more)
            elif what == "never":
                self.demand.fail(name, more)
            elif what == "leave":
                self.leave(more)
                break  # what is free now is looked at anew
            else:
                self.on |= {n for n in (name, base) if self.file["pools"][n].get("off")}
                self.out -= {name, base}
                self.cfg = self.with_names()
                self.names()
                if what == "load":
                    print("asked   : %s is started" % name, flush=True)
                    if base in self.models:  # it ended by itself; nothing of it may be left
                        end([self.models[base]["proc"]])
                    self.load(self.cores_for(more, [n for n in self.models if n != base and self.alive[n]]))
                if not asked and (what == "name" or base in self.ready):
                    self.demand.done(name)

    def change(self, jobs):
        """make what runs match the file: stop what is gone, changed or ended, then start what is missing"""
        new = {j["name"]: j for j in jobs}
        # with models on request each start would share the cores anew: what runs keeps those it has
        same = (lambda a, b: a["spec"] == b["spec"] and a["boards"] == b["boards"]) if self.demand.auto else stays
        keep = {n for n, m in self.models.items() if n in new and self.alive[n] and same(m["job"], new[n])}
        leave = [n for n in self.models if n not in keep]
        for n in leave:
            self.alive[n] = False
            print("stopping: %s" % n, flush=True)
        end([self.models[n]["proc"] for n in leave])
        for n in leave:
            self.ready.discard(n)
            del self.models[n], self.ports[n], self.alive[n]
        for n, job in new.items():
            if n not in keep:
                self.load(self.cores_for(job, self.models))

    def read_again(self, path, llama):
        """the file changed. One that does not fit changes nothing but the error in the state"""
        said = asked_for(self.state)
        try:
            file, jobs, warnings = planned(path, llama)
        except SystemExit as e:
            self.error = str(e)
            print(self.error, flush=True)
        else:
            self.file, self.error = file, None
            self.demand.follow(file)
            for n in set(said["unload"]) & set(self.demand.waiting):
                self.demand.fail(n, "it was taken off the list", broken=False)
            is_off = {n for n, p in file["pools"].items() if p.get("off")}
            on, out = (self.on & is_off) - set(said["unload"]), {n for n in self.out if n in file["pools"] and n not in is_off} - set(said["load"])
            for self.on, self.out in ((on, out), (set(), out), (set(), set())):  # what the user says goes before what requests started
                self.cfg = self.with_names()
                try:
                    jobs, warnings = plan(self.cfg, *this_pc())
                    break
                except SystemExit:
                    continue
            show(jobs, warnings)
            self.names()
            self.desk.agents = pools_agents.of(file)
            self.desk.no_jlens = {n: no_jlens(self.cfg, n) for n in self.cfg["pools"]}
            self.forget_servers()  # before change(): a model may take over the name
            self.change(jobs)
            self.other_servers()  # behind it: and the other way round
            self.other_pcs()
        self.seq += 1

    def check(self):
        """which models ended, which are ready?"""
        for name, m in self.models.items():
            if self.alive[name] and m["proc"].poll() is not None:
                self.alive[name] = False
                if name not in self.ready:  # somebody may wait for it
                    self.demand.fail(name, "it ended while it was loading (exit code %d). See: bin/bun-engine logs pool" % m["proc"].returncode)
                self.ready.discard(name)
                print("pools: %s ended (exit code %d); the others keep running" % (name, m["proc"].returncode), flush=True)
            elif self.alive[name] and name in self.ready and m["job"].get("split") and not listens(self.ports[name]):
                self.ready.discard(name)  # a game took one of its PCs, or gave it back
                self.desk.spread.forget(name)
                print("again   : %s is starting anew" % name, flush=True)
            elif self.alive[name] and name not in self.ready and dual.healthy(self.ports[name]):
                self.demand.used(name)  # those who waited for it have a moment to begin
                self.ready.add(name)
                self.demand.done(name)
                print("ready   : %s" % name, flush=True)


def up(cfg, jobs, path, llama=False):
    port, host = cfg.get("port", standard.POOL), os.environ.get("Q4_HOST", "127.0.0.1")
    open_door = not users.load_keys()
    if open_door and host not in ("127.0.0.1", "localhost", "::1"):
        die("make keys before you open this to the network: bin/bun-engine users add NAME")
    state = os.environ.get("POOLS_STATE")  # bin/bun-engine: write here what runs, and re-read FILE on SIGHUP
    run = Running(cfg, state)
    for name, (tls, there, its_port, key, _) in run.elsewhere.items():
        if not tls and there not in ("127.0.0.1", "localhost", "::1"):
            print(plain_http(name, there, its_port, key), flush=True)
    door = gate((host, port), run.ports, run.alive, open_door, run.off, run.like, run.far, run.ready, among=run.among,
                speeds=state + ".speed" if state else None, spread=cfg.get("spread"), demand=run.demand)  # first, so that a busy port shows before a model is loaded
    run.desk = door.RequestHandlerClass.desk
    run.desk.agents = pools_agents.of(cfg)
    run.desk.no_jlens = {n: no_jlens(run.cfg, n) for n in run.cfg["pools"]}
    pools_log.follow(run.desk.book)
    run.desk.judge = pools_judge_capture.Judge(run.desk.book.note)

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    wanted = []
    if state:
        signal.signal(signal.SIGHUP, lambda *_: wanted.append(1))
    elif signal.getsignal(signal.SIGHUP) == signal.SIG_DFL:  # a closed terminal must not leave the models behind
        signal.signal(signal.SIGHUP, interrupted)
    try:
        for j in jobs:
            run.load(j)
        run.other_pcs()
        threading.Thread(target=door.serve_forever, daemon=True).start()
        threading.Thread(target=run.look, daemon=True).start()
        print("address : http://%s:%d/v1, models: %s" % (host, port, ", ".join([*run.ports, *run.among])), flush=True)
        looked = 0
        while state or run.elsewhere or run.demand.auto or run.demand.waiting or any(run.alive.values()):  # under bun-engine the address stays up with nothing loaded
            if wanted:
                wanted.clear()
                run.read_again(path, llama)
                door.RequestHandlerClass.desk.spread.follow(run.cfg.get("spread"))
            run.check()
            run.desk.places.calm(run.desk.running)
            run.desk.relax()
            if run.demand.waiting and time.monotonic() - looked >= 1:
                run.serve()
                looked = time.monotonic()
            run.publish()
            time.sleep(1 if not state else 0.3)
        die("every pool has ended")
    except KeyboardInterrupt:
        print("stopping all pools", flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        end([m["proc"] for m in run.models.values()])


def asked_for(state):
    """{"load", "unload": names} that the command behind this signal is about (cli_pool.py writes them)"""
    try:
        with open(state + ".asked") as f:
            said = json.load(f)
        os.remove(state + ".asked")
        return {"load": said.get("load", []), "unload": said.get("unload", [])}
    except (OSError, ValueError, TypeError):
        return {"load": [], "unload": []}


def planned(path, llama):
    """(what the file says, the servers for it, warnings), or die"""
    cfg, notes = on_llama(read(path)) if llama else (read(path), [])
    jobs, warnings = plan(cfg, *this_pc())
    return cfg, jobs, notes + warnings


def main():
    argv = sys.argv[1:]
    llama = "--llama" in argv[1:]
    argv = argv[:1] + [a for a in argv[1:] if a != "--llama"]
    if argv == ["example"]:
        print(json.dumps(EXAMPLE, indent=2))
    elif argv[:1] in (["plan"], ["up"]) and len(argv) <= 2:
        path = argv[1] if len(argv) == 2 else ROOT + "/runs/pools.json"
        cfg, jobs, warnings = planned(path, llama)
        show(jobs, warnings)
        if argv[0] == "up":
            up(cfg, jobs, path, llama)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
