#!/usr/bin/env python3
"""Parts of the cluster (one model over several PCs, and the pool in front of it; issue #127) by calling their functions: no server, no engine, no SSH.

usage: python3 tests/checks/cluster_parts_check.py"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401

import pool_tune as P  # noqa: E402
import pool_tune_alone as A  # noqa: E402
import pool_tune_pc  # noqa: E402
import pool_tune_rpc as R  # noqa: E402
import pools_server  # noqa: E402
import rusting_cluster as C  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def ready_only_when_loaded():
    asked = []

    def answer(url, timeout=None):
        asked.append(url)
        if isinstance(told, Exception):
            raise told
        return io.BytesIO(told)
    real, C.urllib.request.urlopen = C.urllib.request.urlopen, answer
    try:
        seen = []
        for told in (urllib.error.HTTPError("u", 503, "loading", None, None), b'{"status":"loading"}', b'{"status":"ok","loaded":false}', b"<html>",
                     b'{"status":"ok"}', b"{}"):
            seen.append(C.loaded("http://127.0.0.1:1/v1"))
    finally:
        C.urllib.request.urlopen = real
    check("cluster: \"ready\" only once /health says the model is loaded", seen == [False, False, False, False, True, True]
          and set(asked) == {"http://127.0.0.1:1/health"}, (seen, asked))
    far = type("Far", (), {"state": "ready"})()
    alive = {"split": True, "one": True, "laptop": True, "gone": False, "shared": True}
    ports = {"split": 1, "one": 2, "laptop": (False, "laptop", 3, "", ""), "gone": 4, "shared": 5}
    desk = pools_server.Desk(ports, alive, set(), {"copy": "split"}, {"shared": far}, {"one"}, {}, {"all": ["split", "one"], "big": ["split"]}, None)
    got = desk.loaded()
    check("pool /health: a model that still loads is not ready, nor is its copy or a name for it alone", got == {
        "split": False, "one": True, "laptop": True, "gone": False, "shared": True, "copy": False, "all": True, "big": False}, got)
    check("... while answering() stays: it runs", desk.answering()["split"] and desk.answering()["big"])
    desk.ready.add("split")
    check("... and once the engine said so, it is ready", desk.loaded()["split"] and desk.loaded()["copy"] and desk.loaded()["big"])


def kernels_compiled_once():
    real = C.rusting.cards, C.DOCKER_FILE, dict(C.DOCKER)
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as d:
        C.rusting.cards, C.DOCKER_FILE = (lambda: [(0, "NVIDIA GeForce GTX 1660", 6144)]), d + "/docker.json"
        C.DOCKER.clear()
        try:
            with contextlib.redirect_stdout(out):  # --dry-run: only says the commands, asks no PC and starts nothing
                C.cluster(["me@laptop", "--helper", "root@tower", "--docker", "root@tower=box:/work/repo", "--kv", "q4", "--dry-run"])
        finally:
            C.rusting.cards, C.DOCKER_FILE = real[:2]
            C.DOCKER.clear()
            C.DOCKER.update(real[2])
    lines = {x.split(":")[0].strip(): x for x in out.getvalue().splitlines() if ":" in x}
    check("cluster: each worker compiles the kernels for the window it will be asked for", "STRATA_KV=q4" in lines.get("env", "")
          and "STRATA_KV=q4" in lines.get("helper", ""), out.getvalue())
    check("... in a Docker container they are kept in the repository", "STRATA_CUBIN_CACHE_DIR=/work/repo/runs/rusting/cubins" in lines.get("helper", "")
          and "CUBIN" not in lines.get("env", "") and "CUBIN" not in lines.get("there", ""), out.getvalue())


def asked_where_the_start_is_known():
    spread = pools_server.Spread()
    chat = [{"role": "user", "content": "a long shift report " * 400}]
    first = spread.marks({"messages": chat})
    spread.note("second", first)
    later = spread.marks({"messages": chat + [{"role": "assistant", "content": "noted"}, {"role": "user", "content": "go on"}]})
    check("pool: a chat goes to the model that has read its start, not to the first of the list", spread.order(["first", "second"], later) == ["second", "first"],
          spread.words(["first", "second"], later))
    spread.forget("second")
    check("... not any more once that engine has started anew", spread.order(["first", "second"], later) == ["first", "second"] and not spread.known("second", later))


class Fake:
    """as much of pool_tune_rpc.Tuner as "--compare" uses; FIGURES: {(PC, chats): (seconds, tok/s) or an error}"""

    def __init__(self, figures):
        self.figures, self.asked = figures, []
        self.a, self.saved = argparse.Namespace(lossy=False), argparse.Namespace(data={"tries": {}})
        self.count, self.cut, self.extra = 0, False, {}
        self.result = {"mean": 20.0, "total": 24.0, "wait": 7.0}
        self.kept = [self.result] * 3  # the runs of the PCs together

    def over(self):
        return False

    def key(self, config):
        return "%s %d" % (config["alone"], config["users"])

    def runs(self, config, n):
        self.asked.append((config["alone"], config["users"], n))
        got = self.figures[config["alone"], config["users"]]
        return [{"error": got}] if isinstance(got, str) else [{"mean": got[0], "total": got[1], "wait": 7.0}] * n


def compared(figures):
    t, out = Fake(figures), io.StringIO()
    names = sorted({name for name, _ in figures})
    real, A.able = A.able, lambda *_: {n: argparse.Namespace(has={"card": "a card"}) for n in names}
    try:
        with contextlib.redirect_stdout(out):
            A.compare(t, {"chats": 4, "cmd": ["cluster"]})
            A.advice(t)
    finally:
        A.able = real
    return t, out.getvalue()


def one_card_against_all():
    t, out = compared({("gaming", 1): (12.0, 40.0), ("gaming", 4): (10.0, 50.0), ("laptop", 1): (25.0, 20.0), ("laptop", 4): "no room"})
    check("cluster tune --compare: each PC alone, with 1 chat and with the cluster's number, each as often as every setting",
          t.asked == [("gaming", 1, 3), ("gaming", 4, 3), ("laptop", 1, 3), ("laptop", 4, 3)], t.asked)
    check("... the fastest is recommended with its number of chats, also though it leaves the other PCs out", "advice  : gaming alone, 4 chat(s)" in out, out)
    check("... and what copies would write at most is told as not measured", "at most 70.0 tok/s" in out and "not measured together" in out, out)
    t, out = compared({("gaming", 1): (25.0, 20.0), ("gaming", 4): (24.0, 21.0)})
    check("... where the PCs together are faster, it says so", "no PC alone was faster" in out and t.extra["alone"]["gaming"]["users"] == 4, out)


def alone_as_the_cluster():
    cmd = ["cluster", "--rusting", "me@gaming", "--model", "abliterated", "--users", "4", "--ctx", "65536", "--", "--kv", "x"]
    words = A.words_of({"cmd": cmd})
    check("... a PC alone gets the model and window of the cluster", words == ["--model", "abliterated", "--ctx", "65536"], words)
    got = []
    real = pool_tune_pc.serve, pool_tune_pc.about, pool_tune_pc.R.use_model
    pool_tune_pc.serve, pool_tune_pc.about, pool_tune_pc.R.use_model = lambda *a: got.append(a), lambda: got.append("about"), got.append
    try:
        pool_tune_pc.main(["serve", "--port", "5", "--users", "4", "--lossy", *words])
        pool_tune_pc.main(["about", *words])
        pool_tune_pc.main(["serve", "--port", "5", "--users", "1"])
    finally:
        pool_tune_pc.serve, pool_tune_pc.about, pool_tune_pc.R.use_model = real
    check("... and its part of the tuner takes them", got == ["abliterated", (5, 4, True, words), "abliterated", "about", (5, 1, False, [])], got)
    behind_the_engine_words(words)
    pc = P.Pc("gaming", "me@gaming", "bun-engine")
    server = A.Single.__new__(A.Single)
    real = A.subprocess.Popen, P.STATE
    with tempfile.TemporaryDirectory() as d:
        ran = []
        A.subprocess.Popen, P.STATE = lambda cmd, **_: ran.append(cmd), d
        try:
            pc.words = " --model abliterated"
            server.__init__(pc, 4)
        finally:
            A.subprocess.Popen, P.STATE = real
    check("... started there over SSH, reachable here only", ran and ran[0][0] == "ssh" and "pool_tune_pc.py serve --port %d --users 4 --model abliterated" % server.port in ran[0][-1]
          and "127.0.0.1:%d:127.0.0.1:%d" % (server.port, server.port) in ran[0], ran)


def behind_the_engine_words(words):
    """a tuned start that hands options to the engine behind "--": the model and window still go to "rusting run" """
    ran, T, M = [], pool_tune_pc.T, pool_tune_pc
    real = M.before_me, M.settings, M.usual_card, M.own_lists, M.os.execvpe, M.PID, M.R.STATE
    with tempfile.TemporaryDirectory() as d:
        M.before_me, M.usual_card, M.own_lists, M.PID, M.R.STATE = (lambda: None), (lambda: (0, "", 0)), (lambda: {}), d + "/pid", d
        M.settings = lambda *_: ({}, {"args": {}, "set": {}, "extra": ["--rope"]})
        M.os.execvpe = lambda _, cmd, __: ran.extend(cmd)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                M.serve(5, 1, options=words)
        finally:
            M.before_me, M.settings, M.usual_card, M.own_lists, M.os.execvpe, M.PID, M.R.STATE = real
    check("... also before what a tuned start hands to the engine", ran[len(T.LAUNCH):] == ["--port", "5", *words, "--", "--rope"], ran)


def one_try_alone():
    said = []
    proc = argparse.Namespace(poll=lambda: None)
    server = argparse.Namespace(port=1, file="log", proc=proc, ready=lambda: None, stop=lambda: said.append("stopped"))
    desk = argparse.Namespace(places=argparse.Namespace(follow=lambda *a: said.append(a[:2])), book=argparse.Namespace())
    door = argparse.Namespace(RequestHandlerClass=argparse.Namespace(desk=desk), server_address=("127.0.0.1", 1), serve_forever=lambda: None,
                              shutdown=lambda: None, server_close=lambda: said.append("closed"))
    meter = argparse.Namespace(stop=lambda: {})
    real = A.Single, A.pools.gate, A.load.ask, A.load.day, A.pool_tune_use.Meter, R.PAUSE
    A.Single, A.pools.gate, A.pool_tune_use.Meter, R.PAUSE = (lambda *a: server), (lambda *a, **k: door), (lambda *a: meter), 0
    A.load.ask = lambda *a, **k: {"tokens": 30, "first": 1.0, "end": 2.0}
    A.load.day = lambda *a: {"mean": 9.0, "total": 31.0, "wait": 2.0}
    try:
        t = R.Tuner(argparse.Namespace(minutes=0, people=6, fill=100, lossy=False), {"pcs": {"files": "me@laptop"}, "pools": {}}, "qwen")
        t.saved, t.singles, t.job_cmd = argparse.Namespace(data={}), {"gaming": argparse.Namespace(to="me@gaming", has={})}, ["cluster"]
        with contextlib.redirect_stdout(io.StringIO()):
            got = t.once({"alone": "gaming", "users": 4})
    finally:
        A.Single, A.pools.gate, A.load.ask, A.load.day, A.pool_tune_use.Meter, R.PAUSE = real
    check("... a try alone: the load goes to that PC, and its server is stopped after it", got == {"mean": 9.0, "total": 31.0, "wait": 2.0}
          and said == [("gaming", 4), "closed", "stopped"], (got, said))


def compare_is_announced():
    with tempfile.TemporaryDirectory() as d:
        file = d + "/pools.json"
        with open(file, "w") as f:
            json.dump({"pcs": {"files": "me@laptop", "helpers": ["me@gaming"]}, "pools": {"qwen": {"engine": "rusting", "gpus": [0]}}}, f)
        out = io.StringIO()
        real = P.pools.this_pc, P.STATE
        P.pools.this_pc, P.STATE = (lambda: ({0: 6144}, 0, [(0, [0, 2]), (1, [1, 3])])), d
        try:
            with contextlib.redirect_stdout(out):  # --dry-run: starts nothing
                P.main(["--dry-run", "--compare", "--file", file])
        finally:
            P.pools.this_pc, P.STATE = real
    check("... --dry-run names it", "each PC that has the model files alone (--compare)" in out.getvalue(), out.getvalue())


ready_only_when_loaded()
kernels_compiled_once()
asked_where_the_start_is_known()
one_card_against_all()
alone_as_the_cluster()
one_try_alone()
compare_is_announced()
sys.exit(1 if failed else 0)
