#!/usr/bin/env python3
"""Check of the work in the background ("bun-engine job", scripts/cli/cli_jobs.py) and of the page's way to it, with a stand-in for RustingStrata: no engine,
no card, nothing is fetched. About 20 seconds."""
import http.server
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:700]), flush=True)


def stand_in(a):
    """rusting build | tune | run"""
    if a[1] == "build":
        print("   Compiling a thing\nnice %d\nbuilt   : here" % os.nice(0))
        sys.exit(3 if "--any-cpu" in a else 0)
    if a[1] == "tune":
        try:
            for i in range(1, 50):
                print("[%d/49, about %d min left] a setting   " % (i, 60 - i), end="", flush=True)
                time.sleep(0.2)
                print("29.1 tok/s", flush=True)
        except KeyboardInterrupt:
            print("\nstopped : the results so far are kept", flush=True)
            sys.exit(130)

    class Engine(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')
    http.server.ThreadingHTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), Engine).serve_forever()


def main():
    with tempfile.TemporaryDirectory() as d:
        env = {k: v for k, v in os.environ.items() if k not in ("Q4_HOST", "QUANT_NAME", "RUSTING_MODEL")}
        env.update(BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=d + "/pools.json", RUSTING_DIR=d + "/rusting", STRATA_DIR=d + "/strata", BUN_ENGINE_HF=d + "/hf", Q4_MODELS=d + "/models", MODEL_PLACES="",
                   BUN_ENGINE_LAUNCH=shlex.join([sys.executable, os.path.abspath(__file__), "--stand-in"]), BUN_ENGINE_STOP_WAIT="2", PYTHONDONTWRITEBYTECODE="1")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = str(s.getsockname()[1])

        def cli(*args):
            r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *args], env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
            return r.returncode, r.stdout + r.stderr

        def jobs():
            return json.loads(cli("status", "--json")[1])["jobs"]

        def until(ok, seconds=15):
            end = time.time() + seconds
            while time.time() < end:
                now = jobs()
                if ok(now):
                    return now
                time.sleep(0.2)
            return jobs()

        try:
            check("no job at first", "no job" in cli("job")[1] and jobs() == {})
            code, out = cli("job", "start", "build")
            now = until(lambda j: j["work"]["state"] != "running")
            check("a job runs to its end in the background", code == 0 and "started : Building the engine" in out and now["work"]["state"] == "done" and now["work"]["last"] == "built   : here", (out, now))
            log = cli("job", "log", "work")[1]
            check("... its output", "$ bun-engine rusting build" in log)
            check("... a build runs with low priority", "nice %d\n" % min(os.nice(0) + 10, 19) in log, log)
            check("... it is taken off the list", "forgotten" in cli("job", "stop", "work")[1] and jobs() == {})
            cli("job", "start", "build", "--", "--any-cpu")
            now = until(lambda j: j["work"]["state"] != "running")
            check("one that fails says so, and words behind \"--\" go along", now["work"]["state"] == "failed" and "--any-cpu" in now["work"]["title"], now)
            for why, words, wanted in (("an unknown job", ("rm",), "job start what?"), ("a name where none belongs", ("build", "x"), "does not take that"), ("a download without a name", ("download",), "download what?"),
                                       ("a foreign link", ("download", "https://evil.example/a/b"), "not a link of huggingface.co"), ("measuring without Qwen4", ("bench",), "Qwen4 has to run"),
                                       ("a talk without a subject", ("talk",), "wants a text")):
                code, out = cli("job", "start", *words)
                check("refused: " + why, code != 0 and wanted in out, out)

            # a long command typed in a terminal: the real entry of the tool, only its work is replaced by waiting
            code = ("import sys, time; sys.path.insert(0, %r); import script_folders, cli_main; from cli_table import COMMANDS; "
                    "next(c for c in COMMANDS if c['words'] == ['rusting'])['run'] = lambda *a: time.sleep(60); cli_main.main(['rusting', 'tune', '--quick'])") % (ROOT + "/scripts")
            own = {k: v for k, v in env.items() if k not in ("BUN_ENGINE_INTERNAL", "BUN_ENGINE_JOB")}
            p = subprocess.Popen([sys.executable, "-c", code], env=own, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                typed = lambda j: [(i["title"], i["state"]) for i in j.values() if i.get("terminal")]
                now = until(typed)
                check("what runs in a terminal is listed for the page, without its options", typed(now) == [("In a terminal: bun-engine rusting tune", "running")], now)
            finally:
                p.kill()
                p.wait()
            check("... and is gone with its process", not any(i.get("terminal") for i in jobs().values()), jobs())

            code, out = cli("start", "qwen", "--port", port, "--users", "2")
            check("Qwen4 runs, and its options are kept as they were typed", code == 0 and json.loads(cli("status", "--json")[1])["services"]["qwen"]["typed"] == ["--port", port, "--users", "2"], out)
            check("tuning wants the card for itself", "--restart" in cli("job", "start", "tune")[1])
            cli("job", "start", "tune", "--restart", "--", "--quick")
            now = until(lambda j: j["work"].get("done", 0) >= 2)["work"]
            check("... with --restart it stops Qwen4 and says how far it is", now["state"] == "running" and now["total"] == 49 and now["unit"] == "tries" and now["left"] and now["last"].startswith("a setting"), now)
            check("... meanwhile no model starts and no second job of this kind", "needs the card for itself" in cli("start", "qwen")[1] and "not beside this" in cli("job", "start", "build")[1])
            out = cli("job", "stop", "work")[1]
            state = json.loads(cli("status", "--json")[1])
            check("... stopped, Qwen4 comes back with the same options", "stopped" in out and state["services"]["qwen"]["typed"] == ["--port", port, "--users", "2"] and state["jobs"]["work"]["state"] == "stopped"
                  and "results so far are kept" in state["jobs"]["work"]["last"], (out, state["jobs"], state["services"]))
            sys.path.insert(0, ROOT + "/scripts")
            import web
            known = json.loads(cli("help", "--json")[1])
            ok = lambda **body: web.command(body, known)
            check("the page may start a job", ok(command=["job", "start"], args=["tune"], extra="--quick")[0] == ["job", "start", "tune", "--", "--quick"])
            check("... but not run its inside, or a name that is an option", ok(command=["job", "run"], args=["work"])[2] and ok(command=["job", "start"], args=["--restart"])[2])
            text = web.page()
            check("the page is one file with its look and its code in it", "/* file:" not in text and "function buildQwen()" in text and "function loadJepa()" in text and "function loadJSpace()" in text and "src=" not in text)
        finally:
            for lane in ("work", "download"):
                cli("job", "stop", lane)
            cli("stop")
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stand-in"]:
        stand_in(sys.argv[2:])
    else:
        main()
