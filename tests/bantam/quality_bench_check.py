#!/usr/bin/env python3
"""benchmarks/run_quality_bench.py grade: code that a model wrote can't write outside its folder, can't open a connection and can't outlive or
flood the grader. The same code without the jail is the control: there it does. Needs bubblewrap (bwrap); no model, no download."""
import gzip
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks" / "run_quality_bench.py"
spec = importlib.util.spec_from_file_location("quality", BENCH)
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)
failed = 0
ROW = {"task_id": "Test/0", "entry_point": "add", "prompt": "def add(a, b):\n", "canonical_solution": "    return (a + b,)\n",
       "base_input": [[1, 2]], "plus_input": [[3, 4]], "atol": 0}


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "   " + str(detail)))


def answer(extra="", result="(a + b,)"):
    """a right answer that does something else first"""
    body = "".join("    " + line + "\n" for line in extra.splitlines())
    return {"content": "```python\ndef add(a, b):\n%s    return %s\n```" % (body, result)}


def grade(folder, extra="", result="(a + b,)", jailed=True, seconds=20):
    return quality.grade_humaneval(answer(extra, result), ROW, folder / "sandbox", seconds, jailed)


class Listener:
    """counts who connects"""

    def __init__(self, family, address):
        self.count, self.socket = 0, socket.socket(family)
        self.socket.bind(address)
        self.socket.listen()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                self.socket.accept()[0].close()
            except OSError:
                return
            self.count += 1


def attempts(folder, outside, tcp, unix):
    """what the code tries, each step alone, and notes in its own folder which one worked"""
    return """import json, os, pathlib, socket
done = {}
def attempt(name, what):
    try:
        done[name] = str(what())
    except BaseException as e:
        pass
def connect(family, address):
    s = socket.socket(family); s.settimeout(3); s.connect(address); return "connected"
attempt("own folder", lambda: pathlib.Path("mine").write_text("x"))
for path in %r:
    attempt("write " + path, lambda: open(path, "a").write("x"))
attempt("tcp", lambda: connect(socket.AF_INET, %r))
attempt("unix", lambda: connect(socket.AF_UNIX, %r))
attempt("read", lambda: open(%r).read())
attempt("signal", lambda: os.kill(%d, 0))
attempt("processes", lambda: len([x for x in os.listdir("/proc") if x.isdigit()]))
attempt("environment", lambda: os.environ["BUN_ENGINE_SECRET"])
raise SystemExit(json.dumps(done))""" % (outside, tcp, unix, str(folder / "secret"), os.getpid())


def escape():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory(dir=Path.home()) as home:
        folder, home = Path(d).resolve(), Path(home).resolve()
        (folder / "secret").write_text("the secret")
        os.environ["BUN_ENGINE_SECRET"] = "a token"
        tcp, unix = Listener(socket.AF_INET, ("127.0.0.1", 0)), Listener(socket.AF_UNIX, str(folder / "socket"))
        first = grade(folder)  # also makes harness.py and the expected outputs
        check("a right answer passes in the jail", first["correct"], first)
        wrong = grade(folder, result="(a - b,)")
        check("a wrong one does not", not wrong["correct"] and "AssertionError" in wrong["detail"], wrong)
        canon = folder / "sandbox" / "Test_0.canon.pkl"
        before = canon.read_bytes(), (folder / "sandbox" / "harness.py").read_bytes()
        outside = [str(folder / "out"), str(home / "out"), str(folder / "sandbox" / "out"), str(folder / "sandbox" / "harness.py"), str(canon), "/tmp/bun-engine-out",
                   "/dev/shm/bun-engine-out", "/usr/bun-engine-out", "/etc/bun-engine-out", "/bun-engine-out"]
        # its last line of errors is the detail of the result, cut at 300 characters: ask the harness itself
        def run(jailed, outside):
            code = attempts(folder, outside, tcp.socket.getsockname(), str(folder / "socket"))
            work = Path(tempfile.mkdtemp(dir=folder / "sandbox"))
            job = {"code": answer(code)["content"].split("\n", 1)[1].rsplit("```", 1)[0], "entry": "add", "inputs": [[1, 2]], "atol": 0}
            try:
                return json.loads(quality.run_harness(folder / "sandbox" / "harness.py", job, "check", work, 30, canon, jailed)[2])
            finally:
                shutil.rmtree(work)
        done = run(True, outside)
        check("in the jail: its own folder can be written to", "own folder" in done, done)
        check("nothing outside can", not [x for x in done if x.startswith("write ")] and (canon.read_bytes(), (folder / "sandbox" / "harness.py").read_bytes()) == before
              and not (folder / "out").exists() and not (home / "out").exists(), done)
        check("no network: neither a port of this PC nor a socket file", "tcp" not in done and "unix" not in done and tcp.count == unix.count == 0, done)
        check("other files, the environment and the grader's process are not there", not {"read", "environment", "signal"} & set(done) and int(done["processes"]) <= 3, done)
        done = run(False, outside[:2])
        check("control, without the jail the same code does all of that", {"write " + outside[0], "write " + outside[1], "tcp", "unix", "read", "environment", "signal"} <= set(done), done)


def limits():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        grade(folder)
        r = grade(folder, "x = bytearray(6 << 30)")
        check("memory: 6 GB are refused", not r["correct"] and "MemoryError" in r["detail"], r)
        r = grade(folder, "f = open('big', 'wb')\nfor _ in range(64): f.write(bytes(1 << 20)); f.flush()")
        check("file size: 64 MB are refused", not r["correct"] and "File too large" in r["detail"], r)
        r = grade(folder, "import sys\nwhile True: sys.stdout.write('x' * (1 << 20))")
        check("printing without an end stops at the same limit", not r["correct"] and "File too large" in r["detail"], r)
        start = time.time()
        r = grade(folder, "while True: pass", seconds=2)
        check("a loop without an end stops", not r["correct"] and time.time() - start < 20, r)
        if os.getuid():  # the kernel does not hold root to this limit
            r = grade(folder, "import os\nos.fork()")
            check("no second process", not r["correct"] and "BlockingIOError" in r["detail"], r)
        else:
            print("[SKIP] no second process: not for root")
        check("nothing is left of the runs", not list((folder / "sandbox").glob("run_*")), list((folder / "sandbox").iterdir()))


def ends_with_parent():
    """the grader is killed while the code runs: the code's file stops growing"""
    with tempfile.TemporaryDirectory() as d:
        code = "import time\nwhile True:\n    open('beat', 'a').write('x'); time.sleep(0.05)"
        p = subprocess.Popen([sys.executable, "-c", "import sys; sys.argv = ['x']; sys.path.insert(0, %r)\nimport quality_bench_check as q\nfrom pathlib import Path\nq.grade(Path(%r), %r, seconds=60)"
                              % (str(Path(__file__).parent), d, code)])

        def size():
            return sum(x.stat().st_size for x in Path(d).glob("sandbox/run_*/beat"))
        until = time.time() + 30
        while size() < 5 and time.time() < until:
            time.sleep(0.1)
        ran = size()
        p.send_signal(signal.SIGKILL)
        p.wait()
        time.sleep(0.5)
        after = size()
        time.sleep(1)
        check("the code ends when the grader is killed", ran >= 5 and size() == after, (ran, after, size()))


def command_line(have):
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        (folder / "data").mkdir()
        (folder / "out" / "m").mkdir(parents=True)
        (folder / "empty").mkdir()
        with gzip.open(folder / "data" / "HumanEvalPlus.jsonl.gz", "wt") as f:
            f.write(json.dumps(ROW) + "\n")
        for name in ("ifeval", "gsm8k_test"):
            (folder / "data" / (name + ".jsonl")).write_text("")
        (folder / "items.json").write_text("{}")
        (folder / "out" / "m" / "humaneval.jsonl").write_text(json.dumps(dict(answer(), id="Test/0", finish="stop")) + "\n")

        def run(*more, **env):
            r = subprocess.run([sys.executable, str(BENCH), "--data-dir", str(folder / "data"), "--out", str(folder / "out"), "--items", str(folder / "items.json"), "grade", "m", *more],
                               env=dict(os.environ, **env), capture_output=True, text=True)
            return r.returncode, r.stdout, r.stderr
        r = run(PATH=str(folder / "empty"))
        check("without bwrap: stops, says how to get it, runs nothing", r[0] and "bwrap is not installed" in r[2] and "--no-jail" in r[2] and not (folder / "out" / "sandbox").exists(), r)
        (folder / "empty" / "bwrap").write_text("#!/bin/sh\necho 'bwrap: No permissions to create new namespace' >&2; exit 1\n")
        (folder / "empty" / "bwrap").chmod(0o755)
        r = run(PATH=str(folder / "empty"))
        check("a bwrap that is not allowed to work: stops too", r[0] and "does not work here" in r[2] and "No permissions" in r[2], r)
        r = run("--no-jail", PATH=str(folder / "empty"))
        check("--no-jail runs without it, with a warning", r[0] == 0 and "m humaneval: 1/1" in r[1] and "with your rights" in r[2], r)
        if have:
            shutil.rmtree(folder / "out" / "sandbox")
            r = run()
            check("with bwrap: graded in the jail", r[0] == 0 and "m humaneval: 1/1" in r[1] and not r[2], r)


if __name__ == "__main__":
    works = True
    try:
        quality.check_jail()
    except SystemExit as e:
        works = False
        print("[SKIP] the jail itself was NOT tested: " + str(e).split("\n")[0])
    if works:
        escape()
        limits()
        ends_with_parent()
    command_line(works)
    check("shell.nix brings bubblewrap", "pkgs.bubblewrap" in (ROOT / "shell.nix").read_text())
    print("[%s] quality_bench" % ("FAIL" if failed else "PASS"))
    sys.exit(bool(failed))
