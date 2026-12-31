#!/usr/bin/env python3
"""Mathematics that is checked, on the processor: SymPy calculates, Func-JEPA proposes where SymPy gets no further, SymPy checks the proposal.
"bin/bun-engine math ...", and as a tool that Qwen4 can call (MCP).

  math setup [--no-jepa]           a Python environment in runs/math; Func-JEPA with its weights (483 MB) comes along unless you say no
  math status                      what is there
  math integrate "x*cos(3x)" [--from 0 --to pi] [--var x]
  math derive "sin(x)^2" [--times 2]              math limit "sin(x)/x" --to 0 [--side +]
  math solve "x^2-5x+6=0"  |  "x+y=3; x-y=1"      math series "exp(x)" [--at 0] [--terms 6]
  math ode "y''+y=sin(x)" [--at "y(0)=1, y'(0)=0"]     math sum "1/n^2" --from 1 --to oo
  math check "sin(x)^2+cos(x)^2" "1"              are both the same?
  math simplify | expand | factor "..."           math value "2^100/3!" [--digits 50]
  math formula FILE.csv [--x 1 --y 2]             a formula for measured points (columns by number or name)
  math connect [rusting]           how a chat reaches it; with "rusting": adds it to RustingStrata's chat page
  math bench [--url URL]           does the tool pay for the running model? Twelve questions without and with it (benchmarks/math_bench.py)
  math mcp                         the tool server itself, on stdin and stdout; programs start it, not you

--json: the answer as JSON. --no-jepa: SymPy alone. Every answer says how it was checked: "proven" (put back in, simplified to exactly 0),
"checked" (numbers agree), "unproven" (nothing confirms it). What is allowed in a formula: scripts/tools/math_core.py.

Func-JEPA is https://github.com/amorarc/Func-JEPA, MIT licence, (c) 2026 Alejandro Moreno Arcas; SymPy: BSD licence.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports  # noqa: E402  every standard port, in one place (scripts/tools/ports.py)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
VENV = os.environ.get("MATH_VENV") or ROOT + "/runs/math/venv"
WEIGHTS = os.environ.get("MATH_WEIGHTS") or ROOT + "/models/math/func-jepa"

SYMPY = ("sympy==1.14.0", "mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3")
TORCH = ("torch==2.9.1", "--index-url", "https://download.pytorch.org/whl/cpu")
JEPA = ("transformers==4.57.6", "safetensors==0.8.0", "huggingface_hub==0.36.2", "PyYAML")
CODE = "git+https://github.com/amorarc/Func-JEPA@ec68f2c7830befcd78b8002db92bc56d78c7aee8"
REPO, REVISION = "amorarc/func-jepa", "7c0e770d9757f09d1a57026df020554d3d182620"
FILES = {  # of that revision: bytes, SHA-256
    "encoder_pi": (140382720, "f8b7e49f05fc5473ae9b1d6c3b60932010e9021d914003efd455d0cba687c40f"),
    "decoder": (70730584, "f63a5b17f49f98f492805981dcac4315598878513926f5b109cc99e2592641e2"),
    "compose": (211531352, "75ab293392c0833dd8a0c8fe13b43361271bc5e2297f0ac774ce10391819c094"),
    "integrator": (30208140, "84807277397c886fa91b76634ddc1e5cbdadbfeb882f61bc9b817dbb91a1aec1"),
    "value_encoder": (29552696, "b94e7a37cd7c8488bd30a2a5d59b164d019f483a263469407873144bd593827f"),
}
# seconds: SymPy, the proposals, their check. Together under the two minutes that RustingStrata waits for a tool (STRATA_MCP_TIMEOUT)
FIRST, PROPOSE, SECOND = 35, 50, 20
MEMORY = 2 << 30  # of the calculating process; SymPy can fill any RAM


class Wrong(Exception):
    pass


def say(*a):
    print(*a, flush=True)


def die(message):
    sys.exit("math: " + message)


# ---- what is there

def python():
    """the Python that has SymPy: ours, or this one"""
    own = VENV + "/bin/python"
    if os.path.isfile(own):
        return own
    try:
        import sympy  # noqa: F401
    except ImportError:
        raise Wrong("not set up yet: bin/bun-engine math setup")
    return sys.executable


def jepa_there():
    """"" if Func-JEPA can start, else what is missing"""
    lib = VENV + "/lib"
    folders = [f"{lib}/{d}/site-packages" for d in (os.listdir(lib) if os.path.isdir(lib) else [])]
    if not any(os.path.isdir(f + "/fjepa") and os.path.isdir(f + "/torch") for f in folders):
        return "Func-JEPA is not installed: bin/bun-engine math setup"
    missing = [n for n in FILES if not all(os.path.isfile("%s/%s/%s" % (WEIGHTS, n, f)) for f in ("model.safetensors", "config.json"))]
    return "weights of Func-JEPA are missing (%s): bin/bun-engine math setup" % ", ".join(missing) if missing else ""


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(folder=None, files=None):
    """names of the weights that are not the recorded ones"""
    folder, bad = folder or WEIGHTS, []
    for name, (size, wanted) in (files or FILES).items():
        path = "%s/%s/model.safetensors" % (folder, name)
        if not os.path.isfile(path) or os.path.getsize(path) != size or checksum(path) != wanted:
            bad.append(name)
    return bad


FETCH = """import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=[n + "/*" for n in sys.argv[4:]], token=False)
"""


def setup(jepa=True):
    own = VENV + "/bin/python"

    def pip(*what):
        subprocess.run([own, "-m", "pip", "install", *what], check=True)

    if not os.path.isfile(own):
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    if jepa:
        say("Func-JEPA comes along: about 500 MB of weights and 1.5 GB of programs (PyTorch for the CPU). Without it: math setup --no-jepa")
    pip(*SYMPY)
    if jepa:
        pip(*TORCH)
        pip(*JEPA)
        pip("--no-deps", CODE)
        if verify():
            subprocess.run([own, "-c", FETCH, REPO, REVISION, WEIGHTS, *FILES], check=True)
        bad = verify()
        if bad:
            for name in bad:  # never load what is not the recorded file
                if os.path.isfile("%s/%s/model.safetensors" % (WEIGHTS, name)):
                    os.remove("%s/%s/model.safetensors" % (WEIGHTS, name))
            die("the checksum of %s is not the recorded one; removed. Try \"math setup\" again" % ", ".join(bad))
        say("checksum ok")
        with Jepa() as asked:
            got = asked.ask({"kind": "antiderivative", "windows": [{"shift": 0, "f": "x*cos(3*x)"}]}, 300)
        found = core({"op": "integrate", "expr": "x*cos(3*x)", "proposals": got.get("proposals", [])}, SECOND)
        say("Func-JEPA on x*cos(3*x): %s" % (("%s (%s)" % (found["result"], found["proof"])) if found.get("result") else
                                            "no right answer%s" % (": " + got["error"] if got.get("error") else ", which it should have; look into it before you trust it")))
    say("ready: bin/bun-engine math integrate \"x*cos(3x)\"")


def status():
    try:
        have = "SymPy with %s" % python()
    except Wrong as e:
        have = str(e)
    say("SymPy     : %s" % have)
    say("Func-JEPA : %s" % (jepa_there() or "there (%s)" % WEIGHTS))


# ---- the two processes

def small():
    """in the calculating process, before it starts: limits, and the last place behind the engine"""
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.nice(5)


def core(q, seconds):
    """one question to math_core.py in a process of its own"""
    q = dict(q, seconds=seconds - 3)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        done = subprocess.run([python(), HERE + "/math_core.py"], input=json.dumps(q), capture_output=True, text=True, timeout=seconds,
                              env=env, preexec_fn=small)
    except subprocess.TimeoutExpired:
        return {"error": "nothing after %d seconds; stopped" % seconds}
    try:
        return json.loads(done.stdout)
    except ValueError:
        lines = done.stderr.strip().splitlines()
        return {"error": "the calculation broke off%s" % (": " + lines[-1][:200] if lines else " (too much memory?)")}


class Jepa:
    """the proposing process; it stays for the next question and leaves by itself after ten minutes"""

    def __init__(self, command=None):
        self.command = command or [VENV + "/bin/python", HERE + "/math_jepa.py", WEIGHTS]
        self.run = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.run:
            self.run.kill()
            self.run.wait()
            with contextlib.suppress(OSError):  # a process that left at once did not take what was written to it
                self.run.stdin.close()
            self.run.stdout.close()
            self.run = None

    def start(self):
        self.close()
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        self.run = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                                    preexec_fn=lambda: os.nice(10))

    def ask(self, q, seconds):
        line = json.dumps(q).encode() + b"\n"
        for again in (False, True):
            if again or not self.run or self.run.poll() is not None:
                self.start()
            try:
                self.run.stdin.write(line)
                self.run.stdin.flush()
            except OSError:  # it left just now
                continue
            if not select.select([self.run.stdout], [], [], seconds)[0]:
                self.close()
                return {"error": "no proposal within %d seconds" % seconds}
            got = self.run.stdout.readline()
            if got:
                return json.loads(got)
        self.close()
        return {"error": "it does not start: try bin/bun-engine math setup"}


def solve(q, jepa=None, calculate=core):
    """SymPy first; where it is stuck, proposals; then the check. jepa: a Jepa, or None; a text says why there is none"""
    out = calculate(q, FIRST)
    ask = out.pop("ask", None)
    if not ask:
        return out
    if jepa is None or isinstance(jepa, str):
        if jepa:
            out["no_ask"] = jepa
        return out
    got = jepa.ask(ask, PROPOSE)
    if not got.get("proposals"):
        out["no_ask"] = "Func-JEPA has no proposal%s" % (": " + got["error"] if got.get("error") else "")
        return out
    after = calculate(dict(q, proposals=got["proposals"]), SECOND)
    after.pop("ask", None)
    return dict(out, no_ask="the check of its proposals failed: " + after["error"]) if after.get("error") else after


def tell(out):
    """an answer as lines, for a person and for a model"""
    if out.get("error"):
        return "error  : " + out["error"]
    lines = [("asked", out.get("read")), ("result", out.get("result") or "none"), ("value", out.get("value") if out.get("value") != "%s.0" % out.get("result") else None)]
    lines += [("value", v) for v in out.get("values", [])]
    lines += [("proof", "%s: %s" % (out["proof"], out["why"])), ("by", out["by"]), ("note", out.get("note")), ("close", out.get("approximation")),
              ("jepa", "not asked or no help: " + out["no_ask"] if out.get("no_ask") else None)]
    lines += [("other", o) for o in out.get("others", [])]
    lines += [("point", "at %s: %s" % (a, b)) for a, b in out.get("table") or []]
    return "\n".join("%-7s: %s" % l for l in lines if l[1])


# ---- the tool server (Model Context Protocol over stdin and stdout)

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
TOOL = {
    "name": "math",
    "title": "Checked mathematics",
    "description": "Exact mathematics with a proof level: use it instead of calculating yourself. Formulas like x*cos(3*x), exp(-x^2), sqrt(x), log(x) "
                   "(natural), pi, e, oo. The answer says \"proven\", \"checked\" (numbers agree) or \"unproven\"; pass that on. "
                   "ops: integrate (from, to for a definite one), derive, solve (equations separated by ;), ode (y''+y=0, initial values in at), "
                   "limit (to, side), series (at, terms), sum (from, to), simplify, expand, factor, check (is expr equal to with?), value (number), "
                   "formula (a formula for points).",
    "inputSchema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["integrate", "derive", "solve", "ode", "limit", "series", "sum", "simplify", "expand", "factor", "check",
                                              "value", "formula"]},
            "expr": {"type": "string", "description": "the formula or equation; not for formula"},
            "with": {"type": "string", "description": "check: the other side"},
            "var": {"type": "string", "description": "the variable, if not x; solve: several with commas"},
            "from": {"type": "string"},
            "to": {"type": "string"},
            "at": {"type": "string", "description": "ode: y(0)=1, y'(0)=0; series: the place"},
            "side": {"type": "string", "enum": ["+", "-"]},
            "times": {"type": "integer"},
            "terms": {"type": "integer"},
            "digits": {"type": "integer"},
            "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "formula: [[x, y], ...], 8 or more"},
        },
        "required": ["op"],
    },
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}


def question(given):
    """only the known words, texts as texts: models send 0 where "0" is meant"""
    out = {}
    for name, kind in TOOL["inputSchema"]["properties"].items():
        v = given.get(name)
        if v is not None:
            out[name] = str(v) if kind["type"] == "string" and isinstance(v, (int, float)) else v
    return out


def reply(message, jepa, calculate=core):
    """the answer to one message, or None for one that wants none"""
    if not isinstance(message, dict) or "method" not in message:
        return None if isinstance(message, dict) and ("result" in message or "error" in message) else \
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "not a request"}}
    if "id" not in message:
        return None
    method, params = message["method"], message.get("params") or {}
    result = error = None
    if method == "initialize":
        wanted = params.get("protocolVersion")
        result = {"protocolVersion": wanted if wanted in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "bun-engine-math", "version": "1.0.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [TOOL]}
    elif method == "tools/call":
        if params.get("name") != "math" or not isinstance(params.get("arguments", {}), dict):
            error = {"code": -32602, "message": "there is one tool here: math"}
        else:
            try:
                out = solve(question(params.get("arguments") or {}), jepa, calculate)
            except Wrong as e:
                out = {"error": str(e)}
            result = {"content": [{"type": "text", "text": tell(out)}], "isError": bool(out.get("error"))}
    else:  # server/discover too: the newest clients then go on with "initialize", as the protocol asks of them
        error = {"code": -32601, "message": "unknown method"}
    return {"jsonrpc": "2.0", "id": message["id"], **({"error": error} if error else {"result": result})}


def mcp(jepa):
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError:
                answer = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not JSON"}}
            else:
                answer = reply(message, jepa)
            if answer is not None:
                say(json.dumps(answer))
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        if isinstance(jepa, Jepa):
            jepa.close()


def rusting_file():
    """where RustingStrata looks for tool servers"""
    home = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.environ.get("STRATA_MCP") or home + "/rusting_strata/mcp.json"


def connect(where):
    command = [ROOT + "/bin/bun-engine", "math", "mcp"]
    if where != "rusting":
        say("RustingStrata's chat page: bin/bun-engine math connect rusting")
        say("Claude Code: claude mcp add math -- %s" % " ".join(command))
        say("opencode, in opencode.json (version 2; version 1 has no \"servers\" in between):")
        say(json.dumps({"mcp": {"servers": {"math": {"type": "local", "command": command, "codemode": False}}}}, indent=2))
        return
    path = rusting_file()
    old = {}
    if os.path.isfile(path):
        with open(path) as f:
            try:
                old = json.load(f)
            except ValueError:
                die("%s is not JSON; left as it is" % path)
        if not isinstance(old, dict) or not isinstance(old.get("mcpServers", {}), dict):
            die("%s has another form; left as it is" % path)
    entry = {"command": command[0], "args": command[1:]}
    if old.get("mcpServers", {}).get("math") not in (None, entry):
        die("%s has another server named math; left as it is" % path)
    old.setdefault("mcpServers", {})["math"] = entry
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path):
        shutil.copy2(path, path + ".before-math")
    with open(path + ".new", "w") as f:
        json.dump(old, f, indent=2)
    os.replace(path + ".new", path)
    say("added to %s. Restart the engine, then turn on \"tools\" beside \"think\" on its chat page; each call asks you first." % path)


# ---- the command line

def points(path, x, y):
    """two columns of a CSV file, by number (from 1) or name"""
    try:
        with open(path, newline="") as f:
            text = f.read()
    except OSError as e:
        raise Wrong(str(e))
    try:
        rows = [r for r in csv.reader(text.splitlines(), csv.Sniffer().sniff(text[:4000], ",;\t ")) if r]
    except csv.Error:
        raise Wrong("%s: no columns found" % path)

    def is_number(v):
        try:
            float(v)
        except ValueError:
            return False
        return True

    head = rows.pop(0) if rows and not all(is_number(v) for v in rows[0]) else []

    def column(name):
        if name in head:
            return head.index(name)
        if name.isdigit() and int(name) >= 1:
            return int(name) - 1
        raise Wrong("no column %s%s" % (name, "; there are: " + ", ".join(head) if head else ""))

    a, b = column(x), column(y)
    good = [[float(r[a]), float(r[b])] for r in rows if len(r) > max(a, b) and is_number(r[a]) and is_number(r[b])]
    if len(good) < len(rows):
        print("math: %d lines without two numbers are left out" % (len(rows) - len(good)), file=sys.stderr)
    return good


def parser():
    p = argparse.ArgumentParser(prog="bin/bun-engine math", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    both = argparse.ArgumentParser(add_help=False)
    both.add_argument("--json", action="store_true")
    both.add_argument("--no-jepa", action="store_true")
    sub = p.add_subparsers(dest="op", required=True, metavar="COMMAND")
    sub.add_parser("setup").add_argument("--no-jepa", action="store_true")
    sub.add_parser("status")
    sub.add_parser("mcp").add_argument("--no-jepa", action="store_true")
    sub.add_parser("connect").add_argument("where", nargs="?", choices=["rusting"])
    s = sub.add_parser("bench")
    s.add_argument("--url", default="http://127.0.0.1:%d" % ports.ENGINE)
    s.add_argument("--key")
    s.add_argument("--out")
    s.add_argument("--no-jepa", action="store_true")
    more = {"integrate": ["var", "from", "to"], "derive": ["var", "times"], "solve": ["var"], "ode": ["var", "at"], "limit": ["var", "to", "side"],
            "series": ["var", "at", "terms"], "sum": ["var", "from", "to"], "simplify": [], "expand": [], "factor": [], "check": [], "value": ["digits"]}
    for name, options in more.items():
        s = sub.add_parser(name, parents=[both])
        s.add_argument("expr")
        if name == "check":
            s.add_argument("with", nargs="?")
        for o in options:
            s.add_argument("--" + o)
    s = sub.add_parser("formula", parents=[both])
    s.add_argument("file")
    s.add_argument("--x", default="1")
    s.add_argument("--y", default="2")
    return p


def words(argv):
    """"-x^2" is a formula, not an option: a space in front tells argparse so"""
    return [" " + a if a.startswith("-") and not a.startswith("--") and a not in ("-h", "-") else a for a in argv]


def main():
    a = vars(parser().parse_args(words(sys.argv[1:])))
    op = a["op"]
    try:
        if op == "setup":
            return setup(not a["no_jepa"])
        if op == "status":
            return status()
        if op == "connect":
            return connect(a["where"])
        jepa = "Func-JEPA is switched off" if a.get("no_jepa") else jepa_there() or Jepa()
        if op == "mcp":
            return mcp(jepa)
        if op == "bench":
            python()  # says so if SymPy is not there
            sys.path.append(ROOT + "/benchmarks")
            import math_bench
            try:
                return math_bench.main(a["url"], a["key"], jepa, a["out"])
            except OSError as e:
                raise Wrong("no answer from %s: %s" % (a["url"], e))
            finally:
                if isinstance(jepa, Jepa):
                    jepa.close()
        q = {"op": op, "points": points(a["file"], a["x"], a["y"])} if op == "formula" else question(a)
        try:
            out = solve(q, jepa)
        finally:
            if isinstance(jepa, Jepa):
                jepa.close()
    except Wrong as e:
        die(str(e))
    except subprocess.CalledProcessError as e:
        die("stopped: %s ended with %d" % (" ".join(map(str, e.cmd[:5])), e.returncode))
    say(json.dumps(out, indent=1) if a["json"] else tell(out))
    sys.exit(1 if out.get("error") else 0)


if __name__ == "__main__":
    main()
