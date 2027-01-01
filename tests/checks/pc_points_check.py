#!/usr/bin/env python3
"""benchmarks/pc_points.py against a stand-in for bin/bun-engine, nvidia-smi and vmstat: the plan, that its commands are ones the tool knows, what is measured,
skipped and why, and that the pool file stays as it was. No model, card or second PC needed."""
import contextlib
import http.server
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---- the stand-in for bin/bun-engine

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def give(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.give({"status": "ok", "loaded": True, "model": "standin", "data": [{"id": "standin"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        size, again = len(json.dumps(body["messages"])) // 4, len(body["messages"]) > 2
        self.give({"choices": [{"message": {"content": "the same answer"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": size, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": size - 10 if again else 0}},
                   "timings": {"prompt_n": size, "prompt_ms": 100.0, "prompt_per_second": 300.0, "predicted_n": 4, "predicted_per_second": 30.0}})


def stand_in(words):
    with open(os.environ["CALLS"], "a") as f:
        f.write(json.dumps({"words": words, "env": {k: os.environ.get(k) for k in ("BUN_ENGINE_AUTOUPDATE", "CARGO_NET_OFFLINE", "HF_HUB_OFFLINE", "BUN_ENGINE_POOLS")}}) + "\n")
    if words[:2] == ["status", "--json"]:
        return print(json.dumps({"services": {"rusting": {"state": "ready"}} if os.environ.get("BUSY") else {}}))
    if words[:2] == ["cluster", "tune"]:
        with open(os.environ["BUN_ENGINE_POOLS"], "a") as f:
            f.write("\n")
        return print("tuned")
    if "--port" not in words or not (words[:2] == ["rusting", "run"] or words[:2] == ["cluster", "--rusting"]):
        return print("done: " + " ".join(words))
    if "me@busy" in words:
        print("warning : without me@busy: a game runs there", flush=True)
    if "--hand-over" in words and "me@small" in words:
        print("hand-over: off for this start, me@small cannot hold the model: too little RAM free", flush=True)
    if "me@nostore" in words:
        print("store   : none: me@nostore does not answer", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", int(words[words.index("--port") + 1])), Handler).serve_forever()


if sys.argv[1:2] == ["--stand-in"]:
    sys.exit(stand_in(sys.argv[2:]))

NVIDIA = """#!/usr/bin/env python3
import sys, time
if "-l" in sys.argv:
    while True:
        print("2027/01/01 12:00:00, 0, 1500, 71, P2, 90, 5000, 99, 3", flush=True)
        time.sleep(0.2)
print("GTX 1660, 6144")
"""
VMSTAT = """#!/usr/bin/env python3
import time
print(" r b swpd free buff cache si so bi bo in cs us sy id wa")
print(" 1 0 0 1 1 1 900 900 900 0 0 0 0 0 0 90")
while True:
    print(" 1 0 0 1 1 1 3 4 5000 0 0 0 0 0 0 12", flush=True)
    time.sleep(0.2)
"""

folder = tempfile.TemporaryDirectory()
D = folder.name
os.makedirs(D + "/bin")
for name, text in (("nvidia-smi", NVIDIA), ("vmstat", VMSTAT)):
    with open("%s/bin/%s" % (D, name), "w") as f:
        f.write(text)
    os.chmod("%s/bin/%s" % (D, name), 0o755)
TOOL = shlex.join([sys.executable, os.path.abspath(__file__), "--stand-in"])
POOLS = json.dumps({"pools": {"qwen": {"engine": "rusting"}}, "pcs": {"files": "me@laptop", "helpers": ["me@gaming"]}})
with open(D + "/pools.json", "w") as f:
    f.write(POOLS)
os.environ.update(PATH=D + "/bin:" + os.environ["PATH"], CALLS=D + "/calls", PC_POINTS_DIR=D + "/out", BUN_ENGINE_POOLS=D + "/pools.json",
                  CARDTEST_LAUNCH=TOOL, FIELDTEST_LAUNCH=TOOL, FEATURETEST_LAUNCH=TOOL)
sys.path.insert(0, ROOT + "/benchmarks")
import pc_points as S  # noqa: E402
import cardtest  # noqa: E402
import rusting  # noqa: E402
import speak  # noqa: E402
import voice  # noqa: E402

failed = []


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            S.main(list(argv))
        except SystemExit as e:
            out.write(str(e))
    return out.getvalue()


def calls():
    try:
        with open(D + "/calls") as f:
            return [json.loads(x) for x in f]
    except OSError:
        return []


# ---- the plan
got = run("--dry-run")
check("the plan names the steps of all three parts, without the long ones", all(x in got for x in ("ONE ", "CKPT-DIR", "V-PIPER", "VOICE ", "CL-3", "KV-LAN")) and "CL-TUNE" not in got, got[-300:])
check("... and starts nothing and writes nothing", not calls() and not os.path.exists(D + "/out"), calls())
got = run("--dry-run", "--long", "--part", "cluster")
check("--long and --part", "CL-TUNE" in got and "FIELDTEST" not in got and "V-PIPER" not in got)
check("... what is lacking is said for each step", "no PC for the chat store" in got)
check("an unknown step is refused", "no step NOPE" in run("--only", "NOPE"))


# ---- its commands are ones the tool knows
def known(words):
    """None, or what the parser of the command says against these words"""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as said:
            if words[:2] == ["cluster", "--rusting"]:
                r = subprocess.run([ROOT + "/bin/bun-engine", *words, "--dry-run"] if "--" not in words else
                                   [ROOT + "/bin/bun-engine", *words[:words.index("--")], "--dry-run", *words[words.index("--"):]], capture_output=True, text=True)
                return None if r.returncode == 0 else r.stderr[-200:]
            if words[:2] == ["rusting", "run"]:
                rusting.run_parser("run").parse_args(words[2:words.index("--")] if "--" in words else words[2:])
            elif words[:2] == ["voice", "measure"]:
                voice.options("measure").parse_args(words[2:])
    except SystemExit:
        return said.getvalue()[-200:]


pcs = json.loads(POOLS)["pcs"]
a = S.arguments(["--pc", "me@laptop", "--helper", "me@gaming", "--kv-pc", "me@third"])[0]
wrong = []
for s in S.all_steps(a, D + "/out", pcs):
    for command in s["commands"]:
        words = cardtest.expand(command, {"run": [], "engine": [], "port": "18080", "url": "http://127.0.0.1:18080", "pc": "me@laptop"})[1]
        words = words[words.index("--", 1) + 1:] if words[0] == "pc_points.py" and "--" in words else words
        if known(words):
            wrong.append((s["id"], known(words)))
check("every command of cluster, rusting run and voice measure is one its parser takes", not wrong, wrong[:3])
check("every step of a command that is a script has that script", all(os.path.isfile(ROOT + "/benchmarks/" + c.split()[0]) for s in S.all_steps(a, D + "/out", pcs)
                                                                   for c in s["commands"] if c.split()[0].endswith(".py")))
check("every step that measures RustingStrata names its window and its long prompt", all("--fill " in c and "--ctx " in c for s in S.all_steps(a, D + "/out", pcs) for c in s["commands"]
                                                                                if "measure rusting" in c))
check("speak measure takes --repeat", "speak measure [--repeat" in speak.__doc__)
field = cardtest.expand(next(s for s in S.all_steps(a, D + "/out", pcs) if s["id"] == "FIELDTEST")["commands"][0], {"run": [], "engine": [], "port": "1", "url": "", "pc": ""})[0]
check("fieldtest's build is not copied to other PCs", set(field) == {"POOL_PCS", "BUN_ENGINE_POOLS"} and not any(map(os.path.exists, field.values())), field)
with open(D + "/bad.json", "w") as f:
    json.dump({"pools": {}, "pcs": {"files": "-oProxyCommand=false", "helpers": []}}, f)
kept, cardtest.POOLS = cardtest.POOLS, D + "/bad.json"
check("a PC of the pool file that ssh would read as an option is refused", "a PC is [USER@]PC" in run("--dry-run"))
cardtest.POOLS = kept

# ---- a run
cardtest.present = lambda need: True
cardtest.second_pc = lambda pc: (pc, None) if pc else (None, "no second PC")
ONLY = "PC,ONE,CL-2,CL-3,CL-HANDOVER,KV-LAN,CKPT-DIR,CL-TUNE,V-PIPER"
got = run("--only", ONLY, "--pc", "me@small", "--helper", "me@busy", "--kv-pc", "me@nostore")
state = cardtest.read(D + "/out/state.json")["tests"]
result = {k: (v["result"], v["reason"]) for k, v in state.items()}
serve = cardtest.read([os.path.join(at, "serve.json") for at, _, files in os.walk(D + "/out/ONE") if "serve.json" in files][0])
check("three runs, the middle and how far apart", serve["spread"] == "writes 30.0-30.0, behind the prompt 30.0-30.0", serve["spread"])
check("one card alone is measured, with its speeds", result["ONE"][0] == "measured" and "30.0 tok/s" in result["ONE"][1], result["ONE"])
check("... with vmstat beside it, the first line left out", "swap in 3, out 4, disk read 5000 KB/s, waiting for I/O 12 %" in result["ONE"][1], result["ONE"])
check("... and clock, heat and PCIe of the card", "card 0: 1500-1500 MHz while busy, up to 71 C and 5000 MiB, P2, PCIe gen 3" in result["ONE"][1], result["ONE"])
check("a cluster is measured", result["CL-2"][0] == "measured", result["CL-2"])
check("a helper that is left out: skipped, no figure under a wrong name", result["CL-3"][0] == "skipped" and "left out" in result["CL-3"][1], result["CL-3"])
check("--hand-over left off: skipped", result["CL-HANDOVER"][0] == "skipped" and "left off" in result["CL-HANDOVER"][1], result["CL-HANDOVER"])
check("no chat store: skipped", result["KV-LAN"][0] == "skipped" and "no chat store" in result["KV-LAN"][1], result["KV-LAN"])
check("the chats say what was not read again", result["CKPT-DIR"][0] == "measured" and "tokens not read again" in result["CKPT-DIR"][1], result["CKPT-DIR"])
check("... and the files of the checkpoints are gone", not os.path.exists(D + "/out/CKPT-DIR/files"))
check("what is not set up is skipped", result["V-PIPER"][0] == "skipped" or os.path.isfile(voice.models.VENV + "/bin/python"), result["V-PIPER"])
with open(D + "/pools.json") as f:
    check("cluster tune works on a copy: your pool file stays", result["CL-TUNE"][0] == "measured" and f.read() == POOLS and os.path.isfile(D + "/out/CL-TUNE/pools.json"), result["CL-TUNE"])
served = [c for c in calls() if c["words"][:2] == ["rusting", "run"]]
check("what it starts gets: no update by itself, no download", served and served[0]["env"]["BUN_ENGINE_AUTOUPDATE"] == "0"
      and served[0]["env"]["CARGO_NET_OFFLINE"] == "true" and served[0]["env"]["HF_HUB_OFFLINE"] == "1", served[:1])
with open(D + "/out/REPORT.md") as f:
    text = f.read()
check("the report has its title, the table and the steps side by side", text.startswith("# Points of issue #136") and "## Side by side" in text
      and "| CL-2 | 30.0 |" in text and "3 of 3" in text, text[-600:])
os.makedirs(D + "/out/CL-3/0", exist_ok=True)
with open(D + "/out/CL-3/0/serve.json", "w") as f:
    json.dump(serve, f)
check("figures of an earlier run do not stand beside a step that is skipped now", not any(x.startswith("| CL-3 | 30.0") for x in S.ladder(D + "/out", state)))
os.makedirs(D + "/mine")
run("--only", "CKPT-OFF", "--", "--set", "STRATA_SHELF=" + D + "/mine")
check("a folder that your own options name is not removed", os.path.isdir(D + "/mine"))
got = run("--only", "ONE", "--pc", "me@laptop")
check("--only runs a step again", "ONE" in got and "done before" not in got, got)
got = run("--part", "voice")
got = run("--part", "voice")
check("a second run leaves what has a result and looks at the skipped again", "V-PIPER" in got, got)
os.environ["BUSY"] = "1"
check("a server that runs holds the card: nothing starts", "holds the card" in run("--only", "ONE"))

print("\n%d failed" % len(failed) if failed else "\nall ok")
sys.exit(1 if failed else 0)
