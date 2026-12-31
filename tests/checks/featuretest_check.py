#!/usr/bin/env python3
"""benchmarks/featuretest.py against a stand-in for RustingStrata that can play every feature right or broken: a sound engine has to pass, and each fault has
to be found by the case that is about it. The context diet, the front door, "rusting ahead", preserve, later and mathematics are the real ones.
No model or card needed. A few minutes.

usage: python3 tests/checks/featuretest_check.py"""
import http.server
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---- the stand-in for bin/bun-engine

def words(n):
    return " ".join("word%d" % i for i in range(n))


class Engine:
    """a chat server that finds numbers in its prompt, adds, and knows three facts; and leaves the traces of the real one"""

    def __init__(self, args):
        value = lambda name, usual=None: args[args.index(name) + 1] if name in args else usual
        self.port, self.ctx, self.args = int(value("--port")), int(value("--ctx")), args
        self.set = dict(args[i + 1].split("=", 1) for i, x in enumerate(args) if x == "--set")
        self.fault, self.lock, self.read, self.last, self.places = os.environ.get("FAULT", ""), threading.Lock(), [], time.monotonic(), threading.Semaphore(int(value("--parallel", 1)))
        self.shelf = self.set.get("STRATA_SHELF")
        if self.shelf and os.path.exists(self.shelf + "/chats") and self.fault != "shelf":
            with open(self.shelf + "/chats") as f:
                self.read = json.load(f)["read"]
            self.say("shelf: 9000 of 9100 tokens from the SSD in 0.6 s")
        if "--smooth" in args and self.fault != "rest":
            threading.Thread(target=self.rests, daemon=True).start()

    def say(self, text):
        print(text, flush=True)

    def rests(self):
        while time.monotonic() - self.last < 0.5 or not self.read:
            time.sleep(0.05)
        self.say("rest: 1 chat states are on the SSD only, after 0 minutes without a request")

    def end(self, *_):
        if self.shelf:
            os.makedirs(self.shelf, exist_ok=True)
            with open(self.shelf + "/chats", "w") as f:
                json.dump({"read": self.read, "room": "x" * 1_100_000}, f)
        os._exit(0)

    def prompt(self, body):
        parts = []
        keeps = "--drop-thinking" not in self.args
        for m in body["messages"]:
            c = m.get("content")
            text = c if isinstance(c, str) else "".join(p.get("text", "PICTURE" * 30) for p in c or [])
            think = m.get("reasoning_content") or ("" if self.fault == "thinking" or "--keep-thinking" not in self.args else self.thoughts.get(text, ""))
            parts.append("<%s>%s%s%s" % (m["role"], think if keeps else "", text, json.dumps(m.get("tool_calls") or "")))
        return "".join(parts)

    thoughts = {}

    def answer(self, body, prompt):
        """(text, thinking, calls, extra timings)"""
        last = body["messages"][-1]
        q = last.get("content") or ""
        q = q if isinstance(q, str) else "red?"
        think = "I think about it. " * 20 if not (body.get("chat_template_kwargs") or {}).get("enable_thinking", True) is False else ""
        if body.get("tools"):
            same = sum('"part": "kernel"' in json.dumps(m.get("tool_calls") or "").replace('\\"', '"') for m in body["messages"])
            if last["role"] == "user" and "Question" in q or "Is the build done" in q:
                return "", "", [{"id": "c%d" % len(prompt), "type": "function", "function": {"name": "status", "arguments": '{"part": "kernel"}'}}], {}
            return "It is still building.", "", [], {"cycle": {"rounds": same}} if same >= 3 and self.fault != "loop-guard" and "--loop-guard" in self.args else {}
        for ask, right in (("capital of France", "Paris"), ("17 + 25", "42"), ("third from the sun", "Earth"), ("red?", "Red."), ("17 sheep", "9 are left."), ("if 3 come back", "12"), ("6 times 7", "42"), ("And times 2", "84")):
            if ask in q[-300:]:
                return right if self.fault != "nonsense" else "blub", think, [], {}
        m = re.search(r"code of (?:the|my) (\w+ \w+)\? Only", q)
        if m:
            found = re.findall(r"code of (?:the|my) %s is (\d+)" % m[1], prompt)
            if self.fault == "several" and "--parallel" in self.args and self.numbers:
                return self.numbers[0], "", [], {}
            return found[0] if found else "I do not know.", think, [], {}
        self.numbers += re.findall(r"code of my \w+ \w+ is (\d+)\. Say noted", q)
        m = re.search(r"[Hh]ow much is (\d+) \+ (\d+)\?", q)
        if m and "long story" not in q:
            return str(int(m[1]) + int(m[2])), "", [], {}
        if "ticket did I" in q:
            return re.findall(r"ticket (\d+)", prompt)[-1], "", [], {}
        if "as the archivist" in q:
            return re.findall(r"number is (\d+)", prompt)[0], "", [], {}
        if "round and round" in q:
            cut = "--loop-guard" in self.args and self.fault != "loop-guard"
            return "round and round we go\n" * (10 if cut else 1400), "", [], {"loop_guard": [{"action": "ended"}]} if cut else {}
        if "Repeat exactly" in q:
            return q.split(": ", 1)[1], "", [], {}
        if "Count from 1" in q or "story of 3000" in q or "long story" in q:
            return words(6000), "", [], {}
        return "Yes, ready and noted. " + words(30) if "Say " not in q else "ready", think, [], {}

    numbers = []

    def cached(self, prompt):
        """tokens of the prompt that an earlier one began with"""
        with self.lock:
            best = max((len(os.path.commonprefix([prompt, x])) for x in self.read), default=0)
            self.read = self.read[-12:] + [prompt]
        return best // 4

    def reply(self, body, path):
        prompt = self.prompt(body)
        self.last = time.monotonic()
        with self.places if self.fault != "queue" else self.one:
            time.sleep(1.5 if len(prompt) > 40000 and "--parallel" in self.args else 0.001)
            cached = self.cached(prompt) if self.fault != "cache" else 0
            size = len(prompt) // 4
            if size > self.ctx:
                if "--endless" not in self.args or self.fault == "endless":
                    return 400, {"error": {"message": "the prompt is longer than the window"}}
                self.say("endless: chat of %d tokens, window %d -> %d of %d rows, in 9 pieces beside it over 0.1 s" % (size, self.ctx, self.ctx // 2, self.ctx))
            text, think, calls, more = self.answer(body, prompt)
        wrote, finish = max(1, (len(text) + len(think)) // 4), "tool_calls" if calls else "stop"
        if wrote > body.get("max_tokens", 9999):
            wrote, finish, text = body["max_tokens"], "length", text[:4 * body["max_tokens"]]
        if think:
            Engine.thoughts[text] = think
            with self.lock:  # the state behind the answer, as the engine keeps it
                self.read.append(prompt + "<assistant>" + think + text + '""')
            if "--drop-thinking" in self.args and self.fault != "drop":
                self.read.append(prompt + "<assistant>" + text + '""')
                self.say("read ahead: 100 of 100 tokens in 0 s, for the chat's next message (its earlier thinking is left out)")
        return 200, {"choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text or None, **({"reasoning_content": think} if think else {}), **({"tool_calls": calls} if calls else {})}}],
                     "usage": {"prompt_tokens": size, "completion_tokens": wrote, "prompt_tokens_details": {"cached_tokens": cached}}, "timings": dict({"predicted_per_second": 31.4}, **more)}

    one = threading.Lock()


def serve(args):
    e = Engine(args)
    if e.fault == "start":
        sys.exit("rusting: the card has no room")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def give(self, code, v):
            data = json.dumps(v).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            idle = {"state": "idle", "live_prompt": 0, "recent": [], "ctx": e.ctx, "busy": 0, "model": "qwen4-standin", "last": {}}
            self.give(200, idle if self.path == "/api/stats" else {"status": "ok", "model": "qwen4-standin", "total_slots": 1, "data": []})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/messages":
                return self.give(200, {"content": [{"type": "text", "text": "ready"}]})
            if not isinstance(body.get("messages"), list):
                return self.give(400, {"error": {"message": "messages is a list"}})
            code, v = e.reply(body, self.path)
            if not body.get("stream") or code != 200:
                return self.give(code, v)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            m = v["choices"][0]["message"]
            try:
                for piece in ([{"reasoning_content": m["reasoning_content"]}] if m.get("reasoning_content") else []) + [{"content": x + " "} for x in (m["content"] or "").split(" ")]:
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": piece}]}).encode() + b"\n\n")
                self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": v["choices"][0]["finish_reason"]}], "usage": v["usage"]}).encode() + b"\n\ndata: [DONE]\n\n")
            except OSError:
                pass

    signal.signal(signal.SIGINT, e.end)
    signal.signal(signal.SIGTERM, e.end)
    e.say("a line with 192.168.7.8, %s and the key tf-abcdefghijklmnop" % (os.path.expanduser("~") + "/models"))
    http.server.ThreadingHTTPServer(("127.0.0.1", e.port), Handler).serve_forever()


if sys.argv[1:2] == ["--stand-in"]:
    given = sys.argv[2:]
    if given[:2] == ["rusting", "run"]:
        serve(given)
    if given[0] == "status":
        print(json.dumps({"services": {"qwen": {"state": os.environ.get("QWEN", "stopped")}}}))
    elif given[0] == "hardware" or given[:2] == ["rusting", "tune"]:
        print("a made-up PC")
    else:
        os.execv(sys.executable, [sys.executable, ROOT + "/bin/bun-engine", *given])
    sys.exit()

# ---- the check

failed = []


def check(what, ok, *more):
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "".join("\n     " + str(m)[-2500:] for m in more)), flush=True)
    if not ok:
        failed.append(what)


with tempfile.TemporaryDirectory() as d:
    def test(*args, out="/out", **env):
        env = {"EMBED_MODEL": d + "/no-model", "DIET_EMBED": "", "Q4_BIN": d + "/no-llama", **env}  # not the files of this PC
        r = subprocess.run([sys.executable, ROOT + "/benchmarks/featuretest.py", *args], capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, FEATURETEST_DIR=d + out, FEATURETEST_PATIENCE="0.1", USERS_FILE=d + "/no-keys", FEATURETEST_LAUNCH="%s %s --stand-in" % (sys.executable, os.path.abspath(__file__)),
                                    FIELDTEST_LAUNCH="%s %s --stand-in" % (sys.executable, os.path.abspath(__file__)), **env))
        try:
            with open(d + out + "/state.json") as f:
                state = {k: v["state"] for k, v in json.load(f)["cases"].items()}
        except OSError:
            state = {}
        return r.returncode, r.stdout + r.stderr, state

    code, out, state = test("--list")
    names = [x.split()[0] for x in out.strip().split("\n")]
    check("--list names every case and starts nothing", code == 0 and len(names) >= 30 and not os.path.exists(d + "/out"), out)
    code, out, state = test(QWEN="ready")
    check("a server that holds the card: refused", code == 1 and "qwen runs" in out and not state, out)
    code, out, state = test("--only", "nothing")
    check("an unknown case is refused with the list", code == 2 and "loop-guard" in out, out)

    quick = "usual long-prompt thinking keep-thinking drop-thinking shelf endless rest loop-guard several diet door ahead reference bridge lookup draft-skip route-near endurance".split()
    code, out, state = test("--only", ",".join(quick), "--soak", "0.1")
    check("a sound engine: every feature is ok", code == 0 and [state.get(x) for x in quick] == ["ok"] * len(quick), {k: v for k, v in state.items() if v != "ok"}, out)
    with open(d + "/out/REPORT.md") as f:
        text = f.read()
    check("the report has a table and a chapter for each case", all("| %s |" % x in text and "## %s: ok" % x in text for x in quick) and "%d ok" % len(quick) in text, text[:1500])
    with tarfile.open(d + "/out/featuretest-logs.tar.gz") as tar:
        packed = {m.name: tar.extractfile(m).read().decode() for m in tar.getmembers()}
    everything = "".join(packed.values())
    check("the file to send has the engine's log, all questions, RAM and card", all("featuretest/usual/" + x in packed for x in ("engine.log", "talk.jsonl")) and "featuretest/endurance/watch.csv" in packed and "featuretest/REPORT.md" in packed, list(packed))
    check("... without addresses, keys, the home folder, databases and chats of the shelf", "192.168.7.8" not in everything and "abcdefghijklmnop" not in everything and not any("shelf/" in x or "sqlite" in x for x in packed)
          and (len(os.path.expanduser("~")) <= 5 or os.path.expanduser("~") not in everything))
    code, out, state = test("--only", "cluster,vision", RUSTING_VISION="")
    check("what is not on this PC is left out, with the way to get it", state.get("cluster") == "left out" and state.get("vision") in ("left out", "ok") and "--pc" in out and state.get("usual") == "ok", out)

    with open(d + "/embed.gguf", "w") as f:
        f.write("the model's file alone")
    code, out, state = test("--only", "diet", out="/no-llama", EMBED_MODEL=d + "/embed.gguf")
    check("the embedding model without llama.cpp: the diet finds passages by their words", code == 0 and state.get("diet") == "ok" and "llama build" in out, state, out)

    code, out, state = test("--only", "diet,door", out="/shared", Q4_HOST="0.0.0.0")
    check("a PC that shares its model in the network: the test's own servers stay on this PC and run", code == 0 and [state.get(x) for x in ("diet", "door")] == ["ok", "ok"], state, out)

    for fault, case, trace in (("nonsense", "usual", "simple questions"), ("cache", "long-prompt", "does not read it again"), ("thinking", "keep-thinking", "sees its earlier thinking"), ("drop", "drop-thinking", "while nobody asks"),
                               ("shelf", "shelf", "from the SSD"), ("endless", "endless", "could not go on"), ("rest", "rest", "leave the RAM"), ("loop-guard", "loop-guard", "in circles is noticed"),
                               ("several", "several", "somebody else"), ("queue", "several", "does not wait"), ("start", "usual", "ended by itself")):
        code, out, state = test("--only", case, out="/" + fault, FAULT=fault)
        check("a broken engine (%s) is found by %s" % (fault, case), code == 1 and state.get(case) == "FAILED" and re.search(r"FAIL .*%s" % trace, out, re.S) and "Traceback" not in out, state, out)

    # a stop in the middle, then the same command
    command = [sys.executable, ROOT + "/benchmarks/featuretest.py", "--only", "thinking,endurance"]
    env = dict(os.environ, FEATURETEST_DIR=d + "/stop", FEATURETEST_PATIENCE="0.1", FEATURETEST_LAUNCH="%s %s --stand-in" % (sys.executable, os.path.abspath(__file__)),
               FIELDTEST_LAUNCH="%s %s --stand-in" % (sys.executable, os.path.abspath(__file__)))
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, stdin=subprocess.DEVNULL)
    seen = ""
    for line in p.stdout:
        seen += line
        if "] endurance" in line:
            time.sleep(2)
            p.send_signal(signal.SIGINT)
            break
    seen += p.stdout.read()
    p.wait(60)
    left = subprocess.run(["pgrep", "-f", "--", "--stand-in rusting run"], capture_output=True, text=True).stdout.split()
    check("Ctrl-C ends the engine too, keeps what is done and packs it", p.returncode == 1 and "What is done stays" in seen and not left and os.path.exists(d + "/stop/featuretest-logs.tar.gz"), seen, left)
    with open(d + "/stop/state.json") as f:
        check("... the finished case is remembered, the other one is not", list(json.load(f)["cases"]) == ["thinking"])

    sys.path.insert(0, ROOT + "/benchmarks")
    import featuretest_cases as F
    shown = subprocess.run([sys.executable, ROOT + "/scripts/launchers/rusting.py", "-h"], capture_output=True, text=True).stdout
    with open(ROOT + "/benchmarks/featuretest_cases.py") as f:
        source = f.read()
    untested = [x for x in re.findall(r"^       (--[a-z-]+)", shown, re.M) if '"%s"' % x not in source and x not in (
        "--main", "--cards", "--split", "--ctx", "--deepseek", "--muse", "--other", "--boards", "--dry-run", "--rpc", "--mtp", "--kv", "--vram-margin", "--no-prefill-cpu", "--set", "--build", "--tail-skip", "--short", "--shelf", "--vision", "--jlens")]
    check("every option of \"rusting run\" that is a feature has a case (else: add one, or name it here)", not untested, untested)
    check("every case has a name of its own", len({c[0] for c in F.CASES}) == len(F.CASES))
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)
