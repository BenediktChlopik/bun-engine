#!/usr/bin/env python3
"""bin/bun-engine cluster talk with stand-ins for the models: who says what to whom, when it ends, and whether JEPA learns only what is there to
learn. No GPU, no model. python3 tests/checks/talk_check.py"""
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path


def words_to_vector(text, dim=256):
    """a stand-in for the encoder: texts with the same words get close vectors"""
    v = [0.0] * dim
    for w in re.findall(r"\w+", text.lower()):
        h = hashlib.sha256(w.encode()).digest()
        v[h[0] + 256 * h[1] & dim - 1] += 1 if h[2] & 1 else -1
    return v if any(v) else [1.0] * dim


def words_of(content):
    """the text of a message, also of one that came as vectors (the stand-in hides it in them)"""
    return content if isinstance(content, str) else "\n".join(p["latent"]["data"] if p["type"] == "latent" else p["text"] for p in content)


def clever(messages, n):
    """a stand-in that does what the check asks for, and otherwise talks"""
    text = words_of(messages[-1]["content"])
    if "Repeat the message" in text:
        return text.split("---")[1].strip()
    if "How many marbles does" in text:
        who = re.search(r"How many marbles does (\w+)", text)[1]
        found = re.search(who + r" has (\d+)", text)
        return found[1] if found else "I do not know"
    if "Pass this on" in text:
        return text.partition(": ")[2]
    if "The talk is over" in text:
        return "OUTCOME"
    return "ready" if "Say: ready" in text else "point %s number %d" % (chr(97 + n % 26), n)


class Models(BaseHTTPRequestHandler):
    """chat and embeddings; say(messages, number of the request) gives the next answer"""
    seen, vectors, say = [], [], staticmethod(lambda messages, n: "message %d" % n)
    gives = True   # vectors for who asks; takes: which models read them
    takes = ("qwen", "qwen2")

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            self.vectors.append(body)
            self.send_response(200)
            self.end_headers()
            return self.wfile.write(json.dumps({"data": [{"embedding": words_to_vector(t)} for t in body["input"]]}).encode())
        self.seen.append(body)
        if any(isinstance(m["content"], list) and any(p["type"] == "latent" for p in m["content"]) for m in body["messages"]) and body["model"] not in self.takes:
            self.send_response(400)
            self.end_headers()
            return self.wfile.write(b'{"error": {"message": "latent: made by another model"}}')
        text = self.say(body["messages"], len(self.seen))
        self.send_response(500 if text is None else 200)
        self.end_headers()
        if text is None:
            return self.wfile.write(b"out of memory")
        for piece in [text[:5], text[5:]]:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n")
        if body.get("latent") and self.gives:
            latent = {"dim": 4, "dtype": "f16", "space": "s", "mix": body["latent"]["mix"], "tokens": list(range(len(text.split()))), "data": text}  # the stand-in reads it back
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"latent": latent}, "finish_reason": "stop"}]}).encode() + b"\n\n")
        self.wfile.write(b": keep-alive\n\ndata: [DONE]\n\n")


if "--serve" in sys.argv:  # an engine of the pool
    words = sys.argv[sys.argv.index("--serve") + 1:]
    with open(os.environ["STARTS"], "a") as f:
        f.write(json.dumps(words) + "\n")
    Models.say = staticmethod(clever)
    ThreadingHTTPServer(("127.0.0.1", int(words[words.index("--port") + 1])), Models).serve_forever()

import talk as T  # noqa: E402
T.PAUSE = 0

ok = True


def check(name, good, got=""):
    global ok
    ok &= bool(good)
    print("[%s] %s%s" % ("PASS" if good else "FAIL", name, "" if good else ": " + str(got)[:1500]), flush=True)


server = ThreadingHTTPServer(("127.0.0.1", 0), Models)
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d/v1" % server.server_port
SIDES = [{"name": "a", "url": URL, "model": "qwen", "role": "ROLE A"}, {"name": "b", "url": URL, "model": "qwen2", "role": "ROLE B"}]
shown = []


def run(say, turns=6, listener=None, mix=None, **more):
    Models.say, Models.seen[:], shown[:] = staticmethod(say), [], []
    return T.talk("tea or coffee", SIDES, turns, 50, listener, lambda text, end="\n": shown.append(text + end), mix=mix, **more)


# ---- the talk

messages, outcome, why = run(lambda m, n: "message %d" % n, 4)
seen = Models.seen
check("the two take turns, then the first one writes the outcome", [m["from"] for m in messages] == ["a", "b", "a", "b"]
      and [s["model"] for s in seen] == ["qwen", "qwen2", "qwen", "qwen2", "qwen"] and outcome == "message 5", (messages, outcome))
check("each knows its name, the other's, the subject and its role", all(x in seen[1]["messages"][0]["content"] for x in ("You are b", "with a", "tea or coffee", "ROLE B")),
      seen[1]["messages"][0])
check("what one says, the other hears", seen[2]["messages"][1:] == [{"role": "user", "content": "Begin."}, {"role": "assistant", "content": "message 1"},
                                                                    {"role": "user", "content": "message 2"}], seen[2]["messages"])
check("system, then user and assistant in turns, the user last", all([x["role"] for x in s["messages"]] == ["system"] + (["user", "assistant"] * 9)[:len(s["messages"]) - 1]
                                                                     and s["messages"][-1]["role"] == "user" for s in seen))
check("without thinking, with a limit", all(s["reasoning_effort"] == "none" and s["max_tokens"] == 200 for s in seen))
messages, outcome, why = run(lambda m, n: "END" if n == 3 else "message %d" % n)
check("END ends it, and is no message", len(messages) == 2 and why == "a wrote END" and outcome == "message 4", (messages, why))
messages, outcome, why = run(lambda m, n: "Fine by me, the TREND is clear.\n\n**END**" if n == 2 else "message %d" % n)
check("END behind a last sentence keeps the sentence", messages[-1]["text"] == "Fine by me, the TREND is clear." and why == "b wrote END", messages)
messages, _, _ = run(lambda m, n: "<think>secret</think>Hello" if n == 1 else "The END is near, but not now", 2)
check("thoughts are cut off, END inside a sentence ends nothing", [m["text"] for m in messages] == ["Hello", "The END is near, but not now"], messages)
for name, say in (("an error of the server", lambda m, n: None), ("an empty answer", lambda m, n: "")):
    try:
        run(say)
        said = ""
    except T.TalkError as e:
        said = str(e)
    check("%s ends the talk with a reason" % name, said, said)

# ---- messages as vectors

messages, outcome, _ = run(lambda m, n: "message %d" % n, 4, mix=.5)
seen = Models.seen
check("vectors: what one says reaches the other as its vectors, untouched", [p["type"] for p in seen[1]["messages"][1]["content"]] == ["latent"]
      and seen[1]["messages"][1]["content"][0]["latent"]["data"] == "message 1" and seen[2]["messages"][3]["content"][0]["latent"]["data"] == "message 2", seen[2]["messages"])
check("... its own words stay text, the text is still there to read", seen[2]["messages"][2] == {"role": "assistant", "content": "message 1"}
      and [m["text"] for m in messages] == ["message 1", "message 2", "message 3", "message 4"] and [m["vectors"] for m in messages] == [2] * 4, messages)
check("... the outcome is asked behind the last vectors, without vectors of its own", [p["type"] for p in seen[4]["messages"][-1]["content"]] == ["latent", "text"]
      and "latent" not in seen[4] and seen[3]["latent"] == {"mix": .5} and outcome == "message 5", seen[4])
check("... shown", "".join(shown).count("[as 2 vectors of 4 numbers]") == 4, "".join(shown))
Models.gives = False
run(lambda m, n: "message %d" % n, 4, mix=.5)
check("an engine without vectors: text, and it is said once", all(isinstance(m["content"], str) for s in Models.seen for m in s["messages"]) and "".join(shown).count("rusting build") == 1, "".join(shown))
Models.gives, Models.takes = True, ("qwen",)
messages, _, _ = run(lambda m, n: "message %d" % n, 4, mix=.5)
seen = [s for s in Models.seen if s["model"] == "qwen2"][1:]  # without the one it refused
check("the other model does not take them: the same message again as text, and no more vectors to it", len(messages) == 4 and "another model" in "".join(shown)
      and [m["vectors"] for m in messages] == [2, 0, 0, 0] and all(isinstance(m["content"], str) for s in seen for m in s["messages"]) and seen[-1]["messages"][1]["content"] == "message 1", (messages, seen[-1]))
Models.takes = ("qwen", "qwen2")

# ---- the check, and what is remembered of it

quiet = lambda *a, **k: shown.append(" ".join(map(str, a)))
blind = lambda m, n: clever([{"content": [p for p in m[-1]["content"] if p["type"] == "text"] if isinstance(m[-1]["content"], list) else m[-1]["content"]}], n)
half = lambda m, n: blind(m, n) if any(p["type"] == "latent" and p["latent"]["mix"] for p in m[-1]["content"] if isinstance(p, dict)) else clever(m, n)
knows = {}


def cheats(m, n):
    """knows every number from the questions it saw before, whatever the message says"""
    text = words_of(m[-1]["content"])
    knows.update(re.findall(r"(\w+) has (\d+)", text) if "Pass this on" in text else [])
    who = re.search(r"How many marbles does (\w+)", text)
    return knows[who[1]] if who else clever(m, n)


for name, say, want in (("reads the vectors: half prediction", clever, .5), ("reads them only without prediction: then without", half, 0.0), ("reads only text: none", blind, None)):
    Models.say, Models.seen[:] = staticmethod(say), []
    works, numbers = T.check(SIDES, quiet)
    check("check: a model that %s" % name, works == want and numbers["as text"] == {"mix": None, "repeated": 1, "facts": 5, "wrong message": 0}, (works, numbers))
Models.say = staticmethod(cheats)
works, numbers = T.check(SIDES, quiet)
check("check: right answers from a wrong message do not count as reading", works is None and numbers["as text"]["wrong message"] > 1 and "not even text" in "".join(shown), numbers)

tmp = tempfile.TemporaryDirectory()
D = tmp.name
T.FOLDER = D + "/remembered"


def settled(say=clever, **more):
    Models.say, Models.seen[:], shown[:] = staticmethod(say), [], []
    return T.settle(SIDES, quiet, **more), len(Models.seen)


(first, many), (second, one), (third, again) = settled(), settled(blind), settled(blind, anew=True)
check("the check runs once and is remembered; --check does it anew", (first, second, third) == (.5, .5, None) and one == 1 and many > 20 and again > 20, (first, many, second, one, third, again))
check("... what failed stays off, and says how to try again", settled()[0] is None and "--check" in "".join(shown), shown)
Models.gives = False
check("an engine without vectors: text, no check", settled() == (None, 1) and "rusting build" in "".join(shown), shown)
Models.gives, Models.takes = True, ("qwen",)
os.remove(T.FOLDER + "/check.json")
check("the second model refuses them: text", settled()[0] is None and "takes no vectors" in "".join(shown), shown)
Models.takes = ("qwen", "qwen2")

# ---- a task, a talk that goes on, a word from the human, interruptions


def in_turns():
    """no model ever gets two messages of the same role in a row"""
    return all(a["role"] != b["role"] for s in Models.seen for a, b in zip(s["messages"], s["messages"][1:]))


messages, outcome, why = run(lambda m, n: ["draft one", "line 2 is wrong", "draft two", "END"][n - 1], 6, mix=.5, work=True)
check("task: written, reviewed, improved; without further objections the last version is the result", outcome == "draft two" and len(Models.seen) == 4 and why == "b wrote END"
      and "You work with" in Models.seen[0]["messages"][0]["content"], (outcome, why, len(Models.seen)))
messages, outcome, why = run(lambda m, n: "FINAL" if "The review is over" in words_of(m[-1]["content"]) else "text %d" % n, 4, work=True)
check("task: out of turns after a review: it is worked in", outcome == "FINAL" and len(messages) == 4 and in_turns(), (outcome, messages))

old = [{"from": "a", "text": "first"}, {"from": "b", "text": "second"}, {"from": "a", "text": "third", "human": ["be brief"]}]
messages, _, why = run(lambda m, n: "new %d" % n, 2, mix=.5, old=old, note="what about cocoa?")
seen = Models.seen
check("continue: the right one speaks next, with everything said before as text", [m["from"] for m in messages] == ["a", "b", "a", "b", "a"] and seen[0]["model"] == "qwen2"
      and [m["role"] for m in seen[0]["messages"]] == ["system", "user", "assistant", "user"] and in_turns(), seen[0]["messages"])
last = seen[0]["messages"][-1]["content"]
check("... with the words of the human, old and new, for both", all(x in last for x in ("third", "be brief", "what about cocoa?")) and "what about cocoa?" in words_of(seen[1]["messages"][-1]["content"])
      and messages[2]["human"] == ["be brief", "what about cocoa?"] and "human" not in old[0], (last, messages))
check("... vectors and the human's words fit into one message", [p["type"] for p in seen[1]["messages"][-1]["content"]] == ["text", "latent"], seen[1]["messages"][-1])

words = iter(["", "and water?", "", "END"])
messages, outcome, why = run(lambda m, n: "message %d" % n, 9, mix=.5, join=lambda: next(words))
check("join: Enter goes on, words reach both, END comes to an end", len(messages) == 4 and why == "you ended it" and messages[1]["human"] == ["and water?"]
      and all("and water?" in words_of(Models.seen[i]["messages"][-1]["content"]) for i in (2, 3)) and in_turns(), (messages, why))
Models.takes = ("qwen",)
run(lambda m, n: "message %d" % n, 3, mix=.5, old=old, note="cocoa")
last = [s for s in Models.seen if s["model"] == "qwen2"][-1]
check("no vectors after all: the message becomes text again, with all that stood in it", in_turns() and all(isinstance(m["content"], str) for m in last["messages"])
      and "cocoa" in last["messages"][3]["content"], last)
Models.takes = ("qwen", "qwen2")

messages, _, _ = run(lambda m, n: None if n == 3 else "message %d" % n, 4)
check("a broken answer is asked for once more", len(messages) == 4 and "once more" in "".join(shown) and len(Models.seen) == 6, (messages, len(Models.seen)))


def interrupted(times):
    left = [times]

    def show(text, end="\n"):
        shown.append(text + end)
        if left[0] and ("message 3" in "".join(shown[-3:]) or left[0] < times):
            left[0] -= 1
            raise KeyboardInterrupt
    Models.say, Models.seen[:], shown[:] = staticmethod(lambda m, n: "message %d" % n), [], []
    return T.talk("tea", SIDES, 9, 50, None, show)


messages, outcome, why = interrupted(1)
check("Ctrl-C: no further message, but an outcome", len(messages) == 2 and why == "you ended it" and outcome == "message 4", (messages, outcome, why))
try:
    interrupted(2)
    stopped = False
except KeyboardInterrupt:
    stopped = True
check("Ctrl-C twice: stop", stopped)

if T.np is None:
    print("[PASS] JEPA (skipped: no numpy)")
    sys.exit(0 if ok else 1)
import numpy as np  # noqa: E402

# ---- JEPA while they talk

listen = lambda folder=D + "/none": T.Listener(T.Encoder(URL, "embed"), "tea or coffee", folder)
different = ["Green tea keeps you calm", "Espresso costs less per cup", "Water quality decides both", "Beans travel around half the world", "Pots break, machines rust", "Milk hides mistakes"]
run(lambda m, n: different[(n - 1) % 6], 6, listen())
check("new messages are new", "".join(shown).count("[jepa: new") == 6, "".join(shown))
messages, _, why = run(lambda m, n: "Yes, tea is good", 9, listen())
pushes = [T.CIRCLES in s["messages"][-1]["content"] for s in Models.seen]
check("round in circles: a push after two messages without news, then the end", [m["news"] for m in messages] == [True, False, False, False]
      and [m["pushed"] for m in messages] == [False, False, False, True] and pushes == [False, False, False, True, False] and "nothing new" in why, (messages, pushes, why))
messages, _, why = run(lambda m, n: different[4] if T.CIRCLES in m[-1]["content"] else "Yes, tea is good" if n < 5 else different[n % 4], 6, listen())
check("... a new point after the push, and it goes on", len(messages) == 6 and messages[3]["news"] and messages[4]["news"], (messages, why))
by = {}
for s in Models.seen:
    by.setdefault(s["model"], []).append(s["messages"])
check("what a model has read is never changed afterwards (its cache stays good)", all(b[:len(a)] == a for m in by.values() for a, b in zip(m[:-1], m[1:-1] if m is by["qwen"] else m[1:])), by)

ear = listen()
ear.predictor = lambda x: T.unit(np.array(words_to_vector(different[0]), np.float32))
messages, _, _ = run(lambda m, n: different[n % 6] if T.AHEAD in m[-1]["content"] else different[0], 2, ear)
check("the expected answer was given already: the speaker is told before it writes", messages[1]["pushed"] and messages[1]["news"] and messages[1]["expected"] < .5, messages)

long = "word " * 1000
ear.encoder(long)
check("a long message goes to the encoder in pieces", len(Models.vectors[-1]["input"]) == 4 and max(map(len, Models.vectors[-1]["input"])) <= T.PIECE)

# ---- what it learns: made-up latents, 64 numbers each

rng = np.random.default_rng(0)
turn_by_turn = np.linalg.qr(rng.normal(size=(64, 64)))[0]


def made_up(many, follows):
    """talks in which each message follows from the one before it, or from nothing"""
    out = []
    for _ in range(many):
        subject = T.unit(rng.normal(size=64))
        said = [subject]
        for _ in range(6):
            said.append(T.unit((said[-1] @ turn_by_turn if follows else rng.normal(size=64)) + 0.05 * rng.normal(size=64)))
        out.append((subject.astype(np.float32), [z.astype(np.float32) for z in said[1:]]))
    return out


p, text = T.learn(made_up(60, True))
check("JEPA learns what follows from what", p is not None and "at work" in text, text)
z, said = made_up(1, True)[0]
guess = p(T.context(z, said[:3]))
check("... and predicts the next message of a new talk", guess @ said[3] > .8 and abs(guess @ said[2]) < .5, (guess @ said[3], guess @ said[2]))
p, text = T.learn(made_up(60, False))
check("... it stays silent where nothing follows from anything", p is None and "not better" in text, text)
same = [(z, [T.unit(np.eye(64, dtype=np.float32)[i] + 0.01 * rng.normal(size=64)).astype(np.float32) for i in range(6)]) for z, _ in made_up(30, False)]
p, text = T.learn(same)
check("... and where every talk sounds the same: that is known without listening", p is None and "another talk" in text, text)
p, text = T.learn(made_up(3, True))
check("... and with three talks only", p is None and "3 of 5" in text, text)

# ---- one command, from an empty pool

env = dict(os.environ, HOME=D, BUN_ENGINE_STATE=D + "/state", BUN_ENGINE_POOLS=D + "/pools.json", USERS_FILE=D + "/no-users", TALK_DIR=D + "/talk", STARTS=D + "/starts",
           PATH=D + ":" + os.environ["PATH"], BUN_ENGINE_WAIT="60", RUSTING_DIR=D + "/rusting", EMBED_MODEL=D + "/embed.gguf", Q4_BIN=D,
           POOLS_LAUNCH=shlex.join([sys.executable, os.path.abspath(__file__), "--serve"]))
for name, text in (("nvidia-smi", 'case "$*" in *index,memory.total*) echo "0, 6144";; *) exit 1;; esac'), ("llama-server", "exit 1")):
    with open(D + "/" + name, "w") as f:
        f.write("#!/bin/sh\n%s\n" % text)
    os.chmod(D + "/" + name, 0o755)
open(D + "/embed.gguf", "w").close()


def cli(*args):
    return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *args], env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)


with T.LOCAL.open(urllib.request.Request(URL + "/health")) as r:
    r.read()
port = ThreadingHTTPServer(("127.0.0.1", 0), Models)
free = port.server_port
port.server_close()
r = cli("pool", "talk", "tea?")
check("talk: without RustingStrata it says how to build it", r.returncode and "rusting build" in r.stderr and not os.path.exists(D + "/pools.json"), r.stderr)
os.makedirs(D + "/rusting/target/release")
open(D + "/rusting/target/release/rustingstrata", "w").close()
with open(D + "/pools.json", "w") as f:
    json.dump({"port": free, "pools": {}}, f)
try:
    r = cli("pool", "talk", "tea", "or", "coffee?", "--turns", "4", "--role-b", "You doubt everything")
    first = r.stdout
    pool = json.load(open(D + "/pools.json"))["pools"]
    two = "embed" in pool  # with one CPU core there is no room for the encoder
    check("talk: an empty pool gets one Qwen4 on RustingStrata with two names", pool["qwen"] == {"engine": "rusting", "gpus": [0], "chats": 1} and pool["qwen2"] == {"like": "qwen"}, (pool, r.stderr))
    check("... and they talk in vectors", r.returncode == 0 and r.stdout.count("vectors of 4 numbers") == 4 and "\nqwen: point" in r.stdout and "\nqwen2: point" in r.stdout and "outcome (qwen, 4 messages): OUTCOME" in r.stdout
          and (not two or "jepa    : learning" in r.stdout), r.stdout + r.stderr)
    files = [f for f in os.listdir(D + "/talk") if f != "check.json"]
    saved = json.load(open(D + "/talk/" + files[0]))
    check("... and it is written down", saved["topic"] == "tea or coffee?" and len(saved["messages"]) == 4 and saved["outcome"] == "OUTCOME" and (not two or len(T.talks(D + "/talk", "embed")) == 1), saved)
    starts = [json.loads(x) for x in open(D + "/starts")]
    engine = [s for s in starts if s[0] == "rusting"]
    check("... by one server, not two", len(engine) == 1 and engine[0][:4] == ["rusting", "run", "--main", "0"] and "--parallel" not in engine[0], starts)
    r = cli("pool", "talk", "again", "--turns", "2", "--with", "qwen2,qwen", "--no-jepa", "--text")
    check("talk: again, with the running pool, the other one first, as text", r.returncode == 0 and "vectors" not in r.stdout and "talk    : qwen2 and qwen" in r.stdout and "jepa    : off" in r.stdout
          and len([1 for x in open(D + "/starts")]) == len(starts), r.stdout + r.stderr)
    check("... after a check of the vectors", "the vectors are understood" in first and "vectors : on, 50 % prediction" in first, first)
    r = cli("pool", "talk", "--check")
    check("talk --check: runs without a topic", r.returncode == 0 and "the vectors are understood" in r.stdout and "outcome" not in r.stdout, r.stdout + r.stderr)
    before = sorted(os.listdir(D + "/talk"))
    r = cli("pool", "talk", "--continue", "and cocoa?", "--turns", "2", "--no-jepa")
    now = json.load(open(D + "/talk/" + [f for f in before if f != "check.json"][-1]))
    check("talk --continue: the last talk goes on in its file, the check is remembered", r.returncode == 0 and "goes on : again (2 messages" in r.stdout and len(now["messages"]) == 4
          and now["messages"][1]["human"] == ["and cocoa?"] and sorted(os.listdir(D + "/talk")) == before and "word for word" not in r.stdout, r.stdout + r.stderr)
    r = cli("pool", "talk", "--task", "write a haiku", "--turns", "3")
    check("talk --task", r.returncode == 0 and "result (qwen" in r.stdout and "does not listen to a task" in r.stdout, r.stdout + r.stderr)
    r = cli("pool", "talk", "x", "--join")
    check("talk --join: only in a terminal", r.returncode and "terminal" in r.stderr, r.stderr)
    check("talk: a topic or --check, not both and not neither", all(cli("pool", "talk", *x).returncode and "a topic is needed" in cli("pool", "talk", *x).stderr for x in ([], ["x", "--check"])))
    r = cli("pool", "talk", "x", "--with", "qwen,nobody")
    check("talk: an unknown model is named", r.returncode and "nobody" in r.stderr, r.stderr)
finally:
    cli("stop", "pool")
tmp.cleanup()
sys.exit(0 if ok else 1)
