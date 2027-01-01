#!/usr/bin/env python3
"""Check of the pool's agents (scripts/pool/pools_agents.py, "pool agent"): what becomes of a request, who may use which agent, the pool file, the commands and the
page's form. The requests go through the pool's own handler; the model behind it is a line in this file, and nothing listens. python3 tests/checks/agents_check.py"""
import io
import json
import os
import subprocess
import sys
import socket
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import pools  # noqa: E402
import pools_agents as A  # noqa: E402
import pools_limits  # noqa: E402
import pools_server  # noqa: E402
import web  # noqa: E402

failed = 0
CHAT, PLAIN, ANTHROPIC, RESPONSES = A.TEXT


def check(name, ok, *notes):
    global failed
    failed += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "".join("\n" + str(n) for n in notes)))


def wrong(cfg):
    """what is said against this pool file, "" if nothing"""
    try:
        pools.plan(dict({"pools": {"far": {"url": "http://127.0.0.1:9"}}}, **cfg), {}, 0, [(i, [i]) for i in range(4)])
    except SystemExit as e:
        return str(e)
    return ""


# ---- the settings go into the request
hi = [{"role": "user", "content": "hi"}]
own = [{"role": "system", "content": "THEIRS"}] + hi
a = {"model": "qwen", "system": "OURS"}
got = lambda agent, path, **body: A.settle(dict({"model": "qwen"}, **agent), path, body, "qwen")
check("instructions: first message of a chat; in front of the program's; one system message in the end",
      got(a, CHAT, messages=hi)["messages"] == [{"role": "system", "content": "OURS"}] + hi and got(a, CHAT, messages=own)["messages"] == [{"role": "system", "content": "OURS\n\nTHEIRS"}] + hi)
check("... instead of the program's, or only where it sends none", got(dict(a, system_place="instead"), CHAT, messages=own)["messages"][0]["content"] == "OURS"
      and len(got(dict(a, system_place="instead"), CHAT, messages=own)["messages"]) == 2 and got(dict(a, system_place="missing"), CHAT, messages=own)["messages"] == own
      and got(dict(a, system_place="missing"), CHAT, messages=hi)["messages"][0]["content"] == "OURS")
parts = [{"type": "text", "text": "THEIRS", "cache_control": {"type": "ephemeral"}}]
check("... Messages API: a text or a list of parts, which keep what they have", got(a, ANTHROPIC, messages=hi)["system"] == "OURS" and got(a, ANTHROPIC, system="THEIRS", messages=hi)["system"] == "OURS\n\nTHEIRS"
      and got(a, ANTHROPIC, system=parts, messages=hi)["system"] == [{"type": "text", "text": "OURS"}] + parts and got(a, ANTHROPIC, messages=hi)["messages"] == hi)
check("... Responses API, and none for plain text", got(a, RESPONSES, input="hi", instructions="THEIRS")["instructions"] == "OURS\n\nTHEIRS" and got(a, PLAIN, prompt="hi") == {"prompt": "hi", "model": "qwen"})
asked = {"model": "x", "messages": own, "temperature": 1}
before = json.dumps(asked)
A.settle(dict(a, temperature=0.2, fixed=True, thinking="off"), CHAT, asked, "qwen")
check("the program's own request stays as it is", json.dumps(asked) == before)
warm = {"temperature": 0.2, "top_k": 20, "max_tokens": 100, "more": {"dry_multiplier": 0.5}}
out = got(warm, CHAT, messages=hi, temperature=1, top_k=None)
check("sampling and limits count where the program sets nothing", (out["temperature"], out["top_k"], out["max_tokens"], out["dry_multiplier"]) == (1, 20, 100, 0.5))
out = got(dict(warm, fixed=True), CHAT, messages=hi, temperature=1, max_completion_tokens=9000)
check("... and always with \"fixed\"; a limit of the program under its other name is gone", (out["temperature"], out["max_tokens"]) == (0.2, 100) and "max_completion_tokens" not in out)
check("... the limit under the name each API has for it", "max_tokens" not in got(warm, CHAT, messages=hi, max_completion_tokens=9) and got(warm, RESPONSES, input="hi")["max_output_tokens"] == 100
      and got(warm, ANTHROPIC, messages=hi, max_tokens=7)["max_tokens"] == 7)
off, high = {"thinking": "off"}, {"thinking": "high", "thinking_budget": 500}
check("thinking: off, and a level with a budget, in a chat", got(off, CHAT, messages=hi)["chat_template_kwargs"] == {"enable_thinking": False}
      and {k: v for k, v in got(high, CHAT, messages=hi).items() if k not in ("messages", "model")} == {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high", "thinking_budget": 500})
theirs = {"messages": hi, "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}}
check("... the program's wish goes first, unless the agent's are fixed; its other template settings stay", got(off, CHAT, **theirs)["reasoning_effort"] == "low"
      and got(dict(off, fixed=True), CHAT, **theirs) == {"messages": hi, "model": "qwen", "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True}})
check("... in the other two APIs", got(off, ANTHROPIC, messages=hi)["thinking"] == {"type": "disabled"} and got(high, ANTHROPIC, messages=hi)["thinking"] == {"type": "enabled", "budget_tokens": 500}
      and got(high, ANTHROPIC, messages=hi, thinking={"type": "disabled"})["thinking"] == {"type": "disabled"} and got(off, RESPONSES, input="hi")["reasoning"] == {"effort": "none"})
tools = {"tools": [{"type": "function"}], "tool_choice": "auto", "messages": hi}
check("tools: passed on, or left out", "tools" in got({}, CHAT, **tools) and set(got({"no_tools": True}, CHAT, **tools)) == {"messages", "model"})

# ---- what an agent may do, and in which form it answers
b = {"language": "German", "stop": ["END"], "format": "json", "loop": "note", "images": "off", "allowed_tools": ["read"]}
tools = [{"type": "function", "function": {"name": n}} for n in ("read", "rm")]
pictured = [{"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:x"}}]}]
out = got(b, CHAT, messages=pictured, tools=tools, tool_choice={"type": "function", "function": {"name": "rm"}})
check("language, stop words, JSON, loop guard: into a chat request", out["messages"][0] == {"role": "system", "content": "Answer in German."} and out["stop"] == ["END"]
      and out["response_format"] == {"type": "json_object"} and out["loop_guard"] == "act,note", out)
check("... only the allowed tools, and no choice of another one", out["tools"] == tools[:1] and "tool_choice" not in out, out)
check("... a note in place of a picture", out["messages"][1]["content"][1] == {"type": "text", "text": A.NO_PICTURE}, out)
out = got(b, ANTHROPIC, system="S", messages=[{"role": "user", "content": [{"type": "tool_result", "content": [{"type": "image", "source": {}}]}]}], tools=[{"name": "rm"}])
check("... Messages API: stop_sequences, no tool left, a picture inside a tool's result", out["system"] == "S\n\nAnswer in German." and out["stop_sequences"] == ["END"] and "tools" not in out
      and out["messages"][0]["content"][0]["content"][0]["type"] == "text" and "response_format" not in out, out)
check("... what the program sets stays, unless the settings win", got(b, CHAT, messages=hi, stop="x")["stop"] == "x" and got(dict(b, fixed=True), CHAT, messages=hi, stop="x")["stop"] == ["END"])
check("lists are typed with lines or commas", A.typed("stop", "a b\n###") == ["a b", "###"] and A.typed("allowed_tools", "read, grep") == ["read", "grep"] and A.typed("stop", '["x\\n"]') == ["x\n"])
out = got({"max_seconds": 5, "day_tokens": 100}, CHAT, messages=hi)
check("the limits are the pool's: the engine does not see them", "max_seconds" not in out and "day_tokens" not in out, out)

check("the chat mode goes into the request, over the program's own; without one of the agent's the program's stays",
      got({"chat_mode": "daily"}, CHAT, messages=hi, chat_mode="normal")["chat_mode"] == "daily" and got({}, CHAT, messages=hi, chat_mode="endless")["chat_mode"] == "endless"
      and "chat_mode" not in got({}, CHAT, messages=hi) and got({"chat_mode": "normal"}, ANTHROPIC, messages=hi)["chat_mode"] == "normal")
with_mode = lambda **p: {"pools": {"q": dict({"engine": "rusting", "gpus": [0]}, **p), "c": {"like": "q"}}, "agents": {"x": {"model": "c", "chat_mode": "daily"}}}
check("... the model of the agent, also one of its copies, then has to take modes", A.modes(with_mode(), "q") == ("normal", True) and A.modes(with_mode(args=["--smooth"]), "q")[0] == "daily"
      and A.modes({"pools": {"q": {"engine": "rusting"}}}, "q") is None)
check("... a model that takes none is said, and left as it is", A.modes(with_mode(engine="muse"), "q") is None and A.modes(with_mode(args=["--dflash"]), "q") is None
      and any("chat modes are for" in n for n in A.check(with_mode(engine="muse"))) and not any("chat modes" in n for n in A.check(with_mode())))

knobs = {"count_multiplier": 1, "dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "think_temperature": 0.6, "answer_temperature": 0.9}
check("the engine's switches per request go along under their names, and the program's own win unless fixed", {k: got(knobs, CHAT, messages=hi)[k] for k in knobs} == knobs
      and got(knobs, CHAT, messages=hi, dry_multiplier=0)["dry_multiplier"] == 0 and got(dict(knobs, fixed=True), CHAT, messages=hi, dry_multiplier=0)["dry_multiplier"] == 0.8
      and got({"loop": "redraw"}, CHAT, messages=hi)["loop_guard"] == "redraw")

on = lambda engine, **p: {"pools": {"q": dict({"engine": engine}, **p)}, "agents": {"x": dict(knobs, model="q", loop="redraw", temperature=0.5)}}
far = {"pools": {"q": {"url": "http://127.0.0.1:9"}}, "agents": on("rusting")["agents"]}
check("... a model on another engine does not get them, and it is said; its other settings stay", A.of(on("muse"))["x"] == {"model": "q", "temperature": 0.5}
      and A.of(on("rusting"))["x"] == on("rusting")["agents"]["x"] and A.of(far)["x"] == far["agents"]["x"] and any("not on RustingStrata" in n for n in A.check(on("muse")))
      and not A.check(on("rusting")), A.of(on("muse")), A.check(on("muse")))

with tempfile.TemporaryDirectory() as d:
    kept = pools_limits.Budget(d + "/t.json")
    kept.add("a\tanna", 70)
    again = pools_limits.Budget(d + "/t.json")
    again.add("a\tanna", 40)
    check("a day's tokens are added up and survive a restart", again.of("a\tanna") == 110 and again.of("a\tben") == 0)
    again.day = "2000-01-01"
    check("... and start anew the next day", again.of("a\tanna") == 0)

# ---- who gets which agent
agents = {"anna-coder": {"model": "m", "user": "anna"}, "ben": {"model": "m", "user": "ben", "usual": True}, "all": {"model": "m"}}


def pick(name, person, address=None):
    try:
        return (A.pick(agents, name, person, address) or [None])[0]
    except KeyError:
        return "nobody"


check("with keys only its person gets an agent, one without a person is for everybody", [pick("anna-coder", p) for p in ("anna", "ben", "cara")] == ["anna-coder", "ben", None] and pick("all", "cara") == "all")
check("... the same at its own address", [pick("x", p, "anna-coder") for p in ("anna", "ben")] == ["anna-coder", "nobody"] and pick("x", "anna", "gone") == "nobody")
check("... and without keys nobody is told apart", pick("anna-coder", None) == "anna-coder" and pick("m", None) is None)
check("one for everything a person asks, unless another agent is named", [pick("m", "ben"), pick("all", "ben"), pick("m", "anna")] == ["ben", "all", None])

# ---- the pool file
for text, cfg in {"needs a name of its own": {"far": {"model": "far"}}, "which model": {"a": {}}, "unknown setting temprature": {"a": {"model": "far", "temprature": 1}}, "from 0 to 2": {"a": {"model": "far", "temperature": 3}},
                  "whole number": {"a": {"model": "far", "max_tokens": 1.5}}, "true or false": {"a": {"model": "far", "fixed": "yes"}}, "without model": {"a": {"model": "far", "more": {"messages": []}}},
                  "characters": {"a/b": {"model": "far"}}, 'needs a "user"': {"a": {"model": "far", "usual": True}}, "one of off, on": {"a": {"model": "far", "thinking": "much"}},
                  "only one can be": {"a": {"model": "far", "user": "u", "usual": True}, "b": {"model": "far", "user": "u", "usual": True}}, "at most 20000": {"a": {"model": "far", "system": "x" * 20001}}}.items():
    check("refused: %s" % text, text in wrong({"agents": cfg}), wrong({"agents": cfg}))
check("... also NaN and an endless number", "from 0 to 2" in wrong({"agents": {"a": {"model": "far", "temperature": float("nan")}}}) and "whole" in wrong({"agents": {"a": {"model": "far", "seed": float("inf")}}}))
check("every usual kind is a sound agent, and every setting has its field", all(not wrong({"agents": {"k": dict(k, model="far")}}) for k in A.KINDS.values()) and set(A.NUMBERS) | set(A.FLAGS) < {f["name"] for f in A.FIELDS})
jobs, notes = pools.plan({"pools": {"far": {"url": "http://127.0.0.1:9"}}, "agents": {"a": {"model": "gone"}}}, {}, 0, [(i, [i]) for i in range(4)])
check("a model that is gone does not stop the pool: it is said", jobs == [] and any("its model gone is not in the pool" in n for n in notes))


# ---- through the pool's address: two people, one model
class Line:
    """the model: says "ok", and keeps what it was asked"""
    status, answer = 200, b'{"ok": 1}'

    def __init__(self, seen):
        self.seen, self.left = seen, [self.answer, b""]

    def request(self, method, path, data, headers):
        self.seen.append((path, json.loads(data)))

    def getheader(self, name, usual=None):
        return "application/json"

    def read1(self, n):
        return self.left.pop(0)

    def close(self):
        pass


def ask(cfg, path, body=None, key=None, keys=None, lens=None, log=None):
    """(HTTP code, the answer, what the model was asked) of one request at the pool's address"""
    door, seen = pools.gate(("127.0.0.1", 0), {"m": 1, "embed": 2}, {"m": True, "embed": True}, not keys, off={"later"}, ready={"m", "embed"}), []
    door.server_close()
    door.RequestHandlerClass.desk.agents = A.of(cfg)
    door.RequestHandlerClass.desk.no_jlens = lens or {}
    door.RequestHandlerClass.desk.book.say = lambda text, flush=True: None if log is None else log.append(text)
    h = door.RequestHandlerClass.__new__(door.RequestHandlerClass)
    data = json.dumps(body).encode() if body is not None else b""
    h.headers = dict({"Content-Length": str(len(data)), "Host": "127.0.0.1"}, **({"Authorization": "Bearer " + key} if key else {}))
    h.path, h.rfile, h.wfile, h.connection, h.request_version, h.requestline, h.client_address = path, io.BytesIO(data), io.BytesIO(), None, "HTTP/1.0", "", ("", 0)
    before = pools_server.connect, pools_server.users.answer_for, pools_server.users.load_keys
    pools_server.connect, pools_server.users.answer_for, pools_server.users.load_keys = lambda where: Line(seen), lambda connection, line: line, lambda: keys or {}
    try:
        h.do_POST() if body is not None else h.do_GET()
    finally:
        pools_server.connect, pools_server.users.answer_for, pools_server.users.load_keys = before
    head, _, text = h.wfile.getvalue().partition(b"\r\n\r\n")
    return int(head.split()[1]), json.loads(text), seen


cfg = {"agents": {"anna-coder": {"model": "m", "user": "anna", "system": "CODE", "temperature": 0.1}, "ben-chat": {"model": "m", "user": "ben", "system": "TALK", "temperature": 0.9, "usual": True},
                  "all": {"model": "m", "max_tokens": 5}, "late": {"model": "later"}, "lost": {"model": "gone"}, "out": {"model": "m", "off": True}}}
KEYS = {"key-a": "anna", "key-b": "ben", "key-c": "cara"}
told = lambda r: (r[0], r[2][0][1]["messages"][0]["content"], r[2][0][1].get("temperature"), r[2][0][1]["model"]) if r[2] else (r[0], r[1]["error"]["message"])
first, second = ask(cfg, CHAT, {"model": "anna-coder", "messages": hi}, "key-a", KEYS), ask(cfg, CHAT, {"model": "m", "messages": hi}, "key-b", KEYS)
check("two people, two profiles, one model: each gets their own instructions and settings", told(first) == (200, "CODE", 0.1, "m") and told(second) == (200, "TALK", 0.9, "m"), told(first), told(second))
check("... and somebody without a profile the model as it is", told(ask(cfg, CHAT, {"model": "m", "messages": hi}, "key-c", KEYS)) == (200, "hi", None, "m"))
r = ask(cfg, "/agents/anna-coder" + CHAT, {"model": "gpt-4:free", "messages": hi}, "key-a", KEYS)
check("the address of an agent: whatever model the program names is ignored, and the engine is asked at its usual path", told(r) == (200, "CODE", 0.1, "m") and r[2][0][0] == CHAT, r)
check("... \"NAME:high\" keeps its end", ask(cfg, CHAT, {"model": "all:high", "messages": hi})[2][0][1]["model"] == "m:high")
check("somebody else's agent looks as if it were not there", ask(cfg, "/agents/anna-coder" + CHAT, {"messages": hi}, "key-c", KEYS)[0] == 404 and ask(cfg, CHAT, {"model": "anna-coder", "messages": hi}, "key-c", KEYS)[0] == 404)
check("... and a wrong key gets in nowhere", ask(cfg, "/agents/anna-coder" + CHAT, {"messages": hi}, "key-x", KEYS)[0] == 401 and ask(cfg, "/agents/all/v1/models", None, None, KEYS)[0] == 401)
listed = lambda *more: [x["id"] for x in ask(cfg, *more)[1].get("data", [])]
check("/v1/models: the models and one's own agents", listed("/v1/models", None, "key-a", KEYS) == ["m", "embed", "anna-coder", "all"] and listed("/v1/models") == ["m", "embed", "anna-coder", "ben-chat", "all"])
line = next(m for m in ask(cfg, "/v1/models")[1]["data"] if m["id"] == "anna-coder")
check("... an agent's line says that it is one, and of which model", (line["kind"], line["model"]) == ("agent", "m"), line)
check("... at an agent's address only that one, so that a program finds nothing else to pick", listed("/agents/all/v1/models") == ["all"] and ask(cfg, "/agents/none/v1/models")[0] == 404)
check("a model that is not loaded, one that is gone, an agent that is switched off", [ask(cfg, CHAT, {"model": n, "messages": hi})[0] for n in ("late", "lost", "out")] == [503, 503, 404])
check("embeddings: not from an agent, and untouched by a person's profile", ask(cfg, "/agents/all/v1/embeddings", {"input": "x"})[0] == 404
      and ask(cfg, "/v1/embeddings", {"model": "embed", "input": "x"}, "key-b", KEYS)[2][0][1] == {"model": "embed", "input": "x"})
check("a chat that is none is refused, not passed on", [ask(cfg, "/agents/ben-chat" + CHAT, {"messages": m})[0] for m in (5, True)] == [400, 400])
check("only the API lies behind an agent's address", ask(cfg, "/agents/all/tools", {"x": 1})[0] == 404 and ask(cfg, "/agents/all/agents/all" + CHAT, {"messages": hi})[0] == 404)

# ---- the limits, at the pool
capped = {"agents": {"cap": {"model": "m", "day_tokens": 100}}}
pools_server.BUDGET.add("cap\tanna", 100)
r = ask(capped, CHAT, {"model": "cap", "messages": hi}, "key-a", KEYS)
check("a day's tokens used up: refused, for this person only", r[0] == 429 and not r[2] and ask(capped, CHAT, {"model": "cap", "messages": hi}, "key-b", KEYS)[0] == 200, r)
ours, engine = socket.socketpair()
clock = pools_limits.Clock(time.monotonic() + 0.1, ours)
ours.settimeout(5)
check("a time limit ends the connection to the engine, which stops writing", ours.recv(1) == b"" and clock.hit and engine.recv(1) == b"")
clock.stop()
ours.close()
engine.close()

# ---- preserved thinking and priority
past = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "old"}, {"role": "user", "content": "c"}]
for how, want in (("on", True), ("off", False)):
    got = ask({"agents": {"p": {"model": "m", "preserve": how}}}, CHAT, {"model": "p", "messages": past})[2][0][1]
    check("preserve %s: the template gets the switch, and off takes the earlier thinking out" % how, got["chat_template_kwargs"] == {"preserve_thinking": want} and ("reasoning_content" in got["messages"][1]) is want, got)
blocks = [{"role": "user", "content": "a"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "old"}, {"type": "text", "text": "b"}]}, {"role": "user", "content": "c"}]
got = ask({"agents": {"p": {"model": "m", "preserve": "off"}}}, ANTHROPIC, {"model": "p", "messages": blocks, "max_tokens": 5})[2][0][1]
check("... over the Messages API the pool takes it out itself", [x["type"] for x in got["messages"][1]["content"]] == ["text"] and "chat_template_kwargs" not in got, got)
check("... a program that asks for it keeps it, unless the agent is fixed", ask({"agents": {"p": {"model": "m", "preserve": "off"}}}, CHAT, {"model": "p", "messages": past, "chat_template_kwargs": {"preserve_thinking": True}})[2][0][1]["messages"] == past)
check("... another word is refused", "preserve" in wrong({"agents": {"a": {"model": "far", "preserve": "maybe"}}}))
desk = pools.gate(("127.0.0.1", 0), {"m": 1}, {"m": True}, True)
desk.server_close()
desk = desk.RequestHandlerClass.desk
desk.places.follow("m", 1, 4096, 64)
desk.agents, desk.running["m"] = {"vip": {"model": "m", "priority": True}}, 1
check("priority: with every place taken the others wait at the pool, the urgent one goes on to the engine", not desk.may_go("m", False) and desk.may_go("m", True))
desk.running["m"], desk.urgent["m"] = 0, 1
check("... a free place is the waiting urgent one's first", not desk.may_go("m", False) and desk.may_go("m", True))
desk.agents = {}
check("... and without such an agent nothing is held back", desk.may_go("m", False))


# ---- J-Space: "jlens" of an agent
LENS = {"layers": [20, 30], "top": 5}
check("jlens: typed as layers, with top, or as the API has it", A.typed("jlens", "20, 30 top 5") == LENS and A.typed("jlens", "7") == {"layers": [7]} and A.typed("jlens", json.dumps(LENS)) == LENS)
try:
    A.typed("jlens", "the middle")
    check("... other words are refused", False)
except A.Wrong:
    check("... other words are refused", True)
check("... and so is what the API does not take", all('"jlens" is' in wrong({"agents": {"a": {"model": "far", "jlens": v}}}) for v in
      (20, {}, {"layers": []}, {"layers": list(range(9))}, {"layers": [True]}, {"layers": [-1]}, {"layers": [1], "top": 51}, {"layers": [1], "top": 0}, {"layers": [1], "x": 2}))
      and "jlens" in wrong({"agents": {"a": {"model": "far", "math": True, "jlens": LENS}}}))
seer = {"model": "m", "jlens": LENS}
check("jlens goes into a chat request, and into no other", A.settle(seer, CHAT, {"messages": hi}, "m")["jlens"] == LENS and all("jlens" not in A.settle(seer, p, {"messages": hi}, "m") for p in (ANTHROPIC, RESPONSES, PLAIN)))
check("... the program's own wins, unless the agent is fixed", A.settle(seer, CHAT, {"jlens": {"layers": [1]}}, "m")["jlens"] == {"layers": [1]} and A.settle(dict(seer, fixed=True), CHAT, {"jlens": {"layers": [1]}}, "m")["jlens"] == LENS)
check("... without the field the request is the same", A.settle({"model": "m"}, CHAT, {"model": "x", "messages": hi}, "m") == {"model": "m", "messages": hi})

rusting = lambda *args, **more: dict({"engine": "rusting", "args": list(args)}, **more)
cases = {"ok": rusting("--jlens", "l.bin"), "also": rusting("--jlens=l.bin", "--parallel", "1", "--cards", "1", gpus=[1]), "copy": {"like": "ok"}, "none": rusting(), "many": rusting("--jlens", "l", "--parallel", "2"),
         "cards": rusting("--jlens", "l", gpus=[0, 1]), "named": rusting("--jlens", "l", gpus="two"), "typed": rusting("--jlens", "l", "--cards", "0,1"), "split": rusting("--jlens", "l", "--split", "3"),
         "rpc": rusting("--jlens", "l", "--", "--rpc", "h:1"), "remote": rusting("--jlens", "l", remote="http://h:8100"), "muse": rusting("--jlens", "l", "--muse"), "llama": {"engine": "cluster", "args": ["--jlens", "l"]},
         "group": {"among": ["ok"]}, "away": {"url": "http://h:1"}}
whole = {"pools": cases, "gpu_pools": {"two": {"gpus": [0, 1]}}}
got = {n: pools.no_jlens(whole, n) for n in cases}
check("a model that runs with --jlens on one card and one chat can be read, also by its copy", [n for n in cases if not got[n]] == ["ok", "also", "copy"], got)
check("... the others say why", all(w in got[n] for n, w in (("none", "without --jlens"), ("many", "--parallel"), ("cards", "cards"), ("named", "cards"), ("typed", "cards"), ("split", "cards"), ("rpc", "PCs"), ("remote", "PCs"), ("muse", "Qwen4"), ("llama", "Qwen4"))), got)
check("... also over all PCs of the cluster", "PCs" in pools.no_jlens({"pools": {"q": rusting("--jlens", "l")}, "pcs": {"files": "a"}}, "q") and "not in the cluster" in pools.no_jlens(whole, "gone"))
import pools_chats  # noqa: E402
check("... and such a model gets one chat, not several", pools_chats.chats_of({"chats": 4}, dict(rusting("--jlens", "l"), gpus=[0]), ["--jlens", "l"], {0: 12288}, gib=64) == 1)

logged = []
r = ask({"agents": {"seer": seer}}, CHAT, {"model": "seer", "messages": hi}, lens={"m": "m runs without --jlens"}, log=logged)
check("an agent whose model cannot be read is refused with the reason, and the model is not asked", r[0] == 400 and "without --jlens" in r[1]["error"]["message"] and not r[2], r)
usual = {"agents": {"u": dict(seer, model="embed", user="ben", usual=True)}}
r = ask(usual, CHAT, {"model": "m", "messages": hi}, "key-b", KEYS, lens={"embed": "no", "m": "no"})
check("... a model that a person names beside their usual agent answers without a readout", r[0] == 200 and "jlens" not in r[2][0][1], r)
top = lambda *pairs: [{"id": i, "text": "SECRET", "logit": x} for i, x in pairs]
steps = [{"token": 5, "text": "SECRET", "layers": [{"layer": 20, "top": top((5, 3.0), (6, 1.0))}, {"layer": 30, "top": top((8, 2.0), (5, 1.5))}]},
         {"token": 7, "text": "SECRET", "layers": [{"layer": 20, "top": top((1, 2.0), (2, 1.0))}, {"layer": 30, "top": top((7, 4.0), (2, 1.0))}]}]
Line.answer = json.dumps({"choices": [{"message": {"content": "SECRET", "jlens": steps}}]}).encode()
logged = []
r = ask({"agents": {"seer": seer}}, CHAT, {"model": "seer", "messages": hi}, lens={"m": ""}, log=logged)
said = [x for x in logged if "jlens" in x]
check("the request goes out with jlens, and the program gets the answer as it is", r[0] == 200 and r[2][0][1]["jlens"] == LENS and r[1]["choices"][0]["message"]["jlens"] == steps, r)
check("... the log has the readout in numbers", len(said) == 1 and "jlens (agent seer): 2 tokens read" in said[0] and "layer 20: its first is the reply's token 50 %, that one in its top 2 50 %, lead 1.5" in said[0]
      and "layer 30: its first is the reply's token 50 %, that one in its top 2 100 %, lead 1.8" in said[0], logged)
check("... and no word of the chat", "SECRET" not in "".join(logged), logged)
import pools_log  # noqa: E402
stream = b'data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: ' + json.dumps({"choices": [{"delta": {"jlens": steps}, "finish_reason": "stop"}]}).encode() + b"\n\ndata: [DONE]\n\n"
check("... from a stream too, and an answer without or a broken one says so", "2 tokens read" in pools_log.readout(stream, True) and "no readout" in pools_log.readout(b'{"choices":[{"message":{}}]}', False)
      and "cannot be read" in pools_log.readout(b"{", False))
logged = []
ask({"agents": {"plain": {"model": "m"}}}, CHAT, {"model": "plain", "messages": hi, "jlens": LENS}, log=logged)
check("... and an agent without the field logs nothing of it", logged and not [x for x in logged if "jlens" in x], logged)
Line.answer = b'{"ok": 1}'


# ---- the commands, and what the page sends
with tempfile.TemporaryDirectory() as d:
    env = dict(os.environ, BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=d + "/pools.json", USERS_FILE=d + "/users.txt")
    file = lambda: json.load(open(d + "/pools.json"))["agents"]

    def cli(*words):
        r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *words], capture_output=True, text=True, env=env)
        return r.returncode, r.stdout + r.stderr

    with open(d + "/pools.json", "w") as f:
        json.dump({"pools": {"far": {"url": "http://127.0.0.1:9"}}}, f)
    r = cli("pool", "agents", "--for", "anna,ben")
    check("pool agents --for anna,ben: two profiles for each, with their addresses", r[0] == 0 and sorted(file()) == ["anna-chat", "anna-coder", "ben-chat", "ben-coder"] and "/agents/ben-chat/v1" in r[1] and "asks for no key" in r[1], r[1])
    cli("pool", "agent", "ben-chat", "--temperature", "0.1")
    r = cli("pool", "agent", "ben-coder", "--stop", "###", "--allowed-tools", "read,grep", "--max-seconds", "600", "--day-tokens", "50000", "--loop", "act", "--format", "text", "--language", "German", "--images", "off")
    got = file()["ben-coder"]
    check("pool agent: the fields for stop words, tools, loops, pictures, language and limits", r[0] == 0 and (got["stop"], got["allowed_tools"], got["max_seconds"], got["day_tokens"], got["loop"], got["images"]) == (["###"], ["read", "grep"], 600, 50000, "act", "off"), r[1])
    cli("pool", "agent", "ben-coder", "--temperature", "0")
    check("... a temperature of 0 is kept", file()["ben-coder"]["temperature"] == 0)
    check("... and a wrong one is refused", cli("pool", "agent", "ben-coder", "--loop", "maybe")[0] != 0 and cli("pool", "agent", "ben-coder", "--max-seconds", "0")[0] != 0)
    cli("pool", "agents", "--for", "ben,cara")
    check("... a second time: what was changed stays", file()["ben-chat"]["temperature"] == 0.1 and "cara-coder" in file())
    known = json.loads(cli("help", "--json")[1])
    words, _, why = web.command({"command": ["pool", "agent"], "args": ["own"], "options": {"anew": True, "model": "far", "system": "line one\n--line \"two\"\n" + "x" * 5000, "temperature": "0.5", "no-tools": True, "more": '{"dry_multiplier": 0.5}'}}, known)
    r = cli(*words) if words else (1, why)
    check("the page's form: long instructions of several lines arrive as they are", r[0] == 0 and file()["own"]["system"].startswith('line one\n--line "two"\nxxx') and file()["own"]["no_tools"] is True and file()["own"]["more"] == {"dry_multiplier": 0.5}, r[1][:300])
    cli(*web.command({"command": ["pool", "agent"], "args": ["own"], "options": {"anew": True, "model": "far"}}, known)[0])
    check("... and what is empty in it is gone", file()["own"] == {"model": "far"})
    check("... too long a text is refused by the page's server", web.command({"command": ["pool", "agent"], "args": ["own"], "options": {"system": "x" * 20001}}, known)[2] is not None
          and web.command({"command": ["pool", "agent"], "args": ["own"], "options": {"about": "x" * 600}}, known)[2] is not None)
    options = {o["name"] for c in known["commands"] if c["words"] == ["pool", "agent"] for o in c["options"] if o["web"]}
    check("every field of the form is an option of the command", {f["name"].replace("_", "-") for f in known["agents"]["fields"]} <= options)
    r, before = cli("pool", "agent", "own", "--jlens", "20,30"), file()
    check("pool agent --jlens: refused for a model without a lens, and nothing changes", r[0] == 1 and "J-Space" in r[1] and "--without jlens" in r[1] and file() == before, r[1])
    with open(d + "/pools.json") as f:
        seeing = json.load(f)
    seeing["pools"]["seeing"] = {"engine": "rusting", "args": ["--jlens", "l.bin"], "off": True}
    with open(d + "/pools.json", "w") as f:
        json.dump(seeing, f)
    r = cli("pool", "agent", "own", "--model", "seeing", "--jlens", "20,30 top 5")
    check("... saved for a model with one", r[0] == 0 and file()["own"]["jlens"] == {"layers": [20, 30], "top": 5}, r[1])
    r = cli("pool", "agent", "own", "--model", "far")
    check("... a change of the model to one without is refused too", r[0] == 1 and "known here" in r[1], r[1])
    check("... status --json says per model why not", [bool(m["no_jlens"]) for m in json.loads(cli("status", "--json")[1])["pool"]["models"]] == [True, False])
    cli("pool", "agent", "own", "--without", "jlens", "--model", "far")
    r = cli("pool", "agent", "own", "--think-temperature", "0.4", "--count-multiplier", "1", "--dry-base", "1.5", "--loop", "redraw")
    check("... and the engine's switches per request", r[0] == 0 and all(file()["own"].get(k) == v for k, v in (("think_temperature", 0.4), ("count_multiplier", 1), ("dry_base", 1.5), ("loop", "redraw"))), r[1])
    r, before = cli("pool", "agent", "own", "--top-p", "7"), file()
    check("a value that does not fit changes nothing", r[0] == 1 and "from 0 to 1" in r[1] and file() == before, r[1])
    cli("pool", "agent", "own", "--remove")
    r = cli("pool", "connect", "anna-coder")
    check("pool connect: address, name and lines to copy; without keys any word does", r[0] == 0 and "/agents/anna-coder/v1" in r[1] and "ANTHROPIC_MODEL=anna-coder" in r[1] and "ANTHROPIC_AUTH_TOKEN=local" in r[1] and '"apiKey": "local"' in r[1], r[1])
    r = cli("pool", "key", "anna", "my-own-key-123456")
    check("pool key: a typed key is saved, and connect writes it", r[0] == 0 and "from its next start" in r[1] and "ANTHROPIC_AUTH_TOKEN=my-own-key-123456" in cli("pool", "connect", "anna-coder")[1], r[1])
    check("... the same key for somebody else, or a short one, is refused", cli("pool", "key", "ben", "my-own-key-123456")[0] == 1 and cli("pool", "key", "ben", "short")[0] == 1)
    check("... without a key one is made; another person's agent says that none is saved", cli("pool", "key", "anna")[0] == 0 and "my-own-key" not in cli("pool", "connect", "anna-coder")[1] and "none saved for ben" in cli("pool", "connect", "ben-chat")[1])
    cli("pool", "key", "anna", "--remove")
    words = web.command({"command": ["pool", "connect"], "args": ["anna-coder"], "options": {"key": "typed-key-123456"}}, known)
    check("... the page reads it without holding up other commands, with the key that was typed", words[1] is True and "typed-key-123456" in cli(*words[0])[1], words)
    with open(d + "/pools.json") as f:
        whole = json.load(f)
    whole["pools"]["qwen"] = {"engine": "rusting", "args": ["--ctx", "65536"], "off": True}
    with open(d + "/pools.json", "w") as f:
        json.dump(whole, f)
    modes = []
    for mode in ("endless", "daily", "normal"):
        r = cli("pool", "chatmode", mode, "qwen")
        modes.append((r[0], json.load(open(d + "/pools.json"))["pools"]["qwen"]["args"], next(m["mode"] for m in json.loads(cli("status", "--json")[1])["pool"]["models"] if m["name"] == "qwen")))
    check("pool chatmode: endless, daily and back, kept in the model's options", modes == [(0, ["--ctx", "65536", "--endless"], "endless"), (0, ["--ctx", "65536", "--smooth"], "daily"), (0, ["--ctx", "65536"], "normal")], modes, r[1])
    check("... a model without modes and an unknown mode are refused", cli("pool", "chatmode", "endless", "far")[0] == 1 and cli("pool", "chatmode", "forever", "qwen")[0] == 1)
    shown = json.loads(cli("status", "--json")[1])["pool"]
    check("removed; status --json has the agents for the page", "own" not in file() and [x["name"] for x in shown["agents"]] == list(file()) and shown["agents"][0]["state"] == "pool is off" and shown["people"] == [])

# ---- the Settings page: the page as it was, for a profile to pick: Global (how Qwen4 starts), or an agent with settings of its own
html = web.page()
check("the Settings page keeps all of its settings, with a profile to pick above them", 'id="profilepick"' in html and 'id="settings"' in html and 'id="cats"' in html and 'id="find"' in html and 'id="agentsettings"' not in html)
check("... every setting of an agent is in one sub-tab of that page, and there is no second form for them", all(f.get("group") in ("behaviour", "sampling", "limits", "rights", "context", "jepa") for f in A.FIELDS if not f.get("hidden") and f["name"] != "off")
      and "function newAgentForm" in html and "function agentForm" not in html and "function buildAgentTabs" in html and "editAgent(a.name)" in html)
check("... they are saved by the same command, with the settings for Qwen4", 'run(cmd("pool agent"), [name], { options, sure })' in html and "options.start = JSON.stringify(start)" in html)
ok_start = {"model": "far", "start": {"chosen": {"effort": "low", "fast": True}, "model": "", "further": "--set A=1"}}
check("start settings of the page: kept in the agent, refused when they are not that shape", not wrong({"agents": {"a": ok_start}})
      and all("start" in wrong({"agents": {"a": {"model": "far", "start": v}}}) for v in ([], {"chosen": []}, {"chosen": {"x": 3}}, {"other": 1}, {"further": 5}, {"chosen": {"x": "y" * 30000}})))

with tempfile.TemporaryDirectory() as d:
    env = dict(os.environ, BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=d + "/pools.json", USERS_FILE=d + "/users.txt")
    with open(d + "/pools.json", "w") as f:
        json.dump({"pools": {"far": {"url": "http://127.0.0.1:9"}}}, f)
    cli2 = lambda *w: subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *w], capture_output=True, text=True, env=env)
    known = json.loads(cli2("help", "--json").stdout)
    words = web.command({"command": ["pool", "agent"], "args": ["x"], "options": {"model": "far", "start": json.dumps(ok_start["start"])}}, known)[0]
    r = cli2(*words)
    saved = json.load(open(d + "/pools.json"))["agents"]["x"]
    check("the page saves them with \"pool agent --start\", and a later change of another setting keeps them", r.returncode == 0 and saved["start"] == ok_start["start"]
          and (cli2("pool", "agent", "x", "--temperature", "0.3").returncode == 0) and json.load(open(d + "/pools.json"))["agents"]["x"]["start"] == ok_start["start"], r.stdout + r.stderr)
    check("... and they come back in status --json for the page", json.loads(cli2("status", "--json").stdout)["pool"]["agents"][0]["set"]["start"] == ok_start["start"])

print("%d failed" % failed)
sys.exit(1 if failed else 0)
