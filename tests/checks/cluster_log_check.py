#!/usr/bin/env python3
"""Check of the pool's log and of the cluster's state (scripts/pool/pools_log.py, scripts/cli/cli_cluster.py, told() of cli_logs.py): what stands in the log of a request, who sees
whose lines, what each PC did. The requests go through the pool's own handler; the engines behind it are made up in this file, and nothing listens.
python3 tests/checks/cluster_log_check.py"""
import io
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
TMP = tempfile.TemporaryDirectory()
os.environ.update(BUN_ENGINE_STATE=TMP.name, BUN_ENGINE_POOLS=TMP.name + "/pools.json", USERS_FILE=TMP.name + "/users.txt", REMOTE_KEYS=TMP.name + "/keys.json")
import script_folders  # noqa: E402,F401
import cli_chats  # noqa: E402
import cli_cluster  # noqa: E402
import cli_logs  # noqa: E402
import pools  # noqa: E402
import pools_log as L  # noqa: E402
import pools_server  # noqa: E402

failed = 0
CHAT = "/v1/chat/completions"


def check(name, ok, *notes):
    global failed
    failed += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "".join("\n" + str(n) for n in notes)))


# ---- the engine's own figures
usage = '"usage":{"prompt_tokens":1000,"completion_tokens":300,"prompt_tokens_details":{"cached_tokens":900}}'
timings = '"timings":{"cache_n":900,"prompt_n":100,"prompt_per_second":354.4,"predicted_n":300,"predicted_per_second":37.5,"draft_n":100,"draft_n_accepted":60}'
stream = [b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n', b'data: {"choices":[{"delta":{"content":" you, \\"prompt_tokens\\": 7"}}]}\n\n',
          ('data: {"choices":[{"delta":{},"finish_reason":"stop"}],%s,%s}\n\ndata: [DONE]\n\n' % (usage, timings)).encode()]
got = L.figures(b"".join(stream))
check("tokens, speeds, drafts and the end, as RustingStrata names them", got == {"prompt": 1000, "cached": 900, "out": 300, "read_rate": 354.4, "write_rate": 37.5, "drafts": 100, "taken": 60, "finish": "stop"}, got)
got = L.figures(b'{"usage":{"input_tokens":100,"cache_read_input_tokens":900,"output_tokens":30},"stop_reason":"end_turn"}')
check("... the Messages API, which counts only what is new", (got["prompt"], got["cached"], got["out"], got["finish"]) == (1000, 900, 30, "end_turn"), got)
check("... nothing said: nothing made up", set(L.figures(b"data: x").values()) == {None} and L.summary(total=2.0) == "2.0 s in total")


# ---- requests through the pool
class Engine:
    def __init__(self, pieces, status=200):
        self.left, self.status = list(pieces) + [b""], status

    def request(self, *a):
        pass

    def getheader(self, name, usual=None):
        return "text/event-stream"

    def read1(self, n):
        piece = self.left.pop(0)
        if piece is None:
            raise OSError("gone")
        return piece

    def close(self):
        pass


KEYS = {"key-a": "anna", "key-b": "ben"}
engines = {}
door = pools.gate(("127.0.0.1", 0), {"near": 1, "far": (False, "192.168.7.7", 8080, "", "")}, {"near": True, "far": True}, False, ready={"near"}, among={"all": ["near", "far"]})
door.server_close()
desk = door.RequestHandlerClass.desk
printed = []
desk.book.say = lambda text, flush=True: printed.append(text)


def ask(path, body=None, key="key-a"):
    h = door.RequestHandlerClass.__new__(door.RequestHandlerClass)
    data = json.dumps(body).encode() if body is not None else b""
    h.headers = {"Content-Length": str(len(data)), "Host": "127.0.0.1", "Authorization": "Bearer " + key}
    h.path, h.rfile, h.wfile, h.connection, h.request_version, h.requestline, h.client_address = path, io.BytesIO(data), io.BytesIO(), None, "HTTP/1.0", "", ("", 0)
    before = pools_server.connect, pools_server.users.answer_for, pools_server.users.load_keys, L.live.of
    pools_server.connect, pools_server.users.answer_for = lambda where: engines["near" if where == 1 else "far"], lambda connection, line: line
    pools_server.users.load_keys, L.live.of = lambda: KEYS, lambda url: {"state": "idle", "at": 1, "ctx": 262144, "chats": 0, "card": "NVIDIA GeForce RTX 3060"} if "192.168" in url else None
    try:
        h.do_POST() if body is not None else h.do_GET()
    finally:
        pools_server.connect, pools_server.users.answer_for, pools_server.users.load_keys, L.live.of = before
    return h.wfile.getvalue().partition(b"\r\n\r\n")[2]


hi = [{"role": "user", "content": "a secret question"}]
engines["near"] = Engine(stream)
answer = ask(CHAT, {"model": "near", "messages": hi, "stream": True})
check("the answer goes through as it is", answer == b"".join(stream))
check("two lines for a request: where it goes, and what came of it", len(printed) == 2 and "#1 near: POST /v1/chat/completions, model near, stream, 1 messages" in printed[0] and all(
    x in printed[1] for x in ("#1 near: done: input 1,000 tok (900 cached, 100 read) at 354.4 tok/s | output 300 tok at 37.5 tok/s | first word ", "s in total | window 1,300 | drafts 60 of 100 taken (60 %) | finish stop | for anna")), *printed)
check("... and nothing of the chat", not any("secret" in x or "Hello" in x for x in printed))
del printed[:]
engines["far"] = Engine([b'{"choices":[{"finish_reason":"length"}],"usage":{"prompt_tokens":50,"completion_tokens":5}}'])
ask(CHAT, {"model": "far", "messages": hi}, "key-b")
check("an engine without speeds, answered in one piece: tokens and time", "far: done: input 50 tok | output 5 tok | " in printed[1] and "tok/s" not in printed[1] and "finish length" in printed[1], *printed)
del printed[:]
engines["near"] = Engine([stream[0], None])
ask(CHAT, {"model": "near", "messages": hi, "stream": True})
check("a server that breaks off", "near: stopped, the server broke off: " in printed[1], *printed)
del printed[:]
engines["near"], engines["far"] = Engine([], 503), Engine(stream)
ask(CHAT, {"model": "all", "messages": hi, "stream": True})
if len(printed) == 4:
    check("a name for several PCs: who refused, and who answered", "near: refused with HTTP 503" in printed[1] and "far: done: input 1,000" in printed[3] and "chosen from 2" in printed[0], *printed)
else:  # the other one was asked first
    check("a name for several PCs: who answered", len(printed) == 2 and "far: done: input 1,000" in printed[1] and "chosen from 2" in printed[0], *printed)
del printed[:]
ask(CHAT, {"model": "nobody", "messages": hi})
check("a request that no server answers says why", len(printed) == 1 and 'nobody: not answered: "model" must be one of' in printed[0], *printed)

del printed[:]
desk.alive["far"], desk.away["far"] = False, "does not answer (TimeoutError)"
engines["near"] = Engine(stream)
ask(CHAT, {"model": "all", "messages": hi, "stream": True})
check("a PC of a name for several that is not asked: the log says why", "; not asked: far (does not answer (TimeoutError))" in printed[0], *printed)
del printed[:]
desk.alive["near"] = False
told = ask(CHAT, {"model": "all", "messages": hi, "stream": True})
check("... and if none can be asked, for each of them", "near: its engine does not run, far: does not answer" in printed[-1] and b"near: its engine does not run" in told, told, *printed)
desk.alive["near"], desk.alive["far"] = True, True
del desk.away["far"]

# ---- the address that tells it
c = json.loads(ask("/v1/cluster"))
near, far = c["devices"]
check("/v1/cluster: what each server does, its card, its last speeds and its sums", (near["name"], near["here"], near["state"], near["live"]["last"]["write_rate"], near["live"]["last"]["read_rate"]) == ("near", True, "ready", 37.5, 354.4)
      and far["live"]["card"] == "NVIDIA GeForce RTX 3060" and far["live"]["last"]["written"] == 300 and near["sums"]["failed"] >= 1 and far["sums"]["requests"] == 2, c)
check("... without the addresses of the other PCs, or this PC's name where keys are asked for", "192.168" not in json.dumps(c) and c["pc"] is None)
log = json.loads(ask("/v1/cluster?log=0"))["log"]
check("... and the log; whose request it was sees only that person", any(x.endswith("for anna") for x in log["lines"]) and any(x.endswith("for somebody else") for x in log["lines"]) and "ben" not in "".join(log["lines"]), log)
check("... from a line on, and all of it if the number is from before a restart", json.loads(ask("/v1/cluster?log=%d" % log["next"]))["log"]["lines"] == [] and len(json.loads(ask("/v1/cluster?log=9999"))["log"]["lines"]) == log["next"])
check("... not without a key", b"unknown key" in ask("/v1/cluster", key="wrong"))
out, book = io.StringIO(), L.Book()
both = L.Both(out, book)
print("ready   : far on 192.168.7.7:8080, http://laptop.lan:8080/v1 and [fe80::1]:80", file=both)
lines = book.since(0, None)[0]
check("what the pool prints is in it too, the addresses masked", len(lines) == 1 and "192.168.7.7" in out.getvalue() and not any(x in lines[0] for x in ("192.168", "laptop.lan", "fe80")), lines)

# ---- where the time of each PC goes
book = L.Book(say=lambda text, flush=True: None)
clock = L.time.monotonic
L.time.monotonic = lambda: 100.0
one, two = (book.request("near", CHAT, {"stream": True}, 10, "anna") for _ in range(2))
book.began = L.time.time() - 40
L.time.monotonic = lambda: 103.0  # both waited 3 s for a place
one.goes("near"), two.goes("near")
L.time.monotonic = lambda: 104.0
one.add(stream[0]), two.add(stream[0])
check("times: nothing of a PC that had no request, and no phase before the first answer is complete", book.times("far") is None and book.times("near")["longest"] is None and book.times("near")["busy_s"] == 1.0, book.times("near"))
L.time.monotonic = lambda: 113.0
one.done(), two.done("the client left")
got = book.times("near")
check("... of a complete answer: how long it waited, read and wrote, and where most went; one that broke off only counts as busy", got == {"answers": 1, "wait_s": 3.0, "read_s": 1.0,
      "write_s": 9.0, "total_s": 10.0, "busy_s": 10.0, "busy_share": got["busy_share"], "longest": "write"} and 0.2 < got["busy_share"] < 0.3, got)
L.time.monotonic = clock
seen = json.loads(ask("/v1/cluster"))["devices"]
usual = cli_cluster.ask
cli_cluster.ask = lambda url, path: {"devices": seen} if path == "/v1/cluster" else None
shown = cli_cluster.cluster_info({}, [])["devices"]
cli_cluster.ask = usual
check("... in /v1/cluster for each server, and in status", all(d["times"]["answers"] >= 1 for d in seen) and [d["times"] for d in shown] == [d["times"] for d in seen], seen, shown)

# ---- the engines' own logs, as they are shown
line = "[15:45:12] request 7: done: key=anna model=qwen4 prompt=1000 tok (900 cached) -> 300 tok in 8.00 s, decode 37.5 tok/s, prefill 200.0 tok/s, experts 68% on the card, finish=stop"
check("RustingStrata's last line of a request in the same words", cli_logs.told(line) == "[15:45:12] request 7: done: input 1,000 tok (900 cached, 100 read) at 200.0 tok/s | output 300 tok at 37.5 tok/s | first word 0.5 s, 8.5 s in total | "
      "window 1,300 | model qwen4 | key anna | experts 68% on the card | finish stop", cli_logs.told(line))
line = "[strata] request prompt 1000 cached 900 output 300 prompt_read 500 ms total 8500 ms prefill 200.0 tok/s decode 37.5 tok/s"
check("... Strata's", cli_logs.told(line).startswith("[strata] done: input 1,000 tok (900 cached, 100 read) at 200.0 tok/s | output 300 tok at 37.5 tok/s | first word 0.5 s, 8.5 s"), cli_logs.told(line))
check("... every other line stays", cli_logs.told("[15:45:06] decode: 37.5 tok/s, 847 tok") == "[15:45:06] decode: 37.5 tok/s, 847 tok")

# ---- the chats that are answered right now
desk.book.open.clear()
one, two, three = (L.Record(desk.book, n, "near", CHAT, {"model": "qwen4", "stream": s, "messages": hi}, 100, "anna") for n, s in ((11, True), (12, True), (13, False)))
for record in (one, two, three):
    desk.book.begin(record)
    record.goes("near")
clock = L.time.monotonic
for second in range(5):
    L.time.monotonic = lambda: one.start + 1 + second
    one.add(stream[0] * 3)
L.time.monotonic = lambda: one.start + 5
rows = desk.book.chats("near", {"state": "reading", "read": 380, "to_read": 3000, "read_rate": 100.0})
check("each chat that is answered has its own count and speed", [(c["id"], c["state"], c["written"], c["rate"]) for c in rows] == [(11, "writing", 15, 3.0), (12, "reading", 0, None), (13, "working", 0, None)], rows)
check("... how far the engine has read is the one chat's that is reading", rows[1]["read"] == 380 and rows[1]["to_read"] == 3000 and "read" not in rows[0], rows)
check("... without the person or a word of the chat", not any(x in json.dumps(rows) for x in ("anna", "secret", "Hello")), rows)
L.time.monotonic = clock
desk.book.open.clear()
desk.book.begin(three)
engine = {"state": "writing", "ctx": 4096, "chats": 1, "at": 100.0, "written": 20}
desk.book.chats("near", engine)
got = desk.book.chats("near", dict(engine, at=102.0, written=30))[0]
check("an answer in one piece that is the server's only chat has the engine's count and speed", (got["state"], got["written"], got["rate"]) == ("writing", 30, 5.0), got)
got = desk.book.chats("near", {"state": "reading", "ctx": 4096, "chats": 1, "at": 103.0, "read": 5, "to_read": 40})[0]
check("... and how far it has read", (got["state"], got["read"], got["to_read"]) == ("reading", 5, 40), got)
check("... not if the engine answers more chats than the pool gave it", desk.book.chats("near", dict(engine, chats=2))[0]["state"] == "working")
check("... not from what the pool only guesses", desk.book.chats("near", {"state": "writing", "chats": 1, "at": 104.0})[0]["state"] == "working")
far = L.Record(desk.book, 14, "near", CHAT, {"model": "qwen4", "stream": True, "messages": hi}, 100, "anna")
far.goes("near (other PC)")
far.add(stream[0])
check("a streamed answer of the other PC is counted as it comes", (far.now()["state"], far.now()["written"]) == ("writing", 1), far.now())
desk.book.open.clear()
for record in (one, two, three):
    desk.book.begin(record)
check("... and it is in /v1/cluster", [c["id"] for c in json.loads(ask("/v1/cluster"))["devices"][0]["running"]] == [11, 12, 13])
seen, usual = json.loads(ask("/v1/cluster")), cli_cluster.ask
cli_cluster.ask = lambda url, path: seen if path == "/v1/cluster" else None
got = cli_chats.chats_now({}, cli_cluster.cluster_info({}, []))
check("... and reaches status, with the server it is on", [(c["engine"], c["id"], c["state"]) for c in got] == [("near", 11, "writing"), ("near", 12, "reading"), ("near", 13, "working")], got)
cli_cluster.ask = usual
desk.book.open.clear()
check("... gone when it is answered", json.loads(ask("/v1/cluster"))["devices"][0]["running"] == [])

# ---- status: a pool that this tool did not start
with open(os.environ["BUN_ENGINE_POOLS"], "w") as f:
    json.dump({"pools": {"near": {"engine": "rusting", "gpus": [0]}, "far": {"url": "http://192.168.7.7:8080"}, "all": {"among": ["near", "far"]}}}, f)
cards = [{"index": "0", "name": "NVIDIA GeForce RTX 2060"}]
off = cli_cluster.ask = lambda url, path: None
i = cli_cluster.cluster_info({}, cards)
check("nothing answers: off, with the PCs that a start would join", i["state"] == "off" and [(d["name"], d["where"], d["card"]) for d in i["devices"]] == [("near", "this PC", "RTX 2060"), ("far", "other PC", "")], i)
cli_cluster.ask = lambda url, path: dict(c, pc=None) if path == "/v1/cluster" else None
i = cli_cluster.cluster_info({}, cards)
check("a pool that was started elsewhere counts as running", i["state"] == "ready" and not i["ours"] and not i["older"] and [d["card"] for d in i["devices"]] == ["RTX 2060", "RTX 3060"], i)
check("... in words, for the terminal", "ready" in (text := "\n".join(cli_cluster.cluster_words(i))) and "not started with this bun-engine" in text and "RTX 3060" in text, text)
cli_cluster.live_module().of = lambda url: {"state": "idle"}
cli_cluster.ask = lambda url, path: {"status": "ok", "pools": {"near": True, "far": False, "all": True}} if path == "/health" else None
i = cli_cluster.cluster_info({}, cards)
check("... also an earlier version, which only says who answers", i["state"] == "ready" and i["older"] and [(d["name"], d["state"]) for d in i["devices"]] == [("near", "ready"), ("far", "away")], i)
cli_cluster.ask = lambda url, path: {"status": "ok", "model": "qwen4"} if path == "/health" else None
check("... or a single engine at the pool's port", (i := cli_cluster.cluster_info({}, cards))["kind"] == "server" and i["devices"][0]["name"] == "qwen4", i)
cli_cluster.ask = off
i = cli_cluster.cluster_info({"cluster": {"state": "ready", "url": "http://127.0.0.1:8080/v1", "typed": ["--rusting", "me@laptop"], "live": {"state": "idle"}}}, cards)
check("one model on two PCs: one row, because there is one speed", i["kind"] == "split" and i["devices"][0]["where"] == "this PC and me@laptop" and len(i["devices"]) == 1, i)
cli_logs.outside_log = lambda at: (["line %d" % n for n in range(at, 5)], 5, "77")
first, places = cli_logs.gather({}, 2)
check("logs all: the last lines of such a pool, then only what is new", first == [("cluster", "line 3"), ("cluster", "line 4")] and places == {"cluster": (5, "77")} and cli_logs.gather(cli_logs.places_from(cli_logs.places_text(places)), 40)[0] == [], first, places)
cli_logs.outside_log = lambda at: (["new %d" % n for n in range(at, 9)], 9, "78")
check("... and all of it after a restart", len(cli_logs.gather(places, 40)[0]) == 9)

print("%d failed" % failed)
sys.exit(1 if failed else 0)
