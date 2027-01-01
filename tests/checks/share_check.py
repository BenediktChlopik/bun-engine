#!/usr/bin/env python3
"""Check of scripts/servers/share.py and scripts/pool/remote.py without a card or a model: a pool, another PC that lends its card, and somebody who starts a game
there. Both PCs are this one; nvidia-smi and the engines are stand-ins. python3 tests/checks/share_check.py"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = HERE + "/../../scripts"
sys.path.insert(0, SCRIPTS)
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path

if sys.argv[1:2] == ["--smi"]:  # nvidia-smi: the programs on the card are in a file
    d, args = os.environ["FAKE"], sys.argv[2:]
    if args[0] == "pmon":
        print("# gpu         pid   type     sm    mem    enc    dec    jpg    ofa     fb   ccpm    command \n# Idx           #    C/G      %      %      %      %      %      %     MB     MB    name ")
        rows = open(d + "/programs").read().split("\n") if os.path.exists(d + "/programs") else []
        for pid, sm, fb, name in (r.split() for r in rows if r) if any(rows) else [("-", "-", "-", "-")]:
            print("    0 %10s     G %6s      -      -      -      -      - %6s      0    %s" % (pid, sm, fb, name))
    else:
        print({"index,memory.total": "0, 12288", "clocks.sm,clocks.max.sm": "%s, 2100" % (open(d + "/clock").read() if os.path.exists(d + "/clock") else "1900")}[args[-2].split("=")[1]])
    sys.exit()

if sys.argv[1:2] == ["--fake"]:  # an engine: ten words, one every 0.15 s
    where = os.environ.get("WHERE", "?")

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            goes_on = body["messages"][-2:][0]["role"] == "assistant" and "cut off" in body["messages"][-1]["content"]
            words = ["%s%d " % (where, i) for i in range(int(body["messages"][-2]["content"].split()[-1][-1]) + 1 if goes_on else 0, 10)]
            self.send_response(200)
            self.end_headers()
            if not body.get("stream"):
                time.sleep(.15 * len(words))
                return self.wfile.write(json.dumps({"choices": [{"message": {"content": "".join(words)}}]}).encode())
            for w in words:
                self.wfile.write(b"data: %s\n\n" % json.dumps({"choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}]}).encode())
                self.wfile.flush()
                # the other PC writes slower from its 4th word on: a game started then has to be seen (share.py looks once a second) before the answer ends
                time.sleep(.6 if where == "far" and int(w[3:]) >= 3 else .15)
            self.wfile.write(b"data: [DONE]\n\n")

    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Fake).serve_forever()

import remote  # noqa: E402
import share   # noqa: E402
import users   # noqa: E402

failed = 0


def check(name, ok, why=""):
    global failed
    failed += not ok
    print("%s  %s" % ("ok  " if ok else "FAIL", name) + ("" if ok else "\n" + str(why)[-3000:]), flush=True)


# what a cut answer becomes
h = remote.Heard("/v1/chat/completions")
ask = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 100}
h.add(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n')
h.add(b'data: {"choices":[{"delta":{"reasoning_content":"hm"}}]}\n')
check("thoughts alone: the request is made again, or goes on inside the thoughts", h.rest(ask) == ask and h.rest(ask).own(remote.ANSWER) is None
      and h.rest(ask).own(remote.THINKING)["messages"][1:] == [{"role": "assistant", "content": "", "reasoning_content": "hm"}])
h.add(b'data: {"choices":[{"delta":{"content":"Hello wor"}}]}\n')
rest = h.rest(ask)
check("text: it is continued, with what was said and fewer tokens", rest["messages"][1:] == [{"role": "assistant", "content": "Hello wor"}, {"role": "user", "content": remote.GO_ON}]
      and rest["max_tokens"] == 98 and len(ask["messages"]) == 1 and not h.done)
hard = h.rest(dict(ask, reasoning_effort="high"))
check("... with the thinking switches as they were, which begin the prompt, and the thinking closed at once", "chat_template_kwargs" not in rest
      and hard["reasoning_effort"] == "high" and "chat_template_kwargs" not in hard and hard["thinking_budget"] == hard["reasoning_budget_tokens"] == 1, hard)
own = rest.own(remote.ANSWER)
check("an engine that goes on in a reply gets it unfinished, with its thoughts and the same thinking switch", own["messages"][1:] == [{"role": "assistant",
      "content": "Hello wor", "reasoning_content": "hm"}] and own["continue_final_message"] is True and own["add_generation_prompt"] is False
      and own["max_tokens"] == 98 and "chat_template_kwargs" not in own and not rest.own(None), own)
again = remote.Heard("/v1/chat/completions", rest)
again.add(b'data: {"choices":[{"delta":{"content":"ld"}}]}\n')
check("broken a second time: one unfinished reply with both parts, the limit counted from the start", again.rest(rest).own(remote.ANSWER)["messages"][1:]
      == [{"role": "assistant", "content": "Hello world", "reasoning_content": "hm"}] and again.rest(rest)["max_tokens"] == 97 and again.steps == 1
      and len(again.rest(rest)["messages"]) == 3, again.rest(rest))
begun = remote.Heard("/v1/chat/completions")
begun.add(b'data: {"choices":[{"delta":{"content":" two\\n"}}]}\n')
start = {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "one"}]}
check("a reply that the program began stays one message; RustingStrata is not asked to go on behind a blank end, nor anybody where a call is forced",
      begun.rest(start).own(remote.THINKING)["messages"][1:] == [{"role": "assistant", "content": "one two\n"}] and begun.rest(start).own(remote.ANSWER) is None
      and begun.rest(dict(start, tool_choice="required")).own(remote.THINKING) is None)
check("which engine goes on where", [remote.goes_on({"engine": e, "cmd": c}) for e, c in (("rusting", ["run"]), ("rusting", ["cluster", "--rusting"]), ("rusting", ["--muse"]),
      ("strata", []), ("cluster", []), ("muse", []), ("muse", ["--strata"]), ("ternary", []), ("fpga", []))]
      == ["answer", "answer", None, "thinking", "thinking", "thinking", None, "thinking", None])
check("JSON that has to keep a form is not continued", h.rest(dict(ask, response_format={"type": "json_object"})) is None)
h.add(b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}\n')
check("nor is the call of a tool", h.rest(ask) is None)
chat = [{"role": "user", "content": "long " * 30000}]
r = remote.Remote.__new__(remote.Remote)
r.state, r.slots, r.running, r.kept, r.lock = "ready", 1, 0, 0, remote.threading.Lock()
r.there, r.here = remote.collections.deque(maxlen=4), remote.collections.deque([remote.parts({"messages": chat})], maxlen=4)
went = [r.first({"messages": chat + [{"role": "user", "content": str(i)}]}, 0) for i in range(12)]
check("a long chat that this PC has read stays here for some answers, then moves for good; a short one goes there at once",
      went.index(True) in range(4, 11) and all(went[went.index(True):]) and r.first({"messages": [{"role": "user", "content": "hi"}]}, 0), went)
r.running = 1
check("two at once: the second one is answered here", not r.first({"messages": [{"role": "user", "content": "b"}]}, 0) and r.why == "it has enough to do, and this PC has less"
      and r.first({"messages": [{"role": "user", "content": "c"}]}, None) and not r.why)
r.state = "busy"
check("... and the pool's log is told why a request stayed here", not r.first({"messages": [{"role": "user", "content": "d"}]}, 0) and r.why == "its card is needed there", r.why)

with tempfile.TemporaryDirectory() as d:
    with open(d + "/nvidia-smi", "w") as f:
        f.write('#!/bin/sh\nexec "%s" "%s" --smi "$@"\n' % (sys.executable, os.path.abspath(__file__)))
    os.chmod(d + "/nvidia-smi", 0o755)
    base = dict(os.environ, PATH=d + ":" + os.environ["PATH"], FAKE=d, SHARE_DIR=d + "/share", REMOTE_KEYS=d + "/remote-keys.json", Q4_HOST="127.0.0.1",
                POOLS_LAUNCH="%s %s --fake" % (sys.executable, os.path.abspath(__file__)), PYTHONUNBUFFERED="1")
    remote.KEYS = d + "/remote-keys.json"
    there, door = users.free_port(), users.free_port()
    url = "http://127.0.0.1:%d" % there
    with open(d + "/keys", "w") as f:
        f.write("main-pc secret\n")
    with open(d + "/pools.json", "w") as f:
        json.dump({"port": door, "pools": {"qwen": {"engine": "rusting", "gpus": [0], "args": ["--mtp", "1"], "remote": url}}}, f)
    remote.save_key(url, "secret")
    logs = {n: open(d + "/%s.log" % n, "w+") for n in ("share", "pool")}

    def start(name, *cmd, **env):
        return subprocess.Popen([sys.executable, *cmd], env=dict(base, **env), stdout=logs[name], stderr=logs[name])

    def text(name):
        with open(d + "/%s.log" % name) as f:
            return f.read()

    def until(what, seconds=15):
        end = time.time() + seconds
        while time.time() < end:
            if what():
                return True
            time.sleep(.05)
        return False

    def programs(*rows):
        with open(d + "/programs.new", "w") as f:
            f.write("\n".join("%d %d %d %s" % r for r in rows))
        os.replace(d + "/programs.new", d + "/programs")

    def say(during=lambda n: None, stream=True):
        """asks the pool; during(n) runs after the nth word"""
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % door, json.dumps({"model": "qwen", "stream": stream, "messages": [{"role": "user", "content": "hi"}]}).encode())
        with urllib.request.urlopen(req, timeout=60) as r:
            if not stream:
                return json.load(r)["choices"][0]["message"]["content"].split()
            got = []
            for line in r:
                if line.startswith(b"data: {"):
                    got += json.loads(line[6:])["choices"][0]["delta"]["content"].split()
                    during(len(got))
            return got

    engines = lambda: len(subprocess.run(["pgrep", "-f", "%s --fake" % os.path.abspath(__file__)], capture_output=True, text=True).stdout.split())  # ours, not those of a run beside this one
    card = lambda: (share_state() or {}).get("card")

    def share_state():
        try:
            with open(d + "/share/state.json") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    # the desktop on an idling card, and a browser with much memory: no games
    with open(d + "/clock", "w") as f:
        f.write("210")
    programs((os.getpid(), 40, 900, "firefox-bin"), (1, 60, 2500, "Hyprland"))
    lend = start("share", SCRIPTS + "/servers/share.py", "run", "--engine", "rusting", "--port", str(there), "--after", "0.02", "--grace", "0", "--every", "0.3", WHERE="far", USERS_FILE=d + "/keys")
    pool = start("pool", SCRIPTS + "/pool/pools.py", "up", d + "/pools.json", WHERE="near", USERS_FILE=d + "/none")
    steam = None
    try:
        check("a desktop does not count as a game: the model is loaded", until(lambda: card() == "ready"), text("share"))
        check("without the key nobody gets in", remote.ask(url, "/v1/models")[0] == 401)
        until(lambda: "requests go there" in text("pool") and "ready   : qwen" in text("pool"))
        check("the free card answers first", say() == ["far%d" % i for i in range(10)], text("pool"))

        def play(n):
            global steam
            if n == 4:
                steam = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "SteamLaunch", "AppId=42"])
        began = time.time()
        got = say(play)
        check("a game starts in the middle of an answer: it goes on here, no word lost or said twice", [w[-1] for w in got] == list("0123456789") and got[0] == "far0" and got[-1] == "near9", got)
        until(lambda: card() == "busy")
        log = text("share")
        check("the engine is gone, and the log says for what", card() == "busy" and "Steam game (AppId=42)" in log and engines() == 1, log)
        check("... meanwhile this PC answers", say()[0] == "near0")
        steam.kill()
        steam.wait()
        check("the game ends: the model comes back, and requests go there again", until(lambda: card() == "ready") and until(lambda: say()[0] == "far0"), text("share"))

        with open(d + "/clock", "w") as f:
            f.write("1900")
        programs((os.getppid(), 70, 700, "blender"))
        check("another program that computes frees the card too, here for an answer in one piece", say(stream=False)[0][:4] in ("near", "far0") and until(lambda: card() == "busy")
              and "blender" in text("share") and say(stream=False)[0] == "near0", text("share"))
        programs()
        until(lambda: card() == "ready")
        store = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "kv_store.py"])
        programs((store.pid, 0, 9000, "python3"))
        time.sleep(1.5)
        share.DIR = d + "/share"
        check("the card memory of kv_store.py is no other program, and a \"share\" with its model claims the card from it", card() == "ready" and share.claimed() == "\"share\"", text("share"))
        store.kill()
        store.wait()
        programs()
        asked = subprocess.run([sys.executable, SCRIPTS + "/servers/share.py", "play", sys.executable, "-c", "import json; print(json.load(open(%r))['card'])" % (d + "/share/state.json")], env=base, capture_output=True, text=True)
        check("\"share play\": the card is free before the game starts", asked.stdout.strip() == "busy", asked.stdout + asked.stderr + text("share"))
        until(lambda: card() == "ready")
        subprocess.run([sys.executable, SCRIPTS + "/servers/share.py", "pause"], env=base, stdout=subprocess.DEVNULL)
        paused = until(lambda: card() == "busy")
        subprocess.run([sys.executable, SCRIPTS + "/servers/share.py", "resume"], env=base, stdout=subprocess.DEVNULL)
        check("pause and resume by hand", paused and until(lambda: card() == "ready"), text("share"))
        until(lambda: say()[0] == "far0")
        got = say(lambda n: n == 4 and lend.kill())
        check("the other PC is switched off in the middle of an answer: it goes on here", [w[-1] for w in got] == list("0123456789") and got[-1] == "near9", got)
        check("... and no engine is left behind on its card", until(lambda: engines() == 1), engines())
    finally:
        for p in (steam, lend):
            if p and p.poll() is None:
                p.terminate()
        pool.send_signal(signal.SIGINT)
        pool.wait(30)
        subprocess.run(["pkill", "-f", "%s --fake" % os.path.abspath(__file__)])

print("%d failed" % failed)
sys.exit(1 if failed else 0)
