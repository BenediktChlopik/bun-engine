#!/usr/bin/env python3
"""Check of FreeLLM (#144, scripts/tools/freellm.py): off until switched on, what is refused, where keys go and where not, several keys of a provider
and what happens when one of them fails, that only this PC reaches the internet names of the cluster, and the web page's /api/freellm. The providers are a stand-in on this PC, and nothing of yours is read or written: own
folders, ports and made-up keys. The part with the real proxy runs if it is built ("bun-engine freellm build"); else it is skipped and says so."""
import http.client
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = ROOT + "/bin/bun-engine"
TMP = tempfile.mkdtemp(prefix="freellm-check-")
os.environ.update(HOME=TMP, BUN_ENGINE_FREELLM=TMP + "/freellm", BUN_ENGINE_STATE=TMP + "/cli", BUN_ENGINE_POOLS=TMP + "/pools.json",
                  USERS_FILE=TMP + "/users.txt", BUN_ENGINE_SYNC="0", BUN_ENGINE_AUTOUPDATE="0", PYTHONDONTWRITEBYTECODE="1", Q4_HOST="127.0.0.1",
                  no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401

import freellm  # noqa: E402
import pools_agents  # noqa: E402
import pools_plan  # noqa: E402
import pools_server  # noqa: E402
import web  # noqa: E402

KEY = {"groq": "gsk_check_0000000000001", "llm7": "llm7_check_000000000002", "openrouter": "sk-or-check-00000000003"}
SECOND = "gsk_check_second_key_00004"  # a further key of groq, saved with a label
THIRD = "gsk_check_third_key_000005"
STRAY = "gsk_check_from_a_file_00006"  # in a .env file and the shell: never saved here, so never used
MORE = {"groq": [SECOND, THIRD]}  # what the stand-in takes beside KEY
refused = {}  # key: the status that the stand-in answers to it
PROMPT = "a-sentence-that-no-log-may-hold"
bad = 0
seen = []  # (provider, path, key, model asked)
mood = {"groq": 200, "sleep": 0.0, "now": 0, "most": 0}
LOCK = threading.Lock()


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[-900:]))


class Providers(http.server.BaseHTTPRequestHandler):
    """/NAME/v1/... stands for the provider NAME"""

    def log_message(self, *a):
        pass

    def reply(self, code, value, more=()):
        data = json.dumps(value).encode()
        self.send_response(code)
        for name, text in [("Content-Type", "application/json"), ("Content-Length", str(len(data))), *more]:
            self.send_header(name, text)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        name, key = self.path.split("/")[1], (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        seen.append((name, self.path, key, None))
        self.reply(200 if key in [KEY.get(name)] + MORE.get(name, []) and key not in refused else 401, {"data": []})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name, key = self.path.split("/")[1], (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        with LOCK:
            seen.append((name, self.path, key, body.get("model")))
            mood["now"] += 1
            mood["most"] = max(mood["most"], mood["now"])
        time.sleep(mood["sleep"])
        with LOCK:
            mood["now"] -= 1
        if mood.get(name, 200) != 200 or key in refused:  # a provider that repeats the key in what it says against it
            return self.reply(refused.get(key) or mood[name], {"error": {"message": "no, and your key was %s" % key}})
        self.reply(200, {"id": "x", "object": "chat.completion", "model": body.get("model"), "choices": [{"index": 0, "message": {"role": "assistant", "content": "from " + name},
                         "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})


class Proxy(http.server.BaseHTTPRequestHandler):
    """stands for the proxy, or for a model of this PC, behind the cluster's address"""

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.append((self.server.name, self.path, self.headers.get("Authorization"), body.get("model")))
        data = json.dumps({"choices": [{"message": {"content": self.server.name}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}).encode()
        self.send_response(200)
        for name, text in (("Content-Type", "application/json"), ("X-Used-Provider", "groq"), ("X-Used-Model", "some-model"), ("X-Used-Key-Slot", "2"),
                           ("Content-Length", str(len(data)))):
            self.send_header(name, text)
        self.end_headers()
        self.wfile.write(data)


def serve(handler, name=""):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.name = name
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ask(port, path="/v1/chat/completions", body=None, headers=None, timeout=60):
    """(status, what came back, headers)"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), dict({"Content-Type": "application/json"}, **(headers or {})))
        r = c.getresponse()
        data = r.read()
        try:
            return r.status, json.loads(data), r.headers
        except ValueError:
            return r.status, data.decode(errors="replace"), r.headers
    finally:
        c.close()


def tool(*args, text=None, command=None):
    r = subprocess.run((command or [sys.executable, TOOL]) + list(args), capture_output=True, text=True, timeout=120,
                       **({"input": text} if text is not None else {"stdin": subprocess.DEVNULL}))
    return r.returncode, r.stdout + r.stderr


def overview():
    code, out = tool("freellm", "--json")
    return json.loads(out) if not code else {"failed": out}


def store_and_commands():
    got = overview()
    check("at first every provider is off and without a key, and nothing runs", [p for p in got["providers"] if p["on"] or p["key"]] == [] and got["server"]["state"] == "off"
          and got["cluster"] is None and not os.path.exists(TMP + "/freellm/settings.json"), got)
    code, out = tool("freellm", "key", "groq", KEY["groq"])
    check("a key on the command line is refused and not repeated", code and KEY["groq"] not in out and not freellm.key("groq"), out)
    code, out = tool("freellm", "key", KEY["groq"])
    code2, out2 = tool("freellm", KEY["groq"])
    check("... also in the place of the provider or of the command", code and code2 and KEY["groq"] not in out + out2, out + out2)
    code, out = tool("freellm", "key", "groq", text="two words\n")
    check("what cannot be a key is not saved", code and not freellm.key("groq"), out)
    code, out = tool("freellm", "key", "groq", text=KEY["groq"] + "\n")
    file = TMP + "/freellm/keys/groq.json"
    check("a key from a pipe is saved for its owner only, and not shown", not code and KEY["groq"] not in out and freellm.key("groq") == KEY["groq"]
          and os.stat(file).st_mode & 0o777 == 0o600 and os.stat(TMP + "/freellm").st_mode & 0o777 == 0o700 and os.listdir(TMP + "/freellm/keys") == ["groq.json"], out)
    several_keys()
    check("a key alone switches nothing on", freellm.ready() == [] and not freellm.check("groq")[0])
    code, out = tool("freellm", "run", "--port", str(free_port()))
    check("without a provider switched on the proxy is not started", code and "switched on" in out, out)
    code, out = tool("freellm", "cluster")
    check("... and not put into the cluster", code and not os.path.exists(TMP + "/pools.json"), out)
    code, out = tool("freellm", "on", "groq")
    check("switching on says where prompts and code go", not code and "api.groq.com" in out and "code" in out and freellm.ready() == ["groq"], out)
    tool("freellm", "off", "groq")
    check("... and off again", freellm.ready() == [] and freellm.consented() == {})
    shutil.rmtree(TMP + "/freellm")


def several_keys():
    """one key is there, as "key 1": further ones with labels, by the command"""
    code, out = tool("freellm", "key", "groq", "--label", "work", text=SECOND + "\n")
    check("a second key with a label: saved, said that limits hold per account, no key shown", not code and freellm.labels("groq") == ["key 1", "work"]
          and "per account" in out and not [k for k in (KEY["groq"], SECOND) if k in out] and os.stat(TMP + "/freellm/keys/groq.json").st_mode & 0o777 == 0o600, out)
    code, out = tool("freellm", "key", "groq", "--label", "again", text=SECOND + "\n")
    check("the same key twice is refused", code and freellm.labels("groq") == ["key 1", "work"] and SECOND not in out, out)
    code, out = tool("freellm", "key", "groq", "--label", THIRD, text=THIRD + "\n")
    code2, out2 = tool("freellm", "key", "groq", "--label", "x", THIRD)
    check("a key in the place of the label, or behind it, is refused and not repeated", code and code2 and THIRD not in out + out2 and len(freellm.keys("groq")) == 2, out + out2)
    tool("freellm", "key", "groq", "--label=work", text=THIRD + "\n")
    check("a label that is there gets the new key", [k["key"] for k in freellm.keys("groq")] == [KEY["groq"], THIRD])
    shown = json.dumps(overview())
    check("status names labels and how many, never a key", [p["saved"] for p in json.loads(shown)["providers"] if p["id"] == "groq"] == [[{"label": "key 1", "checked": None},
          {"label": "work", "checked": None}]] and not [k for k in (KEY["groq"], SECOND, THIRD) if k in shown + tool("freellm")[1]], shown)
    code, out = tool("freellm", "key", "groq", "--remove")
    check("remove with several keys wants to know which one", code and len(freellm.keys("groq")) == 2, out)
    code, out = tool("freellm", "key", "groq", "--remove", "--label", "work")
    check("... and takes that one alone", not code and freellm.labels("groq") == ["key 1"] and freellm.key("groq") == KEY["groq"], out)
    for n in range(2, freellm.MOST + 1):
        freellm.save_key("groq", "gsk_check_many_keys_%06d" % n)
    code, out = tool("freellm", "key", "groq", text="gsk_check_one_too_many_0001\n")
    check("no more keys than the proxy takes (%d)" % freellm.MOST, code and len(freellm.keys("groq")) == freellm.MOST, out)
    for label in freellm.labels("groq")[1:]:
        freellm.remove_key("groq", label)


def wrong(cfg, how):
    try:
        how(cfg)
    except SystemExit as e:
        return str(e)
    except pools_agents.Wrong as e:
        return str(e)
    return ""


def pool_file():
    entry = {"url": "http://127.0.0.1:1", "external": "freellm", "model": "auto", "chats": 4}
    check("the cluster's entry is understood", isinstance(pools_plan.servers_of({"pools": {"freellm": entry}})["freellm"], pools_plan.External))
    for what, bad_entry in (("an address that is not this PC", dict(entry, url="http://192.168.1.2:8095")), ("a key in the file", dict(entry, key="k")),
                            ("another name than freellm", dict(entry, external="x")), ("more chats at once than 8", dict(entry, chats=500)),
                            ("chats that are no number", dict(entry, chats="4")), ("no chat at all", dict(entry, chats=0))):
        check("... refused: " + what, wrong({"pools": {"freellm": bad_entry}}, pools_plan.servers_of))
    cfg = {"pools": {"freellm": entry, "here": {"url": "http://127.0.0.1:2"}, "both": {"among": ["here", "freellm"]}}}
    check("... no name for several models can stand for it", "internet" in wrong(cfg, pools_plan.groups_of))
    agents = {"pools": {"freellm": entry}, "agents": {"a": {"model": "freellm", "user": "me", "usual": True}}}
    check("... and no agent takes it for what is asked without a name", "internet" in wrong(agents, pools_agents.check))


def gate(people, open_door):
    """the cluster's address with a model of this PC and FreeLLM behind it, both stand-ins"""
    here, out = serve(Proxy, "here"), serve(Proxy, "freellm")
    ports = {"freellm": pools_plan.External((False, "127.0.0.1", out.server_port, "tok-of-the-proxy", "auto"), people),
             "here": (False, "127.0.0.1", here.server_port, "", "")}
    door = pools_server.Server(("127.0.0.1", 0), type("G", (pools_server.Handler,), {"desk": pools_server.Desk(ports, {n: True for n in ports}, set(), None, None, set(), None, None, None),
                                                                                   "open_door": open_door, "only": None, "about": staticmethod(dict)}))
    door.RequestHandlerClass.desk.book.say = lambda *a, **k: lines.append(" ".join(map(str, a)))
    threading.Thread(target=door.serve_forever, daemon=True).start()
    return door.server_address[1]


lines = []  # of the cluster's log


def only_this_pc():
    port = gate((), True)
    chat = {"messages": [{"role": "user", "content": PROMPT}]}
    seen.clear()
    got = ask(port, body=chat)
    check("a request that names no model stays on this PC", got[0] == 200 and got[1]["choices"][0]["message"]["content"] == "here" and [s[0] for s in seen] == ["here"], got)
    listed = ask(port, "/v1/models")[1]["data"]
    check("/v1/models lists it last, and says that it is external", [(m["id"], m["kind"], m.get("external")) for m in listed] == [("here", "remote", None), ("freellm", "external", True)], listed)
    seen.clear()
    got = ask(port, body=dict(chat, model="freellm"))
    check("by its name: the proxy gets its token and \"auto\"", got[0] == 200 and seen == [("freellm", "/v1/chat/completions", "Bearer tok-of-the-proxy", "auto")], (got, seen))
    seen.clear()
    ask(port, body=dict(chat, model="freellm:coding"))
    check("\"freellm:coding\" asks for the proxy's way of choosing", seen and seen[0][3] == "coding", seen)
    rows = freellm.usage()["today"]
    check("counted for provider, model and who asked, with the tokens", rows and rows[0] == {"provider": "groq", "model": "some-model", "agent": "-", "key": "-", "requests": 2,
                                                                                      "counted": 2, "read": 10, "written": 4}, rows)
    os.makedirs(TMP + "/freellm/run")
    with open(TMP + "/freellm/run/slots.json", "w") as f:  # as the start of the proxy writes it
        json.dump({"groq": ["key 1", "work"]}, f)
    ask(port, body=dict(chat, model="freellm"))
    check("... and for the key that the proxy names by its number, under its label", [r["requests"] for r in freellm.usage()["today"] if r["key"] == "work"] == [1], freellm.usage())
    shutil.rmtree(TMP + "/freellm/run")
    check("the log says external and which model, and holds no text of the chat", any("from the internet: groq some-model" in x for x in lines) and not any(PROMPT in x for x in lines), lines)
    seen.clear()
    for what, headers in (("a request that a server of ours forwards for another PC", {"X-Forwarded-For": "192.168.1.9"}), ("a web page of another site", {"Origin": "http://example.org"})):
        got = ask(port, body=dict(chat, model="freellm"), headers=headers)
        check("refused, and nothing leaves: " + what, got[0] == 403 and seen == [], (got, seen))
    with open(TMP + "/users.txt", "w") as f:
        f.write("me key-of-me\nanna key-of-anna\n")
    port = gate(("me",), False)
    seen.clear()
    got = ask(port, body=dict(chat, model="freellm"), headers={"Authorization": "Bearer key-of-anna"})
    listed = [m["id"] for m in ask(port, "/v1/models", headers={"Authorization": "Bearer key-of-anna"})[1]["data"]]
    check("with keys: somebody else can neither ask it nor see it", got[0] == 403 and seen == [] and listed == ["here"], (got, listed))
    got = ask(port, body=dict(chat, model="freellm"), headers={"Authorization": "Bearer key-of-me"})
    check("... and the one named can", got[0] == 200 and [s[0] for s in seen] == ["freellm"], got)
    os.remove(TMP + "/users.txt")


def wrapper(providers):
    """bun-engine with the providers at the stand-in: the addresses cannot be set from outside, so a program of this check does it"""
    file = TMP + "/wrapper.py"
    with open(file, "w") as f:
        f.write("import sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, %r)\nimport script_folders, freellm, cli_main\n"
                "for name, p in freellm.PROVIDERS.items():\n    p['url'] = %r + '/' + name + '/v1'\n"
                "cli_main.main(sys.argv[1:])\n" % (ROOT + "/scripts", providers))
    os.environ["BUN_ENGINE_LAUNCH"] = "%s %s" % (sys.executable, file)
    return [sys.executable, file]


def environment_of_proxy():
    """{variable: value} of the running proxy that this check started, or None"""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.readlink("/proc/%s/exe" % pid) != freellm.PROGRAM:
                continue
            with open("/proc/%s/environ" % pid, "rb") as f:
                env = dict(x.split("=", 1) for x in f.read().decode(errors="replace").split("\0") if "=" in x)
        except OSError:
            continue
        if env.get("HOME", "").startswith(TMP):
            return env
    return None


def read(file):
    try:
        with open(file, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def real_proxy(run, port):
    chat = {"model": "auto", "messages": [{"role": "user", "content": PROMPT}]}
    key = {"Authorization": "Bearer " + freellm.token()}
    check("the proxy's /health is open and says nothing else", ask(port, "/health")[:2] == (200, {"status": "ok"}))
    check("... everything else needs the token", ask(port, "/v1/models")[0] == 401 and ask(port, body=chat)[0] == 401 and ask(port, "/v1/models", headers=key)[0] == 200)
    listening = [x.split()[1] for x in read("/proc/net/tcp").split("\n")[1:] if x.split()[3:4] == ["0A"] and int(x.split()[1].split(":")[1], 16) == port]
    check("it listens on 127.0.0.1 only", listening == ["0100007F:%04X" % port] and ":%04X " % port not in read("/proc/net/tcp6"), listening)
    env = environment_of_proxy()
    check("its environment: its own home, the keys of what is on as upstream numbers them, nothing else of the shell", env is not None
          and [env.get(n) for n in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3", "GROQ_API_KEY_4")] == [KEY["groq"], SECOND, THIRD, None]
          and not {"HF_TOKEN", "LLM7_API_KEY_2", "OPENROUTER_API_KEY", "MY_SECRET"} & set(env) and env["HOME"] == TMP + "/freellm/run/home", sorted(env or ()))
    check("a .env file beside its configuration is gone before it starts", not os.path.exists(TMP + "/freellm/run/.env"))
    seen.clear()
    got = ask(port, body=chat, headers=key)
    check("a chat is answered by a provider that is on, and the answer names it", got[0] == 200 and got[2].get("X-Used-Provider") in ("groq", "llm7"), got)
    one_key_fails(port, key)
    mood.update(groq=429, llm7=429)
    seen.clear()
    ask(port, body=chat, headers=key)
    used = {(s[0], s[2]) for s in seen}
    check("over the limit: only keys that were saved here, none from a .env file or the shell", used and used <= {("groq", KEY["groq"]), ("groq", SECOND), ("groq", THIRD),
                                                                                                           ("llm7", KEY["llm7"])}, used)
    mood.update(groq=500, llm7=500)
    for _ in range(3):
        ask(port, body=chat, headers=key)
    mood.update(groq=200, llm7=200)
    check("a provider that is off gets nothing, although a key is saved", not [s for s in seen if s[0] not in ("groq", "llm7")], seen)


def one_key_fails(port, key):
    """groq has three keys: the first is refused (401), then the second is over its limit (429) as well. llm7 stands aside meanwhile"""
    direct = {"model": "groq/" + next(e["model_id"] for e in json.loads(read(TMP + "/freellm/run/catalog.json"))["entries"] if e["provider_id"] == "groq"),
              "messages": [{"role": "user", "content": PROMPT}]}
    seen.clear()
    got = ask(port, body=direct, headers=key)
    check("several keys: the first one answers, and the answer names its number, not the key", got[0] == 200 and got[2].get("X-Used-Provider") == "groq"
          and got[2].get("X-Used-Key-Slot") == "1" and [s[2] for s in seen] == [KEY["groq"]], (got, seen))
    refused[KEY["groq"]] = 401
    seen.clear()
    got = ask(port, body=direct, headers=key)
    check("the first key is refused (401): the next one answers the same request", got[0] == 200 and got[2].get("X-Used-Key-Slot") == "2"
          and [s[2] for s in seen] == [KEY["groq"], SECOND], (got, seen))
    refused[SECOND] = 429
    seen.clear()
    got = ask(port, body=direct, headers=key)
    check("... the second one over its limit (429) as well: the third, and the refused one is left alone", got[0] == 200 and got[2].get("X-Used-Key-Slot") == "3"
          and [s[2] for s in seen] == [SECOND, THIRD], (got, seen))
    shown = json.dumps([got[1], dict(got[2])])
    check("no key in an answer or its headers", not [k for k in (KEY["groq"], SECOND, THIRD, STRAY, freellm.token()) if k in shown], shown)
    refused.clear()


def restarted(run, port):
    """the providers' resting times end with the server: a fresh one for the next step"""
    tool("stop", "freellm", command=run)
    code, out = tool("start", "freellm", "--port", str(port), command=run)
    check("started again", not code, out)


def through_the_cluster(run):
    pool = free_port()
    with open(TMP + "/pools.json", "w") as f:
        json.dump({"port": pool, "pools": {}}, f)
    code, out = tool("freellm", "cluster", "--chats", "4", command=run)
    check("put into the cluster", not code and json.loads(read(TMP + "/pools.json"))["pools"]["freellm"]["chats"] == 4, out)
    code, out = tool("start", "pool", command=run)
    check("the cluster starts", not code, out + read(TMP + "/cli/pool.log"))
    end = time.time() + 30
    while ask(pool, "/health")[1].get("pools", {}).get("freellm") is not True and time.time() < end:
        time.sleep(0.5)
    mood.update(sleep=1.5, most=0)
    got = []
    threads = [threading.Thread(target=lambda: got.append(ask(pool, body={"model": "freellm", "messages": [{"role": "user", "content": PROMPT}]})[0])) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    mood["sleep"] = 0.0
    check("four chats at once, through the cluster's address", got == [200] * 4 and mood["most"] == 4, (got, mood))
    rows = freellm.usage()["today"]
    check("... each counted with its provider and the label of its key", sum(r["requests"] for r in rows if r["provider"] in ("groq", "llm7")) >= 4
          and not [r for r in rows if r["model"] != "some-model" and r["key"] not in ("key 1", "work", "third")], rows)  # some-model: of the stand-in above
    tool("stop", "pool", command=run)


def with_the_proxy():
    if freellm.built() != "ok":
        return print("skip the real proxy: it is not built here (bin/bun-engine freellm build, needs Go)")
    providers = serve(Providers)
    for name in set(KEY) - {"groq", "llm7", "openrouter"}:
        del KEY[name]
    run = wrapper("http://127.0.0.1:%d" % providers.server_port)
    os.environ.update(HF_TOKEN="hf_of_the_shell", GROQ_API_KEY_4=STRAY, LLM7_API_KEY_2=STRAY, OPENROUTER_API_KEY="of-the-shell", MY_SECRET="x")
    for name in ("groq", "llm7", "openrouter"):
        tool("freellm", "key", name, text=KEY[name], command=run)
    for label, secret in (("work", SECOND), ("third", THIRD)):
        tool("freellm", "key", "groq", "--label", label, text=secret, command=run)
    for name in ("groq", "llm7"):
        tool("freellm", "on", name, command=run)
    os.makedirs(TMP + "/freellm/run", mode=0o700)
    with open(TMP + "/freellm/run/.env", "w") as f:
        f.write("GROQ_API_KEY_4=%s\nLLM7_API_KEY_2=%s\nOPENROUTER_API_KEY=%s\n" % (STRAY, STRAY, KEY["openrouter"]))
    port = free_port()
    try:
        code, out = tool("start", "freellm", "--port", str(port), command=run)
        check("start freellm", not code, out + read(TMP + "/cli/freellm.log"))
        if code:
            return
        real_proxy(run, port)
        log = read(TMP + "/cli/freellm.log")
        check("the log names what failed, and holds no key, no token and no prompt", "fallback" in log and "***" in log and "key slot 1" in log and not [x for x in [*KEY.values(), SECOND, THIRD, STRAY, freellm.token(), PROMPT] if x in log], log)
        words = overview()["providers"]
        check("status shows the last failure without the provider's own words", any(p["last"] for p in words) and "your key" not in json.dumps(words), words)
        restarted(run, port)
        through_the_cluster(run)
        logs = read(TMP + "/cli/pool.log") + read(TMP + "/cli/pool.json") + read(TMP + "/cli/freellm.json") + read(TMP + "/pools.json")
        check("no key in the cluster's log, the states or the pool file, no prompt in the log", not [x for x in [*KEY.values(), SECOND, THIRD, STRAY, freellm.token(), PROMPT] if x in logs], logs)
        seen.clear()
        code, out = tool("freellm", "check", "groq", command=run)
        check("check: asks the provider for its models with each key, and says which label", not code and [s[2] for s in seen] == [KEY["groq"], SECOND, THIRD]
              and {s[1] for s in seen} == {"/groq/v1/models"} and 'key "work"' in out and not [k for k in (KEY["groq"], SECOND, THIRD) if k in out], (out, seen))
        refused[SECOND] = 401
        code, out = tool("freellm", "check", "groq", "--label", "work", command=run)
        state = {k["label"]: k["checked"] and k["checked"]["ok"] for p in overview()["providers"] if p["id"] == "groq" for k in p["saved"]}
        check("... a refused one is told and kept as the state of that key", code and "refused" in out and state == {"key 1": True, "work": False, "third": True}, (out, state))
        refused.clear()
        code, out = tool("freellm", "off", "groq", command=run)
        time.sleep(2)
        env = environment_of_proxy()
        check("off while it runs: started anew without that provider", env is not None and "GROQ_API_KEY" not in env and "LLM7_API_KEY" in env, out)
        code, out = tool("freellm", "off", "llm7", command=run)
        check("the last one off: it stays stopped", "stays stopped" in out and environment_of_proxy() is None, out)
    finally:
        tool("stop", "pool", command=run)
        tool("stop", "freellm", command=run)
        os.environ.pop("BUN_ENGINE_LAUNCH", None)


def web_keys(port, key):
    """the field for a key in the tab, for every provider: save, check, remove. The providers are the stand-in, also when checked"""
    providers, plain, run, calls = serve(Providers), web.cli, web.CLI, []
    web.CLI = wrapper("http://127.0.0.1:%d" % providers.server_port)
    web.cli = lambda args, env=None, text=None: calls.append((args, text)) or plain(args, env, text)
    try:
        for name in freellm.PROVIDERS:
            secret = "web-check-key-of-" + name
            KEY.setdefault(name, secret)
            secret, calls[:] = KEY[name], []
            saved = ask(port, "/api/freellm", {"do": "key", "provider": name, "key": secret}, key)
            file = "%s/freellm/keys/%s.json" % (TMP, name)
            ok = saved[0] == 200 and saved[1]["ok"] and os.stat(file).st_mode & 0o777 == 0o600 and calls == [(["freellm", "key", name], secret)]
            ask(port, "/api/freellm", {"do": "on", "provider": name}, key)
            seen.clear()
            checked = ask(port, "/api/freellm", {"do": "check", "provider": name}, key)
            ok = ok and checked[1]["ok"] and seen == [(name, "/%s/v1/models" % name, secret, None)]
            shown = ask(port, "/api/freellm", headers=key)[1]
            ok = ok and [p["key"] for p in shown["providers"] if p["id"] == name] == [True] and secret not in json.dumps([saved[1], checked[1], shown])
            gone = ask(port, "/api/freellm", {"do": "remove", "provider": name}, key)
            ok = ok and gone[1]["ok"] and not os.path.exists(file) and [p["key"] for p in ask(port, "/api/freellm", headers=key)[1]["providers"] if p["id"] == name] == [False]
            ask(port, "/api/freellm", {"do": "off", "provider": name}, key)
            check("web, %s: a key is saved (0600, by standard input), checked and removed; the page learns only yes or no" % name, ok, (saved, checked, gone, calls))
        web_several(port, key, calls)
    finally:
        web.cli, web.CLI = plain, run
        os.environ.pop("BUN_ENGINE_LAUNCH", None)
        providers.shutdown()


def web_several(port, key, calls):
    """several keys of one provider in the tab: each added, checked and removed by its label"""
    post = lambda **body: ask(port, "/api/freellm", body, key)
    calls[:] = []
    said = [post(do="key", provider="groq", key=KEY["groq"]), post(do="key", provider="groq", key=SECOND, label="work"), post(do="on", provider="groq")]
    check("web: a second key with a label, both by standard input and the label as a word", all(s[1]["ok"] for s in said) and freellm.labels("groq") == ["key 1", "work"]
          and calls[:2] == [(["freellm", "key", "groq"], KEY["groq"]), (["freellm", "key", "groq", "--label=work"], SECOND)], (said, calls))
    refused[SECOND] = 401
    seen.clear()
    said += [post(do="check", provider="groq", label="work"), post(do="check", provider="groq", label="key 1")]
    shown = ask(port, "/api/freellm", headers=key)[1]
    saved = [p["saved"] for p in shown["providers"] if p["id"] == "groq"][0]
    check("web: each key is checked alone, and the page learns label, how many and the state", [s[2] for s in seen] == [SECOND, KEY["groq"]] and not said[3][1]["ok"] and said[4][1]["ok"]
          and [(k["label"], k["checked"]["ok"]) for k in saved] == [("key 1", True), ("work", False)] and shown["most"] == freellm.MOST, (said, saved))
    check("web: no key in any answer", not [k for k in (KEY["groq"], SECOND) if k in json.dumps([s[1] for s in said] + [shown])], said)
    refused.clear()
    check("web: what cannot be a label is refused, also a key in its place", post(do="key", provider="groq", key=THIRD, label=THIRD)[0] == 400
          and post(do="remove", provider="groq", label="--remove")[0] == 400 and len(freellm.keys("groq")) == 2)
    gone = post(do="remove", provider="groq", label="work")
    check("web: one key is removed by its label, the other stays", gone[1]["ok"] and freellm.labels("groq") == ["key 1"] and freellm.key("groq") == KEY["groq"], gone)
    post(do="remove", provider="groq", label="key 1")
    post(do="off", provider="groq")


def web_page():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), web.handler("the-key-of-the-page"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port, key = server.server_port, {"X-Bun-Key": "the-key-of-the-page"}
    page = ask(port, "/")[1]
    check("the page has the tab, with the warning", 'data-page="freellm"' in page and "leaves this PC" in page and "freellmDo" in page)
    check("its address needs the page's key", ask(port, "/api/freellm")[0] == 401)
    got = ask(port, "/api/freellm", {"do": "key", "provider": "unorouter", "key": "ur_check_0000000000005"}, key)
    check("a key can be saved there and is not answered back", got[0] == 200 and got[1]["ok"] and "ur_check" not in json.dumps(got[1]) and freellm.key("unorouter"), got)
    got = ask(port, "/api/freellm", {"do": "on", "provider": "unorouter"}, key)
    info = ask(port, "/api/freellm", headers=key)[1]
    check("switched on there", got[1]["ok"] and [p["id"] for p in info["providers"] if p["on"]] == ["unorouter"] and "ur_check" not in json.dumps(info), (got, info))
    for what, body in (("no such request", {"do": "run"}), ("an option in place of a provider", {"do": "off", "provider": "--help"}), ("an option as a person", {"do": "cluster", "for": "--remove"})):
        check("refused: " + what, ask(port, "/api/freellm", body, key)[0] == 400)
    far = dict(key, **{"X-Forwarded-For": "192.168.1.9"})
    check("not from another device", ask(port, "/api/freellm", headers=far)[0] == 403 and ask(port, "/api/freellm", {"do": "off", "provider": "unorouter"}, far)[0] == 403)
    ask(port, "/api/freellm", {"do": "off", "provider": "unorouter"}, key)
    ask(port, "/api/freellm", {"do": "remove", "provider": "unorouter"}, key)
    check("switched off and removed", freellm.ready() == [] and not freellm.key("unorouter"))
    with open(TMP + "/pools.json", "w") as f:
        json.dump({"pools": {"outside": {"url": "http://127.0.0.1:1", "external": "freellm"}}, "agents": {"helper": {"model": "outside"}}}, f)
    run = lambda who, **body: ask(port, "/api/run", body, who)[0]
    check("... nor one that names an agent whose model it is", run(far, command=["later"], args=["hello"], options={"model": "helper"}) == 403)
    check("another device gets no command of the page that names FreeLLM: start, stop, the build, a model, an agent's settings, its name in the cluster",
          [run(far, command=["start"], args=["freellm"]), run(far, command=["stop"], args=["freellm"]), run(far, command=["job"], args=["freellm"]),
           run(far, command=["later"], args=["hello"], options={"model": "FreeLLM:coding"}), run(far, command=["agents", "set"], args=["a"], options={"stdin": True},
           input='{"model": "freellm"}'), run(far, command=["later"], args=["hello"], options={"model": "outside"})] == [403] * 6)
    check("... on the PC itself such a command is not refused for that, and another device's other commands are not either",
          403 not in (run(key, command=["stop"], args=["freellm"]), run(far, command=["status"])))
    os.remove(TMP + "/pools.json")
    check("the tab has a password field per provider", 'type: "password", name: "key"' in page)
    web_keys(port, key)
    server.shutdown()


def main():
    try:
        store_and_commands()
        pool_file()
        only_this_pc()
        web_page()
        with_the_proxy()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
