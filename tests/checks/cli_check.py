#!/usr/bin/env python3
"""bin/bun-engine against stand-in servers: start, status, logs, stop, the pool with several models, and what it must not do.
No model, GPU or board needed. python3 tests/checks/cli_check.py"""
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def serve(args):
    """the stand-in: notes how it was started, starts a process of its own (as Strata starts its engine), answers /health"""
    mode = os.environ.get("STANDIN", "ok")
    with open(os.environ["STARTS"], "a") as f:
        f.write(json.dumps(args) + "\n")
    if mode == "fail" or "--fail" in args:
        sys.exit("error: not even attention and KV cache fit the GPUs")
    if "--dry-run" in args:
        return print("stand-in: dry run")
    ignore = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"
    child = subprocess.Popen([sys.executable, "-c", ignore if mode == "stubborn" else "import time; time.sleep(300)"])
    with open(os.environ["STARTS"] + ".child", "w") as f:
        f.write(str(child.pid))
    print("stand-in: listening", flush=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(503 if mode == "loading" else 200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if b'"drop"' in body and not os.path.exists(os.environ["STARTS"] + ".dropped"):  # once: it goes away, as when a game takes one of its PCs
                open(os.environ["STARTS"] + ".dropped", "w").close()
                self.server.shutdown()
                self.server.server_close()
                self.close_connection = True
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"args": args, "pid": os.getpid(), "child": child.pid, "gpus": os.environ.get("CUDA_VISIBLE_DEVICES")}).encode())

    while True:
        ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), H).serve_forever()
        time.sleep(3)  # it starts anew


ok = True
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check(name, cond, got=""):
    global ok
    print("[%s] %s%s" % ("PASS" if cond else "FAIL", name, "" if cond else ": " + str(got)), flush=True)
    ok &= bool(cond)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def taken(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", int(port))) == 0


def wait_for(done):
    end = time.time() + 30
    while not done() and time.time() < end:
        time.sleep(0.2)


def running(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(") ", 1)[1][0] != "Z"
    except OSError:
        return False


def page_of(url):
    """get(path, ...) and run(command, ...) against a web page"""
    def get(path, key=None, host=None, body=None, kind="application/json"):
        headers = {"X-Bun-Key": key} if key else {}
        if host:
            headers["Host"] = host
        if body is not None:
            headers["Content-Type"] = kind
        try:
            with LOCAL.open(urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(), headers), timeout=60) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def run(key, words, *args, extra="", **options):
        body = {"command": words.split(), "args": list(args), "options": {k.replace("_", "-"): v for k, v in options.items()}, "extra": extra}
        code, text = get("/api/run", key, body=body)
        return code, json.loads(text)

    return get, run


def link_key(r):
    link = next((x.split()[-1] for x in r.stdout.splitlines() if x.startswith("web     :")), "")
    return link, link.rsplit("#", 1)[-1]


def web_checks(d, env, cli):
    """the web page: what it serves, who it turns away, and that its commands are those of the tool"""
    env["BUN_ENGINE_POOLS"] = d + "/web-pools.json"
    port = free_port()
    url = "http://127.0.0.1:%s" % port
    get, run = page_of(url)

    try:
        r = cli("web", "--port", port)
        link, key = link_key(r)
        check("web: starts and prints its link with a key", r.returncode == 0 and link == "%s/#%s" % (url, key) and len(key) >= 16, r.stdout + r.stderr)
        check("... the key is only for its owner to read", os.stat(d + "/state/web.key").st_mode & 0o77 == 0)
        check("... asked again, it prints the same link", link in cli("web").stdout)
        code, page = get("/")
        check("the page", code == 200 and "<title>bun-engine</title>" in page and key not in page, code)
        check("without the key, or with a wrong one: nothing", get("/api/state")[0] == 401 and get("/api/state", "x" * 24)[0] == 401
              and get("/api/spec")[0] == 401 and get("/api/run", body={"command": ["stop"], "args": ["web"]})[0] == 401)
        check("another host name is turned away (DNS rebinding)", get("/api/state", key, host="evil.example")[0] == 403
              and get("/", host="evil.example:" + port)[0] == 403)
        check("a form of another page cannot send commands", get("/api/run", key, body={"command": ["start"], "args": ["muse"]}, kind="text/plain")[0] == 400)
        code, text = get("/api/spec", key)
        spec = json.loads(text)
        listed = json.loads(cli("help", "--json").stdout)
        check("web: the page gets the tool's own table of commands", code == 200 and spec == listed and ["pool", "switch"] in [c["words"] for c in spec["commands"]]
              and set(spec["servers"]) == {"muse", "qwen", "rusting", "bantam", "cluster", "ternary", "fpga", "embed", "speak", "voice", "duplex", "thoughts", "pool", "share", "diet", "door", "web", "harness", "deepseek", "other", "minicpm-o", "ahead", "freellm",
                                           "embed-qwen4b", "embed-qwen8b", "embed-bge-m3", "embed-gemma", "embed-gemma2", "embed-colbert", "rerank"}, text[:300])
        sources = page + json.dumps(spec["qwen4"]["beside"])
        own = [" ".join(c["words"]) for c in spec["commands"] if c["web"] and c["own"]]
        own = [n for n in own if n not in ("unlock cards", "unlock report")]  # their job left the page (3140a04): the night shift runs it
        check("web: every command with a place of its own has one on the page", all('"%s"' % n in sources for n in own), [n for n in own if '"%s"' % n not in sources])
        asked = set(re.findall(r'(?:cmd|read)\("([a-z ]+)"', page))
        check("web: every command the page names is one it may run", asked <= {" ".join(c["words"]) for c in spec["commands"] if c["web"]}, asked)
        check("web: every server says what it is", set(spec["qwen4"]["others"]["about"]) >= {n for n, x in spec["servers"].items() if x.get("web", True) and n != "qwen"})
        for why, words, args, more in (("a command that is not on the page", "status", [], {}), ("the web command", "web", [], {}),
                                       ("an unknown command", "rm", ["x"], {}), ("to start itself", "start", ["web"], {}),
                                       ("to stop itself", "stop", ["web"], {}), ("to stop everything", "stop", [], {}),
                                       ("two servers at once", "start", ["muse", "qwen"], {}), ("an option as a name", "pool remove", ["--off"], {}),
                                       ("an unknown option", "start", ["muse"], {"nope": True}), ("an option it does not offer", "start", ["muse"], {"port": "1"}),
                                       ("options for the pool server", "start", ["pool"], {"extra": "--x"}), ("options where none go", "stop", ["muse"], {"extra": "x"})):
            code, got = run(key, words, *args, **more)
            check("web refuses " + why, code == 400 and "error" in got, got)
        code, got = run(key, "start", "muse", extra="--port %s --ctx 4096" % free_port())
        check("web: start runs the tool's command without waiting", code == 200 and got["code"] == 0 and "--no-wait" in got["command"], got)
        for _ in range(100):
            state = json.loads(get("/api/state", key)[1])
            if state["services"].get("muse", {}).get("state") == "ready":
                break
            time.sleep(0.1)
        check("web: the state follows", state["services"]["muse"]["state"] == "ready" and state["services"]["web"]["state"] == "ready"
              and state["pool"]["models"] == [] and state["version"] == spec["version"], state)
        code, got = run(key, "logs", "muse", lines="200")
        check("web: the log", got["code"] == 0 and "stand-in: listening" in got["output"], got)
        code, got = run(key, "stop", "muse")
        code, dry = run(key, "start", "muse", dry_run=True, extra="-- --flash-attn")
        check("web: a dry run with engine options starts nothing", "--dry-run" in dry["command"] and not os.path.exists(d + "/state/muse.json"), dry)
        check("web: stop", got["code"] == 0 and "muse   stopped" in got["output"], got)
        code, got = run(key, "pool group", "big", gpus="0")
        code, added = run(key, "pool add", "muse", pool="big", extra="--ctx 4096 --chat 'two words'")
        with open(d + "/web-pools.json") as f:
            saved = json.load(f)
        check("web: add a card pool and a model", got["code"] == 0 and added["code"] == 0
              and saved["pools"]["muse"] == {"engine": "muse", "gpus": "big", "args": ["--ctx", "4096", "--chat", "two words"]}, (got, added, saved))
        code, got = run(key, "pool add", "other", engine="muse", gpus="0")
        check("web: a refusal of the tool arrives as it is", code == 200 and got["code"] != 0 and "GPU 0 is in" in got["output"], got)
        r = cli("status", "--json")
        state = json.loads(r.stdout)
        check("status --json", state["pool"]["models"][0]["state"] == "loads with the server" and state["pool"]["models"][0]["gpus"] == [0]
              and state["services"]["web"]["url"] == url + "/", state)
        r = cli("stop")
        check("stop without a name ends the web server too", "web    stopped" in r.stdout and "nothing is running" in cli("status").stdout, r.stdout)
    finally:
        cli("stop")


SYSTEMCTL = """import json, os, re, shlex, signal, subprocess, sys
# systemctl --user for one service, without systemd: notes what it was asked and does what "restart", "stop" and "disable" mean for its main process
unit, main, asked = os.environ["XDG_CONFIG_HOME"] + "/systemd/user/bun-engine-web.service", %(d)r + "/main.pid", sys.argv[2:]
with open(%(d)r + "/systemctl.txt", "a") as f:
    f.write(" ".join(asked) + "\\n")
if asked[0] in ("restart", "stop") or "--now" in asked:
    if os.path.exists(main):
        os.kill(int(open(main).read()), signal.SIGTERM)
        os.remove(main)
if asked[0] in ("restart", "start") and not os.path.exists(main):
    text = open(unit).read()
    words = shlex.split(re.search("ExecStart=(.*)", text)[1])
    settings = dict(shlex.split(x)[0].split("=", 1) for x in re.findall("Environment=(.*)", text))
    p = subprocess.Popen(words, env=settings, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    open(main, "w").write(str(p.pid))
"""


def service_checks(d, env, cli):
    """the web page as a systemd service, with a stand-in for systemctl. Against a real systemd it was run once by hand (README, "Always there")"""
    os.makedirs(d + "/systemd-bin")
    with open(d + "/systemd-bin/fake.py", "w") as f:
        f.write(SYSTEMCTL % {"d": d})
    for name, text in (("systemctl", 'exec %s %s "$@"' % (shlex.quote(sys.executable), shlex.quote(d + "/systemd-bin/fake.py"))), ("loginctl", "exit 1"), ("journalctl", "echo journal"), ("nvidia-smi", "exit 0")):
        with open(d + "/systemd-bin/" + name, "w") as f:
            f.write("#!/bin/sh\n%s\n" % text)
        os.chmod(d + "/systemd-bin/" + name, 0o755)
    more = {"PATH": d + "/systemd-bin:" + env["PATH"], "XDG_CONFIG_HOME": d + "/config 100%", "BUN_ENGINE_LINGER": d, "BUN_ENGINE_POOLS": d + "/service-pools.json",
            "BUN_ENGINE_LAUNCH": "env STARTS=%s %s" % (shlex.quote(env["STARTS"]), env["BUN_ENGINE_LAUNCH"]), "CARDS": "a \"b\" 5%"}
    unit = d + "/config 100%/systemd/user/bun-engine-web.service"
    port = free_port()

    def get(path, host=None, key="", body=None):
        c = http.client.HTTPConnection("127.0.0.1", int(port), timeout=60)
        head = {"X-Bun-Key": key, "Content-Type": "application/json", "Host": host or "127.0.0.1:" + port}
        c.request("POST" if body else "GET", path, json.dumps(body) if body else None, head)
        r = c.getresponse()
        return r.status, r.read().decode()

    try:
        r = cli("web", "install", "--port", port, "--dry-run", **more)
        check("service: --dry-run only shows the file", "KillMode=process" in r.stdout and "Restart=always" in r.stdout and not os.path.exists(unit), r.stdout + r.stderr)
        if os.getuid() == 0:
            check("service: not with sudo", "not with sudo" in cli("web", "install", "--port", port, SUDO_USER="me", **more).stderr)
        cli("web", "--port", port, **more)
        r = cli("web", "install", "--port", port, **more)
        link, key = link_key(r)
        with open(d + "/systemctl.txt") as f:
            asked = f.read().split("\n")
        check("service: installed in place of the page started by hand, and enabled", r.returncode == 0 and "enable bun-engine-web.service" in asked and "restart bun-engine-web.service" in asked
              and "web    stopped" in r.stdout and get("/api/spec", key=key)[0] == 200, r.stdout + r.stderr)
        check("... says how it starts without a login, and how the phone gets in", "enable-linger" in r.stdout and "web install --lan" in r.stdout, r.stdout)
        with open("/proc/%s/environ" % open(d + "/main.pid").read()) as f:
            check("... the settings of the shell arrive, quotes and percent signs too", 'CARDS=a "b" 5%%\0' in f.read())
        state = json.loads(cli("status", "--json", **more).stdout)["services"]["web"]
        check("... status knows it", state["state"] == "ready" and state["port"] == int(port), state)
        check("... only this PC: a name of the network is refused", get("/", socket.gethostname().split(".")[0] + ".local:" + port)[0] == 403)
        code, out = get("/api/run", key=key, body={"command": ["start"], "args": ["muse"], "extra": "--port " + free_port()})
        wait_for(lambda: json.loads(cli("status", "--json", **more).stdout)["services"].get("muse", {}).get("state") == "ready")
        r = cli("stop", **more)
        check("service: \"stop\" ends the models, the page stays", "muse   stopped" in r.stdout and "web    stays" in r.stdout and get("/health")[0] == 200, r.stdout + r.stderr)

        # servers that start with the PC: "boot" in the file is the start of the PC that was served last
        def after_boot(**change):
            cli("stop", "web", **more)
            with open(d + "/state/autostart.json") as f:
                auto = json.load(f)
            auto.update(boot="the one before", **change)
            with open(d + "/state/autostart.json", "w") as f:
                json.dump(auto, f)
            cli("start", "web", **more)
            wait_for(lambda: told()["told"] or services().get("muse", {}).get("state") == "ready" and not told()["trying"])
            return told()["told"]

        state = lambda: json.loads(cli("status", "--json", **more).stdout)
        told, services = lambda: state()["autostart"], lambda: state()["services"]
        muse = free_port()
        code, out = get("/api/run", key=key, body={"command": ["autostart"], "args": ["muse"], "extra": "--port %s --ctx 4096" % muse})
        check("autostart: from the page, with options; nothing starts now", json.loads(out)["code"] == 0 and told()["servers"] == {"muse": ["--port", muse, "--ctx", "4096"]} and told()["works"]
              and "muse" not in services(), out)
        cli("stop", "web", **more)
        cli("start", "web", **more)
        time.sleep(1.5)
        check("... nor when only the page starts again", "muse" not in services())
        check("... but after a start of the PC", after_boot() == "" and services()["muse"]["state"] == "ready" and services()["muse"]["port"] == int(muse), state())
        cli("stop", **more)
        check("... not if the PC went down while it was loading", "went down" in after_boot(trying="muse") and "muse" not in services() and told()["trying"] is None, state())
        check("... and what did not start is told", cli("autostart", "muse", "--fail", **more).returncode == 0 and "did not start with the PC" in after_boot(), state())
        r = cli("autostart", "off", "muse", **more)
        check("... off", r.returncode == 0 and told()["servers"] == {} and cli("autostart", "off", "muse", **more).returncode != 0 and cli("autostart", "web", **more).returncode != 0, r.stderr)

        r = cli("web", "install", "--port", port, "--lan", **more)
        check("service: --lan answers under the PC's name, not under a foreign one", "firewall" in r.stdout and get("/", socket.gethostname().split(".")[0] + ".local:" + port)[0] == 200
              and get("/", "evil.example:" + port)[0] == 403 and get("/api/spec")[0] == 401, r.stdout + r.stderr)
        check("... the link stays the same", link_key(r)[1] == key and link_key(cli("web", **more))[1] == key)
        r = cli("stop", "web", **more)
        check("service: stop web, start web", r.returncode == 0 and not taken(port) and "web     :" in cli("start", "web", "--port", port, **more).stdout and taken(port), r.stdout + r.stderr)
        check("service: another port only through install", "web install --port" in cli("start", "web", "--port", free_port(), **more).stderr)
        check("service: its log is systemd's", cli("logs", "web", **more).stdout == "journal\n")
        r = cli("web", "uninstall", **more)
        check("service: uninstall", r.returncode == 0 and not os.path.exists(unit) and not taken(port) and "not a service" in cli("web", "uninstall", **more).stderr, r.stdout + r.stderr)
    finally:
        cli("web", "uninstall", **more)
        cli("stop", **more)
    sys.path.insert(0, ROOT + "/scripts")
    import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
    import web
    import web_service
    check("web: only private addresses, and those of a VPN", [web.at_home(x) for x in ("192.168.1.5", "10.0.0.1", "127.0.0.1", "100.100.1.1", "8.8.8.8")] == [True] * 4 + [False])
    grid = web_service.qr_modules("http://192.168.1.20:8090/#" + "k" * 24)
    check("the QR code is a square of 37 without holes, and too long a link gets none", len(grid) == 37 and all(x is not None for row in grid for x in row) and web_service.qr("x" * 107) == "")


def live_checks():
    """what the engines say about a running request, in one form"""
    sys.path.insert(0, ROOT + "/scripts")
    import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
    import live
    answers = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if answers.get("slow"):
                return time.sleep(live.WAIT + 0.5)
            known = self.path in answers
            self.send_response(200 if known else 404)
            self.end_headers()
            self.wfile.write(json.dumps(answers.get(self.path, {})).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def now(**paths):
        answers.clear()
        answers.update({k if k == "slow" else "/" + k.replace("_", "/"): v for k, v in paths.items()})
        got = live.of("http://127.0.0.1:%d" % server.server_port)
        return got, got and live.words(got)

    last = {"prompt_tokens": 1000, "cached_tokens": 400, "completion_tokens": 100, "prefill_ms": 2000, "decode_ms": 4000}
    stats = {"state": "reading", "ctx": 10000, "busy": 1, "live_prompt": 3000, "live_prompt_read": 380, "live_prefill_tok_s": 100.0, "live_tokens": 0, "recent": []}
    got, text = now(api_stats=stats)
    check("live: a first prompt", text == "reading 380 of 3,000 new tokens, 100 tok/s, 26 s left; window 3,000 of 10,000 (30 %)", text)
    got, text = now(api_stats=dict(stats, recent=[last]))
    check("live: a chat that goes on: only what is new, as a guess", "380 of about 1,900 new tokens, 100 tok/s, about 15 s left" in text, text)
    got, text = now(api_stats=dict(stats, recent=[last], live_prompt_read=2000))
    check("... a guess that was too low is taken back", "2,000 of up to 3,000" in text, text)
    got, text = now(api_stats=dict(stats, recent=[last], state="generating", live_tokens=50))
    check("live: writing", got["state"] == "writing" and got["written"] == 50 and got["window"] == 3050, text)
    got, text = now(api_stats=dict(stats, recent=[last], state="idle", live_prompt=0))
    check("live: idle, with the last answer", text == "idle; last answer wrote 25 tok/s, read 300 tok/s; window 1,100 of 10,000 (11 %)", text)
    got, text = now(status={"busy": True, "prompt_tokens": 500, "tokens_per_s": 12.5}, v1_status={"context": {"max_positions": 1000}})
    check("live: Strata", got["state"] == "writing" and got["write_rate"] == 12.5 and got["window"] == 500 and got["ctx"] == 1000, got)
    got, text = now(slots=[{"n_ctx": 4096, "is_processing": True, "n_prompt_tokens": 700, "n_prompt_tokens_processed": 650, "next_token": [{"n_decoded": 0}]}, {"n_ctx": 4096, "is_processing": False}])
    check("live: llama.cpp", text == "reading 650 tokens; window 700 of 4,096 (17 %)", text)
    check("... and the chat on its own", got["each"] == [{"slot": 0, "state": "reading", "read": 650, "written": 0}], got)
    slot = {"id": 1, "n_ctx": 10000, "is_processing": True, "n_prompt_tokens": 3000, "n_prompt_tokens_processed": 3000}
    wrapped = {"slots": [dict(slot, id=0, is_processing=False), slot, dict(slot, id=2, n_prompt_tokens_processed=380)], "n_slots": 3}
    got, text = now(api_stats=dict(stats, state="generating", busy=2, live_tokens=50), slots=wrapped)
    check("live: RustingStrata tells each chat apart, as far as it can", got["each"] == [{"slot": 1, "state": "writing", "read": 3000, "to_read": 3000}, {"slot": 2, "state": "reading", "read": 380, "to_read": 3000}], got)
    got, text = now(api_stats=dict(stats, state="generating", busy=2, live_tokens=50), slots={"slots": [dict(slot, n_decoded=20), dict(slot, id=2, n_decoded=30)], "n_slots": 2})
    check("... and what each one wrote, where the engine counts it (patch 72)", [(c["state"], c["written"], c["to_read"]) for c in got["each"]] == [("writing", 20, 3000), ("writing", 30, 3000)], got)
    check("... and says nothing where it is not asked: idle", "each" not in now(api_stats=dict(stats, state="idle", busy=0), slots=wrapped)[0])
    check("live: an engine that tells nothing, and one that has no time", now()[0] is None and now(slow=True)[1].startswith("busy"))
    server.shutdown()


def chat_checks():
    """the chats that are answered now, one by one, for the start page"""
    import cli_chats
    live = {"state": "writing", "at": 9, "chats": 2, "written": 60, "each": [{"slot": 0, "state": "writing", "read": 30, "to_read": 30}, {"slot": 1, "state": "reading", "read": 5, "to_read": 40}]}
    cluster = {"kind": "split", "devices": [{"name": "One model", "where": "this PC and me@laptop", "live": live, "running": None}]}
    rows = cli_chats.chats_now({"cluster": {"state": "ready", "live": live}}, cluster)
    check("chats: one row each; what all write together stays apart from what one writes", [(c["engine"], c["state"], c.get("all_written")) for c in rows] == [("cluster", "writing", 60), ("cluster", "reading", None)], rows)
    pool = {"kind": "pool", "devices": [{"name": "near", "where": "this PC", "live": live, "running": [{"id": 4, "model": "qwen4", "state": "writing", "written": 12, "rate": 3.5, "since": 8}]}]}
    rows = cli_chats.chats_now({}, pool)
    check("... through the pool its own count is taken", [(c["key"], c["engine"], c["where"], c["rate"]) for c in rows] == [("pool 4", "near", "near", 3.5)], rows)
    rows = cli_chats.chats_now({"qwen": {"live": {"state": "writing", "at": 1, "chats": 3, "write_rate": 9.0}}}, {"kind": "pool", "devices": []})
    check("... an engine that tells none apart: one line for all of them", [(c["engine"], c["chats"], c["write_rate"]) for c in rows] == [("qwen", 3, 9.0)], rows)
    check("... idle engines have none", cli_chats.chats_now({"qwen": {"live": {"state": "idle"}}}, {"kind": "pool", "devices": []}) == [])


def update_checks(d, env):
    """an update of the tool while its web page runs: the page follows, without a change to the page or a new start by hand"""
    copy = d + "/copy"
    for folder in ("bin", "scripts"):
        shutil.copytree(ROOT + "/" + folder, copy + "/" + folder, ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(env, BUN_ENGINE_STATE=d + "/copy-state", BUN_ENGINE_POOLS=d + "/copy-pools.json")
    port = free_port()
    url = "http://127.0.0.1:%s" % port
    get, run = page_of(url)

    def cli(*args):
        return subprocess.run([sys.executable, copy + "/bin/bun-engine", *args], env=env, capture_output=True, text=True, timeout=120)

    def update(file, old, new):
        with open(copy + "/" + file) as f:
            text = f.read()
        assert text.count(old) == 1, (file, old)
        with open(copy + "/" + file, "w") as f:
            f.write(text.replace(old, new))

    try:
        link, key = link_key(cli("web", "--port", port))
        before = json.loads(get("/api/spec", key)[1])
        update("scripts/cli/cli_help.py", '@command("help",', '@command("hello", "says hello", args=[arg("WHOM")])\n'
               'def hello(names, got, extra):\n    say("hello " + names[0])\n\n\n@command("help",')
        update("scripts/cli/cli_base.py", '    "web": {"port": ports.WEB,', '    "extra": {"run": ["extra"], "port": 8095, "path": "/v1", "options": "--x", "help": "new"},\n'
               '    "web": {"port": ports.WEB,')
        after = json.loads(get("/api/spec", key)[1])
        state = json.loads(get("/api/state", key)[1])
        check("update: a new command and a new server are on the running page", ["hello"] in [c["words"] for c in after["commands"]]
              and "extra" in after["servers"], after)
        check("... and an open page is told to load itself again", after["version"] != before["version"] and state["version"] == after["version"], state)
        code, got = run(key, "hello", "world")
        check("... the new command runs", code == 200 and got["output"].strip() == "hello world", got)
        extra_port = free_port()
        code, got = run(key, "start", "extra", extra="--port " + extra_port)
        for _ in range(100):
            state = json.loads(get("/api/state", key)[1])
            if state["services"].get("extra", {}).get("state") == "ready":
                break
            time.sleep(0.1)
        check("... the new server starts from the page", got["code"] == 0 and state["services"]["extra"]["state"] == "ready", (got, state))
        pid = state["services"]["web"]["pid"]
        update("scripts/web.py", '{"status": "ok"}', '{"status": "ok", "updated": True}')
        health = ""
        for _ in range(100):
            try:
                health = get("/health")[1]
            except (OSError, http.client.HTTPException):
                pass  # it is starting again: a request can be refused or cut off
            if "updated" in health:
                break
            time.sleep(0.1)
        state = json.loads(cli("status", "--json").stdout)
        check("update of the web server itself: it starts again, as the same process", "updated" in health
              and state["services"]["web"]["pid"] == pid and state["services"]["web"]["state"] == "ready", (health, state["services"]["web"]))
        check("... the link stays the same", get("/api/spec", key)[0] == 200 and link in cli("web").stdout)
    finally:
        cli("stop")


def pool_checks(d, env, cli):
    """the pool server with stand-in engines: two 6 GB cards as far as nvidia-smi tells"""
    with open(d + "/nvidia-smi", "w") as f:
        f.write('#!/bin/sh\ncase "$*" in *index,memory.total*) printf "0, 6144\\n1, 6144\\n";; *) exit 1;; esac\n')
    os.chmod(d + "/nvidia-smi", 0o755)
    file = d + "/pools.json"
    env.update(PATH=d + ":" + env["PATH"], BUN_ENGINE_POOLS=file, USERS_FILE=d + "/no-users",
               POOLS_LAUNCH=shlex.join([sys.executable, os.path.abspath(__file__), "--serve"]))

    def cfg():
        with open(file) as f:
            return json.load(f)

    def write(value):
        with open(file, "w") as f:
            json.dump(value, f)

    def ask(model):
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps({"model": model}).encode(), {"Content-Type": "application/json"})
        try:
            with LOCAL.open(req, timeout=10) as r:
                return 200, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def server():
        with open(d + "/state/pool.json") as f:
            return json.load(f)["pid"]

    def out(r):
        return r.stdout + r.stderr

    r = cli("pool")
    check("pool without a file: says how to begin", r.returncode == 0 and "no models yet" in r.stdout and not os.path.exists(file), out(r))
    r = cli("start", "pool")
    check("start pool without models is refused", r.returncode != 0 and "no models yet" in r.stderr, out(r))
    port = int(free_port())
    write({"port": port})
    url = "http://127.0.0.1:%d" % port
    cli("pool", "group", "big", "--gpus", "0")
    r = cli("pool", "group", "small", "--gpus=1", "--vram", "3000")
    check("pool group names a group of cards", r.returncode == 0 and cfg()["gpu_pools"] == {"big": {"gpus": [0]}, "small": {"gpus": [1], "vram": 3000}}, out(r))
    r = cli("pool", "group", "gone", "--gpus", "5")
    check("pool group: a card this PC does not have is refused", r.returncode != 0 and "no GPU 5" in r.stderr and "gone" not in cfg()["gpu_pools"], out(r))
    r = cli("pool", "add", "muse", "--pool", "big", "--", "--ctx", "4096")
    check("model add: saved for the next start", r.returncode == 0 and "bun-engine start pool" in r.stdout
          and cfg()["pools"]["muse"] == {"engine": "rusting", "gpus": "big", "args": ["--muse", "--ctx", "4096"]}, out(r))
    r = cli("pool", "add", "qwen", "--pool", "big")
    check("model add: two models on one card are refused, with the way out", r.returncode != 0 and "GPU 0 is in" in r.stderr
          and "--off" in r.stderr and "qwen" not in cfg()["pools"], out(r))
    r = cli("pool", "add", "qwen", "--pool", "big", "--off")
    check("model add --off: in the file, not loaded", r.returncode == 0 and cfg()["pools"]["qwen"]["off"] is True and cfg()["pools"]["qwen"]["engine"] == "rusting"
          and "RustingStrata is not built yet" in r.stdout, out(r))

    r = cli("start", "pool")
    check("start pool: ready behind one address", r.returncode == 0 and "ready   : muse" in r.stdout and url + "/v1" in r.stdout, out(r))
    code, muse = ask("muse")
    check("a request reaches the model it names", code == 200 and muse["args"][:4] == ["rusting", "run", "--main", "0"] and " --muse --ctx 4096 --port " in " ".join(muse["args"]), muse)
    code, got = ask("qwen")
    check("a model that is not loaded: 503 that says so", code == 503 and "not loaded" in got["error"]["message"], got)
    r = cli("status")
    check("status lists the pool and its models", "pool   ready" in r.stdout and "muse       ready" in r.stdout, out(r))
    r = cli("pool")
    check("pool: every model with where it is and what it does", "model muse" in r.stdout and "pool big" in r.stdout and "not loaded" in r.stdout
          and url + "/v1" in r.stdout, out(r))
    r = cli("pool", "load", "qwen")
    check("load on a taken card is refused, naming switch", r.returncode != 0 and "cluster switch qwen" in r.stderr and cfg()["pools"]["qwen"]["off"] is True, out(r))

    first = server()
    r = cli("pool", "switch", "qwen")
    check("switch: the other model on the card is unloaded", r.returncode == 0 and "unloaded: muse" in r.stdout and "ready   : qwen" in r.stdout, out(r))
    check("... with everything it started, the server stays", not running(muse["pid"]) and not running(muse["child"]) and server() == first and running(first))
    code, qwen = ask("qwen")
    check("requests follow the switch", code == 200 and qwen["args"][:2] == ["rusting", "run"] and ask("muse")[0] == 503, qwen)

    r = cli("pool", "add", "tiny", "--engine", "muse", "--pool", "small")
    code, tiny = ask("tiny")
    check("a second model on another card is loaded alongside", r.returncode == 0 and "ready   : tiny" in r.stdout and code == 200 and tiny["gpus"] == "1", out(r))
    check("... vram of the pool reaches it", "CUDA0=3000" in tiny["args"], tiny)
    code, again = ask("qwen")
    check("... the running one gave cores up: restarted, and said so", code == 200 and again["pid"] != qwen["pid"] and not running(qwen["pid"])
          and "qwen is restarted" in r.stdout, out(r))
    r = cli("pool", "unload", "tiny")
    check("unload never restarts the others", r.returncode == 0 and ask("qwen")[1].get("pid") == again["pid"] and "restarted" not in r.stdout, out(r))
    r = cli("pool", "load", "tiny")
    check("... and loading it again neither: the cores are free", r.returncode == 0 and ask("qwen")[1].get("pid") == again["pid"] and "restarted" not in r.stdout, out(r))
    value = cfg()
    value["pools"]["qwen"]["cores"] = value["pools"]["tiny"]["cores"] = 1
    write(value)
    r = cli("pool", "reload")
    check("reload takes over a file edited by hand", r.returncode == 0 and cfg() == value, out(r))
    code, qwen = ask("qwen")
    r = cli("pool", "unload", "tiny")
    check("unload: that model ends, the other keeps running untouched", r.returncode == 0 and "unloaded: tiny" in r.stdout and ask("tiny")[0] == 503
          and ask("qwen")[1].get("pid") == qwen["pid"], out(r))
    r = cli("pool", "load", "tiny")
    check("load: back again, nothing else restarts", r.returncode == 0 and ask("tiny")[0] == 200 and ask("qwen")[1].get("pid") == qwen["pid"]
          and "restarted" not in r.stdout, out(r))

    r = cli("pool", "add", "bad", "--engine", "muse", "--gpus", "1", "--vram", "1000", "--cores", "1", "--", "--fail")
    check("two physical cores are not enough for a third model: refused, not saved", len(os.sched_getaffinity(0)) > 3 or
          (r.returncode != 0 and "cores" in r.stderr and "bad" not in cfg()["pools"]), out(r))
    cli("pool", "remove", "tiny")
    cli("pool", "remove", "bad")  # with more than 3 processor threads the add above is not refused and has saved it
    r = cli("pool", "add", "bad", "--engine", "muse", "--gpus", "1", "--cores", "1", "--", "--fail")
    check("a model that does not start: said, with the log; the others keep running", r.returncode != 0 and "bad did not start" in r.stderr
          and "not even attention" in r.stdout and ask("qwen")[0] == 200 and server() == first, out(r))
    r = cli("status")
    check("... status shows it as failed", "bad        failed" in r.stdout, out(r))
    r = cli("pool", "remove", "bad")
    check("model remove", r.returncode == 0 and "bad" not in cfg()["pools"] and ask("bad")[0] == 404, out(r))
    r = cli("pool", "swap", "qwen", "muse")
    check("pool swap: the old one is unloaded, the new one answers", r.returncode == 0 and ask("muse")[0] == 200 and ask("qwen")[0] == 503, out(r))
    r = cli("pool", "swap", "muse", "qwen")
    check("... and back", r.returncode == 0 and ask("qwen")[0] == 200 and ask("muse")[0] == 503, out(r))
    r = cli("pool", "add", "qwen2", "--like", "qwen")
    code, copy = ask("qwen2")
    check("a copy answers under its own name, from the one server; on RustingStrata they share its two places", r.returncode == 0 and code == 200
          and copy["pid"] == ask("qwen")[1]["pid"] and "--parallel 2" in " ".join(copy["args"]) and server() == first, out(r))
    check("... and status lists it", "copy of qwen" in cli("pool").stdout, cli("pool").stdout)
    r = cli("pool", "remove", "qwen")
    check("a model with copies is not removed", r.returncode != 0 and "has copies" in r.stderr, out(r))
    r = cli("pool", "unload", "qwen")
    check("unloading a model unloads its copies", r.returncode == 0 and ask("qwen2")[0] == 503 and cfg()["pools"]["qwen2"]["off"] is True, out(r))
    r = cli("pool", "use", "qwen2")
    check("model use: exactly these, and what a copy needs", r.returncode == 0 and ask("qwen2")[0] == 200 and ask("qwen")[0] == 200 and ask("muse")[0] == 503, out(r))
    r = cli("pool", "use", "muse")
    check("... the others are unloaded", r.returncode == 0 and ask("muse")[0] == 200 and ask("qwen")[0] == 503 and ask("qwen2")[0] == 503, out(r))
    cli("pool", "use", "qwen")
    r = cli("pool", "remove", "qwen2")
    check("a removed copy is gone, the model stays", r.returncode == 0 and ask("qwen2")[0] == 404 and ask("qwen")[0] == 200, out(r))
    r = cli("pool", "add", "q4", "--engine", "cluster", "--gpus", "1", "--cores", "1", "--quant", "UD-IQ2_XXS", "--off")
    check("model add --quant picks the Qwen4 files", r.returncode == 0 and cfg()["pools"]["q4"]["env"] == {"QUANT_NAME": "UD-IQ2_XXS"}
          and "UD-IQ2_XXS" in cli("pool").stdout, out(r))
    cli("pool", "remove", "q4")
    llama = ["--mtp", "--ctx", "262144"]
    r = cli("pool", "add", "q4", "--llama", "--gpus", "1", "--cores", "1", "--off")
    check("pool add --llama: Qwen4 on llama.cpp, with the settings of start qwen --engine llama.cpp", r.returncode == 0 and "model q4 (llama.cpp)" in r.stdout
          and cfg()["pools"]["q4"] == {"engine": "cluster", "gpus": [1], "cores": 1, "args": llama, "off": True}, out(r))
    cli("pool", "remove", "q4")
    r = cli("pool", "add", "qwen4", "--llama", "--gpus", "1", "--vram", "4000", "--cores", "1", "--off", "--", "--ctx", "8192", "--no-ngram")
    check("... own options win, and it can share a card", r.returncode == 0 and cfg()["pools"]["qwen4"]["args"] == ["--mtp", "--ctx", "8192", "--no-ngram"] and cfg()["pools"]["qwen4"]["vram"] == 4000, out(r))
    cli("pool", "remove", "qwen4")
    r = [cli("pool", "add", "q5", "--llama", "--engine", "strata", "--gpus", "1"), cli("pool", "add", "embed", "--llama", "--off"), cli("start", "embed", "--llama"), cli("pool", "add", "q5", "--gpus", "1", "--engine", "rusting", "--vram", "4000")]
    check("... not with another engine or model; a shared card names --llama", all(x.returncode for x in r) and "no --engine" in r[0].stderr
          and "the name embed" in r[1].stderr and "muse, cluster and pool" in r[2].stderr and "--llama" in r[3].stderr and not {"q5", "embed"} & set(cfg()["pools"]), "".join(map(out, r)))
    r = cli("pool", "add", "qwen-own", "--label", "mine", "--gpus", "1", "--cores", "1", "--off")
    check("... files of one's own (--label) stay with Strata", r.returncode == 0 and cfg()["pools"]["qwen-own"]["engine"] == "strata", out(r))
    cli("pool", "remove", "qwen-own")

    r = cli("pool", "ungroup", "big")
    check("pool ungroup: refused while a model uses it", r.returncode != 0 and "used by" in r.stderr and "big" in cfg()["gpu_pools"], out(r))
    r = cli("pool", "ungroup", "small")
    check("pool ungroup", r.returncode == 0 and "small" not in cfg()["gpu_pools"], out(r))
    r = cli("pool", "unload", "qwen")
    check("everything unloaded: the address stays up", r.returncode == 0 and ask("qwen")[0] == 503 and running(first), out(r))
    r = cli("pool", "load", "muse")
    code, muse = ask("muse")
    check("... and takes a model again", r.returncode == 0 and code == 200, out(r))
    r = cli("start", "pool")
    check("refused: the pool twice", r.returncode != 0 and "already running" in r.stderr, out(r))
    r = cli("stop")
    check("stop ends the pool server and every model", "pool   stopped" in r.stdout and not any(map(running, (first, muse["pid"], muse["child"])))
          and not os.path.exists(d + "/state/pool.state.json"), out(r))

    before = cfg()
    cli("pool", "use", "qwen")
    r = cli("start", "pool", "--llama")
    code, qwen = ask("qwen")
    shown = cli("pool").stdout
    check("start pool --llama: this time on llama.cpp, the file stays", r.returncode == 0 and code == 200 and qwen["args"][:5] == ["cluster", "--llama"] + llama
          and cfg()["pools"]["qwen"]["engine"] == "rusting" and "cluster" in shown and "llama.cpp" in shown, out(r) + shown)
    r = cli("pool", "add", "qwen2", "--like", "qwen")
    check("... also what is loaded later", r.returncode == 0 and ask("qwen2")[1]["args"][:4] == ["cluster", "--llama", "--users", "2"], out(r))
    cli("stop", "pool")
    write(before)

    cli("start", "pool")
    code, muse = ask("muse")
    second = server()
    os.kill(second, signal.SIGKILL)
    time.sleep(0.5)
    r = cli("status")
    check("a pool server that was killed: status says that the models still run", "broken" in r.stdout and running(muse["pid"]), out(r))
    r = cli("stop", "pool")
    check("... and stop ends them", "pool   stopped" in r.stdout and not running(muse["pid"]) and not running(muse["child"]), out(r))

    value = cfg()
    value["pools"]["muse"]["args"] = ["--fail"]
    write(value)
    r = cli("start", "pool")
    check("no model starts: an error, nothing left running", r.returncode != 0 and "no model of the pool started" in r.stderr
          and not os.path.exists(d + "/state/pool.json") and "nothing is running" in cli("status").stdout, out(r))

    with open(d + "/nvidia-smi", "w") as f:  # three cards: what "pool mode" reads, and what the pool itself checks
        f.write('#!/bin/sh\ncase "$*" in *index,name,memory.total,memory.used*) printf "0, NVIDIA GeForce RTX 2060, 6144, 5\\n1, NVIDIA GeForce GTX 1660, 6144, 5\\n'
                '2, NVIDIA GeForce RTX 3060, 12288, 5\\n";; *index,memory.total*) printf "0, 6144\\n1, 6144\\n2, 12288\\n";; *) exit 1;; esac\n')
    r = cli("pool", "mode", "per-card")
    got = cfg()["pools"]
    check("pool mode per-card: Muse on the fastest card, Qwen4 on the next, the old file kept", r.returncode == 0 and got["muse"]["gpus"] == [2]
          and got["qwen"] == {"engine": "rusting", "gpus": [0]} and "off" not in got["muse"] and os.path.exists(file + ".bak") and "RustingStrata" in r.stdout, out(r))
    r = cli("pool", "mode", "per-card", "--llama")
    check("... --llama: Qwen4 on llama.cpp", r.returncode == 0 and cfg()["pools"]["qwen"] == {"engine": "cluster", "gpus": [0], "args": llama} and "engine  : llama.cpp" in r.stdout
          and cfg()["pools"]["muse"] == {"engine": "muse", "gpus": [2], "args": ["--ctx", "16384"]}, out(r))
    r = cli("pool", "mode", "bundled", "--llama")
    check("... also with all cards, the fastest first; not together with --engine rusting", r.returncode == 0 and cfg()["pools"]["qwen"]["gpus"] == [2, 0, 1]
          and "not both" in cli("pool", "mode", "bundled", "--llama", "--engine", "rusting").stderr, out(r))
    r = cli("pool", "mode", "bundled")
    got = cfg()["pools"]
    check("pool mode bundled: every card for one model, the other one waits; RustingStrata gets the fastest card last", r.returncode == 0
          and got["qwen"] == {"engine": "rusting", "gpus": [1, 0, 2]} and got["muse"]["gpus"] == [2, 0, 1]
          and got["muse"]["off"] is True and "off" not in got["qwen"], out(r))
    r = cli("pool", "switch", "muse")
    got = cfg()["pools"]
    check("... and model switch changes over", r.returncode == 0 and got["qwen"]["off"] is True and "off" not in got["muse"], out(r))
    with open(d + "/nvidia-smi", "w") as f:  # a PC with the two target cards
        f.write('#!/bin/sh\ncase "$*" in *index,name,memory.total,memory.used*) printf "0, NVIDIA GeForce RTX 2060, 6144, 5\\n1, NVIDIA GeForce GTX 1660, 6144, 5\\n";; '
                '*index,memory.total*) printf "0, 6144\\n1, 6144\\n";; *) exit 1;; esac\n')
    r = cli("pool", "mode", "per-card", "--engine", "rusting")
    check("pool mode per-card --engine rusting: Qwen4 on every card, each its own server", r.returncode == 0
          and [(n, m["engine"], m["gpus"]) for n, m in cfg()["pools"].items() if n != "all"] == [("qwen", "rusting", [0]), ("qwen2", "rusting", [1])] and cfg()["pools"]["all"] == {"among": ["qwen", "qwen2"]}, out(r))
    r = cli("pool", "mode", "bundled", "--engine", "rusting")
    check("pool mode bundled --engine rusting: one Qwen4 on all cards, the GTX 16 first", r.returncode == 0 and cfg()["pools"] == {"qwen": {"engine": "rusting", "gpus": [1, 0]}}, out(r))
    before = cfg()
    r = cli("pool", "mode", "both")
    check("pool mode: only per-card and bundled", r.returncode != 0 and "per-card" in r.stderr and cfg() == before, out(r))


def split_pool_checks(d, env, cli):
    """one model over several PCs (cluster pcs), with a stand-in in place of "cluster --rusting". After pool_checks(), which sets up env"""
    with open(d + "/nvidia-smi", "w") as f:
        f.write('#!/bin/sh\ncase "$*" in *index,memory.total*) printf "0, 6144\\n1, 6144\\n";; *) exit 1;; esac\n')
    file, port = env["BUN_ENGINE_POOLS"], int(free_port())

    def cfg():
        with open(file) as f:
            return json.load(f)

    def ask(model, **more):
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(dict(more, model=model)).encode(), {"Content-Type": "application/json"})
        try:
            with LOCAL.open(req, timeout=30) as r:
                return 200, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def out(r):
        return r.stdout + r.stderr

    with open(file, "w") as f:
        json.dump({"port": port}, f)
    r = cli("cluster", "pcs")
    check("cluster pcs: none at first", r.returncode == 0 and "every model runs on this PC alone" in r.stdout, out(r))
    r = cli("cluster", "pcs", "me@laptop", "me@gaming")
    check("cluster pcs: the PC with the files and the helpers", r.returncode == 0 and cfg()["pcs"] == {"files": "me@laptop", "helpers": ["me@gaming"]}, out(r))
    r = cli("cluster", "run", "--dry-run")
    check("cluster run: with cluster pcs it is RustingStrata over those PCs", r.returncode == 0 and "rpc-worker" in r.stdout and "me@gaming" in r.stdout and "me@laptop" in r.stdout, out(r))
    r = cli("cluster", "--rusting", "--dry-run")
    check("cluster --rusting without a PC takes those of cluster pcs", r.returncode == 0 and "me@laptop" in r.stdout and "me@gaming" in r.stdout, out(r))
    r = cli("cluster", "--rusting", "me@other", "--dry-run")
    check("cluster --rusting with a PC takes that one alone", r.returncode == 0 and "me@other" in r.stdout and "me@gaming" not in r.stdout, out(r))
    for words in (("start", "cluster", "--llama", "--dry-run"), ("cluster", "--mtp", "--dry-run")):
        r = cli(*words)
        check("%s stays on llama.cpp" % " ".join(words), "rpc-worker" not in out(r) and "unrecognized arguments" not in out(r), out(r))
    r = cli("cluster", "add", "qwen")
    check("cluster add: Qwen4 goes over all PCs", r.returncode == 0 and "qwen" in cfg()["pools"], out(r))
    r = cli("cluster", "plan", file)
    check("cluster plan shows the split", r.returncode == 0 and "over all PCs (RPC)" in r.stdout and "cluster --rusting me@laptop --helper me@gaming" in r.stdout, out(r))
    r = cli("cluster", "add", "qwen2", "--gpus", "1")
    check("a second model over all PCs is refused", r.returncode != 0 and "one model at a time" in r.stderr and "qwen2" not in cfg()["pools"], out(r))
    r = cli("cluster", "add", "qwen2", "--gpus", "1", "--local")
    check("cluster add --local: on this PC only", r.returncode == 0 and cfg()["pools"]["qwen2"]["rpc"] is False, out(r))
    r = cli("pool", "pcs")
    check("pool is another name for cluster", r.returncode == 0 and "over all: qwen\n" in r.stdout, out(r))
    r = cli("start", "cluster")
    check("start cluster, with models in the file: they are started", r.returncode == 0 and "ready   : qwen" in r.stdout, out(r))
    code, got = ask("qwen")
    check("... the split model runs as \"cluster --rusting\"", code == 200 and got["args"][:6] == ["cluster", "--rusting", "me@laptop", "--helper", "me@gaming", "--main"], got)
    code, got = ask("qwen2")
    check("... the local one does not", code == 200 and got["args"][:2] == ["rusting", "run"], got)
    code, got = ask("qwen", drop=True)
    check("a request waits while the split model starts anew, and is answered", code == 200 and got["args"][0] == "cluster" and os.path.exists(env["STARTS"] + ".dropped"), got)
    r = cli("stop", "cluster")
    check("stop cluster", r.returncode == 0, out(r))
    r = cli("cluster", "pcs", "off")
    check("cluster pcs off", r.returncode == 0 and "pcs" not in cfg(), out(r))


def terminal_checks(d, env, cli, started):
    """the commands that were scripts/bantam.sh: all there, words in their order, and the servers "start" got with them"""
    listed = [" ".join(c["words"]) for c in json.loads(cli("help", "--json").stdout)["commands"]]
    old = ("split-model pack worker muse embed speak strata trunk4 lora ternary serve users "
           "dual cpu-speed hardware rusting bench measure download layers update").split() + ["run", "cluster run", "pool example", "pool plan", "pool up"]
    check("every command of the old bantam.sh is a command", not [x for x in old if x not in listed], [x for x in old if x not in listed])

    os.makedirs(d + "/path")
    with open(d + "/path/python3", "w") as f:  # stands in for the scripts: says what it got, and which signals it ignores
        f.write('#!/bin/sh\necho "args: $*"\ngrep SigIgn /proc/$$/status\n')
    os.chmod(f.name, 0o755)
    path = d + "/path:" + env["PATH"]
    for words, want in ((["strata", "run", "--fill", "2000", "--", "-x"], "scripts/launchers/strata.py run --fill 2000 -- -x"),
                        (["rusting", "run", "--fast", "-h"], "scripts/launchers/rusting.py run --fast -h"),
                        (["pools", "plan", "a.json"], "scripts/pool/pools.py plan a.json"),
                        (["serve", "--users", "2"], "scripts/servers/users.py serve --users 2"),
                        (["muse", "--users", "2", "--glimmer15"], "scripts/launchers/glimmer15.py run --users 2")):
        r = cli(*words, PATH=path, CARDS="0")
        lines = r.stdout.splitlines()
        check(words[0] + ": the words go on as they are", r.returncode == 0 and lines[0].endswith("/" + want), r.stdout + r.stderr)
    for words, want in ((["build", "rusting", "--again"], "scripts/launchers/rusting.py build --again"), (["tune", "strata", "--quick"], "scripts/launchers/strata.py tune --quick"),
                        (["check", "rusting"], "scripts/launchers/rusting.py check"), (["llama", "tune", "--ctx", "9"], "scripts/launchers/tune.py --ctx 9"),
                        (["glimmer15", "build"], "scripts/launchers/glimmer15.py build"), (["build", "glimmer15"], "scripts/launchers/glimmer15.py build"),
                        (["fpga", "pack", "--x"], "scripts/launchers/board.py pack --x"), (["llama.cpp", "tune"], "scripts/launchers/tune.py")):
        r = cli(*words, PATH=path, CARDS="0")
        check("engines: \"%s\"" % " ".join(words), r.returncode == 0 and r.stdout.splitlines()[:1] and r.stdout.splitlines()[0].endswith("/" + want), r.stdout + r.stderr)
    for tool in ("clang++", "cmake", "ninja", "ctest"):  # stand in for the compiler
        with open(d + "/path/" + tool, "w") as f:
            f.write('#!/bin/sh\necho "%s: $*"\n' % tool)
        os.chmod(f.name, 0o755)
    built = [cli(*w, PATH=path, CARDS="0", BUN_ENGINE_SYNC="0") for w in (("fpga", "build", "--again", "-DX=1"), ("build", "fpga", "-DX=1"))]
    check("engines: fpga build and build fpga do the same", all(r.returncode == 0 and "-DX=1" in r.stdout and "built   : build-linux/bun-engine-server" in r.stdout and "--again" not in r.stdout
                                                                            for r in built) and len({r.stdout for r in built}) == 1, [r.stdout + r.stderr for r in built])
    shown = cli("help", "--all").stdout
    for name in ("rusting", "llama", "strata", "fpga"):
        r = cli("help", name)
        check("engines: %s has build, run, tune and check, and help lists them" % name, all("bun-engine %s %s" % (name, w) in " ".join(r.stdout.split()) for w in ("build", "run", "tune", "check"))
              and "\n  %-16s " % name in shown, r.stdout + r.stderr)
    r = cli("fpga", "nothing")
    check("engines: an unknown word is refused and names the known ones", r.returncode != 0 and "does not know \"nothing\"" in r.stderr and "fpga build" in r.stdout, r.stdout + r.stderr)
    r = cli("stop", "llama")
    check("engines: stop llama says under which name it runs", r.returncode != 0 and "stop qwen" in r.stderr, r.stdout + r.stderr)
    check("engines: status shows which are built", "engines : rusting" in cli("status").stdout)
    check("engines: update wants an engine or nothing", "update [ENGINE...]" in cli("update", "nothing").stderr)
    check("what takes over gets broken pipes as usual", not int(lines[1].split()[1], 16) & 1 << signal.SIGPIPE - 1, lines)
    r = cli("run", CARDS="9")
    check("refused: CARDS=9", r.returncode != 0 and "CARDS must be 0..8" in r.stderr, r.stdout + r.stderr)
    r = cli("help", "run")
    check("help COMMAND says more about it", "--quant UD-IQ3_XXS --mtp" in r.stdout and "CPU_SHARE" in r.stdout, r.stdout + r.stderr)
    check("help of an unknown command is refused", cli("help", "nothing").returncode != 0)
    gone = {w: cli(*w.split()) for w in ("build", "build-host -DX=1", "tune --ctx 9", "check", "board pack", "host --port 1", "model add muse", "models", "start host")}
    check("the words that went on 29 December are refused, and the error names what is typed now", all(r.returncode != 0 and not r.stdout for r in gone.values())
          and all(now in gone[w].stderr for w, now in (("build", "llama build"), ("build-host -DX=1", "fpga build"), ("tune --ctx 9", "llama tune"), ("check", "llama check"),
                                                        ("board pack", "fpga plan | rank"), ("host --port 1", "fpga run"), ("model add muse", "cluster add"), ("models", "bun-engine cluster"),
                                                        ("start host", "start what?"))), {w: r.stderr for w, r in gone.items()})
    r = cli("fpga", "run", "--port", "9001", "--threads", "4", "--dry-run")
    check("fpga run: port and options reach start_server.sh", 'PORT=9001 EXTRA_ARGS="--threads 4" scripts/start_server.sh fg' in r.stdout, r.stdout + r.stderr)

    for name, words in (("bantam", ["run"]), ("cluster", ["cluster", "run"]), ("fpga", ["fpga", "run"]), ("ternary", ["ternary", "run"])):
        port = free_port()
        more = ["some-model"] if name == "ternary" else []
        r = cli("start", name, "--port", port, *more)
        check("start " + name, r.returncode == 0 and started() == words + ["--port", port] + more, r.stdout + r.stderr)
        cli("stop")

    os.makedirs(d + "/old")
    with open(d + "/old/start-tuned.sh", "w") as f:
        f.write('#!/usr/bin/env bash\n# tuned\n exec /some/where/scripts/bantam.sh strata run "$@"\n')
    r = cli("status", STRATA_DIR=d + "/old")
    with open(d + "/old/start-tuned.sh") as f:
        text = f.read()
    check("a start-tuned.sh that calls the old script now calls this tool", "exec /some/where/bin/bun-engine strata run" in text and "note" in r.stderr, text + r.stderr)


def six_checks(d, env, cli):
    """the six commands"""
    r = cli()
    check("six: without a word it is status", r.returncode == 0 and "nothing is running" in r.stdout and "models  :" in r.stdout, r.stdout + r.stderr)
    r, full = cli("help"), cli("help", "--all")
    check("six: help is short, --all has the older commands", "bun-engine get [MODEL]" in r.stdout and "cluster add" not in r.stdout
          and "cluster add MODEL" in full.stdout, r.stdout)
    r, old = cli("pool", "swap", "muse"), cli("pool", "unload", "nothing")
    check("pool: swap wants two names; the old word \"model\" still works", "usage: bun-engine cluster swap OLD NEW" in r.stderr
          and "no model \"nothing\"" in old.stderr, r.stderr + old.stderr)
    r = cli("get")
    check("six: get lists the models", r.returncode == 0 and all(n in r.stdout for n in ("qwen", "muse", "embed", "speak")), r.stdout + r.stderr)
    r = cli("get", "qwen")
    check("six: get asks before it downloads", r.returncode != 0 and "--yes" in r.stderr, r.stdout + r.stderr)
    r = cli("get", "minicpm-o", "--dry-run")
    check("six: get minicpm-o fetches its own file", r.returncode == 0 and "step    : bun-engine download minicpm-o" in r.stdout, r.stdout + r.stderr)
    port = free_port()
    r = cli("start", "--port", port)
    check("six: start without a model is the web page", r.returncode == 0 and "web     : http://127.0.0.1:%s/#" % port in r.stdout, r.stdout + r.stderr)
    cli("stop")
    port = free_port()
    r = cli("start", "aitherzeal", "--port", port)
    check("six: aitherzeal is the server bantam", r.returncode == 0 and os.path.exists(d + "/state/bantam.json"), r.stdout + r.stderr)
    r = cli("stop", "aitherzeal")
    check("six: ... and stops by that name", r.returncode == 0 and not os.path.exists(d + "/state/bantam.json"), r.stdout + r.stderr)
    engine_checks(d, env, cli)


def card_checks(d, env, cli, started, tuned, port):
    """"start" takes tuned settings only on the card they were found on, not with --plain, and without what stands against --dflash or --mtp 0"""
    os.makedirs(d + "/one-card")
    with open(d + "/one-card/nvidia-smi", "w") as f:
        f.write("#!/bin/sh\necho '0, GeForce RTX 2060, 6144'\n")
    os.chmod(d + "/one-card/nvidia-smi", 0o755)
    path = d + "/one-card" + os.pathsep + env.get("PATH", os.environ["PATH"])

    def write(file, card, options):
        with open(file, "w") as f:
            f.write("#!/usr/bin/env bash\n# writes 30   (card: %s)\n STRATA_X=1 exec %s rusting run %s \"$@\"\n" % (card, env["BUN_ENGINE_LAUNCH"], options))

    def start(*options):
        r = cli("start", "qwen", "--port", port, *options, PATH=path)
        got = started()
        cli("stop")
        return r, got

    plain = ["rusting", "run", "--port", port]
    write(tuned, "GeForce GTX 1660", "--kv q4")
    r, got = start()
    check("qwen: settings of another card are not used", r.returncode == 0 and got == plain and "another card (GeForce GTX 1660)" in r.stdout, r.stdout + r.stderr)
    own = d + "/rusting/start-tuned-rtx-2060.sh"
    write(own, "GeForce RTX 2060", "--kv q8")
    r, got = start()
    check("... but the file of this card is", got == ["rusting", "run", "--kv", "q8", "--port", port], r.stdout + r.stderr + str(got))
    os.remove(own)
    write(tuned, "GeForce RTX 2060", "--kv q4 --mtp 2 --draft-min-p 0.5")
    r, got = start("--plain")
    check("qwen: --plain leaves the tuned settings out", got == plain + ["--plain"], r.stdout + r.stderr + str(got))
    r, got = start("--mtp", "0")
    check("qwen: --mtp 0 drops the tuned --draft-min-p only", got == ["rusting", "run", "--kv", "q4", "--mtp", "2", "--port", port, "--mtp", "0"] and "left out" in r.stdout, r.stdout + r.stderr + str(got))
    r, got = start("--dflash")
    check("qwen: --dflash drops the tuned drafts", got == ["rusting", "run", "--kv", "q4", "--port", port, "--dflash"], r.stdout + r.stderr + str(got))
    os.remove(tuned)


def engine_checks(d, env, cli):
    """which engine "start" takes, and its --users, --lora and --keys"""
    env["BUN_ENGINE_ENGINES"] = d + "/engines.json"

    def note(engine, setting, cards=()):
        with open(d + "/engines.json", "w") as f:
            json.dump({"qwen": {"setting": setting, "engine": engine, "cards": list(cards), "gpu": None, "time": "today",
                                "measured": {"strata": {"gen": 20, "prompt": 100}, setting: {"gen": 25, "prompt": 100}}}}, f)

    def begun(*args):
        port = free_port()
        r = cli("start", *args, "--port", port)
        with open(d + "/starts") as f:
            words = json.loads(f.read().splitlines()[-1])
        shown = cli("status").stdout
        cli("stop")
        return r, " ".join(words).replace("--port " + port, "--port P"), shown

    r, words, _ = begun("qwen")
    check("engine: qwen is RustingStrata", r.returncode == 0 and words == "rusting run --port P", r.stdout + r.stderr + words)
    r, words, shown = begun("minicpm-o")
    check("engine: minicpm-o is RustingStrata with its text file", r.returncode == 0 and words.startswith("rusting run --other ")
          and words.endswith("/models/minicpm-o/MiniCPM-o-5_5-Q4_K_M.gguf --port P") and "minicpm-o" in shown, r.stdout + r.stderr + words + shown)
    check("engine: muse too; --llama and options of its launcher mean llama.cpp", begun("muse")[1] == "rusting run --muse --port P" and begun("muse", "--llama")[1] == "muse --port P"
          and begun("muse", "--fast")[1] == "muse --fast --port P" and begun("muse", "--ctx", "8192", "--glimmer15")[1] == "muse --port P --ctx 8192 --glimmer15")
    note("tandem", "llama.cpp, tandem")
    r, words, shown = begun("qwen")
    check("engine: another one that was measured to be faster is named, not taken", words == "rusting run --port P" and "tandem was faster on this PC" in r.stdout
          and "the fastest of strata 20 / 100" in shown, words + r.stdout + r.stderr + shown)
    check("... --llama, with another window", begun("qwen", "--llama", "--ctx", "65536")[1] == "cluster --llama --mtp --port P --ctx 65536")
    check("... --engine strata", begun("qwen", "--engine", "strata")[1] == "strata run --port P")
    check("... \"start strata\", \"start llama\" and --engine llama are the same", begun("strata")[1] == "strata run --port P" and begun("llama", "--ctx", "65536")[1] == "cluster --llama --mtp --port P --ctx 65536"
          and begun("qwen", "--engine", "llama")[1] == begun("qwen", "--llama")[1] == begun("llama.cpp")[1])
    check("... --engine rusting is RustingStrata, with its own words for users and the card", begun("qwen", "--engine", "rusting")[1] == "rusting run --port P"
          and begun("qwen", "--engine", "rusting", "--users", "2")[1] == "rusting run --port P --parallel 2"
          and begun("qwen", "--engine", "rusting", "--gpu", "1")[1] == "rusting run --port P --main 1"
          and begun("rusting", "--gpu", "0,1")[1] == "rusting run --port P --cards 0,1", begun("qwen", "--engine", "rusting", "--gpu", "1")[1])
    check("... an option only Strata knows means Strata", begun("qwen", "--kv", "q4_0")[1] == "strata run --port P --kv q4_0")
    note("tandem", "llama.cpp, tandem", ["0, another card"])
    r, words, shown = begun("qwen")
    check("... measured with other cards: said in the status", words == "rusting run --port P" and "measured with other cards" in shown, words + shown)
    check("--users: each engine's own word", begun("qwen", "--users", "2")[1] == "rusting run --port P --parallel 2"
          and begun("muse", "--users", "3")[1] == "muse --port P --users 3" and begun("rusting", "--users", "2")[1] == "rusting run --port P --parallel 2")
    adapter = d + "/adapter.gguf"
    open(adapter, "w").close()
    check("--lora goes to llama.cpp", begun("qwen", "--lora", adapter)[1] == "cluster --llama --mtp --ctx 262144 --port P -- --lora " + adapter)
    r = cli("start", "qwen", "--engine", "strata", "--lora", adapter)
    check("--lora on Strata is refused", r.returncode != 0 and "merged" in r.stderr, r.stdout + r.stderr)
    r = cli("start", "embed", "--engine", "strata")
    check("--engine for a model with one engine is refused", r.returncode != 0 and "--engine is for" in r.stderr, r.stdout + r.stderr)


def pool_small_checks(d, env, cli):
    """embed and speak in the pool, and "start MODEL --keys FILE\""""
    env.update(BUN_ENGINE_POOLS=d + "/small-pools.json", POOLS_LAUNCH=env["BUN_ENGINE_LAUNCH"])
    port = free_port()
    with open(d + "/small-pools.json", "w") as f:
        json.dump({"port": int(port), "gpu_pools": {}, "pools": {}}, f)
    with open(d + "/keys.txt", "w") as f:
        f.write("anna sk-anna\n")

    def ask(path, model, key=None):
        req = urllib.request.Request("http://127.0.0.1:%s%s" % (port, path), json.dumps({"model": model, "input": "x"}).encode(),
                                     dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + key} if key else {})))
        try:
            return LOCAL.open(req, timeout=20).status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        r = cli("pool", "add", "speak", "--off")
        check("pool: speak can be added", r.returncode == 0 and "model speak (speak)" in r.stdout, r.stdout + r.stderr)
        r = cli("start", "embed", "--keys", d + "/keys.txt")
        check("start --keys: the model behind the pool's address", r.returncode == 0 and "address : http://127.0.0.1:%s/v1" % port in r.stdout, r.stdout + r.stderr)
        check("... only with a key of the file", ask("/v1/embeddings", "embed") == 401 and ask("/v1/embeddings", "embed", "sk-anna") != 401)
        r = cli("pool", "load", "speak")
        check("pool: embed and speak side by side", r.returncode == 0 and ask("/v1/audio/speech", "speak", "sk-anna") not in (401, 404, 503), r.stdout + r.stderr)
        r = cli("pool", "add", "aitherzeal", "--off")
        check("pool: aitherzeal without a board runs on the fpga engine, on the CPU", r.returncode == 0 and "(fpga), not loaded" in r.stdout, r.stdout + r.stderr)
        cli("pool", "remove", "aitherzeal")
        r = cli("pool", "add", "zeal", "--engine", "board", "--off")
        check("pool: the board engine needs a board", r.returncode != 0 and "needs an FPGA board" in r.stderr, r.stdout + r.stderr)
    finally:
        cli("stop")


def main():
    with tempfile.TemporaryDirectory() as d:
        env = {k: v for k, v in os.environ.items() if k not in ("Q4_HOST", "MUSE_MODEL")}
        env.update(BUN_ENGINE_LAUNCH=shlex.join([sys.executable, os.path.abspath(__file__), "--serve"]), BUN_ENGINE_STATE=d + "/state",
                   STRATA_DIR=d + "/strata", RUSTING_DIR=d + "/rusting", STARTS=d + "/starts", BUN_ENGINE_STOP_WAIT="2", PYTHONDONTWRITEBYTECODE="1")
        os.mkdir(d + "/no-cards")  # this PC's cards must not change what the check expects
        with open(d + "/no-cards/nvidia-smi", "w") as f:
            f.write("#!/bin/sh\nexit 127\n")  # as if there were no nvidia-smi
        os.chmod(d + "/no-cards/nvidia-smi", 0o755)
        env["PATH"] = d + "/no-cards:" + env["PATH"]

        def cli(*args, **more):
            return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *args], env=dict(env, **more), capture_output=True, text=True, timeout=120)

        def started():
            with open(d + "/starts") as f:
                return json.loads(f.read().splitlines()[-1])

        def pids(name):
            with open("%s/state/%s.json" % (d, name)) as f:
                s = json.load(f)
            with open(d + "/starts.child") as f:
                return [s["pid"], int(f.read())]

        r = cli("status")
        check("status before anything: nothing is running", r.returncode == 0 and "nothing is running" in r.stdout, r.stdout + r.stderr)
        port = free_port()
        try:
            r = cli("start", "muse", "--port", port, "--ctx", "4096")
            check("start returns when the server answers", r.returncode == 0 and "ready   : http://127.0.0.1:%s/v1" % port in r.stdout, r.stdout + r.stderr)
            check("the server got its options and the port", started() == ["rusting", "run", "--muse", "--port", port, "--ctx", "4096"], started())
            r = cli("status")
            check("status: ready, with address and process", "muse   ready" in r.stdout and port in r.stdout and "process %d" % pids("muse")[0] in r.stdout, r.stdout)
            r = cli("start", "muse", "--port", free_port())
            check("refused: the same server twice", r.returncode != 0 and "already running" in r.stderr, r.stdout + r.stderr)
            r = cli("start", "qwen", "--port", port)
            check("refused: a port that is taken, naming who has it", r.returncode != 0 and "taken by muse" in r.stderr, r.stdout + r.stderr)
            r = cli("logs")
            check("logs shows the server's output", "stand-in: listening" in r.stdout, r.stdout + r.stderr)
            both = pids("muse")
            r = cli("stop", "muse")
            check("stop ends the server and what it started", "muse   stopped" in r.stdout and not any(map(running, both)), r.stdout + r.stderr)

            r = cli("start", "muse", "--port", free_port(), STANDIN="fail")
            check("a server that does not start: its last lines, an error, nothing left behind",
                  r.returncode == 1 and "not even attention" in r.stdout and "did not start" in r.stderr and not os.path.exists(d + "/state/muse.json"), r.stdout + r.stderr)

            port = free_port()
            r = cli("start", "embed", "--port=" + port, "--no-wait", "--", "--port", "1", STANDIN="loading")
            check("--no-wait returns at once; what is behind \"--\" stays there", r.returncode == 0 and "starting: embed" in r.stdout, r.stdout + r.stderr)
            for _ in range(100):
                if os.path.exists(d + "/starts.child") and "loading" in cli("status").stdout:
                    break
                time.sleep(0.1)
            r = cli("status")
            check("status: loading while the model loads", "embed  loading" in r.stdout and "/v1/embeddings" in r.stdout and started() == ["embed", "--port", port, "--", "--port", "1"], r.stdout)
            cli("stop")

            cli("start", "muse", "--port", free_port(), STANDIN="stubborn")
            both = pids("muse")
            r = cli("stop")
            check("stop kills what does not end by itself", "killing it" in r.stdout and "muse   stopped" in r.stdout and not any(map(running, both)), r.stdout + r.stderr)

            cli("start", "muse", "--port", free_port())
            both = pids("muse")
            os.killpg(both[0], signal.SIGKILL)
            time.sleep(0.5)
            r = cli("status")
            check("status: a server that died is reported", "muse   stopped" in r.stdout and "nothing is running" in r.stdout, r.stdout)
            r = cli("stop")
            check("stop: and forgotten", "had already stopped" in r.stdout and not os.path.exists(d + "/state/muse.json"), r.stdout)

            # a number that the system has given to another program since: this one
            bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
            with open("/proc/sys/kernel/random/boot_id") as f:
                boot = f.read().strip()
            with open(d + "/state/muse.json", "w") as f:
                json.dump({"pid": bystander.pid, "start": 1, "boot": boot, "port": 1, "url": "http://127.0.0.1:1", "time": 0}, f)
            r = cli("stop", "muse")
            check("stop leaves another program with the same number alone", "had already stopped" in r.stdout and bystander.poll() is None, r.stdout + r.stderr)
            bystander.kill()
            bystander.wait()

            os.makedirs(d + "/rusting")
            tuned = d + "/rusting/start-tuned.sh"
            with open(tuned, "w") as f:
                f.write("#!/usr/bin/env bash\n# tuned\n exec %s rusting run --kv q4 \"$@\"\n" % env["BUN_ENGINE_LAUNCH"])
            port = free_port()
            r = cli("start", "qwen", "--port", port, "--ctx", "8192")
            check("qwen: with the settings of rusting tune", r.returncode == 0 and started() == ["rusting", "run", "--kv", "q4", "--port", port, "--ctx", "8192"], r.stdout + r.stderr)
            check("... and says that an older version found them", "by an older version" in r.stdout, r.stdout + r.stderr)
            cli("stop")
            newest = max(int(f.split("-")[0]) for f in os.listdir(ROOT + "/patches/rustingstrata") if f.endswith(".patch"))
            for n, said in ((newest, False), (newest - 1, True)):
                with open(tuned, "w") as f:
                    f.write("#!/usr/bin/env bash\n# writes 30   (patches up to %d)\n exec %s rusting run --kv q4 \"$@\"\n" % (n, env["BUN_ENGINE_LAUNCH"]))
                r = cli("start", "qwen", "--port", port)
                check("... with %d newer patches %s" % (newest - n, "it says so" if said else "nothing is said"), ("before 1 newer patch" in r.stdout) == said and ("were found" in r.stdout) == said, r.stdout + r.stderr)
                cli("stop")
            with open(tuned, "w") as f:
                f.write("#!/usr/bin/env bash\n# tuned\n exec %s rusting run -- --stats \"$@\"\n" % env["BUN_ENGINE_LAUNCH"])
            r = cli("start", "qwen", "--port", port)
            check("qwen: a tuned start with engine options is left out, so that --port arrives", r.returncode == 0 and "not used here" in r.stdout
                  and started() == ["rusting", "run", "--port", port], r.stdout + r.stderr)
            cli("stop")

            card_checks(d, env, cli, started, tuned, port)

            r = cli("start", "muse", "--dry-run", STANDIN="fail")
            check("--dry-run stays in the foreground", r.returncode == 1 and "not even attention" in r.stderr and not os.path.exists(d + "/state/muse.json"), r.stdout + r.stderr)
            for bad in (["start", "x"], ["stop", "x"], ["start", "muse", "--port", "no"], ["start", "ternary"], ["nothing"]):
                r = cli(*bad)
                check("refused: " + " ".join(bad), r.returncode != 0 and "bun-engine:" in r.stderr, r.stdout + r.stderr)
            six_checks(d, env, cli)
            pool_small_checks(d, env, cli)
            terminal_checks(d, env, cli, started)
        finally:
            cli("stop")
        web_checks(d, env, cli)
        service_checks(d, env, cli)
        live_checks()
        chat_checks()
        update_checks(d, env)
        if len(os.sched_getaffinity(0)) < 2:
            print("skip  the pool: needs two physical cores")
        else:
            pool_checks(d, env, cli)
            split_pool_checks(d, env, cli)
    print("[%s] cli" % ("PASS" if ok else "FAIL"))
    raise SystemExit(not ok)


if __name__ == "__main__":
    serve(sys.argv[2:]) if sys.argv[1:2] == ["--serve"] else main()
