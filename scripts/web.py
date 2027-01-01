#!/usr/bin/env python3
"""The web page of bin/bun-engine; start it with "bun-engine web". It shows "status --json" and runs the commands of the tool.

It knows no command of its own: what there is comes from "bun-engine help --json", the tool's table of servers and commands (also the settings of a
cluster's start, "cluster_start", against which every value from the page is checked). After an
update of the tool the running server reads the table again, an open page loads itself again, and a change of this file restarts the
server in place.

It listens on 127.0.0.1 only, or with --lan for the home network, too (never for addresses of the internet). Every request for data or for a
command needs the key from the link ("#..."), and the Host header has to name this PC, so that another web page open in the browser can neither
read nor start anything.
"""
import argparse
import glob
import hmac
import http.client
import ipaddress
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports  # noqa: E402  every standard port, in one place
import front  # noqa: E402  what the servers in front of an engine share
import status_helper  # noqa: E402

SELF = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(SELF))
CLI = [sys.executable, ROOT + "/bin/bun-engine"]
PAGE = ROOT + "/scripts/web.html"
PARTS = ROOT + "/scripts/page/"  # its look and its code; the browser gets one file
STATE = os.environ.get("BUN_ENGINE_STATE") or ROOT + "/runs/cli"  # where the tool writes down what runs
ONE_AT_A_TIME = threading.Lock()  # two commands must not write the pool file at once
TABLE_LOCK = threading.Lock()
table_read = {"stamp": None, "table": None}
STATUS = status_helper.Helper()  # "status --json" without a new Python every 2 s


NAME = socket.gethostname().split(".")[0].lower()
NAMES = {NAME + end for end in ("", ".local", ".lan", ".home", ".home.arpa", ".fritz.box")} if NAME else set()  # what routers call this PC


def key_of(file):
    """the page's key; made once, so that a bookmark keeps working"""
    if not os.path.isfile(file):
        os.makedirs(os.path.dirname(file), exist_ok=True)
        with os.fdopen(os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(secrets.token_urlsafe(18))
    with open(file) as f:
        return f.read().strip()


def at_home(address):
    """a private address, or one of a VPN such as Tailscale; nobody from the internet"""
    ip = ipaddress.ip_address(address)
    return ip.is_private or ip.is_loopback or ip in ipaddress.ip_network("100.64.0.0/10")


def voice_port():
    """the port "start voice" was given, if it was another than the usual one"""
    try:
        with open(STATE + "/voice.json") as f:
            return int(json.load(f)["port"])
    except (OSError, ValueError, KeyError, TypeError):
        return ports.VOICE


def cli(args, env=None, text=None):
    """env: variables of the shell that this one command gets on top; text: its standard input (a document or a question must not become a
    word of the command: the process list shows those)"""
    try:
        stdin = {"stdin": subprocess.DEVNULL} if text is None else {"input": text, "encoding": "utf-8"}
        r = subprocess.run(CLI + args, capture_output=True, text=True, errors="replace", timeout=600, **stdin,
                           env=dict(os.environ, **env) if env else None)
    except subprocess.TimeoutExpired:
        return 1, "bun-engine: no answer after 600 s"
    return r.returncode, r.stdout + r.stderr


def table_from():
    """the files the tool's "version" is made of: the tool, its parts in scripts/cli/ (a new one counts at once), the pool, the options and rules of
    "rusting run", the page and this server"""
    return [ROOT + "/bin/bun-engine"] + sorted(glob.glob(ROOT + "/scripts/cli/*.py") + glob.glob(ROOT + "/scripts/pool/pools*.py") + glob.glob(ROOT + "/scripts/launchers/rusting*.py") + glob.glob(PARTS + "*")) + [PAGE, SELF]


def page():
    """web.html with the files of scripts/page/ in the places that name them"""
    def part(m):
        with open(PARTS + m[1], encoding="utf-8") as f:
            return f.read()
    with open(PAGE, encoding="utf-8") as f:
        return re.sub(r"/\* file: ([a-z0-9]+\.(?:css|js)) \*/", part, f.read())


def table():
    """the tool's servers and commands, read again when one of its files has changed"""
    with TABLE_LOCK:
        stamp = tuple((f, os.stat(f).st_mtime_ns) for f in table_from())
        if table_read["stamp"] != stamp:
            code, out = cli(["help", "--json"])
            if code:
                raise RuntimeError(out)
            table_read.update(stamp=stamp, table=json.loads(out))
        return table_read["table"]


def words_only(value):
    return isinstance(value, list) and all(isinstance(a, str) and len(a) < 500 for a in value)


def command(body, known):
    """(arguments for the tool, only reads, None) or (None, False, why not). body: {"command": words, "args": [...],
    "options": {name: value or true}, "extra": "text for the server or engine"}; only what the table offers to the page passes"""
    def no(why):
        return None, False, why

    words, args, options, extra = body.get("command"), body.get("args", []), body.get("options", {}), body.get("extra", "")
    if not (words_only(words) and words_only(args) and isinstance(options, dict) and isinstance(extra, str)):
        return no("command and args: lists of words; options: an object; extra: text")
    c = next((c for c in known["commands"] if c["words"] == words and c["web"]), None)
    if c is None:
        return no("this page does not run that")

    names = [a for a in c["args"] if a.get("web", True)]
    first = names[0] if names else None
    if any(not a or a.startswith("-") for a in args):
        return no("a name cannot be empty or begin with \"-\"")
    if (args and not first) or (first and (len(args) < sum(a["required"] for a in names) or (len(args) > len(names) and not names[-1]["many"]))):
        return no("that is not the number of names this takes")
    server = None
    if first and first["from"] == "servers":
        # always one name, so that "stop" without one cannot end this web server too
        server = known["servers"].get(args[0]) if args else None
        if server is None or not (server.get("web", True) or c["reads"]):
            return no("this page does not do that with this server")

    offered = {o["name"]: o for o in c["options"] if o["web"]}
    flags = ["--no-wait"] if any(o["name"] == "no-wait" for o in c["options"]) else []  # the page shows the state as it changes
    for name, value in options.items():
        o = offered.get(name)
        if o is None or (o["value"] is None) != (value is True) or not (value is True or (isinstance(value, str) and len(value) < (20001 if o.get("long") else 500))):
            return no("no such option here: " + name)
        flags.append("--" + name if value is True else "--%s=%s" % (name, value))

    try:
        extra = shlex.split(extra)
    except ValueError as e:
        return no("extra: %s" % e)
    if extra and not (c["extra"] == "engine" or (c["extra"] == "server" and server and server.get("options"))):
        return no("no further options here")
    if extra and c["extra"] == "engine":
        extra = ["--"] + extra
    argv = words + args + flags + extra
    # the tool runs the longest command that the words name: a name such as "logout" must not turn "hf LINK" into "hf logout", which is not for the page
    if any(len(d["words"]) > len(words) and argv[:len(d["words"])] == d["words"] for d in known["commands"]):
        return no("this page does not run that")
    return argv, c["reads"], None


def input_of(body, args):
    """(the standard input of the command or None, None) or (None, why not): "input" goes only to a command that says it reads it (--stdin)"""
    text = body.get("input")
    if text is None:
        return None, None
    if not isinstance(text, str) or "--stdin" not in args:
        return None, "input: a text, for a command with the option \"stdin\""
    try:
        text.encode("utf-8")
    except UnicodeError:
        return None, "input: not text"
    return text, None


def checked(f, value):
    """VALUE of the field F of a cluster start (scripts/cli/cli_cluster_start.py) as the words it holds, or None: not possible"""
    if f["type"] == "flag":
        return [] if value is True else None
    if not isinstance(value, str) or len(value) > 499:
        return None
    if f["type"] == "choice":
        return [value] if value and value in [c["value"] for c in f["choices"]] else None
    if f["type"] in ("int", "float"):
        form = r"\d{1,9}" if f["type"] == "int" else r"\d{1,9}(\.\d{1,6})?"
        return [value] if re.fullmatch(form, value, re.ASCII) and f["low"] <= float(value) <= f["high"] else None
    words = value.split() if f["many"] else [value]
    ok = 0 < len(words) <= max(f["many"], 1) and all(re.fullmatch(f["form"], w, re.ASCII) and not w.startswith("-") and not any(c.isspace() for c in w) for w in words)
    return words if ok else None


def cluster_words(kind, values):
    """(words behind "start cluster", variables of the shell, None) or (None, None, why not). kind: an entry of "cluster_start" of "help --json" """
    unknown = set(values) - {f["id"] for f in kind["fields"]}
    if unknown:
        return None, None, "no such setting of a cluster: " + ", ".join(sorted(unknown))[:200]
    words, env = [], {}
    for f in kind["fields"]:
        if f["id"] not in values:
            if f.get("required"):
                return None, None, f["label"] + ": it is needed"
            words += [f["flag"]] if f.get("always") else []
            continue
        got = checked(f, values[f["id"]])
        if got is None:
            return None, None, "not a possible value: " + f["label"]
        if f["type"] == "flag":
            words += f["words"]
        elif f.get("env"):
            env[f["env"]] = got[0]
        elif f["type"] == "choice":
            words += next(c["words"] for c in f["choices"] if c["value"] == got[0])
        else:
            words += [w for v in got for w in (f["flag"], v)]
    return kind["lead"] + (words or kind["bare"]), env, None


def cluster_command(body, known):
    """(arguments for the tool, variables of the shell, None) or (None, None, why not): "start cluster" with the settings of the card "Start a cluster".
    body: {"command": ["start"], "args": ["cluster"], "options": {"dry-run": true} or {}, "cluster": {"kind": id, "values": {field: value}}}"""
    got = body.get("cluster")
    kind = next((k for k in known["cluster_start"] if isinstance(got, dict) and k["id"] == got.get("kind")), None)
    if body.get("command") != ["start"] or body.get("args") != ["cluster"] or body.get("extra") or kind is None or not isinstance(got.get("values"), dict):
        return None, None, "cluster: only for \"start cluster\", with a kind and its values, and no further options"
    argv, _, why = command(dict(body, extra=""), known)
    if why or set(body.get("options", {})) - {"dry-run"}:
        return None, None, why or "cluster: \"dry-run\" is the only option"
    words, env, why = cluster_words(kind, got["values"])
    return (None, None, why) if why else (argv + words, env, None)


def names_freellm(body):
    """does a command of the page name FreeLLM: the word, the name that its entry has in the cluster, or an agent whose model that entry is? Anywhere: as a
    server, a task, a model, in an agent's settings. Such a command is for the PC itself alone, because what it starts or changes sends chats out of this PC"""
    names = {"freellm"}
    try:
        with open(os.environ.get("BUN_ENGINE_POOLS") or ROOT + "/runs/pools.json") as f:
            cfg = json.load(f)
        names |= {n for n, p in cfg["pools"].items() if isinstance(p, dict) and "external" in p}
        names |= {n for n, a in (cfg.get("agents") or {}).items() if isinstance(a, dict) and a.get("model") in names}  # asked by its own name, it answers from there
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        pass
    said = json.dumps([body.get(k) for k in ("command", "args", "options", "extra", "cluster", "input")], ensure_ascii=False).lower()
    # a name as the text above holds it, and as a word of its own: an agent called "a" does not close the page
    return "freellm" in said or any(re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(json.dumps(n, ensure_ascii=False)[1:-1].lower()), said) for n in names if n)


def freellm_words(data):
    """(the words behind "freellm", the key for its standard input or None) of a request of the tab, or (None, None)"""
    try:
        body = json.loads(data)
        what, name, key, chats, people, label, wait = (body.get(k, "") for k in ("do", "provider", "key", "chats", "for", "label", "wait"))
        if not all(isinstance(x, str) for x in (what, name, key, chats, people, label, wait)):
            return None, None
    except (ValueError, AttributeError):
        return None, None
    if what in ("on", "off", "check", "key", "remove") and re.fullmatch(r"[a-z][a-z0-9-]{0,30}", name) and re.fullmatch(r"(?:[\w.@+][\w .@+-]{0,23})?", label):
        words = {"remove": ["key", name, "--remove"]}.get(what, [what, name])  # the label names one of several keys; it is never the key (at most 24 signs)
        return words + (["--label=" + label] if label and what in ("check", "key", "remove") else []), key if what == "key" else None
    if what == "cluster" and chats in ("", *"12345678") and re.fullmatch(r"\d{0,3}", wait) and re.fullmatch(r"[\w.@ ,-]{0,200}", people) and not people.startswith("-"):
        return ["cluster", "--no-wait"] + (["--chats=" + chats] if chats else []) + (["--for=" + people] if people.strip(" ,") else []) + (["--wait=" + wait] if wait else []), None  # empty: who may, as before
    if what == "uncluster":
        return ["cluster", "--remove", "--no-wait"], None
    return None, None


class Handler(BaseHTTPRequestHandler):
    """the page, /health, /api/spec, /api/state, /api/run, /api/voice (the page "Voice") and /api/hf (the token of Hugging Face, which must not become a
    command's word: the process list shows those). key and lan are those of the server: handler() sets them"""
    protocol_version = "HTTP/1.1"
    timeout = 60
    key, lan = "", False

    def log_message(self, *a):
        pass

    def send(self, code, kind, data):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                                    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def answer(self, code, value):
        self.send(code, "application/json", json.dumps(value).encode())

    def refuse(self, code, text):
        self.close_connection = True  # an unread body must not be taken for the next request
        self.answer(code, {"error": text})

    def local(self):
        """the name the browser used has to be this PC; a foreign name that resolves to its address is turned away"""
        try:
            host = urlsplit("//" + self.headers.get("Host", "")).hostname
        except ValueError:
            return False
        if host in ("127.0.0.1", "localhost", "::1"):
            return True
        # --lan: the address of this PC that was asked, or its name
        return self.lan and at_home(self.client_address[0]) and (host == self.connection.getsockname()[0] or host in NAMES)

    def at_pc(self):
        """the browser is on this PC itself (--lan lets others in), also through a server here that says for whom it forwards"""
        came = [self.client_address[0]] + [a.strip() for v in self.headers.get_all("X-Forwarded-For") or [] for a in v.split(",") if a.strip()]
        try:
            return all(ipaddress.ip_address(a).is_loopback for a in came)
        except ValueError:
            return False

    def allowed(self):
        return hmac.compare_digest(self.headers.get("X-Bun-Key", "").encode(), self.key.encode())

    def hf_login(self, data=None):
        """whether a token is saved, and save, check or remove it. No answer holds the token, a path or the account's name"""
        import hf_login
        if data is None:
            return self.answer(200, {"set": bool(hf_login.token())})
        try:
            body = json.loads(data)
            what, key, repo = body.get("do"), body.get("token", ""), body.get("repo", "")
            if what not in ("save", "check", "remove") or not isinstance(key, str) or not isinstance(repo, str) or (repo and not re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", repo)):
                raise ValueError
        except (ValueError, AttributeError):
            return self.refuse(400, "not a command")
        if what != "check" and not ipaddress.ip_address(self.client_address[0]).is_loopback:  # --lan is plain http: a token would cross the network readable
            return self.refuse(403, "only on the PC itself: open the page there, or in its terminal: bin/bun-engine hf login")
        with ONE_AT_A_TIME:
            if what == "save":
                ok, message = hf_login.sign_in(key)[:2]
            else:
                ok, message = hf_login.remove() if what == "remove" else hf_login.status(repo)[:2]
        self.answer(200, {"set": bool(hf_login.token()), "ok": ok, "message": message})

    def freellm(self, data=None):
        """the tab "FreeLLM" (#144): what is on and what was used; switch a provider, save, check or remove a key of it, put it into the cluster. Only at the
        PC itself: a key must not cross a network in plain text, and nobody else gets to send anything out of this PC. A key goes to the command's
        standard input"""
        if not self.at_pc():
            return self.refuse(403, "only on the PC itself: open the page there, or in its terminal: bin/bun-engine freellm")
        if data is None:
            code, out = cli(["freellm", "--json"])
            return self.refuse(500, out) if code else self.send(200, "application/json", out.encode())
        args, key = freellm_words(data)
        if args is None:
            return self.refuse(400, "not a command")
        with ONE_AT_A_TIME:
            code, out = cli(["freellm"] + args, None, key)
        self.answer(200, {"ok": code == 0, "message": out.strip()[-1500:]})

    def voice(self, data=None):
        """the page "Voice": what it sends goes on to "start voice" on this PC, and the answer comes back as it is made"""
        c = http.client.HTTPConnection("127.0.0.1", voice_port(), timeout=600)
        try:
            came = front.forwarded(self.client_address[0], self.headers)  # --lan: a server behind keeps your sources and memory from another device
            c.request("GET" if data is None else "POST", "/voice/state" if data is None else "/voice/turn", data, dict(came, **{"Content-Type": "application/json"}))
            r = c.getresponse()
            if r.status != 200:
                return self.refuse(502, r.read(300).decode(errors="replace"))
            self.close_connection = True  # no length: the answer ends with the connection
            self.send_response(200)
            for name, value in (("Content-Type", r.getheader("Content-Type")), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Connection", "close")):
                self.send_header(name, value)
            self.end_headers()
            while piece := r.read1(65536):
                self.wfile.write(piece)
                self.wfile.flush()
        except (ConnectionRefusedError, TimeoutError, http.client.HTTPException):
            self.refuse(503, "the voice assistant does not answer: is it started?")
        except OSError:  # the browser hung up
            self.close_connection = True
        finally:
            c.close()

    def do_GET(self):
        url = urlsplit(self.path)
        if not self.local():
            return self.refuse(403, "open this page with the link that \"bun-engine web\" prints")
        if url.path == "/health":
            return self.answer(200, {"status": "ok"})
        if url.path == "/":
            return self.send(200, "text/html; charset=utf-8", page().encode())
        if not self.allowed():
            return self.refuse(401, "the key is missing: use the link that \"bun-engine web\" prints")
        if url.path == "/api/spec":
            try:
                return self.answer(200, table())
            except (OSError, RuntimeError, ValueError) as e:
                return self.refuse(500, str(e))
        if url.path == "/api/state":
            code, out = STATUS.status() or cli(["status", "--json"])
            if code:
                return self.refuse(500, out)
            return self.send(200, "application/json", out.encode())
        if url.path == "/api/voice":
            return self.voice()
        if url.path == "/api/hf":
            return self.hf_login()
        if url.path == "/api/freellm":
            return self.freellm()
        self.refuse(404, "not here")

    def do_POST(self):
        if not self.local() or not self.allowed():
            return self.refuse(401, "the key is missing: use the link that \"bun-engine web\" prints")
        n = self.headers.get("Content-Length", "")
        most = {"/api/run": 8 * 2**20, "/api/voice": 24 * 2**20, "/api/hf": 4096, "/api/freellm": 4096}.get(self.path, 0)  # a recording is larger than a command
        if not most or self.headers.get("Content-Type", "").split(";")[0] != "application/json" or not n.isdigit() or int(n) > most:
            return self.refuse(400, "not a command")
        if self.path == "/api/voice":
            return self.voice(self.rfile.read(int(n)))
        if self.path == "/api/hf":
            return self.hf_login(self.rfile.read(int(n)))
        if self.path == "/api/freellm":
            return self.freellm(self.rfile.read(int(n)))
        try:
            body = json.loads(self.rfile.read(int(n)))
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self.refuse(400, "not a JSON object")
        if int(n) > 65536 and "input" not in body:  # only a text for a command's standard input may be long
            return self.refuse(400, "not a command")
        words = body.get("command")
        if not self.at_pc() and names_freellm(body):
            return self.refuse(403, "FreeLLM sends what is asked out of this PC: it is set up, started and named only on the PC itself")
        if isinstance(words, list) and words[:1] == ["sources"] and not self.at_pc():
            return self.refuse(403, "your sources are only shown on the PC itself: open the page there")
        env = None
        try:
            if "cluster" in body:
                (args, env, why), reads = cluster_command(body, table()), False
            else:
                args, reads, why = command(body, table())
        except (OSError, RuntimeError, ValueError) as e:
            return self.refuse(500, str(e))
        text, why = (None, why) if why else input_of(body, args)
        if why:
            return self.refuse(400, why)
        if reads:  # a log can be read while another command runs
            return self.ran(args, text=text)
        with ONE_AT_A_TIME:  # answered inside, so that a restart after an update cannot swallow the answer
            self.ran(args, env, text)

    def ran(self, args, env=None, text=None):
        code, out = cli(args, env, text)
        shown = "".join("%s=%s " % (k, shlex.quote(v)) for k, v in (env or {}).items())
        self.answer(200, {"code": code, "command": shown + "bun-engine " + shlex.join(args), "output": out})


def handler(key, lan=False):
    return type("Handler", (Handler,), {"key": key, "lan": lan})


def nightshift():
    """every minute: the night shift starts if its switch is on and it is due, and so does an update by itself. The tool decides; most times there is
    nothing to do"""
    sender = None
    while True:
        time.sleep(float(os.environ.get("NIGHT_MINUTE", 60)))
        with ONE_AT_A_TIME:
            subprocess.run(CLI + ["nightshift", "auto"], stdin=subprocess.DEVNULL, capture_output=True)
        subprocess.run(CLI + ["autoupdate", "auto"], stdin=subprocess.DEVNULL, capture_output=True)  # not under the lock: it may ask GitHub
        subprocess.run(CLI + ["tuneupdate", "auto"], stdin=subprocess.DEVNULL, capture_output=True)  # does nothing unless "tuneupdate on"
        if sender is None or sender.poll() is not None:  # a git push; nothing unless switched on. Not waited for: it may wait for its turn
            sender = subprocess.Popen(CLI + ["telemetry", "send", "auto"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def follow_updates(stamp):
    """after an update of this file the server starts again as the same process, so "bun-engine status" and "stop" still find it"""
    seen = stamp
    while True:
        time.sleep(1)
        try:
            now = os.stat(SELF).st_mtime_ns
            if now == stamp or now != seen:  # unchanged, or still being written
                seen = now
                continue
            with open(SELF) as f:
                compile(f.read(), SELF, "exec")
        except (OSError, SyntaxError, ValueError):
            continue  # half written or broken: keep running as before
        with ONE_AT_A_TIME:  # not in the middle of a command
            print("web: scripts/web.py has changed, starting again", flush=True)
            STATUS.stop()
            os.execv(sys.executable, [sys.executable] + sys.argv)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=ports.WEB)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--lan", action="store_true", help="for other devices in the home network, too")
    ap.add_argument("--state", help="as a systemd service: writes here what \"bun-engine status\" wants to know")
    a = ap.parse_args()
    key = key_of(a.key_file)
    if len(key) < 16:
        sys.exit("web: the key in %s is too short; delete the file and start again" % a.key_file)

    class Server(ThreadingHTTPServer):
        daemon_threads = True

    server = Server(("0.0.0.0" if a.lan else "127.0.0.1", a.port), handler(key, a.lan))
    if a.state:
        with open("/proc/self/stat") as f:
            start = int(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot = f.read().strip()
        with open(a.state + ".new", "w") as f:
            json.dump({"pid": os.getpid(), "start": start, "boot": boot, "port": a.port, "url": "http://127.0.0.1:%d" % a.port, "time": time.time(),
                       "command": shlex.join(sys.argv), "engine": None, "service": True}, f, indent=1)
        os.replace(a.state + ".new", a.state)
    if a.state:  # what is to start with the PC; the tool knows whether that was done already. A process of its own: it goes on if this one ends
        subprocess.Popen(CLI + ["autostart", "run"], stdin=subprocess.DEVNULL, start_new_session=True)
    threading.Thread(target=follow_updates, args=(os.stat(SELF).st_mtime_ns,), daemon=True).start()
    threading.Thread(target=nightshift, daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
