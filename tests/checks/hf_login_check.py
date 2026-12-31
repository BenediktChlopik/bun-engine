#!/usr/bin/env python3
"""Check of the user's token of Hugging Face (scripts/tools/hf_login.py): where it is kept, who gets it, what is said when it is refused, the commands and
the web page's /api/hf. Against stand-ins on this PC; nothing is asked on the internet, so nothing here says that huggingface.co answers the same."""
import http.client
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401

import hf_login as L  # noqa: E402
import web  # noqa: E402

KEY, bad = "hf_checktoken1", 0
seen = []  # (server, path, Authorization)


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:600]))


class Site(http.server.BaseHTTPRequestHandler):
    """Hugging Face: "open" for everybody, "gated" only with the token, small files by a redirect on the same server, large ones on another"""

    def log_message(self, *a):
        pass

    def reply(self, code, headers=(), body=b""):
        self.send_response(code)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        key = self.headers.get("Authorization")
        seen.append((self.server.name, self.path, key))
        if self.server.name == "cdn":
            return self.reply(200, body=b"large")
        if key and key != "Bearer " + KEY:
            return self.reply(401, [("X-Error-Message", "Invalid credentials in Authorization header")])
        if self.path == "/api/whoami-v2":
            return self.reply(200 if key else 401, body=json.dumps({"name": "somebody", "auth": {"accessToken": {"role": "read"}}}).encode())
        if self.path.startswith("/own/gated/") and not key:
            return self.reply(401, [("X-Error-Code", "GatedRepo")])
        if self.path.endswith("/small"):
            return self.reply(307, [("Location", "/own/gated/kept")])
        if self.path.endswith("/large"):
            return self.reply(302, [("Location", self.server.other + "/file")])
        self.reply(200, body=b"here")


def stand_in(name, other=""):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    server.name, server.other = name, other
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, "http://127.0.0.1:%d" % server.server_port


def where(d):
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HOME", "XDG_CACHE_HOME", "HF_STORED_TOKENS_PATH", "HF_ENDPOINT"):
        os.environ.pop(k, None)
    os.environ.update(HOME=d, no_proxy="127.0.0.1", BUN_ENGINE_STATE=d + "/state", PYTHONDONTWRITEBYTECODE="1")
    check("kept where Hugging Face keeps it", L.token_file() == d + "/.cache/huggingface/token", L.token_file())
    os.environ["XDG_CACHE_HOME"] = d + "/c"
    check("... also with XDG_CACHE_HOME", L.token_file() == d + "/c/huggingface/token", L.token_file())
    os.environ["HF_HOME"] = d + "/h"
    check("... and HF_HOME", L.token_file() == d + "/h/token" and L.token() == "", L.token_file())
    L.save(KEY)
    check("saved: readable for its owner only, nothing else left beside it", os.stat(L.token_file()).st_mode & 0o777 == 0o600 and L.token() == KEY and os.listdir(d + "/h") == ["token"])
    os.environ["HF_TOKEN"] = "hf_fromshell1"
    check("the variable HF_TOKEN goes before the file", L.token() == "hf_fromshell1")
    os.environ["HF_TOKEN"] = "hf_two\nlines"
    check("... one that cannot be a header counts as none, so that no error shows it", L.token() == "")
    del os.environ["HF_TOKEN"]


def who_gets_it(site, cdn):
    seen.clear()
    with L.urlopen(site + "/own/open/file") as r:
        check("a public file is asked for without the token", r.read() == b"here" and [k for _, _, k in seen] == [None], seen)
    seen.clear()
    with L.urlopen(site + "/own/gated/small") as r:
        check("refused without it: once more with it, and a redirect on the same server keeps it", r.read() == b"here" and [k for _, _, k in seen] == [None, "Bearer " + KEY, "Bearer " + KEY], seen)
    seen.clear()
    with L.urlopen(site + "/own/gated/large") as r:
        check("... a redirect to another server does not get it", r.read() == b"large" and seen[-1][0] == "cdn" and seen[-1][2] is None, seen)
    seen.clear()
    with L.send(cdn + "/file", KEY) as r:
        check("... nor does an address that is not Hugging Face's", r.read() == b"large" and seen[0][2] is None, seen)


def words(site):
    L.remove()
    text = L.refused("own/gated")
    check("no token: in plain words, with the model's page, where to make one and how to save it", all(x in text for x in (site + "/own/gated", L.TOKENS, "bin/bun-engine hf login")), text)
    L.save("hf_wrongtoken")
    text = L.refused("own/gated")
    check("a wrong token: said so, not shown", "does not accept your token" in text and "hf_wrong" not in text, text)
    with L.urlopen(site + "/own/open/file") as r:
        check("... and a public file still comes", r.read() == b"here")
    check("terms not accepted (403 with a token)", "Accept the terms at %s/own/gated" % site in L.why(403, {"X-Error-Code": "GatedRepo"}, "own/gated"))
    check("a wrong token is not saved", L.sign_in("hf_wrongtoken2")[0] is False and L.token() == "hf_wrongtoken")
    check("... nor anything that is none", L.sign_in("password123")[0] is False and L.sign_in("hf_a b")[0] is False and L.token() == "hf_wrongtoken")
    ok, message, name = L.sign_in("  %s\n" % KEY)
    check("a good one is saved and Hugging Face names the account", ok and name == "somebody" and L.token() == KEY and KEY not in message, message)
    check("check: accepted, and the model's files can be fetched", L.status("own/gated")[0] is True, L.status("own/gated"))
    os.chmod(L.token_file(), 0o644)
    check("... a file that others can read is closed", "only yours" in L.status()[1] and os.stat(L.token_file()).st_mode & 0o777 == 0o600)
    stored = os.path.dirname(L.token_file()) + "/stored_tokens"
    with open(stored, "w") as f:
        f.write("[mine]\nhf_token = %s\n\n[other]\nhf_token = hf_otherother\n" % KEY)
    ok, message = L.remove()
    with open(stored) as f:
        left = f.read()
    check("remove: the file and the copy of \"hf auth login\", not the other tokens", ok and not os.path.exists(L.token_file()) and KEY not in left and "hf_otherother" in left, (message, left))


def commands(d):
    def tool(*args, text=""):
        return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *args], input=text, env=dict(os.environ, BUN_ENGINE_STATE=d + "/state", PYTHONDONTWRITEBYTECODE="1"),
                              capture_output=True, text=True, timeout=60)

    r = tool("hf", "login", KEY)
    check("command: a token as a word is refused and not repeated", r.returncode and KEY not in r.stdout + r.stderr and not os.path.exists(L.token_file()), r.stdout + r.stderr)
    r = tool("hf", "login", text="nonsense\n")
    check("command: read from a pipe, checked before anything is saved", r.returncode and "nothing was saved" in r.stderr, r.stdout + r.stderr)
    r = tool("hf", "check")
    check("command: check without a token says how", r.returncode == 0 and "hf login" in r.stdout, r.stdout + r.stderr)
    L.save(KEY)
    r = tool("hf", "logout")
    check("command: logout removes it", r.returncode == 0 and not os.path.exists(L.token_file()) and KEY not in r.stdout + r.stderr, r.stdout + r.stderr)


def never_another_command():
    """"hf" runs for the page with a LINK. As a link, "logout" would have made it "hf logout": the tool reads the longest command that fits"""
    L.save(KEY)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), web.handler("k" * 24))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for word in ("logout", "login", "check"):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
        c.request("POST", "/api/run", json.dumps({"command": ["hf"], "args": [word]}), {"X-Bun-Key": "k" * 24, "Content-Type": "application/json"})
        r = c.getresponse()
        text = r.read().decode()
        check("page: \"hf\" with the link \"%s\" does not become the command of that name" % word, r.status == 400 and L.token() == KEY, (r.status, text))
    server.shutdown()
    known = web.table()
    hidden = [(c, d) for c in known["commands"] if c["web"] for d in known["commands"] if len(d["words"]) > len(c["words"]) and d["words"][:len(c["words"])] == c["words"]]
    through = [d["words"] for c, d in hidden if not web.command({"command": c["words"], "args": d["words"][len(c["words"]):]}, known)[2]]
    check("... nor does any other command of the page with a word that names a longer one (%d such pairs)" % len(hidden), hidden and not through, through)
    check("... a link still goes through", web.command({"command": ["hf"], "args": ["a/b"], "options": {"json": True}}, known)[0] == ["hf", "a/b", "--json"])
    L.remove()


def page():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), web.handler("k" * 24))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(body=None, key="k" * 24):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
        c.request("GET" if body is None else "POST", "/api/hf", None if body is None else json.dumps(body), {"X-Bun-Key": key, "Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read().decode()

    check("page: nothing without the key", ask(key="x" * 24)[0] == 401 and ask({"do": "save", "token": KEY}, "x" * 24)[0] == 401 and L.token() == "")
    check("page: only whether a token is saved", ask() == (200, '{"set": false}'), ask())
    code, text = ask({"do": "save", "token": KEY})
    check("page: save; the answer holds no token, account or path", code == 200 and L.token() == KEY and json.loads(text)["set"] and not any(x in text for x in (KEY, "somebody", os.environ["HOME"])), text)
    code, text = ask({"do": "check", "repo": "own/gated"})
    check("page: check, also for one model (the voice asks so)", code == 200 and json.loads(text)["ok"] is True and KEY not in text, text)
    check("page: what is no command is refused", [ask(b)[0] for b in ([], {"do": "show"}, {"do": "check", "repo": "../x"}, {"do": "save", "token": 1})] == [400] * 4)
    code, text = ask({"do": "remove"})
    check("page: remove", code == 200 and json.loads(text) == {"set": False, "ok": True, "message": json.loads(text)["message"]} and L.token() == "", text)
    server.shutdown()


def main():
    with tempfile.TemporaryDirectory() as d:
        where(d)
        far, cdn = stand_in("cdn")
        near, site = stand_in("hub", cdn)
        L.SITE, L.TOKENS = site, site + "/settings/tokens"
        who_gets_it(site, cdn)
        words(site)
        commands(d)
        page()
        never_another_command()
        near.shutdown()
        far.shutdown()
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
