#!/usr/bin/env python3
"""Check of the sources as embedding databases: the words of "bun-engine sources" (scripts/servers/sources_more.py), search and the JEPA connector over
HTTP (diet_vectors.py), their settings, and what the web page may do with them (page "Embeddings"). The chat model and the embedding model are stand-ins.
Without numpy (as on GitHub) the connector can only say so: what it does after it has learned is not checked then.
python3 tests/checks/vectors_check.py"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT + "/scripts")
sys.path.insert(0, HERE)
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import diet_check  # noqa: E402  its check(), port() and stand-in of the chat model
import sources_check as stand  # noqa: E402  the stand-in of the embedding model, and how a diet is started and asked

check, port, request = diet_check.check, diet_check.port, stand.request
SECRET = "quetzal"  # stands in documents and questions, and must be in no log
NUMPY = importlib.util.find_spec("numpy") is not None  # diet_jepa.py needs it


def tool(env, *args, text=None):
    return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "sources", *args], env=env, input=text, capture_output=True, text=True, timeout=120,
                          stdin=subprocess.DEVNULL if text is None else None)


def listed(env):
    return {s["name"]: s for s in json.loads(tool(env, "list", "--json").stdout)["sources"]}


def key_in(run):
    return next((x.split()[-1] for x in run.stdout.splitlines() if x.startswith("key")), "")


def command_checks(env, d):
    folder = env["SOURCES_DIR"]
    r = tool(env, "add", "notes")
    key = key_in(r)
    check("add: a new database with a key", r.returncode == 0 and key.startswith("src-"), r.stdout + r.stderr)
    r = tool(env, "put", "notes", "--doc=port.md", "--stdin", text="The harbour port is open from 6:15. %s\n" % SECRET)
    check("put: the text of standard input", r.returncode == 0 and "1 document written" in r.stdout, r.stdout + r.stderr)
    for name, data in (("rope.py", b"def anchor():\n    return 'rope'\n"), ("keeper.md", b"The lighthouse keeper is called Ada."), ("blob.bin", b"a\x00b"), ("latin.txt", b"\xe9t\xe9")):
        with open(d + "/" + name, "wb") as f:
            f.write(data)
    r = tool(env, "put", "notes", d + "/rope.py", d + "/keeper.md")
    check("put: files, each under its name", r.returncode == 0 and listed(env)["notes"]["documents"] == 3, r.stdout + r.stderr)
    r, s = tool(env, "put", "notes", d + "/blob.bin"), tool(env, "put", "notes", d + "/latin.txt")
    check("... what is not text is refused", r.returncode != 0 and s.returncode != 0 and listed(env)["notes"]["documents"] == 3, r.stderr + s.stderr)
    r = tool(env, "show", "notes", "--json")
    check("show: the documents", [x["doc"] for x in json.loads(r.stdout)] == ["keeper.md", "port.md", "rope.py"], r.stdout + r.stderr)
    r = tool(env, "show", "notes", "--doc", "rope.py")
    check("show --doc: its text", "def anchor" in r.stdout, r.stdout + r.stderr)
    r = tool(env, "search", "notes", "lighthouse", "keeper")
    check("search: several words, by words without an embedding model", r.returncode == 0 and "keeper.md" in r.stdout and "rope" not in r.stdout and "by words" in r.stdout, r.stdout + r.stderr)
    r = tool(env, "search", "notes", "--stdin", "--json", "--embed-port", str(port()), text="lighthouse keeper")
    check("search --stdin --json", r.returncode == 0 and json.loads(r.stdout)["hits"][0]["source"] == "keeper.md", r.stdout + r.stderr)
    r = tool(env, "drop", "notes", "--doc", "rope.py")
    check("drop: one document", r.returncode == 0 and listed(env)["notes"]["documents"] == 2 and tool(env, "drop", "notes", "--doc", "no").returncode != 0, r.stdout + r.stderr)
    tool(env, "put", "notes", "--doc=esc.txt", "--stdin", text="red \x1b[31m alarm\r\n")
    r = tool(env, "show", "notes", "--doc", "esc.txt")
    check("show: a text cannot steer the terminal", "alarm" in r.stdout and "\x1b" not in r.stdout, repr(r.stdout))
    tool(env, "drop", "notes", "--doc", "esc.txt")
    setting_checks(env, key)
    check("only the owner reads them", all(os.stat(folder + "/" + n).st_mode & 0o77 == 0 for n in ("sources.json", "sources.sqlite")) and os.stat(folder).st_mode & 0o77 == 0)


def setting_checks(env, key):
    r = tool(env, "set", "notes", "--hits", "2", "--least", "0.2", "--tokens", "300")
    one = listed(env)["notes"]
    check("set: hits, score and tokens of one database", r.returncode == 0 and (one["hits"], one["least"], one["tokens"]) == (2, 0.2, 300), (r.stdout + r.stderr, one))
    for bad in (("--hits", "0"), ("--hits", "999"), ("--least", "nan"), ("--least", "7"), ("--tokens", "5"), ("--tokens", "many")):
        check("... refused: %s %s" % bad, tool(env, "set", "notes", *bad).returncode != 0)
    tool(env, "set", "notes", "--hits", "default", "--least", "default", "--tokens", "default")
    one = listed(env)["notes"]
    check("... and taken back", (one["hits"], one["least"], one["tokens"]) == (None, None, None), one)
    r = tool(env, "list", "--json")
    check("list --json never has a key", key not in r.stdout and "src-" not in r.stdout, r.stdout)
    new = key_in(tool(env, "renew", "notes"))
    check("renew: another key, and \"key\" prints it", new.startswith("src-") and new != key and tool(env, "key", "notes").stdout.strip() == new, new)
    check("... a tool that is asked has none", tool(env, "add", "far", "--url", "http://127.0.0.1:9/s").returncode == 0 and tool(env, "renew", "far").returncode != 0
          and tool(env, "put", "far", "--doc=a", "--stdin", text="x").returncode != 0)
    tool(env, "remove", "far")


def asked(base, action, body, key, name="notes", **headers):
    """(status, answer) of the database API"""
    code, answer = request(base, "/v1/sources/%s/%s" % (name, action), body, Authorization="Bearer " + key, **headers)
    try:
        return code, json.loads(answer)
    except ValueError:
        return code, answer


def who_may_ask(base, key, other):
    ask = {"query": "lighthouse keeper"}
    for action, body in (("search", ask), ("jepa", {"texts": ["a"]})):
        check("%s: no key, a wrong one and another database's are refused" % action,
              [request(base, "/v1/sources/notes/" + action, body)[0], asked(base, action, body, "nonsense")[0], asked(base, action, body, other)[0]] == [401, 401, 401])
        check("... so is a web page of another site, and another PC behind a server of ours",
              asked(base, action, body, key, Origin="http://evil.example")[0] == 403 and asked(base, action, body, key, Host="evil.example")[0] == 403
              and asked(base, action, body, key, **{"X-Forwarded-For": "192.168.1.9"})[0] == 403)


def search_checks(base, key, env):
    code, got = asked(base, "search", {"query": "lighthouse keeper"}, key)
    check("search: what the database has for a question, by meaning", code == 200 and got["by"] == "meaning" and got["pending"] == 0 and got["hits"][0]["source"] == "keeper.md"
          and set(got["hits"][0]) == {"source", "text", "score"}, got)
    tool(env, "set", "notes", "--least", "0.1")
    code, got = asked(base, "search", {"query": "harbour port lighthouse keeper", "k": 1}, key)
    check("... k hits at most", code == 200 and len(got["hits"]) == 1, got)
    tool(env, "set", "notes", "--hits", "1")
    one = asked(base, "search", {"query": "harbour port lighthouse keeper"}, key)[1]
    tool(env, "set", "notes", "--hits", "default", "--least", "1.9")
    none = asked(base, "search", {"query": "harbour port lighthouse keeper"}, key)[1]
    tool(env, "set", "notes", "--least", "0.1")
    both = asked(base, "search", {"query": "harbour port lighthouse keeper"}, key)[1]
    check("... the database's own settings count at once", len(one["hits"]) == 1 and none["hits"] == [] and len(both["hits"]) == 2, (one, none, both))
    for bad in ({}, {"query": ""}, {"query": 3}, {"query": "a", "k": 0}, {"query": "a", "k": "8"}, [1]):
        check("... refused: %s" % bad, asked(base, "search", bad, key)[0] == 400, bad)
    tool(env, "set", "notes", "--least", "default")
    check("no other words behind the name", asked(base, "drop", {}, key)[0] == 404 and request(base, "/v1/sources/notes/search", method="DELETE", Authorization="Bearer " + key)[0] == 404
          and listed(env)["notes"]["documents"] == 2)


def connector_silent(base, key):
    code, got = asked(base, "jepa", {"texts": ["install packages"], "query": "lighthouse keeper"}, key)
    check("jepa: names itself a heuristic and is silent before it has learned; the search goes on", code == 200 and "not a trained JEPA" in got["method"] and got["ready"] is False
          and got["next"] is None and got["state"].startswith("learning" if NUMPY else "needs numpy") and got["hits"][0]["source"] == "keeper.md", got)
    code, got = asked(base, "jepa", {"texts": ["install packages"]}, key)
    check("... without a question nothing is guessed at", code == 200 and got["hits"] == [] and got["by"] == "none", got)
    for bad in ({}, {"texts": []}, {"texts": "a"}, {"texts": [""]}, {"texts": ["a"] * 65}, {"texts": ["a"], "query": ""}):
        check("... refused: %s" % str(bad)[:60], asked(base, "jepa", bad, key)[0] == 400)


def connector_at_work(base, key, env):
    for doc, text in (("a-test.md", "atlas port test results"), ("b-conf.md", "atlas port configure settings"), ("far.md", "configure settings only")):
        tool(env, "put", "notes", "--doc=" + doc, "--stdin", text=text)
    stand.embedded(env["SOURCES_DIR"])
    if not NUMPY:
        asked(base, "jepa", {"texts": ["install packages " + SECRET], "query": "atlas port?"}, key)  # the caller checks that nothing of it is kept
        return print("--    jepa at work: not checked, numpy is missing")
    before = asked(base, "search", {"query": "atlas port?"}, key)[1]["hits"]
    texts = ["install packages " + SECRET]
    code, got = asked(base, "jepa", {"texts": texts, "query": "atlas port?"}, key)
    check("jepa: at work: a predicted next vector", code == 200 and got.get("ready") is True and got["dim"] == 256 and len(got["next"]) == 256, str(got)[:600])
    order, plain = [h["source"] for h in got["hits"]], [h["source"] for h in before]
    check("... it moves what the question found, as for the model: \"configure\" comes after \"install\"", order[0] == "b-conf.md" and plain[0] == "a-test.md" and sorted(order) == sorted(plain), (plain, order))
    code, got = asked(base, "jepa", {"texts": texts, "k": 2}, key)
    check("... without a question: the pieces nearest to the guess", code == 200 and got["by"] == "guess" and len(got["hits"]) == 2 and "configure" in got["hits"][0]["text"], got.get("hits"))


def model_checks(base, env):
    """a database's settings hold for what the model gets, too"""
    ask = {"messages": [{"role": "user", "content": "atlas port configure settings test results"}]}
    every = stand.got(base, "/v1/chat/completions", ask)["messages"][-1]["content"].count("--- source notes")
    tool(env, "set", "notes", "--hits", "1")
    ask = {"messages": [{"role": "user", "content": "atlas port configure settings test results please"}]}
    one = stand.got(base, "/v1/chat/completions", ask)["messages"][-1]["content"].count("--- source notes")
    tool(env, "set", "notes", "--hits", "default")
    check("the model gets at most as many pieces as the database says", every > 1 and one == 1, (every, one))


def diet_checks(model, env, d):
    key, other = tool(env, "key", "notes").stdout.strip(), key_in(tool(env, "add", "other"))
    p, base = stand.start(env, model, "--db", d + "/memory.sqlite")
    try:
        stand.embedded(env["SOURCES_DIR"])
        who_may_ask(base, key, other)
        search_checks(base, key, env)
        connector_silent(base, key)
    finally:
        out = stand.stop(p)
    if NUMPY:
        taught(d, env)
    p, base = stand.start(env, model, "--db", d + "/memory.sqlite")
    try:
        questions = kept(env)
        connector_at_work(base, key, env)
        check("jepa over HTTP keeps nothing of what is sent", kept(env) == questions, (questions, kept(env)))
        model_checks(base, env)
        renewed = key_in(tool(env, "renew", "notes"))
        check("a new key holds at once, the old one no longer", asked(base, "search", {"query": "a"}, key)[0] == 401 and asked(base, "search", {"query": "a"}, renewed)[0] == 200)
    finally:
        out += stand.stop(p)
    check("the log of the diet has no text", SECRET not in out and "atlas" not in out and "lighthouse" not in out and "Traceback" not in out, out[-2000:])


def kept(env):
    import diet_sources
    return sum(map(len, diet_sources.Store(env["SOURCES_DIR"]).chats()))


def taught(d, env):
    """questions of chats as "diet --jepa" would have kept them"""
    import diet_jepa
    import diet_sources
    diet_sources.FOLDER = env["SOURCES_DIR"]
    sources = diet_sources.Sources(lambda texts, timeout=None: [stand.unit(stand.vector(t)) for t in texts], makes=True)
    sources.same_model()
    stand.history(sources, diet_jepa.Jepa, pattern=True)


def web_run(base, key, words, args=(), options=None, text=None, body=None, **headers):
    body = body or {"command": words.split(), "args": list(args), "options": options or {}}
    if text is not None:
        body["input"] = text
    r = urllib.request.Request(base + "/api/run", json.dumps(body).encode(), {"X-Bun-Key": key, "Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(r, timeout=120) as a:
            return a.status, json.loads(a.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def web_checks(env):
    import web
    os.environ.update(env)
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.handler("k" * 24))

    class Away(web.handler("k" * 24, lan=True)):
        """as a browser of the home network would come in"""
        def setup(self):
            super().setup()
            self.client_address = ("192.168.1.9", 5000)

    far = ThreadingHTTPServer(("127.0.0.1", 0), Away)
    for s in (server, far):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    base, key = "http://127.0.0.1:%d" % server.server_port, "k" * 24
    long = "<img src=x onerror=alert(1)> walrus " + "word " * 40000
    code, got = web_run(base, key, "sources put", ["notes"], {"doc": "<b>.md", "stdin": True}, long)
    check("web: a long text goes to the command's standard input, not into its words", code == 200 and got["code"] == 0 and "walrus" not in got["command"], got)
    code, got = web_run(base, key, "sources search", ["notes"], {"stdin": True, "json": True}, "walrus")
    check("web: search", code == 200 and json.loads(got["output"])["hits"][0]["source"] == "<b>.md" and "walrus" not in got["command"], got)
    check("web: a text only for a command that reads it", web_run(base, key, "sources list", text="x")[0] == 400 and web_run(base, key, "sources put", ["notes"], {"doc": "a", "stdin": True}, 5)[0] == 400)
    check("web: a file of this PC cannot be named by an option", web_run(base, key, "sources put", ["notes"], {"file": "/etc/passwd"})[0] == 400)
    r = web_run(base, key, "sources put", ["notes", "/etc/hostname"])
    check("web: put takes no file of this PC as a name", r[0] == 400, r)
    far_base = "http://127.0.0.1:%d" % far.server_port
    check("web open to the home network: nothing of your sources there", [web_run(far_base, key, w, a)[0] for w, a in (("sources list", ()), ("sources key", ("notes",)), ("sources show", ("notes",)))] == [403, 403, 403])
    forwarded = web_run(base, key, "sources key", ["notes"], **{"X-Forwarded-For": "192.168.1.9"})
    claimed = web_run(far_base, key, "sources key", ["notes"], **{"X-Forwarded-For": "127.0.0.1"})
    check("... nor for another PC behind a server on this one, and a made-up address does not help", (forwarded[0], claimed[0]) == (403, 403), (forwarded, claimed))
    odd = [web_run(base, key, "", body=b)[0] for b in ({"command": 5}, {"command": {"a": 1}}, {"command": ["help"], "extra": "x" * 70000})]
    check("web: odd or long requests without a text are refused", odd == [400, 400, 400], odd)
    page = web.page()
    own = ["sources " + w for w in ("add", "list", "show", "put", "drop", "search", "set", "on", "off", "key", "renew", "remove")]
    with open(ROOT + "/scripts/page/vectors.js") as f:
        code_of_page = f.read()
    check("web: the page has its place for every word", 'id="vectors"' in page and all('"%s"' % w in code_of_page for w in own), [w for w in own if '"%s"' % w not in code_of_page])
    check("web: what a database holds is never put in as markup", not any(x in code_of_page for x in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write")))
    for s in (server, far):
        s.shutdown()
        s.server_close()


def main():
    model = stand.serve(diet_check.Model)
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, SOURCES_DIR=d + "/sources", BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=d + "/pools.json",
                   DIET_EMBED="%s %s --embed" % (sys.executable, HERE + "/sources_check.py"))
        env.pop("Q4_HOST", None)
        command_checks(env, d)
        diet_checks(model.server_port, env, d)
        web_checks(env)
    print("%d failed" % diet_check.failed if diet_check.failed else "all ok")
    return bool(diet_check.failed)


if __name__ == "__main__":
    sys.exit(main())
