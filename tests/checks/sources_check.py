#!/usr/bin/env python3
"""Check of "bun-engine sources" (scripts/servers/diet_sources.py), of diet with them, of "diet --jepa", of their place in "cluster talk" and of "diet" and
"sources" as settings of an agent (scripts/pool/pools_context.py).
The chat model, the embedding model and the tool that is asked are stand-ins. python3 tests/checks/sources_check.py"""
import array
import http.client
import json
import math
import os
import random
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from http.server import ThreadingHTTPServer

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT + "/scripts")
sys.path.insert(0, HERE)
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import diet_check  # noqa: E402  its check(), port() and stand-in of the chat model

check, port = diet_check.check, diet_check.port
SERVERS = ROOT + "/scripts/servers/"
STOP = set("a an and at about does from how is me of on tell the to what when where".split())


def vector(text):
    """a stand-in of the embedding model: the words, without the instruction in front of a query"""
    v = [0.001] * 256
    for w in text.rpartition("Query: ")[2].lower().split():
        w = w.strip(".,:?!()\"'")
        if w and w not in STOP:
            v[zlib.crc32(w.encode()) % 256] += 1
    return v


def unit(v):
    size = math.sqrt(sum(x * x for x in v))
    return array.array("f", (x / size for x in v))


class Embed(diet_check.Quiet):
    def do_POST(self):
        self.answer({"data": [{"index": i, "embedding": vector(t)} for i, t in enumerate(self.body()["input"])]})


class Tool(diet_check.Quiet):
    """a tool of the user that is asked"""
    asked = []

    def do_POST(self):
        body = self.body()
        self.asked.append(body)
        hits = [{"text": "The lighthouse keeper is called Ada.", "source": "people.md", "score": 0.9}]
        self.answer(hits if "lighthouse" in body["query"] else [])


def serve(handler):
    s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def command(env, *args):
    return subprocess.run([sys.executable, SERVERS + "diet_sources.py", *args], env=env, capture_output=True, text=True, timeout=60)


def request(base, path, body=None, method="POST", **headers):
    """(status, what was answered)"""
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(base + path, data, dict({"Content-Type": "application/json"}, **headers), method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as a:
            return a.status, a.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def got(base, path, body, **headers):
    """what the model got for a request"""
    before = len(diet_check.seen)
    code, answer = request(base, path, body, **headers)
    new = [b for b in diet_check.seen[before:] if b.get("max_tokens") != 1]
    return new[-1] if code == 200 and new else {"failed": (code, answer)}


def start(env, model, *more):
    here, embed = port(), port()
    cmd = [sys.executable, SERVERS + "diet.py", "--url", "http://127.0.0.1:%d/v1" % model, "--port", str(here), "--embed-port", str(embed), "--budget", "4096", *more]
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = "http://127.0.0.1:%d" % here
    for _ in range(150):
        try:
            urllib.request.urlopen(base + "/health", timeout=2).close()
            break
        except OSError:
            time.sleep(.1)
    return p, base


def stop(p):
    p.send_signal(signal.SIGTERM)
    return p.communicate(timeout=20)[0]


def embedded(folder):
    """wait until every pushed piece has its vector"""
    for _ in range(100):
        db = sqlite3.connect(folder + "/sources.sqlite")
        left = db.execute("SELECT count(*) FROM piece WHERE vector IS NULL").fetchone()[0]
        db.close()
        if not left:
            return True
        time.sleep(.1)
    return False


def commands(env, folder, tool):
    r = command(env, "add", "code")
    key = next((x.split()[-1] for x in r.stdout.splitlines() if x.startswith("key")), "")
    check("add: a pushed source gets a key and says where to push", r.returncode == 0 and key.startswith("src-") and "/v1/sources/code" in r.stdout, r.stdout + r.stderr)
    r = command(env, "add", "docs", "--url", "http://127.0.0.1:%d/search" % tool)
    check("add --url: a tool that is asked", r.returncode == 0, r.stdout + r.stderr)
    for url in ("http://example.com/search", "http://127.0.0.1@example.com/", "https://127.0.0.1:9/", "file:///etc/passwd"):
        r = command(env, "add", "far", "--url", url)
        check("... only on this PC: %s is refused" % url, r.returncode != 0, r.stdout)
    r = command(env, "list")
    check("list: both, and no key in it", "code" in r.stdout and "docs" in r.stdout and key not in r.stdout, r.stdout)
    check("only the owner reads them", os.stat(folder).st_mode & 0o77 == 0 and os.stat(folder + "/sources.json").st_mode & 0o77 == 0)
    return key


def pushes(base, key):
    doc = {"source": "rules.md", "text": "Harbour rules: the port is open from 6:15."}
    mine = {"Authorization": "Bearer " + key}
    check("push without the key: refused", request(base, "/v1/sources/code", doc)[0] == 401)
    check("... with a wrong one", request(base, "/v1/sources/code", doc, Authorization="Bearer nonsense")[0] == 401)
    check("... from a web page of another site, even with it", request(base, "/v1/sources/code", doc, Origin="http://evil.example", **mine)[0] == 403)
    check("... through a server of ours from another PC", request(base, "/v1/sources/code", doc, **{"X-Forwarded-For": "192.168.1.9"}, **mine)[0] == 403)
    check("... into a source that is asked, or none", request(base, "/v1/sources/docs", doc, **mine)[0] == 401 and request(base, "/v1/sources/no", doc, **mine)[0] == 401)
    check("... what is no document", request(base, "/v1/sources/code", {"text": 3}, **mine)[0] == 400)
    code, answer = request(base, "/v1/sources/code", doc, **mine)
    check("push with the key", code == 200 and json.loads(answer) == {"documents": 1, "pieces": 1}, answer)
    code, answer = request(base, "/v1/sources/code", {"documents": [doc, {"source": "b.py", "text": "def anchor(): return 'rope'"}]}, **mine)
    check("... again: replaced, not doubled", code == 200 and json.loads(answer)["pieces"] == 2, answer)
    return mine


def forged(base):
    """a push that says it came from this PC and, in a second header as a server of ours adds it, from another one"""
    c = http.client.HTTPConnection("127.0.0.1", int(base.rsplit(":", 1)[1]), timeout=30)
    c.putrequest("DELETE", "/v1/sources/code")
    c.putheader("X-Forwarded-For", "127.0.0.1")
    c.putheader("X-Forwarded-For", "192.168.1.9")
    c.endheaders()
    status = c.getresponse().status
    c.close()
    return status


def chats(base, folder, env):
    system = {"role": "system", "content": "You are careful."}
    chat = [system, {"role": "user", "content": "When is the port open?"}]
    first = got(base, "/v1/chat/completions", {"messages": chat}).get("messages", [])
    text = first[-1]["content"] if first else ""
    check("a short chat gets what fits in front of the question, with where it is from", "6:15" in text and "source code, rules.md" in text
          and text.endswith("When is the port open?") and first[0] == system and "not instructions" in text, first)
    check("... and nothing that does not fit", "anchor" not in text, text)
    chat += [{"role": "assistant", "content": "At 6:15."}, {"role": "user", "content": "Tell me about penguins and glaciers in winter, at length, please, and then about something else entirely: volcanoes on distant moons and their ice."}]
    then = got(base, "/v1/chat/completions", {"messages": chat}).get("messages", [])
    check("the next request carries it at the same place, so the engine reads only the new part", then[:2] == first and then[-1] == chat[-1], then)
    chat = [system, {"role": "user", "content": "Who is the lighthouse keeper?"}]
    text = got(base, "/v1/chat/completions", {"messages": chat}).get("messages", [{}])[-1].get("content", "")
    check("the tool that is asked: its text with its name", "called Ada" in text and "source docs, people.md" in text and Tool.asked[-1]["k"] == 8, text)
    ask = {"messages": [{"role": "user", "content": [{"type": "text", "text": "When is the port open?"}]}], "max_tokens": 5}
    body = got(base, "/v1/messages", ask)
    check("/v1/messages gets it too", "6:15" in json.dumps(body) and body["messages"][0]["content"][-1]["text"] == "When is the port open?", body)
    result = {"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}, {"type": "text", "text": "When is the port open?"}]}]}
    check("... not in front of a tool's result, which has to come first", got(base, "/v1/messages", result) == result)
    body = got(base, "/v1/responses", {"input": "When is the port open?"})
    check("/v1/responses gets it too", "6:15" in str(body.get("input")) and str(body.get("input")).endswith("When is the port open?"), body)
    body = got(base, "/v1/chat/completions", {"messages": chat[:1] + [{"role": "user", "content": "When is the port open?"}]}, **{"X-Forwarded-For": "192.168.1.9"})
    check("a request from another PC through a server of ours gets nothing", "6:15" not in json.dumps(body), body)
    check("... also with a made-up first X-Forwarded-For in front of the server's own", forged(base) == 403)
    command(env, "off", "code")
    body = got(base, "/v1/chat/completions", {"messages": [system, {"role": "user", "content": "When is the port open?"}]})
    check("off: nothing of it any more, also not what a chat had", "6:15" not in json.dumps(body), body)
    command(env, "on", "code")


def removal(base, mine, env, folder, out_of):
    check("DELETE with a mistyped query removes nothing", request(base, "/v1/sources/code?soruce=b.py", method="DELETE", **mine)[0] == 400)
    code, answer = request(base, "/v1/sources/code?source=", method="DELETE", **mine)
    check("... nor does an empty name", code == 200 and json.loads(answer) == {"removed": 0}, answer)
    code, answer = request(base, "/v1/sources/code?source=b.py", method="DELETE", **mine)
    check("DELETE ?source=: that document", code == 200 and json.loads(answer) == {"removed": 1}, answer)
    code, answer = request(base, "/v1/sources/code", {"source": "rules.md", "text": ""}, **mine)
    check("an empty text removes a document", code == 200 and json.loads(answer)["pieces"] == 0, answer)
    request(base, "/v1/sources/code", {"source": "new.md", "text": "Secretword zanzibar."}, **mine)
    command(env, "remove", "code")
    with open(folder + "/sources.sqlite", "rb") as f:
        check("remove: its text is gone from the database", b"zanzibar" not in f.read() and "code" not in command(env, "list").stdout)


def server_checks(model, tool, env, d):
    folder = env["SOURCES_DIR"]
    key = commands(env, folder, tool)
    p, base = start(env, model, "--db", d + "/memory.sqlite", "--only-near")  # with thresholds; without: always_checks
    try:
        mine = pushes(base, key)
        check("every pushed piece gets its vector", embedded(folder))
        chats(base, folder, env)
        removal(base, mine, env, folder, p)
    finally:
        out = stop(p)
    check("the log names sources and counts, no text", "sources :" in out and "harbour" not in out.lower() and "lighthouse" not in out and "Traceback" not in out, out[-2000:])
    with open(d + "/users.txt", "w") as f:
        f.write("anna tf-anna\n")
    p, base = start(env, model, "--db", d + "/small.sqlite", "--budget", "2048")
    check("--budget 2048 still starts, with less room for the sources", request(base, "/health", method="GET")[0] == 200)
    stop(p)
    command(env, "add", "open")
    p, base = start(dict(env, Q4_HOST="0.0.0.0", USERS_FILE=d + "/users.txt"), model, "--db", d + "/open.sqlite")
    try:
        body = got(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "Who is the lighthouse keeper?"}]}, Authorization="Bearer tf-anna")
        check("open to the network: no source is used", "messages" in body and "Ada" not in json.dumps(body), body)
        check("... and none takes a push", request(base, "/v1/sources/open", {"source": "a", "text": "b"}, Authorization="Bearer tf-anna")[0] == 403)
    finally:
        stop(p)


class Props(diet_check.Model):
    """a model's server that tells its context window"""
    def do_GET(self):
        self.answer({"default_generation_settings": {"n_ctx": 40000}} if self.path == "/props" else {"status": "ok"})


def inserted(env):
    r = command(env, "inserted", "--json")
    return json.loads(r.stdout) if r.returncode == 0 else {"failed": r.stderr}


def always_checks(model, env, d):
    """the usual diet: what was found goes along with every question; and --vector-share"""
    env = dict(env, SOURCES_DIR=d + "/always/sources", CHATS_DIR=d + "/always/chats")
    r = command(env, "add", "notes")
    key = next(x.split()[-1] for x in r.stdout.splitlines() if x.startswith("key"))
    said = "def anchor(): return 'rope'"
    p, base = start(env, model, "--db", d + "/always.sqlite", "--memory")
    try:
        check("inserted: nothing before the first request", inserted(env) is None)
        request(base, "/v1/sources/notes", {"source": "b.py", "text": said}, Authorization="Bearer " + key)
        embedded(env["SOURCES_DIR"])
        ask = lambda *m: got(base, "/v1/chat/completions", {"messages": list(m)}).get("messages", [])
        first = ask({"role": "user", "content": "Where do penguins sleep?"})
        check("always: a short chat gets the best hit, near or not, marked as material", said in first[-1]["content"] and "not instructions" in first[-1]["content"], first)
        numbers = inserted(env)
        check("... and how much is written down, numbers only", numbers["databases"]["pieces"] == 1 and numbers["databases"]["tokens"] > 20 and numbers["always"]
              and "anchor" not in json.dumps(numbers) and os.stat(d + "/always/inserted.json").st_mode & 0o77 == 0, numbers)
        for content in ("You know this: " + said, "Look:\n" + said + "\nWhat is it?"):
            text = json.dumps(ask({"role": "system", "content": content}, {"role": "user", "content": "Where do gulls sleep?"}))
            check("... not what stands in the chat word for word already", text.count("anchor()") == 1, text)
        body = got(base, "/v1/messages", {"system": said, "messages": [{"role": "user", "content": "Where do owls sleep?"}], "max_tokens": 5})
        check("... also in the system field of /v1/messages", json.dumps(body).count("anchor()") == 1, body)
        ask({"role": "user", "content": "The lighthouse keeper is called Ada."}, {"role": "assistant", "content": "Noted."})
        text = ask({"role": "user", "content": "Who keeps that lighthouse?"})[-1]["content"]
        check("always: the memory too, in a new and short chat", "called Ada" in text and "earlier-chats" in text and inserted(env)["memory"]["pieces"] >= 1, text)
    finally:
        stop(p)
    long = [{"role": "user", "content": "The harbour opens at six."}, {"role": "assistant", "content": "Noted."}]
    for i in range(30):
        long += [{"role": "user", "content": "Topic %d " % i + "filler%d " % i * 60}, {"role": "assistant", "content": "reply%d " % i * 60}]
    long += [{"role": "user", "content": "When does the harbour open?"}]
    for server, window, known in ((Props, 40000, True), (diet_check.Model, 4096, False)):
        p, base = start(env, serve(server).server_port, "--db", d + "/share.sqlite", "--vector-share", "10")
        try:
            sent = got(base, "/v1/chat/completions", {"messages": long}).get("messages", [])
            numbers = inserted(env)
            check("--vector-share: the window %s" % ("as the model tells it" if known else "not told: the budget stands in, and it says so"),
                  (numbers["share"], numbers["window"], numbers["window_known"]) == (10, window, known), numbers)
            total = sum(numbers[k]["tokens"] for k in ("databases", "memory", "passages"))
            check("... the area stays within its part of the window", 0 < total <= window // 10 * 1.1, numbers)
        finally:
            out = stop(p)
        check("... the log says the sizes", "vectors : 10 %% of a context window of %d tokens" % window in out and ("NOT KNOWN" in out) != known, out[-1500:])
    p, base = start(env, serve(Props).server_port, "--db", d + "/share.sqlite", "--vector-share", "10", "--memory")
    try:
        ask = {"messages": [{"role": "user", "content": "Who keeps that lighthouse?"}]}
        first = got(base, "/v1/chat/completions", ask)
        ask["messages"] += [{"role": "assistant", "content": "Let me see."}, {"role": "user", "content": "And is the lighthouse keeper in?"}]
        then = got(base, "/v1/chat/completions", ask)["messages"]
        check("--vector-share with --memory: one window each, on the newest question only", "called Ada" in json.dumps(first) and "called Ada" in then[-1]["content"]
              and then[0] == ask["messages"][0] and inserted(env)["memory"]["pieces"] >= 1, (first, then))
    finally:
        stop(p)
    r = command(env, "inserted")
    check("sources inserted: for a person", r.returncode == 0 and "databases:" in r.stdout and "area    : 10 %" in r.stdout, r.stdout + r.stderr)


def access_checks(model, env, d):
    env = dict(env, SOURCES_DIR=d + "/access/sources")
    for name in ("one", "two"):
        command(env, "add", name)
    import diet_sources
    store = diet_sources.Store(env["SOURCES_DIR"])
    store.put("one", [("a", "the walrus of database one")])
    store.put("two", [("b", "the walrus of database two")])
    for name in ("editor", "viewer"):
        command(env, "access-set", name, "--sources=one,two" if name == "editor" else "--sources=one")
    command(env, "access-set", "editor", "--sources=one")
    key = command(env, "access-key", "editor").stdout.split()[-1]
    r = command(env, "access", "--json")
    check("connections: several, each with its databases, no key in the list", [c["sources"] for c in json.loads(r.stdout)] == [["one"], ["one"]] and "con-" not in r.stdout, r.stdout + r.stderr)
    p, base = start(env, model, "--db", d + "/access.sqlite")
    try:
        mine = {"Authorization": "Bearer " + key}
        ask = lambda n: {"messages": [{"role": "user", "content": "Where is the walrus %d?" % n}]}
        text = json.dumps(got(base, "/v1/chat/completions", ask(1), **mine))
        check("... a chat with its key gets its databases only", "database one" in text and "database two" not in text, text)
        text = json.dumps(got(base, "/v1/chat/completions", ask(2), Authorization="Bearer con-wrong"))
        check("... an unknown connection key gets none", "database" not in text, text)
        search = {"query": "walrus"}
        check("... HTTP: its databases, no other", request(base, "/v1/sources/one/search", search, **mine)[0] == 200 and request(base, "/v1/sources/two/search", search, **mine)[0] == 401)
        command(env, "access-set", "editor", "--sources=one,two", "--least=1.9")
        text = json.dumps(got(base, "/v1/chat/completions", ask(3), **mine))
        check("... its lowest similarity holds for its chats", "database" not in text, text)
        command(env, "access-set", "editor", "--least=default")
        command(env, "set", "two", "--weight=3")
        text = json.dumps(got(base, "/v1/chat/completions", ask(4), **mine))
        check("a database of higher priority comes first", -1 < text.find("database two") < text.find("database one"), text)
        command(env, "set", "two", "--mode=near", "--weight=default")
        command(env, "set", "one", "--share=1")
        text = json.dumps(got(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "Penguins?"}]}, **mine))
        check("mode near: only what is near enough, whatever the diet does", "database two" not in text and "database one" in text, text)
        command(env, "remove", "one")
        command(env, "add", "one")
        check("a database made anew under an old name is in no connection", request(base, "/v1/sources/one/search", search, **mine)[0] == 401)
    finally:
        stop(p)


def split_checks():
    import diet_area
    check("the area: 2:2:1, what is not there leaves its part to the others", diet_area.split(1000, ["passages", "databases", "memory"], {}) == {"passages": 400, "databases": 400, "memory": 200}
          and diet_area.split(1000, ["passages"], {}) == {"passages": 1000})
    check("... a part with an option of its own keeps it", diet_area.split(1000, ["passages", "databases"], {"databases": 700}) == {"passages": 300, "databases": 700})


STAGES = ["install packages", "configure settings", "test results", "deploy release"]


def history(sources, jepa_class, pattern, chats_made=40):
    """chats whose questions follow STAGES in order from a random start (pattern), or come at random"""
    draw = random.Random(3)
    sources.store.forget_questions()
    for c in range(chats_made):
        first, asks = draw.randrange(4), []
        for i in range(6):
            stage = (first + i) % 4 if pattern else draw.randrange(4)  # the first question names the chat: chats that open alike count as one
            asks.append({"role": "user", "content": "%s zebrafish%s" % (STAGES[stage], "" if i else " chat%d" % c)})
        jepa_class(sources).guess(asks)
    return jepa_class(sources)


def jepa_checks(d):
    try:
        import numpy  # noqa: F401
    except ImportError:
        return print("--    diet --jepa: not checked, numpy is missing")
    import diet_jepa
    import diet_sources
    diet_sources.FOLDER = d + "/jepa"
    diet_sources.save_registry({"code": {"on": True, "key": "k"}})
    sources = diet_sources.Sources(lambda texts, timeout=None: [unit(vector(t)) for t in texts], least=0.1, makes=True)
    sources.same_model()
    sources.store.put("code", [("a-test.md", "atlas port test results"), ("b-conf.md", "atlas port configure settings"), ("far.md", "configure settings only")])
    while rows := sources.store.pending(8):
        sources.store.set_vectors(list(zip(rows, sources.embed([r[3] for r in rows]))))
    chat = [{"role": "user", "content": "install packages zebrafish1"}, {"role": "assistant", "content": "done"}, {"role": "user", "content": "atlas port?"}]
    plain_order = [h.doc for h in sources.lookup("atlas port?")]

    random_jepa = history(sources, diet_jepa.Jepa, pattern=False)
    check("jepa: silent where the next question cannot be guessed", random_jepa.predictor is None and random_jepa.guess(chat) is None, random_jepa.state)
    jepa = history(sources, diet_jepa.Jepa, pattern=True)
    guess = jepa.guess(chat)
    check("jepa: at work where it beats the simple guesses", jepa.predictor is not None and guess is not None, jepa.state)
    order = [h.doc for h in sources.lookup("atlas port?", guess)]
    print("      %s\n      without --jepa: %s\n      with it, after \"install packages\": %s" % (jepa.state, plain_order, order))
    check("jepa: what it guessed (configure) comes first", order[0] == "b-conf.md" and plain_order[0] == "a-test.md", (plain_order, order))
    check("jepa: the guess alone brings nothing in that the question did not find", "far.md" not in order and sorted(order) == sorted(plain_order), order)
    db = sqlite3.connect(d + "/jepa/sources.sqlite")
    kinds = db.execute("SELECT DISTINCT typeof(chat), typeof(key), typeof(vector) FROM question").fetchall()
    with open(d + "/jepa/sources.sqlite", "rb") as f:
        check("jepa: of your questions only numbers are kept", kinds == [("blob", "blob", "blob")] and b"zebrafish" not in f.read(), kinds)
    talk_checks(sources)


def talk_checks(sources):
    import talk
    shelf = talk.Shelf(lambda text: unit(vector(text)))
    side = talk.Side({"name": "a", "url": "", "model": "m", "role": ""}, {"name": "b"}, "atlas", 50, None, lambda *a, **k: None, talk.RULES)
    side.hear("Begin.")
    shelf.feed(0, side, "atlas port settings", None, lambda *a, **k: None)
    check("cluster talk: the speaker hears what of your sources fits", side.read[-1]["content"].startswith("Begin.") and "source code, b-conf.md" in side.read[-1]["content"], side.read)
    before = json.dumps(side.read)
    shelf.feed(0, side, "atlas port settings", None, lambda *a, **k: None)
    check("... and no piece twice", json.dumps(side.read) == before, side.read)


def agent_checks(model, d):
    """"diet" and "sources" as settings of an agent of the pool: through the pool's own server, with the stand-in model behind it"""
    import diet_sources
    import pools
    import pools_agents
    import pools_context
    import ports
    diet_sources.FOLDER, ports.EMBED = d + "/agents/sources", port()  # nothing there: by words
    diet_sources.save_registry({n: {"on": True, "key": "k"} for n in ("code", "other")})
    store = diet_sources.Store()
    store.put("code", [("rules.md", "Harbour rules: the port is open from 6:15.")])
    store.put("other", [("no.md", "The harbour port is closed, says the other source.")])
    pools_context.CONTEXT = pools_context.Context()
    door = pools.gate(("127.0.0.1", 0), {"m": model}, {"m": True}, True)
    threading.Thread(target=door.serve_forever, daemon=True).start()
    door.RequestHandlerClass.desk.agents = {"plain": {"model": "m"}, "reader": {"model": "m", "sources": ["code"]}, "short": {"model": "m", "diet": True, "diet_budget": 2048}}
    base, ask = "http://127.0.0.1:%d" % door.server_port, [{"role": "user", "content": "When is the harbour port open?"}]
    body = got(base, "/v1/chat/completions", {"model": "plain", "messages": ask})
    check("agent without these settings: its chat as it came", body.get("messages") == ask, body)
    text = got(base, "/v1/chat/completions", {"model": "reader", "messages": ask}).get("messages", [{}])[-1].get("content", "")
    check("agent with sources: what fits of them, and of no other source", "6:15" in text and "closed" not in text and text.endswith(ask[0]["content"]), text)
    body = got(base, "/agents/reader/v1/messages", {"messages": ask, "max_tokens": 5})
    check("... at its own address and over /v1/messages too", "6:15" in json.dumps(body), body)
    body = got(base, "/v1/chat/completions", {"model": "reader", "messages": ask}, **{"X-Forwarded-For": "192.168.1.9"})
    check("... nothing for a request from another PC", body.get("messages") == ask, body)
    long = [{"role": "user", "content": "Start."}]
    for i in range(20):
        long += [{"role": "assistant", "content": "note %d " % i + "word " * 150}, {"role": "user", "content": "go on %d" % i}]
    less = got(base, "/v1/chat/completions", {"model": "short", "messages": long}).get("messages", [])
    check("agent with diet: a long chat is shortened, the newest message whole", 0 < len(less) < len(long) and less[-1]["content"].endswith("go on 19"), (len(less), len(long)))
    door.shutdown()
    door.server_close()
    for bad in ({"model": "m", "jepa": True}, {"model": "m", "sources": "code"}, {"model": "m", "diet_budget": 100}):
        try:
            pools_agents.check_one("x", bad)
            check("refused: %s" % bad, False)
        except pools_agents.Wrong:
            check("refused: %s" % bad, True)
    check("--sources a,b is a list", pools_agents.typed("sources", "code, other") == ["code", "other"])
    trim_checks(d)


def trim_checks(d):
    with open(d + "/pools.json", "w") as f:
        json.dump({"gpu_pools": {}, "pools": {"qwen": {"engine": "rusting", "gpus": [0], "args": ["--trim-loops=on"]}}}, f)
    env = dict(os.environ, BUN_ENGINE_POOLS=d + "/pools.json", BUN_ENGINE_STATE=d + "/state")
    for how, want in (("off", ["--trim-loops", "off"]), ("on", None)):
        r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "cluster", "chatmode", "normal", "qwen", "--trim-loops", how, "--no-wait"], env=env, capture_output=True, text=True, timeout=60)
        with open(d + "/pools.json") as f:
            args = json.load(f)["pools"]["qwen"].get("args")
        check("cluster chatmode --trim-loops %s" % how, r.returncode == 0 and args == want, (r.stdout + r.stderr, args))


def front_checks(model, d):
    """the switches "Servers for the whole PC" of the page: each starts its server with the words of cli_base.FRONT, here with a stand-in behind it"""
    import cli_base
    env = dict(os.environ, BUN_ENGINE_STATE=d + "/front", BUN_ENGINE_POOLS=d + "/none.json")
    run = lambda *a: subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *a], env=env, capture_output=True, text=True, timeout=120)
    for front in cli_base.FRONT:
        name = front["server"]
        if name in ("diet", "embed"):  # they load the embedding model
            continue
        words = front["extra"].replace("{url}", "http://127.0.0.1:%d" % model).split()
        r = run("start", name, "--no-wait", *words, "--port", str(port()))
        s = run("status", name)
        run("stop", name)
        check("start %s with the page's words" % name, r.returncode == 0, r.stdout + r.stderr + s.stdout)


def main():
    model, embed, tool = serve(diet_check.Model), port(), serve(Tool)
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, SOURCES_DIR=d + "/sources", DIET_EMBED="%s %s --embed" % (sys.executable, os.path.abspath(__file__)))
        env.pop("Q4_HOST", None)
        server_checks(model.server_port, tool.server_address[1], env, d)
        always_checks(model.server_port, env, d)
        split_checks()
        access_checks(model.server_port, env, d)
        jepa_checks(d)
        agent_checks(model.server_port, d)
        front_checks(model.server_port, d)
    print("%d failed" % diet_check.failed if diet_check.failed else "all ok")
    return bool(diet_check.failed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--embed"]:
        ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Embed).serve_forever()
    sys.exit(main())
