"""The words of "bun-engine sources" that treat a source as a database of embeddings (the page "Embeddings" runs them): diet_sources.main() hands them on.

  sources list --json
  sources show NAME [--doc DOC] [--json]          its documents; with --doc the text of one, as it is stored in pieces
  sources put NAME FILE...                        a document for each file, under its name
  sources put NAME --doc DOC --stdin              the text of standard input
  sources drop NAME --doc DOC                     removes one document
  sources search NAME WORDS... | --stdin [--json] what the database has for a question
  sources set NAME [--hits N] [--least X] [--tokens N] [--vectors int8|binary|full]   its own settings; "default" takes one back
  sources set NAME --sparse bm25|none | --multi colbert|none   how what is found is put in order (BM25; MaxSim over token vectors, sources_multi.py)
  sources renew NAME                              a new key; the old one stops working

By meaning, "search" needs the embedding model ("start embed", or the running diet's; --embed-port N) and vectors that the diet has made; else it goes by words."""
import array
import collections
import http.client
import json
import math
import os
import secrets
import sys

import diet_sources
import diet_vectors
import ports
import sources_multi

FILE_MOST = 2 * 2**20  # bytes of one file
SETTINGS = {"--hits": ("k", int, 1, diet_sources.HITS_MOST), "--least": ("least", float, -1.0, 2.0), "--tokens": ("tokens", int, 100, 8000),
            "--share": ("share", int, 1, 60), "--weight": ("weight", int, 1, 10)}
CHOICES = {"--sparse": ("bm25", "none"), "--mode": ("best", "near"), "--rerank": ("on", "off")}  # "none", "on": the usual, which is not written


def die(text):
    diet_sources.die(text)


def split_words(words, values, flags):
    """-> (the other words, {--option: value or True})"""
    rest, got, words = [], {}, iter(words)
    for w in words:
        key, eq, value = w.partition("=")
        if key in values:
            got[key] = value if eq else next(words, None)
            if got[key] is None:
                die(key + " wants a value")
        elif w in flags:
            got[w] = True
        elif w.startswith("--"):
            die("unknown option " + w)
        else:
            rest.append(w)
    return rest, got


def plainly(text):
    """for a terminal: what a database holds cannot steer it"""
    return "".join(c if c.isprintable() or c in "\n\t" else "?" for c in text.replace("\r\n", "\n"))


def source(name, pushed=False):
    spec = diet_sources.registry().get(name)
    if spec is None:
        die("no source " + name)
    if pushed and spec.get("url"):
        die("%s is a tool that is asked: it holds no text here" % name)
    return spec


def query(store, sql, *values):
    """rows of the database; none if there is no database yet"""
    if not os.path.isfile(store.file):
        return []
    with store.lock:
        return store.open().execute(sql, values).fetchall()


def overview(store):
    """what the page lists: never a key"""
    counts = {s: rest for s, *rest in query(store, "SELECT source, count(DISTINCT doc), count(*), sum(vector IS NULL) FROM piece GROUP BY source")}
    out = []
    for name, spec in sorted(diet_sources.registry().items()):
        documents, pieces, pending = counts.get(name, (0, 0, 0))
        done, size = sources_multi.sizes(store, name) if spec.get("multi") and os.path.isfile(store.file) else (0, 0)
        out.append({"multi": spec.get("multi"), "token_pieces": done, "token_bytes": size, "name": name, "on": bool(spec.get("on")), "kind": "asked" if spec.get("url") else "pushed", "role": spec.get("kind", "main"), "url": spec.get("url"), "documents": documents,
                    "pieces": pieces, "pending": pending, "hits": spec.get("k"), "least": spec.get("least"), "tokens": spec.get("tokens"), "sparse": spec.get("sparse"), "vectors": spec.get("vectors"), "share": spec.get("share"),
                    "weight": spec.get("weight"), "mode": spec.get("mode"), "rerank": spec.get("rerank")})
    return {"port": ports.DIET, "defaults": {"hits": diet_sources.K, "least": diet_sources.LEAST}, "sources": out}


def list_sources(words, store):
    _, got = split_words(words, (), ("--json",))
    print(json.dumps(overview(store)))


def show(words, store):
    rest, got = split_words(words, ("--doc",), ("--json",))
    if len(rest) != 1:
        die("show NAME [--doc DOC] [--json]")
    name, doc = rest[0], got.get("--doc")
    source(name, pushed=True)
    if doc is not None:
        parts = query(store, "SELECT text FROM piece WHERE source = ? AND doc = ? ORDER BY n", name, doc)
        if not parts:
            die("no document %s in %s" % (doc, name))
        text = "\n".join(t for t, in parts)
        return print(json.dumps({"doc": doc, "text": text}) if "--json" in got else plainly(text))
    rows = query(store, "SELECT doc, count(*), sum(length(text)) FROM piece WHERE source = ? GROUP BY doc ORDER BY doc", name)
    if "--json" in got:
        return print(json.dumps([{"doc": d, "pieces": p, "characters": c} for d, p, c in rows]))
    for d, p, c in rows:
        print("%6d pieces %9d characters  %s" % (p, c, plainly(d)))
    if not rows:
        print("%s is empty" % name)


def a_document(name, data):
    if len(data) > FILE_MOST:
        die("%s is larger than %d MiB" % (name, FILE_MOST >> 20))
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        die("%s is not text (UTF-8)" % name)
    if "\0" in text or not text.strip():
        die("%s is %s" % (name, "not text" if "\0" in text else "empty"))
    return text


def put(words, store):
    rest, got = split_words(words, ("--doc",), ("--stdin",))
    doc, stdin = got.get("--doc"), "--stdin" in got
    if not rest or (stdin and (len(rest) != 1 or not doc)) or (not stdin and (len(rest) < 2 or (doc and len(rest) != 2))):
        die("put NAME FILE...   or   put NAME --doc DOC --stdin")
    name, files = rest[0], rest[1:]
    source(name, pushed=True)
    documents = []
    if stdin:
        documents.append((doc, a_document(doc, sys.stdin.buffer.read(FILE_MOST + 1))))
    for file in files:
        try:
            with open(file, "rb") as f:
                documents.append((doc or os.path.basename(file), a_document(file, f.read(FILE_MOST + 1))))
        except OSError as e:
            die("%s: %s" % (file, e.strerror))
    try:
        pieces = store.put(name, documents)
    except ValueError as e:
        die(str(e))
    print("%s: %d document%s written, %d pieces in all. The running diet gives them their vectors" % (name, len(documents), "" if len(documents) == 1 else "s", pieces))


def drop(words, store):
    rest, got = split_words(words, ("--doc",), ())
    if len(rest) != 1 or not got.get("--doc"):
        die("drop NAME --doc DOC")
    source(rest[0], pushed=True)
    gone = store.delete(rest[0], got["--doc"])
    if not gone:
        die("no document %s in %s" % (got["--doc"], rest[0]))
    print("%s: %s removed (%d pieces)" % (rest[0], got["--doc"], gone))


def change(words, store):
    rest, got = split_words(words, tuple(SETTINGS) + ("--kind", "--vectors", "--multi") + tuple(CHOICES), ())
    if len(rest) != 1 or not got:
        die("set NAME [--hits N] [--least X] [--tokens N] [--sparse bm25|none] [--vectors int8|binary|full] [--multi colbert|none]; \"default\" takes one back")
    name = rest[0]
    source(name)
    sources = diet_sources.registry()
    role = got.pop("--kind", None)
    if role is not None:
        if role not in diet_sources.KINDS or (role == "context" and sources[name].get("url")):
            die("--kind is main or context; a context database is a pushed one")
        if role == "context":
            sources[name]["kind"] = role
        else:
            sources[name].pop("kind", None)
    for option, choices in CHOICES.items():
        value = got.pop(option, None)
        if value is None:
            continue
        if value not in choices + ("default",):
            die("%s is %s" % (option, " or ".join(choices)))
        if value in ("default", "none", "on"):
            sources[name].pop(option[2:], None)
        else:
            sources[name][option[2:]] = value
    form = got.pop("--vectors", None)
    if form is not None:
        if form not in diet_sources.FORMS + ("full", "default"):
            die("--vectors is int8, binary or full")
        if form in diet_sources.FORMS:
            sources[name]["vectors"] = form
        else:
            sources[name].pop("vectors", None)
    multi = got.pop("--multi", None)
    if multi is not None:
        if multi not in ("colbert", "none", "default") or (multi == "colbert" and sources[name].get("url")):
            die("--multi is colbert or none; colbert only for a database that holds text here")
        if multi == "colbert":
            sources[name]["multi"] = multi
        else:
            sources[name].pop("multi", None)
    for option, value in got.items():
        key, kind, low, high = SETTINGS[option]
        if value == "default":
            sources[name].pop(key, None)
            continue
        try:
            number = kind(value)
        except ValueError:
            number = math.nan
        if not low <= number <= high:
            die("%s is a number from %g to %g, or \"default\"" % (option, low, high))
        sources[name][key] = number
    diet_sources.save_registry(sources)
    if multi is not None and os.path.isfile(store.file):
        sources_multi.forget(store, sources)  # switched off: its token vectors go
    order = "".join(", %s %s" % (o[2:], sources[name][o[2:]]) for o in CHOICES if o[2:] in sources[name]) + (", vectors %s" % sources[name]["vectors"] if "vectors" in sources[name] else "") + (", multi colbert (the running diet makes the token vectors; it needs \"start embed-colbert\")" if "multi" in sources[name] else "")
    print("%s: kind %s, %s%s" % (name, sources[name].get("kind", "main"), ", ".join("%s %s" % (o[2:], sources[name].get(SETTINGS[o][0], "default")) for o in SETTINGS), order))


def renew(words, store):
    if len(words) != 1:
        die("renew NAME")
    source(words[0], pushed=True)
    sources = diet_sources.registry()
    sources[words[0]]["key"] = "src-" + secrets.token_urlsafe(24)
    diet_sources.save_registry(sources)
    print("renewed : %s, the old key no longer works\nkey     : %s" % (words[0], sources[words[0]]["key"]))


def embedder(port):
    """unit vectors by the embedding server of this PC, as diet.Memory.embed makes them"""
    def embed(texts, timeout):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)  # no proxy: it stays on this PC
        try:
            c.request("POST", "/v1/embeddings", json.dumps({"input": texts}), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise ValueError("status %d" % r.status)
            data = sorted(json.loads(r.read())["data"], key=lambda x: x.get("index", 0))
        finally:
            c.close()
        out = []
        for d in data:
            size = math.sqrt(sum(x * x for x in d["embedding"])) or 1.0
            out.append(array.array("f", (x / size for x in d["embedding"])))
        return out
    return embed


def search(words, store):
    rest, got = split_words(words, ("--embed-port", "--hits"), ("--stdin", "--json"))
    if not rest or (("--stdin" in got) == (len(rest) > 1)):
        die("search NAME WORDS...   or   search NAME --stdin")
    name = rest[0]
    spec = source(name)
    asked = sys.stdin.buffer.read(65536).decode("utf-8", "replace") if "--stdin" in got else " ".join(rest[1:])
    if not asked.strip():
        die("nothing to search for")
    try:
        port, k = int(got.get("--embed-port", ports.EMBED)), int(got["--hits"]) if "--hits" in got else None
        if k is not None and not 1 <= k <= diet_sources.HITS_MOST:
            raise ValueError
    except ValueError:
        die("--hits is a number from 1 to %d, --embed-port a port" % diet_sources.HITS_MOST)
    by, hits = diet_vectors.find(diet_sources.Sources(embedder(port)), name, spec, asked, k)
    if "--json" in got:
        return print(json.dumps({"by": by, "hits": diet_vectors.shown(hits)}))
    print("found %d, %s" % (len(hits), {"meaning": "by meaning and words", "words": "by words only (no embedding model or no vectors yet)", "tool": "as the tool says"}[by]))
    for h in hits:
        print(plainly("\n--- %.2f  %s\n%s" % (h.score, h.doc, h.text)))


WORDS = collections.OrderedDict(list=list_sources, show=show, put=put, drop=drop, set=change, renew=renew, search=search)


def main(argv):
    WORDS[argv[0]](argv[1:], diet_sources.Store())
