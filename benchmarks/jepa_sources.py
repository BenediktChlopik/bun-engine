#!/usr/bin/env python3
"""Does "jepa" (scripts/servers/diet_jepa.py) find the right sources more often? The same questions with made-up sources, without and with it, against a
server that runs already: how often the right piece was among those given, how often the answer had it, and how long both took.

Everything comes from benchmarks/jepa_sources.json: a piece for each of five things about twelve made-up devices. The predictor learns from the chats about the
first devices, and the questions are about the others; there only the first question of a chat names the device. It is a best case for JEPA: every chat asks
the same things in the same order. Your sources, chats and vectors are neither read nor written: all lies in a folder that is removed at the end.

Needs numpy, the embedding model (bin/bun-engine get embed; an embedding server that runs is used, else one is started on the CPU and stopped again) and
llama-server. Nothing is downloaded. Without them it says "not measured" and ends with 3.

  bin/bun-engine jepa bench [--url http://127.0.0.1:8080] [--embed-port 8081]"""
import argparse
import json
import os
import signal
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import diet  # noqa: E402
import diet_jepa  # noqa: E402
import diet_sources  # noqa: E402
import ports  # noqa: E402
import users  # noqa: E402

DATA = ROOT + "/benchmarks/jepa_sources.json"
SOURCE = "jepa-test"
BUDGET = 20 * 60  # seconds for all questions: the night shift gives a step half an hour
WAYS = ("without", "with")


def say(text):
    print("jepa    : " + text, flush=True)


def not_measured(why):
    say("not measured: " + why)
    sys.exit(3)


def pieces(data):
    """{(device's name, topic): its piece of text}"""
    return {(d["name"], t): topic["piece"].format(value=d[t], **{k: d[k] for k in ("name", "kind")}) for d in data["devices"] for t, topic in data["topics"].items()}


def chat(data, n, asked=None):
    """the questions of the chat about device N, one for each topic. asked: the wording of all but the first; None: they change from chat to chat"""
    d = data["devices"][n]
    return [topic["ask"][0 if i == 0 else (n + i) % 3 if asked is None else asked].format(name=d["name"], kind=d["kind"]) for i, topic in enumerate(data["topics"].values())]


def answers_there(url):
    try:
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url.rstrip("/") + "/health", timeout=2).close()
        return True
    except urllib.error.HTTPError:
        return True
    except (OSError, ValueError):
        return False


def prepare(data, folder, embed):
    """the made-up pieces with their vectors, and the training chats, in FOLDER -> Sources"""
    diet_sources.FOLDER = folder
    diet_sources.save_registry({SOURCE: {"on": True}})
    sources = diet_sources.Sources(embed, makes=True, only={SOURCE})
    sources.store.put(SOURCE, [("%s, %s" % key, text) for key, text in pieces(data).items()])
    sources.same_model()
    waiting = sources.store.pending(1000)
    for i in range(0, len(waiting), 8):
        sources.store.set_vectors(list(zip(waiting[i:i + 8], embed([row[3] for row in waiting[i:i + 8]]))))
    for n in range(data["train"]):
        asks = chat(data, n)
        keys = [diet_sources.key_of(t) for t in asks]
        sources.store.add_questions(keys[0], [(i, keys[i], v) for i, v in enumerate(embed(asks))])
    return sources


def plain(text):
    """an answer or a value as they are compared: "a 48 volt rail" is in "By a 48-volt rail." """
    text = " ".join(text.lower().replace("-", " ").split())
    return text[text.startswith("a ") * 2 + text.startswith("the ") * 4:]


def find(sources, jepa, messages):
    """as Sources.found() does it -> (hits, best first, seconds)"""
    began = time.monotonic()
    guess = jepa.guess(messages) if jepa else None
    hits = sources.lookup(diet_sources.searched(messages), guess)
    return hits, time.monotonic() - began


def ask(url, number, asks, hits):
    """(the answer of the server, seconds). number: a new system prompt each time, so that no answer starts from what another one left in the cache"""
    found = diet_sources.block(hits) + "\n\n" if hits else ""
    earlier = "Earlier questions of this chat: %s\n" % " ".join(asks[:-1])
    body = {"messages": [{"role": "system", "content": "Test %d. Answer in one short sentence." % number}, {"role": "user", "content": found + earlier + "Question: " + asks[-1]}],
            "max_tokens": 60, "temperature": 0, "reasoning_effort": "none"}
    keys = users.load_keys()
    head = dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + next(iter(keys))} if keys else {}))
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), head)
    began = time.monotonic()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=300) as r:
        said = json.load(r)["choices"][0]["message"].get("content") or ""
    return said, time.monotonic() - began


def compare(data, sources, jepa, url):
    """every question after the first of the chats that were not learned from, both ways, the one that goes first in turn -> {way: [one dict a question]}"""
    text, out, deadline, number = pieces(data), {w: [] for w in WAYS}, time.monotonic() + BUDGET, 0
    for n in range(data["train"], len(data["devices"])):
        name, asks = data["devices"][n]["name"], chat(data, n, 1)
        for i, topic in list(enumerate(data["topics"]))[1:]:
            if time.monotonic() > deadline:
                say("stopped after %d minutes: what follows counts only what was asked" % (BUDGET // 60))
                return out
            messages = [m for q in asks[:i] for m in ({"role": "user", "content": q}, {"role": "assistant", "content": "Noted."})] + [{"role": "user", "content": asks[i]}]
            for way in WAYS[::-1 if i % 2 else 1]:
                number += 1
                hits, searched = find(sources, jepa if way == "with" else None, messages)
                place = next((p + 1 for p, h in enumerate(hits) if h.text == text[name, topic]), None)
                said, answered = ask(url, number, asks[:i + 1], hits)
                out[way].append({"place": place, "right": plain(data["devices"][n][topic]) in plain(said), "search": searched, "answer": answered})
    return out


def report(out):
    """the table of both ways"""
    lines = ["%-8s %-10s %-16s %-12s %-14s %s" % ("jepa", "questions", "piece was given", "its place", "right answer", "search / answer")]
    for way, got in out.items():
        places = [x["place"] for x in got if x["place"]]
        lines.append("%-8s %-10d %-16d %-12s %-14d %.2f s / %.2f s" % (way, len(got), len(places), "%.1f" % (sum(places) / len(places)) if places else "-",
                                                                       sum(x["right"] for x in got), sum(x["search"] for x in got) / max(len(got), 1),
                                                                       sum(x["answer"] for x in got) / max(len(got), 1)))
    return "\n".join(lines)


def measure(data, url, port):
    url_of_embed = "http://127.0.0.1:%d" % port
    process = diet.embedding(port)  # None: one answers there already
    try:
        with tempfile.TemporaryDirectory() as folder:
            memory = diet.Memory(folder + "/memory.sqlite", url_of_embed + "/v1/embeddings")
            sources = prepare(data, folder, lambda texts, timeout=0: memory.embed(texts, 300))  # no short limit: a search by words only would spoil it
            jepa = diet_jepa.Jepa(sources)
            say("predictor: " + jepa.state)
            if not jepa.predictor:
                return say("it stays silent with these chats, so both ways are the same: nothing was asked and nothing is shown for or against it")
            out = compare(data, sources, jepa, url)
        print(report(out), flush=True)
        say("made-up sources, %d questions, one run: a sign, not proof. Nothing about your own sources" % len(out["with"]))
    finally:
        if process:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:%d" % ports.ENGINE)
    ap.add_argument("--embed-port", type=int, default=ports.EMBED)
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("jepa bench: stopped"))  # the embedding server is ended on the way out
    if diet_jepa.talk.np is None:
        not_measured("needs numpy")
    model = os.environ.get("EMBED_MODEL") or ROOT + "/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf"
    if not answers_there("http://127.0.0.1:%d" % a.embed_port) and not os.path.isfile(model) and not os.environ.get("DIET_EMBED"):
        not_measured("no embedding model (bin/bun-engine get embed)")
    if not answers_there(a.url):
        not_measured("no server at %s" % a.url)
    with open(DATA) as f:
        data = json.load(f)
    try:
        measure(data, a.url, a.embed_port)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as e:
        not_measured("a server did not answer as expected (%s: %s)" % (type(e).__name__, e))


if __name__ == "__main__":
    main()
