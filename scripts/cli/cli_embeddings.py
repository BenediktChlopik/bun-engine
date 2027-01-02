"""bin/bun-engine embeddings ...: the embedding and reranker models (scripts/tools/embed_models.py): list, choose, delete, try, measure and tune them.
The page "Embeddings" does the same with these words. Downloading is "download NAME", starting "start SERVER"."""

import json
import os
import sys
import time

import embed_models
import embed_work
from cli_base import address, die, health, load, say, server_runs, SERVERS
from cli_build import engine_built
from cli_table import arg, command, opt

JSON = opt("json", label="as JSON")
GPU = opt("gpu", "N", "Card (empty: the processor)")
AGAIN = "Another dense model makes other vectors: every file has to be embedded again (the diet does that after its next start; thresholds are guesses for Qwen3)."


def server_of(name, entry):
    return entry.get("server") or embed_models.MODELS.get(entry.get("like"), {}).get("server") or ("rerank" if entry["category"] == "rerank" else "embed")


def running_model(server):
    """the model that a server which "start" runs was started with, or None"""
    if not server_runs(server):
        return None
    typed = (load(server) or {}).get("typed") or []
    if "--model" in typed[:-1]:
        return typed[typed.index("--model") + 1]
    return embed_models.SERVED.get(server) if server != "embed" else embed_models.chosen()


def url_for(name, entry):
    """the address of a running server of this model"""
    for server in dict.fromkeys([server_of(name, entry), "embed", "rerank"]):
        if running_model(server) == name:
            return load(server)["url"]
    die("%s does not run. First: bun-engine start %s%s" % (name, server_of(name, entry), "" if embed_models.SERVED.get(server_of(name, entry)) == name else " --model " + name))


def rows():
    known, chosen, bench, tuned = embed_models.every(), {embed_models.chosen(c) for c in embed_models.STANDARD}, embed_models.read("bench.json"), embed_models.read("tune.json")
    out = []
    for name, m in known.items():
        startable = embed_models.startable(m)
        server = server_of(name, m) if startable else None
        out.append({"name": name, "category": m["category"], "title": m["title"], "license": m["license"], "bytes": m.get("bytes"),
                    "startable": startable, "here": embed_models.here(name, m), "server": server, "running": startable and running_model(server) == name,
                    "chosen": name in chosen, "choosable": startable and m["category"] in embed_models.STANDARD, "note": m.get("missing") or m.get("note"),
                    "tuned": tuned.get(name), "bench": [v for v in bench.values() if v["model"] == name]})
    return out


def listing(names, got, extra):
    found = rows()
    if "json" in got:
        return say(json.dumps({"categories": embed_models.CATEGORIES, "models": found, "again": AGAIN}))
    for category, title in embed_models.CATEGORIES.items():
        say(title)
        for r in [r for r in found if r["category"] == category]:
            state = "running" if r["running"] else "installed" if r["here"] else "-" if r["startable"] else "not usable"
            say("  %-22s %-10s %8s  %s%s" % (r["name"], state, "%.2f GB" % (r["bytes"] / 1e9) if r["bytes"] else "", r["license"], ", chosen" if r["chosen"] else ""))
            if not r["startable"] and r["name"] != "bm25":
                say("      %s" % r["note"])
    say("get one: bun-engine download NAME; start: bun-engine start SERVER (\"embeddings use NAME\": which one the pool, diet and databases take)")


def use(names, got, extra):
    try:
        category = embed_models.choose(names[0])
    except ValueError as e:
        die(str(e))
    say("chosen  : %s, from the next start of the pool, the diet and \"embed\" on%s" % (names[0], "\nnote    : " + AGAIN if category == "dense" else ""))


def delete(names, got, extra):
    name, known = names[0], embed_models.every()
    entry = known.get(name)
    if not entry or not embed_models.startable(entry):
        die("no such model with files: " + name)
    if any(running_model(s) == name for s in SERVERS if s in embed_models.SERVED or s == "embed"):
        die("%s runs: stop it first" % name)
    folder = "%s/%s/" % (embed_models.models_dir(), entry["folder"])
    # a second file that another model also names (the picture reader of a family) stays as long as that one is here
    files = [folder + entry["file"]] + [folder + entry["mmproj"][0] for _ in [0] if "mmproj" in entry and not any(
        n != name and m.get("mmproj") == entry["mmproj"] and os.path.isfile(folder + m["file"]) for n, m in known.items())]
    gone = [f for f in files if os.path.isfile(f)]
    for file in gone:
        os.remove(file)
    say("deleted : %s" % ", ".join(gone) if gone else "nothing to delete: %s is not downloaded" % name)


def vector(names, got, extra):
    """standard input: one text; what it becomes"""
    text = sys.stdin.read().strip()
    name = got.get("model") or embed_models.chosen()
    entry = embed_models.every().get(name)
    if not text or not entry or not embed_models.startable(entry) or entry["category"] not in ("dense", "multimodal"):
        die("a text on standard input, and a dense model")
    try:
        start = time.time()
        found, tokens = embed_work.vectors(url_for(name, entry), [text])
    except (OSError, ValueError, KeyError, TypeError) as e:
        die("no answer from %s: %s" % (name, e))
    got_ = {"model": name, "tokens": tokens, "ms": round(1000 * (time.time() - start)), "vector": [round(x, 5) for x in found[0]]}
    say(json.dumps(got_) if "json" in got else "%s: %d numbers, %d tokens, %d ms\n%s ..." % (name, len(found[0]), tokens, got_["ms"], got_["vector"][:8]))


def compare(names, got, extra):
    """standard input: first line a text or question, each further line a text to put in order"""
    lines = [x.strip() for x in sys.stdin.read().split("\n") if x.strip()]
    if len(lines) < 2:
        die("standard input: a question in the first line, then a text in each further line")
    name, known = got.get("model") or embed_models.chosen(), embed_models.every()
    entry = known.get(name)
    if not entry or not embed_models.startable(entry):
        die("no such model to ask: " + name)
    query, texts = lines[0], lines[1:]
    try:
        if len(texts) == 1 and entry["category"] in ("dense", "multimodal"):
            a, b = embed_work.vectors(url_for(name, entry), [query, texts[0]])[0]
            order, how = [(embed_work.cosine(a, b), texts[0])], "similarity of the two texts (cosine)"
        else:
            found = embed_work.ranked(url_for(name, entry), entry, query, texts)
            order = sorted(zip(found, texts), key=lambda x: -x[0])
            how = {"rerank": "the reranker's score", "multi": "MaxSim over the token vectors"}.get(entry["category"], "nearness to the question (cosine)")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        die("no answer from %s: %s" % (name, e))
    if "json" in got:
        return say(json.dumps({"model": name, "how": how, "hits": [{"score": round(s, 4), "text": t} for s, t in order]}))
    say("%s, by %s" % (how, name))
    for score, text in order:
        say("%8.4f  %s" % (score, text))


def measured(names):
    known = embed_models.every()
    names = names or [n for n, m in known.items() if embed_models.here(n, m) and m["category"] != "sparse" and not m.get("like")]
    if not names:
        die("no model is downloaded: bun-engine download embed")
    for name in names:
        if name not in known or not embed_models.startable(known[name]):
            die("no such model to measure: " + name)
    return names


def bench(names, got, extra):
    failed = []
    for name in measured(names):
        try:
            r = embed_work.bench(name, got.get("gpu"), got.get("questions"))
        except (OSError, ValueError, KeyError, TypeError) as e:
            say("%-22s failed: %s" % (name, e))
            failed.append(name)
            continue
        embed_work.keep_bench(r)
        say("%-22s %-6s load %5.1f s  %7.2f texts/s%s  %s MiB RAM%s  right text first %d, in three %d of %d" % (
            name, r["where"], r["load_seconds"], r["texts_per_second"], "  %d tokens/s" % r["tokens_per_second"] if r["tokens_per_second"] else "",
            r["ram_mib"] or "?", ", %d MiB on the card" % r["vram_mib"] if r["vram_mib"] else "", r["hit_first"], r["hit_three"], r["questions"]))
    if failed:
        die("not measured: " + ", ".join(failed))


def tune(names, got, extra):
    name = names[0] if names else embed_models.chosen()
    measured([name])
    try:
        embed_work.tune(name, got.get("gpu"), say)
    except (OSError, ValueError, KeyError, TypeError) as e:
        die(str(e))


def ask_running(tell):
    """every embedding server that runs is asked once whether the fitting text comes first; -> (how many run, the names of those that fail)"""
    bad, known, asked = [], embed_models.every(), 0
    for server in ["embed"] + [s for s in embed_models.SERVED if s != "embed"]:
        name = running_model(server)
        if not name:
            continue
        asked += 1
        url, entry = load(server)["url"], known.get(name)
        try:
            if health(url) != "ready" or not entry:
                raise ValueError("it does not answer yet" if entry else "unknown model")
            got_back = embed_work.ranked(url, entry, "What is the capital of France?", ["Paris is the capital of France.", "Bananas are a yellow fruit."])
            ok = got_back[0] > got_back[1]
            tell("%-4s %s (%s): %s" % ("ok" if ok else "FAIL", server, name, "the fitting text comes first" if ok else "the other text comes first: this file does not work"))
            bad += [] if ok else [server]
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            tell("FAIL %s (%s): %s" % (server, name, e))
            bad.append(server)
    return asked, bad


def check(names, got, extra):
    """like a doctor for these servers: every one that runs is asked once"""
    asked, bad = ask_running(say)
    if not asked:
        say("no embedding server runs (bun-engine start embed)")
    if bad:
        die("not working: " + ", ".join(bad))


def doctor():
    """what "hardware" says about the embedding servers; nothing where no model is downloaded and no server runs"""
    here = [n for n, m in embed_models.every().items() if embed_models.startable(m) and embed_models.here(n, m)]
    lines = []
    asked = ask_running(lines.append)[0]
    if here and not engine_built():
        lines.append("llama.cpp is not built, so no downloaded model can start: bin/bun-engine llama build")
    if here and not asked:
        lines.append("none runs (downloaded: %s). Start one: bin/bun-engine start embed; each asked in turn: bin/bun-engine embeddings bench" % ", ".join(here))
    if lines:
        say("\nembedding servers:")
        for line in lines:
            say("- " + line)


NAME = [arg("NAME", hint="bge-m3")]
command("embeddings", "embedding and reranker models by category: license, size, downloaded, running, chosen", options=[JSON], own=True, reads=True, label="Models")(listing)
command("embeddings use", "the model that the pool, the diet and the databases use", args=NAME, own=True, label="Use",
        confirm="Use \"{0}\"? With another dense model every file has to be embedded again.")(use)
command("embeddings delete", "removes a downloaded model's files", args=NAME, own=True, label="Delete", danger=True,
        confirm="Delete the downloaded files of \"{0}\"?")(delete)
command("embeddings compare", "similarity of two texts, or texts put in order for a question (standard input, one a line); the model's server has to run",
        options=[opt("stdin", label="text from standard input"), opt("model", "NAME", "Model"), JSON], own=True, reads=True, label="Compare")(compare)
command("embeddings vector", "the vector a text becomes (standard input); the model's server has to run",
        options=[opt("stdin", label="text from standard input"), opt("model", "NAME", "Model"), JSON], own=True, reads=True, label="Vector")(vector)
command("embeddings bench", "texts/s, tokens/s, memory and hit rate of downloaded models, each with a server of its own",
        args=[arg("NAME", required=False, many=True)], options=[GPU, opt("questions", "FILE", "Your questions", web=False)], web=False)(bench)
command("embeddings tune", "the fastest threads and batch size for a model; what changes vectors is only reported", args=[arg("NAME", required=False)],
        options=[GPU], web=False)(tune)  # the page runs bench and tune as jobs
command("embeddings check", "asks every running embedding server once whether the fitting text comes first", own=True, reads=True, label="Check")(check)
