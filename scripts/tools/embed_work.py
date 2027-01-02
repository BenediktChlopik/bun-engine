"""What is done with the embedding models of embed_models.py: asking their servers (vectors, scores, token vectors), BM25 without a model, and measuring
and tuning them. Only the standard library. "bench" and "tune" start a server of their own on a free port and end it; running servers stay as they are."""
import contextlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import embed_models

ROOT = embed_models.ROOT
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # these servers are on this PC or in the home network
QUESTIONS = ROOT + "/benchmarks/embed_questions.json"
WAIT = float(os.environ.get("EMBED_WAIT", 300))  # seconds for a server to load its model


def post(url, body, timeout=120):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with LOCAL.open(request, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise ValueError("the server refuses it (status %d): %s" % (e.code, e.read(300).decode(errors="replace"))) from None


BROKEN = ("the model gave a broken vector (NaN): not used. Known for some models in half precision; "
          "try the server with -- -fa off, or another quantization")


def unit(v):
    if None in v:  # llama-server writes a NaN as null
        raise ValueError(BROKEN)
    size = math.sqrt(sum(x * x for x in v)) or 1.0
    if not math.isfinite(size):
        raise ValueError(BROKEN)
    return [x / size for x in v]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))  # of unit vectors


def vectors(url, texts):
    """(a unit vector for every text, tokens the server counted) from /v1/embeddings"""
    got = post(url + "/v1/embeddings", {"input": texts})
    rows = sorted(got["data"], key=lambda x: x.get("index", 0))
    if len(rows) != len(texts):
        raise ValueError("%d vectors for %d texts" % (len(rows), len(texts)))
    return [unit(d["embedding"]) for d in rows], int((got.get("usage") or {}).get("prompt_tokens") or 0)


def token_vectors(url, texts, timeout=120):
    """for every text the unit vector of each of its tokens, from llama-server's /embedding with pooling "none" """
    got = post(url + "/embedding", {"content": texts}, timeout)
    rows = sorted(got if isinstance(got, list) else [got], key=lambda x: x.get("index", 0))
    if len(rows) != len(texts) or not all(r["embedding"] and isinstance(r["embedding"][0], list) for r in rows):
        raise ValueError("no vectors per token: the server has to run with --pooling none")
    return [[unit(v) for v in r["embedding"]] for r in rows]


def maxsim(query, document):
    """late interaction: for every token of the question the nearest token of the text; their mean"""
    return sum(max(cosine(q, d) for d in document) for q in query) / max(len(query), 1)


def scores(url, query, texts):
    """a reranker's score for every text, in the order of the texts"""
    got = {d["index"]: float(d["relevance_score"]) for d in post(url + "/v1/rerank", {"query": query, "documents": texts})["results"]}
    return [got[i] for i in range(len(texts))]


def bm25(words, documents, k1=1.2, b=0.75):
    """words: the question's; documents: [[word, ...], ...]. -> a score from 0 to 1 for every document: BM25 as a share of the most these words could give"""
    words, count = set(words), len(documents)
    if not words or not count:
        return [0.0] * count
    often = {w: 0 for w in words}
    tallies = []
    for d in documents:
        tally = {}
        for w in d:
            if w in words:
                tally[w] = tally.get(w, 0) + 1
        tallies.append((tally, len(d)))
        for w in tally:
            often[w] += 1
    mean = sum(n for _, n in tallies) / count or 1.0
    weight = {w: math.log(1 + (count - often[w] + 0.5) / (often[w] + 0.5)) for w in words}
    most = sum(weight.values()) * (k1 + 1)
    return [sum(weight[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * n / mean)) for w, f in tally.items()) / most for tally, n in tallies]


def ranked(url, entry, query, texts):
    """how well each text fits the question, by this model's own way"""
    if entry["category"] == "rerank":
        return scores(url, query, texts)
    if entry["category"] == "multi":
        asked, *rest = token_vectors(url, [query] + texts)
        return [maxsim(asked, d) for d in rest]
    asked = vectors(url, [embed_models.instruct(INSTRUCT) + query])[0][0]
    return [cosine(asked, v) for v in vectors(url, texts)[0]]


INSTRUCT = "Instruct: Given a question or a task, retrieve code, documentation and notes that help with it\nQuery: "


def free_port():
    with contextlib.closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def peak_mib(pid):
    """the most RAM that a process had, in MiB; None: not to be seen"""
    try:
        with open("/proc/%d/status" % pid) as f:
            return next(int(line.split()[1]) // 1024 for line in f if line.startswith("VmHWM:"))
    except (OSError, StopIteration, ValueError):
        return None


def vram_mib(pid):
    """the card memory that a process holds now, in MiB, as nvidia-smi says; None: not to be seen (also in a container, where the numbers of processes differ)"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        rows = [x.split(",") for x in r.stdout.splitlines() if r.returncode == 0]
        return sum(int(mib) for p, mib in rows if int(p) == pid) or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@contextlib.contextmanager
def server(name, gpu=None, threads=None, batch=None, parallel=None):
    """an own server of this model; gives (address, process, seconds to load). Ended in any case"""
    port = free_port()
    words = [sys.executable, ROOT + "/bin/bun-engine", "embed", "--model", name, "--port", str(port)]
    for flag, value in (("--gpu", gpu), ("--threads", threads), ("--batch", batch), ("--parallel", parallel)):
        words += [flag, str(value)] if value is not None else []
    with tempfile.TemporaryFile("w+") as log:
        start = time.time()
        process = subprocess.Popen(words, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                                   env=dict(os.environ, Q4_HOST="127.0.0.1", BUN_ENGINE_INTERNAL="1"))
        try:
            url = "http://127.0.0.1:%d" % port
            while True:
                if process.poll() is not None or time.time() - start > WAIT:
                    log.seek(0)
                    raise ValueError("the server of %s did not start:\n%s" % (name, "\n".join(log.read().splitlines()[-8:])))
                try:
                    with LOCAL.open(url + "/health", timeout=3) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.3)
            yield url, process, time.time() - start
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def questions(file=None):
    with open(file or QUESTIONS) as f:
        got = [(x["question"], x["text"]) for x in json.load(f)]
    if not got:
        raise ValueError("no questions in " + (file or QUESTIONS))
    return got


def speed(url, entry, texts, rounds=2):
    """(texts a second, tokens a second or None); one warm-up first"""
    if entry["category"] == "rerank":
        ask = lambda: (scores(url, "What is this about?", texts), 0)
    elif entry["category"] == "multi":
        ask = lambda: (token_vectors(url, texts), 0)
    else:
        ask = lambda: vectors(url, texts)
    ask()
    start, tokens = time.time(), 0
    for _ in range(rounds):
        tokens += ask()[1]
    seconds = max(time.time() - start, 1e-6)
    return rounds * len(texts) / seconds, tokens / seconds if tokens else None


def bench(name, gpu=None, file=None):
    """one model: load time, texts and tokens a second, peak RAM, and how often the right text is first (or among the first three)"""
    entry, pairs = embed_models.every()[name], questions(file)
    texts = [t for _, t in pairs]
    with server(name, gpu) as (url, process, load):
        per_second, tokens = speed(url, entry, texts)
        first = three = 0
        for i, (question, _) in enumerate(pairs):
            got = ranked(url, entry, question, texts)
            place = sum(s > got[i] for s in got)
            first, three = first + (place == 0), three + (place < 3)
        memory, video = peak_mib(process.pid), vram_mib(process.pid) if gpu is not None else None
    return {"model": name, "where": "card %s" % gpu if gpu is not None else "CPU", "load_seconds": round(load, 1), "texts_per_second": round(per_second, 2),
            "tokens_per_second": round(tokens) if tokens else None, "ram_mib": memory, "vram_mib": video, "hit_first": first, "hit_three": three, "questions": len(pairs),
            "at": time.strftime("%Y-%m-%d %H:%M")}


def keep_bench(result):
    embed_models.write("bench.json", {**embed_models.read("bench.json"), "%s, %s" % (result["model"], result["where"]): result})


def tune_card(name, entry, gpu, texts, say):
    """on a card the batch and the requests at once (llama-server -np) make the speed; only what gives the same vectors is kept"""
    batches = [512, 1024, 2048] if entry["pooling"] in ("last", "rank") else [None]
    dense = entry["category"] in ("dense", "multimodal")
    best, base = None, None
    for parallel in (1, 4, 8):
        for batch in batches:
            try:
                with server(name, gpu, None, batch, parallel) as (url, _, _):
                    got = speed(url, entry, texts)[0]
                    now = vectors(url, texts[:3])[0] if dense else None
            except (OSError, ValueError) as e:  # often: the card's memory is too small for this many at once
                say("card %s  : %d at once%s: not possible (%s)" % (gpu, parallel, ", batch %d" % batch if batch else "", str(e).splitlines()[0]))
                continue
            base = base or now
            same = now is None or min(map(cosine, now, base)) > 0.999
            say("card %s  : %d at once%s: %.2f texts/s%s" % (gpu, parallel, ", batch %d" % batch if batch else "", got,
                                                          "" if same else ", other vectors: not taken"))
            if same and (best is None or got > best[0]):
                best = got, parallel, batch
    if best is None:
        say("card %s  : nothing ran there" % gpu)
        return
    kept = embed_models.read("tune.json")
    mine = kept.setdefault(name, {})
    mine.setdefault("cards", {})[str(gpu)] = {"parallel": best[1], **({"batch": best[2]} if best[2] else {}), "texts_per_second": round(best[0], 2)}
    embed_models.write("tune.json", kept)
    say("kept    : for card %s %d at once%s, used by: start %s --gpu %s. The card is not taken by itself, it is the chat model's"
        % (gpu, best[1], ", batch %d" % best[2] if best[2] else "", entry.get("server", "embed"), gpu))


def tune(name, gpu=None, say=print):
    """threads and batch size by texts a second; only what gives the same vectors is kept. The card and other quants are only reported"""
    entry, cores = embed_models.every()[name], os.cpu_count() or 2
    texts = [t for _, t in questions()]
    batches = [512, 256, 1024] if entry["pooling"] in ("last", "rank") else [None]
    tries = [(t, b) for t in dict.fromkeys([max(cores // 2, 1), max(cores // 4, 1), cores]) for b in batches]
    best, base = None, None
    for threads, batch in tries:
        with server(name, None, threads, batch) as (url, _, _):
            got = speed(url, entry, texts)[0]
            now = vectors(url, texts[:3])[0] if entry["category"] in ("dense", "multimodal") else None
        base = base or now
        same = now is None or min(map(cosine, now, base)) > 0.999
        say("threads %d%s: %.2f texts/s%s" % (threads, ", batch %d" % batch if batch else "", got, "" if same else ", other vectors: not taken"))
        if same and (best is None or got > best[0]):
            best = got, threads, batch
    kept = {"threads": best[1], **({"batch": best[2]} if best[2] else {}), "texts_per_second": round(best[0], 2)}
    cards = embed_models.read("tune.json").get(name, {}).get("cards")
    embed_models.write("tune.json", {**embed_models.read("tune.json"), name: {**kept, **({"cards": cards} if cards else {})}})
    say("kept    : %d threads%s, %.2f texts/s on the CPU" % (best[1], ", batch %d" % best[2] if best[2] else "", best[0]))
    if gpu is not None:
        tune_card(name, entry, gpu, texts, say)
    report_quants(name, entry, texts, say)
    return kept


def report_quants(name, entry, texts, say):
    """the speed of the other downloaded quantizations of this model. None is taken: their vectors are other ones"""
    family = entry.get("like") or name
    others = [n for n, m in embed_models.every().items() if n != name and (m.get("like") or n) == family and embed_models.here(n, m)]
    for other in others:
        try:
            with server(other) as (url, _, _):
                got = speed(url, embed_models.every()[other], texts)[0]
        except (OSError, ValueError, KeyError, TypeError) as e:
            say("quant %s: not measured (%s)" % (other, e))
            continue
        say("quant %s: %.2f texts/s on the CPU, not taken" % (other, got))
    if others:
        say("quants  : another quantization gives other vectors, so none is taken by itself. Their hits: bun-engine embeddings bench %s %s" % (name, " ".join(others)))
