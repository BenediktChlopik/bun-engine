"""A reranker on the CPU for diet and the sources: a small model reads the question together with each of the best passages that were found and says how well
they fit, and these go first. It runs on llama-server's /v1/rerank, on this PC only. Off unless asked for, and without its model, its server or an answer in
time everything stays in the order it was found in. How long it takes on a CPU and what it does for the answers has not been measured.

  reranker, process = setup(port)              (None, None): nothing to use
  found = reranker.order(query, found, text)   the same list if it cannot be asked
  stop(process)                                at the end

The model is Qwen3-Reranker-0.6B as GGUF (models/rerank/, or RERANK_MODEL). Nothing here downloads it."""
import http.client
import json
import math
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401
import embed_models  # noqa: E402  the chosen reranker

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = ROOT + "/models/rerank/qwen3-reranker-0.6b-q8_0.gguf"
MOST = 16  # passages that one lookup reads; the ones behind them keep their place. A guess, not measured
WAIT = 10.0  # seconds for one lookup; then the order as found. A guess
REST = 60.0  # seconds without asking after it did not answer, so that not every request waits
QUERY = 2000  # characters of the question, its end
TEXT = 2000  # characters of a passage, its beginning
# a text that fits and one that does not: a GGUF without the reranker's last layer answers, but with numbers that mean nothing
PROBE = ("What is the capital of France?", ["Paris is the capital of France.", "Bananas are a yellow fruit."])


def note(text):
    print("rerank  : " + text, flush=True)


class Reranker:
    def __init__(self, port, wait=WAIT, most=MOST, rest=REST):
        self.port, self.wait, self.most, self.rest = port, wait, most, rest
        self.good, self.until = None, 0.0  # good: did the model tell the probe's two texts apart

    def ask(self, query, texts, timeout):
        """the score of every text, in the order of the texts"""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)  # no proxy: it stays on this PC
        try:
            c.request("POST", "/v1/rerank", json.dumps({"query": query, "documents": texts}), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise ValueError("status %d" % r.status)
            got = {d["index"]: float(d["relevance_score"]) for d in json.loads(r.read(4 * 2**20))["results"]}
        finally:
            c.close()
        scores = [got[i] for i in range(len(texts))]
        if not all(map(math.isfinite, scores)):
            raise ValueError("a score that is no number")
        return scores

    def scores(self, query, texts, timeout=None):
        """how well each of TEXTS fits QUERY, or None: not now"""
        if not query.strip() or not texts or time.monotonic() < self.until or self.good is False:
            return None
        timeout = self.wait if timeout is None else timeout
        try:
            if self.good is None:
                fits, other = self.ask(*PROBE, timeout)
                self.good = fits - other > 0.5
                if not self.good:
                    note("this model does not tell a fitting text from another one (%.3g, %.3g): not used" % (fits, other))
                    return None
            return self.ask(query[-QUERY:], [t[:TEXT] for t in texts], timeout)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, http.client.HTTPException) as e:
            self.until = time.monotonic() + self.rest
            note("no answer (%s): the order as found, asked again in %.0f s" % (type(e).__name__, self.rest))
            return None

    def order(self, query, items, text=str, timeout=None):
        """ITEMS (best first as they were found) with the first self.most in the reranker's order; ITEMS itself if it cannot be asked"""
        if len(items) < 2:
            return items
        head = list(items[:self.most])
        scores = self.scores(query, [text(x) for x in head], timeout)
        if scores is None:
            return items
        return [x for _, x in sorted(zip(scores, head), key=lambda pair: -pair[0])] + list(items[self.most:])


def command(binary, model, port, threads=None):
    """llama-server as a reranker on the CPU: one request at a time, a question and a passage computed 512 tokens at a time"""
    return [binary, "-m", model, "--reranking", "-c", "4096", "-b", "4096", "-ub", "512", "-np", "1", "--cache-ram", "0", "-ngl", "0",
            *(["-t", str(threads)] if threads else []), "--host", "127.0.0.1", "--port", str(port)]


def answers(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        c.request("GET", "/health")
        return c.getresponse().status in (200, 503)  # 503: it still loads
    except (OSError, http.client.HTTPException):
        return False
    finally:
        c.close()


def chosen():
    """the reranker that "embeddings use" chose, else the usual one"""
    name = embed_models.chosen("rerank")
    return MODEL if name == embed_models.STANDARD["rerank"] else embed_models.file_of(name)


def setup(port, wait=WAIT, model=None, binary=None):
    """(Reranker, the server's process if we started it). A server that answers on PORT is used; without one and without model or llama-server:
    (None, None). It does not wait for the model to load: until then the order stays as found"""
    if answers(port):
        return Reranker(port, wait), None
    model = model or os.environ.get("RERANK_MODEL") or chosen()
    binary = binary or (os.environ.get("Q4_BIN") or ROOT + "/runs/llama.cpp/build/bin") + "/llama-server"
    if not os.path.isfile(model) or not os.access(binary, os.X_OK):
        note("off: no %s" % ("model " + model if not os.path.isfile(model) else "llama-server (bin/bun-engine llama build)"))
        return None, None
    try:  # no card: a CUDA program takes a few hundred MiB of one just by looking at it
        process = subprocess.Popen(command(binary, model, port, os.environ.get("THREADS")), env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                                   start_new_session=True)
    except OSError as e:
        note("off: llama-server did not start (%s)" % e)
        return None, None
    note("on the CPU, port %d" % port)
    return Reranker(port, wait), process


def stop(process):
    """ends the server that setup() started, and waits for it"""
    if process and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
