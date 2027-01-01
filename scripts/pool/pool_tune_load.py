"""The work that "pool tune" gives the whole pool for every try, always the same: people with long chats, one more than there are PCs, and short questions
in between. A part of pool_tune.py."""

import http.client
import json
import os
import sys
import threading
import time

HOST, MODEL = "127.0.0.1", "all"  # "bench --load" (pool_tune_bench.py) names the running server and its model
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(ROOT + "/benchmarks")
from bench_tps import lines  # noqa: E402

PACE = float(os.environ.get("POOL_TUNE_PACE", 1))  # the tests wait less
APART = 2  # seconds between the first messages of two long chats
SHORT_AT = 4, 12, 24, 40  # seconds: when somebody asks something short
FIRST, NEXT, SHORT = 256, 192, 96  # tokens of an answer
TURNS = 2  # further messages of a long chat
QUESTIONS = ("Why is the sky blue?", "What does a lock keeper do?", "How does a kettle know that the water boils?", "Why do cats purr?")


def ask(port, messages, tokens, model=None, extra=None):
    """one streamed answer: {"start", "first", "end": by the clock, "tokens", "text"}. extra: more fields of the request"""
    body = {"model": model or MODEL, "messages": messages, "max_tokens": tokens, "temperature": 0, "stream": True, "chat_template_kwargs": {"enable_thinking": False}, **(extra or {})}
    out = {"start": time.monotonic(), "first": None, "tokens": 0, "text": ""}
    c = http.client.HTTPConnection(HOST, port, timeout=3600)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError("HTTP %d: %s" % (r.status, r.read(300).decode(errors="replace")))
        while line := r.readline():
            if line.startswith(b"data: {"):
                heard(out, json.loads(line[5:]))
    finally:
        c.close()
    if out["first"] is None:
        raise RuntimeError("an answer without a word")
    out["end"] = time.monotonic()
    return out


def heard(out, piece):
    """one piece of a stream"""
    if "error" in piece:
        raise RuntimeError(str(piece["error"])[:300])
    delta = ((piece.get("choices") or [{}])[0].get("delta")) or {}
    word = delta.get("content") or delta.get("reasoning_content") or ""
    if word:
        out["first"] = out["first"] or time.monotonic()
        out["tokens"] += 1
        out["text"] += word
    out["tokens"] = (piece.get("timings") or {}).get("predicted_n") or out["tokens"]  # the engine's own count, with the last piece


def long_chat(port, name, fill, done):
    """somebody who hands over a long text and asks on. The first line is new in every run: nothing may be known from the run before"""
    chat = [{"role": "user", "content": "Shift report %s.\n%sWrite down what happened at these stations, in order." % (name, lines(max(fill // 16, 1)))}]
    for turn in range(TURNS + 1):
        r = ask(port, chat, NEXT if turn else FIRST)
        done.append(dict(r, kind="long"))
        chat += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": "New reports.\n%sGo on." % lines(20)}]


def day(port, run, people, fill):
    """{"mean": seconds until an answer is complete, "total": tok/s of the long chats together, by the clock, "wait": seconds a short question waits for its first word,
    "seconds"}, or {"error"}"""
    done, errors = [], []

    def after(seconds, work, *a):
        def go():
            time.sleep(seconds * PACE)
            try:
                work(*a)
            except (OSError, RuntimeError, ValueError, http.client.HTTPException) as e:
                errors.append("%s: %s" % (type(e).__name__, e))
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t

    def short(i):
        done.append(dict(ask(port, [{"role": "user", "content": "Question %s-%d. %s" % (run, i, QUESTIONS[i % len(QUESTIONS)])}], SHORT), kind="short"))

    began = time.monotonic()
    threads = [after(i * APART, long_chat, port, "%s-%d" % (run, i), fill, done) for i in range(people)] + [after(at, short, i) for i, at in enumerate(SHORT_AT)]
    for t in threads:
        while t.is_alive():  # in pieces, so that Ctrl-C is heard
            t.join(0.5)
    if errors:
        return {"error": errors[0]}
    long = [r for r in done if r["kind"] == "long"]  # the short questions come at fixed times: they would end the clock on a fast pool
    took = max(r["end"] for r in long) - began
    waits = [r["first"] - r["start"] for r in done if r["kind"] == "short"]
    return {"mean": sum(r["end"] - r["start"] for r in done) / len(done), "total": sum(r["tokens"] for r in long) / took, "wait": sum(waits) / len(waits), "seconds": took}


def speed(port, run, fill=2000):
    """[characters read, characters written a second] of one PC that does nothing else: what the pool learns by itself after a few answers"""
    text = "Weather log %s.\n%sTell the story of these stations." % (run, lines(fill // 16))
    r = ask(port, [{"role": "user", "content": text}], 128)
    return [len(text) / max(r["first"] - r["start"], 1e-3), len(r["text"]) / max(r["end"] - r["first"], 1e-3)]
