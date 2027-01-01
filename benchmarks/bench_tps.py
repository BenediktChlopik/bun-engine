#!/usr/bin/env python3
"""Measure tok/s of a running llama-server: bin/bun-engine bench [URL] [--fill N]      (default http://127.0.0.1:8080)
Other OpenAI-compatible servers (Strata, vLLM) work too: without llama.cpp's own timings the stream is measured from outside.
Three kinds of text, 512 tokens each, twice; the first round also fills the expert cache and is not counted. Then one long prompt.
--with URL2: measure both servers alone and then at the same time (bin/bun-engine dual).
--users N: N requests at the same time, speed of each and in total (by the clock, total_speed); the key comes from BENCH_KEYS (comma-separated, one per user).
--fill N: instead, read a prompt of about N tokens and measure generation behind it: the speed with a full context window.
--runs N: count N rounds instead of one, so that median and spread mean something. --german: then a German text too, never part of the mean.
--json FILE: write commit, server, GPUs, every single run, and median, spread and draft acceptance per text.
"""
import argparse
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request

TASKS = {"prose": "Write a long short story about a lighthouse keeper in winter.",
         "code": "Write a complete Python module with a binary search tree: insert, delete, search, iteration, and unit tests.",
         "edit": "Repeat this function three times, each time renaming one variable:\n\ndef total(items):\n    result = 0\n    for item in items:\n        result += item.price * item.count\n    return result\n"}
GERMAN = {"german": "Schreibe eine lange Kurzgeschichte über einen Leuchtturmwärter im Winter."}  # not in TASKS: the mean must stay comparable


def ask(url, text, n, cache=False, key=None):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "cache_prompt": cache}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + key} if key else {})))
    if url not in OTHER:
        try:
            r = json.load(urllib.request.urlopen(req, timeout=7200))
            if "timings" in r:
                return dict(r["timings"], finish_reason=(r.get("choices") or [{}])[0].get("finish_reason"))
        except urllib.error.HTTPError as e:
            if e.code not in (400, 404, 422):              # e.g. "model is missing"
                raise
        OTHER[url] = first_model(url, key)
        print("not a llama-server: tok/s measured here, from the first to the last piece of the stream", flush=True)
    return ask_stream(url, body, key)


OTHER = {}  # servers without llama.cpp's "timings": url -> name of their model


def first_model(url, key):
    try:
        req = urllib.request.Request(url + "/v1/models", headers={"Authorization": "Bearer " + key} if key else {})
        return json.load(urllib.request.urlopen(req, timeout=30))["data"][0]["id"]
    except (OSError, ValueError, LookupError):
        return "default"


def ask_stream(url, body, key):
    """the same numbers for any OpenAI-compatible server (Strata, vLLM, ...), by the clock of this program"""
    body = {k: v for k, v in body.items() if k != "cache_prompt"} | {"model": OTHER[url], "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + key} if key else {})))
    t0, first, last, pieces, usage, reason = time.time(), None, None, 0, {}, None
    with urllib.request.urlopen(req, timeout=7200) as f:
        for line in f:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            r = json.loads(line[5:])
            usage = r.get("usage") or usage
            for c in r.get("choices") or []:
                reason = c.get("finish_reason") or reason
                if any(v for k, v in (c.get("delta") or {}).items() if k != "role"):
                    last = time.time()
                    first, pieces = first or last, pieces + 1
    if first is None:
        raise SystemExit("%s sent no text" % url)
    n, n_prompt = usage.get("completion_tokens") or pieces, usage.get("prompt_tokens") or 0
    return {"prompt_n": n_prompt, "prompt_ms": 1000 * (first - t0), "prompt_per_second": n_prompt / max(first - t0, 1e-6), "predicted_n": n,
            "predicted_ms": 1000 * (last - first), "predicted_per_second": (n - 1) / max(last - first, 1e-6), "finish_reason": reason}


def total_speed(replies):
    """tok/s of several chats together, by the clock: replies = [(time.time() when the answer was there, its timings)]. All their tokens over the time from
    the first word of any chat to the last word of all. Adding up the chats' own speeds would count those that write one after the other as if at once"""
    spans = [(end - t["predicted_n"] / t["predicted_per_second"], end, t["predicted_n"]) for end, t in replies if t.get("predicted_per_second", 0) > 0]
    return sum(n for _, _, n in spans) / max(max(end for _, end, _ in spans) - min(start for start, _, _ in spans), 1e-6) if spans else 0.0


def record(runs, url, phase, text, t, counted=True):
    """keep one request for --json"""
    if runs is not None:
        runs.append({"url": url, "phase": phase, "text": text, "counted": counted, "timings": t})


def speculation(timings):
    """(accepted share of the drafted tokens, tokens per step) over some requests; (None, None) if nothing was drafted

    llama.cpp, tools/server/server-context.cpp: draft_n counts every token the draft proposed, draft_n_accepted those the model confirmed.
    Every pass of the model adds one token of its own to the accepted ones, and the first token of an answer comes from the prompt's last
    pass. So passes = predicted_n - 1 - draft_n_accepted. This also holds where a partly accepted draft is computed again from a checkpoint:
    two passes, two tokens more than accepted. The server's own "mean len" leaves out the passes without a draft and is therefore higher.
    If the text ends inside a draft (finish_reason "stop"), the accepted tokens behind the end count too: a few passes too few at most.
    """
    timings = [t for t in timings if t["predicted_n"] > 1]
    drafted, accepted = (sum(t.get(k, 0) for t in timings) for k in ("draft_n", "draft_n_accepted"))
    tokens = sum(t["predicted_n"] - 1 for t in timings)
    if not drafted:
        return None, None
    return accepted / drafted, tokens / (tokens - accepted) if tokens > accepted else None


def summary(runs):
    """one entry per server, phase and text, from the counted runs"""
    groups = {}
    for r in runs:
        if r["counted"] and r["text"] != "log":
            groups.setdefault((r["url"], r["phase"], r["text"]), []).append(r["timings"])
    out = []
    for (url, phase, text), ts in groups.items():
        v = [t["predicted_per_second"] for t in ts]
        rate, per_step = speculation(ts)
        out.append({"url": url, "phase": phase, "text": text, "in_mean": text in TASKS, "runs": len(v), "median": statistics.median(v), "min": min(v),
                    "max": max(v), "stdev": statistics.stdev(v) if len(v) > 1 else None, "draft_acceptance": rate, "tokens_per_step": per_step})
    return out


def output(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def server_info(url):
    """what /props tells; its "speculative.types" is left out: the server fills it with the default, not with its options"""
    try:
        p = json.load(urllib.request.urlopen(url + "/props", timeout=30))
        d = p.get("default_generation_settings") or {}
        sampling = {k: v for k, v in (d.get("params") or {}).items() if not k.startswith("speculative")}
        return dict({k: p.get(k) for k in ("model_alias", "model_path", "model_ftype", "build_info", "total_slots", "modalities")},
                    n_ctx=d.get("n_ctx"), default_params=sampling)
    except (OSError, ValueError, AttributeError):
        return None


def environment(urls):
    """commit and GPUs are those of the machine that runs this script"""
    git = ["git", "-C", os.path.dirname(os.path.abspath(__file__))]
    changes = output(git + ["status", "--porcelain", "--untracked-files=no"])
    gpus = output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "commit": output(git + ["rev-parse", "HEAD"]), "modified": None if changes is None else bool(changes),
            "gpus": None if gpus is None else [dict(zip(("name", "driver"), x.rsplit(", ", 1))) for x in gpus.splitlines()],
            "servers": [{"url": u, "props": server_info(u)} for u in urls]}


def lines(n):
    return "".join("%d: station %d reports wind %d and rain %d\n" % (i, i * 7 % 31, i * 13 % 47, i * 5 % 19) for i in range(n))


def fresh(text):
    """text behind a first line of its own, so that no server has its start: a long prompt out of the cache is not read again, and its length in tokens and
    its reading speed came out wrong (also against a server that was measured before)"""
    return "Run %s.\n%s" % (os.urandom(6).hex(), text)


def filled(url, tokens, runs=None, show=True):
    """tok/s behind a long prompt; the size of a line in tokens is measured first"""
    # another first line than the log's: a server keeps prompts in pieces, and would read the start of the log from there (issue #39)
    per_line = ask(url, fresh("Count these lines.\n" + lines(400)), 1)["prompt_n"] / 400
    log = fresh(lines(int(tokens / per_line)))
    t = ask(url, log + "Say OK.", 4, True)
    record(runs, url, "filled", "log", t)
    if show:
        print("read    %d tokens in %.0f s, %.0f tok/s" % (t["prompt_n"], t["prompt_ms"] / 1000, t["prompt_per_second"]), flush=True)
    speeds = []
    for name, task in TASKS.items():
        t = ask(url, log + "Ignore the log above. " + task, 256, True)
        record(runs, url, "filled", name, t)
        speeds.append(t["predicted_per_second"])
        if show:
            print("%-7s %6.1f tok/s behind about %d tokens" % (name, speeds[-1], tokens), flush=True)
    if show:
        print("mean    %.1f tok/s with a filled window" % (sum(speeds) / len(speeds)))
    return sum(speeds) / len(speeds)


def rounds(url, texts, tokens, show, repeat, runs):
    """tok/s of every counted run, after one round of warm-up"""
    speeds = []
    for rnd in range(1 + repeat):
        for name, text in texts.items():
            t = ask(url, text, tokens)
            record(runs, url, "alone", name, t, rnd > 0)
            n, ok = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
            if show:
                print("%-7s %-5s %6.1f tok/s, %4d tokens%s" % ("warm-up" if rnd == 0 else "", name, t["predicted_per_second"], t["predicted_n"],
                                                              ", %d of %d drafted accepted" % (ok, n) if n else ""), flush=True)
            if rnd:
                speeds.append(t["predicted_per_second"])
    return speeds


def measure(url, tokens=512, show=True, prompt_lines=250, repeat=1, runs=None, warm=False):
    """(generation, prompt) tok/s.   warm: another prompt first, which does not count. The first long one after a start brings its experts from the disk and
    grows the engine's buffers: its speed jumped by 15 % from try to try, that of later ones by 1 %"""
    speeds = rounds(url, TASKS, tokens, show, repeat, runs)
    if warm:
        ask(url, fresh("Count the lines of this log.\n" + lines(prompt_lines)), 1)
    t = ask(url, fresh("Summarize this log in one word.\n" + lines(prompt_lines)), 4)
    record(runs, url, "alone", "log", t)
    return sum(speeds) / len(speeds), t["prompt_per_second"]


def together(urls, tokens=512, runs=None):
    """{url: tok/s} while all servers generate: a server that is done early goes on until the slowest one has finished its tasks"""
    speeds, errors, done, lock = {u: [] for u in urls}, [], threading.Event(), threading.Lock()

    def lane(url):
        try:
            while not done.is_set():
                for name, text in TASKS.items():
                    t = ask(url, text, tokens)
                    with lock:
                        record(runs, url, "together", name, t, not done.is_set())
                        if done.is_set():  # the end of this one ran without the other server
                            return
                        speeds[url].append(t["predicted_per_second"])
                        if all(len(s) >= len(TASKS) for s in speeds.values()):
                            done.set()
        except Exception as e:
            errors.append("%s: %s" % (url, e))
            done.set()

    threads = [threading.Thread(target=lane, args=(u,)) for u in urls]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise SystemExit("bench: " + errors[0])
    return {u: sum(s) / len(s) for u, s in speeds.items()}


def compare(urls, tokens=512, repeat=1, runs=None):
    alone = {u: measure(u, tokens, show=False, repeat=repeat, runs=runs)[0] for u in urls}
    both = together(urls, tokens, runs)
    for u in urls:
        print("%-28s alone %6.1f tok/s, together %6.1f tok/s (%.0f %%)" % (u, alone[u], both[u], 100 * both[u] / alone[u]))
    print("sum     %.1f tok/s with one request on each server, best single server %.1f tok/s" % (sum(both.values()), max(alone.values())))


def crowd(url, users, tokens=256, runs=None):
    """N people with a text each at the same time"""
    keys = [k for k in os.environ.get("BENCH_KEYS", "").split(",") if k] or [None]
    text = lambda i: "You are user %d. " % i + list(TASKS.values())[i % len(TASKS)]
    ask(url, text(0), tokens, key=keys[0])  # fills the expert cache
    alone = ask(url, text(0), tokens, key=keys[0])["predicted_per_second"]
    got, came, errors = [None] * users, [], []

    def one(i):
        try:
            t0 = time.time()
            got[i] = t = ask(url, text(i), tokens, key=keys[i % len(keys)])
            end = time.time()
            t["wall_s"] = end - t0
            came.append((end, t))
            record(runs, url, "users", list(TASKS)[i % len(TASKS)], t)
        except Exception as e:
            errors.append("user %d: %s" % (i, e))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(users)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise SystemExit("bench: " + errors[0])
    speeds = [t["predicted_per_second"] for t in got]
    for i, t in enumerate(got):
        print("user %-3d %6.1f tok/s, answer after %.0f s" % (i, speeds[i], t["wall_s"]))
    # "in total" as "rusting load" and "rusting tune" count it; with the time of reading in it, it would not compare with "alone"
    print("alone %.1f, together %.1f to %.1f tok/s each, %.1f in total" % (alone, min(speeds), max(speeds), total_speed(came)))


def details(runs):
    """what one line per run does not show; nothing with one run and no draft"""
    for x in summary(runs):
        if x["runs"] > 1:
            print("median  %-5s %6.1f tok/s, %.1f to %.1f in %d runs" % (x["text"], x["median"], x["min"], x["max"], x["runs"]))
        if x["draft_acceptance"] is not None:
            print("draft   %-5s %5.1f %% accepted%s" % (x["text"], 100 * x["draft_acceptance"],
                                                       ", %.2f tokens per step" % x["tokens_per_step"] if x["tokens_per_step"] else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8080")
    ap.add_argument("--with", dest="second", metavar="URL2")
    ap.add_argument("--fill", type=int, default=0, metavar="N")
    ap.add_argument("--users", type=int, default=0, metavar="N")
    ap.add_argument("--runs", type=int, default=1, metavar="N")
    ap.add_argument("--german", action="store_true")
    ap.add_argument("--json", metavar="FILE")
    o = ap.parse_args()
    if o.second and o.fill:
        ap.error("--with does not go together with --fill")
    if o.users and (o.second or o.fill or o.german or o.runs > 1):
        ap.error("--users goes only with --json")
    if o.runs < 1 or o.fill and o.runs > 1:
        ap.error("--runs needs at least 1 and does not go together with --fill")
    if o.german and (o.second or o.fill):
        ap.error("--german goes with neither --with nor --fill")
    if o.json and not os.access(os.path.dirname(os.path.abspath(o.json)), os.W_OK):  # before the long measurement, not after it
        ap.error("cannot write " + o.json)
    urls, runs = [u.rstrip("/") for u in (o.url, o.second) if u], []
    env = environment(urls) if o.json else {}
    if o.second:
        compare(urls, repeat=o.runs, runs=runs)
    elif o.users:
        crowd(urls[0], o.users, runs=runs)
    elif o.fill:
        filled(urls[0], o.fill, runs)
    else:
        print("mean    %.1f tok/s, reading a long prompt %.0f tok/s" % measure(urls[0], repeat=o.runs, runs=runs))
        if o.german:  # last, so that it changes nothing for the numbers above
            rounds(urls[0], GERMAN, 512, True, o.runs, runs)
        details(runs)
    if o.json:
        means = {}
        for r in runs:
            if r["counted"] and r["text"] in TASKS:
                means.setdefault((r["url"], r["phase"]), []).append(r["timings"]["predicted_per_second"])
        with open(o.json, "w") as f:
            json.dump(dict(env, fill=o.fill, mean=[{"url": u, "phase": p, "tok_s": sum(v) / len(v)} for (u, p), v in means.items()],
                           texts=summary(runs), runs=runs), f, indent=1, ensure_ascii=False)
            f.write("\n")
