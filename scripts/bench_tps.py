#!/usr/bin/env python3
"""Measure tok/s of a running llama-server: scripts/bantam.sh bench [URL] [--fill N]   (default http://127.0.0.1:8080)
Three kinds of text, 512 tokens each, twice; the first round also fills the expert cache and is not counted. Then one long prompt.
--with URL2: measure both servers alone and then at the same time (scripts/bantam.sh dual).
--fill N: instead, read a prompt of about N tokens and measure generation behind it: the speed with a full context window.
"""
import json
import sys
import threading
import urllib.request

TASKS = {"prose": "Write a long short story about a lighthouse keeper in winter.",
         "code": "Write a complete Python module with a binary search tree: insert, delete, search, iteration, and unit tests.",
         "edit": "Repeat this function three times, each time renaming one variable:\n\ndef total(items):\n    result = 0\n    for item in items:\n        result += item.price * item.count\n    return result\n"}


def ask(url, text, n, cache=False):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "cache_prompt": cache}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))["timings"]


def lines(n):
    return "".join("%d: station %d reports wind %d and rain %d\n" % (i, i * 7 % 31, i * 13 % 47, i * 5 % 19) for i in range(n))


def filled(url, tokens):
    """speed behind a long prompt; the size of a line in tokens is measured first"""
    per_line = ask(url, lines(400), 1)["prompt_n"] / 400
    log = lines(int(tokens / per_line))
    t = ask(url, log + "Say OK.", 4, True)
    print("read    %d tokens in %.0f s, %.0f tok/s" % (t["prompt_n"], t["prompt_ms"] / 1000, t["prompt_per_second"]), flush=True)
    speeds = []
    for name, task in TASKS.items():
        t = ask(url, log + "Ignore the log above. " + task, 256, True)
        speeds.append(t["predicted_per_second"])
        print("%-7s %6.1f tok/s behind about %d tokens" % (name, speeds[-1], tokens), flush=True)
    print("mean    %.1f tok/s with a filled window" % (sum(speeds) / len(speeds)))


def measure(url, tokens=512, show=True, prompt_lines=250):
    """(generation, prompt) tok/s"""
    speeds = []
    for rnd in range(2):
        for name, text in TASKS.items():
            t = ask(url, text, tokens)
            n, ok = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
            if show:
                print("%-7s %-5s %6.1f tok/s, %4d tokens%s" % ("warm-up" if rnd == 0 else "", name, t["predicted_per_second"], t["predicted_n"],
                                                              ", %d of %d drafted accepted" % (ok, n) if n else ""), flush=True)
            if rnd:
                speeds.append(t["predicted_per_second"])
    t = ask(url, "Summarize this log in one word.\n" + lines(prompt_lines), 4)
    return sum(speeds) / len(speeds), t["prompt_per_second"]


def together(urls, tokens=512):
    """{url: tok/s} while all servers generate: a server that is done early goes on until the slowest one has finished its tasks"""
    speeds, errors, done, lock = {u: [] for u in urls}, [], threading.Event(), threading.Lock()

    def lane(url):
        try:
            while not done.is_set():
                for text in TASKS.values():
                    v = ask(url, text, tokens)["predicted_per_second"]
                    with lock:
                        if done.is_set():  # the end of this one ran without the other server
                            return
                        speeds[url].append(v)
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


def compare(urls, tokens=512):
    alone = {u: measure(u, tokens, show=False)[0] for u in urls}
    both = together(urls, tokens)
    for u in urls:
        print("%-28s alone %6.1f tok/s, together %6.1f tok/s (%.0f %%)" % (u, alone[u], both[u], 100 * both[u] / alone[u]))
    print("sum     %.1f tok/s with one request on each server, best single server %.1f tok/s" % (sum(both.values()), max(alone.values())))


if __name__ == "__main__":
    args = sys.argv[1:]
    fill = 0
    if "--fill" in args:
        i = args.index("--fill")
        fill = int(args[i + 1])
        del args[i:i + 2]
    second = ""
    if "--with" in args:
        i = args.index("--with")
        if len(args) < i + 2 or fill:
            raise SystemExit("bench: --with needs a URL and does not go together with --fill")
        second = args[i + 1].rstrip("/")
        del args[i:i + 2]
    server = (args[0] if args else "http://127.0.0.1:8080").rstrip("/")
    if second:
        compare([server, second])
    elif fill:
        filled(server, fill)
    else:
        print("mean    %.1f tok/s, reading a long prompt %.0f tok/s" % measure(server))
