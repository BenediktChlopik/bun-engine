#!/usr/bin/env python3
"""Measure tok/s of a running llama-server: scripts/bantam.sh bench [URL]   (default http://127.0.0.1:8080)
Three kinds of text, 512 tokens each, twice; the first round also fills the expert cache and is not counted. Then one long prompt.
"""
import json
import sys
import urllib.request

TASKS = {"prose": "Write a long short story about a lighthouse keeper in winter.",
         "code": "Write a complete Python module with a binary search tree: insert, delete, search, iteration, and unit tests.",
         "edit": "Repeat this function three times, each time renaming one variable:\n\ndef total(items):\n    result = 0\n    for item in items:\n        result += item.price * item.count\n    return result\n"}


def ask(url, text, n):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "cache_prompt": False}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))["timings"]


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
    t = ask(url, "Summarize this log in one word.\n" + "".join("%d: station %d reports wind %d and rain %d\n" % (i, i * 7 % 31, i * 13 % 47, i * 5 % 19) for i in range(prompt_lines)), 4)
    return sum(speeds) / len(speeds), t["prompt_per_second"]


if __name__ == "__main__":
    gen, prompt = measure((sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080").rstrip("/"))
    print("mean    %.1f tok/s, reading a long prompt %.0f tok/s" % (gen, prompt))
