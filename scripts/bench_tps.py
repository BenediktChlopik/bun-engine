#!/usr/bin/env python3
"""Measure tok/s of a running llama-server: scripts/bantam.sh bench [URL]   (default http://127.0.0.1:8080)
Three kinds of text, 512 tokens each, twice; the first round also fills the expert cache and is not counted.
"""
import json
import sys
import urllib.request

url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080").rstrip("/")
TASKS = {"prose": "Write a long short story about a lighthouse keeper in winter.",
         "code": "Write a complete Python module with a binary search tree: insert, delete, search, iteration, and unit tests.",
         "edit": "Repeat this function three times, each time renaming one variable:\n\ndef total(items):\n    result = 0\n    for item in items:\n        result += item.price * item.count\n    return result\n"}
speeds = []
for rnd in range(2):
    for name, text in TASKS.items():
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": 512, "temperature": 0, "cache_prompt": False}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t = json.load(urllib.request.urlopen(req, timeout=1800))["timings"]
        n, ok = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        print("%-7s %-5s %6.1f tok/s, %4d tokens%s" % ("warm-up" if rnd == 0 else "", name, t["predicted_per_second"], t["predicted_n"], ", %d of %d drafted accepted" % (ok, n) if n else ""), flush=True)
        if rnd:
            speeds.append(t["predicted_per_second"])
print("mean    %.1f tok/s" % (sum(speeds) / len(speeds)))
