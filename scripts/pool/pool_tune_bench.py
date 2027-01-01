#!/usr/bin/env python3
"""bin/bun-engine bench --load [URL] [--model NAME] [--people N] [--fill N] [--runs N]
The work that "cluster tune" gives in every try (pool_tune_load.py), sent to the server or pool that runs, with the same three figures: so pool mode (each
card its own model) and the cluster (one model over all cards) can be compared. It starts, stops and changes nothing."""

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request

import pool_tune as P  # also puts the folders of scripts/ on the import path
import pool_tune_load as load
from pool_tune_rpc import PEOPLE


def main(argv):
    ap = argparse.ArgumentParser(prog="bin/bun-engine bench --load", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("url", nargs="?", help="of the server; without it: the one that runs")
    ap.add_argument("--model", help='the name in requests (without it: "all", or the only one)')
    ap.add_argument("--people", type=int, default=PEOPLE, help="long chats at once (%(default)s)")
    ap.add_argument("--fill", type=int, default=6000, help="tokens of the text each hands over (%(default)s)")
    ap.add_argument("--runs", type=int, default=2, help="(%(default)s)")
    a = ap.parse_args(argv)
    if not a.url:
        P.die("nothing runs: bin/bun-engine start pool (or cluster), then this again")
    if a.fill < 16 or a.people < 1 or a.runs < 1:
        P.die("--fill is 16 or more, --people and --runs 1 or more")
    url = urllib.parse.urlsplit(a.url)
    load.HOST, port = url.hostname, url.port or 80
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open("http://%s/v1/models" % url.netloc, timeout=30) as r:
            names = [x["id"] for x in json.load(r)["data"] if not x.get("external")]
    except (OSError, ValueError, KeyError, TypeError) as e:
        P.die("%s does not say its models: %s" % (a.url, e))
    load.MODEL = a.model or ("all" if "all" in names else names[0] if len(names) == 1 else None)
    if not load.MODEL:
        P.die("--model NAME, one of: %s   (for pool mode the name that stands for all copies)" % ", ".join(names))
    P.say('load    : %d long chats of %d tokens and %d short questions to "%s" at %s, %d time(s)' % (a.people, a.fill, len(load.SHORT_AT), load.MODEL, url.netloc, a.runs))
    got = []
    for i in range(a.runs):
        one = load.day(port, "%x" % time.time_ns(), a.people, a.fill)
        if "error" in one:
            P.die("not measured: %s" % one["error"])
        got.append(one)
        P.say("run %-4d: %s" % (i + 1, P.told(one)))
    if a.runs > 1:
        P.say("mean    : %s" % P.told(P.mean(got)))


if __name__ == "__main__":
    main(sys.argv[1:])
