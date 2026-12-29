#!/usr/bin/env python3
"""benchmarks/server_day.py LOG [LOG ...]      bin/bun-engine logs [SERVER] --day

Where the time of a server went, from what it wrote for every request: reading prompts or writing answers, what the cache saved, which reads were
long and why. For Strata's server ("[strata] request prompt ...") and RustingStrata ("done: key=... prompt=... tok (... cached)"). It reads the
log only: nothing is started or changed. Made for issue #48, where a GTX 1660 spent four fifths of an agent's time reading.

--json   the figures as JSON
"""
import json
import re
import statistics
import sys

STRATA = re.compile(r"\[strata\] request prompt (\d+) cached (\d+) output (\d+) prompt_read (\d+) ms total (\d+) ms prefill ([\d.]+) tok/s decode ([\d.]+) tok/s")
RUSTING = re.compile(r"done: key=\S* model=\S* prompt=(\d+) tok \((\d+) cached\) -> (\d+) tok in ([\d.]+) s, decode ([\d.]+) tok/s, prefill ([\d.]+) tok/s")
LEFT = re.compile(r"the client left: (\d+) of (\d+) prompt tokens read")  # RustingStrata with our patch 39: a request that ended while it was read
LOOP = re.compile(r"request (\d+): loop guard: (.*)")  # RustingStrata with our patch 43
LONG = 20.0  # seconds of reading from which a request counts as a long read
SIZES = ((0, 256), (256, 1024), (1024, 4096), (4096, 16384), (16384, 65536), (65536, None))


def requests(text):
    """[{prompt, cached, read: tokens really read, out, read_s, write_s, cut: ended while its prompt was read}] in the order of the log"""
    found = []
    for line in text.splitlines():
        m = STRATA.search(line)
        if m:
            prompt, cached, out, read_ms, total_ms = (int(x) for x in m.groups()[:5])
            new, rate = prompt - cached, float(m.group(6))
            # Strata's rate is what it read over the time it read: a request that was ended early names less than it brought
            got = round(rate * read_ms / 1000)
            cut = out == 0 and abs(got - new) > 0.02 * new + 64
            found.append({"prompt": prompt, "cached": cached, "read": got if cut else new, "out": out, "read_s": read_ms / 1000, "write_s": (total_ms - read_ms) / 1000, "cut": cut})
            continue
        m = RUSTING.search(line)
        if m:
            prompt, cached, out = (int(x) for x in m.groups()[:3])
            new, rate = prompt - cached, float(m.group(6))
            found.append({"prompt": prompt, "cached": cached, "read": new, "out": out, "read_s": new / rate if rate > 0 else 0.0, "write_s": float(m.group(4)), "cut": False})
            continue
        m = LEFT.search(line)
        if m:  # no time in that line: the tokens count, the seconds are unknown
            found.append({"prompt": int(m.group(2)), "cached": 0, "read": int(m.group(1)), "out": 0, "read_s": 0.0, "write_s": 0.0, "cut": True, "untimed": True})
    return found


def loops(text):
    """replies that went in circles: {"replies": those with a loop, "where": {part: times}, "acted": times something was done, "calls": requests in which the
    program had made the same tool call again for the same result, "thinking": [(tokens, words of doubt in 1000, in the last 2048)]}"""
    got = {"replies": 0, "where": {}, "acted": 0, "calls": 0, "thinking": []}
    for m in LOOP.finditer(text):
        found = re.findall(r"(thinking|answer|tool call) loops at token \d+ \([^)]*\): (\w+)", m[2])
        got["replies"] += bool(found)
        got["calls"] += m[2].startswith("calls: ")
        got["acted"] += sum(what != "seen" for _, what in found) + ("was refused" in m[2]) + m[2].endswith((": ended", ": the model is told"))
        for part, _ in found:
            got["where"][part] = got["where"].get(part, 0) + 1
        doubt = re.search(r"thinking (\d+)\+ tok, words of doubt ([\d.]+) in 1000, last 2048 ([\d.]+)", m[2])
        if doubt:
            got["thinking"].append([int(doubt[1]), float(doubt[2]), float(doubt[3])])
    return got


def same_point(rows):
    """[(tokens, times, seconds)]: points that several long reads started from. A chat that comes back to one early point again and again was changed by its
    program further back than the engine keeps points for"""
    seen = {}
    for r in rows:
        if r["cached"] > 0 and r["read_s"] >= LONG:
            n, s = seen.get(r["cached"], (0, 0.0))
            seen[r["cached"]] = (n + 1, s + r["read_s"])
    return sorted(((at, n, s) for at, (n, s) in seen.items() if n >= 3), key=lambda x: -x[2])


def figures(rows):
    """the day in numbers"""
    reading, writing = sum(r["read_s"] for r in rows), sum(r["write_s"] for r in rows)
    sent, cached = sum(r["prompt"] for r in rows), sum(r["cached"] for r in rows)
    sizes = []
    for lo, hi in SIZES:
        group = [r for r in rows if lo <= r["read"] and (hi is None or r["read"] < hi) and not r.get("untimed")]
        rates = [r["read"] / r["read_s"] for r in group if not r["cut"] and r["read_s"] > 0 and r["read"] > 0]
        sizes.append({"from": lo, "to": hi, "requests": len(group), "seconds": sum(r["read_s"] for r in group), "tok_s": statistics.median(rates) if rates else None})
    long = [r for r in rows if r["read_s"] >= LONG]
    cut = [r for r in rows if r["cut"]]
    wrote = [r for r in rows if r["out"] >= 200 and r["write_s"] > 0]
    return {"requests": len(rows), "seconds": reading + writing, "reading_s": reading, "writing_s": writing, "sent": sent, "cached": cached,
            "read": sum(r["read"] for r in rows), "written": sum(r["out"] for r in rows), "sizes": sizes,
            "long": {"requests": len(long), "seconds": sum(r["read_s"] for r in long),
                     "nothing_known": [len([r for r in long if r["cached"] == 0]), sum(r["read_s"] for r in long if r["cached"] == 0)],
                     "part_known": [len([r for r in long if r["cached"] > 0]), sum(r["read_s"] for r in long if r["cached"] > 0)]},
            "cut": {"requests": len(cut), "seconds": sum(r["read_s"] for r in cut), "read": sum(r["read"] for r in cut)},
            "same_point": same_point(rows),
            "writes_tok_s": statistics.median(r["out"] / r["write_s"] for r in wrote) if wrote else None}


def minutes(s):
    return "%.0f s" % s if s < 120 else "%.0f min" % (s / 60) if s < 7200 else "%.1f h" % (s / 3600)


def report(f):
    """the figures as lines to print"""
    if not f["requests"]:
        return ["no request in this log: Strata writes \"[strata] request prompt ...\", RustingStrata \"done: key=... prompt=... tok (... cached)\""]
    share = lambda s: 100 * s / f["reading_s"] if f["reading_s"] else 0
    out = ["requests : %d, %s of work: %.0f %% reading prompts, %.0f %% writing answers" % (
        f["requests"], minutes(f["seconds"]), 100 * f["reading_s"] / max(f["seconds"], 1e-9), 100 * f["writing_s"] / max(f["seconds"], 1e-9)),
        "tokens   : %s sent, %.1f %% of them known already; %s read, %s written%s" % (
            format(f["sent"], ","), 100 * f["cached"] / max(f["sent"], 1), format(f["read"], ","), format(f["written"], ","),
            "; answers of 200 tokens and more at %.1f tok/s" % f["writes_tok_s"] if f["writes_tok_s"] else ""),
        "reading  : by how much a request had to read"]
    for s in f["sizes"]:
        if s["requests"]:
            name = "%s tokens and more" % format(s["from"], ",") if s["to"] is None else "under %s tokens" % format(s["to"], ",") if not s["from"] else "%s to %s" % (format(s["from"], ","), format(s["to"], ","))
            out.append("           %-24s %4d requests  %5.1f %% of the reading  %s" % (name, s["requests"], share(s["seconds"]), "%4.0f tok/s" % s["tok_s"] if s["tok_s"] else "   -"))
    lg = f["long"]
    if lg["requests"]:
        out.append("long     : %d reads of %d s and more took %.0f %% of the reading, %.0f %% of all the time" % (lg["requests"], LONG, share(lg["seconds"]), 100 * lg["seconds"] / f["seconds"]))
        out.append("           nothing known  %3d reads, %s   (a new chat, a restart, or a chat that the engine had dropped)" % (lg["nothing_known"][0], minutes(lg["nothing_known"][1])))
        out.append("           a part known   %3d reads, %s   (the chat came back changed, or its last try was ended early)" % (lg["part_known"][0], minutes(lg["part_known"][1])))
    for at, n, s in f["same_point"]:
        out.append("back to  : %s tokens, %d long reads started there, %s" % (format(at, ","), n, minutes(s)))
    if f["same_point"]:
        out.append("           Each time the engine had no later point to go on from: the program had changed its chat behind that point, or asked something\n"
                   "           else about the same text. Strata: \"strata run\" spreads its points over the chat and keeps one near the end (--chat-cache,\n"
                   "           since 29 December 2026). In the program: shorten or rewrite old turns less often, and keep the start of the chat as it is")
    if f["cut"]["requests"]:
        out.append("ended    : %d requests were ended by their program while the prompt was read: %s and %s tokens read for them.\n"
                   "           A time limit in the program that is shorter than a long read does this; so does a new message while it reads" % (
                       f["cut"]["requests"], minutes(f["cut"]["seconds"]), format(f["cut"]["read"], ",")))
    lp = f.get("loops")
    if lp and (lp["replies"] or lp["calls"]):
        out.append("circles  : %d replies repeated themselves%s; %d requests came while the agent made the same tool calls again for the same result%s" % (
            lp["replies"], " (%s)" % ", ".join("%s %d" % x for x in lp["where"].items()) if lp["where"] else "", lp["calls"],
            "; something was done about it %d times" % lp["acted"] if lp["acted"] else ". Only counted: --loop-guard act does something about it"))
    if lp and lp["thinking"]:
        more = [t for t, a, b in lp["thinking"] if b > 2 * a and b >= 5]
        out.append("thinking : %d replies thought for 1,024 tokens and more, the longest %s; in %d of them words of doubt (\"wait\", \"maybe\") came twice as often at the end"
                   % (len(lp["thinking"]), format(max(t for t, _, _ in lp["thinking"]), ","), len(more)))
    return out


def main(argv):
    paths = [a for a in argv if not a.startswith("--")]
    if not paths or "-h" in argv or "--help" in argv:
        print(__doc__.strip())
        return 0 if paths or argv else 2
    text = ""
    for p in paths:
        with open(p, errors="replace") as f:
            text += f.read() + "\n"
    found = dict(figures(requests(text)), loops=loops(text))
    print(json.dumps(found, indent=1) if "--json" in argv else "\n".join(report(found)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
