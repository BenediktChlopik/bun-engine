#!/usr/bin/env python3
"""benchmarks/server_day.py LOG [LOG ...]      bin/bun-engine logs [SERVER] --day

Where the time of a server went, from what it wrote for every request: reading prompts or writing answers, what the cache saved, which reads were
long and why, how much of long chats was read anew, and when nobody asked. For Strata's server ("[strata] request prompt ...") and RustingStrata ("done: key=... prompt=... tok (... cached)"). It reads the
log only: nothing is started or changed. Made for issue #48, where a GTX 1660 spent four fifths of an agent's time reading.

--json   the figures as JSON
"""
import datetime
import json
import re
import statistics
import sys

STRATA = re.compile(r"\[strata\] request prompt (\d+) cached (\d+) output (\d+) prompt_read (\d+) ms total (\d+) ms prefill ([\d.]+) tok/s decode ([\d.]+) tok/s")
RUSTING = re.compile(r"done: key=\S* model=\S* prompt=(\d+) tok \((\d+) cached\) -> (\d+) tok in ([\d.]+) s, decode ([\d.]+) tok/s, prefill ([\d.]+) tok/s")
LEFT = re.compile(r"the client left: (\d+) of (\d+) prompt tokens read")  # RustingStrata with our patch 39: a request that ended while it was read
LOOP = re.compile(r"request (\d+): loop guard: (.*)")  # RustingStrata with our patch 43
# When the engine worked, for the pauses in between
STRATA_DONE = re.compile(r"\[strata\] done: (\d+) tokens in (\d+) s .*, (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]")
CLOCK = re.compile(r"^(?:\x1b\[[\d;]*m)*\[(\d\d):(\d\d):(\d\d)\]")  # RustingStrata begins its lines with the time, without a date
RUSTING_ASKED = re.compile(r"request \d+: POST \S+ .*prompt=(\d+) tok")
PAUSES = ((0, 30), (30, 300), (300, 1800), (1800, None))  # seconds
LONG = 20.0  # seconds of reading from which a request counts as a long read
BIG = 40000  # tokens of a prompt from which a request belongs to a long chat (#148)
STORED = re.compile(r"kv-store: (put|got) (\d+) tokens")  # RustingStrata with our patches 70 and 110
SIZES = ((0, 256), (256, 1024), (1024, 4096), (4096, 16384), (16384, 65536), (65536, None))


def clock(line):
    """seconds since midnight of a line that begins with its time, else None"""
    m = CLOCK.match(line)
    return 3600 * int(m[1]) + 60 * int(m[2]) + int(m[3]) if m else None


def left(line, asked):
    """the request of a "the client left" line, else None. That line names no time of reading: it is the time since the line of the request, which the
    engine writes when it takes the request up (asked: {prompt tokens: its clock}). Without such a line the time stays unknown (untimed)"""
    m = LEFT.search(line)
    if not m:
        return None
    began, now = asked.pop(int(m[2]), None), clock(line)
    known = began is not None and now is not None
    row = {"prompt": int(m[2]), "cached": 0, "read": int(m[1]), "out": 0, "read_s": float((now - began) % 86400) if known else 0.0, "write_s": 0.0, "cut": True,
           "blind": True}  # what the engine had of it already is not in the log either
    return row if known else dict(row, untimed=True)


def requests(text):
    """[{prompt, cached, read: tokens really read, out, read_s, write_s, cut: ended while its prompt was read}] in the order of the log"""
    found, asked = [], {}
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
            asked.pop(prompt, None)
            continue
        m = RUSTING_ASKED.search(line)
        if m:
            asked[int(m[1])] = clock(line)
            continue
        row = left(line, asked)
        if row:
            found.append(row)
    return found


def work(text):
    """([(start, end)] in seconds for every request whose end has a time, {index: seconds of requests without one that ran after work number index})"""
    spans, lost, open_done, asked, day, before = [], {}, None, {}, 0, None
    for line in text.splitlines():
        m = STRATA_DONE.search(line)
        if m:
            end = datetime.datetime.strptime(m[3], "%Y-%m-%d %H:%M:%S").timestamp()
            spans.append((end - int(m[2]), end))
            open_done = (int(m[1]), int(m[2]))
            continue
        m = STRATA.search(line)
        if m:  # beside its "done" line, or alone: a request that its program ended
            if open_done and open_done[0] == int(m[3]) and abs(open_done[1] - int(m[5]) / 1000) <= 1:
                open_done = None
            elif spans:  # before the first time in the log nobody knows when it was
                lost[len(spans) - 1] = lost.get(len(spans) - 1, 0) + int(m[5]) / 1000
            continue
        now = clock(line)
        if now is None:
            continue
        if before is not None and now < before - 43200:  # midnight; a few seconds back are two threads that write at once
            day += 86400
        before, now = now, now + day
        a, d, gone = RUSTING_ASKED.search(line), RUSTING.search(line), LEFT.search(line)
        if a:
            asked[int(a[1])] = now
        elif d:
            new, rate = int(d[1]) - int(d[2]), float(d[6])
            spans.append((now - float(d[4]) - (new / rate if rate > 0 else 0), now))
        elif gone:
            spans.append((asked.get(int(gone[2]), now), now))
    return spans, lost


def pauses(text):
    """when nobody asked, from the first request with a time to the last: {"span_s", "free_s", "sizes": [{"from", "to", "pauses", "seconds"}]}, None where the log has no times"""
    spans, lost = work(text)
    if len(spans) < 2:
        return None
    began, gaps, until, missing = min(s for s, _ in spans), [], None, 0
    for at, (start, end) in sorted(enumerate(spans), key=lambda x: x[1]):
        if until is not None and start > until:
            gaps.append(max(start - until - missing, 0))
            missing = 0
        until = end if until is None else max(until, end)
        missing += lost.get(at, 0)  # it ran somewhere before the next one began, so the pause was so much shorter
    gaps = [g for g in gaps if g > 1]  # the times are whole seconds
    sizes = [{"from": lo, "to": hi, "pauses": len(some), "seconds": sum(some)} for lo, hi in PAUSES for some in [[g for g in gaps if lo <= g and (hi is None or g < hi)]]]
    return {"span_s": until - began, "free_s": sum(gaps), "sizes": sizes}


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


def dropped(rows):
    """[requests, seconds] of long reads with nothing known although the log had a chat of nearly that size before: the engine had most likely dropped it"""
    before, found = [], []
    for r in rows:
        if not r["cached"] and r["read_s"] >= LONG and any(0.8 * r["prompt"] <= p <= r["prompt"] for p in before):
            found.append(r["read_s"])
        before.append(r["prompt"])
    return [len(found), sum(found)]


def anew(rows):
    """{"requests": with a prompt of BIG tokens and more, "anew": those that read more than half of it, "read": what these read}: the tokens that a
    longer memory of chats (--cache-ram, --shelf, --kv-store) is meant to spare"""
    big = [r for r in rows if r["prompt"] >= BIG and not r.get("blind")]
    again = [r for r in big if 2 * r["read"] > r["prompt"]]
    return {"requests": len(big), "anew": len(again), "read": sum(r["read"] for r in again)}


def stored(text):
    """chats put aside on one more PC and got back: {"put", "got", "got_tokens"}"""
    found = STORED.findall(text)
    got = [int(n) for what, n in found if what == "got"]
    return {"put": len(found) - len(got), "got": len(got), "got_tokens": sum(got)}


def kept_words(f):
    """the lines on long chats read anew and on the store, of figures()"""
    a, s, out = f["anew"], f.get("store"), []
    if a["requests"]:
        out.append("anew     : %d requests brought %s tokens and more, %d of them read most of it anew: %s tokens, %.0f %% of all tokens read" % (
            a["requests"], format(BIG, ","), a["anew"], format(a["read"], ","), 100 * a["read"] / max(f["read"], 1)))
    if s and (s["put"] or s["got"]):
        out.append("store    : %d chats put on the other PC, %d got back (%s tokens of them)" % (s["put"], s["got"], format(s["got_tokens"], ",")))
    return out


def figures(rows):
    """the day in numbers"""
    reading, writing = sum(r["read_s"] for r in rows), sum(r["write_s"] for r in rows)
    sent, cached = sum(r["prompt"] for r in rows), sum(r["cached"] for r in rows)
    sizes = []
    for lo, hi in SIZES:
        group = [r for r in rows if lo <= r["read"] and (hi is None or r["read"] < hi) and not r.get("untimed")]
        rates = [r["read"] / r["read_s"] for r in group if not r["cut"] and r["read_s"] > 0 and r["read"] > 0]
        sizes.append({"from": lo, "to": hi, "requests": len(group), "seconds": sum(r["read_s"] for r in group), "tok_s": statistics.median(rates) if rates else None})
    long = [r for r in rows if r["read_s"] >= LONG and not r.get("blind")]  # blind: nobody knows what was there of it, they are under "ended"
    cut = [r for r in rows if r["cut"]]
    wrote = [r for r in rows if r["out"] >= 200 and r["write_s"] > 0]
    return {"requests": len(rows), "seconds": reading + writing, "reading_s": reading, "writing_s": writing, "sent": sent, "cached": cached,
            "read": sum(r["read"] for r in rows), "written": sum(r["out"] for r in rows), "sizes": sizes,
            "long": {"requests": len(long), "seconds": sum(r["read_s"] for r in long), "dropped": dropped(rows),
                     "nothing_known": [len([r for r in long if r["cached"] == 0]), sum(r["read_s"] for r in long if r["cached"] == 0)],
                     "part_known": [len([r for r in long if r["cached"] > 0]), sum(r["read_s"] for r in long if r["cached"] > 0)]},
            "cut": {"requests": len(cut), "seconds": sum(r["read_s"] for r in cut), "read": sum(r["read"] for r in cut), "untimed": sum(bool(r.get("untimed")) for r in cut)},
            "same_point": same_point(rows), "anew": anew(rows),
            "writes_tok_s": statistics.median(r["out"] / r["write_s"] for r in wrote) if wrote else None}


def minutes(s):
    return "%.0f s" % s if s < 120 else "%.0f min" % (s / 60) if s < 7200 else "%.1f h" % (s / 3600)


def ended(cut):
    """the lines on the requests whose program ended them"""
    tokens, n, untimed = format(cut["read"], ","), cut["requests"], cut.get("untimed", 0)
    spent = "%s tokens read for them, in a time that the log does not give" % tokens if untimed == n else "%s and %s tokens read for them%s" % (
        minutes(cut["seconds"]), tokens, " (the time without %d of them, which the log does not give)" % untimed if untimed else "")
    return ("ended    : %d requests were ended by their program while the prompt was read: %s.\n"
            "           A time limit in the program that is shorter than a long read does this; so does a new message while it reads" % (n, spent))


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
    out += kept_words(f)
    lg = f["long"]
    if lg["requests"]:
        out.append("long     : %d reads of %d s and more took %.0f %% of the reading, %.0f %% of all the time" % (lg["requests"], LONG, share(lg["seconds"]), 100 * lg["seconds"] / f["seconds"]))
        out.append("           nothing known  %3d reads, %s   (a new chat, a restart, or a chat that the engine had dropped)" % (lg["nothing_known"][0], minutes(lg["nothing_known"][1])))
        if lg.get("dropped", [0])[0]:
            out.append("           of those       %3d reads, %s   had a chat of nearly that size before: dropped by the engine (or a restart), most likely. A dropped\n"
                       "           chat stays with more RAM for chats put aside (--cache-ram MB, about 500 MB for 100,000 tokens at --kv q4) or fewer --parallel"
                       % (lg["dropped"][0], minutes(lg["dropped"][1])))
        out.append("           a part known   %3d reads, %s   (the chat came back changed, or its last try was ended early)" % (lg["part_known"][0], minutes(lg["part_known"][1])))
    if f.get("pauses"):
        p, hours = f["pauses"], lambda s: "%.1f h" % (s / 3600) if s >= 5400 else minutes(s)
        long, short = p["sizes"][-1], [sum(x[k] for x in p["sizes"][:-1]) for k in ("pauses", "seconds")]
        out.append("free     : %.1f of %.1f h, %d pauses over 30 min (%s), %d shorter ones (%s)" % (p["free_s"] / 3600, p["span_s"] / 3600, long["pauses"], hours(long["seconds"]), short[0], hours(short[1])))
    for at, n, s in f["same_point"]:
        out.append("back to  : %s tokens, %d long reads started there, %s" % (format(at, ","), n, minutes(s)))
    if f["same_point"]:
        out.append("           Each time the engine had no later point to go on from: the program had changed its chat behind that point, or asked something\n"
                   "           else about the same text. Strata: \"strata run\" spreads its points over the chat and keeps one near the end (--chat-cache,\n"
                   "           since 29 December 2026). In the program: shorten or rewrite old turns less often, and keep the start of the chat as it is")
    if f["cut"]["requests"]:
        out.append(ended(f["cut"]))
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


def joined(found):
    """the pauses() of several starts of a server as one: the time between two starts is in no log, and no pause"""
    found = [p for p in found if p]
    if not found:
        return None
    sizes = [dict(rows[0], pauses=sum(r["pauses"] for r in rows), seconds=sum(r["seconds"] for r in rows)) for rows in zip(*(p["sizes"] for p in found))]
    return {"span_s": sum(p["span_s"] for p in found), "free_s": sum(p["free_s"] for p in found), "sizes": sizes}


def main(argv):
    paths = [a for a in argv if not a.startswith("--")]
    if not paths or "-h" in argv or "--help" in argv:
        print(__doc__.strip())
        return 0 if paths or argv else 2
    text, starts = "", {}
    for p in paths:
        with open(p, errors="replace") as f:
            part = f.read() + "\n"
        text += part
        kept = re.search(r"\.log\.(\d+)$", p)  # an earlier start (scripts/tools/kept_logs.py)
        starts[kept[1] if kept else ""] = starts.get(kept[1] if kept else "", "") + part
    found = dict(figures(requests(text)), store=stored(text), loops=loops(text), pauses=joined([pauses(t) for t in starts.values()]))
    print(json.dumps(found, indent=1) if "--json" in argv else "\n".join(report(found)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
