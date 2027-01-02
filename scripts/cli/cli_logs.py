"""bin/bun-engine: the output of all models in one ("logs all"), for the terminal and for the one on the web page.

Every server writes a log of its own, every model of the pool too. None of their lines says when it was written, so lines that were there already come
model by model, the one that wrote last at the end; from then on they come in the order in which they appear. With a cluster that runs, lines tagged "live" say what it does right now (#153): on which of its
servers chats are answered, each chat with its tokens per second, and which servers are away and why. They come from /v1/cluster and are in no file."""

import glob
import os
import re
import sys
import time

import pools_log
from cli_base import alive, die, load, path, pool_state, say, SERVERS, STATE
from cli_cluster import ask, outside_log, pool_address, short

NO_MODELS = ("web", "door", "diet", "ahead", "freellm")  # they stand in front of a model or beside it
MOST, PIECE, LONGEST = 12, 65536, 2000  # logs at once; bytes of one log per look; characters of a line
MUCH, LINE = 8 << 20, 200  # bytes of one log at the first look at most, if many lines are asked for; bytes that a line usually has
OUTSIDE = "cluster"  # a pool that was not started with this tool: it has no file here and is asked for its lines
OLD = 86400  # seconds: a log that nobody has written to for so long is left out, unless its server runs
LIVE_EVERY = 5  # seconds between two looks at what the cluster does, while "-f" runs
ESCAPES = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|.)|[\x00-\x08\x0b-\x1f\x7f]")
COLORS = (32, 33, 34, 35, 36, 31)


def plain(line):
    """a line as it looks in the end: the last form of one that was written over and over, without colors"""
    return ESCAPES.sub("", next((p for p in reversed(line.split("\r")) if p.strip()), "")).rstrip()[:LONGEST]


# what the engines write when an answer is complete: RustingStrata, and Strata
RUSTING = re.compile(r"done: key=(\S*) model=(\S*) prompt=(\d+) tok \((\d+) cached\) -> (\d+) tok in ([\d.]+) s, decode ([\d.]+) tok/s, prefill ([\d.]+) tok/s(.*)")
STRATA = re.compile(r"\[strata\] request prompt (\d+) cached (\d+) output (\d+) prompt_read (\d+) ms total (\d+) ms prefill ([\d.]+) tok/s decode ([\d.]+) tok/s")


def told(line):
    """a line as it is shown: the one that ends a request says input, output, both speeds and the times in the same words as the pool's own log. The files stay as they are"""
    m = RUSTING.search(line)
    if m:
        key, model, more = m[1], m[2], [x.strip() for x in m[9].split(",") if x.strip()]
        prompt, cached, out, wrote, writes, reads = int(m[3]), int(m[4]), int(m[5]), float(m[6]), float(m[7]), float(m[8])
        first = (prompt - cached) / reads if reads else None
        end = next((x[len("finish="):] for x in more if x.startswith("finish=")), None)
        rest = ["model " + model] + ["key " + key] * (key not in ("", "-", "open")) + [x for x in more if not x.startswith("finish=")]
        return line[:m.start()] + "done: " + pools_log.summary(prompt, cached, out, reads, writes, first, (first or 0) + wrote, finish=end, more=rest) + line[m.end():]
    m = STRATA.search(line)
    if m:
        prompt, cached, out, read_ms, total_ms = (int(x) for x in m.groups()[:5])
        return line[:m.start()] + "[strata] done: " + pools_log.summary(prompt, cached, out, float(m[6]), float(m[7]), read_ms / 1000, total_ms / 1000) + line[m.end():]
    return line


def pool_logs():
    """{model of the pool: its log}"""
    return {os.path.basename(f)[len("pool-"):-len(".log")]: f for f in glob.glob(glob.escape(STATE) + "/pool-*.log")}


def sources(only=None):
    """[(name, log, what tells one start from the next)], the one that wrote last at the end. only: "pool" = the pool and its models"""
    models, found = (pool_state() or {"models": {}})["models"], []
    if only != "pool":
        found = [(n, path(n, "log"), str(int((load(n) or {}).get("time", 0))), alive(n)) for n in SERVERS if n not in (*NO_MODELS, "pool")]
    runs = bool(alive("pool"))
    found.append(("pool", path("pool", "log"), str(int((load("pool") or {}).get("time", 0))), runs))
    found += [("pool:" + n, f, str(models.get(n, {}).get("start", 0)), runs) for n, f in pool_logs().items()]
    there = [(os.path.getmtime(f), n, f, begun) for n, f, begun, on in found if os.path.isfile(f) and os.path.getsize(f) and (on or only or time.time() - os.path.getmtime(f) < OLD)]
    return [(n, f, begun) for _, n, f, begun in sorted(there)[-MOST:]]


def piece(file, start, lines=None):
    """(whole lines from byte START on, the byte behind them). lines: only so many, from the end"""
    size = os.path.getsize(file)
    with open(file, "rb") as f:
        most = PIECE if lines is None else min(max(PIECE, lines * LINE), MUCH)
        if lines is not None or size - start > most:
            start = max(size - most, 0)
        f.seek(start)
        data = f.read()
    end = data.rfind(b"\n") + 1  # a line that is still being written waits for the next look
    text = [p for x in data[:end].decode(errors="replace").split("\n") if (p := plain(x))]
    return text if lines is None else text[-lines:] if lines else [], start + end


def gather(places, lines, only=None):
    """what is new since PLACES ({name: (byte, start)}): ([(name, line)], the places now). A log that is not in there gives its last LINES"""
    out, now = [], {}
    for name, file, begun in sources(only):
        at, before = places.get(name, (None, "0"))
        try:
            if at is None:
                text, end = piece(file, 0, lines)
            else:  # started anew: from its first line
                anew = os.path.getsize(file) < at or begun != before and "0" not in (begun, before)
                text, end = piece(file, 0 if anew else at)
        except OSError:
            continue
        now[name] = (end, begun if begun != "0" else before)
        out += [(name, told(x)) for x in text]
    at, before = places.get(OUTSIDE, (0, "0"))
    got = outside_log(at)
    if got and before not in ("0", got[2]) and at:  # it was started anew
        got = outside_log(0)
    if got:
        text, end, begun = got
        out += [(OUTSIDE, x) for x in (text if OUTSIDE in places else text[-lines:] if lines else [])]
        now[OUTSIDE] = (end, begun)
    return out, now


def places_from(text):
    """"qwen=1234.1735491300,pool:muse=88.0" as gather() wants it"""
    if text and not re.fullmatch(r"[\w:.-]+=\d+\.\d+(,[\w:.-]+=\d+\.\d+)*", text):
        die("--from wants what an earlier answer called \"places\"")
    return {n: (int(at.split(".")[0]), at.split(".")[1]) for n, at in (x.rsplit("=", 1) for x in text.split(",") if x)}


def places_text(places):
    return ",".join("%s=%d.%s" % (n, at, begun) for n, (at, begun) in places.items())


def chat_words(c):
    """one chat of "running" in /v1/cluster, in words"""
    count = lambda n: format(int(n), ",")
    if c["state"] == "reading":
        text = "reading"
        if c.get("read") is not None:
            text += " %s%s tok" % (count(c["read"]), " of %s%s" % (c.get("guess", ""), count(c["to_read"])) if c.get("to_read") is not None else "")
        if c.get("read_rate"):
            text += " at %.1f tok/s" % c["read_rate"]
    else:
        text = "writing" if c["state"] == "writing" else "answering in one piece"
        if c.get("written"):
            text += ", %s tok" % count(c["written"])
        if c.get("rate"):
            text += " at %.1f tok/s" % c["rate"]
    return "#%s %s: %s, for %s s" % (c["id"], c["model"], text, count(c["since"]))


def live_lines(got):
    """what the cluster does right now, as /v1/cluster says it; [] if that is no cluster that says so"""
    devices = (got or {}).get("devices")
    if not isinstance(devices, list):
        return []
    away = ["%s (%s)" % (d["name"], d.get("why") or d["state"]) for d in devices if d["state"] != "ready"]
    busy = [d for d in devices if d.get("running")]
    waiting = ", %d waiting for a place" % got["waiting"] if got.get("waiting") else ""
    if not busy:
        ready = [d["name"] for d in devices if d["state"] == "ready"]
        return ["no chat is being answered%s | ready: %s%s" % (waiting, ", ".join(ready) or "nobody", " | not ready: " + ", ".join(away) if away else "")]
    chats = [c for d in busy for c in d["running"]]
    speeds = [(what, sum(c.get(key) or 0 for c in chats if c["state"] == what)) for what, key in (("writing", "rate"), ("reading", "read_rate"))]
    out = ["%d chat%s on %d of %d server%s%s%s" % (len(chats), "s" * (len(chats) != 1), len(busy), len(devices), "s" * (len(devices) != 1), waiting,
                                                 "".join(" | %s %.1f tok/s together" % x for x in speeds if x[1]))]
    for d in devices:
        card, places = short((d.get("live") or {}).get("card")), d.get("chats")
        where = ["this PC" if d.get("here") else "other PC"] + [card] * bool(card) + ["one model over %d PCs" % d.get("pcs", 1)] * (d.get("pcs", 1) > 1)
        state = d["state"] + (" (%s)" % d["why"] if d.get("why") else "")
        out.append("  %s [%s]: %s%s" % (d["name"], ", ".join(where), state, ", %d of %d places taken" % (places["busy"], places["most"]) if places and d["state"] == "ready" else ""))
        out += ["    " + chat_words(c) for c in d.get("running") or ()]
    return out


def cluster_now():
    """live_lines() of the cluster that runs; [] without one. A model's name is partly what a client sent: it must not steer the terminal"""
    return [ESCAPES.sub("", line).replace("\n", " ") for line in live_lines(ask(pool_address()[0], "/v1/cluster"))]


def show_all(lines, follow=False, only=None):
    """in the terminal: the name before each line, -f until Ctrl-C. Behind them what the cluster does now; with -f again whenever that changed"""
    places, colored, names, shown, look = {}, sys.stdout.isatty(), [], [], 0

    def put(name, text):
        if name not in names:
            names.append(name)
        tag = "%-10s" % name
        say(("\x1b[%dm%s\x1b[0m " % (COLORS[names.index(name) % len(COLORS)], tag) if colored else tag + " ") + text)

    try:
        while True:
            new, places = gather(places, lines, only)
            for name, text in new:
                put(name, text)
            if time.monotonic() >= look:
                look, now = time.monotonic() + LIVE_EVERY, cluster_now()
                if now != shown:
                    shown = now
                    for text in now:
                        put("live", text)
            if not follow:
                return bool(new or shown)
            time.sleep(0.5)
    except KeyboardInterrupt:
        return True
