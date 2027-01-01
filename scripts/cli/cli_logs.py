"""bin/bun-engine: the output of all models in one ("logs all"), for the terminal and for the one on the web page.

Every server writes a log of its own, every model of the pool too. None of their lines says when it was written, so lines that were there already come
model by model, the one that wrote last at the end; from then on they come in the order in which they appear."""

import glob
import os
import re
import sys
import time

import pools_log
from cli_base import alive, die, load, path, pool_state, say, SERVERS, STATE
from cli_cluster import outside_log

NO_MODELS = ("web", "door", "diet", "ahead", "freellm")  # they stand in front of a model or beside it
MOST, PIECE, LONGEST = 12, 65536, 2000  # logs at once; bytes of one log per look; characters of a line
MUCH, LINE = 8 << 20, 200  # bytes of one log at the first look at most, if many lines are asked for; bytes that a line usually has
OUTSIDE = "cluster"  # a pool that was not started with this tool: it has no file here and is asked for its lines
OLD = 86400  # seconds: a log that nobody has written to for so long is left out, unless its server runs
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


def show_all(lines, follow=False, only=None):
    """in the terminal: the name before each line, -f until Ctrl-C"""
    places, colored, names = {}, sys.stdout.isatty(), []
    try:
        while True:
            new, places = gather(places, lines, only)
            for name, text in new:
                if name not in names:
                    names.append(name)
                tag = "%-10s" % name
                say(("\x1b[%dm%s\x1b[0m " % (COLORS[names.index(name) % len(COLORS)], tag) if colored else tag + " ") + text)
            if not follow:
                return bool(new)
            time.sleep(0.5)
    except KeyboardInterrupt:
        return True
