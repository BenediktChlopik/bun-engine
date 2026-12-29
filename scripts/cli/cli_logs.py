"""bin/bun-engine: the output of all models in one ("logs all"), for the terminal and for the one on the web page.

Every server writes a log of its own, every model of the pool too. None of their lines says when it was written, so lines that were there already come
model by model, the one that wrote last at the end; from then on they come in the order in which they appear."""

import glob
import os
import re
import sys
import time

from cli_base import alive, die, load, path, pool_state, say, SERVERS, STATE

NO_MODELS = ("web", "door", "diet")  # they stand in front of a model or beside it
MOST, PIECE, LONGEST = 12, 65536, 2000  # logs at once; bytes of one log per look; characters of a line
OLD = 86400  # seconds: a log that nobody has written to for so long is left out, unless its server runs
ESCAPES = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|.)|[\x00-\x08\x0b-\x1f\x7f]")
COLORS = (32, 33, 34, 35, 36, 31)


def plain(line):
    """a line as it looks in the end: the last form of one that was written over and over, without colors"""
    return ESCAPES.sub("", next((p for p in reversed(line.split("\r")) if p.strip()), "")).rstrip()[:LONGEST]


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
        if lines is not None or size - start > PIECE:
            start = max(size - PIECE, 0)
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
        out += [(name, x) for x in text]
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
