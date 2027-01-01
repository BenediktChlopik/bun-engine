"""A part of pool_tune_rpc.py, against figures that jump (issue #135: the same try wrote 7.0 and 18.6 tok/s): every setting is measured several times,
what counts is the median and how far the runs lie apart, and a gain is only one whose runs do not overlap those of the best so far. Before every run
the engines are warmed up, the prompts are the same in every run, and the start is measured again between the tries. The log of a try that failed is kept."""

import glob
import os
import shutil
import statistics
import time

import pool_tune as P
import pool_tune_load as load

RUNS = max(int(os.environ.get("POOL_TUNE_RUNS") or 3), 1)  # runs of each setting, each a start of the cluster; the checks take fewer
AGAIN = max(int(os.environ.get("POOL_TUNE_AGAIN") or 5), 1)  # after so many tries the start is measured once more
KEPT_LOGS = 10  # of failed tries
# RustingStrata picks every token from the logits of such a request, so nothing is drafted (read in the engine's main.rs); a bias of 0 changes no answer
NO_DRAFTS = {"logit_bias": {"0": 0}}


def median(runs):
    return {k: statistics.median(r[k] for r in runs) for k in runs[0]}


def span(runs, key):
    return min(r[key] for r in runs), max(r[key] for r in runs)


def told(runs):
    """the median of these runs, and from the lowest to the highest"""
    m = median(runs)
    return "median of %d: an answer is complete after %.1f s (%.1f to %.1f), %.1f tok/s together (%.1f to %.1f), a short question waits %.1f s (%.1f to %.1f)" % (
        len(runs), m["mean"], *span(runs, "mean"), m["total"], *span(runs, "total"), m["wait"], *span(runs, "wait"))


def clearly(new, old):
    """is NEW (runs of a setting) a gain over OLD? For one of the two figures that count, every run of NEW is better than every run of OLD, and the medians
    differ by more than chance; and by the medians nothing gets notably worse"""
    a, b = median(new), median(old)
    if a["mean"] > b["mean"] * P.WORSE["mean"] or a["total"] < b["total"] / P.WORSE["total"] or a["wait"] > max(b["wait"] * P.WORSE["wait"], b["wait"] + 1):
        return False
    sooner = span(new, "mean")[1] < span(old, "mean")[0] and b["mean"] / a["mean"] >= 1 + P.LEAST
    more = span(new, "total")[0] > span(old, "total")[1] and a["total"] / b["total"] >= 1 + P.LEAST
    return sooner or more


def alone_words(seen):
    """one chat alone over the runs of a setting, with and without drafting; "" if nothing was kept"""
    words = ["%s %.1f tok/s (%.1f to %.1f)" % (what, statistics.median(seen[k]), min(seen[k]), max(seen[k]))
             for k, what in (("alone", "writes"), ("undrafted", "without drafting")) if seen.get(k)]
    return "one chat alone " + ", ".join(words) if words else ""


def prompts(args):
    """what the prompts of a run are marked with: the same in every run, so that the text that is read and written is the same. With chats that are kept on
    the SSD (--shelf, --smooth) a later run would find the earlier one's there: then a new mark each time"""
    return "%x" % time.time_ns() if {x.split("=")[0] for x in args} & {"--shelf", "--smooth"} else "tune"


def warm_up(port, fill):
    """one short request that is not measured: the first one after a start loads experts and compiles"""
    load.ask(port, [{"role": "user", "content": "Warm up.\n%sSay OK." % load.lines(max(fill // 64, 1))}], 32)


def drift(t, key=None):
    """the start once more, between the tries: have the PCs become faster or slower since? Only said and kept in best.json; KEY: which time this is"""
    kept = t.saved.data.setdefault("again", {})
    key = key or str(t.count)
    t.extra["again"] = kept
    if key in kept or t.over() or t.first is None:
        return
    P.say("again   : the start once more, to see whether the PCs have drifted")
    got = t.once(t.first)
    if "error" in got:
        return P.say("          failed: %s" % got["error"])
    kept[key] = got
    t.saved.write()
    start = t.saved.data["tries"][t.key(t.first)]
    off = [k for k in ("mean", "total") if not span(start, k)[0] / (1 + P.LEAST) <= got[k] <= span(start, k)[1] * (1 + P.LEAST)]
    P.say("          %s\n          %s" % (P.told(got), "OUTSIDE the range of the start: the PCs have drifted, figures from far apart compare badly" if off
                                           else "within the range of the start"))


def keep_log(file):
    """a copy of the log of a try that failed (the next try writes FILE anew): its path. The oldest copies go"""
    stem = "%s-failed-%s" % (file[:-len(".log")], time.strftime("%m%d-%H%M%S"))
    path = next(p for n in range(1000) if not os.path.exists(p := "%s-%03d.log" % (stem, n)))
    try:
        shutil.copyfile(file, path)
        for old in sorted(glob.glob(file[:-len(".log")] + "-failed-*.log"), key=os.path.getmtime)[:-KEPT_LOGS]:
            os.remove(old)
    except OSError as e:
        return "not kept: %s" % e
    return path
