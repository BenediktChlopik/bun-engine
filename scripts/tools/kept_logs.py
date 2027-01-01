"""A server writes its log anew at every start. The one before is kept if it holds requests, so that "logs --day" still has them after a restart:
LOG.1 is the newest of those, LOG.5 the oldest. A start that failed, or a log without requests, pushes nothing out."""

import os

KEPT = 5
REQUESTS = (b"done: key=", b"[strata] request prompt ", b"the client left: ")  # what benchmarks/server_day.py counts
DAY = 86400


def holds_requests(file):
    try:
        with open(file, "rb") as f:
            return any(mark in line for line in f for mark in REQUESTS)
    except OSError:
        return False


def keep(file):
    """before FILE is written anew"""
    if not holds_requests(file):
        return
    try:
        for n in range(KEPT - 1, 0, -1):
            if os.path.isfile("%s.%d" % (file, n)):
                os.replace("%s.%d" % (file, n), "%s.%d" % (file, n + 1))
        os.replace(file, file + ".1")
    except OSError:
        pass  # a log that cannot be kept must not stop a start


def with_kept(files):
    """FILES and what was kept of them and was written in the day before the newest of them, the oldest first"""
    newest = max((os.path.getmtime(f) for f in files if os.path.isfile(f)), default=0)
    found = [(n, f) for file in files for n in range(KEPT, 0, -1) for f in ["%s.%d" % (file, n)] if os.path.isfile(f) and os.path.getmtime(f) >= newest - DAY]
    return [f for _, f in sorted(found, key=lambda x: -x[0])] + list(files)
