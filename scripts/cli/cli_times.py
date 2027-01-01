"""bin/bun-engine: where the time of a token went on each PC of a cluster, for the web page. Read from the engine's "rpc-times:" lines
(patch 71, STRATA_RPC_TIMES) in the logs that are there anyway: nothing is measured or asked for it. A value that a line does not hold is None."""
import re

import ports

TAIL = 256 * 1024  # bytes from the end of a log that are looked at: "status" comes here every 2 s
HEAD = re.compile(r"rpc-times: (\d+) tokens written, ([\d.]+) ms each \(([\d.]+) tok/s\)")
LINE = re.compile(r"rpc-times:   (?:(this PC)|worker (\S+)): (.*)")
VALUES = {"computes": r"computes ([\d.]+) ms", "network": r", network ([\d.]+) ms", "idle": r"does nothing for ([\d.]+) ms", "own": r"([\d.]+) ms without waiting",
          "cpu": r"CPU experts ([\d.]+) ms", "drive": r"drive: ([\d.]+) ms stalled", "read_mb": r"([\d.]+) MB read", "swapped": r"(\d+) pages swapped in"}


def tail(file):
    try:
        with open(file, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - TAIL))
            return f.read().decode(errors="replace").splitlines()
    except OSError:
        return []


def pcs_of(words):
    """(the PC with the model files, the helpers) that a "cluster --rusting" command names; "" and [] where it names none"""
    said = " ".join(words)
    writer = re.search(r"--rusting[ =]([^-\s]\S*)", said)
    return writer[1] if writer else "", re.findall(r"--helper[ =]([^-\s]\S*)", said)


def name_of(address, helpers):
    """a worker's address in a log -> what the page calls it"""
    host, _, port = address.rpartition(":")
    if host != "127.0.0.1" or not port.isdigit() or int(port) < ports.WORKER:  # "cluster --rusting" reaches this PC's worker there, the helpers' one above the other
        return address
    n = int(port) - ports.WORKER
    if not n:
        return "this PC"
    return helpers[n - 1] if n <= len(helpers) else "helper %d" % n


def one_pc(name, text, total):
    got = {}
    for key, form in VALUES.items():
        found = re.search(form, text)
        got[key] = float(found[1]) if found else None
    own = got.pop("own")
    if own is not None:  # the PC that writes: it waits for the others for the rest of the time
        got["computes"], got["idle"] = own, round(max(0.0, total - own), 1)
    return dict(got, pc=name, writes=own is not None)


def most(pcs, total):
    """in words, what took longest, and what else holds a PC up; "" if the lines do not say"""
    times = [(p["computes"], "computing on " + p["pc"]) for p in pcs if p["computes"] is not None]
    nets = [p["network"] for p in pcs if p["network"] is not None]
    if nets:
        times.append((sum(nets), "the network"))
    if not times:
        return ""
    said = [max(times)[1]]
    said += ["%s swaps" % p["pc"] for p in pcs if p["swapped"]]
    said += ["the drive of %s stalls it" % p["pc"] for p in pcs if p["drive"] is not None and total and p["drive"] >= total / 10]
    return ", ".join(said)


def last_report(lines, writer="", helpers=()):
    """the last report in these lines: {"tok_s", "ms", "when", "command", "pcs": [...], "most"}; None: there is none. A "== date  command" line
    above it (runs/pool-tune/rpc-times.log) gives the time and the names of the PCs"""
    at = next((i for i in range(len(lines) - 1, -1, -1) if HEAD.search(lines[i])), None)
    if at is None:
        return None
    above = next((x[3:] for x in reversed(lines[:at]) if x.startswith("== ")), "")
    when, _, command = above.partition("  ")
    if command:
        writer, helpers = pcs_of(command.split())
    head, pcs = HEAD.search(lines[at]), []
    total = float(head[2])
    for line in lines[at + 1:]:
        if line.startswith("== "):
            break
        found = LINE.search(line)
        if found:
            name = writer or "PC with the model files" if found[1] else name_of(found[2], list(helpers))
            pcs.append(one_pc(name, found[3], total))
    return {"tok_s": float(head[3]), "ms": total, "when": when, "pcs": pcs, "most": most(pcs, total)} if pcs else None


def info(logs):
    """logs: [(what it is, file, the words of the command that started it, the PC with the model files if they do not name it)]; those with a report"""
    out = []
    for source, file, words, writer in logs:
        named, helpers = pcs_of(words)
        found = last_report(tail(file), named or writer, helpers)
        if found:
            out.append(dict(found, source=source))
    return out
