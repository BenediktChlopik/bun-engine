#!/usr/bin/env python3
"""scripts/tools/shelf_stats.py on made-up shelf files: the share of recurrent state, what zlib and lzma make of each piece, what it refuses,
that it prints nothing of a chat and changes nothing. No real shelf was measured."""
import os
import random
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import shelf_entropy as E  # noqa: E402

failed = []
rnd = random.Random(2)


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


def page(path, ids, pieces):
    head = b"BUNSHLF1" + struct.pack("<II%dI" % len(ids), len(ids), len(pieces), *ids)
    head += b"".join(struct.pack("<QQ", len(p), E.checksum(p)) for p in pieces)
    with open(path, "wb") as f:
        f.write(head + struct.pack("<Q", E.checksum(head)) + b"".join(pieces))


def run(*args):
    r = subprocess.run([sys.executable, ROOT + "/scripts/tools/shelf_stats.py"] + list(args), capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr


def line(out, start):
    return next((x for x in out.splitlines() if x.strip().startswith(start)), "")


def noise(n):
    return bytes(rnd.getrandbits(8) for _ in range(n))


with tempfile.TemporaryDirectory() as tmp:
    word = int.from_bytes(b"HUSH", "little")
    ids = [word + (i >= 1024) for i in range(1500)]
    # a block: K/V of one buffer and the draft head's two; rows of 40 bytes a token
    block = tmp + "/r-00000000000000aa-0.shelf"
    page(block, ids[:1024], [bytes(40 * 1024), b"", b""])
    # a state: the two numbers, two recurrent buffers (noise and zeros), the rows behind the block
    state = tmp + "/s-00000000000000bb-1500.shelf"
    page(state, ids, [struct.pack("<qq", -1, -1), noise(30000), bytes(30000), bytes(40 * 476), b"", b""])
    before = {p: (open(p, "rb").read(), os.stat(p).st_mtime_ns) for p in (block, state)}

    code, out = run(state)
    check("a state file is measured", code == 0 and "1500 tokens, 6 pieces" in out, out)
    # 60,016 bytes of state, 19,040 of rows
    check("the share of recurrent state in the file", "0.1 MB of 0.1 MB, 75.9% of the file" in line(out, "recurrent state:"), line(out, "recurrent state:"))
    # with the block of 40,960 bytes: 60016 / 120016
    check("... and in the chat with its block", "1 of 1 blocks" in out and "recurrent state 50.0% of it" in out, line(out, "the chat"))
    noisy = line(out, "1 state").split()
    zeros = line(out, "2 state").split()
    check("each piece packed with zlib and lzma: noise stays, zeros go", noisy[2:3] == ["30000"] and float(noisy[3][:-1]) > 99
          and float(noisy[4][:-1]) > 99 and float(zeros[3][:-1]) < 1 and float(zeros[4][:-1]) < 1, out)
    check("pieces of rows are marked", line(out, "3 rows") != "" and "zlib" in line(out, "rows") and "lzma" in line(out, "file"), out)
    check("nothing of the chat is printed", "HUSH" not in out and str(word) not in out, out)

    code, out = run(block)
    check("a block file: rows only", code == 0 and "0.0 MB of 0.0 MB, 0.0% of the file" in line(out, "recurrent state:"), out)
    check("nothing is changed", all((open(p, "rb").read(), os.stat(p).st_mtime_ns) == v for p, v in before.items()))

    alone = tmp + "/alone"
    os.mkdir(alone)
    page(alone + "/p-00000000000000cc-600.shelf", [word] * 600, [struct.pack("<qq", -1, -1), bytes(100), bytes(40), b"", b""])
    code, out = run(alone + "/p-00000000000000cc-600.shelf")
    check("no block beside it: the share is not guessed", code == 0 and "recurrent state: unknown" in out, out)
    code, out = run(alone + "/p-00000000000000cc-600.shelf", "--row-pieces", "3")
    check("... unless the rows are said", code == 0 and "74.4% of the file" in out and "0 of 0 blocks" in out, out)

    os.remove(block)
    code, out = run(state, "--row-pieces", "3")
    check("a missing block is said", code == 0 and "0 of 1 blocks" in out and "too high" in out, out)

    with open(state, "rb") as f:
        data = f.read()
    hurt = tmp + "/s-00000000000000dd-1500.shelf"
    with open(hurt, "wb") as f:
        f.write(data[:-1] + bytes([data[-1] ^ 1]))
    with open(tmp + "/HUSH.shelf", "wb") as f:
        f.write(data)
    code, out = run(hurt, tmp + "/HUSH.shelf", tmp + "/s-0000000000000000-1.shelf", state, "--row-pieces", "3")
    check("damaged, foreign and missing files are refused, the whole one beside them measured",
          code == 1 and "file 1: damaged" in out and "file 2: not a name" in out and "file 3: cannot be read" in out
          and "1500 tokens" in out and "Traceback" not in out and "HUSH" not in out, out)

print("%d failed" % len(failed) if failed else "all ok")
sys.exit(1 if failed else 0)
