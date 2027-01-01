#!/usr/bin/env python3
"""scripts/tools/shelf_entropy.py on made-up shelf files: what it measures, what it refuses, that it prints nothing of a chat and changes nothing.
The checksums are those that src/shelf.rs gave for the same bytes; no real shelf was measured."""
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
rnd = random.Random(1)


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


def page(path, ids, pieces):
    head = b"BUNSHLF1" + struct.pack("<II%dI" % len(ids), len(ids), len(pieces), *ids)
    head += b"".join(struct.pack("<QQ", len(p), E.checksum(p)) for p in pieces)
    with open(path, "wb") as f:
        f.write(head + struct.pack("<Q", E.checksum(head)) + b"".join(pieces))


def rows(mode, n, hd=64, heads=2):
    """n tokens, quantized as the engine does it (one value of each block of 32 is the largest): every channel has 16 values of its own, so
    that a table for each position takes about 4 bits and one for all does not"""
    out = bytearray()
    for _ in range(n * heads):
        for block in range(hd // 32):
            if mode == "q8":
                codes, largest = bytearray((((block * 32 + j) * 7 + rnd.randrange(16)) % 253 - 126) % 256 for j in range(32)), rnd.choice((127, 129))
            else:
                codes, largest = bytearray((2 + j % 3 * 4 + rnd.randrange(4)) * 16 + 2 + j % 3 * 4 + rnd.randrange(4) for j in range(16)), 0xff
            codes[rnd.randrange(len(codes))] = largest
            out += codes
        out += b"".join(struct.pack("<H", 0x3c00 + rnd.randrange(64)) for _ in range(hd // 32))
    return bytes(out)


def state():
    return b"".join(struct.pack("<f", 1 + rnd.random()) for _ in range(4096))


def shelf(folder, mode, chat=1500):
    """the files of one chat: a block of rows, and a state with the rows behind it; its tokens spell a word"""
    os.makedirs(folder)
    ids = [int.from_bytes(b"HUSH", "little")] * chat
    tail = chat - 1024
    page(folder + "/r-00000000000000aa-0.shelf", ids[:1024], [rows(mode, 1024), rows(mode, 1024), b"", b""])
    page(folder + "/s-00000000000000bb-%d.shelf" % chat, ids, [struct.pack("<qq", -1, -1), state(), state(), rows(mode, tail), rows(mode, tail), b"", b""])


def run(*args):
    r = subprocess.run([sys.executable, ROOT + "/scripts/tools/shelf_entropy.py"] + list(args), capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr


def line(out, start):
    return next((x for x in out.splitlines() if x.strip().startswith(start)), "")


def per_position(out, start):
    return float((line(out, start)[len(start) + 2:].split() + ["-1"] * 5)[3])


def snapshot(folder):
    out = {}
    for d, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(d, f)
            if os.path.isfile(p) and not os.path.islink(p):
                with open(p, "rb") as h:
                    out[p] = (h.read(), os.stat(p).st_mtime_ns)
    return out


# what src/shelf.rs gives for bytes (i * 7 + 3) % 256
for n, want in ((0, 0x444e46a12d751318), (1, 0x6a207360e3689427), (31, 0x20b880f11500bf9e), (32, 0x5443554c9c2b7b84),
                (33, 0x8894e90c1f587072), (64, 0x19cfd7d897e08e34), (1000, 0x91ee99789338cd92)):
    got = E.checksum(bytes((i * 7 + 3) % 256 for i in range(n)))
    check("checksum of %d bytes as in shelf.rs" % n, got == want, hex(got))

with tempfile.TemporaryDirectory() as tmp:
    for mode in ("q8", "q4"):
        top = "%s/%s/shelf" % (tmp, mode)
        model = top + "/0123456789abcdef"
        shelf(model, mode)
        with open(top + "/replies.log", "w") as f:
            f.write("HUSH the reply")
        before = snapshot(top)
        code, out = run(top)
        check(mode + ": measured", code == 0 and "2 files measured" in out and "rejected" not in out, out)
        check(mode + ": the layout of the rows is found", "%s with head size 64 (found by itself)" % mode in out, out)
        codes = per_position(out, "rows %s codes" % mode)
        plain = float((["-1"] * 3 + line(out, "rows %s codes" % mode).split())[-3])
        check(mode + ": a table for each channel is seen to take 4 bits", 3.7 < codes < 4.3 and plain > codes + 1, line(out, "rows %s codes" % mode))
        check(mode + ": scales and states are listed", "rows %s scales" % mode in out and "states (f32)" in out and "lzma" in out and "estimate" in out, out)
        check(mode + ": nothing of the chat is printed", "HUSH" not in out and str(int.from_bytes(b"HUSH", "little")) not in out, out)
        check(mode + ": nothing is changed", snapshot(top) == before)
    code, asked = run(model, "--kv", "q4", "--head-dim", "64")
    check("... and a last line that says whether packing is worth building", "verdict   :" in out and "unpacks at" in out and "diff q" in out, out)
    check("the layout can be said", code == 0 and "head size 64 (as asked)" in asked, asked)
    check("--kv without --head-dim is refused", run(model, "--kv", "q4")[0] == 2)

    # the difference to the token before: nothing is lost, and rows that change slowly pack far better that way
    data = bytes(rnd.randrange(256) for _ in range(5000))
    delta, back = E.difference(data, 70), bytearray(data[:70])
    for i, d in enumerate(delta):
        back.append((back[i] + d) & 255)
    check("difference: byte by byte, and the piece comes back from it", bytes(back) == data and E.difference(data[:70], 70) == b"", len(delta))
    slow = tmp + "/slow"
    os.makedirs(slow)
    first = rows("q8", 1)
    page(slow + "/r-00000000000000aa-0.shelf", [1] * 1024, [first * 1024, first * 1024, b"", b""])
    code, out = run(slow, "--kv", "q8", "--head-dim", "64")
    check("rows that repeat from token to token: seen by the difference, not by the position alone", code == 0 and per_position(out, "diff q8 codes") < 0.1
          and "worth building" in out and "not worth" not in out, out)
    code, out = run(slow, "--kv", "q8", "--head-dim", "64", "--worth", "101")
    check("--worth moves the line", "not worth building" in out, out)
    check("--disk 0 is refused", run(slow, "--disk", "0")[0] == 2)

    # rows of 16 bits: no scales to find, so no layout is claimed
    half = tmp + "/f16"
    os.makedirs(half)
    value = struct.pack("<256e", *(rnd.gauss(0, 1) for _ in range(256)))
    page(half + "/r-00000000000000aa-0.shelf", [1] * 1024, [value * 1024, value * 1024, b"", b""])
    code, out = run(half)
    check("f16 rows: no layout is claimed", code == 0 and "no layout that was found" in out and "rows other" in out, out)

    bad = tmp + "/bad"
    shelf(bad, "q8")
    with open(bad + "/r-00000000000000aa-0.shelf", "rb") as f:
        good = f.read()

    def put(name, data):
        with open(bad + "/" + name, "wb") as f:
            f.write(data)

    put("r-0000000000000001-0.shelf", good[:-1] + bytes([good[-1] ^ 1]))  # a byte of the rows
    put("r-0000000000000001-1.shelf", good[:20] + bytes([good[20] ^ 1]) + good[21:])  # a token
    put("r-0000000000000001-2.shelf", good[:-100])
    put("r-0000000000000001-3.shelf", b"not one of the shelf, HUSH")
    put("r-0000000000000001-4.shelf", b"BUNSHLF1" + struct.pack("<II", 0xffffffff, 0xffffffff))
    put("r-0000000000000001-5.shelf", b"")
    put("s-0000000000000001-999.shelf", good)  # not the tokens its name says
    page(bad + "/r-0000000000000001-6.shelf", [1] * 1024, [bytes(1024)])  # one piece
    page(bad + "/r-0000000000000001-7.shelf", [1] * 1024, [bytes(2048), bytes(1024), b"", b""])  # other rows
    put("HUSH.shelf", good)
    os.mkdir(bad + "/r-0000000000000001-8.shelf")
    os.symlink(bad + "/r-00000000000000aa-0.shelf", bad + "/r-0000000000000001-9.shelf")
    if hasattr(os, "mkfifo"):
        os.mkfifo(bad + "/r-0000000000000001-10.shelf")
    code, out = run(bad)
    counted = {why: int(n) for n, why in (x.split(":", 1)[1].rsplit(",", 1)[0].split(None, 1) for x in out.splitlines() if x.startswith("  rejected  :"))}
    want = {"damaged": 2, "cut short or too long": 1, "not a page of the shelf": 3, "does not hold what its name says": 2,
            "another layout": 1, "not a plain file": 3 if hasattr(os, "mkfifo") else 2}
    check("broken and foreign files are refused, each with why", code == 0 and counted == want, counted)
    check("the whole ones beside them are measured", "2 files measured" in out and "Traceback" not in out, out)
    check("a name the shelf does not give is not opened or printed", "1 files *.shelf" in out and "HUSH" not in out, out)

    code, out = run(bad + "/r-0000000000000001-3.shelf")
    check("a single foreign file: said, and exit code 1", code == 1 and "not a page of the shelf" in out and "HUSH" not in out, out)
    check("no shelf there: exit code 1", run(tmp + "/nothing")[0] == 1)

print("\n%d failed" % len(failed) if failed else "\nall ok")
sys.exit(1 if failed else 0)
