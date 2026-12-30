#!/usr/bin/env python3
"""bun-engine heads, on small made-up GGUF files: that "off" zeroes exactly the two heads of the last layer and nothing else, that "on" gives back
the very same file, and when it refuses. Which bytes mean zero in each tensor type was tried once with ggml's own decoders (all 23: zero bytes)."""
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import heads  # noqa: E402
from launchlib import BLOCK  # noqa: E402

failed = []


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


def text(s):
    return struct.pack("<Q", len(s)) + s.encode()


def gguf(path, kind=18, layers=40, count=16, rows=8, align=64):
    """a file with the output projection of two layers, every byte of it 1 to 250, and one tensor behind them"""
    width, row = count * 256, count * BLOCK[kind]
    names = ["blk.0.attn_output.weight", "blk.%d.attn_output.weight" % (layers - 1), "output_norm.weight"]
    kv = [("general.architecture", 8, text("qwen4")), ("general.alignment", 4, struct.pack("<I", align)),
          ("qwen4.block_count", 4, struct.pack("<I", layers)), ("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, 3) + bytes(12))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(names), len(kv))
    head += b"".join(text(k) + struct.pack("<I", t) + v for k, t, v in kv)
    size, at, sizes = row * rows, 0, []
    for name in names:
        shape = [width, rows] if "attn" in name else [256]
        head += text(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", n) for n in shape) + struct.pack("<IQ", kind, at)
        sizes.append(size if "attn" in name else BLOCK[kind])
        at += (sizes[-1] + align - 1) // align * align
    head += bytes(-len(head) % align)
    data = b"".join(bytes(1 + (i * 7 + n) % 250 for i in range(n)) + bytes(-n % align) for n in sizes)
    with open(path, "wb") as f:
        f.write(head + data)
    return len(head), size, row


def whole(path):
    with open(path, "rb") as f:
        return f.read()


def refused(f, *a):
    try:
        f(*a)
    except SystemExit as e:
        return str(e)
    return ""


def tool(*a):
    r = subprocess.run([sys.executable, ROOT + "/scripts/tools/heads.py", *a], capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


def off_and_on(folder):
    for kind in (0, 1, 8, 18, 30):
        path = "%s/t%d.gguf" % (folder, kind)
        start, size, row = gguf(path, kind)
        before = whole(path)
        heads.off(path)
        after = whole(path)
        second = start + (size + 63) // 64 * 64  # where layer 39 begins
        meant = {second + r * row + h * BLOCK[kind] + i for r in range(8) for h in (9, 12) for i in range(BLOCK[kind])}
        changed = {i for i, (x, y) in enumerate(zip(before, after)) if x != y}
        check("type %2d: off zeroes heads 9 and 12 of layer 39 and nothing else" % kind,
              len(after) == len(before) and changed == meant and not any(after[i] for i in meant), (len(changed), len(meant)))
        check("type %2d: on gives back the same file and takes the backup away" % kind,
              heads.on(path) and whole(path) == before and not os.path.exists(path + ".heads-backup"))


def the_rest(folder):
    path = folder + "/m.gguf"
    gguf(path)
    before = whole(path)
    check("status of a new file: on", heads.state(path)[0] == "on")
    heads.off(path)
    once = whole(path)
    kept = whole(path + ".heads-backup")
    heads.off(path)
    check("off twice changes nothing and keeps the first backup", whole(path) == once and whole(path + ".heads-backup") == kept)
    check("status after off: off", heads.state(path)[0] == "off")
    check("other heads while two are off: refused", "heads on" in refused(heads.off, path, 39, (1, 2)))
    with open(path, "r+b") as f:  # a write that was cut off: one piece is as before, the others zero
        at, size = heads.places(path)[2][0]
        f.seek(at)
        f.write(kept.split(b"\n", 2)[2][:size])
    check("half written: status on, and on puts it right", heads.state(path)[0] == "on" and heads.on(path) and whole(path) == before)
    heads.off(path)
    gguf(path, rows=8)  # downloaded anew while a backup lies beside it
    with open(path, "r+b") as f:
        f.seek(heads.places(path)[2][0][0])
        f.write(b"\xff" * 4)
    check("another file than the backup's: neither off nor on writes", "backup" in refused(heads.off, path) and "backup" in refused(heads.on, path), heads.state(path)[0])
    os.remove(path + ".heads-backup")
    gguf(path, layers=12, count=8)
    check("another model: refused without --layer and --heads", "not the model" in refused(heads.off, path))
    before = whole(path)
    heads.off(path, 11, (3,))
    check("another model with --layer and --heads", whole(path) != before and heads.on(path) and whole(path) == before)
    check("a head that is not there: refused", "heads 0 to 7" in refused(heads.off, path, 11, (8,)))
    check("on with nothing off says so", heads.on(path) is False)


def command(folder):
    path = folder + "/c.gguf"
    gguf(path)
    code, out = tool("--model", path)
    check("the command: status", code == 0 and "9, 12 of layer 39: on" in out, out)
    code, out = tool("off", "--model", path)
    check("the command: off", code == 0 and "are off" in out, out)
    with open(path, "rb"):  # this check holds it open, as an engine would
        code, out = tool("on", "--model", path)
    check("an open file is not written", code != 0 and "is open" in out, out)
    code, out = tool("on", "--model", path)
    check("the command: on", code == 0 and "back as they were" in out, out)
    open(path + ".aria2", "w").close()
    code, out = tool("off", "--model", path)
    check("a file that is still downloading is not written", code != 0 and "downloaded" in out, out)
    code, out = tool("--model", folder + "/none.gguf")
    check("no file: says how to get one", code != 0 and "download" in out, out)


def main():
    with tempfile.TemporaryDirectory() as folder:
        off_and_on(folder)
        the_rest(folder)
        command(folder)
    print("%d failed" % len(failed))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
