#!/usr/bin/env python3
"""Turns single attention heads of the last layer off in a Qwen4 GGUF, and on again. Against thinking that goes in circles in very long chats.

usage: bin/bun-engine heads [status]                 what the model file holds now
       bin/bun-engine heads off                      heads 9 and 12 of layer 39 off (keeps what was there beside the file)
       bin/bun-engine heads on                       back as it was
       --model FILE     another GGUF (default: the Qwen4 file that "start qwen" takes; of a split model the part with the weights)
       --layer N  --heads 9,12     other heads, to try

The report: heads 9 and 12 of the last layer, o_proj columns 2304-2559 and 3072-3327, set to zero ended one user's runaway thinking
(huggingface.co/Qwen/Qwen4-35B-A3B/discussions/130; Strata issue 9003: loops from 187K tokens of context on before, none in 22 turns to 288K after).
ONE session, no measurement of what else it changes, and it did not help against loops of tool calls. So it is off until you ask for it.

The file is changed in place, in a few hundred KB of it, and those bytes are kept in FILE.heads-backup: every engine reads the change, without a
rebuild. Stop the engine first. Before "download" or "get --new" of the same model: "heads on", or the checksum says the file is wrong."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401
from launchlib import BLOCK  # noqa: E402  tensor type -> bytes per 256 weights
from make_trunk_gguf import ARR, Reader  # noqa: E402

HEADS, LAYERS, HEAD_COUNT = (9, 12), 40, 16  # the model of the report: Qwen4-35B-A3B
MARK = b"bun-engine heads 1\n"
PART = 256  # weights: every tensor type of GGUF packs 1, 32 or 256 of them together, so a head of 256 is a whole number of blocks, and zero bytes are zeros


def die(message):
    sys.exit("heads: " + message)


def header(path):
    """({key: int}, {tensor name: (shape, type, place in the file)})"""
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF" or r.u32() != 3:
            die("not a GGUF v3 file: " + path)
        n_tensors, n_kv, values = r.u64(), r.u64(), {}
        for _ in range(n_kv):
            key, kind = r.string().decode(), r.u32()
            raw, _ = r.value(kind)
            if kind not in (6, 8, 12, ARR):  # whole numbers only: all that is asked here
                values[key] = int.from_bytes(raw, "little")
        tensors = {}
        for _ in range(n_tensors):
            name = r.string().decode()
            shape = [r.u64() for _ in range(r.u32())]
            tensors[name] = (shape, r.u32(), r.u64())
        align = values.get("general.alignment", 32)
        data = (f.tell() + align - 1) // align * align
    return values, {n: (s, t, data + at) for n, (s, t, at) in tensors.items()}


def places(path, layer=None, heads=HEADS):
    """(tensor name, layer, [(place, length)]): the bytes of these heads, one piece for every row and head"""
    values, tensors = header(path)
    blocks = next((v for k, v in values.items() if k.endswith(".block_count")), 0)
    layer = blocks - 1 if layer is None else layer
    name = "blk.%d.attn_output.weight" % layer
    if name not in tensors:
        die("no %s in %s. Of a split model, give the part with the weights (--model)" % (name, path))
    shape, kind, at = tensors[name]
    if kind not in BLOCK or len(shape) != 2 or shape[0] % PART:
        die("%s has a shape or type I do not know (%s, type %d)" % (name, shape, kind))
    count = shape[0] // PART
    if heads == HEADS and layer == blocks - 1 and (blocks, count) != (LAYERS, HEAD_COUNT):
        die("this is not the model of the report (%d layers, %d heads; this one %d and %d). To try it all the same: --layer and --heads" % (LAYERS, HEAD_COUNT, blocks, count))
    if not heads or any(not 0 <= h < count for h in heads):
        die("this layer has the heads 0 to %d" % (count - 1))
    size, row = BLOCK[kind], shape[0] // PART * BLOCK[kind]
    return name, layer, [(at + r * row + h * size, size) for r in range(shape[1]) for h in sorted(set(heads))]


def read(f, pieces):
    out = []
    for at, size in pieces:
        f.seek(at)
        got = f.read(size)
        if len(got) != size:
            die("the file ends before the tensor does: is the download complete?")
        out.append(got)
    return out


def saved(path):
    """(what was noted, the bytes) of FILE.heads-backup, or None"""
    try:
        with open(path + ".heads-backup", "rb") as f:
            mark, note, data = f.readline(), f.readline(), f.read()
    except FileNotFoundError:
        return None
    if mark != MARK:
        die("%s.heads-backup is not a backup of mine" % path)
    return json.loads(note), data


def state(path, layer=None, heads=None):
    """("on" | "off" | "other", what the backup notes or None, tensor, layer, heads, pieces)"""
    kept = saved(path)
    if kept:
        note = kept[0]
        if (layer not in (None, note["layer"]) or heads not in (None, tuple(note["heads"]))):
            die('other heads are off in this file (layer %d, %s): "heads on" first' % (note["layer"], ",".join(map(str, note["heads"]))))
        layer, heads = note["layer"], tuple(note["heads"])
    heads = heads or HEADS
    name, layer, pieces = places(path, layer, heads)
    with open(path, "rb") as f:
        now = read(f, pieces)
    zero = all(not any(x) for x in now)
    if kept:
        size = pieces[0][1]
        was = [kept[1][i * size:(i + 1) * size] for i in range(len(pieces))]
        fits = kept[0]["pieces"] == [pieces[0][0], len(pieces)] and len(kept[1]) == size * len(pieces)
        if not fits or any(n != w and any(n) for n, w in zip(now, was)):  # a piece is as it was, or zero (also a write that was cut off)
            return "other", kept[0], name, layer, heads, pieces
    return "off" if zero else "on", kept and kept[0], name, layer, heads, pieces


def in_use(path):
    """the processes that have this file open (ours only: another user's cannot be seen)"""
    real, found = os.path.realpath(path), []
    for pid in glob.glob("/proc/[0-9]*"):
        try:
            with open(pid + "/maps") as f:
                held = any(line.rstrip("\n").endswith(" " + real) for line in f)
            held = held or any(os.path.realpath(x) == real for x in glob.glob(pid + "/fd/*"))
        except OSError:
            continue
        if held and int(pid[6:]) != os.getpid():
            found.append(int(pid[6:]))
    return found


def off(path, layer=None, heads=None):
    now, note, name, layer, heads, pieces = state(path, layer, heads)
    if now == "other":
        die("the file is not the one of its backup (downloaded anew?): delete %s.heads-backup" % path)
    if now == "off" and all_zero(path, pieces):
        return name, layer, heads
    with open(path, "r+b") as f:
        if not note:
            part = path + ".heads-backup.part"
            with open(part, "wb") as b:
                b.write(MARK + json.dumps({"tensor": name, "layer": layer, "heads": list(heads), "pieces": [pieces[0][0], len(pieces)]}).encode() + b"\n")
                b.write(b"".join(read(f, pieces)))
                b.flush()
                os.fsync(b.fileno())
            os.replace(part, path + ".heads-backup")
        for at, size in pieces:
            f.seek(at)
            f.write(bytes(size))
        f.flush()
        os.fsync(f.fileno())
    return name, layer, heads


def all_zero(path, pieces):
    with open(path, "rb") as f:
        return all(not any(x) for x in read(f, pieces))


def on(path):
    """False: there was nothing to put back"""
    if not saved(path):
        return False
    now, _, _, _, _, pieces = state(path)
    if now == "other":
        die("the file is not the one of its backup (downloaded anew?): delete %s.heads-backup, the file is as it came" % path)
    data, size = saved(path)[1], pieces[0][1]
    with open(path, "r+b") as f:
        for i, (at, _) in enumerate(pieces):
            f.seek(at)
            f.write(data[i * size:(i + 1) * size])
        f.flush()
        os.fsync(f.fileno())
    os.remove(path + ".heads-backup")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bin/bun-engine heads", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("what", nargs="?", choices=("status", "off", "on"), default="status")
    ap.add_argument("--model")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--heads", type=lambda s: tuple(sorted({int(x) for x in s.split(",")})))
    a = ap.parse_args(argv)
    if a.model:
        path = a.model
    else:
        import rusting_files
        path = rusting_files.model()
    if not os.path.isfile(path):
        die("no model file at %s (bin/bun-engine download UD-IQ3_XXS, or --model FILE)" % path)
    if os.path.exists(path + ".aria2"):
        die("this file is still being downloaded")
    if a.what != "status" and in_use(path):
        die("the file is open (process %s): bin/bun-engine stop, then again" % ", ".join(map(str, in_use(path))))
    print("model   : " + path)
    if a.what == "on":
        print("heads   : back as they were" if on(path) else "heads   : nothing was turned off here")
    elif a.what == "off":
        name, layer, heads = off(path, a.layer, a.heads)
        print("heads   : %s of layer %d are off (%s). Start the engine again. Undo: bin/bun-engine heads on" % (", ".join(map(str, heads)), layer, name))
    else:
        now, note, _, layer, heads, _ = state(path, a.layer, a.heads)
        print("heads   : %s of layer %d: %s" % (", ".join(map(str, heads)), layer, {
            "on": "on, the model as it came", "off": "off" + (", undo: bin/bun-engine heads on" if note else " (no backup of mine)"),
            "other": "the file is not the one of %s.heads-backup: delete that" % path}[now]))


if __name__ == "__main__":
    main()
