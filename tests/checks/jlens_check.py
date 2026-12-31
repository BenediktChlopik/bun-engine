#!/usr/bin/env python3
"""scripts/tools/jlens_convert.py on small made-up files in the layout of torch.save (no torch needed): the bytes it writes, the dict
layouts it takes, and that it refuses what it does not know, above all a pickle that would run code. Without numpy only the refusals run."""
import collections
import io
import os
import pickle
import struct
import sys
import tempfile
import types
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import jlens_convert as J  # noqa: E402

failed = []


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


def stand_in(module, name, value):
    """puts a name under torch, so that pickle writes it as torch would"""
    value.__module__, value.__qualname__ = module, name
    setattr(sys.modules.setdefault(module, types.ModuleType(module)), name, value)
    return value


KINDS = {kind: stand_in("torch", kind, type(kind, (), {})) for kind in J.STORAGES}
REBUILD = stand_in("torch._utils", "_rebuild_tensor_v2", lambda *a: None)


class Storage:
    def __init__(self, kind, values):
        self.kind, self.numel = kind, len(values)
        code = {"FloatStorage": "f", "HalfStorage": "e", "DoubleStorage": "d", "BFloat16Storage": "H"}[kind]
        if kind == "BFloat16Storage":
            values = [struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in values]
        self.raw = struct.pack("<%d%s" % (len(values), code), *values)


class Tensor:
    def __init__(self, storage, shape, offset=0, stride=None):
        self.args = (storage, offset, shape, stride or contiguous(shape), False, collections.OrderedDict())

    def __reduce__(self):
        return REBUILD, self.args


def contiguous(shape):
    out, step = [], 1
    for n in reversed(shape):
        out.insert(0, step)
        step *= n
    return tuple(out)


def save(path, lens, data=None, extra=()):
    storages, out = [], io.BytesIO()

    class Writer(pickle.Pickler):
        def persistent_id(self, value):
            if not isinstance(value, Storage):
                return None
            if value not in storages:
                storages.append(value)
            return "storage", KINDS[value.kind], str(storages.index(value)), "cpu", value.numel

    if data is None:
        Writer(out, protocol=2).dump(lens)
        data = out.getvalue()
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("lens/data.pkl", data)
        for i, s in enumerate(storages):
            z.writestr("lens/data/%d" % i, s.raw)
        for name, content in extra:
            z.writestr(name, content)


def values(layer):
    return [layer * 100 + i + 0.5 for i in range(6)]  # exact in all four types


def one(layer, kind="FloatStorage"):
    return Tensor(Storage(kind, values(layer)), (2, 3))


def expected(ids):
    head = b"BEJLENS1" + struct.pack("<III%dI" % len(ids), len(ids), 2, 3, *ids)
    return head + b"".join(struct.pack("<6f", *values(i)) for i in ids)


def run(folder, lens, **kw):
    """(the bytes written or None, why it was refused)"""
    source, out = folder + "/lens.pt", folder + "/out.bin"
    save(source, lens, **kw)
    if os.path.exists(out):
        os.remove(out)
    try:
        J.convert(source, out)
    except J.Refused as e:
        left = [n for n in os.listdir(folder) if n != "lens.pt"]
        return None, str(e) + (" (files left: %s)" % left if left else "")
    with open(out, "rb") as f:
        return f.read(), ""


def layouts(folder):
    stack = Storage("HalfStorage", values(0) + values(1) + values(2))
    turned = Storage("FloatStorage", [values(0)[i] for i in (0, 3, 1, 4, 2, 5)])
    cases = [
        ("dict of layer numbers, out of order, with other values", {"J": {5: one(5), 2: one(2)}, "d_model": 3, "source_layers": [2, 5]}, [2, 5]),
        ("names as keys, f16, bf16, f64", collections.OrderedDict([("layer_0", one(0, "HalfStorage")), ("blocks.1", one(1, "BFloat16Storage")),
                                                                    ("model.layers.2", one(2, "DoubleStorage"))]), [0, 1, 2]),
        ("one stacked tensor with layer numbers", {"jacobians": Tensor(stack, (3, 2, 3)), "source_layers": [0, 1, 2]}, [0, 1, 2]),
        ("a list", {"matrices": [one(0), one(1)]}, [0, 1]),
        ("a transposed view", {0: Tensor(turned, (2, 3), stride=(1, 2))}, [0]),
    ]
    for name, lens, ids in cases:
        got, why = run(folder, lens)
        check(name, got == expected(ids), why or got)


class Attack:
    def __init__(self, call, *args):
        self.call, self.args = call, args

    def __reduce__(self):
        return self.call, self.args


def refusals(folder):
    mark = folder + "/ran"
    attacks = [
        ("os.system", pickle.dumps(Attack(os.system, "touch " + mark), protocol=2), "system"),
        ("eval with protocol 4", pickle.dumps(Attack(eval, "open(%r, 'w')" % mark), protocol=4), "builtins.eval"),
        ("another function of torch", b"\x80\x02ctorch\nload\n.", "torch.load"),
        ("state set on an allowed name", b"\x80\x02ccollections\nOrderedDict\nN}U\x01xK\x01s\x86b.", "changes"),
        ("a storage called", b"\x80\x02ctorch\nFloatStorage\n)R.", "calls"),
        ("a broken pickle", b"\x80\x02}q", "cannot be read"),
    ]
    for name, data, word in attacks:
        got, why = run(folder, None, data=data)
        check("refused: " + name, got is None and word in why and not os.path.exists(mark), why)
    s = Storage("FloatStorage", values(0))
    cases = [
        ("tensors beside the matrices", {"J": {0: one(0)}, "bias": Tensor(s, (6,))}, "besides"),
        ("two places with matrices", {"J": {0: one(0)}, "weights": {0: one(1)}}, "more than one"),
        ("no layer numbers in the keys", {"embed": one(0)}, "no place"),
        ("shapes that differ", {0: one(0), 1: Tensor(Storage("FloatStorage", values(1)), (3, 2))}, "differ in shape"),
        ("a tensor past its storage", {0: Tensor(s, (2, 3), offset=1)}, "does not fit"),
        ("a huge tensor of one value", {0: Tensor(s, (1000, 1000), stride=(0, 0))}, "does not fit"),
        ("too few layer numbers", {"J": [one(0), one(1)], "source_layers": [3]}, "layer numbers"),
    ]
    for name, lens, word in cases:
        got, why = run(folder, lens)
        check("refused: " + name, got is None and word in why, why)
    got, why = run(folder, {0: one(0)}, extra=[("lens/byteorder", b"big")])
    check("refused: big endian", got is None and "big-endian" in why, why)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        refusals(tmp)
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("skipped: the conversions, numpy is not installed")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            layouts(tmp)
    print("%d failed" % len(failed) if failed else "all ok")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
