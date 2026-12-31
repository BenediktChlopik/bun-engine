#!/usr/bin/env python3
"""A J-Lens saved by torch (.pt: a ZIP with a pickle) as one flat file, without torch (issue #120).

The pickle is read with an unpickler that knows only plain containers and torch's tensors; anything else ends the run, so a file from
elsewhere runs no code here. The output: b"BEJLENS1"; u32 n_layers, d_out, d_in; n_layers u32 layer numbers; then each layer's matrix
as f32, row by row; all little endian. d_out and d_in are the matrix's first and second dimension as the file has them.

Not tried with a real lens file: how one is laid out inside is not known for certain. What is not understood is refused.

usage: python3 scripts/tools/jlens_convert.py LENS.pt OUT.bin"""
import argparse
import collections
import os
import pickle
import re
import struct
import sys
import zipfile

MAGIC = b"BEJLENS1"
STORAGES = {"FloatStorage": ("<f4", 4), "HalfStorage": ("<f2", 2), "BFloat16Storage": ("<u2", 2), "DoubleStorage": ("<f8", 8)}
HOLDERS = ("J", "jacobians", "lens", "lenses", "matrices", "layers", "state_dict", "weights")  # keys under which the matrices may lie
NUMBERS = ("source_layers", "layer_ids", "layers")  # keys that may name the layers of a list or of one stacked tensor
LAYER = re.compile(r"(?:(?:model\.)?(?:layers?|blocks?|h|J)[._ ]?)?(\d{1,4})(?:\.(?:J|weight))?")
PICKLE_LIMIT = 16 << 20  # the pickle holds only names and shapes
SIDE_LIMIT = 1 << 16


class Refused(Exception):
    pass


Storage = collections.namedtuple("Storage", "kind key numel")
Tensor = collections.namedtuple("Tensor", "storage offset shape stride")


class Allowed:
    """a name the pickle may use. No state can be set on it (BUILD)."""
    __slots__ = ("name", "call")

    def __init__(self, name, call=None):
        self.name, self.call = name, call

    def __call__(self, *a):
        if self.call is None:
            raise Refused("the pickle calls %s" % self.name)
        return self.call(*a)

    def __setstate__(self, state):
        raise Refused("the pickle changes %s" % self.name)


def whole(values):
    return all(type(v) is int and v >= 0 for v in values)


def tensor(storage, offset, shape, stride, *_):
    if not (isinstance(storage, Storage) and type(shape) is tuple and type(stride) is tuple and len(shape) == len(stride) and whole((offset,) + shape + stride)):
        raise Refused("a tensor is described in a way that is not known")
    count = 1
    for n in shape:
        if n > SIDE_LIMIT:
            raise Refused("a tensor of shape %s is too large" % (shape,))
        count *= n
    last = offset + sum((n - 1) * s for n, s in zip(shape, stride))
    if not count or count > storage.numel or last >= storage.numel:
        raise Refused("a tensor of shape %s does not fit its storage" % (shape,))
    return Tensor(storage, offset, shape, stride)


def parameter(data, *_):
    if not isinstance(data, Tensor):
        raise Refused("a parameter without a tensor")
    return data


def allowed():
    names = {("collections", "OrderedDict"): collections.OrderedDict, ("torch._utils", "_rebuild_tensor_v2"): tensor,
             ("torch._utils", "_rebuild_parameter"): parameter}
    names.update({("torch", kind): None for kind in STORAGES})
    return {k: Allowed("%s.%s" % k, v) for k, v in names.items()}


class Reader(pickle.Unpickler):
    def __init__(self, f):
        super().__init__(f)
        self.names = allowed()

    def find_class(self, module, name):
        if (module, name) not in self.names:
            raise Refused("the pickle asks for %s.%s, which a lens does not need" % (module, name))
        return self.names[module, name]

    def persistent_load(self, pid):
        if type(pid) is tuple and len(pid) == 5 and pid[0] == "storage" and isinstance(pid[1], Allowed):
            kind, key, numel = pid[1].name.rpartition(".")[2], pid[2], pid[4]
            if kind in STORAGES and type(key) is str and re.fullmatch(r"\w+", key) and whole((numel,)):
                return Storage(kind, key, numel)
        raise Refused("the pickle names a storage in a way that is not known")


def open_lens(z):
    """the folder inside the ZIP and the object of its pickle"""
    found = [n for n in z.namelist() if n == "data.pkl" or n.endswith("/data.pkl")]
    if len(found) != 1:
        raise Refused("not a file of torch.save: %d data.pkl inside" % len(found))
    root = found[0][:-len("data.pkl")]
    if root + "byteorder" in z.namelist() and z.read(root + "byteorder") != b"little":
        raise Refused("saved on a big-endian machine")
    if z.getinfo(found[0]).file_size > PICKLE_LIMIT:
        raise Refused("data.pkl is larger than %d bytes" % PICKLE_LIMIT)
    with z.open(found[0]) as f:
        try:
            return root, Reader(f).load()
        except Refused:
            raise
        except Exception as e:  # a broken or hostile pickle can raise nearly anything
            raise Refused("the pickle cannot be read: %s: %s" % (type(e).__name__, e))


def count_tensors(value, depth=0):
    if depth > 8:
        raise Refused("nested too deep")
    if isinstance(value, Tensor):
        return 1
    inside = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()
    return sum(count_tensors(v, depth + 1) for v in inside)


def layer_of(key):
    if type(key) is int:
        return key if 0 <= key < 1 << 32 else None
    m = LAYER.fullmatch(key) if type(key) is str else None
    return int(m.group(1)) if m else None


def by_keys(d):
    """{layer: matrix} if this dict's tensors are one matrix for each layer, else None"""
    found = {}
    for key, value in d.items():
        if isinstance(value, Tensor) and len(value.shape) == 2:
            layer = layer_of(key)
            if layer is None or layer in found:
                return None
            found[layer] = value
    return found or None


def numbered(matrices, around):
    """layer numbers for a list: the ones the file names beside it, else 0, 1, 2, ..."""
    named = [list(around[k]) for k in NUMBERS if isinstance(around.get(k), (list, tuple)) and whole(around[k])]
    if len(named) > 1:
        raise Refused("two lists of layer numbers")
    ids = named[0] if named else list(range(len(matrices)))
    if len(ids) != len(matrices) or len(set(ids)) != len(ids) or max(ids) >= 1 << 32:
        raise Refused("%d matrices, but the layer numbers are %s" % (len(matrices), ids[:50]))
    return dict(zip(ids, matrices))


def matrices_in(value, around, depth=0):
    """the places in which the matrices were found, each as {layer: matrix}"""
    if isinstance(value, Tensor) and len(value.shape) == 3:  # [layers, d_out, d_in]
        n, step = value.shape[0], value.stride[0]
        return [numbered([Tensor(value.storage, value.offset + i * step, value.shape[1:], value.stride[1:]) for i in range(n)], around)]
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, Tensor) and len(v.shape) == 2 for v in value):
            return [numbered(list(value), around)]
        return []
    if not isinstance(value, dict) or depth > 4:
        return []
    direct = by_keys(value)
    if direct:
        named = [value[k] for k in NUMBERS if isinstance(value.get(k), (list, tuple))]
        if any(sorted(n) != sorted(direct) for n in named if whole(n)):
            raise Refused("the keys of the matrices and the list of layer numbers differ")
        return [direct]
    return [found for key in HOLDERS if key in value for found in matrices_in(value[key], value, depth + 1)]


def find_layers(lens):
    found = matrices_in(lens, {})
    keys = sorted(map(str, lens))[:20] if isinstance(lens, dict) else type(lens).__name__
    if len(found) != 1:
        raise Refused("%s place with one matrix for each layer; at the top: %s" % ("no" if not found else "more than one", keys))
    layers = found[0]
    used = len({(t.storage.key, t.offset) for t in layers.values()})
    stacked = used > 1 and count_tensors(lens) == 1
    if not stacked and count_tensors(lens) != len(layers):
        raise Refused("the file holds tensors besides the %d matrices, which would be lost; at the top: %s" % (len(layers), keys))
    shapes = {t.shape for t in layers.values()}
    if len(shapes) != 1:
        raise Refused("the matrices differ in shape: %s" % sorted(shapes))
    return layers


def matrix(np, z, root, t):
    """one matrix as f32; only its own part of the storage is read"""
    dtype, size = STORAGES[t.storage.kind]
    name = "%sdata/%s" % (root, t.storage.key)
    if name not in z.namelist() or z.getinfo(name).file_size != t.storage.numel * size:
        raise Refused("%s is missing or has the wrong size" % name)
    (rows, cols), (down, across) = t.shape, t.stride
    span = (rows - 1) * down + (cols - 1) * across + 1
    with z.open(name) as f:
        f.seek(t.offset * size)
        raw = f.read(span * size)
    if len(raw) != span * size:
        raise Refused("%s ends too early" % name)
    a = np.lib.stride_tricks.as_strided(np.frombuffer(raw, dtype), t.shape, (down * size, across * size))
    if t.storage.kind == "BFloat16Storage":  # the upper half of an f32
        a = (np.ascontiguousarray(a).astype("<u4") << 16).view("<f4")
    return np.ascontiguousarray(a, dtype="<f4")


def write(np, z, root, layers, out):
    ids = sorted(layers)
    rows, cols = layers[ids[0]].shape
    part = out + ".part"
    try:
        with open(part, "wb") as f:
            f.write(MAGIC + struct.pack("<III%dI" % len(ids), len(ids), rows, cols, *ids))
            for i in ids:
                f.write(matrix(np, z, root, layers[i]).data)
        os.replace(part, out)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return ids, rows, cols


def convert(source, out):
    if not zipfile.is_zipfile(source):
        raise Refused("not a ZIP file: the old format of torch.save is not read")
    with zipfile.ZipFile(source) as z:
        root, lens = open_lens(z)
        layers = find_layers(lens)
        try:
            import numpy as np
        except ImportError:
            raise Refused("converting needs numpy: pip install numpy")
        return write(np, z, root, layers, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", metavar="LENS.pt")
    ap.add_argument("out", metavar="OUT.bin")
    a = ap.parse_args()
    try:
        ids, rows, cols = convert(a.source, a.out)
    except (Refused, OSError, zipfile.BadZipFile) as e:
        sys.exit("jlens_convert: %s" % e)
    print("%s: %d layers (%d to %d), %d x %d" % (a.out, len(ids), ids[0], ids[-1], rows, cols))


if __name__ == "__main__":
    main()
