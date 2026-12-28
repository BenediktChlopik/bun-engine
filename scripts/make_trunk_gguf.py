#!/usr/bin/env python3
"""Split the AitherZeal GGUF for the GPU: write a GGUF that stock llama.cpp can load, with placeholder experts.

usage: make_trunk_gguf.py AitherZeal-35B-v2-PTQ1_0-MoTE.gguf OUT.gguf

Stock llama.cpp does not know the PTQ1_0 type (143) of the routed experts. In OUT they are q1_0 tensors of the same shape:
holes in the file (no disk space) whose first block per expert has a NaN scale, so any code path that reads them instead of
the bun-engine backend produces NaN, not silently wrong text. Everything else is copied byte for byte. The real experts stay
in the original file, which the backend reads (BUN_ENGINE_EXPERTS): keep it.
Metadata: repeated keys (llama.cpp refuses them) keep the first value; prism.hadamard.* / awzeal.ptq1.* are dropped, because
they describe the experts' input transform, which the backend applies itself.
Python 3 standard library only.
"""
import os
import re
import struct
import sys

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STR, ARR = 8, 9
PTQ1_0, Q1_0 = 143, 41
Q1_0_BLOCK, Q1_0_BYTES = 128, 18  # fp16 scale + 128 sign bits
# type -> (block size, bytes per block): the types of the release
TYPES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 6: (32, 22), 12: (256, 144), 14: (256, 210), 30: (1, 2), PTQ1_0: (128, 28)}
EXPERT = re.compile(r"blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")
DROP = ("prism.hadamard.", "awzeal.ptq1.")


class Reader:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise SystemExit("truncated GGUF header")
        return b

    def u32(self):
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self):
        return self.raw(self.u64())

    def value(self, t):
        """raw bytes of a value; also the decoded strings of a string array"""
        if t == STR:
            s = self.string()
            return struct.pack("<Q", len(s)) + s, None
        if t == ARR:
            et, n = self.u32(), self.u64()
            head = struct.pack("<IQ", et, n)
            if et == STR:
                items = [self.string() for _ in range(n)]
                return head + b"".join(struct.pack("<Q", len(s)) + s for s in items), items
            if et not in SIZE:
                raise SystemExit("nested or unknown array type %d" % et)
            return head + self.raw(SIZE[et] * n), None
        if t not in SIZE:
            raise SystemExit("unknown metadata type %d" % t)
        return self.raw(SIZE[t]), None


def nbytes(t, ne):
    if t not in TYPES:
        raise SystemExit("unexpected tensor type %d" % t)
    blk, size = TYPES[t]
    n = 1
    for d in ne:
        n *= d
    return n // blk * size


def copy(src, dst, off_in, off_out, n):
    done = 0
    fast = hasattr(os, "copy_file_range")
    while done < n:
        k = 0
        if fast:  # shares the extents (no extra disk space) on btrfs / xfs
            try:
                k = os.copy_file_range(src.fileno(), dst.fileno(), min(n - done, 1 << 30), off_in + done, off_out + done)
            except OSError:
                fast = False
        if k == 0:
            fast = False
            buf = os.pread(src.fileno(), min(n - done, 1 << 24), off_in + done)
            if not buf:
                raise SystemExit("the model file is truncated")
            view = memoryview(buf)
            while view:
                w = os.pwrite(dst.fileno(), view, off_out + done)
                view, done = view[w:], done + w
        done += k


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    path, out = sys.argv[1:]
    if os.path.exists(out) and os.path.samefile(path, out):
        raise SystemExit("OUT is the input file")
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF" or r.u32() != 3:
            raise SystemExit("not a GGUF v3 file: " + path)
        n_tensors, n_kv = r.u64(), r.u64()
        kvs, seen, align = [], set(), 32
        for _ in range(n_kv):
            key, t = r.string(), r.u32()
            raw, items = r.value(t)
            name = key.decode()
            if name == "general.alignment":
                align = struct.unpack("<I", raw)[0]
            if name in ("prism.hadamard.weight_names", "prism.hadamard.inverse_weight_names"):
                other = [s.decode() for s in items or [] if not EXPERT.search(s.decode())]
                if other:
                    raise SystemExit("not supported: Hadamard-folded tensors other than the experts: " + ", ".join(other[:5]))
            if name in seen or name.startswith(DROP):
                continue
            seen.add(name)
            kvs.append(struct.pack("<Q", len(key)) + key + struct.pack("<I", t) + raw)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            ne = [r.u64() for _ in range(r.u32())]
            t, off = r.u32(), r.u64()
            tensors.append((name, ne, t, off))
        pad = lambda x: (x + align - 1) // align * align
        data_in = pad(f.tell())

        infos, plan, off, experts = [], [], 0, 0
        for name, ne, t, src in tensors:
            is_exp = EXPERT.search(name.decode()) is not None
            if is_exp != (t == PTQ1_0):
                raise SystemExit("%s has type %d: this is not the PTQ1_0 AitherZeal model" % (name.decode(), t))
            n = nbytes(t, ne)
            tt, size = t, n
            if is_exp:
                tt, size, experts = Q1_0, n // 28 * Q1_0_BYTES, experts + 1
            infos.append(struct.pack("<Q", len(name)) + name + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, tt, off))
            plan.append((src, n, off, size, ne[2] if is_exp else 0))
            off = pad(off + size)
        if not experts:
            raise SystemExit("no PTQ1_0 experts in " + path)
        head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + b"".join(infos)
        data_out = pad(len(head))
        tmp = out + ".part"
        with open(tmp, "wb") as g:
            g.truncate(data_out + off)
            os.pwrite(g.fileno(), head, 0)
            for src, n, dst, size, n_exp in plan:
                if n_exp:
                    for e in range(n_exp):
                        os.pwrite(g.fileno(), b"\x00\x7e", data_out + dst + size // n_exp * e)  # fp16 NaN
                else:
                    copy(f, g, data_in + src, data_out + dst, n)
        os.replace(tmp, out)
    st = os.stat(out)
    print("wrote %s: %d tensors (%d placeholder expert tensors), %.2f GiB on disk" % (out, len(tensors), experts, st.st_blocks * 512 / 2**30))


if __name__ == "__main__":
    main()
