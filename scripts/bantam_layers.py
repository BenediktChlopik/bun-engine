#!/usr/bin/env python3
"""Which expert layers of a Bantam model can the FPGA boards take?

usage: bantam_layers.py MODEL.gguf CARDS     prints the layer list ("0,1,...") on stdout, a summary on stderr
A layer qualifies when its three expert tensors are IQ3_XXS, IQ3_S or Q4_K (docs/bantam.md); the boards hold whole layers.
Exit code 3: no layer qualifies.
"""
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_trunk_gguf import Reader  # noqa: E402

NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_0?", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 41: "Q1_0"}
NAMES[13] = "Q5_K"
GOOD = {12, 18, 21}
SLOTS = (2**25 - 8) // 12288  # experts per board


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    cards = int(sys.argv[2])
    layers, n_layer = {}, None
    with open(sys.argv[1], "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF" or r.u32() != 3:
            raise SystemExit("not a GGUF v3 file")
        n_tensors, n_kv = r.u64(), r.u64()
        nextn = 0
        for _ in range(n_kv):
            key, t = r.string().decode(), r.u32()
            raw, _ = r.value(t)
            if key.endswith(".block_count"):
                n_layer = int.from_bytes(raw, "little")
            elif key.endswith(".nextn_predict_layers"):
                nextn = int.from_bytes(raw, "little")
        for _ in range(n_tensors):
            name = r.string().decode()
            ne = [r.u64() for _ in range(r.u32())]
            t = r.u32()
            r.u64()
            m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
            if m:
                ok = ne == ([512, 2048, 256] if m[2] == "down" else [2048, 512, 256])
                layers.setdefault(int(m[1]), {})[m[2]] = t if ok else -1
    trunk = {il: p for il, p in layers.items() if n_layer is None or il < n_layer - nextn}  # without the MTP block
    kinds = {}
    for il, p in sorted(trunk.items()):
        kinds.setdefault(tuple(NAMES.get(p.get(k, -1), "type %d" % p.get(k, -1)) for k in ("gate", "up", "down")), []).append(il)
    for k, v in kinds.items():
        print("  gate %s, up %s, down %s: %d layers (%s)" % (*k, len(v), ",".join(map(str, v))), file=sys.stderr)
    good = [il for il, p in sorted(trunk.items()) if len(p) == 3 and set(p.values()) <= GOOD]
    if not good:
        print("  no layer has only IQ3_XXS / IQ3_S / Q4_K experts: the boards cannot help with this file", file=sys.stderr)
        raise SystemExit(3)
    cap = SLOTS // -(-256 // cards)
    take = good[:cap]
    print("  %d of %d layers fit the boards' Q4_K engine, %d board(s) hold %d: %d layers go to the boards" % (len(good), len(trunk), cards, cap, len(take)), file=sys.stderr)
    print(",".join(map(str, take)))


if __name__ == "__main__":
    main()
