#!/usr/bin/env python3
"""Which expert layers of a Bantam model can the FPGA boards take?

usage: bantam_layers.py [--mtp] MODEL.gguf CARDS [CPU_SHARE]   prints the layer list ("0,1,...") on stdout, a summary on stderr
A layer qualifies when its three expert tensors are IQ3_XXS, IQ3_S or Q4_K (docs/bantam.md); every
expert is split by rows over the boards and, when they are full, the CPU. CPU_SHARE (default 0.5) limits the CPU's part of the weights.
With --mtp the draft head's layer (MTP) goes to the boards first: on the CPU it would eat the speculation gain.
Exit code 3: no layer qualifies. Exit code 4: --mtp, but the file has no MTP layer the boards can take.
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
WORDS = 2**25 - 8  # per board and channel; per expert, 4 gate / up rows take 64 of them and 4 pairs of down rows 32


def cpu_share(layers, cards):  # kquant_experts.cpp: plan_rows, in units of 4 rows (128 per expert)
    words = WORDS // (layers * 256)
    if words >= -(-128 // cards) * 96:
        return 0.0
    gu = dn = 0
    for c in range(cards):  # gate / up rows first: a down row costs the boards 4 x the time of its words
        g = min(128 // cards + (c < 128 % cards), words // 64)
        gu += g
        dn += min((words - g * 64) // 32, 128 - dn)
    return (2 * (128 - gu) + 128 - dn) / 384


def capacity(cards, share):  # layers that fit when the CPU computes at most `share` of the weights (kquant_experts.cpp: layer_capacity)
    return next((n for n in range(41, 0, -1) if cpu_share(n, cards) <= share), 0)  # 40 trunk layers + the MTP layer


def main():
    args = [a for a in sys.argv[1:] if a != "--mtp"]
    mtp = len(args) != len(sys.argv) - 1
    if len(args) not in (2, 3):
        raise SystemExit(__doc__)
    cards, share = int(args[1]), float(args[2]) if len(args) > 2 else 0.5
    if not 0 <= share <= 0.9:
        raise SystemExit("CPU_SHARE must be 0 .. 0.9")
    layers, n_layer = {}, None
    with open(args[0], "rb") as f:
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
    cap = capacity(cards, share)
    draft = []
    if mtp:
        draft = [il for il, p in sorted(layers.items()) if il not in trunk and len(p) == 3 and set(p.values()) <= GOOD]
        if not draft:
            print("  --mtp: this file has no MTP layer with IQ3_XXS / IQ3_S / Q4_K experts", file=sys.stderr)
            raise SystemExit(4)
    take = good[:cap - len(draft)] + draft
    print("  %d of %d layers fit the boards' Q4_K engine, %d board(s) can serve %d (CPU: at most %.0f %% of the weights): %d layers go to the boards%s"
          % (len(good), len(trunk), cards, cap, 100 * share, len(take), ", %d of them the MTP draft layer" % len(draft) if draft else ""), file=sys.stderr)
    print(",".join(map(str, take)))


if __name__ == "__main__":
    main()
