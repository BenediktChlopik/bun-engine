#!/usr/bin/env python3
"""A random-weight stand-in for AitherZeal-35B-v2-PTQ1_0-MoTE.gguf: same 882 tensors, shapes, types and hyper-parameters.

It talks nonsense, but every engine must compute the SAME nonsense from it, so it can check the llama.cpp integration end to end
without the 22 GB download. The 13 GiB n-gram table is a hole in the file (zeros). ~10 GB on disk. Needs numpy.
usage: make_synthetic_model.py OUT.gguf [SEED [iq3|iq3mtp]]
With "iq3" it imitates UD-IQ3_XXS instead: IQ3_XXS gate / up and IQ3_S down experts (layer 2: IQ4_XS, which is quantized a second time for the boards).
"iq3mtp" also appends the MTP draft block (blk.40, Q4_K experts), as the UD files carry it; blk.0 .. 39 are the same.
"""
import struct
import sys

import numpy as np

F32, Q4_K, Q5_0, Q6_K, BF16, PTQ1_0 = 0, 12, 6, 14, 30, 143
BLK = {F32: (1, 4), Q4_K: (256, 144), Q5_0: (32, 22), Q6_K: (256, 210), BF16: (1, 2), PTQ1_0: (128, 28), 18: (256, 98), 21: (256, 110), 23: (256, 136)}
IQ3 = len(sys.argv) > 3 and sys.argv[3] in ("iq3", "iq3mtp")
MTP = int(len(sys.argv) > 3 and sys.argv[3] == "iq3mtp")
E, VOCAB, LAYERS = 2048, 248320, 40
FULL = [(i + 1) % 4 == 0 for i in range(LAYERS)] + [True] * MTP  # the MTP block has full attention
U32, I32, FL, BOOL, STR, ARR, U64 = 4, 5, 6, 7, 8, 9, 10


def s(b):
    b = b.encode() if isinstance(b, str) else b
    return struct.pack("<Q", len(b)) + b


def kv(key, t, v):
    h = s(key) + struct.pack("<I", t)
    if t == STR:
        return h + s(v)
    if t == ARR:
        et, vals = v
        body = b"".join(s(x) for x in vals) if et == STR else np.asarray(vals, {U32: "<u4", I32: "<i4", U64: "<u8", BOOL: "u1"}[et]).tobytes()
        return h + struct.pack("<IQ", et, len(vals)) + body
    return h + struct.pack({U32: "<I", FL: "<f", BOOL: "<?"}[t], v)


def metadata():
    P = "qwen4exp."
    heads = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
             10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
    offs = [sum(heads[:i]) for i in range(16)]
    full = FULL
    u = [("block_count", LAYERS + MTP), ("embedding_length", E), ("context_length", 1048576), ("attention.head_count", 16),
         ("attention.head_count_kv", 2), ("attention.key_length", 256), ("attention.value_length", 256), ("rope.dimension_count", 64),
         ("expert_count", 256), ("expert_used_count", 8), ("expert_feed_forward_length", 512), ("expert_shared_feed_forward_length", 512),
         ("feed_forward_length", 512), ("hyper_connection.count", 4), ("hyper_connection.low_rank", 256), ("ssm.conv_kernel", 4),
         ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 32), ("ssm.inner_size", 4096),
         ("full_attention_interval", 4), ("attention.indexer.head_count", 4), ("attention.indexer.key_length", 128),
         ("attention.indexer.top_k", 2048), ("ple.ngram_size", 3), ("ple.heads_per_ngram", 8), ("ple.conv_kernel", 4),
         ("ple.eos_token_id", 248044), ("ple.image_token_id", 248056), ("embedding_length_per_layer_input", 128)]
    k = [kv("general.architecture", STR, "qwen4exp"), kv("general.name", STR, "synthetic")]
    k += [kv(P + a, U32, b) for a, b in u]
    k += [kv(P + "attention.layer_norm_rms_epsilon", FL, 1e-6), kv(P + "rope.freq_base", FL, 1e7),
          kv(P + "rope.dimension_sections", ARR, (I32, [11, 11, 10, 0])), kv(P + "attention.recurrent_layers", ARR, (BOOL, [not f for f in full])),
          kv(P + "attention.compress_ratios", ARR, (U32, [4 if f else 0 for f in full])), kv(P + "ple.layers", ARR, (U32, [1])),
          kv(P + "ple.layer_multipliers", ARR, (U64, [23703573157769, 20109073645365, 8052911324071])),
          kv(P + "ple.head_offsets", ARR, (U64, offs)), kv(P + "ple.head_vocab_sizes", ARR, (U64, heads)),
          kv("prism.hadamard.version", U32, 1), kv("prism.hadamard.block_size", U32, 512), kv("awzeal.ptq1.group_size", U32, 128),
          kv("prism.hadamard.block_size", U32, 512), kv("awzeal.ptq1.group_size", U32, 128),  # the release repeats these keys
          kv("prism.hadamard.weight_names", ARR, (STR, ["blk.%d.ffn_%s_exps.weight" % (i, n) for i in range(LAYERS) for n in ("gate", "up", "down")]))]
    if MTP:
        k.append(kv(P + "nextn_predict_layers", U32, 1))
    if IQ3:
        k = [x for x in k if b"prism." not in x[:40] and b"awzeal." not in x[:40]]
    # GPT-2 byte alphabet, then filler tokens
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    toks, n = [], 0
    for b in range(256):
        if b in keep:
            toks.append(chr(b))
        else:
            toks.append(chr(256 + n))
            n += 1
    toks += ["<f%d>" % i for i in range(256, VOCAB)]
    k += [kv("tokenizer.ggml.model", STR, "gpt2"), kv("tokenizer.ggml.pre", STR, "qwen35"), kv("tokenizer.ggml.tokens", ARR, (STR, toks)),
          kv("tokenizer.ggml.token_type", ARR, (I32, [1] * 248044 + [3] * (VOCAB - 248044))), kv("tokenizer.ggml.merges", ARR, (STR, ["\u0120 \u0120"])),
          kv("tokenizer.ggml.eos_token_id", U32, 248046), kv("tokenizer.ggml.padding_token_id", U32, 248044),
          kv("tokenizer.ggml.add_bos_token", BOOL, False)]
    return k


def tensors():
    t = [("token_embd.weight", Q4_K, [E, VOCAB]), ("per_layer_token_embd.weight", Q5_0, [128, 160003584]), ("output_hc_norm.weight", F32, [8192]),
         ("output_hc_down.weight", BF16, [8192, 256]), ("output_hc_up.weight", BF16, [256, 8192]), ("output.weight", Q6_K, [E, VOCAB])]
    for i in range(LAYERS + MTP):
        b = "blk.%d." % i
        t += [(b + n, ty, ne) for n, ty, ne in [
            ("hc_attn_norm.weight", F32, [8192]), ("hc_attn_up.weight", BF16, [256, 8192]), ("hc_attn_down_inject.weight", BF16, [8192, 260]),
            ("hc_ffn_norm.weight", F32, [8192]), ("hc_ffn_up.weight", BF16, [256, 8192]), ("hc_ffn_down_inject.weight", BF16, [8192, 260]),
            ("ffn_gate_inp.weight", F32, [E, 256]), ("ffn_gate_inp_shexp.weight", F32, [E]), ("ffn_gate_shexp.weight", Q4_K, [E, 512]),
            ("ffn_up_shexp.weight", Q4_K, [E, 512]), ("ffn_down_shexp.weight", Q6_K if i % 2 else Q4_K, [512, E]),
            ("ffn_gate_exps.weight", PTQ1_0, [E, 512, 256]), ("ffn_up_exps.weight", PTQ1_0, [E, 512, 256]), ("ffn_down_exps.weight", PTQ1_0, [512, E, 256])]]
        if not FULL[i]:
            t += [(b + n, ty, ne) for n, ty, ne in [
                ("attn_qkv_gate.weight", Q6_K if i % 3 else Q4_K, [E, 12288]), ("ssm_a", F32, [32]), ("ssm_beta_alpha.weight", BF16, [E, 64]),
                ("ssm_conv1d.weight", F32, [4, 8192]), ("ssm_dt.bias", F32, [32]), ("ssm_norm.weight", F32, [128]), ("ssm_out.weight", Q4_K, [4096, E])]]
        else:
            t += [(b + n, ty, ne) for n, ty, ne in [
                ("attn_q.weight", Q4_K, [E, 8192]), ("attn_k.weight", Q4_K, [E, 512]), ("attn_v.weight", Q6_K, [E, 512]), ("attn_output.weight", Q4_K, [4096, E]),
                ("attn_q_norm.weight", F32, [256]), ("attn_k_norm.weight", F32, [256]), ("indexer.q_proj.weight", BF16, [E, 512]),
                ("indexer.k_proj.weight", BF16, [E, 128]), ("indexer.q_norm.weight", F32, [128]), ("indexer.k_norm.weight", F32, [128])]]
        if i == 1:
            t += [(b + n, ty, ne) for n, ty, ne in [
                ("ple_conv1d.weight", BF16, [4, 8192]), ("ple_key.weight", Q4_K, [E, 8192]), ("ple_value.weight", Q4_K, [E, E]),
                ("ple_norm_conv.weight", F32, [8192]), ("ple_norm_key.weight", F32, [8192]), ("ple_norm_query.weight", F32, [8192])]]
    if IQ3:
        t = [(n, ty if ty != PTQ1_0 else Q4_K if n.startswith("blk.%d." % LAYERS) else 23 if n.startswith("blk.2.") else 21 if "down" in n else 18, ne)
             for n, ty, ne in t]
    if MTP:
        b = "blk.%d.nextn." % LAYERS
        t += [(b + n, ty, ne) for n, ty, ne in [
            ("eh_proj.weight", BF16, [2 * E, E]), ("enorm.weight", F32, [E]), ("hnorm.weight", F32, [8192]), ("hc_head_norm.weight", F32, [8192]),
            ("hc_head_down.weight", BF16, [8192, 256]), ("hc_head_up.weight", BF16, [256, 8192])]]
    return t


def fill(rng, name, ty, ne):
    n = int(np.prod(ne))
    k = ne[0]
    if ty in (F32, BF16):
        if "norm" in name:
            x = 1 + 0.1 * rng.standard_normal(n, "f4")
        elif name.endswith("ssm_a"):
            x = -np.abs(1 + 0.2 * rng.standard_normal(n, "f4"))
        elif "gate_inp.weight" in name:
            x = 3 / np.sqrt(k) * rng.standard_normal(n, "f4")
        else:
            x = 1 / np.sqrt(k) * rng.standard_normal(n, "f4")
        x = x.astype("<f4")
        return x.tobytes() if ty == F32 else (x.view("<u4") >> 16).astype("<u2").tobytes()
    blk, size = BLK[ty]
    nb = n // blk
    b = rng.integers(0, 256, (nb, size), "u1")
    std = 1 / np.sqrt(k)

    def scale(col, v):
        b[:, col:col + 2] = (v * rng.uniform(0.7, 1.3, nb)).astype("<f2").view("u1").reshape(nb, 2)
    if ty == Q4_K:      # d, dmin, scales, quants: w = d * ls * q - dmin * lm
        scale(0, std / 200)
        scale(2, std / 200 * 7.5)
    elif ty == Q6_K:    # ql, qh, scales (int8), d
        scale(208, std / 1300)
    elif ty in (18, 21, 23):  # IQ3_XXS: d/4 (2s+1) grid(4..62), IQ3_S: d (2s+1) grid(1..15), IQ4_XS: d (s-32) (+-127)
        scale(0, std / {18: 160, 21: 160, 23: 1300}[ty])
    else:               # PTQ1_0: 5 (then 4) base-3 digits per byte, stored as ceil(v * 256 / 243)
        b[:, :24] = (rng.integers(0, 243, (nb, 24), "u2") * 256 + 242) // 243
        b[:, 24:26] = (rng.integers(0, 81, (nb, 2), "u2") * 3 * 256 + 242) // 243
        scale(26, std * 1.2)
    return b.tobytes()


def main():
    out, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = np.random.default_rng(seed)
    kvs, ts = metadata(), tensors()
    pad = lambda x: (x + 31) // 32 * 32
    off, infos, plan = 0, [], []
    for name, ty, ne in ts:
        blk, size = BLK[ty]
        infos.append(s(name) + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, ty, off))
        plan.append(off)
        off = pad(off + int(np.prod(ne)) // blk * size)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(ts), len(kvs)) + b"".join(kvs) + b"".join(infos)
    base = pad(len(head))
    with open(out, "wb") as f:
        f.truncate(base + off)
        f.write(head)
        for (name, ty, ne), o in zip(ts, plan):
            if name == "per_layer_token_embd.weight":
                continue
            f.seek(base + o)
            f.write(fill(rng, name, ty, ne))
    print("wrote %s: %d tensors, seed %d" % (out, len(ts), seed))


if __name__ == "__main__":
    main()
