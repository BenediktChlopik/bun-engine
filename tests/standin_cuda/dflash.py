"""A DFlash2 draft model for the stand-in's models, in llama.cpp's file format: dflash.py OUT.gguf [--hole]
Without --hole: tiny and random, for tiny.gguf of model.py. It guesses nothing right, so every draft is checked and thrown away.
--hole: the shapes of RadixArk/Qwen4-35B-A3B-Dflash2 in 8 bits as an empty file, to see what it leaves of a card. The shapes are worked out from what
is published of it (395 million parameters, 5 layers, 16 and 2 heads, 5120 bytes of window a token, selector 256/16, layers 19 to 35 of the
target); the width of its feed-forward part, 6144, is what remains of the parameters."""
import struct
import sys

import numpy as np

out, hole = sys.argv[1], "--hole" in sys.argv
E, V, HEADS, KV, HD, FF, LAYERS, TAPS, WINDOW, RANK = (2048, 248320, 16, 2, 128, 6144, 5, [19, 23, 27, 31, 35], 2048, 256) if hole else (512, 4096, 4, 2, 64, 256, 2, [3, 5, 7], 64, 32)
K, GROUP, U32, F32, STR, ARR = 2, 16, 4, 6, 8, 9
F32_T, Q8_0 = 0, 8
text = lambda s: struct.pack("<Q", len(s)) + s.encode()
u32 = lambda k, v: text(k) + struct.pack("<II", U32, v)
f32 = lambda k, v: text(k) + struct.pack("<If", F32, v)
meta = [text("general.architecture") + struct.pack("<I", STR) + text("dflash"), u32("general.alignment", 32), u32("dflash.block_count", LAYERS), u32("dflash.block_size", 8),
        u32("dflash.embedding_length", E), u32("dflash.feed_forward_length", FF), u32("dflash.attention.head_count", HEADS), u32("dflash.attention.head_count_kv", KV),
        u32("dflash.attention.key_length", HD), f32("dflash.attention.layer_norm_rms_epsilon", 1e-6), f32("dflash.rope.freq_base", 1e7), u32("dflash.attention.sliding_window", WINDOW),
        u32("dflash.conv_kernel_size", K), u32("dflash.conv_group_size", GROUP), u32("dflash.selector_rank", RANK), u32("dflash.selector_top_k", 16),
        u32("tokenizer.ggml.mask_token_id", V - 1), text("dflash.target_layers") + struct.pack("<IIQ%dI" % len(TAPS), ARR, U32, len(TAPS), *TAPS),
        text("dflash.attention.sliding_window_pattern") + struct.pack("<IIQ%dI" % LAYERS, ARR, U32, LAYERS, *[1] * LAYERS)]
tensors = [("fc.weight", Q8_0, [len(TAPS) * E, E]), ("enc.output_norm.weight", F32_T, [E]), ("output_norm.weight", F32_T, [E]), ("selector_hidden.weight", Q8_0, [E, RANK]),
           ("selector_predecessor.weight", Q8_0, [RANK, V]), ("selector_successor.weight", Q8_0, [RANK, V])]
for i in range(LAYERS):
    q, kv = HEADS * HD, KV * HD
    tensors += [("blk.%d.%s" % (i, n), ty, ne) for n, ty, ne in (
        ("attn_conv_base", F32_T, [E, K, 2]), ("attn_conv_proj.weight", Q8_0, [E, 2 * K * E // GROUP]), ("ffn_conv_base", F32_T, [E, K, 2]),
        ("ffn_conv_proj.weight", Q8_0, [E, 2 * K * E // GROUP]), ("attn_norm.weight", F32_T, [E]), ("ffn_norm.weight", F32_T, [E]), ("attn_q_norm.weight", F32_T, [HD]),
        ("attn_k_norm.weight", F32_T, [HD]), ("attn_q.weight", Q8_0, [E, q]), ("attn_k.weight", Q8_0, [E, kv]), ("attn_v.weight", Q8_0, [E, kv]), ("attn_output.weight", Q8_0, [q, E]),
        ("ffn_gate.weight", Q8_0, [E, FF]), ("ffn_up.weight", Q8_0, [E, FF]), ("ffn_down.weight", Q8_0, [FF, E]))]
rng, at, head, places = np.random.default_rng(3), 0, b"", []
for name, ty, ne in tensors:
    n = int(np.prod(ne))
    size = 4 * n if ty == F32_T else n // 32 * 34
    head += text(name) + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, ty, at)
    places.append((ty, n, at))
    at = (at + size + 31) // 32 * 32
with open(out, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta) + head)
    start = (f.tell() + 31) // 32 * 32
    f.truncate(start + at)
    for ty, n, place in places if not hole else ():
        f.seek(start + place)
        if ty == F32_T:
            f.write((1 + 0.1 * rng.standard_normal(n)).astype("<f4").tobytes())
        else:
            b = np.zeros(n // 32, [("scale", "<f2"), ("q", "i1", 32)])
            b["scale"], b["q"] = 0.0006, rng.integers(-127, 128, (n // 32, 32))
            f.write(b.tobytes())
print("%s: %.0f MB, %.0f million parameters" % (out, (start + at) / 1e6, sum(int(np.prod(ne)) for _, _, ne in tensors) / 1e6))
