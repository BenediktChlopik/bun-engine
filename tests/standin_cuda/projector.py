"""A tiny random image reader (mmproj GGUF, the kind of Qwen4's) for the stand-in's tiny model, and pictures for it.
projector.py OUT.gguf WIDTH: WIDTH is the embedding length of the model. Its big matrices are Q8_0, as in the file of "download vision"."""
import struct
import sys
import zlib

import numpy as np

EMBD, HEADS, FF, LAYERS, PATCH, SIDE = 64, 4, 128, 2, 16, 48
U32, F32_KV, BOOL, STR, ARR = 4, 6, 7, 8, 9
F32, Q8_0 = 0, 8


def text(s):
    return struct.pack("<Q", len(s.encode())) + s.encode()


def kv(key, kind, value):
    out = text(key) + struct.pack("<I", kind)
    if kind == STR:
        return out + text(value)
    if kind == ARR:
        return out + struct.pack("<IQ", F32_KV, len(value)) + struct.pack("<%df" % len(value), *value)
    return out + struct.pack({U32: "<I", F32_KV: "<f", BOOL: "<?"}[kind], value)


def q8_0(a):
    a = a.reshape(-1, 32)
    d = np.abs(a).max(axis=1, keepdims=True) / 127
    q = np.round(a / np.where(d == 0, 1, d)).astype("i1")
    return np.concatenate([d.astype("<f2").view("u1").reshape(-1, 2), q.view("u1")], axis=1).tobytes()


def write(path, width):
    rng, merged = np.random.default_rng(11), 4 * EMBD
    r = lambda *shape: rng.standard_normal(shape, dtype="<f4")
    t = [("v.patch_embd.weight", F32, [PATCH, PATCH, 3, EMBD], r(EMBD, 3 * PATCH * PATCH) * 0.05), ("v.patch_embd.weight.1", F32, [PATCH, PATCH, 3, EMBD], r(EMBD, 3 * PATCH * PATCH) * 0.05),
         ("v.patch_embd.bias", F32, [EMBD], r(EMBD) * 0.1), ("v.position_embd.weight", F32, [EMBD, SIDE * SIDE], r(SIDE * SIDE, EMBD) * 0.5),
         ("v.post_ln.weight", F32, [EMBD], np.ones(EMBD, "<f4")), ("v.post_ln.bias", F32, [EMBD], np.zeros(EMBD, "<f4")),
         ("mm.0.weight", Q8_0, [merged, merged], r(merged, merged) / merged**0.5), ("mm.0.bias", F32, [merged], np.zeros(merged, "<f4")),
         ("mm.2.weight", Q8_0, [merged, width], r(width, merged) / merged**0.5), ("mm.2.bias", F32, [width], np.zeros(width, "<f4"))]
    for i in range(LAYERS):
        b = "v.blk.%d." % i
        for n in ("ln1", "ln2"):
            t += [(b + n + ".weight", F32, [EMBD], np.ones(EMBD, "<f4")), (b + n + ".bias", F32, [EMBD], np.zeros(EMBD, "<f4"))]
        for n, a, c in (("attn_qkv", EMBD, 3 * EMBD), ("attn_out", EMBD, EMBD), ("ffn_up", EMBD, FF), ("ffn_down", FF, EMBD)):
            t += [(b + n + ".weight", Q8_0, [a, c], r(c, a) / a**0.5), (b + n + ".bias", F32, [c], r(c) * 0.02)]
    meta = [kv("general.architecture", STR, "clip"), kv("general.type", STR, "mmproj"), kv("clip.projector_type", STR, "qwen3vl_merger"),
            kv("clip.has_vision_encoder", BOOL, True), kv("clip.use_gelu", BOOL, True), kv("clip.vision.attention.layer_norm_epsilon", F32_KV, 1e-6),
            kv("clip.vision.image_mean", ARR, [0.5] * 3), kv("clip.vision.image_std", ARR, [0.5] * 3)]
    meta += [kv("clip.vision." + k, U32, v) for k, v in (("embedding_length", EMBD), ("attention.head_count", HEADS), ("block_count", LAYERS), ("feed_forward_length", FF),
                                                         ("image_size", 768), ("patch_size", PATCH), ("spatial_merge_size", 2), ("projection_dim", width))]
    head, body = b"", b""
    for name, kind, shape, a in t:
        data = q8_0(a) if kind == Q8_0 else a.astype("<f4").tobytes()
        head += text(name) + struct.pack("<I", len(shape)) + struct.pack("<%dQ" % len(shape), *shape) + struct.pack("<IQ", kind, len(body))
        body += data + b"\0" * (-len(data) % 32)
    start = b"GGUF" + struct.pack("<IQQ", 3, len(t), len(meta)) + b"".join(meta) + head
    with open(path, "wb") as f:
        f.write(start + b"\0" * (-len(start) % 32) + body)


def png(width, height, seed):
    """a picture of coloured squares, as a file"""
    squares = np.random.default_rng(seed).integers(0, 256, (height // 16 + 1, width // 16 + 1, 3), dtype="u1")
    rows = np.repeat(np.repeat(squares, 16, axis=0), 16, axis=1)[:height, :width]
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(b"".join(b"\0" + r.tobytes() for r in rows))) + part(b"IEND", b"")


if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]))
