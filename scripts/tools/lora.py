#!/usr/bin/env python3
"""bin/bun-engine lora ...      a LoRA adapter for Qwen4: data, training, serving (docs/lora.md)

lora prepare DATA.jsonl... --out DIR [--val 0.1]     check chat data and split it into train and validation
lora train DIR --base MODEL [options]                train the adapter (scripts/tools/lora_train.py; needs torch, peft, trl)
lora convert ADAPTER --base MODEL [--out FILE]       adapter -> GGUF (llama.cpp's converter; same Python as for training).
                                                     ADAPTER: a PEFT folder, or a .safetensors file with rank and alpha in it
lora check ADAPTER.gguf [--model FILE]               does every tensor of the adapter exist in the model file?
lora fit ADAPTER.gguf [--model FILE] [--out FILE]    for llama-server: join the pairs of weights that the model holds as one
lora merge ADAPTER.gguf --name NAME [--model FILE]   for Strata: a copy of the model files with the adapter worked in
lora on | off | status [--url URL]                   llama-server: switch the loaded adapter (--scale X for "on")
lora compare TASKS.jsonl [--url URL] [--with URL2]   the same tasks without and with the adapter: answers, speed, passes
lora compare TASKS.jsonl --one --json base.json      only what the server at --url says; later, with the other model running:
lora compare TASKS.jsonl --against base.json         (Strata on a 12 GB card: two models do not fit at once)

DATA: one chat per line, {"messages": [...], "tools": [...], "id": "..."}; "tools" and "id" are optional.
Do not train on text that a model wrote whose terms forbid it (Claude's among them).
TASKS: one per line, {"prompt": "..."} or {"messages": [...]}, optionally "expect": a regular expression the answer must contain.
"""
import argparse
import array
import concurrent.futures
import ctypes
import glob
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from make_trunk_gguf import Reader  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LLAMA = os.environ.get("LORA_LLAMA") or ROOT + "/runs/llama.cpp"  # "bin/bun-engine llama build"
NAME = r"[a-z0-9]+(-[a-z0-9]+)*"  # also the label of a custom build in Strata
F32, F16, BF16 = 0, 1, 30
# llama.cpp writes two weights of a Qwen4 model that read the same input as one, [a | b] with a's rows first (conversion/qwen.py,
# _SHARED_INPUT_MERGES), but its LoRA converter keeps an adapter's two apart, and llama.cpp refuses an adapter tensor that the
# model does not have. {one weight: (a, b)}
PAIRS = {"attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha"),
         "hc_attn_down_inject": ("hc_attn_down", "hc_attn_inject"), "hc_ffn_down_inject": ("hc_ffn_down", "hc_ffn_inject")}
MARK = "bun_engine.lora"  # the key that names the adapter a merged file holds


def say(*a):
    print(*a, flush=True)


def die(text):
    raise SystemExit("lora: " + text)


# ---- data

def chat(obj, where):
    """the line as a clean chat: {"messages": [...], "tools": [...]?}; tool arguments become objects, as chat templates want them"""
    bad = lambda text: die("%s: %s" % (where, text))
    if not isinstance(obj, dict) or not isinstance(obj.get("messages"), list) or not obj["messages"]:
        bad('no "messages"')
    out, open_calls, assistants = [], 0, 0
    for m in obj["messages"]:
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ("system", "user", "assistant", "tool"):
            bad("role %r" % role)
        content = m.get("content")
        if content is not None and not isinstance(content, str):
            bad("content of a %s message is not text" % role)
        clean = {"role": role, "content": content or ""}
        if m.get("reasoning_content"):
            clean["reasoning_content"] = str(m["reasoning_content"])
        calls = m.get("tool_calls")
        if calls and role != "assistant":
            bad("tool_calls on a %s message" % role)
        if calls:
            clean["tool_calls"] = []
            for c in calls:
                f = c.get("function") if isinstance(c, dict) else None
                args = f.get("arguments", {}) if isinstance(f, dict) else None
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except ValueError:
                        bad("tool arguments are not JSON")
                if not isinstance(f, dict) or not f.get("name") or not isinstance(args, dict):
                    bad('a tool call needs "function" with "name" and an object as "arguments"')
                clean["tool_calls"].append({"type": "function", "function": {"name": f["name"], "arguments": args}})
        if role == "tool":
            if not open_calls:
                bad("a tool result without a call before it")
            open_calls -= 1
            if m.get("name"):
                clean["name"] = m["name"]
        else:
            open_calls = len(calls or [])
        if role == "assistant":
            if not clean["content"] and not calls and not clean.get("reasoning_content"):
                bad("an empty assistant message")
            assistants += 1
        out.append(clean)
    if not assistants:
        bad("no assistant message, so nothing to learn")
    tools = obj.get("tools")
    if tools is not None and not isinstance(tools, list):
        bad('"tools" is not a list')
    return dict({"messages": out}, **({"tools": tools} if tools else {}))


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def split(chats, share):
    """(train, validation): chats with the same id or the same first request never end up on both sides"""
    parent = {}

    def find(k):
        while parent.setdefault(k, k) != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    keys = []
    for i, c in enumerate(chats):
        mine = ["line:%d" % i]
        if c.get("id") is not None:
            mine.append("id:%s" % c["id"])
        first = next((m["content"] for m in c["messages"] if m["role"] == "user"), None)
        if first:
            mine.append("first:" + digest(first))
        for k in mine[1:]:
            parent[find(k)] = find(mine[0])
        keys.append(mine[0])
    groups = {}
    for c, k in zip(chats, keys):
        groups.setdefault(find(k), []).append(c)
    # by a hash of the content: the same data gives the same split, in any order of the files
    order = sorted(groups.values(), key=lambda g: min(digest(c["messages"]) for c in g))
    n = 0 if share <= 0 or len(order) < 2 else min(len(order) - 1, max(1, round(share * len(order))))
    return [c for g in order[n:] for c in g], [c for g in order[:n] for c in g]


def prepare(a):
    chats, seen, twice = [], set(), 0
    for path in a.data:
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                where = "%s line %d" % (path, n)
                try:
                    obj = json.loads(line)
                except ValueError:
                    die(where + ": not JSON")
                c = chat(obj, where)
                key = digest(c)
                if key in seen:
                    twice += 1
                    continue
                seen.add(key)
                if obj.get("id") is not None:
                    c["id"] = str(obj["id"])
                chats.append(c)
    if not chats:
        die("no chats in " + ", ".join(a.data))
    train, val = split(chats, a.val)
    os.makedirs(a.out, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with open("%s/%s.jsonl" % (a.out, name), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in part))
    turns = lambda part: sum(m["role"] == "assistant" for c in part for m in c["messages"])
    say("train   : %d chats, %d answers\nval     : %d chats, %d answers%s" % (len(train), turns(train), len(val), turns(val), "\nleft out: %d exact copies" % twice if twice else ""))


# ---- GGUF

def header(path):
    """({key: value}, {tensor: (shape as ggml counts, type, place in the file)}); arrays are skipped"""
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF" or r.u32() != 3:
            die("not a GGUF v3 file: " + path)
        n_tensors, n_kv = r.u64(), r.u64()
        kv, found = {}, []
        for _ in range(n_kv):
            key, t = r.string().decode(), r.u32()
            raw, _ = r.value(t)
            if t == 8:
                kv[key] = raw[8:].decode(errors="replace")
            elif t in (6, 12):
                kv[key] = struct.unpack("<f" if t == 6 else "<d", raw)[0]
            elif t != 9:
                kv[key] = int.from_bytes(raw, "little")
        for _ in range(n_tensors):
            name = r.string().decode()
            shape = [r.u64() for _ in range(r.u32())]
            while len(shape) > 2 and shape[-1] == 1:  # llama-quantize writes a matrix as [n, m, 1, 1]
                shape.pop()
            found.append((name, shape, r.u32(), r.u64()))
        align = kv.get("general.alignment", 32)
        start = (f.tell() + align - 1) // align * align
    return kv, {name: (shape, kind, start + offset) for name, shape, kind, offset in found}


def shards(first):
    """all files of a split model, the first one first"""
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", first)
    found = ["%s-%05d-of-%s.gguf" % (m[1], i, m[2]) for i in range(1, int(m[2]) + 1)] if m else [first]
    for p in found:
        if not os.path.isfile(p):
            die("model file not found: " + p)
    return found


def default_model():
    quant = os.environ.get("QUANT_NAME", "UD-IQ3_XXS")
    folder = (os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth") + "/" + quant
    found = sorted(glob.glob(folder + "/*-00001-of-*.gguf"))
    return found[0] if found else die("no %s model in %s: bin/bun-engine download %s, or give --model FILE" % (quant, folder, quant))


def match(adapter, model):
    """(adapter header, adapter tensors, {model tensor: file}, {model tensor: (shape, type, place)}); stops if they do not fit"""
    kv, lora = header(adapter)
    if kv.get("adapter.type") != "lora":
        die(adapter + " is not a LoRA adapter")
    files, tensors, arch = {}, {}, None
    for path in shards(model):
        mkv, found = header(path)
        arch = arch or mkv.get("general.architecture")
        for name, t in found.items():
            files[name], tensors[name] = path, t
    if kv.get("general.architecture") != arch:
        die("the adapter is for %s, the model is %s" % (kv.get("general.architecture"), arch))
    targets = sorted({n[:-len(".lora_a")] for n in lora if n.endswith(".lora_a")})
    problems = []
    for name in targets:
        if name not in tensors:
            problems.append(name + ": not in the model file")
            continue
        base, b = tensors[name][0], lora.get(name + ".lora_b")
        a = lora[name + ".lora_a"]
        if b is None or name.startswith("token_embd") or len(base) not in (2, 3) or a[0][0] != base[0] or b[0][1] != base[1] or a[0][1] != b[0][0] or a[0][2:] != base[2:] or b[0][2:] != base[2:]:
            problems.append("%s: shape %s does not fit the adapter" % (name, base))
    if not targets or problems:
        die("the adapter does not fit %s:\n  %s" % (model, "\n  ".join(problems[:12] or ["it has no tensors"])))
    return kv, lora, {n: files[n] for n in targets}, {n: tensors[n] for n in targets}


# ---- pairs of weights

def floats(kind, raw):
    """the numbers of an adapter's tensor (F32, F16 or BF16, as adapters come) as 32-bit floats"""
    if kind == F32:
        return array.array("f", raw)
    if kind == BF16:
        return array.array("f", array.array("I", (x << 16 for x in array.array("H", raw))).tobytes())
    if kind == F16:
        return array.array("f", struct.unpack("<%de" % (len(raw) // 2), raw))
    die("an adapter tensor of type %d cannot be joined" % kind)


def write_gguf(out, keys_of, tensors):
    """a GGUF file with the keys of the file `keys_of` and these tensors: [(name, shape as ggml counts, type, bytes)]"""
    with open(keys_of, "rb") as f:
        r = Reader(f)
        magic = r.raw(8)
        r.u64()
        n_kv = r.u64()
        start = f.tell()
        for _ in range(n_kv):
            r.string()
            r.value(r.u32())
        end = f.tell()
        f.seek(start)
        keys = f.read(end - start)
    align = header(keys_of)[0].get("general.alignment", 32)
    infos, place = b"", 0
    for name, shape, kind, raw in tensors:
        infos += struct.pack("<Q", len(name.encode())) + name.encode() + struct.pack("<I%dQIQ" % len(shape), len(shape), *shape, kind, place)
        place += len(raw) + -len(raw) % align
    head = magic + struct.pack("<QQ", len(tensors), n_kv) + keys + infos
    with open(out, "wb") as f:
        f.write(head + bytes(-len(head) % align))
        for *_, raw in tensors:
            f.write(raw + bytes(-len(raw) % align))


def join(adapter, model, out):
    """writes `out`, the adapter with the halves of the pairs joined that the model (its {name: (shape, type, place)}) holds as
    one weight: the same change to the same numbers. Returns how many pairs; 0: the adapter needs no joining, nothing written"""
    kv, lora = header(adapter)
    pairs = {}  # {the model's weight: [the adapter's name for its first half or None, for its second or None]}
    for name in (n[:-len(".lora_a")] for n in lora if n.endswith(".lora_a")):
        m = re.fullmatch(r"(blk\.\d+\.)(\w+)(\.weight)", name)
        if m and name not in model:
            for pair, halves in PAIRS.items():
                if m[2] in halves and m[1] + pair + m[3] in model:
                    pairs.setdefault(m[1] + pair + m[3], [None, None])[halves.index(m[2])] = name
    if not pairs:
        return 0
    alpha = kv.get("adapter.lora.alpha", 0)
    with open(adapter, "rb") as f:
        def raw(name):
            shape, kind, place = lora[name]
            f.seek(place)
            return f.read(math.prod(shape) * {F32: 4, F16: 2, BF16: 2}.get(kind, 0))

        new, taken = [], set()
        for joined, halves in sorted(pairs.items()):
            n_in, rows = model[joined][0][:2]
            found = []  # (A, B, rank, rows) of the first and the second half, None where the adapter leaves one alone
            for name in halves:
                if name is None:
                    found.append(None)
                    continue
                if name + ".lora_b" not in lora:
                    die("%s has no lora_b" % name)
                a_shape, b_shape = lora[name + ".lora_a"][0], lora[name + ".lora_b"][0]
                if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != n_in or a_shape[1] != b_shape[0]:
                    die("%s does not fit %s of the model" % (name, joined))
                found.append(tuple(floats(lora[name + s][1], raw(name + s)) for s in (".lora_a", ".lora_b")) + (a_shape[1], b_shape[1]))
                taken |= {name + ".lora_a", name + ".lora_b"}
            total = sum(x[2] for x in found if x)
            have = [x[3] for x in found if x]
            if not (sum(have) == rows if len(have) == 2 else have[0] < rows):
                die("%s has %d rows, the adapter's halves %s" % (joined, rows, " + ".join(map(str, have))))
            # [B1 0; 0 B2] [A1; A2] = [B1 A1; B2 A2]. llama.cpp scales by alpha / rank, here the joined rank: each A makes up for that
            down, up, before = array.array("f"), bytearray(), 0
            for x in found:
                if x is None:  # the half that the adapter leaves alone: rows of zeros
                    up += bytes(4 * total * (rows - have[0]))
                    continue
                a, b, rank, n = x
                down.extend(v * (total / rank if alpha else 1.0) for v in a)
                b = b.tobytes()
                for i in range(n):
                    up += bytes(4 * before) + b[4 * rank * i:4 * rank * (i + 1)] + bytes(4 * (total - before - rank))
                before += rank
            new += [(joined + ".lora_a", (n_in, total), F32, down.tobytes()), (joined + ".lora_b", (total, rows), F32, bytes(up))]
        kept = [(name, shape, kind, raw(name)) for name, (shape, kind, _) in lora.items() if name not in taken]
    write_gguf(out, adapter, kept + new)
    return len(pairs)


def model_tensors(model):
    """{name: (shape, type, place)} of all files of a model"""
    out = {}
    for path in shards(model):
        out.update(header(path)[1])
    return out


def joined(adapter, model, tmp):
    """(the adapter to use with `model`: `adapter` itself, or a copy in `tmp` with pairs joined; how many pairs)"""
    n = join(adapter, model_tensors(model), tmp + "/joined.gguf")
    return (tmp + "/joined.gguf" if n else adapter), n


def check(a):
    model = a.model or default_model()
    with tempfile.TemporaryDirectory() as tmp:
        adapter, pairs = joined(a.adapter, model, tmp)
        kv, lora, files, tensors = match(adapter, model)
    kinds = {}
    for name, (shape, kind, _) in tensors.items():
        kinds[kind] = kinds.get(kind, 0) + 1
    ranks = sorted({lora[name + ".lora_a"][0][1] for name in tensors})
    say("fits    : %d tensors of %s, rank %s, alpha %g\ntypes   : %s" % (len(tensors), model, "/".join(map(str, ranks)), kv.get("adapter.lora.alpha", 0),
                                                                    ", ".join("%d x type %d" % (n, k) for k, n in sorted(kinds.items()))))
    if pairs:
        say("pairs   : %d weights of the model hold two that the adapter changes one by one. \"lora merge\" joins them by itself;\n"
            "          llama-server needs the joined file: bin/bun-engine lora fit %s" % (pairs, a.adapter))


def fit(a):
    model = a.model or default_model()
    out = a.out or re.sub(r"\.gguf$", "", a.adapter) + "-fit.gguf"
    if os.path.realpath(out) == os.path.realpath(a.adapter):
        die("--out is the adapter itself")
    n = join(a.adapter, model_tensors(model), out)
    match(out if n else a.adapter, model)
    say("joined  : %d pairs, the file for llama-server: %s" % (n, out) if n else "nothing to join: %s can be used as it is" % a.adapter)


# ---- merge

class TypeTraits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64), ("type_size", ctypes.c_size_t),
                ("is_quantized", ctypes.c_bool), ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)),
                ("from_float_ref", ctypes.c_void_p)]


class Ggml:
    """llama.cpp's own code for its weight types, from its libggml-base"""

    def __init__(self, path=None):
        here = [path] if path else [os.environ.get("GGML_BASE_LIB"), LLAMA + "/build/bin/libggml-base.so"]
        found = next((p for p in here if p and os.path.isfile(p)), None) or die("libggml-base.so not found: bin/bun-engine llama build, or --lib FILE")
        self.lib = lib = ctypes.CDLL(found)
        lib.ggml_get_type_traits.restype = ctypes.POINTER(TypeTraits)
        lib.ggml_row_size.restype = lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
        lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def traits(self, kind):
        t = self.lib.ggml_get_type_traits(kind).contents
        # a library of another version may order the struct differently: the name is the check
        if not t.type_name or not re.fullmatch(rb"[A-Za-z0-9_]+", t.type_name) or t.blck_size not in (1, 32, 128, 256) or not t.to_float:
            die("this libggml-base does not look like the pinned llama.cpp (weight type %d)" % kind)
        return t


def row_bytes(g, kind, n):
    return n * {F32: 4, F16: 2, BF16: 2}[kind] if kind in (F32, F16, BF16) else g.lib.ggml_row_size(kind, n)


def decode(np, g, kind, raw, rows, n):
    """(rows, n) float32 of a matrix stored as `raw`"""
    if kind == F32:
        return np.frombuffer(raw, np.float32).reshape(rows, n)
    if kind == F16:
        return np.frombuffer(raw, np.float16).astype(np.float32).reshape(rows, n)
    if kind == BF16:
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rows, n)
    out = np.empty((rows, n), np.float32)
    g.traits(kind).to_float(ctypes.cast(ctypes.c_char_p(raw), ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), rows * n)
    return out


def encode(np, g, kind, values, pool):
    rows, n = values.shape
    if kind == F32:
        return values.astype(np.float32).tobytes()
    if kind == F16:
        return values.astype(np.float16).tobytes()
    if kind == BF16:
        bits = values.astype(np.float32).view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16).tobytes()  # to the nearest, ties to even
    values = np.ascontiguousarray(values, np.float32)
    out = ctypes.create_string_buffer(rows * row_bytes(g, kind, n))
    step = max(1, rows // 32)
    one = lambda r: g.lib.ggml_quantize_chunk(kind, values.ctypes.data_as(ctypes.c_void_p), out, r * n, min(step, rows - r), n, None)
    one(0)  # the first call builds the type's tables: alone
    list(pool.map(one, range(step, rows, step)))
    return out.raw


def copy_marked(path, to, mark):
    """a copy of a GGUF file with one more key, MARK, in front of the others; returns how far the tensor data moved.
    Strata takes a model file for unchanged if its size and its first and last MiB are (terminal/strata_control/prepared_files.py),
    and would go on with what it prepared from the file before: the key is inside the first MiB, and names the adapter"""
    kv, tensors = header(path)
    if MARK in kv:
        die("%s already has an adapter in it: merge into the files as downloaded" % path)
    align = kv.get("general.alignment", 32)
    with open(path, "rb") as f, open(to, "wb") as out:
        r = Reader(f)
        head = r.raw(16)  # magic, version, number of tensors
        n_kv = r.u64()
        for _ in range(n_kv):
            r.string()
            r.value(r.u32())
        for _ in range(len(tensors)):
            r.string()
            r.raw(8 * r.u32() + 12)
        end = f.tell()
        old = (end + align - 1) // align * align
        f.seek(24)
        key = struct.pack("<Q", len(MARK)) + MARK.encode() + struct.pack("<IQ", 8, len(mark)) + mark.encode()
        data = head + struct.pack("<Q", n_kv + 1) + key + f.read(end - 24)
        new = (len(data) + align - 1) // align * align
        out.write(data + bytes(new - len(data)))
        f.seek(old)
        shutil.copyfileobj(f, out, 1 << 24)
    return new - old


def add_adapter(np, g, adapter, lora, alpha, src, dst, name, shape, kind, place, moved, pool, sums):
    """dst[name] = src[name] + B A, in the same weight type; sums: what of the change is in the file afterwards"""
    if kind not in (F32, F16, BF16):
        g.traits(kind)
        if g.lib.ggml_quantize_requires_imatrix(kind):
            die("%s has a type that needs an importance matrix to be written; train the adapter without this module" % name)
    n_in, n_out = shape[0], shape[1]
    experts = shape[2] if len(shape) == 3 else 1
    a_shape, a_kind, a_place = lora[name + ".lora_a"]
    b_shape, b_kind, b_place = lora[name + ".lora_b"]
    rank = a_shape[1]
    size = row_bytes(g, kind, n_in) * n_out
    with open(adapter, "rb") as f:
        for e in range(experts):
            f.seek(a_place + e * row_bytes(g, a_kind, n_in) * rank)
            down = decode(np, g, a_kind, f.read(row_bytes(g, a_kind, n_in) * rank), rank, n_in)
            f.seek(b_place + e * row_bytes(g, b_kind, rank) * n_out)
            up = decode(np, g, b_kind, f.read(row_bytes(g, b_kind, rank) * n_out), n_out, rank)
            delta = (up @ down) * np.float32(alpha / rank if alpha else 1.0)
            src.seek(place + e * size)
            old = decode(np, g, kind, src.read(size), n_out, n_in)
            new = old + delta
            raw = encode(np, g, kind, new, pool)
            if len(raw) != size:
                die("%s: %d bytes instead of %d" % (name, len(raw), size))
            dst.seek(place + moved + e * size)
            dst.write(raw)
            got = decode(np, g, kind, raw, n_out, n_in)
            d = delta.astype(np.float64).ravel()
            sums[0] += float(np.dot((got - old).astype(np.float64).ravel(), d))
            sums[1] += float(np.dot(d, d))
            sums[2] += float(np.square((got - new).astype(np.float64)).sum())


def merge(a):
    try:
        import numpy as np
    except ImportError:
        die("merge needs numpy: pip install numpy")
    if not re.fullmatch(NAME, a.name) or len(a.name) > 40:
        die("--name: up to 40 of a-z, 0-9 and single dashes")
    model = os.path.abspath(a.model or default_model())
    with tempfile.TemporaryDirectory() as tmp:
        adapter, pairs = joined(a.adapter, model, tmp)
        if pairs:
            say("pairs   : %d joined, as the model holds them" % pairs)
        merge_into(a, np, model, adapter)


def merge_into(a, np, model, adapter):
    """the model's files with `adapter` (a.adapter, or a joined copy of it) added"""
    kv, lora, files, tensors = match(adapter, model)
    g = Ggml(a.lib)
    quant = os.path.basename(os.path.dirname(model))
    out = os.path.abspath(a.out or "%s/models/lora/%s/%s" % (ROOT, a.name, quant))
    if os.path.realpath(out) == os.path.realpath(os.path.dirname(model)):
        die("--out is the folder of the model itself")
    with open(a.adapter, "rb") as f:
        mark = "%s %s" % (a.name, hashlib.sha256(f.read()).hexdigest())
    os.makedirs(out, exist_ok=True)
    change = sorted(set(files.values()))
    need = sum(os.path.getsize(p) for p in change)
    if shutil.disk_usage(out).free < need + 10**8:
        die("%.0f GB of disk needed in %s" % (need / 1e9 + 0.1, out))
    sums, t0 = [0.0, 0.0, 0.0], time.time()
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        for path in shards(model):
            to = out + "/" + os.path.basename(path)
            if os.path.lexists(to):
                os.remove(to)
            if path not in change:  # unchanged files (the n-gram table): a link, not a second copy
                os.symlink(path, to)
                continue
            say("copying : %s (%.1f GB)" % (os.path.basename(path), os.path.getsize(path) / 1e9))
            moved = copy_marked(path, to + ".part", mark)
            names = [n for n in tensors if files[n] == path]
            with open(path, "rb") as src, open(to + ".part", "r+b") as dst:
                for i, name in enumerate(names, 1):
                    shape, kind, place = tensors[name]
                    add_adapter(np, g, adapter, lora, kv.get("adapter.lora.alpha", 0), src, dst, name, shape, kind, place, moved, pool, sums)
                    if i % 20 == 0 or i == len(names):
                        say("merged  : %d of %d tensors, %.0f s" % (i, len(names), time.time() - t0))
            os.replace(to + ".part", to)
    kept = sums[0] / sums[1] if sums[1] else 0.0
    noise = (sums[2] / sums[1]) ** 0.5 if sums[1] else 0.0
    say("result  : %d %% of the adapter's change is in the file; rounding to the weight types adds %.2f times its size as noise" % (round(100 * kept), noise))
    if kept < 0.8 or noise > 0.5:
        say("warning : the weight types are too coarse for much of this adapter. Compare the answers (lora compare) before you rely on the merged file")
    say("files   : %s\nStrata  : Q4_MODELS=%s bin/bun-engine strata setup --label %s         (again after every merge)\n          bin/bun-engine strata run --label %s         (without --label: the model as it was)"
        % (out, os.path.dirname(out), a.name, a.name))


# ---- convert, train

# llama.cpp's LoRA converter stops at an assert for a Qwen base without an MTP head and has no switch to leave the head out,
# as its model converter has (--no-mtp). An adapter never touches the head
CONVERT = """import os, runpy, sys
tool = sys.argv.pop(1)
sys.argv[0] = tool
root = os.path.dirname(tool)
sys.path[:0] = [root] + ([] if "NO_LOCAL_GGUF" in os.environ else [root + "/gguf-py"])
try:
    from conversion.base import ModelBase
    ModelBase.no_mtp = True
except ImportError:
    pass
runpy.run_path(tool, run_name="__main__")
"""


def safetensors_head(path):
    """({tensor: {"dtype", "shape", "data_offsets"}}, metadata, where the tensor data starts)"""
    with open(path, "rb") as f:
        raw = f.read(8)
        n = struct.unpack("<Q", raw)[0] if len(raw) == 8 else 0
        if not 0 < n < 1 << 26:
            die("not a safetensors file: " + path)
        try:
            head = json.loads(f.read(n))
        except ValueError:
            die("not a safetensors file: " + path)
    return head, head.pop("__metadata__", None) or {}, 8 + n


def peft_folder(path, config, base, tmp):
    """a PEFT folder `tmp` for llama.cpp's converter from a file whose tensors are named "model....lora_A" without
    "base_model.model." and ".weight" (the ready-made DeepSeek adapter of issue 2 comes so). The numbers are copied as they are"""
    head, meta, start = safetensors_head(path)
    names = {}
    for key, value in head.items():
        if not re.search(r"\.lora_[AB](\.weight)?$", key):
            die("%s: %s is not a LoRA tensor" % (path, key))
        key += "" if key.endswith(".weight") else ".weight"
        names[key if key.startswith("base_model.") else "base_model.model." + key] = value
    try:
        rank, alpha = int(config.get("r") or meta["rank"]), float(config.get("lora_alpha") or meta["alpha"])
    except (KeyError, ValueError):
        die("%s does not say its rank and alpha: make a PEFT folder with adapter_config.json" % path)
    text = json.dumps(names).encode()
    text += b" " * (-len(text) % 8)
    os.makedirs(tmp)
    with open(path, "rb") as f, open(tmp + "/adapter_model.safetensors", "wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        f.seek(start)  # the places in the header count from here
        shutil.copyfileobj(f, out, 1 << 24)
    with open(tmp + "/adapter_config.json", "w") as f:
        json.dump({"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "base_model_name_or_path": base}, f)
    say("format  : tensor names without \".weight\", read as PEFT with rank %d, alpha %g" % (rank, alpha))
    return tmp


def convert(a):
    tool = (a.llama or LLAMA) + "/convert_lora_to_gguf.py"
    if not os.path.isfile(tool):
        die("%s not found: bin/bun-engine llama build, or --llama DIR (a llama.cpp checkout)" % tool)
    src = a.adapter_dir.rstrip("/")
    single = os.path.isfile(src) and src.endswith(".safetensors")
    if not single and not os.path.isfile(src + "/adapter_config.json"):
        die(src + " has no adapter_config.json: not a PEFT adapter (for a single .safetensors file, name the file)")
    out = a.out or (src[:-len(".safetensors")] if single else src) + ".gguf"
    where = ["--base", a.base] if os.path.isdir(a.base) else ["--base-model-id", a.base]
    weights = src if single else src + "/adapter_model.safetensors"
    with tempfile.TemporaryDirectory() as tmp:
        if os.path.isfile(weights) and any(re.search(r"\.lora_[AB]$", k) for k in safetensors_head(weights)[0]):
            config = {}
            if not single:
                with open(src + "/adapter_config.json") as f:
                    config = json.load(f)
            name = os.path.basename(out)  # the converter names the adapter after its folder
            src = peft_folder(weights, config, a.base, tmp + "/" + (name[:-len(".gguf")] if name.endswith(".gguf") else name))
        elif single:
            die(src + " is in PEFT's format: give its folder, with adapter_config.json")
        if subprocess.run([sys.executable, "-c", CONVERT, tool, src, *where, "--outfile", out, "--outtype", "f32"]).returncode:
            die("the converter stopped, see above (it needs torch and transformers: run it where you trained)")
    say("adapter : " + out)


# ---- a running server

def http(url, body=None, timeout=30):
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        die("%s says %d %s" % (url, e.code, e.read()[:200].decode(errors="replace")))
    except OSError as e:
        die("no server at %s (%s)" % (url, e))


def adapters(url):
    """[{"id", "path", "scale"}] of a llama-server"""
    req = urllib.request.Request(url + "/lora-adapters")
    try:
        found = json.load(urllib.request.urlopen(req, timeout=30))
    except urllib.error.HTTPError:
        return []
    except (OSError, ValueError) as e:
        die("no server at %s (%s)" % (url, e))
    return found if isinstance(found, list) else []


NONE = "this server has no adapter loaded. Start it with: ... -- --lora-scaled adapter.gguf:0 (Strata: see docs/lora.md)"


def switch(a):
    url = a.url.rstrip("/")
    found = adapters(url) or die(NONE)
    if a.what != "status":
        scale = 0.0 if a.what == "off" else a.scale
        http(url + "/lora-adapters", [{"id": x["id"], "scale": scale} for x in found]).read()
        found = adapters(url)
    for x in found:
        say("adapter : %s, %s (scale %g)" % (x.get("path"), "on" if x.get("scale") else "off", x.get("scale", 0)))


def ask(url, model, messages, tokens, lora, tools=None):
    """answer (the text and the tool calls, without the thinking), thinking, seconds until it begins, tok/s"""
    body = {"model": model, "messages": messages, "max_tokens": tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False}
    if tools:
        body["tools"] = tools
    if lora is not None:
        body["lora"] = lora
    t0, first, last, pieces, text, thought, calls, usage = time.time(), None, None, 0, [], [], {}, {}
    for line in http(url + "/v1/chat/completions", body, timeout=7200):
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        r = json.loads(line[5:])
        usage = r.get("usage") or usage
        for c in r.get("choices") or []:
            d = c.get("delta") or {}
            thought.append(d.get("reasoning_content") or "")
            text.append(d.get("content") or "")
            for x in d.get("tool_calls") or []:  # a call comes in pieces: the name first, then the arguments bit by bit
                call = calls.setdefault(x.get("index", 0), ["", ""])
                f = x.get("function") or {}
                call[0] += f.get("name") or ""
                call[1] += f.get("arguments") or ""
            if d.get("reasoning_content") or d.get("content") or d.get("tool_calls"):
                last = time.time()
                first, pieces = first or last, pieces + 1

    def shown(name, arguments):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError:
            pass  # cut off in the middle: as it came
        return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)

    n = usage.get("completion_tokens") or pieces
    return {"answer": "".join(text) + "".join("\n" + shown(*calls[i]) for i in sorted(calls)), "thinking": "".join(thought),
            "first_s": (first or time.time()) - t0, "tok_s": (n - 1) / (last - first) if last and last > first else None, "tokens": n}


def gpu_mib():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return [int(x) for x in r.stdout.split()] if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def compare(a):
    tasks = []
    with open(a.tasks, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                t = json.loads(line)
                t.setdefault("messages", [{"role": "user", "content": t.get("prompt") or die("%s line %d: no prompt" % (a.tasks, n))}])
                tasks.append(t)
    url = a.url.rstrip("/")
    sides, old = [(url, None), (a.second.rstrip("/") if a.second else url, None)], None
    if a.one:
        sides = sides[:1]
    elif a.against:
        with open(a.against, encoding="utf-8") as f:
            old = {str(r["id"]): r for r in json.load(f)["tasks"]}
        lost = [str(t.get("id", i)) for i, t in enumerate(tasks, 1) if str(t.get("id", i)) not in old]
        if lost:
            die("%s has no answers for the tasks %s" % (a.against, ", ".join(lost[:8])))
        sides = sides[:1]
    elif not a.second:  # one llama-server: the adapter is chosen per request
        found = adapters(url) or die(NONE + "; or compare two servers with --with, or two runs with --one and --against")
        sides = [(url, [{"id": x["id"], "scale": s} for x in found]) for s in (0.0, a.scale)]
    names = ["this run"] if a.one else ["without", "with"]
    models = {}
    for u, _ in sides:
        try:
            models[u] = json.load(urllib.request.urlopen(u + "/v1/models", timeout=30))["data"][0]["id"]
        except (OSError, ValueError, LookupError):
            models[u] = "default"
    keys = ["base"] if a.one else ["base", "adapter"]
    out = {"url": url, "with": a.second, "tasks": []}
    totals = [[0, [], []] for _ in keys]  # passed, speeds, seconds to the first piece
    say("%-20s " % "task" + " ".join("%28s" % n for n in names))
    for i, t in enumerate(tasks):
        row, cells = {"id": t.get("id", i + 1), "expect": t.get("expect")}, []
        for side, key in enumerate(keys):
            if old and key == "base":
                r = dict(old[str(row["id"])]["base"])
            else:
                u, lora = sides[0 if old else side]
                r = ask(u, models[u], t["messages"], a.tokens, lora, t.get("tools"))
                r["vram_mib"] = gpu_mib()
            r["passed"] = None if not t.get("expect") else bool(re.search(t["expect"], r["answer"]))
            row[key] = r
            totals[side][0] += bool(r["passed"])
            totals[side][1] += [r["tok_s"]] if r["tok_s"] else []
            totals[side][2].append(r["first_s"])
            cells.append("%s %6.1f tok/s %5.1f s" % ({True: "pass", False: "FAIL", None: "    "}[r["passed"]], r["tok_s"] or 0, r["first_s"]))
        if not a.one:
            row["same"] = row["base"]["answer"] == row["adapter"]["answer"]
        out["tasks"].append(row)
        say("%-20s " % str(row["id"])[:20] + " ".join("%28s" % c for c in cells))
    checked = sum(1 for t in tasks if t.get("expect"))
    for name, key, (passed, speeds, first) in zip(names, keys, totals):
        used = [sum(r[key]["vram_mib"]) for r in out["tasks"] if r[key].get("vram_mib")]  # all cards together, by nvidia-smi
        say("%-8s: %d of %d checks passed, %.1f tok/s, %.2f s to the first piece%s" % (name, passed, checked, sum(speeds) / len(speeds) if speeds else 0, sum(first) / len(first),
                                                                                  ", up to %d MiB of GPU memory in use" % max(used) if used else ""))
    if not a.one:
        say("answers : %d of %d the same" % (sum(r["same"] for r in out["tasks"]), len(tasks)))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)


def main(argv):
    if argv[:1] == ["train"]:
        train = os.path.dirname(os.path.abspath(__file__)) + "/lora_train.py"
        os.execv(sys.executable, [sys.executable, train] + argv[1:])
    ap = argparse.ArgumentParser(prog="bin/bun-engine lora", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("data", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--val", type=float, default=0.1)
    p = sub.add_parser("convert")
    p.add_argument("adapter_dir")
    p.add_argument("--base", required=True)
    p.add_argument("--out")
    p.add_argument("--llama")
    for name in ("check", "merge", "fit"):
        p = sub.add_parser(name)
        p.add_argument("adapter")
        p.add_argument("--model")
        if name != "check":
            p.add_argument("--out")
        if name == "merge":
            p.add_argument("--name", required=True)
            p.add_argument("--lib")
    for name in ("on", "off", "status"):
        p = sub.add_parser(name)
        p.add_argument("--url", default="http://127.0.0.1:8080")
        p.add_argument("--scale", type=float, default=1.0)
    p = sub.add_parser("compare")
    p.add_argument("tasks")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--with", dest="second", metavar="URL2")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--json")
    p.add_argument("--one", action="store_true")
    p.add_argument("--against", metavar="FILE")
    a = ap.parse_args(argv)
    if a.what == "compare" and sum(map(bool, (a.second, a.one, a.against))) > 1:
        ap.error("--with, --one and --against exclude each other")
    if a.what == "compare" and a.one and not a.json:
        ap.error("--one needs --json FILE to keep the answers")
    {"prepare": prepare, "convert": convert, "check": check, "fit": fit, "merge": merge, "on": switch, "off": switch, "status": switch, "compare": compare}[a.what](a)


if __name__ == "__main__":
    main(sys.argv[1:])
