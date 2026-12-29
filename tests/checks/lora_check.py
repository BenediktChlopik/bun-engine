#!/usr/bin/env python3
"""scripts/tools/lora.py and lora_train.py without a GPU and without Qwen4

  lora_check.py                 data preparation, fit check, merge and switching, on small made-up files and a stand-in server
  lora_check.py --llama DIR     also, with a built llama.cpp (llama-server, llama-quantize) and torch, transformers, peft, trl:
                                train on a tiny random Qwen4 MoE, convert, load, switch, merge; llama.cpp must say what Transformers says
"""
import json
import os
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import lora as L  # noqa: E402

OK = True


def check(name, good, detail=""):
    global OK
    OK = OK and bool(good)
    print("[%s] %s%s" % ("PASS" if good else "FAIL", name, "" if good else "\n" + str(detail)), flush=True)


def run(*args, env=None, timeout=3600):
    return subprocess.run([sys.executable, ROOT + "/scripts/tools/lora.py", *args], capture_output=True, text=True, env=dict(os.environ, **(env or {})), timeout=timeout)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))


def write_gguf(path, kv, tensors):
    """kv: {key: str | int | float}; tensors: [(name, shape as ggml counts, type, bytes)]"""
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    pairs = b""
    for k, v in kv.items():
        pairs += text(k) + (struct.pack("<I", 8) + text(v) if isinstance(v, str) else struct.pack("<If", 6, v) if isinstance(v, float) else struct.pack("<II", 4, v))
    infos, data = b"", b""
    for name, shape, kind, raw in tensors:
        infos += text(name) + struct.pack("<I%dQIQ" % len(shape), len(shape), *shape, kind, len(data))
        data += raw + bytes(-len(raw) % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + pairs + infos
    with open(path, "wb") as f:
        f.write(head + bytes(-len(head) % 32) + data)


def read_tensor(path, name):
    _, tensors = L.header(path)
    shape, kind, place = tensors[name]
    return shape, kind, place


# ---- data

CALL = {"type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'}}
TOOLS = [{"type": "function", "function": {"name": "add", "description": "adds two numbers",
                                           "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}}]


def sums(n):
    """n small chats with a tool call each"""
    out = []
    for i in range(n):
        a, b = i + 2, 2 * i + 1
        call = {"type": "function", "function": {"name": "add", "arguments": json.dumps({"a": a, "b": b})}}
        out.append({"id": "sum-%d" % i, "tools": TOOLS, "messages": [
            {"role": "user", "content": "What is %d plus %d?" % (a, b)}, {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "name": "add", "content": str(a + b)}, {"role": "assistant", "content": "%d plus %d is %d." % (a, b, a + b)}]})
    return out


def data_checks(d):
    chats = sums(10)
    chats += [dict(chats[0]), {"messages": [{"role": "user", "content": "What is 4 plus 3?"}, {"role": "assistant", "content": "Seven."}]}]
    open(d + "/in.jsonl", "w").write("".join(json.dumps(c) + "\n" for c in chats))
    r = run("prepare", d + "/in.jsonl", "--out", d + "/data", "--val", "0.3")
    parts = {p: [json.loads(x) for x in open("%s/data/%s.jsonl" % (d, p))] for p in ("train", "val")} if r.returncode == 0 else {}
    first = lambda part: {c["messages"][0]["content"] for c in parts.get(part, [])}
    check("prepare: copies once, both parts, nothing on both sides", r.returncode == 0 and len(parts["train"]) + len(parts["val"]) == 11 and parts["val"] and parts["train"]
          and not first("train") & first("val") and "1 exact copies" in r.stdout, r.stdout + r.stderr)
    args = [t["function"]["arguments"] for part in parts.values() for c in part for m in c["messages"] for t in m.get("tool_calls", [])]
    check("prepare: tool calls kept, arguments as objects", len(args) == 10 and all(isinstance(x, dict) and set(x) == {"a", "b"} for x in args), args[:3])
    again = run("prepare", d + "/in.jsonl", "--out", d + "/data2", "--val", "0.3")
    check("prepare: the same data, the same split", again.returncode == 0 and open(d + "/data/val.jsonl").read() == open(d + "/data2/val.jsonl").read(), again.stderr)
    for name, bad, word in (("a tool result without a call", {"messages": [{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}, {"role": "assistant", "content": "z"}]}, "without a call"),
                            ("no answer to learn", {"messages": [{"role": "user", "content": "x"}]}, "nothing to learn"),
                            ("an unknown role", {"messages": [{"role": "bot", "content": "x"}]}, "role"),
                            ("arguments that are not JSON", {"messages": [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "a", "arguments": "{"}}]}]}, "not JSON")):
        open(d + "/bad.jsonl", "w").write(json.dumps(bad) + "\n")
        r = run("prepare", d + "/bad.jsonl", "--out", d + "/bad")
        check("prepare refuses " + name, r.returncode != 0 and word in r.stderr and "line 1" in r.stderr, r.stdout + r.stderr)


# ---- the two weights that llama.cpp writes as one

def pair_checks(d, np, rnd, adapter):
    def matrix(path, name):
        shape, _, place = L.header(path)[1][name]
        with open(path, "rb") as f:
            f.seek(place)
            return np.frombuffer(f.read(shape[0] * shape[1] * 4), np.float32).reshape(shape[1], shape[0])

    write_gguf(d + "/paired.gguf", {"general.architecture": "qwen4exp"}, [("blk.0.attn_qkv_gate.weight", (8, 6), 0, rnd(6, 8).tobytes()),
                                                                        ("blk.0.ssm_beta_alpha.weight", (8, 4), 0, rnd(4, 8).tobytes())])
    # both halves of the first pair, at different ranks; of the second one only the second half (alpha)
    q, g, al = (rnd(2, 8), rnd(4, 2)), (rnd(3, 8), rnd(2, 3)), (rnd(2, 8), rnd(2, 2))
    adapter(d + "/halves.gguf", {"blk.0.attn_qkv.weight": q, "blk.0.attn_gate.weight": g, "blk.0.ssm_alpha.weight": al}, arch="qwen4exp")
    want = {"blk.0.attn_qkv_gate.weight": np.concatenate([2.0 * q[1] @ q[0], 4.0 / 3 * g[1] @ g[0]]),  # alpha 4 / each half's rank
            "blk.0.ssm_beta_alpha.weight": np.concatenate([np.zeros((2, 8), np.float32), 2.0 * al[1] @ al[0]])}

    r = run("check", d + "/halves.gguf", "--model", d + "/paired.gguf")
    check("check: an adapter on the halves of pairs fits, and says what llama-server needs", r.returncode == 0 and "2 tensors" in r.stdout
          and "rank 2/5" in r.stdout and "pairs   : 2" in r.stdout and "lora fit" in r.stdout, r.stdout + r.stderr)
    r = run("fit", d + "/halves.gguf", "--model", d + "/paired.gguf")
    good = r.returncode == 0 and os.path.isfile(d + "/halves-fit.gguf")
    if good:
        fitted = d + "/halves-fit.gguf"
        kv, found = L.header(fitted)
        got = {n: kv["adapter.lora.alpha"] / len(matrix(fitted, n + ".lora_a")) * matrix(fitted, n + ".lora_b") @ matrix(fitted, n + ".lora_a") for n in want}
        good = (len(found) == 4 and kv["general.architecture"] == "qwen4exp" and kv["adapter.type"] == "lora"
                and all(np.abs(got[n] - want[n]).max() < 1e-6 for n in want))
    check("fit: the joined adapter changes the same numbers by the same amount", good, r.stdout + r.stderr)
    lib = next((p for p in (os.environ.get("GGML_BASE_LIB"), L.LLAMA + "/build/bin/libggml-base.so") if p and os.path.isfile(p)), None)
    if lib:
        r = run("merge", d + "/halves.gguf", "--name", "halves", "--model", d + "/paired.gguf", "--out", d + "/mp", "--lib", lib)
        good = r.returncode == 0 and "2 joined" in r.stdout and all(
            np.abs(matrix(d + "/mp/paired.gguf", n) - matrix(d + "/paired.gguf", n) - want[n]).max() < 1e-6 for n in want)
        check("merge joins the pairs by itself", good, r.stdout + r.stderr)
    adapter(d + "/toolong.gguf", {"blk.0.attn_qkv.weight": q, "blk.0.attn_gate.weight": (rnd(2, 8), rnd(3, 2))}, arch="qwen4exp")
    r = run("fit", d + "/toolong.gguf", "--model", d + "/paired.gguf")
    check("fit refuses halves that do not add up to the model's rows", r.returncode != 0 and "rows" in r.stderr, r.stdout + r.stderr)
    r = run("fit", d + "/ad.gguf", "--model", d + "/model.gguf")
    check("fit leaves an adapter without pairs as it is", r.returncode == 0 and "nothing to join" in r.stdout and not os.path.exists(d + "/ad-fit.gguf"), r.stdout + r.stderr)


def format_checks(d):
    """the file format of the ready-made DeepSeek adapter (issue 2), made by hand: names without ".weight", rank and alpha inside"""
    names = ("model.layers.0.linear_attn.in_proj_z.lora_A", "model.layers.0.linear_attn.in_proj_z.lora_B")
    blobs, head, end = [bytes(range(64)), bytes(range(64, 96))], {"__metadata__": {"format": "pilot_lora_v1", "rank": "2", "alpha": "4"}}, 0
    for name, shape, blob in zip(names, ([2, 16], [8, 2]), blobs):
        head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [end, end + len(blob)]}
        end += len(blob)
    text = json.dumps(head).encode()
    open(d + "/bare.safetensors", "wb").write(struct.pack("<Q", len(text)) + text + b"".join(blobs))
    L.peft_folder(d + "/bare.safetensors", {}, "Qwen/Qwen4-35B-A3B", d + "/as-peft")
    got, meta, start = L.safetensors_head(d + "/as-peft/adapter_model.safetensors")
    raw = open(d + "/as-peft/adapter_model.safetensors", "rb").read()[start:]
    config = json.load(open(d + "/as-peft/adapter_config.json"))
    check("convert: the DeepSeek adapter's format becomes a PEFT folder with the same numbers", sorted(got) == sorted("base_model.model." + n + ".weight" for n in names)
          and all(raw[slice(*got["base_model.model." + n + ".weight"]["data_offsets"])] == b for n, b in zip(names, blobs)) and not meta
          and (config["peft_type"], config["r"], config["lora_alpha"]) == ("LORA", 2, 4.0), (got, config))
    open(d + "/convert_lora_to_gguf.py", "w").write("")  # stands for llama.cpp's converter, which must not be started
    r = run("convert", d + "/as-peft/adapter_model.safetensors", "--base", "x", "--llama", d)
    check("convert: a single file in PEFT's format is sent back to its folder", r.returncode != 0 and "give its folder" in r.stderr, r.stdout + r.stderr)


# ---- fit check and merge on made-up files

def merge_checks(d):
    try:
        import numpy as np
    except ImportError:
        print("[SKIP] check and merge on made-up files: no numpy")
        return
    rng = np.random.default_rng(1)
    rnd = lambda *shape: (rng.standard_normal(shape) * 0.05).astype(np.float32)
    base_q, base_e, other = rnd(4, 8), rnd(3, 4, 8), rnd(8)
    lora = {"blk.0.attn_q.weight": (rnd(2, 8), rnd(4, 2)), "blk.0.ffn_gate_exps.weight": (rnd(3, 2, 8), rnd(3, 4, 2))}
    write_gguf(d + "/model.gguf", {"general.architecture": "qwen3moe"}, [("token_embd.weight", (8, 5), 0, rnd(5, 8).tobytes()), ("blk.0.attn_q.weight", (8, 4, 1, 1), 0, base_q.tobytes()),
                                                                        ("blk.0.ffn_gate_exps.weight", (8, 4, 3), 1, base_e.astype(np.float16).tobytes()), ("blk.0.attn_norm.weight", (8,), 0, other.tobytes())])

    def adapter(path, tensors, arch="qwen3moe", alpha=4.0):
        out = []
        for name, (a, b) in tensors.items():
            out.append((name + ".lora_a", tuple(reversed(a.shape)), 0, a.tobytes()))
            out.append((name + ".lora_b", tuple(reversed(b.shape)), 0, b.tobytes()))
        write_gguf(path, {"general.architecture": arch, "general.type": "adapter", "adapter.type": "lora", "adapter.lora.alpha": alpha}, out)

    adapter(d + "/ad.gguf", lora)
    r = run("check", d + "/ad.gguf", "--model", d + "/model.gguf")
    check("check: the adapter fits", r.returncode == 0 and "2 tensors" in r.stdout and "rank 2, alpha 4" in r.stdout, r.stdout + r.stderr)
    adapter(d + "/other.gguf", lora, arch="llama")
    r = run("check", d + "/other.gguf", "--model", d + "/model.gguf")
    check("check refuses another architecture", r.returncode != 0 and "for llama" in r.stderr, r.stderr)
    adapter(d + "/shape.gguf", {"blk.0.attn_q.weight": (rnd(2, 6), rnd(4, 2))})
    r = run("check", d + "/shape.gguf", "--model", d + "/model.gguf")
    check("check refuses another shape", r.returncode != 0 and "does not fit" in r.stderr, r.stderr)
    pair_checks(d, np, rnd, adapter)

    lib = next((p for p in (os.environ.get("GGML_BASE_LIB"), L.LLAMA + "/build/bin/libggml-base.so") if p and os.path.isfile(p)), None)
    if not lib:
        print("[SKIP] merge: no libggml-base.so (give --llama DIR)")
        return
    r = run("merge", d + "/ad.gguf", "--name", "made-up", "--model", d + "/model.gguf", "--out", d + "/merged", "--lib", lib)
    good = r.returncode == 0
    if good:
        out = d + "/merged/model.gguf"
        with open(out, "rb") as f:
            def tensor(name, dtype, shape):
                f.seek(L.header(out)[1][name][2])
                return np.frombuffer(f.read(int(np.prod(shape)) * np.dtype(dtype).itemsize), dtype).reshape(shape)
            a, b = lora["blk.0.attn_q.weight"]
            want_q = base_q + 2.0 * (b @ a)
            a, b = lora["blk.0.ffn_gate_exps.weight"]
            want_e = base_e.astype(np.float16).astype(np.float32) + 2.0 * (b @ a)
            good = (np.abs(tensor("blk.0.attn_q.weight", np.float32, (4, 8)) - want_q).max() < 1e-6
                    and np.abs(tensor("blk.0.ffn_gate_exps.weight", np.float16, (3, 4, 8)) - want_e).max() < 2e-3
                    and np.array_equal(tensor("blk.0.attn_norm.weight", np.float32, (8,)), other))
    check("merge: base + alpha/rank * B A, each expert its own, the rest as it was", good, r.stdout + r.stderr)
    if os.path.isfile(d + "/merged/model.gguf"):
        def identity(path):  # as Strata tells whether a model file changed: size, first and last MiB
            raw = open(path, "rb").read()
            return len(raw), raw[:1 << 20], raw[-(1 << 20):]

        first = identity(d + "/merged/model.gguf")
        adapter(d + "/second.gguf", {k: (v[0] * 2, v[1]) for k, v in lora.items()})
        r2 = run("merge", d + "/second.gguf", "--name", "made-up", "--model", d + "/model.gguf", "--out", d + "/merged", "--lib", lib)
        kv = L.header(d + "/merged/model.gguf")[0]
        check("merge: the file says which adapter it holds, so that Strata prepares it again", r2.returncode == 0 and first != identity(d + "/merged/model.gguf")
              and kv.get(L.MARK, "").startswith("made-up ") and kv["general.architecture"] == "qwen3moe", (r2.stdout, r2.stderr, kv))
        r3 = run("merge", d + "/ad.gguf", "--name", "twice", "--model", d + "/merged/model.gguf", "--out", d + "/twice", "--lib", lib)
        check("merge refuses a file that already has an adapter in it", r3.returncode != 0 and "already has an adapter" in r3.stderr, r3.stdout + r3.stderr)
    check("merge says how to start it", "setup --label made-up" in r.stdout and "%" in r.stdout, r.stdout)

    g = L.Ggml(lib)
    w = rnd(8, 256)
    errors = {}
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for name, kind in (("IQ3_XXS", 18), ("Q4_0", 2), ("Q4_K", 12), ("Q8_0", 8), ("BF16", 30), ("F16", 1)):
            raw = L.encode(np, g, kind, w, pool)
            back = L.decode(np, g, kind, raw, 8, 256)
            errors[name] = float(np.linalg.norm(back - w) / np.linalg.norm(w))
        check("llama.cpp's weight types: written and read back", all(e < 0.35 for e in errors.values()) and errors["Q8_0"] < 0.02 and errors["BF16"] < 0.01, errors)

        experts = rnd(3, 4, 256)
        raw = b"".join(L.encode(np, g, 18, x, pool) for x in experts)
    write_gguf(d + "/q.gguf", {"general.architecture": "qwen3moe"}, [("blk.0.ffn_up_exps.weight", (256, 4, 3), 18, raw)])
    a, b = rnd(3, 2, 256) * 3, rnd(3, 4, 2) * 3
    adapter(d + "/adq.gguf", {"blk.0.ffn_up_exps.weight": (a, b)}, alpha=2.0)
    r = run("merge", d + "/adq.gguf", "--name", "q", "--model", d + "/q.gguf", "--out", d + "/mq", "--lib", lib)
    data = lambda path: os.path.getsize(path) - read_tensor(path, "blk.0.ffn_up_exps.weight")[2]  # the one tensor's bytes
    good = r.returncode == 0 and data(d + "/mq/q.gguf") == data(d + "/q.gguf")
    if good:
        shape, kind, place = read_tensor(d + "/mq/q.gguf", "blk.0.ffn_up_exps.weight")
        with open(d + "/mq/q.gguf", "rb") as f:
            f.seek(place)
            got = np.stack([L.decode(np, g, 18, f.read(L.row_bytes(g, 18, 256) * 4), 4, 256) for _ in range(3)])
        old = np.stack([L.decode(np, g, 18, raw[e * len(raw) // 3:(e + 1) * len(raw) // 3], 4, 256) for e in range(3)])
        delta = b @ a
        good = np.linalg.norm(got - (old + delta)) < 0.5 * np.linalg.norm(delta)
    check("merge into IQ3_XXS experts: same tensor size, most of the change arrives", good, r.stdout + r.stderr)


# ---- the tasks for comparing

GOOD = {  # an answer that does each task, and one that does not
    "palindrome": ("def is_palindrome(s):\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]", "def is_palindrome(s):\n    return s == s[::-1]"),
    "merge-intervals": ("def merge_intervals(iv):\n    out = []\n    for a, b in sorted(iv):\n        if out and a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out",
                        "def merge_intervals(iv):\n    return iv"),
    "count-bits": ("int count_bits(uint64_t x) {\n    int n = 0;\n    while (x) { x &= x - 1; ++n; }\n    return n;\n}", "int count_bits(uint64_t x) { return std::popcount(x); }"),
    "second-salary": ("SELECT MAX(salary) FROM employees WHERE salary < (SELECT MAX(salary) FROM employees);", "SELECT salary FROM employees ORDER BY salary DESC LIMIT 1 OFFSET 1;"),
    "off-by-one": ("def total(xs):\n    return sum(xs)", "for i in range(len(xs) - 1):\n    s += xs[i]"),
    "mutable-default": ("def add(x, acc=None):\n    if acc is None:\n        acc = []\n    acc.append(x)\n    return acc", "def add(x, acc=[]):\n    acc.append(x)\n    return acc"),
    "key-error": ("for user in users:\n    print(user.get('name', 'unknown'))", "for user in users:\n    print(user['name'])"),
    "await": ("async function load() {\n  const data = await (await fetch('/items')).json();\n  console.log(data);\n}", "function load() { fetch('/items').then(r => console.log(r)); }"),
    "read-file": ('\n{"name": "read_file", "arguments": {"path": "src/app.py"}}', "The file src/app.py contains the app."),
    "search-code": ('\n{"name": "search_code", "arguments": {"pattern": "parse_config\\\\("}}', '\n{"name": "read_file", "arguments": {"path": "parse_config.py"}}'),
    "after-failing-test": ('I will look.\n{"name": "read_file", "arguments": {"path": "src/calc.py"}}', '\n{"name": "run_tests", "arguments": {"path": "tests/test_math.py"}}'),
    "no-tool-needed": ("42", '\n{"name": "search_code", "arguments": {"pattern": "17 + 25"}}\n42'),
}


def task_checks():
    tasks = [json.loads(x) for x in open(ROOT + "/benchmarks/lora_tasks.jsonl", encoding="utf-8")]
    wrong = [t["id"] for t in tasks if t["id"] not in GOOD or not re.search(t["expect"], GOOD[t["id"]][0]) or re.search(t["expect"], GOOD[t["id"]][1])]
    check("benchmarks/lora_tasks.jsonl: each check passes a right answer and fails a wrong one", len(tasks) == len(GOOD) == len({t["id"] for t in tasks}) and not wrong, wrong)


# ---- switching and comparing against a stand-in server

def server_checks(d):
    state = {"scale": 0.0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body.encode() if isinstance(body, str) else json.dumps(body).encode())

        def do_GET(self):
            self.reply([{"id": 0, "path": "a.gguf", "scale": state["scale"]}] if self.path == "/lora-adapters" else {"data": [{"id": "tiny"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/lora-adapters":
                state["scale"] = body[0]["scale"]
                return self.reply([])
            on = body["lora"][0]["scale"] if "lora" in body else state["scale"]
            answer = "The answer is %s." % ("42" if on else "41")
            chunks = [{"choices": [{"delta": {"reasoning_content": "Should I call write_file? "}}]},
                      {"choices": [{"delta": {"content": answer[:4]}}]}, {"choices": [{"delta": {"content": answer[4:]}}]}, {"choices": [], "usage": {"completion_tokens": 2}}]
            if "tools" in body:  # a call in pieces, as llama-server and Strata send it
                piece = lambda f: {"choices": [{"delta": {"tool_calls": [dict({"index": 0}, function=f)]}}]}
                chunks = [piece({"name": "read_file", "arguments": ""}), piece({"arguments": '{"pa'}), piece({"arguments": 'th": "src/app.py"}'})]
            self.reply("".join("data: %s\n\n" % json.dumps(c) for c in chunks) + "data: [DONE]\n\n", "text/event-stream")

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d" % server.server_address[1]
    r = run("on", "--url", url)
    check("on", r.returncode == 0 and state["scale"] == 1.0 and "a.gguf, on" in r.stdout, r.stdout + r.stderr)
    r = run("off", "--url", url)
    check("off", r.returncode == 0 and state["scale"] == 0.0 and "a.gguf, off" in r.stdout, r.stdout + r.stderr)
    open(d + "/tasks.jsonl", "w").write(json.dumps({"id": "q", "prompt": "what?", "expect": "42"}) + "\n")
    r = run("compare", d + "/tasks.jsonl", "--url", url, "--json", d + "/cmp.json")
    cmp = json.load(open(d + "/cmp.json")) if r.returncode == 0 else {}
    check("compare: each request without and with the adapter, checks counted", r.returncode == 0 and cmp["tasks"][0]["base"]["passed"] is False
          and cmp["tasks"][0]["adapter"]["passed"] is True and "without : 0 of 1" in r.stdout and "with    : 1 of 1" in r.stdout and state["scale"] == 0.0, r.stdout + r.stderr)
    r = run("compare", d + "/tasks.jsonl", "--url", url, "--one", "--json", d + "/one.json")
    state["scale"] = 1.0  # "the other model is running now"
    r2 = run("compare", d + "/tasks.jsonl", "--url", url, "--against", d + "/one.json", "--json", d + "/two.json")
    two = json.load(open(d + "/two.json")) if r2.returncode == 0 else {}
    check("compare: two runs after each other (--one, then --against)", r.returncode == 0 and r2.returncode == 0 and two["tasks"][0]["base"]["passed"] is False
          and two["tasks"][0]["adapter"]["passed"] is True and two["tasks"][0]["same"] is False, r.stdout + r.stderr + r2.stdout + r2.stderr)
    os.makedirs(d + "/bin")
    open(d + "/bin/nvidia-smi", "w").write("#!/bin/sh\necho 1000\necho 234\n")
    os.chmod(d + "/bin/nvidia-smi", 0o755)
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    open(d + "/calls.jsonl", "w").write(json.dumps({"id": "call", "prompt": "show src/app.py", "tools": tools, "expect": '"name": "read_file", "arguments": \\{"path": "src/app.py"'}) + "\n"
                                        + json.dumps({"id": "thought", "prompt": "what?", "expect": "write_file"}) + "\n")
    r = run("compare", d + "/calls.jsonl", "--url", url, "--one", "--json", d + "/calls.json", env={"PATH": d + "/bin" + os.pathsep + os.environ["PATH"]})
    got = {t["id"]: t["base"] for t in json.load(open(d + "/calls.json"))["tasks"]} if r.returncode == 0 else {}
    check("compare: a task's tools are sent, and a call in pieces is put together", r.returncode == 0 and got["call"]["passed"] is True, (r.stdout, r.stderr, got))
    check("compare: what the model only thought about is not its answer", r.returncode == 0 and got["thought"]["passed"] is False
          and "write_file" in got["thought"]["thinking"], (r.stdout, got))
    check("compare: GPU memory of all cards in the summary", "up to 1234 MiB" in r.stdout, r.stdout + r.stderr)
    task_checks()
    server.shutdown()
    r = run("status", "--url", url)
    check("no server: a plain message", r.returncode != 0 and "no server at" in r.stderr, r.stdout + r.stderr)


# ---- the whole chain on a tiny Qwen4 MoE

TEMPLATE = """{%- if tools %}<|im_start|>system
Tools: {{ tools | tojson }}<|im_end|>
{% endif %}
{%- for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}{% if m.tool_calls %}{% for c in m.tool_calls %}<tool_call>{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}</tool_call>{% endfor %}{% endif %}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""

PROMPTS = ("What is 4 plus 9?", "The answer is")


def make_tiny(llama, folder):
    """a random Qwen4 MoE with 3 linear attention layers and 1 indexed one, with Qwen's tokenizer"""
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(llama + "/models", gguf_file="ggml-vocab-qwen2.gguf")
    tok.chat_template = TEMPLATE
    text = dict(vocab_size=len(tok), hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_key_head_dim=32,
                linear_value_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                num_experts=4, num_experts_per_tok=2, hc_count=4, hc_lowrank=8, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=64, indexer_budget=256,
                indexer_compress_ratio=4, max_position_embeddings=1024, initializer_range=0.2,
                # without these two and a token budget longer than the prompts, llama.cpp and Transformers do not give the same
                # numbers for this model, adapter or not: llama.cpp takes Qwen4's output gate to be a sigmoid, the position
                # sections have to add up to half the rotary dimensions, and the two pick the attended tokens differently
                output_gate_type="sigmoid", rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                                             "mrope_section": [3, 3, 2], "mrope_interleaved": True})
    vision = dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64, num_position_embeddings=64)
    transformers.set_seed(1)
    model = transformers.Qwen4MoeForConditionalGeneration(transformers.Qwen4MoeConfig(text_config=text, vision_config=vision))
    model.config.architectures = ["Qwen4MoeForConditionalGeneration"]
    model.save_pretrained(folder)
    tok.save_pretrained(folder)
    return tok


def reference(base, adapter, prompts):
    """log probabilities of the next token by Transformers: (without the adapter, with it)"""
    import peft
    import torch
    import transformers
    model = peft.PeftModel.from_pretrained(transformers.AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32), adapter).eval()
    out = ([], [])
    with torch.no_grad():
        for ids in prompts:
            with model.disable_adapter():
                out[0].append(torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].double(), -1))
            out[1].append(torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].double(), -1))
    return out


class Server:
    def __init__(self, llama, log, *args):
        self.url = "http://127.0.0.1:%d" % port()
        self.log = open(log, "w")
        self.p = subprocess.Popen([llama + "/build/bin/llama-server", "--port", self.url.rsplit(":", 1)[1], "-c", "1024", "--parallel", "1", "--no-warmup", *args],
                                  stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(600):
            if self.p.poll() is not None:
                break
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2)
                return
            except OSError:
                time.sleep(0.5)
        self.close()
        raise RuntimeError("llama-server did not start:\n" + open(log).read()[-3000:])

    def top(self, ids, lora=None):
        """{token: log probability} of the 10 likeliest next tokens"""
        # 4 tokens and the first one's probabilities: the server says none for a single token that is half a character
        body = {"prompt": ids, "n_predict": 4, "n_probs": 10, "temperature": 0, "cache_prompt": False}
        if lora is not None:
            body["lora"] = [{"id": 0, "scale": lora}]
        first = post(self.url + "/completion", body)["completion_probabilities"][0]
        return {t["id"]: t["logprob"] for t in first["top_logprobs"]}

    def close(self):
        self.p.terminate()
        self.p.wait(60)
        self.log.close()


def apart(tops, want):
    """the largest difference between llama.cpp's and the reference's log probabilities of llama.cpp's likeliest tokens"""
    return max(abs(p - float(w[t])) for top, w in zip(tops, want) for t, p in top.items())


def pair_chain(llama, d, base, ids, env):
    """an adapter on the weights that llama.cpp holds in pairs, in the format of the ready-made DeepSeek adapter (issue 2)"""
    import peft
    import torch
    import transformers
    from safetensors.torch import load_file, save_file
    model = transformers.AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32)
    ends = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj",
            "_hyper_connection.input_mix_weight_down", "_hyper_connection.block_inject_weight")
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.endswith(ends) and "visual" not in n]
    torch.manual_seed(0)
    random_adapter = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, target_modules=names))
    with torch.no_grad():
        for name, p in random_adapter.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.15)
                p.copy_(p.to(torch.bfloat16))  # the same numbers in the BF16 file and in Transformers
    random_adapter.save_pretrained(d + "/pairs-peft")
    weights = load_file(d + "/pairs-peft/adapter_model.safetensors")
    os.makedirs(d + "/bare")
    save_file({k.replace("base_model.model.", "").replace("model.language_model.", "model.").replace(".weight", ""): v.to(torch.bfloat16) for k, v in weights.items()},
              d + "/bare/adapter_bf16.safetensors", metadata={"format": "pilot_lora_v1", "rank": "4", "alpha": "8"})
    del model, random_adapter

    r = run("convert", d + "/bare/adapter_bf16.safetensors", "--base", base, "--out", d + "/pairs.gguf", env=env)
    check("chain: the DeepSeek adapter's format converts", r.returncode == 0 and "without \".weight\"" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:])
    if r.returncode:
        return
    try:
        Server(llama, d + "/unjoined.log", "-m", d + "/base.gguf", "--lora", d + "/pairs.gguf").close()
        refused = False
    except RuntimeError:
        refused = True
    check("chain: llama.cpp refuses the adapter before its pairs are joined", refused)
    r = run("fit", d + "/pairs.gguf", "--model", d + "/base.gguf", env=env)
    check("chain: lora fit joins all pairs, those of the linear attention and of the hyper-connections", r.returncode == 0 and "14 pairs" in r.stdout, r.stdout + r.stderr)
    if r.returncode:
        return
    without, with_ = reference(base, d + "/pairs-peft", ids)
    server = Server(llama, d + "/pairs.log", "-m", d + "/base.gguf", "--lora", d + "/pairs-fit.gguf")
    try:
        off, on = [server.top(x, 0.0) for x in ids], [server.top(x, 1.0) for x in ids]
        check("chain: with the joined adapter llama.cpp = Transformers", apart(off, without) < 0.02 and apart(on, with_) < 0.02 and apart(on, without) > 0.1,
              (apart(off, without), apart(on, with_), apart(on, without)))
    finally:
        server.close()


def chain(llama, d):
    llama = os.path.abspath(llama)
    env = {"LORA_LLAMA": llama}
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # everything it needs is made here
    import torch
    print("chain   : a tiny Qwen4 MoE, training on the CPU (some minutes)", flush=True)
    base, adapter = d + "/tiny", d + "/adapter"
    tok = make_tiny(llama, base)
    open(d + "/sums.jsonl", "w").write("".join(json.dumps(c) + "\n" for c in sums(10)))
    r = run("prepare", d + "/sums.jsonl", "--out", d + "/sumdata", "--val", "0.2")
    check("chain: prepare", r.returncode == 0, r.stdout + r.stderr)
    r = run("train", d + "/sumdata", "--base", base, "--dry-run")
    check("chain: the modules of Qwen4 that the adapter gets", r.returncode == 0 and "   1 x q_proj" in r.stdout and "   3 x out_proj" in r.stdout
          and "   4 x shared_expert.down_proj" in r.stdout, r.stdout + r.stderr)
    r = run("train", d + "/sumdata", "--base", base, "--out", adapter, "--rank", "4", "--alpha", "8", "--epochs", "4", "--lr", "2e-2", "--accumulate", "1")
    if r.returncode:
        check("chain: training", False, r.stdout[-2000:] + r.stderr[-4000:])
        return
    report = json.load(open(adapter + "/train_report.json"))
    check("chain: training lowers the validation loss", report["val_loss_adapter"] < report["val_loss_base"] - 0.5, report)

    import lora_train
    import transformers
    rows, _, odd = lora_train.examples(tok, d + "/sumdata/val.jsonl", 8192)
    model = transformers.AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32).eval()
    with torch.no_grad():  # TRL adds the router's balance term of a MoE model to the loss: so does output_router_logits
        loss = lambda x, labels: float(model(input_ids=torch.tensor([x]), labels=torch.tensor([labels]), output_router_logits=True, use_cache=False).loss)
        mine = [loss(x["input_ids"], x["labels"]) for x in rows]
        whole = [loss(x["input_ids"], x["input_ids"]) for x in rows]
    shown = tok.decode([t for t, l in zip(rows[0]["input_ids"], rows[0]["labels"]) if l != -100]) if rows else ""
    check("chain: only the answers are learned", rows and not odd and abs(sum(mine) / len(mine) - report["val_loss_base"]) < 1e-4 and abs(sum(whole) / len(whole) - report["val_loss_base"]) > 1e-2
          and shown.startswith("<tool_call>") and shown.rstrip().endswith("<|im_end|>") and "What is" not in shown, (mine, whole, report["val_loss_base"], odd, shown))
    del model

    r = run("convert", adapter, "--base", base, "--out", d + "/adapter.gguf", env=env)
    c = subprocess.run([sys.executable, llama + "/convert_hf_to_gguf.py", base, "--outtype", "f32", "--no-mtp", "--outfile", d + "/base.gguf"], capture_output=True, text=True, timeout=3600)
    if r.returncode or c.returncode:
        check("chain: llama.cpp converts model and adapter", False, r.stdout[-2000:] + r.stderr[-3000:] + c.stderr[-3000:])
        return
    r = run("check", d + "/adapter.gguf", "--model", d + "/base.gguf", env=env)
    check("chain: all 19 adapted tensors exist in the model", r.returncode == 0 and "19 tensors" in r.stdout and "alpha 8" in r.stdout, r.stdout + r.stderr)

    ids = [tok.apply_chat_template([{"role": "user", "content": PROMPTS[0]}], tools=TOOLS, add_generation_prompt=True, tokenize=False), PROMPTS[1]]
    ids = [tok(x, add_special_tokens=False)["input_ids"] for x in ids]
    without, with_ = reference(base, adapter, ids)
    check("chain: the adapter changes what Transformers says", max(float((a - b).abs().max()) for a, b in zip(without, with_)) > 0.5, "")

    server = Server(llama, d + "/server.log", "-m", d + "/base.gguf", "--lora", d + "/adapter.gguf")
    try:
        off, on = [server.top(x, 0.0) for x in ids], [server.top(x, 1.0) for x in ids]
        check("chain: llama.cpp without the adapter = Transformers", apart(off, without) < 0.02, apart(off, without))
        check("chain: llama.cpp with the adapter = Transformers with it", apart(on, with_) < 0.02 and apart(on, without) > 0.1, (apart(on, with_), apart(on, without)))
        r = run("off", "--url", server.url)
        now = [server.top(x) for x in ids]
        r2 = run("on", "--url", server.url)
        later = [server.top(x) for x in ids]
        check("chain: lora off and on switch the running server", r.returncode == 0 and r2.returncode == 0 and apart(now, without) < 0.02 and apart(later, with_) < 0.02,
              (r.stdout + r.stderr + r2.stdout, apart(now, without), apart(later, with_)))
        open(d + "/tasks.jsonl", "w").write("".join(json.dumps({"prompt": p}) + "\n" for p in PROMPTS))
        r = run("compare", d + "/tasks.jsonl", "--url", server.url, "--tokens", "12", "--json", d + "/cmp.json")
        check("chain: compare runs against llama-server", r.returncode == 0 and "tok/s" in r.stdout and len(json.load(open(d + "/cmp.json"))["tasks"]) == 2, r.stdout + r.stderr)
    finally:
        server.close()

    r = run("merge", d + "/adapter.gguf", "--name", "tiny", "--model", d + "/base.gguf", "--out", d + "/merged", env=env)
    check("chain: merge", r.returncode == 0, r.stdout + r.stderr)
    server = Server(llama, d + "/merged.log", "-m", d + "/merged/base.gguf")
    try:
        merged = [server.top(x) for x in ids]
        check("chain: the merged model says what Transformers says with the adapter", apart(merged, with_) < 0.02, apart(merged, with_))
    finally:
        server.close()

    pair_chain(llama, d, base, ids, env)

    if not os.path.isfile(llama + "/build/bin/llama-quantize"):
        print("[SKIP] chain: merge into a quantized model (no llama-quantize: build that target as well)")
        return
    q = subprocess.run([llama + "/build/bin/llama-quantize", d + "/base.gguf", d + "/q4.gguf", "Q4_0"], capture_output=True, text=True, timeout=3600)
    r = run("merge", d + "/adapter.gguf", "--name", "tiny", "--model", d + "/q4.gguf", "--out", d + "/mq4", env=env)
    check("chain: merge into a quantized model", q.returncode == 0 and r.returncode == 0, q.stderr[-2000:] + r.stdout + r.stderr)
    if q.returncode or r.returncode:
        return
    tops = {}
    for name, args in (("plain", ("-m", d + "/q4.gguf")), ("loaded", ("-m", d + "/q4.gguf", "--lora", d + "/adapter.gguf")), ("merged", ("-m", d + "/mq4/q4.gguf"))):
        server = Server(llama, d + "/%s.log" % name, *args)
        try:
            tops[name] = [server.top(x) for x in ids]
        finally:
            server.close()
    off_by = lambda name: max(sum((p - tops["loaded"][i][t]) ** 2 for t, p in top.items() if t in tops["loaded"][i]) for i, top in enumerate(tops[name]))
    shared = lambda name: sum(len(set(a) & set(b)) for a, b in zip(tops[name], tops["loaded"]))
    check("chain: the quantized merged model is near the loaded adapter, far nearer than without it", shared("merged") >= shared("plain") and off_by("merged") < off_by("plain") or shared("merged") > shared("plain"),
          (shared("merged"), shared("plain"), off_by("merged"), off_by("plain"), r.stdout))
    print(r.stdout.split("result  :")[-1].split("\n")[0].strip().join(("note    : Q4_0 merge of this tiny model: ", "")))


def main():
    llama = sys.argv[sys.argv.index("--llama") + 1] if "--llama" in sys.argv else None
    if llama:
        os.environ.setdefault("GGML_BASE_LIB", os.path.abspath(llama) + "/build/bin/libggml-base.so")
    with tempfile.TemporaryDirectory() as d:
        data_checks(d)
        format_checks(d)
        merge_checks(d)
        server_checks(d)
        if llama:
            chain(llama, d)
    print("[%s] lora" % ("PASS" if OK else "FAIL"))
    raise SystemExit(not OK)


if __name__ == "__main__":
    main()
