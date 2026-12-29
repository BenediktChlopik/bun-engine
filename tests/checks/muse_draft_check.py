#!/usr/bin/env python3
"""The draft options of muse.py end to end on the CPU: --draft-alpha (LibraSpec) and --lookup / --lookup-text / --lookup-session (the draft store).

usage: muse_draft_check.py --bin LLAMA_BIN --work DIR [--gguf-py DIR]
LLAMA_BIN holds llama-server, llama-fit-params and ggml-rpc-server of "bun-engine llama build" (patches/llama.cpp 05 and 06); gguf-py is llama.cpp's Python
package (default: LLAMA_BIN/../../gguf-py; needs numpy). Makes a tiny random Muse Glimmer and tiny DFlash and DFlash2 draft models in DIR.
A random model says nothing about speed. Exit code 0: every run writes the same tokens as llama-server alone, and the drafts behave.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

import numpy as np

ap = argparse.ArgumentParser()
for x in ("bin", "work"):
    ap.add_argument("--" + x, required=True)
ap.add_argument("--gguf-py", default="")
o = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, o.gguf_py or os.path.join(o.bin, "..", "..", "gguf-py"))
from gguf import GGUFWriter  # noqa: E402

E, FF, VOCAB, PORT, RPC = 128, 256, 512, 18098, "18075"
HEADS, KV_HEADS, DIM = 4, 2, 32

# GPT-2's byte alphabet, so that the engine's tokenizer can read the text files below; the rest of the vocabulary is filler
BYTES = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
CHARS = BYTES[:]
for b in range(256):
    if b not in BYTES:
        CHARS.append(256 + len(BYTES) - 188)
        BYTES.append(b)
CHAR_OF = {b: chr(c) for b, c in zip(BYTES, CHARS)}
TOKENS = [CHAR_OF[b] for b in range(256)] + ["<f%d>" % i for i in range(256, VOCAB)]
# the model writes bytes only, and no space (" " + " " would be a merge that is not a token)
BAN = [[i, False] for i in [0, 32] + list(range(256, VOCAB))]


def writer(path, arch, layers, rng):
    w = GGUFWriter(path, arch)
    w.add_block_count(layers); w.add_context_length(4096); w.add_embedding_length(E); w.add_feed_forward_length(FF)
    w.add_head_count(HEADS); w.add_head_count_kv(KV_HEADS); w.add_key_length(DIM); w.add_value_length(DIM)
    w.add_rope_dimension_count(DIM); w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("gpt-2")
    w.add_token_list(TOKENS); w.add_token_types([1] * VOCAB); w.add_token_merges(["\u0120 \u0120"]); w.add_eos_token_id(0)

    def t(name, shape, scale=0.08):
        w.add_tensor(name, (rng.standard_normal(shape) * scale).astype(np.float32))

    def ones(name, *shape):
        w.add_tensor(name, np.ones(shape, np.float32))
    return w, t, ones


def blocks(t, ones, layers, norms, gate):
    for i in range(layers):
        b = "blk.%d." % i
        for n in norms:
            ones(b + n + ".weight", E)
        t(b + "attn_q.weight", (HEADS * DIM, E)); t(b + "attn_k.weight", (KV_HEADS * DIM, E)); t(b + "attn_v.weight", (KV_HEADS * DIM, E))
        t(b + "attn_output.weight", (E, HEADS * DIM))
        if gate:
            t(b + "attn_gate.weight", (HEADS * DIM, E)); ones(b + "attn_q_norm.weight", DIM); ones(b + "attn_k_norm.weight", DIM)
        t(b + "ffn_gate.weight", (FF, E)); t(b + "ffn_up.weight", (FF, E)); t(b + "ffn_down.weight", (E, FF))


def save(w):
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def make_target(path):
    layers = 8
    w, t, ones = writer(path, "muse-glimmer", layers, np.random.default_rng(5))
    w.add_sliding_window(32); w.add_logit_scale(1.0); w.add_float32("muse-glimmer.final_logit_softcapping", 20.0)
    w.add_array("muse-glimmer.attention.sliding_window_pattern", [i % 4 != 3 for i in range(layers)])
    t("token_embd.weight", (VOCAB, E), 1.0); ones("output_norm.weight", E); t("output.weight", (VOCAB, E))
    blocks(t, ones, layers, ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"), True)
    save(w)


def make_draft(path, selector):
    layers, block, top_k, rank, kernel, group = 2, 16, 4, 8, 2, 16
    w, t, ones = writer(path, "dflash", layers, np.random.default_rng(11))
    w.add_block_size(block); w.add_array("dflash.target_layers", [2, 5]); w.add_uint32("tokenizer.ggml.mask_token_id", 1)
    if selector:  # DFlash2
        w.add_uint32("dflash.conv_kernel_size", kernel); w.add_uint32("dflash.conv_group_size", group)
        w.add_uint32("dflash.selector_rank", rank); w.add_uint32("dflash.selector_top_k", top_k)
    t("token_embd.weight", (VOCAB, E), 1.0); ones("output_norm.weight", E); t("output.weight", (VOCAB, E), 0.3)
    t("fc.weight", (E, 2 * E)); ones("enc.output_norm.weight", E)
    if selector:
        t("selector_predecessor.weight", (VOCAB, rank), 0.5); t("selector_successor.weight", (VOCAB, rank), 0.5)
        t("selector_hidden.weight", (rank, E), 0.5)
    blocks(t, ones, layers, ("attn_norm", "ffn_norm"), False)
    if selector:
        for i in range(layers):
            for n in ("attn", "ffn"):
                w.add_tensor("blk.%d.%s_conv_base" % (i, n), np.zeros((2, kernel, E), np.float32))
                t("blk.%d.%s_conv_proj.weight" % (i, n), (2 * kernel * (E // group), E), 0.02)
    save(w)


clean = {k: v for k, v in os.environ.items() if not k.startswith(("BUN_ENGINE_", "GGML_BACKEND_PATH", "LLAMA_ARG_", "DFLASH_N"))}
PROMPT = [64] + list(range(40, 49))


def run(name, cmd, asks=1, n=100):
    """[(tokens, drafted, accepted)] of the same prompt asked `asks` times, and the log"""
    path = os.path.join(o.work, name + ".log")
    with open(path, "w") as log:
        p = subprocess.Popen(cmd, env=clean, stdout=log, stderr=log)
    try:
        for _ in range(600):
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2)).get("status") == "ok":
                    break
            except Exception:
                pass
            if p.poll() is not None:
                sys.exit("%s exited:\n%s" % (name, open(path).read()[-3000:]))
            time.sleep(0.5)
        out = []
        for _ in range(asks):
            body = {"prompt": PROMPT, "n_predict": n, "temperature": 0, "return_tokens": True, "cache_prompt": False, "ignore_eos": True, "logit_bias": BAN}
            req = urllib.request.Request("http://127.0.0.1:%d/completion" % PORT, json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=600))
            out.append((r["tokens"], r["timings"].get("draft_n", 0), r["timings"].get("draft_n_accepted", 0)))
    finally:
        p.terminate()
        p.wait()
    return out, open(path).read()


def muse(name, options, asks=1):
    cmd = [sys.executable, HERE + "/../../scripts/launchers/muse.py", "--bin", o.bin, "--model", model, "--plugin", "none", "--cards", "0", "--threads", "2",
           "--rpc", "127.0.0.1:" + RPC, "--ctx", "1024", "--ub", "64", "--kv", "f16", "--port", str(PORT), "--no-ngram"] + options + ["--", "--cache-ram", "0"]
    out, log = run(name, cmd, asks)
    same = all(tok == want for tok, _, _ in out)
    print("%-24s same tokens: %-5s drafted/accepted: %s" % (name, same, ", ".join("%d/%d" % (d, a) for _, d, a in out)), flush=True)
    return same, out, log


failed = []


def check(what, ok):
    if not ok:
        failed.append(what)
        print("[FAIL] " + what)


os.makedirs(o.work, exist_ok=True)
model = os.path.join(o.work, "muse-tiny.gguf")
make_target(model)
drafts = {}
for kind, selector in (("dflash", False), ("dflash2", True)):
    drafts[kind] = os.path.join(o.work, kind + "-tiny.gguf")
    make_draft(drafts[kind], selector)
ref, _ = run("alone", [o.bin + "/llama-server", "-m", model, "-c", "1024", "-np", "1", "-t", "2", "--fit", "off", "--port", str(PORT), "--cache-ram", "0"])
want = ref[0][0]
worker = subprocess.Popen([o.bin + "/ggml-rpc-server", "-H", "127.0.0.1", "-p", RPC], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(2)
    for kind, path in drafts.items():
        got = {}
        for label, alpha in (("all 15", "1e9"), ("paper", "2.2"), ("careful", "0.001")):
            name = "%s alpha %s" % (kind, alpha)
            same, out, _ = muse(name, ["--dflash", path, "--draft-alpha", alpha])
            check(name + ": same tokens", same)
            got[label] = out[0][1]
        check(kind + ": a tiny alpha drafts one token per step, and less than a huge one", 0 < got["careful"] < got["paper"] + 1 <= got["all 15"] + 1)

    text = bytes(PROMPT + want)  # token b is the byte b
    proj = os.path.join(o.work, "proj")

    def project(label, name, content):
        shutil.rmtree(proj, ignore_errors=True)
        os.mkdir(proj)
        with open(os.path.join(proj, name), "wb") as f:
            f.write(content)
        same, out, _ = muse(label, ["--lookup", proj])
        check(label + ": same tokens", same)
        return out[0]

    check("a project file is drafted from", project("project file", "notes.txt", text)[2] > 0)
    check("a file that looks secret is left out", project("secret file", "my_password.txt", text)[1] == 0)
    check("a hidden file is left out", project("hidden file", ".env", text)[1] == 0)
    ref_file = os.path.join(o.work, "reference.txt")
    with open(ref_file, "wb") as f:
        f.write(text)
    same, out, _ = muse("reference file", ["--lookup-text", ref_file])
    check("a reference file is drafted from", same and out[0][2] > 0)
    same, out, _ = muse("earlier requests", ["--lookup-session"], asks=2)
    check("the second request drafts from the first", same and out[1][2] > out[1][1] // 2 > 0 and out[1][2] > out[0][2])
    same, out, _ = muse("with the draft model", ["--lookup-session", "--dflash", drafts["dflash2"], "--draft-alpha", "2.2"], asks=2)
    check("store and draft model together", same and out[1][2] > 0)
finally:
    worker.terminate()
print("[FAIL] muse drafts: %d" % len(failed) if failed else "[PASS] muse drafts")
sys.exit(bool(failed))
