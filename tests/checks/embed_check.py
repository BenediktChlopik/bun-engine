#!/usr/bin/env python3
"""bin/bun-engine embed without a model or a card: which llama-server does it start, with what?

A stand-in takes the server's place and writes down its options. That the real server answers with these options was tried once with a small
model; this test does not repeat it.
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STUB = """#!/bin/sh
echo "args: $*"
echo "cards: [${CUDA_VISIBLE_DEVICES-unset}] ${CUDA_DEVICE_ORDER-unset}"
"""
# the Sentence Transformers server (scripts/servers/embed_st.py) is stubbed through EMBED_ST_SCRIPT, as llama-server is through Q4_BIN: it writes down its argv
ST_STUB = """import os, sys
print("st:", *sys.argv[1:])
print("cards: [%s] %s" % (os.environ.get("CUDA_VISIBLE_DEVICES", "unset"), os.environ.get("CUDA_DEVICE_ORDER", "unset")))
"""


def main():
    ok = True

    def check(name, cond, got=""):
        nonlocal ok
        print("[%s] %s%s" % ("PASS" if cond else "FAIL", name, "" if cond else ": " + str(got)))
        ok &= bool(cond)

    with tempfile.TemporaryDirectory() as d:
        with open(d + "/llama-server", "w") as f:
            f.write(STUB)
        os.chmod(d + "/llama-server", 0o755)
        open(d + "/model.gguf", "w").close()
        with open(d + "/embed_st_stub.py", "w") as f:
            f.write(ST_STUB)
        os.makedirs(d + "/st-venv/bin")
        open(d + "/st-venv/bin/python", "w").close()  # a set-up Sentence Transformers environment, so "--engine st" is not refused
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "Q4_HOST")}
        env.update(Q4_BIN=d, EMBED_MODEL=d + "/model.gguf", CARDS="0", THREADS="3", EMBED_ST_SCRIPT=d + "/embed_st_stub.py", EMBED_ST_VENV=d + "/st-venv")

        def embed(*args, **more):
            return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "embed", *args], env=dict(env, **more), capture_output=True, text=True, timeout=60)

        def st_argv(r):
            return next((line[len("st: "):] for line in r.stdout.splitlines() if line.startswith("st: ")), "")

        r = embed()
        check("Sentence Transformers by default, on the processor, on port 8081", r.returncode == 0
              and st_argv(r) == "serve qwen3-0.6b 127.0.0.1 8081 --pooling last --category dense --context 8192 --cpu", st_argv(r) or r.stdout + r.stderr)
        r = embed("--engine", "llama")
        check("--engine llama: the CPU, and the card stays untouched", r.returncode == 0 and "--device none -ngl 0" in r.stdout and "cards: []" in r.stdout, r.stdout + r.stderr)
        check("--engine llama: embeddings of up to 8192 tokens, today's options", all(x in r.stdout for x in (
            "--embeddings --pooling last -c 8192 -b 8192 -ub 512 -np 1 --cache-ram 0 -t 3", "--host 127.0.0.1 --port 8081", "-m %s/model.gguf" % d)), r.stdout)
        r = embed("--engine", "llama", "--gpu", "1", "--port", "9000", "--", "--no-webui")
        check("--engine llama --gpu: that card, counted as nvidia-smi counts", r.returncode == 0 and "cards: [1] PCI_BUS_ID" in r.stdout and "-ngl 99" in r.stdout
              and "--device none" not in r.stdout and r.stdout.rstrip().split("\n")[-2].endswith("--port 9000 --no-webui"), r.stdout + r.stderr)
        r = embed(EMBED_ST_VENV=d + "/not-set-up")
        check("fallback: without the ST environment, llama-server starts with a clear note", r.returncode == 0 and "is not set up" in r.stdout
              and "on llama-server instead" in r.stdout and "--device none -ngl 0" in r.stdout and "st:" not in r.stdout, r.stdout + r.stderr)
        r = embed("--batch", "8")
        check("fallback: llama-only options (default engine) go to llama-server with a note", r.returncode == 0 and "on llama-server instead" in r.stdout
              and "-ub 8" in r.stdout and "st:" not in r.stdout, r.stdout + r.stderr)
        # --engine st: Sentence Transformers (scripts/servers/embed_st.py) with the contract flags from embed_models.py, on the CPU without --gpu
        r = embed("--engine", "st")
        check("--engine st: the dense default on the CPU, with its pooling, category and context", r.returncode == 0
              and st_argv(r) == "serve qwen3-0.6b 127.0.0.1 8081 --pooling last --category dense --context 8192 --cpu", st_argv(r) or r.stdout + r.stderr)
        r = embed("--engine", "st", "--model", "rerank")
        check("--engine st: the reranker too (category rerank)", r.returncode == 0
              and st_argv(r) == "serve rerank 127.0.0.1 8094 --pooling rank --category rerank --context 4096 --cpu", st_argv(r) or r.stdout + r.stderr)
        r = embed("--engine", "st", "--model", "colbert")
        check("--engine st: a multi-vector model too (category multi)", r.returncode == 0
              and st_argv(r) == "serve colbert 127.0.0.1 8102 --pooling none --category multi --context 512 --cpu", st_argv(r) or r.stdout + r.stderr)
        r = embed("--engine", "st", "--gpu", "0")
        check("--engine st --gpu N: on that card, counted as nvidia-smi counts, no --cpu", r.returncode == 0 and "cards: [0] PCI_BUS_ID" in r.stdout
              and st_argv(r) == "serve qwen3-0.6b 127.0.0.1 8081 --pooling last --category dense --context 8192", st_argv(r) or r.stdout + r.stderr)
        r = embed("--engine", "st", "--model", "embeddinggemma-2")
        check("--engine st: multimodal has no ST path, so llama-server with a note", "multimodal" in r.stdout and "on llama-server instead" in r.stdout and "st:" not in r.stdout, r.stdout + r.stderr)
        r = embed("--model", "qwen3-0.6b-f16")
        check("fallback: a GGUF-only quant variant has no ST weights, so llama-server with a note (not a hard ST failure)",
              "has no Sentence Transformers weights" in r.stdout and "on llama-server instead" in r.stdout and "st:" not in r.stdout, r.stdout + r.stderr)
        for bad in (["--engine", "st", "--batch", "8"], ["--engine", "x"]):
            r = embed(*bad)
            check("refused: " + " ".join(bad), r.returncode != 0 and "bun-engine:" in r.stderr and "st:" not in r.stdout, r.stdout + r.stderr)
        for bad in (["--gpu", "x"], ["--port"], ["--ctx", "1"]):
            r = embed(*bad)
            check("refused: " + " ".join(bad), r.returncode != 0 and "bun-engine:" in r.stderr and "args:" not in r.stdout, r.stdout + r.stderr)
        r = embed("--engine", "llama", EMBED_MODEL=d + "/none.gguf")
        check("--engine llama, no model: refused with the way to get it", r.returncode != 0 and "download embed" in r.stderr, r.stdout + r.stderr)
    print("[%s] embed" % ("PASS" if ok else "FAIL"))
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
