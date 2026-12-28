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
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "Q4_HOST")}
        env.update(Q4_BIN=d, EMBED_MODEL=d + "/model.gguf", CARDS="0", THREADS="3")

        def embed(*args, **more):
            return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "embed", *args], env=dict(env, **more), capture_output=True, text=True, timeout=60)

        r = embed()
        check("the CPU by default, and the card stays untouched", r.returncode == 0 and "--device none -ngl 0" in r.stdout and "cards: []" in r.stdout, r.stdout + r.stderr)
        check("embeddings of up to 8192 tokens on port 8081", all(x in r.stdout for x in (
            "--embeddings --pooling last -c 8192 -b 8192 -ub 512 -np 1 --cache-ram 0 -t 3", "--host 127.0.0.1 --port 8081", "-m %s/model.gguf" % d)), r.stdout)
        r = embed("--gpu", "1", "--port", "9000", "--", "--no-webui")
        check("--gpu: that card, counted as nvidia-smi counts", r.returncode == 0 and "cards: [1] PCI_BUS_ID" in r.stdout and "-ngl 99" in r.stdout
              and "--device none" not in r.stdout and r.stdout.rstrip().split("\n")[-2].endswith("--port 9000 --no-webui"), r.stdout + r.stderr)
        for bad in (["--gpu", "x"], ["--port"], ["--ctx", "1"]):
            r = embed(*bad)
            check("refused: " + " ".join(bad), r.returncode != 0 and "bun-engine:" in r.stderr and "args:" not in r.stdout, r.stdout + r.stderr)
        r = embed(EMBED_MODEL=d + "/none.gguf")
        check("refused: no model, with the way to get it", r.returncode != 0 and "download embed" in r.stderr, r.stdout + r.stderr)
    print("[%s] embed" % ("PASS" if ok else "FAIL"))
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
