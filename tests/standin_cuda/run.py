#!/usr/bin/env python3
"""RustingStrata's CUDA path without a graphics card: a stand-in for NVIDIA's driver and kernel compiler that runs the kernels on the CPU.

usage: run.py plan ENGINE [--mem MB] [--used MB] [--ctx N] [--prompt N] [--chats N] [-- engine options]
           how the engine divides a card's memory for the real model, whose shapes come from an empty file (30 GB on paper, 5 MB on disk).
           Computes nothing. Default: 6144 MB, 250 of them used by other programs, 256K, a prompt of 30000 tokens
           --chats N: the server for N chats at once (--parallel), as it starts, without a prompt
       run.py sessions PROGRAM [CTX CHUNK DRAFTS SLOTS]
           several chats, one after the other and two at once, on a tiny random model. PROGRAM is the engine's example "session_check"
           (cargo build --example session_check). Same lines as with other settings = same results. Takes minutes
           LOOPS=FOLDER: with a loop adapter (patch 27) that loops.py made
       run.py users ENGINE [-- engine options]
           its server with 4 slots on the tiny model: two chats write, one sends a long prompt, one a short message a little later, one the
           long prompt again with another end; then one chat alone, and its next turn. Prints the answers, then who was answered when.
           Same answers = same results. ONLY=alone: only that one
       run.py test BINARY [test options]
           an integration test of the engine that wants a card and a Qwen4 (tests/rpc.rs: "cargo test --test rpc --no-run" names the binary):
           it gets the tiny model as STRATA_RPC_QWEN4 and the stand-in as its only backend. 20 minutes for tests/rpc.rs
STRATA_... variables reach the engine. FK_NAME="NVIDIA GeForce RTX 2060" is that card; more in cuda.cpp. One model on two cards:
FK_NAME="NVIDIA GeForce GTX 1660;NVIDIA GeForce RTX 2060" with "--device 0,1" for plan and DEVICES=2 for sessions.
FK_ECHO=1: sessions and users with a model whose drafts are often right (model.py --echo); the random one never takes one.
It shows that something is computed right and that it fits, never how fast it is, and no fault of a real card or driver.
Needs clang++ (or CXX), Python with numpy, and 5 minutes for the first run of every kernel version. Files: runs/standin_cuda.
"""
import glob
import json
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.environ.get("STANDIN_DIR") or ROOT + "/runs/standin_cuda"
SHOW = re.compile(r"arena \d+ MB|K/V|GPU memory|prefill chunk|prefill buffer|slots for|rror|no room|peak|crosses|not device")


def newer(target, *sources):
    return os.path.exists(target) and all(os.path.getmtime(target) >= os.path.getmtime(s) for s in sources)


def prepare(hole):
    os.makedirs(OUT + "/cache", exist_ok=True)
    cxx = os.environ.get("CXX", "clang++").split()
    for source, lib, more in (("cuda.cpp", "libcuda.so.1", ["-lpthread"]), ("nvrtc.cpp", "libnvrtc.so", [])):
        if not newer(OUT + "/" + lib, HERE + "/" + source):
            subprocess.run(cxx + ["-O2", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", HERE + "/" + source, "-o", OUT + "/" + lib, "-ldl"] + more, check=True)
    for so in glob.glob(OUT + "/cache/*.so"):  # kernels that an older version of these files made
        if not newer(so, *(HERE + "/" + f for f in ("cc.sh", "gen.py", "host.h", "runtime.inc"))):
            os.remove(so)
    for made in glob.glob(OUT + "/cache/rusting_strata/*.cubin"):  # what the engine keeps of them is the path of such a file
        with open(made, "rb") as f:
            if not os.path.exists(f.read().strip(b"\0").decode(errors="replace")):
                os.remove(made)
    if not os.path.islink(OUT + "/libcuda.so"):  # the engine asks for this name first, and a PC with CUDA has one of its own
        os.symlink("libcuda.so.1", OUT + "/libcuda.so")
    echo = not hole and os.environ.get("FK_ECHO") == "1"
    model = OUT + ("/shapes.gguf" if hole else "/echo.gguf" if echo else "/tiny.gguf")
    if not newer(model, HERE + "/model.py"):
        subprocess.run([sys.executable, "-I", HERE + "/model.py", ROOT + "/tests/bantam/make_synthetic_model.py", model] + ["--hole"] * hole + ["--echo"] * echo, check=True)
    env = dict(os.environ, LD_LIBRARY_PATH=OUT, STRATA_NVRTC=OUT + "/libnvrtc.so", XDG_CACHE_HOME=OUT + "/cache", FK_SRC=HERE, FK_CACHE=OUT + "/cache")
    return model, env


def users(program, model, env, options):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = "http://127.0.0.1:%d" % port
    open_url = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    env.setdefault("STRATA_FIXED_EXPERTS", "1")
    env.setdefault("FK_MEM", "2000")
    env.setdefault("STRATA_EXPERT_MB", "40")
    log = open(OUT + "/users.log", "w")
    p = subprocess.Popen([program, "serve", "--gpu", "--backend", "cuda", "--model", model, "--ctx", "1024", "--chunk", "64", "--parallel", "4", "--vram-margin", "256",
                          "--addr", "127.0.0.1:%d" % port, "--no-webui"] + ([] if "--mtp" in options else ["--mtp", "0"]) + options, env=env, stdout=log, stderr=log)
    r = random.Random(3)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    long = words(85)
    chats = [] if os.environ.get("ONLY") == "alone" else [("a", 0, words(20), 24), ("b", 0, words(24), 24), ("long", 1, long + " one", 4), ("short", 8, words(12), 4), ("again", 14, long + " two " + words(3), 4)]
    got, began = {}, time.time()

    def ask(name, after, text, n, before=(), think=True):
        time.sleep(after)
        body = {"messages": [*before, {"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": think}}
        t = time.time()
        try:
            a = json.load(open_url(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1500))
            got[name] = (a["choices"][0]["message"], a.get("timings", {}), t - began, time.time() - began)
        except Exception as e:
            got[name] = (str(e), {}, t - began, time.time() - began)

    try:
        while True:
            if p.poll() is not None:
                sys.exit("the server ended: see %s/users.log" % OUT)
            try:
                if json.load(open_url(url + "/health", timeout=2)).get("status") == "ok":
                    break
            except OSError:
                pass
            time.sleep(0.5)
        began = time.time()
        threads = [threading.Thread(target=ask, args=c) for c in chats]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        alone = words(16)  # one chat that writes while no other one does, and its next turn, which holds the reply (no thoughts, those are left out)
        chats += [("alone",), ("turn",)]
        ask("alone", 0, alone, 40, think=False)
        ask("turn", 0, words(5), 24, [{"role": "user", "content": alone}, got["alone"][0]] if isinstance(got["alone"][0], dict) else (), think=False)
    finally:
        p.terminate()
        p.wait()
    for name, *_ in chats:
        print("%-6s %s" % (name, json.dumps(got[name][0], sort_keys=True)))
    print("answered, seconds after it was sent: " + ", ".join("%s %.0f (%s of %s tokens new)" % (n, g[3] - g[2], g[1].get("prompt_n"), (g[1].get("prompt_n") or 0) + (g[1].get("cache_n") or 0))
                                                             for n, g in sorted(got.items(), key=lambda x: x[1][3])), file=sys.stderr)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("plan", "sessions", "users", "test"):
        sys.exit(__doc__)
    what, program, rest = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3:]
    model, env = prepare(what == "plan")
    if what == "users":
        return users(program, model, env, rest[1:] if rest[:1] == ["--"] else rest)
    if what == "test":
        env.setdefault("STRATA_FIXED_EXPERTS", "1")
        env.setdefault("FK_MEM", "2000")
        env.update(STRATA_RPC_QWEN4=model, STRATA_TEST_BACKENDS="cuda")
        sys.exit(subprocess.run([program] + rest, env=env).returncode)
    if what == "sessions":
        env.setdefault("STRATA_FIXED_EXPERTS", "1")
        env.setdefault("FK_MEM", "2000")  # the engine fills the whole card, and here that is RAM
        sys.exit(subprocess.run([program, model] + (rest or ["1024", "64", "1", "1"]), env=env).returncode)
    cut = rest.index("--") if "--" in rest else len(rest)
    a = dict({"--mem": "6144", "--used": "250", "--ctx": "262144", "--prompt": "30000", "--chats": "1"}, **dict(zip(rest[:cut:2], rest[1:cut:2])))
    r = random.Random(1)
    with open(OUT + "/prompt.json", "w") as f:
        json.dump({"prompt": [r.randrange(33, 3000) for _ in range(int(a["--prompt"]))], "continuation": [5, 6, 7]}, f)
    env.update(FK_DRY="1", FK_LOG="1", FK_MEM=a["--mem"], FK_USED=a["--used"])
    if a["--chats"] != "1":
        p = subprocess.Popen([program, "serve", "--gpu", "--backend", "cuda", "--model", model, "--ctx", a["--ctx"], "--parallel", a["--chats"], "--addr", "127.0.0.1:0", "--no-webui", *rest[cut + 1:]],
                             env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        for line in p.stderr:
            if SHOW.search(line) and "shared memory" not in line:
                print(re.sub(r"^\[[\d:]+\] ", "", line.rstrip())[:230])
            if "GPU memory:" in line:
                break
        p.kill()
        sys.exit(0)
    p = subprocess.run([program, "score", "--gpu", "--model", model, "--input", OUT + "/prompt.json", "--ctx", a["--ctx"], *rest[cut + 1:]], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for line in dict.fromkeys(p.stderr.splitlines()):
        if SHOW.search(line) and "shared memory" not in line:
            print(re.sub(r"^\[[\d:]+\] ", "", line)[:230])
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
