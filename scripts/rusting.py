#!/usr/bin/env python3
"""Qwen4-35B-A3B on RustingStrata (third_party/rustingstrata, by Vasyl Trefilov), the third engine, for the GTX 1660 and RTX 2060.

usage: bin/bun-engine rusting build                     compile it with patches/rustingstrata (Rust 1.95 or newer; on NixOS: nix-shell shell-rusting.nix)
       bin/bun-engine rusting run [options] [-- engine options]
       --main N      the card, as nvidia-smi counts (default: the first GTX 16, else the first card)
       --ctx N       window in tokens (262144)     --port N      (8080; address: Q4_HOST)
                     From 65536 on, a card of 8 GB or less gets --kv q8 --kv-host all --chunk 512: without them the engine does not start
                     on a GTX 1660 (issue #24). What you give yourself behind "--" wins. "tune" measures with the same three.
       --mtp N       draft N tokens a step (without it the engine decides)
       --parallel N  requests answered at once     --dry-run     only show the command
       --fast        smaller KV cache (--kv q4), 1 MTP draft and drafts from the context (--spec-type ngram-mod), up to 8
                     tokens long (STRATA_SNAP_DRAFTS=8, costs some VRAM); what you give yourself wins. Answers can differ
                     slightly, and nobody has measured it here. "tune --fast" tunes with the same KV.
       --bridge      DraftBridge: longer drafts where the answer repeats text of the prompt or itself (edits, code). Sets
                     STRATA_DRAFTBRIDGE=1, --spec-type ngram-mod and, without --mtp, 1 MTP draft. Not measured.
       --specfit     SpecFit, chain form: each step checks only as many drafts as are likely to pay off. Sets STRATA_SPECFIT=1
                     and, without --mtp, 4 MTP drafts. Not measured.
       bin/bun-engine rusting tune [--main N] [--ctx N] [--minutes N (30, 0 = no limit)] [--dry-run] [-- calibrate options]
                     like "strata tune": RustingStrata's "calibrate" tries prefill chunks, draft counts and CPU threads on this PC
                     and keeps the fastest in ~/.cache/rusting_strata/, which "rusting run" then reads by itself (--mtp still wins).
                     Use the same --ctx and --main as for "run"; engine options such as --kv q4 go behind "--" in both.
The model is the one of "bin/bun-engine download UD-IQ3_XXS" (QUANT_NAME picks another quant, RUSTING_MODEL another file).
The source is third_party/rustingstrata (a git submodule) with patches/rustingstrata; RUSTING_SRC builds another folder as it is.
The server has no key and no web page. It listens on 127.0.0.1; Q4_HOST=0.0.0.0 opens it to the network (trusted LAN only).
The version stays at 1.9.0 (AGENTS.md, "Engines"). gredo11dev measured it on a GTX 1660: 28-32 tok/s, prompts 343-366 (issue #23).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engines  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
SRC = os.environ.get("RUSTING_SRC") or STATE + "/src"  # RUSTING_SRC: a source folder of your own, taken as it is; else the recorded commit with patches/rustingstrata (scripts/engines.py)
BIN = os.environ.get("RUSTING_BIN") or STATE + "/target/release/rustingstrata"
NEEDS = (1, 95)  # rust-version in its Cargo.toml
LONG = 65536  # from this window on a small card has to keep it in RAM
LONG_SMALL = (("--kv", "q8"), ("--kv-host", "all"), ("--chunk", "512"))
LONG_SMALL_TUNE = LONG_SMALL[:2] + (("--chunk-values", "512"),)  # calibrate has no --chunk: it searches these sizes


def die(text):
    raise SystemExit("rusting: " + text)


def model():
    if os.environ.get("RUSTING_MODEL"):
        return os.environ["RUSTING_MODEL"]
    quant = os.environ.get("QUANT_NAME", "UD-IQ3_XXS")
    folder = os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth"
    return "%s/%s/Qwen4-35B-A3B-%s-00001-of-00002.gguf" % (folder, quant, quant)


def cards():
    """[(number as nvidia-smi counts, name, MiB)]"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = ([y.strip() for y in x.split(",")] for x in r.stdout.splitlines())
    return [(int(p[0]), p[1], int(p[2])) for p in rows if len(p) == 3 and p[0].isdigit() and p[2].isdigit()]


def build():
    cargo = shutil.which("cargo") or die("no cargo: on NixOS run this inside nix-shell shell-rusting.nix, elsewhere install Rust 1.95 or newer")
    out = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout if shutil.which("rustc") else ""
    found = re.match(r"rustc (\d+)\.(\d+)", out)
    if found and (int(found[1]), int(found[2])) < NEEDS:
        die("%s is too old, it wants %d.%d or newer (NixOS: nix-shell shell-rusting.nix)" % ((out.strip(),) + NEEDS))
    if not os.environ.get("RUSTING_SRC"):
        engines.ready("rustingstrata")
        engines.checkout("rustingstrata", SRC)
    target = STATE + "/target"
    # from inside the folder, so that its .cargo/config.toml (target-cpu=native) counts; --locked: only the listed versions
    if subprocess.call([cargo, "build", "--release", "--locked", "--target-dir", target], cwd=SRC):
        die("the build failed (see above)")
    print("built   : %s/release/rustingstrata" % target)


def start(argv, what):
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(prog="bin/bun-engine rusting " + what, allow_abbrev=False)
    ap.add_argument("--main", type=int)
    ap.add_argument("--ctx", type=int, default=262144)
    if what == "run":
        ap.add_argument("--port", type=int, default=8080)
        ap.add_argument("--mtp", type=int)
        ap.add_argument("--parallel", type=int)
        ap.add_argument("--bridge", action="store_true")
        ap.add_argument("--specfit", action="store_true")
    else:
        ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args(argv[:cut])
    bridge, specfit = (a.bridge, a.specfit) if what == "run" else (False, False)
    if (bridge or specfit) and (a.mtp == 0 or (a.parallel or 1) > 1):
        die("--bridge and --specfit need the draft head: not with --mtp 0 or --parallel above 1")
    found = cards()
    main = a.main
    if main is not None and found and main not in [c[0] for c in found]:
        die("no card %d; nvidia-smi lists %s" % (main, ", ".join("%d %s" % c[:2] for c in found)))
    if main is None and found:
        main = next((c[0] for c in found if "GTX 16" in c[1].upper()), found[0][0])
    shared = ["--backend", "cuda", "--device", "0", "--model", model(), "--ctx", str(a.ctx)]
    if what == "run":
        cmd = [BIN, "serve", "--gpu", *shared, "--addr", "%s:%d" % (os.environ.get("Q4_HOST", "127.0.0.1"), a.port), "--no-webui", "--alias", "qwen4"]
        for flag, value in (("--mtp", a.mtp), ("--parallel", a.parallel)):
            if value is not None:
                cmd += [flag, str(value)]
    else:
        cmd = [BIN, "calibrate", *shared, "--minutes", str(a.minutes)]
    extra = argv[cut + 1:]
    want = [("--kv", "q4")] if a.fast else []
    size = next((c[2] for c in found if c[0] == main), 0)
    if a.ctx >= LONG and 0 < size <= 8192:
        want += [x for x in (LONG_SMALL if what == "run" else LONG_SMALL_TUNE) if not (a.fast and x[0] == "--kv")]
    if what == "run":
        if a.fast or bridge:
            want.append(("--spec-type", "ngram-mod"))
        if a.mtp is None and (a.fast or bridge or specfit):
            want.append(("--mtp", "4" if specfit else "1"))
    for flag, value in want:
        if not any(x == flag or x.startswith(flag + "=") for x in extra):
            cmd += [flag, value]
    cmd += extra
    env = dict(os.environ)
    mine = {}
    if what == "run":
        if bridge:
            mine["STRATA_DRAFTBRIDGE"] = "1"
        if specfit:
            mine["STRATA_SPECFIT"] = "1"
        if a.fast and "STRATA_SNAP_DRAFTS" not in env:  # without it a draft from the context is no longer than --mtp
            mine["STRATA_SNAP_DRAFTS"] = "8"
        env.update(mine)
    if main is not None:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(main))
        print("card    : %d%s" % (main, next((" (%s)" % name for n, name, _ in found if n == main), "")))
    cuda = os.environ.get("CUDA_PATH", "")
    if not env.get("STRATA_NVRTC") and os.path.exists(cuda + "/lib/libnvrtc.so"):  # the engine compiles its kernels with NVRTC
        env["STRATA_NVRTC"] = cuda + "/lib/libnvrtc.so"
        env["LD_LIBRARY_PATH"] = ":".join(x for x in (cuda + "/lib", env.get("LD_LIBRARY_PATH")) if x)
    if mine:
        print("env     : %s" % " ".join("%s=%s" % x for x in mine.items()))
    print("command : %s" % " ".join(cmd), flush=True)
    if a.dry_run:
        return
    if not os.path.isfile(BIN):
        die("not built yet: bin/bun-engine rusting build")
    if not os.path.isfile(model()):
        die("no model at %s: bin/bun-engine download %s" % (model(), os.environ.get("QUANT_NAME", "UD-IQ3_XXS")))
    os.makedirs(STATE, exist_ok=True)
    os.chdir(STATE)  # whatever the server writes lands here
    os.execve(BIN, cmd, env)


if __name__ == "__main__":
    what, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("-h", [])
    if what == "build" and not rest:
        build()
    elif what in ("run", "tune"):
        start(rest, what)
    else:
        print(__doc__.strip())
        sys.exit(0 if what in ("-h", "--help") else 2)
