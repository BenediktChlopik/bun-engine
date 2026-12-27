#!/usr/bin/env python3
"""Qwen4-35B-A3B on RustingStrata (third_party/rustingstrata, by Vasyl Trefilov), a second engine for the GTX 1660 and RTX 2060.

usage: scripts/bantam.sh rusting build                  compile it (Rust 1.95 or newer; on NixOS: nix-shell shell-rusting.nix)
       scripts/bantam.sh rusting run [options] [-- engine options]
       --main N      the card, as nvidia-smi counts (default: the first GTX 16, else the first card)
       --ctx N       window in tokens (16384)      --port N      (8080)
       --mtp N       draft N tokens a step (without it the engine decides)
       --parallel N  requests answered at once     --dry-run     only show the command
       --fast        smaller KV cache (--kv q4), 1 MTP draft and drafts from the context (--spec-type ngram-mod), up to 8
                     tokens long (STRATA_SNAP_DRAFTS=8, costs some VRAM); what you give yourself wins. Answers can differ
                     slightly, and nobody has measured it here. "tune --fast" tunes with the same KV.
       --bridge      DraftBridge: longer drafts where the answer repeats text of the prompt or itself (edits, code). Sets
                     STRATA_DRAFTBRIDGE=1, --spec-type ngram-mod and, without --mtp, 1 MTP draft. Not measured.
       --specfit     SpecFit, chain form: each step checks only as many drafts as are likely to pay off. Sets STRATA_SPECFIT=1
                     and, without --mtp, 4 MTP drafts. Not measured.
       scripts/bantam.sh rusting tune [--main N] [--ctx N] [--minutes N (30, 0 = no limit)] [--dry-run] [-- calibrate options]
                     like "strata tune": RustingStrata's "calibrate" tries prefill chunks, draft counts and CPU threads on this PC
                     and keeps the fastest in ~/.cache/rusting_strata/, which "rusting run" then reads by itself (--mtp still wins).
                     Use the same --ctx and --main as for "run"; engine options such as --kv q4 go behind "--" in both.
The model is the one of "scripts/bantam.sh download UD-IQ3_XXS" (QUANT_NAME picks another quant, RUSTING_MODEL another file).
The server listens on 127.0.0.1 only, without its web page. Never run on a card of this project.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = ROOT + "/third_party/rustingstrata"
STATE = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
BIN = os.environ.get("RUSTING_BIN") or STATE + "/target/release/rustingstrata"
NEEDS = (1, 95)  # rust-version in its Cargo.toml


def die(text):
    raise SystemExit("rusting: " + text)


def model():
    if os.environ.get("RUSTING_MODEL"):
        return os.environ["RUSTING_MODEL"]
    quant = os.environ.get("QUANT_NAME", "UD-IQ3_XXS")
    folder = os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth"
    return "%s/%s/Qwen4-35B-A3B-%s-00001-of-00002.gguf" % (folder, quant, quant)


def cards():
    """[(number as nvidia-smi counts, name)]"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = (x.split(",", 1) for x in r.stdout.splitlines())
    return [(int(p[0]), p[1].strip()) for p in rows if len(p) == 2 and p[0].strip().isdigit()]


def build():
    cargo = shutil.which("cargo") or die("no cargo: on NixOS run this inside nix-shell shell-rusting.nix, elsewhere install Rust 1.95 or newer")
    out = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout if shutil.which("rustc") else ""
    found = re.match(r"rustc (\d+)\.(\d+)", out)
    if found and (int(found[1]), int(found[2])) < NEEDS:
        die("%s is too old, it wants %d.%d or newer (NixOS: nix-shell shell-rusting.nix)" % ((out.strip(),) + NEEDS))
    target = STATE + "/target"
    # from inside the folder, so that its .cargo/config.toml (target-cpu=native) counts; --locked: only the listed versions
    if subprocess.call([cargo, "build", "--release", "--locked", "--target-dir", target], cwd=SRC):
        die("the build failed (see above)")
    print("built   : %s/release/rustingstrata" % target)


def start(argv, what):
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(prog="scripts/bantam.sh rusting " + what, allow_abbrev=False)
    ap.add_argument("--main", type=int)
    ap.add_argument("--ctx", type=int, default=16384)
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
    if main is not None and found and main not in [n for n, _ in found]:
        die("no card %d; nvidia-smi lists %s" % (main, ", ".join("%d %s" % c for c in found)))
    if main is None and found:
        main = next((n for n, name in found if "GTX 16" in name.upper()), found[0][0])
    shared = ["--backend", "cuda", "--device", "0", "--model", model(), "--ctx", str(a.ctx)]
    if what == "run":
        cmd = [BIN, "serve", "--gpu", *shared, "--addr", "127.0.0.1:%d" % a.port, "--no-webui", "--alias", "qwen4"]
        for flag, value in (("--mtp", a.mtp), ("--parallel", a.parallel)):
            if value is not None:
                cmd += [flag, str(value)]
    else:
        cmd = [BIN, "calibrate", *shared, "--minutes", str(a.minutes)]
    extra = argv[cut + 1:]
    want = [("--kv", "q4")] if a.fast else []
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
        print("card    : %d%s" % (main, next((" (%s)" % name for n, name in found if n == main), "")))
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
        die("not built yet: scripts/bantam.sh rusting build")
    if not os.path.isfile(model()):
        die("no model at %s: scripts/bantam.sh download %s" % (model(), os.environ.get("QUANT_NAME", "UD-IQ3_XXS")))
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
