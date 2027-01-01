"""RustingStrata: where the engine, its builds and the model files are, the cards of this PC, and building.
A part of rusting.py, which is the file to start and to import."""

import contextlib
import os
import re
import shutil
import subprocess

import binaries
import engines
import qwen4_files
from launchlib import DEEPSEEK_DIR, DEEPSEEK_ENGRAM, DEEPSEEK_FILES, find_qwen, FLASH_NEXT, FLASH_NEXT_DIR, FLASH_NEXT_FILE

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
SRC = os.environ.get("RUSTING_SRC") or STATE + "/src"  # RUSTING_SRC: a source folder of your own, taken as it is; else the recorded commit with patches/rustingstrata (scripts/engines.py)
BIN = os.environ.get("RUSTING_BIN") or STATE + "/target/release/rustingstrata"
# A second build beside it, for every CPU with AVX2 (x86-64-v3) where the first is for this PC's own CPU: "rusting build --any-cpu", "rusting run --build any".
# On an i5-10400 the engine's own target-cpu=native was 22 % slower than x86-64-v3 (github.com/nicoloproietti/qwen4-gtx1660); "rusting tune" compares the two
ANY = STATE + "/target-any/release/rustingstrata"
BOARDS_BUILD = STATE + "/boards"
BOARDS = os.environ.get("RUSTING_BOARDS_LIB") or BOARDS_BUILD + "/libbun-engine-experts.so"  # patches/tritfabric/05
LOOPS = os.environ.get("RUSTING_LOOPS") or ROOT + "/models/loops"  # its folders 2 and 3: a loop adapter each (patch 27)
# Qwen4's image reader, a file of its own: from "download vision", or the one of the AitherZeal model (the same file)
VISION = [ROOT + "/models/" + folder + "/mmproj-Qwen4-35B-A3B-Q8_0.gguf" for folder in ("vision", "qwen4-ternary")]
MUSE = ROOT + "/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf"  # "download muse"; MUSE_MODEL: another file
MUSE_WINDOW = 65536  # tokens, where the RAM is small: the engine keeps Muse's window in 32 bits, 1.7 GB for so many
OTHER_WINDOW = 8192  # tokens for "--other FILE" without --ctx
MUSE_MARGIN = 300  # MiB of each card that Muse's weights leave free; the engine itself would fill the last one to the brim

NEEDS = (1, 95)  # rust-version in its Cargo.toml


def say(*a):
    print(*a, flush=True)


def die(text):
    raise SystemExit("rusting: " + text)


def use_model(name):
    """--model NAME: from here on model() is that file. NAME: a .gguf file (such as "get LINK" fetches), one of scripts/launchers/qwen4_files.py
    ("abliterated"), else a quant as QUANT_NAME takes it"""
    if name and name.endswith(".gguf"):
        os.environ["RUSTING_MODEL"] = os.path.abspath(os.path.expanduser(name))
        if not os.path.isfile(os.environ["RUSTING_MODEL"]):
            die("no such file: %s" % os.environ["RUSTING_MODEL"])
    elif name:
        os.environ["QUANT_NAME"] = qwen4_files.quant(name)
        os.environ.pop("RUSTING_MODEL", None)  # what is asked for by name wins over a file from the environment


def model():
    if os.environ.get("RUSTING_MODEL"):
        return os.environ["RUSTING_MODEL"]
    quant = os.environ.get("QUANT_NAME", "UD-IQ3_XXS")
    folder = os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth"
    name = "/Qwen4-35B-A3B-%s-00001-of-00002.gguf" % quant
    usual = "%s/%s" % (folder, quant)
    return (usual if os.path.isfile(usual + name) else find_qwen(quant) or usual) + name


def image_reader(wanted=None):
    """the engine's --mmproj for "--vision WANTED": a file, "none", or None without one (the engine then looks beside the model)"""
    wanted = wanted or os.environ.get("RUSTING_VISION")
    if wanted:
        return "none" if wanted == "off" else os.path.abspath(os.path.expanduser(wanted))
    return next((f for f in VISION if os.path.isfile(f)), None)


def deepseek():
    """(first file of DeepSeek, its Engram table)"""
    first = os.environ.get("DEEPSEEK_MODEL") or DEEPSEEK_DIR + "/" + DEEPSEEK_FILES[0][0]  # RUSTING_MODEL is Qwen4's
    return first, os.path.join(os.path.dirname(first), DEEPSEEK_ENGRAM)


def flash_next_file(name):
    """"--other NAME": the first part of a Flash-Next file of "download NAME"; any other word is a file as it is"""
    return FLASH_NEXT_DIR + "/" + FLASH_NEXT_FILE % (FLASH_NEXT[name][0], 1) if name in FLASH_NEXT else name


def muse():
    return os.environ.get("MUSE_MODEL") or MUSE


def muse_env(a, use, env):
    """what the engine reads about Muse: the threads, and with several cards how much of its weights each one takes before the next has its turn"""
    import dual
    out = {"RAYON_NUM_THREADS": str(a.threads or len(dual.cores()))}
    if len(use) > 1:  # below what the margin leaves, or the engine would never go on to the next card
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
            free = {int(x.split(",")[0]): int(x.split(",")[1]) for x in r.stdout.splitlines() if x.strip()}
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            free = {}
        room = min(free.get(n, size) for n, _, size in use[:-1]) - (a.vram_margin or MUSE_MARGIN) - 300
        out["STRATA_DS_ROOM_GB"] = "%.2f" % (max(room, 0) * 2**20 / 1e9)
    return {k: v for k, v in out.items() if k not in env}


def cards():
    """[(number as nvidia-smi counts, name, MiB)]"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = ([y.strip() for y in x.split(",")] for x in r.stdout.splitlines())
    return [(int(p[0]), p[1], int(p[2])) for p in rows if len(p) == 3 and p[0].isdigit() and p[2].isdigit()]


def build(again=False):
    """from another PC of the pool if one has this version, else compiled here, for all of them (scripts/binaries.py)"""
    if os.environ.get("RUSTING_SRC"):
        return compile_here(False)
    engines.ready("rustingstrata")  # first: it saves edits, which make another version
    if not binaries.build("rusting", compile_here, again):
        print("built   : %s/target/release/rustingstrata" % STATE)
    if os.path.isfile(ANY) and any_build():  # the second build follows the source too
        build_any()


def build_any():
    """the same source for every CPU with AVX2, beside the usual build"""
    if not os.environ.get("RUSTING_SRC"):
        engines.ready("rustingstrata")  # as build() does: it saves edits, which make another version
    compile_here(True, beside=True)


def any_build():
    """why the second build cannot be used; "": it can"""
    if not os.path.isfile(ANY):
        return "there is no build for every CPU yet"
    try:
        with open(ANY + ".made-of") as f:
            made = f.read().strip()
    except OSError:
        made = ""
    return "" if os.environ.get("RUSTING_SRC") or made == binaries.wanted("rusting") else "the build for every CPU is older than the source"


def native_build():
    """is the usual build made for this PC's own CPU? (One that the pool shares is for every CPU already)"""
    note = binaries.read_note("rusting")
    return os.path.isfile(BIN) and not (note or {}).get("any")


def compile_here(any_cpu, beside=False):
    """any_cpu: also for the CPUs of other PCs.   beside: into the folder of the second build, which no other PC takes"""
    cargo = shutil.which("cargo") or die("no cargo: on NixOS run this inside nix-shell shell-rusting.nix, elsewhere install Rust 1.95 or newer")
    out = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout if shutil.which("rustc") else ""
    found = re.match(r"rustc (\d+)\.(\d+)", out)
    if found and (int(found[1]), int(found[2])) < NEEDS:
        die("%s is too old, it wants %d.%d or newer (NixOS: nix-shell shell-rusting.nix)" % ((out.strip(),) + NEEDS))
    if not os.environ.get("RUSTING_SRC"):
        engines.checkout("rustingstrata", SRC)
    target = os.path.dirname(os.path.dirname(ANY)) if beside else STATE + "/target"
    if beside and os.path.exists(ANY + ".made-of"):
        os.remove(ANY + ".made-of")
    if not beside:
        binaries.drop_note("rusting")
    env = dict(os.environ)
    if any_cpu:
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " " + binaries.ANY_CPU_RUST).strip()  # takes the place of target-cpu=native
    # from inside the folder, so that its .cargo/config.toml (target-cpu=native) counts; --locked: only the listed versions
    built = target + "/release/rustingstrata"
    with contextlib.nullcontext() if os.environ.get("RUSTING_SRC") else binaries.timed("rusting", built, ["every CPU"] if any_cpu else []):
        if subprocess.call([cargo, "build", "--release", "--locked", "--target-dir", target], cwd=SRC, env=env):
            die("the build failed (see above)")
    if beside:
        os.makedirs(os.path.dirname(ANY), exist_ok=True)
        with open(ANY + ".made-of", "w") as f:
            f.write("" if os.environ.get("RUSTING_SRC") else binaries.wanted("rusting"))
    elif not os.environ.get("RUSTING_SRC"):
        binaries.write_note("rusting", any_cpu)
    print("built   : %s/release/rustingstrata%s" % (target, "   (\"rusting tune\" compares it with the usual build; by hand: rusting run --build any)" if beside else ""))


def build_boards():
    """the board code of third_party/tritfabric as a library that the engine loads"""
    for tool in ("clang++", "cmake", "ninja"):
        shutil.which(tool) or die("no %s: on NixOS run this inside nix-shell, elsewhere install clang, cmake and ninja-build" % tool)
    source = ROOT + "/runs/tritfabric"  # as "bun-engine llama build" has it
    engines.ready("tritfabric")
    engines.checkout("tritfabric", source)
    for cmd in (["cmake", "-S", source + "/host", "-B", BOARDS_BUILD, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=clang++"],
                ["ninja", "-C", BOARDS_BUILD, "bun-engine-experts"]):
        if subprocess.call(cmd):
            die("the build failed (see above)")
    print("built   : %s/libbun-engine-experts.so" % BOARDS_BUILD)


def board_env(n, env):
    """what the engine needs for N boards. The pool says in BUN_ENGINE_FPGA which ones are ours (--fpga-first)"""
    given = env.get("BUN_ENGINE_FPGA", "").split()
    if not any(x in ("--fpga", "--fpga-mock", "--fpga-mock-dsp") for x in given):
        given.insert(0, "--fpga")
    if "--fpga-cards" in given:
        i = given.index("--fpga-cards")
        given[i:i + 2] = []
    return {"STRATA_BOARDS": BOARDS, "BUN_ENGINE_FPGA": " ".join(given + ["--fpga-cards", str(n)])}
