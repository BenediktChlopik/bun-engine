"""bin/bun-engine, what its commands do in this terminal: where llama.cpp and the boards' files are, running a program, and building.
State is in runs/bantam.

Each of these commands ends the tool: it replaces itself with the program it starts, or exits with that program's code."""

import os
import re
import shutil
import signal
import subprocess
import sys

import script_folders
from cli_base import binaries_module, die, engines, rel, ROOT, say

BANTAM = ROOT + "/third_party/bantam"  # the git submodule with Bantam's planner (run.sh) and model download
BOARDS = ROOT + "/runs/tritfabric"  # bun-engine's own engine and what drives the boards: third_party/tritfabric's commit with patches/tritfabric
LLAMA = ROOT + "/runs/llama.cpp"  # the one llama.cpp: third_party/llama.cpp's commit with patches/llama.cpp (scripts/engines.py)
BUILD = ROOT + "/build-bantam"
RUNS = ROOT + "/runs/bantam"
PLUGIN = BUILD + "/libggml-bun-engine.so"  # the boards' plugin, built against that llama.cpp
QUANT = "AitherZeal"  # the name under which Bantam's run.sh finds the trunk file
TRUNK = "%s/models/%s/Qwen4-35B-A3B-%s-00001-of-00002.gguf" % (RUNS, QUANT, QUANT)
MUSE_DIR = ROOT + "/models/muse-glimmer-1.5"
# muse --fast, for the most tok/s on one 12 GB card: ISTA-DASLab's GSQ-RCO IQ3_XXS and a small DFlash2 draft model (ARRANCORE's L3)
MUSE_FAST = MUSE_DIR + "/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
MUSE_DRAFT_SMALL = MUSE_DIR + "/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf"
MUSE_DRAFT_Q4K = MUSE_DIR + "/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"


def env(name, default=""):
    """a variable of the shell; empty counts as not set"""
    return os.environ.get(name) or default


def script_path(name):
    """a file of scripts/, whichever folder it is in, or one of benchmarks/, where everything lies that measures or estimates"""
    return script_folders.where(name) or "%s/benchmarks/%s" % (ROOT, name)


def executable(file):
    return os.path.isfile(file) and os.access(file, os.X_OK)


def become(cmd, **more):
    """this process turns into cmd (same pid: "start" and "stop" keep hold of it)"""
    sys.stdout.flush()
    sys.stderr.flush()
    for sig in (signal.SIGPIPE, signal.SIGXFSZ):  # Python ignores them; the program that takes over must not
        signal.signal(sig, signal.SIG_DFL)
    try:
        os.execvpe(cmd[0], cmd, dict(os.environ, **more))
    except OSError as error:
        die("cannot start %s: %s" % (cmd[0], error.strerror))


def python(name, args, **more):
    become(["python3", script_path(name)] + args, **more)


def call(cmd, **kwargs):
    """runs cmd; if it fails, so does the command, with its code"""
    sys.stdout.flush()
    try:
        done = subprocess.run(cmd, **kwargs)
    except OSError as error:
        die("cannot start %s: %s" % (cmd[0], error.strerror))
    if done.returncode:
        sys.exit(done.returncode if done.returncode > 0 else 128 - done.returncode)
    return done


def output(cmd):
    return call(cmd, stdout=subprocess.PIPE, text=True).stdout.strip()


def vfio_cards():
    def text(file):
        try:
            with open(file) as f:
                return f.read().strip()
        except OSError:
            return ""
    pci = "/sys/bus/pci/devices"
    return sum(1 for d in (os.listdir(pci) if os.path.isdir(pci) else [])
               if text(pci + "/" + d + "/vendor") == "0x1172" and text(pci + "/" + d + "/device") == "0xe003"
               and os.path.basename(os.path.realpath(pci + "/" + d + "/driver")) == "vfio-pci")


def cards():
    """boards to use: CARDS, else all that are bound to vfio-pci"""
    n = env("CARDS") or str(vfio_cards())
    if n not in "012345678" or len(n) != 1:
        die("CARDS must be 0..8")
    return int(n)


def cpus():
    return str(len(os.sched_getaffinity(0)))


def threads():
    """CPU threads of the expert path: THREADS, else one per core"""
    if env("THREADS"):
        return env("THREADS")
    try:
        lines = subprocess.run(["lscpu", "-p=core,socket"], stdout=subprocess.PIPE, text=True).stdout.split("\n")
    except OSError:
        lines = []
    return str(len({x for x in lines if x and not x.startswith("#")}) or os.cpu_count())


def gguf_model():
    return env("MODEL") or env("BUN_ENGINE_MODEL") or ROOT + "/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"


def images():
    return env("IMAGES") or "%s/runs/fpga-images-experts-%d" % (ROOT, cards())


def llama_bin():
    return env("Q4_BIN") or LLAMA + "/build/bin"


def ud_models():
    return env("Q4_MODELS") or BANTAM + "/models/unsloth"


def ud_file(quant):
    return "%s/%s/Qwen4-35B-A3B-%s-00001-of-00002.gguf" % (ud_models(), quant, quant)


def dflash_file():
    return env("DFLASH_MODEL") or ud_models() + "/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"


def hotness():
    """The ranking only decides which experts stay on the CPU when they do not all fit (one board). From two boards on every
    expert is resident. Without a measured one every layer keeps the same number on the board, so that both work at the same time."""
    if env("HOTNESS"):
        if not os.path.isfile(env("HOTNESS")):
            die("HOTNESS=%s not found" % env("HOTNESS"))
        return env("HOTNESS")
    file = ROOT + "/runs/oracle/hotness_3domain.json"
    if os.path.isfile(file):
        return file
    file = RUNS + "/hotness_even.json"
    os.makedirs(RUNS, exist_ok=True)
    call(["python3", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import script_folders; import board; board.even(sys.argv[2])", ROOT + "/scripts", file])
    if cards() == 1:
        print("note: no measured expert ranking: the CPU keeps 32 % of the experts of every layer, picked at random", file=sys.stderr)
    return file


def need_submodule():
    if not os.path.isfile(BANTAM + "/run.sh"):
        call(["git", "-C", ROOT, "submodule", "update", "--init", "third_party/bantam"])


def boards_source(folder):
    """the source of bun-engine's own engine, fetched and patched, to be built in that folder"""
    e = engines()
    e.ready("tritfabric")
    e.checkout("tritfabric", BOARDS)
    source, cache = BOARDS + "/host", folder + "/CMakeCache.txt"
    if os.path.exists(cache):
        with open(cache) as f:
            if "CMAKE_HOME_DIRECTORY:INTERNAL=%s\n" % source not in f.read():  # from when the source was host/: cmake refuses the folder
                shutil.rmtree(folder)
    return source


def build_host(folder, llama, *targets):
    """our side, built against that llama.cpp"""
    call(["cmake", "-S", boards_source(folder), "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=clang++",
          "-DBUN_ENGINE_BANTAM_LLAMA=" + llama], stdout=subprocess.DEVNULL)
    call(["ninja", "-C", folder, "ggml-bun-engine", "tf_cpu_speed", *targets])


def build_plugin():
    build_host(BUILD, LLAMA, "fpga_pack_weights")


def check_plugin(quiet=False, binary=None, plugin=PLUGIN):
    """llama.cpp skips a backend that does not match its ABI version, so ask it which devices it really has"""
    binary = binary or llama_bin()

    def no(*lines):
        print(*lines, sep="\n", file=sys.stderr)
        return False
    if not executable(binary + "/llama-server"):
        return no("llama.cpp is not built (bun-engine llama build)")
    if not os.path.isfile(plugin):
        return no("the plugin is not built (bun-engine llama build)")
    sys.stdout.flush()
    try:
        out = subprocess.run([binary + "/llama-server", "--list-devices"], env=dict(os.environ, GGML_BACKEND_PATH=plugin),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace").stdout.rstrip("\n")
    except OSError as error:
        out = str(error)
    if not re.search(r"(?m)^ *BUN_ENGINE:", out):
        return no(out, "this llama.cpp build does not accept the bun-engine backend")
    if not quiet:
        say("\n".join(x for x in out.split("\n") if re.match(r" *[A-Z_]*[0-9]*:", x)))
    return True


# the cmake switches that compile_llama sets itself
OUR_SWITCHES = ("GGML_CUDA", "GGML_CUDA_FORCE_MMQ", "GGML_RPC", "LLAMA_BUILD_TESTS", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_BUILD_TYPE",
                "CMAKE_BUILD_RPATH_USE_ORIGIN")


def own_cmake_options():
    """the switches of your own in the CMakeCache of the usual llama.cpp build, which cmake keeps there: those that differ from the default that
    llama.cpp writes as plain ON or OFF, and those that nothing declares. A build in another folder would not have them"""
    def text(file):
        try:
            with open(file, errors="replace") as f:
                return f.read()
        except OSError:
            return ""
    cache = text(LLAMA + "/build/CMakeCache.txt")
    sources = text(LLAMA + "/CMakeLists.txt") + "\n" + text(LLAMA + "/ggml/CMakeLists.txt")
    default = dict(re.findall(r'(?m)^\s*option\s*\(\s*(\w+)\s+"[^"]*"\s+(ON|OFF)\s*\)', sources))
    ours = OUR_SWITCHES + (("GGML_NATIVE",) if "CMAKE_BUILD_RPATH_USE_ORIGIN:" in cache else ())  # a build for every CPU has both
    own = []
    for name, kind, value in re.findall(r"(?m)^([A-Za-z]\w*):(\w+)=(.*)$", cache):
        on = value.strip().upper() in ("ON", "1", "TRUE", "YES", "Y")
        if name not in ours and (kind == "UNINITIALIZED" or kind == "BOOL" and name in default and on != (default[name] == "ON")):
            own.append(name)
    return own


def compile_llama(args, any_cpu=False, sm75=False):
    """any_cpu: also for the CPUs of other PCs (scripts/binaries.py). sm75: sm_75 code for an RTX 20 in place of the Pascal code (--rtx20, the cards
    already checked). A GTX 16 needs the Pascal code: without it, it reads far slower"""
    cpu_only, binaries = "-DGGML_CUDA=OFF" in args, binaries_module()
    if not cpu_only and not shutil.which("nvcc"):
        die("no nvcc (the CUDA toolkit): on NixOS run this inside nix-shell; without a GPU add -DGGML_CUDA=OFF")
    need_submodule()  # "run" is planned by Bantam's run.sh
    engines().checkout("llama.cpp", LLAMA)
    sm75 = sm75 and not cpu_only
    # FORCE_MMQ and 61: the Pascal code for a GTX 16. 80: RTX 30 and newer
    cuda = [] if cpu_only else ["-DGGML_CUDA=ON", "-DGGML_CUDA_FORCE_MMQ=ON", "-DCMAKE_CUDA_ARCHITECTURES=%d-virtual;80-virtual" % (75 if sm75 else 61)]
    binaries.drop_note("llama.cpp")
    movable = ["-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON"] if env("BUN_ENGINE_STAGED") else []  # "update" builds beside and moves build/bin
    with binaries.timed("llama.cpp", LLAMA + "/build/bin/llama-server", args + (["every CPU"] if any_cpu else [])):
        call(["cmake", "-B", LLAMA + "/build", "-S", LLAMA, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_RPC=ON", "-DLLAMA_BUILD_TESTS=OFF", *cuda,
              *movable, *(binaries.ANY_CPU_CMAKE if any_cpu else []), *args])
        call(["cmake", "--build", LLAMA + "/build", "-j", cpus(), "--target",
              "llama-server", "tandem-server", "llama-cli", "llama-fit-params", "llama-quantize", "ggml-rpc-server"])
    call([LLAMA + "/build/bin/llama-server", "--list-devices"])
    # always noted: "autoupdate" has to know what it was made of. Only an any-CPU build runs elsewhere and goes to other PCs (binaries.movable)
    binaries.write_note("llama.cpp", any_cpu, sm75)


def build(args):
    """the one llama.cpp and the boards' plugin; --again, --rtx20; further words are cmake options (--rpc: always built now)"""
    args = [x for x in args if x != "--rpc"]
    again, rtx20 = "--again" in args, "--rtx20" in args
    args = [x for x in args if x not in ("--again", "--rtx20")]
    if "--arch72" in args:  # a GTX 16: sm_72 code in place of the Pascal code, from one user's report with an LLM; not measured by us
        args = [x for x in args if x != "--arch72"] + ["-DCMAKE_CUDA_ARCHITECTURES=72-virtual;80-virtual"]
    engines().ready("llama.cpp")
    if args:  # cmake options of your own: for this PC alone
        sm75 = rtx20 and binaries_module().rtx() == "20"
        if rtx20 and not sm75:
            say("note    : --rtx20 left out: it needs an RTX 20, and no GTX 16, older card or silent nvidia-smi")
        compile_llama(args, sm75=sm75)
    elif not binaries_module().build("llama.cpp", lambda any_cpu, sm75: compile_llama([], any_cpu, sm75), again, rtx20):
        say("built   : %s (the plugin for the boards: build --again)" % rel(LLAMA + "/build/bin"))
        return
    if not shutil.which("clang++"):
        say("note: no clang++, so no FPGA plugin; without boards (CARDS=0) it is not needed")
        return
    try:
        build_plugin()
    except SystemExit:  # seen on NixOS: cmake finds no Threads. The engine itself is built.
        if os.path.exists(PLUGIN):
            os.remove(PLUGIN)
        say("note: the FPGA plugin did not build (message above; details: build-bantam/CMakeFiles/CMakeConfigureLog.yaml).")
        say("note: without boards (CARDS=0) it is not needed.")
        return
    sys.exit(0 if check_plugin() else 1)


def split_model(args):
    if not os.path.isfile(gguf_model()):
        die("model not found: %s (set MODEL=...)" % gguf_model())
    os.makedirs(os.path.dirname(TRUNK), exist_ok=True)
    python("make_trunk_gguf.py", [gguf_model(), TRUNK])


def pack(args):
    n = cards()
    if not n:
        die("no board bound to vfio-pci; set CARDS=N")
    if not executable(BUILD + "/fpga_pack_weights"):
        die("not built (bun-engine llama build)")
    none = [x for part in ("hc-down", "hc-up", "q4k", "q6k", "lm", "bf16", "f32") for x in ("--%s-fpga-frac" % part, "0")]
    become([BUILD + "/fpga_pack_weights", "--model", gguf_model(), "--hotness", hotness(), "--out-dir", images(), "--cards", str(n), *none, *args])


def of_script(name, *first, with_cards=False):
    """a command that is a script of its own"""
    def run(args):
        n = cards()
        python(name, list(first) + args, **({"CARDS": str(n)} if with_cards else {}))
    return run


def engine_built():
    return executable(llama_bin() + "/llama-server")
