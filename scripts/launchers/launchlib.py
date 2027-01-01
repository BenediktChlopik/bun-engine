"""What cluster.py, muse.py, bantam_layers.py and draft_layer.py share: GGUF headers, the GPUs, llama.cpp's memory estimate, the CPU's speed."""
import functools
import glob
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from make_trunk_gguf import Reader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STR, ARR, FLOATS = 8, 9, (6, 12)
# DeepSeek V4.1 Flash, the smallest GSQ-RCO build (IQ1_S, 104 GB) and the Engram table that every build uses (111 GB): (file, bytes, SHA-256),
# the Hugging Face hub's of 28 December 2026. "bun-engine download deepseek" fetches them, "bun-engine rusting run --deepseek" runs them.
DEEPSEEK_REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
DEEPSEEK_DIR = os.environ.get("DEEPSEEK_DIR") or ROOT + "/models/deepseek"  # another disk: it is 214 GB
DEEPSEEK_ENGRAM = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
DEEPSEEK_FILES = tuple(("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-%05d-of-00005.gguf" % (i + 1), size, sha) for i, (size, sha) in enumerate((
    (5779749, "ff517301221edbf118db71da53ac416d99e2b0de1222eab9d75d633e1b44e3f2"),
    (20674880256, "57b587cdfea6fcb396cd8935a9accc7d696a062d7cf8c90e1861d28b364a806e"),
    (19119145088, "5579211f9f7efe8cbdeac62a7ddf322b614a2600f0dffb8a740be216036e30fe"),
    (39443632000, "888a290b3c3462187c3bd5ea44bc19c90c54f9e8decd8ebe8dad27ce1ec2e564"),
    (24596993728, "d7b32ac2e780d6fe4ccd9785c41d380df6c7b003d7d737f4f72c301152a15db8")))) + (
    (DEEPSEEK_ENGRAM, 110595290720, "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a"),)
# Qwen3.8-Flash-Next GSQ-RCO (issue #123), beside DeepSeek. Revision, sizes and SHA-256 as the pinned third_party/strata records them (terminal/setup.py,
# HF_REVISIONS and ISTA_FILES); not read from Hugging Face by us. "bun-engine download NAME" fetches one, "bun-engine start other NAME" runs it.
FLASH_NEXT_REPO = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
FLASH_NEXT_REVISION = "ed59f92082b1e93c0e96d60a8b11aab089b52f09"
FLASH_NEXT_DIR = os.path.abspath(os.path.expanduser(os.environ.get("FLASH_NEXT_DIR") or ROOT + "/models/flash-next"))  # another disk: 68 or 76 GB each
FLASH_NEXT_FILE = "Qwen3.8-Flash-Next-GSQ-RCO-%s-0000%d-of-00002.gguf"
# NAME: (quant, bytes and SHA-256 of the first part)
FLASH_NEXT = {"flash-next-iq2xs": ("IQ2_XS", 39225954592, "92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7"),
              "flash-next-iq3xxs": ("IQ3_XXS", 47039860096, "219ea929900dfa9ef091f3aa473fdba6874b65fcb36526d7d851ac9e95856d15")}
FLASH_NEXT_TABLE = (28800138432, "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113")  # the second part: the same for both
BLOCK = {0: 1024, 1: 512, 2: 144, 3: 160, 6: 176, 8: 272, 10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74, 18: 98, 20: 144, 21: 110, 22: 82, 23: 136,
         30: 512, 34: 54}  # tensor type -> bytes per 256 weights
SPEED = (("3060 ti", 448), ("3060", 360), ("2060 super", 448), ("2060", 336), ("1660 super", 336), ("1660 ti", 288), ("1660", 192))  # GB/s
LONG_SPIN = "2000"  # us: longer than the GPU needs for a layer, so the expert threads need not be woken up in every one


def say(*a):
    print(*a, flush=True)


def read_gguf(path):
    """({key: int or string}, [(tensor name, shape, type)]); arrays and floats are skipped"""
    kv, tensors = {}, []
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF" or r.u32() != 3:
            raise SystemExit("not a GGUF v3 file: " + path)
        n_tensors, n_kv = r.u64(), r.u64()
        for _ in range(n_kv):
            key, t = r.string().decode(), r.u32()
            raw, _ = r.value(t)
            if t == STR:
                kv[key] = raw[8:].decode(errors="replace")
            elif t != ARR and t not in FLOATS:
                kv[key] = int.from_bytes(raw, "little")
        for _ in range(n_tensors):
            name = r.string().decode()
            shape = [r.u64() for _ in range(r.u32())]
            tensors.append((name, shape, r.u32()))
            r.u64()
    return kv, tensors


def model_places():
    """folders where the files of a model may already be; only Q4_MODELS if that is set"""
    home = os.path.expanduser("~")
    if os.environ.get("Q4_MODELS"):
        return [p for p in [os.environ["Q4_MODELS"]] if os.path.isdir(p)]
    named = [ROOT + "/third_party/bantam/models/unsloth", ROOT + "/models"]
    usual = [os.getcwd(), home + "/models", home + "/.cache/huggingface/hub", home + "/.lmstudio/models", home + "/.cache/lm-studio/models",
             "/models", "/srv/models", "/opt/models", *sorted(glob.glob("/mnt/*/models"))]
    if os.environ.get("MODEL_PLACES") is not None:  # the tests, or a person who wants no search
        usual = [p for p in os.environ["MODEL_PLACES"].split(os.pathsep) if p]
    out = []
    for p in named + usual:
        if p and os.path.isdir(p) and os.path.realpath(p) not in [os.path.realpath(x) for x in out]:
            out.append(p)
    return out


@functools.lru_cache
def find_qwen(quant):
    """the folder with both files of this quant of Qwen4-35B-A3B, or None. Nothing is copied or changed"""
    name = "Qwen4-35B-A3B-%s-0000%%d-of-00002.gguf" % quant
    whole = lambda folder: all(os.path.isfile(os.path.join(folder, name % i)) and not os.path.exists(os.path.join(folder, name % i) + ".aria2") for i in (1, 2))
    for place in model_places():
        for depth in range(6):  # Hugging Face's cache: hub/models--unsloth--.../snapshots/COMMIT/UD-IQ3_XXS
            for file in sorted(glob.glob(os.path.join(glob.escape(place), *["*"] * depth, name % 1))):
                if whole(os.path.dirname(file)):
                    return os.path.dirname(file)
    return None


def field(kv, name, default=0):
    """a value whose key starts with the model's architecture"""
    return next((v for k, v in kv.items() if k.split(".", 1)[-1] == name), default)


def mib(name, shape, kind):
    if kind not in BLOCK:
        raise SystemExit("%s: tensor type %d is not supported here" % (name, kind))
    n = 1
    for d in shape:
        n *= d
    return n / 256 * BLOCK[kind] / 2**20


def ranges(layers):
    return "|".join(map(str, sorted(layers)))


def rpc(a):
    return ["--rpc", a.rpc] if a.rpc else []


def devices(a):
    """[(device, name, free MiB)], --vram applied"""
    out = subprocess.run([a.bin + "/llama-server"] + rpc(a) + ["--list-devices"], capture_output=True, text=True)
    text = out.stdout + out.stderr
    found = [(m[1], m[2].strip(), int(m[3])) for m in re.finditer(r"^\s*((?:CUDA|RPC)\d+): (.*) \(\d+ MiB, (\d+) MiB free\)", text, re.M)]
    if a.rpc and sum(d[0].startswith("RPC") for d in found) < len(a.rpc.split(",")):
        raise SystemExit("not every --rpc machine answers (or this build has no RPC: bin/bun-engine llama build --rpc)\n" + text)
    limit = dict(x.split("=") for x in a.vram.split(",")) if a.vram else {}
    return [(d, n, min(free, int(limit.get(d, free)))) for d, n, free in found]


def gpu_speed(name):
    """GB/s of the card's memory by its name; 0: not in the list"""
    return next((s for k, s in SPEED if k in name.lower()), 0)


def gpu_order(a):
    """all GPUs, the main one last: --main, or the fastest one of this machine"""
    gpus = devices(a)
    if not gpus:
        raise SystemExit("no GPU found")
    if a.main and a.main not in [d[0] for d in gpus]:
        raise SystemExit("--main %s: not one of %s" % (a.main, ", ".join(d[0] for d in gpus)))
    speed = lambda d: gpu_speed(d[1])
    main = next((d for d in gpus if d[0] == a.main), None) or max(gpus, key=lambda d: (d[0].startswith("CUDA"), speed(d), d[2]))
    return [d for d in gpus if d is not main] + [main]


def spare(a, order, args, draft):
    """MiB left on every GPU with these llama.cpp options; draft: MiB of the draft model on the main GPU"""
    r = subprocess.run([a.bin + "/llama-fit-params", *args, "-m", a.model, "--fit-print", "on"], capture_output=True, text=True)
    used = {m[1]: int(m[2]) + int(m[3]) + int(m[4]) for m in re.finditer(r"^(\S+) (\d+) (\d+) (\d+)\s*$", r.stdout, re.M)}
    if not any(d[0] in used for d in order):
        raise SystemExit("llama-fit-params failed:\n" + r.stdout[-800:] + r.stderr[-1500:])
    slack = 650 + a.ub // 8 + a.ctx // 2048  # Bantam's reserve for the CUDA context and graphs (lab notebook 5.20)
    global parts, host_kv  # of the last call. host_kv: MiB of KV cache in RAM. parts, per GPU: (weights, KV cache, buffers, reserve, draft model) in MiB
    host_kv = next((int(m) for m in re.findall(r"^Host \d+ (\d+) \d+\s*$", r.stdout, re.M)), 0)
    parts = [(*(int(x) for x in m), slack, int(draft) if d is order[-1] else 0)
             for d in order for m in re.findall(r"^%s (\d+) (\d+) (\d+)\s*$" % re.escape(d[0]), r.stdout, re.M)[:1] or [(0, 0, 0)]]
    return [d[2] - used.get(d[0], 0) - slack - (int(draft) if d is order[-1] else 0) for d in order]


def gpu_programs():
    """the programs that hold video memory, one line each as nvidia-smi names them; desktop programs are not in this list"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_name,pid,process_name,used_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


def largest(lo, hi, fits):
    """the largest n in lo .. hi for which fits(n), if every smaller one fits too (lo is not tried)"""
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def shares_time(bin_dir):
    """is patches/llama.cpp/02 (equal time for all users) in this build?"""
    for f in os.scandir(bin_dir):
        if "server" in f.name and f.is_file():
            with open(f.path, "rb") as x:
                if b"LLAMA_FAIR_PROMPT" in x.read():
                    return True
    return False


def has_option(bin_dir, flag):
    """does this llama-server know the option? e.g. --kv-full-host of patches/llama.cpp/04"""
    try:
        r = subprocess.run([os.path.join(bin_dir, "llama-server"), "--help"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return flag in r.stdout + r.stderr


def draft_mib(path, ctx, ub, users=1):
    """VRAM of a DFlash2 draft model: its file, its KV cache (q4_0) and room for its graph; ctx: of all users together"""
    kv, _ = read_gguf(path)
    window = field(kv, "attention.sliding_window")
    cells = users * min(ctx // users, window + ub) if window else ctx
    heads = field(kv, "attention.head_count_kv") or field(kv, "attention.head_count", 8)
    size = field(kv, "attention.key_length", 128) + field(kv, "attention.value_length", 128)
    return os.path.getsize(path) / 2**20 + field(kv, "block_count", 5) * heads * size * cells * 18 / 32 / 2**20 + 200


def cpu_speed(plugin, threads, tokens=1):
    """GB/s of Q4_K weights that the CPU works through in a step of `tokens` tokens: CPU_BW, or measured now; None: neither is possible"""
    if os.environ.get("CPU_BW", "auto") != "auto":
        return float(os.environ["CPU_BW"])
    try:
        r = subprocess.run([os.path.join(os.path.dirname(plugin), "tf_cpu_speed"), str(threads), str(tokens)], capture_output=True, text=True, timeout=60, check=True)
        return float(r.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def board_env(a, threads, busy_cpu):
    """environment of the plugin; busy_cpu: llama.cpp computes layers on the CPU, so our threads must get out of its way between two layers"""
    env = dict(GGML_BACKEND_PATH=a.plugin, BUN_ENGINE_THREADS=str(threads), BUN_ENGINE_FPGA="%s --fpga-cards %d" % (os.environ.get("BUN_ENGINE_FPGA") or "--fpga", a.cards))
    if not busy_cpu:
        env["BUN_ENGINE_SPIN_US"] = os.environ.get("BUN_ENGINE_SPIN_US") or LONG_SPIN
    return env


def common_options(ap):
    for x in ("bin", "model", "plugin"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--cards", type=int, default=0)
    ap.add_argument("--threads", default="4")
    ap.add_argument("--rpc", default="")
    ap.add_argument("--main", default="")
    ap.add_argument("--vram", default="")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="8080")
    ap.add_argument("--dry-run", action="store_true")


def split_extra():
    """(our options, options after "--" for llama-server)"""
    argv = sys.argv[1:]
    return (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])


def dflash_args(a, device, n=3):
    """n: drafted tokens per step, unless DFLASH_N says otherwise"""
    return ["-md", a.dflash, "-ngld", "all", "-devd", device, "-ctkd", "q4_0", "-ctvd", "q4_0", "--spec-draft-n-max", os.environ.get("DFLASH_N", str(n))]


# llama-server alone keeps up to 8 GiB of earlier chats and 32 snapshots of the running one in RAM. Here 1 GiB (the last chat always stays) and 8
# snapshots, one every 8192 tokens; options behind "--" override it
CACHE_ARGS = ["--cache-ram", "1024", "--ctx-checkpoints", "8"]


def start(a, cmd, env):
    say("command : " + " ".join(cmd))
    if not a.dry_run:
        os.execvpe(cmd[0], cmd, env)
