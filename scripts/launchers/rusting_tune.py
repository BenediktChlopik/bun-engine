"""scripts/launchers/rusting.py tune and check: the tuning of Strata (strata_tune.py) for RustingStrata, with the settings that this engine has"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import pools  # noqa: E402
import rusting as R

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/benchmarks")
from bench_tps import ask, lines  # noqa: E402
import math_bench  # noqa: E402
from rusting import die, say  # noqa: E402
from strata_tune import TEXTS, joined  # noqa: E402
from tries import COLD, Saved, conditions, mean, reached, stamp, stoppable, turn  # noqa: E402
from tune import free_port, run_once  # noqa: E402

LAUNCH = [R.ROOT + "/bin/bun-engine", "rusting", "run"]
KEEP = ("QUANT_NAME", "Q4_MODELS", "Q4_HOST", "RUSTING_DIR", "RUSTING_BIN", "RUSTING_MODEL")
START = R.STATE + "/start-tuned.sh"
START_USERS = R.STATE + "/start-tuned-users.sh"  # "start rusting --users N"
CHUNKS = ("1024", "2048", "4096", "dynamic")  # tokens of a prompt read at once: bigger loads the experts less often and leaves them less video memory
# Switches that change when something is copied, read or searched, not what is computed. The first group is the engine's own (docs/USAGE.md
# and src/gpu_model.rs there; its server changes 16 experts every 16 tokens), the second comes from patches/rustingstrata.
SWITCHES = [("experts: hint the next layer's to the card's cache", {"STRATA_MOE_PREFETCH": "1"}),
            ("experts: change places four times as often", {"STRATA_ADAPT_EVERY": "4"}),
            ("experts: change places half as often", {"STRATA_ADAPT_EVERY": "32"}),
            ("experts: more of them at once", {"STRATA_ADAPT_SWAPS": "128"}),
            ("experts: those on the card stay in the file cache", {"STRATA_COLD_KEEP": "1", "STRATA_NO_PAGEOUT": "1"})]
# The numbers in the labels are the patches: "patches :" at the end sums them up by them.
OURS = [("SSD: a reader outside the pinned CPU threads (patch 04)", {"STRATA_CPU_PREFETCH": "1"}),
        ("SSD: compute the experts in RAM while others load (patch 05)", {"STRATA_EXPERT_TIERING": "1"}),
        ("SSD: all rows of the n-gram table at once (patch 11)", {"STRATA_PLE_WILLNEED": "1"}),
        ("experts: what is needed most counted per token, not per change (patch 49)", {"STRATA_ADAPT_TOKENS": "1"}),
        ("experts: change places beside the next token (patch 11)", {"STRATA_SWAP_DEFER": "1"})]
# "rusting run" sets these on a small card: tried without where they are on, with them where they are not. (label, name, on, off, why off is only told)
SET = [("the experts' rows fetched ahead (patch 12)", "STRATA_ROW_PF", "1568", "0", ""),
       ("the faster way to unpack IQ3 (patch 12)", "STRATA_IQ3_FAST", "1", "0", ""),
       ("the saved copy of the state in RAM (patch 02)", "STRATA_SAVED_HOST", "1", "0", ""),
       ("the SSD asked early for a prompt's experts (patch 49)", "STRATA_SSD_ASK", "1", "0", ""),
       ("the kernels with fewer launches a step (patch 30)", "STRATA_HC_FUSE", "1", "0", ""),
       ("a window that takes its RAM bit by bit (patch 14)", "STRATA_KV_STEPS", "1", "0", "takes the RAM for the whole window at the start"),
       ("a draft head that keeps 32768 tokens (patch 15)", "STRATA_MTP_WINDOW", "32768", "0", "")]
# With little RAM: a fixed set of experts stays there, and what a prompt reads beside it leaves the file cache at once. A RAM tier of this kind made prompts
# slower elsewhere, so it is never on by itself
RAM_SET = ("RAM: the experts needed most stay there while a prompt is read (patch 49)", {"STRATA_RAM_SET": "1"})
LEND = ("experts: use the prompt buffer between prompts (patch 03)", {"STRATA_LEND_PREFILL": "1"})
GROW = ("window in RAM: its buffers on the card grow with the chat (patch 10)", {"STRATA_CARD_KV_GROW": "1"})
BORROW = ("prompts: pieces as big as needed, in room lent by the experts (patch 16)", {"--chunk": "dynamic"}, {"STRATA_PF_LEND": "1", "STRATA_PF_PARK_MB": "0"})
OWN_DRAFTS = ("drafts: by the experts on the card alone (patch 08)", {"STRATA_CACHE_DRAFT": "2"})
# Those drafts without some layers ("rusting run --draft-skip", patch 42), whole groups of Qwen4's four layers: first the middle range, and only where
# that one is the best so far a longer and a shorter one. Never run on a card, so nothing is known about which range pays off
SKIP = "STRATA_DRAFT_SKIP"
SKIPS = ("20-35", "12-35", "28-35")
NOT_OWN = {"STRATA_CACHE_DRAFT": None, SKIP: None}  # another way to draft takes both away
# How much of the window belongs on a 6 GB card: with Strata on a GTX 1660 8192 tokens were fastest, 4096 wrote slower behind a long prompt, and from
# 16384 on everything was slower (issue #39). Here that is a cache for the picked parts; 8192 tokens take 85 MB with --kv q8
BLOCKS = [("window in RAM: %s MB of it on the card (patch 09)" % n, {"STRATA_KV_BLOCK_CACHE": n}) for n in ("85", "43", "170")]
# The other settings of the engine that can change the speed on an NVIDIA card with this model; the standard tune tries every one. What is left
# out, and why, is in LEFT_OUT (tests/checks/rusting_check.py compares both with the engine's source).
PROMPTS = [("prompts: experts placed freely after each", {"STRATA_PREFILL_PROTECT": "0"}),
           ("prompts: experts placed after every second piece", {"STRATA_PF_ADAPT": "2"}),
           ("prompts: 96 experts copied ahead of each layer", {"STRATA_STAGE_EARLY": "96"}),
           ("prompts: 192 experts copied ahead, fewer for short ones", {"STRATA_STAGE_EARLY": "192", "STRATA_STAGE_EARLY_SCALE": "1"}),
           ("prompts: the n-gram input in slices of 1024 tokens", {"STRATA_PLE_TILE": "1024"}),
           ("prompts: n-gram rows read when needed, not ahead", {"STRATA_PLE_AHEAD": "0"}),
           ("prompts: a smaller buffer at rest (128 tokens)", {"STRATA_CHUNK_MIN": "128"}),
           ("prompts: a larger buffer at rest (512 tokens)", {"STRATA_CHUNK_MIN": "512"})]
SYSTEM = [("SSD: the n-gram table with read-ahead", {"STRATA_PLE_RANDOM": "0"}),
          ("RAM: the model file in huge pages", {"STRATA_HUGEPAGE": "1"}),
          ("RAM: the model file not read in at the start", {"STRATA_PRELOAD": "0"}),
          ("card: the CPU sleeps while it waits for it", {"STRATA_CUDA_WAIT": "blocking"}),
          ("card: the CPU waits awake for a moment, then sleeps", {"STRATA_CUDA_WAIT": "adaptive"})]
KERNELS = [("kernels: wider loads", {"STRATA_GEMV_LOADW": "1"}),
           ("kernels: 512 threads a block", {"STRATA_GEMV_BLOCK": "512"}),
           ("kernels: 4 expert rows a warp", {"STRATA_RPW_MOE": "4"}),
           ("kernels: 2 rows a warp for the other layers", {"STRATA_RPW_DENSE": "2"}),
           ("kernels: prompts in blocks of 32", {"STRATA_GEMM_BK": "32"}),  # 128 does not compile: 0xcc00 bytes of shared memory, 0xc000 is the most (issue #48)
           ("kernels: at least 2 blocks at once on a core", {"STRATA_GEMM_MIN_BLOCKS": "2"}),
           ("kernels: attention for long chats from the first token", {"STRATA_ATT_GQA_MIN": "0"}),
           ("kernels: attention for long chats from 8192 tokens", {"STRATA_ATT_GQA_MIN": "8192"})]
KERNELS_ROUND = [("kernels: long rows split over 4 warps", {"STRATA_SK": "4"}), ("kernels: no sums split over blocks", {"STRATA_SPLITK": "1"}),
                 ("kernels: prompts in half floats", {"STRATA_MMQ": "none"})]
HOST_KV = [("window in RAM: its CPU part waits on a thread of its own", {"STRATA_HA_MAILBOX": "1"}),
           ("window in RAM: prompts read it over PCIe, no copy", {"STRATA_HA_NO_STAGE": "1"})]
HOST_KV_FAST = ("window in RAM: a faster CPU part (AVX2)", {"STRATA_HA_Q8_FAST": "1"})
SEARCH = [("window search: 8 rows at once", {"STRATA_QSA_SCORE_ROWS": "8"}), ("window search: 24 rows at once", {"STRATA_QSA_SCORE_ROWS": "24"})]
GATHER_AT = ("window search: only the chosen cells, from 16384 tokens on", {"STRATA_CUDA_QSA_GATHER": "16384"})
GATHER_FAR = ("window search: only the chosen cells, from 65536 tokens on", {"STRATA_CUDA_QSA_GATHER": "65536"})
WHOLE_CARD = ("window search: with the whole card while writing (patch 30)", {"STRATA_QSA_PAR": "1"})
TENSOR = ("window search on tensor cores, from 8192 tokens on (patch 32)", {"STRATA_QSA_TC": "1", "STRATA_CUDA_QSA_GATHER": None})  # an RTX 20 only
DRAFTS_ON = [("drafts: always, also after many wrong ones", {"STRATA_MTP_ADAPT": "0"}), ("drafts: chosen from all words", {"STRATA_MTP_FULL_VOCAB": "1"})]
DRAFTS_GEMM = ("drafts: checked by the prompts' kernels", {"STRATA_VERIFY_GEMM": "2"})
# patch 20; the second number: experts of a layer that stay on the card meanwhile
WAVES = [("prompts: layer by layer, %s (patch 20)" % label, {"STRATA_PF_WAVE": n, "STRATA_PF_ADAPT": None}) for label, n in
         (("8192 tokens at once", "8192"), ("4096 tokens at once", "4096"), ("16384 tokens and all experts", "16384,256"))]
SHORT = [("short messages: experts on the CPU below %s tokens (Ostinato, patch 23)" % n, {"STRATA_SHORT_CPU": n}) for n in ("128", "512")]
# With several chats at once (--parallel): patches 19, 21, 22, 24, and the engine's own two
USERS = [("while a long prompt is read the others write faster (patch 19)", {"STRATA_QUEUE": "120"}, "quick", 1.05),  # short ones first: set by "rusting run"
         ("each chat continues from what another has read (patch 21)", {"STRATA_CKPT": "1"}, "share", 1.05),
         ("the right number of chats a step (BigRabbit, patch 22)", {"STRATA_RIGHT_SIZE": "1"}, "all", 1.02),
         ("at most 2 chats a step", {"STRATA_STEP_ROWS": "2", "STRATA_RIGHT_SIZE": None}, "all", 1.02),
         ("up to 8 chats a step", {"STRATA_STEP_ROWS": "8"}, "all", 1.02),
         ("the prompts' kernels from 4 chats on", {"STRATA_BATCH_MIN": "4"}, "all", 1.02),
         ("chats run ahead layer by layer (Bevy, patch 24)", {"STRATA_RUN_AHEAD": "1"}, "all", 1.02),
         ("the same with up to 8 chats a step (patch 24)", {"STRATA_RUN_AHEAD": "1", "STRATA_STEP_ROWS": "8"}, "all", 1.02)]
LEFT_OUT = {
    'set by an option or by "rusting run"': "SPECFIT DRAFTBRIDGE LOOP_GUARD COUNT_TERM SPEC_SNAP KV KV_K KV_V KV_HOST KV_Q8 DFLASH_GATE DFLASH_WINDOW "
        "PLE DIRECT_ROWS PRELOAD_PLE WEIGHT_ARENA CPU_FRAC EXPERT_MB FIXED_EXPERTS NVRTC MODEL BENCH_THREADS",
    "slower or no use here, says the engine's documentation or source": "QSA_SCORE QSA_TILE_SKIP NO_GRAPH NO_GPU_TOPK MTP_FILL_STEP MTP_FILL_FULL MTP_ADAPT_THRESH PRELOAD_THREADS PRELOAD_DEFER "
        "REGISTER_EXPERTS CUDA_QSA_GATHER_FACTOR RPW GEMV_BLOCK_MOE GEMV_BLOCK_DENSE RESET_COUNTS KV_GROW_MOE KV_WINDOW PAIR_ROWS CPU_WAIT_TIMEOUT_MS ZERO_COPY_EXPERTS CKPT_DIR CKPT_EVERY SHELF_END SHELF_EVERY",
    "other kinds of weights, more cards, or a CPU without a card": "PF_PIPE PF_PINNED SPLIT RPC_KEY RPC_TIMEOUT Q4K_X8 Q6K_REPACK KPREFILL Q8O CPU_SHARED_INT PTQ1_REPACK TQ_F32 RPW_TQ CPU_PREFILL_CHUNK "
        "SMEM_CARVEOUT LORA_HOST GEMM_TC WDDM_SLACK_MB SHARED_SSSE3 DFLASH_GEMM DFLASH_BLOCK DFLASH_STEPS DFLASH_RECONVERT DFLASH_PMIN DFLASH_TOPK_CHECK DFLASH_Q8 DFLASH_Q4 DFLASH_CPU_TOPK EAGLE3_RECONVERT "
        "COMBINE_SCALE",
    "AMD, Intel and integrated GPUs": "HIP* VK_* WMMA* IDX_WMMA QSA_GATHER QSA_GATHER_WMMA CTRL_TILE MMA_AMD MOE_BATCH MAP_EXPERTS DENSE_PREFETCH SMEM_LIMIT",
    "other models": "DS_* G4_* GLM_* NEMO_* KOL_* HY4* INK_* RAON_* MUSE_* GIGA_* SPARK* MLA_SIMT QWEN4",
    "logs, tests and comparisons": "KPROF PF_PROF MOE_STATS QSA_STATS QSA_SCORE_CHECK MTP_TRACE NAN_TRACE VERBOSE STATUS_INTERVAL TEST_* CALIB_CHILD RPC_QWEN4 CPU_PARITY_MODEL CPU_REF BENCH_DEVICE WRITE_TABLES LLAMA_NUMERICS "
        "SCALAR AVX512 AVXVNNI_VARIANT NO_AVXVNNI NO_DP4A FORCE_AVX2 IQ3_FAST_ALL VIT_SCALAR CUDA_SYNC HA_PROF LEND_CHECK KV_RESIZE_TEST_MODEL RPC_QWEN4 CUBIN_CACHE_DIR NVRTC_OPTS WARMUP",
    "server, pictures and tools": "API_KEY ALLOWED_HOSTS ALLOW_PRIVATE_IMAGE_URLS MCP MCP_TIMEOUT SANDBOX_* VISION_* VIDEO_* IMAGE_* NO_UPDATE_CHECK",
}
# These change the answers: only told, never kept
LOSSY = [("weak experts of a check left out (LuckySpec, patch 07)", {"STRATA_COPRUNE": "1"}, True), ("experts on the card preferred (CECAR, PSR, patch 08)", {"STRATA_ROUTE_NEAR": "1.5"}, False),
         ("experts on the card preferred, the model's two strongest stay (cache prior, patch 42)", {"STRATA_ROUTE_NEAR": "1.5,2"}, False)]
# Both read prompts in integers, as the engine itself does on a GTX 16 and from RTX 30 on; only an RTX 20 gets fp16 from it. So the faster one is kept.
RTX20 = [("prompts on int8 tensor cores (patch 06)", {"STRATA_TURING_I8": "1"}), ("prompts with integers, without tensor cores", {"STRATA_GEMM_FMA": "1", "STRATA_TURING_I8": None})]
# rounds differently, so it is only told
INDEX = ("experts: more of them, the window search in half floats (patch 15)", {"STRATA_QSA_F16": "1"})
ROUNDS = "changes the answers a little"
LATER = OURS[-1]  # Strata's counterpart (ADAPT_LAG) brought 28.4 -> 31.7 tok/s on a GTX 1660 (issue #39), so --quick tries it too
# what Strata did there as a running server, tuned (issue #39): (tokens read, tok/s reading, tok/s writing), unseen and with most of it in the cache
STRATA_1660 = ((16023, 154, 28.3), (2830, 310, 33.1))
GATHER = ("window search: only the chosen cells", {"STRATA_CUDA_QSA_GATHER": "auto"})  # from 102400 tokens on. The engine calls it experimental: "check" compares the answers
FAR = 120000  # tokens of the prompt that shows what GATHER and GATHER_FAR give; an RTX 3060 needs 2 minutes for it, a GTX 1660 about 7
CHECKED = {k for _, env in SWITCHES + OURS + BLOCKS + PROMPTS + SYSTEM + KERNELS + HOST_KV + SEARCH + DRAFTS_ON + WAVES + [GATHER, LEND, GROW, WHOLE_CARD, TENSOR] for k in env} | {x[1] for x in SET} | {"STRATA_HA_THREADS", "STRATA_MLOCK_EXPERTS"}
HOLD = {"gen": 0.97, "prompt": 0.9, "filled": 0.97, "read": 0.95, "all": 0.95, "quick": 0.8, "share": 0.8}  # what gains elsewhere may cost, of the best value kept so far (not try by try)
TIMES = {"gen": "writes %.1f", "prompt": "reads %.0f", "filled": "writes %.1f behind the long prompt", "read": "reads the long prompt at %.0f",
         "all": "all chats together write %.1f", "wait": "a short message waits %.1f s behind a long prompt", "busy": "which is read at %.0f",
         "again": "another question about it takes %.1f s"}
# Settings that have nothing to do with each other are tried so many in one start (Tries.many). On an RTX 2060 the 105 starts of a full run took
# 4 hours and about 95 of them changed nothing (issue #45); every start loads the model again (issue #34)
GROUP = 5
# RAM. The tuner counts how often the PC had to wait for the SSD while a setting was measured, because what a program wanted was not in the RAM (major
# page faults: weights that were dropped from the file cache, and what lies in the swap). Speed alone does not show that: a setting can win by a
# little and leave the PC with less room. A setting waits "notably" less or more by this factor and by at least so many waits (two runs of one
# setting differ, too); one that is faster by less than LITTLE and waits notably more is not kept, and one that is as fast and waits notably less is
VMSTAT = os.environ.get("TUNE_VMSTAT") or "/proc/vmstat"
THRIFT, LITTLE = (1.5, 2000), 1.03


def ssd_waits():
    """how often this PC had to wait for the SSD so far (all programs); None where the system does not say"""
    try:
        with open(VMSTAT) as f:
            return next((int(line.split()[1]) for line in f if line.startswith("pgmajfault ")), None)
    except (OSError, ValueError, IndexError):
        return None


def notably(more, less):
    """does `more` wait notably more often for the SSD than `less`? (two results; False if one of them has no count)"""
    return "waits" in more and "waits" in less and more["waits"] - less["waits"] >= THRIFT[1] and more["waits"] >= less["waits"] * THRIFT[0]
# Another way to draft where a draft head is on the card already: it changes how fast answers are written and nothing about reading a prompt. So writing
# is what counts, and the short prompt's reading, the figure that jumps most, cannot speak against it (issue #48: 41 to 43 instead of 36 tok/s were not kept)
WRITES = {"key": "gen", "free": ("prompt",)}
LOT = "these %d at once"
# Strata's rule for drafts (patch 40, "rusting run --draft-min-p"), tried with 3 drafts. The other ways to draft do not go by it, so they start without
RULE = "STRATA_DRAFT_MIN_P"
NO_RULE = {RULE: None}
SO_FAR = "so far, the run is not finished"  # in start-tuned.sh while a run goes on or after it was stopped
# the parts of a prompt piece that STRATA_PF_PROF=1 times (src/gpu_model/pf_prof.rs there), under the names a reader would give them
PARTS = (("the card computes experts", ("moe_gate", "moe_up", "moe_down", "moe_shared", "moe_shared_down", "moe")),
         ("experts are copied to the card", ("moe_copy",)), ("experts are chosen and sorted", ("moe_setup",)), ("attention", ("attn_proj", "attn")),
         ("the search of the window", ("qsa_idx", "qsa_sel")), ("the recurrent layers", ("delta",)), ("between the pieces", ("gap",)),
         ("the rest", ("in", "pre", "post", "tail", "out")))


def command(c, port=None):
    """run options of one try"""
    out = []
    for k, v in c["args"].items():
        out += [] if v is None or v is False else [k] if v is True else [k, str(v)]
    for k, v in c["set"].items():
        out += ["--set", "%s=%s" % (k, v)]
    return out + (["--port", str(port)] if port else []) + (["--"] + c["extra"] if c["extra"] else [])


def start_config(argv):
    """the options of the command line: (parsed, {args, set, extra})"""
    ap = R.run_parser("tune")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--fill", type=int)
    ap.add_argument("--far", type=int, default=FAR)
    ap.add_argument("--goal", type=float, default=0)
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--each", action="store_true")
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--no-jepa", action="store_true")
    ap.add_argument("--no-math", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    cut = argv.index("--") if "--" in argv else len(argv)
    a, plain = ap.parse_args(argv[:cut]), vars(ap.parse_args([]))
    R.use_model(a.model)  # every try gets --model too; here for the file that the saved results belong to
    own = ("set", "port", "dry_run", "tokens", "fill", "far", "goal", "prompt", "quick", "fresh", "each", "minutes", "no_jepa", "no_math", "no_report")
    args = {"--" + k.replace("_", "-"): v for k, v in vars(a).items() if k not in own and v != plain[k]}
    return a, {"args": args, "set": R.settings(a), "extra": argv[cut + 1:]}


def tuned_options():
    """the run options in start-tuned.sh, [] without one"""
    try:
        with open(START) as f:
            words = shlex.split(f.read().splitlines()[2])[:-1]  # without "$@"
        return words[words.index("run") + 1:]
    except (OSError, IndexError, ValueError):
        return []


def set_aside(path=START):
    """before a run writes its best so far: the file of a finished run stays as .before, in case the new run is given up"""
    try:
        with open(path) as f:
            finished = SO_FAR not in f.read().splitlines()[1]
    except (OSError, IndexError):
        return
    if finished:
        os.replace(path, path + ".before")


def newest_patch():
    return max((int(f[:2]) for f in os.listdir(R.ROOT + "/patches/rustingstrata") if re.match(r"\d\d-.*\.patch$", f)), default=0)


def write_start(config, note, path=START):
    note += "   (patches up to %d)" % newest_patch()  # "bun-engine start" says when there are newer ones
    with open(path, "w") as f:
        f.write("#!/usr/bin/env bash\n# written by bin/bun-engine rusting tune: %s\n%s exec %s \"$@\"\n"
                % (note, " ".join("%s=%s" % (k, shlex.quote(os.environ[k])) for k in KEEP if k in os.environ), " ".join(map(shlex.quote, LAUNCH + command(config)))))
    os.chmod(path, 0o755)
    return path


def own_lists():
    """The environment of a try. The engine keeps a list of the experts it needed most and starts with those. A tuning's few test texts would overwrite the
    list that days of real chats made, and one try would leave the next another start: so the tries get a copy of it in a folder of their own"""
    env = dict(os.environ)
    usual = (env.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")) + "/rusting_strata"
    mine = R.STATE + "/tune-cache/rusting_strata"
    os.makedirs(mine, exist_ok=True)
    for name in os.listdir(mine):  # what the try before wrote
        if name.endswith(".f32"):
            os.remove(mine + "/" + name)
    for name in os.listdir(usual) if os.path.isdir(usual) else ():
        if os.path.isfile(usual + "/" + name) and os.path.getsize(usual + "/" + name) < 2**24 and not (name.endswith(".tmp") or os.path.exists(mine + "/" + name)):
            shutil.copy2(usual + "/" + name, mine)
    env.setdefault("STRATA_CUBIN_CACHE_DIR", usual)  # the compiled kernels: from the usual place, or every try would compile them
    return dict(env, XDG_CACHE_HOME=os.path.dirname(mine), TUNE_WARM=env.get("TUNE_WARM", "1"))


def cores():
    """(physical, logical) CPU cores"""
    try:
        with open("/proc/cpuinfo") as f:
            text = f.read()
        pairs = set(zip(re.findall(r"^physical id\s*: (\d+)", text, re.M), re.findall(r"^core id\s*: (\d+)", text, re.M)))
    except OSError:
        pairs = ()
    logical = os.cpu_count() or 1
    return len(pairs) or logical, logical


def kernels(log):
    """[(share in %, kernel)] of the card's time, from the table that STRATA_KPROF=1 prints when the engine ends"""
    total = {}
    for name, ms in re.findall(r"^kprof: (\S+) g\d+x\d+z\d+ b\d+\s+([\d.]+)\s+\d+\s", log, re.M):
        total[name] = total.get(name, 0) + float(ms)
    everything = sum(total.values())
    return sorted(((100 * ms / everything, name) for name, ms in total.items()), reverse=True) if everything else []


def parts(log):
    """[(share in %, part)] of the time that reading takes, from the lines that STRATA_PF_PROF=1 prints for every piece of a prompt"""
    total = {}
    for line in re.findall(r"pf_prof part \S+ pos \d+ t \d+ total [\d.]+(.*)", log):
        inside, _, outside = line.partition("|")
        got = dict(re.findall(r"([a-z_]+) ([\d.]+)", inside), **{k: v for k, v in re.findall(r"([a-z_]+) ([\d.]+)", outside) if k == "gap"})
        for name, keys in PARTS:
            total[name] = total.get(name, 0) + sum(float(got.get(k, 0)) for k in keys)
    everything = sum(total.values())
    return sorted(((100 * ms / everything, name) for name, ms in total.items()), reverse=True) if everything else []


def reading(found):
    """two lines about parts(): the shares, and what they mean for the user"""
    share = lambda *names: sum(p for p, n in found if n in names)
    copies, computes = share("experts are copied to the card"), share("the card computes experts", "attention", "the search of the window", "the recurrent layers")
    out = "  reading    : " + ", ".join("%s %.0f %%" % (n, p) for p, n in found if p >= 0.5)
    if copies >= 30:
        out += ("\n  in a line  : copying experts to the card takes %.0f %% of it. That is RAM, SSD and PCIe, not the card's speed: more free RAM, a smaller\n"
                "               model file or bigger pieces help here, kernel switches hardly" % copies)
    elif computes >= 70:
        out += ("\n  in a line  : the card's own computing takes %.0f %% of it. Settings change little now; a faster card reads faster\n"
                "               (another PC's: bin/bun-engine pool remote qwen URL)" % computes)
    return out


class Tries:
    """starts the engine with one setting after the other; `best` is the fastest one so far"""

    def __init__(self, a, first, name, then=None, saved=None, counting=False, tag=None):
        """then(url, config): asks the server more.   saved: where every result goes, for a run that is stopped.   counting: starts nothing,
        only counts the tries.   tag: keeps these results apart from others in `saved`"""
        self.a, self.first, self.file, self.then, self.tag = a, first, "%s/%s.json" % (R.STATE, name), then, tag
        self.results, self.best, self.high, self.noise = [], None, {}, 1.0
        self.saved, self.counting, self.count, self.ended = saved, counting, 0, []
        # deadline: --minutes, as time.time(); cut: it has passed and tries were left out.   kept_now(r): called for every gain that is kept
        self.deadline, self.cut, self.kept_now, self.proven = None, False, None, False  # proven: the settings ran behind a long prompt
        self.pairs = {}  # {figure: [how far two runs of one setting were apart, as a share]}
        os.makedirs(R.STATE, exist_ok=True)

    def say(self, *text):
        if not self.counting:
            say(*text)

    def measure(self, label, c, fill=0, tokens=None, again=0, log=None, then=None):
        """again: the same setting once more (or COLD).   log(text of the engine's output), then(url): more for the result"""
        if self.counting:
            self.count += again < 1
            r = dict({k: 1.0 for k in ("gen", "prompt")}, **({k: 1.0 for k in ("filled", "read", "all", "quick", "share")} if fill or self.then else {}), label=label, config=c, fill=fill)
            self.results.append(r)
            return dict(r, turn=1.0)
        if self.saved and again != 1:
            self.saved.begin(label, 46)

        def start():
            port, since = free_port(), {}
            r = run_once(LAUNCH + command(c, port), own_lists(), R.STATE + "/tune.log", port, tokens or self.a.tokens, fill, then=then or self.then and (lambda url: self.then(url, c)),
                         ready=lambda: since.update(waits=ssd_waits()))  # from the moment the model is loaded
            now = ssd_waits()
            if "error" not in r and now is not None and since.get("waits") is not None:
                r["waits"] = max(0, now - since["waits"])
            if r.get("long_read"):
                r["read"] = r["long_read"][1]
            if log and "error" not in r:
                with open(R.STATE + "/tune.log", errors="replace") as f:
                    r["log"] = log(f.read())
            return r

        r = self.saved.run([c, fill, tokens or self.a.tokens, again, bool(log)] + ([then.__name__] if then else []) + ([self.tag] if self.tag else []), start) if self.saved else start()
        r = dict(r, label=label, config=c, fill=fill)
        if "error" not in r:
            r["turn"] = turn(r)
        if again == COLD:
            return r
        self.results.append(r)
        with open(self.file, "w") as f:
            json.dump(self.results, f, indent=1)
        return r

    def keep(self, r, anew=False):
        """r is the best setting now; anew: forget what the ones before it reached"""
        self.best = r
        self.high = {k: max(r[k], 0 if anew else self.high.get(k, 0)) for k in HOLD if k in r} | ({} if anew else {k: v for k, v in self.high.items() if k not in r})

    def twice(self, a, b):
        """notes for every figure how far two runs of one setting are apart"""
        for k in set(HOLD) | {"turn"}:
            if k in a and k in b and max(a[k], b[k]) > 0:
                self.pairs.setdefault(k, []).append(abs(a[k] - b[k]) / max(a[k], b[k]))

    def spread(self, k):
        """the factor by which two runs of one setting differ in this figure on this PC: the mean of the pairs seen so far, 25 % at most; before the first
        pair, the noise of the first two starts. A gain has to be bigger than that, and so has a loss elsewhere (issue #48: on a laptop with 4 GiB of swap
        in use the short prompt was read at 151 to 384 tok/s whatever was set, and a fixed 3 % or 10 % threw out what read a long prompt 28 % faster)"""
        got = self.pairs.get(k)
        return 1 + min(sum(got) / len(got), 0.25) if got else self.noise

    def begin(self, key, card=None):
        """the first starts: one that only brings the model from the disk into the file cache, then twice as set up. How far those two are apart
        is what a gain must beat (issue #30: the same settings wrote 22 tok/s after a cold start and 32 later)"""
        if self.saved.found:
            say("going on: %d results of the run before are used again" % self.saved.found)
        for line in list(conditions(R.STATE, card and card[0])) + ([ram_line(self.a, card)] if card else []):
            if line:
                say("note    : " + line)
        r = self.measure("as set up, to fill the file cache", self.first, again=COLD)
        say("failed: %s" % r["error"] if "error" in r else "%s tok/s, not counted" % TIMES["gen"] % r["gen"])
        self.steady("as set up", key)

    def steady(self, label, key):
        """the setting to start from, twice"""
        self.go(label)
        if self.best:
            again = self.measure(label, self.first, again=1)
            if "error" not in again:
                a, b = self.best[key], again[key]
                self.noise = 1 + min(abs(a - b) / max(a, b), 0.1)
                self.twice(self.best, again)
                self.keep(self.both(self.best, again), anew=True)
                self.say("noise   : the same setting twice differs by %.1f %%; smaller gains do not count" % (100 * (self.noise - 1)))
                if self.noise > 1.05 and not self.counting:  # issue #45: 6 to 8 % with 4 GiB of swap in use; most patches bring less than that
                    self.say("warning : that hides what most patches bring. Close other programs, empty the swap (sudo swapoff -a && sudo swapon -a) and start again with --fresh")

    @staticmethod
    def both(a, b):
        r = mean(a, b)
        return dict(r, turn=turn(r), **({"waits": (a["waits"] + b["waits"]) / 2} if "waits" in a and "waits" in b else {}))

    def on(self, option):
        return self.best["config"]["args"].get(option)

    def set(self, name):
        return self.best["config"]["set"].get(name)

    def go(self, label, args=None, env=None, key="turn", margin=1.01, offer="", fill=0, free=()):
        """tries a change of the best setting and keeps it if `key` gets better by the margin, twice, and nothing else suffers (HOLD). Both count only
        beyond what two runs of one setting differ by (spread).   key "turn": reading and writing together, over one turn of an agent.
        offer: why it is only told, never kept.   free: figures that this change cannot touch, so they do not speak against it"""
        c = self.changed(args, env)
        # Tried already, behind a prompt of the same length (one of 22500 tokens says nothing about the search of a window of 120000)? A lot is no
        # try of its own: once its first half is kept, the lot is the second half on top of it, and that result is read again here, not skipped
        if any(r["config"] == c and r.get("fill", 0) == fill and (key in r or "error" in r) and not r["label"].startswith(LOT[:6]) for r in self.results) or self.over():
            return False
        r, best = self.measure(label, c, fill), self.best
        if "error" in r:
            self.ended.append((label, "failed"))
            self.say("failed: %s" % r["error"])
            return False
        gains = lambda r: not best or key not in best or r[key] > best[key] * max(margin, self.spread(key))
        suffers = lambda r: [k for k in HOLD if k in r and k not in free and r[k] < self.high.get(k, 0) * HOLD[k] / self.spread(k)]
        # as fast as the best, within what two runs differ by, and the PC waits notably less often for the SSD with it
        thrifty = lambda r: bool(best) and key in best and key in r and r[key] * self.spread(key) >= best[key] and notably(best, r)
        if best and (gains(r) or thrifty(r)) and not self.counting:  # one lucky start is not a gain, and one unlucky figure beside it is not a loss
            again = self.measure(label, c, fill, again=1)
            if "error" not in again:
                self.twice(r, again)
                r = self.both(r, again)
        faster, worse = gains(r), suffers(r)
        # RAM: a small gain that costs room is none, and the same speed with more room is one
        costly = bool(best) and faster and key in best and r[key] < best[key] * max(margin, self.spread(key)) * LITTLE and notably(r, best)
        spares = not faster and thrifty(r) and not worse and not offer
        waits = ", waits for the SSD %d times" % r["waits"] if r.get("waits", 0) >= THRIFT[1] / 2 else ""
        said = ("   <- best: as fast, and the PC waits for the SSD %d times instead of %d (more RAM left)" % (r["waits"], best["waits"]) if spares else
                "" if not faster else "   (not kept: slower elsewhere)" if worse else
                "   (not kept: faster by little, and the PC waits for the SSD %d times instead of %d: RAM is short with it)" % (r["waits"], best["waits"]) if costly else
                "   (faster, but %s: your choice)" % offer if offer else "   <- best")
        self.say("%s tok/s%s%s" % (", ".join(TIMES[k] % r[k] for k in TIMES if k in r), waits, said))
        self.ended.append((label, "kept" if spares else "no gain" if not faster else "slower elsewhere" if worse or costly else "faster, your choice" if offer else "kept"))
        if spares or (faster and not worse and not costly and not offer):
            self.keep(r)
            if self.kept_now and best and not self.counting:  # not the start itself: nothing was gained yet
                self.kept_now(r)
            return True
        return False

    def changed(self, args=None, env=None):
        """the best setting with these changes"""
        old = self.best["config"] if self.best else self.first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"]}
        return dict(c, args={k: v for k, v in c["args"].items() if v is not None and v is not False}, set={k: v for k, v in c["set"].items() if v is not None})

    def over(self):
        """--minutes: is the time used up? Then no further setting starts; the best so far is written, and the same command goes on another time"""
        if self.deadline and not self.counting and time.time() > self.deadline:
            self.cut = True
        return self.cut

    def many(self, items, **how):
        """settings that have nothing to do with each other, up to GROUP of them in one start. A lot that changes nothing ends them all; only a lot
        that is faster or slower is taken apart, down to the single setting, which is then judged as by go(). items: [(label, args, env)];
        how: as for go(). --each: every one alone"""
        lots = []
        for item in items:
            names = set(item[1] or ()) | set(item[2] or ())  # no two of a lot change the same option
            lot = None if self.a.each else next((x for x in lots if len(x) < GROUP and not any(names & (set(i[1] or ()) | set(i[2] or ())) for i in x)), None)
            if lot is None:
                lots.append([item])
            else:
                lot.append(item)
        for lot in lots:
            self.lot(lot, **how)

    def lot(self, lot, key="turn", margin=1.01, offer="", fill=0, free=()):
        if len(lot) == 1:
            return self.go(lot[0][0], lot[0][1], lot[0][2], key=key, margin=margin, offer=offer, fill=fill, free=free)
        args, env = {}, {}
        for _, a, e in lot:
            args.update(a or {})
            env.update(e or {})
        c, label = self.changed(args, env), LOT % len(lot)
        if self.over():
            return
        for name, _, _ in lot:
            self.say("          + " + name)
        r, best, band = self.measure(label, c, fill), self.best, max(margin, self.spread(key))
        apart = lambda r: key in best and not best[key] / band <= r[key] <= best[key] * band
        if "error" not in r and apart(r) and not self.counting:  # one odd start is not a difference
            again = self.measure(label, c, fill, again=1)
            if "error" not in again:
                self.twice(r, again)
                r = self.both(r, again)
        same = "error" not in r and not apart(r)
        self.say("failed: %s   (now in two halves)" % r["error"] if "error" in r else "%s tok/s   (%s)" % (
            ", ".join(TIMES[k] % r[k] for k in TIMES if k in r), "no difference: none of them is tried alone" if same else "a difference: now in two halves"))
        if same:
            self.ended += [(name, "no gain") for name, _, _ in lot]
            return
        half = (len(lot) + 1) // 2
        for part in (lot[:half], lot[half:]):
            self.lot(part, key=key, margin=margin, offer=offer, fill=fill, free=free)


def by_patch(ended):
    """{what became of it: [patch numbers]} from the (label, end) of every try; of a patch's tries the best one counts"""
    order = ("turned on", "turned off", "stays on", "faster, your choice", "slower elsewhere", "no gain", "failed", "always on", "only for \"pool talk\"", "only with --boards", "only with --loops", "only for DeepSeek", "only on two PCs", "only with --shelf", "not tried here")
    found = {13: "always on", 17: "only for \"pool talk\"", 18: "always on", 50: "always on", 51: "always on", 25: "only with --boards", 26: "only for DeepSeek", 27: "only with --loops", 28: "only for DeepSeek", 29: "only on two PCs", 31: "always on", 34: "always on", 37: "only with --shelf", 39: "always on", 41: "always on", 43: "always on", 44: "always on"}
    for label, end in ended:
        named = re.search(r"patch(?:es)? ([\d, ]+?)(?: instead of ([\d, ]+))?\)", label)
        without = "turned off" if end == "kept" else "stays on"
        for numbers, what in ((named[1], without if label.startswith("without ") else "turned on" if end == "kept" else end), (named[2], without)) if named else ():
            for n in map(int, re.findall(r"\d+", numbers or "")):
                found[n] = min(found.get(n, "not tried here"), what, key=order.index)
    numbers = [int(f[:2]) for f in sorted(os.listdir(R.ROOT + "/patches/rustingstrata")) if re.match(r"\d\d-.*\.patch$", f)]
    return {what: got for what in order if (got := [n for n in numbers if found.get(n, "not tried here") == what])}


def opening(a, first):
    """what both ways of tuning ask first: (number, name, MiB) of the card; of several ("0,1", "name + name", the least MiB)"""
    found = R.cards()
    a.joined = []  # the cards that "rusting run" takes by itself beside the usual one
    if R.join_free(a, found):
        first["args"]["--cards"] = a.cards  # every try on the same cards, whatever a program holds of them by then
        a.joined = [c[:2] for c in found if str(c[0]) in a.cards.split(",")]
    use = R.picked(a, found) or die("nvidia-smi finds no card")
    card = use[0] if len(use) == 1 else (",".join(str(c[0]) for c in use), " + ".join(c[1] for c in use), R.window_size(use))
    if a.dry_run:
        say("the first of the tries:\nbin/bun-engine rusting run %s" % shlex.join(command(first)))
        raise SystemExit(0)
    R.ready_to_run()
    return card


def usual_options(a, card):
    """what "rusting run" adds by itself for this card and window: {option: value}"""
    return dict(R.long_window(a.ctx * max(a.parallel or 1, 1), card[2], a.plain))


def usual_env(t, card):
    """the switches of our patches that it sets by itself"""
    usual = usual_options(t.a, card)
    in_ram = (t.on("--kv-host") or usual.get("--kv-host") or "none") != "none"
    return {} if t.a.plain else R.our_switches(card[2], [card[1]], in_ram or bool(usual) and card[2] > R.SMALL, in_ram)


def ram_line(a, card):
    """what "rusting run" would say about the RAM at every start (its own lines go to tune.log)"""
    usual = usual_options(a, card)
    need, spare = R.ram_plan(R.model(), card[2], a.ctx * max(a.parallel or 1, 1), a.kv or usual.get("--kv"), (a.kv_host or usual.get("--kv-host") or "none") != "none")
    return "" if a.plain else R.ram_words(need, spare)


def other_build():
    """is there a second build to compare, made of this source? (asked once: the counting and the run must agree)"""
    if OTHER_BUILD is None:
        globals()["OTHER_BUILD"] = not R.any_build()
    return OTHER_BUILD


OTHER_BUILD = None


def one_draft(a, card):
    """does "rusting run" start with an MTP draft by itself?"""
    return 0 < card[2] < R.LARGE and not a.plain and (a.parallel or 1) == 1


def drafting(t, card):
    n = t.on("--mtp")
    return bool(t.on("--bridge") or t.on("--specfit") or t.on("--dflash") or (one_draft(t.a, card) and "STRATA_CACHE_DRAFT" not in t.best["config"]["set"] if n is None else n))


def chunks(t, card, **how):
    """other sizes of the pieces in which a prompt is read"""
    usual = usual_options(t.a, card).get("--chunk")
    if usual == "dynamic":  # a prompt borrows the experts' room (patch 16), at most for so many tokens
        size = {} if t.on("--chunk") in (None, "dynamic") else {"--chunk": "dynamic"}  # from another start: go to dynamic too
        if size:
            t.go("prompts: pieces as big as each prompt needs", {"--chunk": "dynamic"}, **how)
        for n in lent(t, card):
            t.go("prompts: up to %s tokens at once" % n, size, {"STRATA_CHUNK_MAX": n}, **how)
        for n in FIXED_SIZES[::2] if t.a.quick else FIXED_SIZES:
            t.go(*fixed(n), **how)
        return
    for n in CHUNKS[:2] if t.a.quick else CHUNKS:
        if n != usual and (not n.isdigit() or int(n) < t.a.ctx) and not (n == "dynamic" and (t.a.parallel or 1) > 1):
            t.go("prompts: %s" % ("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n), {"--chunk": n}, **how)
            if n == "dynamic":
                t.go(*BORROW, **how)


def cpu_reads(t, card, **how):
    """prompts with and without the CPU's help. "rusting run" turns it on by itself so that the CPU does not idle while the card reads; if reading
    is faster without, it goes off again. Where it is not on by itself (--plain, --boards, 24 GB), it rounds differently from before: only told"""
    a = t.a
    if a.prefill_cpu or a.no_prefill_cpu:
        return
    if R.cpu_reads(a, card[2], t.first["extra"]):
        t.go("prompts: the card alone, the CPU only copies (--no-prefill-cpu)", {"--no-prefill-cpu": True}, margin=1.02, **how)
    elif not a.quick:
        t.go("prompts: some experts on the CPU (--prefill-cpu)", {"--prefill-cpu": True}, margin=1.05, offer=ROUNDS, **how)


# The other way round (patches 03 and 10): the prompts have a buffer of one size, which holds experts between prompts. 512 is what 1.9.0 ran with on a
# GTX 1660 (issue #23). With 2048 a GTX 1660 SUPER with 16 GB of RAM read about 550 tok/s and wrote 53, against 580 and 47 with 4096, and the engine's own
# "dynamic" (without our patch 16) left it 1372 instead of 2378 experts on the card (github.com/nicoloproietti/qwen4-gtx1660, 1.8.6, a 2-bit file)
FIXED_SIZES = ("512", "1024", "2048")


def fixed(n):
    return ("prompts: %s tokens at once, in a buffer of their own (patches 03, 10 instead of 16)" % n, {"--chunk": n},
            dict({"STRATA_PF_LEND": "0", "STRATA_CHUNK_MAX": None}, **LEND[1], **GROW[1]))


WORSE = "answers can get worse, because the boards round the experts once more"


def boards(t):
    """how many FPGA boards to try: one, and all of this PC. Without the library for them: none, and how to get it"""
    here = pools.this_pc()[1]
    if here and not os.path.isfile(R.BOARDS):
        t.say("FPGA    : %d board(s) here, not tried: bin/bun-engine rusting build --boards first" % here)
        return ()
    return sorted({1, min(here, 4)} - {0}) if here else ()


def waves(t, card, **how):
    """prompts layer by layer (patch 20). They need the room that the experts lend (patch 16), so that is switched on with it where it is not"""
    if (t.on("--chunk") or usual_options(t.a, card).get("--chunk")) == "dynamic" or R.long_window(t.a.ctx, card[2]) and not t.a.plain:
        for label, env in WAVES[:1] if t.a.quick else WAVES:
            t.go(label, {"--chunk": "dynamic"}, dict(BORROW[2], **env), **how)


def lent(t, card):
    """other limits for the pieces than the one that "rusting run" sets (GTX 16: 2048, else 4096)"""
    return [n for n in (("2048", "4096") if t.a.quick else ("1024", "2048", "4096")) if n != usual_env(t, card).get("STRATA_CHUNK_MAX")]


WRITTEN = []  # start-tuned.sh, once this run has written it


TOLD = []  # what the run says at its end, for the report


def tell(text):
    TOLD.append(text)
    say(text)


def field_report(options, began, light):
    """one file to send back (benchmarks/fieldtest.py): what this PC is, a day of its server from the log, and the result of this tuning. Not light: also the
    engine as it starts by itself, Strata on the same prompt if that is set up, how busy the PC is, whether the answers stay, and the tuned engine"""
    program = shlex.split(os.environ.get("TUNE_REPORT", "")) or [R.ROOT + "/bin/bun-engine", "fieldtest"]  # the tests replace it
    if program == ["0"]:
        return
    path = R.STATE + "/tune-told.json"
    with open(path, "w") as f:
        json.dump({"minutes": round((time.time() - began) / 60, 1), "output": "\n".join(TOLD).splitlines()}, f)
    if not light:
        say("report  : the settings are written. Now what a report needs besides, about 40 minutes: the engine as it starts by itself, Strata if it is set up, how busy the PC is,\n"
            "          the answers compared, the tuned engine. Changes no setting; Ctrl-C loses nothing: bin/bun-engine rusting tune --report goes on. Leave it out: --no-report")
    if subprocess.call(program + ["--after-tune", path] + (["--light"] if light else []) + (["--"] + options if options else [])):
        say("report  : not complete; bin/bun-engine rusting tune --report goes on")
    elif light:
        say("          with more in it, about 40 minutes: bin/bun-engine rusting tune --report")


def report_alone(argv):
    """only the report; what the last tuning said stays in it"""
    a, first = start_config([x for x in argv if x != "--report"])
    options, path = command(first), R.STATE + "/tune-told.json"
    program = shlex.split(os.environ.get("TUNE_REPORT", "")) or [R.ROOT + "/bin/bun-engine", "fieldtest"]
    os.path.exists(path) or die("no tuning to report yet: bin/bun-engine rusting tune   (without tuning: bin/bun-engine fieldtest --short)")
    sys.exit(subprocess.call(program + ["--after-tune", path] + (["--"] + options if options else [])))


def jepa():
    """the last step: StepJEPA, thinking in vectors, against written thinking (research_notes/stepjepa). A tiny model of its own on the CPU, so it changes no
    setting; what is finished counts, the rest goes on where it stopped"""
    program = shlex.split(os.environ.get("TUNE_JEPA", ""))  # the tests replace it
    if not program:
        program = [sys.executable, R.ROOT + "/research_notes/stepjepa/stepjepa.py"]
        if subprocess.call([sys.executable, "-c", "import torch, transformers"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL):
            return say("jepa    : left out, it needs Python with torch and transformers. Later, alone: bin/bun-engine rusting tune --jepa")
    out, jobs = R.STATE + "/tune-jepa.json", max(1, min(6, cores()[0] - 1))
    if os.path.exists(out):
        return say("jepa    : done before, the numbers are in %s (delete it to repeat)" % out)
    os.makedirs(R.STATE, exist_ok=True)
    say("jepa    : last step, thinking in vectors against written thinking: 12 trainings of a tiny model, %d at a time on the CPU. Takes hours; changes no setting.\n"
        "          Ctrl-C loses nothing: bin/bun-engine rusting tune --jepa goes on. Leave it out: --no-jepa" % jobs)
    if subprocess.call(program + ["compare", "--seeds", "0,1,2", "--jobs", str(jobs), "--out", out]):
        return say("jepa    : not complete; bin/bun-engine rusting tune --jepa goes on")
    say("jepa    : all numbers in %s; please report them" % out)


def with_math(config):
    """the step before that: does the tool "math" (SymPy, Func-JEPA) pay for this model on this PC? One start with the tuned settings, twelve questions
    without and with it. It is only told: "math connect" is the owner's choice. Every answer is kept, so a run that is stopped goes on there"""
    if os.environ.get("TUNE_MATH") == "0":  # the tests
        return
    later = "Later, alone: bin/bun-engine rusting tune --math"
    tool = math_bench.M
    try:
        tool.python()
    except tool.Wrong:
        return say("math    : left out, SymPy is not there: bin/bun-engine math setup. " + later)
    missing, path = tool.jepa_there(), R.STATE + "/tune-math.json"
    now = [stamp(R.BIN), stamp(R.model()), command(config), bool(missing), stamp(math_bench.__file__)]
    now, old = json.loads(json.dumps(now)), {}
    try:
        with open(path) as f:
            old = json.load(f)
    except (OSError, ValueError):
        pass
    done = old.get("done", {}) if old.get("about") == now else {}
    if len(done) < len(math_bench.WAYS) * len(math_bench.QUESTIONS):
        say("math    : does Qwen4 answer mathematics better with \"math\" as a tool? 12 questions alone, with thinking, and with the tool; up to about 40 minutes at\n"
            "          30 tok/s, %d of 36 answers are there. Changes no setting; Ctrl-C loses nothing: bin/bun-engine rusting tune --math goes on. Leave it out: --no-math%s"
            % (len(done), "\n          SymPy alone: " + missing if missing else ""))
        os.makedirs(R.STATE, exist_ok=True)

        def keep(done):
            with open(path + ".new", "w") as f:
                json.dump({"about": now, "done": done}, f, indent=1)
            os.replace(path + ".new", path)

        jepa, port = missing or tool.Jepa(), free_port()
        try:
            r = run_once(LAUNCH + command(config, port), dict(os.environ), R.STATE + "/tune-math.log", port, 1,
                         then=lambda url: {"math": len(math_bench.run(lambda body: math_bench.request(url, body), jepa, done, keep, say))})
        finally:
            if not missing:
                jepa.close()
        if "error" in r:
            return say("math    : stopped, %s (see %s/tune-math.log). It goes on with: bin/bun-engine rusting tune --math" % (r["error"], R.STATE))
    say("math    : the numbers (%s)" % path)
    math_bench.report(done, say)


def math_alone(argv):
    a, config = start_config(joined(tuned_options(), [x for x in argv if x != "--math"]))
    opening(a, config)
    with_math(config)


def tune(argv):
    os.environ.pop("RUSTING_SHELF", None)  # reading is what it measures
    if "--jepa" in argv:
        return stoppable(jepa, "bin/bun-engine rusting tune --jepa")
    if "--report" in argv:
        return report_alone(argv)
    if "--math" in argv:
        return stoppable(lambda: math_alone(argv), "bin/bun-engine rusting tune --math")
    try:
        return stoppable(lambda: (tune_prompt if "--prompt" in argv else tune_all)(argv), " ".join(["bin/bun-engine rusting tune"] + argv))
    except SystemExit as e:
        if e.code == 130 and WRITTEN:
            before = START + ".before"
            say("          \"bin/bun-engine start rusting\" uses the best so far (%s)%s" % (START, "; the settings of the run before are in " + before if os.path.exists(before) else ""))
        raise


def so_far(t, r, fill=0, done=False, words=None):
    """writes start-tuned.sh, also on the way: a run that is stopped or runs out of time leaves "start rusting" its best so far, not nothing"""
    c = r["config"]
    if not done and fill >= 2048 and not t.proven:  # less room kept free has not met a long prompt yet, which may need that room
        c = dict(c, args={k: v for k, v in c["args"].items() if k != "--vram-margin"})
    if not done:
        set_aside()
    words = words or ", ".join(TIMES[k] % r[k] for k in TIMES if k in r) + " tok/s"
    WRITTEN.append(write_start(c, words if done else "%s: %s" % (SO_FAR, words)))
    return WRITTEN[-1]


def profile(t, fill):
    """the best setting once more with the engine's own clock in every piece of a prompt: what takes the time while it reads?"""
    if fill < 2048:
        return
    c = t.best["config"]
    r = t.measure("where the time goes while it reads", dict(c, set=dict(c["set"], STRATA_PF_PROF="1")), fill, tokens=1, log=parts)
    if not t.counting:
        say("failed: %s" % r["error"] if "error" in r else "done\n" + reading(r["log"]) if r.get("log") else "nothing in the log")


SHELF = "chats on the SSD (--shelf, patch 37)"


def reads_once(tokens):
    """a prompt of so many tokens, the same at every start: {"shelf": [tokens read, tokens taken over, seconds to the first word]}"""
    def read(url):
        per_line = ask(url, "Count these lines.\n" + lines(200), 1)["prompt_n"] / 200
        r = talk(url, [{"role": "user", "content": "Ship's log.\n%sWhich station is the last one?" % lines(int(tokens / per_line))}], 4)
        time.sleep(float(os.environ.get("TUNE_SHELF_WAIT", 5)))  # the shelf is written beside the answer
        return {"shelf": [r["prompt_n"], r.get("cache_n", 0), r["prompt_ms"] / 1000]}

    return read


def after_restart(t):
    """--shelf had never run on a card: two starts with a folder of their own. The first reads a prompt, the second gets the same one.
    Not through the saved results: one of the two alone says nothing"""
    size = min(16000, t.a.ctx - 8192)
    if size < 4096 or (t.a.parallel or 1) > 1 or t.a.plain:
        return
    if t.counting:
        t.count += 2
        return
    folder, c, got = R.STATE + "/tune-shelf", t.best["config"], []
    c = dict(c, set=dict(c["set"], STRATA_SHELF=folder, STRATA_SHELF_GB="2"))
    shutil.rmtree(folder, ignore_errors=True)
    for label in (SHELF + ": a new prompt", "the same prompt after a restart"):
        t.saved.begin(label, 46)
        port = free_port()
        r = run_once(LAUNCH + command(c, port), own_lists(), R.STATE + "/tune.log", port, 1, then=reads_once(size))
        if "error" in r:
            say("failed: %s" % r["error"])
            break
        got.append(r["shelf"])
        say("%d tokens read, first word after %.0f s" % (got[-1][0], got[-1][2]))
    shutil.rmtree(folder, ignore_errors=True)
    if len(got) < 2:
        return t.ended.append((SHELF, "failed"))
    (n, _, wait), (again, _, back) = got
    if back < 0.5 * wait:
        t.ended.append((SHELF, "faster, your choice"))
        say("  after a restart : the chat was back after %.0f s instead of %.0f; %d of its %d tokens had to be read again\n"
            "  keep it         : bin/bun-engine start rusting --shelf 8   (the chats then lie unencrypted in %s/shelf, up to 8 GB)" % (back, wait, again, n, R.STATE))
    else:
        t.ended.append((SHELF, "no gain"))
        say("  after a restart : the chat took %.0f s again (%.0f the first time), so the shelf gave nothing back. Please report it with %s/tune.log" % (back, wait, R.STATE))


def talk(url, chat, n):
    """one request of a chat: its timings, the answer as "text" """
    body = {"model": "qwen4", "messages": chat, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=7200))
    return dict(r["timings"], text=r["choices"][0]["message"].get("content") or "")


def live(tokens, more=2800):
    """what issue #39 did with a running server: an unseen prompt, then the next turn of the same chat, which only adds a few lines.
    Fast reading with most of the chat in the cache says nothing about new prompts, so the two are kept apart"""
    def ask_twice(url):
        per_line = ask(url, "Count these lines.\n" + lines(200), 1)["prompt_n"] / 200
        chat = [{"role": "user", "content": "Station reports.\n%sWrite a story about these stations." % lines(int(tokens / per_line))}]
        first = talk(url, chat, 256)
        chat += [{"role": "assistant", "content": first["text"]}, {"role": "user", "content": "New reports.\n%sGo on with the story." % lines(int(more / per_line))}]
        return {"live": [[r["prompt_n"], r.get("cache_n", 0), r["prompt_per_second"], r["predicted_per_second"], r["prompt_ms"] / 1000] for r in (first, talk(url, chat, 256))]}

    return ask_twice


def running(t, card):
    """the best setting as a server in use"""
    size = min(16000, t.a.ctx - 8192)
    if size < 2048:
        return
    r = t.measure("the best as a running server: a new prompt, then the next turn", t.best["config"], again=0, then=live(size))
    if t.counting:
        return
    if "error" in r:
        return say("failed: %s" % r["error"])
    (n, _, read, wrote, wait), (n2, cached, read2, wrote2, wait2) = r["live"]
    say("done\n  new prompt : %d tokens read at %.0f tok/s, first word after %.0f s, then %.1f tok/s" % (n, read, wait, wrote))
    say("  next turn  : %d new tokens read at %.0f tok/s, %d came from the cache, first word after %.0f s, then %.1f tok/s" % (n2, read2, cached, wait2, wrote2))
    if "GTX 16" in card[1].upper():
        say("  to compare : Strata, tuned, on a user's GTX 1660 (issue #39): %d new tokens at %d and %.1f tok/s; next turn %d at %d and %.1f" % (STRATA_1660[0] + STRATA_1660[1]))


def about(a, first, card, fill):
    """results of an earlier run count only if all of this is the same"""
    return ["rusting", stamp(R.BIN), stamp(R.model()), card, first, a.tokens, fill]


# where "tune" starts on a small card with a long window: the best values gredo11dev measured on a GTX 1660 (issue #23: 1.9.0, q8 window
# in RAM, 512 tokens at once). --kv and --kv-host are what "rusting run" sets there anyway. Only the start: everything is still tried
GREDO = {"--chunk": "512"}


def tune_all(argv):
    a, first = start_config(argv)
    asked = command(first)  # the options of this command line, before the tuner's own start values join them
    card = opening(a, first)
    if card[2] <= R.SMALL and usual_options(a, card) and not a.chunk and not any(x == "--chunk" or x.startswith("--chunk=") for x in first["extra"]):
        # That PC had 31 GiB of RAM. With less, a part of the model lies on the SSD and every piece of a prompt reads it again, so smaller pieces cost more
        # there: both 16 GB PCs that were measured read faster with bigger ones (issue #45, 218 -> 275 tok/s; qwen4-gtx1660). Then "rusting run"'s own start
        if os.environ.get("TUNE_START") != "engine" and R.ram_gib() >= R.FEW_RAM:  # the tests: their stand-in's speeds are made for the engine's usual start
            first["args"].update(GREDO)
    fill = min(22500 if a.fill is None else a.fill, max(a.ctx - 8192, 0))
    far = 0 if a.quick or min(a.far, a.ctx - 8192) < 80000 else min(a.far, a.ctx - 8192)
    dry = tries(Tries(a, first, "tune", counting=True), card, fill)
    one = dry.count + 1
    if far:
        far_away(dry, card, far)
    if not a.quick:
        chats_at_once(dry, card, fill)
    planned = dry.count + 1
    t = Tries(a, first, "tune", saved=Saved(R.STATE + "/tune-state.json", about(a, first, card, fill), a.fresh, planned, "quick" if a.quick else "full"))
    say("card    : %s (%s)" % card[:2])
    say("tries   : about %d, each loads the model again; a gain is measured twice. Ctrl-C stops, the same command goes on%s" % (planned, "" if a.quick or a.each else
        "\n          Settings that mostly change nothing are tried %d in one start (\"+\"), and alone only if that start differs: more starts then. --each: all alone" % GROUP))
    began, t.kept_now = time.time(), lambda r: so_far(t, r, fill)
    if not a.quick and not a.build and not other_build() and R.native_build():
        say("note    : not compared: a build for every CPU with AVX2. On another PC (i5-10400) it wrote 22 %% faster than the build for that PC's own CPU, which is\n"
            "          what you have. To compare: Ctrl-C, bin/bun-engine rusting build --any-cpu (about 5 minutes), then this command again")
    t.begin("turn", card)
    t.deadline = a.minutes and began + 60 * a.minutes  # the first starts are not left out: without them there is nothing to compare with
    tries(t, card, fill)
    if t.cut:
        tell("time    : the %g minutes are used up after %d of about %d tries. The same command goes on from here (without --minutes: to the end)" % (a.minutes, t.saved.n, planned))
    best, start = t.best, next(r for r in t.results if "gen" in r)
    # a run that was cut has written every gain already; one without a gain leaves the file of the run before alone
    path = (START if os.path.exists(START) else "no settings yet: nothing was faster so far") if t.cut else so_far(t, best, fill, done=True)
    told, t.kept_now = t.cut, None  # from here on the file is written at the end of a phase
    said = lambda r: ", ".join(TIMES[k] % r[k] for k in TIMES if k in r)
    tell("best    : %s tok/s (as set up: %s)\n%s\nstart it: bin/bun-engine start rusting   (%s)\nthen    : bin/bun-engine rusting check\nall     : %s"
        % (said(best), ", ".join(TIMES[k] % start[k] for k in ("gen", "prompt")), reached(best), path, t.file))
    users = None
    if planned > one and not t.over():  # what only some need comes last, when the settings for one chat are written
        say("more    : %d further starts, %swith several chats at once. The settings above are written, so Ctrl-C from here on loses nothing"
            % (planned - one, "behind a prompt of %d tokens and " % far if far else ""))
        if far:
            far_away(t, card, far)
            if t.best["config"] != best["config"] and not t.cut:
                best = t.best
                tell("best    : faster far into a long prompt with another setting, written to %s" % so_far(t, best, fill, done=True))
        users = None if t.over() else chats_at_once(t, card, fill)
    t.saved.write(done=not t.cut)
    if t.cut and not told:
        say("time    : the %g minutes are used up. The same command goes on from here (without --minutes: to the end)" % a.minutes)
    tell("patches : " + "; ".join("%s: %s" % (what, " ".join("%02d" % n for n in got)) for what, got in by_patch(t.ended).items()) + "   (patches/rustingstrata)")
    if users:
        n = users["config"]["args"]["--parallel"]
        path = write_start(users["config"], "%s chats at once: %s tok/s" % (n, TIMES["all"] % users["all"]), START_USERS)
        tell("several users: %s\nstart it: bin/bun-engine start rusting --users %s   (%s)" % (", ".join(TIMES[k] % users[k] for k in ("all", "wait", "busy", "again") if k in users), n, path))
        tell("in a line : without --users the chats wait for each other and write %.1f in total%s" % (best["gen"], "" if users["all"] > 1.1 * best["gen"] else
            ": as good here, and each reply comes faster. Several at once then only help against waiting"))
        if users["all"] > 0:  # a token passes the layers one after the other, and card and CPU take turns: one chat cannot load the PC
            tell("hardware : one chat uses about %.0f %% of what this PC writes with %s chats at once (docs/speed.md)" % (100 * min(best["gen"] / users["all"], 1), n))
    if not a.no_report:
        field_report(asked, began, light=bool(a.quick or a.minutes))
    if not a.quick and not a.minutes and not a.no_math:
        with_math(best["config"])
    if not a.quick and not a.minutes and not a.no_jepa:
        jepa()


def together(fill):
    """what several users notice. As many chats as the server takes write at the same time; then one of them reads a prompt of `fill` tokens while
    another sends a short message, and a third asks about the same text"""
    def then(url, c):
        n, got = int(c["args"].get("--parallel") or 1), {}

        def one(i):
            try:
                got[i] = ask(url, "Chat %d of %d. Tell the story of a lighthouse keeper on island number %d, with every detail." % (i + 1, n, 7 * i + 3), 128)
            except Exception as e:
                got[i] = {"error": e}

        chats = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for x in chats:
            x.start()
        for x in chats:
            x.join()
        failed = [r["error"] for r in got.values() if "error" in r]
        if failed:
            raise RuntimeError("with %d chats at once: %s" % (n, failed[0]))
        out = {"all": sum(r["predicted_per_second"] for r in got.values())}
        if fill >= 2048:
            text = "Log of today.\n" + lines(fill // 16) + "Say OK."
            slow = threading.Thread(target=lambda: got.update(long=ask(url, text, 1, True)))
            slow.start()
            time.sleep(float(os.environ.get("TUNE_HEAD_START", 1)))  # by now it is being read
            began = time.time()
            ask(url, "Say OK.", 1)
            out["wait"] = time.time() - began
            out["quick"] = 1 / max(out["wait"], 0.05)  # below that nobody notices, and it is mostly chance
            slow.join()
            if "long" in got:
                out["busy"] = got["long"]["prompt_per_second"]
                began = time.time()
                ask(url, text[:-len("Say OK.")] + "Which station is the last one?", 1, True)
                out["again"] = time.time() - began
                out["share"] = 1 / max(out["again"], 0.05)
        return out
    return then


ONE_CHAT = ("--mtp", "--spec", "--bridge", "--specfit", "--draft-min-p", "--dflash")  # drafts: with --parallel only the draft layer's, while one chat writes (patch 33)
ONE_CHAT_ENV = ("STRATA_SNAP_DRAFTS", "STRATA_CACHE_DRAFT", SKIP, "STRATA_LEND_PREFILL", "STRATA_CARD_KV_GROW", "STRATA_KV_BLOCK_CACHE", "STRATA_MTP_ADAPT", "STRATA_MTP_FULL_VOCAB", "STRATA_VERIFY_GEMM", "STRATA_DRAFT_MIN_P")


def chats_at_once(t, card, fill):
    """the settings for several users at once, from the best ones for a single user on; the best result, None if it does not start"""
    a, best = t.a, t.best["config"]
    given = (a.parallel or 1) > 1
    first = {"args": dict({k: v for k, v in best["args"].items() if k not in ONE_CHAT}, **{"--parallel": a.parallel if given else 4}),
             "set": {k: v for k, v in best["set"].items() if k not in ONE_CHAT_ENV}, "extra": best["extra"]}
    if (a.fast or a.bridge or a.specfit) and not given:
        first["args"].pop("--fast", None)
    if getattr(a, "joined", None):  # the cards that joined by themselves: several chats were only tried on one card
        first["args"].pop("--cards", None)
    drafts = 0 if "STRATA_CACHE_DRAFT" in best["set"] else 1 if best["args"].get("--mtp") is None else best["args"]["--mtp"]  # what is best for a single chat
    kept = {k: best["set"][k] for k in ("STRATA_MTP_ADAPT", "STRATA_MTP_FULL_VOCAB", RULE) if k in best["set"]}
    usual = R.slot_drafts(card[2], first["args"]["--parallel"], usual_options(a, card), a.plain)
    if a.mtp is not None:
        first["args"]["--mtp"] = a.mtp
    elif usual and drafts != 1:
        first["args"]["--mtp"] = drafts
        first["set"].update(kept)
    u = Tries(a, first, "tune-users", then=together(min(fill, 8192)), saved=t.saved, counting=t.counting, tag="users")
    u.deadline = t.deadline
    if u.over():
        return None
    u.say("now with several chats at once (--parallel %s)" % first["args"]["--parallel"])
    if t.counting:
        u.go("%s chats at once" % first["args"]["--parallel"])
    else:
        u.steady("%s chats at once" % first["args"]["--parallel"], "all")
    if not u.best:
        u.say("several chats at once do not start here; see %s/tune.log" % R.STATE)
        return None
    if not given:
        for n in (2, 8):
            u.go("%d chats at once" % n, {"--parallel": n}, key="all", margin=1.05)
    for label, env, key, margin in USERS:
        u.go(label, env=env, key=key if key in u.best else "all", margin=margin)
    if a.mtp is None and not a.plain and (drafts or t.counting):
        if usual:
            u.go("without drafts for a chat that writes alone (patch 33)", {"--mtp": 0}, key="all", margin=1.03)
        else:
            u.go("drafts for a chat that writes alone (patch 33)", {"--mtp": max(drafts, 1)}, kept, key="gen", margin=1.05)
    t.count += u.count
    t.ended += u.ended
    return u.best


def far_away(t, card, far):
    """the search of the window far into a long prompt. Loading only the picked cells starts at 65536 tokens there, so a prompt of 22500 says nothing about it"""
    t.say("now behind a prompt of about %d tokens; each reads for minutes" % far)
    near, name = t.best, "STRATA_CUDA_QSA_GATHER"
    r = t.measure("the best so far", near["config"], far)
    if "error" in r:
        return t.say("failed: %s\nwarning : a prompt of this length does not run; see %s/tune.log" % (r["error"], R.STATE))
    t.keep(r, anew=True)
    t.say("%s tok/s" % ", ".join(TIMES[k] % r[k] for k in TIMES if k in r))
    if "RTX 20" in card[1] and not t.set("STRATA_QSA_TC"):
        t.go(TENSOR[0], env=TENSOR[1], key="read", margin=1.03, fill=far)
    tensor = t.set("STRATA_QSA_TC") == "1"  # it loads only the picked cells from 8192 tokens on
    now = t.set(name) or usual_env(t, card).get(name) or "0"
    if now != "0" and not tensor:
        t.go("window search: all cells, also far into a prompt", env={name: "0"}, key="read", margin=1.03, fill=far)
    if now != "65536" and not tensor:
        t.go(GATHER_FAR[0], env=GATHER_FAR[1], key="read", margin=1.03, fill=far)
    if now != "auto" and not tensor:
        t.go("window search: only the chosen cells, from 102400 tokens on", env=GATHER[1], key="read", margin=1.03, fill=far)
    t.go(WHOLE_CARD[0], env=WHOLE_CARD[1], key="filled", margin=1.01, fill=far)
    t.keep(dict(near, config=t.best["config"]), anew=True)  # the speeds at the end are those of an ordinary prompt


def by_rule(p):
    return "drafts: up to 3, the next only if the last was %.0f %% sure (Strata's rule, patch 40)" % (100 * float(p))


def drafts_again(t, card):
    """drafts were tried first; the switches chosen since then can turn the result round (asked for in issue #45)"""
    a = t.a
    if (a.parallel or 1) > 1 or a.mtp is not None or a.fast or a.bridge or a.specfit or a.draft_min_p or a.dflash or t.on("--dflash"):
        return
    if t.counting or drafting(t, card) and "STRATA_CACHE_DRAFT" not in t.best["config"]["set"]:
        t.go("without drafts, now with the other settings", {"--mtp": 0, "--bridge": None, "--specfit": None, "--spec": None}, NO_RULE, key="gen")
    if not t.counting and (not drafting(t, card) or t.on("--mtp") not in (None, 1)) or t.counting:
        t.go("one draft, now with the other settings", {"--mtp": 1, "--specfit": None}, dict(NO_RULE, **NOT_OWN), **(WRITES if t.counting or drafting(t, card) else {"key": "gen"}))
    if t.counting or not t.set(RULE):
        t.go(by_rule("0.5") + ", now with the other settings", {"--mtp": 3, "--bridge": None, "--specfit": None}, dict(NOT_OWN, **{RULE: "0.5"}),
             **(WRITES if t.counting or drafting(t, card) else {"key": "gen"}))


def last_word(t):
    """the best and the start once more, one after the other: over hours the PC gets warmer and its memory fuller"""
    if t.a.quick or t.best["config"] == t.first:
        return
    if t.counting:
        t.count += 2
        return
    now = []
    for label, config in (("once more: as set up", t.first), ("once more: the best", t.best["config"])):
        now.append(t.measure(label, config, again=2))
        t.say("failed: %s" % now[-1]["error"] if "error" in now[-1] else "%s tok/s" % ", ".join(TIMES[k] % now[-1][k] for k in ("gen", "prompt")))
    if any("error" in r for r in now):
        return
    start, best = now
    if best["turn"] < start["turn"]:
        t.say("warning : without a long prompt the settings as set up are as fast now. What was gained is speed behind long prompts, or chance: compare\n"
              "          both with \"bin/bun-engine measure rusting --only tuned\" and \"--only 'mtp 1'\"")


def tries(t, card, fill):
    """one setting after the other. a.quick: only those that mattered in the reports from a GTX 1660 (issues #30, #31 and #39)"""
    a, small, alone, several = t.a, card[2] <= R.SMALL, (t.a.parallel or 1) == 1, "," in str(card[0])
    if t.counting:
        t.go("as set up")
    if not t.best and not a.kv:
        t.go("again, the window in 4 bits", {"--kv": "q4"})
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    for n, name in getattr(a, "joined", ()):  # the free cards joined by themselves: more experts in video memory, but the cards work one after the other
        t.go("only the %s (--main %d)" % (name.replace("NVIDIA GeForce ", ""), n), {"--cards": None, "--main": n})
    if several and t.on("--main") is None and not a.split and str(card[0]).count(",") == 1:  # without: by the free memory of each card
        for share in ("40,60", "60,40"):
            t.go("layers: %s %% on the two cards" % share.replace(",", " and "), {"--split": share})
    if not a.chunk:  # first what reading depends on: it also decides how much room the experts have
        chunks(t, card)
    usual = usual_options(a, card)
    in_ram = (t.on("--kv-host") or usual.get("--kv-host") or "none") != "none"
    if alone and (t.on("--chunk") or usual.get("--chunk")) != "dynamic":  # that one lends the buffer by itself
        t.go(LEND[0], env=LEND[1])
        if in_ram and a.ctx > 32768:
            t.go(GROW[0], env=GROW[1])
    if small and a.vram_margin is None:
        t.go("experts: 256 instead of 512 MB kept free", {"--vram-margin": 256})
    if alone and a.mtp is None and not (a.fast or a.bridge or a.specfit or a.draft_min_p or a.dflash):
        if one_draft(a, card):  # it starts with one
            t.go("drafts: none", {"--mtp": 0})
        head = WRITES if one_draft(a, card) else {}  # the draft head is there already: more drafts take no more of the card
        for n in (1, 2) if a.quick else (1, 2, 3):
            if not (n == 1 and one_draft(a, card)) and not t.go("drafts: up to %d at once" % n, {"--mtp": n}, **head) and n > 1:
                break
        for p in ("0.5",) if a.quick else ("0.5", "0.8", "0.3"):  # Strata starts with 3 and 0.5 on every NVIDIA card
            if p != "0.3" or t.counting or t.set(RULE) == "0.5":  # more drafts still, only where the stricter rule was not better
                t.go(by_rule(p), {"--mtp": 3}, {RULE: p}, **head)
        if not a.quick:
            t.go("drafts: from the text too", {"--spec": "ngram-mod"}, {"STRATA_SNAP_DRAFTS": "8"}, **WRITES)
        t.go("drafts: from the text too (DraftBridge, patch 01)", {"--bridge": True, "--spec": None}, dict(NO_RULE, STRATA_SNAP_DRAFTS=None), **WRITES)
        if a.mtp is None:
            t.go("drafts: one, checked only if it is likely (SpecFit, patches 01, 08)", {"--specfit": True, "--mtp": 1}, NO_RULE, **head)
        if not a.quick:
            t.go("drafts: only as many as pay off (SpecFit, patches 01, 08)", {"--specfit": True, "--mtp": 4}, NO_RULE, **head)
            if not several:  # the engine does that on one card only
                t.go(OWN_DRAFTS[0], {"--mtp": 0, "--bridge": None, "--specfit": None, "--spec": None}, dict(NO_RULE, **OWN_DRAFTS[1]))
                for layers in SKIPS:
                    if layers == SKIPS[0] or t.set(SKIP):
                        t.go("drafts: by the model itself without its layers %s (patch 42)" % layers.replace("-", " to "),
                             {"--mtp": 0, "--bridge": None, "--specfit": None, "--spec": None}, dict(NO_RULE, **OWN_DRAFTS[1], **{SKIP: layers}))
        if not several and not a.boards and not a.loops and R.dflash_file():  # on a GTX 1660 at 256K it takes the room of about 500 experts more than MTP: whether that pays depends on the card and on the text
            other = dict(NO_RULE, STRATA_CACHE_DRAFT=None, STRATA_SNAP_DRAFTS=None, **{SKIP: None})
            t.go("drafts: DFlash2, a draft model of its own, up to %d at once (patch 46)" % R.DFLASH_DRAFTS, {"--dflash": True, "--mtp": None, "--bridge": None, "--specfit": None, "--spec": None}, other)
            t.go("drafts: DFlash2, up to 3 at once (patch 46)", {"--dflash": True, "--mtp": 3, "--bridge": None, "--specfit": None, "--spec": None}, other)
    few = R.ram_gib() < R.FEW_RAM  # then the model does not fit the RAM, and what was measured with 31 GiB says less
    if a.quick:
        t.go(LATER[0], env=LATER[1])
        if few:  # +3 % writing on a GTX 1660 SUPER with 16 GB of RAM (github.com/nicoloproietti/qwen4-gtx1660)
            t.go(SWITCHES[1][0], env=SWITCHES[1][1])
    else:
        if a.threads is None:
            physical, logical = cores()
            for n in sorted({max(physical - 1, 1), logical} - {physical}):
                t.go("CPU: %d threads" % n, {"--threads": n})
        t.go("CPU: threads pinned to cores", {"--pin": True})
        if not a.build and other_build():
            t.go("CPU: the build for every CPU with AVX2 instead of the one for this CPU (rusting build --any-cpu)", {"--build": "any"})
        if not a.ple_rows:
            t.go("the n-gram table always from the SSD", {"--ple-rows": "disk"})
        # Not with little RAM: what STRATA_NO_PAGEOUT turns off took the first prompt after a restart from 94 to 334 tok/s on another PC, and these tries only see later ones.
        # Nor the model file in huge pages: with 15.4 GB of RAM it wrote 8.5 instead of 34 tok/s, and the laptop hardly answered meanwhile (issue #48)
        t.many([(label, None, env) for label, env in SWITCHES + OURS + PROMPTS + SYSTEM + KERNELS if not (few and ("STRATA_NO_PAGEOUT" in env or "STRATA_HUGEPAGE" in env))])
        if drafting(t, card) or t.counting:
            t.many([(label, None, env) for label, env in DRAFTS_ON], **WRITES)
            t.go(DRAFTS_GEMM[0], env=DRAFTS_GEMM[1], offer=ROUNDS)
        if t.on("--bridge") or t.on("--spec") or t.counting:
            t.go("drafts from the text: up to 16 words", env={"STRATA_SNAP_DRAFTS": "16"}, **WRITES)
        t.many([(label, None, env) for label, env in KERNELS_ROUND + SHORT] + [("short messages: word by word below 128 tokens", {"--short": 128}, None)], offer=ROUNDS)
        if in_ram:
            physical, logical = cores()
            if logical > physical:
                t.go("window in RAM: its CPU part on %d threads" % physical, env={"STRATA_HA_THREADS": str(physical)})
        drafts, ours, plain = drafting(t, card), usual_env(t, card), []
        for label, name, on, off, why in SET:
            if (in_ram or name != "STRATA_KV_STEPS") and (drafts and a.ctx > 32768 or t.counting or name != "STRATA_MTP_WINDOW"):
                now = t.set(name) or ours.get(name)
                change = (("without " if now == on else "with ") + label, None, {name: off if now == on else on})
                if why and now == on:
                    t.go(change[0], env=change[2], offer=why)
                else:
                    plain.append(change)
        t.many(plain)
        if "RTX 20" in card[1]:
            for label, env in RTX20:
                t.go(label, env=env)
        for label, env, checks in LOSSY:
            t.go(label, {"--mtp": 2} if checks and not drafts else None, env, margin=1.03, offer="changes the answers")
        if not a.boards:
            for n in boards(t):
                t.go("%d FPGA board%s compute%s expert layers in place of the CPU (--boards, patch 25)" % (n, *(("", "s") if n == 1 else ("s", ""))), {"--boards": n}, margin=1.03, offer=WORSE)
        if a.tail_skip is None:
            t.go("CPU experts of rank 6 and lower left out (--tail-skip)", {"--tail-skip": 6}, margin=1.03, offer="changes the answers")
        if R.ram_gib() >= 24:  # the engine wants 6 GiB to spare beside the model
            t.go("the weights copied into RAM (--arena)", {"--arena": True}, margin=1.03, offer="takes about 17 GB of RAM for itself")
            t.go("the experts locked in RAM, copied without a detour", env={"STRATA_MLOCK_EXPERTS": "1"}, margin=1.03, offer="keeps about 14 GB of RAM (and wants \"ulimit -l unlimited\")")
            t.go("the n-gram table read into RAM", {"--ple-rows": "ram"})
        drafts_again(t, card)
    if fill >= 2048 and not t.over():
        t.say("now behind a prompt of about %d tokens" % fill)
        best = t.best
        r = t.measure("the best so far", best["config"], fill)
        if "error" in r and t.on("--vram-margin"):  # a long prompt may need the room that the experts took
            t.say("failed: %s" % r["error"])
            args = {k: v for k, v in best["config"]["args"].items() if k != "--vram-margin"}
            r = t.measure("again, with the usual 512 MB kept free", dict(best["config"], args=args), fill)
        if "error" in r:
            t.say("failed: %s\nwarning : nothing ran behind the long prompt; see %s/tune.log" % (r["error"], R.STATE))
        else:
            again = r if t.counting or t.over() else t.measure("the best so far", r["config"], fill, again=1)  # twice: how far reading and writing behind a long prompt jump here
            if "error" not in again and again is not r:
                t.twice(r, again)
                r = t.both(r, again)
            t.keep(r, anew=True)
            t.proven = True
            t.say("%s tok/s" % ", ".join(TIMES[k] % r[k] for k in TIMES if k in r))
            if not small and not in_ram and usual and not a.kv_host:
                in_ram = t.go("the window in RAM (--kv-host all)", {"--kv-host": "all"}, key="filled", margin=1.03, fill=fill)
            if not a.chunk:
                chunks(t, card, key="read", margin=1.05, fill=fill)
            waves(t, card, key="read", margin=1.02, fill=fill)
            if R.ram_gib() < R.FEW_RAM:
                t.go(RAM_SET[0], env=RAM_SET[1], key="read", margin=1.02, fill=fill)
            if "RTX 20" in card[1]:
                t.go(TENSOR[0], env=TENSOR[1], key="read", margin=1.02, fill=fill)
            if not a.quick:
                if not t.set("STRATA_QSA_TC"):
                    t.go(GATHER_AT[0], env=GATHER_AT[1], key="read", margin=1.02, fill=fill)
                t.many([(label, None, env) for label, env in SEARCH + (HOST_KV if in_ram else []) + [WHOLE_CARD]], key="filled", margin=1.02, fill=fill)
                if in_ram:
                    t.go(HOST_KV_FAST[0], env=HOST_KV_FAST[1], key="filled", margin=1.02, fill=fill, offer=ROUNDS)
            if in_ram:
                for label, env in BLOCKS[:1] if a.quick else BLOCKS:  # the first is the size that was best in issue #39
                    t.go(label, env=env, key="filled", margin=1.02, fill=fill)
            if not a.plain and in_ram:
                t.go(INDEX[0], env=INDEX[1], key="filled", margin=1.02, fill=fill, offer=ROUNDS)
            cpu_reads(t, card, key="read", fill=fill)
            if not a.quick:
                if not a.kv and not a.fast and a.ctx >= R.LONG:
                    if (t.on("--kv") or usual.get("--kv")) == "q4":
                        t.go("the window in 8 bits (--kv q8)", {"--kv": "q8"}, key="filled", fill=fill, offer="it takes twice the RAM")
                    else:
                        t.go("the window in 4 bits (--kv q4)", {"--kv": "q4"}, key="filled", margin=1.03, fill=fill, offer=ROUNDS)
    if not t.over():
        last_word(t)
        running(t, card)
    if not a.quick and not t.over():
        profile(t, fill)
        after_restart(t)
    return t


def tune_prompt(argv):
    """tune --prompt: what reads long, unseen prompts fastest"""
    known = tuned_options()
    a, first = start_config(joined(known, argv))
    card = opening(a, first)
    a.tokens, fill = min(a.tokens, 128), min(8000 if a.fill is None else a.fill, a.ctx - 1024)
    if fill < 512:
        die("--prompt wants a prompt of at least 512 tokens (--fill)")

    def read(url, _):
        """cold prompts: every one starts differently, so nothing of it is in the prompt cache. The first one only warms up"""
        per_line = ask(url, "Warm-up.\n" + lines(100), 1)["prompt_n"] / 100
        speeds = []
        for i in range(3):
            got = ask(url, "Report %d of this run.\n%sSay OK." % (i + 1, lines(int(fill / per_line))), 1)
            speeds.append(got["prompt_per_second"])
        return {"read": sum(speeds[1:]) / 2, "read_n": got["prompt_n"]}

    usual = usual_options(a, card).get("--chunk")
    t = Tries(a, first, "tune-prompt", then=read, saved=Saved(R.STATE + "/tune-prompt-state.json", about(a, first, card, fill), a.fresh, 21 + (card[2] <= R.SMALL) + 3 * ("RTX 20" in card[1])))
    began, t.kept_now = time.time(), lambda r: so_far(t, r, words="reads %.0f tok/s, writes %.1f" % (r["read"], r["gen"]))

    def go(label, args=None, env=None, offer=""):
        if not t.best or not a.goal or t.best["read"] < a.goal:
            t.go(label, args, env, key="read", margin=1.02, offer=offer)

    def where(c):
        """the kernels that take the card's time, in a run of its own: the engine waits after each of them then"""
        parts = t.measure("where the time goes", dict(c, set=dict(c["set"], STRATA_KPROF="1")), tokens=1, log=kernels).get("log")
        say("" if parts else "nothing in the log")
        if parts:
            say("  the card's time by kernel (copies from the RAM and the CPU's work are not in it): %s" % ", ".join("%s %.0f %%" % (n, p) for p, n in parts[:8]))

    say("goal    : %s for unseen prompts of about %d tokens. Each try loads the model again. Ctrl-C stops, the same command goes on" % ("%.0f tok/s" % a.goal if a.goal else "as fast as it gets", fill))
    if known:
        say("from    : the settings of start-tuned.sh")
    t.begin("read", card)
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    start, t.deadline = t.best, a.minutes and began + 60 * a.minutes
    where(start["config"])
    go(GATHER[0], env=GATHER[1])
    if usual == "dynamic" and not t.on("--chunk"):
        for n in lent(t, card):
            go("up to %s tokens at once" % n, env={"STRATA_CHUNK_MAX": n})
        for n in FIXED_SIZES:
            go(*fixed(n))
    if usual == "dynamic":
        for label, env in WAVES:
            go(label, {"--chunk": "dynamic"}, dict(BORROW[2], **env))
    for n in ("512",) + CHUNKS if usual != "dynamic" else ():
        if n != (t.on("--chunk") or usual) and (not n.isdigit() or int(n) < a.ctx):
            go("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n, {"--chunk": n})
    if card[2] <= R.SMALL and not t.on("--vram-margin"):
        go("256 instead of 512 MB kept free", {"--vram-margin": 256})
    if "RTX 20" in card[1]:
        for label, env in RTX20 + ([TENSOR] if fill > 8192 else []):
            go(label, env=env)
    if not a.goal or t.best["read"] < a.goal:  # how a prompt places, copies and computes its experts, and how the CPU waits for the card meanwhile
        in_ram = (t.on("--kv-host") or usual_options(a, card).get("--kv-host") or "none") != "none"
        t.many([(label, None, env) for label, env in PROMPTS + KERNELS[4:] + SYSTEM[3:] + (HOST_KV if in_ram else [])], key="read", margin=1.02)
        if R.ram_gib() < R.FEW_RAM:
            go(RAM_SET[0], env=RAM_SET[1])
        cpu_reads(t, card, key="read")
    best = t.best
    if best is not start and not t.over():
        where(best["config"])
    if not t.over():
        found = t.measure("where the time goes, part by part", dict(best["config"], set=dict(best["config"]["set"], STRATA_PF_PROF="1")), tokens=1, log=parts)
        say("failed: %s" % found["error"] if "error" in found else "done\n" + reading(found["log"]) if found.get("log") else "nothing in the log")
    t.saved.write(done=not t.cut)
    if t.cut:
        say("time    : the %g minutes are used up. The same command goes on from here" % a.minutes)
    path = (START if os.path.exists(START) else "no settings yet") if t.cut else so_far(t, best, done=True, words="reads %.0f tok/s, writes %.1f" % (best["read"], best["gen"]))
    goal = "" if not a.goal else "goal    : reached\n" if best["read"] >= a.goal else "goal    : NOT reached, %.0f tok/s are missing\n" % (a.goal - best["read"])
    say("best    : reads %.0f tok/s (as set up: %.0f), writes %.1f (%.1f)\n%sstart it: bin/bun-engine start rusting   (%s)\nall     : %s"
        % (best["read"], start["read"], best["gen"], start["gen"], goal, path, t.file))


# ---- check

def answers(url, _):
    """the greedy answers to the three texts, with what the model thought"""
    out = []
    for text in TEXTS:
        body = {"model": "qwen4", "messages": [{"role": "user", "content": text}], "max_tokens": 256, "temperature": 0, "cache_prompt": False}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        m = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]
        out.append((m.get("reasoning_content") or "") + "\0" + (m.get("content") or ""))
    return {"answers": out}


DRAFTS = ("--mtp", "--spec", "--bridge", "--specfit", "--draft-min-p", "--dflash", "--fast")


def check(argv):
    """up to four starts with the experts held in place: twice as set up (does this PC repeat its answers?), with the tuned settings
    but without drafts, and with the drafts as well"""
    tuned = tuned_options() or die("no start-tuned.sh yet: bin/bun-engine rusting tune")
    a, c = start_config(joined(tuned, argv))
    opening(a, c)
    same = ("--ctx", "--main", "--cards", "--split", "--boards", "--loops", "--kv", "--kv-host")
    drafts = any(k in c["args"] for k in DRAFTS) or "STRATA_CACHE_DRAFT" in c["set"]
    always = dict({"--mtp": 0}, **({"--kv": "q4"} if a.fast and not a.kv else {}))  # --fast also means the window in 4 bits
    if not a.prefill_cpu:  # the CPU's share of a prompt follows the clock, so with it no two starts round alike: the check is about the switches
        always["--no-prefill-cpu"] = True
    env = {k: v for k, v in c["set"].items() if k not in ("STRATA_SNAP_DRAFTS", "STRATA_CACHE_DRAFT", SKIP)}
    plain = {"args": {k: v for k, v in c["args"].items() if k in same} | always, "set": {k: v for k, v in env.items() if k not in CHECKED}, "extra": c["extra"]}
    quiet = {"args": {k: v for k, v in c["args"].items() if k not in DRAFTS} | always, "set": env, "extra": c["extra"]}
    runs = [("as set up", plain), ("the same again", plain)] + ([("tuned, without drafts", quiet)] if quiet != plain else []) + ([("tuned", dict(c, args=c["args"] | {k: v for k, v in always.items() if k != "--mtp" and k != "--kv"}))] if drafts else [])
    t, got = Tries(a, c, "check", then=answers), {}
    for label, conf in runs:  # the number of experts on the card follows the free video memory: fixed, so that every start computes the same ones there
        r = t.measure(label, dict(conf, set=dict(conf["set"], STRATA_FIXED_EXPERTS="1", STRATA_EXPERT_MB="512")), tokens=1)
        if "error" in r:
            die("%s: %s (see %s/tune.log)" % (label, r["error"], R.STATE))
        got[label] = r["answers"]
        first = got["as set up"]
        say("%-22s %s" % (label, "answers kept" if len(got) == 1 else "%d of %d answers are the same" % (sum(x == y for x, y in zip(first, r["answers"])), len(TEXTS))))
    first = got["as set up"]
    if got["the same again"] != first:
        return say("result  : cannot tell, this PC does not repeat its answers even as set up")
    if got.get("tuned, without drafts", first) != first:
        say("result  : DIFFERENT answers from the settings. Leave them out one by one in %s and check again" % START)
        raise SystemExit(1)
    if got.get("tuned", first) != first:
        return say("result  : the settings leave the answers unchanged; with drafts some differ. The engine's documentation allows that where two words are\n"
                   "          about equally likely; read them in %s" % t.file)
    say("result  : same answers, the settings only save time")
