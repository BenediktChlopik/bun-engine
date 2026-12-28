"""scripts/rusting.py tune and check: the tuning of Strata (strata_tune.py) for RustingStrata, with the settings that this engine has"""
import json
import os
import re
import shlex
import threading
import time
import urllib.request

import rusting as R
from bench_tps import ask, lines
from rusting import die, say
from strata_tune import TEXTS, joined
from tries import COLD, Saved, conditions, mean, reached, stamp, stoppable, turn
from tune import free_port, run_once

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
OURS = [("SSD: a reader outside the pinned CPU threads", {"STRATA_CPU_PREFETCH": "1"}),
        ("SSD: compute the experts in RAM while others load", {"STRATA_EXPERT_TIERING": "1"}),
        ("SSD: all rows of the n-gram table at once", {"STRATA_PLE_WILLNEED": "1"}),
        ("experts: change places beside the next token", {"STRATA_SWAP_DEFER": "1"})]
ON_CARD = ("the saved copy of the state on the card, not in RAM", {"STRATA_SAVED_HOST": "0"})  # "rusting run" puts it into the RAM on a small card
LEND = ("experts: use the prompt buffer between prompts", {"STRATA_LEND_PREFILL": "1"})
GROW = ("window in RAM: its buffers on the card grow with the chat", {"STRATA_CARD_KV_GROW": "1"})
OWN_DRAFTS = ("drafts: by the experts on the card alone", {"STRATA_CACHE_DRAFT": "2"})
BLOCKS = [("window in RAM: %s MB of it on the card" % n, {"STRATA_KV_BLOCK_CACHE": n}) for n in ("64", "128")]
# The other settings of the engine that can change the speed on an NVIDIA card with this model; the standard tune tries every one. What is left
# out, and why, is in LEFT_OUT (tests/bantam/rusting_check.py compares both with the engine's source).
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
           ("kernels: prompts in blocks of 32", {"STRATA_GEMM_BK": "32"}),
           ("kernels: prompts in blocks of 128", {"STRATA_GEMM_BK": "128"}),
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
DRAFTS_ON = [("drafts: always, also after many wrong ones", {"STRATA_MTP_ADAPT": "0"}), ("drafts: chosen from all words", {"STRATA_MTP_FULL_VOCAB": "1"})]
DRAFTS_GEMM = ("drafts: checked by the prompts' kernels", {"STRATA_VERIFY_GEMM": "2"})
# patch 18; the second number: experts of a layer that stay on the card meanwhile
WAVES = [("prompts: layer by layer, %s" % label, {"STRATA_PF_WAVE": n, "STRATA_PF_ADAPT": None}) for label, n in
         (("8192 tokens at once", "8192"), ("4096 tokens at once", "4096"), ("16384 tokens and all experts", "16384,256"))]
SHORT = [("short messages: experts on the CPU below %s tokens" % n, {"STRATA_SHORT_CPU": n}) for n in ("128", "512")]  # patch 21
# With several chats at once (--parallel): patches 17, 19, 20, 22, and the engine's own two
USERS = [("short messages before long prompts (AgentServe)", {"STRATA_QUEUE": "1"}, "quick", 1.05),
         ("the same, and the others write faster meanwhile", {"STRATA_QUEUE": "120"}, "quick", 1.05),
         ("each chat continues from what another has read", {"STRATA_CKPT": "1"}, "share", 1.05),
         ("the right number of chats a step (BigRabbit)", {"STRATA_RIGHT_SIZE": "1"}, "all", 1.02),
         ("at most 2 chats a step", {"STRATA_STEP_ROWS": "2", "STRATA_RIGHT_SIZE": None}, "all", 1.02),
         ("up to 8 chats a step", {"STRATA_STEP_ROWS": "8"}, "all", 1.02),
         ("the prompts' kernels from 4 chats on", {"STRATA_BATCH_MIN": "4"}, "all", 1.02),
         ("chats run ahead layer by layer (Bevy)", {"STRATA_RUN_AHEAD": "1"}, "all", 1.02),
         ("the same with up to 8 chats a step", {"STRATA_RUN_AHEAD": "1", "STRATA_STEP_ROWS": "8"}, "all", 1.02)]
LEFT_OUT = {
    'set by an option or by "rusting run"': "SPECFIT DRAFTBRIDGE SPEC_SNAP IQ3_FAST KV_STEPS MTP_WINDOW PF_PARK_MB KV KV_K KV_V KV_HOST KV_Q8 "
        "PLE DIRECT_ROWS PRELOAD_PLE WEIGHT_ARENA CPU_FRAC EXPERT_MB FIXED_EXPERTS NVRTC MODEL BENCH_THREADS",
    "slower or no use here, says the engine's documentation or source": "QSA_SCORE QSA_TILE_SKIP NO_GRAPH NO_GPU_TOPK MTP_FILL_STEP MTP_FILL_FULL MTP_ADAPT_THRESH PRELOAD_THREADS PRELOAD_DEFER "
        "REGISTER_EXPERTS CUDA_QSA_GATHER_FACTOR RPW GEMV_BLOCK_MOE GEMV_BLOCK_DENSE RESET_COUNTS KV_GROW_MOE KV_WINDOW PAIR_ROWS CPU_WAIT_TIMEOUT_MS ZERO_COPY_EXPERTS CKPT_DIR CKPT_EVERY",
    "other kinds of weights, more cards, or a CPU without a card": "PF_PIPE PF_PINNED SPLIT RPC_KEY RPC_TIMEOUT Q4K_X8 Q6K_REPACK KPREFILL Q8O CPU_SHARED_INT PTQ1_REPACK TQ_F32 RPW_TQ CPU_PREFILL_CHUNK "
        "SMEM_CARVEOUT LORA_HOST GEMM_TC WDDM_SLACK_MB SHARED_SSSE3 DFLASH_GATE DFLASH_GEMM DFLASH_BLOCK DFLASH_STEPS DFLASH_RECONVERT DFLASH_PMIN DFLASH_TOPK_CHECK DFLASH_Q8 DFLASH_Q4 DFLASH_CPU_TOPK EAGLE3_RECONVERT "
        "COMBINE_SCALE",
    "AMD, Intel and integrated GPUs": "HIP* VK_* WMMA* IDX_WMMA QSA_GATHER QSA_GATHER_WMMA QSA_PAR CTRL_TILE MMA_AMD MOE_BATCH MAP_EXPERTS DENSE_PREFETCH SMEM_LIMIT",
    "other models": "DS_* G4_* GLM_* NEMO_* KOL_* HY4* INK_* RAON_* MUSE_* GIGA_* SPARK* MLA_SIMT QWEN4",
    "logs, tests and comparisons": "KPROF PF_PROF MOE_STATS QSA_STATS QSA_SCORE_CHECK MTP_TRACE NAN_TRACE VERBOSE STATUS_INTERVAL TEST_* CALIB_CHILD CPU_PARITY_MODEL CPU_REF BENCH_DEVICE WRITE_TABLES LLAMA_NUMERICS "
        "SCALAR AVX512 AVXVNNI_VARIANT NO_AVXVNNI NO_DP4A FORCE_AVX2 IQ3_FAST_ALL VIT_SCALAR CUDA_SYNC HA_PROF LEND_CHECK KV_RESIZE_TEST_MODEL CUBIN_CACHE_DIR NVRTC_OPTS WARMUP",
    "server, pictures and tools": "API_KEY ALLOWED_HOSTS ALLOW_PRIVATE_IMAGE_URLS MCP MCP_TIMEOUT SANDBOX_* VISION_* VIDEO_* IMAGE_* NO_UPDATE_CHECK",
}
# These change the answers: only told, never kept
LOSSY = [("weak experts of a check left out (LuckySpec)", {"STRATA_COPRUNE": "1"}, True), ("experts on the card preferred (CECAR, PSR)", {"STRATA_ROUTE_NEAR": "1.5"}, False)]
RTX20 = [("prompts on int8 tensor cores", {"STRATA_TURING_I8": "1"}), ("prompts with integers, without tensor cores", {"STRATA_GEMM_FMA": "1"})]
# patch 15, rounds differently, so it is only told
INDEX = ("experts: more of them, the window search in half floats", {"STRATA_QSA_F16": "1"})
ROUNDS = "changes the answers a little"
GATHER = ("window search: only the chosen cells", {"STRATA_CUDA_QSA_GATHER": "auto"})  # the engine calls it experimental: "check" compares the answers
CHECKED = {k for _, env in SWITCHES + OURS + BLOCKS + PROMPTS + SYSTEM + KERNELS + HOST_KV + SEARCH + DRAFTS_ON + WAVES + [GATHER, LEND, GROW, ON_CARD] for k in env} | {"STRATA_HA_THREADS", "STRATA_MLOCK_EXPERTS"}
HOLD = {"gen": 0.97, "prompt": 0.9, "filled": 0.97, "read": 0.95, "all": 0.95, "quick": 0.8, "share": 0.8}  # what gains elsewhere may cost, of the best value kept so far (not try by try)
TIMES = {"gen": "writes %.1f", "prompt": "reads %.0f", "filled": "writes %.1f behind the long prompt", "read": "reads the long prompt at %.0f",
         "all": "all chats together write %.1f", "wait": "a short message waits %.1f s behind a long prompt", "busy": "which is read at %.0f",
         "again": "another question about it takes %.1f s"}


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
    ap.add_argument("--goal", type=float, default=0)
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    cut = argv.index("--") if "--" in argv else len(argv)
    a, plain = ap.parse_args(argv[:cut]), vars(ap.parse_args([]))
    own = ("set", "port", "dry_run", "tokens", "fill", "goal", "prompt", "quick", "fresh")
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


def write_start(config, note, path=START):
    with open(path, "w") as f:
        f.write("#!/usr/bin/env bash\n# written by bin/bun-engine rusting tune: %s\n%s exec %s \"$@\"\n"
                % (note, " ".join("%s=%s" % (k, shlex.quote(os.environ[k])) for k in KEEP if k in os.environ), " ".join(map(shlex.quote, LAUNCH + command(config)))))
    os.chmod(path, 0o755)
    return path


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


class Tries:
    """starts the engine with one setting after the other; `best` is the fastest one so far"""

    def __init__(self, a, first, name, then=None, saved=None, counting=False, tag=None):
        """then(url, config): asks the server more.   saved: where every result goes, for a run that is stopped.   counting: starts nothing,
        only counts the tries.   tag: keeps these results apart from others in `saved`"""
        self.a, self.first, self.file, self.then, self.tag = a, first, "%s/%s.json" % (R.STATE, name), then, tag
        self.results, self.best, self.high, self.noise = [], None, {}, 1.0
        self.saved, self.counting, self.count = saved, counting, 0
        os.makedirs(R.STATE, exist_ok=True)

    def say(self, *text):
        if not self.counting:
            say(*text)

    def measure(self, label, c, fill=0, tokens=None, again=0, log=None):
        """again: the same setting once more (or COLD).   log(text of the engine's output): more for the result"""
        if self.counting:
            self.count += again < 1
            r = dict({k: 1.0 for k in ("gen", "prompt")}, **({k: 1.0 for k in ("filled", "read", "all", "quick", "share")} if fill or self.then else {}), label=label, config=c)
            self.results.append(r)
            return dict(r, turn=1.0)
        if self.saved and again < 1:
            self.saved.begin(label, 46)

        def start():
            port = free_port()
            r = run_once(LAUNCH + command(c, port), dict(os.environ), R.STATE + "/tune.log", port, tokens or self.a.tokens, fill, then=self.then and (lambda url: self.then(url, c)))
            if r.get("long_read"):
                r["read"] = r["long_read"][1]
            if log and "error" not in r:
                with open(R.STATE + "/tune.log", errors="replace") as f:
                    r["log"] = log(f.read())
            return r

        r = self.saved.run([c, fill, tokens or self.a.tokens, again, bool(log)] + ([self.tag] if self.tag else []), start) if self.saved else start()
        r = dict(r, label=label, config=c)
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

    def begin(self, key):
        """the first starts: one that only brings the model from the disk into the file cache, then twice as set up. How far those two are apart
        is what a gain must beat (issue #30: the same settings wrote 22 tok/s after a cold start and 32 later)"""
        if self.saved.found:
            say("going on: %d results of the run that was stopped are used again" % self.saved.found)
        for line in conditions(R.STATE):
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
                self.keep(self.both(self.best, again), anew=True)
                self.say("noise   : the same setting twice differs by %.1f %%; smaller gains do not count" % (100 * (self.noise - 1)))

    @staticmethod
    def both(a, b):
        r = mean(a, b)
        return dict(r, turn=turn(r))

    def on(self, option):
        return self.best["config"]["args"].get(option)

    def go(self, label, args=None, env=None, key="turn", margin=1.01, offer="", fill=0):
        """tries a change of the best setting and keeps it if `key` gets better by the margin, twice, and nothing else suffers (HOLD).
        key "turn": reading and writing together, over one turn of an agent.   offer: why it is only told, never kept"""
        old = self.best["config"] if self.best else self.first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"]}
        c = dict(c, args={k: v for k, v in c["args"].items() if v is not None and v is not False}, set={k: v for k, v in c["set"].items() if v is not None})
        if any(r["config"] == c and (key in r or "error" in r) for r in self.results):
            return False
        r, best = self.measure(label, c, fill), self.best
        if "error" in r:
            self.say("failed: %s" % r["error"])
            return False
        gains = lambda r: not best or key not in best or r[key] > best[key] * max(margin, self.noise)
        suffers = lambda r: [k for k in HOLD if k in r and r[k] < self.high.get(k, 0) * HOLD[k]]
        if best and gains(r) and not suffers(r) and not self.counting:  # one lucky start is not a gain
            again = self.measure(label, c, fill, again=1)
            r = r if "error" in again else self.both(r, again)
        faster, worse = gains(r), suffers(r)
        said = "" if not faster else "   (not kept: slower elsewhere)" if worse else "   (faster, but %s: your choice)" % offer if offer else "   <- best"
        self.say("%s tok/s%s" % (", ".join(TIMES[k] % r[k] for k in TIMES if k in r), said))
        if faster and not worse and not offer:
            self.keep(r)
            return True
        return False


def opening(a, first):
    """what both ways of tuning ask first: (name, MiB) of the card"""
    found = R.cards()
    if not found:
        die("nvidia-smi finds no card")
    main = a.main if a.main is not None else R.usual_card(found)
    card = next((c for c in found if c[0] == main), None) or die("no card %d" % main)
    if a.dry_run:
        say("the first of the tries:\nbin/bun-engine rusting run %s" % shlex.join(command(first)))
        raise SystemExit(0)
    R.ready_to_run()
    return card


def chunks(t, card, **how):
    """other sizes of the pieces in which a prompt is read"""
    usual = dict(R.small_card(t.a.ctx, card[2], t.a.plain)).get("--chunk")
    if usual == "dynamic":  # a prompt borrows the experts' room (patch 16), at most for so many tokens
        for n in lent(t):
            t.go("prompts: up to %s tokens at once" % n, env={"STRATA_CHUNK_MAX": n}, **how)
        return t.go(*FIXED, **how)
    for n in CHUNKS[:2] if t.a.quick else CHUNKS:
        if n != usual and (not n.isdigit() or int(n) < t.a.ctx) and not (n == "dynamic" and (t.a.parallel or 1) > 1):
            t.go("prompts: %s" % ("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n), {"--chunk": n}, **how)


# the other way round (patches 03 and 10): the prompts' room is small and holds experts between prompts
FIXED = ("prompts: 512 tokens at once, in a buffer of their own", {"--chunk": "512"}, dict({"STRATA_PF_LEND": "0", "STRATA_CHUNK_MAX": None}, **LEND[1], **GROW[1]))


def waves(t, card, **how):
    """prompts layer by layer (patch 18), where they borrow the experts' room"""
    if (t.on("--chunk") or dict(R.small_card(t.a.ctx, card[2], t.a.plain)).get("--chunk")) == "dynamic":
        for label, env in WAVES[:1] if t.a.quick else WAVES:
            t.go(label, env=env, **how)


def lent(t):
    return ("4096",) if t.a.quick else ("1024", "4096")


def tune(argv):
    return stoppable(lambda: (tune_prompt if "--prompt" in argv else tune_all)(argv), " ".join(["bin/bun-engine rusting tune"] + argv))


def about(a, first, card, fill):
    """results of an earlier run count only if all of this is the same"""
    return ["rusting", stamp(R.BIN), stamp(R.model()), card, first, a.tokens, fill, a.quick]


def tune_all(argv):
    a, first = start_config(argv)
    card = opening(a, first)
    fill = min(22500 if a.fill is None else a.fill, max(a.ctx - 8192, 0))
    dry = tries(Tries(a, first, "tune", counting=True), card, fill)
    if not a.quick:
        several(dry, fill)
    planned = dry.count + 1
    t = Tries(a, first, "tune", saved=Saved(R.STATE + "/tune-state.json", about(a, first, card, fill), a.fresh, planned))
    say("card    : %d (%s)" % card[:2])
    say("tries   : about %d, each loads the model again; a gain is measured twice. Ctrl-C stops, the same command goes on" % planned)
    t.begin("turn")
    tries(t, card, fill)
    users = None if a.quick else several(t, fill)
    t.saved.write(done=True)
    best, start = t.best, next(r for r in t.results if "gen" in r)
    path = write_start(best["config"], ", ".join(TIMES[k] % best[k] for k in TIMES if k in best) + " tok/s")
    say("best    : %s tok/s (as set up: %s)\n%s\nstart it: bin/bun-engine start rusting   (%s)\nthen    : bin/bun-engine rusting check\nall     : %s"
        % (", ".join(TIMES[k] % best[k] for k in TIMES if k in best), ", ".join(TIMES[k] % start[k] for k in ("gen", "prompt")), reached(best), path, t.file))
    if users:
        n = users["config"]["args"]["--parallel"]
        path = write_start(users["config"], "%s chats at once: %s tok/s" % (n, TIMES["all"] % users["all"]), START_USERS)
        say("several users: %s\nstart it: bin/bun-engine start rusting --users %s   (%s)" % (", ".join(TIMES[k] % users[k] for k in ("all", "wait", "busy", "again") if k in users), n, path))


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
            out["quick"] = 1 / max(out["wait"], 1e-3)
            slow.join()
            if "long" in got:
                out["busy"] = got["long"]["prompt_per_second"]
                began = time.time()
                ask(url, text[:-len("Say OK.")] + "Which station is the last one?", 1, True)
                out["again"] = time.time() - began
                out["share"] = 1 / max(out["again"], 1e-3)
        return out
    return then


ONE_CHAT = ("--mtp", "--spec", "--bridge", "--specfit")  # drafts, which --parallel does not have
ONE_CHAT_ENV = ("STRATA_SNAP_DRAFTS", "STRATA_CACHE_DRAFT", "STRATA_LEND_PREFILL", "STRATA_CARD_KV_GROW", "STRATA_KV_BLOCK_CACHE", "STRATA_MTP_ADAPT", "STRATA_MTP_FULL_VOCAB", "STRATA_VERIFY_GEMM")


def several(t, fill):
    """the settings for several users at once, from the best ones for a single user on; the best result, None if it does not start"""
    a, best = t.a, t.best["config"]
    given = (a.parallel or 1) > 1
    first = {"args": dict({k: v for k, v in best["args"].items() if k not in ONE_CHAT}, **{"--parallel": a.parallel if given else 4}),
             "set": {k: v for k, v in best["set"].items() if k not in ONE_CHAT_ENV}, "extra": best["extra"]}
    if (a.fast or a.bridge or a.specfit) and not given:
        first["args"].pop("--fast", None)
    u = Tries(a, first, "tune-users", then=together(min(fill, 8192)), saved=t.saved, counting=t.counting, tag="users")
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
    t.count += u.count
    return u.best


def tries(t, card, fill):
    """one setting after the other. a.quick: only those that mattered in the reports from a GTX 1660 (issues #30 and #31)"""
    a, small, alone = t.a, card[2] <= R.SMALL, (t.a.parallel or 1) == 1
    if t.counting:
        t.go("as set up")
    if not t.best and not a.kv:
        t.go("again, the window in 4 bits", {"--kv": "q4"})
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    if not a.chunk:  # first what reading depends on: it also decides how much room the experts have
        chunks(t, card)
    usual = dict(R.small_card(a.ctx, card[2], a.plain))
    in_ram = (t.on("--kv-host") or usual.get("--kv-host") or "none") != "none"
    if alone and (t.on("--chunk") or usual.get("--chunk")) != "dynamic":  # that one lends the buffer by itself
        t.go(LEND[0], env=LEND[1])
        if in_ram and a.ctx > 32768:
            t.go(GROW[0], env=GROW[1])
    if small and a.vram_margin is None:
        t.go("experts: 256 instead of 512 MB kept free", {"--vram-margin": 256})
    if alone and a.mtp is None and not (a.fast or a.bridge or a.specfit):
        for n in (1,) if a.quick else (1, 2, 3):
            if not t.go("drafts: up to %d at once" % n, {"--mtp": n}) and n > 1:
                break
        if not a.quick:
            t.go("drafts: from the text too", {"--spec": "ngram-mod"}, {"STRATA_SNAP_DRAFTS": "8"})
        t.go("drafts: from the text too (DraftBridge)", {"--bridge": True, "--spec": None}, {"STRATA_SNAP_DRAFTS": None})
        if not a.quick:
            t.go("drafts: only as many as pay off (SpecFit)", {"--specfit": True, "--mtp": 4})
            t.go(OWN_DRAFTS[0], {"--mtp": 0, "--bridge": None, "--specfit": None, "--spec": None}, OWN_DRAFTS[1])
    if not a.quick:
        if a.threads is None:
            physical, logical = cores()
            for n in sorted({max(physical - 1, 1), logical} - {physical}):
                t.go("CPU: %d threads" % n, {"--threads": n})
        t.go("CPU: threads pinned to cores", {"--pin": True})
        if small and not a.plain:
            t.go("CPU: the experts' rows not fetched ahead", env={"STRATA_ROW_PF": "0"})
        if not a.ple_rows:
            t.go("the n-gram table always from the SSD", {"--ple-rows": "disk"})
        for label, env in SWITCHES + OURS + ([ON_CARD] if small else []) + PROMPTS + SYSTEM + KERNELS:
            t.go(label, env=env)
        if t.on("--mtp") or t.on("--bridge") or t.counting:
            for label, env in DRAFTS_ON:
                t.go(label, env=env)
            t.go(DRAFTS_GEMM[0], env=DRAFTS_GEMM[1], offer=ROUNDS)
        if t.on("--bridge") or t.on("--spec") or t.counting:
            t.go("drafts from the text: up to 16 words", env={"STRATA_SNAP_DRAFTS": "16"})
        for label, env in KERNELS_ROUND + SHORT:
            t.go(label, env=env, offer=ROUNDS)
        t.go("short messages: word by word below 128 tokens", {"--short": 128}, offer=ROUNDS)
        if in_ram:
            physical, logical = cores()
            if logical > physical:
                t.go("window in RAM: its CPU part on %d threads" % physical, env={"STRATA_HA_THREADS": str(physical)})
        if "RTX 20" in card[1]:
            for label, env in RTX20:
                t.go(label, env=env, offer="rounds prompts another way")
        for label, env, checks in LOSSY:
            if not checks or t.on("--mtp") or t.on("--bridge") or t.counting:
                t.go(label, env=env, margin=1.03, offer="changes the answers")
        if a.tail_skip is None:
            t.go("CPU experts of rank 6 and lower left out (--tail-skip)", {"--tail-skip": 6}, margin=1.03, offer="changes the answers")
        if R.ram_gib() >= 24:  # the engine wants 6 GiB to spare beside the model
            t.go("the weights copied into RAM (--arena)", {"--arena": True}, margin=1.03, offer="takes about 17 GB of RAM for itself")
            t.go("the experts locked in RAM, copied without a detour", env={"STRATA_MLOCK_EXPERTS": "1"}, margin=1.03, offer="keeps about 14 GB of RAM (and wants \"ulimit -l unlimited\")")
            t.go("the n-gram table read into RAM", {"--ple-rows": "ram"})
    if fill >= 2048:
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
            t.keep(r, anew=True)
            t.say("%s tok/s" % ", ".join(TIMES[k] % r[k] for k in TIMES if k in r))
            t.go(GATHER[0], env=GATHER[1], key="read", margin=1.02, fill=fill)
            if not a.chunk:
                chunks(t, card, key="read", margin=1.05, fill=fill)
            waves(t, card, key="read", margin=1.02, fill=fill)
            if not a.quick:
                t.go(GATHER_AT[0], env=GATHER_AT[1], key="read", margin=1.02, fill=fill)
                for label, env in SEARCH + (HOST_KV if in_ram else []):
                    t.go(label, env=env, key="filled", margin=1.02, fill=fill)
                if in_ram:
                    t.go(HOST_KV_FAST[0], env=HOST_KV_FAST[1], key="filled", margin=1.02, fill=fill, offer=ROUNDS)
            if in_ram:
                for label, env in BLOCKS[:1] if a.quick else BLOCKS:
                    t.go(label, env=env, key="filled", margin=1.02, fill=fill)
            if not a.plain and in_ram:
                t.go(INDEX[0], env=INDEX[1], key="filled", margin=1.02, fill=fill, offer=ROUNDS)
            if not a.quick:
                t.go("prompts: some experts on the CPU (--prefill-cpu)", {"--prefill-cpu": True}, key="read", margin=1.05, fill=fill, offer=ROUNDS)
                if not a.kv and not a.fast and a.ctx >= R.LONG and t.on("--kv") != "q4":
                    t.go("the window in 4 bits (--kv q4)", {"--kv": "q4"}, key="filled", margin=1.03, fill=fill, offer=ROUNDS)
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

    usual = dict(R.small_card(a.ctx, card[2], a.plain)).get("--chunk")
    t = Tries(a, first, "tune-prompt", then=read, saved=Saved(R.STATE + "/tune-prompt-state.json", about(a, first, card, fill), a.fresh, 14 + (card[2] <= R.SMALL) + 2 * ("RTX 20" in card[1])))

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
    t.begin("read")
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    start = t.best
    where(start["config"])
    go(GATHER[0], env=GATHER[1])
    if usual == "dynamic" and not t.on("--chunk"):
        for n in lent(t):
            go("up to %s tokens at once" % n, env={"STRATA_CHUNK_MAX": n})
        go(*FIXED)
        for label, env in WAVES:
            go(label, env=env)
    for n in ("512",) + CHUNKS if usual != "dynamic" else ():
        if n != (t.on("--chunk") or usual) and (not n.isdigit() or int(n) < a.ctx):
            go("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n, {"--chunk": n})
    if card[2] <= R.SMALL and not t.on("--vram-margin"):
        go("256 instead of 512 MB kept free", {"--vram-margin": 256})
    if "RTX 20" in card[1]:
        for label, env in RTX20:
            go(label, env=env, offer="rounds prompts another way")
    go("some experts on the CPU (--prefill-cpu)", {"--prefill-cpu": True}, offer=ROUNDS)
    best = t.best
    if best is not start:
        where(best["config"])
    t.saved.write(done=True)
    path = write_start(best["config"], "reads %.0f tok/s, writes %.1f" % (best["read"], best["gen"]))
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


DRAFTS = ("--mtp", "--spec", "--bridge", "--specfit", "--fast")


def check(argv):
    """up to four starts with the experts held in place: twice as set up (does this PC repeat its answers?), with the tuned settings
    but without drafts, and with the drafts as well"""
    tuned = tuned_options() or die("no start-tuned.sh yet: bin/bun-engine rusting tune")
    a, c = start_config(joined(tuned, argv))
    opening(a, c)
    same = ("--ctx", "--main", "--kv", "--kv-host")
    drafts = any(k in c["args"] for k in DRAFTS) or "STRATA_CACHE_DRAFT" in c["set"]
    always = dict({"--mtp": 0}, **({"--kv": "q4"} if a.fast and not a.kv else {}))  # --fast also means the window in 4 bits
    env = {k: v for k, v in c["set"].items() if k not in ("STRATA_SNAP_DRAFTS", "STRATA_CACHE_DRAFT")}
    plain = {"args": {k: v for k, v in c["args"].items() if k in same} | always, "set": {k: v for k, v in env.items() if k not in CHECKED}, "extra": c["extra"]}
    quiet = {"args": {k: v for k, v in c["args"].items() if k not in DRAFTS} | always, "set": env, "extra": c["extra"]}
    runs = [("as set up", plain), ("the same again", plain)] + ([("tuned, without drafts", quiet)] if quiet != plain else []) + ([("tuned", c)] if drafts else [])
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
