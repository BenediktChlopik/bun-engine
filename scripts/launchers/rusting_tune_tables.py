"""rusting tune, its tables: what is tried (options, the engine's switches and their values, the prompts) and what counts as a gain.
A part of rusting_tune.py, which is the file to import."""

import os

import rusting as R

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
        ("experts: 2 to 4 rows of an IQ3 expert read together (patch 53)", {"STRATA_ROWS_IQ3": "1"}),
        ("experts: gate, up and SwiGLU in one kernel start (patch 54)", {"STRATA_MOE_SWIGLU": "1"}),
        ("weights: 2 to 4 rows read together outside the experts too (patch 56)", {"STRATA_ROWS_DENSE": "1"}),
        ("weights: the same, never more than 2 rows (patch 56)", {"STRATA_ROWS_DENSE": "2"}),
        ("weights: the same, 4 rows with drafts as well (patch 56)", {"STRATA_ROWS_DENSE": "4"}),
        ("streams: read in fewer starts, files with BF16 stream matrices (patch 58)", {"STRATA_HC_BF16": "1"}),
        ("window: each sparse layer prepared in one launch instead of three (patch 63)", {"STRATA_QSA_INDEX_FUSE": "1"}),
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
PROMPTS = [("prompts: streams written, normed and rounded in one kernel start (patch 57)", {"STRATA_PF_HC": "1"}),
           ("prompts: the n-gram rows unpacked by the card (patch 59)", {"STRATA_PLE_RAW": "1"}),
           ("prompts: experts placed freely after each", {"STRATA_PREFILL_PROTECT": "0"}),
           ("prompts: experts placed after every second piece", {"STRATA_PF_ADAPT": "2"}),
           ("prompts: 96 experts copied ahead of each layer", {"STRATA_STAGE_EARLY": "96"}),
           ("prompts: 192 experts copied ahead, fewer for short ones", {"STRATA_STAGE_EARLY": "192", "STRATA_STAGE_EARLY_SCALE": "1"}),
           ("prompts: the experts copied ahead picked by what the prompt used (patch 84)", {"STRATA_STAGE_PREDICT": "1"}),
           ("prompts: experts in RAM copied first, each group computed when it is there (patch 84)", {"STRATA_COPY_READY": "1"}),
           ("prompts: all experts copied ahead, also in pieces of 512 (patch 85)", {"STRATA_STAGE_EARLY": "256", "STRATA_STAGE_MIN": "512"}),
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
    'set by an option or by "rusting run"': "SPECFIT DRAFTBRIDGE LOOP_GUARD TRIM_LOOPS TOOL_CHECK COUNT_TERM SPEC_SNAP KV KV_K KV_V KV_HOST KV_Q8 DFLASH_GATE DFLASH_WINDOW "
        "PLE DIRECT_ROWS PRELOAD_PLE WEIGHT_ARENA CPU_FRAC EXPERT_MB FIXED_EXPERTS NVRTC MODEL BENCH_THREADS RPC_HANDOVER RPC_STAGES KV_STORE",
    "slower or no use here, says the engine's documentation or source": "QSA_SCORE QSA_TILE_SKIP NO_GRAPH NO_GPU_TOPK MTP_FILL_STEP MTP_FILL_FULL MTP_ADAPT_THRESH PRELOAD_THREADS PRELOAD_DEFER "
        "REGISTER_EXPERTS CUDA_QSA_GATHER_FACTOR RPW GEMV_BLOCK_MOE GEMV_BLOCK_DENSE RESET_COUNTS KV_GROW_MOE KV_WINDOW PAIR_ROWS CPU_WAIT_TIMEOUT_MS ZERO_COPY_EXPERTS CKPT_DIR CKPT_EVERY SHELF_END SHELF_EVERY "
        "PLE_CACHE_MB",
    "other kinds of weights, more cards, or a CPU without a card": "PF_PIPE PF_PINNED SPLIT RPC_KEY RPC_TIMEOUT RPC_GUESS_FIRST RPC_GUESS_SECOND RPC_ROUNDS Q4K_X8 Q6K_REPACK KPREFILL Q8O CPU_SHARED_INT PTQ1_REPACK TQ_F32 RPW_TQ CPU_PREFILL_CHUNK "
        "SMEM_CARVEOUT KQUANT_FMA CPU_FLASH_ATTN LORA_HOST GEMM_TC WDDM_SLACK_MB SHARED_SSSE3 DFLASH_GEMM DFLASH_BLOCK DFLASH_STEPS DFLASH_RECONVERT DFLASH_PMIN DFLASH_TOPK_CHECK DFLASH_Q8 DFLASH_Q4 DFLASH_CPU_TOPK EAGLE3_RECONVERT "
        "COMBINE_SCALE",
    "AMD, Intel, Apple and integrated GPUs": "HIP* VK_* SPV_DIR METAL_* WMMA* IDX_WMMA QSA_GATHER QSA_GATHER_WMMA CTRL_TILE MMA_AMD MOE_BATCH MAP_EXPERTS DENSE_PREFETCH SMEM_LIMIT",
    "other models": "DS_* DSPARK_* G4_* GLM_* NEMO_* KOL_* HY4* INK_* RAON_* MUSE_* SPEC CASCADE_* MELLUM_* GIGA_* SPARK* MLA_SIMT QWEN4",
    "acts only on requests with a grammar, which tune does not send (patch 101)": "FORCED_DRAFT",
    "logs, tests and comparisons": "RPC_TIMES DRAFT_MISSES DRAFT_EXPERTS DRAFT_SHARED KPROF PF_IDLE PF_PROF PF_STATS KV_PROF KV_DEBUG DUMP FORCE TOP5 MOE_STATS QSA_STATS QSA_SCORE_CHECK MTP_TRACE NAN_TRACE VERBOSE STATUS_INTERVAL TEST_* CALIB_CHILD RPC_QWEN4 CPU_PARITY_MODEL CPU_REF BENCH_DEVICE WRITE_TABLES LLAMA_NUMERICS "
        "SCALAR AVX512 AVXVNNI_VARIANT NO_AVXVNNI NO_DP4A FORCE_AVX2 IQ3_FAST_ALL VIT_SCALAR CUDA_SYNC HA_PROF LEND_CHECK KV_RESIZE_TEST_MODEL RPC_QWEN4 CUBIN_CACHE_DIR NVRTC_OPTS WARMUP VERIFY_TIMES PLACES_COUNT FORCED_COUNT LOGPROBS",
    # upstream 1.9.3, never tried here
    "only with the engine's --kv-stream or --resident-layers, which nothing of ours passes": "KV_STREAM KV_STREAM_MTP KV_RESIDENT_MIB KV_RESIDENT_MIB_DECODE KV_RING_PAGES "
        "WEIGHT_BUFFERS WEIGHT_PREFETCH",
    "experts on the card in several allocations: about fitting, no speed gain claimed": "EXPERT_ADDRESSING EXPERT_SEGMENT_MB",
    "the engine's RAM watchdog against SSD wear, only with its --watchdog": "RAM_FLOOR_MB WD_READ_STORM NO_WD_GATING WS_CAP_MB",
    "server, pictures and tools": "API_KEY ALLOWED_HOSTS ALLOW_PRIVATE_IMAGE_URLS MCP MCP_TIMEOUT SANDBOX_* VISION_* VIDEO_* IMAGE_* NO_UPDATE_CHECK",
    "room on the SSD, not speed: yours to choose (patch 65)": "SHELF_APART",
}
# These change the answers: only told, never kept
LOSSY = [("weak experts of a check left out (LuckySpec, patch 07)", {"STRATA_COPRUNE": "1"}, True), ("experts on the card preferred (CECAR, PSR, patch 08)", {"STRATA_ROUTE_NEAR": "1.5"}, False),
         ("experts on the card preferred, the model's two strongest stay (cache prior, patch 42)", {"STRATA_ROUTE_NEAR": "1.5,2"}, False),
         # who computes an expert is settled while the prompt is read, so answers can differ as with --prefill-cpu, the only case in which it acts
         ("prompts: CPU and card take experts from both ends (Apto, patch 87)", {"STRATA_APTO": "1"}, False)]
# "tune --lossy" takes what changes answers, where it is faster: LOSSY above and every try whose offer says "answers". This one is only tried then
BLAS = ("prompts: the card's matrix library (CUDA BLAS, RTX 30 and newer)", {"STRATA_CUDA_BLAS": "1"})
# Both read prompts in integers, as the engine itself does on a GTX 16 and from RTX 30 on; only an RTX 20 gets fp16 from it. So the faster one is kept.
RTX20 = [("prompts on int8 tensor cores (patch 06)", {"STRATA_TURING_I8": "1"}), ("prompts with integers, without tensor cores", {"STRATA_GEMM_FMA": "1", "STRATA_TURING_I8": None})]
# rounds differently, so it is only told
INDEX = ("experts: more of them, the window search in half floats (patch 15)", {"STRATA_QSA_F16": "1"})
ROUNDS = "changes the answers a little"
TAIL = ("CPU experts of rank 6 and lower left out (--tail-skip)", {"--tail-skip": 6})
SHORT_WORDS = ("short messages: word by word below 128 tokens", {"--short": 128})
LATER = OURS[-1]  # Strata's counterpart (ADAPT_LAG) brought 28.4 -> 31.7 tok/s on a GTX 1660 (issue #39), so --quick tries it too
# what Strata did there as a running server, tuned (issue #39): (tokens read, tok/s reading, tok/s writing), unseen and with most of it in the cache
STRATA_1660 = ((16023, 154, 28.3), (2830, 310, 33.1))
GATHER = ("window search: only the chosen cells", {"STRATA_CUDA_QSA_GATHER": "auto"})  # from 102400 tokens on. The engine calls it experimental: "check" compares the answers
FAR = 120000  # tokens of the prompt that shows what GATHER and GATHER_FAR give; an RTX 3060 needs 2 minutes for it, a GTX 1660 about 7
# "cluster tune --lossy" (one model over all PCs): the same, but not what a cluster has no place for (--boards), and --kv q4 also where no long prompt
# is tried. Values as text, they stand in the pool file
SPLIT_LOSSY = [(x[0], x[1]) for x in [x for x in LOSSY if "STRATA_APTO" not in x[1]] + KERNELS_ROUND + SHORT + [DRAFTS_GEMM, HOST_KV_FAST, INDEX, BLAS]] + [
    (TAIL[0], {"--tail-skip": "6"}), (SHORT_WORDS[0], {"--short": "128"}), ("the window in 4 bits (--kv q4)", {"--kv": "q4"})]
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
