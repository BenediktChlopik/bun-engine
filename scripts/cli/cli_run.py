"""bin/bun-engine: the servers that run in this terminal: llama.cpp with a UD quant or AitherZeal ("run"), one model on several cards
("cluster"), Muse, embeddings, a worker for another PC, our own engine ("fpga run")."""

import os
import re
import subprocess
import sys

import embed_models
import ports
from cli_base import die, POOLS, read_json, ROOT, say
from cli_build import (
    BANTAM, become, BUILD, cards, check_plugin, dflash_file, env, executable, gguf_model, hotness, images, llama_bin, MUSE_DIR, MUSE_DRAFT_Q4K,
    MUSE_DRAFT_SMALL, MUSE_FAST, output, PLUGIN, python, QUANT, RUNS, script_path, threads, TRUNK, ud_file, ud_models)


def run_ud(quant, args):
    """ordinary quants: whole expert layers with IQ3 / Q4_K tensors go to the boards while the model loads (kquant_experts.hpp)"""
    cut = args.index("--") if "--" in args else len(args)
    mtp, ours, extra = "--mtp" in args[:cut], [x for x in args[:cut] if x != "--mtp"], args[cut + 1:]
    n_cards = cards()
    if not os.path.isfile(ud_file(quant)):
        die("%s is not downloaded: bun-engine download %s" % (quant, quant))
    if "--dflash" in ours:  # Bantam's run.sh knows no DFlash2 model: cluster.py plans one GPU as well
        os.environ["CUDA_VISIBLE_DEVICES"] = env("CUDA_VISIBLE_DEVICES", "0")
        os.environ["QUANT_NAME"] = quant
        cluster(ours + (["--mtp"] if mtp else []) + ["--"] + extra)
    binary = llama_bin()
    os.environ.update(Q4_BIN=binary, Q4_MODELS=ud_models())
    layers = ""
    if n_cards:
        if not check_plugin(quiet=True):
            sys.exit(1)
        sys.stdout.flush()
        found = subprocess.run(["python3", script_path("bantam_layers.py"), *(["--mtp"] if mtp else []), ud_file(quant), str(n_cards),
                                env("CPU_SHARE", "0.5")], stdout=subprocess.PIPE, text=True)
        if found.returncode not in (0, 3):
            sys.exit(1)
        layers = found.stdout.strip()
    n = 0
    if layers:
        os.environ.update(GGML_BACKEND_PATH=PLUGIN, BUN_ENGINE_LAYERS=layers,
                          BUN_ENGINE_FPGA="%s --fpga-cards %d" % (env("BUN_ENGINE_FPGA", "--fpga"), n_cards), BUN_ENGINE_THREADS=threads())
        if re.fullmatch(r"0*(\.0*)?", env("CPU_SHARE", "0.5")):
            os.environ["BUN_ENGINE_CPU_ROWS"] = "0"
        # an environment rule comes before Bantam's -cmoe on the command line, and the first match wins
        os.environ["LLAMA_ARG_OVERRIDE_TENSOR"] = r"^blk\.(%s)\.ffn_(gate|up|down)_exps\.weight$=BUN_ENGINE" % layers.replace(",", "|")
        n = len(layers.split(","))
        say("experts : %d layers on %d FPGA board(s), the others in Bantam's GPU cache / CPU" % (n, n_cards))
    else:
        say("experts : no FPGA board in use, plain Bantam")
    every = 40 + mtp
    if n >= every:  # every layer is on the boards: Bantam's expert cache has nothing to hold
        extra = ["--moe-cache-mib", "0"] + extra
        # llama.cpp computes no experts on the CPU: our threads may wait for the next layer awake, and take more rows if RAM is free
        os.environ.update(BUN_ENGINE_SPIN_US=env("BUN_ENGINE_SPIN_US", "2000"), BUN_ENGINE_CPU_BW=env("CPU_BW", "auto"))
    elif env("CPU_BW"):
        os.environ["BUN_ENGINE_CPU_BW"] = env("CPU_BW")
    if mtp:
        if not layers:
            # -cmoe would leave the draft head's experts on the CPU: 20 - 30 % slower than no draft (Bantam's notebook 5.10)
            found = subprocess.run(["python3", script_path("draft_layer.py"), ud_file(quant)], stdout=subprocess.PIPE, text=True).stdout.split()
            if len(found) != 2:
                die("--mtp: %s has no draft head" % quant)
            draft, mib = found
            os.environ["LLAMA_ARG_OVERRIDE_TENSOR"] = r"^blk\.%s\.ffn_(gate|up|down)_exps\.weight$=CUDA0" % draft
            os.environ["Q4_DISPLAY_MIB"] = str(int(env("Q4_DISPLAY_MIB", "500")) + int(mib))  # Bantam's planner does not count them
            say("draft   : its experts on the GPU (%s MiB less for the cache; compare with a run without --mtp)" % mib)
        extra = ["--spec-type", "draft-mtp", "--spec-draft-n-max", env("MTP_N", "1")] + extra
        # the draft context needs VRAM that Bantam does not plan for: keep that much more free, unless its cache is off anyway
        if n < every:
            os.environ["Q4_DISPLAY_MIB"] = str(int(env("Q4_DISPLAY_MIB", "500")) + 600)
        say("draft   : MTP head, %s token(s) per step" % env("MTP_N", "1"))
    small_caches()
    become([BANTAM + "/run.sh", "--quant", quant, *ours, "--", *extra])


def board_settings(n_cards):
    """(the plugin's settings for the boards, the file that ranks the experts); ("", "") without a board: the experts run on the CPU"""
    if not n_cards:
        say("warning : no FPGA board (CARDS=0): the experts run on the CPU")
        return "", ""
    if not os.path.isdir(images()):
        die("no expert images in %s: CARDS=%d bun-engine pack" % (images(), n_cards))
    fpga = "--fpga --fpga-cards %d --fpga-images %s --fpga-chunks 32" % (n_cards, images())
    if n_cards == 1:  # one board: the CPU computes 4 of the 8 chosen experts meanwhile
        fpga += " --fpga-moe-host-share " + env("CPU_EXPERTS", "4")
    hot = hotness()
    if re.search(r"\s", images()):
        die("the image path must not contain spaces: " + images())
    return fpga, hot


def aitherzeal_words(args):
    """(the words for Bantam, the words behind "--", was --dry-run among them); what AitherZeal cannot do is refused"""
    ours, extra, dry, i = [], [], False, 0
    refused = {"--mtp": "AitherZeal ships without a draft head (MTP); --mtp needs --quant UD-IQ3_XXS or another Unsloth quant",
               "--dflash": "AitherZeal has no DFlash2 draft model; --dflash needs --quant UD-IQ3_XXS or another Unsloth quant",
               "--quality": "--quality does not apply here; use --quant UD-IQ3_XXS for an ordinary quant"}
    while i < len(args):
        word = args[i]
        if word == "--":
            extra = args[i + 1:]
            break
        if word in refused:
            die(refused[word])
        if word == "--quant":
            i += 1
        elif word == "--dry-run":
            dry = True
        else:
            ours.append(word)
        i += 1
    return ours, extra, dry


def lend_cache_memory(ours, extra):
    """Bantam plans ~1000 MiB of VRAM for its expert cache, which is unused here. Offer it that much more; keep the plan only if
    it still leaves the borrowed amount free, otherwise plan without borrowing."""
    display, credit = int(env("Q4_DISPLAY_MIB", "500")), 1000

    def plan(mib):
        sys.stdout.flush()
        try:
            return subprocess.run([BANTAM + "/run.sh", "--quant", QUANT, "--dry-run", *ours, "--", *extra], stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, Q4_DISPLAY_MIB=str(mib))).stdout
        except OSError:
            return ""
    cache = re.search(r"(?m)^plan.*MoE cache ([0-9]+) MiB", plan(display - credit))
    if cache and int(cache.group(1)) >= credit:
        os.environ["Q4_DISPLAY_MIB"] = str(display - credit)
    else:
        os.environ["Q4_DISPLAY_MIB"] = str(display)
        if "plan    :" not in plan(display):
            die("Bantam found no memory plan for this GPU: try a smaller context, e.g. --ctx 131072")


def drop_complaints():
    """Bantam does not know the size of our experts: drop its (harmless) complaints about them, from what this process prints from now on"""
    quiet = (r"/^warning : AitherZeal experts do not fit/d; /^  File " + '"<string>"' + r", line 1$/d; /import sys; sys.exit(0 if  <= /d; "
             r"/^ *\^*$/d; /^SyntaxError: invalid syntax$/d")
    pipes = []
    for target in (1, 2):  # one filter for its output, one for its errors
        read, write = os.pipe()
        subprocess.Popen(["sed", "-u", quiet], stdin=read, stdout=target)
        os.close(read)
        pipes.append((write, target))
    for write, target in pipes:
        os.dup2(write, target)
        os.close(write)


def llama_run(args):
    """llama.cpp with Bantam's planner on the GPU; --quant UD-...: an ordinary quant, else AitherZeal with its experts on the boards"""
    cards()
    for i in range(len(args) - 1):
        if args[i] == "--":
            break
        if args[i] == "--quant" and args[i + 1] != QUANT:
            run_ud(args[i + 1], args[:i] + args[i + 2:])
    n_cards = cards()
    if not check_plugin(quiet=True):
        sys.exit(1)
    if not os.path.isfile(gguf_model()):
        die("model not found: %s (set MODEL=...)" % gguf_model())
    if not os.path.isfile(TRUNK):
        die("no trunk file yet: bun-engine split-model")
    fpga, hot = board_settings(n_cards)
    binary = llama_bin()
    os.environ.update(GGML_BACKEND_PATH=PLUGIN, BUN_ENGINE_EXPERTS=gguf_model(), BUN_ENGINE_FPGA=fpga, BUN_ENGINE_HOTNESS=hot,
                      BUN_ENGINE_THREADS=threads(), BUN_ENGINE_SPIN_US=env("BUN_ENGINE_SPIN_US", "2000"),  # llama.cpp computes no experts on the CPU
                      Q4_MODELS=RUNS + "/models", Q4_BIN=binary)
    ours, extra, dry = aitherzeal_words(args)
    # no expert ever goes to VRAM; the -ot rule matches nothing, it makes llama.cpp read GGML_BACKEND_PATH
    extra = ["-ot", "^bun-engine-load-hook$=CPU", "--moe-cache-mib", "0"] + extra
    lend_cache_memory(ours, extra)
    where = "%d FPGA board(s), %s" % (n_cards, images()) if fpga else "CPU, %s threads" % threads()
    say("experts : %s; everything else: Bantam on the GPU" % where)
    if dry:
        ours.append("--dry-run")
    drop_complaints()
    small_caches()
    become([BANTAM + "/run.sh", "--quant", QUANT, *ours, "--", *extra])


# typed, they mean llama.cpp: only its cluster knows them (scripts/launchers/cluster.py, launchlib.py)
LLAMA_ONLY = ("--rpc", "--mtp", "--dflash", "--experts", "--board-layers", "--cpu-share", "--cache-cpu-share", "--miss-share", "--ub", "--vram", "--lora")


def with_pcs(args, pcs):
    """"cluster --rusting" without a PC, or no --rusting at all: the PCs of "cluster pcs". A typed PC stays, and nothing is added to it"""
    cut = args.index("--") if "--" in args else len(args)
    words, tail = args[:cut], args[cut:]
    if "--rusting" in words:
        at = words.index("--rusting")
        if words[at + 1:at + 2] and not words[at + 1].startswith("-"):
            return args
        words = words[:at] + words[at + 1:]
    if not pcs:
        die("which PCs? bun-engine cluster pcs me@laptop [me@gaming ...]   or: bun-engine cluster --rusting [USER@]OTHER_PC")
    helpers = [] if "--helper" in words else pcs.get("helpers", [])
    repo = ["--repo", pcs["repo"]] if pcs.get("repo") and "--repo" not in words else []
    return ["--rusting", pcs["files"]] + [w for h in helpers for w in ("--helper", h)] + repo + words + tail


def cluster(args):
    """one model over several PCs with RustingStrata, once "cluster pcs" or --rusting names them. With --llama, an option that only llama.cpp knows,
    CLUSTER_MODEL or CARDS, or without other PCs: several GPUs and the boards, scripts/launchers/cluster.py plans the layers and starts llama-server"""
    if "--deepseek" in args:  # two PCs with RustingStrata
        python("rusting.py", ["cluster"] + args)
    cut = args.index("--") if "--" in args else len(args)
    named = [w.split("=")[0] for w in args[:cut]]
    llama = "--llama" in named or any(w in LLAMA_ONLY for w in named) or bool(env("CLUSTER_MODEL")) or env("CARDS", "0") != "0"
    args = [w for i, w in enumerate(args) if i >= cut or w != "--llama"]
    if "--rusting" in named and "--llama" in named:
        die("--rusting or --llama, not both")
    pcs = (read_json(POOLS) or {}).get("pcs")
    if "--rusting" in named or pcs and not llama:
        python("rusting.py", ["cluster"] + with_pcs(args, pcs))
    if not llama:
        say("note    : no other PC is named, so llama.cpp on this PC. The cluster's standard is RustingStrata over several PCs: bun-engine cluster pcs me@laptop")
    n_cards = cards()
    quant = env("QUANT_NAME", "UD-IQ3_XXS")
    file = env("CLUSTER_MODEL") or ud_file(quant)
    if not os.path.isfile(file):
        die("%s is not downloaded: bun-engine download %s" % (quant, quant))
    rest = []
    for word in args:
        if word == "--dflash":
            if not os.path.isfile(dflash_file()):
                die("no DFlash2 draft model: bun-engine download dflash2")
            rest += ["--dflash", dflash_file()]
        else:
            rest.append(word)
    binary = llama_bin()
    if not (executable(binary + "/llama-server") and executable(binary + "/llama-fit-params")):
        die("llama.cpp is not built (bun-engine llama build)")
    if n_cards and not check_plugin(quiet=True):
        sys.exit(1)
    python("cluster.py", ["--bin", binary, "--model", file, "--plugin", PLUGIN, "--cards", str(n_cards), "--cpu-share", env("CPU_SHARE", "0.5"),
                          "--threads", threads(), "--host", env("Q4_HOST", "127.0.0.1"), *rest])


def muse(args):
    """Muse Glimmer 1.5 30B, a dense model: scripts/launchers/muse.py plans the layers and starts llama-server"""
    n_cards = cards()
    if "--glimmer15" in args:  # another engine, with options of its own
        python("glimmer15.py", ["run"] + [x for x in args if x != "--glimmer15"])
    strata, draft, fast = "--strata" in args, "--dflash" in args or "--fast" in args, "--fast" in args
    rest = [x for x in args if x not in ("--strata", "--dflash")]
    if strata:  # Strata's Muse engine instead of llama.cpp (docs/muse.md, "Muse on Strata")
        if draft:
            die("--strata takes no --dflash or --fast: Strata picks the draft model itself")
        more = []  # --users is what the pool adds for copies of a model
        for x in rest:
            more.append("--parallel" if x == "--users" else "--parallel=" + x[8:] if x.startswith("--users=") else x)
        python("strata.py", ["run", "--muse"] + more)
    binary = llama_bin()
    model = env("MUSE_MODEL") or (MUSE_FAST if fast else MUSE_DIR + "/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf")
    if fast and env("MUSE_MODEL") and env("MUSE_MODEL") != MUSE_FAST:  # easy to leave exported from the IQ3 steps
        say("note: MUSE_MODEL is set, so --fast runs %s, not the file of download muse-fast (unset MUSE_MODEL)" % env("MUSE_MODEL"))
    if not os.path.isfile(model):
        die("model not found: %s (bun-engine download muse%s, or set MUSE_MODEL)" % (model, "-fast" if fast else ""))
    if not (executable(binary + "/llama-server") and executable(binary + "/llama-fit-params")):
        die("llama.cpp is not built: bun-engine llama build")
    if n_cards and not os.path.isfile(PLUGIN):
        die("no FPGA plugin: bun-engine llama build (needs clang++)")
    if draft:
        dflash = env("MUSE_DFLASH")
        if not dflash:  # the small draft model if it is there: the big one does not fit one 12 GB card beside the model
            dflash = MUSE_DRAFT_SMALL if os.path.isfile(MUSE_DRAFT_SMALL) else MUSE_DRAFT_Q4K
        if not os.path.isfile(dflash):
            die("no draft model: bun-engine download muse-%s" % ("fast" if fast else "dflash"))
        rest = ["--dflash", dflash] + rest  # before "--", after which the options go to llama-server
    python("muse.py", ["--bin", binary, "--model", model, "--plugin", PLUGIN, "--cards", str(n_cards), "--threads", threads(),
                       "--host", env("Q4_HOST", "127.0.0.1"), *rest])


def small_caches():
    """llama-server's own copies of earlier chats: 1 GiB, not 8 (as CACHE_ARGS in scripts/launchers/launchlib.py; options behind "--" win)"""
    os.environ.setdefault("LLAMA_ARG_CACHE_RAM", "1024")
    os.environ.setdefault("LLAMA_ARG_CTX_CHECKPOINTS", "8")


def embed_engine(args):
    """--engine st|llama of "embed"; st (Sentence Transformers) is the default, --engine llama goes back. Returns (st, whether --engine was given, args without it)"""
    if "--engine" not in args:
        return True, False, args
    i = args.index("--engine")
    if args[i + 1:i + 2] not in (["st"], ["llama"]):
        die("--engine is llama or st")
    return args[i + 1] == "st", True, args[:i] + args[i + 2:]


def embed_st_fallback(entry, name):
    """why the Sentence Transformers engine cannot serve this model, so "embed" uses llama-server instead (a one-line reason), or None when it can"""
    if entry["category"] == "multimodal":
        return "%s is multimodal, which has no Sentence Transformers path" % name
    if entry["category"] not in ("dense", "rerank", "multi"):
        return "%s has no Sentence Transformers path" % name
    import embed_st
    if entry.get("own") or name not in embed_st.REPOS:
        return "%s has no Sentence Transformers weights (only a GGUF file)" % name  # quant variants and own files: llama-server
    venv = os.environ.get("EMBED_ST_VENV", ROOT + "/runs/embed-st/venv")
    if not os.path.isfile(venv + "/bin/python"):
        return "the Sentence Transformers engine is not set up (once: bun-engine embed --engine st --setup)"
    return None


def embed_options(args):
    """the options of "embed" before "--": (card, port, model, threads, batch, requests at once, llama-server's own options)"""
    gpu, port, name, count, batch, parallel, more, i = None, None, None, None, None, None, [], 0
    while i < len(args):
        word, value = args[i], args[i + 1] if i + 1 < len(args) else ""
        if word in ("--gpu", "--port", "--threads", "--batch", "--parallel"):
            if not value.isdigit():
                die("--gpu wants the card's number" if word == "--gpu" else word + " wants a number")
            gpu, port = value if word == "--gpu" else gpu, value if word == "--port" else port
            count, batch = value if word == "--threads" else count, int(value) if word == "--batch" else batch
            parallel = int(value) if word == "--parallel" else parallel
            i += 2
        elif word == "--model" and value:
            name = value
            i += 2
        elif word == "--":
            more = args[i + 1:]
            break
        else:
            die("embed: unknown option %s (llama-server's options go behind \"--\")" % word)
    return gpu, port, name, count, batch, parallel, more


def embed_st_flags(entry, gpu):
    """the flags of scripts/servers/embed_st.py: pooling and category from embed_models.py, the context, and --cpu without a card"""
    flags = (["--pooling", entry["pooling"]] if entry["pooling"] else []) + ["--category", entry["category"], "--context", str(entry["context"])]
    return flags + (["--cpu"] if gpu is None else [])


def embed(args):
    """an embedding model or reranker beside the chat model. --engine st: Sentence Transformers (scripts/servers/embed_st.py); else llama-server, on the
    CPU so that the card stays with the chat model (scripts/tools/embed_models.py; without --model the one that "embeddings use" chose, first Qwen3-Embedding-0.6B)"""
    script = os.environ.get("EMBED_ST_SCRIPT") or ROOT + "/scripts/servers/embed_st.py"
    st, engine_given, args = embed_engine(args)
    if st and "--setup" in args:  # once: torch in runs/embed-st; --flash builds FlashAttention-2
        become([sys.executable, script, "--setup", *[x for x in args if x == "--flash"]])
    cards()
    gpu, port, name, count, batch, parallel, more = embed_options(args)
    known, named = embed_models.every(), name
    name = name or embed_models.chosen()
    entry = known.get(name)
    if not entry or not embed_models.startable(entry):
        die("%s: %s" % (name, "cannot be started: %s" % entry["missing"] if entry and "missing" in entry else
                        "no such model: %s" % ", ".join(n for n, m in known.items() if embed_models.startable(m))))
    # without --model it is the server "embed", whatever was chosen: the pool, the diet and "status" look for it on that port
    own_port = named and (entry.get("port") or embed_models.MODELS.get(entry.get("like"), {}).get("port"))
    port = port or str(own_port or ports.EMBED)
    host = env("Q4_HOST", "127.0.0.1")
    if st:  # Sentence Transformers by default; fall back to llama-server where it cannot serve, so a fresh system never breaks
        reason = embed_st_fallback(entry, name)
        if reason is None and (count or batch or parallel or more):
            if engine_given:
                die("--engine st takes --gpu, --model and --port only")
            reason = "--threads, --batch, --parallel and options behind \"--\" are llama-server's"
        if reason is None:
            if gpu is not None:
                os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu)
            say("%s on http://%s:%s%s (%s, %s, Sentence Transformers)" % ("reranker" if entry["category"] == "rerank" else "embeddings", host, port,
                embed_models.path_of(entry), name, "card " + gpu if gpu is not None else "CPU"))
            become([sys.executable, script, "serve", name, host, port, *embed_st_flags(entry, gpu)])
        say("note    : %s; on llama-server instead" % reason)
    model = embed_models.file_of(name, entry)
    for file in [model] + [x for x in [embed_models.mmproj_of(entry)] if x]:
        if not os.path.isfile(file):
            die("model not found: %s (bun-engine download %s%s)" % (file, entry.get("download", name),
                                                                  ", or set EMBED_MODEL" if name == embed_models.STANDARD["dense"] else ""))
    binary = llama_bin()
    if not executable(binary + "/llama-server"):
        die("no llama-server: bun-engine llama build")
    if gpu is not None:
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu)
        place = ["-ngl", "99"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # a CUDA program takes a few hundred MiB of a card just by looking at it
        place = ["--device", "none", "-ngl", "0"]
    tuned = embed_models.read("tune.json").get(name, {})  # "embeddings tune": only what leaves the vectors as they are
    card = tuned.get("cards", {}).get(gpu, {}) if gpu is not None else {}  # "embeddings tune NAME --gpu N"
    batch, parallel = batch or card.get("batch") or tuned.get("batch"), parallel or card.get("parallel") or 1
    say("%s on http://%s:%s%s (%s, %s)" % ("reranker" if entry["category"] == "rerank" else "embeddings", host, port, embed_models.path_of(entry), name,
                                          "card " + gpu if gpu is not None else "CPU"))
    # Qwen3: one request at a time, a text of up to 8192 tokens, computed 512 at a time: the same vectors as in one pass, with 0.4 GB less RAM
    become([binary + "/llama-server", "-m", model, *embed_models.server_options(name, entry, count or tuned.get("threads") or threads(), batch, parallel),
            *place, "--host", host, "--port", port, *more])


def worker(args):
    cards()
    if not args or not args[0]:
        die("usage: bun-engine worker ADDRESS [PORT]   (this machine's LAN address)")
    address, port = args[0], (args[1] if len(args) > 1 and args[1] else str(ports.WORKER))
    if address in ("0.0.0.0", "::"):
        die("give the address of the trusted LAN interface: llama.cpp's RPC has no login and no encryption")
    # both machines must run the same build
    binary = llama_bin()
    if not executable(binary + "/ggml-rpc-server"):
        die("no RPC support yet: bun-engine llama build")
    say("worker  : lending this GPU on %s:%s to anyone who can reach that address; stop with Ctrl-C" % (address, port))
    become([binary + "/ggml-rpc-server", "-H", address, "-p", port, "-c"])


def layers(args):
    n = cards()
    if not n:
        die("no board bound to vfio-pci; set CARDS=N")
    python("bantam_layers.py", [ud_file(args[0] if args and args[0] else "UD-IQ3_XXS"), str(n), env("CPU_SHARE", "0.5")])


def cpu_speed(args):
    cards()
    tool = BUILD + "/tf_cpu_speed"
    if not executable(tool):
        die("not built (bun-engine llama build)")
    n = threads()
    say("%s threads: %s GB/s with one token per step, %s GB/s with four" % (n, output([tool, n]), output([tool, n, "4"])))


def host_server(args):
    """bun-engine's own engine: scripts/start_server.sh in this terminal; what is not --port or --dry-run goes to the server"""
    port, dry, more, i = env("PORT", "8080"), False, [], 0
    while i < len(args):
        if args[i] == "--port":
            port = args[i + 1] if i + 1 < len(args) else ""
            if not port.isdigit():
                die("--port wants a number")
            i += 1
        elif args[i] == "--dry-run":
            dry = True
        elif args[i] != "--":
            more.append(args[i])
        i += 1
    extra = " ".join(([env("EXTRA_ARGS")] if env("EXTRA_ARGS") else []) + more)
    if dry:
        say('would run: PORT=%s EXTRA_ARGS="%s" scripts/start_server.sh fg' % (port, extra))
        return
    become(["bash", script_path("start_server.sh"), "fg"], PORT=port, EXTRA_ARGS=extra)
