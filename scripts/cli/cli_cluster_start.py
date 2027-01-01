"""bin/bun-engine: every option and variable that a start of the cluster takes ("start cluster"), for the web page (page "Cluster", card "Start a cluster").
"help --json" hands the table out; page/clusterstart.js draws it, and scripts/web.py checks every value it gets against it before it builds the words, so
that the page and the terminal start the same thing. tests/checks/cluster_web_check.py compares the table with the launchers' parsers: a new option of
"cluster --rusting" or "--deepseek" (rusting_cluster.py) or "cluster --llama" (cluster.py) has to be a field here, or in LEFT_OUT with the reason.

A kind is one of the three clusters: {id, label, help, lead: words it always starts with, bare: words added if no option is set, fields}.
A field: {id, label, help, type, default: what holds while it is left alone, rare: behind "More"}
  type "flag"     words: what it adds
  type "choice"   choices: [{value, label, words}], the first one is value "" (nothing is added). bars: what cannot go with any other choice of it
  type "int", "float"   low, high
  type "text"     form: the rule for the whole value (with "many": for each of at most so many words, one flag each)
  flag            of a value: its option. env: instead, the variable of the shell that gets the value
  always          the flag stands there also without a value ("--rusting": the PCs of "cluster pcs"). required: no start without it
  confirm         a question of the page before the start"""

import ports
from cli_base import qwen4_files

# "[USER@]PC": neither part can begin with "-", so that it can never be an option of ssh
PC = r"(?:\w[\w.-]*@)?\w[\w.-]*"
# of a path: no spaces, no "..", and it cannot begin with "-". ABS: from the root of the drive on; GGUF: such a path to a model file
PATH = r"(?!.*\.\.)/?[\w.][\w.-]*(?:/[\w.-]+)*/?"
ABS = r"(?!.*\.\.)(?:/[\w.+-]+)+/?"
GGUF = r"(?!.*\.\.)(?:/[\w.+-]+)+\.gguf"
PORT = r"(?:[1-9]\d{0,3}|[1-5]\d{4}|6[0-4]\d{3}|65[0-4]\d\d|655[0-2]\d|6553[0-5])"
HOSTPORT = r"\w[\w.-]*:" + PORT
DEVICE = r"(?:CUDA|RPC)\d{1,2}"
SPLIT = r"[1-9]\d?(?:,[1-9]\d?)+"
NAMED_SPLIT = r"lanes|memory|" + SPLIT


def field(id, label, help, type, default="", rare=False, **more):
    return dict(id=id, label=label, help=help, type=type, default=default, rare=rare, **more)


def flag(id, label, help, words, **more):
    return field(id, label, help, "flag", words=words.split(), **more)


def number(id, label, help, to, low, high, default="", type="int", **more):
    """to: an option (--name) or a variable"""
    return field(id, label, help, type, default, **{"flag" if to.startswith("--") else "env": to}, low=low, high=high, **more)


def text(id, label, help, to, form, default="", many=0, **more):
    return field(id, label, help, "text", default, **{"flag" if to.startswith("--") else "env": to}, form=form, many=many, **more)


def choice(id, label, help, usual, options, default="", **more):
    """usual: the label of "nothing set"; options: (value, label, words or None: the value goes into the variable)"""
    choices = [{"value": "", "label": usual, "words": []}] + [{"value": v, "label": name, "words": words or []} for v, name, words in options]
    return field(id, label, help, "choice", default, choices=choices, **more)


def of(to, values, label=str):
    """choices that are the value of one option"""
    return [(str(v), label(v), [to, str(v)]) for v in values]


def shared():
    """what every kind of cluster takes"""
    return [number("port", "Port of the API", "Where programs reach the model, on this PC.", "--port", 1024, 65535, str(ports.ENGINE), rare=True)]


def of_two_pcs(folder):
    """what both kinds with a second PC take; folder: of the model there, for the hint"""
    return [
        number("main", "This PC's card", "Its number, as nvidia-smi counts.", "--main", 0, 63, "the first GTX 16, else the first", rare=True),
        text("repo", "bun-engine on the other PC", "Its folder, from the home folder there on. That copy of the tool is run.", "--repo", PATH, "bun-engine", rare=True),
        text("dir", "Model folder on the other PC", "Without spaces, such as " + folder + ".", "--dir", PATH, "where its \"rusting run\" finds it", rare=True),
        text("copy", "Model files on this PC", "A folder with a copy, read instead of the network. The whole path, without spaces.", "--copy", ABS, "off: read over the network", rare=True),
        text("docker", "PCs that run it in Docker", "USER@PC=CONTAINER:/REPO, several with spaces between. The engine there runs through \"docker exec\"; this is remembered.",
             "--docker", PC + r"=\w[\w.-]*:(?!.*\.\.)/[\w./-]*", "none", many=8, rare=True),
        number("look", "Look at a helper that is left out every", "Seconds.", "CLUSTER_LOOK", 1, 3600, "30", rare=True),
        number("back", "Take a free helper back after", "Seconds it has to be free.", "CLUSTER_BACK", 1, 3600, "120", rare=True),
    ]


def rusting_fields():
    models = [*qwen4_files().FILES, *qwen4_files().QUANTS]
    return [
        text("pc", "PC with the model files", "[USER@]PC, reached through SSH without a password. Both PCs compute.", "--rusting", PC, "the PCs of \"cluster pcs\"", always=True),
        text("helper", "Helper PCs", "PCs that compute layers in the middle, with spaces between. Never run on real PCs.", "--helper", PC, "those of \"cluster pcs\"", many=8),
        choice("model", "Model", "Which file of Qwen4. It has to be on the PC with the model files.", "UD-IQ3_XXS", of("--model", models), "UD-IQ3_XXS"),
        choice("flash", "Flash-Next instead of Qwen4", "Qwen3.8-Flash-Next, one chat, 8192 tokens without \"Window\". It has to be on the PC with the model files. Untested on a card.", "Off: Qwen4",
               [(v, "Flash-Next %s, untested on a card" % q, ["--other", v]) for v, q in (("flash-next-iq2xs", "IQ2_XS"), ("flash-next-iq3xxs", "IQ3_XXS"))],
               # what the launcher refuses beside it (rusting_cluster.py, for_flash); {field: the values it still takes, "": none}
               bars={"model": "", "users": "1", "kvstore": "off", "stages": "", "handover": "", "endless": "", "chatmodes": "", "trim": "", "lossy": "", "split": SPLIT}),
        number("users", "Chats at the same time", "Each has the whole window. 1: one chat, with guessing ahead.", "--users", 1, 64, "4, or 3 or 2 where memory seems too small"),
        number("ctx", "Window", "Tokens of one chat.", "--ctx", 1024, 1048576, "262144"),
        text("split", "Share of each PC", "Percent such as 40,60, one number for each PC; or \"lanes\" or \"memory\".", "--split", NAMED_SPLIT, "by the speed of the cards"),
        choice("handover", "Read together, write on the second PC", "All PCs read a long prompt, then the other PC writes alone. A game there stops answers.", "Off",
               [("on", "Where the other PC can hold the model", ["--hand-over"]), ("always", "Always, whatever it holds", ["--hand-over-always"])]),
        flag("endless", "Chats longer than the window", "The least used words are dropped. Never run.", "--endless"),
        choice("chatmodes", "Chat mode per request", "A request may name \"chat_mode\"; this is the mode of one that names none. Not with stages or writing on the second PC. Never run.", "Off",
               of("--chat-modes", ("normal", "endless")), rare=True),
        choice("kv", "Precision of the chat memory", "Fewer bits take less room.", "Automatic", of("--kv", ("q4", "q8", "f16")), rare=True),
        number("chunk", "Tokens of a prompt read at once", "All PCs read pieces of this size.", "--chunk", 64, 8192, "512", rare=True),
        text("first", "Helper that computes first", "One of the helpers, best the fastest card.", "--first", PC, "this PC", rare=True),
        text("elsesplit", "Share if writing together is left off", "As \"Share of each PC\", for a start where the other PC cannot hold the model.", "--else-split", NAMED_SPLIT, "as usual", rare=True),
        flag("direct", "Helpers straight to the other PC", "The other PC reaches each helper by SSH itself, not through this PC. Needs a key there that asks nothing. Never run with real ssh.",
             "--direct", rare=True),
        flag("stages", "Stages", "With helpers: each PC works on another step or piece meanwhile. Not with chats longer than the window or writing on the second PC.", "--stages", rare=True),
        choice("tuned", "Tuned settings of each card", "What \"rusting tune\" found on each PC.", "Used", [("off", "Not used", ["--tuned", "off"])], rare=True),
        choice("trim", "Thinking that looped", "Earlier thinking that went in circles.", "Hidden", [("off", "Shown as it was", ["--trim-loops", "off"])], rare=True),
        text("threads", "Processor threads of one PC", "PC=NUMBER, \"here\" for this PC, several with spaces between.", "--threads-on", r"(?:here|" + PC + r")=[1-9]\d{0,2}", "automatic", many=10, rare=True),
        text("margin", "Room left on one PC's card", "PC=MB, \"here\" for this PC.", "--margin-on", r"(?:here|" + PC + r")=\d{1,5}", "automatic", many=10, rare=True),
        flag("download", "Fetch the model on the other PC first", "Up to 28 GB (Flash-Next: 76 GB) onto the other PC's disk, if it is not there. The page asks before. Not with a model folder.",
             "--download --yes", confirm="Fetch the model (up to 28 GB, Flash-Next up to 76 GB) onto the other PC's disk if it is not there, then start?", rare=True),
        text("kvstore", "PC that keeps chats put aside", "[USER@]PC: it keeps the chats that no longer fit in RAM and computes nothing; \"off\": none. Never run on real PCs.",
             "--kv-store", PC, "a PC with an RTX 3060 that an earlier cluster named", rare=True),
        text("lossy", "Switches with which answers can differ", "STRATA_NAME=VALUE for every PC, several with spaces between, as \"cluster tune --lossy\" writes them.",
             "--lossy-set", r"STRATA_[A-Z0-9_]+=\w+(?:,\w+)*", "none", many=16, rare=True),
        number("handovertokens", "Prompts read together from", "Tokens, with writing on the second PC.", "STRATA_RPC_HANDOVER", 2, 1000000, "2048", rare=True),
        *of_two_pcs("models/qwen"), *shared(),
    ]


def deepseek_fields():
    return [
        text("pc", "PC with the model files", "[USER@]PC, reached through SSH without a password.", "--deepseek", PC, "none: it has to be named", required=True),
        text("helper", "Helper PCs", "PCs that compute layers in the middle, with spaces between. More memory, no speed. Never run on real PCs.", "--helper", PC, "none", many=8),
        number("ctx", "Window", "Tokens of one chat.", "--ctx", 1024, 1048576, "32768"),
        choice("layers", "Layers for this PC", "On two PCs, of 40. Not with helpers or with \"Share of each PC\".", "What fits",
               of("--layers", (1, 2, 8, 14, 20))),
        text("split", "Share of each PC", "Layers of each PC, such as 8,32: this PC, the helpers, the other PC.", "--split", SPLIT, "by what fits each PC", rare=True),
        *of_two_pcs("models/deepseek"), *shared(),
    ]


def llama_fields():
    quants = list(qwen4_files().QUANTS)
    return [
        choice("quant", "Quant", "Which file of Qwen4; it has to be downloaded.", "UD-IQ3_XXS", [(q, q, None) for q in quants], "UD-IQ3_XXS", env="QUANT_NAME"),
        number("users", "Chats at the same time", "They share the window.", "--users", 1, 64, "1"),
        number("ctx", "Window", "Tokens, for all chats together.", "--ctx", 1024, 1048576, "16384"),
        choice("draft", "Guess words ahead", "With the model's draft head (MTP).", "Off", [("mtp", "With the draft head", ["--mtp"]), ("dflash", "With DFlash2 (download dflash2)", ["--dflash"])]),
        text("rpc", "Cards of other PCs (RPC)", "ADDRESS:PORT of each \"bun-engine worker\", with commas. No login and no encryption: a trusted network only.",
             "--rpc", HOSTPORT + r"(?:," + HOSTPORT + r")*", "off"),
        choice("kv", "Precision of the chat memory", "Fewer bits take less room.", "Automatic", of("--kv", ("f16", "q8_0", "q4_0")), rare=True),
        number("ub", "Tokens read at once", "Smaller needs less room on the cards.", "--ub", 32, 8192, "512", rare=True),
        choice("experts", "Where the experts lie", "The planner picks by the cards, boards and RAM.", "Automatic",
               of("--experts", ("cache", "main", "misses", "place"), {"cache": "One cache over all cards", "main": "A cache on the main card", "misses": "Boards compute the misses", "place": "Fixed places"}.get), rare=True),
        text("main", "Main card", "It has the last layers: CUDA0, or RPC0 for another PC's.", "--main", DEVICE, "the fastest of this PC", rare=True),
        text("vram", "Memory of each card", "CARD=MB with commas, such as CUDA0=5000: less than is free.", "--vram", DEVICE + r"=\d{1,6}(?:," + DEVICE + r"=\d{1,6})*", "what is free", rare=True),
        text("visible", "Cards to use", "Numbers as nvidia-smi counts, with commas.", "CUDA_VISIBLE_DEVICES", r"\d{1,2}(?:,\d{1,2})*", "all", rare=True),
        number("cpushare", "Processor's share of the experts", "0 to 0.9.", "--cpu-share", 0, 0.9, "0.5", "float", rare=True),
        number("cachecpu", "Cache misses the processor computes", "0 to 1, with a cache.", "--cache-cpu-share", 0, 1, "0", "float", rare=True),
        number("missshare", "Cache misses the boards compute", "Above 0, up to 1.", "--miss-share", 0.01, 1, "0.8", "float", rare=True),
        number("threads", "Processor threads", "Of the expert path.", "--threads", 1, 256, "one per core", rare=True),
        choice("trim", "Thinking that looped", "Earlier thinking that went in circles.", "Hidden", [("off", "Shown as it was", ["--trim-loops", "off"])], rare=True),
        number("boards", "FPGA boards", "0 to 8.", "CARDS", 0, 8, "all that are bound", rare=True),
        number("boardlayers", "Layers on the boards, at most", "", "--board-layers", 0, 40, "40", rare=True),
        number("mtpn", "Words per guess of the draft head", "", "MTP_N", 1, 16, "1", rare=True),
        number("dflashn", "Words per guess of DFlash2", "", "DFLASH_N", 1, 16, "3", rare=True),
        text("dflashfile", "Another DFlash2 file", "The whole path of a .gguf file.", "DFLASH_MODEL", GGUF, "that of \"download dflash2\"", rare=True),
        text("modelfile", "Another model file", "The whole path of a .gguf file, instead of the quant.", "CLUSTER_MODEL", GGUF, "off", rare=True),
        text("lora", "Coding adapter", "The whole path of a LoRA file (docs/lora.md).", "--lora", GGUF, "off", rare=True),
        text("cpubw", "Processor bandwidth for the boards", "GB/s, or \"auto\".", "CPU_BW", r"auto|\d{1,3}(?:\.\d+)?", "auto", rare=True),
        number("spin", "Threads wait awake for the boards", "Microseconds.", "BUN_ENGINE_SPIN_US", 0, 1000000, "automatic", rare=True),
        number("fair", "Prompt tokens per turn", "With several chats: how much of one prompt is read before the others go on.", "LLAMA_FAIR_PROMPT", 1, 8192, "256", rare=True),
        *shared(),
    ]


# what a parser takes and the page does not offer as a field, with the reason
LEFT_OUT = {
    "rusting": {"--dry-run": "the button Check"},
    "deepseek": {"--dry-run": "the button Check"},
    "llama": {"--dry-run": "the button Check", "--bin": "set by the tool: a program to run", "--model": "set by the tool from the quant or CLUSTER_MODEL",
              "--plugin": "set by the tool: a library to load", "--host": "would open the API to the network", "--cards": "the field FPGA boards (CARDS)"},
}


def cluster_start_table():
    """what "help --json" says under "cluster_start" """
    return [
        {"id": "rusting", "label": "Qwen4 over several PCs (RustingStrata)", "help": "The standard: each PC computes a part of the layers, through SSH.",
         "lead": [], "bare": [], "fields": rusting_fields()},
        {"id": "deepseek", "label": "DeepSeek V4.1 Flash over several PCs", "help": "The other PC needs \"download deepseek\" (214 GB). Never run on real PCs.",
         "lead": [], "bare": [], "fields": deepseek_fields()},
        {"id": "llama", "label": "Qwen4 on llama.cpp: this PC's cards, boards, or RPC", "help": "Several cards and FPGA boards of this PC, and cards of other PCs through llama.cpp's RPC.",
         "lead": ["--llama"], "bare": ["--experts", "auto"], "fields": llama_fields()},  # "bare": "--llama" alone means the pool's models (cli_main.py)
    ]
