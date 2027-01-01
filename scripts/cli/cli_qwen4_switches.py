"""bin/bun-engine: the building blocks of the web page's table of Qwen4 features (cli_qwen4.py), and its pages "Our switches": every switch of our
patches for RustingStrata that has no option of its own name, with what it does. They go to "rusting run" as "--set NAME=VALUE".
tests/checks/qwen4_page_check.py fails when a switch of patches/rustingstrata/README.md is not on the page.

  auto    "rusting run" sets it by itself on some PCs: Automatic, On or Off
  own     off until asked: a switch
  number  a value
  head    a heading inside the tab
  fixed   always on, nothing to set: only what it does"""


def choice(id, label, help="", words=(), no=(), needs=None):
    return {"id": id, "label": label, "help": help, "words": list(words), "no": list(no), "needs": needs}


def pick(id, label, help, *choices, **more):
    return dict({"id": id, "label": label, "help": help, "choices": list(choices)}, **more)


def switch(id, label, help, *words, **more):
    return dict({"id": id, "label": label, "help": help, "words": list(words)}, **more)


def value(id, label, help, flag, form, hint="", unit="", **more):
    return dict({"id": id, "label": label, "help": help, "flag": flag, "form": form, "hint": hint, "unit": unit}, **more)


def fixed(id, label, help):
    return {"id": id, "label": label, "help": help, "fixed": True}


def sets(*pairs):
    return [w for pair in pairs for w in ("--set", pair)]


def own(name, label, help, **more):
    return switch(name, label, "%s %s" % (help, name), *sets(name + "=1"), sets=True, **more)


def auto(name, label, help, also=(), **more):
    """also: further pairs that "On" sets with it"""
    return pick(name, label, "%s %s" % (help, name), choice("", "Automatic"), choice("on", "On", "", sets(name + "=1", *also)), choice("off", "Off", "", sets(name + "=0")), sets=True, **more)


def number(name, label, help, form, hint, unit="", **more):
    return value(name, label, "%s %s" % (help, name), "--set", form, hint, unit, prefix=name + "=", sets=True, **more)


KEPT = "Ran on an RTX 2060, and the tuner kept it on."
TRIED = "Ran on an RTX 2060 without a clear gain."
NEVER = "Never run on a real card."
TWO = "For several chats at the same time. "
PCS = {"pc": True, "wants": "pc"}

ROOM = [
    auto("STRATA_SAVED_HOST", "Saved state in the RAM", "A 66 MB copy leaves the card. Automatic: on below 24 GB of video memory. " + KEPT),
    number("STRATA_MTP_WINDOW", "What the draft head looks back at", "Automatic: 32768 where the chat memory is in the RAM, 40 instead of 272 MB. 0: the whole window. " + TRIED, r"\d{1,6}", "32768", "tokens"),
    own("STRATA_QSA_F16", "Half-size search index", "The index of the window takes half the room. Rounds a little differently. " + TRIED),
    own("STRATA_LEND_PREFILL", "Lend the prompt buffer to experts", "While a reply is written. Only with a fixed size of prompt pieces. " + TRIED),
    own("STRATA_LEND_CHECK", "Check the lent experts", "Compares them with the model file, for finding faults."),
    own("STRATA_CARD_KV_GROW", "Buffers that grow", "Two buffers as large as the window start at 32K tokens. Only with a fixed size of prompt pieces. " + TRIED),
    number("STRATA_KV_BLOCK_CACHE", "Keep picked window blocks on the card", "Parts of the window that are picked again and again. " + TRIED, r"\d{1,4}", "85", "MB"),
    number("STRATA_DFLASH_WINDOW", "What DFlash2 looks back at", "Only with the second small model. Automatic: 2048, 11 MB instead of 0.7 GB. " + NEVER, r"\d{1,6}", "2048", "tokens"),
]
READING = [
    auto("STRATA_PF_LEND", "Prompts borrow the experts' room", "Reads 2,048 instead of 512 tokens at once. Automatic: on where the chat memory is in the RAM. " + KEPT, also=("STRATA_PF_PARK_MB=0",)),
    own("STRATA_PF_WAVE", "Layer by layer", "A long prompt goes through one layer after the other. Only with growing prompt pieces. In single tries on an RTX 2060 a long prompt was read faster, and writing was about the same or slower."),
    own("STRATA_PF_HC", "Prompts: fewer kernel starts", "One instead of four before every half layer. Same bits. " + NEVER),
    own("STRATA_PLE_RAW", "Prompts: the card unpacks the n-gram rows", "1,408 instead of 8,192 bytes a word go to it. Same bits. " + NEVER),
    own("STRATA_TURING_I8", "8-bit prompts on tensor cores", "RTX 2060 only. Rounds as on an RTX 30. " + TRIED),
    own("STRATA_QSA_TC", "Search the window on tensor cores", "RTX 2060 only, in long chats. Rounds a little differently. " + NEVER),
    auto("STRATA_READ_AHEAD", "Read again while nobody waits", "Where earlier thinking leaves a chat, the rest is read right behind the answer. Automatic: on. " + NEVER),
]
READING += [
    own("STRATA_STAGE_PREDICT", "Prompts: copy ahead the experts used most", "Those that this prompt used most so far. " + NEVER),
    own("STRATA_COPY_READY", "Prompts: copy experts in the RAM first", "Each group is computed when it is there. " + NEVER),
    pick("STRATA_STAGE_MIN", "Prompts: all experts ahead, also in small pieces", "Also for pieces of 512 tokens. Takes room on the card. STRATA_STAGE_EARLY, STRATA_STAGE_MIN. " + NEVER,
         choice("", "Off"), choice("on", "On", "", sets("STRATA_STAGE_EARLY=256", "STRATA_STAGE_MIN=512")), sets=True),
    own("STRATA_PF_IDLE", "Log who waits while a prompt is read", "Only measures; prompts are read more slowly with it. " + NEVER),
    own("STRATA_PF_STATS", "Log where a prompt's time goes", "One line per prompt, only measures. " + NEVER),
]
WRITING = [
    auto("STRATA_HC_FUSE", "Fewer kernel starts", "3 instead of 5 before every half layer, same bits. Automatic: on below 24 GB. " + NEVER),
    own("STRATA_QSA_PAR", "Pick window blocks with the whole card", "Counts in long chats. Same bits. " + NEVER),
    number("STRATA_CACHE_DRAFT", "Guesses without the draft head", "The model guesses with the experts on the card alone, 1 to 8 words. One card only. " + TRIED, r"[1-8]", "2", "words"),
    own("STRATA_ROWS_IQ3", "Read several expert rows at once", "2 to 4 rows of an IQ3 expert, same bits. " + NEVER),
    own("STRATA_MOE_SWIGLU", "Two expert steps in one kernel start", "Gate, up and SwiGLU of IQ2, IQ3 and IQ4_XS experts, same bits. " + NEVER),
    number("STRATA_ROWS_DENSE", "Read several rows at once everywhere", "As above for all other weights: 1 = 4 rows, 2 with guesses; 2 = never more than 2; 4 = always 4. Same bits. " + NEVER, r"[124]", "1"),
    own("STRATA_HC_BF16", "Fewer kernel starts, BF16 files", "For the GSQ-RCO files only, with Fewer kernel starts on. Same bits. " + NEVER),
    own("STRATA_QSA_INDEX_FUSE", "Window search: fewer kernel starts", "Each sparse layer prepared in one start instead of three, same bits. " + NEVER),
    own("STRATA_SWAP_DEFER", "Move experts beside the next word", "Experts change places while the next word is computed. " + TRIED),
    own("STRATA_VERIFY_TIMES", "Log how long guesses take to check", "By the number of guesses. Only counts. " + NEVER),
    own("STRATA_PLACES_COUNT", "Log how good the text's guesses could be", "Only counts, with guesses from the text on. " + NEVER),
    own("STRATA_FORCED_COUNT", "Log words that a format fixes", "With a grammar or the tool check. Only counts. " + NEVER),
    own("STRATA_FORCED_DRAFT", "Guess the words a format fixes", "With a grammar, at temperature 0. " + NEVER),
    own("STRATA_LOGPROBS", "Log probabilities for programs", "A request with \"logprobs\": true gets them. Such a reply has no guesses, so it is slower. " + NEVER),
    own("STRATA_DRAFT_MISSES", "Log the experts that guesses miss", "Only counts. " + NEVER),
    own("STRATA_DRAFT_SHARED", "Log the experts that guesses share", "Only counts. " + NEVER),
    own("STRATA_DRAFT_EXPERTS", "Log how well the experts of guesses are foreseen", "Only measures. " + NEVER),
    number("STRATA_DRAFT_PRELOAD", "Load experts of further guesses from the SSD", "So many words more are guessed than are checked. Same answers. " + NEVER, r"\d{1,2}(,\d{1,4})?", "4", "words"),
]
MEMORY = [
    auto("STRATA_ROW_PF", "Fetch experts from the RAM ahead", "Automatic: on (1568) below 24 GB. " + KEPT),
    auto("STRATA_IQ3_FAST", "Faster 3-bit unpacking", "On a processor without AVX-512, same bits. Automatic: on below 24 GB. " + KEPT),
    auto("STRATA_KV_STEPS", "Chat memory takes its RAM bit by bit", "170 MB at first instead of 2,720. Automatic: on where the chat memory is in the RAM. " + KEPT),
    pick("STRATA_CPU_PREFETCH", "Thread that asks the SSD", "Who asks the SSD for experts before they are needed. STRATA_CPU_PREFETCH. " + TRIED, choice("", "As the engine does"),
         choice("own", "On a core of its own", "", sets("STRATA_CPU_PREFETCH=1")), choice("none", "No such thread", "", sets("STRATA_CPU_PREFETCH=0")), sets=True),
    own("STRATA_EXPERT_TIERING", "Compute while the SSD reads", "Experts that are in the RAM are computed first. Same bits. " + TRIED),
    own("STRATA_PLE_WILLNEED", "Ask for table rows together", "The n-gram table's rows of a word are asked from the SSD at once. " + TRIED),
    auto("STRATA_SSD_ASK", "Ask the SSD early", "For a model larger than the RAM. Automatic: on below 24 GB. " + NEVER),
    number("STRATA_KEEP_LONG", "Short requests leave the RAM first", "Titles and summaries below this size go before the long chat. Automatic: 2048. 0: off. " + NEVER, r"\d{1,6}", "2048", "tokens"),
    own("STRATA_RAM_SET", "Hottest experts stay in the RAM", "A fixed set. Elsewhere a similar one read 1.4 to 4 times slower. " + NEVER),
    own("STRATA_ADAPT_TOKENS", "Expert counts forget per word", "Can change which experts are on the card. " + NEVER),
    own("STRATA_SHORT_CPU", "Short messages on the processor", "Below 256 tokens no expert is copied to the card. Rounds differently. " + TRIED),
    auto("STRATA_WARM", "Warm the RAM while nobody asks", "Automatic: on; does nothing if the model fits the RAM. " + NEVER),
    number("STRATA_REST", "Resting chats leave the RAM after", "Needs chats on the SSD. All-day mode sets 600. " + NEVER, r"\d{1,6}", "600", "seconds"),
    auto("STRATA_CPU_STATS", "Count what the processor computes", "Only adds two numbers to the server's statistics. Automatic: on. " + NEVER),
]
CHATS = [
    auto("STRATA_QUEUE", "Short messages first", TWO + "Also between two pieces of a long prompt. Automatic: on with several chats. " + TRIED),
    own("STRATA_RIGHT_SIZE", "Find how many should share a step", TWO + TRIED),
    own("STRATA_RUN_AHEAD", "Each chat at its own pace", TWO + "Nobody waits for another chat's experts. " + TRIED),
    auto("STRATA_PARALLEL_DRAFTS", "Guess while one chat writes alone", TWO + "Automatic: on between 8 and 24 GB. " + NEVER),
    auto("STRATA_KEEP_TURNS", "The last reply is not read again", TWO + "Automatic: on below 24 GB. " + NEVER),
    own("STRATA_CKPT", "Start from what another chat has read", TWO + "Takes it over if both have the same key and begin alike. Not with guesses from the draft head, not over two PCs. " + NEVER),
    number("STRATA_CKPT_DIR", "Folder for the points to go back to", "The engine keeps points in a chat to go on from; they lie in this folder in place of the RAM, up to 32 a chat. Unencrypted.",
           r"[^\s].{0,300}", "~/bun-engine-points"),
    number("STRATA_CKPT_EVERY", "Tokens between two such points", "Automatic: 4096.", r"\d{3,6}", "4096", "tokens"),
    number("STRATA_SHELF_APART", "Chats on the SSD: fewer states inside a chat", "Only with \"Keep chats on the SSD\". Automatic: 16384 tokens apart. Further apart, the SSD holds more chats, same bits; "
           "a chat that is changed far back reads up to that many tokens again. Sizes are calculated, not measured. " + NEVER, r"\d{4,6}", "32768", "tokens"),
    auto("STRATA_DROP_GONE", "A program that hangs up leaves", "Its prompt is no longer read to the end. Automatic: on. " + NEVER),
    auto("STRATA_KEEP_THINKING", "Replies keep the words the model wrote", "So its thinking is not read again. Automatic: on. " + NEVER),
]
TWO_PCS = [
    auto("STRATA_RPC_AHEAD", "Both PCs read at once", "Automatic: on. " + NEVER, **PCS),
    auto("STRATA_RPC_HISTORY", "Next turn reads only the last reply", "Automatic: on. " + NEVER, **PCS),
    auto("STRATA_RPC_PARK", "Keep a chat that lost its place", "In RAM, each PC its own part. Automatic: on. " + NEVER, **PCS),
    number("STRATA_KV_STORE", "Store for chats put aside", "A chat that the RAM would drop goes to another PC and comes back. The address of a store that runs already; "
           "\"cluster --rusting --kv-store PC\" starts one and sets this. " + NEVER, r"127\.0\.0\.1:\d{1,5}", "127.0.0.1:50070", **PCS),
    auto("STRATA_RPC_EXIT", "End when the other PC is lost", "In place of failing every later request. Automatic: on. " + NEVER, **PCS),
    pick("STRATA_RPC_GUESS", "Keep both PCs busy in one chat", "One computes a guessed word ahead. STRATA_RPC_GUESS. " + NEVER, choice("", "Automatic"),
         choice("on", "Always", "", sets("STRATA_RPC_GUESS=1")), choice("off", "Off", "", sets("STRATA_RPC_GUESS=0")), sets=True, **PCS),
    pick("STRATA_RPC_GUESS_FIRST", "One chat on three PCs: guess ahead", "Only with a third PC and 1 chat: the first PC computes a guessed word ahead, with \"both\" the third PC too. STRATA_RPC_GUESS_FIRST, STRATA_RPC_GUESS_SECOND. " + NEVER,
         choice("", "Off"), choice("on", "On", "", sets("STRATA_RPC_GUESS_FIRST=1")),
         choice("both", "On, both", "", sets("STRATA_RPC_GUESS_FIRST=1", "STRATA_RPC_GUESS_SECOND=1")), sets=True, **PCS),
    pick("STRATA_RPC_ROUNDS", "One chat: check and draft at the same time", "With 1 chat: while this PC checks drafted words, the other computes the next round. STRATA_RPC_ROUNDS. " + NEVER,
         choice("", "Off"), choice("on", "On", "", sets("STRATA_RPC_ROUNDS=1")), sets=True, **PCS),
    pick("STRATA_RPC_STAGES", "Three PCs at once", "Each PC computes its own chats. From 3 chats on. STRATA_RPC_STAGES. " + NEVER, choice("", "Automatic"),
         choice("on", "On", "", sets("STRATA_RPC_STAGES=1")),
         choice("deeper", "On, pass on earlier", "", sets("STRATA_RPC_STAGES=2")), sets=True, **PCS),
    pick("STRATA_RPC_TIMES", "Measure where the time goes", "The log says per word: computing of each PC, network, drive, waiting. STRATA_RPC_TIMES. " + NEVER, choice("", "Off"),
         choice("on", "On", "", sets("STRATA_RPC_TIMES=1")), sets=True, **PCS),
]
ANSWERS = [
    number("STRATA_DRAFT_CUT", "Fewer guesses where they miss experts", "Can differ at a near tie or with sampling. " + NEVER, r"\d(\.\d+)?", "0.5"),
    own("STRATA_APTO", "Prompts: processor and card share the experts", "Only with --prefill-cpu, and answers can differ as with it. " + NEVER),
    own("STRATA_COPRUNE", "Leave out weak experts in guesses", "While guesses are checked. 48 instead of 36 tok/s in one try on an RTX 2060."),
    number("STRATA_ROUTE_NEAR", "Prefer experts on the card", "They count this many times. 41.5 instead of 36 tok/s in one try at 1.5 on an RTX 2060. A second number (1.5,2): that many strongest ones too.",
           r"\d{1,2}(\.\d+)?(,\d)?", "1.5"),
    number("STRATA_BOARD_LAYERS", "Layers on the FPGA boards", "Only with boards, such as 0,1,2. " + NEVER, r"\d{1,2}(,\d{1,2})*", "0,1,2", wants="boards"),
]
ALWAYS = [
    fixed("always", "Fixes and additions", "A chat memory in the RAM no longer counts as video memory; the window cache gets its room before the experts; a parked chat holds its window once; requests are let in "
          "while a long prompt is read; 1-bit kernels for DeepSeek; pictures over two PCs; two models can talk in vectors (pool talk)."),
]
INTRO = [fixed("intro", "What these are", "Switches of our patches that have no name of their own. The others (--bridge, --endless, --boards, …) are on the other tabs. A switch that is off "
               "here is left to the start and the tuner, which may turn it on; \"Tune\" tries most of them and keeps what is faster.")]
# the pages of "Our switches" in Settings, one for each kind
OURS_PAGES = [{"id": i, "label": label, "items": items, "set": "Our switches"} for i, label, items in (
    ("room", "Room on the card for experts", INTRO + ROOM), ("reading", "Reading prompts", READING), ("writing", "Writing", WRITING), ("ram", "CPU, RAM and SSD", MEMORY),
    ("chats", "Chats and requests", CHATS), ("twopcs", "Only with a second PC", TWO_PCS), ("answers", "Faster, but answers change", ANSWERS), ("always", "Always on", ALWAYS))]
