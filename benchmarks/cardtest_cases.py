"""The tests of "bin/bun-engine cardtest": every open point that needs a real graphics card and can run by itself. benchmarks/cardtest.py runs them.

One row per measurement, so points that ask for the same figure share it. "points" are the numbers of benchmarks/cardtest_points.md (issue #93).

needs    checked before anything is started; a test that lacks one is "skipped" with the reason. Every test needs a card. Also: model (Qwen4 UD-IQ3_XXS),
         rtx20 (an RTX 2060 to 2080),
         rusting (built), strata (set up), strata-own ("strata build"), llama (built), tuned ("rusting tune" was through), strata-tuned (after ST-TUNE),
         cards:N, vram:MiB, ram:GB, pc (a second PC of the pool file, or --pc), pcs:N (a model over N PCs, as "cluster pcs" names them),
         built:NAME (the built engine knows this variable or "rusting run" this option), path:FILE (below the repository)
commands words behind "bin/bun-engine", in this order; "NAME.py ...": a script of benchmarks/. In front NAME=VALUE: environment. "&": runs beside the next command. {port} {url}: a free port for
         a server of the test's own, which is stopped afterwards. {run} {engine}: what stands behind "--" of cardtest (options of "rusting run")
adopt    the result of a step that the night shift ran before for this commit: ("tune",) ("clustertune",) ("idletest",) ("fieldtest", STEP)
         ("featuretest", CASE...) ("switch", NAME): its own earlier result ("unlock",): its report of an earlier commit, while engine, patches, card, model, options and STRATA_ switches are the same. Without one the commands run; a test without commands is then "skipped"
check    True: "passed" or "failed". Otherwise "measured" or "failed"

The tests NEW-... are made from benchmarks/night_switches.py, one for each entry: a new switch is added there.
"""
import night_switches


def case(name, what, points, needs="", minutes=30, *commands, adopt=None, check=False):
    return {"id": name, "what": what, "points": points.split(), "needs": needs.split(), "minutes": minutes, "commands": commands, "adopt": adopt, "check": check}


RS = "rusting model"
TAIL = " -- {run} -- {engine}"
WINDOW = " --ctx 262144"  # "measure rusting" has 16,384 tokens on a PC without "rusting tune": too few for the long prompt behind PLAIN


def switches(name, what, needs, *names, tail=TAIL):
    """switches without and with, three runs each: one command a switch, so that a stopped night goes on at the next one. They take many hours, so
    they run only when asked for: "cardtest --switches on", or --only"""
    return dict(case(name, what, "", needs, 45 * len(names), *("switch_bench.py --only %s%s" % (n, tail) for n in names)), asked=True)

def new(entry):
    """a switch of night_switches.py without and with, two runs each: answers and speed"""
    pcs = night_switches.over_pcs(entry)
    return case("NEW-" + entry["name"].upper(), "without and with %s: %s" % (entry["sets"], entry["what"]), "", night_switches.needs(entry), 240 if pcs else 120,
                "switch_bench.py --only %s --runs %d --share%s" % (entry["name"], night_switches.RUNS, "" if pcs else TAIL), adopt=("switch", entry["name"]))


PLAIN = "measure rusting --only =plain --fill 22500"
STRATA = "measure qwen --only =strata --fill 22500"
LLAMA = "measure qwen --only =llama.cpp"
MUSE = "measure muse --only "
SERVE = "start qwen --port {port}"
BENCH = "bench {url} --runs 2"

CASES = (
    case("N-TUNE", "is \"rusting tune\" through, with its switches, drafts and fixed experts?",
         "B006 B007 B023 B035 B040 B053 B055 1078 1142 1160 1167 1180", adopt=("tune",)),
    case("N-CLUSTER", "is \"cluster tune\" over several PCs through?", "1060 1066 1090 1095", "pc", adopt=("clustertune",)),
    case("N-IDLE", "what of the hardware stays idle: \"idletest\"", "1098 1108 1110 1112 1153 1154 1155", adopt=("idletest",)),

    case("RS-CHECK", "does the tuned engine give the same answers?", "1299", RS + " tuned", 30, "rusting check", adopt=("fieldtest", "check"), check=True),
    case("RS-MATRIX", "every setting of RustingStrata at the project's window", "B021 B036 B051 B052 1158 1161 1295 1296 2115 2146 2147 2240", RS, 240,
         "measure rusting --ctx 262144 --fill 22500" + TAIL),
    case("ENG-22K", "RustingStrata and Strata on the same new prompt of 22,500 tokens", "B022 B028 1157 1323 1326", RS, 40, PLAIN + WINDOW + TAIL, STRATA),
    case("RS-NOCPU", "does the CPU's help pay off while a prompt is read?", "B026", RS, 30, PLAIN + WINDOW + " -- {run} --no-prefill-cpu -- {engine}",
         adopt=("fieldtest", "nocpu")),
    case("RS-LOAD", "how busy are card, CPU and SSD with the server running?", "1089 1143 1147", RS, 30, "start rusting --port {port} --ctx 262144 {run} -- {engine}",
         "rusting load --port {port} --fill 30000", adopt=("fieldtest", "load")),
    case("RS-USERS", "1, 2 and 4 chats at once", "B054 1086 1138 1146 1215 2116", RS, 60,
         "start rusting --port {port} --users 2 {run} -- {engine}", BENCH + " --users 2", "stop rusting",
         "start rusting --port {port} --users 4 {run} -- {engine}", BENCH + " --users 4"),
    case("RS-SSD", "is the SSD read during a prompt of 60,000 tokens?", "B008 1165 1181", RS, 40, "measure rusting --only =plain --fill 60000" + WINDOW + TAIL),
    case("RS-LONG", "a nearly full window: 190,000 tokens, with and without drafts", "B039 1292 1300 1317 1320 1327 1329 1330", RS, 240,
         "measure rusting --only =plain --ctx 262144 --fill 190000" + TAIL,
         "measure rusting --only \"=mtp 1\" --ctx 262144 --fill 190000" + TAIL,
         "measure qwen --only =strata --fill 190000"),
    case("RS-CHUNK", "long prompts in pieces of 512 and 4,096 tokens", "1087 1139 1324", RS, 40,
         PLAIN + WINDOW + " -- {run} -- {engine} --chunk 512", PLAIN + WINDOW + " -- {run} -- {engine} --chunk 4096"),
    case("RS-KNOBS", "window kept on the card, memory reserve, precision of the window", "1322 1325 2205", RS, 120,
         PLAIN + WINDOW + " -- {run} -- {engine} --kv-resident 16384", PLAIN + WINDOW + " -- {run} -- {engine} --kv-resident 65536",
         PLAIN + WINDOW + " -- {run} -- {engine} --vram-margin 256", PLAIN + " --ctx 65536 -- {run} -- {engine} --kv q4",
         PLAIN + " --ctx 65536 -- {run} -- {engine} --kv f16"),
    case("RS-DENSE", "patch 56 and its row width, from 65,536 rows on", "1233", RS, 90,
         "STRATA_ROWS_DENSE=1 STRATA_RPW_DENSE=1 measure rusting --only =plain --ctx 262144 --fill 90000" + TAIL,
         "measure rusting --only =plain --ctx 262144 --fill 90000" + TAIL),
    case("RS-PROFILE", "where the time goes while RustingStrata reads a prompt", "B043", RS, 30, "STRATA_PF_PROF=1 " + PLAIN + WINDOW + TAIL),
    case("UNLOCK-CARDS", "GPU unlock (issue #125): every card's PCI device ID and VBIOS", "", "", 5, "unlock_gain.py cards"),
    case("UNLOCK-READ", "GPU unlock (issue #125): how much of reading goes to FP16/BF16 on the tensor cores of an RTX 20 or RTX 3060", "", "rtx20-or-3060 rusting model", 60,
         "unlock_gain.py measure -- {run} -- {engine}", adopt=("unlock",)),

    case("FT-BASIC", "does what is new on main run: answers, a long prompt, tool calls?", "2250", RS, 60,
         "featuretest --only usual,long-prompt,tool-check" + TAIL, adopt=("featuretest", "usual", "long-prompt", "tool-check"), check=True),
    case("FT-VISION", "a picture in the chat", "B012", RS, 30, "featuretest --only vision" + TAIL, adopt=("featuretest", "vision"), check=True),
    case("FT-DROP", "--drop-thinking: the shorter chat is read in the pause", "B027", RS, 30, "featuretest --only drop-thinking" + TAIL,
         adopt=("featuretest", "drop-thinking"), check=True),
    case("FT-AHEAD", "chats on the SSD and reading ahead", "1085 1137", RS, 40, "featuretest --only shelf,ahead" + TAIL,
         adopt=("featuretest", "shelf", "ahead"), check=True),
    case("FT-DIET", "the context diet", "B002 1178", RS, 40, "featuretest --only diet" + TAIL, adopt=("featuretest", "diet"), check=True),
    case("FT-TALK", "\"pool talk\": two Qwen4 in vectors", "2039", RS, 60, "featuretest --only talk" + TAIL, adopt=("featuretest", "talk"), check=True),
    case("FT-ENDURANCE", "two chats for an hour: errors, RAM and card memory", "1319 1331", RS, 120, "featuretest --only endurance" + TAIL,
         adopt=("featuretest", "endurance"), check=True),
    case("FT-CLUSTER", "two PCs as one model", "B025 1050 1126 1166 1184", RS + " pc", 60, "featuretest --only cluster --pc {pc}" + TAIL,
         adopt=("featuretest", "cluster"), check=True),
    case("FT-KV", "do chats that RAM drops come back from a KV store (patch 70)?", "", RS, 40, "featuretest --only kv-store" + TAIL,
         adopt=("featuretest", "kv-store"), check=True),
    case("FT-HANDOVER", "does a hand-over write the same tokens as one PC?", "", RS + " pc", 60, "featuretest --only handover --pc {pc}" + TAIL,
         adopt=("featuretest", "handover"), check=True),
    case("CL-DRY", "which PCs does \"cluster tune\" take, and why not the others?", "1057 1096 1127 1128 1129", "pc", 10, "cluster tune --dry-run", check=True),

    case("MUSE-RS", "Muse on RustingStrata", "B013", "rusting", 40, "start muse --port {port}", BENCH),
    case("MUSE-ROWS", "Muse: ternary hybrid, 3-bit and Strata, 16K to 256K", "1336 1353 1354 1355 1356 1359 2007 2008 2010", "llama ram:15", 240,
         MUSE + "\"=hybrid 16K\"", MUSE + "\"=hybrid 256K\"", MUSE + "\"hybrid 256K, cache in RAM\"", MUSE + "\"3-bit fast\"", MUSE + "=IQ3_XXS",
         MUSE + "\"=3-bit in Strata\""),
    case("MUSE-2CARDS", "Muse on two cards", "2224", "llama cards:2", 60, MUSE + "\"=hybrid 16K\""),
    case("MUSE-PLAN", "the memory plan of a 256K window, with and without --kv-host", "B084 2006 2011", "llama", 20,
         "muse --ctx 262144 --dry-run", "muse --ctx 262144 --kv-host --dry-run", "muse --ctx 262144 --plan-compare", check=True),
    case("MUSE-USERS", "Muse with two users", "B015", "llama", 40, "start muse --llama --port {port} --users 2", BENCH + " --users 2"),
    case("MUSE-DFLASH", "Muse with a draft model", "B016 2009", "llama", 40, "start muse --llama --port {port} --dflash", BENCH),
    case("GLIMMER", "Muse on the second engine in Strata", "B075", "vram:11500 path:runs/glimmer15/build/glimmer_runner", 40, "start muse --glimmer15 --port {port}",
         BENCH),
    case("DS-START", "DeepSeek on one card", "1335 1345", "rusting path:models/deepseek", 90, "start rusting --port {port} --deepseek", BENCH),

    case("LL-START", "does llama.cpp with our patches answer, and how fast?", "B032 B082 1318 1333", "llama model", 40, LLAMA + " --fill 22500"),
    case("LL-TANDEM", "llama.cpp with tandem.cpp's changes", "B041 1293", "llama model", 60, LLAMA + " --fill 22500",
         "measure qwen --only \"=llama.cpp, tandem\" --fill 22500"),
    case("LL-BATCH", "llama.cpp with -b 4096 -ub 4096 on a prompt of 32,000 tokens", "B009 1174 1321", "llama model", 60, LLAMA + " --fill 32000",
         LLAMA + " --fill 32000 -- -- -b 4096 -ub 4096"),
    case("LL-TUNE", "\"llama tune\" with two cards", "2148", "llama model cards:2", 180, "llama tune"),

    case("ST-BASE", "the baseline of Strata, five runs", "B066 1342 2062 2063 2073 2122", "strata model", 40, SERVE + " --engine strata",
         "bench {url} --runs 5"),
    case("ST-MATRIX", "Strata: window in 4 bits, experts in RAM, two at once, where the time goes, our build", "B037 B038 B071 1283 1284 1287 1288",
         "strata model", 180, "measure qwen --only =strata", "measure qwen --only \"=strata, window in 4 bits\"", "measure qwen --only \"=strata, 2 at once\"",
         "measure qwen --only \"=strata, where the time goes\"", "measure qwen --only \"=strata, experts copied into RAM\"",
         "measure qwen --only \"=strata, our build\""),
    case("ST-PIECES", "Strata reading long prompts piece by piece", "B029 B061", "strata model", 60, STRATA, STRATA + " -- --set STRATA_PREFILL_LAYER_MAJOR=1",
         STRATA + " -- --prefill 8192"),
    case("ST-TUNE", "\"strata tune\" for this card", "1282 1285 1286", "strata model", 180, "strata tune"),
    case("ST-CHECK", "do the tuned settings give the same answers?", "", "strata model strata-tuned", 30, "strata check", check=True),
    case("ST-OWN", "Strata's own build: its kernels, DraftBridge and the length of drafts", "B056 B074 1289 1290", "strata strata-own model", 180, "strata tune --own"),
    case("ST-PROMPT", "what reads long, unseen prompts fastest in Strata", "B034", "strata strata-own model", 180, "strata tune --prompt"),

    case("EMBED", "the downloaded embedding models and rerankers: speed, RAM, card memory and hits, on the processor and on the first card (issue #149)",
         "", "llama", 60, "embeddings bench", "embeddings bench --gpu 0"),

    case("SPEAK", "does speaking NeuTTS cost the model speed?", "1011 2020", RS + " path:runs/speak/venv", 40, SERVE, BENCH, "&speak measure --repeat 20", BENCH),
    case("VOICE", "does the voice assistant cost the model speed?", "1002 1048", RS + " path:runs/voice/venv", 40, SERVE, BENCH, "&voice measure --repeat 5", BENCH),

    switches("AB-DRAFTS", "built, never measured: other ways to draft", RS, "specfit", "bridge", "lookup", "cache-draft"),
    switches("AB-EXPERTS", "built, never measured: where the experts are and how they are read", RS, "tiering", "block-cache", "lend", "ssd-reader", "ple", "swap-defer", "short-cpu"),
    switches("AB-READING", "built, never measured: reading a long prompt and a long window", RS, "layered", "index-fuse"),
    switches("AB-CHANGES", "built, never measured, answers can differ", RS, "coprune", "route-near", "loops2"),
    switches("AB-RTX20", "built, never measured: an RTX 20's settings", "rtx20 " + RS, "qsa-tc", "gemm-fma"),
    switches("AB-STRATA", "built, never measured: Strata's settings and kernels", "strata model", "strata-gemm-fma", "strata-cpu-share", "strata-kernels", tail=""),
    switches("AB-LLAMA", "built, never measured: llama.cpp with larger batches, three runs each", "llama model", "llama-batch", tail=""),
    switches("AB-MUSE", "built, never measured: LibraSpec's drafts for Muse", "llama", "draft-alpha", tail=""),
    # last: they are many, and the night gives them only so many minutes ("cardtest --new-minutes")
    *map(new, night_switches.SWITCHES),
)
