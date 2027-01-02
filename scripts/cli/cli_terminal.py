"""bin/bun-engine: the commands that run in this terminal, some of them for hours, so the web page has no buttons for them."""

from cli_build import of_script, pack, split_model
from cli_run import cluster, cpu_speed, embed, layers, llama_run, muse, worker
from cli_fetch import download
from cli_engines import of_engine, update, words_of
from cli_table import terminal

for row in (
        ("rusting", words_of("rusting"), of_script("rusting.py")),
        ("llama", words_of("llama"), of_engine("llama")),
        ("strata", words_of("strata"), of_script("strata.py")),
        ("fpga", words_of("fpga"), of_engine("fpga")),
        ("glimmer15", words_of("glimmer15"), of_engine("glimmer15")),
        ("muse", "Muse Glimmer (--fast, --strata, --glimmer15, ...)", muse),
        ("run", "llama.cpp, with the FPGA boards if there are any", llama_run),
        ("cluster run", "one model on several GPUs and the boards, or two PCs (--rusting PC)", cluster),
        ("worker", "lend this PC's GPU to another one: ADDRESS [PORT], trusted LAN only", worker),
        ("share", "lend this PC's card to a pool while nobody plays here: run | status | pause | resume | play COMMAND | unit", of_script("share.py")),
        ("dual", "two servers: GPUs on 8080, boards on 8081", of_script("dual.py", with_cards=True)),
        ("serve", "several people at once: --users N", of_script("users.py", "serve", with_cards=True)),
        ("ternary", "ternary models: list | check | build | download | run", of_script("ternary.py")),
        ("embed", "embeddings", embed),
        ("speak", "text to speech: setup | measure, or the server", of_script("speak.py")),
        ("voice", "talk with the model that runs, by microphone: setup | measure, or the server", of_script("voice.py")),
        ("duplex", "OpenAI's Realtime protocol (WebSocket) over the parts of \"voice\", on this PC only: the server", of_script("duplex.py")),
        ("harness", "a second web interface (CPM-o Desktop): build | run", of_script("harness.py")),
        ("math", "mathematics that is checked: setup | integrate | solve | ode | ... | connect (a tool for Qwen4)", of_script("math_tool.py")),
        ("diet", "long chats, shortened to what fits the question: a server in front of the model", of_script("diet.py")),
        ("sources", "your own tools' text and embedding databases (needs \"start diet\"): add | list | show | put | drop | search | set | on | off | key | renew | remove | forget", of_script("diet_sources.py")),
        ("door", "one address that is always there: requests wait while the engine loads or restarts", of_script("door.py")),
        ("thoughts", "notices thinking that goes in circles in other words: counts, or ends it (--act)", of_script("thoughts.py")),
        ("heads", "attention heads of Qwen4 off and on in the model file, against loops in very long chats: status | off | on", of_script("heads.py")),
        ("preserve", "preserved thinking for one chat, while it runs: on | off | auto [N], or the list of chats (needs \"start door\")", of_script("preserve.py")),
        ("later", "tasks that the model does only while nobody asks: \"TASK\" | list | show N | drop N | run", of_script("later.py")),
        ("night", "\"rusting tune\" (the cluster: \"cluster tune\") in slices while nobody asks; the server stops meanwhile and comes back", of_script("night.py")),
        ("download", "fetch a model: [NAME]", download),
        ("split-model", "the trunk file of the AitherZeal model, for Bantam", split_model),
        ("pack", "expert images for the boards behind llama.cpp (AitherZeal)", pack),
        ("layers", "which expert layers go to the boards", layers),
        ("update", "git pull, then build the engines that are built here, or the named ones: [ENGINE...]; --pcs: on the PCs of \"cluster pcs\" too", update),
        ("measure", "all measuring steps in one report: muse | qwen | rusting", of_script("measure.py")),
        ("idletest", "what of the hardware stays idle while the model runs, only watching: this PC, or \"cluster\" (\"pool\") for every PC", of_script("idletest.py")),
        ("fieldtest", "the measurements this project misses most, one after the other, in one file to send back: --short | --list | --fresh", of_script("fieldtest.py")),
        ("featuretest", "does every special feature work with the real model? Several hours, all logs in one file: --short | --list | --only NAME", of_script("featuretest.py")),
        ("quality", "do the answers get worse with a switch? fixed tasks against a running engine: --save FILE | --against FILE | --with URL2", of_script("switch_quality.py")),
        ("switchbench", "is a switch that was never measured faster here? without and with, several runs each: --list | --only NAME | --runs N | --fresh", of_script("switch_bench.py")),
        ("cardtest", "the open points that need a graphics card, as tests (the night shift runs them): --list | --only ID | --fresh | --switches on|off", of_script("cardtest.py")),
        ("tandem", "compare llama.cpp with and without tandem.cpp's changes: tandem MODEL.gguf", of_script("tandem_compare.py")),
        ("cpu-speed", "how fast the CPU works through expert weights", cpu_speed),
        ("lora", "a coding adapter for Qwen4: prepare | train | convert | check | fit | merge | on | off | compare", of_script("lora.py")),
        ("trunk4", "the model's big matrices at 4 bits, to judge the quality", of_script("trunk4.py")),
        ("users", "keys for \"serve\": add | remove | list", of_script("users.py")),
        ("pool example", "write an example pool file", of_script("pools.py", "example")),
        ("pool plan", "what the pool file would start", of_script("pools.py", "plan")),
        ("pool up", "run the pool in this terminal", of_script("pools.py", "up"))):
    terminal(*row)
