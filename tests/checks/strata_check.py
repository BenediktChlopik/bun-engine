#!/usr/bin/env python3
"""scripts/launchers/strata.py without Strata, model and GPU: does it write the right run config, and does "tune" keep the right settings?

A stand-in takes the place of Strata's server. It reads the config like the real one and answers with a speed that depends on it. The names of
the options and of the config keys come from Strata's source at the pinned commit; this test cannot see whether a newer Strata still knows them.
"""
import json
import os
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SMI = """#!/bin/sh
case "$*" in
  *index,name,memory.total,memory.used*) if [ "$RTX20" ]; then printf '0, NVIDIA GeForce RTX 2060, 6144, 5\\n'; elif [ "$BIG" ]; then printf '0, NVIDIA GeForce RTX 3060, 12288, 5\\n'; elif [ "$ALONE" ]; then printf '0, NVIDIA GeForce GTX 1660, 6144, 5\\n'; else
    printf '0, NVIDIA GeForce GTX 1660, 6144, 5\\n1, NVIDIA GeForce RTX 2060, 6144, 412\\n'; fi ;;
  *driver_version*) echo ${DRIVER:-590.48.01} ;;
  *) echo 7.5 ;;
esac
"""


def serve(argv):
    """the stand-in: speed and answers follow the config"""
    opt = lambda k: argv[argv.index(k) + 1]
    cfg = json.load(open(opt("--config")))
    args, env = cfg["args"], cfg.get("env", {})
    value = lambda k: args[args.index(k) + 1] if k in args else None
    if env.get("STRATA_GU_SWIGLU"):
        sys.exit("strata: error: a kernel of this switch is missing")
    gen = 40.0 if "--mmap-experts" in args else 43.0
    if "--expert-cache-device1" in args:
        gen += {"auto": 10, "3000": 12, "2200": 13, "1500": 9}[value("--expert-cache-device1")]
    gen += 4 * ("--peer-device" in args)
    if len(cfg["gpu"]) == 2 and "--peer-device" not in args:  # layers shared: 12 is best, together with the pipeline
        gen += {"8": 14, "12": 16, "16": 11}[cfg["layer_split"]] - (6 if value("--pipeline-windows") != "2" else 0) if os.environ.get("SPLIT") else 2
    if cfg.get("mtp") is not False:
        gen += {2: 3, 3: 5, 4: 4}[cfg["qwen4_mtp_spec"]] + 3 * (cfg.get("qwen4_draft_vocab") == "latin") + 1.5 * cfg["qwen4_mtp"].endswith("mtp-rt-small")
    gen += 6 * (env.get("STRATA_EXP_MODE") == "8") - 20 * (env.get("STRATA_SIDE_MIXER") == "2") + 0.1 * (env.get("STRATA_L3_PF") == "1")
    if os.environ.get("TIGHT") and value("--kv-resident") == "8192":  # a card on which the usual window does not fit
        sys.exit("strata: error: not enough video memory")
    gen += 2 * (value("--lookup-max-t") == "16")
    rows = 5 * (env.get("STRATA_SELECT_LONG") == "1") + 9 * (value("--kv") == "q4_0") + {
        "4096": -5, "8192": 8 if os.environ.get("LITTLE") else -1, "16384": 6, "32768": 0, "65536": 6, "131072": 2, None: 0}[value("--kv-resident")]
    gen += 3 * (env.get("STRATA_Q8_V70") == "1") + 2 * (env.get("STRATA_HC_Q8_UP32") == "1")
    rows += 4 * (env.get("STRATA_SELECT_SIMT") == "1")
    reads = 1100 if env.get("STRATA_SM75_PERF") == "0" or env.get("STRATA_I8_MMA") == "1" else 900  # only the prompt is faster
    if os.environ.get("SLOW_PROMPTS"):  # as the GTX 1660 of issue 23: 137 tok/s
        reads = 137 + 60 * (env.get("STRATA_BF16_F32") == "1") + 20 * (env.get("STRATA_BF16_TC") == "1") + 80 * ("--own" in os.environ["SLOW_PROMPTS"] and cfg["exe"].endswith("own/build/strata"))
        reads += 15 * (env.get("STRATA_PROMPT_ATTN_OLD") == "1") + 25 * (value("--prefill") == "8192")
        gen -= 9 * (env.get("STRATA_PROMPT_ATTN_OLD") == "1")  # reads faster but writes slower: must not be kept
        reads -= 40 * (env.get("STRATA_PREFILL_LAYER_MAJOR") == "1")  # layer by layer, as the GTX 1660 of issue 48: slower
    if env.get("STRATA_PREFILL_CPU_SHARE_MAX") == "6144" and env.get("STRATA_PREFILL_CPU_SHARE_NT") == "32":
        reads += 100  # more of the prompt's experts on the CPU
    if os.environ.get("WALK_SLOW") and env.get("STRATA_PREFILL_LAYER_MAJOR") != "0":  # another small card that reads long prompts faster piece by piece
        reads /= 2
    if env.get("STRATA_PREFILL_TIMING"):
        print("strata prefill timing: 8000 tokens, GPU timeline 58000 ms, wall 59000 ms, host staging 12 ms: hc read: down+silu 32000 (55.2%) gdn 26000 (44.8%)", flush=True)
    changed = env.get("STRATA_EXP_MODE") == "8" and os.environ.get("BREAK") == "1"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.reply({"data": [{"id": "qwen4"}]} if self.path == "/v1/models" else {"status": "ok", "loaded": True})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = body["messages"][0]["content"]
            n = len(text) // 4
            if n > int(value("--max-context")):  # Strata refuses a prompt that does not fit
                return self.send_error(400, "prompt is too long")
            speed = gen - 15 + rows if n > 20000 else gen
            self.reply({"choices": [{"message": {"content": "%s %s" % (changed, text)}}],
                        "timings": {"predicted_per_second": speed, "predicted_n": body["max_tokens"], "prompt_per_second": reads, "prompt_n": n, "prompt_ms": n / 0.9}})

    HTTPServer(("127.0.0.1", int(opt("--port"))), H).serve_forever()


def main():
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok = ok and good
        print("[%s] %s%s" % ("PASS" if good else "FAIL", name, "" if good else "\n" + str(detail)))

    with tempfile.TemporaryDirectory() as d:
        os.makedirs(d + "/bin")
        with open(d + "/bin/nvidia-smi", "w") as f:
            f.write(SMI)
        os.chmod(d + "/bin/nvidia-smi", 0o755)
        term, prepared = d + "/strata/src/terminal", d + "/strata/data/prepared"
        for x in (term + "/.venv/bin", term + "/serve", prepared + "/mtp-rt", prepared + "/mtp-rt-small", d + "/models/UD-IQ3_XXS"):
            os.makedirs(x)
        open(prepared + "/mtp-rt-small/dense.bin", "w").close()
        with open(term + "/.venv/bin/python", "w") as f:
            f.write("#!/bin/sh\nexec %s \"$@\"\n" % sys.executable)
        os.chmod(term + "/.venv/bin/python", 0o755)
        with open(term + "/serve/server.py", "w") as f:
            f.write("import sys\nsys.path.insert(0, %r)\nimport strata_check\nstrata_check.serve(sys.argv[1:])\n" % HERE)
        # as Strata's setup writes it (terminal/setup.py, install_qwen4_gguf)
        base = {"exe": "component:strata-engine", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-iq3_xxs", "drafting": "off", "gpu": 1, "gpus_asked": True,
                "lib_dirs": ["/official/lib"], "tokenizer": "/pack/tokenizer", "qwen4_mtp": prepared + "/mtp-rt", "qwen4_mtp_mode": "on", "qwen4_mtp_spec": 3,
                "args": ["--pack", "/p", "--native", prepared + "/trunk40.gguf", "--native-dense-gguf", prepared + "/trunk40.gguf", "--ple-gguf", "/s2", "--expert-profile", "/e",
                         "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512", "--kv", "int8", "--spec", "2", "--max-context", "262144", "--kv-resident", "8192"]}
        with open(term + "/strata-qwen4-35b-a3b-ud-iq3_xxs.json", "w") as f:
            json.dump(base, f)
        with open(term + "/strata-qwen4-35b-a3b-custom-mine.json", "w") as f:  # as Strata names one for own files (--custom-label)
            json.dump(dict(base, model_name="qwen4-35b-a3b-custom-mine"), f)
        env = {k: v for k, v in os.environ.items() if k not in ("THREADS", "Q4_HOST", "QUANT_NAME", "BREAK")}
        env.update(PATH=d + "/bin:" + os.environ["PATH"], STRATA_DIR=d + "/strata", Q4_MODELS=d + "/models", PYTHONDONTWRITEBYTECODE="1",
                   STRATA_LAUNCH="%s %s/scripts/launchers/strata.py run" % (sys.executable, ROOT))

        def strata(*args, **more):
            return subprocess.run([sys.executable, ROOT + "/scripts/launchers/strata.py", *args], env=dict(env, **more), capture_output=True, text=True, timeout=600)

        def config(*args, **more):
            r = strata("run", "--dry-run", *args, **more)
            if r.returncode:
                return r.stdout + r.stderr, []
            cfg = json.load(open(d + "/strata/run.json"))
            return cfg, cfg["args"]

        opt = lambda a, k: a[a.index(k) + 1] if k in a else None
        LAZY = {"STRATA_KV_HOST_LAZY": "1", "STRATA_KV_HOST_SHRINK": "1"}  # the window's RAM copy grows with the chat
        c, a = config()
        check("two cards: the RTX 2060 computes, the GTX 1660 holds experts, no layer split",
              c["gpu"] == [1] and c["env"] == dict(LAZY, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1,0") and opt(a, "--expert-cache-device1") == "auto"
              and "--remote-expert-opt" in a and "--expert-cache-device2" not in a, c)
        check("256K window, old part in RAM, drafts with the small word table",
              opt(a, "--max-context") == "262144" and opt(a, "--kv-resident") == "8192" and c["qwen4_draft_vocab"] == "latin" and c["qwen4_mtp_spec"] == 3 and c["exe"].startswith("component:"), c)
        check("every option once", len([x for x in a if x.startswith("--")]) == len({x for x in a if x.startswith("--")}), a)
        c, a = config("--ctx", "32768", "--helpers", "none", "--draft", "mtp:2", "--vocab", "full", "--set", "STRATA_QSA_ROWS=1", "--", "--stats")
        check("one card, 32K window", opt(a, "--max-context") == "32768" and "--kv-resident" not in a and "--remote-expert-opt" not in a and "CUDA_VISIBLE_DEVICES" not in c["env"]
              and c["env"]["STRATA_QSA_ROWS"] == "1" and "qwen4_draft_vocab" not in c and c["qwen4_mtp_spec"] == 2 and a[-1] == "--stats", c)
        c, a = config()
        out = strata("run", "--dry-run").stdout
        check("RAM: usually the experts stay in the model file, few parked chats, the n-gram table on the SSD", "--mmap-experts" in a and "--resident-budget-gib" not in a
              and opt(a, "--conversation-cache-mib") == "2048" and opt(a, "--ple-io") == "direct" and "stay in the model file" in out and "to 3.4 GiB" in out
              and "2 MB pages" not in out, (a, out))
        c, a = config("--ram", "6")
        check("RAM: --ram 6 fixes 6 GiB of them", opt(a, "--resident-budget-gib") == "6" and "--mmap-experts" not in a and opt(a, "--conversation-cache-mib") == "2048", a)
        c, a = config("--ram", "all")
        check("RAM: --ram all is Strata's own way", not any(x in a for x in ("--mmap-experts", "--resident-budget-gib", "--conversation-cache-mib", "--ple-io"))
              and not set(LAZY) & set(c["env"]), c)
        c, a = config("--ctx", "32768")
        check("RAM: a small window is on the card alone", "--mmap-experts" in a and not set(LAZY) & set(c["env"]), c)
        c, a = config("--set", "STRATA_KV_HOST_LAZY=0", "--", "--conversation-cache-mib", "4096")
        check("RAM: your own options win", a.count("--conversation-cache-mib") == 1 and opt(a, "--conversation-cache-mib") == "4096" and c["env"]["STRATA_KV_HOST_LAZY"] == "0", c)
        c, a = config(ALONE="1")
        out = strata("run", "--dry-run", ALONE="1").stdout
        check("a GTX 16 reads long prompts piece by piece too, and says so (issue 48)", c["env"].get("STRATA_PREFILL_LAYER_MAJOR") == "0" and "prompts : read piece by piece" in out, (c, out))
        c, _ = config("--set", "STRATA_PREFILL_LAYER_MAJOR=1", ALONE="1")
        c2, _ = config(ALONE="1", STRATA_PREFILL_LAYER_MAJOR="1")
        c3, _ = config("--helpers", "none")
        out = strata("run", "--dry-run", "--helpers", "none").stdout
        check("reading: your own value wins, an RTX 20 keeps Strata's way", c["env"]["STRATA_PREFILL_LAYER_MAJOR"] == "1" and "STRATA_PREFILL_LAYER_MAJOR" not in c2.get("env", {})
              and "STRATA_PREFILL_LAYER_MAJOR" not in c3.get("env", {}) and "prompts :" not in out, (c, c2, c3, out))
        c, a = config()
        out = strata("run", "--dry-run").stdout
        check("chats: the points to go on from spread over the chat, one near the end, short requests not parked; told (issue 48)", "--prompt-cache-spread" in a
              and "--prompt-cache-tail" in a and opt(a, "--conversation-cache-min-tokens") == "2048" and "chats   : " in out and "--chat-cache plain" in out, (a, out))
        c, a = config("--chat-cache", "plain")
        out = strata("run", "--dry-run", "--chat-cache", "plain").stdout
        check("chats: --chat-cache plain is Strata's own way", not any(x.startswith(("--prompt-cache", "--conversation-cache-min")) for x in a) and "chats   :" not in out, (a, out))
        c, a = config("--", "--prompt-cache-spread", "--conversation-cache-min-tokens", "512")
        check("chats: your own options win, each once", a.count("--prompt-cache-spread") == 1 and a.count("--conversation-cache-min-tokens") == 1
              and opt(a, "--conversation-cache-min-tokens") == "512", a)
        _, a1 = config("--split", "12")
        _, a2 = config("--helpers", "peer:0")
        check("chats: no point near the end where two cards compute", "--prompt-cache-tail" not in a1 + a2 and "--prompt-cache-spread" in a1 and "--prompt-cache-spread" in a2, (a1, a2))
        c, _ = config("--muse", "--chat-cache", "plain")
        check("refused: --muse --chat-cache", isinstance(c, str) and "--chat-cache does not go with --muse" in c, c)
        for bad in ("some", "0", "-3"):
            c, _ = config("--ram", bad)
            check("refused: --ram " + bad, isinstance(c, str) and "strata" in c, c)
        c, a = config("--helpers", "peer:0", "--draft", "off")
        check("second card also computes prompts", c["gpu"] == [1, 0] and opt(a, "--peer-device") == "1" and "--expert-cache-device1" not in a and c["mtp"] is False and "CUDA_VISIBLE_DEVICES" not in c.get("env", {}), c)
        c, a = config("--main", "0", "--experts", "900", "--small-draft", "--draft-q4", "--kv", "q4_0", "--kv-resident", "65536", THREADS="4")
        check("other choices", c["env"]["CUDA_VISIBLE_DEVICES"] == "0,1" and opt(a, "--expert-cache-device1") == "900" and c["qwen4_mtp"].endswith("/mtp-rt-small") and c["qwen4_mtp_q4"] == "all"
              and opt(a, "--kv") == "q4_0" and opt(a, "--kv-resident") == "65536" and opt(a, "--pool-workers") == "3", c)
        c, a = config("--draft", "dflash2", "--vocab", "en")
        check("the second kind of draft model", c["drafting"] == "dflash2" and opt(a, "--mtp-draft-vocab").endswith("/terminal/data/draft_vocab_en.bin") and "qwen4_draft_vocab" not in c, c)
        for bad in (["--helpers", "7"], ["--main", "5"], ["--draft", "mtp:x"], ["--split", "40"], ["--pipeline"], ["--split", "9", "--helpers", "none"], ["--set", "X"], ["--experts", "many"]):
            c, _ = config(*bad)
            check("refused: " + " ".join(bad), isinstance(c, str) and "strata:" in c, c)
        c, a = config("--split", "12", "--pipeline")
        check("layers shared: the GTX 1660 first, the RTX 2060 last, both at the same time", c["gpu"] == [0, 1] and c["gpu_order"] == "as_given" and c["layer_split"] == "12"
              and opt(a, "--pipeline-windows") == "2" and "--remote-expert-opt" not in a and "CUDA_VISIBLE_DEVICES" not in c.get("env", {}), c)
        os.makedirs(d + "/proj")
        open(d + "/proj/notes.txt", "w").close()
        store = lambda c: {k: v for k, v in c.get("env", {}).items() if k.startswith("STRATA_STORE")}
        c, a = config("--lookup", os.path.relpath(d + "/proj"), "--lookup-text", d + "/proj/notes.txt", "--set", "STRATA_STORE_MIN=6")
        check("lookup: our engine and the store's settings, with full paths", c["exe"] == d + "/strata/own/build/strata" and store(c) == {
            "STRATA_STORE": "1", "STRATA_STORE_WORKSPACE": os.path.realpath(d + "/proj"), "STRATA_STORE_REFERENCE": d + "/proj/notes.txt",
            "STRATA_STORE_TOKENIZER": "/pack/tokenizer", "STRATA_STORE_MIN": "6"} and c["env"]["CUDA_VISIBLE_DEVICES"] == "1,0", c)
        c, a = config("--lookup-session")
        check("lookup: earlier requests only", store(c) == {"STRATA_STORE": "1"}, c)
        c, _ = config("--lookup", d + "/nowhere")
        check("refused: a folder that is not there", isinstance(c, str) and "is not there" in c, c)
        c, a = config("--own")
        check("own build: our engine, the installed config's options", c["exe"] == d + "/strata/own/build/strata" and opt(a, "--max-context") == "262144"
              and not store(c), c)
        c, _ = config("--own", "--lookup-session")
        check("--own together with --lookup: one engine", not isinstance(c, str) and c["exe"] == d + "/strata/own/build/strata" and store(c) == {"STRATA_STORE": "1"}, c)
        r = strata("run", "--own")
        check("refused: --own before it is built", r.returncode != 0 and "strata build" in r.stderr, r.stdout + r.stderr)
        c, _ = config()
        c2, a = config("--label", "mine")
        check("--label: your own model files have their own config, the official one stays", c["model_name"].endswith("iq3_xxs") and c2["model_name"].endswith("custom-mine")
              and opt(a, "--max-context") is not None, (c, c2))
        c, _ = config("--label", "other")
        check("refused: a label that is not set up", isinstance(c, str) and "setup --label other" in c, c)
        c, _ = config("--label", "Not Ok")
        check("refused: a label Strata would write otherwise", isinstance(c, str) and "--label" in c, c)
        r = strata("run", "--lookup-session")
        check("refused: lookup before its engine is built", r.returncode != 0 and "strata build" in r.stderr, r.stdout + r.stderr)
        r = strata("run", "--dry-run")
        check("memory in use on the main card is pointed out", "412 MiB of card 1" in r.stdout, r.stdout)

        # Muse Glimmer, as Strata's setup writes it (terminal/setup.py, install_glimmer; strata_control/glimmer_fit.py, launch_plan)
        iq3, q4k = d + "/muse/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", d + "/muse/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        os.makedirs(d + "/muse")
        r = strata("run", "--muse", "--dry-run", MUSE_MODEL=iq3)
        check("muse: refused before its setup", r.returncode != 0 and "strata setup --muse" in r.stderr, r.stdout + r.stderr)
        r = strata("setup", "--muse", "--dry-run", MUSE_MODEL=iq3)
        check("muse setup: says how to get a missing file", r.returncode != 0 and "download muse-fast" in r.stderr, r.stdout + r.stderr)
        r = strata("setup", "--muse", "--dry-run", MUSE_MODEL=d + "/muse/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf")
        check("muse: a ternary file is refused, with the way that runs it", r.returncode != 0 and "bin/bun-engine muse" in r.stderr, r.stdout + r.stderr)
        for f in (iq3, q4k):
            open(f, "w").close()
        muse = dict(exe="component:strata-glimmer", arch="muse-glimmer", model_name="glimmer-gsq-rco-iq3_xxs", drafting="off", family="glimmer", gpu=1, port=8080,
                    log="/x/strata-glimmer-gsq-rco-iq3_xxs.log", glimmer_draft="/m/dflash.gguf",
                    args=["--model", iq3, "--ctx", "131072", "--parallel", "1", "--kv", "auto", "--draft", "/m/dflash.gguf"])
        with open(term + "/strata-glimmer-gsq-rco-iq3_xxs.json", "w") as f:
            json.dump(muse, f)
        with open(term + "/strata-glimmer-ud-iq3_xxs.json", "w") as f:  # an Unsloth Muse file of the same quant name must not pass for Qwen4's
            json.dump(dict(muse, model_name="glimmer-ud-iq3_xxs"), f)
        c, a = config()
        check("muse: Qwen4 still takes its own config", c["model_name"].startswith("qwen4") and "--native" in a, c)

        def muse_config(*args, **more):
            r = strata("run", "--muse", "--dry-run", *args, **dict({"MUSE_MODEL": iq3}, **more))
            if r.returncode:
                return r.stdout + r.stderr, [], r.stdout
            cfg = json.load(open(d + "/strata/run-muse.json"))
            return cfg, cfg["args"], r.stdout

        c, a, out = muse_config()
        check("muse: one card, the 16K window of llama.cpp's muse, the card's KV format", c["gpu"] == [1] and opt(a, "--ctx") == "16384" and opt(a, "--kv") == "auto"
              and opt(a, "--model") == iq3 and opt(a, "--parallel") == "1" and opt(a, "--draft") == "/m/dflash.gguf" and "computes Muse" in out, (c, out))
        c, a, out = muse_config("--ctx", "65536", "--kv", "q8_0", "--parallel", "2", "--main", "0", "--draft", "off", "--set", "X=1", "--", "--stats")
        check("muse: other choices", c["gpu"] == [0] and opt(a, "--ctx") == "65536" and opt(a, "--kv") == "q8_0" and opt(a, "--parallel") == "2" and "--draft" not in a
              and "glimmer_draft" not in c and c["env"] == {"X": "1"} and a[-1] == "--stats" and "--parallel 2" in out, (c, out))
        for bad in (["--helpers", "none"], ["--experts", "3"], ["--split", "9"], ["--label", "mine"], ["--draft", "mtp:2"], ["--kv", "int8"], ["--main", "7"]):
            c, _, _ = muse_config(*bad)
            check("muse refused: " + " ".join(bad), isinstance(c, str) and "strata:" in c, c)
        r = strata("tune", "--muse", MUSE_MODEL=iq3)
        check("muse refused: tune", r.returncode != 0 and "setup and run only" in r.stderr, r.stdout + r.stderr)
        c, _, _ = muse_config(MUSE_MODEL=q4k)
        check("muse: another file needs its own setup", isinstance(c, str) and "INT4-Q4_K is not set up" in c, c)
        r = strata("run", "--dry-run", "--kv", "auto")
        check("refused: a KV format that only Muse takes", r.returncode != 0 and "--kv wants" in r.stderr, r.stdout + r.stderr)
        for i in (1, 2):
            open(d + "/models/UD-IQ3_XXS/x-0000%d-of-00002.gguf" % i, "w").close()
        git = lambda *x: subprocess.run(["git", "-C", d + "/up", *x], check=True, capture_output=True, text=True).stdout.strip()
        subprocess.run(["git", "init", "-q", d + "/up"], check=True)
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x")
        code = "import sys; sys.path.insert(0, %r); import script_folders; import strata as S; S.PIN = %r; S.SRC = %r; S.PATCHED = False; S.setup(['--dry-run'])" % (ROOT + "/scripts", git("rev-parse", "HEAD"), d + "/clone")
        r = subprocess.run([sys.executable, "-c", code], env=dict(env, STRATA_URL="file://" + d + "/up", DRIVER="570.1"), capture_output=True, text=True)
        check("setup: pinned source, own model files, old driver", r.returncode == 0 and "--gguf-dir %s/models/UD-IQ3_XXS" % d in r.stdout and "--cuda 12" in r.stdout
              and "--mtp on" in r.stdout and "--gpu 1" in r.stdout and "--data-dir %s/strata/data" % d in r.stdout and "--custom-label" not in r.stdout, r.stdout + r.stderr)
        check("setup: a commit without a release is compiled, never the newest download", " --build" in r.stdout and "no release" in r.stdout + r.stderr, r.stdout + r.stderr)
        git("tag", "v9.9")
        r = subprocess.run([sys.executable, "-c", code], env=dict(env, STRATA_URL="file://" + d + "/up", DRIVER="590.1"), capture_output=True, text=True)
        check("setup: a commit with a release takes that release's engine", r.returncode == 0 and "Strata release v9.9" in r.stdout + r.stderr and " --build" not in r.stdout,
              r.stdout + r.stderr)
        hub = d + "/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc/UD-IQ3_XXS"
        os.makedirs(hub)
        elsewhere = dict(env, STRATA_URL="file://" + d + "/up", DRIVER="590.1", MODEL_PLACES=d + "/hub", QUANT_NAME="UD-IQ3_XXS")
        del elsewhere["Q4_MODELS"]
        find = lambda: subprocess.run([sys.executable, "-c", code], env=elsewhere, capture_output=True, text=True)
        r = find()
        check("setup: no files here: says that it downloads, where it looked and what Q4_MODELS is for", r.returncode == 0 and "downloads it (about 28 GB)" in r.stdout
              and d + "/hub" in r.stdout and "Q4_MODELS=/folder" in r.stdout and "--gguf-dir" not in r.stdout, r.stdout + r.stderr)
        for i in (1, 2):
            open(hub + "/Qwen4-35B-A3B-UD-IQ3_XXS-0000%d-of-00002.gguf" % i, "w").close()
        r = find()
        check("setup: finds the files in the cache of another program and uses them there", r.returncode == 0 and "--gguf-dir " + hub in r.stdout and "downloads it" not in r.stdout,
              r.stdout + r.stderr)
        open(hub + "/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf.aria2", "w").close()
        r = find()
        check("setup: a download that is not finished does not count", "downloads it" in r.stdout and "--gguf-dir" not in r.stdout, r.stdout + r.stderr)
        for extra, want in ((dict(MUSE_MODEL=iq3), "GSQ-RCO-IQ3_XXS"), (dict(MUSE_MODEL=q4k), "INT4-Q4_K")):
            r = subprocess.run([sys.executable, "-c", code.replace("S.setup(['--dry-run'])", "S.setup(['--dry-run', '--muse'])")],
                               env=dict(env, STRATA_URL="file://" + d + "/up", DRIVER="590.1", **extra), capture_output=True, text=True)
            check("muse setup: Strata's installer for %s, our file, no pictures" % want, r.returncode == 0 and "--family glimmer --model %s " % want in r.stdout
                  and "--gguf-dir %s/muse" % d in r.stdout and "--vision no" in r.stdout and "--context 16384" in r.stdout and "--mtp" not in r.stdout
                  and "--cuda" not in r.stdout and "--kv" not in r.stdout, r.stdout + r.stderr)
        labelled = code.replace("S.setup(['--dry-run'])", "S.setup(['--dry-run', '--label', 'mine'])")
        r = subprocess.run([sys.executable, "-c", labelled], env=dict(env, STRATA_URL="file://" + d + "/up", DRIVER="570.1"), capture_output=True, text=True)
        check("setup --label: your files as your own model", r.returncode == 0 and "--gguf-dir %s/models/UD-IQ3_XXS" % d in r.stdout and "--custom-label mine" in r.stdout, r.stdout + r.stderr)

        r = strata("tune", "--tokens", "8", "--fill", "30000")
        line = open(d + "/strata/start-tuned.sh").read() if os.path.exists(d + "/strata/start-tuned.sh") else ""
        want = ("--experts 2200", "--small-draft", "STRATA_EXP_MODE=8", "STRATA_SELECT_LONG=1", "--kv-resident 16384")
        bad = ("GU_SWIGLU", "SIDE_MIXER", "L3_PF", "mtp:4", "q4_0", "peer", "--draft-q4")
        check("tune keeps what is faster, and only that", r.returncode == 0 and all(x in line for x in want) and not any(x in line for x in bad), line + r.stdout + r.stderr)
        r2 = strata("tune", "--tokens", "8", "--fill", "0", SPLIT="1")
        line = open(d + "/strata/start-tuned.sh").read()
        check("tune finds shared layers where they are faster", "--split 12 --pipeline" in line and "--experts" not in line, line + r2.stdout + r2.stderr)
        strata("tune", "--tokens", "8", "--fill", "0")
        check("tune: a try that fails is only a result", "failed: strata: error: a kernel of this switch is missing" in r.stdout, r.stdout)
        check("tune: what changes the answers is offered, not taken", "changes the answers a little" in r.stdout, r.stdout)
        check("tune: experts copied into RAM: offered with its price, not taken", "--ram all" not in line and any(
              "] the experts copied into RAM" in x and "takes up to 14 GB of RAM" in x for x in r.stdout.splitlines()), line + r.stdout)
        print(r.stdout) if "-v" in sys.argv else None
        check("tune: nothing for a GTX 16 when an RTX card computes", "GTX 16:" not in r.stdout, r.stdout)
        r3 = strata("tune", "--tokens", "8", "--fill", "30000", ALONE="1")
        line = open(d + "/strata/start-tuned.sh").read()
        check("tune, GTX 1660 alone: tries its switches, keeps one that only reads prompts faster, offers what changes answers",
              r3.returncode == 0 and "STRATA_Q8_V70=1" in line and "STRATA_SM75_PERF=0" in line and "reads prompts faster" in r3.stdout
              and "SELECT_SIMT" not in line and any("SELECT_SIMT" in x and "your choice" in x for x in r3.stdout.splitlines()), line + r3.stdout + r3.stderr)
        with open(d + "/strata/start-tuned.sh", "w") as f:  # nothing but a GTX 16 switch: "check" must still compare
            f.write('#!/usr/bin/env bash\n#\nexec bantam run --set STRATA_Q8_V70=1 "$@"\n')
        r = strata("check", ALONE="1")
        check("check: a GTX 16 switch is compared too", r.returncode == 0 and "same answers" in r.stdout and "nothing to check" not in r.stdout, r.stdout + r.stderr)
        r4 = strata("tune", "--tokens", "8", "--fill", "0", ALONE="1")
        check("tune, GTX 1660 without a long prompt: all its tries run", r4.returncode == 0 and all(x in r4.stdout for x in
              ("without the newer Turing kernels", "draft checks unrolled", "window search (SELECT_SIMT=1)", "attention without MMA, FP32"))
              and "attention without MMA, fp16" not in r4.stdout, r4.stdout + r4.stderr)
        r5 = strata("tune", "--ctx", "65536", "--tokens", "8", ALONE="1")
        check("tune, 64K window: the long prompt is cut to fit it", r5.returncode == 0 and "behind 57344 tokens" in r5.stdout
              and not any("] the best so far" in x and "failed" in x for x in r5.stdout.splitlines()), r5.stdout + r5.stderr)
        tuned = lambda: open(d + "/strata/start-tuned.sh").read()
        tried = lambda r, n: any("] %d tokens of the window on the card" % n in x for x in r.stdout.splitlines())
        r6 = strata("tune", "--tokens", "8", "--fill", "30000", "--main", "1", "--helpers", "none", LITTLE="1")
        check("tune, 6 GB card alone: other parts of the window on it are tried, its 8192 stay where they are faster", r6.returncode == 0 and tried(r6, 16384) and tried(r6, 4096) and not tried(r6, 8192)
              and "--kv-resident" not in tuned() and "--main 1 --helpers none" in tuned(), tuned() + r6.stdout + r6.stderr)
        check("tune, 6 GB card alone: reading piece by piece is tried behind the long prompt, not kept without a gain", any("] long prompts piece by piece" in x for x in r6.stdout.splitlines())
              and "PREFILL_LAYER_MAJOR" not in tuned(), tuned() + r6.stdout)
        r9 = strata("tune", "--quick", "--tokens", "8", "--fill", "30000", "--main", "1", "--helpers", "none", WALK_SLOW="1")
        check("tune, 6 GB card alone: reading piece by piece is kept where it reads the long prompt faster", r9.returncode == 0 and "STRATA_PREFILL_LAYER_MAJOR=0" in tuned(), tuned() + r9.stdout + r9.stderr)
        strata("tune", "--quick", "--tokens", "8", "--fill", "0", "--main", "0", "--helpers", "none")
        check("tune: card 0 is a card, not \"off\"", "--main 0 --helpers none" in tuned(), tuned())
        r7 = strata("tune", "--tokens", "8", "--fill", "30000", BIG="1")
        check("tune, 12 GB card: no window under 16384 tries", r7.returncode == 0 and tried(r7, 16384) and not tried(r7, 8192) and not tried(r7, 4096),
              r7.stdout + r7.stderr)
        os.makedirs(d + "/strata/own/build")
        open(d + "/strata/own/build/strata", "w").close()
        _, a = config("--own")
        check("chats: an engine of \"strata build\" that does not know the options is started without them", not any(x.startswith(("--prompt-cache", "--conversation-cache-min")) for x in a), a)
        with open(d + "/strata/own/build/strata", "wb") as f:
            f.write(b"\x7fELF unknown argument\0--prompt-cache-spread\0--prompt-cache-tail\0--conversation-cache-min-tokens\0")
        _, a = config("--own")
        check("chats: one that knows them gets them", "--prompt-cache-spread" in a and "--prompt-cache-tail" in a and opt(a, "--conversation-cache-min-tokens") == "2048", a)
        r = strata("tune", "--own", "--tokens", "8", "--fill", "0", BIG="1")
        check("tune --own on an RTX 3060: keeps the fork kernels that are faster, only those", r.returncode == 0 and "--own" in tuned() and
              "STRATA_HC_Q8_UP32=1" in tuned() and "STRATA_I8_MMA=1" in tuned() and "STRATA_Q8_HOIST" not in tuned() and "table rows read together" in r.stdout,
              tuned() + r.stdout + r.stderr)
        with open(d + "/strata/start-tuned.sh", "w") as f:
            f.write('#!/usr/bin/env bash\n#\nexec bantam run --own --set STRATA_Q8_HOIST=1 "$@"\n')
        r = strata("check", BIG="1")
        check("check: a fork kernel is compared too", r.returncode == 0 and "same answers" in r.stdout and "nothing to check" not in r.stdout, r.stdout + r.stderr)
        quick = strata("tune", "--quick", "--tokens", "8", "--fill", "30000", ALONE="1")
        check("tune --quick: few tries, still the long prompt and the GTX 16 rows, says whether 30 / 300 are reached", quick.returncode == 0 and "[1/" in quick.stdout
              and "GTX 16: without the newer" in quick.stdout and "now behind a long prompt" in quick.stdout and "layers: fewer launches" not in quick.stdout
              and "goal    : 30 tok/s writing and 300 reading: reached" in quick.stdout and quick.stdout.count("\n[") < 20, quick.stdout + quick.stderr)
        without = strata("tune", "--tokens", "8", "--fill", "0", BIG="1")
        older = strata("tune", "--own", "--tokens", "8", "--fill", "0", ALONE="1")
        check("tune --own, GTX 1660: tries the fp16 attention of patch 07, offers only",
              older.returncode == 0 and "attention without MMA, fp16" in older.stdout and "PA_F16" not in tuned(), older.stdout + older.stderr)
        check("tune: no fork kernel without --own, none on a GTX 1660", without.returncode == 0 and older.returncode == 0 and
              "fork:" not in without.stdout + older.stdout, without.stdout + older.stdout + older.stderr)
        r8 = strata("tune", "--tokens", "8", "--fill", "30000", ALONE="1", TIGHT="1")
        check("tune: if the usual window on the card does not start, 4096 tokens are tried", r8.returncode == 0 and "again, 4096 tokens" in r8.stdout
              and "--kv-resident 8192" not in tuned() and "--kv-resident" in tuned(), tuned() + r8.stdout + r8.stderr)
        os.remove(d + "/strata/start-tuned.sh")
        r = strata("tune", "--prompt", "--tokens", "8", ALONE="1", SLOW_PROMPTS="--own")
        check("tune --prompt, GTX 1660: keeps what reads faster, not what writes slower, says when the goal is missed",
              r.returncode == 0 and all(x in tuned() for x in ("--own", "STRATA_BF16_F32=1", "--prefill 8192", "reads 302")) is True
              and "PROMPT_ATTN_OLD" not in tuned() and "BF16_TC" not in tuned() and "PREFILL_TIMING" not in tuned()
              and "] long prompts layer by layer" in r.stdout and "PREFILL_LAYER_MAJOR" not in tuned()
              and "writes slower" in r.stdout and "hc read: down+silu 4000, gdn 3250" in r.stdout and "goal    : reached" in r.stdout, tuned() + r.stdout + r.stderr)
        r = strata("tune", "--prompt", "--tokens", "8", "--goal", "210", ALONE="1", SLOW_PROMPTS="--own", STRATA_X="1")
        check("tune --prompt starts from start-tuned.sh and stops at the goal", r.returncode == 0 and "from    : the settings of start-tuned.sh" in r.stdout
              and "BF16 matrices" not in r.stdout and "--prefill 8192" in tuned(), tuned() + r.stdout + r.stderr)
        os.remove(d + "/strata/start-tuned.sh")
        os.rename(d + "/strata/own", d + "/strata/own-away")
        r = strata("tune", "--prompt", "--tokens", "8", ALONE="1", SLOW_PROMPTS="1")
        check("tune --prompt without our engine: says so, no try that needs it, the goal is missed honestly", r.returncode == 0 and "tries that need it are left out" in r.stdout
              and "through FP32" not in r.stdout and "STRATA_BF16_TC=1" in tuned() and "--own" not in tuned() and "NOT reached" in r.stdout, tuned() + r.stdout + r.stderr)
        os.rename(d + "/strata/own-away", d + "/strata/own")
        os.remove(d + "/strata/start-tuned.sh")
        r = strata("tune", "--prompt", "--tokens", "8", "--goal", "5000", ALONE="1", RTX20="1")
        offer = "--set STRATA_PREFILL_CPU_SHARE_MAX=6144 --set STRATA_PREFILL_CPU_SHARE_NT=32"
        check("tune --prompt, RTX 2060: tries the CPU share switches, offers them, never takes them", r.returncode == 0 and "RTX 20: more prompt experts" in r.stdout
              and "your choice" in r.stdout and offer in r.stdout and "CPU_SHARE" not in tuned(), tuned() + r.stdout + r.stderr)
        r = strata("tune", "--prompt", "--tokens", "8", "--goal", "5000", *offer.split(), ALONE="1", RTX20="1")
        check("tune --prompt: taken by hand, they stay and are not offered again", r.returncode == 0 and "CPU_SHARE_MAX=6144" in tuned()
              and "CPU_SHARE_NT=32" in tuned() and "RTX 20: more" not in r.stdout, tuned() + r.stdout + r.stderr)
        r = strata("check", ALONE="1", RTX20="1")
        check("check: says that it cannot compare the CPU share switches", r.returncode == 0 and "STRATA_PREFILL_CPU_SHARE_NT not compared" in r.stdout, r.stdout + r.stderr)
        os.remove(d + "/strata/start-tuned.sh")
        r = strata("tune", "--prompt", "--tokens", "8", ALONE="1")
        check("tune --prompt, GTX 1660: no RTX 20 try", r.returncode == 0 and "RTX 20:" not in r.stdout, r.stdout + r.stderr)
        r = strata("tune", "--tokens", "8", "--fill", "0", ALONE="1")
        check("tune: tries lookup windows of 16 tokens, offers them, never takes them", r.returncode == 0 and "drafts: copies of up to 16" in r.stdout
              and "strata tune -- --lookup-max-t 16" in r.stdout and "lookup-max-t" not in tuned(), tuned() + r.stdout + r.stderr)
        r = strata("tune", "--tokens", "8", "--fill", "0", "--", "--lookup-max-t", "16", ALONE="1")
        check("tune: a lookup window of your own stays and is not tried", r.returncode == 0 and "-- --lookup-max-t 16" in tuned()
              and "copies of up to" not in r.stdout, tuned() + r.stdout + r.stderr)
        r = strata("check", ALONE="1")
        check("check: says that it cannot compare a longer lookup window", r.returncode == 0 and "--lookup-max-t not compared" in r.stdout, r.stdout + r.stderr)
        os.remove(d + "/strata/start-tuned.sh")
        c, a = config("--prefill", "2048")
        check("--prefill replaces what the setup chose", opt(a, "--prefill") == "2048" and a.count("--prefill") == 1, a)
        c, _ = config("--prefill", "lots")
        check("refused: --prefill lots", isinstance(c, str) and "strata:" in c, c)
        strata("tune", "--tokens", "8", "--fill", "0", ALONE="1")  # back to what "check" below compares
        r = strata("check", ALONE="1")
        check("check: same answers", r.returncode == 0 and "same answers" in r.stdout, r.stdout + r.stderr)
        r = strata("check", ALONE="1", BREAK="1")
        check("check: other answers are found", r.returncode == 1 and "DIFFERENT" in r.stdout, r.stdout + r.stderr)
        mine = ["--kv", "int8", "--", "--lookup-max-t", "16"]
        sys.path.insert(0, ROOT + "/scripts")
        import script_folders  # noqa: F401
        import strata_tune
        check("without --lossy, a marked engine option behind -- is left out too", strata_tune.left_out(mine, ["--lookup-max-t 16"]) == ["--kv", "int8", "--"]
              and strata_tune.differing({"args": {}, "set": {}, "extra": mine[3:]}) == ["--lookup-max-t 16"], strata_tune.left_out(mine, ["--lookup-max-t 16"]))
        r = strata("tune", "--lossy", "--tokens", "8", "--fill", "30000", ALONE="1")
        check("tune --lossy: also takes what changes answers, and the start file says which", r.returncode == 0 and "STRATA_SELECT_SIMT=1" in tuned() and "--kv q4_0" in tuned()
              and "BUN_ENGINE_LOSSY=" in tuned() and "(answers can differ: " in tuned() and "answers : can differ" in r.stdout, tuned() + r.stdout + r.stderr)
        r = strata("tune", "--tokens", "8", "--fill", "30000", ALONE="1")
        check("a tuning without --lossy takes none of them over", r.returncode == 0 and "SELECT_SIMT" not in tuned() and "q4_0" not in tuned() and "LOSSY" not in tuned()
              and "can differ" not in r.stdout, tuned() + r.stdout + r.stderr)
    print("[%s] strata" % ("PASS" if ok else "FAIL"))
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
