#!/usr/bin/env python3
"""scripts/bantam.sh build-glimmer15 | muse --glimmer15   Muse Glimmer 1.5 30B on the engine of a Strata fork, on one RTX 30 card

  build-glimmer15             fetch the pinned source and compile it (runs/glimmer15). CUDA 13: once inside nix-shell shell-glimmer.nix;
                              the server afterwards also starts from the usual shell
  download muse-glimmer15     the GSQ-RCO IQ3_XXS file (12.6 GB, the one of muse-fast) and the official tokenizer
  muse --glimmer15            server on http://127.0.0.1:8080/v1
      --ctx N                 window in tokens (262144)        --port N        (8080; address: Q4_HOST)
      --vram-budget 12G       what the server may take on the card              --max-tokens N   per answer (2048)
      --dry-run               only show the command

The engine is engine/src/glimmer15 of github.com/alesha-pro/strata, branch muse-glimmer15-sm86: its own kernels for compute capability
8.6, the generation of the RTX 3060. It is fetched, not copied into this repository; its licence comes with it. It does not take the other
options of "muse" (FPGA boards, several users, drafting from text), it has no key of its own, and here it runs without its draft model.
Its author measured it on an RTX 3090. On the cards of this project it has not run yet.
"""
import os
import shlex
import shutil
import subprocess
import sys
import threading

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = os.environ.get("GLIMMER15_URL") or "https://github.com/alesha-pro/strata"
PIN = "bf172658fe448c9697a03ee63ec41270eeee2924"
STATE = os.environ.get("GLIMMER15_DIR") or ROOT + "/runs/glimmer15"
SRC, RUNNER = STATE + "/src", STATE + "/build/glimmer_runner"
PYTHON = STATE + "/build/python"  # the Python of the build shell: it has the two packages the server needs
DRIVER = "/run/opengl-driver/lib"  # NixOS
CODE = "engine/src/glimmer15"
MODELS = ROOT + "/models/muse-glimmer-1.5"
MODEL = MODELS + "/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")  # in MODELS/packed-int4, where the engine looks
NEEDS = 11000  # MiB: its author's run took 11,760 MiB with a window of 256K


def say(*a):
    print(*a, flush=True)


def die(text):
    raise SystemExit("glimmer15: " + text)


def build(argv):
    nvcc = shutil.which("nvcc")
    if not nvcc or " release 13." not in subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout:
        die("this engine needs the CUDA 13 toolkit: run it inside \"nix-shell shell-glimmer.nix\"")
    git = lambda *x: subprocess.run(["git", "-C", SRC, *x], check=True)
    if not os.path.isdir(SRC + "/.git"):
        os.makedirs(SRC, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", URL)
    git("sparse-checkout", "set", CODE, "engine/include")
    if subprocess.run(["git", "-C", SRC, "cat-file", "-e", PIN], capture_output=True).returncode:
        say("fetching the engine's source %s" % PIN[:10])
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", PIN)
    git("checkout", "-q", "--force", "--detach", PIN)
    ninja = ["-G", "Ninja"] if shutil.which("ninja") and not os.path.exists(STATE + "/build/CMakeCache.txt") else []
    subprocess.run(["cmake", "-S", SRC + "/" + CODE, "-B", STATE + "/build", "-DCMAKE_BUILD_TYPE=Release", "-DNVCC=" + nvcc, "-DGLIMMER_GGUF=ON",
                    *ninja, *[x for x in argv if x != "--"]], check=True)
    subprocess.run(["cmake", "--build", STATE + "/build", "--target", "runner", "-j", str(max(2, (os.cpu_count() or 4) // 2))], check=True)
    if subprocess.run([sys.executable, "-c", "import jinja2, tokenizers"], capture_output=True).returncode == 0:
        with open(PYTHON, "w") as f:
            f.write(sys.executable)
    say("built   : %s\nnow     : scripts/bantam.sh download muse-glimmer15, then bin/bun-engine start muse --glimmer15" % RUNNER)


def options(argv):
    a = {"ctx": "262144", "port": "8080", "vram-budget": "12G", "max-tokens": "2048", "dry-run": False}
    words = list(argv)
    while words:
        word = words.pop(0)
        key, eq, value = word[2:].partition("=")
        if not word.startswith("--") or key not in a:
            die("%s: this engine takes --ctx, --port, --vram-budget, --max-tokens and --dry-run only" % word)
        if key == "dry-run":
            a[key] = True
            continue
        value = value if eq else (words.pop(0) if words else die("%s wants a value" % word))
        if key != "vram-budget" and not value.isdigit():
            die("%s wants a number" % word)
        a[key] = value
    if not 32 <= int(a["ctx"]) <= 262144:
        die("--ctx: 32 to 262144, the most this engine takes")
    return a


def card():
    """the RTX 30 card to use, as nvidia-smi counts; CUDA_VISIBLE_DEVICES (the pool sets it) narrows the choice"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,compute_cap,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    except OSError:
        die("nvidia-smi finds no card")
    cards = [[x.strip() for x in line.split(",")] for line in r.stdout.splitlines() if line.count(",") == 2]
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allowed is not None:
        cards = [c for c in cards if c[0] in allowed.replace(" ", "").split(",")]
    fit = [c for c in cards if c[1] == "8.6" and int(c[2]) >= NEEDS]
    if not fit:
        die("no RTX 30 card with 12 GB%s: this engine runs on nothing else" % (" among the cards %s" % allowed if allowed is not None else ""))
    return fit[0][0]


def run(argv):
    a = options(argv)
    model = os.environ.get("MUSE_MODEL") or MODEL
    host = os.environ.get("Q4_HOST") or "127.0.0.1"
    missing = [p for p in [model] + [MODELS + "/packed-int4/" + f for f in TOKENIZER] if not os.path.isfile(p)]
    if missing:
        die("not there: %s (scripts/bantam.sh download muse-glimmer15)" % ", ".join(missing))
    if not os.path.isfile(RUNNER):
        die("the engine is not built: scripts/bantam.sh build-glimmer15")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=card())
    if os.path.isdir(DRIVER):  # this engine is built with newer libraries than the usual shell has on its search path
        env["LD_LIBRARY_PATH"] = DRIVER
    python = sys.executable
    if os.path.isfile(PYTHON):
        with open(PYTHON) as f:
            built = f.read().strip()
        python = built if os.path.isfile(built) else python
    cmd = [python, os.path.abspath(__file__), "serve", "serve", "--model-dir", MODELS, "--runner", RUNNER, "--gguf", model, "--no-draft",
           "--capacity", a["ctx"], "--max-tokens", a["max-tokens"], "--vram-budget", a["vram-budget"], "--host", host, "--port", a["port"]]
    say("engine  : glimmer15 %s on card %s, window %s tokens" % (PIN[:10], env["CUDA_VISIBLE_DEVICES"], a["ctx"]))
    # the engine copies finished parts of the prompt into RAM to reuse them; about 20 KiB a token with its 8-bit cache, beside 2.7 GB of embeddings
    say("RAM     : up to about %.0f GB for this window" % (int(a["ctx"]) * 20904 / 1e9 + 2.7))
    if host != "127.0.0.1":
        say("warning : this server asks for no key; everyone who reaches %s can use it" % host)
    if a["dry-run"]:
        say("command : CUDA_VISIBLE_DEVICES=%s %s" % (env["CUDA_VISIBLE_DEVICES"], shlex.join(cmd)))
        return
    if subprocess.run([python, "-c", "import jinja2, tokenizers"], env=env, capture_output=True).returncode:
        die("Python misses jinja2 or tokenizers: run scripts/bantam.sh build-glimmer15 again inside \"nix-shell shell-glimmer.nix\"")
    os.execve(python, cmd, env)


def serve(argv):
    """the engine's own HTTP server, with two changes: any model name is answered (the pool asks as "muse"), and /health answers while it computes"""
    from http.server import ThreadingHTTPServer
    sys.path.insert(0, SRC + "/" + CODE)
    import glimmer_serve
    one, plain = threading.Lock(), glimmer_serve.Runner.complete

    def complete(self, request, send=None):
        if isinstance(request, dict):
            request = {k: v for k, v in request.items() if k != "model"}
        with one:  # the engine computes one request at a time
            return plain(self, request, send)

    glimmer_serve.Runner.complete = complete
    glimmer_serve.HTTPServer = ThreadingHTTPServer
    sys.argv = [SRC + "/" + CODE + "/glimmer_serve.py", *argv]
    try:
        glimmer_serve.main()
    except KeyboardInterrupt:
        pass


def main(argv):
    commands = {"build": build, "run": run, "serve": serve}
    if not argv or argv[0] not in commands:
        raise SystemExit(__doc__)
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
