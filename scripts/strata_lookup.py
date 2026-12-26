"""scripts/bantam.sh strata lookup   drafts from text outside the request, after AgSpec (arXiv 2610.01108), inside Strata (docs/lookup.md)

lookup build [-- cmake options]   compile the engine with the draft store (patches/strata) beside the installed one; needs the CUDA toolkit
lookup replay SESSION...          recorded sessions: tokens per step with and without the store. CPU only, no model
        --lookup DIR[:DIR]        project folders to draft from      --lookup-text FILE[:FILE]   e.g. logs of earlier runs
        --tokenizer DIR           the model's (taken from "strata setup" if done)                 --drafts N   per step (7)

SESSION: JSON lines of Claude Code's transcript or of chat messages, or a JSON file with "messages".
"""
import argparse
import glob
import json
import os
import shutil
import subprocess

import strata as S
from strata import die, say

PATCHES = S.ROOT + "/patches/strata"
FORKS = S.ROOT + "/patches/strata-forks"  # kernels out of Strata forks, all off unless named
HOME = S.STATE + "/lookup"  # our own patched copy of Strata's source: the installed engine stays as it is
TREE, BUILD, REPLAY = HOME + "/src", HOME + "/build", HOME + "/build-replay"
ENGINE = BUILD + "/strata"
GEOMETRY = "q4_lite"  # the model shape of Qwen4-35B-A3B in Strata
MARK = b"STRATA_STORE_TOKENIZER"  # only a binary with the store holds this text


# ---- the engine

def tree(where=TREE, patches=PATCHES):
    """the pinned Strata, with the patches of that folder (None: unchanged), in a copy of our own"""
    S.fetch()
    run = lambda *x: subprocess.run(["git", *x], check=True)
    # without its own .git, git would act on the repository around it: this one
    if not os.path.exists(where + "/.git") or subprocess.run(["git", "-C", where, "rev-parse"], capture_output=True).returncode:
        shutil.rmtree(where, ignore_errors=True)
        os.makedirs(os.path.dirname(where), exist_ok=True)
        run("-C", S.SRC, "worktree", "prune")
        run("-C", S.SRC, "worktree", "add", "-q", "--detach", where, S.PIN)
    run("-C", where, "checkout", "-q", "--force", "--detach", S.PIN)  # drops the patches of the last build
    run("-C", where, "clean", "-qfd", "engine")
    for p in sorted(glob.glob(patches + "/*.patch")) if patches else []:
        run("-C", where, "apply", p)


def compile_engine(folder, target, defines, source=TREE):
    if not shutil.which("cmake"):
        die("cmake is missing")
    first = not os.path.exists(folder + "/CMakeCache.txt")
    ninja = ["-G", "Ninja"] if first and shutil.which("ninja") else []
    subprocess.run(["cmake", "-S", source + "/engine", "-B", folder, "-DCMAKE_BUILD_TYPE=Release", *ninja, *defines], check=True)
    subprocess.run(["cmake", "--build", folder, "--target", target, "-j", str(max(2, (os.cpu_count() or 4) // 2))], check=True)


def card_archs():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        die("nvidia-smi finds no card")
    archs = sorted({int(x.strip().replace(".", "")) for x in r.stdout.split() if x.strip().replace(".", "").isdigit()})
    return [a for a in archs if a >= 75] or die("no card from the RTX 20 / GTX 16 generation on")


def cuda_build(argv, command, patches, source, folder):
    """compile the engine for the cards of this PC; returns the program"""
    nvcc = shutil.which("nvcc") or die("%s compiles the engine: install the CUDA toolkit (nvcc) first" % command)
    archs = card_archs()
    tree(source, patches)
    old = " release 12." in subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    defines = ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_Q6K_EXPERTS=ON", "-DSTRATA_GEOMETRY=" + GEOMETRY,
               "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(map(str, archs))]
    defines += ["-DSTRATA_EXPERIMENTAL_SM60=ON"] if old else []  # as Strata's own setup does for a CUDA 12 toolkit
    compile_engine(folder, "strata", defines + [x for x in argv if x != "--"], source)
    engine = folder + "/strata"
    named = subprocess.run([engine, "--geometry"], capture_output=True, text=True).stdout.strip()
    if named != GEOMETRY:
        die("%s says --geometry %r, not %s" % (engine, named, GEOMETRY))
    return engine


def build(argv):
    engine = cuda_build(argv, "lookup build", PATCHES, TREE, BUILD)
    if MARK not in open(engine, "rb").read():
        die("%s is built without the draft store" % engine)
    say("built   : %s\nnow     : scripts/bantam.sh strata run --lookup /your/project" % engine)


def build_own(argv):
    """"strata build": the pinned source with the fork kernels of patches/strata-forks, beside the installed engine"""
    engine = cuda_build(argv, "strata build", FORKS, S.STATE + "/own/src", S.STATE + "/own/build")
    say("built   : %s\nnow     : scripts/bantam.sh strata run --own     (which fork kernels are faster here: scripts/bantam.sh strata tune --own)" % engine)


# ---- settings of a run

def paths(text, kind):
    """the absolute paths of "A:B", all of which must be there"""
    found = [os.path.abspath(os.path.expanduser(p)) for p in (text or "").split(os.pathsep) if p]
    for p in found:
        if not kind(p):
            die("--lookup: %s is not there" % p)
    return found


def store_env(a, tokenizer):
    dirs, texts = paths(a.lookup, os.path.isdir), paths(a.lookup_text, os.path.isfile)
    env = {"STRATA_STORE": "1"}
    if dirs or texts:
        if not tokenizer:
            die("the model's tokenizer is unknown, so files cannot be read")
        env["STRATA_STORE_TOKENIZER"] = tokenizer
    if dirs:
        env["STRATA_STORE_WORKSPACE"] = os.pathsep.join(dirs)
    if texts:
        env["STRATA_STORE_REFERENCE"] = os.pathsep.join(texts)
    return env


def configure(cfg, a):
    """the run config of "run --lookup...": our engine instead of the installed one, and the store's settings"""
    if not os.path.isfile(ENGINE) and not a.dry_run:
        die("--lookup needs the engine with the draft store: scripts/bantam.sh strata lookup build")
    cfg["exe"] = ENGINE
    return store_env(a, cfg.get("tokenizer"))


# ---- replay

def call(name, arguments):
    """a tool call as Qwen's chat template writes it"""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError:
            arguments = {"arguments": arguments}
    values = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) for k, v in (arguments or {}).items())
    return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (name, values)


def texts(m):
    """the text pieces of one message"""
    content = m.get("content")
    out = ["<think>\n%s\n</think>" % m["reasoning_content"]] if m.get("reasoning_content") else []
    for b in [{"type": "text", "text": content}] if isinstance(content, str) else content or []:
        kind = b.get("type")
        if kind == "text" and b.get("text"):
            out.append(b["text"])
        elif kind == "thinking" and b.get("thinking"):
            out.append("<think>\n%s\n</think>" % b["thinking"])
        elif kind == "tool_use":
            out.append(call(b.get("name"), b.get("input")))
        elif kind == "tool_result":
            inner = b.get("content")
            if isinstance(inner, list):
                inner = "\n".join(x.get("text", "") for x in inner if isinstance(x, dict))
            out.append("<tool_response>\n%s\n</tool_response>" % (inner or ""))
    for c in m.get("tool_calls") or []:
        f = c.get("function") or {}
        out.append(call(f.get("name"), f.get("arguments")))
    return out


def messages(path):
    """[(role, text)] of a recorded session"""
    text = open(path, encoding="utf-8", errors="replace").read()
    try:
        data = json.loads(text)
    except ValueError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("messages", [data])
    out, last = [], None
    for e in data:
        if not isinstance(e, dict) or e.get("isSidechain"):
            continue
        m = e["message"] if isinstance(e.get("message"), dict) else e
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        piece = "\n".join(texts(m))
        if role == "tool":
            role, piece = "user", "<tool_response>\n%s\n</tool_response>" % piece
        if not piece:
            continue
        if role == "assistant" and m.get("id") and m.get("id") == last:  # Claude Code writes one line per block of a reply
            out[-1] = (role, out[-1][1] + "\n" + piece)
        else:
            out.append((role, piece))
        last = m.get("id") if role == "assistant" else None
    return out


def requests(found):
    """[(new conversation?, prompt text since the last reply, reply)] as Qwen's chat template writes it, without the tools' declarations"""
    out, new, since = [], 1, ""
    for role, text in found:
        if role == "assistant":
            out.append((new, since + "<|im_start|>assistant\n", text + "<|im_end|>\n"))
            new, since = 0, ""
        else:
            since += "<|im_start|>%s\n%s<|im_end|>\n" % (role, text)
    return out


def tokenizer_of_setup():
    for path in sorted(glob.glob(S.SRC + "/terminal/strata-*.json")):
        found = json.load(open(path)).get("tokenizer")
        if found and os.path.isdir(found):
            return found
    return None


def replay(argv):
    ap = argparse.ArgumentParser(prog="strata lookup replay", allow_abbrev=False)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--lookup", default="")
    ap.add_argument("--lookup-text", default="")
    ap.add_argument("--tokenizer")
    ap.add_argument("--drafts", type=int, default=7)
    a = ap.parse_args(argv)
    tokenizer = a.tokenizer or tokenizer_of_setup() or die("no tokenizer: run \"strata setup\" first, or give --tokenizer DIR (vocab.json, merges.txt)")
    env = store_env(a, os.path.abspath(tokenizer))
    found = [r for s in a.sessions for r in requests(messages(s))]
    if not found:
        die("no reply of an assistant in " + ", ".join(a.sessions))
    tree()
    compile_engine(REPLAY, "draft_store_test", ["-DSTRATA_ENABLE_CUDA=OFF", "-DSTRATA_BUILD_TESTS=ON"])
    with open(HOME + "/replay.bin", "wb") as f:
        for new, prompt, reply in found:
            p, r = prompt.encode("utf-8", "replace"), reply.encode("utf-8", "replace")
            f.write(b"%d %d %d\n" % (new, len(p), len(r)) + p + r)
    plain = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_STORE")}
    got = []
    for more in ({}, env):
        cmd = [REPLAY + "/draft_store_test", "--replay", HOME + "/replay.bin", os.path.abspath(tokenizer), str(a.drafts)]
        r = subprocess.run(cmd, env=dict(plain, **more), capture_output=True, text=True)
        if r.returncode:
            die("the replay failed: " + (r.stderr or r.stdout)[-2000:])
        got.append({k: int(v) for k, v in (x.split("=") for x in r.stdout.split())})
    say("replay  : %d replies, %d tokens, up to %d drafts a step; lookups only, without the draft model" % (got[0]["requests"], got[0]["tokens"], a.drafts))
    say("%-24s %8s %12s %14s %18s" % ("", "steps", "tokens/step", "with a draft", "drafts accepted"))
    for name, g in zip(("Strata's own lookup", "with the draft store"), got):
        say("%-24s %8d %12.2f %13.0f%% %17.0f%%" % (name, g["steps"], g["tokens"] / g["steps"], 100 * g["windows"] / g["steps"], 100 * g["accepted"] / max(1, g["drafted"])))
    say("steps saved by the store: %.1f %%" % (100 * (1 - got[1]["steps"] / got[0]["steps"])))


def main(argv):
    what, rest = (argv[:1] or [""])[0], argv[1:]
    if what == "build":
        build(rest)
    elif what == "replay":
        replay(rest)
    else:
        raise SystemExit(__doc__)
