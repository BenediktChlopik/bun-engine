"""bin/bun-engine strata lookup      drafts from text outside the request, after AgSpec (arXiv 2610.01108), inside Strata (docs/lookup.md)

The engine for "run --lookup" is that of "bin/bun-engine strata build" (patches/strata/04-draft-store); "lookup build" is the same.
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
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import strata as S
from strata import die, say

HOME = S.STATE + "/lookup"  # the replay: its build and its input
REPLAY = HOME + "/build-replay"
BUILD = S.STATE + "/own/build"  # one engine of the patched source, beside the installed one
ENGINE = BUILD + "/strata"
GEOMETRY = "q4_lite"  # the model shape of Qwen4-35B-A3B in Strata
MARK = b"STRATA_STORE_TOKENIZER"  # only a binary with the store holds this text


# ---- the engine

def compile_engine(folder, target, defines):
    if not shutil.which("cmake"):
        die("cmake is missing")
    first = not os.path.exists(folder + "/CMakeCache.txt")
    if not first and ("CMAKE_HOME_DIRECTORY:INTERNAL=%s/engine\n" % os.path.realpath(S.SRC)) not in open(folder + "/CMakeCache.txt").read():
        shutil.rmtree(folder)  # configured for another source folder (an older bun-engine built from a copy of its own)
        first = True
    ninja = ["-G", "Ninja"] if first and shutil.which("ninja") else []
    subprocess.run(["cmake", "-S", S.SRC + "/engine", "-B", folder, "-DCMAKE_BUILD_TYPE=Release", *ninja, *defines], check=True)
    subprocess.run(["cmake", "--build", folder, "--target", target, "-j", str(max(2, (os.cpu_count() or 4) // 2))], check=True)


def card_archs():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        die("nvidia-smi finds no card")
    archs = sorted({int(x.strip().replace(".", "")) for x in r.stdout.split() if x.strip().replace(".", "").isdigit()})
    return [a for a in archs if a >= 75] or die("no card from the RTX 20 / GTX 16 generation on")


TU11X = ("MX450", "MX550", "T400", "T500", "T550", "T600", "T1000", "T1200", "T2000", "30HX")  # RustingStrata's list


def tu11x_mma():
    """patch 08: ON where every Turing card lacks tensor cores (GTX 16); STRATA_TU11X_MMA=1 / 0 decides instead"""
    said = os.environ.get("STRATA_TU11X_MMA")
    if said in ("0", "1"):
        return said == "1"
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap,name", "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        return False
    turing = [name for cap, _, name in (line.partition(",") for line in r.stdout.splitlines()) if cap.strip() == "7.5"]
    return bool(turing) and all("GTX 16" in n or any(w in TU11X for w in n.split()) for n in turing)


def build(argv):
    """"strata build": the engine of the patched source for the cards of this PC"""
    nvcc = shutil.which("nvcc") or die("strata build compiles the engine: install the CUDA toolkit (nvcc) first")
    archs = card_archs()
    S.fetch()
    old = " release 12." in subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    defines = ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_Q6K_EXPERTS=ON", "-DSTRATA_GEOMETRY=" + GEOMETRY,
               "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(map(str, archs))]
    # Strata's own name, so it stays: a switch that its setup sets for every CUDA 12 toolkit. It allows older cards and extra kernels, but it does not
    # choose the architecture. That is CMAKE_CUDA_ARCHITECTURES above: a GTX 16 or RTX 20 gets sm_75 code (issue #32)
    defines += ["-DSTRATA_EXPERIMENTAL_SM60=ON"] if old else []
    tu11x = tu11x_mma()
    say("GTX 16  : prompt reading %s" % ("without the tensor-core instructions (patch 08)" if tu11x else "as Strata has it (patch 08 off)"))
    defines += ["-DSTRATA_TU11X_MMA=" + ("ON" if tu11x else "OFF")]  # always said: the CMake cache keeps the last value
    compile_engine(BUILD, "strata", defines + [x for x in argv if x != "--"])
    named = subprocess.run([ENGINE, "--geometry"], capture_output=True, text=True).stdout.strip()
    if named != GEOMETRY:
        die("%s says --geometry %r, not %s" % (ENGINE, named, GEOMETRY))
    if MARK not in open(ENGINE, "rb").read():
        die("%s is built without the draft store" % ENGINE)
    say("built   : %s\nnow     : bin/bun-engine strata run --own                    (which fork kernels are faster here: strata tune --own)\n"
        "          bin/bun-engine strata run --lookup /your/project   (drafts from your files)" % ENGINE)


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
    S.fetch()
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
