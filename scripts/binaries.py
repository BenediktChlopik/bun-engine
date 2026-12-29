#!/usr/bin/env python3
"""bin/bun-engine pool build [[USER@]PC[:DIR]...] [--llama] [--pull] [--forget]     one PC compiles an engine, all PCs of the pool get it

Compiles RustingStrata here once, for every CPU with AVX2, and copies it through SSH to the PCs that do not have this version. If one of the PCs
has it already, it comes from there and nothing is compiled. The PCs are remembered: afterwards "pool build" alone is enough.

  PC          me@laptop, or me@laptop:DIR if the repository is not in ~/bun-engine there. "ssh me@laptop true" has to work without a question
  --llama     llama.cpp instead (without the plugin for the FPGA boards, which each PC builds itself)
  --pull      "git pull" on the other PCs first
  --forget    the PCs named are no longer part of it; without names: all

A PC takes a build only if it is made of the same source as its own repository asks for (commit of the engine and our patches), if its CPU knows
all instructions in it, and if the program starts there. Otherwise it keeps what it has, and the command says why.

Used through SSH on the other PC:  binaries.py here ENGINE | give ENGINE | take ENGINE
"""
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engines  # noqa: E402

ROOT = engines.ROOT
PCS = os.environ.get("POOL_PCS") or ROOT + "/runs/pool-pcs.json"  # ["me@laptop", ...]
NOTE = "bun-engine-build.json"  # beside the program: what it was made of
START = b"bun-engine: the files follow\n"  # nix-shell may print something before
# source: the folder in third_party/ and patches/. whole: everything in the folder belongs to the build. shell: for NixOS
ENGINES = {
    "rusting": {"source": "rustingstrata", "folder": (os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting") + "/target/release", "program": "rustingstrata",
                "whole": False, "shell": "shell-rusting.nix", "build": ["rusting", "build"], "own": ("RUSTING_BIN", "RUSTING_SRC")},
    "llama.cpp": {"source": "llama.cpp", "folder": ROOT + "/runs/llama.cpp/build/bin", "program": "llama-server",
                  "whole": True, "shell": "shell.nix", "build": ["build"], "own": ("Q4_BIN",)},
}
# x86-64-v3, as Linux names it in /proc/cpuinfo: every Intel from Haswell (2013), every AMD Ryzen. Both engines choose AVX-512 kernels while they run
ANY_CPU = ("abm", "avx", "avx2", "bmi1", "bmi2", "cx16", "f16c", "fma", "movbe", "popcnt", "sse4_1", "sse4_2", "ssse3", "xsave")
ANY_CPU_RUST = "-C target-cpu=x86-64-v3"
ANY_CPU_CMAKE = ["-DGGML_NATIVE=OFF", "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON"]  # the second: the libraries are found in any folder
# what a compiler may use beyond that if it compiles for the CPU of its own PC
MORE_CPU = ("adx", "aes", "clflushopt", "clwb", "clzero", "fma4", "fsgsbase", "gfni", "lwp", "movdir64b", "movdiri", "mwaitx", "pclmulqdq", "pku", "rdpid", "rdrand",
            "rdseed", "serialize", "sha_ni", "sse4a", "tbm", "vaes", "vpclmulqdq", "waitpkg", "wbnoinvd", "xop", "xsavec", "xsaveopt", "xsaves")


def die(text):
    raise SystemExit("pool build: " + text)


def say(text):
    print(text, flush=True)


# ---- one build on this PC

def cpu():
    """the instructions of this CPU that matter here"""
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((line.split(":", 1)[1].split() for line in f if line.startswith("flags")), [])
    except OSError:
        flags = []
    return sorted(x for x in flags if x in ANY_CPU + MORE_CPU or x.startswith(("avx512", "avx_", "avx10", "amx")))


def wanted(name):
    """what this repository asks for: changes with the recorded commit and with every patch, also with unsaved edits once they are saved"""
    source = ENGINES[name]["source"]
    return hashlib.sha256(("%s %s" % (engines.pin(source), engines.digest(source))).encode()).hexdigest()


def program(name):
    return ENGINES[name]["folder"] + "/" + ENGINES[name]["program"]


def sha(path):
    total = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            total.update(part)
    return total.hexdigest()


def read_note(name, folder=None):
    """the note of the build in that folder; None without one, or if the program is another one than the note is about"""
    folder = folder or ENGINES[name]["folder"]
    try:
        with open(folder + "/" + NOTE) as f:
            note = json.load(f)
        return note if note["engine"] == name and note["sha"] == sha(folder + "/" + ENGINES[name]["program"]) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def drop_note(name):
    """before compiling: a build that fails half-way must not count as finished"""
    try:
        os.remove(ENGINES[name]["folder"] + "/" + NOTE)
    except FileNotFoundError:
        pass


def write_note(name, any_cpu):
    note = {"engine": name, "key": wanted(name), "arch": platform.machine(), "cpu": sorted(ANY_CPU) if any_cpu else cpu(), "any": bool(any_cpu),
            "by": platform.node(), "sha": sha(program(name))}
    with open(ENGINES[name]["folder"] + "/" + NOTE, "w") as f:
        json.dump(note, f)


def state(name):
    """what this PC has and wants, for the PC that asks"""
    return {"engine": name, "want": wanted(name), "note": read_note(name), "arch": platform.machine(), "cpu": cpu(),
            "own": [x for x in ENGINES[name]["own"] if os.environ.get(x)]}


def why_not(note, there):
    """why that build cannot run on the PC with this state; "" if it can"""
    if note["arch"] != there["arch"]:
        return "it is made for %s, that PC is %s" % (note["arch"], there["arch"])
    missing = sorted(set(note["cpu"]) - set(there["cpu"]))
    return "its CPU does not know %s" % ", ".join(missing) if missing else ""


def current(s):
    """is the build of this state of the version it wants, and does it fit its CPU?"""
    return bool(s["note"]) and s["note"]["key"] == s["want"] and not why_not(s["note"], s)


def movable(s):
    """llama.cpp finds its libraries in another place only if it was compiled for that"""
    return bool(s["note"]) and s["note"]["key"] == s["want"] and (s["note"]["any"] or not ENGINES[s["engine"]]["whole"])


def received(name):
    """for "build": the note of a build of this version that came from another PC, else None"""
    s = state(name)
    return s["note"] if not s["own"] and current(s) and s["note"].get("taken") else None


# ---- the way through SSH

def split(pc):
    """me@laptop[:DIR] -> (me@laptop, DIR)"""
    host, _, repo = pc.partition(":")
    if not host or host.startswith("-"):
        die("a PC looks like me@laptop or me@laptop:DIR, not %s" % pc)
    return host, repo or "bun-engine"


def ssh(pc, name, line):
    """the command that runs LINE in the repository of that PC, inside nix-shell on NixOS"""
    host, repo = split(pc)
    script = "cd %s && if [ -e /etc/NIXOS ] && [ -z \"$IN_NIX_SHELL\" ]; then exec nix-shell %s --run %s; else %s; fi" % (
        shlex.quote(repo), ENGINES[name]["shell"], shlex.quote(line), line)
    return ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", host, script]


def asked(pc, name):
    """state() of another PC; None if it does not answer like one"""
    try:
        r = subprocess.run(ssh(pc, name, "python3 scripts/binaries.py here " + name), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired):  # an hour: NixOS may first download the tools
        return None
    return answer(r.stdout)


def answer(text):
    """the state in what "here" printed"""
    for line in text.splitlines():
        if line.startswith("build={"):
            try:
                return json.loads(line[len("build="):])
            except ValueError:
                return None
    return None


def pack(name, stream):
    """the build as a tar stream, the note at the end: without it the rest is not complete"""
    e = ENGINES[name]
    files = sorted(x for x in os.listdir(e["folder"]) if x != NOTE and (os.path.isfile(e["folder"] + "/" + x) or os.path.islink(e["folder"] + "/" + x))) \
        if e["whole"] else [e["program"]]
    with tarfile.open(fileobj=stream, mode="w|gz", compresslevel=1) as t:
        for x in files + [NOTE]:
            t.add(e["folder"] + "/" + x, arcname=x, recursive=False)


def unpack(stream, folder):
    with tarfile.open(fileobj=stream, mode="r|gz") as t:
        for m in t:
            if any("/" in x or x in ("", ".", "..") for x in [m.name] + ([m.linkname] if m.issym() else [])) or not (m.isreg() or m.issym()):
                die("refused: %s is not a plain file of a build" % m.name)
            target = folder + "/" + m.name
            if m.issym():
                os.symlink(m.linkname, target)
                continue
            with open(target, "wb") as f:
                shutil.copyfileobj(t.extractfile(m), f)
            os.chmod(target, 0o755 if m.mode & 0o100 else 0o644)


def starts(path):
    """"" if the program runs on this PC, else why not"""
    try:
        r = subprocess.run([path, "--version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=120)
    except FileNotFoundError:
        return "it was compiled on another kind of Linux (NixOS and others cannot swap programs)"
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    if r.returncode == 0:
        return ""
    if r.returncode == -signal.SIGILL:
        return "this CPU does not know an instruction in it"
    return (r.stdout.strip().splitlines() or ["it ended with status %d" % r.returncode])[-1]


def take(name, stream):
    """put the build from the stream in place of the one here. Until it has shown that it starts, the old one stays"""
    e, new = ENGINES[name], ENGINES[name]["folder"] + ".new"
    shutil.rmtree(new, ignore_errors=True)
    os.makedirs(new)
    try:
        try:
            unpack(stream, new)
        except (tarfile.TarError, EOFError, zlib.error, OSError) as error:
            die("the transfer broke off (%s)" % error)
        note = read_note(name, new) or die("the transfer is not complete")
        if note["key"] != wanted(name):
            die("that is another version of %s than this repository asks for: git pull on both PCs" % name)
        why = why_not(note, state(name)) or starts(new + "/" + e["program"])
        if why:
            die("the build of %s does not run on %s: %s. Compile it there: bin/bun-engine %s --again" % (note["by"], platform.node(), why, " ".join(e["build"])))
        note["taken"] = True
        with open(new + "/" + NOTE, "w") as f:
            json.dump(note, f)
        if e["whole"]:  # a running server keeps the files it has open
            old = e["folder"] + ".old"
            shutil.rmtree(old, ignore_errors=True)
            if os.path.exists(e["folder"]):
                os.rename(e["folder"], old)
            os.rename(new, e["folder"])
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.makedirs(e["folder"], exist_ok=True)
            drop_note(name)
            for x in (e["program"], NOTE):
                os.replace(new + "/" + x, e["folder"] + "/" + x)
    finally:
        shutil.rmtree(new, ignore_errors=True)


def send(pc, name):
    """the build of this PC to another one; true if it took it"""
    p = subprocess.Popen(ssh(pc, name, "python3 scripts/binaries.py take " + name), stdin=subprocess.PIPE)
    for step in (lambda: pack(name, p.stdin), p.stdin.close):
        try:
            step()
        except BrokenPipeError:  # it refused: its message is on the screen
            pass
    return p.wait() == 0


def fetch(pc, name):
    """the build of another PC to this one"""
    p = subprocess.Popen(ssh(pc, name, "python3 scripts/binaries.py give " + name), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    try:
        for line in p.stdout:
            if line == START:
                take(name, p.stdout)
                return
        die("%s did not send its build" % pc)
    finally:
        p.stdout.close()
        p.wait()


# ---- the commands

def two(pc, theirs):
    """before a cluster starts: if one of the two PCs lacks this version and the other has it, it gets it. Nothing is compiled"""
    mine = state("rusting")
    if not theirs or mine["own"] or theirs["own"] or mine["want"] != theirs["want"]:
        return
    here, there = current(mine), current(theirs)
    if here and not there and not why_not(mine["note"], theirs):
        say("engine  : %s gets the build of this PC" % pc)
        send(pc, "rusting") or say("note    : it did not take it (above) and goes on with its own")
    elif there and not here and not why_not(theirs["note"], mine):
        say("engine  : this PC gets the build of %s" % pc)
        try:
            fetch(pc, "rusting")
        except SystemExit as error:  # what is here stays
            say("note    : %s" % error)
    elif not (here and there):
        say("note    : not both PCs are known to have this version of the engine; bin/bun-engine pool build %s compiles it once for both" % pc)


def share(pcs, name, pull):
    """every PC gets this version of the engine. Returns the number of PCs that are left without it"""
    mine, left = state(name), 0
    if mine["own"]:
        die("%s names an engine of your own: nothing to share" % " and ".join(mine["own"]))
    others = {}
    for pc in pcs:
        if pull and subprocess.call(ssh(pc, name, "git pull --ff-only")):
            say("%-20s git pull failed there (above)" % pc)
        s = asked(pc, name)
        why = ("no answer: does \"ssh %s true\" ask for nothing, and is this repository there, as new as here?" % split(pc)[0] if not s else
               "uses an engine of its own (%s)" % ", ".join(s["own"]) if s["own"] else
               "its repository asks for another version: git pull on both PCs (or --pull here), and commit your own edits of the engine" if s["want"] != mine["want"] else "")
        if why:
            say("%-20s %s" % (pc, why))
            left += 1
        else:
            others[pc] = s
    lacking = [pc for pc, s in others.items() if not current(s)]
    need = [others[pc] for pc in lacking] + ([] if current(mine) else [mine])
    if need:
        fits = lambda s: movable(s) and not any(why_not(s["note"], x) for x in need)
        giver = next((pc for pc, s in others.items() if fits(s)), None)
        if fits(mine) or movable(mine) and mine["note"]["any"]:  # the second: compiling again would not make it fit more PCs
            pass
        elif giver:
            say("%-20s has this version already, it comes from there" % giver)
            fetch(giver, name)
        else:
            if platform.machine() != "x86_64" or set(ANY_CPU) - set(cpu()):
                die("this CPU cannot make a build for the others (it has no AVX2)")
            say("%-20s compiles %s, once for all" % ("this PC", name))
            code = subprocess.call([ROOT + "/bin/bun-engine", *ENGINES[name]["build"], "--any-cpu", "--again"])
            current(state(name)) or die("the build failed (see above)" + (", status %d" % code if code else ""))
        mine = state(name)
    say("%-20s ready" % "this PC")
    for pc, s in others.items():
        if pc not in lacking:
            say("%-20s has it already" % pc)
            continue
        why = why_not(mine["note"], s)
        if why:
            say("%-20s cannot use it: %s. Compile it there: bin/bun-engine %s" % (pc, why, " ".join(ENGINES[name]["build"])))
        elif send(pc, name):
            say("%-20s got it; a server that runs there takes it at its next start" % pc)
            continue
        else:
            say("%-20s did not take it (above)" % pc)
        left += 1
    return left


def known():
    try:
        with open(PCS) as f:
            return [x for x in json.load(f) if isinstance(x, str)]
    except (OSError, ValueError):
        return []


def remember(pcs):
    os.makedirs(os.path.dirname(os.path.abspath(PCS)), exist_ok=True)
    with open(PCS + ".new", "w") as f:
        json.dump(pcs, f)
    os.replace(PCS + ".new", PCS)


def pool(args):
    flags = [x for x in args if x.startswith("--")]
    pcs = [x for x in args if not x.startswith("--")]
    if set(flags) - {"--llama", "--pull", "--forget"}:
        die("unknown option\n" + __doc__)
    for pc in pcs:
        split(pc)
    if "--forget" in flags:
        remember([x for x in known() if pcs and x not in pcs])
        return say("the PCs of the pool: " + (", ".join(known()) or "none"))
    remember(known() + [x for x in dict.fromkeys(pcs) if x not in known()])
    known() or die("which PCs? bin/bun-engine pool build me@laptop (more at once are fine; they are remembered)")
    left = share(known(), "llama.cpp" if "--llama" in flags else "rusting", "--pull" in flags)
    if left:
        die("%d of %d other PCs did not get it" % (left, len(known())))


def main(args):
    if args[:1] == ["pool"]:
        pool(args[1:])
    elif len(args) == 2 and args[1] in ENGINES and args[0] in ("here", "give", "take"):
        name = args[1]
        if args[0] == "here":
            say("build=" + json.dumps(state(name)))
        elif args[0] == "take":
            take(name, sys.stdin.buffer)
        else:
            movable(state(name)) or die("no build of this version here")
            sys.stdout.buffer.write(START)
            pack(name, sys.stdout.buffer)
            sys.stdout.buffer.flush()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
