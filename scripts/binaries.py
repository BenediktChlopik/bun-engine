#!/usr/bin/env python3
"""An engine is compiled once, on one PC, and the other PCs of the pool take that program. No command of its own: "rusting build" and "build" ask the
other PCs through SSH. If one has this version, it comes from there and nothing is compiled; else it is compiled here for every CPU with AVX2 and handed
to the PCs that lack it. "rusting run" and "cluster --rusting" fetch it too if it is missing or older than the repository asks for.

The other PCs are those of "cluster --rusting | --deepseek [USER@]PC" and its "--helper" (remembered in runs/pool-pcs.json) and those whose address is in runs/pools.json
("url", "remote"). "ssh PC true" has to work without a question; a PC that does not answer is left out.

A PC takes a build only if it is made of the same source as its own repository asks for (commit of the engine and our patches), if its CPU knows
all instructions in it, and if the program starts there. Otherwise it keeps what it has, and the command says why.

Whose build is taken: a program from another PC runs here with your rights, and nothing can show that it is made of the source its note names.
So this PC takes one only from a PC you named yourself ("cluster --rusting | --deepseek PC"), which you then trust as much as this one. A PC
that is only an address in the pool file is asked and can be given a build, but none is taken from it. BUN_ENGINE_TAKE_BUILDS=0: from nobody.

llama.cpp with sm_75 code (the tensor cores of an RTX 20, in place of the Pascal code) is compiled only with "llama build --rtx20", and only if
this PC and every PC that answers has an RTX 20 or newer and one of them an RTX 20. No PC with another card takes such a build.

With "bin/bun-engine releases on" RustingStrata also comes from a GitHub release of this repository before it is compiled (scripts/tools/releases.py).
Every compile writes how long it took to runs/build-times.jsonl.

Used through SSH on the other PC:  binaries.py here ENGINE | give ENGINE | take ENGINE | released
"""
import contextlib
import gzip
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
import time
import urllib.parse
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engines  # noqa: E402

ROOT = engines.ROOT
PCS = os.environ.get("POOL_PCS") or ROOT + "/runs/pool-pcs.json"  # ["me@laptop:DIR", ...]
POOLS = os.environ.get("BUN_ENGINE_POOLS") or ROOT + "/runs/pools.json"
NOTE = "bun-engine-build.json"  # beside the program: what it was made of
TIMES = os.environ.get("BUN_ENGINE_BUILD_TIMES") or ROOT + "/runs/build-times.jsonl"  # one line per compile on this PC
CPUINFO = os.environ.get("BUN_ENGINE_CPUINFO") or "/proc/cpuinfo"  # another file: for the check, which makes up the CPUs of its PCs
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
# among the CPU instructions of a note: the build has sm_75 code, not Pascal code. Of a state: that PC's cards run it well. Among them, so that a
# repository from before knows nothing of it and refuses such a build
SM75 = "cuda:sm_75"


def die(text):
    raise SystemExit("engine of the pool: " + text)


def say(text):
    print(text, flush=True)


# ---- one build on this PC

def cpu():
    """the instructions of this CPU that matter here"""
    try:
        with open(CPUINFO) as f:
            flags = next((line.split(":", 1)[1].split() for line in f if line.startswith("flags")), [])
    except OSError:
        flags = []
    return sorted(x for x in flags if x in ANY_CPU + MORE_CPU or x.startswith(("avx512", "avx_", "avx10", "amx")))


def rtx():
    """"20": an RTX 20 and no card older than it. "30": RTX 30 or newer only. "": a GTX 16 (sm_75 too, but without tensor cores: far slower with that
    code), an older card (cannot run it), no card, or nvidia-smi does not tell"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap,name", "--format=csv,noheader"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    found = set()
    for line in r.stdout.splitlines() if not r.returncode else []:
        cap, _, name = line.partition(",")
        try:
            cap = float(cap)
        except ValueError:
            return ""
        if cap >= 8:
            found.add("30")
        elif cap == 7.5 and "RTX" in name:  # by what it is called: every other sm_75 card counts as one without tensor cores
            found.add("20")
        else:
            return ""
    return "20" if "20" in found else "30" if found else ""


def wanted(name):
    """what this repository asks for: changes with the recorded commit and with every patch, also with unsaved edits once they are saved"""
    source = ENGINES[name]["source"]
    return hashlib.sha256(("%s %s" % (engines.pin(source), engines.digest(source))).encode()).hexdigest()


def key_at(name, commit):
    """wanted() of this repository as it is at COMMIT"""
    source = ENGINES[name]["source"]
    return hashlib.sha256(("%s %s" % (engines.pin_at(source, commit), engines.digest_at(source, commit))).encode()).hexdigest()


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


def write_note(name, any_cpu, sm75=False):
    if not os.path.isfile(program(name)):
        return
    needs = (sorted(ANY_CPU) if any_cpu else cpu()) + ([SM75] if sm75 else [])
    note = {"engine": name, "key": wanted(name), "arch": platform.machine(), "cpu": needs, "any": bool(any_cpu), "by": platform.node(), "sha": sha(program(name))}
    with open(ENGINES[name]["folder"] + "/" + NOTE, "w") as f:
        json.dump(note, f)


# ---- how long a compile takes

def last_compile(built):
    """the newest line of TIMES about a compile of that program which worked; None without one"""
    found = None
    try:
        with open(TIMES) as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    found = entry if entry["program"] == built and entry["ok"] else found
                except (ValueError, KeyError, TypeError):
                    pass  # a line that was cut off
    except OSError:
        pass
    return found


def kind_of(built, key, settings):
    """what the compile has to build on: the figure means nothing without it"""
    if not os.path.isfile(built):
        return "first"
    last = last_compile(built)
    if not last:
        return "unknown"
    if last.get("key") != key:
        return "new source"
    return "unchanged" if last.get("settings") == settings else "other settings"


@contextlib.contextmanager
def timed(name, built, settings=()):
    """around a compile of the program BUILT: how long it took goes into TIMES, also if it failed (then "ok" is false)"""
    key, settings = wanted(name), list(settings)
    kind, start, ok = kind_of(built, key, settings), time.monotonic(), False
    try:
        yield
        ok = True
    finally:
        seconds = round(time.monotonic() - start, 1)
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "engine": name, "program": built, "kind": kind, "seconds": seconds, "ok": ok,
                 "key": key, "settings": settings, "pc": platform.node(), "threads": os.cpu_count()}
        try:
            os.makedirs(os.path.dirname(TIMES), exist_ok=True)
            with open(TIMES, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as error:
            say("note    : the build time was not saved: %s" % error)
        say("time    : %d min %02d s to compile %s (%s%s)" % (seconds // 60, seconds % 60, name, kind, "" if ok else ", failed"))


def state(name):
    """what this PC has and wants, for the PC that asks"""
    cards = rtx() if name == "llama.cpp" else ""
    return {"engine": name, "want": wanted(name), "note": read_note(name), "arch": platform.machine(), "cpu": cpu() + ([SM75] if cards else []),
            "cuda": cards, "node": platform.node(), "own": [x for x in ENGINES[name]["own"] if os.environ.get(x)]}


def why_not(note, there):
    """why that build cannot run on the PC with this state; "" if it can"""
    if note["arch"] != there["arch"]:
        return "it is made for %s, that PC is %s" % (note["arch"], there["arch"])
    missing = sorted(set(note["cpu"]) - set(there["cpu"]))
    if SM75 in missing:
        return "it has sm_75 code for the tensor cores of an RTX 20, and that PC has a GTX 16 or an older card, or its nvidia-smi does not tell"
    return "its CPU does not know %s" % ", ".join(missing) if missing else ""


def current(s):
    """is the build of this state of the version it wants, and does it fit its CPU?"""
    return bool(s["note"]) and s["note"]["key"] == s["want"] and not why_not(s["note"], s)


def movable(s):
    """llama.cpp finds its libraries in another place only if it was compiled for that"""
    return bool(s["note"]) and s["note"]["key"] == s["want"] and (s["note"]["any"] or not ENGINES[s["engine"]]["whole"])


def received(name):
    """the note of a build of this version that came from another PC, else None"""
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
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=15", host, script]


def asked(pc, name):
    """state() of another PC; None if it does not answer like one"""
    try:
        r = subprocess.run(ssh(pc, name, "python3 scripts/binaries.py here " + name), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           text=True, timeout=3600)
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
    # gzip by hand: tarfile takes compresslevel for a stream only from Python 3.12 on, Debian 12 has 3.11
    with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=1) as z, tarfile.open(fileobj=z, mode="w|") as t:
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
    e, new = ENGINES[name], "%s.new-%d" % (ENGINES[name]["folder"], os.getpid())  # two models of a pool may start at once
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
            old = "%s.old-%d" % (e["folder"], os.getpid())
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
    """before a cluster starts (PC is remembered for later builds): if one of the two PCs lacks this version and the other has it, it gets it. Nothing is compiled"""
    remember(pc)
    mine = state("rusting")
    if not theirs or mine["own"] or theirs["own"] or mine["want"] != theirs["want"]:
        return
    here, there = current(mine), current(theirs)
    if here and not there and not why_not(mine["note"], theirs):
        say("engine  : %s gets the build of this PC" % pc)
        send(pc, "rusting") or say("note    : it did not take it (above) and goes on with its own")
    elif there and not here and not why_not(theirs["note"], mine) and trusted(pc):
        say("note    : %s has this version, but %s" % (pc, trusted(pc)))
    elif there and not here and not why_not(theirs["note"], mine):
        say("engine  : this PC gets the build of %s" % pc)
        try:
            fetch(pc, "rusting")
        except SystemExit as error:  # what is here stays
            say("note    : %s" % error)
    elif not (here and there):
        say("note    : not both PCs are known to have this version of the engine: \"bin/bun-engine rusting build\" on this PC compiles it once for both")


def known():
    """the other PCs: of the clusters that ran here, and of the pool's addresses"""
    pcs = []
    try:
        with open(PCS) as f:
            pcs = [x for x in json.load(f) if isinstance(x, str)]
    except (OSError, ValueError):
        pass
    hosts = {split(x)[0].rpartition("@")[2] for x in pcs}
    try:
        with open(POOLS) as f:
            models = json.load(f)["pools"].values()
        for url in [m.get(k) for m in models for k in ("url", "remote")]:
            host = urllib.parse.urlsplit(url).hostname if url else None
            if host and host not in hosts | {"localhost", "127.0.0.1", "::1"} and ":" not in host and not host.startswith("-"):
                hosts.add(host)
                pcs.append(host)
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        pass
    return pcs


def named():
    """the PCs you named yourself, as hosts: the only ones a build is taken from"""
    try:
        with open(PCS) as f:
            return {split(x)[0].rpartition("@")[2] for x in json.load(f) if isinstance(x, str)}
    except (OSError, ValueError):
        return set()


def trusted(pc):
    """"" if a build of PC may run here, else why not"""
    if os.environ.get("BUN_ENGINE_TAKE_BUILDS") == "0":
        return "BUN_ENGINE_TAKE_BUILDS=0: this PC takes no build of another"
    if split(pc)[0].rpartition("@")[2] not in named():
        return "it is only known as an address of the pool, and a program from there would run here with your rights: none is taken from it (a PC you name in \"cluster --rusting PC\" counts as yours)"
    return ""


def remember(pc):
    try:
        with open(PCS) as f:
            pcs = json.load(f)
    except (OSError, ValueError):
        pcs = []
    if pc in pcs:
        return
    os.makedirs(os.path.dirname(os.path.abspath(PCS)), exist_ok=True)
    with open(PCS + ".new", "w") as f:
        json.dump(pcs + [pc], f)
    os.replace(PCS + ".new", PCS)


def ask_all(name, want):
    """{PC: its state} of those that can share this version; says why the others cannot"""
    found = {}
    for pc in known():
        s = asked(pc, name)
        why = ("does not answer through SSH, or has no repository as new as this one" if not s else "uses an engine of its own" if s["own"] else
               "asks for another version; after \"git pull\" there its build takes this one" if s["want"] != want else "")
        if why:
            say("%-20s %s" % (pc, why))
        elif s["node"] not in [x["node"] for x in found.values()]:  # the same PC under its name and its address
            found[pc] = s
    return found


def fetched(name, others, need):
    """take the build of a PC that has one which runs on all of NEED; false if there is none"""
    for pc, s in others.items():
        if movable(s) and not any(why_not(s["note"], x) for x in need):
            if trusted(pc):
                say("%-20s has this version, but %s" % (pc, trusted(pc)))
                continue
            say("%-20s has this version, it comes from there" % pc)
            try:
                fetch(pc, name)
                return True
            except SystemExit as error:
                say("note    : %s" % error)
    return False


def sm75_for(states):
    """sm_75 code in a llama.cpp for these PCs: it helps one of them and harms none"""
    return all(s.get("cuda") for s in states) and any(s["cuda"] == "20" for s in states)


def has_sm75(s):
    return bool(s["note"]) and SM75 in s["note"]["cpu"]


def hint_sm75(mine, states):
    """one line if --rtx20 was not given and would apply"""
    if not has_sm75(mine) and sm75_for(states):
        say("note    : \"llama build --rtx20\" would use the tensor cores of the RTX 20 (not tested on a card)")


def released(name):
    """from a GitHub release, if that is switched on and one is made of this source (scripts/tools/releases.py)"""
    import script_folders  # noqa: F401  scripts/tools is on the import path from here on
    import releases
    return releases.fetch(name, take)


def build(name, compile, again=False, rtx20=False):
    """what "rusting build" and "build" do. compile(any_cpu) compiles here and writes the note, for llama.cpp also with sm75= (rtx20: --rtx20 was given).
    Returns true if it was compiled"""
    mine = state(name)

    def make(any_cpu, states):
        if rtx20 and not sm75_for(states):
            say("note    : --rtx20 left out: it needs an RTX 20, and no GTX 16, older card or silent nvidia-smi on any PC that shares this llama.cpp")
        compile(any_cpu, **({"sm75": rtx20 and sm75_for(states)} if name == "llama.cpp" else {}))
    if mine["own"] or not known():
        note = None if again or rtx20 and sm75_for([mine]) and not has_sm75(mine) else received(name)
        taken = False
        if note:  # this PC only receives, and has the version already
            say("%-20s has this version, compiled on %s (--again compiles it here)" % ("this PC", note["by"]))
        elif not again and not mine["own"] and not current(mine) and released(name):
            taken = True
        else:
            make(False, [mine])
        if not rtx20:
            hint_sm75(mine, [mine])
        return not note and not taken
    others, compiled = ask_all(name, mine["want"]), False
    lacking = [pc for pc, s in others.items() if not current(s)]
    need = [mine] + [others[pc] for pc in lacking]
    everyone = [mine, *others.values()]  # also those that have a build already: they may take this one later
    ready = current(mine) and movable(mine) and (mine["note"]["any"] and SM75 not in mine["note"]["cpu"] or not any(why_not(mine["note"], x) for x in need))
    wish = rtx20 and sm75_for(everyone)  # then a build without sm_75 code is neither kept nor taken
    if again or wish and not (ready and has_sm75(mine)) or not ready and not fetched(name, others, need) and not released(name):
        make(platform.machine() == "x86_64" and not set(ANY_CPU) - set(cpu()), everyone)
        compiled = True
    mine = state(name)
    if not rtx20:
        hint_sm75(mine, everyone)
    elif not compiled and not wish and not has_sm75(mine):
        say("note    : --rtx20 did not apply, the llama.cpp here stays as it is")
    for pc in lacking:
        why = why_not(mine["note"], others[pc]) if current(mine) and movable(mine) else "this build only runs here"
        if why:
            say("%-20s cannot use it: %s" % (pc, why))
        elif send(pc, name):
            say("%-20s got it; a server that runs there takes it at its next start" % pc)
        else:
            say("%-20s did not take it (above)" % pc)
    return compiled


def refresh(name):
    """before a start: if the engine is missing or older than the repository asks for, take it from a PC that has it. Compiles nothing"""
    if not known():
        return
    mine = state(name)
    if not mine["own"] and not current(mine):
        say("engine  : not the version of this repository; do the other PCs have it?")
        fetched(name, ask_all(name, mine["want"]), [mine])


def main(args):
    if args == ["released"]:  # a PC without a login of "gh" asks which state the newest release is made of
        import script_folders  # noqa: F401
        import releases
        say("released=" + (releases.newest() or ""))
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
