#!/usr/bin/env python3
"""what "rusting build" and "rusting run" share with other PCs (scripts/binaries.py), with a stand-in for ssh and small scripts as engines: who gets a build, who does not and why.
The "other PC" is this one with other folders, its CPU is made up (an x86 one, so that the check also passes on ARM). Nothing is compiled, no network, no GPU.
Also which CUDA code "llama build [--rtx20]" asks cmake for, with a made-up nvidia-smi, and which PC may have the build."""
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = ROOT + "/scripts/binaries.py"
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def script(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o755)


def made_up_cpu(d):
    """a /proc/cpuinfo of an x86 CPU that runs a build for every CPU: the CPU of this PC must not decide what the check finds"""
    with open(d + "/cpuinfo", "w") as f:
        f.write("flags\t\t: abm aes avx avx2 bmi1 bmi2 cx16 f16c fma movbe popcnt sse4_1 sse4_2 ssse3 xsave\n")
    return d + "/cpuinfo"


with tempfile.TemporaryDirectory() as d:
    os.makedirs(d + "/home")
    os.symlink(ROOT, d + "/home/bun-engine")
    # ssh ... HOST SCRIPT: HOST is the name of a folder of builds
    script(d + "/bin/ssh", '#!/bin/sh\nfor last; do host=$line; line=$last; done\ncase "$host" in *off*) exit 255;; esac\n'
           'cd "$HOME" && RUSTING_DIR=%s/${host#me@} exec sh -c "$line"\n' % d)
    env = dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], HOME=d + "/home", RUSTING_DIR=d + "/here", POOL_PCS=d + "/pcs.json", BUN_ENGINE_POOLS=d + "/pools.json", IN_NIX_SHELL="1",
               BUN_ENGINE_CPUINFO=made_up_cpu(d))
    for name in ("RUSTING_BIN", "RUSTING_SRC", "BUN_ENGINE_PIN"):
        env.pop(name, None)

    def run(*words, data=None):
        r = subprocess.run([sys.executable, SCRIPT, *words], env=env, input=data, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return r.returncode, r.stdout.decode(errors="replace")

    def engine(pc):
        return "%s/%s/target/release/rustingstrata" % (d, pc)

    def note(pc):
        try:
            with open(os.path.dirname(engine(pc)) + "/bun-engine-build.json") as f:
                return json.load(f)
        except OSError:
            return {}

    def build(pc, text="#!/bin/sh\necho rustingstrata 1.9.1\n", **change):
        """a finished build there, as "rusting build --any-cpu" leaves it"""
        script(engine(pc), text)
        code = ("import json, sys; sys.path.insert(0, %r); import script_folders; import binaries as b; b.write_note('rusting', True); p = b.ENGINES['rusting']['folder'] + '/' + b.NOTE; "
                "n = json.load(open(p)); n.update(json.loads(sys.argv[1])); json.dump(n, open(p, 'w'))" % (ROOT + "/scripts"))
        subprocess.run([sys.executable, "-c", code, json.dumps(change)], env=dict(env, RUSTING_DIR=d + "/" + pc), check=True)

    def python(code, *args, pc="here"):
        r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import script_folders; import binaries as b; " % (ROOT + "/scripts") + code, *args],
                           env=dict(env, RUSTING_DIR=d + "/" + pc), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return r.returncode, r.stdout.decode(errors="replace")

    def rusting_build(again=False):
        """as "rusting build", with a script instead of the compiler"""
        return python("""import os
def compile(any_cpu):
    print("COMPILED any_cpu=%%s" %% any_cpu, flush=True); path = b.program("rusting"); os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("#!/bin/sh\\necho rustingstrata 1.9.1\\n"); os.chmod(path, 0o755); b.write_note("rusting", any_cpu)
b.build("rusting", compile, %r)""" % again)

    def pcs(*names):
        with open(d + "/pcs.json", "w") as f:
            json.dump(names, f)

    code, out = rusting_build()
    check("without other PCs it compiles for this CPU, as before", code == 0 and "COMPILED any_cpu=False" in out, out)
    pcs("me@laptop")
    code, out = rusting_build(again=True)
    shared = "COMPILED any_cpu=%s" % (platform.machine() == "x86_64")  # "for every CPU" there is only on x86
    check("with another PC: compiled once for both, and handed over", code == 0 and out.count(shared) == 1 and os.access(engine("laptop"), os.X_OK)
          and note("laptop").get("taken") is True, out)
    code, out = rusting_build()
    check("the next build has nothing to do", code == 0 and "COMPILED" not in out and "got it" not in out, out)

    os.remove(engine("here"))
    code, out = rusting_build()
    check("a build takes the program of a PC that has it", code == 0 and "it comes from there" in out and "COMPILED" not in out and os.path.isfile(engine("here")), out)
    os.remove(engine("here"))
    code, out = python('b.refresh("rusting")')
    check("... and so does a start without the engine", code == 0 and os.path.isfile(engine("here")), out)

    build("laptop", key="old")
    code, out = rusting_build()
    check("an older version there is replaced", code == 0 and "COMPILED" not in out and note("laptop").get("key") == note("here")["key"], out)

    pcs("me@off", "me@laptop")
    code, out = rusting_build()
    check("a PC that does not answer is named and left out", code == 0 and "me@off" in out and "does not answer" in out, out)
    pcs()
    with open(d + "/pools.json", "w") as f:
        json.dump({"pools": {"far": {"url": "http://laptop:8080"}, "here": {"engine": "rusting"}, "me": {"url": "http://127.0.0.1:1"}}}, f)
    code, out = python("print(b.known())")
    check("the addresses in the pool's file count as PCs", out.strip() == "['laptop']", out)
    build("laptop", "#!/bin/sh\necho from the laptop\n")
    os.remove(engine("here"))
    code, out = python('b.refresh("rusting")')
    check("a start takes no program from a PC that is only an address of the pool: it would run here with your rights", code == 0 and "none is taken from it" in out and not os.path.isfile(engine("here")), out)
    code, out = rusting_build()
    with open(engine("here")) as f:
        mine = f.read()
    check("... a build compiles here instead, and that PC may have this PC's build", code == 0 and "none is taken from it" in out and "COMPILED" in out and "from the laptop" not in mine, out + mine)
    pcs("me@laptop")
    build("laptop", "#!/bin/sh\necho from the laptop\n")
    os.remove(engine("here"))
    code, out = python('b.refresh("rusting")', )
    check("a PC you named counts as yours: its build is taken", code == 0 and os.path.isfile(engine("here")), out)
    os.remove(engine("here"))
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import script_folders; import binaries as b; b.refresh('rusting')" % (ROOT + "/scripts")],
                       env=dict(env, RUSTING_DIR=d + "/here", BUN_ENGINE_TAKE_BUILDS="0"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    check("BUN_ENGINE_TAKE_BUILDS=0: from nobody", r.returncode == 0 and b"takes no build of another" in r.stdout and not os.path.isfile(engine("here")), r.stdout)
    code, out = rusting_build()
    pcs()
    os.remove(d + "/pools.json")
    pcs("me@laptop")

    build("laptop", key="old")
    before = note("laptop")
    code, out = run("take", "rusting", data=b"no archive")
    check("a broken transfer changes nothing", code != 0 and "transfer" in out and os.path.isfile(engine("here")), out)
    build("here", cpu=["avx2", "an_instruction_of_tomorrow"], any=True)
    code, out = python('print(b.send("me@laptop", "rusting"))')
    check("a CPU that lacks an instruction keeps what it has", "False" in out and "does not know" in out and note("laptop") == before, out)
    build("here", "#!/no/such/loader\n")
    code, out = rusting_build()
    check("a program that does not start there is not taken", "another kind of Linux" in out and note("laptop") == before, out)

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w|gz") as t:
        member = tarfile.TarInfo("../escaped")
        member.size = 1
        t.addfile(member, io.BytesIO(b"x"))
    code, out = run("take", "rusting", data=raw.getvalue())
    check("a path out of the folder is refused", code != 0 and "refused" in out and not os.path.exists(d + "/here/target/escaped"), out)

# "llama build --rtx20": sm_75 code (the tensor cores of an RTX 20) instead of the Pascal code only if no card that may run it is harmed. cmake is not run
LLAMA_BUILD = """
import contextlib, io, json, os, sys
sys.path.insert(0, sys.argv[1] + "/scripts"); import script_folders; import binaries as b, cli_build as c
d = sys.argv[2]
b.ENGINES["llama.cpp"]["folder"] = d + "/bin-llama"
os.makedirs(d + "/bin-llama"); open(d + "/bin-llama/llama-server", "w").write("x")
lines, sent = [], []
c.need_submodule = lambda: None
c.engines = lambda: type("E", (), {"checkout": lambda *a: None, "ready": lambda *a: None})()
c.call = lambda cmd, **k: lines.append(cmd)
def cards(*found):
    open(d + "/smi", "w").write("".join(x + chr(10) for x in found))
def arch():
    return [x.split("=")[1] for x in lines[0] if x.startswith("-DCMAKE_CUDA_ARCHITECTURES=")][-1]
orig = c.compile_llama
c.build_plugin, c.check_plugin = lambda: None, lambda: True
def llama(args):
    del lines[:]
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            c.build(list(args))
        except SystemExit:
            pass
    return [arch() if lines else None, out.getvalue()]
def plain(*found, args=("--rtx20",)):
    cards(*found); b.known = lambda: []; return llama(args)[0]
def pc(*found):
    cards(*found); return dict(b.state("llama.cpp"), note=None, node=str(found))
RTX20, RTX30, GTX16 = "7.5, NVIDIA GeForce RTX 2060", "8.6, NVIDIA GeForce RTX 3060", "7.5, NVIDIA GeForce GTX 1660"
r = {"rtx20": plain(RTX20), "both": plain(RTX20, RTX30), "gtx16": plain(RTX20, GTX16), "pascal": plain(RTX20, "6.1, NVIDIA GeForce GTX 1080"),
     "t1000": plain("7.5, Quadro T1000"), "rtx30": plain(RTX30), "none": plain(), "broken": plain("NVIDIA-SMI has failed"),
     "own": plain(RTX20, args=["-DCMAKE_CUDA_ARCHITECTURES=61"])}
def pool(mine, *others, again=False, on=True):
    states = {"pc%d" % i: pc(*x) for i, x in enumerate(others)}
    cards(*mine); del sent[:]
    b.known = lambda: list(states); b.ask_all = lambda name, want: states
    b.send = lambda to, name: sent.append(to) or True; b.fetched = lambda *a: False
    c.compile_llama = lambda args, any_cpu=False, sm75=False: orig(args, True, sm75)  # shared builds are for any CPU
    got = llama(["--again"] * again + ["--rtx20"] * on)
    c.compile_llama = orig
    return [got[0], list(sent), got[1]]
cards(RTX20); b.known = lambda: []
r["off"] = llama([])
r["off 16"] = [plain(GTX16, args=()), plain(RTX30, args=())]
r["off pool"] = pool([RTX30], [RTX20], on=False)
r["on later"] = pool([RTX30], [RTX20])
r["pool 20+30"] = pool([RTX30], [RTX20], again=True)
r["pool 20+16"] = pool([RTX20], [GTX16], again=True)
r["pool silent"] = pool([RTX20], [], again=True)
pool([RTX20], [RTX30], again=True)
r["ready"] = pool([RTX20], [RTX30], on=False)
r["joins"] = pool([RTX20], [GTX16])
note = dict(b.read_note("llama.cpp"))
pool([RTX20], [RTX30], again=True)
sm75 = b.read_note("llama.cpp")
r["refused"] = b.why_not(sm75, pc(GTX16))
r["old repository"] = sorted(set(sm75["cpu"]) - set(b.cpu()))
cards(GTX16); r["swapped"] = b.current(b.state("llama.cpp"))
cards(RTX20); r["kept"] = b.current(b.state("llama.cpp"))
r["pascal note"] = b.SM75 in note["cpu"]
print("result=" + json.dumps(r))
"""
with tempfile.TemporaryDirectory() as d:
    script(d + "/bin/nvidia-smi", '#!/bin/sh\ncat "%s/smi"\n' % d)
    script(d + "/bin/nvcc", "#!/bin/sh\n")
    p = subprocess.run([sys.executable, "-c", LLAMA_BUILD, ROOT, d], env=dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], BUN_ENGINE_CPUINFO=made_up_cpu(d)),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    r = next((json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith("result=")), None)
    check("llama build runs with made-up cards", r is not None, p.stdout)
    if r:
        new, old = "75-virtual;80-virtual", "61-virtual;80-virtual"
        check("without --rtx20 the Pascal code as before, and one line names the switch where it would apply", r["off"][0] == old
              and r["off"][1].count("--rtx20") == 1 and "not tested on a card" in r["off"][1] and r["off 16"] == [old, old], r)
        check("... also for a shared build; --rtx20 then compiles it anew, without --again", r["off pool"][0] == old and "--rtx20" in r["off pool"][2]
              and r["on later"][0] == new, r)
        check("--rtx20 with an RTX 20, alone or beside an RTX 30: sm_75 code", r["rtx20"] == new and r["both"] == new, r)
        check("a GTX 16, a T1000, an older card, RTX 30 alone, no card or no answer: the Pascal code, as before",
              all(r[x] == old for x in ("gtx16", "pascal", "t1000", "rtx30", "none", "broken")), r)
        check("your own cmake option still wins", r["own"] == "61", r)
        check("a shared build: sm_75 if every PC has RTX 20 or newer", r["pool 20+30"][:2] == [new, ["pc0"]], r["pool 20+30"])
        check("... not with a GTX 16 among them, or a PC that does not tell its cards, and that PC gets it", all(r[x][0] == old and r[x][1] == ["pc0"]
              and "--rtx20 left out" in r[x][2] for x in ("pool 20+16", "pool silent")), r)
        check("... a finished one is kept, and compiled anew when a PC with a GTX 16 joins", r["ready"][0] is None and r["joins"][0] == old
              and r["joins"][1] == ["pc0"] and not r["pascal note"], r)
        check("no PC with a GTX 16 takes an sm_75 build, also not one with an older repository", "GTX 16" in r["refused"] and r["old repository"] == ["cuda:sm_75"], r)
        check("after a change of cards to a GTX 16 the build does not count as current", r["swapped"] is False and r["kept"] is True, r)

sys.exit("binaries_check: %d failed" % len(failed) if failed else 0)
