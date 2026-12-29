#!/usr/bin/env python3
"""what "rusting build" and "rusting run" share with other PCs (scripts/binaries.py), with a stand-in for ssh and small scripts as engines: who gets a build, who does not and why.
The "other PC" is this one with other folders. Nothing is compiled, no network, no GPU."""
import io
import json
import os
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


with tempfile.TemporaryDirectory() as d:
    os.makedirs(d + "/home")
    os.symlink(ROOT, d + "/home/bun-engine")
    # ssh ... HOST SCRIPT: HOST is the name of a folder of builds
    script(d + "/bin/ssh", '#!/bin/sh\nfor last; do host=$line; line=$last; done\ncase "$host" in *off*) exit 255;; esac\n'
           'cd "$HOME" && RUSTING_DIR=%s/${host#me@} exec sh -c "$line"\n' % d)
    env = dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], HOME=d + "/home", RUSTING_DIR=d + "/here", POOL_PCS=d + "/pcs.json", BUN_ENGINE_POOLS=d + "/pools.json", IN_NIX_SHELL="1")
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
    check("with another PC: compiled once for both, and handed over", code == 0 and out.count("COMPILED any_cpu=True") == 1 and os.access(engine("laptop"), os.X_OK)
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

sys.exit("binaries_check: %d failed" % len(failed) if failed else 0)
