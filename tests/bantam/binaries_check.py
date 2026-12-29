#!/usr/bin/env python3
"""bin/bun-engine pool build (scripts/binaries.py) with a stand-in for ssh and small scripts as engines: who gets a build, who does not and why.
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
    env = dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], HOME=d + "/home", RUSTING_DIR=d + "/here", POOL_PCS=d + "/pcs.json", IN_NIX_SHELL="1")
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
        code = ("import json, sys; sys.path.insert(0, %r); import binaries as b; b.write_note('rusting', True); p = b.ENGINES['rusting']['folder'] + '/' + b.NOTE; "
                "n = json.load(open(p)); n.update(json.loads(sys.argv[1])); json.dump(n, open(p, 'w'))" % (ROOT + "/scripts"))
        subprocess.run([sys.executable, "-c", code, json.dumps(change)], env=dict(env, RUSTING_DIR=d + "/" + pc), check=True)

    code, out = run("pool")
    check("without a PC it asks for one", code != 0 and "which PCs?" in out, out)
    build("here")
    code, out = run("pool", "me@laptop")
    check("the other PC gets the build of this one", code == 0 and os.access(engine("laptop"), os.X_OK) and note("laptop").get("taken") is True, out)
    code, out = run("pool")
    check("the PC is remembered, and nothing is sent twice", code == 0 and "has it already" in out, out)

    os.remove(engine("here"))
    code, out = run("pool")
    check("a PC that has the version gives it to this one, nothing is compiled", code == 0 and "it comes from there" in out and "compiles" not in out and os.path.isfile(engine("here")), out)

    build("laptop", key="old")
    code, out = run("pool")
    check("a build of an older version is replaced", code == 0 and note("laptop").get("key") == note("here")["key"], out)

    code, out = run("pool", "me@off")
    check("a PC that does not answer is named, the others go on", code != 0 and "no answer" in out and "1 of 2" in out, out)
    code, out = run("pool", "me@off", "--forget")
    check("--forget", code == 0 and "me@off" not in out and "me@laptop" in out, out)

    build("laptop", key="old")
    build("here", cpu=["avx2", "an_instruction_of_tomorrow"], any=True)
    before = note("laptop")
    code, out = run("take", "rusting", data=b"no archive")
    check("a broken transfer changes nothing", code != 0 and "transfer" in out and os.path.isfile(engine("here")), out)
    code, out = run("pool")
    check("a CPU that lacks an instruction keeps what it has", code != 0 and "does not know" in out and note("laptop") == before, out)

    build("here", "#!/no/such/loader\n")
    code, out = run("pool")
    check("a program that does not start there is not taken", code != 0 and "another kind of Linux" in out and note("laptop") == before, out)

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w|gz") as t:
        member = tarfile.TarInfo("../escaped")
        member.size = 1
        t.addfile(member, io.BytesIO(b"x"))
    code, out = run("take", "rusting", data=raw.getvalue())
    check("a path out of the folder is refused", code != 0 and "refused" in out and not os.path.exists(d + "/here/target/escaped"), out)

sys.exit("binaries_check: %d failed" % len(failed) if failed else 0)
