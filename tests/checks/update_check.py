#!/usr/bin/env python3
"""Check of "bun-engine update" and "autoupdate" (scripts/cli/cli_update.py, cli_autoupdate.py, scripts/tools/releases.py), in a small copy of this repository
with an origin, an engine and a release of its own, and stand-ins for cargo, rustc and gh: no engine is compiled, no card, nothing goes to the net.
What the stand-in for cargo does is written in a patch of the copy. About 50 seconds."""
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
bad = 0

CARGO = """#!%s
import os, sys, time
word = open("patched.txt").read().split()[0]
open(os.environ["CALLS"], "a").write(word + "\\n")
if word.startswith("slow"):
    time.sleep(60)
if word.startswith("nobuild"):
    sys.exit(1)
out = sys.argv[sys.argv.index("--target-dir") + 1] + "/release"
os.makedirs(out, exist_ok=True)
with open(out + "/rustingstrata", "w") as f:
    f.write("#!/bin/sh\\necho %%s\\nexit %%d\\n" %% (word, word.startswith("nostart")))
os.chmod(out + "/rustingstrata", 0o755)
"""
GH = """#!%s
import os, sys
folder, path = os.environ["GH_STANDIN"], next(a for a in sys.argv[2:] if a.startswith("repos/"))
name = "releases.json" if path.endswith("per_page=30") else "asset-" + path.rsplit("/", 1)[1]
if not os.path.isfile(folder + "/" + name):
    sys.exit(1)
sys.stdout.buffer.write(open(folder + "/" + name, "rb").read())
"""


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s" % ("ok  " if ok else "FAIL", what) + ("" if ok else "\n     " + str(more)[-1500:]))


def write(file, text, mode=0o644):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    with open(file, "w") as f:
        f.write(text)
    os.chmod(file, mode)


class Copy:
    """origin.git, the checkout of the one who writes ("dev") and that of the PC ("pc")"""

    def __init__(self, d):
        self.d, self.dev, self.pc, self.calls = d, d + "/dev", d + "/pc", d + "/calls"
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("BUN_ENGINE_", "RUSTING_", "POOL_", "GIT_"))}
        self.env.update(PATH=d + "/bin:" + self.env["PATH"], CALLS=self.calls, GH_STANDIN=d + "/gh", BUN_ENGINE_SYNC="0", BUN_ENGINE_UPDATE_LOOK="0.2", IN_NIX_SHELL="1",
                        GIT_AUTHOR_NAME="check", GIT_AUTHOR_EMAIL="check@example.invalid", GIT_COMMITTER_NAME="check",
                        GIT_COMMITTER_EMAIL="check@example.invalid", GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="protocol.file.allow", GIT_CONFIG_VALUE_0="always",
                        NIGHT_MINUTE="1", BUN_ENGINE_UPDATE_QUIET="2", BUN_ENGINE_UPDATE_EVERY="1")
        write(d + "/bin/cargo", CARGO % sys.executable, 0o755)
        write(d + "/bin/rustc", "#!/bin/sh\necho rustc 1.99.0\n", 0o755)
        write(d + "/bin/gh", GH % sys.executable, 0o755)
        write(d + "/bin/nvidia-smi", "#!/bin/sh\n[ \"$1\" = pmon ] && echo '# gpu pid type sm mem fb command' && exit\necho 0, 100, 0\n", 0o755)  # an idle card
        os.makedirs(d + "/gh")

    def git(self, folder, *args):
        return subprocess.run(["git", "-C", folder, *args], env=self.env, check=True, capture_output=True, text=True).stdout.strip()

    def engine(self, name):
        folder = self.d + "/" + name
        os.makedirs(folder)
        self.git(folder, "init", "-q", "-b", "main")
        write(folder + "/run.sh", name + "\n")
        self.git(folder, "add", "-A")
        self.git(folder, "commit", "-q", "-m", name)
        return folder, self.git(folder, "rev-parse", "HEAD")

    def build(self, engine_port=0):
        """engine_port: the copy's standard port of an engine, so that nothing else on this PC answers there"""
        shutil.copytree(ROOT + "/bin", self.dev + "/bin")
        shutil.copytree(ROOT + "/scripts", self.dev + "/scripts", ignore=shutil.ignore_patterns("__pycache__"))
        if engine_port:
            with open(self.dev + "/scripts/tools/ports.py") as f:
                text = f.read()
            write(self.dev + "/scripts/tools/ports.py", re.sub(r"(?m)^ENGINE = \d+", "ENGINE = %d" % engine_port, text))
        write(self.dev + "/.gitignore", "runs/\n__pycache__/\n")
        self.git(self.dev, "init", "-q", "-b", "main")
        modules = ""
        for name in ("rustingstrata", "bantam"):
            folder, commit = self.engine(name)
            modules += '[submodule "third_party/%s"]\n\tpath = third_party/%s\n\turl = %s\n' % (name, name, folder)
            self.git(self.dev, "update-index", "--add", "--cacheinfo", "160000,%s,third_party/%s" % (commit, name))
            os.makedirs(self.dev + "/third_party/" + name)
        write(self.dev + "/.gitmodules", modules)
        self.patch("good-v1")
        self.git(self.d, "clone", "-q", "--bare", self.dev, self.d + "/origin.git")
        self.git(self.dev, "remote", "add", "origin", self.d + "/origin.git")
        self.git(self.d, "clone", "-q", self.d + "/origin.git", self.pc)

    def patch(self, word):
        """a new commit whose engine does that when it is compiled"""
        write(self.dev + "/patches/rustingstrata/01-word.patch",
              "diff --git a/patched.txt b/patched.txt\nnew file mode 100644\n--- /dev/null\n+++ b/patched.txt\n@@ -0,0 +1 @@\n+%s\n" % word)
        return self.commit(word)

    def commit(self, text):
        self.git(self.dev, "add", "--", ".gitignore", ".gitmodules", "bin", "scripts", "patches", *(["notes"] if os.path.isdir(self.dev + "/notes") else []))
        self.git(self.dev, "commit", "-q", "-m", text)
        if os.path.isdir(self.d + "/origin.git"):
            self.git(self.dev, "push", "-q", "origin", "main")
        return self.git(self.dev, "rev-parse", "HEAD")

    def tool(self, *words, **env):
        return subprocess.run([sys.executable, self.pc + "/bin/bun-engine", *words], env=dict(self.env, **env), capture_output=True, text=True, timeout=300)

    def has(self):
        """(commit of the PC's code, what its program says, what cargo compiled since the last time)"""
        program = subprocess.run([self.pc + "/runs/rusting/target/release/rustingstrata"], capture_output=True, text=True).stdout.strip()
        try:
            with open(self.calls) as f:
                calls = f.read().split()
            os.remove(self.calls)
        except OSError:
            calls = []
        return self.git(self.pc, "rev-parse", "HEAD"), program, calls

    def release(self, commit, word, spoil=False):
        """a release of that commit as the workflow makes it"""
        out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import binaries; print(binaries.key_at('rusting', sys.argv[2]))",
                              self.dev + "/scripts", commit], env=self.env, capture_output=True, text=True, check=True).stdout.strip()
        made = self.d + "/made"
        write(made + "/rustingstrata", "#!/bin/sh\necho %s\n" % word, 0o755)
        with open(made + "/rustingstrata", "rb") as f:
            program = hashlib.sha256(f.read()).hexdigest()
        write(made + "/bun-engine-build.json", json.dumps({"engine": "rusting", "key": out, "arch": platform.machine(), "cpu": [], "any": True, "by": "runner", "sha": program}))
        archive = self.d + "/gh/asset-1"
        subprocess.run(["tar", "-czf", archive, "-C", made, "rustingstrata", "bun-engine-build.json"], check=True)
        with open(archive, "rb") as f:
            total = hashlib.sha256(b"spoiled" if spoil else f.read()).hexdigest()
        write(self.d + "/gh/asset-2", "%s  rustingstrata-linux-x86-64-v3.tar.gz\n" % total)
        write(self.d + "/gh/releases.json", json.dumps([published(commit)]))


def published(commit, author="github-actions[bot]", uploader="github-actions[bot]", tag=None):
    """a release as "gh api" shows it"""
    return {"tag_name": tag or "nightly-2030-01-01-" + commit[:10], "draft": False, "author": {"login": author}, "target_commitish": commit,
            "published_at": "2030-01-01T00:00:00Z",
            "assets": [{"id": 1, "name": "rustingstrata-linux-x86-64-v3.tar.gz", "uploader": {"login": uploader}},
                       {"id": 2, "name": "SHA256SUMS", "uploader": {"login": uploader}}]}


def counted():
    """which releases count at all, on every kind of PC: gh and git are stand-ins here"""
    code = """import json, sys, types
sys.path.insert(0, %r); import script_folders, releases
releases.engines.git = lambda *a, **k: types.SimpleNamespace(returncode=0)
releases.gh = lambda *a, **k: json.dumps(json.loads(sys.argv[1])).encode()
print(releases.newest())""" % (ROOT + "/scripts")
    commit, other = "a" * 40, "b" * 40
    ask = lambda r: subprocess.run([sys.executable, "-c", code, json.dumps([r])], capture_output=True, text=True, timeout=60).stdout.strip()
    check("releases: the workflow's own release counts", ask(published(commit)) == commit)
    for what, r in (("made by hand", published(commit, author="somebody")), ("with a file put in by hand", published(commit, uploader="somebody")),
                    ("whose commit was changed by hand", published(other, tag="nightly-2030-01-01-" + commit[:10]))):
        check("releases: one %s does not count" % what, ask(r) == "None", ask(r))


def updates(c):
    first = c.git(c.pc, "rev-parse", "HEAD")
    r = c.tool("rusting", "build")
    check("the program of the PC is compiled", c.has() == (first, "good-v1", ["good-v1"]), r.stdout + r.stderr)
    with open(c.pc + "/runs/build-times.jsonl") as f:
        entry = json.loads(f.read().splitlines()[-1])
    check("how long it took is written down", entry["engine"] == "rusting" and entry["ok"] and entry["kind"] == "first" and entry["seconds"] >= 0, entry)
    second = c.patch("good-v2")
    r = c.tool("update", "rusting")
    check("update: built beside, then code and program move", r.returncode == 0 and c.has() == (second, "good-v2", ["good-v2"]), r.stdout + r.stderr)
    for word, what in (("nobuild", "a build that fails"), ("nostart", "a program that does not start")):
        c.patch(word)
        r = c.tool("update", "rusting")
        got = c.has()
        check("update: %s changes nothing" % what, r.returncode != 0 and got == (second, "good-v2", [word]), (got, r.stdout + r.stderr))
    third = c.patch("good-v3")
    c.tool("update", "rusting")
    check("update: the next good state is taken", c.has()[:2] == (third, "good-v3"))
    write(c.dev + "/notes/a.txt", "a\n")
    docs = c.commit("notes")
    r = c.tool("update", "rusting")
    check("update: same engine source, nothing is compiled", r.returncode == 0 and c.has() == (docs, "good-v3", []), r.stdout + r.stderr)


# a stand-in for ssh: the other PC "good" is at this PC's commit after its update, "old" stays behind, "waits" wants --new-engine
SSH = """#!/bin/sh
for last; do :; done
case "$*" in *busy*) printf 'to=1\\nhead=0\\nwhy=a game runs\\n'; exit 0;; *good*) pc=good;; *old*) pc=old;; *waits*) pc=waits;; *) exit 255;; esac
echo "$pc $last" >> "$SSH_LOG"
case "$last" in
  *rev-parse*) if [ $pc = good ]; then cat "$SSH_HEAD"; else printf '%040d\\n' 0; fi;;
  *) [ $pc = waits ] && exit 3; exit 0;;
esac
"""


def others(c):
    """"update --pcs": the PCs of "cluster pcs" update themselves, and it is said who is not at the same commit"""
    write(c.d + "/bin/ssh", SSH, 0o755)
    next_one = c.patch("good-v9")
    write(c.d + "/head", next_one + "\n")
    env = dict(SSH_LOG=c.d + "/ssh.log", SSH_HEAD=c.d + "/head")
    pools = c.pc + "/runs/pools.json"
    write(pools, json.dumps({"pcs": {"files": "me@good", "helpers": []}, "pools": {}}))
    r = c.tool("update", "rusting", "--pcs", **env)
    with open(c.d + "/ssh.log") as f:
        said = f.read()
    check("update --pcs: this PC, then the other one, which is at the same commit", r.returncode == 0 and c.has()[:2] == (next_one, "good-v9")
          and "bin/bun-engine update" in said and "me@good: the same as here" in r.stdout, r.stdout + r.stderr + said)
    write(pools, json.dumps({"pcs": {"files": "me@good", "helpers": ["me@old", "me@waits", "me@gone"]}, "pools": {}}))
    r = c.tool("update", "rusting", "--pcs", **env)
    check("update --pcs: a PC that is behind, waits for a new engine or does not answer is named, and it ends with an error", r.returncode != 0
          and "not the same state everywhere: me@old, me@waits, me@gone" in r.stdout + r.stderr and "--new-engine" in r.stdout, r.stdout + r.stderr)
    r = c.tool("status", "--json")
    note = json.loads(r.stdout or "{}").get("autoupdate", {}).get("note", "")
    check("... and status keeps the last update and what the other PCs said", "last update: " + next_one[:10] in note and "other PCs: me@good: the same" in note, r.stdout[-2000:] + r.stderr)
    write(pools, json.dumps({"pcs": {"files": "me@busy", "helpers": []}, "pools": {}}))
    code = "import sys; sys.path.insert(0, %r); import script_folders, cli_autoupdate as a; a.bring_others('1' * 40); print(a.notes()['others'], a.info()['note'])" % (c.pc + "/scripts")
    r = subprocess.run([sys.executable, "-c", code], env=dict(c.env, **env), capture_output=True, text=True, timeout=120)
    check("autoupdate: a busy PC is left alone, said, and tried again", "1111111111111111111111111111111111111111 " in r.stdout and "me@busy: waits: a game runs" in r.stdout, r.stdout + r.stderr)
    os.remove(pools)
    r = c.tool("update", "rusting", "--pcs", **env)
    check("update --pcs without other PCs: said, nothing done", r.returncode != 0 and "no other PCs" in r.stdout + r.stderr, r.stdout + r.stderr)


def releases(c):
    if platform.machine() != "x86_64":
        return print("ok   releases: left out, this is no x86-64")
    commit = c.patch("good-v4")
    c.release(commit, "from-release")
    r = c.tool("update", "rusting", BUN_ENGINE_RELEASES="1")
    check("releases on: taken, not compiled", r.returncode == 0 and c.has() == (commit, "from-release", []), r.stdout + r.stderr)
    commit = c.patch("good-v5")
    c.release(commit, "from-release", spoil=True)
    r = c.tool("update", "rusting", BUN_ENGINE_RELEASES="1")
    check("releases: a wrong checksum is refused and it is compiled", c.has() == (commit, "good-v5", ["good-v5"]), r.stdout + r.stderr)
    commit = c.patch("good-v6")
    c.release(commit, "from-release")
    r = c.tool("update", "rusting")
    check("releases off (the standard): compiled", c.has() == (commit, "good-v6", ["good-v6"]), r.stdout + r.stderr)


def by_itself(c):
    old, program, _ = c.has()  # as the checks before left the PC; what cargo compiled for them is read and done with
    commit = c.patch("good-v7")
    newer = c.patch("good-v8")
    c.release(commit, "unused")
    r = c.tool("autoupdate", "run")
    check("autoupdate: off until it is switched on", "autoupdate: off" in r.stdout and c.has() == (old, program, []), r.stdout + r.stderr)
    c.tool("autoupdate", "on")
    busy = subprocess.Popen(["bash", "-c", "exec -a llama-server sleep 60"])
    time.sleep(0.3)
    r = c.tool("autoupdate", "run")
    busy.kill()
    busy.wait()
    check("autoupdate: waits while a model runs", "llama-server runs" in r.stdout and c.has() == (old, program, []), r.stdout + r.stderr)
    note = c.pc + "/runs/rusting/target/release/bun-engine-build.json"
    with open(note) as f:
        kept = f.read()
    write(note, json.dumps(dict(json.loads(kept), key="0" * 64)))  # as after a "git pull" without a build
    r = c.tool("autoupdate", "run")
    check("autoupdate: a program older than the code waits for the user", "is not made of this code" in r.stdout and c.has() == (old, program, []), r.stdout + r.stderr)
    write(note, kept)
    r = c.tool("autoupdate", "run")
    check("autoupdate: goes to the released commit, not beyond", r.returncode == 0 and c.has() == (commit, "good-v7", ["good-v7"]) and commit != newer, r.stdout + r.stderr)
    stopped(c, commit)
    c.tool("autoupdate", "off")
    r = c.tool("autoupdate", "run")
    check("autoupdate off: nothing happens", "off" in r.stdout and c.has()[0] == commit, r.stdout)
    path = c.pc + "/runs/cli/autoupdate.json"
    with open(path) as f:
        chosen = json.load(f)
    write(path, json.dumps({k: v for k, v in chosen.items() if k != "on"}))
    r = c.tool("autoupdate")
    check("... a PC that updated itself and never chose goes on", "updated" in chosen and r.stdout.startswith("autoupdate: on"), r.stdout)
    write(path, json.dumps({k: v for k, v in chosen.items() if k not in ("on", "updated")}))
    r = c.tool("autoupdate")
    check("... one that never did is off", r.stdout.startswith("autoupdate: off"), r.stdout)
    write(path, json.dumps(chosen))
    c.tool("autoupdate", "on")
    other, pin = c.engine("newer")
    c.git(c.dev, "update-index", "--cacheinfo", "160000,%s,third_party/rustingstrata" % pin)
    c.release(c.commit("another engine version"), "unused")
    r = c.tool("autoupdate", "run")
    check("autoupdate: another engine version waits for the user", "another version of rustingstrata" in r.stdout and c.has() == (commit, "good-v7", []), r.stdout + r.stderr)
    notes = c.pc + "/runs/cli/autoupdate.json"
    write(notes, json.dumps({"on": True}))  # as a day later: only the choice is left
    c.tool("autoupdate", "auto")
    with open(notes) as f:
        said = f.read()
    check("autoupdate: also when it is asked by itself, another engine version is not taken", "another version of rustingstrata" in said and c.has() == (commit, "good-v7", []), said)


def stopped(c, commit):
    """a model that starts while it compiles ends the build"""
    c.release(c.patch("slow"), "unused")
    p = subprocess.Popen([sys.executable, c.pc + "/bin/bun-engine", "autoupdate", "run"], env=c.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    end = time.time() + 60
    while not os.path.exists(c.calls) and time.time() < end and p.poll() is None:
        time.sleep(0.1)
    start = time.time()
    busy = subprocess.Popen(["bash", "-c", "exec -a llama-server sleep 60"])
    out = p.communicate(timeout=120)[0]
    busy.kill()
    busy.wait()
    check("autoupdate: a model that starts ends the build, nothing changes", "stopped" in out and time.time() - start < 40 and c.has() == (commit, "good-v7", ["slow"]), out)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def door(c):
    """(process, the words it was started with) of the front door that "start door" runs in the PC's folder; (0, "") without one"""
    try:
        with open(c.pc + "/runs/cli/door.json") as f:
            pid = json.load(f)["pid"]
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            return pid, f.read().decode().replace("\0", " ")
    except (OSError, ValueError, KeyError):
        return 0, ""


def wait_until(what, seconds=90):
    end = time.time() + seconds
    while time.time() < end:
        got = what()
        if got:
            return got
        time.sleep(0.3)
    return what()


def end_watchers(c):
    for pid in os.listdir("/proc"):
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                words = f.read().decode(errors="replace")
        except OSError:
            continue
        if c.pc in words and "autoupdate\0watch" in words:
            os.kill(int(pid), signal.SIGKILL)


def release_of(c, word, door_broken=None):
    """a new released commit with that engine; door_broken: True breaks the front door's start in it, False mends it"""
    file = c.dev + "/scripts/servers/door.py"
    if door_broken is not None:
        with open(file) as f:
            text = f.read().replace("\n    sys.exit(3)  # broken", "")
        head = "def main(argv=None):"
        write(file, text.replace(head, head + "\n    sys.exit(3)  # broken") if door_broken else text)
    commit = c.patch(word)
    c.release(commit, "unused")
    return commit


def servers(c):
    """unused servers do not stand in the way: they are started again, with the old state if the new one fails; without the web page, too"""
    c.tool("rusting", "build")
    old, program = c.has()[:2]
    port = free_port()
    c.tool("autoupdate", "on", BUN_ENGINE_AUTOUPDATE="0")  # no watcher: these runs are asked for by hand
    r = c.tool("start", "door", "--port", str(port), "--wait", "123", BUN_ENGINE_AUTOUPDATE="0")
    first = door(c)
    check("the front door runs", r.returncode == 0 and "--wait 123" in first[1], r.stdout + r.stderr)
    commit = release_of(c, "good-v9", door_broken=True)
    r = c.tool("autoupdate", "run")
    check("autoupdate: a server that nothing has watched blocks", "nothing has watched" in r.stdout and door(c)[0] == first[0] and c.has()[0] == old, r.stdout + r.stderr)
    watch = c.pc + "/runs/cli/autoupdate.watch.json"
    write(watch, json.dumps({"at": time.time() + 30, "used": 0}))  # watched for long, without any use
    time.sleep(2.5)
    with socket.create_connection(("127.0.0.1", port)):
        r = c.tool("autoupdate", "run")
    check("autoupdate: an open connection blocks", "connection open" in r.stdout and door(c)[0] == first[0] and c.has()[0] == old, r.stdout + r.stderr)
    time.sleep(2.5)  # the door counted that as use
    write(watch, json.dumps({"at": time.time() + 60, "used": 0}))
    r = c.tool("autoupdate", "run")
    after = door(c)
    check("autoupdate: a server that does not come up brings the old state back", r.returncode != 0 and c.has()[:2] == (old, program) and after[0] not in (0, first[0])
          and "--wait 123" in after[1], (r.stdout + r.stderr, after))
    by_the_watcher(c, port)
    terminal(c, port)


def by_the_watcher(c, port):
    """no web page: the process beside the server updates"""
    c.tool("stop", "door")
    write(c.pc + "/runs/cli/autoupdate.json", json.dumps({"on": True}))  # as a day later: only the choice is left
    commit = release_of(c, "good-v10", door_broken=False)
    r = c.tool("start", "door", "--port", str(port), "--wait", "123", STRATA_MINE="a b", MY_KEY="secret-0123456789")
    first = door(c)
    done = wait_until(lambda: c.git(c.pc, "rev-parse", "HEAD") == commit and door(c)[0] not in (0, first[0]) and door(c))
    notes = c.pc + "/runs/cli/autoupdate.json"
    wait_until(lambda: "updated to" in open(notes).read(), 30)
    check("autoupdate: without the web page, the unused server is updated and runs again with its options", done and "--wait 123" in done[1] and c.has()[1] == "good-v10",
          (r.stdout + r.stderr, first, door(c), open(notes).read()))
    with open("/proc/%d/environ" % door(c)[0], "rb") as f:
        env = f.read().split(b"\0")
    state = c.pc + "/runs/cli/"
    on_disk = b"".join(open(state + x, "rb").read() for x in os.listdir(state) if os.path.isfile(state + x))
    check("autoupdate: it runs again with your variables, and no key is written down", b"STRATA_MINE=a b" in env and b"MY_KEY=secret-0123456789" in env
          and b"secret-0123456789" not in on_disk, sorted(x.split(b"=")[0] for x in env))
    r = c.tool("stop", "door")
    check("autoupdate: the server it started again ends when asked", "stopped" in r.stdout and "killing" not in r.stdout, r.stdout + r.stderr)


def terminal(c, port):
    """a server in a terminal could not be started again"""
    c.tool("autoupdate", "off")
    end_watchers(c)
    write(c.pc + "/runs/cli/autoupdate.json", json.dumps({"on": True}))
    p = subprocess.Popen([sys.executable, c.pc + "/bin/bun-engine", "door", "--port", str(port)], env=c.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_until(lambda: os.path.exists(c.pc + "/runs/cli/door.json"), 30)
    release_of(c, "good-v11")
    write(c.pc + "/runs/cli/autoupdate.watch.json", json.dumps({"at": time.time() + 30, "used": 0}))
    r = c.tool("autoupdate", "run")
    check("autoupdate: a server in a terminal blocks", "runs in a terminal" in r.stdout and p.poll() is None, r.stdout + r.stderr)
    p.kill()
    p.wait()


ENGINE = """
import http.server, json, os, sys, threading, time
sys.path.insert(0, sys.argv[1] + "/scripts")
sys.path.insert(0, sys.argv[1] + "/scripts/cli")
import script_folders, cli_idle
said = {}

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = {"status": "ok"} if self.path == "/health" else said.get("stats") if self.path == "/api/stats" else None
        self.send_response(200 if body is not None else 404)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=s.serve_forever, daemon=True).start()
of = {"url": "http://127.0.0.1:%d" % s.server_port, "time": 0, "pid": os.getpid(), "environment": {"names": [], "kept": {}}}
for said["stats"] in ({"live_prompt": 0, "state": "idle", "recent": [{"at": 5}]}, {"live_prompt": 9, "state": "generating"}, None):
    print(cli_idle.state_reason("qwen", of) or "unused")
print(cli_idle.state_reason("harness", of))
said["stats"] = {"live_prompt": 0, "state": "idle", "recent": [{"at": 5}]}
print(cli_idle.last_asked("qwen", of))
import subprocess  # as a launcher leaves it: a value rewritten, a variable added, one taken away
p = subprocess.Popen(["sleep", "30"], env={"STRATA_MINE": "a b", "LD_LIBRARY_PATH": "/cuda:/mine", "STRATA_ADDED": "1"})
time.sleep(0.3)
noted = {"names": ["STRATA_MINE", "LD_LIBRARY_PATH", "RUSTING_MODEL"], "kept": {"LD_LIBRARY_PATH": "/mine", "RUSTING_MODEL": "/m.gguf"}}
print(json.dumps(cli_idle.environment({"pid": p.pid, "environment": noted})))
print(cli_idle.environment({"pid": p.pid, "environment": {"names": ["HF_TOKEN"], "kept": {}}})[1])
print(cli_idle.environment({"pid": p.pid})[1])
p.kill()
"""


REVIEW = """
import contextlib, errno, os, sys, tempfile
sys.path.insert(0, sys.argv[1] + "/scripts")
sys.path.insert(0, sys.argv[1] + "/scripts/cli")
import script_folders, cli_short, cli_idle, cli_autoupdate, cli_build, cli_update, pools_server

words = ["--engine", "strata", "--gpu", "1", "--game", "mygame", "--", "--muse"]
cli_short.six(["start", "share"] + words)
print("A", cli_short.TYPED["share"] == words)

done = {"back": 0}
def fake_start(plan):
    try:
        with cli_update.only_one():
            print("B lock: free")
    except SystemExit:
        print("B lock: held")
    return ["door"]
def fake_back(*a):
    done["back"] += 1
    return []
cli_idle.busy, cli_idle.running = (lambda *a: ""), (lambda: {})
cli_autoupdate.start, cli_autoupdate.stop, cli_autoupdate.go_back = fake_start, (lambda plan: None), fake_back
for head, changes in ((("newer", "refs/heads/main"), ""), (("abc", "refs/heads/mine"), ""), (("abc", "refs/heads/main"), "changes"), (("abc", "refs/heads/main"), "")):
    cli_update.here, cli_update.own_changes, done["back"] = (lambda: head), (lambda: changes), 0
    try:
        cli_autoupdate.restart("abc", "old", [])
    except SystemExit:
        print("B back", done["back"])

for card in ("busy", "loading", None, "ready", "waiting"):
    cli_idle.share_card, cli_idle.health, cli_idle.gate_quiet, cli_idle.environment = (lambda: card), (lambda *a: "ready"), (lambda s: 1000), (lambda s: ({}, ""))
    print("C", card, "blocks" if cli_idle.state_reason("share", {"url": ""}) else "free")

import importlib
importlib.reload(cli_autoupdate)
d = tempfile.mkdtemp()
os.makedirs(d + "/old/dir")
open(d + "/old/file", "w").write("old")
open(d + "/old/dir/lib", "w").write("old lib")
os.makedirs(d + "/dir")
open(d + "/dir/lib", "w").write("new")
open(d + "/file", "w").write("new")
real = os.rename
def across(a, b):
    if str(a).startswith(d + "/old"):
        raise OSError(errno.EXDEV, "another file system")
    return real(a, b)
os.rename = across
cli_update.git = lambda *a, **k: (0, "")
lost = cli_autoupdate.go_back("x", [(d + "/file", d + "/old/file"), (d + "/dir", d + "/old/dir")])
os.rename = real
print("D", lost == [] and open(d + "/file").read() == "old" and open(d + "/dir/lib").read() == "old lib")

desk = pools_server.Desk({}, {"m": True}, set(), {}, None, set(), {}, {}, None)
desk.asked -= 100
before = desk.quiet()
desk.count("m", 1)
during = desk.quiet()
desk.count("m", -1)
print("E", before >= 100 and during == 0 and desk.quiet() < 5)

import binaries, engines, shutil
noted = []
cli_build.call, cli_build.need_submodule, engines.checkout, shutil.which = (lambda *a, **k: None), (lambda *a: None), (lambda *a: None), (lambda x: "/bin/true")
binaries.write_note = lambda name, any_cpu, sm75=False: noted.append((name, any_cpu))
binaries.timed, binaries.drop_note = (lambda *a: contextlib.nullcontext()), (lambda *a: None)
cli_build.compile_llama([])
binaries.read_note = lambda name, folder=None: None
cli_autoupdate.ENGINES = {"llama": {"built": lambda: True}}
print("F", noted == [("llama.cpp", False)] and cli_autoupdate.behind() == ["llama"])
"""


def reviewed(c):
    """what a review found"""
    r = subprocess.run([sys.executable, "-c", REVIEW, c.pc], env=c.env, capture_output=True, text=True, timeout=120)
    got = r.stdout.splitlines()
    check("start share keeps its options for a restart", "A True" in got, r.stdout + r.stderr)
    check("a restart keeps other updates out, and takes back only what is as it left it",
          [x for x in got if x.startswith("B")] == ["B lock: held", "B back 0"] * 3 + ["B lock: held", "B lock: held", "B back 1"], r.stdout + r.stderr)
    check("share blocks while its card is busy, loading or unknown", [x for x in got if x.startswith("C")] == ["C busy blocks", "C loading blocks", "C None blocks", "C ready free", "C waiting free"], r.stdout + r.stderr)
    check("programs come back also from another file system", "D True" in got, r.stdout + r.stderr)
    check("the gate of pool and share says how long nobody asked", "E True" in got, r.stdout + r.stderr)
    check("llama.cpp is always noted, and without a note it waits", "F True" in got, r.stdout + r.stderr)


def told(c):
    """what counts as unused, by an engine's own account"""
    r = subprocess.run([sys.executable, "-c", ENGINE, c.pc], env=c.env, capture_output=True, text=True, timeout=60)
    got = r.stdout.splitlines()
    check("an engine: idle is unused, writing is not, silence is not; harness never; it says when it was last asked",
          len(got) == 8 and got[0] == "unused" and "at work" in got[1] and "does not say" in got[2] and "cannot" not in got[3] and "nobody can tell" in got[3] and got[4] == "5",
          r.stdout + r.stderr)
    check("a restart gets your variables back, not what a launcher added; else it says why not",
          len(got) == 8 and json.loads(got[5]) == [{"STRATA_MINE": "a b", "LD_LIBRARY_PATH": "/mine", "RUSTING_MODEL": "/m.gguf"}, ""] and "HF_TOKEN" in got[6]
          and "before this version" in got[7], r.stdout + r.stderr)


def own(c):
    c.tool("autoupdate", "off")
    with open(c.pc + "/bin/bun-engine", "a") as f:
        f.write("# mine\n")
    write(c.dev + "/notes/b.txt", "b\n")
    commit = c.commit("more notes")
    old = c.git(c.pc, "rev-parse", "HEAD")
    r = c.tool("update", "rusting")
    check("update: another engine version changes nothing without --new-engine, and ends with 3", r.returncode == 3 and c.has()[0] == old and not c.has()[2], r.stdout + r.stderr)
    r = c.tool("update", "rusting", "--new-engine")
    check("update with changes of your own: says so and works in place, as before", "built in place" in r.stdout and c.has()[0] == commit, r.stdout + r.stderr)


def main():
    with tempfile.TemporaryDirectory() as d:
        c = Copy(d)
        c.build()
        updates(c)
        counted()
        releases(c)
        others(c)
        by_itself(c)
        own(c)
    with tempfile.TemporaryDirectory() as d:
        c = Copy(d)
        c.build(engine_port=free_port())
        told(c)
        reviewed(c)
        try:
            servers(c)
        finally:
            c.tool("stop", "door")
            end_watchers(c)
    print("%d failed" % bad if bad else "all checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
