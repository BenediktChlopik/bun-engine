#!/usr/bin/env python3
"""scripts/engines.py on a made-up repository with one engine from a local "upstream": fetched and patched, edits saved by the
build and by the commit hook, patched anew when the version moves, clashes left for a person. Needs git only; no network."""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


with tempfile.TemporaryDirectory() as d:
    up, top = d + "/upstream", d + "/repo"
    engine, built = top + "/third_party/llama.cpp", top + "/runs/llama.cpp"
    local = top + "/patches/llama.cpp/zz-local.patch"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "BUN_ENGINE_"))}
    env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="protocol.file.allow", GIT_CONFIG_VALUE_0="always", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t",
               PYTHONDONTWRITEBYTECODE="1")

    def run(*cmd, **more):
        return subprocess.run(cmd, cwd=top if os.path.isdir(top) else d, env=dict(env, **more), capture_output=True, text=True)

    def git(folder, *args):
        r = run("git", "-C", folder, *args)
        assert r.returncode == 0, (args, r.stderr)
        return r.stdout.strip()

    def build(**more):
        return run(sys.executable, "-c", "import sys; sys.path.insert(0, 'scripts'); import engines; engines.ready('llama.cpp'); "
                   "engines.checkout('llama.cpp', %r)" % built, **more)

    def read(path):
        with open(path) as f:
            return f.read()

    def line(path, number, text):
        rows = read(path).split("\n")
        rows[number] = text
        with open(path, "w") as f:
            f.write("\n".join(rows))

    def release(number, text):
        """a new version upstream, and the repository moves to it, as after "git pull" with the GitHub job's commit"""
        line(up + "/a.txt", number, text)
        git(up, "commit", "-qam", text)
        new = git(up, "rev-parse", "HEAD")
        git(top, "update-index", "--cacheinfo", "160000,%s,third_party/llama.cpp" % new)
        git(top, "commit", "-q", "--no-verify", "-m", "engine update")  # a pull runs no commit hook either
        return new

    def note(text):
        with open(top + "/NOTES", "a") as f:
            f.write(text + "\n")

    # upstream, and a repository that records its first version and has one patch for it
    os.makedirs(up)
    git(up, "init", "-q", "-b", "master")
    with open(up + "/a.txt", "w") as f:
        f.write("".join("line %d\n" % i for i in range(40)))
    git(up, "add", "a.txt")
    git(up, "commit", "-qm", "1")
    os.makedirs(top + "/scripts")
    os.makedirs(top + "/patches/llama.cpp")
    shutil.copy(ROOT + "/scripts/engines.py", top + "/scripts")
    git(top, "init", "-q", "-b", "main")
    line(up + "/a.txt", 2, "ours")
    with open(top + "/patches/llama.cpp/01-ours.patch", "w") as f:
        f.write(git(up, "diff") + "\n")
    git(up, "checkout", "-q", "a.txt")
    with open(top + "/.gitmodules", "w") as f:
        f.write('[submodule "third_party/llama.cpp"]\n\tpath = third_party/llama.cpp\n\turl = %s\n\tshallow = true\n\tignore = dirty\n' % up)
    with open(top + "/.gitignore", "w") as f:
        f.write("runs/\n")
    os.makedirs(engine)
    git(top, "add", ".gitignore", ".gitmodules", "scripts", "patches")
    git(top, "update-index", "--add", "--cacheinfo", "160000,%s,third_party/llama.cpp" % git(up, "rev-parse", "HEAD"))
    git(top, "commit", "-qm", "start")

    r = build(BUN_ENGINE_SYNC="0")
    check("BUN_ENGINE_SYNC=0 leaves third_party alone, the build copy is patched", r.returncode == 0 and not os.path.exists(engine + "/a.txt")
          and "\nours\n" in read(built + "/a.txt"), r.stderr)
    r = build()
    check("first build: the folder is there and patched", r.returncode == 0 and "\nours\n" in read(engine + "/a.txt"), r.stderr)
    check("first build: the commit hook is installed", os.access(top + "/.git/hooks/pre-commit", os.X_OK), r.stderr)
    check("nothing edited: no saved patch, nothing to commit", not os.path.exists(local) and git(top, "status", "--porcelain") == "", git(top, "status"))

    line(engine + "/a.txt", 20, "mine")
    with open(engine + "/new.txt", "w") as f:
        f.write("a new file\n")
    r = build()
    check("edits and new files are saved and built", r.returncode == 0 and "+mine" in read(local) and "+a new file" in read(local)
          and "+ours" not in read(local) and "mine" in read(built + "/a.txt") and read(built + "/new.txt") == "a new file\n", r.stderr)
    before = os.stat(built + "/a.txt").st_mtime_ns
    build()
    check("nothing changed: the build copy is not touched", os.stat(built + "/a.txt").st_mtime_ns == before)

    note("1")
    git(top, "add", "NOTES")
    git(top, "commit", "-qm", "notes")
    line(engine + "/a.txt", 21, "later")
    note("2")
    r = run("git", "commit", "-qam", "my change")
    check("a commit without a build holds the edits", r.returncode == 0 and "+later" in git(top, "show", "HEAD:patches/llama.cpp/zz-local.patch"), r.stdout + r.stderr)

    new = release(35, "upstream 2")
    note("3")
    r = run("git", "commit", "-qam", "more notes")
    check("git commit -a before the next build keeps the newer version", r.returncode == 0 and new in git(top, "ls-tree", "HEAD", "third_party/llama.cpp"), r.stdout + r.stderr + git(top, "log", "--stat", "-3"))
    r = build()
    text = read(engine + "/a.txt")
    check("a newer version: patch and edits are on it", r.returncode == 0 and all(x in text for x in ("ours", "mine", "later", "upstream 2"))
          and git(engine, "rev-parse", "HEAD") == new and "upstream 2" in read(built + "/a.txt"), r.stderr + text)

    line(engine + "/a.txt", 10, "not built yet")
    release(36, "upstream 3")
    r = build()
    text = read(engine + "/a.txt")
    check("edits made before the newer version was built are kept", r.returncode == 0 and "not built yet" in text and "upstream 3" in text
          and "+not built yet" in read(local), r.stderr + text)

    release(20, "upstream changes my line")
    r = build()
    text = read(engine + "/a.txt")
    check("a clash stops the build and marks the place", r.returncode != 0 and "clash" in r.stderr and "<<<<<<<" in text and "mine" in text, r.stderr + text)
    r = build()
    check("... and goes on stopping it until resolved", r.returncode != 0 and "<<<<<<<" in r.stderr, r.stderr)
    rows = read(engine + "/a.txt").split("\n")
    a, b = next(i for i, x in enumerate(rows) if x.startswith("<<<<<<<")), next(i for i, x in enumerate(rows) if x.startswith(">>>>>>>"))
    rows[a:b + 1] = ["mine, resolved"]
    with open(engine + "/a.txt", "w") as f:
        f.write("\n".join(rows))
    r = build()
    check("resolved: saved and built", r.returncode == 0 and "+mine, resolved" in read(local) and "mine, resolved" in read(built + "/a.txt"), r.stderr)

    with open(top + "/patches/llama.cpp/02-pulled.patch", "w") as f:  # a patch that "git pull" brought
        f.write("--- a/a.txt\n+++ b/a.txt\n@@ -30,3 +30,3 @@\n line 29\n-line 30\n+pulled\n line 31\n")
    line(engine + "/a.txt", 5, "unsaved")
    r = build()
    text = read(engine + "/a.txt")
    check("new patches in the repository are put on, edits stay", r.returncode == 0 and "pulled" in text and "unsaved" in text and "+pulled" not in read(local), r.stderr + text)

    git(engine, "checkout", "-q", "a.txt")
    os.remove(engine + "/new.txt")
    for name in ("01-ours.patch", "02-pulled.patch"):
        r = run("git", "-C", engine, "apply", top + "/patches/llama.cpp/" + name)
        assert r.returncode == 0, r.stderr
    r = build()
    check("edits undone: the saved patch goes", r.returncode == 0 and not os.path.exists(local), r.stderr)

    r = run(sys.executable, "scripts/engines.py")
    check("the list names version and patches", r.returncode == 0 and "llama.cpp" in r.stdout and "2 patches" in r.stdout, r.stdout + r.stderr)

sys.exit("engines_check: %d failed" % len(failed) if failed else 0)
