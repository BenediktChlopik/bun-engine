#!/usr/bin/env python3
"""scripts/update_engine.py on a made-up repository with one engine from a local "upstream": a newer version with our patches as
they are, with a patch written anew, with a clash, with our change taken over upstream, and with a build that fails. Needs git 2.40
or newer only; no network."""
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
    patch = top + "/patches/llama.cpp/01-ours.patch"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "BUN_ENGINE_"))}
    env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="protocol.file.allow", GIT_CONFIG_VALUE_0="always", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t",
               PYTHONDONTWRITEBYTECODE="1")

    def run(*cmd):
        return subprocess.run(cmd, cwd=top if os.path.isdir(top) else d, env=env, capture_output=True, text=True)

    def git(folder, *args):
        r = run("git", "-C", folder, *args)
        assert r.returncode == 0, (args, r.stderr)
        return r.stdout.strip()

    def read(path):
        with open(path) as f:
            return f.read()

    def release(number, text):
        """a new version upstream that changes one line"""
        rows = read(up + "/a.txt").split("\n")
        rows[number] = text
        with open(up + "/a.txt", "w") as f:
            f.write("\n".join(rows))
        git(up, "commit", "-qam", text)
        return git(up, "rev-parse", "HEAD")

    def update(*args):
        return run(sys.executable, "scripts/update_engine.py", *args)

    def pin():
        return git(top, "ls-files", "-s", "third_party/llama.cpp").split()[1]

    def applies(commit):
        """the patch as it is now puts our line on that version"""
        work = d + "/try"
        shutil.rmtree(work, ignore_errors=True)
        git(d, "clone", "-q", up, work)
        git(work, "checkout", "-q", commit)
        r = run("git", "-C", work, "apply", patch)
        return r.returncode == 0 and "\nours\n" in read(work + "/a.txt")

    os.makedirs(up)
    git(up, "init", "-q", "-b", "master")
    with open(up + "/a.txt", "w") as f:
        f.write("".join("line %d\n" % i for i in range(40)))
    git(up, "add", "a.txt")
    git(up, "commit", "-qm", "1")
    start = git(up, "rev-parse", "HEAD")
    os.makedirs(top + "/scripts")
    os.makedirs(top + "/patches/llama.cpp")
    os.makedirs(top + "/third_party/llama.cpp")
    for script in ("engines.py", "update_engine.py"):
        shutil.copy(ROOT + "/scripts/" + script, top + "/scripts")
    git(top, "init", "-q", "-b", "main")
    rows = read(up + "/a.txt").split("\n")
    rows[10] = "ours"
    with open(up + "/a.txt", "w") as f:
        f.write("\n".join(rows))
    with open(patch, "w") as f:
        f.write("Why we change this line.\n\n" + git(up, "diff") + "\n")
    git(up, "checkout", "-q", "a.txt")
    with open(top + "/.gitmodules", "w") as f:
        f.write('[submodule "third_party/llama.cpp"]\n\tpath = third_party/llama.cpp\n\turl = %s\n' % up)
    with open(top + "/.gitignore", "w") as f:
        f.write("runs/\n")
    git(top, "add", ".gitignore", ".gitmodules", "scripts", "patches")
    git(top, "update-index", "--add", "--cacheinfo", "160000,%s,third_party/llama.cpp" % start)
    git(top, "commit", "-qm", "start")
    original = read(patch)

    r = update("--matrix")
    check("up to date: nothing in the matrix", r.returncode == 0 and r.stdout.strip() == "[]", r.stdout + r.stderr)
    far = release(30, "far away")
    r = update("--matrix")
    check("behind: the engine is in the matrix", r.stdout.strip() == '["llama.cpp"]', r.stdout + r.stderr)
    r = update()
    check("the list says behind", r.returncode == 0 and "behind" in r.stdout, r.stdout + r.stderr)

    r = update("llama.cpp", "--no-build")
    check("a change far away: recorded, patch as it was", r.returncode == 0 and pin() == far and read(patch) == original, r.stdout + r.stderr)

    near = release(12, "near our change")
    check("(the old patch does not apply there as it is)", not applies(near))
    r = update("llama.cpp", "--no-build")
    check("a change next to ours: patch written anew, its text kept", r.returncode == 0 and pin() == near and "written anew" in r.stdout
          and read(patch).startswith("Why we change this line.") and applies(near), r.stdout + r.stderr + read(patch))

    good = read(patch)
    clash = release(10, "upstream's own")
    r = update("llama.cpp", "--no-build")
    check("a clash: exit 2, nothing changed", r.returncode == 2 and "clashes" in r.stderr and pin() == near and read(patch) == good, r.stdout + r.stderr)

    taken = release(10, "ours")
    r = update("llama.cpp")  # with build: there is no bin/bun-engine here, so it fails
    check("a build that fails: exit 2, nothing changed", r.returncode == 2 and pin() == near and read(patch) == good, r.stdout + r.stderr)
    r = update("llama.cpp", "--no-build")
    check("upstream has our change: the patch goes", r.returncode == 0 and pin() == taken and not os.path.exists(patch), r.stdout + r.stderr)

    r = update("llama.cpp", "--to", start, "--no-build")
    check("--to moves to a named version", r.returncode == 0 and pin() == start, r.stdout + r.stderr)

    with open(top + "/.gitmodules", "a") as f:
        f.write("\tfollow = off\n")
    r, by_hand = update("--matrix"), update()
    check("follow = off: not in the matrix, the list says so", r.stdout.strip() == "[]" and "behind (the daily job leaves it alone)" in by_hand.stdout, r.stdout + by_hand.stdout + by_hand.stderr)
    with open(top + "/.gitmodules") as f:
        text = f.read()
    with open(top + "/.gitmodules", "w") as f:
        f.write(text.replace("follow = off", "follow = releases"))
    git(up, "tag", "v1.9.0", start)
    r = update("--matrix")
    check("follow = releases: at the newest one, nothing to do, though the branch is ahead", r.returncode == 0 and r.stdout.strip() == "[]", r.stdout + r.stderr)
    git(up, "tag", "-a", "v1.10.0", "-m", "x", far)
    git(up, "tag", "v2.0.0-rc1", near)
    r = update("--matrix")
    check("... 1.10 is newer than 1.9, a release candidate does not count", r.stdout.strip() == '["llama.cpp"]', r.stdout + r.stderr)
    with open(patch, "w") as f:
        f.write(original)
    r = update("llama.cpp", "--no-build")
    check("... and the engine moves to it", r.returncode == 0 and pin() == far and applies(far), r.stdout + r.stderr)

sys.exit("update_engine_check: %d failed" % len(failed) if failed else 0)
