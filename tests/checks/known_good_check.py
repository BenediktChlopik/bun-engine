#!/usr/bin/env python3
"""bin/bun-engine known-good (scripts/tools/known_good.py): which version ran on this card here and elsewhere, and the choice to fall back to.
"origin" is a bare repository in a temporary folder reached over file://, nvidia-smi and gh are stand-ins, and git may use no other way out. No GPU, no model."""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="known-good-")
STATE, ORIGIN, CLONE = TMP + "/cli", TMP + "/origin.git", TMP + "/clone"
KG = TMP + "/known-good.jsonl"
CARD = "NVIDIA GeForce RTX 2060"
os.environ.update(BUN_ENGINE_STATE=STATE, RUSTING_DIR=TMP + "/rusting", BUN_ENGINE_AUTOUPDATE="0", BUN_ENGINE_BUILD_TIMES=TMP + "/build-times.jsonl",
                  BUN_ENGINE_KNOWN_GOOD=KG, BUN_ENGINE_RUN_OK_SECONDS="100", PATH=TMP + "/bin:" + os.environ["PATH"],
                  GIT_ALLOW_PROTOCOL="file", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
for name in ("GIT_SSH", "GIT_SSH_COMMAND", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
    os.environ.pop(name, None)
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import telemetry  # noqa: E402
import known_good  # noqa: E402

A = "a" * 40  # stand-in bun-engine commits
B = "b" * 40
ELSE = "c" * 40
OTHER_ID = "0" * 32
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def stub(name, text):
    os.makedirs(TMP + "/bin", exist_ok=True)
    with open(TMP + "/bin/" + name, "w") as f:
        f.write(text)
    os.chmod(TMP + "/bin/" + name, 0o755)


def git(folder, *words):
    return subprocess.run(["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@invalid", "-c", "commit.gpgsign=false", *words],
                          capture_output=True, text=True, check=True).stdout.strip()


def setup():
    os.makedirs(STATE, exist_ok=True)
    stub("nvidia-smi", "#!/bin/sh\necho '%s'\n" % CARD)  # whatever it is asked, it names the card
    stub("gh", "#!/bin/sh\nexit 1\n")  # no release lookup reaches GitHub
    subprocess.run(["git", "init", "-q", "--bare", ORIGIN], check=True)
    subprocess.run(["git", "init", "-q", CLONE], check=True)
    with open(CLONE + "/f", "w") as f:
        f.write("x")
    git(CLONE, "add", "-A")
    git(CLONE, "commit", "-qm", "one")
    git(CLONE, "branch", "-M", "main")
    git(CLONE, "remote", "add", "origin", ORIGIN)
    git(CLONE, "push", "-q", "origin", "main")
    known_good.ROOT = CLONE  # git runs in the throwaway checkout, whose origin is the bare repository
    telemetry.settings = lambda: {"id": "f" * 32}  # our own telemetry branch, to be skipped when reading others


def other_branch(entries):
    """another installation writes its telemetry.json (only a known_good list) to its telemetry branch on origin, by plumbing, as telemetry_send does"""
    data = json.dumps({"format": 1, "metrics": {"known_good": entries}}).encode()
    blob = subprocess.run(["git", "-C", CLONE, "hash-object", "-w", "--stdin"], input=data, capture_output=True, check=True).stdout.decode().strip()
    tree = subprocess.run(["git", "-C", CLONE, "mktree"], input=("100644 blob %s\ttelemetry.json\n" % blob).encode(), capture_output=True, check=True).stdout.decode().strip()
    commit = git(CLONE, "commit-tree", tree, "-m", "telemetry")
    subprocess.run(["git", "-C", CLONE, "push", "-q", "origin", commit + ":refs/heads/telemetry/" + OTHER_ID], check=True, capture_output=True)


def run():
    setup()

    # --- the record of this machine
    known_good.record(A, CARD, 200, ok=True)
    known_good.record(A, CARD, 200, ok=True)  # run-ok is written at most once per (commit, card)
    known_good.record(B, CARD, 5, ok=False)  # a failed run is not "good"
    known_good.record(A, "NVIDIA GeForce GTX 1660", 200, ok=True)  # another card does not count for this one
    check("run-ok written once", sum(1 for line in open(KG) if '"commit": "%s"' % A in line and '"ok": true' in line and CARD in line) == 1)
    check("local_good is this card's ok versions", known_good.local_good(CARD) == [A])

    # --- the release name, without asking GitHub
    known_good.record(B, CARD, 200, ok=True, release="nightly-2027-01-02-" + B[:10])
    check("release_for reads the written release", known_good.release_for(B) == "nightly-2027-01-02-" + B[:10])

    # --- what "telemetry" carries: no pc, name or path
    summ = known_good.summary()
    check("summary has both ok versions, newest first", [e["commit"] for e in summ] == [B, A])
    check("summary names no pc", all("pc" not in e for e in summ) and all(set(e) == {"commit", "release", "card", "time"} for e in summ))

    # --- what other machines learned, read from origin
    other_branch([{"commit": ELSE, "release": None, "card": CARD, "time": "2027-01-02T12:00:00+0000"},
                  {"commit": "d" * 40, "release": None, "card": "NVIDIA GeForce GTX 1660", "time": "2027-01-02T12:00:00+0000"}])
    check("elsewhere_good reads this card from origin", known_good.elsewhere_good(CARD) == [ELSE])

    # --- the choice: someone else's first, then this machine's; avoid is left out
    check("candidates prefer elsewhere, then local", known_good.candidates(CARD) == [ELSE, B, A])
    check("pick is the best one", known_good.pick(CARD) == ELSE)
    check("avoid skips a version", known_good.pick(CARD, avoid={ELSE}) == B)

    # --- run-ok is noticed only after serving long enough with no fault
    os.remove(KG)
    known_good._set_watch({})
    head = known_good.current_commit()
    check("current_commit is the checkout's HEAD", bool(head) and len(head) == 40)
    with open(STATE + "/qwen.log", "w") as f:
        f.write("[12:00:01] request 1: done: key=k model=m prompt=10 tok (0 cached) -> 3 tok in 1.00 s, decode 3.0 tok/s, prefill 9.0 tok/s, finish=stop\n")
    t0 = time.time()
    known_good.mark_if_healthy(["qwen"], now=t0)  # first sight: only the clock starts
    check("nothing written before the time is up", not os.path.exists(KG))
    known_good.mark_if_healthy(["qwen"], now=t0 + 101)  # past RUN_OK_SECONDS, still clean
    check("run-ok written after serving long enough", known_good.local_good(CARD) == [head])

    # --- a fault starts the clock again and is written down as not good
    with open(STATE + "/qwen.log", "a") as f:
        f.write("Error: CUDA_ERROR_OUT_OF_MEMORY while reading a file\n")
    known_good.mark_if_healthy(["qwen"], now=t0 + 200)
    lines = [json.loads(x) for x in open(KG)]
    check("a fault is written as not good", any(e["commit"] == head and e["card"] == CARD and e["ok"] is False for e in lines))
    check("the clock was started again", known_good._watch_state().get("failed") is True)


run()
print("\n%d failed" % len(failed))
sys.exit(1 if failed else 0)
