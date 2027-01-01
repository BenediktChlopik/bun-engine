#!/usr/bin/env python3
"""bin/bun-engine telemetry send (scripts/tools/telemetry_send.py): off unless switched on; a git push of the filtered file, and nothing else, to a branch of
its own. "origin" is a bare repository in a temporary folder, ssh and nvidia-smi are stand-ins, and git may use no other way out. No GPU, no model."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="telemetry-send-")
STATE, ORIGIN, CLONE, OTHER = TMP + "/cli", TMP + "/origin.git", TMP + "/clone", TMP + "/other"
os.environ.update(BUN_ENGINE_STATE=STATE, RUSTING_DIR=TMP + "/rusting", BUN_ENGINE_AUTOUPDATE="0", BUN_ENGINE_BUILD_TIMES=TMP + "/build-times.jsonl",
                  PATH=TMP + "/bin:" + os.environ["PATH"], GIT_ALLOW_PROTOCOL="file", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
for name in ("GIT_SSH", "GIT_SSH_COMMAND", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
    os.environ.pop(name, None)
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import telemetry  # noqa: E402
import telemetry_send  # noqa: E402

LOG = """[12:00:01] request 1: done: key=anna model=/home/anna/private.gguf prompt=1000 tok (900 cached) -> 300 tok in 8.00 s, decode 37.5 tok/s, prefill 200.0 tok/s, finish=stop
user said: SECRETCHAT on annas-pc
Error: CUDA_ERROR_OUT_OF_MEMORY while reading /home/anna/file.txt
"""
SECRETS = ("SECRET", "anna", "/home/", "private")
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def git(folder, *words):
    return subprocess.run(["git", "-C", folder, "-c", "user.name=Anna", "-c", "user.email=anna@example.invalid", *words],
                          capture_output=True, text=True, check=True).stdout.strip()


def cli(*words):
    return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *words], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)


def branches():
    return git(ORIGIN, "for-each-ref", "--format=%(refname:short) %(objectname)").split("\n")


def tip():
    return git(ORIGIN, "rev-parse", "telemetry/" + telemetry.settings()["id"])


def sent_file():
    return subprocess.run(["git", "-C", ORIGIN, "show", tip() + ":telemetry.json"], capture_output=True, check=True).stdout


def later_on():
    """as if hours had passed"""
    got = telemetry_send.notes()
    telemetry_send.keep(tried=got.get("tried", 0) - 9000, sent=got.get("sent", 0) - 9000, looked=0)


def news(count):
    """the engine writes a further request into its log"""
    with open(STATE + "/qwen.log", "a") as f:
        f.write("[12:%02d:00] request 2: done: key=anna model=/home/anna/x prompt=%d tok (0 cached) -> 3 tok in 1.00 s, decode 3.0 tok/s, prefill 9.0 tok/s, finish=stop\n" % (count % 60, count))


def hook(body):
    path = ORIGIN + "/hooks/pre-receive"
    if body is None:
        return os.remove(path)
    with open(path, "w") as f:
        f.write("#!/bin/sh\n" + body + "\n")
    os.chmod(path, 0o755)


def setup():
    for folder in (STATE, TMP + "/rusting", TMP + "/bin"):
        os.makedirs(folder)
    for name, body in (("nvidia-smi", "exit 1"), ("ssh-standin", "echo \"$@\" >> %s/ssh.txt\necho 'Permission denied (publickey). SECRETTOKEN' >&2\nexit 255" % TMP)):
        with open(TMP + "/bin/" + name, "w") as f:
            f.write("#!/bin/sh\n" + body + "\n")
        os.chmod(TMP + "/bin/" + name, 0o755)
    for name in ("qwen.log", "web.log"):
        with open(STATE + "/" + name, "w") as f:
            f.write(LOG)
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", ORIGIN], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", CLONE], check=True)
    for name in ("kept.txt", "staged.txt"):
        with open(CLONE + "/" + name, "w") as f:
            f.write("one\n")
    git(CLONE, "add", "kept.txt")
    git(CLONE, "commit", "-q", "-m", "start")
    git(CLONE, "remote", "add", "origin", ORIGIN)
    git(CLONE, "push", "-q", "origin", "main")
    git(CLONE, "add", "staged.txt")
    with open(CLONE + "/kept.txt", "a") as f:
        f.write("changed, not committed\n")
    subprocess.run(["git", "clone", "-q", ORIGIN, OTHER], check=True)
    telemetry_send.ROOT = CLONE


def mine():
    """what of the user's checkout could be touched"""
    return [git(CLONE, *words) for words in (("status", "--porcelain"), ("diff", "--cached"), ("rev-parse", "HEAD"), ("for-each-ref", "refs/heads"))]  # origin/... follows a push, as always


def names():
    return ["qwen"]


def switches():
    check("off unless switched on", telemetry_send.send(names()) == "sending is off" and len(branches()) == 1, branches())
    telemetry_send.switch(True)
    check("without metrics and logs nothing goes", "both off" in telemetry_send.send(names()) and len(branches()) == 1, branches())
    telemetry.switch("metrics", True)
    telemetry.switch("logs", True)


def first_send():
    before, main_before = mine(), git(ORIGIN, "rev-parse", "main")
    with open(CLONE + "/.git/hooks/pre-push", "w") as f:
        f.write("#!/bin/sh\ntouch %s/hook-ran\nexit 1\n" % TMP)
    os.chmod(CLONE + "/.git/hooks/pre-push", 0o755)
    preview = telemetry_send.waiting(names())
    said = telemetry_send.send(names())
    check("sent", said.startswith("sent "), said)
    check("your pre-push hook is not run", not os.path.exists(TMP + "/hook-ran"))
    os.remove(CLONE + "/.git/hooks/pre-push")
    check("exactly the bytes of the preview", sent_file() == preview, said)
    check("a branch of its own with a random name", re.fullmatch(r"telemetry/[0-9a-f]{32}", telemetry_send.branch()) and len(branches()) == 2, branches())
    check("main is as it was", git(ORIGIN, "rev-parse", "main") == main_before)
    check("folder, index, HEAD and branches are as they were", mine() == before, (before, mine()))
    check("only the one file", git(ORIGIN, "ls-tree", "--name-only", tip()) == "telemetry.json")
    check("nothing of the secrets", not any(s in sent_file().decode() for s in SECRETS), sent_file())
    commit = git(ORIGIN, "cat-file", "-p", tip())
    check("the commit names nobody, in UTC, and starts anew",
          commit.count("bun-engine telemetry <telemetry@invalid>") == 2 and commit.count(" +0000") == 2 and "Anna" not in commit and "parent " not in commit, commit)
    check("the waiting file became the sent one", not os.path.exists(telemetry_send.NEXT) and open(telemetry_send.SENT, "rb").read() == preview)
    news(1001)
    check("at most one push a minute", "one push a minute" in telemetry_send.send(names()) and len(git(ORIGIN, "rev-list", tip()).split()) == 1)
    telemetry_send.switch(False)
    telemetry_send.switch(True)
    check("switching off and on does not open the minute again", "one push a minute" in telemetry_send.send(names()))


def more_sends():
    first = tip()
    later_on()
    telemetry_send.ROOT = OTHER  # has not got the branch's last commit: it fetches it
    said = telemetry_send.send(names())
    telemetry_send.ROOT = CLONE
    check("the next one is added to the history", said.startswith("sent ") and git(ORIGIN, "rev-parse", tip() + "^") == first, said)
    later_on()
    held, note = tip(), telemetry_send.notes()["note"]
    said = telemetry_send.send(names())
    check("nothing new: nothing goes, and the note stays", said == "nothing new to send" and tip() == held and telemetry_send.notes()["note"] == note, said)
    with open(STATE + "/qwen.log", "a") as f:
        f.write("a line that nobody knows\n")
    check("a line that nobody knows is nothing new", telemetry_send.send(names()) == "nothing new to send" and tip() == held)


def by_itself():
    waited = []
    real, telemetry_send.time = telemetry_send.time, types.SimpleNamespace(time=time.time, strftime=time.strftime, sleep=waited.append)  # only its own waiting
    nice, telemetry_send.os.nice = telemetry_send.os.nice, lambda n: None
    later_on()
    news(1002)
    held = tip()
    said = telemetry_send.send(names(), auto=True)
    check("by itself: new numbers go at once", said.startswith("sent ") and tip() != held and max(waited) == 0, (said, waited))
    news(1003)
    held = tip()
    said = telemetry_send.send(names(), auto=True)
    check("by itself: the next waits for its minute, then goes", said.startswith("sent ") and tip() != held and 50 < waited[-1] <= 60, (said, waited))
    check("by itself: nothing written, nothing read", telemetry_send.send(names(), auto=True) == "nothing new to send")
    later_on()
    telemetry_send.waiting(names())  # "preview": a copy of what has gone
    news(1004)
    said = telemetry_send.send(names(), auto=True)
    check("a copy from \"preview\" does not hold back newer data", said.startswith("sent ") and "1004" in sent_file().decode(), said)
    later_on()
    news(1005)
    telemetry_send.waiting(names())  # "preview"
    copy = open(telemetry.NEXT, "rb").read()
    news(1006)
    telemetry_send.send(names(), auto=True)
    check("what \"preview\" showed goes exactly so", sent_file() == copy and "1005" in copy.decode() and "1006" not in copy.decode(), sent_file()[-300:])
    later_on()
    telemetry_send.send(names(), auto=True)
    check("and what came after it follows", "1006" in sent_file().decode(), sent_file()[-300:])
    telemetry_send.time, telemetry_send.os.nice = real, nice


def pauses():
    hook("exit 1")
    later_on()
    news(2000)
    telemetry_send.keep(failures=0)
    seen = []
    for _ in range(3):
        telemetry_send.send(names())
        seen.append(round(telemetry_send.later()))
        later_on()
    check("after failures the pause doubles", all(w - 20 < x <= w for x, w in zip(seen, (120, 240, 480))), seen)  # a busy PC takes seconds
    telemetry_send.keep(failures=30, tried=time.time())
    check("up to an hour", 3500 < telemetry_send.later() <= 3600 and telemetry_send.later(backoff=False) <= 60, telemetry_send.later())
    check("by itself it does not try during the pause", telemetry_send.held_back(names()) == "waits after a failure")
    hook(None)
    later_on()
    said = telemetry_send.send(names())
    check("one success and the pause is gone", said.startswith("sent ") and telemetry_send.notes()["failures"] == 0, said)


def asker():
    started = []

    class Job:
        done = None

        def __init__(self, command, **kw):
            started.append(self)

        def poll(self):
            return self.done
    real, telemetry_send.subprocess.Popen = telemetry_send.subprocess.Popen, Job
    ask = telemetry_send.Asker(["x"])
    later_on()
    ask.look()
    ask.look()
    check("asker: one at a time", len(started) == 1, len(started))
    started[0].done = 0
    ask.look()
    check("asker: nothing written, not again within the minute", len(started) == 1, len(started))
    os.utime(STATE + "/qwen.log", (time.time() + 5,) * 2)
    ask.look()
    check("asker: a written log asks at once", len(started) == 2, len(started))
    started[1].done = 0
    telemetry.switch("send", False)
    os.utime(STATE + "/qwen.log", (time.time() + 10,) * 2)
    ask.look()
    check("asker: off asks nothing", len(started) == 2, len(started))
    telemetry_send.switch(True)
    telemetry_send.subprocess.Popen = real


def nothing_more(name, part):
    later_on()
    news(nothing_more.count)
    nothing_more.count += 1
    before, held = tip(), mine()
    said = telemetry_send.send(names())
    check(name, part in said and tip() == before and mine() == held and "SECRET" not in said + json.dumps(telemetry_send.notes()), said)


nothing_more.count = 3000


def refusals():
    hook("echo 'Permission denied SECRETTOKEN' >&2; exit 1")
    nothing_more("no write access: one understandable line, nothing of what git said", "no write access to origin")
    hook("sleep 30")
    telemetry_send.TIMEOUT, start = 3, time.time()
    nothing_more("a push that hangs is ended", "not sent")
    check("and soon", time.time() - start < 25)
    telemetry_send.TIMEOUT = 120
    hook(None)
    git(CLONE, "remote", "set-url", "origin", "git@example.invalid:x/y.git")
    os.environ.update(GIT_ALLOW_PROTOCOL="file:ssh", GIT_SSH_COMMAND=TMP + "/bin/ssh-standin")
    nothing_more("ssh that is refused", "no write access to origin")
    asked = open(TMP + "/ssh.txt").read()
    check("ssh may ask nothing", "BatchMode=yes" in asked, asked)
    os.environ["GIT_ALLOW_PROTOCOL"] = "file"
    del os.environ["GIT_SSH_COMMAND"]
    git(CLONE, "remote", "remove", "origin")
    nothing_more("no origin", "no remote \"origin\"")
    git(CLONE, "remote", "add", "origin", ORIGIN)
    os.makedirs(CLONE + "/inside")
    telemetry_send.ROOT = CLONE + "/inside"
    later_on()
    news(4000)
    said = telemetry_send.send(names())
    telemetry_send.ROOT = CLONE
    check("never the repository around the folder", "not a git checkout" in said, said)
    os.rmdir(CLONE + "/inside")


def switched_meanwhile():
    real = telemetry_send.git

    def off_after_the_commit(env, *args, **kw):
        got = real(env, *args, **kw)
        if args[0] == "commit-tree":
            telemetry.switch("send", False)
        return got
    telemetry_send.git = off_after_the_commit
    nothing_more("switched off while it was being prepared: no push", "switched off")
    telemetry_send.git = real


def by_command():
    for words in (("telemetry", "send", "off"), ("telemetry", "logs", "off")):
        cli(*words)
    shown = cli("telemetry", "preview")
    with open(telemetry.NEXT, "rb") as f:
        check("preview prints the file that waits", shown.returncode == 0 and shown.stdout.encode() == f.read(), shown)
    now = cli("telemetry", "send", "now")
    check("send now while off does nothing", "sending is off" in now.stdout, now)
    on = cli("telemetry", "send", "on")
    check("on", on.returncode == 0 and "telemetry send   : on" in on.stdout and telemetry.on("send"), on)
    check("a switch drops the waiting file", not os.path.exists(telemetry.NEXT))
    status = json.loads(cli("status", "--json").stdout)
    check("status has the switch", status["telemetry send"]["on"] is True, status.get("telemetry send"))
    check("the overview names the branch", telemetry_send.branch() in cli("telemetry").stdout)
    off = cli("telemetry", "send", "off")
    check("off", "telemetry send   : off" in off.stdout and not telemetry.on("send"), off)
    check("another word is refused", cli("telemetry", "send", "maybe").returncode != 0)


def main():
    setup()
    switches()
    first_send()
    more_sends()
    by_itself()
    pauses()
    asker()
    refusals()
    switched_meanwhile()
    by_command()
    print("\n%s" % ("all passed" if not failed else "FAILED: " + ", ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
