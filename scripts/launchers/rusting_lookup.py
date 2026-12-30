"""rusting run --lookup DIR[:DIR] --lookup-text FILE[:FILE] --lookup-session: drafts from your own files and from earlier replies, beside the
draft head. The engine can do both itself (--lookup-cache-static: a text that it cuts into runs of 1 to 4 tokens; --lookup-cache-dynamic: what
replies taught it, saved after each one). This file puts the text together and names the two files. A part of rusting.py."""
import os
import re
import subprocess

from rusting_files import die, STATE

HOME = os.environ.get("RUSTING_LOOKUP_DIR") or STATE + "/lookup"  # the feature test has one of its own
MOST = 1 << 20          # bytes of text at most: its runs of tokens take about 150 MB of RAM (estimated)
ONE = 128 << 10         # a larger file is left out
SESSION_MOST = 64 << 20  # a larger file of earlier replies is started anew
SKIPPED = ("node_modules", "target", "build", "dist", "__pycache__", "venv", "vendor")  # besides every name that starts with a dot
SECRET = re.compile(r"\.(pem|key|p12|pfx|kdbx)$|^id_(rsa|ed25519|ecdsa|dsa)|(credential|secret|password)s?(\.|$)", re.I)  # never taken from a folder


def listed(folder):
    """the files of a folder: what git tracks there, else all; none that looks like a key or a password"""
    try:
        r = subprocess.run(["git", "-C", folder, "ls-files", "-z"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        r = None
    if r and r.returncode == 0 and r.stdout:
        names = [n for n in r.stdout.decode(errors="replace").split("\0") if n]
    else:
        names = []
        for at, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIPPED]
            names += [os.path.relpath(os.path.join(at, f), folder) for f in files]
    wanted = (n for n in names if not any(p.startswith(".") or p in SKIPPED for p in n.split("/")) and not SECRET.search(os.path.basename(n)))
    return [os.path.join(folder, n) for n in wanted]


def text_of(path, most):
    """the last bytes of a file if it is text, else None"""
    try:
        if os.path.islink(path) or not os.path.isfile(path):
            return None
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - most))
            data = f.read(most)
    except OSError:
        return None
    return None if b"\0" in data else data.decode(errors="ignore").encode()


def parts(given, there, flag):
    out = [os.path.abspath(os.path.expanduser(p)) for p in (given or "").split(":") if p]
    for p in out:
        if not there(p):
            die("%s: %s is not there" % (flag, p))
    return out


def gather(dirs, texts):
    """(the text, files taken, files left out): first the files that were named, then those of the folders, the newest first"""
    found = [(p, True) for p in texts]
    newest = sorted((p for d in dirs for p in listed(d)), key=lambda p: os.path.getmtime(p) if os.path.isfile(p) else 0, reverse=True)
    found += [(p, False) for p in newest]
    out, size, left = [], 0, 0
    for path, named in found:
        room = MOST - size
        data = text_of(path, room if named else ONE) if room > 0 else None
        if data is None or len(data) > room or not named and os.path.getsize(path) > ONE:
            left += 1
            continue
        out.append(data)
        size += len(data) + 1
    return b"\n".join(out), len(out), left


def lookup(a, write=True):
    """(options for the engine, what a start says about it) for --lookup, --lookup-text and --lookup-session; ([], "") without them.
    write False (--dry-run): nothing is written"""
    if not (a.lookup or a.lookup_text or a.lookup_session):
        return [], ""
    dirs, texts = parts(a.lookup, os.path.isdir, "--lookup"), parts(a.lookup_text, os.path.isfile, "--lookup-text")
    session, options, says = HOME + "/session.bin", [], "drafts from earlier replies (%s/session.bin)" % HOME
    if write:
        os.makedirs(HOME, mode=0o700, exist_ok=True)
        os.chmod(HOME, 0o700)
        if os.path.isfile(session) and os.path.getsize(session) > SESSION_MOST:
            os.remove(session)
    if dirs or texts:
        text, taken, left = gather(dirs, texts)
        if not taken:
            die("--lookup: no text file found in %s" % ", ".join(dirs + texts))
        if write:
            with open(os.open(HOME + "/text.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
                f.write(text)
        options += ["--lookup-cache-static", HOME + "/text.txt"]
        says += " and from %d file%s, %d KB of text%s" % (taken, "s" * (taken > 1), len(text) // 1024, " (%d left out)" % left if left else "")
    return options + ["--lookup-cache-dynamic", session], says + ". Unencrypted"
