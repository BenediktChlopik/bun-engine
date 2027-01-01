"""The web page asks for "status --json" every 2 s. A new Python for each takes about a tenth of a CPU core per open page, so web.py keeps this process:
one line in asks, one line of JSON out answers. It ends with its input. web.py starts it anew after an update of the tool, and runs the tool itself as before
where this process does not answer."""

import contextlib
import glob
import io
import json
import os
import select
import subprocess
import sys
import threading
import time
import traceback

SELF = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SELF)))
WAIT = 60  # seconds for one answer
AGAIN = 60  # seconds without a helper after it did not answer


def code_stamp():
    """changes with any file of the tool: a process that has loaded the old one must not answer any more"""
    files = [ROOT + "/bin/bun-engine"] + glob.glob(ROOT + "/scripts/**/*.py", recursive=True)
    return tuple(sorted((f, os.stat(f).st_mtime_ns) for f in files))


class Helper:
    """web.py's side"""

    def __init__(self):
        self.lock, self.process, self.stamp, self.not_before = threading.Lock(), None, None, 0

    def status(self):
        """(exit code, what "status --json" printed), or None: ask the tool itself"""
        with self.lock:
            if time.monotonic() < self.not_before:
                return None
            try:
                stamp = code_stamp()
                if not self.process or self.process.poll() is not None or stamp != self.stamp:
                    self.stop()
                    self.process, self.stamp = subprocess.Popen([sys.executable, SELF], stdin=subprocess.PIPE, stdout=subprocess.PIPE), stamp
                self.process.stdin.write(b"status\n")
                self.process.stdin.flush()
                code, out = json.loads(self.line())
                return code, out
            except (OSError, ValueError):
                self.stop()
                self.not_before = time.monotonic() + AGAIN
                return None

    def line(self):
        data, end = b"", time.monotonic() + WAIT
        while not data.endswith(b"\n"):
            if not select.select([self.process.stdout], [], [], max(end - time.monotonic(), 0))[0]:
                raise OSError("no answer")
            piece = os.read(self.process.stdout.fileno(), 65536)
            if not piece:
                raise OSError("it ended")
            data += piece
        return data

    def stop(self):
        if self.process:
            self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None


def answer(main):
    """(exit code, output) of one "status --json", as the tool as a process would give them"""
    out, code = io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            main(["status", "--json"])
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else int(e.code is not None)
            if isinstance(e.code, str):
                print(e.code)
        except Exception:  # noqa: BLE001  as a process it would end with this on its output
            traceback.print_exc()
            code = 1
    return code, out.getvalue()


def serve():
    sys.dont_write_bytecode = True
    sys.path.insert(0, ROOT + "/scripts")
    import script_folders  # noqa: F401
    from cli_main import main
    answers = os.fdopen(os.dup(1), "w")  # its own: what a program started from here prints must not get in between
    os.dup2(2, 1)
    for _ in sys.stdin:
        answers.write(json.dumps(answer(main)) + "\n")
        answers.flush()


if __name__ == "__main__":
    serve()
