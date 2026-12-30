"""What the cases of "bun-engine featuretest" work with: programs that are started and always ended again, one chat client that writes down everything
that is asked and answered, a watch over RAM and card, and the texts. No case in here: featuretest_cases.py."""
import contextlib
import http.client
import json
import os
import random
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = shlex.split(os.environ.get("FEATURETEST_LAUNCH", "")) or [ROOT + "/bin/bun-engine"]  # the tests replace it
PATIENCE = float(os.environ.get("FEATURETEST_PATIENCE", 1))  # factor for every wait; the tests take less
WINDOW = 262144
QUIET = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}


class Broken(Exception):
    """the case cannot go on: the engine did not start, ended, or gave no answer"""


class LeftOut(Exception):
    """something that the case needs is not on this PC"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tail(path, n=25):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


# ---- programs

class Program:
    """a program in a session of its own, its output in a file; close() ends it and everything it started"""

    def __init__(self, command, log, env=None):
        self.command, self.log = command, log
        with open(log, "a") as f:
            f.write("$ %s\n" % shlex.join(command))
            f.flush()
            self.start = f.tell()
            self.p = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                      env={**os.environ, "Q4_HOST": "127.0.0.1", **(env or {})})  # a test is for this PC: nothing opens to the network

    def said(self):
        """what it wrote since it was started"""
        with open(self.log, errors="replace") as f:
            f.seek(self.start)
            return f.read()

    def close(self, wait=90):
        for sign, seconds in ((signal.SIGINT, wait), (signal.SIGTERM, 20), (signal.SIGKILL, 10)):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.p.pid, sign)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.p.wait(seconds)
                break
        with contextlib.suppress(ProcessLookupError, PermissionError):  # what it left behind
            os.killpg(self.p.pid, signal.SIGKILL)

    def rss(self):
        """MB of RAM of its whole session, without the pages of the model file"""
        total = 0
        for pid in filter(str.isdigit, os.listdir("/proc")):
            with contextlib.suppress(OSError, ValueError, IndexError):
                with open("/proc/%s/stat" % pid) as f:
                    if int(f.read().rsplit(")", 1)[1].split()[3]) != self.p.pid:
                        continue
                with open("/proc/%s/status" % pid) as f:
                    total += sum(int(x.split()[1]) for x in f if x.startswith("RssAnon:"))
        return total // 1024


def health(port, path="/health"):
    """the server's answer to GET path, None if there is none"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("GET", path)
        r = c.getresponse()
        return json.loads(r.read()) if r.status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        c.close()


class Watch:
    """every 5 seconds a line in watch.csv: free RAM, free swap, the engine's own RAM, and the card"""

    def __init__(self, path, program):
        self.path, self.program, self.end, self.rows = path, program, threading.Event(), []
        self.smi = shutil.which("nvidia-smi")
        threading.Thread(target=self.run, daemon=True).start()

    def look(self):
        with open("/proc/meminfo") as f:
            memory = {k: int(v.split()[0]) // 1024 for k, v in (x.split(":", 1) for x in f)}
        row = [time.strftime("%H:%M:%S"), memory.get("MemAvailable", 0), memory.get("SwapFree", 0), self.program.rss()]
        if self.smi:
            with contextlib.suppress(OSError, subprocess.SubprocessError, IndexError):
                r = subprocess.run([self.smi, "--query-gpu=memory.used,temperature.gpu,utilization.gpu,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                row += [x.strip() for x in r.stdout.strip().split("\n")[0].split(",")]
        return row

    def run(self):
        new = not os.path.exists(self.path)
        with open(self.path, "a") as f:
            if new:
                f.write("time,ram_free_mb,swap_free_mb,engine_ram_mb,card_mb,card_c,card_percent,card_watt\n")
            while not self.end.wait(5 * PATIENCE):
                with contextlib.suppress(OSError, ValueError):
                    row = self.look()
                    self.rows.append(row)
                    f.write(",".join(map(str, row)) + "\n")
                    f.flush()


# ---- one case

class Case:
    """what a case is handed: its folder, its notes, and the ways to start things"""

    def __init__(self, folder, out, extra=(), soak=60, pc=None):
        self.folder, self.out, self.extra, self.soak, self.pc = folder, out, list(extra), soak, pc
        self.notes, self.lock = [], threading.Lock()  # [state, what, more]
        os.makedirs(folder, exist_ok=True)

    def note(self, state, what, more=""):
        with self.lock:
            self.notes.append([state, what, str(more)[:600]])
        print("   %-5s %s%s" % (state, what, "  (%s)" % " ".join(str(more).split())[:160] if more and state != "ok" else ""), flush=True)

    def works(self, what, ok, more=""):
        """the feature itself: if this is wrong, the feature is broken"""
        self.note("ok" if ok else "FAIL", what, more)
        return ok

    def good(self, what, ok, more=""):
        """what the model made of it: a wrong answer is worth a look, and no proof of a fault"""
        self.note("ok" if ok else "weak", what, more)
        return ok

    def told(self, what, value):
        self.note("info", "%s: %s" % (what, value))

    def path(self, name):
        return self.folder + "/" + name

    @contextlib.contextmanager
    def program(self, args, port=None, name="program", env=None, limit=120, up=lambda answer: True):
        """a server of bun-engine, until its /health answers"""
        p = Program(TOOL + args, self.path(name + ".log"), env)
        try:
            end = time.monotonic() + limit * PATIENCE
            while port:
                answer = health(port)
                if answer is not None and up(answer):
                    break
                if p.p.poll() is not None:
                    raise Broken("%s ended by itself:\n%s" % (name, tail(p.log)))
                if time.monotonic() > end:
                    raise Broken("%s was not ready after %d s:\n%s" % (name, limit * PATIENCE, tail(p.log)))
                time.sleep(0.5 * PATIENCE)
            yield p
        finally:
            p.close()

    @contextlib.contextmanager
    def engine(self, *options, ctx=WINDOW, port=None, name="engine"):
        """RustingStrata with these options and those of the command line; an object with ask()"""
        port = port or free_port()
        args = ["rusting", "run", "--port", str(port), "--ctx", str(ctx), *options, *self.extra]
        with self.serve(args, port, name) as e:
            yield e

    @contextlib.contextmanager
    def serve(self, args, port, name="engine", limit=1200):
        began = time.monotonic()
        with self.program(args, port, name, limit=limit, up=lambda a: a.get("status", "ok") == "ok") as p:
            self.told("%s ready after" % name, "%.0f s" % (time.monotonic() - began))
            e = Client(self, port, p)
            e.watch = Watch(self.path("watch.csv"), p)
            try:
                yield e
            finally:
                e.watch.end.set()

    def run(self, args, env=None, limit=1800, name="commands", raw=False):
        """a command of bun-engine to its end: (exit code, output)"""
        command = (args if raw else TOOL + args)
        with open(self.path(name + ".log"), "a") as f:
            f.write("$ %s\n" % shlex.join(command))
            p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, errors="replace", start_new_session=True,
                                 env=dict(os.environ, **(env or {})))
            try:
                out = p.communicate(timeout=limit)[0]
            except BaseException as e:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
                out = p.communicate()[0]
                f.write(out)
                if isinstance(e, subprocess.TimeoutExpired):
                    raise Broken("no end after %d s: %s\n%s" % (limit, shlex.join(args), out[-1500:]))
                raise
            f.write(out + "\n[exit %d]\n" % p.returncode)
            return p.returncode, out


# ---- asking

class Answer:
    def __init__(self, body, seconds):
        self.body, self.seconds = body, seconds
        choice = (body.get("choices") or [{}])[0]
        m = choice.get("message") or {}
        self.text, self.thinking, self.calls = m.get("content") or "", m.get("reasoning_content") or "", m.get("tool_calls") or []
        usage = body.get("usage") or {}
        self.finish, self.prompt, self.wrote = choice.get("finish_reason"), usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
        self.cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        self.new, self.timings = self.prompt - self.cached, body.get("timings") or {}

    def message(self, thinking=False):
        """as a program sends it back"""
        m = {"role": "assistant", "content": self.text or (None if self.calls else "")}
        if thinking and self.thinking:
            m["reasoning_content"] = self.thinking
        if self.calls:
            m["tool_calls"] = self.calls
        return m


class Client:
    """asks one address and writes down every question and answer in talk.jsonl"""

    def __init__(self, case, port, program=None, limit=1800):
        self.case, self.port, self.program, self.limit, self.watch = case, port, program, limit, None
        self.model = (health(port) or {}).get("model") or "qwen4"

    def log(self, row):
        with self.case.lock, open(self.case.path("talk.jsonl"), "a") as f:
            f.write(json.dumps(dict(row, at=time.strftime("%H:%M:%S"), port=self.port), ensure_ascii=False) + "\n")

    def post(self, path, body, headers=None):
        """(status, parsed answer or its text)"""
        c, began = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.limit), time.monotonic()
        try:
            c.request("POST", path, json.dumps(body), dict({"Content-Type": "application/json", "Connection": "close"}, **(headers or {})))
            r = c.getresponse()
            data = r.read().decode(errors="replace")
        except (OSError, http.client.HTTPException) as e:
            self.log({"path": path, "ask": body, "error": repr(e)})
            gone = self.program is not None and self.program.p.poll() is not None
            raise Broken("%s after %.0f s (%s)\n%s" % ("the engine ended" if gone else "no answer", time.monotonic() - began, e, tail(self.program.log) if self.program else ""))
        finally:
            c.close()
        with contextlib.suppress(ValueError):
            data = json.loads(data)
        self.log({"path": path, "ask": body, "status": r.status, "seconds": round(time.monotonic() - began, 1), "answer": data})
        return r.status, data

    def ask(self, messages, tokens=200, think=False, **more):
        """one answer; messages: a text or a chat. Without thinking and without chance unless asked for"""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body = dict({"model": self.model, "messages": messages, "max_tokens": tokens, "temperature": 0, "stream": False}, **({} if think else QUIET))
        body.update(more)
        began = time.monotonic()
        status, data = self.post("/v1/chat/completions", body)
        if status != 200 or not isinstance(data, dict):
            raise Broken("status %s: %s" % (status, str(data)[:500]))
        return Answer(data, time.monotonic() - began)

    def stream(self, messages, tokens=200, stop_after=None):
        """the same as pieces: (text, pieces). stop_after: hangs up behind so many"""
        body = dict({"model": self.model, "messages": [{"role": "user", "content": messages}], "max_tokens": tokens, "temperature": 0, "stream": True}, **QUIET)
        s, text, pieces = socket.create_connection(("127.0.0.1", self.port), timeout=self.limit), "", 0
        data = json.dumps(body).encode()
        with s:
            s.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (self.port, len(data)) + data)
            for line in s.makefile("rb"):
                line = line.decode(errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                with contextlib.suppress(ValueError, IndexError, AttributeError):
                    piece = (json.loads(line[5:]).get("choices") or [{}])[0].get("delta", {}).get("content")
                    if piece:
                        text, pieces = text + piece, pieces + 1
                if stop_after and pieces >= stop_after:
                    break
        self.log({"stream": messages, "text": text, "pieces": pieces})
        return text, pieces


# ---- texts

WORDS = ("harbour lantern meadow copper violin river winter ladder garden engine silver pepper canyon marble forest candle bridge market orchard saddle "
         "thunder velvet window yellow anchor basket cotton desert ember falcon").split()


def filler(tokens, seed=1):
    """about so many tokens of sentences that never repeat, always the same for one seed"""
    r, out, n = random.Random(seed), [], 0
    while n < tokens:
        out.append("Entry %d: the %s of the %s was moved from the %s to the %s on day %d." % (len(out) + 1, *(r.choice(WORDS) for _ in range(4)), r.randint(1, 365)))
        n += 25
    return "\n".join(out)


def secret(seed):
    """(a thing, its number): something that no model knows"""
    r = random.Random("secret %s" % seed)
    return "%s %s" % (r.choice(WORDS), r.choice(WORDS)), str(r.randint(10000, 99999))


def holds(text, number):
    """is the number in the text, also written as 12,345?"""
    return number in re.sub(r"(?<=\d)[,. ](?=\d{3})", "", text)


def red_picture():
    """a red square as a data URL (PNG)"""
    side = 224
    rows = b"".join(b"\0" + b"\xe0\x10\x10" * side for _ in range(side))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    import base64
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()
