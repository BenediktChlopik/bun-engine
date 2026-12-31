#!/usr/bin/env python3
"""Check of scripts/servers/kv_store.py without a card: in RAM alone, and with the stand-in driver (tests/standin_cuda/cuda.cpp, needs a C++ compiler)
with 40 MiB for the store, 20 MiB of RAM and a program that counts as a game. python3 tests/checks/kv_store_check.py"""
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
failed, running = 0, []


def check(name, ok, why=""):
    global failed
    failed += not ok
    print("%s  %s" % ("ok  " if ok else "FAIL", name) + ("" if ok else "\n" + str(why)[-3000:]), flush=True)


def ask(op, key=0, data=b""):
    with socket.create_connection(("127.0.0.1", port), 20) as c:
        c.sendall(struct.pack("<4sB16sQ", b"BKV1", op, bytes([key]) * 16, len(data)) + data)
        with c.makefile("rb") as f:
            status, n = struct.unpack("<BQ", f.read(9))
            return status, f.read(n)


def stat():
    return tuple(x >> 20 for x in struct.unpack("<QQ", ask(4)[1]))


def heard(p, word):
    """the next line of P with WORD"""
    line = p.stdout.readline()
    while line and word not in line:
        line = p.stdout.readline()
    return line


def start(lib, ram_mib, *more):
    """a store with LIB/libcuda.so.1 as its driver; its process and its first line"""
    global port
    p = subprocess.Popen([sys.executable, HERE + "/../../scripts/servers/kv_store.py", "--port", "0", "--ram-gib", str(ram_mib / 1024),
                          "--ram-keep-gib", "0", *more], env=dict(env, LD_LIBRARY_PATH=lib), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    running.append(p)
    line = heard(p, "listening on")
    port = int(line.split("127.0.0.1:")[1].split(",")[0])
    return p, line


with tempfile.TemporaryDirectory() as d:
    cxx = os.environ.get("CXX") or next(filter(None, map(shutil.which, ("clang++", "g++", "c++"))))
    subprocess.run(cxx.split() + ["-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", HERE + "/../standin_cuda/cuda.cpp", "-o", d + "/libcuda.so.1",
                                  "-ldl", "-lpthread"], check=True)
    game = "kvgame%d" % os.getpid()
    os.mkdir(d + "/none")
    for name, text in (("nvidia-smi", "exit 1"), (game, "read x"), ("none/libcuda.so.1", "no driver")):
        with open(d + "/" + name, "w") as f:
            f.write("#!/bin/sh\n%s\n" % text)
        os.chmod(d + "/" + name, 0o755)
    env = dict(os.environ, PATH=d + ":" + os.environ["PATH"], SHARE_DIR=d + "/share", FK_MEM=str(1024 + 40), FK_USED="0", FK_LOG="1")
    a, b, c = (os.urandom(18 << 20) for _ in range(3))  # longer than the piece that passes through RAM
    try:
        line = start(d + "/none", 40)[1]
        check("without a driver it says that it uses RAM alone", "RAM only: no card or driver" in line, line)
        check("put and get give the same bytes", ask(1, 1, a) == (0, b"") and ask(2, 1) == (0, a) and stat() == (40, 18), stat())
        check("a wrong key is missing", ask(2, 9) == (1, b"") and ask(3, 9) == (1, b""))
        ask(1, 2, b)
        ask(2, 1)  # now the second one is the one used longest ago
        check("full: what was used longest ago goes", ask(1, 3, c) == (0, b"") and ask(2, 2)[0] == 1 and ask(2, 1) == (0, a) and ask(2, 3) == (0, c))
        check("what never fits is refused and throws nothing out", ask(1, 4, bytes(41 << 20)) == (2, b"") and stat() == (40, 36), stat())
        check("del", ask(3, 1) == (0, b"") and ask(2, 1)[0] == 1 and stat() == (40, 18), stat())

        start(d + "/none", 40, "--ram-keep-gib", "1000000")
        check("RAM that has to stay free is not used", stat() == (0, 0) and ask(1, 1, a) == (2, b""), stat())

        store, line = start(d, 20, "--game", game)
        check("card and RAM; 1 GiB of the card stays free", "(card and RAM)" in line and stat() == (40, 0), (line, stat()))
        check("the card holds more than the RAM", ask(1, 1, a) == (0, b"") and ask(1, 2, b) == (0, b"") and ask(2, 1) == (0, a) and ask(2, 2) == (0, b)
              and stat() == (40, 36), stat())
        running.append(subprocess.Popen([d + "/" + game], stdin=subprocess.PIPE))
        line = heard(store, "card freed")
        check("a game: the card is freed and the store goes on", game in line and store.poll() is None, line)
        check("what is in RAM is still there", ask(2, 2) == (0, b) and ask(2, 1)[0] == 1 and stat() == (20, 18), stat())
        check("put, get and del during the game", ask(1, 3, c) == (0, b"") and ask(2, 3) == (0, c) and ask(3, 3) == (0, b"") and ask(1, 3, c) == (0, b""))
        running[-1].kill()
        running[-1].wait()
        check("after the game it takes the card again", heard(store, "card taken back"))
        check("and copies the chats back to it", heard(store, "alloc 18 MB"))
        time.sleep(0.5)
        check("with all the room of before", ask(2, 3) == (0, c) and stat() == (40, 18), stat())
    finally:
        for p in running:
            if p.poll() is None:
                p.kill()
                p.wait()
sys.exit(1 if failed else 0)
