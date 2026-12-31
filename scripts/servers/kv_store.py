#!/usr/bin/env python3
"""python3 scripts/servers/kv_store.py --port P [--gib N] [--ram-gib N] [--ram-keep-gib N] [--game NAME]
chats put aside, kept in the video memory and the RAM of a second PC (#122)

For "cluster --rusting --kv-store PC": the engine hands over a parked chat that its RAM would drop, and gets it back when its prompt arrives. The store
does not know what a blob holds and has no list of them: each one is found by its 16 random bytes. It listens on 127.0.0.1 only; SSH brings the engine there.
It writes nothing to disk (Linux itself may still move RAM to swap).

  --gib N           at most so much video memory; without it all of the card but 1 GiB, which stays free in either case
  --ram-gib N       at most so much RAM (8)
  --ram-keep-gib N  so much RAM stays available for others, such as a game (4); if less is left, the chats used longest ago leave the RAM
  --game NAME       this program always counts as a game (can be given several times)

Every chat goes to the card and to RAM. When a game or another program wants the card, the store frees all of its video memory and goes on from RAM;
after the game it takes the card again and copies the chats back. Without a card or a driver it uses RAM alone. Full: what was used longest ago goes.

One request per connection: "BKV1", op u8 (1 PUT, 2 GET, 3 DEL, 4 STAT), key of 16 bytes, length u64, payload. Reply: status u8 (0 ok, 1 missing,
2 does not fit), length u64, payload. STAT answers: total u64 (what it can hold now), used u64. All numbers little-endian."""
import argparse
import collections
import ctypes
import mmap
import os
import socket
import struct
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import ram    # noqa: E402
import share  # noqa: E402

PUT, GET, DEL, STAT = 1, 2, 3, 4
OK, MISSING, FULL = 0, 1, 2
HEAD = struct.Struct("<4sB16sQ")
GIB = 1 << 30
KEEP = GIB            # video memory that stays free
RAM_MOST, RAM_KEEP = 8, 4  # GiB: for a PC with 16 GB that is also used to play
CHUNK = 16 << 20      # what does not fit into RAM passes through this much of it
DRAIN = 16 << 30      # a refused PUT up to this length is read to its end, so that the sender gets the answer; a longer one is cut off
IDLE = 30             # seconds without a byte after which a connection is given up
AGAIN = 30            # seconds until a card that refused is asked again


def available():
    """bytes of RAM that a program can get now"""
    return int(ram.available() * GIB)


def driver():
    """the few calls of the NVIDIA driver that are needed here; OSError: there is none"""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # count the cards as nvidia-smi does
    lib = ctypes.CDLL("libcuda.so.1")
    ptr, size, out = ctypes.c_uint64, ctypes.c_size_t, ctypes.POINTER
    for name, types in (("cuInit", [ctypes.c_uint]), ("cuDevicePrimaryCtxRetain", [out(ctypes.c_void_p), ctypes.c_int]),
                        ("cuDevicePrimaryCtxRelease_v2", [ctypes.c_int]), ("cuCtxSetCurrent", [ctypes.c_void_p]), ("cuMemAlloc_v2", [out(ptr), size]),
                        ("cuMemFree_v2", [ptr]), ("cuMemcpyHtoD_v2", [ptr, ctypes.c_void_p, size]), ("cuMemcpyDtoH_v2", [ctypes.c_void_p, ptr, size]),
                        ("cuMemGetInfo_v2", [out(size), out(size)])):
        getattr(lib, name).argtypes = types
    return lib


class Card:
    """one card, from its context to the end of it; one thread only. RuntimeError: the driver refuses"""

    def __init__(self, lib, number):
        self.lib, self.number = lib, number
        context = ctypes.c_void_p()
        self.call("cuInit", 0)
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(context), number)
        self.call("cuCtxSetCurrent", context)

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError("%s: CUDA error %d" % (name, code))

    def release(self):
        """gives the context back, and with it the video memory that the driver holds for this process"""
        self.call("cuCtxSetCurrent", None)
        self.call("cuDevicePrimaryCtxRelease_v2", self.number)

    def free_bytes(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        return free.value

    def alloc(self, n):
        """the address of N bytes, or None if the card has no room for them"""
        address = ctypes.c_uint64()
        code = self.lib.cuMemAlloc_v2(ctypes.byref(address), max(n, 1))
        if code not in (0, 2):  # 2: out of memory
            raise RuntimeError("cuMemAlloc_v2: CUDA error %d" % code)
        return None if code else address.value

    def upload(self, address, host, n):
        """N bytes from the writable buffer HOST"""
        if n:
            self.call("cuMemcpyHtoD_v2", address, ctypes.byref(ctypes.c_char.from_buffer(host)), n)

    def download(self, host, address, n):
        self.call("cuMemcpyDtoH_v2", ctypes.byref(ctypes.c_char.from_buffer(host)), address, n)


class Blob:
    def __init__(self, n):
        self.n, self.ram, self.vram = n, None, None  # its length; its bytes in RAM; its address on the card


class Store:
    """blobs in two places, "ram" and "vram": each place throws out what was used longest ago, and a blob that is in neither is gone"""

    def __init__(self, lib, number, watch, vram_most, ram_most, ram_keep):
        self.lib, self.number, self.watch = lib, number, watch
        self.vram_most, self.ram_most, self.ram_keep = vram_most, ram_most, ram_keep
        self.card, self.retry, self.trimmed, self.incoming, self.failed = None, 0, 0, None, None
        self.blobs = collections.OrderedDict()  # key: Blob; the one used last is at the end

    def held(self, place=None):
        return sum(b.n for b in self.blobs.values() if place is None or getattr(b, place) is not None)

    def ram_total(self):
        return int(max(0, min(self.ram_most, self.held("ram") + available() - self.ram_keep)))

    def vram_total(self):
        return int(max(0, min(self.vram_most, self.held("vram") + self.card.free_bytes() - KEEP))) if self.card else 0

    def total(self):
        """bytes of blobs it can hold as this PC is now"""
        return max(self.ram_total(), self.vram_total(), self.held())

    def unload(self, blob, place):
        if place == "vram":
            self.card.call("cuMemFree_v2", blob.vram)
        setattr(blob, place, None)  # RAM is free once nobody sends it any more

    def evict(self, place):
        for key, blob in self.blobs.items():
            if getattr(blob, place) is not None:
                self.unload(blob, place)
                if blob.ram is None and blob.vram is None:
                    del self.blobs[key]
                return True
        return False

    def drop(self, key):
        blob = self.blobs.pop(key, None)
        if blob and blob.vram is not None:
            self.unload(blob, "vram")
        return blob is not None

    def place(self, n):
        """a new blob of N bytes with room in RAM, on the card or both; None: it fits in neither, and nothing was thrown out"""
        blob = Blob(n)
        if n <= self.ram_total():
            while self.held("ram") + n > self.ram_most or available() - n < self.ram_keep:
                if not self.evict("ram"):
                    break
            else:
                try:
                    blob.ram = mmap.mmap(-1, max(n, 1), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)  # goes back to the system as soon as it is let go
                except OSError:
                    pass
        if self.card and n <= self.vram_total():
            while True:
                if self.held("vram") + n <= self.vram_most and self.card.free_bytes() - n >= KEEP:
                    blob.vram = self.card.alloc(n)
                    if blob.vram is not None:
                        break
                if not self.evict("vram"):
                    break
        return blob if blob.ram is not None or blob.vram is not None else None

    def take(self):
        """takes the card; why not, or None"""
        try:
            self.card = Card(self.lib, self.number)
        except RuntimeError as e:
            self.retry = time.monotonic() + AGAIN
            return str(e)

    def leave(self):
        """gives the card back with all video memory; the chats stay as far as they are in RAM"""
        for blob in [*self.blobs.values(), *([self.incoming] if self.incoming else [])]:
            if blob.vram is not None:
                try:
                    self.unload(blob, "vram")
                except RuntimeError:  # a card that fails frees with its context
                    blob.vram = None
        self.blobs = collections.OrderedDict((k, b) for k, b in self.blobs.items() if b.ram is not None)
        try:
            self.card.release()
        except RuntimeError as e:
            print("card: %s" % e, flush=True)
        self.card = None

    def refill(self):
        """one blob that is only in RAM goes back to the card, the one used last first; nothing is thrown out for it"""
        if not self.card:
            return
        for blob in reversed(self.blobs.values()):
            if blob.vram is None and blob.n <= min(self.vram_most - self.held("vram"), self.card.free_bytes() - KEEP):
                address = self.card.alloc(blob.n)
                if address is not None:
                    self.card.upload(address, blob.ram, blob.n)
                    blob.vram = address
                return

    def tick(self):
        """what has to happen at any time, also while a blob is on its way"""
        why = self.watch and self.watch.why
        if why and self.card:
            self.leave()
            print("card freed for %s: %d chats stay in RAM" % (why, len(self.blobs)), flush=True)
        elif not why and self.lib and not self.card and time.monotonic() >= self.retry:
            failed, before = self.take(), self.failed
            self.failed = failed
            if not failed or failed != before:  # once, not every time it is asked again
                print("card not taken: %s" % failed if failed else "card taken back", flush=True)
        if time.monotonic() - self.trimmed >= 0.2:  # reading /proc for every piece would be too much
            self.trimmed = time.monotonic()
            while available() < self.ram_keep and self.evict("ram"):
                pass


def move(store, call, view):
    """all of VIEW received or sent with CALL, in steps of a second, so that a game is noticed meanwhile"""
    done, last = 0, time.monotonic()
    while done < len(view):
        store.tick()
        try:
            n = call(view[done:])
        except socket.timeout:
            if time.monotonic() - last > IDLE:
                raise
            continue
        if not n:
            raise ConnectionError("cut off")
        done, last = done + n, time.monotonic()


def pieces(n, buffer):
    """(offset, the part of BUFFER for it) for N bytes"""
    for at in range(0, n, len(buffer)):
        yield at, memoryview(buffer)[:min(len(buffer), n - at)]


def serve_one(c, store, buffer):
    head = bytearray(HEAD.size)
    move(store, c.recv_into, memoryview(head))
    magic, op, key, n = HEAD.unpack(head)
    if magic != b"BKV1" or op not in (PUT, GET, DEL, STAT) or op != PUT and n:
        return

    def reply(status, length=0, payload=b""):
        move(store, c.send, memoryview(struct.pack("<BQ", status, length) + payload))

    if op == STAT:
        reply(OK, 16, struct.pack("<QQ", store.total(), store.held()))
    elif op == DEL:
        reply(OK if store.drop(key) else MISSING)
    elif op == GET:
        blob = store.blobs.get(key)
        if not blob:
            return reply(MISSING)
        store.blobs.move_to_end(key)
        data = blob.ram
        reply(OK, blob.n)
        if data is not None:
            return move(store, c.send, memoryview(data)[:blob.n])
        for at, view in pieces(blob.n, buffer):
            if blob.vram is None:  # the card went to a game: the sender gets half a blob and reads the chat again
                return
            store.card.download(buffer, blob.vram + at, len(view))
            move(store, c.send, view)
    else:
        store.drop(key)
        blob = store.place(n) if n <= DRAIN else None
        if not blob:
            if n <= DRAIN:
                for _, view in pieces(n, buffer):
                    move(store, c.recv_into, view)
            return reply(FULL)
        store.incoming = blob
        try:
            if blob.ram is not None:
                move(store, c.recv_into, memoryview(blob.ram)[:n])
                if blob.vram is not None:
                    store.card.upload(blob.vram, blob.ram, n)
            else:
                for at, view in pieces(n, buffer):
                    move(store, c.recv_into, view)
                    if blob.vram is not None:
                        store.card.upload(blob.vram + at, buffer, len(view))
        except OSError:
            if blob.vram is not None:  # half a blob is none
                store.unload(blob, "vram")
            raise
        finally:
            store.incoming = None
        if blob.ram is None and blob.vram is None:
            return reply(FULL)
        store.blobs[key] = blob
        reply(OK)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], allow_abbrev=False)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--gib", type=float)
    ap.add_argument("--ram-gib", type=float, default=RAM_MOST)
    ap.add_argument("--ram-keep-gib", type=float, default=RAM_KEEP)
    ap.add_argument("--game", action="append", default=[], type=str.lower)
    o = ap.parse_args()
    lib = watch = None
    number, without = 0, "no card or driver"
    try:
        lib = driver()
    except (OSError, AttributeError):
        pass
    if lib:
        try:
            number = share.best_card()
        except SystemExit:  # nvidia-smi does not answer: the driver still may
            pass
        watch = share.Watch(argparse.Namespace(gpu=number, game=o.game, ignore=[], load=15, every=3), lambda: {os.getpid()})
        watch.look()
    store = Store(lib, number, watch, float("inf") if o.gib is None else o.gib * GIB, o.ram_gib * GIB, o.ram_keep_gib * GIB)
    if watch and watch.why:
        without = "%s wants the card" % watch.why
    elif lib:
        failed = store.take()
        without = failed and "no card or driver: " + failed
    server = socket.create_server(("127.0.0.1", o.port))
    server.settimeout(1)
    if watch:
        watch.start()
    print("listening on 127.0.0.1:%d, %.1f GiB for chats put aside (%s)" % (server.getsockname()[1], store.total() / GIB,
          "card and RAM" if store.card else "RAM only: " + without), flush=True)
    buffer = bytearray(CHUNK)
    while True:
        try:
            store.tick()
            try:
                c = server.accept()[0]
            except socket.timeout:
                store.refill()
                continue
            with c:
                c.settimeout(1)
                serve_one(c, store, buffer)
        except OSError as e:
            print("a request was cut off: %s" % e, flush=True)
        except RuntimeError as e:  # the card fails, for example after the PC slept: on with the RAM, and the card is asked again later
            print("card: %s" % e, flush=True)
            if store.card:
                store.leave()
                store.retry = time.monotonic() + AGAIN


if __name__ == "__main__":
    main()
