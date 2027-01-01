#!/usr/bin/env python3
"""How much smaller the chats on the SSD (--shelf, patch 37) could get without losing a bit: the entropy of their K/V rows and recurrent states.

usage: python3 scripts/tools/shelf_entropy.py [FOLDER or FILE]     default: runs/rusting/shelf
       --max-mb N               bytes measured per model folder, of rows and of states each (128); 0: everything
       --kv q8|q4|f16 --head-dim N      the layout of the rows, where it is not found by itself (f16 never is)
       --worth PCT              from this saving on the last line says that packing is worth building (20: our own line, not a measured one)
       --disk MB                speed of the disk the shelf lies on, MB/s (500, a SATA SSD), for how fast unpacking has to be

It only reads, and prints sizes and numbers: no tokens, no text, no bytes of a chat. replies.log is not opened. A file that is not a whole,
undamaged page of the shelf is counted as rejected and not measured. "per position" is what a fixed code for each channel would reach (the
tables themselves not counted); "diff" is the same for each byte less the one of the token before, which a packer can undo without losing a
bit. zlib and lzma on a sample stand beside it, with the speed of unpacking. The estimate takes the better of the two for each part of the rows.
Packing that is not built: this only says whether it would pay off (#114, #127)."""
import argparse
import collections
import lzma
import math
import os
import re
import stat
import struct
import sys
import time
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAGIC = b"BUNSHLF1"
BLOCK = 1024  # tokens of a rows file
MOST_IDS, MOST_PIECES = 1 << 22, 1 << 16  # more than a shelf ever writes; a foreign file does not get to ask for gigabytes
NAME = re.compile(r"([rsp])-[0-9a-f]{16}-([0-9]{1,9})\.shelf")
HEADS = range(32, 513, 32)
# a byte of q4 codes: 2 if one of its halves is 0, 1 if one is 1 or 15 (+-7), else 0
NIBBLES = bytes(2 if not x & 15 or not x >> 4 else 1 if x & 15 in (1, 15) or x >> 4 in (1, 15) else 0 for x in range(256))
SAMPLE, PART = 1 << 20, 1 << 16  # lzma: bytes of a sample, and at most so many of one piece
FEW = 4096  # bytes in a table of 256 values, below which its entropy says little
M64 = (1 << 64) - 1
K = (0x9e3779b185ebca87, 0xc2b2ae3d27d4eb4f, 0x165667b19e3779f9, 0x85ebca77c2b2ae63)


class Bad(Exception):
    """why a file is not measured; never with anything out of the file"""


def mix(a, b):
    m = a * b
    return (m ^ (m >> 64)) & M64


def checksum(data):
    """that of src/shelf.rs: four lanes of eight bytes"""
    a, b, c, d = K
    k0, k1, k2, k3 = K
    whole = len(data) // 32 * 32
    for w, x, y, z in struct.iter_unpack("<4Q", memoryview(data)[:whole]):
        a = (a ^ w) * k1 & M64
        a = (a << 29 | a >> 35) & M64
        b = (b ^ x) * k2 & M64
        b = (b << 29 | b >> 35) & M64
        c = (c ^ y) * k3 & M64
        c = (c << 29 | c >> 35) & M64
        d = (d ^ z) * k0 & M64
        d = (d << 29 | d >> 35) & M64
    h = len(data)
    for lane in (a, b, c, d):
        h = mix(h ^ lane, k1)
    for byte in data[whole:]:
        h = mix(h ^ byte, k0)
    return h


def open_plain(path):
    """the file for reading; no link, no pipe, nothing that could block"""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if os.path.islink(path):
        raise Bad("not a plain file")
    fd = os.open(path, flags)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise Bad("not a plain file")
    return os.fdopen(fd, "rb")


def read_head(f):
    """(tokens, [(bytes, checksum) of each piece], where the first piece starts)"""
    size = os.fstat(f.fileno()).st_size
    a = f.read(16)
    if len(a) < 16 or a[:8] != MAGIC:
        raise Bad("not a page of the shelf")
    n, k = struct.unpack("<II", a[8:])
    rest = 4 * n + 16 * k + 8
    if n > MOST_IDS or k > MOST_PIECES or 16 + rest > size:
        raise Bad("not a page of the shelf")
    head = a + f.read(rest)
    if len(head) != 16 + rest or struct.pack("<Q", checksum(head[:-8])) != head[-8:]:
        raise Bad("damaged")
    pieces = list(struct.iter_unpack("<QQ", head[16 + 4 * n:-8]))
    if 16 + rest + sum(p[0] for p in pieces) != size:
        raise Bad("cut short or too long")
    return n, pieces, 16 + rest


class Page:
    def __init__(self, path, kind, number):
        self.path, self.kind, self.name = path, kind, os.path.basename(path)
        with open_plain(path) as f:
            self.n, self.pieces, self.start = read_head(f)
        if not self.pieces or (self.n != BLOCK or len(self.pieces) < 2 if kind == "r" else self.n != number or not self.n):
            raise Bad("does not hold what its name says")

    def read(self):
        """the pieces, all of them checked before any is used"""
        with open_plain(self.path) as f:
            if read_head(f)[1] != self.pieces:
                raise Bad("changed while it was read")
            f.seek(self.start)
            out = []
            for size, want in self.pieces:
                p = f.read(size)
                if len(p) != size or checksum(p) != want:
                    raise Bad("damaged")
                out.append(p)
            return out


def row_of(mode, hd):
    """(bytes of one head's row, of them codes): src/host_attn.rs row_bytes"""
    return {"q8": (hd + hd // 16, hd), "q4": (hd // 2 + hd // 16, hd // 2), "f16": (2 * hd, 0)}[mode]


def fits(part, mode, hd):
    """whether these are rows of this layout, by what the engine's quantizer leaves (kv_put in src/cuda/kernels.cu): a block of 32 values has
    one f16 scale, a positive number, and its largest value is +-127 (q8) or +-7 (q4, stored as 1 or 15); -128 and nibble 0 do not occur"""
    row, codes = row_of(mode, hd)
    if any(max(part[j::row]) >= 0x7c for j in range(codes + 1, row, 2)):
        return False
    size = codes // (hd // 32)
    wrong = most = len(part) // row * (hd // 32) // 200
    for at in range(0, len(part), row):
        for b in range(at, at + codes, size):
            block = part[b:b + size]
            if mode == "q8":
                ok = 128 not in block and (127 in block or 129 in block or not any(block))
            else:
                marks = block.translate(NIBBLES)
                ok = 2 not in marks and (1 in marks or block == b"\x88" * size)
            if not ok:
                wrong -= 1
                if wrong < 0:
                    return False
    return most >= 0


def layout(piece, width, asked):
    """(mode, head size) of a piece of rows with `width` bytes per token, or None. By itself only q8 and q4, and only if exactly one fits."""
    if asked:
        return asked if width % row_of(*asked)[0] == 0 else None
    part = piece[:max(1, (1 << 18) // width) * width]
    found = [(mode, hd) for mode in ("q8", "q4") for hd in HEADS if width % row_of(mode, hd)[0] == 0 and fits(part, mode, hd)]
    return found[0] if len(found) == 1 else None


def difference(piece, width):
    """each byte less the one `width` before it, mod 256: the same place of the token before. Nothing is lost: adding it up gives the piece back"""
    n = len(piece) - width
    if n <= 0:
        return b""
    a, b = int.from_bytes(piece[width:], "little"), int.from_bytes(piece[:n], "little")
    high = int.from_bytes(b"\x80" * n, "little")  # byte by byte in one number: the top bit is set apart, so that nothing borrows from the next byte
    return (((a | high) - (b & ~high)) ^ ((a ^ ~b) & high)).to_bytes(n, "little")


def bits(counts, total):
    """entropy in bits a byte, with the usual correction for a small sample (Miller-Madow)"""
    if not total:
        return 0.0
    h = -sum(c / total * math.log2(c / total) for c in counts if c)
    return min(8.0, h + (sum(1 for c in counts if c) - 1) / (2 * total * math.log(2)))


class Measure:
    """the histograms of one model folder"""

    def __init__(self, asked):
        self.asked, self.layouts = asked, {}
        self.tables = {}  # (group, class, piece, position) -> Counter
        self.lzma = {g: [bytearray(), bytearray()] for g in ("rows", "diff", "states")}  # as they are, sorted by position

    def add(self, group, key, piece, stride, codes=0, name=""):
        for j in range(stride):
            label = name
            if codes:  # q8 and q4: the codes and the f16 scales apart
                label = self.layouts[key][0] + (" codes" if j < codes else " scales (f16)")
            self.tables.setdefault((group, label, key, j), collections.Counter()).update(piece[j::stride])
        plain, sorted_ = self.lzma[group]
        if len(plain) < SAMPLE:
            part = piece[:min(PART, SAMPLE - len(plain)) // stride * stride]
            plain += part
            sorted_ += b"".join(part[j::stride] for j in range(stride))

    def rows(self, piece, i, width):
        if not piece:
            return
        if i not in self.layouts:
            found = layout(piece, width, self.asked)
            if found is None and not any(piece[:4096]):
                return self.add("rows", i, piece, 2, name="other")
            self.layouts[i] = found
        found = self.layouts[i]
        row, codes = row_of(*found) if found else (2, 0)
        name = "f16" if found else "other"
        self.add("rows", i, piece, row, codes, name)
        if delta := difference(piece, width):
            self.add("diff", i, delta, row, codes, name)

    def state(self, piece, i):
        if piece:  # f32 numbers: a table for each of the four bytes
            self.add("states", i, piece, 4)

    def classes(self):
        """(group, name) -> (bytes, order-0 bits, bits by position)"""
        total, coded, all_ = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
        for (group, name, _, _), table in self.tables.items():
            n = sum(table.values())
            total[group, name] += n
            coded[group, name] += n * bits(table.values(), n)
            all_[group, name].update(table)
        return {c: (n, bits(all_[c].values(), n), coded[c] / n) for c, n in total.items() if n}


def usual(values):
    return collections.Counter(values).most_common(1)[0][0]


def measure_folder(pages, asked, most, rejected):
    """(Measure, bytes on disk and measured per group, rows per block known)"""
    blocks = [p for p in pages if p.kind == "r"]
    k = usual(len(p.pieces) for p in blocks) if blocks else 0
    seen = collections.defaultdict(list)
    for p in blocks:
        if len(p.pieces) == k:
            for i, (size, _) in enumerate(p.pieces):
                if size:
                    seen[i].append(size)
    size_of = {i: usual(v) for i, v in seen.items()}
    widths = {i: s // BLOCK for i, s in size_of.items() if s % BLOCK == 0}
    good = []
    for p in pages:
        if p.kind == "r":
            fits = len(p.pieces) == k and all(not s or (i in widths and s == widths[i] * BLOCK) for i, (s, _) in enumerate(p.pieces))
            p.split = 0
        elif k:  # a state file: the states, then the rows behind the last whole block
            tail = p.n - (p.n - 1) // BLOCK * BLOCK
            p.split = len(p.pieces) - k
            fits = p.split > 0 and all(not s or i not in widths or s == widths[i] * tail for i, (s, _) in enumerate(p.pieces[p.split:]))
        else:
            fits, p.split = True, len(p.pieces)
        if fits:
            good.append(p)
        else:
            rejected.append((p.name, "another layout"))
    disk = {"rows": 0, "states": 0}
    for p in good:
        disk["states"] += sum(s for s, _ in p.pieces[:p.split])
        disk["rows"] += sum(s for s, _ in p.pieces[p.split:])
    m, used, measured = Measure(asked), {"r": 0, "s": 0}, 0
    # rows files first: a whole block says the layout of the rows. By name is by hash: as good as picked by chance.
    for p in sorted(good, key=lambda p: (p.kind != "r", p.name)):
        kind = "r" if p.kind == "r" else "s"
        if most and used[kind] >= most:
            continue
        try:
            pieces = p.read()
        except (Bad, OSError) as e:
            rejected.append((p.name, str(e) if isinstance(e, Bad) else "cannot be read"))
            continue
        used[kind] += sum(map(len, pieces))
        measured += 1
        for i, piece in enumerate(pieces[:p.split]):
            m.state(piece, i)
        for i, piece in enumerate(pieces[p.split:]):
            if i in widths:
                m.rows(piece, i, widths[i])
    return m, disk, measured, bool(k)


def mb(n):
    return "%.1f MB" % (n / 1e6)


def best_ratios(classes):
    """{"rows" | "states": size against now, in parts of 1}; for each part of the rows the better of as it is and as differences"""
    out = {}
    for group in ("rows", "states"):
        mine = [(n, min(coded, classes.get(("diff", name), (0, 0, coded))[2]) if group == "rows" else coded)
                for (g, name), (n, _, coded) in classes.items() if g == group]
        if mine:
            out[group] = sum(n * coded for n, coded in mine) / sum(n for n, _ in mine) / 8
    return out


def unpack_speed(data, codec):
    """(size of `data` packed, in parts of 1; MB/s at which this PC unpacks it again, one core)"""
    packed = codec.compress(data)
    began, times = time.perf_counter(), 0
    while time.perf_counter() - began < 0.1:
        codec.decompress(packed)
        times += 1
    return len(packed) / len(data), len(data) * times / (time.perf_counter() - began) / 1e6


def codec_lines(m):
    """what two packers of the standard library do with a sample of each group"""
    for group, (plain, sorted_) in m.lzma.items():
        if plain:
            what = "rows as differences" if group == "diff" else group
            one, two = (len(lzma.compress(bytes(x), preset=6)) / len(x) for x in (plain, sorted_))
            print("  lzma, %s of %s: %.0f%% as they are, %.0f%% sorted by position" % (mb(len(plain)), what, 100 * one, 100 * two))
            ratio, speed = unpack_speed(bytes(sorted_), zlib)
            print("  zlib, the same sorted by position: %.0f%%, unpacks at %.0f MB/s" % (100 * ratio, speed))


def verdict(saved, both, worth, disk):
    """two lines: is packing worth building, and how fast must unpacking be for a chat to load sooner"""
    share = saved / both
    print("verdict   : packing would save about %.0f%% of the shelf: %s (the line is %g%%, --worth)"
          % (100 * share, "worth building" if 100 * share >= worth else "not worth building", worth))
    if share > 0:
        print("            a chat loads sooner only if unpacking runs above %.0f MB/s (a disk of %g MB/s, --disk)" % (disk / share, disk))


def report(m, disk, split):
    """print one folder; (bytes on disk, bytes that packing would save)"""
    classes = m.classes()
    found = sorted({"%s with head size %d" % v for v in m.layouts.values() if v})
    if disk["rows"]:
        how = "as asked" if m.asked else "found by itself"
        print("  rows are  : %s" % (", ".join(found) + " (" + how + ")" if found else "of no layout that was found (f16?): --kv and --head-dim say it"))
    print("  %-26s %12s %9s %13s %9s" % ("", "measured", "order-0", "per position", "packed"))
    for group in ("rows", "diff", "states"):
        for (_, name), (n, plain, coded) in sorted((c, v) for c, v in classes.items() if c[0] == group):
            label = "states (f32)" if group == "states" else "%s %s" % (group, name)
            print("  %-26s %12s %9.2f %13.2f %8.0f%%" % (label, mb(n), plain, coded, 100 * coded / 8))
    ratio = best_ratios(classes)
    if "states" in ratio:
        by = [[0, 0] for _ in range(4)]
        for (group, _, _, j), table in m.tables.items():
            if group == "states":
                n = sum(table.values())
                by[j][0] += n
                by[j][1] += n * bits(table.values(), n)
        print("  states by byte of a number, lowest first, bits of 8: %s" % "  ".join("%.2f" % (h / n) for n, h in by if n))
    print("  (bits of 8 a byte; packed: size by the per-position code, in percent of now; diff: each byte less that of the token before)")
    codec_lines(m)
    saved = sum(disk[g] * (1 - ratio[g]) for g in ratio)
    for group in ratio:
        sizes = [sum(t.values()) for (g, _, _, _), t in m.tables.items() if g == group]
        if sum(n * n for n in sizes) < FEW * sum(sizes):  # the size of the table that a byte is in, on average
            print("  few bytes of %s for each position: \"per position\" is likely more hopeful than a real code" % group)
    both = disk["rows"] + disk["states"]
    if not split:
        print("  no file of a whole block of 1,024 tokens here: the rows in the state files count as states")
    if both:
        print("  estimate  : " + ", ".join("%s %.2f of their size" % (g, ratio[g]) for g in ratio) + "; together %s of %s could be saved (%.0f%%)" % (mb(saved), mb(both), 100 * saved / both))
    return both, saved


def find(path):
    """folder -> [(path, kind, number)], and the number of *.shelf files with a name that the shelf does not give"""
    folders, odd = {}, 0
    if os.path.isdir(path):
        top = scan(path)
        inner = sorted(e.path for e in top if e.is_dir(follow_symlinks=False))
        files = [(path, e.name) for e in top] + [(d, e.name) for d in inner for e in scan(d)]
    else:
        files = [(os.path.dirname(path) or ".", os.path.basename(path))]
    for folder, name in sorted(files):
        hit = NAME.fullmatch(name)
        if hit:
            folders.setdefault(folder, []).append((os.path.join(folder, name), hit[1], int(hit[2])))
        elif name.endswith(".shelf"):
            odd += 1
    return folders, odd


def scan(folder):
    try:
        with os.scandir(folder) as it:
            return list(it)
    except OSError:
        print("a folder cannot be read", file=sys.stderr)
        return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default=os.path.join(os.environ.get("RUSTING_DIR") or os.path.join(ROOT, "runs", "rusting"), "shelf"))
    ap.add_argument("--max-mb", type=float, default=128)
    ap.add_argument("--kv", choices=("q8", "q4", "f16"))
    ap.add_argument("--head-dim", type=int)
    ap.add_argument("--worth", type=float, default=20)
    ap.add_argument("--disk", type=float, default=500)
    a = ap.parse_args(argv)
    if a.disk <= 0:
        ap.error("--disk: MB/s, more than 0")
    if bool(a.kv) != bool(a.head_dim):
        ap.error("--kv and --head-dim go together")
    if a.head_dim is not None and (a.head_dim <= 0 or a.head_dim % 32 or a.head_dim > 4096):
        ap.error("--head-dim: a multiple of 32, up to 4096")
    if not os.path.exists(a.path):
        print("no shelf at %s (it is written with: start rusting --shelf 8)" % a.path, file=sys.stderr)
        return 1
    folders, odd = find(a.path)
    both, saved, measured = 0, 0, 0
    for folder, files in sorted(folders.items()):
        name = os.path.basename(os.path.abspath(folder))
        print("folder %s: %d files of the shelf" % (name if re.fullmatch("[0-9a-f]{16}", name) else "(given)", len(files)))
        pages, rejected = [], []
        for path, kind, number in files:
            try:
                pages.append(Page(path, kind, number))
            except (Bad, OSError) as e:
                rejected.append((os.path.basename(path), str(e) if isinstance(e, Bad) else "cannot be read"))
        m, disk, count, split = measure_folder(pages, (a.kv, a.head_dim) if a.kv else None, int(a.max_mb * 1e6), rejected)
        measured += count
        for why, n in sorted(collections.Counter(why for _, why in rejected).items()):
            print("  rejected  : %d %s, such as %s" % (n, why, min(f for f, w in rejected if w == why)))
        if count:
            print("  on disk   : rows %s, states %s; %d files measured" % (mb(disk["rows"]), mb(disk["states"]), count))
            b, s = report(m, disk, split)
            both, saved = both + b, saved + s
    if odd:
        print("%d files *.shelf with names that the shelf does not give: not opened" % odd)
    if not measured:
        print("nothing to measure here", file=sys.stderr)
        return 1
    if len(folders) > 1 and both:
        print("all folders: %s of %s could be saved (%.0f%%)" % (mb(saved), mb(both), 100 * saved / both))
    if both:
        verdict(saved, both, a.worth, a.disk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
