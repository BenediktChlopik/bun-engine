#!/usr/bin/env python3
"""What one saved chat on the SSD (--shelf, patch 37) is made of: each piece of a file packed with zlib and with lzma, and how much of it is
recurrent state (#141, 24 and 25). shelf_entropy.py is the other one: the whole shelf, samples, and what a code by position would reach.

usage: python3 scripts/tools/shelf_stats.py FILE [FILE ...]      s-, p- or r-*.shelf files, in runs/rusting/shelf/<model>/
       --level N            zlib level (6)
       --preset N           lzma preset (6)
       --row-pieces N       pieces of rows in a state file, where no r- file lies beside it to say so

It only reads, and prints sizes: no tokens, no text, no bytes of a chat. A state file holds the recurrent state and the rows behind the last
whole block of 1,024 tokens; the blocks before are r- files of their own. The line "the chat" counts those with it (not packed)."""
import argparse
import glob
import lzma
import os
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401
import shelf_entropy as E  # noqa: E402

CODECS = ("zlib", "lzma")


def open_page(path):
    """a page of the shelf whose name and head fit"""
    hit = E.NAME.fullmatch(os.path.basename(path))
    if not hit:
        raise E.Bad("not a name that the shelf gives")
    return E.Page(path, hit[1], int(hit[2]))


def row_pieces(path):
    """how many pieces of rows a file of this folder has, from an r- file beside it; 0: none there"""
    seen = []
    for other in sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(path) or "."), "r-*.shelf")))[:64]:
        try:
            seen.append(len(open_page(other).pieces))
        except (E.Bad, OSError):
            pass
    return E.usual(seen) if seen else 0


def tokens(page):
    """only to find the blocks of a chat; never printed"""
    with E.open_plain(page.path) as f:
        f.seek(16)
        return f.read(4 * page.n)


def blocks_of(page):
    """(blocks needed, blocks found, their bytes): the r- files before a state, found by their tokens"""
    ids, need, found, size = tokens(page), (page.n - 1) // E.BLOCK, 0, 0
    folder = glob.escape(os.path.dirname(page.path) or ".")
    for i in range(need):
        want = ids[4 * E.BLOCK * i:4 * E.BLOCK * (i + 1)]
        for path in sorted(glob.glob(os.path.join(folder, "r-*-%d.shelf" % i))):
            try:
                block = open_page(path)
                if tokens(block) == want:
                    found, size = found + 1, size + sum(s for s, _ in block.pieces)
                    break
            except (E.Bad, OSError):
                pass
    return need, found, size


def pack(piece, level, preset):
    """(bytes with zlib, bytes with lzma); an empty piece stays empty"""
    if not piece:
        return 0, 0
    return len(zlib.compress(piece, level)), len(lzma.compress(piece, preset=preset))


def kinds(page, asked):
    """"state" or "rows" for each piece; None: a state file, and nothing says where its rows begin"""
    if page.kind == "r":
        return ["rows"] * len(page.pieces)
    k = asked or row_pieces(page.path)
    # the first piece of a state is the position ring's two numbers: a file that does not start so is of another layout
    if not 0 < k < len(page.pieces) or page.pieces[0][0] != 16:
        return None
    return ["state"] * (len(page.pieces) - k) + ["rows"] * k


def share(part, whole):
    return "%.1f%%" % (100 * part / whole) if whole else "-"


def total_line(label, sizes, whole):
    """sizes: [raw, zlib, lzma] of one kind; whole: the same of the file"""
    cells = "  ".join("%s %s (%s of now)" % (c, E.mb(sizes[i]), share(sizes[i], sizes[0])) for i, c in enumerate(CODECS, 1))
    print("  %-8s %10s, %6s of the file   %s" % (label, E.mb(sizes[0]), share(sizes[0], whole[0]), cells))


def report(page, a):
    pieces = page.read()
    kind = kinds(page, a.row_pieces)
    print("%s: %d tokens, %d pieces" % (page.name, page.n, len(pieces)))
    print("  %5s %-6s %12s %8s %8s" % ("piece", "part", "bytes", *CODECS))
    sums = {}
    for i, piece in enumerate(pieces):
        label = kind[i] if kind else "?"
        packed = pack(piece, a.level, a.preset)
        if piece:
            print("  %5d %-6s %12d %8s %8s" % (i, label, len(piece), *(share(x, len(piece)) for x in packed)))
        sums[label] = [x + y for x, y in zip(sums.get(label, (0, 0, 0)), (len(piece), *packed))]
    whole = [sum(v[i] for v in sums.values()) for i in range(3)]
    for label in ("state", "rows"):
        if label in sums:
            total_line(label, sums[label], whole)
    total_line("file", whole, whole)
    if not kind:
        print("  recurrent state: unknown, no r- file beside this one says how many pieces are rows (--row-pieces)")
        return
    state = sums.get("state", (0,))[0]
    print("  recurrent state: %s of %s, %s of the file" % (E.mb(state), E.mb(whole[0]), share(state, whole[0])))
    if page.kind != "r":
        need, found, size = blocks_of(page)
        note = "" if found == need else " (blocks are missing: the share is too high)"
        print("  the chat: this file and %d of %d blocks, %s; recurrent state %s of it%s"
              % (found, need, E.mb(whole[0] + size), share(state, whole[0] + size), note))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", metavar="FILE")
    ap.add_argument("--level", type=int, default=6, choices=range(10), metavar="N")
    ap.add_argument("--preset", type=int, default=6, choices=range(10), metavar="N")
    ap.add_argument("--row-pieces", type=int, default=0, metavar="N")
    a = ap.parse_args(argv)
    code = 0
    for number, path in enumerate(a.files, 1):
        try:
            report(open_page(path), a)
        except (E.Bad, OSError, struct.error) as e:
            # the name is not printed: a foreign file's may say anything
            print("file %d: %s" % (number, e if isinstance(e, E.Bad) else "cannot be read"), file=sys.stderr)
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
