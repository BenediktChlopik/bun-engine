"""The checksum of a large file. A model has up to 17 GB: what was read is given back to the system at once, or it would push out of the page cache what
the PC needs meanwhile (with 16 GB of RAM, everything)."""

import hashlib
import os

BLOCK = 1 << 22


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        done = 0
        while block := f.read(BLOCK):
            digest.update(block)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), done, len(block), os.POSIX_FADV_DONTNEED)
            done += len(block)
    return digest.hexdigest()
