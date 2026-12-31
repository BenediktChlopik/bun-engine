#!/usr/bin/env python3
"""Whether a model file lies where reading it is slow: a hard drive, NTFS or exFAT (Linux reads those through FUSE), a share over the network.
What neither the card nor the RAM holds of a model is read from there while the model writes.

usage: rusting_drive.py FILE    prints "drive=WHAT" for a slow one, else nothing ("cluster --rusting" asks the other PCs that way)"""
import os
import sys

NETWORK = ("nfs", "nfs4", "cifs", "smb3", "smbfs", "9p", "afs", "ceph", "fuse.sshfs")


def mount_of(path, table="/proc/self/mountinfo"):
    """(file system, device as "major:minor", source) of the mount that holds PATH, or None"""
    best, found = "", None
    with open(table, encoding="utf-8", errors="replace") as f:
        for line in f:
            left, _, right = line.partition(" - ")
            fields, rest = left.split(), right.split()
            if len(fields) < 5 or len(rest) < 2:
                continue
            point = fields[4].replace("\\040", " ")
            if (path == point or path.startswith(point.rstrip("/") + "/")) and len(point) >= len(best):
                best, found = point, (rest[0], fields[2], rest[1])
    return found


def rotational(device, source, system="/sys"):
    """whether the block device behind DEVICE (or SOURCE, where the number is made up, as with btrfs) is a hard drive"""
    block = system + "/dev/block/" + device
    if not os.path.exists(block) and source.startswith("/dev/"):
        block = system + "/class/block/" + os.path.basename(os.path.realpath(source))
    for folder in (block, os.path.realpath(block) + "/.."):  # a partition has no queue of its own: its drive has
        try:
            with open(folder + "/queue/rotational", encoding="ascii") as f:
                return f.read().strip() == "1"
        except OSError:
            pass
    return False


def slow(path, table="/proc/self/mountinfo", system="/sys"):
    """why reading PATH is slow, or "" """
    try:
        found = mount_of(os.path.realpath(path), table)
    except OSError:
        return ""
    if not found:
        return ""
    kind, device, source = found
    if kind in NETWORK:
        return "a share over the network (%s)" % kind
    if kind == "fuseblk":
        return "NTFS or exFAT, which Linux reads through FUSE"
    if kind == "fuse.shfs":
        return "a user share of Unraid, read through FUSE (/mnt/cache or /mnt/diskN reads the same file directly)"
    return "a hard drive" if rotational(device, source, system) else ""


def words(where):
    """what to say about slow(); "" for a fast drive"""
    return where and "the model lies on %s: what neither the card nor the RAM holds of it is read from there, which is slow. A copy on an SSD helps" % where


if __name__ == "__main__":
    what = slow(sys.argv[1]) if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]) else ""
    if what:
        print("drive=" + what)
