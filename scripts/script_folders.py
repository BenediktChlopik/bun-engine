"""Puts every folder of scripts/ on the import path. The scripts find each other by their plain names (import ports, import rusting as R),
whichever folder they are in, so every name is there once.

A script in one of the folders starts with

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import script_folders

and what is outside scripts/ (bin/bun-engine, tests/, benchmarks/) with the path of scripts/ in place of that."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# cli: the parts of bin/bun-engine.   launchers: plan, start and tune an engine.   servers: what stands in front of an engine or beside it.
# pool: several models behind one address.   tools: what the others share (ports, RAM) and what does a job of its own (hardware, LoRA, mathematics).
# Here at the top: what something outside this checkout calls by its path (a git hook, a systemd unit, the GitHub job, another PC, the docs).
ALL = ("cli", "launchers", "servers", "pool", "tools")

sys.path[:0] = [p for p in [HERE] + [os.path.join(HERE, d) for d in ALL] if p not in sys.path]


def where(name):
    """the path of a file of scripts/, whichever folder it is in; None: there is none"""
    for folder in ("",) + ALL:
        file = os.path.join(HERE, folder, name)
        if os.path.isfile(file):
            return file
    return None
