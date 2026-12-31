"""--hand-over of "cluster --rusting": the order of the PCs for it, and whether the PC that writes can hold the model at all.
A part of rusting_cluster.py.

Why: with --hand-over that PC writes with all layers. What its card does not hold of them stays in its RAM, and where the RAM is too small it is
read from the drive for every word. A real start of three PCs wrote 2 to 6 tok/s that way, on a PC with about 9 GiB of RAM free and 16 GiB of
model (issue #101). Without --hand-over every PC holds only its own layers, on its own card."""
import rusting

SPARE = 2.0  # GiB of RAM that have to stay free beside what the card does not hold; rusting_options.ram_plan counts the rest


def reading_order(order):
    """ORDER (0: this PC, the last number: the other one) for --hand-over: the helpers first, this PC next to last. Everything a worker computes goes
    through this PC's cable to the other one; last of the workers, this PC sends it twice as little to a helper (patch 60)"""
    last = len(order) - 1
    return [i for i in order if 0 < i < last] + [0, last]


def too_small(said, tokens, kv):
    """why the PC that writes cannot hold the whole model, or "" (also while something of it is not known). SAID: what it says about itself"""
    size, mib, total, free = (said.get(x) for x in ("size", "mib", "ram", "avail"))
    if not (size and mib and total and free):
        return ""
    in_ram = mib <= rusting.SMALL  # a small card keeps the chats' window in the RAM
    need, spare = rusting.ram_plan(None, mib, tokens, kv, in_ram, size=size, now=(total, free))
    if spare >= SPARE:
        return ""
    return "%.1f GiB of the model and its window would stay in its RAM, where %.1f are free (%g more have to stay free)" % (need, free, SPARE)


def order_for(a, said, order, kv):
    """the order of the layers with --hand-over. Where the PC that writes cannot hold the model, writing goes through all PCs as without the option,
    and A is changed so: --else-split is its --split then; without one, --split numbers (given in the order of reading) move with their PCs.
    "--hand-over-always": as asked for"""
    reading = reading_order(order)
    why = "" if a.hand_over == "always" or a.dry_run else too_small(said, a.ctx * a.users, kv)
    if not why:
        return reading
    print("hand-over: off for this start, %s cannot hold the model: %s. Writing goes through all PCs, which then hold their own layers each. "
          "--hand-over-always does it anyway" % (a.other, why), flush=True)
    a.hand_over = None
    given = a.split.split(",") if a.split and a.split[:1].isdigit() else []
    if a.else_split:
        a.split = a.else_split
    elif len(given) == len(order):
        by_pc = dict(zip(reading, given))
        a.split = ",".join(by_pc[i] for i in order)
    return order
