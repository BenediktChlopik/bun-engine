"""RustingStrata, the settings of "rusting run" (its options: rusting_table.py): the engine's switches, which of them a card and its RAM get, and what the RAM allows.
A part of rusting.py, which is the file to start and to import."""

import glob
import ipaddress
import os
import re
import shutil
import socket
import subprocess

import ports
import qwen4_files
import ram
from rusting_files import BIN, deepseek, die, FLASH_NEXT, flash_next_file, model, muse, ROOT, STATE
from rusting_table import QWEN_ONLY, run_parser, SWITCHES, VALUES  # noqa: F401  others take them from here

LONG = 65536  # from this window on a small card has to keep it in RAM, and a middle one has more room for experts with it in 8 bits
LONG_SMALL = (("--kv", "q8"), ("--kv-host", "all"), ("--chunk", "dynamic"))
PLAIN_SMALL = LONG_SMALL[:2] + (("--chunk", "512"),)  # what starts without our patches (issue #24)
# the engine's 16 bits take 5 GB at 256K; on an RTX 3060 8 bits took its owner from 52 to 72 tok/s (issue #139, Qwen4 in RustingStrata on three small cards.md)
LONG_MIDDLE = (("--kv", "q8"), ("--chunk", "dynamic"))
FEW_RAM = 24  # GiB: below it the window of a small card is in 4 bits, because the RAM runs out before the card does
# patches/rustingstrata, on a small card (none changes what is computed; a longer prompt piece rounds a little differently):
# the saved state in RAM (02); faster kernels for the experts on the CPU, and their rows fetched ahead (12); a step of writing in fewer launches (28);
# a reply and the last turn's start stay read, also with --parallel (29); the SSD is asked early for the experts that a prompt needs, and side requests
# below 2048 tokens leave the RAM before a long chat does (49)
SMALL_ENV = {"STRATA_SAVED_HOST": "1", "STRATA_IQ3_FAST": "1", "STRATA_ROW_PF": "1568", "STRATA_HC_FUSE": "1", "STRATA_KEEP_TURNS": "1",
             "STRATA_SSD_ASK": "1", "STRATA_KEEP_LONG": "2048"}
SLOT_DRAFTS = {"STRATA_PARALLEL_DRAFTS": "1", "STRATA_MTP_WINDOW": "32768"}  # with --parallel: a chat that writes alone drafts (31)
# with a window that lies in RAM: its RAM grows with the chat (14), the draft head keeps 32768 tokens (15), prompts borrow the experts' room (16)
LONG_ENV = {"STRATA_KV_STEPS": "1", "STRATA_MTP_WINDOW": "32768", "STRATA_PF_LEND": "1", "STRATA_PF_PARK_MB": "0", "STRATA_CHUNK_MAX": "4096"}
GTX16_CHUNK = "2048"  # its own computing is the limit there: more tokens at once would only take more room
# the window on the card: from this token on a prompt loads the picked cells only. On an RTX 3060 781 -> 950 tok/s at 128K (upstream PR 377), slower before 64K
MIDDLE_ENV = {"STRATA_CUDA_QSA_GATHER": "65536"}
# with --rpc the engine reads a prompt in pieces of one size: no growing piece, and nothing to borrow for it (16). 512 is the size that
# starts on a GTX 1660 without our patches (issue #24). And a reply is not kept (31): see STRATA_RPC_HISTORY
RPC_CHUNK = 512
RPC_OFF = ("STRATA_PF_LEND", "STRATA_PF_PARK_MB", "STRATA_CHUNK_MAX", "STRATA_KEEP_TURNS")
# the other PC computes the next piece while this one computes; when the other PC is lost, the server ends; and the next turn starts where
# the history ended, because the other PC cannot hold a reply's state beside it: a reply whose thoughts the next prompt leaves out would
# make both read the whole chat again (35)
# a chat that loses its place stays in RAM, each PC its own layers, up to --cache-ram for both together (55)
RPC_ENV = {"STRATA_RPC_AHEAD": "1", "STRATA_RPC_EXIT": "1", "STRATA_RPC_HISTORY": "1", "STRATA_RPC_PARK": "1"}
RPC_ONE = {"STRATA_RPC_GUESS": "auto"}  # one chat: the other PC computes a guessed token ahead (38), if that is faster than drafts
SHELF_FREE = 10  # GB of the disk that --shelf does not touch
SMOOTH_SHELF, SMOOTH_REST = 8, "600"  # --smooth: GB of the shelf; seconds after which the chats leave the RAM
SHELF_CACHE = 512  # MB for chats put aside with --shelf and little RAM: what does not fit comes back from the SSD in a second or so
# What a start can count on in RAM, in GiB (estimates from issue #139, 08-files-and-machine.md): a card holds its size less
# CARD_REST of weights (buffers, the room kept free); the rest of the model file stays in RAM. A window takes KV_BYTES a token; one in RAM grows with
# the chat (patch 14), so WINDOW_COUNTED tokens of it count. SYSTEM_RAM is for the system itself. UD-IQ3_XXS, 6 GB card, 16 GB of RAM: 12 of 14 GiB
CARD_REST, SYSTEM_RAM, WINDOW_COUNTED = 1.8, 1.5, 65536
KV_BYTES = {"q4": 5200, "q8": 10400, "f16": 20800}
# --cache-ram, MB of RAM for the chats put aside (#148): up to MORE_CACHE where CACHE_FREE GiB stay free beside it, so that the PC does not swap;
# ENGINE_CACHE is what the engine takes by itself
MORE_CACHE, CACHE_FREE, ENGINE_CACHE = 8192, 2.0, 4096
# What the chats of --parallel take of the card, by the engine's own rule (load_part in gpu_model.rs): half of what is left beside the weights, the buffers and other programs
# (CARD_TAKEN MiB) is for chats, the other half for experts. A chat needs SLOT_STATE MiB, SLOT_INDEX bytes a token for the search of its window, and the window if it lies
# there. The engine lowers --parallel to what fits without a word: at 256K on 12 GB to one. The numbers give the same as 12 plans on the simulated card
CARD_TAKEN, SLOT_STATE, SLOT_INDEX = 3400, 97, 1340
SMALL = 8192  # MiB: a GTX 1660 or RTX 2060 has 6144
LARGE = 24000  # MiB: from here on the engine decides, the model fits
TOGETHER = 20000  # MiB of all cards of one model: see window_size
DFLASH_DRAFTS = 7  # tokens a step at most: its block has 8 places, and the first one is the token that is there already
DFLASH_WINDOW = "2048"  # tokens DFlash2 for Qwen4-35B looks back (its sliding_window)
# Nothing idles (the owner's wish of 29 December 2026). While a prompt is read, the card computes and the CPU only copies: with CPU_READS the
# CPU computes a part of the experts that are not on the card, and the engine moves that part until both take the same time for a layer.
# The CPU rounds differently from the card, as it does for every token that is written, so answers can differ a little, also between two
# runs. Never measured on a card by us; the engine's own benchmark commands use it, with the model in RAM (--arena), which 16 GB do not allow
CPU_READS = "--prefill-cpu"
# ... and a second card of the PC joins by itself if it is as small as the first (below LARGE), has JOIN MiB or more and no program holds
# BUSY MiB of it (a game, another model)
JOIN, BUSY = 4096, 1024


def skip_range(text):
    """A and B of --draft-skip A-B, None if it is not such a range"""
    a, _, b = text.partition("-")
    return (int(a), int(b)) if a.strip().isdigit() and b.strip().isdigit() and 1 <= int(a) <= int(b) else None


def dflash_file(name="usual"):
    """the DFlash2 draft model of --dflash; None: not there. "usual": DFLASH_MODEL, or what "download dflash2" fetched"""
    if name not in ("usual", True):
        return os.path.abspath(name) if os.path.exists(name) else None
    given = os.environ.get("DFLASH_MODEL")
    if given:
        return given if os.path.isfile(given) else None
    folder = os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth"  # where bin/bun-engine puts it
    there = [f for d in dict.fromkeys((os.path.dirname(os.path.dirname(model())), folder)) for f in glob.glob(glob.escape(d) + "/MTP/dflash-*.gguf")]
    return min(there, key=os.path.getsize, default=None)  # the smaller one leaves more room for experts


def settings(a):
    if any("=" not in x for x in a.set):
        die("--set wants NAME=VALUE")
    return dict(x.split("=", 1) for x in a.set)


def shelf(wanted):
    """what the engine reads about --shelf GB ({}: none), and what to say about it"""
    if wanted is None:
        try:
            wanted = float(os.environ.get("RUSTING_SHELF") or 0)
        except ValueError:
            die("RUSTING_SHELF wants a number of GB")
    if wanted <= 0:
        return {}, ""
    folder = there = STATE + "/shelf"
    have = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(folder) for f in files) / 2**30
    while not os.path.isdir(there):
        there = os.path.dirname(there)
    fits = min(wanted, have + shutil.disk_usage(there).free / 2**30 - SHELF_FREE)
    if fits < 1:
        return {}, "off, the disk is too full (%d GB of it stay free)" % SHELF_FREE
    return {"STRATA_SHELF": folder, "STRATA_SHELF_GB": "%.1f" % fits}, "what was read stays in %s, up to %.1f GB. The chats lie there unencrypted" % (folder, fits)


def slow_first(c):
    """the order of the cards for one model on several: the last one also computes the output and the drafts, so the fastest goes last. A GTX 16
    first, then by memory: GTX 1660, RTX 2060, RTX 3060"""
    return "GTX 16" not in c[1].upper(), c[2]


def window_size(use):
    """MiB of the card that decides where a long window lies (long_window). For one model on several cards usually the smallest one. But from TOGETHER
    MiB on, such as a GTX 1660, an RTX 2060 and an RTX 3060, they hold nearly the whole model beside a window in 8 bits, and each card only
    keeps the window of its own layers: then as on a card of 12 GB, not in RAM"""
    size = min((c[2] for c in use), default=0)
    return max(size, SMALL + 1) if len(use) > 1 and 0 < size <= SMALL and sum(c[2] for c in use) >= TOGETHER else size


def usual_card(found):
    return next((c[0] for c in found if "GTX 16" in c[1].upper()), found[0][0])


def in_use():
    """{number: MiB of the card that programs hold now}; {} if nvidia-smi does not say"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = ([y.strip() for y in x.split(",")] for x in r.stdout.splitlines())
    return {int(p[0]): int(p[1]) for p in rows if len(p) == 2 and p[0].isdigit() and p[1].isdigit()}


def free_cards(a, found, used=None):
    """Qwen4 without --main and --cards: the usual card and every other small one that no program uses, as --cards wants them
    (None: the usual card alone). Not in the pool, which gives each model its cards. used: in_use(), for the tests"""
    if a.main is not None or a.cards is not None or len(found) < 2 or os.environ.get("RUSTING_INSTANCE"):
        return None
    first = usual_card(found)
    if next(c[2] for c in found if c[0] == first) >= LARGE:  # the model fits that card
        return None
    used = in_use() if used is None else used
    join = [c for c in found if c[0] == first or JOIN <= c[2] < LARGE and used.get(c[0], BUSY) < BUSY]
    return ",".join(str(c[0]) for c in sorted(join, key=slow_first)) if len(join) > 1 else None


def join_free(a, found):
    """one chat of Qwen4 on one card would leave the other cards of the PC idle: sets a.cards to free_cards() and says whether it did. Only for
    what was tried with two simulated cards: one chat, no boards, no loops, no other PC, no drafts by the experts (those are for one card)"""
    other = getattr(a, "deepseek", False) or getattr(a, "muse", False) or getattr(a, "other", None) or getattr(a, "rpc", None) or a.plain or a.boards or a.loops or a.dflash or getattr(a, "jlens", None)
    if other or (a.parallel or 1) > 1 or getattr(a, "draft_skip", None) or "STRATA_CACHE_DRAFT" in dict(os.environ, **settings(a)):
        return False
    joined = free_cards(a, found)
    a.cards = joined or a.cards
    return bool(joined)


def cpu_reads(a, size, extra=(), other=False):
    """does the CPU compute a part of a prompt's experts by itself (CPU_READS)? size: MiB of the smallest card. other: not Qwen4 alone on this PC"""
    asked = a.prefill_cpu or a.no_prefill_cpu or any(x.split("=")[0] == CPU_READS for x in extra)
    return not (other or asked or a.plain or a.boards) and 0 < size < LARGE


def picked(a, found):
    """the cards to use, as cards() lists them, in the engine's order: [(number, name, MiB)]; [] without nvidia-smi"""
    if a.cards is None:
        main = a.main if a.main is not None else usual_card(found) if found else None
        numbers = [] if main is None else [main]
    elif a.cards == "all":
        numbers = [c[0] for c in sorted(found, key=slow_first)]
    elif re.fullmatch(r"\d+(,\d+)*", a.cards) and len(set(a.cards.split(","))) == len(a.cards.split(",")):
        numbers = [int(x) for x in a.cards.split(",")]
    else:
        die("--cards wants numbers of nvidia-smi such as 0,1, or all")
    for n in numbers:
        if found and n not in [c[0] for c in found]:
            die("no card %d; nvidia-smi lists %s" % (n, ", ".join("%d %s" % c[:2] for c in found)))
    return [next((c for c in found if c[0] == n), (n, "", 0)) for n in numbers]


def long_window(ctx, size, plain=False, ram=None):
    """the options for a long window (all chats together): a small card does not start without them, one below LARGE has more room for experts.
    [] = what the engine does by itself. ram: GiB, if not this PC's"""
    if ctx < LONG or not 0 < size < LARGE:
        return ()
    if size > SMALL:
        return () if plain else LONG_MIDDLE
    return tuple((f, "q4" if f == "--kv" and (ram or ram_gib()) < FEW_RAM else v) for f, v in (PLAIN_SMALL if plain else LONG_SMALL))


def chats_fit(size, ctx, kv=None):
    """how many chats of CTX tokens each the engine takes on a card of SIZE MiB. kv: the window lies on the card in so many bits, None: in RAM"""
    return max(int((size - CARD_TAKEN) / 2 / (SLOT_STATE + ctx * (SLOT_INDEX + (KV_BYTES.get(kv, KV_BYTES["f16"]) if kv else 0)) / 2**20)), 1)


def chats_in_ram(a, use, many, extra=()):
    """several chats on a card between SMALL and LARGE that has no room for their windows: these go to the RAM then, as on a small card. That also leaves the card more
    experts: 5955 of 10496 with two chats of 256K, 4237 with one that has its window on the card (simulated)"""
    size, mine = use[0][2] if len(use) == 1 else 0, a.kv_host is not None or any(x.split("=")[0] == "--kv-host" for x in extra)
    return many > 1 and SMALL < size < LARGE and not mine and not a.plain and chats_fit(size, a.ctx, a.kv or "q8") < many


def rpc_pieces(usual, chunk):
    """USUAL (long_window) for --rpc: pieces of one size"""
    return tuple(x for x in usual if x[0] != "--chunk") + (("--chunk", str(chunk)),)


def rpc_settings(ctx, size, ram, chunk, names=(), own=None):
    """for two PCs that share a model (--rpc on one, rpc-worker on the other). ctx: tokens of all chats together, size: MiB of the smaller of
    their cards, ram: GiB of the smaller of their memories. Returns (the engine's options, of which both need the same --kv; our switches for
    the worker, whose card has OWN MiB and the names NAMES)"""
    flags = rpc_pieces(long_window(ctx, size, ram=ram), chunk)
    host, mine = any(f == "--kv-host" for f, _ in flags), own or size
    return flags, {k: v for k, v in our_switches(mine, names, host or len(flags) > 1 and mine > SMALL, host).items() if k not in RPC_OFF}


def our_switches(size, names, window, host):
    """the switches of patches/rustingstrata for this card. window: it is a long one, host: it lies in RAM"""
    if not 0 < size < LARGE:
        return {}
    out = dict(SMALL_ENV)
    if window:
        out.update(LONG_ENV if host else {k: v for k, v in dict(LONG_ENV, **MIDDLE_ENV).items() if k != "STRATA_KV_STEPS"})
        if any("GTX" in n.upper() for n in names):
            out["STRATA_CHUNK_MAX"] = GTX16_CHUNK
    return out


CLUSTER_CHATS = 4  # at once on a model over several PCs where nobody says a number


def cluster_chats(ctx, kv, size, ram, pcs, file=0):
    """CLUSTER_CHATS, or 3 or 2 where by this estimate the memory does not suffice for more; says so then. ctx: tokens of one chat, kv: --kv as typed,
    size: MiB of the smallest card, ram: GiB of the smallest RAM, pcs: how many, file: bytes of the model file (0: not known, 16 GiB)"""
    for n in range(CLUSTER_CHATS, 2, -1):
        flags = dict(long_window(ctx * n, size, ram=ram))
        each, host = kv or flags.get("--kv", "f16"), "--kv-host" in flags
        # A window on a card: a worker there takes fewer chats than asked without a word, and the engine then ends at the first one too many.
        # So the smallest card has to take all of them by the rule for a whole model
        if not host and size and chats_fit(size, ctx, each) < n:
            continue
        window = n * ctx * KV_BYTES[each] / 2**30 if host else 0
        if ram and (file / 2**30 or 16.0) + window > pcs * (ram - SYSTEM_RAM + max(size / 1024 - CARD_REST, 0)):
            continue
        break
    else:
        n = 2
    if n < CLUSTER_CHATS:
        print("chats   : %d at once, not %d: by an estimate the memory of the PCs does not suffice for more (--users N: as typed)" % (n, CLUSTER_CHATS), flush=True)
    return n


def slot_drafts(size, many, window, plain=False):
    """several chats: does one that writes alone draft by itself? The draft layer takes room from the experts: simulated 1412 instead of 1567 stay on a
    6 GB card (two chats), 3968 instead of 4240 on 12 GB (four)"""
    return many > 1 and bool(window) and SMALL < size < LARGE and not plain


def ready_to_run(ds=False, muses=False, file=None):
    if not os.path.isfile(BIN):
        die("not built yet: bin/bun-engine rusting build")
    if file:
        name = next((n for n in FLASH_NEXT if flash_next_file(n) == file), None)
        for part in [file] + ([file.replace("-00001-of-", "-00002-of-")] if name else []):  # Flash-Next's n-gram table beside it
            os.path.isfile(part) or die("no file %s: bin/bun-engine %s" % (part, "download " + name if name else "get LINK fetches one"))
    elif ds:
        for file in deepseek():
            os.path.isfile(file) or die("no file %s: bin/bun-engine download deepseek" % file)
    elif muses:
        os.path.isfile(muse()) or die("no model at %s: bin/bun-engine download muse" % muse())
    elif not os.path.isfile(model()):
        die("no model at %s: bin/bun-engine download %s" % (model(), qwen4_files.asked_as(os.environ.get("QUANT_NAME", "UD-IQ3_XXS"))))


def ram_gib():
    if os.environ.get("RUSTING_RAM_GIB"):  # the tests: another PC's
        return float(os.environ["RUSTING_RAM_GIB"])
    return ram.total()


def ram_now():
    """(GiB of RAM in this PC, GiB that a new program can get now)"""
    if os.environ.get("RUSTING_RAM_GIB"):  # the tests: another PC's
        return (float(os.environ["RUSTING_RAM_GIB"]),) * 2
    return ram.total(), ram.available()


def ram_plan(file, cards, tokens, kv, in_ram, size=None, now=None):
    """an estimate in GiB: (what the model and its window keep in RAM, what this PC has left beside that; below 0: the SSD has to help).
    cards: MiB of all cards together, tokens: the window of all chats, in_ram: the window lies in RAM.
    For another PC: size, the bytes of its model file, and now, what ram_now() would say there"""
    weights = size / 2**30 if size else os.path.getsize(file) / 2**30 if os.path.isfile(file) else 0
    each = KV_BYTES.get(kv, KV_BYTES["f16"]) / 2**30
    on_card = max(cards / 1024 - CARD_REST - (0 if in_ram else tokens * each), 0)
    need = max(weights - on_card, 0) + (min(tokens, WINDOW_COUNTED) * each if in_ram else 0)
    total, free = now or ram_now()
    return need, min(total - SYSTEM_RAM, free) - need


def window_grows(tokens, kv, in_ram):
    """GiB that the window still takes beside what ram_plan counts, once the chats fill it"""
    return max(tokens - WINDOW_COUNTED, 0) * KV_BYTES.get(kv, KV_BYTES["f16"]) / 2**30 if in_ram else 0


def more_cache(spare, share=1.0):
    """MB of --cache-ram that fit into SPARE GiB, CACHE_FREE of them left free: at most MORE_CACHE, in steps of 256. SHARE: this PC holds that part"""
    return min(MORE_CACHE, max(int((spare - CACHE_FREE) / share * 1024) // 256 * 256, 0))


def chats_ram(total, spare, grows, shelf, pool):
    """(MB of --cache-ram for the chats put aside, the usual figure where they get less than it, else 0); (0, 0): the engine's own limit.
    total: GiB of RAM; spare, grows: ram_plan and window_grows; shelf: chats leave for the SSD anyway; pool: another model may run beside"""
    more = 0 if shelf or pool else more_cache(spare - grows)
    if total >= FEW_RAM:
        return (more if more > ENGINE_CACHE else 0), 0
    most = SHELF_CACHE if shelf else 1024 if pool else 2048
    whole = lambda gib: min(most, max(256, int(gib * 1024) // 256 * 256))
    # A full window wants its room too; for a chat that far the ones put aside give way, but not below 1 GB as long as the model fits
    cache = max(whole(spare - grows), min(whole(spare), 1024), more)
    return cache, most if cache < most else 0


def cluster_cache(pcs, split, tokens, kv, size):
    """MB of --cache-ram for one model on several PCs that each hold their own layers, and so their share of the chats put aside (--cache-ram counts
    all of it, patch 55): more than ENGINE_CACHE only where every PC has the room, else 0, the engine's own. pcs: (GiB of RAM, GiB free, MiB of card) in the
    order of their layers; split: "--split" as numbers; tokens: the window of all chats; size: bytes of the model file. Something unknown: 0"""
    parts = [float(x) for x in split.split(",")] if split and split[0].isdigit() else []
    if len(parts) != len(pcs) or not size or not all(x for pc in pcs for x in pc) or min(parts) <= 0:
        return 0
    most = MORE_CACHE
    for (total, free, mib), part in zip(pcs, parts):
        share = part / sum(parts)
        rows, in_ram = int(tokens * share), mib <= SMALL  # its layers' part of each token's rows
        spare = ram_plan(None, mib, rows, kv, in_ram, size=size * share, now=(total, free))[1]
        most = min(most, more_cache(spare - window_grows(rows, kv, in_ram), share))
    return most if most > ENGINE_CACHE else 0


def ram_words(need, spare):
    """what to say about ram_plan; "" while there is room"""
    if spare >= 1:
        return ""
    if spare >= 0:
        return "about %.1f GiB of the model and its window stay in RAM, and only %.1f GiB are left: close other programs before a long chat" % (need, spare)
    return ("about %.1f GiB of the model and its window stay in RAM, %.1f more than this PC has free: the SSD helps out, which is slower and makes speeds jump. "
            "What helps: closing other programs, no desktop, a smaller file (bin/bun-engine download UD-IQ2_S: 3 GB less, answers change a little), or one "
            "model on two PCs, each with its part of it (bin/bun-engine cluster --rusting)" % (need, -spare))


def own_names():
    """the names and addresses under which other PCs reach this one"""
    name = socket.gethostname().split(".")[0].lower()
    found = [name, name + ".local", name + ".lan", socket.gethostname().lower()] if name else []
    try:
        with open(os.environ.get("RUSTING_FIB", "/proc/net/fib_trie")) as f:  # RUSTING_FIB: the tests, another PC's
            found += re.findall(r"\|-- (\S+)\n\s+/32 host LOCAL", f.read())
    except OSError:
        pass
    try:
        with open("/proc/net/if_inet6") as f:
            found += ["[%s]" % ipaddress.ip_address(bytes.fromhex(line.split()[0])) for line in f]
    except OSError:
        pass
    return [x for x in dict.fromkeys(found) if not x.startswith("127.") and x not in ("[::1]", "localhost", "localhost.local", "localhost.lan")]


def network(host):
    """for a server that the network reaches without a key: the engine answers only requests that name a host it knows (against web pages that point
    their own name at this PC), and it does not know its own LAN address. {} for a server of this PC alone"""
    if host in ("", "localhost", "::1") or host.startswith("127."):
        return {}
    given = [x.strip() for x in os.environ.get("STRATA_ALLOWED_HOSTS", "").split(",") if x.strip()]
    return {"STRATA_ALLOWED_HOSTS": ",".join(dict.fromkeys(own_names() + given))}


def card_env(use, env):
    """the environment that shows the engine these cards and NVIDIA's kernel compiler; says which cards"""
    if use:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(str(c[0]) for c in use))
        print("%s : %s%s" % ("cards  " if len(use) > 1 else "card   ", ", ".join("%d%s" % (n, " (%s)" % name if name else "") for n, name, _ in use),
                             "   one model, its layers divided" if len(use) > 1 else ""))
    cuda = os.environ.get("CUDA_PATH", "")
    if not env.get("STRATA_NVRTC") and os.path.exists(cuda + "/lib/libnvrtc.so"):  # the engine compiles its kernels with NVRTC
        env["STRATA_NVRTC"] = cuda + "/lib/libnvrtc.so"
        env["LD_LIBRARY_PATH"] = ":".join(x for x in (cuda + "/lib", env.get("LD_LIBRARY_PATH")) if x)
    return env
