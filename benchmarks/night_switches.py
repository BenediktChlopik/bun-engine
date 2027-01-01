"""The switches that the night shift measures by itself, without and with: are the answers the same, and is it faster? One entry per switch, and that
is all it takes: "switchbench" reads it, and "cardtest" makes a test NEW-NAME of it. A switch that the built engine does not know (yet), and one whose
hardware, model or PCs are missing, is "skipped". Nothing here sets a switch for anybody: what "rusting tune" takes over stands in its own lists.

name     the test is NEW-NAME
sets     "VARIABLE=VALUE" of the engine (several with spaces between), or "--option VALUE" of "rusting run". A build has to know the first one: put
         the newest in front
source   where it comes from, for the report
what     the question
where    "card": one card, the model on this PC. "rtx20": the same on an RTX 20. "2pcs" / "3pcs": one model over this PC and the PCs of "cluster pcs"
answers  "same": they have to be those without the switch, else the test fails. "may": other answers are only told (where drafts decide a near tie
         another way). "changes": the switch changes them by design
both     words of "rusting run" for both sides, such as ("--mtp", "2") for a switch of drafts: without them such a switch does nothing
needs    more of what cardtest_cases.py writes behind "needs": "noavx512", "experts:IQ3_S"
cpu      True: the switch is about the CPU's share of a prompt, so the answers are not compared a second time without that share
log      text: the last lines of the engine's log that hold it are kept with each result (a hit rate, a time)"""


RUNS = 2  # of each side: the night stays short; "switchbench --only NAME" takes three


def switch(name, sets, source, what, where="card", answers="same", both=(), cpu=False, log="", needs=""):
    assert where in ("card", "rtx20", "2pcs", "3pcs") and answers in ("same", "may", "changes"), name
    return {"name": name, "sets": sets, "source": source, "what": what, "where": where, "answers": answers, "both": list(both), "cpu": cpu, "log": log, "needs": needs}


DRAFTS = ("--mtp", "3")
# one chat on several PCs: the guess comes from the draft head, so it has to be loaded. Else "STRATA_RPC_GUESS=auto" decides by its own measurement
GUESS = ("--mtp", "1", "--set", "STRATA_RPC_GUESS=1")  # both sides guess where they can: on three PCs only the switch makes that so
ROUNDS = ("--mtp", "3", "--set", "STRATA_RPC_GUESS=0")  # rounds are rounds of drafts: with guesses in their place nothing is to see
SWITCHES = (
    switch("guess-first", "STRATA_RPC_GUESS_FIRST=1", "#141 point 1, patch 74", "one chat on three PCs: the first one computes a guessed token ahead", where="3pcs", both=GUESS),
    switch("guess-second", "STRATA_RPC_GUESS_SECOND=1 STRATA_RPC_GUESS_FIRST=1", "#141 point 1, patch 90", "three PCs: the second one computes the guess ahead too",
           where="3pcs", both=GUESS),
    switch("draft-rounds", "STRATA_RPC_ROUNDS=1", "#141 point 2, patch 92", "two PCs: the next round of drafts is computed while one is checked", where="2pcs",
           answers="may", both=ROUNDS),
    switch("draft-misses", "STRATA_DRAFT_MISSES=32", "#141 point 4, patch 80", "count the experts that each draft misses on the card", both=DRAFTS,
           log="draft misses after"),
    switch("draft-cut", "STRATA_DRAFT_CUT=0.5", "#141 point 4, patch 81", "fewer drafts where they miss experts", both=DRAFTS, answers="may"),
    switch("draft-experts", "STRATA_DRAFT_EXPERTS=32", "#141 point 5, patch 82", "guess the experts of a draft, and count the hits", both=DRAFTS,
           log="experts of drafts guessed"),
    switch("draft-preload", "STRATA_DRAFT_PRELOAD=4", "#141 point 5, patch 83", "draft further and load those experts into RAM ahead", both=("--mtp", "1"),
           log="experts of drafts loaded ahead"),
    switch("iq3s-words", "STRATA_IQ3S_WORDS=1", "#141 point 7, patch 75", "the CPU's other way to fetch IQ3_S codebook words (files with such experts)",
           needs="noavx512 experts:IQ3_S"),
    switch("stage-predict", "STRATA_STAGE_PREDICT=1", "#141 point 8, patch 76", "prompts: the experts copied ahead are those used most so far"),
    switch("copy-ready", "STRATA_COPY_READY=1", "#141 point 8, patch 76", "prompts: experts that are in RAM are copied first"),
    switch("stage-256", "STRATA_STAGE_MIN=512 STRATA_STAGE_EARLY=256", "#141 point 9, patch 77", "prompts: all experts copied ahead, also in pieces of 512"),
    switch("pf-idle", "STRATA_PF_IDLE=1", "#141 point 6, patch 78", "how long card and CPU wait for each other in each layer", log="pf_idle piece"),
    switch("apto", "STRATA_APTO=1", "#141 point 6, patch 79", "prompts: CPU and card take experts from both ends of one list", both=("--prefill-cpu",),
           cpu=True, answers="may"),
    switch("pf-stats", "STRATA_PF_STATS=1", "#141 points 9 and 16, patch 99-110", "one line per prompt: CPU time, copies, waits", log="pf_stats:"),
    switch("verify-times", "STRATA_VERIFY_TIMES=1", "#141 point 11, patch 99-100", "how long a check takes by the number of drafts", both=DRAFTS,
           log="specfit: verify time by drafts"),
    switch("places-count", "STRATA_PLACES_COUNT=1", "#141 point 13, patch 99-101", "how often an older place of the text is right where the latest is wrong",
           both=("--spec", "ngram-mod"), log="tokens had an earlier place"),
    switch("turing-i8", "STRATA_TURING_I8=1", "#141 points 10 and 21, patch 06", "prompts on the int8 tensor cores", where="rtx20"),
)


def words(entry):
    """the words of "rusting run" that switch it on"""
    sets = entry["sets"].split()
    return sets if sets[0].startswith("--") else [w for s in sets for w in ("--set", s)]


def name_of(entry):
    """what the engine has to know: the variable, or the first option"""
    return entry["sets"].split()[0].split("=")[0]


def over_pcs(entry):
    return entry["where"] in ("2pcs", "3pcs")


def needs(entry):
    """as cardtest_cases.py writes them"""
    card = {"card": "rusting model", "rtx20": "rtx20 rusting model", "2pcs": "rusting pcs:2", "3pcs": "rusting pcs:3"}[entry["where"]]
    return " ".join(x for x in (card, "built:%s" % name_of(entry), entry["needs"]) if x)
