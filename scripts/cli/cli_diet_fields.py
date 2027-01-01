"""The switches of "start diet" that the web page's "Tools" offers (scripts/page/extras.js). flag: the word of "diet"; type: "flag" or "number"; of: a number
that goes with a flag ("--trim=4000"); needs: a file of EXTRAS (cli_qwen4.py); warn: asked before the start"""


def flag(word, label, help, **more):
    return dict(flag=word, type="flag", label=label, help=help, **more)


def number(word, label, hint, help, **more):
    return dict(flag=word, type="number", label=label, hint=hint, help=help, **more)


DIET_FIELDS = [
    flag("--trim", "Shorten long tool results", "Repeats and the middle go, lines with errors stay. With recall the model can ask for the whole result."),
    number("--trim", "Tool results go whole up to (characters)", "8000", "Only with \"Shorten long tool results\". From 1000.", of="--trim"),
    flag("--recall", "The model can ask for left-out text", "The shortened request gets one more tool, recall, answered by the diet."),
    flag("--tool-repair", "Check and mend tool calls", "What can be mended without guessing is mended, else the model is asked once more."),
    flag("--memory", "Memory across chats (kept unencrypted)", "What fits a question from earlier chats goes in front of it. The text of questions and answers is kept on this PC, NOT ENCRYPTED. See and delete it on the page Embeddings.",
         warn="The memory keeps the text of your questions and the model's answers on this PC, not encrypted. Switch it on?"),
    flag("--rerank", "Rerank what was found", "A small model on the processor puts the best passages and database pieces first.", needs="rerank"),
    flag("--jepa", "JEPA orders what your databases find", "A ridge heuristic, not a trained JEPA. Needs numpy and the embedding model; silent until it has learned from your chats."),
    flag("--no-sources", "Without your embedding databases", "Nothing of them goes to the model, and no tool reaches them over HTTP."),
    number("--source-tokens", "Database text per question, at most (tokens)", "1000", "From 200 to a quarter of the budget (4096 as usual)."),
    number("--source-window", "Part of the budget kept for databases (per cent)", "0", "5 to 60: one window, filled anew with every question from what was asked and answered. The field above then has no say."),
    number("--source-least", "Database text from score", "0.55", "How near a piece has to be. A database's own setting goes first."),
]
