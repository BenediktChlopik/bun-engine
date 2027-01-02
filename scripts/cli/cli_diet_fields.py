"""The switches of "start diet" that the web page's "Tools" offers (scripts/page/extras.js). flag: the word of "diet"; type: "flag" or "number"; of: a number
that goes with a flag ("--trim=4000"); needs: a file of EXTRAS (cli_qwen4.py); warn: asked before the start"""


def flag(word, label, help, **more):
    return dict(flag=word, type="flag", label=label, help=help, **more)


def number(word, label, hint, help, **more):
    return dict(flag=word, type="number", label=label, hint=hint, help=help, **more)


DIET_FIELDS = [
    flag("--only-near", "Only what is near enough (thresholds)", "Off, as usual: the best hits of your databases and of the memory go along with every question, also in short chats, near or not. Never what stands in the chat word for word already. A database's own score still holds."),
    number("--vector-share", "Vector area (per cent of the context window)", "0", "1 to 60: how much of the model's context window goes to what was found: databases, passages and memory, 2:2:1. The window is asked from the model. A share or token field below that you fill keeps its part. 0 or empty: the fields below alone."),
    number("--context-window", "Context window of the model (tokens)", "asked", "Only with the vector area, if the model does not tell it. Without either, the budget stands in, and the log says so."),
    number("--budget", "Budget of a chat (tokens)", "16384", "A longer chat is shortened to this. From 2048."),
    number("--share", "Part of the budget for passages of the older chat (per cent)", "25", "0 to 75."),
    number("--passage-least", "Passage of the chat from score", "0.55", "For passages added to later questions of a shortened chat. Usual with \"Only what is near enough\": 0.55, by words 0.2; else none."),
    flag("--no-embed", "Without the embedding model", "Passages and database pieces are found by their words only. Saves its memory. Not with JEPA."),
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
    number("--source-least", "Database text from score", "0.55", "How near a piece has to be; filled, it holds also without \"Only what is near enough\". A database's own setting goes first."),
]
