"""bin/bun-engine sources ...: your own sources as databases of embeddings. The work is in scripts/servers/diet_sources.py and sources_more.py; this is
their place in the table of commands, and so what the page "Embeddings" may run. Texts and questions come on standard input, not as words of a command."""

from cli_table import arg, command, opt

STDIN = opt("stdin", label="text from standard input")
JSON = opt("json", label="as JSON")
DOC = opt("doc", "DOC", "Document", hint="notes.md")


def run(word, flags=()):
    """hands the command on to "diet_sources.py word NAME ... --option value" """
    def work(names, got, extra):
        import diet_sources
        words = [word] + names
        for name, value in got.items():
            words += ["--" + name] if value is True else ["--%s=%s" % (name, value)] if name in flags else ["--" + name, value]
        diet_sources.main(words)
    return work


def declare(words, help, **more):
    word = words.split()[1]
    command(words, help, own=True, **more)(run(word, flags=("doc", "hits", "least", "tokens", "embed-port", "sparse", "vectors", "multi")))


def chats(names, got, extra):
    import diet_sources
    diet_sources.main(["chats"] + (names or ["list"]) + (["--json"] if "json" in got else []))


def inserted(names, got, extra):
    import diet_sources
    diet_sources.main(["inserted"] + (["--json"] if "json" in got else []))


command("sources inserted", "how much the running diet put into its last request: pieces and tokens, no text", options=[JSON], own=True, reads=True, label="Inserted")(inserted)
command("sources chats", "the chats that \"diet --memory\" and agents with \"memory\" keep on this PC, NOT ENCRYPTED: list | show ID | delete ID | forget",
        args=[arg("WHAT", hint="list", required=False), arg("ID", required=False)], options=[JSON], own=True, label="Chats")(chats)
NAME = [arg("NAME", hint="code")]
declare("sources add", "a new source: a database your tool writes into (prints its key), or with --url a tool of yours that is asked", args=NAME,
        options=[opt("kind", "KIND", "What goes in", hint="main or context"), opt("url", "URL", "Asked at", hint="http://127.0.0.1:9000/search"), opt("least", "X", "Leave out what the tool scores below")], label="New source")
declare("sources list", "the sources, and what is in them", options=[JSON], reads=True)
declare("sources show", "the documents of a source; --doc: the text of one", args=NAME, options=[DOC, JSON], reads=True)
declare("sources put", "files, or standard input as --doc, into a source", args=[arg("NAME", hint="code"), arg("FILE", required=False, many=True, web=False)], options=[DOC, STDIN], label="Put text")
declare("sources drop", "removes one document of a source", args=NAME, options=[DOC], label="Remove document", danger=True)
declare("sources search", "what a source has for a question", args=[arg("NAME", hint="code"), arg("WORDS", required=False, many=True)],
        options=[STDIN, JSON, opt("hits", "N", "Hits"), opt("embed-port", "PORT", "Embedding server", web=False)], reads=True)
declare("sources set", "the settings of a source: how many hits, from which score on, at most how many tokens (\"default\" takes one back)", args=NAME,
        options=[opt("kind", "KIND", "What goes in", hint="main or context"), opt("hits", "N", "Hits"), opt("least", "X", "From score"), opt("tokens", "N", "Tokens at most"), opt("sparse", "KIND", "Order by shared words", hint="bm25 or none"), opt("vectors", "FORM", "Vectors for the search", hint="int8, binary or full"), opt("multi", "KIND", "Order by tokens", hint="colbert or none")], label="Save settings")
declare("sources on", "the model gets what this source has", args=NAME, label="Switch on")
declare("sources off", "the model no longer gets what this source has", args=NAME, label="Switch off")
declare("sources key", "prints the key of a source", args=NAME, reads=True, label="Show key")
declare("sources renew", "a new key for a source; the old one stops working", args=NAME, label="New key")
declare("sources remove", "removes a source with its text", args=NAME, label="Delete", danger=True, confirm="Delete the database \"{0}\" with all its text? This cannot be undone.")
