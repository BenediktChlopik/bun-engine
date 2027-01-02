# Vektoranschlüsse: embedding databases for your tools

A **database** here is one of your [sources](extras.md#your-own-sources): named text, cut into pieces, each with its vector. The model and your tools use the same one. bun-engine makes
the vectors, finds by meaning and shared words, and has a [JEPA connector](#jepa-connector). **Only tried with stand-ins: never run with the real embedding model or a real chat model.**
How well the right text is found, nobody has measured.

- [Start](#start) · [web page and commands](#web-page-and-commands) · [from another network](#from-home) · [HTTP for tools](#http-for-tools) · [JEPA connector](#jepa-connector) · [settings](#settings-of-a-database) · [who gets in](#who-gets-in)

## Start

```bash
bin/bun-engine download embed                 # once: the small embedding model (needs "llama build")
bin/bun-engine sources add code               # prints "key     : src-..."
bin/bun-engine start diet --url http://127.0.0.1:8080/v1      # HTTP on port 8088; it starts the embedding model itself
```

The diet gives new text its vectors, also text that was written while it was not running. A database works without a chat model behind the diet: only chats need one.
Without `start diet` the commands and the web page still write, show and search, by words (by meaning with `start embed` and vectors that the diet has made).

## Web page and commands

The page **Embeddings** (`bin/bun-engine web`; until 1 January 2027: Vectors) does all of it: new database, add text or text files, search, view and delete documents, settings, show and renew the key, on and off, delete.
It also has the embedding model (get, start, stop, log) and the reranker (get; it has no start of its own, the diet or the cluster runs it), the
connections below with an example call each, and who uses the embeddings, with where each switch is and whether it was tried with the real model.
For the databases it only runs these commands:

```bash
bin/bun-engine sources add code               # --url http://127.0.0.1:9000/search: a tool of yours that is asked instead
bin/bun-engine sources put code app.py notes.md           # each file a document under its name; the same name replaces it
bin/bun-engine sources put code --doc todo --stdin < todo.txt
bin/bun-engine sources search code how do I start the server
bin/bun-engine sources list                   # show code; show code --doc app.py
bin/bun-engine sources drop code --doc app.py             # one document
bin/bun-engine sources set code --hits 5 --least 0.4 --tokens 600
bin/bun-engine sources off code               # the model no longer gets it; "on" again
bin/bun-engine sources key code               # "renew code": another key
bin/bun-engine sources remove code            # the database with its text
```

<a id="from-home"></a>
**Smaller and faster vectors** (`sources set code --vectors int8|binary|full`, also on the page; as usual: full). It changes only how the
running program holds and compares them; the file keeps half precision, so nothing is embedded again and "full" takes it back.
`int8`: a quarter of the RAM, a comparison is somewhat slower in Python. `binary`: the signs pick the 100 nearest (and every piece that shares a
word), which are then compared in int8; that first pass is about 200 times faster per piece (1024 numbers, Python 3.13, one CPU), but it can
miss a piece. How much is found less often with a real model, nobody has measured.

**The embeddings engine (Sentence Transformers or llama-server).** `bin/bun-engine embed`, `start embed` and the web page run Sentence Transformers (PyTorch)
by default; `--engine llama` forces llama-server (the options above unchanged). ST serves the dense models, the reranker and the multi-vector model (not
multimodal), on the processor by default and on a card with `--gpu N`. It needs its own environment once: `bin/bun-engine embed --engine st --setup`
(PyTorch into `runs/embed-st`, several GB; `--flash` builds FlashAttention-2 for an RTX 30 or newer), and the first start fetches the original weights from
Hugging Face. Where ST is not set up, the model is multimodal, or the category has no ST path, `embed` falls back to llama-server with a one-line note, so a
fresh system never breaks. **Another engine makes other vectors** (different precision, pooling and normalizing): they are not bit-exact to the GGUF's, so the
diet re-embeds its databases at its next start, as with a model change. **Never run on a card by us.**

<a id="from-another-network"></a>
## From another network, over SSH

Your PC at home, the model on another one: SSH carries the ports over, and the servers there keep listening on that PC only. You need to reach it by SSH (a VPN such as WireGuard or Tailscale, or a port of its router; `--jump` goes through a PC in between).

With bun-engine on your PC (Linux):

```bash
bin/bun-engine tunnel USER@SERVER
```

Without it (also Windows and macOS), embeddings and databases only:

```bash
ssh -N -L 8081:127.0.0.1:8081 -L 8088:127.0.0.1:8088 USER@SERVER
```

Then at home, as if the model ran there: **fill a database** with [HTTP for tools](#http-for-tools) (`http://127.0.0.1:8088/v1/sources/NAME`, with its key; make it first with `sources add NAME` on the server or on its web page), get vectors at `:8081/v1/embeddings`. The diet and the embedding model have to run on the server.

**A vector database that stays at home:** give it a search address (it gets `POST` `{"query":"...","k":8}` and answers `[{"text":"...","source":"...","score":0.7}]`, the best first), and let the model ask it through the tunnel:

```bash
bin/bun-engine tunnel USER@SERVER --tool 9000                          # at home (ssh: -R 9000:127.0.0.1:9000)
bin/bun-engine sources add home --url http://127.0.0.1:9000/search     # on the server
```

Other accounts of the server can reach port 9000 while the tunnel is up. Never run between two networks.

## HTTP for tools

Base: `http://127.0.0.1:8088/v1/sources/NAME` (the running diet). Every request carries `Authorization: Bearer KEY`, the key of that database. Bodies and answers are JSON in UTF-8.

| Request | Body | Answer (200) |
|---|---|---|
| `POST NAME` | `{"source":"app.py","text":"..."}` or `{"documents":[{"source":..,"text":..}, ...]}` | `{"documents":1,"pieces":12}` (pieces: all of the database) |
| `DELETE NAME?source=app.py` | none; without `?source=` everything in it | `{"removed":3}` (pieces) |
| `POST NAME/search` | `{"query":"...","k":8}` (`k` optional, 1 to 50) | `{"by":"meaning","pending":0,"hits":[{"source":"app.py","text":"...","score":0.81}]}` |
| `POST NAME/jepa` | `{"texts":["older","newest"],"query":"...","k":8}` (`query`, `k` optional) | [below](#jepa-connector) |

- `source` is the name of a document. Writing it again replaces it; an empty `text` removes it. A text is cut into pieces of 1,200 characters; a database holds 20,000 at most.
- `by`: `meaning`, or `words` if there is no vector for the question. `pending`: pieces that have no vector yet and are found by their words only; right after a push, wait until it is 0.
- Errors are `{"error":{"message":"..."}}`: 400 (what was sent), 401 (key), 403 (not from this PC), 404, 413 (over 64 MiB, or no length), 500, 503 (`jepa` without an embedding model).
- For a client of your own (C++ and others): send `Content-Length`, no chunked bodies; the server answers with HTTP/1.0 and closes the connection after each answer.
- A database that is a tool of yours (`--url`) has no key and no HTTP of this kind: ask the tool.

```bash
K='Authorization: Bearer KEY'; U=http://127.0.0.1:8088/v1/sources/code
curl -s $U -H "$K" -d '{"source":"app.py","text":"def start(): ..."}'
curl -s $U/search -H "$K" -d '{"query":"how is it started?","k":3}'
curl -s -X DELETE "$U?source=app.py" -H "$K"
```

Vectors without a database: `POST http://127.0.0.1:8081/v1/embeddings` with `{"input":["..."]}` (the embedding model's own server, no key).

## JEPA connector

`POST NAME/jepa` takes a sequence of texts, the newest last (1 to 64; of each the last 2,000 characters), and predicts the vector of the text that follows.
**It is a heuristic, not a trained JEPA:** a frozen embedding model and a linear predictor (ridge regression). It is the same one that orders what the model gets with
[`diet --jepa`](extras.md#with-jepa-for-one-model) or an agent's setting "JEPA".

```json
{"method":"ridge heuristic, not a trained JEPA","ready":true,"state":"at work (...)","dim":1024,"next":[0.01, -0.03],"by":"meaning","hits":[{"source":"app.py","text":"...","score":0.9}]}
```

- **With `query`:** `texts` is what came before, `query` the newest question. The hits are those of `search`, moved up or down by the guess: what the model gets for that question.
- With a diet that runs `--rerank`, `search` and `jepa` with a `query` hand out the hits in the reranker's order, as the model gets them.
- **Without `query`:** the pieces nearest to `next` (`"by":"guess"`), with `k` and the token limit of the database, but without its threshold.
- `dim` is the length of the embedding model's vectors, `next` has length 1.
- **Not ready is normal at first:** `"ready":false`, `"next":null`, `state` says why. It learns only from the questions of chats that went through `diet --jepa` (or an agent with JEPA):
  at least 5 chats and 20 guessable questions, and it has to beat simple guesses on chats it did not learn from. It needs numpy. It learns anew at a start of the diet.
- What you send here is not kept and it does not learn from it. Whether the order makes answers better has not been measured.

A program such as SolveSpace can use the same database and the same connector as the model: same name, same key.

## Settings of a database

`sources set NAME`, or on the page; `default` (on the page: an empty field) takes one back. They hold for the model, `search` and `jepa`, from the next request on.

| Setting | Means | Usual |
|---|---|---|
| `--hits` | pieces at most (1 to 50) | 8 |
| `--least` | lowest score: nearness of the vectors plus up to 0.4 for shared words; by words only, the share of the question's words | 0.55 (by words 0.3); a guess |
| `--share` | at most so many per cent of the model's context window (with `--tokens`: the smaller one) | no limit of its own |
| `--weight` | priority, 1 to 10: so many pieces in each turn, before databases of a lower one | 1 |
| `--mode` | `best`: the best hits, near or not; `near`: only near enough | as the diet is started |
| `--rerank` | `off`: the reranker leaves this database's hits where they are | with `diet --rerank` |
| `--tokens` | at most so many tokens of this database in one answer (100 to 8,000, about 3.5 characters each) | no limit of its own |
| `--multi colbert` | the found pieces in the order of [token vectors](#token-vectors) | off |

`start diet` takes the best hits without the general threshold, with every question (`--only-near`: with it; [details](long-chats.md#vector-context)); `--least` of a database holds either way, and `search` keeps the threshold.
The model gets at most `start diet --source-tokens` (1,000, or its part of `--vector-share`) from all databases together. For a tool that is asked (`--url`), `--least` is on the tool's own score.

<a id="token-vectors"></a>
**Token vectors (late interaction).** `download colbert`, `start embed-colbert`, `sources set code --multi colbert`: the running diet makes a vector for every token
of the database's pieces and keeps them beside the pieces (16 bits a number, so 2 × dimensions × tokens bytes for a piece; `sources list` says how much it is in
all). For a question the found pieces are put in order by MaxSim. What is found stays the same; only the best 32 of the database are compared, with the last 64
tokens of the question. A piece without its vectors yet, or a server that does not answer, leaves the order as without this. `--multi none` removes the vectors.
Never run with the real model: speed, size and whether it finds better are not measured.

<a id="connections"></a>
### Connections: many programs, many databases

A connection is a program or tool with a key of its own and the databases ticked for it (page **Embeddings**, or `sources access-set NAME --sources=a,b`; `access`, `access-key`, `access-renew`, `access-remove`). With its key it reaches those databases over HTTP (also to write and delete), and a chat that carries it through the diet (`Authorization: Bearer KEY` or `x-api-key`) gets what fits from those only. A new database is added to no connection. **A program that sends no such key gets every database that is on, as before.** The token budget is the same for all. A connection may narrow it for its chats: `--tokens`, `--share`, `--least`, `--hits`, `--rerank off` (`sources access-set`, or its fields on the page); these do not change its HTTP search. A higher lowest score means closer pieces, not a right answer. Where the pieces go in the request cannot be set: that place keeps the engine's prompt cache. Agents of the pool tick their databases on the page **Agents**.

<a id="kinds"></a>
### Two kinds: main and context

Every database is of one of two kinds, chosen on the page **Embeddings** when you make it or in its settings (`sources add NAME --kind context`, `sources set NAME --kind main`):

| Kind | What goes in | What the model is told |
|---|---|---|
| `main` (usual) | only what you or your tools put in; a chat never writes into it | reference material, first |
| `context` | by itself the answered questions of your chats (question and answer, no tool results), **not encrypted**; your tools can write too | from earlier chats, not checked, may hold wrong values; last |

- The diet writes into every context database that is on. An agent profile writes into the ones ticked under "Sources", so give each person their own: who reads a context database sees what is in it.
- A chat's own text is not given back to it. The newest answer is written with your next question. A full database drops the oldest.
- `off` stops both writing and reading. **Never run with a real model.**

<a id="window"></a>
### A window that renews itself

```bash
bin/bun-engine start diet --url http://127.0.0.1:8000/v1 --source-window 25
```

A quarter of `--budget` is then reserved for the databases (5 to 60; `--source-tokens` then has no say). With every question the window is searched anew, with the question and with the answer before it, and stands only in front of the newest question: old pieces drop out, the chat gets the rest of the budget. The engine reads the last question and answer again each time. While the model works with tools, the window stays as it is until your next question. An agent profile has it as "Part of the budget kept for the sources" (tab Context, or `cluster agent NAME --source-window 25`). **Never run with a real model.**

## The diet's switches and the memory across chats on the page

- Page **Tools**, "Context diet", "Switches": the address of the model, then `--trim`, `--recall`, `--tool-repair`, `--memory` (asks first: kept unencrypted), `--rerank`, `--jepa`,
  `--no-sources`, `--source-tokens`, `--source-window` ([window](#window)), `--source-least`, and "Start". What each does: [long chats](long-chats.md#shorter-tool-results-memory-repaired-calls-reranking). The switch on the page "Agents" starts the diet without any.
- Page **Embeddings**, "Memory across chats": the chats that are kept, view, delete one, forget all (`bin/bun-engine sources chats list | show ID | delete ID | forget`).

## Who gets in

- The diet answers only programs of this PC, checks `Host` and `Origin` (a web page of another site is refused), and asks for the key of the database. A diet that is open to the network (`Q4_HOST`) serves no database.
- The databases on the page **Embeddings** work only in a browser on this PC, also when the web page is open to the home network (`--lan`).
- Text, vectors and keys are in `runs/diet/sources/`, readable by you only; logs hold names and counts, no text. Other accounts of this PC can reach the port, but not a database without its key.
- What the model gets goes where the model is: to another PC if it runs there.
