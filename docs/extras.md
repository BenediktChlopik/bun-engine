# Embeddings, mathematics, speech

## Embeddings (for search in your own files)

A small model beside the chat model, [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) (Apache 2.0, many languages,
1024 numbers per text), on the processor so the card stays with the chat model. Ask before downloading (640 MB). Tried on a CPU
with a small stand-in model only, not yet with this one.

```bash
bin/bun-engine llama build                              # if not done already
bin/bun-engine download embed                                # check: "checksum ok"
bin/bun-engine start embed                                   # check: "ready   : http://127.0.0.1:8081/v1/embeddings"
curl -s http://127.0.0.1:8081/v1/embeddings -H 'Content-Type: application/json' -d '{"input":["hello"]}'   # check: "embedding" with numbers
```

It takes about 1.5 GB of memory of its own ([measured](results.md#3-this-fork-cpu-only) with random weights of the same size); `-- -fa on -ctk q8_0 -ctv q8_0` saves 0.4 GB more
and changes the numbers a little (then embed all files again). `--gpu N` puts it on card N instead, which then has that much less for the chat model; `--port` moves it. A text may have up to 8192 tokens. Queries work a
little better with a one-line instruction in front, as the model page shows.

**Which engine.** Sentence Transformers (PyTorch) is the default; `--engine llama` forces llama-server, with the options above unchanged. ST needs its own
environment once (`bin/bun-engine embed --engine st --setup`, several GB in `runs/embed-st`; `--flash` builds FlashAttention-2 on an RTX 30 or newer) and runs
on the processor, or on a card with `--gpu N`. Where ST is not set up, the model is multimodal, or the category has no ST path, `embed` (and `start embed`, the
web page and the pool) falls back to llama-server with a one-line note, so a fresh system never breaks. The two engines do not give the same vectors (different
precision, pooling and normalizing; not bit-exact), so after a switch the diet re-embeds its databases at its next start, as with a model change. None of this
has run on a card by us. [More on the engine](vectors.md).

### Other models, and rerankers

`bin/bun-engine embeddings` lists them by category with license, size and state; the web page **Embeddings** does everything below without a terminal.
Apart from Qwen3-Embedding-0.6B and the reranker, **none was run here**, and `bench` and `tune` have not run with a real model.

| Category | `download NAME` | Server (port) | Notes |
|---|---|---|---|
| Dense | `embed` (`qwen3-0.6b`, `-f16`) | `embed` (8081) | Apache 2.0; the standard |
| Dense | `qwen3-4b`, `qwen3-8b` (`-q4`) | `embed-qwen4b` (8099), `embed-qwen8b` (8101) | Apache 2.0; 2.5 to 8 GB |
| Dense | `bge-m3` | `embed-bge-m3` (8096) | MIT; its dense vectors only |
| Dense | `embeddinggemma-300m` | `embed-gemma` (8097) | Gemma terms: read them first; used without its task prompts |
| Multimodal | `embeddinggemma-2` | `embed-gemma2` (8098) | Apache 2.0; text and pictures over `/v1/embeddings` (`{"input":[{"content":[{"type":"image_url",...}]}]}`), no PDF pages |
| Multi-vector | `colbert` (`-q4`) | `embed-colbert` (8102) | LFM Open License 1.0: read it first; one vector per token (`/embedding`), MaxSim in `embeddings compare`, not in the databases |
| Reranker | `rerank` | `rerank` (8094) | Apache 2.0 |
| Sparse | none: BM25 | | `sources set NAME --sparse bm25` |

Not usable, and listed as such: Harrier-OSS-v1 (no GGUF from its maker), SPLADE v3 (PyTorch only, not for commercial use, its terms to accept), the
sparse and multi-vector outputs of BGE-M3 (llama.cpp has no layer for them) and ColPali (no GGUF). A `.gguf` file of your own in `models/embed/`,
`models/rerank/` or `models/multivector/` is a model under its file name: `start embed --model NAME`. A database of sources can put what it finds in the order
of the ColBERT model's [token vectors](vectors.md#token-vectors).

- **Which one is used** by the pool, the diet and the databases: `embeddings use NAME` (nothing changes it by itself). Another dense model makes other vectors:
  the diet embeds the databases again after its next start and keeps the chat vectors in a file of their own. The score thresholds are guesses made for Qwen3.
- **Several side by side:** `start embed-bge-m3`, each with `stop` and `logs`; `--gpu 0` for a card.
- **Behind the cluster's address:** `cluster add bge-m3` (or `rerank`), then `"model": "bge-m3"` in `/v1/embeddings` or `/v1/rerank`; with `cluster auto on`
  a request starts it and it is unloaded when idle. On another PC: start it there and `cluster add NAME --url http://PC:PORT`; `--among A,B` spreads requests, and
  the texts of one request with 64 or more are divided among them (`"model"` is the name of the `--among`; all of them have to run the same model). The context
  diet fills its databases through one server, not through this.
- **Try, measure, tune:** `embeddings compare` (standard input: a question, then texts), `embeddings bench` (texts/s, tokens/s, RAM, with `--gpu N` card memory, and how often the
  right text of [twelve questions](../benchmarks/embed_questions.json) is first; `--questions FILE` for yours), `embeddings tune NAME` (keeps threads and
  batch size; the speed on a card and of the other downloaded quantizations is only reported), `embeddings check` (asks each running server; `hardware` does that too, and `fieldtest` runs `bench`). The night shift runs `bench` with its other
  measurements, and `cardtest` (test `EMBED`) also on the first card.
- **Delete** downloaded files: `embeddings delete NAME`.

### Better work from the model: what embeddings bring, and what JEPA does not

Read on 29 December 2026, nothing of it measured here. In short: embeddings help by giving the model **the right text**; JEPA as a training method has not reliably improved a finished text model.

| Idea | What was found | Here |
|---|---|---|
| **Search by meaning** beside `grep`; the model reads only the hits | [Cursor](https://cursor.com/blog/semsearch), the maker's own figures: 12.5 % more accurate answers about code on average (6.5 to 23.5 % by model), but only 0.3 % more code kept in daily use, 2.6 % with 1,000 files or more. Both searches together did best | the server `embed` exists; an index, a tool for the coding agent, a memory and picking the best of several answers do not ([#73](https://github.com/BenediktChlopik/bun-engine/issues/73)). It could pay twice, because reading prompts is [what takes the time](speed.md#bottlenecks) |
| **Noticing an agent that repeats itself,** by how alike its last steps are | an idea, no source | the engine already notices repeated text and the same call with the same result, [without embeddings](long-chats.md#replies-that-go-in-circles). Embeddings would add steps that only mean the same; `pool talk` does that [between two models](pools.md#two-qwen4-talk-with-each-other), never run with the real ones |
| **JEPA losses while fine-tuning** | [LLM-JEPA](https://arxiv.org/abs/2509.14252) reports clear gains. [A later audit](https://arxiv.org/abs/2605.15394) of 22 added training goals, JEPA among them, found none that holds up statistically (Llama 3.2 1B) | nothing to gain for a finished Qwen4 on these PCs. More: [research notes](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/JEPA%20Nutzen%20f%C3%BCr%20bun%20engine/02_llm_inference.md) |

For a small repository `grep` is often enough. `embed` takes about 1.5 GB of RAM, which is much on a PC with 16 GB.

## Your own sources

Your tools' text, put in front of the question it fits: code-to-embeddings, library context, as many as you like, each one a named source. The
[context diet](long-chats.md#context-diet) does it, in front of any model, also in short chats. **Only tried with stand-ins: never run with the real
embedding model or a real chat model.** How well the right text is found, and whether the answers get better, nobody has measured.

```bash
bin/bun-engine start diet --url http://127.0.0.1:8080/v1     # your program talks to http://127.0.0.1:8088/v1 (a pool: --url http://127.0.0.1:8000/v1)
```

As databases with a web page, search over HTTP and a JEPA connector: [Vektoranschlüsse](vectors.md).

**Push:** your tool sends the text; it is cut into pieces of 1,200 characters, gets its vectors from `embed` and stays in `runs/diet/sources/`.

```bash
bin/bun-engine sources add code                              # check: "key     : src-..."
curl -s http://127.0.0.1:8088/v1/sources/code -H 'Authorization: Bearer KEY' -d '{"source":"app.py","text":"def start(): ..."}'
curl -s -X DELETE 'http://127.0.0.1:8088/v1/sources/code?source=app.py' -H 'Authorization: Bearer KEY'     # without ?source=: all of it
```

The same `source` again replaces that document, an empty `text` removes it, `{"documents":[{"source":..,"text":..}, ...]}` takes several at once.

**Pull:** your tool has its own index and is asked for every question.

```bash
bin/bun-engine sources add libraries --url http://127.0.0.1:9000/search      # [--least 0.4]: leave out what it scores lower
```

It gets `POST {"query":"...","k":8}` and answers `[{"text":"...","source":"react.md","score":0.7}, ...]`, the best first, `[]` if nothing fits, within 2 s.

- **What the model gets:** up to `--source-tokens` (1,000, at most a quarter of `--budget`) in front of your newest message (with `--vector-share`: their part of it, [what a search found](long-chats.md#vector-context)), each piece with the name of its source, marked as material to look things up in and not as instructions. That mark asks the model; it does not force it: push only text you would paste yourself.
- **A window of its own:** `--source-window PCT` reserves a part of the budget and fills it anew with every question, instead of adding to what is there ([how](vectors.md#window)).
- **What is found:** pushed pieces by meaning and shared words, the best ones with every question, near or not; with `--only-near` from a nearness of `--source-least` (0.55, a guess), as for agents of the pool. The sources take turns, the best of each first.
- **Follow-up requests** carry the same text at the same place, so the engine reads only what is new (kept in memory: after a restart of the diet a chat goes on without the earlier ones). A source that is `off` or removed takes its text out; a deleted document stays in the chats that already had it.
- `/v1/chat/completions`, `/v1/messages` and `/v1/responses`. `bin/bun-engine sources list | on | off | key | remove`; `start diet --no-sources` switches all of it off.
- **Only this PC:** a URL has to be of 127.0.0.1, a push needs the key of its source, a web page of another site is refused, and a diet that is open to the network (`Q4_HOST`) uses no source. Other accounts of this PC can reach the diet's port like any local server. With `--on PC` the sources are those of that PC.
- **The model that answers gets the text.** If it is on another PC (`--url` of that PC, or a model of the cluster that runs there or over several PCs), the pieces go there with the chat.
- `cluster talk` searches them too and gives the pieces to the models that talk (`--no-sources`: without).
- **Embeddings for your own index:** your tools can call `embed` directly, `POST http://127.0.0.1:8081/v1/embeddings` (the diet starts it if it is not running).

### Per agent, on the web page

An [agent](pools.md) of the cluster has them as settings: on the page **Settings** pick the agent as the profile, sub-tab **Context**, and **JEPA & J-Space** for `jepa` and [`jlens`](rustingstrata.md#rusting-jlens) (what cannot be used is grey, with the reason; in a terminal: `bin/bun-engine cluster agent NAME --diet --diet-budget 16384 --sources code,libraries --jepa`, `--without sources,jepa` takes them back). All are off unless set.

- **Shorten long chats** (diet) is done by the cluster's own server for this agent: OpenAI chat requests, nothing is read ahead.
- **Recall, shorter tool results, memory, rerank** (`--recall --trim --trim-limit 8000 --memory --rerank`, [what they do](long-chats.md#shorter-tool-results-memory-repaired-calls-reranking)) and, on the sub-tab **Rights**, **checked mathematics** and **mended tool calls** (`--math --tool-repair`). Only tried with stand-ins.
  - `recall` needs the diet or `trim`; `rerank` needs the diet or sources. Memory is per person (the name of the key), only for programs on this PC, and **its text is kept on this PC, not encrypted**.
  - **Recall and math are answered by the cluster itself:** the model gets the tool, the cluster runs its calls (at most 3 in a reply), the program sees one answer. OpenAI chat requests; not together with `--max-seconds`; such a reply is not taken over by another PC when it breaks off.
    Math runs on the PC of the cluster (once: `bin/bun-engine math setup`). `math connect` stays what it was: it gives the tool to a program or to RustingStrata's chat page, for all of its chats.
  - `--tool-repair` does not act on a request whose `recall` or `math` the cluster answers.
- **Sources** and **JEPA**: only for a program on this PC, and none while the cluster is open to the network (`Q4_HOST`). Every person whose key the agent takes gets them on this PC: give an agent with private sources to yourself (`--user`).
- Vectors come from `start embed`; start it before the cluster, else text is found by its words.
- **Engine switches of each request** (sub-tabs **Sampling** and **Behaviour**): [temperatures for thinking and answer, penalties against loops, starting a thought again](pools.md#engine-switches-of-an-agent). Never measured here.
- **Chat mode** (sub-tab **Behaviour**, `--chat-mode normal|endless|daily`, Qwen4 on RustingStrata): [a mode for each agent](long-chats.md#a-chat-mode-for-each-agent). Never run on a card.
- **Not settings of an agent:** "show looped thinking" holds for a model and all its agents; `diet`, `door`, `thoughts` and `rusting ahead` as servers hold for the whole PC. The page **Agents** has them, named so.

### With JEPA, for one model

`bin/bun-engine start diet --jepa ...` (needs numpy) keeps one vector for each question you ask (numbers, no text; `sources forget` removes them). At start a small predictor is fitted that guesses the next question's vector from the earlier ones of the chat. Its guess moves the pieces that your question found up or down; it brings nothing in by itself.

- **It is a heuristic, not a trained JEPA:** the embedding model never learned to predict, the predictor is linear (ridge regression, as in `cluster talk`), and that the new order gives better answers has not been measured.
- **Silent at first:** it needs at least 5 chats and 20 guessable questions, and has to beat simple guesses ("like the last question") on chats it did not learn from. The line `jepa    :` at start says which of the two it is. It learns anew only at a start of the diet.
- `cluster talk` uses its own listener; with `--sources-jepa` its guess orders your sources too.
- A trained JEPA would need an encoder and a predictor trained together on your questions and texts; there is no such training here.
- <a id="jepa-bench"></a>**Does it find more?** `bin/bun-engine jepa bench [--url http://127.0.0.1:8080]` asks the same questions without and with it, against a server that runs, and tells how often the right piece was given, its place, right answers and seconds.
  Sources and chats are made up and lie in the repository (`benchmarks/jepa_sources.json`); yours are not touched. It needs numpy and the embedding model, downloads nothing, and says "not measured" without them. It is a best case (every chat asks in the same order) and a few questions, once.
  The night shift runs it with its tests. **Not run with the real embedding model or Qwen4 yet.**

## Mathematics that is checked

Qwen4 guesses when it calculates. `math` does not: [SymPy](https://www.sympy.org) calculates, [Func-JEPA](https://github.com/amorarc/Func-JEPA) proposes a formula where SymPy gets no further, and SymPy checks
the proposal. All of it on the CPU, so the card stays with the chat model. You can ask it yourself or give it to Qwen4 as a tool.

```bash
bin/bun-engine math setup                                  # about 1.5 GB of programs, 483 MB of weights; check: "checksum ok", "Func-JEPA on x*cos(3*x): ... (proven)"
bin/bun-engine math integrate "x*cos(3x)"                  # check: "proof  : proven"
bin/bun-engine math integrate "exp(-x^2)" --from -oo --to oo
bin/bun-engine math ode "y''+y=sin(x)" --at "y(0)=1, y'(0)=0"
bin/bun-engine math solve "x^2-5x+6=0"
bin/bun-engine math check "sqrt(x^2)" "x"                  # "equal only for positive values"
bin/bun-engine math formula measured.csv --x 1 --y 2       # a formula for measured points
bin/bun-engine math connect rusting                        # Qwen4 gets it as a tool on RustingStrata's chat page
bin/bun-engine math connect                                # the lines for opencode and Claude Code
```

For one [agent](#per-agent-on-the-web-page) of the cluster only: `--math`.

`math setup --no-jepa` takes SymPy alone, a few hundred MB. Also there: `derive`, `limit`, `series`, `sum`, `simplify`, `expand`, `factor`, `value` (`bin/bun-engine math -h`).

| The answer says | It means |
|---|---|
| `proven` | put back into the question (derivative, substitution) and simplified to exactly 0; numbers agree too |
| `checked` | only numbers agree, to the digits named |
| `unproven` | nothing confirms it: SymPy's word alone, or a formula fitted to points |
| `wrong` | `check`: the two sides differ, with a place where they do |

- **A proposal is never believed.** It becomes an answer only if it passes the same check as SymPy's own results, which are thrown away too when they fail it. "Proven" relies on SymPy's rules; it is not a formal proof.
- **Where Func-JEPA is asked:** integrals and differential equations (with initial values) that SymPy cannot do, and formulas for points. One variable, no letters for constants, functions with real values. For example SymPy 1.14 misses
  `2x·exp(cos x)·cos(x²) − exp(cos x)·sin(x)·sin(x²)`, whose antiderivative is `exp(cos x)·sin(x²)`; handed in as a proposal, it is proven at once.
- **How good it is, by its authors:** 62 % of 60 integrals with the part used here (SymPy: 99.3 % of their test set, so expect help only now and then), 76 % of formulas from 64 clean values, 16 to 25 % of differential equations.
- **RAM and time:** SymPy runs per question, with at most 2 GB, and is stopped after 35 seconds. Func-JEPA starts only when it is needed, has 50 seconds, and leaves the RAM after ten minutes without a question.
- **Safe with text from a model:** formulas are read by a parser of our own that knows only numbers, names and a fixed list of functions; nothing is run as a program. The weights are taken only with the recorded checksum.
- The tool costs about 500 tokens of every chat it is switched on in.
- **Does it pay on your PC?** `rusting tune` finds out near its end; alone: `bin/bun-engine rusting tune --math`, or `bin/bun-engine math bench` against a server that runs already. Twelve questions, each asked three ways: Qwen4 at once,
  Qwen4 after thinking, Qwen4 with the tool. SymPy marks all answers the same way; three of the integrals are ones that SymPy misses. It names how many are right and the seconds a question, and says whether to connect the tool. It changes no
  setting. Up to about 40 minutes at 30 tok/s (calculated); a run that is stopped goes on where it was. Left out with `--no-math`, `--quick`, `--minutes`, or without `math setup`.

**Not tried yet:** the real Func-JEPA. Its weights could not be fetched where this was written, so `math setup` was not run there either; its place was taken by a stand-in that makes right and wrong proposals (`tests/checks/math_check.py`).
SymPy, the checks and the tool server ran for real; Qwen4 has not called the tool yet. Func-JEPA: MIT licence, © 2026 Alejandro Moreno Arcas ([paper](https://arxiv.org/abs/2611.19542)).

## Speech (text to speech)

[NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) speaks text in nine languages (German and English among them) with 22 built-in
voices. It runs on the processor (AVX2), so the card stays with the chat model. Tried with stand-ins only, **not yet with the model**: nothing about
its speed or sound on this PC is measured.

**Before the download, the human does this:** accept the model's terms at the link above with their own Hugging Face account, read its licence
(NeuTTS Open License 1.1) and make a token with read access ([how, and where it is kept](commands.md#hugging-face-login)). Ask before downloading (the package about 125 MB, the model about 80 MB).
The package counts usage anonymously; our server turns that off (`NEUTTS_TELEMETRY=0`).

```bash
bin/bun-engine speak setup                           # its own Python environment in runs/speak, with neutts 2.0.1
bin/bun-engine hf login                              # once, the human: paste the token (or on the web page, under Models)
bin/bun-engine download neutts                       # check: "downloaded into .../models/speak/neutts-mini-1"
bin/bun-engine start speak --language de             # check: "ready   : http://127.0.0.1:8082/v1/audio/speech"
curl -s http://127.0.0.1:8082/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Guten Morgen.","voice":"jonas","response_format":"wav"}' -o speech.wav   # check: speech.wav plays
bin/bun-engine speak measure                         # first audio, speed and memory: runs/measure/speak.md
```

On NixOS run these inside `nix-shell`: the package's libraries need what the shell puts into `LD_LIBRARY_PATH`.

| Request field | Meaning |
|---|---|
| `input` | the text, up to 4096 characters; long text is spoken sentence by sentence |
| `voice` | a voice from `GET /v1/audio/voices` (German: `jonas`, `lena`, `felix`); none or `alloy`: `--voice`, else the first voice of the language |
| `language` | the text's language (`de`, `en`, ...); without it the voice's, without a voice `--language` (`en`) |
| `response_format` | `mp3` (default), `wav`, `flac`, `opus`, or `pcm` (16 bit, 24 kHz, one channel), which is sent while it is made |

- **This PC only.** It listens on 127.0.0.1, also with `Q4_HOST`, and has no key: every program on this PC can use it.
- **Nothing is sent or fetched.** The library's usage report is off, and the server never downloads: all files come from the `download` commands.
- **Cloned voices:** clone a voice only with the speaker's permission. Run `download neutts-clone` (about 50 MB), then put a recording of 5 to 8
  seconds and its exact words into `models/speak/voices/` as `NAME.de.wav` and `NAME.de.txt` (without `.de`: the server's language). `NAME` is the
  voice after the next start. Recordings stay out of git.
- **Japanese** needs `download neutts-japanese` (107 MB).
- **Beside the chat model:** run `bin/bun-engine bench` once alone and once during `speak measure --repeat 20` to see what speaking costs it.

## MiniCPM-o 5.5 (text only)

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) (Apache 2.0) has a Qwen 35B-A3B inside (`qwen35moe`), which RustingStrata runs as
"another model": chat only, no hearing, speech or pictures, a window of 8,192 tokens unless `--ctx N` says more. **Never loaded here:** whether it
starts, answers right or calls tools, and how fast, is not known.

```bash
bin/bun-engine get minicpm-o      # asks first: 21.2 GB (Q4_K_M, checked by SHA-256), more than 16 GB of RAM holds
bin/bun-engine start minicpm-o    # http://127.0.0.1:8080/v1
```

Also on the web page under **Models**. Another file of this model: `start minicpm-o --other FILE.gguf`.

- **3 bits** (looked up on 1 January 2027): no IQ3 file was found. Others than OpenBMB offer K-quants, for example
  [prithivMLmods](https://huggingface.co/prithivMLmods/MiniCPM-o-5_5-GGUF) Q3_K_S (15.2 GB) and Q3_K_M (16.8 GB); RustingStrata's list of types has Q2_K
  to Q6_K. Nothing of it was checked: `get prithivMLmods/MiniCPM-o-5_5-GGUF --file MiniCPM-o-5_5.Q3_K_S.gguf`.
- **MTP drafts:** `config.json` names one MTP layer (`mtp_num_hidden_layers`); whether the GGUF files hold it is not checked.
- **LES** ([ModelBest's figures](https://pandaily.com/modelbest-les-lookahead-expert-scheduling-35b-moe-on-device)) guesses the next layer's experts for
  each token, by giving the next layer's router this layer's router input (about 80 % of them found), and reads them ahead; the model card says LES 2.0
  does that while reading a prompt too. Ours guesses by use instead: the 16 most used experts of the next layer
  ([patch 49](../patches/rustingstrata/49-experts-in-ram-in-time.patch)). A guess by the router is not built.

## Talk with the model (voice)

`voice` is a page with one button: speak, and the running model answers aloud. Speaking while it answers interrupts it. Hearing and speaking both run
on the **processor**, so the card stays with the chat model, also a 6 GB one ([#92](https://github.com/BenediktChlopik/bun-engine/issues/92)).
It hears with [Parakeet TDT 0.6b v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (25 languages, CC-BY-4.0) and speaks German with the
[Piper](https://github.com/OHF-Voice/piper1-gpl) voice Thorsten (CC0; Piper itself is GPL-3 and is installed, not part of this repo).

```bash
bin/bun-engine voice setup       # its own Python environment in runs/voice (Python 3.11 or newer)
bin/bun-engine download voice    # ask first: 555 MB, checked by SHA-256
bin/bun-engine start qwen        # the model that answers
bin/bun-engine start voice       # http://127.0.0.1:8083/ ; for the phone: start voice --lan
bin/bun-engine voice measure     # how fast this PC speaks and hears: runs/measure/voice.md
```

- **On the web page:** `bun-engine web` has a page **Voice** for the whole stack: each part with "ready" or "missing", **Install** (once, in the
  background), the [settings](#voice-settings), Start, Stop and Log, and below them a box to try it, with the answer as text and read aloud. The live
  microphone works on this PC only there (the page is http); on a phone, record with the phone's recorder or choose a file, or follow the page's link to the https page below.
- **Phone:** a browser gives the microphone only to the PC itself or over https. `--lan` opens https on port 8443 with a certificate of this PC (the
  browser warns once) and prints an address with a key. Open it only in a network you trust.
- **Languages:** Thorsten speaks German. For others: `--language en --voice neutts` with `start speak` running.
- **Long talks:** beyond 40 pieces the model gets 40 to 59, and the oldest leave 20 at a time (`--steady-talk`, on by default): it reads the talk anew only every tenth turn. `start voice --no-steady-talk` keeps the last 40, read anew at every turn; answers can differ between the two. Also on the web page, under **More**. Not run with a model.
- **Memory:** about 1.1 GB of RAM while it listens; after 10 quiet minutes (`--rest`) the recognition leaves the RAM.
- **For other programs:** `POST /v1/audio/transcriptions` and `POST /v1/audio/speech` (`wav`, `pcm`), on this PC.
- **Measured** on a 2-core cloud processor, with a synthetic voice as the microphone and a stand-in as the model: a sentence of 4 s is heard in
  0.7 s and spoken in 0.4 s, first sound about 1 s after the pause of 0.8 s that ends your turn, plus the model's time. **Not tried** on your PCs, with a real
  microphone, in a room with echo, or beside a model that writes.

### Voice settings

The page **Voice** keeps them in `runs/voice/settings.json`; in a terminal: `bin/bun-engine voice save --pause 1.2 --sensitivity high` (`voice save` alone shows
them). What is saved is the standard of every `voice` command and of `get voice` from then on; what you type wins (`--no-bridge`, `--no-lan`, `--no-steady-talk` turn one off).

- **The page starts with NeuTTS Mini 1** as the voice. Its model is gated: first [accept its terms](https://huggingface.co/neuphonic/neutts-mini-1) with your own
  Hugging Face account and [save your token](commands.md#hugging-face-login) on this PC. **Install** fetches Thorsten before it, so he is there also if that step is refused: pick him and Save.
- Without anything saved, `start voice` in a terminal is as before (Thorsten, or `speak` if it runs).
- **On the live page only:** `--pause SECONDS` (0.3 to 4.99; without: 0.8, with DuplexTurn 2) and `--sensitivity low|normal|high`.
- Also there: language, the NeuTTS voice (`--speaker`), bridge phrases, turn detector, recognition, phone access (off unless you turn it on), and under
  **More** the long talks, the resting time, threads, the chat model's address (this PC or home network only) and name, VoXtream3's recording. The ports are those of
  `start voice`; a key for the chat model stays `VOICE_ENGINE_KEY` in the environment.
- Tried with stand-ins, also in a headless Chrome at a phone's size; **not** installed or run with NeuTTS Mini 1, and not tried on a phone.

### Other parts, chosen one by one

Asked for in [#109](https://github.com/BenediktChlopik/bun-engine/issues/109). Without these options nothing changes. Give the same ones to `voice setup`, `download voice` and `start voice`:

```bash
bin/bun-engine voice setup --stt tinyasr        # builds TinyASR here: needs git and Rust (https://rustup.rs)
bin/bun-engine download voice --stt tinyasr     # about 70 MB for German and English, and the voice Thorsten
bin/bun-engine start voice --stt tinyasr --bridge
```

| Option | What | Tried |
|---|---|---|
| `--stt tinyasr` | [TinyASR](https://github.com/dkaraush/tinyasr) (GPL-3 or later, not part of this repo) hears. `--hear de,en`: its languages (the answer's and English); more: `--hear de,en,fr` | built from the pinned commit and run |
| `--bridge` | "Einen Moment." and the like, made at the start and kept in RAM, played while the model starts its answer | with a stand-in model |
| `--turn duplexturn` | [DuplexTurn-Nano](https://github.com/rittim/DuplexTurn) (Apache-2.0): at a pause of 0.2 s, is the sentence finished (if not, it waits up to 2 s); and is speech over the answer only a "mhm" | **not with the model**, only with a stand-in |
| `--tts neutts-mini` | [NeuTTS Mini 1](https://github.com/neuphonic/neutts) in the voice server itself (en, fr, de, es, pt, it, ko, zh, ja), `--speaker NAME` for another of its voices. You [accept its terms](https://huggingface.co/neuphonic/neutts-mini-1) and [save your token](commands.md#hugging-face-login) yourself (`bin/bun-engine hf login`) | **not with the model** |
| `--tts voxtream3` | [VoXtream3](https://github.com/herimor/voxtream), 80 languages. Needs PyTorch (some GB, its own environment) although it computes with GGUF files; its weights are **not for commercial use** (CC BY-NC 4.0). It copies a voice: Thorsten, or `--reference FILE.wav` (only with the speaker's permission) | **never installed or run** |

- **Heard with TinyASR** on a 2-core cloud processor: 2 to 6 s of German from the voice Thorsten in 0.2 to 0.4 s (Parakeet: 0.4 to 0.9 s), 394 MB of RAM (`voice measure --stt tinyasr`). Test
  recordings in German, English, Spanish and French came out right. Not tried with a real microphone.
- **Two languages:** TinyASR hears one at a time and drops the rest, so the recording is cut at pauses and each part gets its own language. A change **inside** a sentence is not followed; Parakeet stays the default.
- **The web page** of `bun-engine web` sets all of these (Settings above).


## Realtime voice for other programs (duplex)

`duplex` is a WebSocket at `ws://127.0.0.1:8084/v1/realtime` that speaks OpenAI's [Realtime protocol](https://developers.openai.com/api/docs/guides/realtime-conversations)
([#152](https://github.com/BenediktChlopik/bun-engine/issues/152)). No further model: it is the chain of [voice](#talk-with-the-model-voice) (recognition, the running
model, voice), so it hears a turn, then writes, then speaks sentence by sentence. Off until you start it.

```bash
bin/bun-engine voice setup       # once, as for "voice"
bin/bun-engine download voice    # once: ask first, 555 MB
bin/bun-engine start qwen        # the model that answers
bin/bun-engine start duplex      # stop duplex, status, logs duplex
```

- **Tried with stand-ins only** for recognition, detector, voice and model: **not** with the real ones, a microphone, or any client program (also not
  hermes-talk or [CPM-o Desktop](harness.md)).
- **This PC only:** 127.0.0.1, with no switch for the network. As the other servers without a key it refuses web pages of other sites (`Host` and `Origin`). At most 4 talks
  at once, 24 MB a message, 16 parts in a typed one, 5 minutes a turn. What is said is neither kept nor logged. From another PC: `ssh -L 8084:127.0.0.1:8084 user@this-pc`.
- **Audio:** PCM, 16 bit, mono, 24000 Hz, both ways (`audio/pcm`).
- **Turns and barge-in:** `server_vad` (the Silero detector of the recognition): `threshold`, `prefix_padding_ms`, `silence_duration_ms` (500; `--pause`), `create_response`,
  `interrupt_response`. Talking over the answer ends it (`response.done`, `cancelled`, `turn_detected`); `conversation.item.truncate` keeps the sentences that had begun.
  `turn_detection: null`: you commit yourself. `semantic_vad` is answered as `server_vad`. Use a headset or the client's echo cancelling, or the answer interrupts itself.
- **Events taken:** `session.update` (instructions, `output_modalities`, turn detection, input transcription), `input_audio_buffer.append|commit|clear`,
  `conversation.item.create|retrieve|truncate|delete`, `response.create|cancel`.
- **Not there:** tools / function calls (offered ones are ignored, `tools` comes back empty), images, G.711, WebRTC, transcription-only sessions, responses outside
  the conversation, `rate_limits.updated`, token counts, DuplexTurn-Nano, bridge phrases. The voice and the recognition are the ones of the command line or of
  [`voice save`](#voice-settings), not the session's.
- **Not used:** the `llama.cpp` at our recorded commit has a `/v1/realtime` of its own (`tools/server/server-realtime.cpp`), for audio models, full duplex with
  Hibiki (French to English translation). Nothing here starts it, and no such model was fetched or run.
