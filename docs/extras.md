# Embeddings, mathematics, speech

## Embeddings (for search in your own files)

A small model beside the chat model, [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) (Apache 2.0, many languages,
1024 numbers per text), served by llama-server on the CPU, so the card stays with the chat model. Ask before downloading (640 MB). Tried on a CPU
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

### Better work from the model: what embeddings bring, and what JEPA does not

Read on 29 December 2026, nothing of it measured here. In short: embeddings help by giving the model **the right text**; JEPA as a training method has not reliably improved a finished text model.

| Idea | What was found | Here |
|---|---|---|
| **Search by meaning** beside `grep`; the model reads only the hits | [Cursor](https://cursor.com/blog/semsearch), the maker's own figures: 12.5 % more accurate answers about code on average (6.5 to 23.5 % by model), but only 0.3 % more code kept in daily use, 2.6 % with 1,000 files or more. Both searches together did best | the server `embed` exists; **an index and a tool for the coding agent do not**. It could pay twice, because reading prompts is [what takes the time](speed.md#bottlenecks) |
| **Memory:** solved tasks and decisions as vectors, the similar ones go into the next prompt | the same technique; no figures looked up | not built |
| **Several answers, the best one picked** from the model's inner states | [CLUE](https://arxiv.org/abs/2510.01591) needs no training, only earlier right and wrong solutions, and beats a model as judge. [Another study](https://arxiv.org/abs/2607.18553): a picker that sees only the surface of the answers does about as well | not built. Several answers take several times as long on a 6 GB card; for code, tests are the better judge |
| **Noticing an agent that repeats itself,** by how alike its last steps are | an idea, no source | the engine already notices repeated text and the same call with the same result, [without embeddings](long-chats.md#replies-that-go-in-circles). Embeddings would add steps that only mean the same; `pool talk` does that [between two models](pools.md#two-qwen4-talk-with-each-other), never run with the real ones |
| **JEPA losses while fine-tuning** | [LLM-JEPA](https://arxiv.org/abs/2509.14252) reports clear gains. [A later audit](https://arxiv.org/abs/2605.15394) of 22 added training goals, JEPA among them, found none that holds up statistically (Llama 3.2 1B) | nothing to gain for a finished Qwen4 on these PCs. More: [research notes](<../research_notes/JEPA Nutzen für bun engine/02_llm_inference.md>) |

For a small repository `grep` is often enough. `embed` takes about 1.5 GB of RAM, which is much on a PC with 16 GB.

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

**Not tried yet:** the real Func-JEPA. Its weights could not be fetched where this was written, so `math setup` was not run there either; its place was taken by a stand-in that makes right and wrong proposals (`tests/bantam/math_check.py`).
SymPy, the checks and the tool server ran for real; Qwen4 has not called the tool yet. Func-JEPA: MIT licence, © 2026 Alejandro Moreno Arcas ([paper](https://arxiv.org/abs/2611.19542)).

## Speech (text to speech)

[NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) speaks text in nine languages (German and English among them) with 22 built-in
voices. It runs on the processor (AVX2), so the card stays with the chat model. Tried with stand-ins only, **not yet with the model**: nothing about
its speed or sound on this PC is measured.

**Before the download, the human does this:** accept the model's terms at the link above with their own Hugging Face account, read its licence
(NeuTTS Open License 1.1) and make a token with read access. Ask before downloading (the package about 125 MB, the model about 80 MB).
The package counts usage anonymously; our server turns that off (`NEUTTS_TELEMETRY=0`).

```bash
bin/bun-engine speak setup                           # its own Python environment in runs/speak, with neutts 2.0.1
runs/speak/venv/bin/hf auth login                    # once, the human: paste the token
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
