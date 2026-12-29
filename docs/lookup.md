# Drafts from outside the chat (`strata lookup`)

Strata already guesses the next tokens by looking them up in the request's own prompt and answer, and the model checks each guess. The **draft store** adds text
that the request does not contain, after [AgSpec](https://arxiv.org/abs/2610.01108). A guess that is wrong costs time, not correctness.

**Muse** has the same store: `bin/bun-engine muse --lookup DIR` ([docs/muse.md](muse.md#--lookup-drafts-from-files-and-earlier-requests)). This page is about Strata.

> **Never run on a GPU.** The store's code and the replay are tested on a CPU. The engine with the store has not been compiled with CUDA yet.

## Use

Building needs the CUDA toolkit (`nvcc`), CMake and a C++ compiler; running needs `strata setup` as before.

```bash
bin/bun-engine strata lookup build                         # once: our own engine in runs/strata/lookup, the installed one stays
bin/bun-engine strata run --lookup ~/code/my-project       # several folders: A:B
```

| Option of `strata run` | Guesses also come from |
|---|---|
| `--lookup DIR[:DIR]` | earlier requests, and the files of these folders |
| `--lookup-text FILE[:FILE]` | earlier requests, and these texts, such as logs of earlier agent runs |
| `--lookup-session` | earlier requests only |

Without one of them nothing changes. The engine's log shows `strata store: on`, how many files it read, and between requests how many of its guesses were
accepted.

The store only speaks when it has a longer match than Strata's own lookup. It tries longer guesses while they are accepted, shorter ones when not, and pauses when
most are wrong. Settings, given with `--set NAME=VALUE`: `STRATA_STORE_MIN` (shortest match, 4 tokens), `STRATA_STORE_LAMBDA` (0.1; higher guesses further),
`STRATA_STORE_TOKENS` (memory of earlier requests, 1M tokens).

## What it keeps in memory

- **Earlier requests** of this server process, until it stops.
- **Folders:** text files up to 256 KB, at most 5,000 files and 4M tokens. Changes are picked up between requests. Left out: hidden files and folders, links,
  binary files, `node_modules`, `third_party`, `vendor`, `build*`, `dist`, `target`, `__pycache__`, `venv`, `runs`, `models`, names containing `secret`,
  `credential`, `password`, `id_rsa`, `id_ed25519`, and `.pem`, `.key`, `.p12`, `.pfx`, `.gguf`, `.lock` files.

The list of names is not a secret scanner: a password inside an ordinary file is read like any other text. All clients of a server share one memory, and the speed
of an answer can hint at what another client sent. Do not use it on a server shared by people who must not see each other's text.

## What it saves

Count it on your own sessions, without a GPU or the model (needs the model's tokenizer from `strata setup`):

```bash
bin/bun-engine strata lookup replay ~/.claude/projects/*my-project*/*.jsonl --lookup ~/code/my-project
```

A first measurement, **indicative only**: edits and new files from recent commits of this repository (up to `cca657d`), written as tool calls, up to 7 guesses a step. The tokenizer
was a stand-in (30,000 tokens, trained on Strata's source), and there was no draft model.

| What the model writes | Tokens per step: Strata's lookup | with the store | Fewer steps |
|---|---:|---:|---:|
| 81 edits, the file read before, with line numbers as coding agents show it | 2.98 | 3.13 | 5 % |
| the same, the file read as plain text | 3.18 | 3.22 | 1 % |
| 88 new files | 1.36 | 1.44 | 6 % |
| the 81 edits, the file not in the chat | 1.76 | 2.70 | 35 % |

The last row is an upper bound: a model cannot quote lines it has not seen. **So expect little in normal agent work.** Fewer steps is also not the same as less
time: a step with guesses costs more on the GPU. Whether it pays off has to be measured there (`bin/bun-engine bench`). The memory of earlier requests was not
measured.

## Code

[`patches/strata`](../patches/strata) holds the change to Strata (commit `64056e7`, the one `strata setup` pins): the store and its test
(`engine/src/spec/draft_store*.cpp`) and two hooks in `suffix_drafter.cpp`. [`scripts/launchers/strata_lookup.py`](../scripts/launchers/strata_lookup.py) builds and replays.
Check: `python3 tests/checks/lookup_check.py`; with `--strata DIR` (a git clone of Strata) it also applies the patch, builds it for the CPU and runs its tests.
