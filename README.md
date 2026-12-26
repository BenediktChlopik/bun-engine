# ⚡ bun-engine

![bun-engine: one API, one pool per model, optional FPGA boards](docs/media/repo-banner.png)

**Qwen4-35B and Muse Glimmer 30B on one RTX 3060 12 GB.** Old Microsoft FPGA boards are an optional extra.

**Main models:** [Qwen4-35B-A3B as UD-IQ3_XXS (3-bit) and Muse Glimmer 30B with ternary weights](docs/decisions/0008-three-bit-first.md).

Set up for one PC ([issue #5](https://github.com/BenediktChlopik/bun-engine/issues/5)): **NixOS 25.05, Ryzen 7 5800X, 24 GB RAM, RTX 3060 12 GB,
no FPGA board**. RTX 2060 / GTX 1660 and up to four FPGA 1768 boards work as well ([their speeds](INSTALLATION.md#speed-estimates-with-a-256k-window-toks)).

> ⚠️ Tested only in simulation. No real GPU, board or model file yet. All speeds are estimates.

## 🆕 Updates

Newest first. Commits from 2026-12-25 and 2026-12-26. Speeds are estimates unless marked measured; the line "not measured" means no commit ran it on a GPU.

### 2026-12-26

- **`muse --fast`** (`c8c32e8`): downloads a small DFlash2 draft and the GSQ-RCO IQ3_XXS file (`download muse-fast`, checksums checked). Drafts 4 tokens with `-b 1024` and draft ubatch 256, leaves the draft out when it would push layers to the CPU. **tok/s: not measured.** The earlier one-card figures stay the reference (see below).
- **`muse --kv-host`** (`ab0258c`): keeps the full-attention KV cache in RAM (937 MiB at 256K) and runs its attention on the CPU; the cache types stay q4_0. Tokens match with and without the flag on a tiny random model. **tok/s: not measured.**

### 2026-12-25

- **256K on one 12 GB card** (`e46c256`, `96504e6`, `4b8cde1`): `muse` picks the KV type and buffers to fit, uses a q4_0 KV cache by default, and prints where the video memory goes (`--plan-compare`). Figures are llama.cpp's estimate for the released file sizes, not measured on a card.
- **RTX 3060 12 GB as main card** (`0d22fd9`, `001ba38`): `muse` puts the 3060 first and fills faster cards first; pool config and estimates added. Target PC in the docs: NixOS, Ryzen 7 5800X, 24 GB RAM.
- **Muse drafts from repeated text by default** (`269326f`): n-gram drafting, no extra model.
- **Faster IQ3 token kernel for Ampere** (`a7b2196`): ported from 0xVirlx (MIT, `patches/fast-engine/LICENSE-0xVirlx`). Output sums unchanged in `tests/bantam/iq3_kernel_check.py`. Compiled with nvcc 12.0, **never run on a GPU**.
- **`download muse-iq3`** (`084cecf`): 3-bit Muse file with checksum check; `--verify-only` available.
- **Ternary Muse files** (`28a2868`, `5db5c03`): HCHs' TQ1_0 files run through llama.cpp on GPUs; `download muse` fetches the ternary hybrid.
- **Strata as second GPU engine** (`80ce154`, `fa38a2d`): setup, run, tune and check commands; slower cards hold experts or layers; 256K window. Speed model calibrated on RTX 2060 + GTX 1660.
- **Several users** (`7d214ca`, `8c0a93a`): `muse --users N` and `serve --muse` share the speed equally between users.
- **Hardware pools** (`0540279`): several models behind one address, each with its own GPUs (or a share), boards and cores.
- **Coding LoRA for Qwen4** (`891c0d3`, `a55249a`, `a30c9f2`): train, convert, switch, merge and compare an adapter. **No adapter has been trained**; the tools are tested only with a tiny model on CPU.
- **`strata --label`** (`8005a85`): run your own model beside the official one.
- **FPGA core** (`9d383f6` to `0914f7b`, `fa38a2d` and related): new core computes ggml's IQ3_XXS, IQ3_S and IQ4_XS, with exchange between boards and an output block. **Simulation only**; speeds come from simulated times.
- **NixOS build fix** (`059f720`): the FPGA plugin builds on NixOS; built on Ubuntu, not yet tried on NixOS.
- **Project rename** (`ac97445`, `e38192d`): from the earlier name to `bun-engine`.

## Speed summary (current estimates)

| Setup | Chat tok/s | Code tok/s | Status |
|---|---:|---:|---|
| Qwen4-35B-A3B, UD-IQ3_XXS, Strata, 256K, RTX 2060 + GTX 1660 | 55-79 | 69-98 | estimate |
| Qwen4-35B-A3B, UD-IQ3_XXS, Strata, 256K, RTX 3060 alone | 54-77 | 67-96 | estimate |
| Muse Glimmer 30B, ternary hybrid, 16K, no drafting | 22-23 | 22-23 | estimate |
| Muse Glimmer 30B, pure ternary | ~34 | ~34 | estimate |
| Muse 3-bit IQ3_XXS, one RTX 3060 | 21 | 146-202 (code rewrite, greedy, repeated text) | reported by 0xVirlx, not our build |
| Muse `--fast` (draft + IQ3_XXS, one 12 GB card) | — | — | not measured |
| Muse `--kv-host` at 256K | — | — | not measured |

Source for the Qwen4 and Muse rows: [All speed tables](INSTALLATION.md#speed-estimates-with-a-256k-window-toks) · [Muse details](docs/muse.md#expected-speed).

## 🚀 Speed

On one RTX 3060 12 GB. All estimates, nothing measured.

| Model | Chat tok/s | Code tok/s |
|---|---:|---:|
| **Qwen4-35B-A3B**, UD-IQ3_XXS, Strata, 256K window | **54-77** | **67-96** |
| **Muse Glimmer 30B**, ternary hybrid, 16K window, no drafting | **22-23** | **22-23** |
| Muse Glimmer 30B, pure ternary, same | ~34 | ~34 |

Different file format and window: not a fair model comparison. Muse files (ternary by HCHs):

| File | Get it | Size | Answers |
|---|---|---:|---|
| **Hybrid** (default) | `download muse` | 11.7 GB | worse than 4-bit |
| Pure ternary | `download muse-ternary` | 8.8 GB | [much worse](docs/muse.md#the-model-files) |
| 3 bit, IQ3_XXS (one 12 GB card) | `download muse-iq3` | 11.1 GB | worse than 4-bit |

**One RTX 3060:** the 3-bit file fits the card whole. [0xVirlx measured](docs/muse.md#one-rtx-3060-alone) 21 tok/s with it, and 146-202 tok/s
when the model rewrites code (greedy; drafting from repeated text, on by default for one user). Not measured with our build.
By llama.cpp's memory estimate even [256K fits](docs/muse.md#one-rtx-3060-and-iq3_xxs-what-fits), if no other program uses the card.

[All speed tables](INSTALLATION.md#speed-estimates-with-a-256k-window-toks) · [Muse details](docs/muse.md#expected-speed)

## 🏁 Start

x86-64 Linux, NVIDIA driver 580+, **24 GB RAM**, SSD. Target PC: NixOS, Ryzen 7 5800X, one RTX 3060 12 GB.

On NixOS first read [the NixOS steps](INSTALLATION.md#nixos) and run everything inside `nix-shell`.

With less RAM, Qwen4 reads part of its weights from the SSD again and again and is slower (not measured).

**Disk:** Qwen4 (~28 GB download, ~20 GB setup) and one Muse file (~11 GB) are ~59 GB. With ~60 GB free that leaves no room for CUDA and the
builds: set up one of the two first.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
scripts/bantam.sh download UD-IQ3_XXS   # ~28 GB
scripts/bantam.sh strata setup          # ~20 GB more
scripts/bantam.sh strata run            # http://127.0.0.1:8080/v1
```

Muse Glimmer (GPUs + CPU; untested with the real file):

```bash
scripts/bantam.sh build-fast
scripts/bantam.sh download muse         # 11.7 GB
CARDS=0 scripts/bantam.sh muse --ctx 16384
```

One RTX 3060 alone, for the most tok/s: 3 bit plus a small draft model ([details](docs/muse.md#--fast-drafting-with-a-small-model);
untested with our build):

```bash
scripts/bantam.sh build-fast
scripts/bantam.sh download muse-fast    # 13.5 GB
CARDS=0 scripts/bantam.sh muse --fast --ctx 16384
```

Pure ternary instead:

```bash
scripts/bantam.sh download muse-ternary   # 8.8 GB
MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf CARDS=0 scripts/bantam.sh muse --ctx 16384
```

## 🧩 Pick your setup

- **Fastest chat:** `strata run`, then `strata tune`
- **Coding in one project:** `strata run --lookup /your/project`, after `strata lookup build` ([what it gains](docs/lookup.md))
- **Share with friends:** `serve --users 4` (with `--muse` for Muse)
- **Muse Glimmer 30B:** `download muse`, then `muse` (one RTX 3060: [the 3-bit file](docs/muse.md#one-rtx-3060-alone))
- **Coding adapter (LoRA):** `lora` ([how](docs/lora.md)) with a ready-made [DeepSeek-distilled adapter](INSTALLATION.md#7a-nvidia-gpus-with-strata-recommended-for-gpus)
  or your own; untested, never run on a GPU

With more hardware than the target PC:

- **A second GPU:** Qwen4 and Muse at once, `pools up configs/pools-rtx3060.json` ([how](docs/muse.md#with-an-rtx-3060-12-gb))
- **An FPGA board:** a second model on it, `board pack`, then `dual --strata` (needs more RAM)

All run as `scripts/bantam.sh <command>`. [Full options](INSTALLATION.md#which-setup-fits)

## 🧱 Several models: hardware pools

One command and one address for several models, each on its own GPUs, boards and CPU cores. The example needs two GPUs, so more than the
target PC has. Untested on real hardware.

```bash
scripts/bantam.sh pools example > runs/pools.json   # edit it
scripts/bantam.sh pools plan                        # check, starts nothing
scripts/bantam.sh pools up                          # http://127.0.0.1:8000/v1, "model": "qwen" or "muse"
```

```json
{"gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}},
 "pools": {
  "qwen": {"engine": "strata", "gpus": "big"},
  "muse": {"engine": "muse", "gpus": "small"}}}
```

[All settings](INSTALLATION.md#hardware-pools-several-models)

## 🔬 Research ideas (December 2026)

Papers the engine could pick up. **Two are built, both opt-in: AgSpec-style lookup ([docs/lookup.md](docs/lookup.md), also for Muse) and LibraSpec for Muse ([docs/muse.md](docs/muse.md#--draft-alpha-draft-length-by-confidence)). Nothing else here is built into the engine, and nothing is measured on the cards.** For LuckySpec there are [measuring tools](research_notes/luckyspec/README.md). Numbers under "reported" are the authors' own, mostly on large GPUs.
"What if" lines apply their ratio to this project's estimates: that shows the size of the prize, not a forecast. Gains do not add up.

★ = I read passages of the paper, the others only from the abstract. **Output exact** = same text as without the change. Anything else conflicts with the
bit-exact default in [AGENTS.md](AGENTS.md) and belongs behind a switch. Effort (S days, M weeks, L months) is my guess. Changes to Strata need a patch or an upstream change.

**Two terms.** *Drafting:* a small model or a text lookup guesses the next tokens, the big model checks them all in one pass and keeps the correct ones.
*Recurrent state:* the fixed-size memory of the GDN layers. It cannot simply be rewound, which makes rollback and caching harder.

### What do you want?

| If you want | Look at | It would let you |
|---|---|---|
| Faster answers | 1, 2 | waste less time checking wrong guesses |
| Faster coding and agent work | 3, 9 | reuse text that is already in the chat or repository |
| Instant resume of long chats, more users | 4, 6 | keep many more sessions ready in the same RAM |
| Less waiting for experts | 5 | hide loading and share the work between users |
| Smaller files, less DDR4 traffic | 7 | fit more experts on a board or read them faster |
| A faster new FPGA core | 8 | use the links and DSP blocks better |

### Try first (for the 3-bit models)

1. **LuckySpec on Qwen4 + Strata**, opt-in ([Priority 1 in the plan](PLAN.md)). *What if:* if the paper's gain carried over, the estimated 54-77 tok/s on the RTX 3060 would become about 57-86, at some risk to answer quality.
2. **Adaptive step length.** Strata already has `STRATA_SPEC_COST`; measure that first, then LibraSpec or HybridSpec.
3. **AgSpec-style lookup drafting:** built as an opt-in patch to Strata ([how](docs/lookup.md)). In a replay without a GPU it saved only 1-6 % of the steps
   on code edits and new files; more only for text that is not in the chat.
4. **Smaller snapshots** (PrefixChain or Tail-Replay). *Gain:* reopen old chats without reading the whole prompt again.

BITCOS helps the ternary model only, so it has moved down the list.

<details>
<summary><b>1. Verify fewer or cheaper draft tokens</b></summary>

Every guess the big model checks can wake up more experts and costs GDN time, even if it is thrown away. These spend that time better.

#### [HybridSpec](https://arxiv.org/abs/2611.04055) ★

- **What it does:** Decides per step how many guesses to check. After the first expert router it knows which experts the last guess needs, and drops it if they are too expensive. Also checks the GDN layers for all guesses in parallel.
- **What you get:** Reported 1.30-1.33x over checking every guess, on three GDN + expert models. *What if:* the new core's 82-101 code tok/s becomes about 107-134. Less would carry over if the step length is already well chosen.
- *Output exact · effort M*

#### [SpecFit](https://arxiv.org/abs/2610.15417) ★

- **What it does:** Guesses form a tree of alternatives. It picks the branches with the most expected correct tokens per millisecond, so two guesses that share experts are cheaper than two that do not.
- **What you get:** Reported up to 21.6 % faster than the same drafter without it. Lets you check several alternatives without paying for every expert.
- *Output exact · effort M*

#### [EcoSpec](https://arxiv.org/abs/2607.12696)

- **What it does:** Prefers guesses that reuse experts already selected.
- **What you get:** Reported up to 1.62x on much larger models. Fewer expert reads per accepted token.
- *Output exact · effort M*

#### [LuckySpec](https://arxiv.org/abs/2612.19204)

- **What it does:** While checking several guesses, skips experts that hardly matter for the result. No training needed.
- **What you get:** Reported +5.9-12.3 % decode on Qwen4-35B-A3B in Strata on a 24 GB L4, your model family and engine. Your cards are smaller, so measure it.
- ***Lossy** · effort S-M*

#### [LibraSpec](https://arxiv.org/abs/2608.08721)

- **What it does:** Uses the drafter's own confidence to choose how many guesses to send. No training.
- **What you get:** Short steps on hard text, long steps on predictable code. The cheapest way to test adaptive length here.
- **Here:** built for Muse, off by default: `muse --fast --draft-alpha 2.2` ([how](docs/muse.md#--draft-alpha-draft-length-by-confidence)). Not for Strata.
- *Output exact · effort S*

#### [Sparse-MoE speculation model](https://arxiv.org/abs/2610.38981)

- **What it does:** A formula for how many different experts a group of guesses activates.
- **What you get:** Reported error below 4 %. Makes `estimate_newcore.py` more trustworthy before you spend money on boards. No speed gain by itself.
- *Planning tool · effort S*

</details>

<details>
<summary><b>2. Better drafts</b></summary>

More correct guesses per step mean more tokens per pass over the weights. All of these need a drafter trained for your model, except where noted.

#### [LongSpark](https://arxiv.org/abs/2609.37029) ★

- **What it does:** A drafter that reads a small fixed-size summary of the chat, not all of it, so it does not slow down as the chat grows.
- **What you get:** Reported: drafting stays near 3.5 ms from 32K to 128K, while DSpark grows from 6.3 to 13.8 ms. Long chats keep their speed and the drafter needs far less VRAM.
- *Output exact · effort L (training)*

#### [D3D](https://arxiv.org/abs/2611.06425)

- **What it does:** The drafter does not wait for the big model's result, so drafting and checking overlap.
- **What you get:** Reported 5.0x over plain decoding where DFlash gets 4.0x (Qwen3-8B). Here: the GPU could guess while the boards check.
- *Output exact · effort L (training)*

#### [D-Loop](https://arxiv.org/abs/2610.06011)

- **What it does:** Runs the drafter a second time to repair the end of a guessed block, where mistakes pile up.
- **What you get:** Longer correct runs without a bigger drafter.
- *Output exact · effort L (training)*

#### [DraftExpert](https://arxiv.org/abs/2607.24434)

- **What it does:** Trains one tiny extra expert per layer and drafts with the big model itself. Also tells which experts to load next. Already cited in the reports.
- **What you get:** Reported 1.45x decode with experts offloaded. No separate draft model in VRAM.
- *Output exact · effort L (training)*

</details>

<details>
<summary><b>3. Free drafts for code and agents</b></summary>

When a model edits a file, much of the output is a copy of text it has seen. Looking it up costs almost nothing. `speculative.cpp` already does a simple form of this.

#### [AgSpec](https://arxiv.org/abs/2610.01108) ★

- **What it does:** Searches the session and the opened files, not only the current prompt, and learns how long a copy to try.
- **Here:** built, off by default: [docs/lookup.md](docs/lookup.md) for Strata, `muse --lookup DIR` for [Muse](docs/muse.md#--lookup-drafts-from-files-and-earlier-requests). Small gain so far on Strata, because it already looks up the chat itself.
- **What you get:** Reported: a coding benchmark went from 2.72x to 3.61x over plain decoding (Gemma3-27B, 16 parallel requests). Faster file rewrites in coding agents. Expect less for one user and for plain chat.
- *Output exact · effort M*

#### [CalTree-LR](https://arxiv.org/abs/2612.31111)

- **What it does:** A tiny model (29 parameters) estimates how likely each looked-up continuation is, and builds a tree instead of one guess.
- **What you get:** A second chance when the most recent match is wrong. Needs tree checking in the engine first.
- *Output exact · effort S-M*

#### [Trajectory retrieval](https://arxiv.org/abs/2610.07350)

- **What it does:** Finds near matches in the model's own earlier reasoning.
- **What you get:** Helps long thinking phases, where the model repeats itself with small changes.
- *Output exact · effort S-M*

</details>

<details>
<summary><b>4. Recurrent state: rollback, snapshots, prefix cache</b></summary>

The engine already saves snapshots of long chats (`.tfss`), including about 60 MiB of GDN state each. These make snapshots smaller, or drafting with GDN cheaper.

#### [Tail-Replay](https://arxiv.org/abs/2608.30310) ★

- **What it does:** Saves no GDN state. On resume it rebuilds it from only the last 5-10 % of the old prompt.
- **What you get:** Reported 92.8-99.9 % of full quality and up to 14.3x faster first token at 32K. At 32K that means replaying about 1.6-3.3K tokens. You can also reuse any shared opening, not only saved points.
- ***Approximate** · effort M*

#### [PrefixChain](https://arxiv.org/abs/2611.40264)

- **What it does:** Stores GDN snapshots as small differences from each other.
- **What you get:** Reported 31-56x smaller. *What if:* 60 MiB becomes about 1-2 MiB, so the cache holds far more chats.
- ***Lossy** · effort M*

#### [TreeWY](https://arxiv.org/abs/2608.20961)

- **What it does:** Checks a tree of guesses without keeping a full GDN state for each branch.
- **What you get:** Wider trees in the same memory. The authors report it can cost a few percent when memory is not tight.
- *Method for tree drafting · effort M-L*

#### [LumoTree](https://arxiv.org/abs/2609.23900)

- **What it does:** Keeps only the changed parts of the state per branch and replays the accepted path.
- **What you get:** A design to copy for the new core's sequencer, which is not built yet.
- *Method for tree drafting · effort L*

#### [CoPI](https://arxiv.org/abs/2612.23679)

- **What it does:** Replays accepted updates in hardware right next to the state memory.
- **What you get:** Reported (simulation only) up to 22.6 % faster checking. A pattern for `nc_gdn_mem.sv`.
- *Hardware idea · effort M*

#### [SinkState](https://arxiv.org/abs/2611.14246)

- **What it does:** Keeps the GDN state compressed all the time, not only when saved.
- **What you get:** Reported up to 2.6x less state memory and up to 1.58x decode. More user slots on each board.
- ***Lossy** · effort L*

</details>

<details>
<summary><b>5. Expert placement and offload</b></summary>

The boards and GPUs cannot hold everything. When a needed expert is elsewhere, something waits.

#### [H-OPT](https://arxiv.org/abs/2612.35846)

- **What it does:** Drafts further than it checks, only to learn which experts will be needed soon, and keeps or loads those.
- **What you get:** Reported 3.3-17.5 % less time per token. Fewer stalls on cache misses.
- *Output exact · effort M*

#### [Bevy](https://arxiv.org/abs/2611.04794)

- **What it does:** With several users, runs those whose experts are ready and loads for the others meanwhile.
- **What you get:** Reported up to 3.46x llama.cpp throughput. `serve --users 4` would gain total speed, not single-chat speed.
- *Output exact · effort M*

#### [Apto](https://arxiv.org/abs/2611.01859)

- **What it does:** CPU and GPU take experts from opposite ends of one queue, so whoever is free does more.
- **What you get:** The split adjusts itself when `dual` or other programs use the CPU. Less hand tuning.
- *Output exact · effort S-M*

#### [Mira](https://arxiv.org/abs/2609.38090)

- **What it does:** Predicts the experts of the next layer and sends them early, compressed.
- **What you get:** Reported 5.71x throughput on a memory-starved GPU. Strata already does much of this kind of work, so expect far less.
- *Small quality loss · effort M*

#### [CCAMoE](https://arxiv.org/abs/2611.28550)

- **What it does:** Drafts with only the experts already in the cache, so no separate draft model is needed.
- **What you get:** Reported up to 2.33x lower latency. Frees draft-model VRAM for more hot experts.
- *Check exactness in the paper · effort L*

</details>

<details>
<summary><b>6. Long context and attention</b></summary>

Every token reads back parts of the conversation memory (the KV cache). It grows with chat length.

#### [ReTopK](https://arxiv.org/abs/2607.27692)

- **What it does:** Attention reads only the most relevant entries. Instead of searching the whole history each time, this reuses the last candidates and searches fully now and then.
- **What you get:** Reported 3.07x faster attention at 128K than exact Top-K, at 0.5 % worse perplexity than it. Against full attention, which this engine uses, the paper's table shows clear quality loss at 64K and more, so it is [not built](docs/muse.md#not-taken-over).
- ***Approximate** · effort M-L*

#### [KVSeal](https://arxiv.org/abs/2611.40469)

- **What it does:** Compresses the KV cache without losing a bit.
- **What you get:** Reported about 1.3x smaller. *What if:* the 1.4 GiB at 128K becomes about 1.1 GiB. Your Q8 cache may compress differently.
- *Output exact · effort M*

#### [JSSA](https://arxiv.org/abs/2610.19026)

- **What it does:** Picks single tokens to read, more finely than block selection.
- **What you get:** Reported up to 6.43x decode at 128K on a B200. A large change for a small machine.
- ***Approximate** · effort L*

</details>

<details>
<summary><b>7. Fewer bytes per weight</b></summary>

Speed here is limited by how fast DDR4 can deliver weights. Fewer bytes mean more speed or more experts per board.

#### [BITCOS](https://arxiv.org/abs/2609.16338) ★

- **What it does:** Stores ternary weights as a bitmap of non-zeros plus their signs. Same values, different layout.
- **What you get:** Only helps with many zeros. At 50 % zeros it needs 1.5 bits instead of 1.6, about 6 % less. Reported up to 1.18x on CPU and 1.27x on GPU. **Count first:** below 40 % zeros there is no gain.
- *Output exact · effort S to check*

#### [MINE](https://arxiv.org/abs/2611.09424)

- **What it does:** Compresses weights like a zip file and unpacks them while computing.
- **What you get:** Lossless and made for one user at a time, your case. An unpacker in FPGA logic would be new work, and the gain on your files is unknown.
- *Output exact · effort L*

#### [LazyWeights](https://arxiv.org/abs/2611.17108)

- **What it does:** Re-tunes quantized weights so they compress well, then Huffman-codes them.
- **What you get:** Fewer bytes to read with fixed-format kernels. Needs re-quantizing the model.
- ***Changes weights** · effort L*

#### [Mixture-of-Quants](https://arxiv.org/abs/2612.23031) ★

- **What it does:** Computes each token at 4 bits. If the two best candidates are nearly tied, computes it again at 8 bits.
- **What you get:** Reported: the tie test predicts disagreements well, also on Muse Glimmer 30B, and about 31 % redone tokens recovered 8-bit accuracy. Better answers at close to low-bit speed. Needs both precisions stored.
- ***Near high precision** · effort M-L*

#### [ProQuant](https://arxiv.org/abs/2610.30779)

- **What it does:** A better way to squeeze experts to very few bits, done once, offline.
- **What you get:** Better answers from the same file size, with no engine change if the format stays the same.
- ***Changes weights** · effort M*

</details>

<details>
<summary><b>8. Boards, links, FPGA arithmetic</b></summary>

These matter for the unfinished new core.

#### [BASIL](https://arxiv.org/abs/2612.19859)

- **What it does:** Sends one stream of weights to several token units on a small FPGA. Already cited in the reports.
- **What you get:** A working design to compare `nc_mvu.sv` against.
- *Output exact · effort M*

#### [flash-comm](https://arxiv.org/abs/2611.06634)

- **What it does:** Data carries its own "ready" mark, so no separate wait step is needed.
- **What you get:** A check for `nc_xchg.sv` and the GPU mailbox, which work in a similar way. Possibly lower exchange time.
- *Output exact · effort S*

#### [SiFAR](https://arxiv.org/abs/2607.08973)

- **What it does:** Adds up partial results across GPUs without a synchronization step.
- **What you get:** Ideas to cut waiting when boards combine partial sums.
- *Output exact · effort S-M*

#### [Cruella](https://arxiv.org/abs/2611.27323)

- **What it does:** One arithmetic unit for two number formats, with two multiplications per DSP block.
- **What you get:** On their board 23 % fewer DSPs than separate units. Yours has about 90 spare, so the idea matters more than the number.
- *Hardware idea · effort M*

#### [HeteroLLM](https://arxiv.org/abs/2612.15731)

- **What it does:** A tool that splits a model between GPU and FPGA by itself. Already cited in the reports.
- **What you get:** Test other splits without writing device code for each.
- *Output exact · effort L*

</details>

<details>
<summary><b>9. Agents and tool calls</b></summary>

An agent alternates between writing and waiting for tools.

#### [XGrammar-2](https://arxiv.org/abs/2601.04426)

- **What it does:** Forces output to follow the format of a tool call, switching formats on the fly.
- **What you get:** Tool calls that always parse. Characters the format dictates can also be skipped or drafted for free.
- *Constrains output · effort M*

#### [Speculative pre-positioning](https://arxiv.org/abs/2606.29565)

- **What it does:** While the session is idle, decodes ahead to the next point where a decision is needed.
- **What you get:** A faster first token on the next turn, paid for with power while idle.
- *Check exactness in the paper · effort M*

#### [TomasuLLM](https://arxiv.org/abs/2609.38201)

- **What it does:** Predicts the next tool calls and runs them early in isolated copies.
- **What you get:** Shorter agent runs when builds and tests are slow. It belongs in the agent, not in the engine.
- *Agent side · effort L*

</details>

### 🤪 Wild combinations (my own speculation, untested, no paper shows these)

| Idea | How it would work | What it would enable | Main doubt |
|---|---|---|---|
| Board-balanced drafting | Pick guess branches whose experts spread evenly over 4 boards | Shorter steps, because the busiest board sets the pace | Choosing may cost more than it saves |
| Second-opinion board | The GPU answers at low precision, a spare board redoes near-tied tokens | Better answers without slowing most tokens | The board must hold the higher-precision model and the same chat state |
| Frozen chats | Park a chat as KV only, an idle board rebuilds the GDN state on return | Many parked chats on one PC | Rebuilding is approximate |
| Tool-time dreaming | While tests run, a spare board reads ahead both "passed" and "failed" | The agent answers sooner when the result arrives | The real output rarely matches a guess word for word |
| Self-drafting board | A cut-down copy of the model on one board drafts for the other three | No draft model in GPU VRAM | A cut-down model may guess badly |
| Compressed DDR4 | Boards store compressed weights and unpack in logic | More experts per board, fewer bytes read | May not fit beside the matrix unit |

**Moonshot:** [HALO](https://arxiv.org/abs/2612.33231) is a hybrid model that writes blocks of tokens at once. It is a different model, not a feature, but would suit one weight pass for many tokens.

## 📚 More

- [Install step by step](INSTALLATION.md)
- [What the FPGAs are good for](INSTALLATION.md#what-the-fpgas-are-good-for)
- [A coding LoRA: train, load, compare](docs/lora.md)
- [Several users](INSTALLATION.md#several-users)
- [Roadmap](PLAN.md) · [new FPGA core](PLAN.md#new-fpga-core-the-whole-model-on-the-boards)
- Notes: [LuckySpec](research_notes/luckyspec/README.md) · [embeddings with Brainsmith](research_notes/brainsmith/README.md) · [coding LoRA](research_notes/fable5_lora/README.md)
- [How it works](INSTALLATION.md#how-it-works) · [tests](PLAN.md#tests) · [problems](INSTALLATION.md#problems)

Built on [TritFabric](https://github.com/flufy3d/TritFabric), [Bantam](https://github.com/mohamed-rabee3/bantam) and
[Strata](https://github.com/Niko1221/Strata). [MIT](LICENSE).
