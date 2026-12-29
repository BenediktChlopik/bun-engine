# Plan: open work, in order

Open work only: finished items are deleted here. What is finished is described in the [README](../README.md), [Installation](install.md) and [docs](./). All tok/s are
estimates unless marked as measured.

**Target: a server with a GTX 1660 and a laptop with an RTX 2060, 6 GB of video memory and 16 GB of RAM each.** 3-bit models only ([ADR 0008](decisions/0008-three-bit-first.md)).
Steps that need an RTX 3060 or more RAM are at the end. The 1660 has no tensor cores.
**Use:** coding and agents, general chat, long contexts up to 256K.

**Measurements are missing more than code.** <a id="fieldtest"></a>**One command makes most of them** and writes one file to send back, `runs/fieldtest/REPORT.md`:

```bash
bin/bun-engine stop                  # it needs the card for itself
bin/bun-engine fieldtest --short     # about half an hour: the engine as it starts, beside Strata if that is set up, and how busy card, CPU and SSD are
bin/bun-engine fieldtest             # about two hours: also "rusting tune --quick", the answers compared, and the tuned engine
```

**`rusting tune` makes the same report at its end** ([how](rustingstrata.md#tune-report)): whoever tunes anyway does not need this command.

Ctrl-C stops it, the same command goes on from there. It sends and downloads nothing; addresses and names are masked in the report. The durations are estimates: tried with a stand-in only, not on a card.

The five measurements that would tell the most (1 and most of 2 and 3 are in it; 4 and 5 take a day or a second PC):

| # | Measure | With | Decides |
|---|---|---|---|
| 1 | GTX 1660 with 16 GB of RAM and our patches | `rusting build`, `rusting tune --quick`, `rusting check`, `measure rusting` | whether 30 / 300 tok/s hold on the main PC |
| 2 | both engines on the same new prompt | `measure rusting --only =plain --fill 22500`, `measure qwen --only =strata --fill 22500` | which engine to work on for reading |
| 3 | RTX 2060 again, swap emptied before | `rusting tune` | whether two drafts (41), SpecFit (43) and prompts layer by layer (531 reading) hold |
| 4 | a day of a coding agent on RustingStrata | `start qwen`, then `logs --day` | whether patches 34 and 44 end the long pauses |
| 5 | laptop and server together | `cluster --rusting me@laptop` against one server on each | which way two PCs help more |

**All steps, in order:**

0. [JEPA embeddings and A2A for robotics and VLA](#0-knowledge-handoff-jepa-embeddings--a2a-for-robotics-and-vla)
1. [More tok/s on the GTX 1660](#1-more-toks-on-the-gtx-1660)
2. [One binary, few commands](#2-one-binary-few-commands)
3. [Qwen4 with Strata, for coding](#3-qwen4-with-strata-for-coding)
4. [LuckySpec](#4-luckyspec-expert-pruning-in-strata)
5. [Coding LoRA](#5-coding-lora-issue-2)
6. [Embeddings](#6-embeddings)
7. [Speech](#7-speech)
8. [StepJEPA](#8-stepjepa)

Later, needs more than the 1660:

9. [Muse ternary hybrid on the RTX 3060](#9-muse-ternary-hybrid-on-the-rtx-3060)
10. [Muse through Strata](#10-muse-through-strata)
11. [A 100B+ model on three cards](#11-a-100b-model-on-three-cards)

An idea, nothing built; its first step is small and needs no new hardware:

12. [Pool tuning](#pool-tuning)

The [FPGA boards](#fpga-boards-optional) are optional. Papers: [what is built](papers.md#papers-and-their-state). Also here:
[free computing time in the cluster, estimates to research with](#cluster-estimates),
[built, never run for real](#built-never-run-for-real) and [what the issues left open](#from-the-issues).

## 0. Knowledge handoff: JEPA (embeddings & A2A) for robotics and VLA

<a id="0-knowledge-handoff-jepa-embeddings--a2a-für-robotik--vla"></a>Built as a prototype of its own in PyTorch beside the engines: [research_notes/jepa_vla](../research_notes/jepa_vla/README.md). **So far only checked with a small
JEPA that we trained ourselves and a simulated arm**, not with the real V-JEPA 2 weights and not with a robot.

- [ ] Real weights: `inspect --encoder facebook/vjepa2-vitl-fpc64-256`, also the time per picture on the GTX 1660. In the simulator the JEPA training was
      **no advantage**: an untrained encoder did as well.
- [ ] Teleoperation data of our own. In the simulator 100 demonstrations per task were not enough (12 % success), 1000 were.
- [ ] Run [`pool talk`](pools.md#two-qwen4-talk-with-each-other) (two Qwen4 talk in vectors, JEPA listens) on the PC: what the
      check before the first talk says (does Qwen4 understand the vectors?), then whether JEPA guesses better than the simple comparisons after
      five talks, and whether 0.9 fits as the limit for "nothing new".
- [ ] Give the arm a picture of the goal (`plan`) instead of showing it how: built and tried on the simulated arm. It reached
      the goal in 6 of 20 scenes ([numbers](../research_notes/jepa_vla/README.md#bringing-the-arm-to-a-picture)); learned from demonstrations it was 100 %. Open: train longer, the real encoder.
- [ ] Run the planner (`start rusting`, then `agents --order "..."`) with the real Qwen4.

### What JEPA can bring here and what not (researched on 29 December 2026)

The whole report (in German): [JEPA hilft hier beim Sehen, nicht beim Tempo](<../reports/JEPA Nutzen für bun engine.md>), sources in the [notes](<../research_notes/JEPA Nutzen für bun engine/>). StepJEPA was left out. **None of it is measured on our cards.**

**What holds us back, by weight:**

1. **The wrong bottleneck:** our time goes into long prompts and experts, not into seeing. We found no way to more tok/s.
2. **No bridge to Qwen4:** [V-JEPA-LM](https://arxiv.org/abs/2611.17831) trained the whole language model along for it, 229 to 648 hours on an H100.
3. **No room:** beside Qwen4 with 256K only about 60 MB are left on 6 GB (simulated). Every JEPA on the card pushes experts off it.
4. **Free text is hard to predict** ([JEPA Paradox](https://arxiv.org/abs/2607.23531)), see [`pool talk`](pools.md#two-qwen4-talk-with-each-other).
5. **No robot data.** And our own test could show nothing: with 1,000 demonstrations both encoders reached 100 %, with 100 only 12 and 14 %.

Weights and programs are **not** missing any more: [jepa.cpp](https://github.com/aselimc/jepa.cpp) runs without Python. Its tricks are in our [prototype](../research_notes/jepa_vla/README.md#what-we-took-from-jepacpp) now.

| Worth it | Why | Stop if |
|---|---|---|
| **a small test:** stored V-JEPA 2 features on the robot data set LIBERO (RTX 3060) | with a tenth of the data 25.8 → 41.0 %, DINOv2 only 31.2 % ([JEPA-VLA](https://arxiv.org/abs/2602.11832)) | less than 5 points ahead of DINOv2 |
| **a small test:** an alarm for camera pictures, so that Qwen4 reads only what matters | tells the direction of a movement better than SigLIP (80.8 against 65.3 %, V-JEPA-LM) | no fewer false alarms than a simple comparison of pixels |
| **leave it:** JEPA losses for Qwen4, VL-JEPA, screens and documents, server load, more of `pool talk` | no proven gain, or no weights | |

**Solved better without JEPA:** [agents in circles](long-chats.md#agents-in-circles) (built now), [DFlash2](rusting-research.md#rusting-dflash) (in the tuner now), changes in a camera picture with a comparison of pixels, and reading ahead from the SSD ([open](speed.md#bottlenecks)).

**An idea for later** (gredo11dev, [#27](https://github.com/BenediktChlopik/bun-engine/issues/27)): JEPA instead of or beside chain-of-thought where one model talks to
another. [StepJEPA](#8-stepjepa) fits that (latent reasoning instead of CoT; no advantage in the first try here), and so does Plato's Key below
(hidden states handed from model to model). Nothing built.

### The core: embeddings & A2A

- **JEPA embeddings:** pretrained JEPA backbones (V-JEPA, I-JEPA) give latent representations of space and time (`z_vis`) instead of rebuilt pixels. They stand noise better, but are not aligned with language or with a motor space by themselves.
- **No raw coupling:** other embeddings (text `e_txt`, proprioception `q_t`, actions `e_act`) must not be hung onto `z_vis` uncalibrated: dimensions, norms, time axes and representation spaces differ.
- **A2A interfaces (alignment / adapter-to-action, and agent-to-agent):**
  - **Alignment / adapter-to-action:** projection MLPs + `LayerNorm` + cross-attention or fusion turn `z_vis` + `e_txt` + `q_t` into the action space of the policy head (ACT, diffusion, flow matching).
  - **Conditioning the predictor on actions:** feed `e_act` into the predictor through AdaLN, FiLM or cross-attention, to estimate future latent states.
  - **Agent-to-agent (A2A):** where a planner or VLM agent hands subgoals or action plans to a JEPA agent that carries them out, decouple the two through fixed contracts for embeddings and tokens (with a version, what is masked, and the time horizon).

### Target architecture (hybrid VLA)

1. **JEPA encoder (frozen, LoRA optional):** makes `z_vis` (a sequence of patches over time and space).
2. **Embedding bridge:** separate projectors for text (`e_txt`), state (`q_t`) and goal or plan tokens onto `d_model`, with `LayerNorm` before the fusion.
3. **A2A layer:**
   - *Inside the stack (adapter-to-action):* fuses `z_vis`, `e_txt`, `q_t` -> policy head (`ACT` / `Diffusion` / `Flow Matching`).
   - *Between agents (agent-to-agent):* hands task embeddings and rollout feedback between the planning agent and the controlling agent.
4. **Predictor (optional):** latent rollouts conditioned on actions, for planning and simulation.

### Critical checks and failure modes

- **Embedding drift, one norm dominating:** vectors that are not normalised override the attention -> enforce `LayerNorm` and separate learning rates.
- **Frozen encoder + injected tokens:** do not inject foreign embeddings into frozen JEPA attention blocks (out of distribution); rather at the output or in the predictor.
- **Latency and rate:** at 30 to 50 Hz use action chunking; keep A2A communication asynchronous, apart from the control loop.
- **Checking the contract in A2A:** validate shape, `dtype`, time stamp and horizon, and the frame of reference (camera or robot base) at every handoff.

<a id="ergänzung-eigene-vla-architektur-auf-jepa-basis"></a>
### Addition: a VLA architecture of our own on JEPA

**What is JEPA?** A self-supervised architecture (I-JEPA for pictures, V-JEPA for videos, among others) that does not rebuild single pixels
but predicts abstract latent representations of masked or future parts.

**Why for robots?** It filters out noise that does not matter (light, background, textures), looks at how things move in space and time instead
of at photorealistic generation, and needs less compute than world models that work on pixels.

**Where it stands in a robot's stack**

- **A pure VLA:** picture + language -> motor action directly (a policy).
- **A world model (such as JEPA with a predictor):** state + (optionally) action -> future latent state.
- **WAM, or a hybrid of our own:** JEPA as the visual backbone or world model, a policy on it, language optional.

**Building blocks** (pretraining a JEPA takes enormous compute, so couple pretrained weights)

1. **Encoder:** a frozen V-JEPA (or one adapted with LoRA) gives `z_vis`; the predictor is optional.
2. **Language:** JEPA understands none. Attach an external, frozen text encoder (SigLIP, CLIP or a small language model) -> `e_txt`.
   With one or two fixed tasks language can be left out at first.
3. **Fusion:** small projection MLPs + `LayerNorm` onto one dimension, then cross-attention or concatenated sequences; in the predictor
   `e_act` through AdaLN, FiLM or cross-attention.
4. **Action head:** MLP or ACT (fast, stable, good for a first setup such as desktop arms in the LeRobot ecosystem), or a diffusion policy or
   flow matching (better for movements with several possible paths).

**Stumbling blocks** (beside the checks above)

- Large ViT backbones can be too slow for 30 to 50 Hz: action chunking (infer once, carry out 10 to 50 steps) or a smaller encoder.
- A `d_model` mismatch between external embeddings and JEPA tokens.
- Learning rates that are too high on new projections unsettle the policy head.

**The MVP, more exactly**

1. Freeze a pretrained V-JEPA encoder.
2. Build a small two-layer MLP + `LayerNorm` for the text and state embeddings.
3. Fuse with `z_vis` and train an ACT or diffusion head on teleoperation data of our own (for instance 50 to 100 demonstrations per task).
4. Only when that runs steadily: a predictor for latent conditioning on actions, or LoRA fine-tuning.

<a id="papers-gemeinsame-repräsentationen-platonic-representation-hypothesis"></a>
### Papers: shared representations (Platonic Representation Hypothesis)

Read on 28 December 2026: Plato's Key, and of each of the four PDFs the first 100,000 characters. **Of the right column only that is built which says so.**

| Paper | What it shows | What we learn from it |
|---|---|---|
| [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (2024) | The better the models, the more alike their representations. Between pictures and language only 0.16 of 1, though; for robotics no convergence yet | Vectors of a foreign model do not fit by themselves. [Patch 17](../patches/rustingstrata/README.md) therefore refuses them (fingerprint of the embedding table) |
| [Proving and Improving the PRH with JEPAs](https://arxiv.org/abs/2610.39302) (Balestriero, LeCun) | JEPAs trained apart arrive at the same result up to a rotation, if the pairs are **good views**: two recordings of the same scene with independent disturbances. Crops or masks of **one** recording are bad views: the disturbances are learned along. Holds without a predictor, so not for world models with actions | Our small JEPA learned only from masks of one recording. That may explain why it brought [no advantage](../research_notes/jepa_vla/README.md#first-run). **Next try:** the same arm position with other light, background and camera angle as a pair; on the real robot two cameras at the same time |
| [LeJEPA](https://arxiv.org/abs/2511.08544) | SIGReg replaces the teacher network and the stop-gradient. Recommended: weight 0.05, from 128 examples a step on, applied to the embedding of each view. The training loss predicts the later quality well | Our try with SIGReg was **not** LeJEPA's recipe (on every patch, 32 examples, with a teacher). That it did harm says nothing about LeJEPA |
| [DINOv2](https://arxiv.org/abs/2304.07193) | Frozen features are often enough: ViT-S/14 reaches 81.1 % on ImageNet with a linear layer alone, fine-tuning brings about 2 points for the largest model. Good features per patch, too. Knows no language | A small candidate for the GTX 1660 in case V-JEPA 2 (304 million parameters) is too slow. Sees single pictures only, no movement |
| [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, Stanford, 2026) | Subtract the mean, rotate, scale: that is how an LLM uses a state from the middle of another. In the median 40.3 % correct facts over 132 pairs of models (its own state: 56.5 %; a random rotation: 1.7 % at most), with fewer than 5,000 examples. Geometric similarity picks the wrong layers | **1.** Two Qwen4 with the same weights need no rotation. **2.** Muse and Qwen4 could exchange vectors with such a rotation; that would be a new patch, because our vectors go in at the input, not in the middle. **3.** Subtract first, then fit: our `z_vis` needed the same step. **4.** Check whether it works, not whether it looks alike: that is what `pool talk --check` does |

### References (YouTube, English)

- [SO-101 Robot Arm: Testing 3 VLA Models and a World Model](https://www.youtube.com/watch?v=EqwGQjCfWFw)
- [How This Robot Thinks While It Moves](https://www.youtube.com/watch?v=sgh0_q-xCoQ) (`@jbhuang0604`)
- [WAMs and VLAs for Robot Learning | Cosmos Labs](https://www.youtube.com/watch?v=LagVL0KyGgo) (`@NVIDIADeveloper`)
- [Inside the World's Smartest Robot Brain [VLA]](https://www.youtube.com/watch?v=2mrGMMmrVNE) (`@WelchLabs`)

## 1. More tok/s on the GTX 1660

**Goal:** the fastest engine and settings for Qwen4 UD-IQ3_XXS, then Muse in 3 bit, on the 1660 alone and with the 2060.

Measured by gredo11dev on a GTX 1660 with 31 GiB of RAM on 27 December ([#23](https://github.com/BenediktChlopik/bun-engine/issues/23)), last row on an RTX 2060 with 15.4 GB
(not repeated here; Qwen4 UD-IQ3_XXS, 256K window):

| engine | writes, tok/s | reads, tok/s |
|---|---|---|
| Strata, our build, tuned ([#39](https://github.com/BenediktChlopik/bun-engine/issues/39)) | 33-34 | **154** (new prompt, 16K tokens). In a day's log: 146 from two pieces of a prompt on, 303 below ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), [why](results.md#gtx-1660-server-day)) |
| Strata, ready-made (`strata setup`) | about 32-34 | about 137 |
| RustingStrata 1.9.0 ([`rusting`](rustingstrata.md)) | 28-32 | 343-366 (22.5K tokens; perhaps known already) |
| RustingStrata 1.9.1 with patches 01-24, tuned, **RTX 2060** ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) | 36, 31 behind a long prompt | 275, a long prompt 416 |

**Goal: 30 tok/s writing and 300 reading. Reached on the RTX 2060 behind a long prompt. On the GTX 1660 writing is reached, and reading only if the figure of RustingStrata 1.9.0 holds for a new prompt.**
Open are the GTX 1660 with 16 GB of RAM, and a full window.

- [ ] **How busy is the real PC, and does the CPU's help pay off?** `bin/bun-engine rusting load` with `start qwen` and with `start qwen --users 4`, and reading with and without
      `--no-prefill-cpu` ([what was found without a card](speed.md#hardware-load)). If reading is not faster with the CPU, the start goes back to the card alone. Its line "CPU work" says how much of a token's time and of a
      prompt's time the CPU really computes (after `rusting build`). Nobody has measured that share on a card yet.
- [ ] **Does the pause go away when thinking leaves a chat?** `start rusting --drop-thinking` and a coding agent for a day ([patch 44](long-chats.md#dropped-thinking)), then `bin/bun-engine logs rusting`: how often was a chat read ahead to its end,
      how much did the next message still read, and does the reply after it write slower because other experts are on the card? Then the same day with the thinking kept.
- [ ] **Both engines on the same new prompt**, freshly started: `measure rusting --only =plain --fill 22500` and `measure qwen --only =strata --fill 22500`
      ([commands](rustingstrata.md)). This decides which engine to work on for reading.
- [ ] **Does a GTX 16 read long prompts faster piece by piece with Strata?** `strata run` sets it since 29 December, from a server log: 146 tok/s from two pieces of a prompt on, 303 below
      ([a day of an agent](results.md#gtx-1660-server-day)). The switch has never run. Two starts with a new prompt of 22,500 tokens, with `m()` of [benchmarks 1.1](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december): `m pieces` and
      `m walk --set STRATA_PREFILL_LAYER_MAJOR=1`. If `pieces` does not read clearly faster, `reading()` in `scripts/launchers/strata.py` goes back. `strata tune` tries the other way by itself.
- [ ] **Strata's chat options on a card** ([what `strata run` sets](strata.md#strata-chat-cache)): after a day of the agent, does `bin/bun-engine logs --day` still show a chat going "back to" 16,896 tokens? And the test with 206,523 tokens
      again: another question behind the same text should read about 3,000 tokens instead of 9,414.
- [ ] **The same day on RustingStrata with 16 GB,** then `bin/bun-engine logs --day`: how much of the time is reading there, and how often does a chat come back changed? RustingStrata keeps up to 8 points spread evenly
      over a prompt. Keeping more of them near the end, where a program changes most, is not built.
- [ ] **llama.cpp with our patches on the same PC**, and a run over hours for stability (both announced in [#30](https://github.com/BenediktChlopik/bun-engine/issues/30)).
- [ ] **Tuning without loading the model again for each try** ([#34](https://github.com/BenediktChlopik/bun-engine/issues/34)). Both engines read their switches once, at the start, and
      keep them in constants; changing them in a running server needs a patch in each engine. Until then: `--quick`, and a stopped run goes on.

What the source shows for UD-IQ3_XXS on this card (read, not measured):

| part of the prompt | how a GTX 16 computes it | faster way to try |
|---|---|---|
| hyper-connections (Strata keeps them as BF16) | cuBLAS's plain BF16 call, though the card has no BF16 hardware. GTX 10 and RTX 20 have a faster way, a GTX 16 is in neither list | `STRATA_BF16_F32=1` (patch 09) or `STRATA_BF16_TC=1` |
| attention | tensor-core instructions, which the card does not have | patch 08, patch 07 or `STRATA_PROMPT_ATTN_OLD=1` |
| experts and the other matrices | already integer math (`dp4a`) | tile size, tokens per piece |

- [ ] **Run the prompt tuner:** `strata build` (long), then `strata tune --prompt`. It reads prompts of 8,000 tokens, shows which part takes the
      time, keeps what reads faster without writing slower, and stops at 300 tok/s (`--goal N`). Up to an hour. Then `strata check`: some of
      the settings round differently, so an answer can differ in places. Tested with a stand-in server only.

- [ ] **RustingStrata's patches on a card:** 01 to 24 are measured on an RTX 2060 ([what each gave](results.md#rtx-2060-measured)). Open: patches 25 to 52, everything on a GTX 1660, and `--mtp 1` against the tuned settings in the
      same window without swap. `rusting tune` tries them; then drop what gives nothing. **The RTX 2060 again, with the swap emptied:** the tuner judges differently since 29 December, so two drafts, SpecFit,
      prompts layer by layer and the CPU's help can be kept where they pay ([what the last run threw out](results.md#rtx-2060-measured)). Not built: LiteTopK, and loading experts early for CCAMoE.
- [ ] **RustingStrata on this PC** (GTX 1660, 16 GB): `rusting build`, `rusting tune`, `rusting check`, then `measure rusting --ctx 262144`. First [compare 1.9.1 with 1.9.0](rustingstrata.md).
- [ ] **Where the time goes:** are expert reads from RAM or the SSD the limit? `measure qwen` reports RAM, swap, loading time, what was read
      from the disks, and in its last row Strata's own clocks per phase.
- [ ] **Strata's [`--ram file`](strata.md#less-ram) against `--ram all`:** RAM in use and tok/s; `measure qwen` has both. With 16 GB, is `--ram 6` faster?
- [ ] **A full 256K window.** A prompt of 206,523 tokens is the longest so far: 22.7 minutes to read with Strata and 31 GiB of RAM ([measured](results.md#gtx-1660-server-day); [steps](install.md#each-card-alone-at-256k-tune-and-measure)).
- [ ] **DFlash2 against MTP drafts,** with RustingStrata: `download dflash2`, then `rusting tune` ([what is known](rusting-research.md#rusting-dflash)). With code and with prose; stop if the extra experts eat up the gain.
- [ ] **llama.cpp with tandem.cpp's changes** (`tandem-server`, [patches](../patches/llama.cpp)) against Strata: same model file and prompts. Never run on a GPU.
- [ ] **Later, only if drafting or expert reads are the limit:** SpecFit for Strata, [H-OPT](https://arxiv.org/abs/2612.35846).
      Speed factors reported in the papers come from other models and hardware and do not multiply.

### A third engine from the best parts of both

Asked for on 27 December 2026. Chosen: **measure first, then move single parts.** A third program that links kernels from Strata and from
llama.cpp is possible in principle, but the two keep weights, experts and the chat cache in their own layouts and promise no stable interface
for single kernels, so an update of either could break it. Instead both stay whole and updatable:

- [ ] Time each phase on the 1660 in every engine: loading, reading the prompt, fetching experts (RAM, SSD, upload), expert multiplication, attention, drafting. `bin/bun-engine bench qwen --report`
      does it, in the section "Where the time goes"; llama.cpp says only how long reading and writing took.
- [ ] Where one part of the slower engine is clearly faster, port only that part to the faster one as its own patch. Keep it if the total gets
      faster and the answers stay the same.

### Which engine `start` takes

**`start qwen` and `start muse` run on RustingStrata,** `--llama` puts them on llama.cpp, `--engine strata` puts Qwen4 on Strata. An option that RustingStrata does not know means the engine
this model had before: `--helpers` or `--kv q4_0` Strata, `start muse --fast`, `--dflash`, `--glimmer15`, `--users 2` or `CARDS=4` llama.cpp's launcher; `start` says so.

`bench qwen --report` notes the fastest engine for these cards in `runs/engines.json`, and `start qwen` names it if it is another one
([`scripts/launchers/engine_choice.py`](../scripts/launchers/engine_choice.py)). It compares only what gives the same model and window: Strata, our own Strata build,
llama.cpp, llama.cpp with tandem.cpp's changes, and RustingStrata (once `rusting build` has run). For `start muse --fast`: llama.cpp or Strata on the same 3-bit file.

- What counts is one turn of an agent, 4,000 tokens read and 500 written, because an engine that writes fast but reads slowly keeps you waiting too.
- `start muse --fast` still takes the faster one of its two engines by itself.
- `start qwen --engine rusting|strata|strata-own|llama.cpp|tandem` decides by hand.
- The pool always uses the engine its file names, RustingStrata for a new model; `start pool --llama` is the exception for one start.

## 2. One binary, few commands

Asked for on 27 December 2026: all programs merged into one binary, and much fewer commands. Step 2 is built; the one binary is not. It is written for the GTX 1660
PC of [AGENTS.md](../AGENTS.md). Since 29 December every engine has the same words (`ENGINE build | run | tune | check`). Today there are still about 33 command words (the older names went on 29 December), about 17,000 lines of Python, three build shells and
four engines.

### Commands: 7 instead of 39

```bash
bun-engine status               # also plain "bun-engine": what runs, what is installed, what limits this PC
bun-engine get [MODEL]          # download and prepare (asks first, checks the checksum); without MODEL: the list
bun-engine start [MODEL...]     # API and web page on http://127.0.0.1:8080; without MODEL: only the web page
bun-engine stop [MODEL...]      # without MODEL: everything
bun-engine logs [MODEL] [-f]
bun-engine bench [MODEL]        # tok/s; --report: all measuring steps; --tune: keep the fastest settings
bun-engine pool ...             # hardware pools: which model gets which cards, memory, cores and boards
```

All seven exist today on top of the Python tool.

**`pool`** takes over all of the hardware pool management (today `pool` and `model`, `scripts/pool/pools.py`, `runs/pools.json`):

```bash
bun-engine pool                       # what is loaded where: cards, VRAM, CPU cores, boards
bun-engine pool plan [FILE]           # only show what would fit
bun-engine pool add MODEL             # choose with --card, --vram, --cores, --board, else picked for you
bun-engine pool load|unload MODEL
bun-engine pool swap OLD NEW          # free the memory first, then load
bun-engine pool remove MODEL
bun-engine pool mode|reload           # as today
```

`MODEL` is `qwen`, `muse`, `embed`, `speak`, `aitherzeal` or the path of a GGUF file. The engine follows from the model and the cards, and `status` says
which one was picked. Options of `start`: `--ctx`, `--port`, `--fast`, `--gpu`, `--foreground`, `--dry-run`, and the engine's own after `--`. Rarer:
`--users`, `--keys`, `--lora`, `--lookup`, `--lend`.

| Today | Then |
|---|---|
| `strata`, `muse`, `run`, `cluster`, `ternary`, `embed`, `speak`, `fpga`, `serve`, `dual` | `start MODEL` |
| `web` | part of `start` |
| `pool`, `model` and their subcommands | `pool` |
| `users`, `worker` | `start --keys FILE`, `start --lend ADDRESS` |
| `download`, `split-model`, `pack`, the `setup` steps | `get` |
| the `build` of every engine | gone: the binary is built once |
| `update` | git, see [below](#engines-stay-updatable-with-git) |
| `bench`, `measure`, `cpu-speed`, the `tune` and `check` of every engine | `bench` |
| `hardware`, `layers` | `status` |
| `lora on`, `lora off` | `start --lora FILE` |
| `lora` data and training, `trunk4`, `board` | development scripts, no command |

### The binary

One executable from one `nix build` that starts no second program.

| Program today | In the binary |
|---|---|
| the Python command line `bin/bun-engine` | a small program of ours with the 7 commands and the web page |
| `llama-server`, `tandem-server`, `llama-fit-params`, `llama-quantize`, `ggml-rpc-server` | our one llama.cpp, linked in |
| the Strata engine and its Python server | the engine linked in; the server: decision A |
| the FPGA plugin and the programs from `third_party/tritfabric/host/` | linked in, behind `start`, `get` and `bench` |
| NeuTTS Mini 1, a Python package | through its C interface (not checked) |
| tests and benchmarks | stay separate |

Outside stay NVIDIA's driver and run-time compiler, and the models.

**Same names twice.** Two engines in one program can collide. A way around it: compile with `-fno-gnu-unique`, join each with
`ld -r --force-group-allocation`, hide all but its entry with `objcopy --keep-global-symbol`. Tried with a toy pair only, **not with CUDA code.**

### Engines stay updatable with git

Done on 27 December 2026. Each engine is a submodule in `third_party/`, pinned to one commit; our changes are patch files in `patches/<engine>/`
and are applied to a copy by every build.

| Engine | Git source | Our changes |
|---|---|---|
| llama.cpp | `ggml-org/llama.cpp` | `patches/llama.cpp` |
| RustingStrata, held at 1.9.1 | `RustingStudio/RustingStrata` | `patches/rustingstrata`, 51 files |
| Strata | `Niko1221/Strata` | `patches/strata` |
| TritFabric | `flufy3d/TritFabric` | `patches/tritfabric` |
| Bantam (launcher and download only) | `BenediktChlopik/bantam` | none; its engine changes are in `patches/llama.cpp` |

`scripts/update_engine.py NAME` moves an engine to a newer version, builds and tests, and changes nothing if a patch no longer fits. A GitHub job
does the same every day and opens a pull request; `main` changes only when you merge it. If a patch clashes, it opens an issue instead. **It follows new releases of RustingStrata; for llama.cpp and Strata it is off** since
29 December 2026 (`follow = off` in `.gitmodules`; by hand the script still moves them). The tests run on tiny models **without a GPU**, so try a
new version on the card before merging. The planned flake has to set `inputs.self.submodules = true`.

### To decide

- **A. Strata's server** is Python. Put a Python interpreter into the binary (small work, updates stay easy; recommended) or rewrite it (large, and
  every update must be ported).
- **B. Muse engine:** RustingStrata is the standard since 29 December 2026; llama.cpp (`--llama`) and Strata (`muse --strata`) are there too. Measure all three.
- **C. FPGA and AitherZeal code.** The target PC has no board and AitherZeal needs 32 GB: leaving it out makes the work much smaller.

### Steps

- [ ] **0. Measure** (section 1).
- [ ] **2. What the short commands still lack:** the web page is on port 8090 (`start` without MODEL), two chat models at once answer on the pool's port, and `--fast` means
      something else for Muse than for Qwen4.
- [ ] **5. The binary** (large): the 7 commands, the web page inside; what is not ported yet still calls the scripts. That Strata and llama.cpp fit into one program is shown
      ([`scripts/tools/link_test.py`](../scripts/tools/link_test.py): 203 MB, no name collides, not run on a GPU); RustingStrata was not part of that test.
- [ ] **6. Link the rest in** (large), delete the Python command line and the old build steps, update the docs.

**Done when** `nix build` on the target PC gives one file and `bun-engine get qwen && bun-engine start qwen` answers with no second program.

## 3. Qwen4 with Strata, for coding

Strata is the second way since RustingStrata became the standard (`start qwen --engine strata`, [steps](strata.md#install-and-tune)). It has not run on this PC.

- [ ] `strata setup`, `strata run`, `strata tune`, then `bin/bun-engine measure qwen` (also behind a long prompt and 2 requests at once) and send
      back `runs/measure/qwen.md`. Two at once mainly shortens waiting: on a similar model and a 12 GB card others got little more total speed than
      one at a time with drafts (0.99-1.15x, [source](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)).
- [ ] `strata lookup build`, then `strata lookup replay` on your own sessions and `measure qwen --lookup /your/project`.
- [ ] Swapping on the real card: both models in the pool ([commands](pools.md#add-load-unload-and-swap-models-while-the-pool-runs)),
      `bin/bun-engine pool switch` in both directions and the same from `bin/bun-engine web`. Is the video memory free in time, and does the engine end with
      everything it started? Only tried with stand-ins and a tiny model.

Strata forks, on an RTX 3060 ([how](strata.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)):

- [ ] `strata tune --own`: are the fork kernels faster, and the answers the same?
- [ ] First run of `muse --glimmer15`: does 256K fit, how fast is it?

## 4. LuckySpec: expert pruning in Strata

**Goal:** faster coding and agent work, by loading fewer experts while Strata checks drafted tokens. Small changes in the output are accepted, so it is
**opt-in and off by default**.

**In RustingStrata it is built** (patch 07, `STRATA_COPRUNE=1`) and wrote 48 instead of 36 tok/s in one start on an RTX 2060 ([single tries](results.md#rtx-2060-tries)); how the answers change nobody has compared. What follows is only for Strata, where the
[tools to measure](../research_notes/luckyspec/README.md) are built and the engine is unchanged.

**Source:** [LuckySpec](https://arxiv.org/abs/2612.19204). Its authors report +5.9-12.3 % decode on Qwen4-35B-A3B in Strata with about 43 % fewer distinct experts per check,
and accuracy close to unpruned (HumanEval 89.0 against 90.2 %, GSM8K 96 against 97 %). They used a 24 GB L4, the Q4_K_M file and a distilled draft model. Here many
experts of UD-IQ3_XXS are computed on the CPU or uploaded, so the gain can be larger, smaller or none. For that case the paper has a variant that weighs whether
an expert is already in VRAM (CoPrune-Cost).

- [ ] **2. Baseline** with the tuned settings and our own build: `bench --runs 5 --json`, plus a fixed set of our own coding tasks. Note tok/s, accepted drafts and distinct experts per check.
- [ ] **3. Count first.** `analyze.py summary` on Strata's route dump, `analyze.py prune` on a llama.cpp trace with router weights (Strata writes none for checks).
      **Goal:** see how many distinct experts pruning could remove beyond Strata's own skip. Stop if it is few.
- [ ] **4. CoPrune as a switch,** off by default: per check window, skip the experts that matter least, before their weights are loaded. Kept as a patch against the pinned commit.
      It must first hand the router weights of a check to the host. The authors' Strata patch (for an L4) is the place to look.
- [ ] **5. Compare** on and off: speed, coding tasks, `benchmarks/run_quality_bench.py` if it can talk to the Strata server.
- [ ] **6. Optional:** the CoPrune-Cost variant, then the paper's guard (DriftGuard) if answers get worse.

**Keep it if** decode is at least 5 % faster on our own coding tasks and no task that passed before fails. Otherwise drop it and try
[LibraSpec](https://arxiv.org/abs/2608.08721).

**The authors' code** is public: [larryllr/LuckySpec](https://github.com/larryllr/LuckySpec). Not tried on our pin or our cards.

## 5. Coding LoRA (issue #2)

The [tools](lora.md) are built and tested with a tiny model. No training on the FABLE-5 traces, which are Claude outputs.

- [ ] Run the [steps](lora.md#the-ready-made-coding-adapter-issue-2) for the
      [DeepSeek-distilled adapter](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF) on the GPU:
      does `lora check` accept it with the real files, does it answer better, and how much of it survives the rounding into UD-IQ3_XXS?

## 6. Embeddings

Low priority; [issue #1](https://github.com/BenediktChlopik/bun-engine/issues/1) is closed as not planned. The FPGA route needs an AMD card
([Brainsmith](../research_notes/brainsmith/README.md)), so this is GPU or CPU work.

- [ ] `bin/bun-engine download embed`, then `bin/bun-engine embed` ([steps](extras.md#embeddings-for-search-in-your-own-files)) serves
      Qwen3-Embedding-0.6B. Tried with a small stand-in model only: run it with the real one.
- [ ] Search by meaning and a memory for the coding agent on top of it: an index of the project and a tool the agent can call beside `grep` ([why](extras.md#better-work-from-the-model-what-embeddings-bring-and-what-jepa-does-not)).
      First measure whether answers get better and how many tokens of reading it saves.

## 7. Speech

The [server](extras.md#speech-text-to-speech) for NeuTTS Mini 1 is built and tested with stand-ins ([issue #19](https://github.com/BenediktChlopik/bun-engine/issues/19)).
It has not run with the model.

- [ ] Accept the model's terms, read its licence, `speak setup`, `download neutts`, `bun-engine start speak` on the PC (NixOS): does German sound right?
- [ ] `speak measure`: time to the first audio, speed, memory. Then `bench` alone and during `speak measure --repeat 20`: what does it cost the chat model?

## 8. StepJEPA

**Question:** does StepJEPA (latent step-by-step reasoning with a JEPA transition loss, arXiv 2611.40377) beat chain-of-thought (CoT) on a dense 30B model?
Feasibility and effect only, no engine integration.

**So far:** a prototype on a small model of our own, with its own toy tasks. With [three seeds](../research_notes/stepjepa/README.md#three-seeds) StepJEPA
did no better than answering directly (28-30 % right at the trained depths), and chain-of-thought is far ahead (90-100 %). **These runs had a fault of ours;** repaired, one seed
reaches 100 / 80 / 42 % with 1 / 2 / 3 steps ([numbers](../research_notes/stepjepa/README.md#29-december-a-fault-found)). The JEPA loss helped in two of three seeds. No sign of an advantage. The paper's results come from models of 19M to 164M parameters.

- [ ] The repaired prototype with three seeds against its controls: `bin/bun-engine rusting tune --jepa` (hours, on the CPU; also the last step of `rusting tune`).
- [ ] What [issue #4](https://github.com/BenediktChlopik/bun-engine/issues/4) asked for: the comparison with MiniCPM5-1B as the base (`stepjepa.py compare --backbone openbmb/MiniCPM5-1B`,
      needs peft and a GPU). Never run, although the issue is closed as completed.
- [ ] Ask the authors for code and weights, check the licence.

**Only if** StepJEPA comes close to CoT at the trained depths, go on to Muse (`muse-q4k`, the ternary files answer worse):

- [ ] Baselines: CoT at a fixed token budget, and answering directly. Accuracy, tokens per answer, latency, tok/s.
- [ ] An adapter (under 1 % more parameters) on attention and FFN projections, base weights frozen, trained on a rented GPU. Learning rate, batch size and
      step count are fixed before. Stop if the validation loss does not fall.
- [ ] Evaluate on a test set never used for tuning (ProntoQA first, then a GSM8K subset), 3 seeds or confidence intervals, with the ablation. Results go to `reports/`.

**Promising only if** it matches CoT's accuracy with clearly fewer tokens, or beats it at the same budget, with confidence intervals.

**Risks:** the effect may vanish or reverse at 30B; without the authors' code, a fault of the prototype cannot be told apart from a fault of the idea;
Muse Q4_K is not checked on this kind of task.

## 9. Muse ternary hybrid on the RTX 3060

The file that leads (11.7 GB, `download muse`, `CARDS=0`, [steps](pools.md#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)). By llama.cpp's
estimate, with 11,900 MiB free it sits on the card whole up to a 196,608 context; at 256K 3 layers run from RAM, which is accepted (8 layers with
11,300 MiB free, as with a desktop on the card). At 16K it needs 11,125 MiB free to sit on the card whole.

- [ ] **First run:** check the free memory (`nvidia-smi --query-gpu=memory.free --format=csv`), `download muse`, `muse --ctx 16384 --dry-run`
      (expect 0 layers on the CPU), then `muse --ctx 16384` (or `bin/bun-engine start muse --llama --ctx 16384`, in the background). Are the answers usable?
- [ ] **Measure:** `bin/bun-engine measure muse`, then send back `runs/measure/muse.md`. It runs 16K to 256K, at 256K with and without
      [`--kv-host`](muse.md#--kv-host-the-big-part-of-the-kv-cache-in-ram) (every layer then stays on the card, but the CPU computes the full
      attention; the run that issue #5 asked for), and keeps three sample answers.
- [ ] **Compare with 3-bit and with drafting from files:** `download muse-fast` and `download muse-iq3` first, then `measure muse` also covers
      [`--fast`](muse.md#--fast-drafting-with-a-small-model), without the draft model, other `DFLASH_N`,
      [`--draft-alpha`](muse.md#--draft-alpha-draft-length-by-confidence) and IQ3_XXS with and without `--no-ngram`. Add `--lookup /your/project`
      for [drafts from files](muse.md#--lookup-drafts-from-files-and-earlier-requests).

## 10. Muse through Strata

**The question changed on 29 December 2026:** Muse's standard engine is now RustingStrata ([limits](rustingstrata.md#rusting-muse)), with llama.cpp behind `--llama`. Strata is worth it only if it beats both.
`strata setup --muse` and `muse --strata` are there ([docs](muse.md#muse-on-strata)); nothing of it has run on a card.

- The engine is ready-made (`strata-glimmer` 0.1.94, CUDA 12 and 13). By Strata's estimate a 12 GB card with 16 GB of RAM runs it, with part of the
  file in RAM.
- It reads the IQ3_XXS file of `download muse-fast` and Meta's Q4_K, **not the ternary files**. So the ternary hybrid stays on the other two.
- Drafting from files (`--lookup`) is llama.cpp's only.

- [ ] **Compare on the card:** `strata setup --muse`, then `measure muse`: "3-bit in Strata" beside llama.cpp's 3-bit rows, tok/s and the three
      answers. Then decide the path for the 3-bit file.

## 11. A 100B+ model on three cards

**Goal: a model with 100 billion parameters or more (DeepSeek, Qwen, GLM or Kimi) on the RTX 3060, the RTX 2060 and the GTX 1660 together, with a
window of at least 256K tokens and 2 connections at once** ([issue #13](https://github.com/BenediktChlopik/bun-engine/issues/13)). Nothing of it has been tried.

**Strata itself has little for this:** the pinned version runs no DeepSeek model. [Abyss](https://github.com/zephel01/Abyss) (MIT, descended from
Strata through Project Maya) is what to try first.

**Candidates, from the Abyss README (26 December 2026), not checked here:**

| Model | File | Built for (GPU / RAM) |
|---|---|---|
| Qwen3.5-122B-A10B, IQ3_XXS | 51.4 GB | 16 / 64 GB |
| DeepSeek V4 Flash 0731, IQ1_S | 61.7 GB | 16 / 64 GB |
| Qwen3.8-Flash-Next, IQ2_M (parameter count to check) | 67.5 GB | 12 / 32 GB |
| GLM-5.3-Flash, IQ2_XS (parameter count to check) | 94.1 GB | 32 / 96 GB |

No Kimi model is listed there.

**Known limits:**

- Every file is larger than the 40 GB of the three cards (24 GB) and the RAM (16 GB) together, so experts are read from the SSD: expect it to be slow.
- Two connections need a second KV cache and share the SSD.
- About 60 GB of the SSD are free: only the Qwen3.5-122B file would fit, with little to spare.
- The RTX 2060 and GTX 1660 are not named there as measured.

Steps:

- [ ] **Read first:** does Abyss build for sm_75 (RTX 2060, GTX 1660), split over three unlike cards (`--gpus`), reach 256K and serve 2 requests at once?
      Read in part on 26 December 2026 (its source at `4709591`, nothing built): ready-made binaries cover RTX 30-50, an RTX 20 compiles from source with
      CUDA 13; its tests are on an RTX 5090 and 3090. `--gpus` splits the layers and stays on one card where that is faster. Several requests at once exist only
      for Inkling 2 Mini with every expert in VRAM, so a second connection to the 122B would wait. Still open: the GTX 1660 (no tensor cores) and 256K.
- [ ] **Calculate:** video memory and RAM for 256K with 2 connections, per candidate (q4 KV cache).
- [ ] **Kimi:** find an engine and a file that fit, or drop it.
- [ ] **Space:** make room on the NVMe SSD; ask before downloading.
- [ ] **RTX 3060 alone:** start with Qwen3.5-122B and a short window: tok/s and whether the answers are usable.
- [ ] **All three cards:** 64K, 128K, 256K, with 1 and 2 connections. Keep a card only if it makes it faster.
- [ ] **Decide:** keep it in Abyss, port to our pinned Strata (large job), or drop it if it stays too slow on 16 GB of RAM.

<a id="pool-tuning"></a>
## 12. Pool tuning: `pool tune`

**Idea** (29 December 2026, nothing built): `rusting tune` finds the best settings for **one model alone on one PC**. A command `bin/bun-engine pool tune` would do that for the whole pool: all PCs and models of
`runs/pools.json`, working at the same time as in daily use.

**What is missing today** (read in the code, not measured):

- **One result for every card.** A pool gives each RustingStrata model the same `start-tuned.sh`, also if it was tuned on another card of that PC.
- **CPU threads can clash.** If the tuner chose `--threads`, the pool keeps that number, even where the model gets only a part of the cores.
- **Tuned alone, used together.** Two models on one PC share RAM, SSD and CPU; what is fastest alone need not be fastest then.
- **Another PC is tuned by hand** there, and the pool does not know whether it was.
- **The pool's own choices are never tuned:** how [`all`](two-pcs.md#rusting-three-pcs) weighs waiting against reading, how many chats a PC takes at once, one server on each PC or [one model across both](two-pcs.md#qwen4-as-one-model-on-two-pcs).

**What it could do, in this order:**

- [ ] **A result for each card:** `rusting tune` writes one file per card, and the pool takes the one that fits. `--threads` never goes above the model's own cores. Small, and useful without the rest.
- [ ] **`pool tune --dry-run`:** lists PCs, cards and models, what is tuned already, what is older than the patches, and how long the rest takes.
- [ ] **Each PC alone,** all PCs at the same time: `rusting tune --quick` through SSH, as `cluster` starts its other PC. The gaming PC only while nobody plays.
- [ ] **Together:** the same load on the whole pool (one long prompt, several short chats), then only what models take from each other: cores, prompt pieces, chats at once.
- [ ] **The pool's own choices:** `all` against a fixed order, one server on each PC against one model across both.
- [ ] **In the quiet hours:** in slices through [`night`](quiet-hours.md#the-night-shift-tuning-while-nobody-asks), so that nobody waits for it.

**What counts:** all tokens of all PCs by the clock (not [the speeds of single chats added up](results.md#chats-added-up)), and how long a short message waits while a long prompt is read. A setting stays only if one gets better and the other
does not get worse, beyond what two equal runs differ by. Settings that change the answers are only told, as in `rusting tune`.

**What it may bring:** no estimate yet. For one chat on one PC nothing beyond `rusting tune`; the gain, if any, is with several chats or several models. **First measure** `rusting load` on each PC and a day behind `all`
([what to research](#cluster-estimates), 2 to 4). *Not worth more than the first step if* the pool with today's settings is within about 10 % of the sum of its PCs.

<a id="cluster-estimates"></a>
## Free computing time in the cluster: estimates to research with

Written on 29 December 2026 as a basis for research: laptop (RTX 2060), server (GTX 1660), gaming PC (RTX 3060). **These are estimates.** Behind each figure stands what it rests on: *logged* (gredo11dev's PCs), *others* (measured
elsewhere), *calculated* from such figures, or *assumed*. What is logged is described under [the whole cluster](speed.md#free-cluster).

### The figures

| # | What | Estimate | Range | Rests on |
|---|---|---:|---:|---|
| 1 | free hours a day: laptop / server / gaming PC | 14 / 16 / 20 | 10-18 / 10-20 / 14-23 | one logged day each; the gaming PC is assumed (4 hours of games or desktop) |
| 2 | of these in pauses above 30 minutes | 9 / 14 / 19 | half to all | logged / logged / assumed |
| 3 | one chat writes, tok/s | 36 / 33 / 60 | 36-43 / 20-34 / 45-77 | logged; the server had 31 GiB, with 16 GB expect less; gaming PC: others, more RAM |
| 4 | a new prompt is read, tok/s | 416 / 154 / 900 | 275-605 / 146-366 / 650-1,050 | logged / logged / others, with more RAM or another file |
| 5 | several chats on one PC against one after the other | 1.15 times | 1.0-1.3 | others, RTX 3060. For 6 GB nobody has a figure; [the 129 tok/s of our log are not a total](results.md#chats-added-up) |
| 6 | of what all three PCs could write, one chat uses | 28 / 26 / 47 % | | calculated from 3: the PC it runs on |
| 7 | GTX 1660 while one chat writes: RAM / PCIe in use | 7 / 25 % of the time | 5-10 / 20-35 % | calculated: 1.8 and 2.7 GB/s of assumed 25 and 11. How long the card itself waits: no estimate, nobody has measured it |
| 8 | tasks for the quiet hours, 4,000 tokens read and 2,000 written, a day | 2,800 on three PCs | 1,500-3,500 | calculated from 2, 3 and 4: laptop 460, server 580, gaming PC 1,800 |
| 9 | waiting plus reading of the server's 34 requests that stood in line | 135 minutes | | logged |
| 10 | the same, if a request goes to the laptop where that is quicker, and the chat is read anew there | 53 minutes | 53-67 | calculated, 18 of 34 would go; assumes that the laptop is free |
| 11 | the same, if the chat comes along as a file | 31 minutes | 31-34 | calculated, cable or 30 MB/s of Wi-Fi |
| 12 | a chat of 77,600 tokens (the laptop's median) on another PC: read anew / as a file | 3 to 8 minutes / 4 seconds | | calculated: 415 MB in 4 bits, 110 MB/s, loading not counted |
| 13 | work for requests that the program broke off | a fifth of the working time | 15-24 % | logged on both PCs |

### What to research, by what it could bring

1. **Can a chat move to another PC as a file?** By 12 this is the largest single factor, 50 to 130 times quicker than reading. [`--shelf`](long-chats.md#chats-on-the-ssd) already writes the window and the state to the SSD. Open: does another card load
   them bit for bit, what about the gaming PC, whose window is in 8 bits instead of 4, how large are they really, and how does the pool know where a chat lies? *Not worth it if* loading takes longer than about 30 seconds, or if chats seldom move.
   Search for: KV cache migration, disaggregated prefill and decode, state transfer for linear attention.
2. **When does moving pay at all?** The median wait was only 40 seconds, the longest 15 minutes. The pool weighs waiting against reading [by itself](two-pcs.md#rusting-three-pcs); whether it weighs well has never been tried. *Settled by* a day with three PCs behind the name `all`.
3. **What do several chats write together on 6 GB?** Figure 5 decides whether `--users N` is worth anything there. *Settled by* `start qwen --users 4` and `rusting load` on the laptop: ten minutes, counted by the clock since 29 December. *Below 1.1 times:* a queue on every PC, and spread chats only over PCs.
4. **How long does the card wait while one chat writes?** Figure 7 leaves about two thirds of the time unexplained. *Settled by* `rusting load` (watts, "CPU work") on each PC. Only then is it clear whether more drafts, a faster way over PCIe or nothing helps.
5. **Is there work for the quiet hours?** 2,800 tasks a day are worth nothing without tasks. First list what may run unattended and be wrong now and then (summaries, tests, reviews). `later` uses one PC; spreading it over the pool is not built. *Not worth it below* about 500 tasks a day: the server alone does that.
6. **Does patch 39 bring back the fifth?** Since then a prompt is no longer read to the end for nobody, and what was read stays for the second try. *Settled by* a day's log: `bin/bun-engine logs --day`, the line "ended".
7. **How often is the gaming PC really free?** It has the largest share of figure 8, and it is assumed. *Settled by* a week of `start share`.

**Order:** 3 and 4 first, they take ten minutes on each PC and correct the table. Then 2, because it needs no new code. 1 and 5 only if 2 shows that chats really move or that PCs stand idle.

## Built, never run for real

On `main`, without a step above. None of this has run with the real files on a GPU.

- [ ] **Pictures with Qwen4 on RustingStrata** ([how](rustingstrata.md#rusting-vision)): does a real photo get a right answer on the GTX 1660, and how long does it take? Then: MTP drafts also in a chat
      with a picture. RustingStrata's [pull request 454](https://github.com/RustingStudio/RustingStrata/pull/454) does that behind a switch; 1.9.1 does not have it.
- [ ] **Muse on RustingStrata,** its standard engine ([how, and its limits](rustingstrata.md#rusting-muse)): does it answer, and how fast against `--llama`?
- [ ] **Muse image input:** `muse --mmproj FILE` is not tested.
- [ ] **Muse with several users:** `muse --users N` was checked with a tiny model and simulated boards only ([docs](muse.md#several-users)).
- [ ] **Muse with Meta's draft file:** `download muse-dflash`, then `muse --dflash`. Drafting with a plain DFlash file was fixed (`73db222`), but
      not checked with this one.
- [ ] **An adapter of our own:** `lora prepare` and `lora train` ([docs](lora.md)) were tried with a tiny model; no adapter has been trained.
      Never on the FABLE-5 traces.
- [ ] **Other ternary models:** `bin/bun-engine ternary` ([docs](ternary.md)) is not tested with a released model, the CUDA kernels or a real
      download.
- [ ] **Docker images** ([steps](install.md#docker-linux-host-only)): written, never built. They hold `third_party/tritfabric/host/`, the AitherZeal path, which
      needs more RAM than this PC has.
- [ ] **GPU backend of `third_party/tritfabric/host/`** (`BUN_ENGINE_CUDA=ON`, [docs](gpu-pool.md)): compiles and links since 27 December 2026
      (nvcc 13.0, sm_75, after three small fixes); never run on a card. AitherZeal only, too.

## From the issues

The issues up to #39 were closed on 27 and 28 December 2026, after their content was moved into these documents; #42 to #46 and #48 followed on 29 December. **Closed does not mean done:** the open steps are
listed here and in the sections named. Issues with nothing left to do are deleted from this table (#28, #32, #33, #42). Speed figures from the issues are estimates or were reported by others; none was measured by us.
Ask before downloading models.

| Issue | About | Now in | Still open |
|---|---|---|---|
| [#2](https://github.com/BenediktChlopik/bun-engine/issues/2) | ready-made coding LoRA for Qwen4 | [plan 5](#5-coding-lora-issue-2), [docs/lora.md](lora.md) | every step with the real adapter and a GPU |
| [#5](https://github.com/BenediktChlopik/bun-engine/issues/5) | Muse IQ3_XXS on NixOS and one RTX 3060 (gredo11dev) | [measurement](results.md#12-muse-glimmer-30b-on-an-rtx-3060-25-december), [other reports](results.md#5-other-reports), [plan 9](#9-muse-ternary-hybrid-on-the-rtx-3060), [docs/muse.md](muse.md) | a run on a 3060 or on NixOS after the fixes |
| [#11](https://github.com/BenediktChlopik/bun-engine/issues/11) | faster engines for an RTX 3060 | [forks for one RTX 3060](forks.md#worth-a-test-on-one-rtx-3060) | Betelgeuse not tried; `muse --glimmer15` never run |
| [#13](https://github.com/BenediktChlopik/bun-engine/issues/13) | a 100B+ model on three cards | [plan 11](#11-a-100b-model-on-three-cards) | everything; which cards it is for must be confirmed |
| [#16](https://github.com/BenediktChlopik/bun-engine/issues/16) | Qwen4 at 256K on a 6 GB card | [steps per card](install.md#each-card-alone-at-256k-tune-and-measure), [GTX 1660](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december), [RTX 2060](results.md#rtx-2060-measured) | a full window; the GTX 1660 with 16 GB |
| [#18](https://github.com/BenediktChlopik/bun-engine/issues/18) | ACE Music v1 Flash | below | everything; does not fit the target PC |
| [#19](https://github.com/BenediktChlopik/bun-engine/issues/19) | NeuTTS Mini 1, text to speech | [guide](extras.md#speech-text-to-speech), [plan 7](#7-speech) | a run with the model, NixOS, `speak measure` |
| [#21](https://github.com/BenediktChlopik/bun-engine/issues/21) | more tok/s on the GTX 1660 | [plan 1](#1-more-toks-on-the-gtx-1660) | reading new prompts; 16 GB of RAM |
| [#23](https://github.com/BenediktChlopik/bun-engine/issues/23) | Qwen4 measured on a GTX 1660 (gredo11dev) | [benchmarks 1.1](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) | a full 256K prompt |
| [#26](https://github.com/BenediktChlopik/bun-engine/issues/26) | Docker: zombies and `/run/user/0` (gredo11dev) | [Docker](install.md#docker-linux-host-only), [troubleshooting](install.md#troubleshooting) | `enable-linger` on Unraid; our images have no init of their own |
| [#27](https://github.com/BenediktChlopik/bun-engine/issues/27) | JEPA instead of or beside chain-of-thought between models (gredo11dev) | [plan 0](#0-knowledge-handoff-jepa-embeddings--a2a-for-robotics-and-vla), [plan 8](#8-stepjepa) | an idea for later, nothing built |
| [#30](https://github.com/BenediktChlopik/bun-engine/issues/30) | every row of `strata tune --own` on a GTX 1660 (gredo11dev) | [benchmarks 1.1](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) | llama.cpp on that PC, a run over hours (190K tokens came with #48) |
| [#31](https://github.com/BenediktChlopik/bun-engine/issues/31) | reading prompts: 153 against 366 tok/s (gredo11dev) | [the window on a 6 GB card](install.md#each-card-alone-at-256k-tune-and-measure), [benchmarks 1.1](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) | **not solved:** new long prompts are read at about 150 tok/s ([plan 1](#1-more-toks-on-the-gtx-1660)) |
| [#34](https://github.com/BenediktChlopik/bun-engine/issues/34) | `tune` takes hours (gredo11dev) | [tuning](strata.md#install-and-tune) | the model is still loaded again for every try ([plan 1](#1-more-toks-on-the-gtx-1660)) |
| [#39](https://github.com/BenediktChlopik/bun-engine/issues/39) | the whole `tune` table, the running server, reading with and without a cache (gredo11dev) | [benchmarks 1.1](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december), [`rusting tune`](rustingstrata.md) | a run over hours (the rest came with #48) |
| [#43](https://github.com/BenediktChlopik/bun-engine/issues/43) | Strata's count stands still while reading (gredo11dev) | [troubleshooting](install.md#troubleshooting) | reading itself is as slow as before on a GTX 1660 |
| [#45](https://github.com/BenediktChlopik/bun-engine/issues/45) | RustingStrata tuned and measured on an RTX 2060 (gredo11dev) | [benchmarks 1.1b](results.md#rtx-2060-measured) | tuned against one draft in the same window, without swap; patches 25 to 48 |
| [#46](https://github.com/BenediktChlopik/bun-engine/issues/46) | `Q4_HOST=0.0.0.0` answered 403 in the LAN (gredo11dev) | [RustingStrata](rustingstrata.md) | a try from a second PC |
| [#48](https://github.com/BenediktChlopik/bun-engine/issues/48) | every log of three PCs, 27 to 29 December (gredo11dev) | [a day of an agent on the GTX 1660](results.md#gtx-1660-server-day), [single tries on the RTX 2060](results.md#rtx-2060-measured), [what `strata run` sets since](strata.md#strata-chat-cache) | the new settings on a card; the same day on RustingStrata with 16 GB ([plan 1](#1-more-toks-on-the-gtx-1660)). On the NixOS PC the build stopped behind llama.cpp with `Could NOT find Threads`: not looked into |

**256K on a 6 GB card** (#16): Qwen4 UD-IQ3_XXS through the pinned Strata, each card on its own, 16 GB RAM. Estimates assuming enough RAM
(new chat / full window): GTX 1660 34-48 / 30-43 tok/s, code 42-60 / 37-54; RTX 2060 43-62 / 39-55, code 54-77 / 48-69. No fork for these
cards was found.

- [ ] Muse (#17) on llama.cpp: `muse --ctx 262144 --dry-run`; does it load within 16 GB of RAM? With and without `--kv-host`.

**Music: ACE Music v1 Flash** (#18), songs from a text description and optional lyrics. Nothing tried. From its
[model card](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash): up to 10 minutes of 48 kHz stereo; its own program `acemusic` (web page,
command line, HTTP API), on NVIDIA through vLLM, not Strata or llama.cpp; from 8 GB of video memory, about 13 GB of disk; code Apache-2.0,
weights under its own community licence.

- **It does not fit the target PC:** the GTX 1660 and RTX 2060 have 6 GB. On an RTX 3060 the INT8 variant would fit (download about 9.3 GB,
  3.1 GB more for the optional draft model). The card gives no speed for a 3060 and no RAM need.
- [ ] Only with a 12 GB card: read licence and install script, install a pinned release (do not pipe the installer into a shell), try
      `acemusic` with vLLM on NixOS, measure, add it to `bin/bun-engine` on 127.0.0.1. Only one model fits the card, so switch between music
      and chat.

## FPGA boards (optional)

- [ ] **Muse ternary on the boards:** today they take only Q4_K layers. The repacking from TQ1_0 to the boards' PTQ1_0 loses nothing
      (`tq1_repack.hpp`, `test_tq1_repack`: every weight equal, 3.7 % more bytes). Open: `dense_ffn.cpp`, the CPU's share and `muse.py` for this format.
- [ ] `bin/bun-engine cpu-speed`: how much the CPU can take over from the boards.
- [ ] One real board (`fpga pack`, `fpga tune`, `bench`), then several.
- [ ] How much the two `dual` servers slow each other (`bench --with`).

### More tok/s

| Upgrade | tok/s now -> possible | State |
|---|---|---|
| [New core](#new-fpga-core-the-whole-model-on-the-boards) | see below | in work |
| llama.cpp: all ten kernel fusions ([why](gpu-launches.md)) | 36-42 -> at best 39-53; slower than Strata | idea |

### Several users: what could be done

Total tok/s of all users, estimated ([report](<../reports/FPGA architectures for throughput and sharing.md>)).

| Qwen4, 4 boards | 1 user | 2 users | 4 users |
|---|---:|---:|---:|
| Strata `--parallel`, no boards | 55-79 | 56-81 | 66-100 |
| New core, prose | 45-57 | 61-80 | 83-119 |
| New core, code | 82-101 | 101-132 | 102-146 |
| New core + GPU experts, prose | 56-73 | 82-116 | 106-167 |
| New core + GPU experts, code | 112-146 | 135-191 | 130-205 |

| Muse, 2 / 3 / 4 boards | 1 user | 4 users | 8 users |
|---|---:|---:|---:|
| Today's bitstream, several slots | 5.5 / 7.2 / 8.5 | 16-17 / 19-21 / 21-24 | 17-19 / 20-23 / 23-27 |
| New engine, 8 tokens per pass | 7.7 / 9.5 / 10.8 | 20-23 / 23-26 / 25-29 | 27-34 / 30-37 / 31-40 |

- [ ] **Four user slots in the new core**, designed in from the start. More users add little; 4 boards alone hold about 6 at 16K.
  [Design](new-fpga-core.md#several-users); the linear attention takes several users (simulated), the rest comes with the sequencer.

### Other ideas for the boards

| Idea ([report](<../reports/FPGA uses in the inference engine.md>)) | Gain |
|---|---|
| Boards check drafts of repeated text | not estimated with GPUs; without: 20.87 -> 30.35 on repetitive text (measured by others) |
| Sparse-attention search on 4 boards (256K) | at most about +5 % |
| DFlash2 draft model on 4 boards | at most about +8 %, likely none |
| Read long prompts with the boards | answers no faster; reading 0.8-1.5x |
| Paused chats or n-gram table in board memory | only room (about 13 GiB of RAM) |
| Embeddings, vision, speech on a spare board | nothing for the chat |

Not worth it: passing layers from board to board, different roles per board, 16 tokens per pass, a better experts-only bitstream (+9-17 %,
[why](bitstream-decision.md)), output layer, KV offload, sampling, router prediction.

### New FPGA core: the whole model on the boards

Today the boards read 0.22 of the 2.3 GB of weights per token. The new core computes everything on the boards and checks 8 guessed tokens per pass
over the weights, because DDR4 is the limit. The RTX 2060 guesses (DFlash2). It reads UD-IQ3_XXS as it is in the file.

| Estimate (tok/s), 16K window | Prose | Code | Math |
|---|---:|---:|---:|
| 4 boards, GPU only guesses | 45-57 | 82-101 | 121-150 |
| the same, non-expert weights at 4 bits (slightly weaker) | 54-69 | 93-117 | 138-173 |
| **4 boards + both GPUs compute hot experts** † | 56-73 | 112-146 | 166-217 |
| 3 boards, the same † | 46-60 | 93-121 | 138-179 |
| 2 boards, the same † | 35-44 | 71-90 | 105-134 |

- **Against Strata alone** (55-79 prose, 69-98 code) it pays off only with 3-4 boards, and only for code and math.
- **Simulated, not measured:** 4 boards need 17.6 ms for experts and 13.6 ms for the rest per 8 tokens at 200 MHz.
- **†** The GPU program does not exist. 4 boards hold the model at 128K, not 256K.

<details>
<summary>Where the time goes and what changes it</summary>

One step of 8 tokens, ms (`benchmarks/estimate_newcore.py`):

| Setup | Experts | Other weights | Output | Guessing | Rest | Total |
|---|---:|---:|---:|---:|---:|---:|
| 4 boards | 17.5 | 12.7 | 3.0 | 4.1 | 2.5 | 39.6 |
| 3 boards | 23.4 | 16.9 | 3.9 | 4.1 | 3.0 | 51.3 |
| 4 boards + GPUs † | 7.9 | 12.7 | 1.4 | 4.1 | 2.5 | 28.4 |
| 3 boards + GPUs † | 8.7 | 16.9 | 1.5 | 4.1 | 3.0 | 34.3 |

Code, 4 boards, middle assumptions (94 tok/s):

| Change | tok/s |
|---|---:|
| GPUs also compute hot experts † | 132 |
| Non-expert weights at 4 bits | 108 |
| Guessing in 2 ms | 99 |
| 256K window | 90 |
| Board exchange 10 us slower | 89 |
| Only 60 % of the DDR4 speed | 62 |

</details>

The [speed model and design](new-fpga-core.md) exist and most blocks are simulated. Open steps (the numbers are referred to elsewhere):

- [ ] **0. Compare first:** `bin/bun-engine strata run`, then `bin/bun-engine bench`. If that is already fast enough, stop here
  ([how](fpga.md#before-the-new-fpga-core-three-measurements)).
- [ ] **2. Probe bitstream** for one board: 8 tokens per pass over the weights. **Goal:** at least 30 GB/s with IQ3_XXS. Built and simulated (all formats bit-exact, 37 GB/s
  at 200 MHz); left: a Quartus build and a board.
- [ ] **3. Board-to-board exchange** without the CPU in between. **Goal:** below 10 us. The test works with today's bitstream and two boards:
  `build-linux/nc_probe --p2p`.
- [ ] **4. The missing blocks** in simulation, each checked against a reference:
  - [ ] sparse attention, sequencer with its compiler and the weight packer, second PCIe window in the shell
- [ ] **5. GPU program for the most used experts**, a kernel that stays on the GPU. **Gain (estimate):** code 82-101 → 112-146 tok/s with 4 boards.
- [ ] **6. One whole layer** in simulation, same numbers as the reference.
- [ ] **7. All 40 layers** on one board, then 2 to 4 boards.
- [ ] **8. Quality:** weights outside the experts at 4 bits instead of 6 and 8. **Gain (estimate):** code 82-101 → 93-117 tok/s; loss unknown.
  `bin/bun-engine trunk4` makes that model file; how much weaker it answers needs your GPUs.

Go on after 2 and 3 only if both goals are met. They need Quartus Prime Pro (paid) and a real board.

All 100 work packages: [docs/agent-tasks.md](agent-tasks.md).

That file tracks no status. A check against the code on 26 December 2026 found these still open (not every package was checked):

- [ ] Every **[HW]** and **[Q]** package: nothing in this fork was measured on a card or board, and the new core has had no Quartus run.
- [ ] 001: run the commands of [docs/benchmarking.md](benchmarking.md) on the PC; none has been run.
- [ ] 018: record router traces on the real model and see what `benchmarks/expert_groups.py` saves ([how](bantam.md#router-traces-and-the-cache-simulator)).
- [ ] 036 and 096: `tune` with `--miss-share`, and the stop on a hot or failing board, on a real board.
- [ ] 045-051: no fusion kernel in `patches/`.
