# Plan

Roadmap and background. All tok/s are estimates unless marked as measured. Using the engine: [README](README.md), [INSTALLATION.md](INSTALLATION.md).

**Target PC: NixOS, Ryzen 7 5800X, 24 GB RAM, one RTX 3060 12 GB** ([issue #5](https://github.com/BenediktChlopik/bun-engine/issues/5)). `dual` needs more RAM. Estimates for other cards or CPUs do not carry over.

**Main models first** ([ADR 0008](docs/decisions/0008-three-bit-first.md)): work on Qwen4 as UD-IQ3_XXS and Muse (now the ternary hybrid) comes before AitherZeal.

- [ ] **Muse ternary hybrid:** run it on the GPUs (`download muse`, `CARDS=0`), then `bench`.
- [ ] **Muse ternary on the boards:** today they take only Q4_K layers. Open: repack TQ1_0 to PTQ1_0 at upload (not verified).
- [ ] **Muse on one RTX 3060:** `download muse-fast`, then `bench` with `--fast`, without the draft model, and with other `DFLASH_N`; also
      `muse-iq3` with and without `--no-ngram`. Built: a faster 3-bit kernel, drafting from repeated text and `--fast`
      ([details](docs/muse.md#one-rtx-3060-alone)); never run on a card.
- [ ] **`--kv-host` at 256K:** `bench --fill 30000` with and without it ([details](docs/muse.md#--kv-host-the-big-part-of-the-kv-cache-in-ram)).
- [ ] **Muse at 256K and NixOS (issue #5, open):** by llama.cpp's estimate all layers fit a free 3060
      ([table](docs/muse.md#one-rtx-3060-and-iq3_xxs-what-fits)). Waiting for a run on the NixOS PC.

## Priority 1: LuckySpec expert pruning in Strata

**State: the tools to measure are built and tested without a GPU. Nothing measured, no engine change.** This comes before everything else in this plan.
[Notes and how to measure](research_notes/luckyspec/README.md)

**Goal:** faster coding and agent work on the RTX cards, by loading fewer experts while Strata checks drafted tokens. Small changes in the output are accepted,
so it is **opt-in and off by default**.

**Source:** [LuckySpec](https://arxiv.org/abs/2612.19204). Its authors report +5.9-12.3 % decode on Qwen4-35B-A3B in Strata with about 43 % fewer distinct experts per check,
and accuracy close to unpruned (HumanEval 89.0 against 90.2 %, GSM8K 96 against 97 %).

**Not the same as here:** they used a 24 GB L4, the Q4_K_M file and a distilled draft model. Here it is 6 GB cards and UD-IQ3_XXS, where many experts are computed on the CPU
or uploaded. The gain can be larger, smaller or none. For that case the paper has a variant that weighs whether an expert is already in VRAM (CoPrune-Cost).

**Steps**

- [x] **Look first:** where Strata routes, what it already skips (`STRATA_ROUTE_TAIL_SKIP`, not active with a helper card) and what it can already log.
- [x] **Tools:** `hardware/collect.sh`, `profiler/analyze.py` (experts per check with and without pruning), event schema; `tests/bantam/luckyspec_check.py`.
- [ ] **1. Build Strata from source.** `strata setup` installs a ready-made engine; the source of the pinned commit is in `runs/strata/src/engine`. **Goal:** an unchanged build of our own, as fast as the ready-made one.
- [ ] **2. Baseline.** `strata tune`, then `bench --runs 5 --json`, plus a fixed set of our own coding tasks. Note tok/s, accepted drafts and distinct experts per check.
      `strata tune` already tries `STRATA_SPEC_COST` (draft length follows cost), so measure with the tuned setting.
- [ ] **3. Count first.** `analyze.py summary` on Strata's route dump, `analyze.py prune` on a llama.cpp trace with router weights (Strata writes none for checks).
      **Goal:** see how many distinct experts pruning could remove beyond Strata's own skip. Stop if it is few.
- [ ] **4. CoPrune as a switch,** off by default: per check window, skip the experts that matter least, before their weights are loaded. Kept as a patch against the pinned commit.
      It must first hand the router weights of a check to the host. The authors' Strata patch (for an L4) is the place to look.
- [ ] **5. Compare** on and off: speed, coding tasks, `benchmarks/run_quality_bench.py` if it can talk to the Strata server.
- [ ] **6. Optional:** the CoPrune-Cost variant, then the paper's guard (DriftGuard) if answers get worse.

**Keep it if** decode is at least 5 % faster on our own coding tasks and no task that passed before fails. Otherwise drop it and try
[LibraSpec](https://arxiv.org/abs/2608.08721). [AgSpec](https://arxiv.org/abs/2610.01108)-style lookup is built ([docs/lookup.md](docs/lookup.md)).
For Muse, both LibraSpec (`--draft-alpha`) and the lookup (`--lookup`) are built and wait to be measured on a card: `bench` with and without
([docs/muse.md](docs/muse.md#--draft-alpha-draft-length-by-confidence)).

**The authors' code** is public: [larryllr/LuckySpec](https://github.com/larryllr/LuckySpec). Not tried on our pin or our cards.

## Embeddings and a coding LoRA (issues #1 and #2)

- [x] **Embeddings with [Brainsmith](research_notes/brainsmith/README.md):** it builds for AMD FPGAs only, so the Arria 10 boards cannot be targets. Its BERT
      example was run up to the resource estimates. For embeddings on this PC, use the GPU or CPU.
- [x] **[Coding LoRA](research_notes/fable5_lora/README.md), phase 1:** llama.cpp can switch an adapter on and off today (tested on a tiny model), Strata has no general
      adapter loader. No training on the FABLE-5 traces, which are Claude outputs.
- [ ] **Embeddings, next (issue #1, open):** serve a small embedding model with `llama-server --embeddings` on the CPU or a GPU. The FPGA route needs an AMD card.
- [x] **[Coding LoRA tools](docs/lora.md):** data check and split, training (PEFT/TRL), conversion, on/off in llama.cpp, a merged copy of the model for Strata,
      comparison with and without. Run on the CPU with a tiny random model; not on a GPU or real Qwen4.
- [x] **Coding LoRA, the ready-made adapter's format (issue #2):** `lora convert` reads the published `.safetensors` file, and `lora fit` and
      `merge` join weights that llama.cpp holds in pairs. Tested with a tiny model and a made-up adapter in that format, not with the real file.
- [ ] **Coding LoRA, next (issue #2, open):** run the [steps](docs/lora.md#the-ready-made-coding-adapter-issue-2) for the
      [DeepSeek-distilled adapter](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF) on the GPU:
      does `lora check` accept it with the real files, does it answer better, and how much of it survives the rounding into UD-IQ3_XXS?

## TODO: more tok/s

All gains are estimates; nothing has run on a real GPU or board. They do not simply add up.

| Upgrade | tok/s now -> possible | State |
|---|---|---|
| Strata instead of llama.cpp | 37-47 -> 55-79, code 41-47 -> 69-98 | built, needs your PC |
| Strata speed switches (`strata tune`) | not estimated | built, needs your PC |
| Muse on one RTX 3060: 3-bit file, faster kernel, drafts from repeated text ([details](docs/muse.md#one-rtx-3060-alone)) | 21 -> about 25, rewriting code 146-202 (measured by others, older llama.cpp) | built, needs your PC |
| Drafts from project files and earlier requests (`strata lookup`, [measured](docs/lookup.md#what-it-saves)) | 1-6 % fewer steps on code edits and new files; time not measured | built, needs your PC |
| Board as second server (`dual --strata`) | +15-21 for a second request, 0 for the first | built, needs your PC |
| Its work divided for your CPU (`board pack`, `board tune`), CPU 0.5-0.6 x an i7-5820K | 11-13 -> 13-15 | built, simulated |
| n-gram table: loaded completely, 16 disk reads at once instead of in a row | 2-5 % if RAM is short (measured: 1.36 -> 0.16 ms per token) | built |
| CPU's weights in 2 MB pages | 2 % (measured without a board) | built |
| [New core](#new-fpga-core-the-whole-model-on-the-boards) | see below | in work |
| CPU share for Muse, 1 / 2 / 4 boards | 3.2-3.6 -> 4.9-5.0 / 5.5-5.6 -> 6.7-6.8 / 8.4-8.5 -> 9.1-9.3 | built, simulated |
| Muse for [several users](docs/muse.md#several-users), 2-4 boards, total of 4 | 5.5-8.5 -> 16-24 | built, simulated |
| More of `down` on the CPU (UD-IQ3), 3 / 4 boards | 26-29 -> 29-33 / 25-27 -> 30-33 (CPU at 30 GB/s) | built, simulated |
| llama.cpp: all ten kernel fusions ([why](docs/gpu-launches.md)) | 36-42 -> at best 39-53; slower than Strata | idea |

**Measure first**

- [ ] GPUs alone: `strata run`, `strata tune`, `bench --runs 3 --json`, `bench --fill 200000`.
- [ ] `strata lookup build`, then `strata lookup replay` on your own sessions; on the GPUs compare `strata run` with and without `--lookup`.
- [ ] `scripts/bantam.sh cpu-speed`: how much the CPU can take over from the boards.
- [ ] One real board (`board pack`, `board tune`, `bench`), then several.
- [ ] DFlash2 acceptance and tok/s; how much the two `dual` servers slow each other (`bench --with`).

### Several users: what could be done

Total tok/s of all users, estimated ([report](<reports/FPGA architectures for throughput and sharing.md>)).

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

- [x] **Muse with several slots:** `muse --users N`, `serve --muse --users N`, no new bitstream. Three users at once answer as alone (simulated boards).
- [ ] **Measure Strata `--parallel 2`** ([two commands](INSTALLATION.md#7a-nvidia-gpus-with-strata-recommended-for-gpus), needs your PC). It mainly shortens
  waiting. On a similar model and a 12 GB card others got little more total speed than one at a time with drafts (0.99-1.15x,
  [source](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)).
- [ ] **Four user slots in the new core**, designed in from the start. More users add little; 4 boards alone hold about 6 at 16K.
  [Design](fpga/rtl/nc/README.md#several-users); the linear attention takes several users (simulated), the rest comes with the sequencer.

### Other ideas for the boards

| Idea ([report](<reports/FPGA uses in the inference engine.md>)) | Gain |
|---|---|
| Boards check drafts of repeated text | not estimated with GPUs; without: 20.87 -> 30.35 on repetitive text (measured by others) |
| Sparse-attention search on 4 boards (256K) | at most about +5 % |
| DFlash2 draft model on 4 boards | at most about +8 %, likely none |
| Read long prompts with the boards | answers no faster; reading 0.8-1.5x |
| Paused chats or n-gram table in board memory | only room (about 13 GiB of RAM) |
| Embeddings, vision, speech on a spare board | nothing for the chat |

Not worth it: passing layers from board to board, different roles per board, 16 tokens per pass, a better experts-only bitstream (+9-17 %,
[why](docs/bitstream-decision.md)), output layer, KV offload, sampling, router prediction.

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

One step of 8 tokens, ms (`scripts/estimate_newcore.py`):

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

- [ ] **0. Compare first:** `scripts/bantam.sh strata run`, then `scripts/bantam.sh bench`. If that is already fast enough, stop here
  ([how](INSTALLATION.md#before-the-new-fpga-core-three-measurements)).
- [x] **1. Speed model and design:** `python3 scripts/estimate_newcore.py`, [design](fpga/rtl/nc/README.md).
- [ ] **2. Probe bitstream** for one board: 8 tokens per pass over the weights. **Goal:** at least 30 GB/s with IQ3_XXS. Built and simulated (all formats bit-exact, 37 GB/s
  at 200 MHz); still needs a Quartus build and a board.
- [ ] **3. Board-to-board exchange** without the CPU in between. **Goal:** below 10 us. The test works with today's bitstream and two boards:
  `build-linux/nc_probe --p2p`.
- [ ] **4. Building blocks** in simulation, each checked against a reference:
  - [x] matrix unit, board-to-board exchange, hyper-connections with norms, activation functions, 8-bit quantizer
  - [x] all weight formats of UD-IQ3_XXS, twice the weights per cycle for experts
  - [x] router and experts: a complete expert layer
  - [x] linear attention next to the matrix unit, on the same DDR4; weights read ahead (**gain, simulated:** about 6 ms of 40 per step against one
    thing after the other)
  - [x] GPUs as helpers: the boards' side
  - [x] output: the best 64 tokens of every position
  - [ ] sparse attention, sequencer with its compiler, second PCIe window in the shell
  - [ ] in the linear attention: convolution, norm of q and k, gated output norm (missing from the list before)
- [ ] **5. GPU program for the most used experts**, a kernel that stays on the GPU. **Gain (estimate):** code 82-101 → 112-146 tok/s with 4 boards.
- [ ] **6. One whole layer** in simulation, same numbers as the reference.
- [ ] **7. All 40 layers** on one board, then 2 to 4 boards.
- [ ] **8. Quality:** weights outside the experts at 4 bits instead of 6 and 8. **Gain (estimate):** code 82-101 → 93-117 tok/s; loss unknown.
  `scripts/bantam.sh trunk4` makes that model file (tried on a random-weight model); how much weaker it answers needs your GPUs.

Go on after 2 and 3 only if both goals are met. They need Quartus Prime Pro (paid) and a real board.

All 100 work packages: [docs/agent-tasks.md](docs/agent-tasks.md).

## Speed details

**llama.cpp** (needed for boards in the same chat). New chat / window nearly full.

| GPU | No FPGA | With FPGA |
|---|---:|---:|
| **2060 + 1660, newer engine, `--mtp`** | **37-47** / 30-38 | 45-57 / 35-45 † |
| ↳ writing code | **41-47** / 34-38 | 50-57 / 39-45 † |
| 2060 + 1660, newer engine | 35-39 / 28-31 | - |
| 2060 + 1660, Bantam's engine, `--mtp` | 35-41 / 29-34 | 39-46 / 31-38 |
| ↳ writing code | 39-41 / 32-34 | 43-46 / 35-38 |
| RTX 2060 or 1660 SUPER | 24-25 / 20-21 | 1: 24-27 / 20-23, 3: 26-29 / 22-24 |
| RTX 3060 12 GB alone | not estimated (Strata: 54-77, [README](README.md#-speed)) | not estimated |
| GTX 1660 | 21-22 / 18-19 | 1: 22-24 / 19-21, 3: 23-25 / 20-22 |

**AitherZeal** (ternary, weaker answers, made for the FPGAs)

| GPU | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / 1660 SUPER | 30-34 / 24-27 | 29-33 / 24-27 | 30-34 / 24-28 |
| RTX 3060 12 GB alone | not estimated | not estimated | not estimated |
| GTX 1660 | 26-30 / 22-25 | 25-28 / 21-24 | 26-29 / 22-24 |
| None, the whole CPU helps (i7-5820K to 1.3 x as fast) | 21-25 | 24-28 | 27-30 |

One board is as fast as two with a GPU, because the CPU computes four of the eight experts meanwhile. Without a GPU, 2 and 3 boards are slower than stated here before
([why](docs/multicard.md#speed-estimate)).

<details>
<summary>Measured by others</summary>

| One card | Model | Window | tok/s |
|---|---|---|---:|
| GTX 1660 SUPER, ik_llama.cpp, 92 % of misses on CPU | UD-IQ4_XS | short | 41.8 |
| the same, all misses uploaded | UD-IQ4_XS | short | 29.2 |
| GTX 1060 6 GB, patched llama.cpp, DFlash2 | not stated | 256K, short chat | 35-38 |
| 6 GB card, Bantam | UD-IQ2_XXS | 256K, 213K filled | 24.6 |
| 6 GB card, Bantam | UD-IQ2_M | 256K, 213K filled | 21.9 |
| GTX 1660 SUPER, Bantam | UD-IQ3_XXS | 16K | 27-30 |
| i7-5820K + 1 FPGA, no GPU | AitherZeal | 128K | 20.4 |

Sources: [qwen4-turing-lab](https://github.com/luisfelrib/qwen4-turing-lab), [qwen4-6gb](https://github.com/cloudwithax/qwen4-6gb),
[Bantam lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md), [TritFabric reports](reports/).
How the llama.cpp estimates are calculated: `scripts/estimate_tps.py`.

</details>

## Tests

With random-weight models of the real shape, simulated boards and CPU processes as GPUs, the output matches plain llama.cpp or the original engine
(all tokens, or up to a near tie). Strata compiles for these cards but has not run.
**Not tested:** CUDA, real boards, accepted `--mtp` guesses, a real network.

```bash
for t in tune users bench spec_matrix cache_sim dual strata lookup board luckyspec muse_plan lora stepjepa; do python3 tests/bantam/${t}_check.py; done   # no model, GPU or board
python3 tests/bantam/muse_draft_check.py --bin /path/llama.cpp/build/bin --work /tmp/muse-draft   # muse --draft-alpha and --lookup, tiny models (build-fast engine, numpy)
python3 tests/bantam/iq3_kernel_check.py   # the faster IQ3 kernel against llama.cpp's own (needs the llama.cpp sources of build-fast)
python3 tests/bantam/lora_check.py --llama /path/llama.cpp   # the whole LoRA chain with a tiny model: needs a built llama.cpp, torch, transformers, peft, trl
```


## StepJEPA-Experiment auf Muse Glimmer 1.5 30B (Plan)

Ziel: Prüfen, ob StepJEPA (latentes Schrittdenken mit JEPA-Übergangsverlust, arXiv 2611.40377) auf einem dichten 30B-Modell gegenüber Chain-of-Thought (CoT) einen messbaren Vorteil bringt. Zunächst nur Machbarkeit und Effekt, keine Engine-Integration.

**Ausgangslage**
- Die Paper-Belege stammen aus Modellen mit 19M bis 164M Parametern (Hauptbefund ProntoQA). Für 30B gibt es keine Belege.
- Basis: Muse Glimmer 1.5 30B, dicht. Datei: `muse-q4k` (die ternären Varianten sind laut dieser Datei schlechter).
- Offen: Code und Gewichte der Autoren. Das Paper ist gelesen; eine eigene Umsetzung nach dem Paper liegt in [research_notes/stepjepa](research_notes/stepjepa/README.md).

**Hypothesen**
- H1: Ein StepJEPA-Adapter (<1 % zusätzliche Parameter) auf Muse Q4_K erreicht bei einer Reasoning-Aufgabe mindestens die Genauigkeit des CoT-Baselines bei gleichem Token-Budget, oder liegt knapp darunter mit deutlich weniger generierten Tokens.
- H0: Kein Unterschied oder schlechter.

**Schritte**
0. **Paper lesen und Lücken klären:** Volltext, Architektur des Adapters, Loss, Halte-Kriterium, Decoder. Autoren nach Code oder Gewichten fragen, Lizenz prüfen. Ergebnis: Dokument mit Hyperparametern und offenen Punkten.
1. **Aufgabe festlegen:** Start mit ProntoQA (wie im Paper). Zweite Aufgabe (z. B. GSM8K-Teilmenge) nur für Generalisierung. Trainings-, Validierungs- und Testdaten strikt trennen, Testdaten nie zum Tuning.
2. **Baselines messen (ohne StepJEPA):** Muse Q4_K mit CoT bei festem Token-Budget, Muse Q4_K ohne CoT. Messgrößen: Genauigkeit, mittlere generierte Tokens, Latenz, tok/s auf der Zielhardware.
3. **Adapter-Prototyp:** Adapter auf Attention- und FFN-Projektionen, Basisgewichte eingefroren. Ein latenter Block pro logischem Schritt, Übergangsprädiktor im Repräsentationsraum, JEPA-Verlust gegen die Zielrepräsentation. Vorab am kleinen Modell (ca. 160M, falls verfügbar) prüfen, ob er überhaupt lernt. Unit-Tests für Shapes und Verlustabnahme auf Toy-Daten.
4. **Training auf Muse:** gemietete GPU (Q4_K passt nicht auf 6-GB-Karten). Lernrate, Batchgröße und Schrittzahl vorab festlegen, nicht nach Ergebnis anpassen. Validierungsverlust mitloggen; fällt er nicht, Experiment abbrechen (gleiche Regel wie in `docs/lora.md`).
5. **Evaluation:** Testset-Genauigkeit StepJEPA vs. CoT vs. direkt bei gleicher Token-Grenze. Mindestens 3 Seeds oder Konfidenzintervalle. Ablation ohne JEPA-Verlust, um dessen Beitrag zu zeigen.
6. **Entscheidung:** Vorab festlegen. StepJEPA gilt als vielversprechend nur, wenn es CoT bei gleicher Genauigkeit mit deutlich weniger Tokens erreicht oder bei gleichem Budget besser ist, jeweils mit Konfidenzintervall. Ergebnisse in `reports/` ablegen.

**Messgrößen:** Genauigkeit im Testset (Kern), mittlere Tokens pro Antwort, Latenz und tok/s, Validierungsverlust (Abbruchkriterium), Adapter-Parameterzahl (prüft die <1 %-Angabe).

**Risiken**
- Paper-Zahlen gelten für sehr kleine Modelle; der Effekt kann bei 30B verschwinden oder sich umkehren.
- Ohne Code der Autoren ist der Prototyp ein Neubau; Fehler im Prototyp sind dann nicht vom Ansatz zu trennen.
- Die Qualität von Muse Q4_K für diese Aufgabenart ist nicht geprüft.
- Engine-Integration ist ein eigener, späterer Schritt.

**Stand (26.12.2026):** Prototyp mit Tests (kleines Modell, eigene Toy-Aufgaben, nicht auf Muse). Erster Vergleichslauf (1 Seed, 3000 Schritte, [Zahlen](research_notes/stepjepa/README.md#first-run)): auf der Rechenketten-Aufgabe liegt StepJEPA auf dem Niveau des direkten Antwortens, CoT löst die trainierten Tiefen weitgehend; die ProntoQA-ähnliche Aufgabe hat in dieser Schrittzahl keine der beiden Methoden gelernt. Bisher kein Hinweis auf einen Vorteil.

**Nächster Schritt:** längere Läufe auf dem kleinen Modell (besser auf einer GPU), 3 Seeds, mit der Ablation ohne JEPA-Verlust. Schritt 3 (Muse) erst, wenn StepJEPA dort in den trainierten Tiefen an CoT herankommt.
