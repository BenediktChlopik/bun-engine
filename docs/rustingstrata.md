# RustingStrata, the standard engine

**The standard engine since 29 December 2026** for `start qwen`, `start muse`, `start share` and the [pool](pools.md#pool-engines).
[RustingStrata](https://github.com/RustingStudio/RustingStrata) 1.9.3 (by Vasyl Trefilov, [its own licence](../patches/rustingstrata/LICENSE-RustingStrata)) is
written in Rust and takes the same model files. On a tester's GTX 1660 (31 GiB of RAM) version 1.9.0 wrote about as fast as Strata with a third of the RAM. **With our patches 01 to 24 it ran on their RTX 2060;
on a GTX 1660, and with patches 25 to 65, it has not run yet.** Those runs were with 1.9.1 and 1.9.0: 1.9.3 has not run on a card, and its speed is not measured. [What each patch does](../RUSTING_PATCHES.md) · [what is set by itself](#set-by-itself)

<a id="set-by-itself"></a>**What `start qwen` sets by itself** (`--dry-run` shows it, your own options win, `--plain` leaves our switches out):

| | GTX 1660, 16 GB RAM | RTX 2060, 16 GB RAM | RTX 3060, 24 GB RAM |
|---|---|---|---|
| Window of 256K | in RAM, 4 bits | in RAM, 4 bits | on the card, 8 bits |
| Tokens of a prompt read at once, up to | 2,048 | 4,096 | 4,096 |
| Drafts | 1 (MTP) | 1 (MTP) | 1 (MTP) |
| While a prompt is read | the CPU helps | the CPU helps | the CPU helps |
| Chats put aside | 2 GB of RAM at most | 2 GB at most | 2 GB at most |
| Always | earlier thinking is not read again, a program that hangs up leaves the queue, going in circles is counted | the same | the same |

| In this section | |
|---|---|
| Use | [boards](#rusting-boards) · [loops](#rusting-loops) · [Muse](#rusting-muse) · [pictures](#rusting-vision) · [J-Lens](#rusting-jlens) · [add-ons](#rusting-addons) · [DFlash2](rusting-research.md#rusting-dflash) · [abliterated file](two-pcs.md#abliterated) |
| Several cards or PCs | [two cards](#rusting-two-cards) · [three cards](#rusting-three-cards) · [two PCs, one address](two-pcs.md#rusting-two-pcs) · [three PCs](two-pcs.md#rusting-three-pcs) · [one model on two PCs](two-pcs.md#qwen4-as-one-model-on-two-pcs) |
| Long chats | [preserved thinking](long-chats.md#preserved-thinking) · [thinking that leaves](long-chats.md#dropped-thinking) · [on the SSD](long-chats.md#chats-on-the-ssd) · [without an end](long-chats.md#chats-without-an-end) · [replies](long-chats.md#replies-that-go-in-circles) and [agents](long-chats.md#agents-in-circles) in circles · [hang-ups](long-chats.md#a-program-hangs-up) |
| Background | [our patches on 6 GB](#rusting-patches) · [three cards researched](rusting-research.md#all-three-cards-best-settings-several-users-window) · [several users](rusting-research.md#several-users-at-once-and-faster-prompts-the-switches) · [bottlenecks](speed.md#bottlenecks) |

| Engine, UD-IQ3_XXS, 256K window | writes, tok/s | reads, tok/s | prompt | RAM |
|---|---:|---:|---|---:|
| **RTX 2060:** RustingStrata 1.9.1, patches 01-24, tuned | 36.0, 30.8 behind the prompt | 275, **416** | short, 22.5K tokens new | 15.4 GB in the PC |
| **GTX 1660:** RustingStrata 1.9.0 | 31.4-32.0 | 343-366 | 22.5K tokens; new to the engine? [Not certain any more](https://github.com/BenediktChlopik/bun-engine/issues/39) | 7.7 GiB |
| Strata, our build (`--own`), tuned | 28.3 | **154** | 16K tokens, all new | |
| the same, a chat that goes on | 33.1-34.5 | only the new part is read | up to 168K tokens | |
| Strata, ready-made | 32.1 | 133 | the short prompt of `tune` | 22 GiB |

If the figure for RustingStrata 1.9.0 holds, it reads new prompts on the GTX 1660 more than twice as fast as Strata. **That is the most useful thing to measure next** (step 3 below, both engines with the
same new prompt). A full 256K prompt, and this GTX 1660 with 16 GB of RAM, are untested.

**What it needs:** an NVIDIA card with 6 GB ([GTX 1660](install.md#qwen4-on-a-gtx-1660-16-gb-ram-256k-window) or [RTX 2060](install.md#with-the-rtx-2060)), Rust 1.95 or
newer to build, the CUDA toolkit (the engine compiles its GPU code with `libnvrtc` when it starts) and the model files of UD-IQ3_XXS. `strata setup` is
not needed.

**1. Install and start:**

```bash
git submodule update --init third_party/rustingstrata
nix-shell shell-rusting.nix                     # NixOS only; brings Rust and the CUDA libraries
bin/bun-engine download UD-IQ3_XXS              # about 28 GB, ask first; not needed if the files are on the disk already
bin/bun-engine rusting build                    # several minutes; check: a line starting with "built   :"
bin/bun-engine start rusting --dry-run          # check: "card    :" names the right card, "command :" the model file
bin/bun-engine start rusting                    # check: "ready   : http://127.0.0.1:8080/v1"
```

**2. Tune** (optional, needs the card for itself):

```bash
bin/bun-engine stop rusting
bin/bun-engine rusting tune --quick             # about 18 starts. Check: "best    :" and "goal    :"
bin/bun-engine rusting tune --minutes 90        # every setting that can matter here, as far as 90 minutes go; the same command goes on another day
bin/bun-engine rusting tune                     # or to the end: about 75 starts on a 6 GB card. Uses what the runs before measured; Ctrl-C stops
bin/bun-engine rusting check                    # are the answers still the same? check: a line starting with "result  :"
bin/bun-engine start rusting                    # now with the tuned settings; after a stopped run: with its best so far
```

**3. Measure:** all settings in one report (`runs/measure/rusting.md`, takes long), or both engines on the same prompt of 22.5K tokens (column
"reading a long prompt" of the two reports):

```bash
bin/bun-engine measure rusting                  # in the window that was tuned (since 29 December); --ctx N for another
bin/bun-engine measure rusting --ctx 262144 --only =plain --fill 22500
bin/bun-engine measure qwen --only =strata --fill 22500
```

**After an update:** `git pull && git submodule update --init`, then `rusting build` again. With several PCs [on one of them is enough](two-pcs.md#one-build-for-all-pcs).

- **Tuning, as for Strata:** `rusting tune` starts the model with one setting after the other, keeps what is faster without making something else slower, and
  writes `runs/rusting/start-tuned.sh`. `start rusting`, `start qwen --engine rusting` and `bench qwen --report` use it. **Run once on a card:**
  105 starts in 4 hours on an RTX 2060 ([result](results.md#rtx-2060-measured)). As it is now, shorter and with other rules, only with a stand-in engine.

  It judges by one turn of an agent (4,000 tokens read, 500 written), so reading and writing count together, and says at the end whether **30 tok/s
  writing and 300 reading** are reached. Gains are measured twice, `--fresh` and `--quick` work [as for Strata](strata.md#install-and-tune).

  **It looks at speed, and at the RAM** (since 29 December). A setting is dropped if writing behind a long prompt gets more than about 3 % slower, or reading 5 to 10 %. While a setting is measured the tuner also counts how
  often the PC had to wait for the SSD because something was not in the RAM (weights dropped from the file cache, or the swap). A setting that is as fast and waits far less often is kept (less than two thirds as often,
  and by 2,000 waits); one that is faster by under 3 % and waits far more often is not. The count is of the whole PC, so close other programs. What changes the answers noticeably is told, not taken, and `rusting check`
  compares the answers afterwards; it does not judge whether they are good. **Not measured:** power, heat, how long the engine takes to start, and whether the PC stays usable meanwhile.

  **How long it takes** (changed on 29 December, after a full run on an RTX 2060 took [4 hours for 105 starts](results.md#rtx-2060-measured) and about 95 of them changed nothing):

  - **Settings that mostly change nothing share a start,** five at once. Only if that start is faster or slower than the best one are they tried in halves, down to the single
    setting. About 75 starts instead of 110 on a 6 GB card; `--each` tries every one alone as before. Two settings whose effects cancel each other exactly are missed this way.
  - **The settings for one chat are written first,** after about 57 starts. Then it goes on behind a prompt of 120,000 tokens and with several chats at once, and says so: Ctrl-C there loses nothing.
  - **Every gain is written at once.** A run that you stop leaves `start rusting` its best so far, not nothing. The file of a finished run before it is kept as `start-tuned.sh.before`.
  - **`--minutes N`** stops by itself when the time is up, and the same command goes on from there another day.
  - Each start still loads the model again (2.4 minutes a start on that RTX 2060). Both engines read their switches only when they start.

  **Before the first start it names what holds this PC down** whatever the settings are, and changes none of it: swap in use, too little RAM for the model file, and the limits of
  `bin/bun-engine hardware`: a card in a slot with too few lanes, RAM below its rated speed or as one module, the CPU governor `powersave`, and since 29 December also video memory
  taken by a desktop and an IOMMU that translates every copy to the card.

  **Progress is saved** after every try (`runs/rusting/tune-state.json`). The same command goes on after a stop, and the full run also uses what a finished `--quick` measured. After
  `rusting build`, with another model file or with other options it starts over, because old results would not count then.

  | What it tries | kept or only told |
  |---|---|
  | no, 2 or 3 MTP drafts (it starts with one), up to 3 while the draft layer is 50 or 80 % sure ([Strata's rule](rusting-research.md#strata-for-the-3060); 30 % too if 50 was the better one, and 50 once more at the end with the settings found since), drafts from the text, beside MTP and alone with up to 3 or 6 at once (`--spec ngram-mod:3`, no room on the card), DraftBridge, SpecFit | kept if faster |
  | prompts in pieces of up to 1024, 2048 or 4096 tokens that borrow the experts' room (our patch 16), or always 512, 1024 or 2048 in a buffer of their own, the engine's own way: on a GTX 1660 SUPER with 16 GB of RAM [2048 read 550 tok/s and wrote 53](https://github.com/nicoloproietti/qwen4-gtx1660), with a 2-bit file | kept if faster |
  | the build for every CPU with AVX2 against the one for this PC's CPU, if you made it: `bin/bun-engine rusting build --any-cpu`, about 5 minutes. On an i5-10400 it [wrote 22 % faster](https://github.com/nicoloproietti/qwen4-gtx1660); unknown for a Ryzen | kept if faster |
  | 256 instead of 512 MB of video memory kept free, so more experts fit | kept if a long prompt still runs |
  | CPU threads, pinned threads, the n-gram table from the SSD, how experts change places, the window search | kept if faster |
  | 85, 43 and 170 MB of the window on the card, as much as 8,192, 4,096 and 16,384 tokens take: 8,192 was the best size with Strata on a GTX 1660 ([#39](https://github.com/BenediktChlopik/bun-engine/issues/39)) | kept if faster |
  | our [patches](../RUSTING_PATCHES.md) that are off: a prompt buffer of its own that holds experts in between (instead of borrowing their room), an own reader for the SSD, computing while it reads, drafts by the experts on the card | kept if faster |
  | our patches that `rusting run` sets on a small card, each once without it | left out if that is faster |
  | weak experts left out while drafts are checked (`STRATA_COPRUNE`), experts on the card preferred (`STRATA_ROUTE_NEAR`), `--tail-skip 6`: **the answers change** | only told |
  | behind a prompt of 120,000 tokens (`--far N`, 0 = never): the attention loads only the cells it has picked, from token 65,536 or 102,400 on; the whole card searches the window while it writes ([patch 30](../RUSTING_PATCHES.md)). Each of these tries reads for 2 minutes on an RTX 3060, about 7 on a GTX 1660 | kept if faster |
  | on a card above 8 GB: the window in RAM instead of on the card | kept if faster |
  | prompts with the card alone (`--no-prefill-cpu`): below 24 GB the CPU [helps to read](https://github.com/BenediktChlopik/bun-engine/issues/83) by itself | left out if reading is faster without |
  | two free cards: each one alone against one model on both, which is the start now | kept if faster |
  | the window in 4 instead of 8 bits or the other way round, the window's search index in half floats (answers change a little), `--arena` (17 GB of RAM); with `--plain` or `--boards` also `--prefill-cpu` | only told |
  | on an RTX 2060: prompts in integers, on its tensor cores or without them; they are then rounded as on a GTX 1660. And the search of a long window on the tensor cores ([patch 32](../RUSTING_PATCHES.md)), behind 22,500 and 120,000 tokens | kept if faster |
  | with `--cards`: 40 or 60 % of the layers on the first card | kept if faster |
  | with FPGA boards in the PC: [`--boards`](#rusting-boards), one and all of them; **answers can get worse** | only told |
  | every other setting of the engine that can matter on this card: how prompts place and copy experts, prompts [layer by layer](rusting-research.md#several-users-at-once-and-faster-prompts-the-switches), kernel shapes, how the CPU waits for the card, huge pages, the CPU's part of a window in RAM | kept if faster, only told where answers change a little |
  | at the end 2, 4 and 8 chats at once with patches 19, 21, 22, 24 and 31: total speed, how long a short message waits behind a long prompt, a second question about the same text | written to `runs/rusting/start-tuned-users.sh`; `start rusting --users N` uses it |

  Without `--quick` it tries every patch that fits the card. The line `patches :` at the end says what became of each: turned on, stays on, no gain, only told.

  **At the end of a full run** it starts the best setting twice more. Once with the engine's own clock in every piece of a prompt: the line `reading    :` says how much of the time the card
  computes, how much goes into copying experts to it, and what that means. And once with [`--shelf`](long-chats.md#chats-on-the-ssd) in a folder of its own, stopped and started again: how long
  does the same chat of 16,000 tokens take after a restart? That is the first run of patch 37 on a card; it only tells the result.

  <a id="tune-lossy"></a>**`--lossy`: settings that change answers are taken too.** `bin/bun-engine rusting tune --lossy` (also with `--quick` and `--prompt`; off by default) keeps, where faster, what the table above only
  tells because of the answers: `STRATA_COPRUNE`, `STRATA_ROUTE_NEAR` (both forms), `--tail-skip 6`, `--boards`, the drafts checked by the prompts' kernels (`STRATA_VERIFY_GEMM=2`), the kernels that round differently
  (`STRATA_SK`, `STRATA_SPLITK`, `STRATA_MMQ`, `STRATA_HA_Q8_FAST`), experts on the CPU for short messages (`STRATA_SHORT_CPU`, `--short 128`), the window search in half floats (`STRATA_QSA_F16`), `--kv q4`,
  `--prefill-cpu`, and `STRATA_CUDA_BLAS=1`, which is only tried this way. **The answers can then differ, and they can get worse**; nobody has measured by how much. The result, the start file, each start and
  `status` name what is on. A later tune without `--lossy` takes none of it, `check` leaves it out. The [night shift](quiet-hours.md#the-night-shift-tuning-and-tests-while-nobody-asks) uses the flag unless you switch that off (`nightshift lossy off`). Not part of it: what only takes RAM (`--arena`, `--kv q8`,
  `STRATA_MLOCK_EXPERTS`), what needs a download (`--loops`) and what changes what the model is shown or does (`--endless`, `--loop-guard`, `--trim-loops`). For the model over several PCs: `cluster tune --lossy`
  ([two PCs](two-pcs.md#tune-lossy)). Never run on a card.

  At the end it runs the best setting as a server in use, as [#39](https://github.com/BenediktChlopik/bun-engine/issues/39) did: an unseen prompt of 16,000 tokens, then the next turn of the same chat with 2,800 new ones. It
  shows both speeds, the time to the first word and, on a GTX 16, Strata's figures from there (154 and 28.3 tok/s; next turn 310 and 33.1). The RTX 2060 as a server: 447 and 27.1 tok/s, next turn 349 and 31.5.
  `--quick` tries what gained there: 1 and 2 drafts, up to 3 while the draft layer is 50 % sure, DraftBridge, experts that change places later, 85 MB of the window on the card. **With less than 24 GB of RAM** both runs start from the bigger prompt pieces that `rusting run` sets, not from the 512 tokens that were best with 31 GiB, `--quick` also lets experts change places four times as often (+3 % on a GTX 1660 SUPER with 16 GB), and no run tries to keep the experts in the file cache. `--fill 70000` measures behind as long a prompt.

  What it leaves out, and why, is listed in [`rusting_tune.py`](../scripts/launchers/rusting_tune.py) (`LEFT_OUT`); a test compares that list with the engine's source.

  <a id="tune-report"></a>**Every run ends with a report to send back,** `runs/fieldtest/REPORT.md` (since 29 December): what this PC is, where a day of your server went (from its log) and the result of the tuning. A full run first measures what
  a report needs besides, about 40 minutes: the engine as it starts by itself, Strata on the same prompt if it is set up, how busy card, CPU and SSD are, whether the answers stay the same, and the tuned engine. By then the settings are written, so Ctrl-C
  loses nothing. After `--quick` or `--minutes` that part is left out: `bin/bun-engine rusting tune --report` makes it later. `--no-report`: no report. Nothing is sent; addresses and names are masked. Checked with stand-ins, not on a card.

  `rusting tune --prompt` works on reading alone, on top of the above, with prompts of 8,000 tokens (`--goal N` stops at N tok/s). The engine's own search
  is `rusting calibrate`; it only uses prompts of up to 2,048 tokens. `--kv-host all` keeps the window in RAM. In the engine's own table for a GTX 1660 SUPER at 256K
  that is the fastest choice, best with `--chunk 2048` (UD-IQ2_XXS, 44.3 tok/s), which `tune` tries.
- **Which card:** the first GTX 16 in the PC, else the first card. `--main N` (as `nvidia-smi -L` counts) picks another one.
- <a id="rusting-boards"></a>**FPGA boards as helpers (`--boards N`).** The boards hold whole expert layers and compute them in place of the CPU
  ([patch 25](../patches/rustingstrata/README.md)). One board takes 10 of the 40 layers, two 21, three 31, four all.

  ```bash
  bin/bun-engine rusting build --boards        # once; clang 17 or newer, cmake, ninja (NixOS: in nix-shell). Check: "built   :"
  bin/bun-engine rusting build                 # the engine, with patch 25
  bin/bun-engine start rusting --boards 1      # check in "logs rusting": "FPGA boards: the experts of 10 of 40 layers"
  bin/bun-engine rusting tune                  # tries them too, if boards are in the PC
  ```

  - First bind the boards ([the boards' setup](fpga.md#set-up-the-boards), only the first block; no weight images are needed).
  - **Answers can get worse:** the boards compute in 4 bits (Q4_K), so the 3-bit experts are rounded once more. In a test with random weights the results of a layer were 4 % off, and 13 % in
    layers in IQ4_XS (24-39 of our file; used only from three boards on). `tune` therefore only tells what the boards would give. How much answers suffer is not measured.
  - **What to hope for:** about 0.35 GB of RAM less for each layer on a board while the model writes, which counts with 16 GB. By our estimate one board needs about 0.15 ms for an expert: not faster
    than a good CPU that has it in RAM, but faster than the SSD. **Prompts do not get faster**, there the graphics card computes the experts.
  - If a board fails, the CPU goes on by itself. In the pool: `pool add qwen --engine rusting --gpus 0 --boards 1`.
  - Tried with simulated boards and a simulated card (`BUN_ENGINE_FPGA="--fpga-mock"`), **never on real ones.**
- <a id="rusting-loops"></a>**Middle layers in loops (`--loops 2` or `3`).** Every token goes two or three times through layers 12 to 27, with a small trained adapter in between, so the model thinks a little in its layers
  instead of in words ([patch 27](../patches/rustingstrata/README.md), from [pull request 268](https://github.com/RustingStudio/RustingStrata/pull/268) of RustingStrata, rebuilt). Off without the option.

  ```bash
  bin/bun-engine download loops                # two adapters, 47 MB, MIT. Check: "checksum ok" twice
  bin/bun-engine rusting build                 # the engine, with patch 27
  bin/bun-engine start rusting --loops 3       # check in "logs rusting": "layers 12..28 run 3 times"
  ```

  | | normal | `--loops 2` | `--loops 3` |
  |---|---:|---:|---:|
  | tok/s writing / reading, measured by [the pull request](https://github.com/RustingStudio/RustingStrata/pull/268) on an RTX 4070 Ti (Q4_K_M) | 99 / 959 | 76 / 882 | 59 / 673 |
  | RAM for the window at 256K, once a chat is that long | 2.7 GB | 3.8 GB | 4.9 GB |
  | experts on a 6 GB card at 256K (simulated on 28 December; with the settings of today 1,706 without loops) | 1,871 | 1,687 | 1,530 |

  - **What to hope for,** by the adapter's [makers](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (version 2.2, three loops): about half the thinking tokens in planning and in repairing code, none saved in hard maths and contest coding.
    **Answers do not get better:** 82.6 against 82.0 % right, which is chance. Two loops were a little worse than three (81.0 %).
  - An [independent test](https://huggingface.co/datasets/akhilaaa3/qwen4-35b-looped-vs-stock-eval) of version 1.0, on maths and contest coding, found as many right answers (368 of 475 each), no shorter thinking and half the speed. The pull request
    also used 1.0; there three loops missed 14 of 21 repeated tool calls behind 128K tokens. Whether 2.2 does better is not known: **be careful with agents and long chats.**
  - It works with the window in RAM, drafts, several chats, two cards (the looped layers stay on one) and FPGA boards. Patches 20 and 24 pause with it. `tune` does not try it, because it only costs tok/s;
    `rusting tune --loops 3` finds the best settings for it. In the pool: `pool add qwen --engine rusting --gpus 0 -- --loops 3`.
  - Checked on a simulated card with drawn adapters, **never with the real adapter or on a real card.**
- <a id="rusting-muse"></a>**Muse Glimmer 30B** ([engine's notes](https://github.com/RustingStudio/RustingStrata/blob/v1.9.3/docs/MODELS.md#muse-glimmer-15-30b)). `start muse` runs it here since 29 December; `start muse --llama` runs it on llama.cpp.

  ```bash
  bin/bun-engine download muse             # 11.7 GB, ask first. Another file: MUSE_MODEL=/path/file.gguf
  bin/bun-engine start muse --dry-run      # check: "muse    :" says the window, "command :" names the file
  bin/bun-engine start muse
  ```

  - **What the engine cannot do with Muse** (read off the source of 1.9.1): it answers one request at a time, always takes the likeliest word (no temperature), and sends the answer only when it is complete, also to a
    program that asks for a stream. The CPU computes the attention, so it gets slower the longer the chat is.
  - **Window:** it lies in RAM in 32 bits, about 27 KB a token and only as far as the chat has grown: 1.7 GB for 64K, 7 GB for 256K. So 64K is the default below 24 GB of RAM; `--ctx N` wins.
  - **Cards:** all of them, the largest first; `--main N` for one. What does not fit is computed by the CPU. 300 MB of each card stay free (`--vram-margin`).
  - **Drafts** with Meta's draft model (`download muse-dflash`): `start muse -- --draft-model FILE`. Pictures need Muse's own image reader: `-- --mmproj FILE`. Neither was tried.
  - **Never run with these settings,** not on a card and not with a small model, and no speed is known. For long chats, live output or the most tok/s take `--llama`.
- <a id="rusting-vision"></a>**Pictures (vision).** Qwen4 reads photos, screenshots and scanned text with a second file, the image reader. Once it is there, `start rusting` uses it by itself.

  ```bash
  bin/bun-engine download vision               # 614 MB, ask first. Check: "checksum ok"
  bin/bun-engine start rusting --dry-run       # check: "pictures: on, .../mmproj-Qwen4-35B-A3B-Q8_0.gguf"
  bin/bun-engine start rusting
  echo "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$(base64 -w0 photo.png)\"}},{\"type\":\"text\",\"text\":\"What is in this picture?\"}]}]}" \
    | curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d @-
  ```

  - Any chat program that sends pictures to an OpenAI address works too (`image_url`: PNG, JPEG or WebP, inside the request or as a public web address). The [pool](pools.md) passes them on.
  - **It costs nothing without a picture:** the file is only opened while one is read. Then the card needs about 250 MB for a 1920x1080 screenshot and 430 MB for the largest picture (by the engine's formula). A 6 GB card has about 570 MB
    free at 256K (simulated). If there is too little, in a very long chat or beside another program, the CPU reads the picture instead: slower, the same answer up to rounding. A `--vram-margin` of your own is kept free as well.
  - **Time:** the engine's authors measured 4.1 to 4.5 s for 1024x768 on an RTX 3060 and 24 s on a CPU with 12 threads ([VISION.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/VISION.md)), with another model's
    reader of the same kind. A 1920x1080 screenshot then counts as about 2,000 tokens of the prompt. A picture that stays in the chat is not read again.
  - **Smaller and faster:** `start rusting --set STRATA_IMAGE_MAX_TOKENS=1024` shrinks big pictures (default 4096; 160 MB on the card). Small text gets harder to read.
  - **A chat with a picture writes without MTP drafts,** so a little slower. The first text chat after it is read from the start.
  - **Off:** `--vision off`. Another file: `--vision FILE`. Not with `cluster --deepseek`.
  - Checked on a simulated GTX 1660 with a tiny model and drawn pictures ([how](../RUSTING_PATCHES.md#what-was-checked)), **never with the real reader or on a real card.**
- <a id="rusting-jlens"></a>**J-Lens: a look into the model** ([#120](https://github.com/BenediktChlopik/bun-engine/issues/120), patches 68 and 69). A lens reads the hidden state after a layer as a ranked list of tokens:
  `lm_head(J_l h)`, with no norm in between ([paper](https://arxiv.org/abs/2607.15495)). It only reads; the reply is not steered. **Off without `--jlens`. Never run on a real card, nor with a real model or lens.**

  ```bash
  bin/bun-engine start rusting --jlens /path/lens.bejlens      # one chat on one card; other free cards stay out
  curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":20,"jlens":{"layers":[20,30],"top":5}}'
  ```

  - The reply's message then has `jlens` (streaming: the last chunk): for each token picked, the `top` likeliest tokens (1 to 50, 8 unless set) at each of the `layers` (up to 8), with their logits. The first token of a reply has none, because the prompt is not read.
  - **Slow:** the readout is computed on the CPU for every token and layer, and that reply is written without drafts. How slow with Qwen4 is not measured. Other requests are not changed.
  - **The file** is in a format of our own, little endian: `BEJLENS1`; u32 `n_layers`, `d_out`, `d_in`; `n_layers` u32 layer ids; then per layer a `d_out` x `d_in` f32 matrix, row by row. For Qwen4-35B-A3B that is 2,048 x 8,192 a layer (64 MiB; 2.5 GiB for 40 layers). It is mapped, so only the layers asked for are read from the disk.
  - **Whether a lens made elsewhere fits is not verified.** This engine reads the state after layer `id` (from 0), the four hyper-connection streams one after the other, stream 0 first. For [pacomc999/qwen_jspace](https://github.com/pacomc999/qwen_jspace) the point and the order it was fitted at have not been checked here,
    and neither has any lens on the quantised UD-IQ3_XXS file. Before you conclude anything from a readout, compare it with a scrambled lens and with the model's own output.
  - Not with `--parallel`, `--cards`, `--split`, `--rpc`, `--deepseek` or `--muse`.
  - **In an agent profile** ([agents](pools.md#agents)): `jlens` (`--jlens "20,30 top 5"`, off unless set) makes the cluster send the field with the agent's OpenAI chat requests. A program that sends a `jlens` of its own wins unless the agent is `--fixed`; the program gets the readout in the answer.
    The log of the cluster gets it **as numbers only**, because its words would be the text of the chat: tokens read, and for each layer how often its first token was the reply's, how often the reply's was among its `top`, and the lead of the first logit over the second. It only shows; nothing reacts to it.
    It needs a model of its own, which then answers one chat: `bin/bun-engine cluster add qwen --gpus 0 -- --jlens /path/lens.bejlens` (a model with options of its own does not take what `rusting tune` found). Refused with the reason for a model without `--jlens` or with several chats, cards or PCs; not with `--recall`, `--math` or `--tool-repair`.
    Checked with a made-up model behind the cluster's own code only.
  - **`bin/bun-engine jspace`** (no page on the web any more): the parts, what is missing, converting a lens (`jspace convert LENS.pt`) and reading a short reply (`jspace read TEXT [--layers 20,30]`, from the running Qwen4, without a key). Both tried with stand-ins and made-up files only.
- <a id="rusting-addons"></a>**Add-ons for Qwen4-35B-A3B,** small files that go with the model you have (searched on 28 December 2026):

  | Add-on | What for | Size | Here |
  |---|---|---|---|
  | [Image reader](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (mmproj) | pictures | 614 MB | `download vision`, [above](#rusting-vision) |
  | MTP draft layer | faster writing | in the model file | on by itself, [`--mtp`](#) |
  | [Loop adapters](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | shorter thinking | 47 MB | `download loops`, [`--loops`](#rusting-loops) |
  | [DFlash2 draft model](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP) | other drafts, up to 7 at once | 431 MB (`download dflash2`) | `rusting run --dflash`, or let `rusting tune` compare it: faster for code elsewhere, slower than MTP on an RTX 3060 ([both](rusting-research.md#rusting-dflash)) |
  | [Coding adapter](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF) (LoRA) | coding | 77 MB | `start rusting -- --lora FILE.gguf`, not tried; with Strata: [`lora merge`](strata.md#install-and-tune) |
  | [Pi adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) by Hugging Face (LoRA) | the Pi coding agent: as many tasks solved, by its makers 9 to 33 % fewer tokens written | not stated | has to be converted to GGUF first, not tried |
  | [Embedding adapter](https://huggingface.co/tensorninja2/qwen4-35b-a3b-embedding-1) | search in files | not checked | no, only for the engine NInfer. Use [`embed`](extras.md#embeddings-for-search-in-your-own-files) |
  | [Japanese adapter](https://huggingface.co/tak633b/qwen4-35b-a3b-ja-memt-lora) (LoRA) | Japanese, experimental | 23 MB | would need converting, not tried |

- <a id="rusting-three-cards"></a>**An RTX 3060 beside the GTX 1660 and the RTX 2060 in one PC:** the same two ways, for three cards.

  ```bash
  bin/bun-engine cluster mode per-card --engine rusting     # a Qwen4 on each card, "all" is one name for them. Check: "all   whichever of ..."
  bin/bun-engine start pool                              # requests with "model": "all"
  bin/bun-engine start rusting --gpu all                 # or: one Qwen4 over all three. Check: "cards   : ... GTX 1660, ... RTX 2060, ... RTX 3060"
  ```

  - **One on each** answers three chats at once. It wants more than 16 GB of RAM: the pool warns below 24 GB.
  - **One over all three** suits 16 GB of RAM: the cards have 24 GB together, by our estimate room for nearly the whole model with its window. So the window then lies on the cards in 8 bits,
    each card holding that of its own layers, and not in RAM as with the two small ones. The RTX 3060 comes last, because the last card also computes the output and the drafts.
  - Cards in different PCs: [next to each other through the network](two-pcs.md#rusting-three-pcs). **Never run with three cards;** only the plan and the commands were checked.
- <a id="rusting-two-cards"></a>**An RTX 2060 and a GTX 1660 in one PC: one model on each, or one model on both.**

  | | One model on each card | One model on both cards |
  |---|---|---|
  | for the pool, without Muse | `bin/bun-engine cluster mode per-card --engine rusting` | `bin/bun-engine cluster mode bundled --engine rusting` |
  | without the pool | `start rusting --main 0` (one card, one server) | `bin/bun-engine start rusting --gpu all`, or `--gpu 1,0` |
  | what you get | two servers (`qwen`, `qwen2`), each as fast as its card | one server, its layers divided |
  | experts in the video memory at 256K, simulated | 1,706 of 10,496 for each | **5,618 of 10,496** (3,276 and 2,342) |
  | RAM | two windows, two caches for chats; the model file is mapped once for both | one window, divided over the cards |

  With one model on both, the cards work one after the other: the gain is that fewer experts come from the CPU, not twice the speed. The last card also computes the output and the
  drafts, so `all` puts the GTX 16 first. `--split 40,60` sets the layers per card by hand, `bin/bun-engine rusting tune --cards all` tries that too. **On 16 GB of RAM one model on both is the safer
  choice;** what two servers need there is not measured. Then `bin/bun-engine start pool` (check: `ready   : qwen`). Checked with two simulated cards (right answers), never on real ones.

  **Since 29 December a free second card joins by itself,** so that it does not idle: `start qwen` without `--gpu` takes the usual card and every other one with 4 GB or more, below 24 GB, of which programs hold
  less than 1 GB (no game, no other model). The start says so (`every free card joined by itself`). One card only: `--gpu N` or `--main N`. Only for one chat: with `--users`, `--plain`, `--boards`, `--loops`,
  `--rpc` and in the pool it stays on one card, because nothing else was tried with two simulated cards. `rusting tune` measures each card alone against both and keeps the faster.
- **Model files elsewhere:** the [usual folders](install.md#qwen4-on-a-gtx-1660-16-gb-ram-256k-window) are searched. Otherwise `Q4_MODELS=/folder` (it holds `UD-IQ3_XXS/`), or `RUSTING_MODEL=/path/file.gguf`.
- **256K is the default.** What that needs on your card is set by itself ([table](rusting-research.md#all-three-cards-best-settings-several-users-window)): on 8 GB or less `--kv-host all --chunk dynamic` (the window in RAM, in 4 bits below 24 GB of RAM, else in 8), below 24 GB
  `--kv q8 --chunk dynamic`, on both one MTP draft and the switches of [our patches](../patches/rustingstrata/README.md). Your own values win. `--plain` leaves our switches out and takes `--chunk 512`, what a tester measured
  ([#24](https://github.com/BenediktChlopik/bun-engine/issues/24)): try it if the engine does not start or a prompt ends in an error.
- **The CPU helps to read** on every card below 24 GB (the engine's `--prefill-cpu`, set since 29 December; [why](https://github.com/BenediktChlopik/bun-engine/issues/83)). Answers can differ a little with it, also between two runs.
  Without: `start rusting --no-prefill-cpu`. `--plain` and `--boards` leave it out too.
- <a id="rusting-patches"></a>**What our patches change on a 6 GB card at 256K.** The plan of the memory is simulated with the real model's shapes, 250 MB of the card used by other programs and one MTP draft. Simulated with 1.9.1, not again with 1.9.3:

  | | 1.9.1 as it is | with our patches |
  |---|---:|---:|
  | experts on the card | 0 (without drafts about 30 of 10,240) | 1,706 of 10,496, 2,269 MB |
  | tokens of a prompt read at once | 512 | up to 2,048 |
  | RAM for the window, per chat | 2,720 MB, always | 170 MB, up to 2,720 MB as the chat grows |
  | chats at once with 256K each (`--parallel`) | 1 | 3 planned, 510 MB of RAM at the start |

  The first row is a fault of 1.9.1: it counts the window in RAM as video memory. Neither 1.9.0 nor 1.9.3 has it. On the CPU the experts of this file are read and
  computed about 1.9 times as fast (3.8 → 7.3 GB/s, measured on two cores of an Intel Xeon with the code that a Ryzen uses). **On an RTX 2060 the tuned start keeps
  02, 12, 14 and 16 of these patches and writes 36 tok/s; how much each brings alone lies within that laptop's noise.** Bigger pieces helped others: 618 → 1,120 tok/s from 512 to 2,048 on an RTX 3060 Laptop with 6 GB
  ([#222](https://github.com/RustingStudio/RustingStrata/issues/222)).
- **Several chats at once:** `bin/bun-engine start rusting --users 2`, with [switches of its own](rusting-research.md#several-users-at-once-and-faster-prompts-the-switches). Each has the whole 256K window, its RAM grows with its length (on 12 GB the windows go to the RAM if they do not fit the card, [why](pools.md#several-chats-at-once)), and chats put aside may take 2 GB of
  RAM on a PC with less than 24 GB, and up to 8 GB where that much stays free beside the model and its window, with 2 GB to spare (an estimate at the start, not measured; `-- --cache-ram N` in MB sets it). MTP drafts then help only while a single chat writes ([patch 33](../RUSTING_PATCHES.md)): set on an RTX 3060, elsewhere with `--mtp 1`. A chat's last reply is not read again ([patch 29](../RUSTING_PATCHES.md)).
- **From another PC:** `Q4_HOST=0.0.0.0 bin/bun-engine rusting run`. There is no key and no encryption: trusted LAN only. The line `network :` shows the
  address for the other PC. Since 29 December the launcher tells the engine this PC's own names and addresses; before, it answered `403 bad Host header`
  ([#46](https://github.com/BenediktChlopik/bun-engine/issues/46)). In a container or behind a proxy it cannot know the name you use: `STRATA_ALLOWED_HOSTS=192.168.1.20,pc2` before the command.
- **More speed, not measured, answers can differ slightly:** `--fast`. Also unmeasured: `--bridge`, `--specfit` and the [switches of our patches](../patches/rustingstrata/README.md),
  off by default except [those for 6 GB](#rusting-patches). One alone: `rusting run --set STRATA_EXPERT_TIERING=1`; the web page lists all of them under Settings, "Our switches".
  `rusting tune` tries most of them.
- **Drafts from your own files:** `rusting run --lookup DIR`, `--lookup-text FILE`, `--lookup-session` ([guide](lookup.md#with-rustingstrata)). Never run on a card.
- **Version: 1.9.3, since 31 December 2026** (before: 1.9.1), with our patches carried over. **Tested only with a simulated card: it has not run on a real one, and its speed is not measured.**
  Every PC needs `rusting build` again. It keeps context checkpoints of its own (`--ctx-checkpoints`, 8 unless set), which patches 21, 31, 37 and 44 build on. Patches 64 and 65 were only compiled with it (`cargo check`), not tested.
- **Meant to be as fast as 1.9.0.** 1.9.1 alone wrote 4 % slower than 1.9.0 on a GTX 1660 SUPER: it keeps about 66 MB of the card free for a copy
  of the model's state, so 442 instead of 483 experts fit ([#656](https://github.com/RustingStudio/RustingStrata/issues/656)). 1.9.0 took that room out of its safety margin later, and 1.9.3 keeps it like 1.9.1.
  [Our patch 02](../patches/rustingstrata/README.md) puts the copy into the RAM, so the experts get the room back and the margin stays whole; `rusting run` turns it on for a
  card below 24 GB (`STRATA_SAVED_HOST=0` turns it off). **Worked out from the source;** `tune` kept it on an RTX 2060 with 1.9.1, on a GTX 1660 it is not measured. The daily
  engine job leaves the version alone. The figures from a GTX 1660 on this page are from 1.9.0.
- **Compare with 1.9.0:** build it from its own folder, then run the same measurement with each:

  ```bash
  git clone --depth 1 -b v1.9.0 https://github.com/RustingStudio/RustingStrata ../rusting-1.9.0
  RUSTING_SRC=$PWD/../rusting-1.9.0 RUSTING_DIR=$PWD/runs/rusting-1.9.0 bin/bun-engine rusting build
  m() { RUSTING_DIR=$PWD/$1 MEASURE_DIR=$PWD/$1/measure bin/bun-engine measure rusting --ctx 262144 --only =plain --fill 22500 $2; }
  m runs/rusting-1.9.0 "-- --plain"; m runs/rusting; m runs/rusting; m runs/rusting-1.9.0 "-- --plain"   # both twice, in this order: the PC gets faster while it warms up
  ```
- **Beside the others:** once it is built, `bench qwen --report` measures it next to Strata and llama.cpp on the same prompts. `start qwen` then says if another one was
  faster ([how](commands.md#which-engine-start-takes)).
- **Remove it:** delete `runs/rusting`.

## Qwen3.8-Flash-Next with RustingStrata

[ISTA-DASLab's GSQ-RCO files](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) of Qwen3.8-Flash-Next, at a fixed revision and with checked sizes and checksums, beside DeepSeek;
no default changes. Their window is 8,192 tokens unless `--ctx N` says more. **Never run, and no file was downloaded for it.**

```bash
bin/bun-engine download flash-next-iq2xs      # IQ2_XS, 68 GB, asks first; flash-next-iq3xxs: IQ3_XXS, 75.8 GB. FLASH_NEXT_DIR: another disk
bin/bun-engine rusting build
bin/bun-engine start other flash-next-iq2xs   # on the web page: Models
```

Over several PCs: `bin/bun-engine cluster --rusting OTHER_PC --other flash-next-iq2xs` (one chat, none of Qwen4's switches). Speed, the memory a long chat needs and pictures were not looked at.

## DeepSeek V4.1 Flash with RustingStrata

RustingStrata runs [DeepSeek V4.1 Flash](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) with a backend of its own: the card holds the experts that fit,
the others are read from the SSD when they are needed. [Our patch 26](../patches/rustingstrata/README.md) adds the CUDA kernel for the 1-bit type of ISTA-DASLab's smallest build (IQ1_S).
**Never run on a card, and never with the real model.**

```bash
git submodule update --init third_party/rustingstrata
nix-shell shell-rusting.nix                   # NixOS only; brings Rust, the CUDA libraries and aria2
export DEEPSEEK_DIR=/big/ssd/deepseek         # only if models/ has no 214 GB free
bin/bun-engine download deepseek              # model 104 GB, Engram table 111 GB, ask first; checksums checked
bin/bun-engine rusting build                  # check: a line starting with "built   :"
bin/bun-engine rusting run --deepseek         # every card of the PC; --main N: one. Check: "ready   : http://127.0.0.1:8080/v1"
```

- **Expect 2-3.6 tok/s written and 0.5-2 tok/s read.** These are [the engine's own figures](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md#deepseek-v41-flash-iq2_xxs-249-gb) for an RTX 3060 12 GB,
  a Ryzen 5 7600X and 32 GB of RAM, with a larger file (IQ2_XXS, 249 GB). Nothing was measured by us. With less RAM more is read from the SSD.
- **The SSD** needs the 214 GB free, and it sets much of the speed.
- **On a GTX 1660 or RTX 2060 (6 GB) with 16 GB of RAM it was not tried.** The figures above are from 12 GB and 32 GB: expect less.
- **Long chats need much RAM:** about 95 KB a token by the engine's code, 6 GB at 64K and 25 GB at 256K. With 16 GB of RAM take a short window (`--ctx 32768`: about 3 GB). Calculated, not measured:
  [memory for 256K](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/large_models_256k/README.md).
- **Use it from another PC:** `Q4_HOST=0.0.0.0 bin/bun-engine rusting run --deepseek` on this one, then `http://<its address>:8080/v1` on the other. No key, no encryption: trusted LAN only.
- **Decoding is greedy,** one chat at a time, without drafts, and only `/v1/chat/completions` (no `/v1/messages`). Tool calls are built in; its authors did not run them with the real model.
- **On two or three PCs** together: [next section](two-pcs.md#deepseek-v41-flash-on-two-pcs).
- None of the patches for Qwen4 does anything here, and the speedups of the [Strata patches](../patches/strata/README.md) add nothing: the engine reads prompts in int8 already, the rest is about Qwen4.
