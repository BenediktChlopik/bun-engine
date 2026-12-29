# Forks that may be faster (Strata and llama.cpp)

As of 29 December 2026 (searched on 27 December). Numbers are the authors' own: **nothing below was measured here**. **✅ = taken over, all or in part.** The versions used here: [recorded versions](install.md#recorded-versions-29-december-2026).
**No fork found has a published speed for a 3-bit Qwen4 on a GTX 1660.** The standard engine here is itself a project from this list, [RustingStrata](rustingstrata.md).

## 🧭 Questionnaire: which fork is for you?

Tap your answer to open the next question.

**Which engine?**

<details>
<summary>⚡ Strata (Qwen4 with <code>--engine strata</code>)</summary>
<blockquote>

**Which cards are in the PC?**

<details>
<summary>One GTX 1660, 16 GB RAM</summary>
<blockquote>

**May the answers change a little?**

<details>
<summary>No, exact output</summary>
<blockquote>

- No fork needed. `bin/bun-engine strata build`, then `bin/bun-engine strata tune --own`: tries draft lengths, the GTX 16 switches and our patches, and keeps what is faster
- Short of RAM? `strata run` already leaves the experts in the model file ([less RAM](strata.md#less-ram)). Old chats slow to reopen? `strata run -- --conversation-cache-mib 4096`

</blockquote>
</details>

<details>
<summary>Yes, for more speed</summary>
<blockquote>

- `strata run --set STRATA_ROUTE_TAIL_SKIP=7`: Strata's own switch, skips rarely used experts that are not on the card. Its release note gave 13-16% faster answers (card not named). Off by default since 0.2.17, because users saw lower quality

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>One RTX 3060 (12 GB) alone</summary>
<blockquote>

**May the answers change a little?**

<details>
<summary>No, exact output</summary>
<blockquote>

- **Qwen4:** no fork needed. `strata build`, then `strata tune --own` tries the three kernels taken from forks (patches 01-03); check the answers with `strata check`. Patch 01 does nothing for 3-bit files. Never run on a card ([steps](strata.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060))
- **Muse:** `glimmer15 build`, then `muse --glimmer15`, the engine of [alesha-pro/strata](https://github.com/alesha-pro/strata) for RTX 30. Needs CUDA 13. Never run here
- Patches 07 and 08 are for cards without tensor cores, so not for this one

</blockquote>
</details>

<details>
<summary>Yes, for more speed</summary>
<blockquote>

- `strata run --set STRATA_ROUTE_TAIL_SKIP=7`, as on the GTX 1660: skips rarely used experts that are not on the card; off by default because users saw lower quality

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>Two cards in one PC</summary>
<blockquote>

- Strata splits over two cards by itself: `strata tune` tries the second card (`--split N`, `--helpers`)
- [JustMeROMs/Strata](https://github.com/JustMeROMs/Strata) measured two GTX 1660 SUPER: 35-37 tok/s answers, about 86 tok/s prompt. It is a Docker setup for Unraid

</blockquote>
</details>

<details>
<summary>An RTX 2060</summary>
<blockquote>

- **Qwen4:** no fork needed, run `strata build` and `strata tune --own` on that card too
- **Qwen3.6 only:** [moex](https://github.com/2minutos-hardware/moe) asks for RTX 20 or newer (its 68 tok/s is from an RTX 4050)

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🦙 llama.cpp (<code>--llama</code>: Muse, Qwen4, ternary and others)</summary>
<blockquote>

**What do you have, or want?**

<details>
<summary>A mixture-of-experts model that does not fit on a 6 GB card</summary>
<blockquote>

- ✅ Already built in: the expert cache (`--moe-cache-mib`, `--moe-cache-fit`). [One Reddit post](https://www.reddit.com/r/LocalLLM/comments/1yl8ybx/qwen330ba3b_on_a_6gb_gtx_1660_super_11_to_34_toks/): Qwen3-30B-A3B IQ3_XXS on a GTX 1660 SUPER, 11 → 34 tok/s
- ✅ [tandem.cpp](https://github.com/ewhacc/tandem.cpp) builds on that cache. Its changes are in our llama.cpp (patches 11-14, `tandem-server`); never run on a GPU
- [extended-strata-moe](https://github.com/voidstackloop/extended-strata-moe): patches that bring Strata's hot-expert idea to llama.cpp. Claims up to 2x over `--cpu-moe` on cards with 8 GB and more; not compared with the built-in expert cache

</blockquote>
</details>

<details>
<summary>An old GTX 10 card</summary>
<blockquote>

- [madhajjer/qwen4-gtx1050-setup](https://github.com/madhajjer/qwen4-gtx1050-setup): llama.cpp with own Pascal kernels, about 14.5 tok/s answers on a 4 GB GTX 1050

</blockquote>
</details>

<details>
<summary>One RTX 3060 (12 GB) alone</summary>
<blockquote>

- **Muse, 3 bit:** no fork needed. `download muse-iq3`, then `muse`: the file fits the card whole. The faster kernel from [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) is in our build (they measured 12% more; [details](muse.md#one-rtx-3060-alone))
- **Muse, most tok/s:** `download muse-fast`, then `muse --fast` (small draft model)
- [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) asks for 12 GB and an RTX 30: not taken, not tried

</blockquote>
</details>

<details>
<summary>A card with 16 GB or more</summary>
<blockquote>

- [shura.cpp](https://github.com/hikkian/shura.cpp): keeps a fixed set of hot experts on the card, measured on an AMD RX 7800 XT
- [moe-autopilot](https://github.com/JigSawPT/moe-autopilot): saves the list of hot experts, +19% answers with about 30 GB of video memory in use

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🤷 I just want the faster one</summary>
<blockquote>

- For Qwen4 start with RustingStrata, the standard. On a user's GTX 1660 it wrote about as fast as Strata (28-32 against 33-34 tok/s) and read faster (343-366 against 154, perhaps partly from the cache)
- [tandem.cpp's author](https://github.com/ewhacc/tandem.cpp): with 16 GB RAM his llama.cpp won, 85 against 20 tok/s (RTX 5070 Ti, 4-bit file); with 64 GB RAM Strata led at small caches

</blockquote>
</details>

No answer here has a speed measured on your cards yet.

## Worth a test on the GTX 1660

| Fork | What the authors say | Catch | State here |
|---|---|---|---|
| [tandem.cpp](https://github.com/ewhacc/tandem.cpp) (llama.cpp) | keeps the most used experts on the card. Qwen4-35B, 16 GB RAM: 85 tok/s against 20 with Strata 0.2.30 | an RTX 5070 Ti held to 7.8 GB free, 4-bit file (UD-Q4_K_XL). With 64 GB RAM Strata was ahead on small caches. No GTX 16 tested | ✅ llama.cpp patches 11-14, never run on a GPU |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) itself (`--moe-cache-mib`, `--moe-cache-fit`) | the expert cache that tandem.cpp builds on. One Reddit post: 11 → 34 tok/s on a GTX 1660 SUPER | Qwen3-30B, not Qwen4; not checked | ✅ already in our build |
| [qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660) (settings and measurements, not a fork) | GTX 1660 SUPER, 16 GB RAM. Prompt: 89 tok/s with Strata 0.1.83, about 550 with RustingStrata 1.8.6. Answers: 50-73 tok/s with either | 2-bit file (IQ2_S). That Strata is older than the GTX 16 prompt work used here, so the prompt gap today is unknown | ✅ its RAM figures led to [`--ram file`](strata.md#less-ram): Strata left 1.5-3.8 GB of 16 free, RustingStrata over 12 |
| [JustMeROMs/Strata](https://github.com/JustMeROMs/Strata) | two GTX 1660 SUPER: 35-37 tok/s answers, about 86 tok/s prompt | needs two cards | not taken: Strata here splits over cards itself |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) (own engine, Rust) | testers: 54 tok/s on a GTX 1660 SUPER (IQ2_XXS file, 32 GB RAM) | its own licence | ✅ the [standard engine](rustingstrata.md) for Qwen4 and Muse, 1.9.1 with our patches; its ideas are also our Strata patches 07 and 08 |

Already in the Strata version used here: faster prompt layers for GTX 16 cards (Strata PR 9974; its author reports 2.2x prompt speed on a GTX 1660 SUPER), on without a switch.

## Forks of RustingStrata: taken over

All as [patches with a switch each](../patches/rustingstrata/README.md), off by default where not said otherwise. More: [what others found](rusting-research.md#faster-on-a-gtx-1660-or-rtx-2060-what-others-found).

| Fork | What was taken | State here |
|---|---|---|
| [eiselems](https://github.com/eiselems/RustingStrata) | the prompt buffer holds experts; expert swaps beside the next token | ✅ patches 03 and 11; no gain on an RTX 2060 |
| [helton-godoy](https://github.com/helton-godoy/RustingStrata) | SSD reader outside the CPU threads; a cache on the card for a window in RAM | ✅ patches 04 and 09; no gain on an RTX 2060 |
| [st0rer](https://github.com/st0rer/RustingStrata) | int8 prompts on an RTX 20's tensor cores | ✅ patch 06; no gain on an RTX 2060 |
| [marcomartini97](https://github.com/marcomartini97/RustingStrata) | a long window searched on tensor cores (RTX 20) | ✅ patch 32; not measured |
| [initialed85](https://github.com/initialed85/RustingStrata) | drafts also with `--parallel` | ✅ patch 33; not measured |
| [rislanov, pull request 268](https://github.com/RustingStudio/RustingStrata/pull/268) | middle layers in loops with an adapter | ✅ patch 27, `rusting run --loops`; never run with the real adapter |

## Worth a test on one RTX 3060

| Fork | What it gives | Catch | State here |
|---|---|---|---|
| [persano/dangerous-strata](https://github.com/persano/dangerous-strata) | Qwen4 kernels for RTX 30 | the int8 one does nothing for 3-bit files | ✅ Strata patches 01-03, never run on a card |
| [alesha-pro/strata](https://github.com/alesha-pro/strata), branch `muse-glimmer15-sm86` | a second Muse engine. Its [model card](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata): 54.9 tok/s at 256K without drafting, 206.7 at 128K with DFlash-2 | needs CUDA 13. Measured on an RTX 3090 held to 12 GB, not on a 12 GB card. Use Meta's or ISTA-DASLab's weights only, not the pack's refusal-removal vector (`--cvec`) | ✅ Strata patch 05, `muse --glimmer15` (no draft model yet), never run here |
| [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) (llama.cpp setup) | 21 tok/s with a 3-bit Muse, their own measurement | older llama.cpp | ✅ its kernel is llama.cpp patch 03 |
| [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (llama.cpp) | its reference PC is an RTX 3060 12 GB with 16 GB RAM. Its README, Qwen4: 71.97 tok/s without drafting, about 190 (peak 195.3) on code with DFlash2. An article reports 154 tok/s for Muse on code, with drafting | other files: UD-IQ4_XS for Qwen4 (about 32 GB), its own conversion of Meta's INT4 weights for Muse. Users of plain Strata report [104 tok/s](https://github.com/Niko1221/Strata/issues/9603) (IQ3_XXS) on a 3060, so it is not shown that it is faster | not taken, not tried. Before a test: read source and install script, build from a pinned tag, do not pipe the installer into a shell |

## Forks for other PCs, or with other answers

| Fork | Why not on this PC | State here |
|---|---|---|
| [persano/dangerous-strata](https://github.com/persano/dangerous-strata) | kernels for RTX 30 | ✅ three taken: Strata patches 01-03 |
| [alesha-pro/strata](https://github.com/alesha-pro/strata), branch `muse-glimmer15-sm86` | Muse on RTX 30 | ✅ Strata patch 05 |
| [strata-scoria](https://github.com/dzubakin/strata-scoria) | the large gains skip experts, so the answers change | ✅ its exact parts are in Strata |
| [tuboshu-strata-sm75](https://github.com/tubsGreatVictory/tuboshu-strata-sm75) | built for two RTX 2080 Ti with NVLink; its fast mode skips experts | not taken |
| [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (llama.cpp) | needs 12 GB of video memory and an RTX 30 | not taken |
| [Abyss](https://github.com/zephel01/Abyss) (Strata) | made for models of 100B parameters and more | not taken |
| [Strata-Pascal-Optimized](https://github.com/nkitan/Strata-Pascal-Optimized) | kernels for GTX 10 (24 tok/s with a 3-bit file on a 4 GB 1050 Ti); a GTX 16 has its own kernels upstream | not taken |
| [madhajjer/qwen4-gtx1050-setup](https://github.com/madhajjer/qwen4-gtx1050-setup) | kernels for GTX 10 | not taken |
| [mini_strata](https://github.com/keinebenutzer/mini_strata) | made for 4 GB cards, with its own 2-bit file | not taken |
| [moex](https://github.com/2minutos-hardware/moe) | asks for RTX 20 or newer; Qwen3.6, not Qwen4 | not taken |
| [FastStrata](https://github.com/Jarson1408/FastStrata) | mostly Qwen3.6; measured on an RTX 3060 laptop with 64 GB RAM | not taken |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata), [HyperStrata](https://github.com/theacidblack/HyperStrata) | no Qwen4 figures for their own engine; shown on 8 GB cards and more | not taken |
| [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) | made for RTX 50 first; its 3-bit 8 GB figures are from an RTX 3070; no GTX 16 named | not taken |
| [Basalt](https://github.com/jesdga95/basalt) | needs an RTX 50 | not taken |
| [NoTensorStrata](https://github.com/fgroo/NoTensorStrata) | despite the name, for AMD Radeon only | not taken |
| [extended-strata-moe](https://github.com/voidstackloop/extended-strata-moe) | figures from 8 GB cards and more, mostly 80-120B models | not tried |
| [shura.cpp](https://github.com/hikkian/shura.cpp), [moe-autopilot](https://github.com/JigSawPT/moe-autopilot) | shown on 16 GB cards and more | not taken |
| [chonk.cpp](https://github.com/dorucioclea/chonk.cpp) | NemoChonk-95B on 12 GB and 64 GB RAM | not taken |
| [llama.cpp-moe-cache](https://github.com/FancyVirus/llama.cpp-moe-cache) | no speed figures in its README | not taken |
