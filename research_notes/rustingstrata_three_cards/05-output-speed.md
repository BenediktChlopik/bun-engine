# Output speed: drafts, and experts that are not on the card (agent 5 of 10)

State: 28 December 2026. "local" = read in the local copy of the repository, "clone" = read in a fresh clone of the public repository below /tmp. Nothing from them was run.
All speeds are tok/s while writing, with the experts partly in RAM unless stated. **Head** = the draft layer (MTP) inside the model file. **Draft** = a guessed next token. **Check** = the step in which the model computes several drafts at once.
**Kept** = the draft was right. **Exact** = the model still decides every token; only rounding can tip a near tie (row 46). Percentages are my arithmetic from the numbers beside them.

## Short answer

The biggest exact gain is the model's own head: about +30 to +40 % for chat on a 12 GB card in three engines and more for code, +15 % on a GTX 1660 SUPER with a 32K window, but only 0 to 9 % on the one real GTX 1660 at 256K.
Use `--mtp 1` on the 6 GB cards and `--mtp 2` on the RTX 3060; for code the next step is our own SpecFit patch, which an engine rule mostly holds at one draft until `STRATA_MTP_ADAPT=0` is set with it.
DFlash2 does not pay in RustingStrata: on an RTX 3060 it wrote 24 to 75 % slower than `--mtp 2`, and the "190 tok/s" of another engine were 128 tokens of code in a 4,096-token window.
On 6 GB the card's own computing is the limit as long as the other experts fit in RAM, so handling them better can bring about 13 % at most (my estimate); with 16 GB of RAM drafts were never compared with no drafts, and where experts come from the SSD they lost speed in another engine.

## Findings

### 1. Draft files for Qwen4-35B-A3B

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 1 | Qwen's updated head (7 December) is built into every Unsloth file. Kept at place 1 / 2 / 3: 85 / 68 / 54 %, before 87 / 49 / 16 %. That is 3.07 instead of 2.51 tokens a step, also with the 1- and 2-bit files. So it helps from the second draft on, not with one. Speed on a server card (B200, llama.cpp, UD-Q4_K_XL, chat, code and maths, greedy, all on the card): none 146.6, old 192.1, new 220.8. `graft_mtp.py` repairs an older file in place. | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/README.md | about 7 Dec 2026 | primary | high for the share kept; the speeds say nothing about small cards |
| 2 | Size of the head: 0.49 GB in the GSQ-RCO files. Strata needs 521 instead of 923 MB for it when its experts are packed as Q4_0, which is room for 291 more UD-IQ3_XXS experts, and as many drafts are kept (87.3 against 87.0 %, RTX 5090). | https://github.com/Niko1221/strata docs/QWEN4_35B.md l. 244, 435 (local) | 7-8 Dec 2026 | primary | high |
| 3 | In RustingStrata the head's 256 experts share the room of all others, chosen by use, and missed ones go to a CPU worker of its own. Its window takes about 277 MB at 256K (q8), 40 MB with our patch 15. Every further draft needs one more copy of the recurrent state on CUDA, about 66 MB. | https://github.com/RustingStudio/RustingStrata src/gpu_model.rs l. 1436-1455, src/backend.rs l. 962 (local); RUSTING_PATCHES.md | 27-28 Dec 2026 | primary (source) | medium: read in the source, sizes calculated |
| 4 | RadixArk DFlash2: 395 M parameters, 790 MB in BF16, Apache-2.0 (as Strata's document says), up to 7 drafts, looks back 2,048 tokens. Tokens a step by its card, greedy: HumanEval 4.93, GSM8K 5.80, MT-Bench 3.01, own coding prompts 3.91. No speed for a small card. | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | Dec 2026, day not noted | primary | medium: the maker's own values |
| 5 | Other DFlash2 files. incoai: Apache-2.0, trained further on long texts, no numbers. nxtlvltech DBlaze-FT: Apache-2.0, GGUF of 764 / 411 / 229 MiB, agent work +14.7 % over RadixArk's on an Arc B70, chat, code and prose equal. RedHatAI: 442 M, licence not shown, kept at place 1 / 2 / 3 on HumanEval 83 / 68 / 56 %, MT-Bench 69 / 45 / 30 %, writing 64 / 39 / 24 %; it needs a learned mix of the streams that RustingStrata does not read. | https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2 ; https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B ; https://huggingface.co/RedHatAI/Qwen4-35B-A3B-speculator.dflash2 | 12 Dec 2026 (DBlaze), others Dec 2026 | primary | medium: makers' values, other cards |
| 6 | RustingStrata 1.9.1 takes: the head in the file (`--mtp N`) or from another GGUF (`--mtp-model`); DFlash and DFlash2 as GGUF or .safetensors (`--draft-model`, the head is then unused, .safetensors are converted to Q4_0 once); EAGLE3 heads; six kinds of text look-up (`--spec-type`), also beside a head. A Q8_0 DFlash2 for Qwen4 (foobarbif) loads, Sagittarius-A in MXFP4 does not. | docs/USAGE.md l. 378-421 (local); https://github.com/RustingStudio/RustingStrata/issues/456 | 27 and 15 Dec 2026 | primary | high |

### 2. What drafts bring while experts are missing on the card

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 7 | **GTX 1660 6 GB**, Ryzen 5 2600, 31 GB RAM, RustingStrata 1.9.0, UD-IQ3_XXS, window 256K in RAM: 30-32 with drafts, 28-32 without. After 5,600 tokens 32.0 against 29.4 (+9 %). | project README section 1.1 and benchmarks/gtx1660-strata/qwen4-slow-gtx1660.md (local; issue 23 of the project) | 27 Dec 2026 | primary (user) | medium: single runs, kind of text not named |
| 8 | **GTX 1660 SUPER 6 GB**, Ryzen 7 5700X, 32 GB RAM, RustingStrata 1.8.8, window 32K, greedy, four chat prompts of 400 tokens, 0 / 1 / 2 / 3 drafts: UD-IQ2_XXS (18 % of the experts on the card) 51.2 / 59.6 / 59.4 / 59.5 (+16 %); UD-Q2_K_XL (10 %) 42.1 / 48.4 / 45.0 / 40.9 (+15 %). | commit 85efc639 in PR 592, still open (local) | 21 Dec 2026 | primary | high |
| 9 | Same card, 1.8.2, UD-IQ2_XXS, 0 to 4 drafts: short chat 46.8 / 54.1 / 53.6 / 52.0 / 48.5; after a 28K prompt 45.4 / 48.6 / 47.5 / 45.8 / 44.9 (+7 % with one). | commit 0dd41bfa (local) | 10 Dec 2026 | primary | high |
| 10 | **NVIDIA L4 held to 12 / 8 / 6 GB**, RustingStrata 1.8.8, UD-IQ4_XS, same test as row 8: none 54.8 / 43.7 / 38.7; one draft 71.7 / 53.4 / 44.8 (+31 / +22 / +16 %); two 77.7 / 56.0 / 46.5 (+42 / +28 / +20 %). | commit 85efc639 (local) | 21 Dec 2026 | primary | high for the ratios; an L4 is not an RTX 3060 |
| 11 | **RTX 3060 12 GB**, NInfer-all, GSQ-RCO IQ3_XXS Uncensored, window 8K, greedy, same text, up to 6 drafts with a stop and text look-up, 61 % of the experts on the card; chat / code / edit / table: 74.2 / 76.6 / 65.0 / 69.8 -> 100.5 / 102.9 / 145.7 / 118.0 (+35 / +34 / +124 / +69 %). **RTX 3060 8 GB** (26 % on the card): 55.6 / 56.0 / 47.0 / 55.0 -> 73.8 / 73.0 / 89.5 / 82.2 (+33 / +30 / +90 / +49 %). | https://github.com/iamwavecut/ninfer-all docs/recipes.md l. 316-342 (clone) | 26 Dec 2026 | primary | high for these cards; another engine, and it holds 11.3 GiB of experts in RAM |
| 12 | **RTX 3060 12 GB**, NInfer-all release 2026-12-26.17, UD-IQ4_XS, window 96K, greedy: chat 72.0 -> 93.0 (+29 %), code 69.2 -> 119.4 (+73 %), maths 74.0 -> 141.1 (+91 %); after 4,513 tokens 62.2 -> 103.6 (+67 %), after 26,290 tokens 62.5 -> 96.8 (+55 %). | docs/performance/field-reports.md, "Two home servers" (clone) | 26-28 Dec 2026 | primary | high; another engine |
| 13 | **RTX 3060 12 GB**, Strata, GGUF: none 61, three drafts 71 with a 1.95 GB head and 86 (+41 %) with one of 923 MB, four drafts 69. An earlier test with the big head: 66 -> 59. | terminal/strata_control/qwen4_fit.py l. 880 and 1077 (local) | 4-5 Dec 2026 | primary | medium: numbers in code comments, file and text not named |
| 14 | **RTX 3060 12 GB**, RustingStrata. Old head, UD-Q5_K_M, 0 / 1 / 2 drafts: 57.2 / 61.1 / 37.1. New head, GSQ-RCO IQ3_XXS, window 512K, `--mtp 2`, 5,865 of 10,496 experts on the card, 32 GB RAM: code 70, prose 66, tool call 67; 90-93 % kept on code. No run without drafts. | docs/BENCHMARKS.md l. 179 (local); issue 456 (URL in row 6) | 4 and 15 Dec 2026 | primary | medium: one PC each |
| 15 | **Turing**: Quadro RTX 8000 with all experts on the card, NInfer-all, 3-bit file: story 109.3 -> 141.8 (+30 %), code 109.5 -> 131.2 (+20 %). On the RTX 2080 Ti with experts in RAM drafts were not measured. | docs/qwen4-validation.md l. 398-414 (clone) | 27-28 Dec 2026 | primary | medium: the closest there is to an RTX 2060 |
| 16 | **Experts from the SSD**: there NInfer-all drafts only when asked, because drafts cost more reads than they save. Measured with a larger model (DeepSeek-V4.1-Flash, RTX 4090), code / prose / after 4K / after 64K: 12.4 / 14.1 / 14.4 / 9.9 without, 9.7 / 9.5 / 9.3 / 11.2 with. | docs/recipes.md l. 287, docs/deepseek-execution.md l. 242 (clone) | Dec 2026 | primary | high there; for Qwen4 with 16 GB of RAM only a warning |

### 3. How many drafts

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 17 | Stopping in time matters as much as the head. NInfer-all, RTX 3090, prose: 3 drafts without a stop 155.5, no drafts 161.8, with a stop below 50 % certainty 176.6. Experts in RAM: 3 drafts and stop 0.5 = 204.0; 4 and 0.8 = 209.9; 6 and 0.9 = 214.0. | docs/qwen4-performance.md l. 66-70, 334-341 (clone) | 15 Dec 2026 | primary | high |
| 18 | RustingStrata has no such stop for the head or DFlash2. Its only brake: while experts are missing, `--mtp 2` to `4` means **one** draft unless 11 of the last 12 steps had a hit. With 77 to 87 % hits that is so in about 20 to 50 % of the steps (my estimate). | src/gpu_model.rs l. 780-797, 5340-5362 (local) | 27 Dec 2026 | primary (source) | high for the rule, medium for the share |
| 19 | Our SpecFit (patches 01 and 08) is a better stop: it uses the head's certainty and the measured time of each length. But it runs after that rule, so it mostly has one draft to choose from. `STRATA_MTP_ADAPT=0` switches the rule off. `rusting tune` tries SpecFit with the rule on, and that switch only on top of the winner, so the pair is missed if SpecFit loses. | patches applied to 1.9.1 and read (`spec_step_with` in src/gpu_model.rs); scripts/launchers/rusting.py l. 244-263; scripts/launchers/rusting_tune.py l. 546, 562 | 28 Dec 2026 | primary (source) | high; nothing was run |
| 20 | `STRATA_MTP_ADAPT_THRESH=7,5` is the engine's own softer rule (3, then 2, then 1 draft). Its author: 10 to 21 % faster with `--mtp 3` on sampled thinking after 14K tokens, RX 6750 XT 12 GB, IQ3_XXS, about 69 % of the experts on the card. Our tuner leaves it out as "slower or no use". | https://github.com/RustingStudio/RustingStrata/pull/424 ; scripts/launchers/rusting_tune.py l. 100 | 13 Dec 2026 | primary | medium: one sentence without a table, and the maintainer could not repeat it |
| 21 | Strata's counterpart of SpecFit (`STRATA_SPEC_COST=1`), Qwen4 with all experts on the card (R9700, RTX 5090): -2 to +6 %, mixed with IQ3_XXS. | docs/QWEN4_35B.md l. 465-487 (local) | 7 Dec 2026 | primary | high; says little about missing experts |

### 4. DFlash2 on small cards

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 22 | **RustingStrata 1.8.4, RTX 3060 12 GB**, GSQ-RCO IQ3_XXS, window 512K: DFlash2 (Q8_0) code 36-53, prose 24-33, tool call 17-27, against 70 / 66 / 67 with `--mtp 2`. 13 to 54 % kept. It took 1.8 GB, so 4,362 instead of 5,865 experts were on the card. | issue 456 (URL in row 6) | 15 Dec 2026 | primary | high for 1.8.4. Since then at most three drafts while experts are missing; not measured again |
| 23 | Reasons in the source, still there in 1.9.1: (a) it reserves room for the whole window although the draft looks back 2,048 tokens: about 1.1 GB at 512K, 0.7 GB at 256K with q8, where less than 10 MB would do; (b) it gets a layer's finished output averaged over the four streams, while Qwen4 drafts are trained on the next layer's input; (c) no stop at low certainty. By my estimate the lost experts cost only about 4 % a token, so the wide check is the larger part. | src/gpu_model.rs l. 1558, 1641, 4515; src/cuda/kernels.cu l. 5147; Strata engine/include/strata/core/tap_plan.hpp (all local) | 27 Dec 2026 | primary (source) | high that it is so; low for what each costs, as the share kept in row 22 is not clearly below row 24 |
| 24 | **qwen4_fast, RTX 3060 at 120 W**, GSQ-RCO IQ3_XXS, window 64K, always 7 drafts, greedy, same text: prose 44.5 -> 32.1, code 71.5 -> 97.5, JSON 49.5 -> 82.1, edit 61.1 -> 128.8. With thinking 43.8 -> 40.9, 53.3 -> 56.1, 47.5 -> 56.2, 53.4 -> 79.1. A check costs 3.3 to 3.8 plain steps. The advertised 177.9 is HumanEval in an 8K window. | https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast ; github.com/chenwainuo/qwen4_fast benchmarks/multi_gpu/rtx3060/full_run.log (clone) | 8 Dec 2026 | primary | high |
| 25 | **Betelgeuse's "190"**, RTX 3060: GSQ-RCO IQ3_XXS, one code prompt, 128 tokens, window 4,096, three runs 195.3 / 181.5 / 190.0; 66-69 without drafts. In a run of that kind every draft was right (55 of 55). In its 512K set-up after 8K tokens: 128.9. With UD-IQ4_XS: 63 without, 105 with drafts of changing length, 151 peak. | github.com/betelgeuse-ai/betelgeuse research/qwen4/q3.19 to q3.21, docs/benchmarks.md (clone) | Dec 2026 | primary | high that the conditions are this narrow |
| 26 | A user of Betelgeuse 0.10.0 with an **RTX 3080 12 GB**, UD-IQ4_XS, window 16K, 512 tokens: code 69-72 -> 73-80, prose 67-72 -> 74-80, 53-56 % kept. With only 274 MiB of video memory free about half as fast as without (40 -> 18-25). | https://github.com/betelgeuse-ai/betelgeuse/issues/43 | 15 Dec 2026 | primary | high |
| 27 | NInfer-all, RTX 3090, experts in RAM, UD-IQ4_XS, none / head / DFlash2: code 135.7 / 193.9 / 225.9 (+17 % over the head), prose 139.2 / 174.2 / 163.4 (-6 %). With all experts on the card the head was also faster for stories, sampled prose, script edits and after 4K to 127K tokens, so the engine stays with it. | docs/qwen4-drafting.md l. 226-300 (clone) | 4-12 Dec 2026 | primary | high |
| 28 | JetBrains, their version of Strata, agent work: 3.9 tokens a step with DFlash2, 2.5 with the built-in head. RTX 4070 SUPER 12 GB, UD-Q3_K_XL: up to 167 on code. | https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local/ | 17 Dec 2026 | primary (vendor) | medium: best values |

### 5. Experts that are not on the card, while writing

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 29 | The most used experts cover most look-ups: 1,871 experts (18 %, what our patches plan for 6 GB at 256K) 64 %; 2,453 (24 %) 72 %; 4,362 (43 %) 88 %; 5,865 (57 %) 95 %; 7,200 (70 %) 98 %. Missed: 114 / 90 / 39 / 17 / 6 of 320 a token. | profiles/expert_profile_q4ep.bin of qwen4_fast (19.1 million counted look-ups, clone), my calculation | 8 Dec 2026 | own arithmetic on primary data | medium: fixed places, one mix of texts. Here the top 10 % and the top half do 50 and 92 % of the work, in another count 37 and 89 % (agent 2's notes, row 23). JetBrains names 93 % at about 45 % with places that adapt |
| 30 | On 6 GB even no miss at all would bring only about 13 %: on the GTX 1660 SUPER 333 / 1,825 / 2,453 experts on the card gave 37.6 / 42.7 / 44.3, which fits about 30 us a missed expert. Only while all experts are in RAM: reads from the SSD come on top. | docs/USAGE.md l. 298-306 (local), my estimate | Dec 2026 | own estimate | low to medium: the first step also moved the window into RAM |
| 31 | Who computes the misses depends on the PC. Strata, RTX 3060, Flash-Next IQ3_XXS: x1.30 when 20 instead of 55 % of them went over PCIe (CPU 32-37 us an expert). On a real **16 GB PC** (RTX 3060, PCIe 3.0, Ryzen 5 3600, Qwen4 as Strata's 2-bit Compact) the measured split settled at 75 % over PCIe: 67.0 / 70.8 / 67.9 (short / 4K / 16K) against 58.4 / 65.2 / 59.0 with all over PCIe. RustingStrata computes all misses on the CPU; its own PCIe share (`--host-share`) needs the whole model in RAM and was slower in every test, also for a user with an RTX 2070 SUPER and a GTX 1660 SUPER (72-79 -> 17-27; agent 2's notes, row 10, not opened by me). | Strata docs/DETAILS.md l. 1856, engine/src/program/generate.cpp l. 13480; RustingStrata docs/USAGE.md l. 387 (all local) | Nov to Dec 2026 | primary | high for each engine |
| 32 | Which experts stay. RustingStrata: 16 swaps every 16 tokens, only if the newcomer's count is 1.5 times the other's plus 2, no age. NInfer-all compared that factor with counts divided by the time since the last use: 18 to 29 % fewer misses (Qwen3.6 with 160 experts a layer), but only 4 to 5 % more speed (RTX 3090, 4090). Swaps every four steps, 32 / 64 / 128 / 256, copied beside the next step: Qwen3.6 207 / 216 / 220 / 215, Flash-Next 149 / 170 / 184-189 / 194. | src/expert_cache.rs l. 873-905, src/gpu_model.rs l. 6304 (local); docs/flash-experts.md l. 84-147 (clone) | 24 Dec 2026 | primary | high there; medium for us, with 16 GB of RAM more swaps can mean more SSD reads |
| 33 | GTX 1660 of row 7 with Strata: new experts one step later (`STRATA_ADAPT_LAG=2`) 28.4 -> 31.7; likely experts read ahead into the CPU's cache (`STRATA_L3_PF=1`) 21.5 instead of about 31. Our patch 11 (`STRATA_SWAP_DEFER=1`) does the first in RustingStrata. | project README section 1.1, table of `strata tune` (local; issues 30, 31, 39 of the project) | 28 Dec 2026 | primary (user) | low: equal settings varied between 17 and 32 on that PC |
| 34 | The same read-ahead brought +5.8 to +6 % on an RTX 3090 with a Ryzen 9 5950X (Flash-Next). RustingStrata's nearest switch, `STRATA_MOE_PREFETCH=1`, only hints the card's cache: -1.9 to -2.2 % on a V100. | Strata docs/DETAILS.md l. 1337, 1780; RustingStrata docs/V100-results.md l. 920 (local) | Nov to Dec 2026 | primary | high, one machine each |
| 35 | Copied misses stay on the card (`STRATA_ADAPT_FETCH=2`): +10.2 % with 16 % of the experts on the card (RTX PRO 5000, hits 54-61 -> 71-78 %), -5.6 % with another file. | Strata docs/DETAILS.md l. 1332 (local) | Nov to Dec 2026 | primary | medium: differs by file |
| 36 | A prompt should not move experts. RTX 5070 12 GB, NInfer-all, Qwen3.6, eight chats in turn: 148.8 if it moves none, 143.5 if its last 64 tokens do, 138.8 if all do. RustingStrata lets a prompt exchange up to 10 % of the places; `STRATA_PREFILL_PROTECT=strict` forbids it. Our tuner tries only the opposite (`0`). | docs/flash-experts.md l. 143-157 (clone); src/expert_cache.rs l. 800-828 (local) | 26 Dec 2026 | primary | high there, medium for us |
| 37 | A 1 GiB buffer in RAM for experts that leave the card, filled while PCIe is idle: on average +16 % on 16 GB and +29 % on 12 GB cards against Strata's mode for little RAM, with about 10 GiB less RAM. | JetBrains post (URL in row 28) | 17 Dec 2026 | primary (vendor) | medium: own version, own test |
| 38 | A counted start list for Qwen4 instead of an even start: +4 to +30 % on a 12 GB card (Strata). RustingStrata learns its own list and keeps it in `~/.cache/rusting_strata`, so it would only help the first replies. | Strata docs/SETTINGS.md, `STRATA_QWEN4_STRP_PROFILE` (local) | Dec 2026 | primary | medium |
| 39 | Reading each expert once per check on the card. Strata does it: RTX 3060, IQ3_XXS, 78 / 132 / 143 / 162 us for 1 / 2 / 3 / 4 tokens **if** they share 20 experts. RustingStrata reads per token. With random picks the method was no faster from 2 tokens on (same card, Betelgeuse's test), two real tokens share about one expert in five, and grouping two tokens was slower on an Arc A770 (47.8 against 51.6). | Strata docs/EXPERTDEC.md; RustingStrata src/cuda/kernels.cu l. 1439, commit c70f9a82 (local); betelgeuse research/qwen4/q3.22 (clone) | Dec 2026 | primary | high for the parts; for us I guess a few percent |
| 40 | **Changes answers:** preferring experts on the card. Strata, factor 1.5, RTX 3060 12 GB, Flash-Next IQ3_XXS: story 46.2 -> 53.1, code 45.7 -> 62.5, but 4.5 instead of 5.6 of 10 agent tasks solved, and loops; not the default since 29 October. NInfer-all, RTX 4080, Qwen3.6: +13.4 % speed for 1.3 % worse perplexity, +29.1 % for 14.1 %. | Strata docs/release-notes-0.2.7.md, docs/DETAILS.md l. 1352, 1642 (local); ninfer-all docs/options.md l. 948 (clone) | Oct to Dec 2026 | primary | high |
| 41 | **Changes answers:** leaving out weak missing experts. Strata, RTX 3060, IQ3_XXS: x1.10 story, x1.20 code, x1.24 after 6K; off by default since 0.2.17. RustingStrata `--tail-skip 6`, GTX 1660 SUPER, Qwen3.6: +6 %, another first choice at 5 % of the places. | Strata docs/DETAILS.md l. 1855 and "Route tail skip"; RustingStrata docs/USAGE.md l. 231 (local) | Nov to Dec 2026 | primary | high |

**What Strata does here that RustingStrata lacks**

| In Strata | Measured | RustingStrata 1.9.1 | Our patches |
|---|---|---|---|
| a stop for drafts (`--spec-min-p 0.5`), length by cost (`STRATA_SPEC_COST`) | 17, 21 | no (18) | 01 and 08, held back (19) |
| misses split between CPU and PCIe by measured speed | 31 | all on the CPU | none |
| new experts one step later | 33 | no, swaps before the next token | 11 |
| copied misses stay on the card | 35 | no | none |
| next layer's likely experts read into the CPU's cache | 33, 34 (they disagree) | no | none; 12 fetches the rows of one expert ahead |
| counted start list for Qwen4 | 38 | learns its own | none |
| each expert read once per check on the card | 39 | no | none |
| DFlash2 with the right input, a fixed small window and a stop (0.35) | - | no (23) | none |
| two cards without double experts (docs/DISJOINT_EXPERT_CACHE.md) | only for two cards | - | - |

### 6. Papers of November and December 2026 that are not in known.md

None was measured on a GTX 16, an RTX 20, an RTX 3060 or any 6 GB card.

| # | Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|---|
| 42 | **KEEP** (changes answers): reads the prompt with the full model, then picks the experts the reply may use, so writing never touches the SSD. At least 99 % of the accuracy with half of the experts, 90-97 % with a quarter; coding tasks with Flash-Next as good with half, 79.8 -> 71.2 with a quarter. RTX 5090 and 62 GB RAM: Flash-Next two to three times llama.cpp, Qwen3.6-35B only slightly ahead of FreeToken. For 16 GB of RAM the idea is interesting: half of our experts are about 6 GB. Code public. | https://arxiv.org/abs/2611.36547 (passages read) | 26 Nov 2026 | primary | high for what it says; nothing on small cards |
| 43 | **APRO-MoE** (changes answers): a small version of every expert in RAM, only the refinement from the SSD. 2.1 to 2.6 times the fastest other engine for one request, within 0.3 points on two tests. Qwen3.5-122B and -397B, 32-84 GB of video memory, 70-252 GB RAM, CPU kernels for AVX-512, own file format. | https://arxiv.org/abs/2612.16084 (passages read) | 10 Dec 2026 | primary | high; not for a home PC, a Ryzen 7 5800X has no AVX-512 |
| 44 | Qwen4-35B-A3B on one H100: the built-in head brings one user 15 to 88 % in vLLM, SGLang and TokenSpeed, nothing in llama.cpp. Three drafts were never faster than two. | https://arxiv.org/abs/2612.17856 (abstract) | Dec 2026 | primary | medium: abstract, all on the card |
| 45 | SpecRouter: a tiny predictor chooses at each step the cheapest source of drafts (text, small model, tree). 24 to 30 % over the best single one, 8B models on A40 and H200, greedy text unchanged. | https://arxiv.org/abs/2612.00644 (abstract) | Dec 2026 | primary | medium: abstract, nothing in RAM |
| 46 | What "exact" means: checking four guessed tokens at once changed 60 % of 150 greedy texts (Qwen3-0.6B, BF16), always where two tokens were nearly level. | https://arxiv.org/abs/2611.27554 (abstract) | Nov 2026 | primary | medium: small model |
| 47 | No use here: RankServe 2611.31869 (needs compressed files), CAPE-MoE 2612.24005 (needs new training), BudgetSpec 2612.17739 (64 users), 2612.40254 (drafts from a second, low-bit set of experts), 2612.38926 (552B model on two P40), 2611.36634 (diffusion models). | https://arxiv.org/abs/ plus the number (abstracts) | Nov to Dec 2026 | primary | medium: abstracts |

## What to do on which card

**The one or two steps that give the most, all exact**

| Card | Prose | Code and edits |
|---|---|---|
| **GTX 1660 6 GB** | `--mtp 1` (measured 0 to 9 % at 256K, 15 to 16 % at 32K: rows 7-9), then step 4 | `--mtp 1` with text look-up for edits (step 3), then step 2 |
| **RTX 2060 6 GB** | the same. On this card there is only one short run, 54.3 -> 82.4 with `--mtp 3`, in which every draft was right (agent 2's notes, row 1); row 15 also speaks for drafts | the same |
| **RTX 3060 12 GB** | `--mtp 2` (+29 to +42 %: rows 10-13), then step 2 | step 2 with `--mtp 4` (+73 % in another engine with such a stop: row 12), then step 3 |

**Exact.** With an asterisk: the same experts are used, but moving one between CPU and card can tip a near tie.

| Step | What | Cards | Expected effect | Effort |
|---|---|---|---|---|
| 1 | `bin/bun-engine rusting run --mtp 1` (6 GB) or `--mtp 2` (12 GB). For two drafts and more the file needs the head of 7 December, else `graft_mtp.py` (row 1) | all | see above | setting |
| 2 | SpecFit without the engine's rule: `rusting run --specfit --mtp 4 --set STRATA_MTP_ADAPT=0`; on 6 GB `--mtp 3`. Better: in patch 01, `spec_step_with`, set `adaptive` to false when SpecFit is on, and let `rusting tune` try it that way (row 19) | all, most on the 3060 and for code | NInfer-all with such a stop: code +73, maths +91 % on a 3060; +30 % code on 8 GB (rows 11, 12). RustingStrata: not measured | setting; patch: one condition; tuner: one line |
| 3 | Edits and answers that repeat the prompt: `--bridge` or `--spec ngram-mod`, no video memory | all | edits +90 to +124 % with head, stop and look-up together (row 11) | setting |
| 4 | More swaps, but late: `STRATA_SWAP_DEFER=1` **with** `STRATA_ADAPT_EVERY=4`, then `STRATA_ADAPT_SWAPS=64`. As a group, because 64 experts are about 77 MB, 6 ms on PCIe 3.0, which would hold up the next token without patch 11 | 6 GB first | +12 % for the late swaps in Strata on a GTX 1660 (row 33, uncertain); +6 % from 32 to 128 swaps (row 32) * | setting; tuner: add the group |
| 5 | `STRATA_PREFILL_PROTECT=strict` | all, chats with long prompts | +4 to +7 % elsewhere (row 36) * | setting; tuner: add it |
| 6 | If step 2 fails: `--mtp 3` with `STRATA_MTP_ADAPT_THRESH=7,5` | 12 GB first | +10 to +21 % (row 20) | setting; take it off the tuner's list of left-out switches |
| 7 | With 16 GB of RAM: test drafts also after a long chat and watch the reads (`/proc/diskstats`). My estimate for a 6 GB card: 1 read from the SSD a token if 8 GB of RAM stay free for experts, 8 with 6 GB, 25 with 4 GB. For the 3060 almost none | 6 GB | fewer drafts or none if experts come from the SSD (row 16) | measuring |
| 8 | Engine: put age into the choice of experts (row 32), and let the head's own experts count more, as PolyStrata's `--draft-cache-boost` does | all | +4 to +5 % elsewhere for the first; +5 % in the median on two RTX 2060 for the second (agent 2's notes, row 9) * | small to medium |
| 9 | Engine: small RAM buffer for experts that leave the card (row 37). First compare `STRATA_COLD_KEEP=1` with `STRATA_NO_PAGEOUT=1`, which the tuner has | 16 GB of RAM | up to +29 % against another low-RAM mode | medium |
| 10 | Engine: DFlash2 with the right input, a small fixed window and a stop (row 23), only if step 2 leaves code too slow | 3060, code only | at best +17 % over the head on code, -6 % on prose (row 27) | medium |
| 11 | Engine: read each expert once per check from three tokens on (row 39) | 3060 | a few percent, my guess * | medium to large |

Not worth trying: DFlash2 on 6 GB (never measured, about 0.7 GB at 256K), DFlash2 on the 3060 as it is, `--host-share`, `STRATA_MOE_PREFETCH`, a port of `STRATA_L3_PF`.

**Changes answers, offer only**

| What | Cards | Effect | Cost |
|---|---|---|---|
| `--tail-skip 6` | 6 GB first | +6 % on a GTX 1660 SUPER (row 41) | another first choice at 5 % of the places |
| `STRATA_ROUTE_NEAR=1.5` (patch 08) | 12 GB first | +15 % story, +37 % code in Strata (row 40) | fewer agent tasks solved, loops; a smaller factor is safer |
| `STRATA_COPRUNE=1` (patch 07) | with drafts | known from LuckySpec, nothing new found | see known.md |

## Contradictions

- **Do drafts pay with experts on the CPU?** RustingStrata's USAGE.md l. 410 says they slow it down. Rows 8 and 10 show +15 to +42 %. Against: 65.5 -> 63.5 on an RTX 3060 Laptop 6 GB (issue 222, from known.md) and almost nothing on the GTX 1660 at 256K (row 7). The document is older than the new head and the repaired pause rule of 10 December (commit c846d42e).
- **Two drafts on an RTX 3060:** 61.1 -> 37.1 with the old head (row 14), 71.7 -> 77.7 with the new one on an L4 held to 12 GB (row 10).
- **Strata on an RTX 3060:** 66 -> 59 and 61 -> 86 (row 13). The size of the head decides: 1.95 GB against 923 MB.
- **How often the new head is right:** 85 / 68 / 54 % in Unsloth's README (row 1), about 77 / 56 / 41 % on Unsloth's documentation page (search excerpt, page not opened). Probably other texts.
- **DFlash2 or the head?** JetBrains: 3.9 against 2.5 tokens a step in agent work. NInfer-all and Strata keep the head as default; NInfer-all found it faster for edits and long prompts. Whether JetBrains compared with the new head is not stated in what I read.
- **DFlash2 on code, RTX 3060:** 190 (row 25), 128.9 (512K set-up, 8K tokens), 97.5 (64K window, row 24), 36-53 (RustingStrata, row 22). Window, length and engine explain it, not the draft file.
- **Why DFlash2 loses in RustingStrata:** the reporter blames the video memory it takes, my estimate the wide check (row 23). Not tested.
- **DFlash2 behind long prompts:** RedHatAI's card shows 4.3-4.9 tokens a step up to 1M tokens, in a test that copies facts; NInfer-all saw it fall behind the head from about 4K tokens on.
- **Reading ahead into the CPU's cache:** +6 % (Ryzen 9 5950X) against a clear loss (Ryzen 5 2600): rows 33, 34.
- **Share over PCIe:** 20 % was best on one PC with an RTX 3060, 75 % on another, and RustingStrata's own share always lost (row 31).

**Corrections to what we had**

| We wrote | Now |
|---|---|
| "Betelgeuse about 190 with DFlash2 on code" (known.md) | 128 tokens in a 4,096-token window (row 25) |
| "No hit-rate curve for Qwen4" (expert_offload.md) | row 29 |
| "How `serve` weighs past use is not documented" (expert_offload.md) | in the source: counts shrink by 5 % a round, rule in row 32 |
| Where the head's experts are computed was open (drafting.md) | row 3 |
| Tuner: `MTP_ADAPT_THRESH` "slower or no use" | its author measured the opposite (row 20) |

## Not found

- Drafts against no drafts in RustingStrata on a PC with 16 GB of RAM. Issue 656 is such a PC (GTX 1660 SUPER, 51-54 with one draft), but every draft was right there and there is no run without (agent 2's notes, row 25).
- Drafts on an RTX 2060 with ordinary text.
- RTX 3060 with the new head, with and without drafts in one test, in RustingStrata.
- DFlash2 in RustingStrata 1.9.x, and DFlash2 on 6 GB in any engine.
- What the wrong input costs a DFlash2 draft of Qwen4 (row 23 b).
- An EAGLE-type draft for Qwen4-35B-A3B, and ReaDy (one search).
- The share of kept drafts with a 3-bit file in agent chats. Unsloth found 1, 2 and 4 bits equal on its 13 prompts.
- Reddit pages were not opened.
