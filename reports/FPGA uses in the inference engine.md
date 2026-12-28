# Put the boards beside Strata, not inside

> **Note (2026-12-25):** the priority is now [3-bit models](../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

No idea found for today's bitstream makes one chat on the fastest engine faster. Strata, GPU only, is estimated at **55-79 tok/s** on the RTX 2060 + GTX 1660 (69-98 for code) and has no FPGA interface ([README](../README.md)). The largest usable gain today is a second, independent server on the boards, about **+20 tok/s with one board for a second request and 0 for the first**. The only route to a much faster single chat is the new FPGA core: estimated from simulation, it needs 3 or 4 boards, mostly pays off on code and math, and parts of it are not built. Side jobs such as embeddings, session storage or speech add no chat tok/s. **This Linux fork has never run on a real GPU, board or model file**, so every gain for this setup is a simulation or an estimate. The few real measurements come from the upstream project (one board, no GPU) or from other people's GPUs.

Labels below: **measured** (real hardware, but not this setup), **simulated** (RTL or mock boards), **estimated** (a model or arithmetic).

## The boards work on a small slice and the GPU waits

A board offers 4.5 GiB of DDR4 and about 36.47 GB/s, measured upstream, with 7.1 GB/s over PCIe ([on-board report](m4-gate-g4-onboard.md)). Four boards reach about 146 GB/s only if the work splits evenly, against 336 GB/s for the RTX 2060 alone ([estimate_tps.py](../benchmarks/estimate_tps.py)). Today's bitstream is a matrix core with no attention, delta-net or KV logic ([fpga/README](https://github.com/flufy3d/TritFabric/blob/226e6eb/fpga/README.md)).

Next to a GPU it computes the routed experts, **about 5-9 ms of an estimated 30-37 ms token**, and takes turns with the GPU in every layer ([README](../README.md)). Even free experts would stop an RTX 2060 at an estimated 36-42 tok/s on that path ([estimate_tps.py](../benchmarks/estimate_tps.py)). That is below Strata.

Inside llama.cpp the boards still help in one mode, where they compute only the experts that miss the GPU cache. With a 256K window, a new chat and a draft head (`--mtp`), the estimate is 45-57 tok/s with boards against 37-47 without. With the window full it is 35-45 against 30-38 ([README](../README.md)). The newer-engine patch behind those figures has never run. At 16K the same mode gains less: 44-57 against 40-54 with the draft head, 38-45 against 37-43 without ([estimate_tps.py](../benchmarks/estimate_tps.py)). One to three boards count the same, and Strata without any board is estimated higher than all of these.

## A second server is the gain available now

`dual --strata` runs Strata on the GPUs and the upstream ternary engine on the boards. The board server is estimated, or carried over from upstream, at **20-21 tok/s on one board, 26-30 on two and 33-38 on three**, for combined upper limits of 75-100, 81-109 and 88-117 tok/s ([README](../README.md)). The one-board figure rests on an upstream measurement of 20.4-20.9 tok/s on one board and an i7-5820K under Windows ([m6 report](m6-128k-and-hardening.md)). Two and three boards are estimates, multi-card has not run on real boards, and no four-board figure exists ([multicard.md](../docs/multicard.md)).

The sum counts two requests, not one chat. Both servers share CPU and RAM by an unknown amount, about 43 GiB of RAM keeps everything resident, and the ternary model answers worse than the 3-bit one ([README](../README.md)). It suits a background agent.

Dense models are the other place where boards earn their keep. Muse Glimmer 30B does not fit the GPUs, so the boards replace slow CPU memory. Estimates at 16K go from 3.1-5.3 tok/s without boards to 4.9-5.0, 6.7-6.8, 8.0-8.2 and 9.1-9.3 with one to four boards and the CPU taking a share ([estimate_tps.py](../benchmarks/estimate_tps.py), [muse.md](../docs/muse.md)). The one-board case lies inside the no-board range, so only two or more boards give a clear gain. This does nothing for Qwen4.

## The new core is the one large bet

The new core moves the whole 40-layer model onto the boards and checks up to 8 drafted tokens per pass over the weights. Its main blocks are simulated, while sparse attention, the output unit, the sequencer, shell changes and the GPU helper program are missing ([design notes](../docs/new-fpga-core.md)). All figures below are estimates from simulated cycle times at 16K ([estimate_newcore.py](../benchmarks/estimate_newcore.py)).

| Setup | Prose | Code | Math |
|---|---:|---:|---:|
| Strata, no boards (estimated, 256K window) | 55-79 | 69-98 | no figure |
| 4 boards, RTX 2060 drafts | 45-57 | 82-101 | 121-150 |
| 4 boards, both GPUs also compute hot experts | 56-73 | 112-146 | 166-217 |
| 3 boards, same | 46-60 | 93-121 | 138-179 |
| 2 boards, same | 35-44 | 71-90 | 105-134 |

The text type matters because the model assumes 1.8 accepted tokens per step of 8 for prose, 3.9 for code and 5.8 for math, figures measured by others. Without any drafts, four boards give an estimated 39-48 tok/s. The result is sensitive to memory: at 60 % of the DDR4 speed, the four-board code figure falls from about 94 to 62 ([estimate_newcore.py](../benchmarks/estimate_newcore.py)). Today's design closed timing at 175 MHz, not the 200 MHz simulated ([fit report](m4-wp22-rtl-fit.md)).

Two cheap tests decide whether to continue: a probe bitstream must reach at least 30 GB/s on a real board, and two boards must exchange data in under 10 us ([README](../README.md)). Both need hardware, and the probe needs a paid Quartus build.

## Smaller ideas give little or nothing

**Sparse-attention index search on the boards** is the one new single-chat candidate, and it is weak. At a full 256K window Strata's search costs an estimated 3.5 ms of a 26.0 ms step ([estimate_strata.py](../benchmarks/estimate_strata.py)). My arithmetic: 336 MB of index read once takes 9.2 ms on one board and 2.3 ms on four. So four boards save at most 1.2 ms, **at most about +5 % (roughly +2-3 tok/s on 48-69)**, before round trips and engine limits, and one or two boards are slower than the GPU. It needs new RTL and a Strata interface that does not exist. TritFabric sizes the index at about half that, and the two sizings are unreconciled.

**A draft model on the boards** could at best remove the 2.2 ms draft step from an estimated 22.5 ms, **an upper bound of about +8 %** ([estimate_strata.py](../benchmarks/estimate_strata.py)). My arithmetic puts one DFlash2 pass at 8 bit at 11 ms on one board and 2.7 ms on four, plus attention logic that does not exist. Its native BF16 format is the core's slowest ([prefill report](m5-prefill-adr0007-g5.md)). A measured study of FPGA drafting on far larger cards reports only 1.01-1.12x on a U280 ([HeteroReason](https://arxiv.org/html/2609.28717)).

**Draft-free n-gram speculation** with batched checking is real: upstream measured 30.35 tok/s against about 20.87 on copy-heavy text, and 0.94-0.98x on ordinary text, on one board without a GPU ([live report](m5-live-heterogeneous.md)). Its value next to a GPU is unknown. **Long-prompt reading** on the boards is equally open, with my range at 0.8-1.5x of GPU-only speed. Bantam's GPU-only run took about 14 minutes for 213K tokens ([README](../README.md)), and the split between GPU computing and expert uploads is unmeasured.

The rest does not raise tok/s. The output layer would take an estimated 2.9 ms on four boards against 1.3-1.9 ms on a GPU, and moving KV cells over PCIe is slower than reading them locally. The 13 GiB n-gram table costs only 0.4 ms per token when warm ([G3 report](m3-host-engine-g3.md)), so board memory would free RAM but not add speed. Sampling and grammar checks are small branchy CPU work whose time nobody has measured. Embeddings, vision, speech and guard models either run well enough on a CPU or need missing convolution and attention logic. For vision, four boards might cut a 1280x800 picture from a measured 14.4 s on CPU to an estimated 8 s ([server.md](../docs/server.md)). A better bitstream for the same expert job is already rejected: about +12-14 % for Muse and 9-17 % for 3-bit experts with 3-4 boards, for weeks of work ([README](../README.md), [bitstream decision](../docs/bitstream-decision.md)). The decision file's tables and its correction note disagree on some of these percentages.

## Conclusion

The useful question has changed from "which stage can the FPGA take over?" to "what can it do while the GPU does not wait for it?". Independent work (a second server) pays now. Turn-taking inside a layer mostly loses to a GPU-only engine. The one design that could beat Strata moves nearly the whole step to the boards and leans on accepted drafts, so it is a code accelerator more than a chat accelerator.

Order of work: measure Strata on the real GPUs first, then try one board as a second server, then run the two new-core gate tests. Buying or wiring four boards before those results would rest on estimates alone. A GPU plus three boards already needs four PCIe slots, and two GPUs plus four boards need six ([README](../README.md)).

## Ranked ideas for the README TODO

Effort: S = days, M = weeks, L = months (rough judgement). Confidence is in the tok/s figure for this setup. "New" marks ideas the README TODO does not list yet.

| # | Idea | Boards | tok/s benefit, single chat unless stated | Basis | Effort | Confidence |
|---|---|---|---|---|---|---|
| 1 | Second server (`dual --strata`), already listed | 1 / 2 / 3 | first chat 0; second request +20-21 / +26-30 / +33-38 | 1: upstream measured without GPU; 2-3: estimated | S (built) | medium for 1 board, low for 2-3 |
| 2 | New core + GPUs compute hot experts, listed | 3 / 4 | 55-79 -> 46-60 / 56-73 prose; 69-98 -> 93-121 / 112-146 code | estimated on simulation; GPU program missing | L | low |
| 3 | New core, GPU only drafts, listed | 4 | 55-79 -> 45-57 prose; 69-98 -> 82-101 code | estimated on simulation | L | low |
| 4 | Boards compute cache misses (llama.cpp, newer engine, `--mtp`) | 1-3 | 37-47 -> 45-57 (256K new chat); still below Strata | estimated; patch never run | S-M (built) | low |
| 5 | Muse: boards + CPU share, listed | 1-4 | 3.1-5.3 -> 4.9-5.0 / 6.7-6.8 / 8.0-8.2 / 9.1-9.3 (Muse only) | estimated; boards simulated | S (built) | low |
| 6 | New: lossless n-gram speculation with batched check | 1+ | no estimate with GPUs (no-GPU: 20.87 -> 30.35, copy-heavy text only) | upstream measured | M | low |
| 7 | New: long-prompt reading on boards | 4 | no decode gain; prompt speed 0.8-1.5x | estimated | M-L | very low |
| 8 | New: sparse-attention index search (Strata, full 256K) | 4 | at most about +5 % (+2-3); negative with 1-2 | my estimate | L | very low |
| 9 | New: draft model (DFlash2) on boards | 4 | at most about +8 %, likely about none | my upper bound | L | very low |
| 10 | Better bitstream, experts only, listed as not worth it | 1-4 | +9-17 % UD-IQ3 with 3-4 boards, +12-14 % Muse (llama.cpp paths) | estimated | L | low |
| 11 | New: parked sessions or n-gram table in board DDR4 | 1-4 | none (capacity; about 13 GiB RAM freed by the table) | estimated | M | medium that it is none |
| 12 | New: side services (embeddings, vision, speech) | spare board | none for chat | estimated | M-L | medium that it is none |
| - | Not worth listing: output layer, KV offload, sampling/grammar, router prediction | - | none or negative | estimated | - | medium |

**Correction, 25 December 2026:** the board server of `dual` was counted too fast for two and three boards. With the speeds measured on a real board it is 15-21 tok/s with one,
18-24 with two, 20-27 with three and 22-28 with four boards, if it gets half of the CPU ([calculation](../docs/multicard.md#speed-estimate)).
