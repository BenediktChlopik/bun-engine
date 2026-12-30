# Repo inventory: FPGA uses in the TritFabric Linux inference engine (state: HEAD 865b4f4, 2026-12-25)

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Labels used below: **[M-up]** measured on one real board by the upstream project (Windows host), not by this fork; **[M-other]** measured by third parties on GPUs; **[SIM]** simulation; **[EST]** model or arithmetic; **[DOC]** datasheet or documentation. This fork has run nothing on a real board or GPU ([README](../../README.md)).

## 1. What are the board's resources and links?

### Takeaway
Each board has 4.5 GiB of DDR4 at 36.47 GB/s, 427K ALMs, 1,518 DSPs and a PCIe Gen3 x8 link at about 7.1 GB/s with a 2.7 us doorbell round trip. No board-to-board link is in use; the planned exchange goes over PCIe and has not been measured.

### Cited Findings
- Card: Microsoft 1768 / Catapult v3, Arria 10 10AXF40GAA (10AX115 class): 427,200 ALMs, 1,518 DSPs, 8.4 MiB on-chip SRAM, 4.50 GiB DDR4 (72-bit raw), 36.4 GB/s [DOC] — [fpga/README](https://github.com/flufy3d/TritFabric/blob/226e6eb/fpga/README.md)
- On-chip SRAM = 2,713 M20K (6.8 MiB) + 1.6 MiB MLAB; 48 transceivers [DOC] — [g0-hardware](../../reports/g0-hardware.md)
- DDR4: 2 channels of DDR4-2133; 5 GiB physical, 4.5 GiB reachable, 4 GiB of it data if ECC is on [DOC] — [g0-hardware](../../reports/g0-hardware.md)
- Sustained DDR4 read 36.47 GB/s (95 % of the 38.4 GB/s EMIF peak); gated reads 33.6-36.5 GB/s [M-up] — [m4-gate-g4](../../reports/m4-gate-g4-onboard.md)
- PCIe: Gen3 x8 endpoint; 60 MiB loopback 7.07-7.10 GB/s each way; OP_NOP round trip median 2.70 us, p99 3.0 us [M-up] — [m4-gate-g4](../../reports/m4-gate-g4-onboard.md)
- The edge connector is x16 physical with two independent x8 Gen3 endpoints; the x8 slot use drives only the first [DOC] — [g0-hardware](../../reports/g0-hardware.md)
- QSFP+ (4 lanes, 40/50G) with DS250DF810 retimer: present, "link untested" in this project — [g0-hardware](../../reports/g0-hardware.md); the shell does not use it — [faq](../../docs/faq.md)
- Another open project verified 40GBASE-R between two such cards over passive QSFP+ cables (reported in our research note, external) — [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>)
- Today's build: clk_core 175 MHz (Fmax 191.4), 280,661 ALMs (66 %), 1,017 DSPs (67 %), 637 M20K (23 %), no failing timing [Quartus fit]; long-wire peak demand was high (186 % in an exploratory core fit) — [m4-wp22 fit](../../reports/m4-wp22-rtl-fit.md)
- On-chip power estimate 27.2 W at 85 C junction, low confidence [EST] — [m4-wp22 fit](../../reports/m4-wp22-rtl-fit.md). Die 50.4-51.7 C during the G4 gate [M-up] — [m4-gate-g4](../../reports/m4-gate-g4-onboard.md); without a fan it reached 130 C and lost power [M-up] — [g0-hardware](../../reports/g0-hardware.md)
- Bitstream is not in the repo (upstream release `tf_shell-175MHz.sof.zip`, loaded over JTAG, warm reboot); scripts never program a board — [README](../../README.md)
- Slots: a GPU + 3 boards need 4; two GPUs + 4 boards need 6 — [README](../../README.md)

### Inferences
- 4 boards = 18 GiB and about 146 GB/s aggregate, against 336 (RTX 2060) + 192 (GTX 1660) = 528 GB/s. One board is 36 GB/s "at best" against up to 528 — [README](../../README.md)

### Gaps
- DSP/ALM headroom of the new core is not from Quartus (yosys and hand counts only).
- Real PCIe peer-to-peer latency between boards on the user's mainboard; mainboard, CPU, slot count unknown.

## 2. What does today's bitstream compute, and how is it used?

### Takeaway
One descriptor-driven matrix core does the streaming matmuls (ternary PTQ1 with a fused expert FFN, Q4_K, Q6_K, BF16, F32 router, lm_head Top-K) with no attention, GDN or KV logic. With GPUs, this fork gives the boards only routed experts (or Muse's dense FFN), so per-token they take turns with the GPU.

### Cited Findings
- Core: matrix core only, no GDN, QSA indexer, KV cache or FlashAttention RTL; batch B = 1..64; frozen ABI — [fpga/README](https://github.com/flufy3d/TritFabric/blob/226e6eb/fpga/README.md), [architecture](../../docs/architecture.md)
- Measured rates [M-up]: fused ternary expert FFN 5,614 cycles (B=1), 9,647 (B=4), 34,989 (B=16); Q4_K about 24 GB/s, BF16_RAW 23.6, FOR-32 11.7-14.5 (about 1 GB/s at B=16) — [m4-gate-g4](../../reports/m4-gate-g4-onboard.md), [repo_bottleneck note](<../Mehr Nutzen für die FPGAs/repo_bottleneck.md>)
- Core limit used by the host: Q4_K at most 4,096 columns, activation rows in whole 32-byte beats (columns in steps of 2,048) — [muse.md](../../docs/muse.md)
- Upstream (no GPU, FPGA + i7-5820K, AitherZeal): 20.87 tok/s decode against 15.30 host-only [M-up] — [faq](../../docs/faq.md); 20.85 at 64K and 20.44 at 128K — [m6 report](../../reports/m6-128k-and-hardening.md)
- Upstream board-only prefill 98.5 tok/s for 32K [M-up] — [m5-wp33](../../reports/m5-wp33-prefill-opt.md); lossless n-gram speculation B=4: 30.35 tok/s on copy-heavy text, 0.94-0.98x on ordinary text [M-up] — [m5-live](../../reports/m5-live-heterogeneous.md)
- Under Bantam/llama.cpp a plugin fuses the three expert matmuls; per layer and token 8 KB go out and 64 KB come back; "GPU and boards take turns within a layer" — [bantam.md](../../docs/bantam.md)
- Capacity: ternary experts, 1 board holds 6,988/10,240 (68 %), 2+ hold all. UD-IQ3_XXS experts run on the Q4_K engine after conversion: 1/2/3/4 boards hold 10/21/31/40 of 40 layers; with a CPU share 2+ serve all 40 — [bantam.md](../../docs/bantam.md)
- Conversion cost: IQ3_XXS 1.9 % RMS weight change, IQ4_XS (layers 24-39) distance grows 7.7 % to 10.1 %; effect on answers not measured — [bantam.md](../../docs/bantam.md)
- The bitstream refused the 512-column down matrices of the UD-IQ3 path (584-byte rows); workaround puts four experts in one 2,048-column matrix; fixed in simulation only; 3 boards then take an estimated 10.6 instead of 7.6 ms/token on experts — [muse.md](../../docs/muse.md)
- Test status: simulated/mock boards give the same tokens as llama.cpp apart from near ties — [README](../../README.md)
- Upstream shell simulation 104/104 checks, 44/44 golden cases bit-exact [SIM]; 78/78 golden vectors bit-exact on silicon [M-up] — [m4-wp22](../../reports/m4-wp22-rtl-fit.md), [m4-gate-g4](../../reports/m4-gate-g4-onboard.md)

### Inferences
- The "today's bitstream" silicon measurements are of the upstream AitherZeal formats; the fork's UD-IQ3 and Muse job layouts have never run on it.

### Gaps
- No board time for the fork's llama.cpp paths.

## 3. What is the new core (fpga/rtl/nc) and estimate_newcore.py?

### Takeaway
An in-work, simulation-only design that runs the whole 40-layer model on 2-4 boards, directly on the 3-bit file formats, verifying 8 tokens per weight pass with a GPU as drafter. By estimate it beats Strata only with 3-4 boards and only on code and math; sparse attention, output unit, sequencer/compiler, shell changes and the GPU helper program do not exist.

### Cited Findings
- State: "in work, simulated only. No Quartus run, no board, no real model." Today's bitstream stays — [nc README](../../docs/new-fpga-core.md)
- Per step 2.3 GB of weights outside experts plus chosen experts; 8 tokens per pass = last one + 7 DFlash2 guesses; boards exchange results over PCIe without the host — [nc README](../../docs/new-fpga-core.md)
- Simulated blocks: matrix unit and weight decoder (IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q6_K, Q8_0, bit-exact), DDR4 interface, router + experts, linear attention (GDN), hyper-connections, activation functions, 8-bit quantizer, board/GPU exchange, probe core. Open: sparse attention, output, sequencer + compiler + weight packer, second PCIe window and DMA descriptors in the shell — [nc README](../../docs/new-fpga-core.md)
- DSPs: matrix 1,104 + GDN 150 + HC 132 + quantizer 22 + experts 19 = about 1,427 of 1,518 ("tight"); about 1,050 of 2,713 M20K; matrix unit 90-100K ALMs before the x2 mode (yosys/hand, not Quartus) — [nc README](../../docs/new-fpga-core.md)
- Simulated at 200 MHz, DDR4 model matched to 36.47 GB/s; per 8-token step on 4 / 2 boards: experts 17.6 / 35.2 ms, rest of 40 layers 13.6 / 26.9 ms; output 3.0 / 5.9 ms and sparse attention 1.2 / 2.3 ms calculated; guessing 3-5 ms assumed — [nc README](../../docs/new-fpga-core.md)
- Exchange: 4 boards, 4 KiB each, 4.1 us if the PCIe switch needs 0.5-1 us (assumption); with 2 GPUs round trip 12 us with assumed delays [SIM] — [nc README](../../docs/new-fpga-core.md)
- tok/s [EST], 16K, prose / code / math: 4 boards 45-57 / 82-101 / 121-150; non-expert weights at 4 bit 54-69 / 93-117 / 138-173; GPUs also computing hot experts: 4 boards 56-73 / 112-146 / 166-217, 3 boards 46-60 / 93-121 / 138-179, 2 boards 35-44 / 71-90 / 105-134. Without guesses: 4 boards 39-48; with GPU experts 2/3/4 boards 25-30 / 35-44 / 45-56 — [estimate_newcore.py](../../benchmarks/estimate_newcore.py) (run 2026-12-25)
- Acceptance per step of 8 used by the model: prose 1.8, code 3.91, math 5.8, measured by others — [estimate_newcore.py](../../benchmarks/estimate_newcore.py)
- What-ifs, 4 boards, code, base 94 tok/s: 256K window 90; exchange +10 us 89; 60 % DDR4 speed 62; ternary experts 121 (no decoder in core) — [estimate_newcore.py](../../benchmarks/estimate_newcore.py)
- Memory per board (16K/256K, UD-IQ3): 2 boards 7.9/9.3 GiB, 3: 5.3/6.2, 4: 4.0/4.7, against 4.5 available; with hot experts on GPUs 3.8/5.1, 2.5/3.4, 1.9/2.6 — [estimate_newcore.py](../../benchmarks/estimate_newcore.py)
- Gates before continuing: (0) measure Strata first; (2) probe bitstream reaches at least 30 GB/s on a real board (37 GB/s simulated); (3) board-to-board under 10 us (`nc_probe --p2p`, works with today's bitstream and two boards). Needs paid Quartus Prime Pro and a board — [README](../../README.md)

### Inferences
- One board has no role in the new core: the model does not fit and the README says it does not pay off.
- 4 boards at 256K need 4.7 GiB per board > 4.5, unless hot experts sit on the GPUs.
- Simulated DDR rate in the format table (up to 37.4 GB/s) is slightly above the 36.47 GB/s measured, so treat it as optimistic.

### Gaps
- Timing closure at 200 MHz (today's design closed at 175), DSP primitives in Quartus, and the GDN error effect on real text are all unchecked.

## 4. Dual mode, Muse, Strata, and "what one board is good for"

### Takeaway
The newest commits make Strata (GPU only, no FPGA support) the recommended engine and give a single board one main job: a second, independent server next to the GPUs. Muse Glimmer is the case where boards speed up a single chat, because they replace CPU memory.

### Cited Findings
- README: one board does not make a chat on two GPUs noticeably faster (36 GB/s vs up to 528); "worth most as a second server next to them" — [README](../../README.md)
- With today's bitstream experts are about 5-9 ms of a 30-37 ms token; with free experts an RTX 2060 stops at 36-42 tok/s; with two GPUs more than one board adds nothing [EST] — [README](../../README.md)
- `dual --strata`: GPU server = Strata (tuned script if present), board server = TritFabric engine with AitherZeal on port 8081; CPU cores split; one chat does not get faster — [dual.py](../../scripts/launchers/dual.py), [bantam.md](../../docs/bantam.md)
- dual estimate: GPU server 55-79 (code 69-98) + board server 1/2/3 boards 20-21 / 26-30 / 33-38 = at most 75-100 / 81-109 / 88-117; the 20-21 is "measured without a GPU" (upstream); CPU/RAM contention unknown; no 4-board figure; about 43 GiB RAM — [README](../../README.md)
- dual is tested with stand-in servers only; board server needs AitherZeal packed images and the expert ranking `hotness_3domain.json`, which is not in the repo — [bantam.md](../../docs/bantam.md), [README](../../README.md)
- Strata is fetched unchanged as a second GPU engine; `CARDS=1 ... dual --strata` is its only board combination. Estimate 55-79 tok/s (code 69-98) on RTX 2060 + GTX 1660; Strata "compiles for these cards; not run" — [README](../../README.md)
- "GPUs and boards in the same chat" = `cluster --mtp` with CARDS=1: slower than Strata, not tested — [README](../../README.md)
- Muse Glimmer 1.5 30B (dense, 15.7 GB Q4_K): boards compute feed-forward layers that do not fit the GPUs; CPU takes a share of rows; no new bitstream; 1 board holds 18 layers, 2 hold 37, 3+ all 52 — [muse.md](../../docs/muse.md)
- Muse [EST], 16K: 0 boards 3-5 tok/s; 1/2/3/4 boards with CPU share at 15 GB/s: 5 / 7 / 8 / 9; at 30 GB/s: 6 / 8 / 9 / 10. Tested: 16/16 tokens on 5 random layers with simulated boards — [muse.md](../../docs/muse.md)
- Boards only (no GPU) [EST]: 1/2/3 cards about 22 / 26-30 / 33-38 tok/s; multi-card untested on real boards — [multicard.md](../../docs/multicard.md). README table gives 21 / 25-29 / 32-37 — [README](../../README.md)

### Inferences
- dual's board half uses the weaker ternary model; the sum is two requests, not one chat.
- The 75-100 tok/s "both together" figure mixes a Strata estimate with an upstream Windows measurement; neither half has run in this setup.

### Gaps
- Linux boards-only path, dual contention, real Muse file: all unmeasured.

## 5. Which FPGA uses have been proposed, with status and gain?

### Takeaway
Built-but-unrun uses are experts (several variants), Muse FFN, dual second server, MTP draft experts, and boards-only serving; the new core is the only large single-chat idea. All gains are estimates unless marked.

### Cited Findings
| Use | Status | Gain | Source |
|---|---|---|---|
| Ternary experts on boards, one GPU | built, mock-tested | 2060: 28-32 / 29-33 / 30-34 / 31-35 tok/s for 1-4 boards [EST] | [estimate_tps.py](../../benchmarks/estimate_tps.py) |
| UD-IQ3 experts on Q4_K engine (row split + CPU) | built, simulated | 2060: 24-27 (1), 27-30 (2), 26-29 (3), 25-27 (4) [EST] | [estimate_tps.py](../../benchmarks/estimate_tps.py) |
| Cluster 2 GPUs + board, fixed layers | built, simulated | 30-31 vs 34-36 with no board (worse) [EST] | [estimate_tps.py](../../benchmarks/estimate_tps.py) |
| Boards compute GPU cache misses (`--experts misses`) | built; newer-engine patch compiled, never run | 16K: 33-37 (Bantam) / 38-45 (patched) vs 34-36 / 37-43 without board; 256K + MTP 45-57 vs 37-47 fresh [EST] | [estimate_tps.py](../../benchmarks/estimate_tps.py), [README](../../README.md) |
| MTP draft layer experts on boards | built, simulated (no draft accepted with random weights) | only inside the "+ boards" rows | [bantam.md](../../docs/bantam.md) |
| Second independent server (`dual`, `dual --strata`) | built, stand-in tested | +20 tok/s for a second request, 0 for the first (1 board) [EST] | [README](../../README.md) |
| Boards only, no GPU (Dell R630) | upstream works with 1 board; multi-card untested | 20.87 [M-up]; 2/3 boards 26-30 / 33-38 [EST] | [faq](../../docs/faq.md), [multicard.md](../../docs/multicard.md) |
| Muse dense FFN + CPU share | built, simulated | 3-5 -> 5 / 7 / 8 / 9 tok/s [EST] | [muse.md](../../docs/muse.md) |
| More of `down` on the CPU (UD-IQ3) | built, automatic if RAM free | 3/4 boards 26-29 -> 29-33, 25-27 -> 30-33 at 30 GB/s CPU [EST] | [README](../../README.md) |
| New core: whole model on 4 boards | in work, partly simulated | 45-57 prose / 82-101 code [EST] | [README](../../README.md) |
| New core + GPUs compute hot experts | boards' side simulated, no GPU program | 4 boards 56-73 / 112-146; 3 boards 46-60 / 93-121 [EST] | [README](../../README.md) |
| New core, 4-bit non-expert weights | idea | code 82-101 -> 93-117, quality loss unknown [EST] | [README](../../README.md) |
| Probe bitstream (8 tokens per pass) | built, simulated; needs Quartus + board | none; goal at least 30 GB/s | [README](../../README.md) |
| Speculative decoding work package (DFlash2 with misses, gather multi-token misses, start boards earlier, auto miss share) | planned (tasks 025-040) | not estimated | [agent-tasks](https://github.com/BenediktChlopik/bun-engine/issues/85) |
| Split misses between CPU and boards by measured time | planned (070) | not estimated | [agent-tasks](https://github.com/BenediktChlopik/bun-engine/issues/85) |
| Muse: tail columns on CPU instead of zero padding (087); `--dflash` planning (088) | planned | up to 16 % board time; dflash not estimated | [agent-tasks](https://github.com/BenediktChlopik/bun-engine/issues/85) |
| Other MoE models on 2 GPUs + 4 boards (090/091) | planned research | unknown | [agent-tasks](https://github.com/BenediktChlopik/bun-engine/issues/85) |
| Prefill of long prompts on boards | idea in research note | 0.8x-1.5x of GPU prefill, unproven [EST] | [repo_bottleneck note](<../Mehr Nutzen für die FPGAs/repo_bottleneck.md>) |
| Pipelining two streams (GPU on one while boards serve the other) | idea; needs llama.cpp scheduler change | +40-50 % aggregate at best [EST] | [repo_bottleneck note](<../Mehr Nutzen für die FPGAs/repo_bottleneck.md>) |
| Batching parallel requests | idea (note); `serve --users` itself is built and does not depend on boards | 1.8-2x aggregate at B=4-8, weak model; GPU-only batching also gains [EST] | [repo_bottleneck note](<../Mehr Nutzen für die FPGAs/repo_bottleneck.md>) |
| Lossless n-gram speculation with batched verify on boards | exists upstream; idea to bring into the fork | 20.87 -> 30.35 no-GPU, copy-heavy text only [M-up]; with GPUs unknown | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| Standalone small ternary LLM as second assistant | idea, new RTL (attention, KV) | BitNet-2B class about 30-40 tok/s per board [EST] | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| Block drafter DFlash2 (395M) on a board | idea, new kernels | frees about 0.4-0.8 GB VRAM; tok/s gain unknown, probably small | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| Speech-to-text (Whisper-small class) | idea, high effort, niche | about 0.2-0.4 s per 30 s window on paper [EST] | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| Small embeddings / rerankers | idea; only small models sensible | MiniLM class about 90-350 texts/s [EST] | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| QSFP chaining of boards | idea, weeks to months | little single-user gain; saves host round trips | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| Partial reconfiguration to switch a board's role (about 8 s, external lab) | idea | none estimated | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |

### Inferences
- Adding up gains is not valid; the README says gains do not simply add.
- README TODO rows "Newer llama.cpp + all ten kernel fusions" is a GPU item, not an FPGA use.

### Gaps
- No estimate anywhere for MTP-on-boards in isolation, for DFlash2 together with boards, or for 4 boards in dual.

## 6. Which uses were rejected, and why?

### Takeaway
Upgrading today's bitstream, moving more trunk work to the old core, and using boards to draft or to replace a GPU were all judged not worth it; the new core is a separate later bet that reopens the trunk-on-FPGA question with a different architecture.

### Cited Findings
| Rejected / not recommended | Reason | Source |
|---|---|---|
| Better bitstream for the same experts-only job (decision "no, not now") | no option gives 10 % for the whole system once the CPU is used well; weeks of work | [bitstream-decision](../../docs/bitstream-decision.md) |
| a: Q4_K at 2 words/cycle | 1 % over best software (one GPU), 75 % ALMs, 8-12 weeks; exception: Muse +12-14 % | [bitstream-decision](../../docs/bitstream-decision.md) |
| b: 200 MHz | about 0 %; 200 MHz failed in the first two fits | [bitstream-decision](../../docs/bitstream-decision.md) |
| c: native IQ3 engine in today's core | 0-1 %; needs 1.41x multipliers (the new core has its own decoder) | [bitstream-decision](../../docs/bitstream-decision.md) |
| d: chain SwiGLU + down | adds nothing to e; breaks even split over 3-4 boards | [bitstream-decision](../../docs/bitstream-decision.md) |
| e: legal 512-column down | only 2-4 % if down can run on the CPU; worth building alone if the CPU stays at 15-20 GB/s | [bitstream-decision](../../docs/bitstream-decision.md) |
| Doubling FOR-32 / Q4_K engines (M4) | 76-85 % ALMs, routing pressure | [m4-wp22](../../reports/m4-wp22-rtl-fit.md) |
| Whole trunk / lm_head on today's core next to GPUs | lm_head on 4 boards 2.9 ms vs 1.3-1.9 on the GPU; trunk at least about 11.7 ms ideal; no GDN/QSA/KV RTL | [repo_bottleneck note](<../Mehr Nutzen für die FPGAs/repo_bottleneck.md>) |
| Router + shared expert on boards | net about zero | [repo_bottleneck note](<../Mehr Nutzen für die FPGAs/repo_bottleneck.md>) |
| BF16/F32 work for prefill on boards | those engines are token-serial, at least 9x slower than the i7-5820K | [m5-prefill](../../reports/m5-prefill-adr0007-g5.md) |
| More than one board next to two GPUs (today's bitstream); a 4th board with one GPU | estimated to add nothing; CPU has nothing left to compute | [README](../../README.md) |
| Small LLM as drafter on the FPGA | about 40 tok/s realistic, not much faster than a 30-45 tok/s target, would slow down | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| Large embedders / rerankers (bge-m3 class) | only 2-3 passages/s; GPU or CPU is better | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| TTS on FPGA | small TTS already real time on a CPU (unsourced in the note) | [fpga_uses note](<../Mehr Nutzen für die FPGAs/fpga_uses.md>) |
| QSFP layer pipeline for one user | only one stage busy per request | [bericht](<../Mehr Nutzen für die FPGAs/bericht.md>) |
| Carrying over published FPGA LLM speeds (TerEffic, U280) | 460 GB/s HBM vs about 36 here | [bericht](<../Mehr Nutzen für die FPGAs/bericht.md>) |
| Vision tower on FPGA | design choice: pictures never touch the FPGA map or PCIe protocol | [architecture](../../docs/architecture.md) |
| Streaming weights over PCIe per token (MoE misses, prefill) | design constraint: only activations/partials cross | [architecture](../../docs/architecture.md) |
| Buying U200/U250/U50/U55C instead | 2x to 13x bandwidth at 10-20x+ price, capacity/licence/fit problems; prices are asking prices | [cards report](<../../reports/Gebrauchte FPGA Karten Alternativen.md>) |

### Inferences
- Conflicts to resolve in any report: (a) research notes of 24 Dec say the boards have no role with Strata; commit 6ee176d then added `dual --strata`. (b) The note says one to three boards give 60-90 tok/s in dual; the README now says 75-117 with Strata; estimate_tps.py prints 57-81 with llama.cpp at 16K. (c) bitstream-decision.md carries a correction (3-board baseline 26-29, not 24-27; e gives about 9 %), while its tables still show the old values; README TODO says "+10-12 % / 0-2 %" in one row and "+12-14 % Muse, +9-17 % UD-IQ3 3-4 boards" in another. (d) fpga/README.md's header ("no RTL until...") and "no GDN RTL" are stale or apply to the old core only; fpga/rtl/nc now has GDN RTL in simulation.
- Cheapest real-hardware steps that unlock the decisions: Strata measurement, one board with `fpga_gate_g4_verify --live`, `cpu-speed`, two boards with `nc_probe --p2p`.

### Gaps
- No rejection or assessment found in the repo for uses such as sampling/grammar offload, KV-cache compression, or n-gram (PLE) table lookup on the board; they simply do not appear in what I read.
- Not read in full: INSTALLATION.md, docs/server.md, docs/linux.md, the ADRs, RTL sources, and the toolchain/DDR4/HBM card notes beyond their leading part.
