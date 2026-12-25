# Published accelerator architectures for throughput and shared use, judged against 1-4 Arria 10 1768 boards (as of 2026-12-25)

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Adds to `../FPGA uses in the inference engine/published_work.md` (DFX, CD-LLM, HPU, HeteroLLM, Chimera, HyCoInfer, MoNDE, Fiddler, KV offload, SCIN are there and not repeated). "Inference" marks my own reasoning or arithmetic. Passages were read through a paper-index tool; check exact figures against the PDF before quoting.

## 1. Where does the engine stand today on concurrency and batching (repo facts)?

### Takeaway
The server runs one sequence at a time, but the matrix core already takes several tokens per pass (B = 1..64). Cross-user batching is mainly a host-software gap.

### Cited Findings
- Server: "One model, one sequence: requests are served one at a time in arrival order... There are no parallel slots." — [docs/server.md](file:///home/claude/tritfabric-linux/docs/server.md) (the same section says "Windows only", which may be stale upstream text)
- Core design: B = 1 decode, B = 4..8 speculative verify, B = 16..64 chunked prefill with weight reuse; architecture figures are labelled estimates until hardware measurement — [docs/architecture.md](file:///home/claude/tritfabric-linux/docs/architecture.md)
- Muse Glimmer 1.5 30B (dense, 52 layers, 15.7 GB Q4_K): boards compute feed-forward rows; "a board computes 1 to 4 tokens in the same time"; CPU share does not get this for free. All tok/s there are estimates (5 to 9 tok/s for 1 to 4 boards with CPU share) — [docs/muse.md](file:///home/claude/tritfabric-linux/docs/muse.md)
- Qwen4-35B-A3B: 30 GDN layers + 10 sparse (QSA) attention layers. Host keeps GDN state (60 MiB f32), QSA K-cache (about 40 MiB at 64k) and KV — [docs/architecture.md](file:///home/claude/tritfabric-linux/docs/architecture.md)
- Expert activity: 243-256 of 256 experts per layer were used over 15k tokens (heavy-tailed); 55% residency covers about 90% of decode activations in-distribution, but 58-85% on unseen domains (leave-one-out) — [reports/m2b-expert-hotness.md](file:///home/claude/tritfabric-linux/reports/m2b-expert-hotness.md)

### Inferences
- Per user, state is small for GDN and QSA index (about 0.1 GiB) and dominated by the KV store (1.54 GiB at 128k per the earlier notes). A few users fit in host RAM; per-user state is not a reason to move it to the card.

### Gaps
- No measurement of this engine with 2+ independent sequences exists.

## 2. Batching / shared weight streaming / time-multiplexed state

### Takeaway
This is the strongest published route for shared use on a bandwidth-limited FPGA: read weights once, apply them to N tokens. It works fully for dense weights, only partly for MoE experts, and not at all for private KV/state.

### Cited Findings
- BASIL (dated 2026-12): weights and KV read from DDR are broadcast on a 512-bit bus to all token engines; block size is matched to engine count so weights are read once per block. MEASURED Qwen3-4B (W4, A12, KV8), 19.2 GB/s DDR: 29.4 tok/s on KV260 (8 engines) and 40.1 tok/s on ZCU102 (16), up to 4.33x the weight-only one-token-at-a-time bound. The 4.65x / 6.36x speedups are over a SIMULATED autoregressive baseline. Draft model is DFlash (parallel block drafter) — [BASIL](https://arxiv.org/html/2612.19859)
- BASIL: DDR read per block stays about 3.0 GB from block 8 to 16, latency rises 2.5% (196.3 to 201.3 ms) when engines match block size; running a block of 16 on fewer engines repeats the reads — [BASIL](https://arxiv.org/html/2612.19859)
- BASIL acceptance: 3.61-6.19 tokens per block at B=8, 3.83-8.84 at B=16 (GPU-evaluated, draft trained for that target) — [BASIL](https://arxiv.org/html/2612.19859)
- Duet: under continuous batching, shared-weight FC layers become compute-bound as batch grows while private-KV attention stays memory-bound; it overlaps the two from different micro-batches on one array. Reports 1.73x over SAGAR and 13.29x over a systolic array for its own accelerator design (ASIC-style study, not an FPGA measurement) — [Duet](https://arxiv.org/html/2612.35933)
- ASPIRE (software, GPU): lets drafting and verifying requests share one batched forward pass so users need not be in lock-step; 1.70-4.58x decode throughput over autoregressive (abstract) — [ASPIRE](https://arxiv.org/abs/2609.17943)
- FlightLLM's published results are at batch 1 unless noted; it has a multi-batch figure whose values were not retrieved. U280 is on board, VHK158 is simulated — [FlightLLM](https://arxiv.org/html/2401.03868)

### Inferences
- Dense 30B (Muse): transfers directly and needs no new bitstream for up to about 4 tokens, per muse.md. With 4 users the board-side feed-forward time is roughly unchanged per step, so aggregate throughput of that part approaches 4x. Whole-system gain is lower: GPU attention/KV, CPU rows and PCIe scale with users. Implementation is parallel slots in the server.
- Qwen4: trunk projections, hyper-connections and router are shared dense weights and benefit. Experts do not benefit much. With uniform routing over 256 experts and 8 per token, expected distinct experts per layer are 8 / 15.8 / 30.5 / 57.4 for B = 1 / 2 / 4 / 8 (arithmetic: 256*(1-(31/32)^B)). Measured skew will lower these somewhat; the union for this model has not been measured.
- Two users on Qwen4 can also be interleaved as a two-stage pipeline (user A in host GDN/QSA work while user B is on the FPGA), in the spirit of Duet's overlap. This adds aggregate throughput, not single-user speed. It only helps to the extent host and FPGA phases are currently serial; the engine already runs a 50/50 host/FPGA split within ops, which would have to change.
- The block-size = engine-count rule applies to spec decoding here too: tokens beyond what one DDR pass can absorb cost another read.

### Gaps
- No published FPGA measurement of continuous batching with independent users on a DDR4 board was found.
- No measured aggregate-throughput-vs-users curve for a MoE on FPGA was found.

## 3. Speculative verification (including MoE expert handling)

### Takeaway
Batched verification is the best-evidenced single-user speedup on DDR FPGAs; on MoE it is partly eaten by "expert expansion", so block length and drafter must be expert-aware. It competes with multi-user batching for the same spare token slots.

### Cited Findings
- DraftExpert: in expert-offloaded MoE, a verify block can route tokens to different experts, so verify cost grows with block length, unlike dense FFN verification which stays near one step. It truncates drafts when a low-confidence token would add many new experts and prefetches predicted experts — [DraftExpert](https://arxiv.org/html/2607.24434) (GPU/NPU study, no FPGA)
- DraftExpert: raising self-draft router top-r from 1 to 3 lifted acceptance 22% to 42% but cut draft speedup over the target from 4.7x to 2.0x — [DraftExpert](https://arxiv.org/html/2607.24434)
- BigMoMo (mobile, not FPGA): prunes branches and expert activations by acceptance, routing impact and movement cost, reorders experts on flash by co-loading; 4.83x over on-demand autoregressive offload and 1.82x over the best speculative MoE baseline (abstract) — [BigMoMo](https://arxiv.org/abs/2609.14643)
- TritFabric measured on this board: B=4 n-gram verify 20.87 to 30.35 tok/s (see earlier notes) — [TritFabric](https://github.com/flufy3d/TritFabric)

### Inferences
- DFlash-style drafting on the GPU with verification on host+FPGA is the natural fit; BASIL's numbers need a drafter trained for the exact quantized target, which does not exist for the ternary Qwen4 checkpoint as far as this research found. Muse has a DFlash draft (docs/muse.md), so dense 30B can test it now.
- On Muse, BASIL's ratios are not transferable as numbers: here only part of the model is on the boards and the GPU/CPU cost also depends on block length.
- With several active users, slots spent on rejected draft tokens could have served another user's certain token. Use speculation at low load and cross-user batching at high load.

### Gaps
- No FPGA MoE speculative-verify measurement with expert-aware pruning was found.

## 4. Multi-FPGA pipelines and spatial dataflow

### Takeaway
Spatial dataflow gets its gains by keeping much on chip and specialising per operator, on parts with about 6x the DSPs and HBM; on Arria 10 it does not transfer as a whole design. Multi-board help comes mainly from splitting matrix width, with sub-linear scaling.

### Cited Findings
- Chen et al. spatial accelerator, MEASURED on U280 (245 MHz, W4A8 BERT, W8A8 GPT-2): GPT-2 decode 1.9x faster than A100 (FP16 baseline) but only 1.10x over DFX in decode (2.16x in prefill). Multi-FPGA extension is analytical — [Chen et al.](https://arxiv.org/html/2312.15159)
- LoopLynx (GPT-2 345M, W8A8, U50 HBM): 151.7 / 259.7 / 392.2 tok/s for 1 / 2 / 4 nodes (1.71x, then 1.51x); latency obtained by CYCLE-ACCURATE SIMULATION with modelled network bandwidth. The earlier notes list its A100 comparison without this label — [LoopLynx](https://arxiv.org/html/2504.09561)
- LoopLynx: scaling is limited by critical-path operators that cannot be split and by synchronisation once per-node work gets small; nodes form a ring and exchange results — [LoopLynx](https://arxiv.org/html/2504.09561)

### Inferences
- A pipeline of boards (layers split) raises throughput only when several sequences are in flight (one per stage); for one user it adds capacity only. With 4 users and 4 boards this is a valid sharing mode, but the host/GPU work between layers breaks a pure board-to-board pipeline, so the QSFP link buys little for Qwen4 or Muse as currently split.
- The existing row-split across boards (all boards on the same layer) already adds bandwidth for a single user and needs no inter-board cabling; docs/multicard.md gives only a model estimate (2.347 GB/token stream; about 22 / 26-30 / 33-38 tok/s for 1/2/3 cards), untested on real boards. Those figures differ from the newer 0.89 GB/token card traffic in TritFabric and should be treated as stale until rechecked.

### Gaps
- No measured multi-board LLM pipeline on DDR4 FPGAs with batch-scaling numbers was found in this pass.

## 5. Hybrid-attention (GDN) state and attention offload

### Takeaway
FPGA GDN engines show the recurrence is small and state paging is cheap; weight streaming stays the limit. For shared use, per-user state can be time-multiplexed through DDR, but there is no reason to move it off the host first.

### Cited Findings
- USC design (Qwen3-Next-style, one GDN layer, U55C): 2 MB FP32 state held in BRAM, 63 us per token vs 285 us on H100 (4.5x), batch 1; results validated by C/RTL co-simulation, so not board-measured latency; post-implementation timing/power given for the smallest design (263 MHz) — [Gupta et al.](https://arxiv.org/html/2603.05931)
- Same: optimum at 8 heads in parallel used 2,130 DSP (23% of U55C) and 25% BRAM — [Gupta et al.](https://arxiv.org/html/2603.05931)
- Paged-state tile, MEASURED on Agilex 5 at 75 MHz, LPDDR4, synthetic weights, custom 369M model: 11.15 ms per layer-token; state phase with paging 13% of cycles; paging is at most 11.2% of calculated traffic; weight delivery is the limit — [Xu and Sankar](https://arxiv.org/html/2611.18422)

### Inferences
- Qwen4's 60 MiB f32 state is far beyond Arria 10's 8.4 MiB SRAM, so the BRAM-resident design does not transfer; paging per layer (2 MiB per layer, read+write = 4 MiB, about 120 MiB per token over 30 layers) would cost on the order of 3.5 ms of one board's 36 GB/s per token per user (arithmetic). The host does it in about 4.4 ms today, so offload frees host time only if host and FPGA phases then overlap.
- The USC DSP count (about 2k for 8 heads, FP32) exceeds what Arria 10 has free beside the matrix core.

### Gaps
- No Arria 10 GDN implementation found. No multi-session GDN FPGA measurement found.

## 6. Low-bit formats and ranking for this hardware

### Takeaway
Ternary/table-lookup FPGA designs mostly gain by shrinking weight traffic or keeping weights on chip; this engine already uses ternary experts. Priority: parallel slots with cross-request batching, then expert-aware speculation, then more boards by row split.

### Cited Findings
- TeLLMe (KV260, ternary weights, 8-bit activations): up to 9 tok/s decode at 1,024-token context under 7 W (abstract) — [TeLLMe](https://arxiv.org/abs/2504.16266)
- TerEffic: 16,300 tok/s for a 370M model with all weights on chip across multiple FPGAs; 727 tok/s for 2.7B on an HBM board (abstract; single-batch) — [TerEffic](https://arxiv.org/abs/2502.16473)

### Inferences
- TerEffic's on-chip mode does not scale to 30B-35B models on 4 x 8.4 MiB. No new low-bit format result changes the plan.
- Ranking (judgement):
  1. Parallel slots + cross-request batched decode, existing bitstream. Best for dense Muse (up to about 4 tokens free on the board); moderate for Qwen4 (dense parts shared, experts nearly not).
  2. Speculative verify with expert-aware draft truncation at low load; DFlash on Muse.
  3. Two-user host/FPGA phase interleaving for Qwen4.
  4. More boards by row split (already coded, untested) for single-user speed and capacity.
  5. Not worth it now: spatial per-operator redesign, board pipeline over QSFP, FPGA GDN engine.
- "No noticeable penalty" for N users cannot be promised from literature; it needs a measurement of step time at B = 1, 2, 4, 8 on the real board (core tests exist for B), plus distinct experts per layer for mixed-user batches.

### Gaps
- No Arria 10 result for any of the batching architectures above; all transfer judgements are untested.
