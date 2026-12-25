# Published work and open projects on FPGA roles in LLM inference (as of 2026-12-25), judged against Arria 10 "FPGA 1768" boards (1-4) next to consumer GPUs

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Method notes for the writer: "Measured" / "simulated" labels follow what the source states. Several pages were read through a summarising fetch tool; check exact figures before quoting. Arithmetic marked "inference" is not from a source.

## 1. What is the target hardware (bandwidth, DSP, PCIe, network, inter-FPGA cabling)?

### Takeaway
Each board: 1,518 DSPs, 8.4 MiB on-chip RAM, 4.5 GiB DDR4 at 36.47 GB/s measured, PCIe Gen3 x8 about 7.1 GB/s each way. That is roughly 1/13 of U280 HBM bandwidth and 1/6 of its DSP count, so published U280/V80 speeds do not carry over.

### Cited Findings
- Accelerator: Arria 10 10AX115, 427K ALMs, 1,518 DSPs, 8.4 MiB SRAM, 4.50 GiB DDR4 (2 x 72-bit, ECC off), 36.47 GB/s measured, PCIe Gen3 x8 at 7.1 GB/s each way — [TritFabric](https://github.com/flufy3d/TritFabric)
- Arria 10 GX 1150: 1,518 DSP blocks, 3,036 18x19 multipliers, 1,366 GFLOPS peak single precision; PCIe hard IP up to Gen3 x8 — [Arria 10 Device Overview](https://www.mouser.com/datasheet/2/612/a10_overview_683332_670810-3367002.pdf)
- Card carries Arria 10 (marked 10AXF40GAA), DDR4, 128 MB config flash, a Mellanox NIC ASIC, one QSFP+ port, three PCIe Gen3 x8 interfaces (two to the FPGA, one to the NIC) — [tow3rs RE repo](https://github.com/tow3rs/catapult-v3-smartnic-re)
- PCIe-card variant ("Longs Peak"): FPGA x8 #1 is on edge lanes 1-8, FPGA x8 #2 on lanes 9-16, the NIC x8 goes to an OCuLink connector. OCP variant ("Dragontails Peak") uses a SAMTEC connector plus connector J8 — [tow3rs](https://github.com/tow3rs/catapult-v3-smartnic-re)
- Both FPGA x8 interfaces tested with simple designs; QSFP cage to retimer and retimer to FPGA transceivers tested; FPGA-to-Mellanox pins and FPGA-NIC communication untested / still TODO — [tow3rs](https://github.com/tow3rs/catapult-v3-smartnic-re)
- The DS250DF810 retimer defaults to 25 Gb/s per channel; Arria 10 GX transceivers max out at 17.4 or 12.5 Gb/s by speed grade, so the retimer must be reconfigured (repo ships a SuperLite II V4 QSFP port for 40/50G) — [tow3rs](https://github.com/tow3rs/catapult-v3-smartnic-re)
- The repo names ConnectX-3 Pro for OCP (40GbE) and ConnectX-4 Lx for PCIe (50GbE); one later note in the same page phrases the comparison confusingly — [tow3rs](https://github.com/tow3rs/catapult-v3-smartnic-re)
- A second lab brought up PCIe Gen3 x8, both DDR4 channels (18.2 GB/s per channel, 2304 MiB each) and partial reconfiguration over PCIe; QSFP not tested there. Cooling mandatory: 130 °C and power loss without a fan, 48 °C with a small fan — [MS-FPGA1768-Hardware-Lab](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab)

### Inferences
- 4 boards = about 18 GiB and about 146 GB/s aggregate DDR4, but only if the workload partitions with little cross-board traffic.
- Using both FPGA x8 links needs a slot that bifurcates x16 into x8/x8; four cards at full link need many CPU lanes.
- One QSFP cage per card: directly cabled pairs are simple; a ring of 4 would need the 4 lanes split 2+2 (breakout cabling, about 20 Gb/s per direction at 10.3125 Gb/s per lane) or a switch. No source shows either on this card.

### Gaps
- No published, verified card-to-card QSFP link between two 1768 boards was found (SuperLite demo port exists; no measured throughput/latency seen). The Reddit project thread could not be fetched.
- "Catapult 1768" price/availability not re-checked here.

## 2. Single-FPGA and hybrid GPU-FPGA inference

### Takeaway
Measured hybrid gains exist (up to about 2.2x and 4.1x) but use HBM cards offloading attention/memory-bound work from a GPU under large batch or special long-context methods. The only LLM result found on this exact board is TritFabric (CPU + FPGA, no GPU).

### Cited Findings
- MEASURED, this board: ternary Qwen-class 35B MoE, i7-5820K host: decode 20.87 tok/s with FPGA vs 15.30 host-only; 30.35 with lossless n-gram speculation (B=4); 20.44 at 128k. About 25 W is an estimate — [TritFabric](https://github.com/flufy3d/TritFabric)
- Same: per decoded token about 1.5 GB read from host DRAM, 0.89 GB from card DDR4, 6.9 MB over PCIe; through the API 16.4 tok/s on unseen text at 10k context — [TritFabric](https://github.com/flufy3d/TritFabric)
- MEASURED: MI210 GPU + Alveo U55C, FPGA takes sparse/irregular memory-bound "memory processing" steps: up to 2.2x faster, up to 4.7x less energy than GPU alone across several LLM optimizations — [He et al.](https://arxiv.org/abs/2603.29002)
- MEASURED: HPU, U55C cards (HBM2 460 GB/s, PCIe 4.0 x8, data relayed via CPU) + L40S: attention and KV cache on FPGA, linear layers on GPU: 4.1x throughput at batch 64, 4.58x energy efficiency; larger configurations are projected — [HPU](https://arxiv.org/html/2504.16112v1)
- HeteroLLM framework: up to 1.66x speedup and 1.17-2.70x energy reduction over GPU-centric baselines on a PCIe GPU-FPGA system (abstract) — [HeteroLLM](https://arxiv.org/abs/2612.15731)
- MEASURED on real U280 + 2x V100 with shaped (emulated) WAN link: FPGA as extra decode worker, up to 4.11x request goodput vs cloud-only vLLM at 500 Mb/s; paper's own FPGA tok/s not visible in the part read — [HyCoInfer](https://arxiv.org/html/2611.22086v1)
- U280 decoder accelerator, Chimera: 24.5-301 tok/s; Llama-3.1-8B W4 74.7, BitNet 2B 249.4, Qwen3-Coder-30B FP8 26.8, Qwen3-Next-80B FP8 24.5. Some baseline/comparison entries in that paper come from other works or co-simulation — [Chimera](https://arxiv.org/html/2611.21677)
- KV260 (small DDR4 FPGA): LLaMA2-7B 4-bit about 5 tok/s at 85% of the bandwidth limit — [Li et al.](https://arxiv.org/abs/2502.10659)

### Inferences
- Transfers: the principle "decode is bandwidth-bound; FPGA adds its own bandwidth" (36 GB/s per board). Does not transfer: HBM-class attention offload. A consumer GPU has many times one board's bandwidth, so for models fitting in VRAM the boards will likely slow things down.
- Plausible role is holding what does not fit in VRAM, replacing CPU/host-DRAM work rather than GPU work.
- A well-tuned DDR design at 85% of 36 GB/s is the realistic upper bound per board.

### Gaps
- No published Arria 10 + consumer GPU LLM system found.
- No LLM result on plain Arria 10 DDR4 other than TritFabric found.
- GPU<->FPGA direct DMA on GeForce: peer-to-peer on consumer NVIDIA cards needs patched drivers ([smcleod](https://smcleod.net/2026/02/patching-nvidias-driver-and-vllm-to-enable-p2p-on-consumer-gpus/) describes GPU-GPU only); no verified GeForce-to-Arria10 P2P report found. Plan for staging through host RAM.

## 3. MoE expert offload (and tiered weight storage)

### Takeaway
Best-matched role: experts are read sparsely, activations are tiny compared with weights, and it is already demonstrated on this board. Published FPGA evidence beyond TritFabric is limited to HBM cards; near-memory MoE offload work is mostly simulated.

### Cited Findings
- MEASURED on this board: MoE engine with part of experts and matrix weights in card DDR4; only 6.9 MB PCIe traffic per token — [TritFabric](https://github.com/flufy3d/TritFabric)
- TritFabric FAQ: one card adds about a third on decode; a second card would take more weights off the host but gains would flatten because host keeps KV cache, attention and n-gram lookups; multi-card is NOT built — [local copy of docs/faq.md](https://github.com/flufy3d/TritFabric/blob/main/docs/faq.md)
- MEASURED (U280): Chimera keeps experts across HBM, on-board DDR4, host memory and NVMe; Qwen3-Next-80B (exceeds HBM) at 24.5 tok/s FP8 — [Chimera](https://arxiv.org/html/2611.21677)
- SIMULATED (cycle-level NDP simulator): MoNDE computes cold experts in near-data hardware and sends activations instead of weights, with speedups over weight-offload frameworks — [MoNDE](https://arxiv.org/html/2405.18832)
- Software-only baseline to beat: Fiddler runs non-resident experts on the CPU next to the GPU — [Fiddler](https://arxiv.org/html/2402.07033v2)

### Inferences
- Transfers well. 4 boards can hold about 18 GiB of experts with about 146 GB/s aggregate, which competes with a desktop CPU's DRAM (about 43 GB/s on the TritFabric host). Gain depends on expert load balancing (top-k experts may land on the same board).
- Next to a GPU, the comparison is Fiddler-style CPU execution on a modern DDR5 host; one board (36 GB/s) is below that, so several boards are needed for a clear win.

### Gaps
- No measured multi-board MoE expert offload on any low-end FPGA found. No measured GPU + 1768 MoE result found.

## 4. Multi-FPGA pipelines and clusters

### Takeaway
Multi-FPGA LLM systems are published and mostly help throughput (batching) or capacity, not single-user speed; all found use newer parts and 100 Gb/s-class links.

### Cited Findings
- DFX: 4x Alveo U280 on a 100 Gb/s QSFP ring, GPT-2 up to 1.5B; average 5.58x speedup over a GPU appliance for the 1.5B model, much lower advantage for long inputs with few outputs — [DFX](https://arxiv.org/pdf/2209.10797)
- CD-LLM: V80 master (attention) + 8x U250 (DDR4, linear layers) in an Aurora star; Llama-3.1-70B 2,721.79 tok/s at batch 256. GPU comparison measured; DFX/FlightLLM comparison numbers are simulator + ideal-scaling extrapolation — [CD-LLM](https://dl.acm.org/doi/10.1145/3771288)
- LoopLynx: dual-FPGA GPT-2 design, 2.52x lower latency and 48.1% of energy vs A100 (GPT-2 scale) — [LoopLynx](https://arxiv.org/abs/2504.09561)

### Inferences
- CD-LLM's split (DSP-rich DDR4 slaves for linear layers) is conceptually closest, but its master needs HBM, which the 1768 lacks; a consumer GPU could play that master role (not demonstrated).
- Pipeline activations are small, so Gen3 x8 through the host is enough for single-stream decode; QSFP cabling saves host hops but is not required.
- Layer pipelining does not add up bandwidth for one token stream (stages run in turn), so 4 boards in a pipeline give capacity, not about 4x decode speed. Width-sharding (tensor parallel) would, but needs low-latency all-reduce between cards.

### Gaps
- No published multi-Arria-10 LLM pipeline found.

## 5. KV cache, attention and storage offload

### Takeaway
Shown with good gains on HBM FPGAs at large batch or with sparse/long-context attention. On 36 GB/s DDR4 and Gen3 x8 it is at best a capacity tier for single-user use.

### Cited Findings
- HPU (measured, see section 2): KV cache and attention on FPGA gives its gains at batch 64 with 460 GB/s HBM2 per unit; PCIe/CPU overhead about 10% — [HPU](https://arxiv.org/html/2504.16112v1)
- CXL-SpecKV: FPGA-disaggregated KV cache with speculative prefetch and compression; claims up to 3.2x throughput, 2.8x lower memory cost, up to 4x compression. Abstract names no board and does not say measured vs simulated; code public — [paper](https://arxiv.org/abs/2512.11920), [code](https://github.com/FastLM/CXL-SpecKV)
- FAST-Prefill: FPGA (Alveo, HBM) accelerator for dynamic sparse attention prefill with two-tier KV cache — [FAST-Prefill](https://arxiv.org/abs/2602.20515)
- Full Q8 KV store at 128k for the TritFabric 35B model is 1.54 GiB, currently kept by the host — [TritFabric](https://github.com/flufy3d/TritFabric)

### Inferences
- A 1.54 GiB KV store fits in one board's DDR4; moving attention onto the card is possible capacity-wise and would remove host reads, but needs new RTL and trades against expert capacity.
- CXL does not exist on this card (Gen3 PCIe only), so CXL-SpecKV does not transfer as published; prefetch/compression ideas might.

### Gaps
- No measured FPGA-to-NVMe/storage KV offload result on comparable hardware found.

## 6. Speculative drafting

### Takeaway
Weak case for an FPGA-run draft model: the best recent study gets only 1.01-1.12x (U280) partly by simulation. Draft-free n-gram speculation with batched verification on the board is measured and helps.

### Cited Findings
- HeteroReason: FPGA drafter (Qwen2.5 0.5B, W8A8) with GPU target; 1.01-1.12x latency gain on U280 and 1.26-1.42x on V80 vs the weak baseline. Evaluation is trace-driven simulation; U280 measured on board at 200 MHz for validation, V80 projected — [HeteroReason](https://arxiv.org/html/2609.28717)
- TritFabric: lossless n-gram speculation with B=4 batched verify raises 20.87 to 30.35 tok/s on this board (no draft model) — [TritFabric](https://github.com/flufy3d/TritFabric)
- A non-FPGA warning case: NPU drafter with GPU target ran slower than GPU alone (0.55-0.74x) — [OpenVINO discussion](https://github.com/openvinotoolkit/openvino/discussions/36484)

### Inferences
- A GPU drafts and verifies far faster than a 36 GB/s board; FPGA drafting only helps if it is otherwise idle and its latency stays below the GPU step. The +45% n-gram figure is from a CPU+FPGA setup and need not hold with a GPU.

### Gaps
- No measured FPGA drafter tok/s on any DDR4-class board for this use found.

## 7. Sampling and structured output

### Takeaway
Almost no FPGA work found; the nearest (HADES) accelerates speculative verification, not grammar constraints, with estimated rather than board-measured hardware figures. Not worth it here.

### Cited Findings
- HADES: hardware for the verification step only: 6.99x over A100 verification throughput (GPT-2 drafts), but verification is only about 2-10% of end-to-end speculative decoding; HADES power from Vivado estimates, no board named, simulation tools listed — [HADES](https://arxiv.org/html/2412.19925)
- Grammar-constrained decoding is handled in software/GPU by computing token masks — e.g. [parser stack work](https://arxiv.org/html/2608.03065v1)

### Inferences
- Sampling is a tiny fraction of step time, and sending a vocabulary of logits over PCIe to the card adds latency; the CPU does this adequately.

### Gaps
- No FPGA grammar/JSON-constraint accelerator for LLMs found (searched twice); absence in search is not proof none exists.

## 8. SmartNIC / switch roles

### Takeaway
FPGA in-network collectives are demonstrated on large parts with four-lane 128 Gb/s links; consumer GPUs cannot plug into such fabric directly, and on this card the NIC-FPGA path is not yet reverse engineered.

### Cited Findings
- SCIN: prototype with 4 endpoint FPGAs emulating accelerators + 1 switch FPGA (all XCVU13P), 4-lane links at 128 Gb/s; MEASURED endpoint-switch latency about 360 ns, all-reduce 3.34 us at 4 KB, 92.4% large-message efficiency; multi-GPU system results come from a simulator calibrated to within 1% — [SCIN](https://arxiv.org/html/2603.28239v4)
- SmartNIC work for CPU-free serving uses GPU + SmartNIC to take the serving stack off the host — [Blink](https://arxiv.org/html/2604.07609v1)
- SCENIC: open-source stream-compute SmartNIC (research FPGA NIC) — [SCENIC](https://arxiv.org/abs/2604.15128)
- On the 1768, communication between FPGA and Mellanox ASIC is an open TODO — [tow3rs](https://github.com/tow3rs/catapult-v3-smartnic-re)

### Inferences
- Single-host consumer setup: no useful switch/NIC role. A possible future role is FPGA-FPGA links over QSFP for multi-board work, or a second host's boards over Ethernet (needs a MAC/protocol design).

### Gaps
- Nothing found on an FPGA NIC accelerating consumer-GPU LLM inference with measurements.

## 9. Embedding and retrieval

### Takeaway
Retrieval is a proven FPGA role (measured speedups on DDR4 cards), so it transfers in principle as a side service that leaves GPU memory to the LLM; it does not raise tok/s.

### Cited Findings
- Chameleon: Alveo U250 (64 GB DDR4, 4 channels, 140 MHz) IVF-PQ vector search; MEASURED 1.36-23.72x retrieval latency speedup vs CPU depending on configuration; up to 2.16x end-to-end RAG latency reduction and 3.18x throughput; multi-accelerator scaling is extrapolated — [Chameleon](https://arxiv.org/pdf/2310.09949), [repo](https://github.com/fpgasystems/Chameleon-RAG-Acceleration)
- Graph vector search accelerator evaluated on U250 with DDR4 — [Jiang et al., PVLDB](https://www.vldb.org/pvldb/vol18/p3797-jiang.pdf)
- Embedding-based retrieval on FPGA (OSDI 2022) — [Zeng et al.](https://www.usenix.org/system/files/osdi22-zeng.pdf)

### Inferences
- 4.5 GiB per board limits index size (roughly tens of millions of compact PQ codes); for personal-scale RAG a CPU is usually enough.
- Embedding models (BERT-class) would need a new dense-transformer RTL path on 1,518 DSPs.

### Gaps
- No measured embedding-encoder result on Arria 10 with numbers was retrieved.

## 10. Ranking by transferability to this hardware

### Takeaway
Order: (1) MoE expert / cold-weight offload; (2) batched-verify support for lossless n-gram speculation; (3) multi-board capacity scaling of (1); (4) retrieval side service; (5) KV/attention capacity tier. Weak or unsupported: FPGA draft model, sampling/structured output, NIC/switch.

### Cited Findings
- Measured support for (1) and (2) on this board — [TritFabric](https://github.com/flufy3d/TritFabric)
- Measured support for (4) on a larger DDR4 card — [Chameleon](https://arxiv.org/pdf/2310.09949)

### Inferences
- The ranking is the researcher's judgement from bandwidth (36 GB/s per board), DSPs (1,518) and PCIe (7.1 GB/s per x8), not a published comparison.
- "Up to 4 boards" mainly buys memory capacity and independent bandwidth; expect sub-linear speedup.

### Gaps
- No end-to-end measurement of any consumer GPU + Arria 10 combination; this is the key experiment to run.
