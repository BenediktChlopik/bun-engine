# What FPGA 1768 boards could take over besides the main matrix multiplications (state 2026-12-25)

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Tags: **[M-repo]** measured by this project or upstream TritFabric; **[M-ext]** measured by others; **[E-repo]** estimate already in the repo; **[E]** my own arithmetic (no hardware involved). Nothing in this Linux fork has run on a real GPU together with boards ([README](../../README.md)).

Constants used for [E]: board DDR4 36.47 GB/s, 4.5 GiB, PCIe 7.1 GB/s, NOP round trip 2.7 us ([G4 report](../../reports/m4-gate-g4-onboard.md)). 4 boards = 146 GB/s only if the data is split evenly and read in parallel.

## Which stage is worth moving, and what does each cost today?

### Takeaway
No candidate outside the matrix work promises a large single-chat speedup. The only ones with a plausible gain are small (sparse-attention search on a long window with 4 boards, at most about 5 %; a drafter off the GPU, at most about 8 % and only with much new RTL) or are capacity gains rather than speed (n-gram table or parked sessions in board DDR4).

### Cited Findings
- [E-repo] Strata step with 3 tokens, RTX 2060 + GTX 1660, 256K, new chat, 22.5 ms: layer tables 9.1, experts 5.6, kernel launches 2.5, drafts 2.2, output 1.9, extra tokens 1.2 ms. With the window full, the index search adds 3.5 ms (26.0 ms) — [estimate_strata.py](../../benchmarks/estimate_strata.py), run 2026-12-25.
- [M-ext] GTX 1660 SUPER, llama.cpp/Bantam, UD-IQ2_XXS: 28.5 ms/token wall, 19.0 ms in 2,552 kernel launches, expert uploads 6.55 ms, output head 1.33 ms — [Bantam lab notebook 5.20](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md) (as quoted in [repo_bottleneck.md](../Mehr%20Nutzen%20für%20die%20FPGAs/repo_bottleneck.md)).
- [E-repo] Strata (no FPGA interface) is the fastest engine here: 55-79 tok/s against 37-47 for llama.cpp paths — [README](../../README.md). The boards plug only into llama.cpp (plugin) and TritFabric's own engine ([bantam.md](../../docs/bantam.md)).
- Board DDR4 is 4.5 GiB and 36.47 GB/s per board; the fit uses 66 % ALMs — [fpga/README](https://github.com/flufy3d/TritFabric/blob/226e6eb/fpga/README.md), [RTL fit](../../reports/m4-wp22-rtl-fit.md).

### Inferences
Summary (details and arithmetic in the sections below). "Effort": S = days, M = weeks, L = months.

| Candidate | Cost today | Board better? | Expected gain (1 chat) | Effort |
|---|---|---|---|---|
| Expert misses on boards | uploads 6.55 ms/token [M-ext, llama.cpp] | yes, already built | llama.cpp path only, +few tok/s [E-repo] | S (test) |
| Router/expert prediction, prefetch | part of upload time | no (CPU/GPU does it) | none from FPGA | S-M in software |
| Sparse-attention index search | 3.5 ms at full 256K [E-repo] | only with 4 boards | 0 to about +5 %; negative with 1-2 | L |
| KV cache offload/compression | KV in VRAM + RAM | no | none or negative | L |
| n-gram (PLE) table | 0.4 ms warm [M-repo]; 87 ms on HDD | capacity only | 0 tok/s; frees 13 GiB RAM | M |
| lm_head | 1.3-1.9 ms | no | negative | (exists in TritFabric engine) |
| Sampling / grammar | not measured; small | no | none | M-L |
| n-gram lookup drafting | microseconds | no | none | - |
| Draft model on boards | 2.2 ms + about 0.9 GB VRAM [E-repo] | doubtful | upper bound about +8 % | L |
| Long prompt prefill | 213K in about 14 min [M-ext] | unproven | unknown, maybe negative | L |
| Sessions / cache tier in board DDR4 | re-read is minutes; RAM/SSD restore is seconds | only if RAM is full | about 1 s per switch against NVMe | M |
| Delta-net state update | 300-510 launches | no | none | L |
| Vision tower, embeddings, reranker | seconds per image on CPU | GPU is better | none for chat | L |

### Gaps
- No real RTX 2060 / GTX 1660 per-stage profile; all per-stage numbers for this pair are model output.

## Expert cache misses, prefetching and router prediction

### Takeaway
Computing misses on the boards is real expert matmul work and already built. Predicting experts is not an FPGA job: the router of the next layer already predicts well, and it is a small matmul the GPU or CPU can run; the boards are not on the RAM-to-GPU path.

### Cited Findings
- [E-repo] "Boards compute misses": Bantam engine 33-37 tok/s (38-47 with MTP), patched newer engine 38-45 (44-57), against 34-36 with a shared cache and no board — [estimate_tps.py](../../benchmarks/estimate_tps.py). The newer-engine patch has never run ([bantam.md](../../docs/bantam.md)).
- In that path, steps of 32 tokens or more leave the boards idle — [bantam.md](../../docs/bantam.md).
- [M-ext] Bantam: expert prefetch gave about +5 % — [Bantam README](https://github.com/mohamed-rabee3/bantam).
- [M-ext] Applying layer l+1's router to the hidden state entering layer l picks about 83 % of layer l+1's experts (77-89 % on six further models), untrained — [How Predictable Is Expert Routing, arXiv 2612.13265](https://arxiv.org/html/2612.13265v3).
- [E-ext, modelled not run] Same paper: prediction-driven eviction saves 12-14 % of modelled decode time for one user over a 25 GB/s link; 9 % at 50 and 2 % at 200 GB/s; 5 % or less at batch 8. Models tested do not include Qwen4 — [arXiv 2612.13265](https://arxiv.org/html/2612.13265v3).
- The repo has a simulator that tests next-layer prediction from expert ids (`cache_sim.py predict`); no real trace is recorded yet — [cache_sim.py](../../benchmarks/cache_sim.py), [bantam.md](../../docs/bantam.md).
- [M-repo, AitherZeal only] A static 55 % hot set on one board covers 92-98 % in-distribution, but leave-one-domain-out drops to 58-85 % — [hotness report](../../reports/m2b-expert-hotness.md).

### Inferences
- [E] Router lens costs one 2048 x 256 product per layer. On a board it needs the hidden state from the GPU (8 KB, about 1 us plus a round trip) and then only returns ids; the upload still goes from host RAM to the GPU. The FPGA adds a hop and removes nothing.
- [E] A perfect prefetch can at most hide the upload time that overlaps with compute; it does not reduce bytes. Uploads of about 6.55 ms per token (Bantam) are the ceiling, measured prefetch gain is about 5 %.
- Better use of effort: record real traces and test eviction with prediction in software.

### Gaps
- No measured routing predictability for Qwen4-35B-A3B.

## KV cache and sparse attention with a 256K window

### Takeaway
The index search is the one stage that reads a lot of memory per step and could in principle suit 4 boards; moving the KV cells themselves would make things slower. The fastest engine (Strata) would need new FPGA plumbing first.

### Cited Findings
- [E-repo] Full 256K costs about 13 % speed; the search takes about 3.3 of 26 ms; only the last 32K cells stay on the card (0.7 GB instead of 3.1) — [README](../../README.md).
- [E-repo] Bytes per window token in Strata: int8 keys/values 10,560, q4_0 5,760, plus 1,280 for the index — [estimate_strata.py](../../benchmarks/estimate_strata.py).
- Strata keeps KV in RAM with only the read part in VRAM, about 13.7 KB of RAM per token (1.7 GB at 128K) — [Strata DETAILS](https://github.com/niko1221/strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/docs/DETAILS.md).
- The selection is Top-2048 in 10 full-attention layers; index 4 query heads x 128, pools of 4 tokens — [config.hpp](https://github.com/flufy3d/TritFabric/blob/226e6eb/host/include/tritfabric/config.hpp). TritFabric reads 21.25 MiB of selected KV per token and keeps a 40 MiB index at 64K — [architecture.md](../../docs/architecture.md).
- [M-repo, old llama.cpp CPU path] At 8K: indexer 0.36 ms, Top-K 1.18, key gather 0.91, attention 17.4 ms (unoptimised `kv_rows=0`) — [port assessment](../../reports/m2-qwen4-port-assessment.md).
- The repo's new-core plan lists sparse attention on the boards as "open (calculated, not built)", 1.2 ms per step at 16K on 4 boards — [nc README](../../docs/new-fpga-core.md).
- FPGA sparse attention exists in research: FAST-Prefill (long-context prefill with dynamic sparse attention) on an Alveo card with HBM — [arXiv 2602.20515](https://arxiv.org/abs/2602.20515).

### Inferences
- [E] Index at 256K: 1,280 B x 262,144 = 336 MB (Strata figure). One pass: 9.2 ms on 1 board, 4.6 on 2, 2.3 on 4. GPU today: 3.5 ms. So 1-2 boards are slower; 4 boards save at most 1.2 ms of 26 ms (about 5 %) before 10 query round trips and engine limits. Three draft tokens could share one pass, which helps. TritFabric's own sizing (160 B/token, about 168 MB at 256K) would halve the board times; the two sizings conflict and I did not resolve why.
- [E] Side benefit: moving the index frees about 0.3 GiB VRAM, about 230 experts.
- [E] KV cells on the board for the GPU: 2,048 x 1,056 B x 10 layers = 21.6 MB per token, about 3 ms over PCIe via host RAM (no GPU-FPGA peer path assumed on GeForce), against reading VRAM/RAM directly. Negative.
- [E] Attention on the board over board-resident KV: bytes fit easily (21.6 MB / 36.47 GB/s = 0.6 ms per board), but it needs softmax/RoPE/attention RTL that does not exist; the design decision was to keep it on the host because it is only 3-5 ms there ([architecture.md](../../docs/architecture.md)).
- KV compression for capacity is already a software switch (`--kv q4_0`, halves it). An FPGA compressor would sit off the data path. No use.

### Gaps
- Index size discrepancy (Strata 1,280 B/token vs TritFabric pools) not explained.

## Per-layer n-gram (PLE) table, lm_head, sampling, grammar

### Takeaway
The table is tiny per token and huge at rest, so it is a RAM/disk capacity matter, not a compute one. lm_head would be slower on the boards than on the GPU. Sampling and grammar are branchy, small CPU work.

### Cited Findings
- Table: 13.11 GiB Q5_0, 160,003,584 rows of 128 values; 16 hashed rows per token — [config.hpp](https://github.com/flufy3d/TritFabric/blob/226e6eb/host/include/tritfabric/config.hpp), [ple_lookup.cpp](https://github.com/flufy3d/TritFabric/blob/226e6eb/host/src/ple_lookup.cpp).
- [M-repo] `ple` 0.407 ms/token warm (0.6 %) — [G3 report](../../reports/m3-host-engine-g3.md). On a hard disk 40-90 ms/step, moving to SSD took decode from 6.47 to 11.96 tok/s — [faq.md](../../docs/faq.md).
- lm_head is 417 MB Q6_K over 248,320 words — [port assessment](../../reports/m2-qwen4-port-assessment.md). [M-repo] A board reads half of it (198.9 MiB) at 36.47 GB/s — [G4 report](../../reports/m4-gate-g4-onboard.md).
- [E-repo] GPU output time 1.9 ms (Strata model); [M-ext] 1.33 ms on 1660 SUPER (Bantam, above).
- XGrammar works by building a vocabulary-sized token mask each step — [XGrammar docs](https://xgrammar.mlc.ai/docs/latest/start/constrained_decoding.html). Recent work says CFG engine overhead is still very high for complex grammars and cuts it up to 75x offline, to 1.2-2x overhead — [arXiv 2605.29986](https://arxiv.org/abs/2605.29986) (batched serving, not this setup).

### Inferences
- [E] PLE per token: 16 x 88 B = 1.4 KB. In board DDR4 the table needs 3 boards (13.5 GiB, leaving almost nothing) or a quarter/third of each of 4; lookup costs a round trip of a few us. It cannot beat a warm page cache. Only value: 13 GiB less RAM (relevant because `dual` wants about 43 GiB), and no cold-disk stalls. But it displaces experts/trunk on the boards; 32 GB more system RAM is simpler.
- [E] lm_head on boards: 11.4 ms on 1, 5.7 on 2, 2.9 on 4, plus sending the hidden state; GPU 1.3-1.9 ms. Negative even with 4. In the boards-only TritFabric engine it is already split host/FPGA.
- [E] Softmax/Top-k over 248K logits is about 1 MB of data, well under 1 ms on a CPU. A board would need the logits sent to it (1 MB = 0.14 ms) and saves at most that order.
- Grammar masks come from a pushdown automaton with a stack: irregular, pointer-chasing, a poor FPGA fit; CPUs can run it in parallel with the GPU step.

### Gaps
- Neither sampling nor grammar time is measured anywhere in the repo.
- I found no FPGA work on grammar-constrained decoding (one search only; not proof of absence).

## Speculative drafting: n-gram lookup, draft model on the FPGA

### Takeaway
N-gram lookup costs nothing worth moving; what speculation needs is cheap verification, which is matmul work. A draft model on the boards could at best remove the 2.2 ms draft cost, and needs a new engine type.

### Cited Findings
- [M-repo] 4-token n-gram speculation on a live board: 30.35 tok/s on copy-heavy text (100 % accepted), 26.95 code, no gain on ordinary text — [m5 report](../../reports/m5-live-heterogeneous.md).
- [M-ext] MTP on 6 GB cards: -20 to -30 % with draft experts on CPU, +4 to +15 % with them on the GPU — Bantam notebook 5.10, quoted in [repo_bottleneck.md](../Mehr%20Nutzen%20für%20die%20FPGAs/repo_bottleneck.md).
- The fork can already place the MTP layer's experts on the boards; untested. DFlash2 sits on the main GPU and takes VRAM from the expert cache — [bantam.md](../../docs/bantam.md).
- DFlash2 for this model has about 395M parameters (secondary source) — [MindStudio](https://www.mindstudio.ai/blog/qwen4-35b-dflash2-speculative-decoding/).
- TritFabric's BF16/F32 engines process one token at a time and were at least 9x slower than the CPU host — [m5 prefill report](../../reports/m5-prefill-adr0007-g5.md).

### Inferences
- [E] Ran `estimate_strata.step()`: base 22.5 ms. Freeing the draft VRAM alone (`draft_mib=0`) gives 23.0 ms (more experts move to the main card, which then limits), so VRAM is not the gain. If the draft also cost 0: 20.9 ms, about +8 % at equal acceptance. That is the ceiling for an external drafter.
- [E] DFlash2 at 8 bit (about 0.4 GB) read once per pass: 11 ms on 1 board, 2.7 on 4. So one board is far too slow; 4 boards are at break-even unless drafting overlaps with verification (needs pipelining that engines do not have). Needs attention RTL and transfer of target hidden states.

### Gaps
- Real DFlash2 acceptance and cost on these cards never measured.

## Long prompt prefill, sessions for several users, board DDR4 as a cache tier

### Takeaway
Boards are not shown to speed up prefill. As a session store, host RAM and NVMe are good enough; board DDR4 matters only if RAM is full and the boards are otherwise unused.

### Cited Findings
- [M-ext] 213K tokens took about 14 minutes on a 6 GB card (Bantam) — [README](../../README.md).
- [M-repo] Board-only engine prefill 98.5 tok/s at 32K (5.49 min, host alone 9.05) — [WP33 report](../../reports/m5-wp33-prefill-opt.md). The fork expects boards in prefill to be slower than GPU-only — [bantam.md](../../docs/bantam.md).
- TritFabric snapshot: about 63 MiB + 13 KiB per token; restore about 0.1 s per 10K tokens from the OS file cache — [server.md](../../docs/server.md).
- Strata session files: about 1.2 GB per 63K-token conversation; save/restore on one slot only; parked conversations live in host RAM (auto budget up to 8 GiB or more) with an optional SSD tier — [Strata DETAILS](https://github.com/niko1221/strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/docs/DETAILS.md).
- A llama.cpp issue reports slot restore doing nothing with a multimodal Qwen3.5 setup; check before relying on it — [llama.cpp #26676](https://github.com/ggml-org/llama.cpp/issues/26676).
- `serve --users N` splits context and speed between slots — [users.py](../../scripts/servers/users.py), [README](../../README.md).

### Inferences
- [E] 256K session: about 3.4 GiB (TritFabric format) or about 5 GB (Strata, scaled linearly). Transfer: board 7.1 GB/s = 0.5-0.7 s; NVMe at an assumed 3 GB/s = 1.2-1.7 s; SATA SSD 0.5 GB/s = 7-10 s; host RAM faster than the board. 4 boards = 18 GiB = about 3-5 such sessions, and only if they hold nothing else. Re-reading instead costs minutes, so keeping any copy matters far more than where.
- [E] Effort: DMA in both directions exists (loopback 7.07-7.10 GB/s measured), but a standalone store needs a host-side manager and hooks in Strata/llama.cpp. M.
- [E] Prefill: a 512-token block touches nearly all experts, so boards holding all experts would avoid uploads (the earlier note puts the experts-only ceiling at about 700-1,000 tok/s on 4 boards), but the GPU trunk time in prefill is unmeasured; realistic range 0.8x-1.5x ([repo_bottleneck.md](../Mehr%20Nutzen%20für%20die%20FPGAs/repo_bottleneck.md)). This is expert matmul work, not a new stage.

### Gaps
- No split of GPU prefill time into layers vs expert uploads; decides whether prefill offload is worth anything.
- Strata's prefill rate on this pair is unmeasured.

## Other stages considered

### Takeaway
None is a good target.

### Cited Findings
- Delta-net: 30 layers, 17 (Bantam) or 10 (newer engine) launches each — [gpu-launches.md](../../docs/gpu-launches.md); 60 MiB f32 state, about 4.4 ms on CPU [M-repo] — [architecture.md](../../docs/architecture.md). The new core has it in simulation (`nc_gdn`) — [nc README](../../docs/new-fpga-core.md).
- Vision tower: 2.5 s for a 240-token picture, 14.4 s for 1,000 tokens on the CPU [M-repo] — [server.md](../../docs/server.md).
- Loop guard, chat template, tool-call parsing run in the server — [server.md](../../docs/server.md).

### Inferences
- [E] Delta-net state on one board: 60 MiB read and written = 126 MB = 3.5 ms per token plus a round trip in every layer; no better than CPU/GPU. It only makes sense inside the whole-model core, where all data already lives on the boards.
- Vision tower: run it on a GPU if it is too slow; it is compute-bound attention, which the boards lack.
- Embeddings/reranker or speech-to-text as a side job: possible but separate products; the earlier note rates large embedders/rerankers poor on this card ([fpga_uses.md](../Mehr%20Nutzen%20für%20die%20FPGAs/fpga_uses.md)).
- Tokenizer, template, loop guard: microseconds; nothing to move.
- Where the boards do add capacity without new RTL: a second independent server (`dual`), already in the README.

### Gaps
- No measurement of any stage on real boards beyond upstream's single-board tests.
