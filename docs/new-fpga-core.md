# New core (NC): the whole model on the boards, made for 3-bit files

> **Priority: [3 bit first](decisions/0008-three-bit-first.md).** This is the FPGA design that computes 3-bit weights natively. It is simulated only.

The design is [`patches/tritfabric/04-new-fpga-core.patch`](../patches/tritfabric): after `bin/bun-engine fpga build` it lies in `third_party/tritfabric/fpga/rtl/nc`.

**State: in work, simulated only.** No Quartus run, no board, no real model. Today's bitstream (`fpga/rtl/core`) stays as it is.

## Idea

One pass over the weights reads 2.3 GB outside the experts, plus the chosen experts. DDR4 (36 GB/s per board) is the limit, not the arithmetic. So:

- **8 tokens per pass:** the last one plus 7 guesses of a DFlash2 draft model on the GPU. Accepted guesses are free tokens.
- **The weights stay as small as in the file.** The core computes ggml's IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q6_K and Q8_0 directly, the formats of the
  matrices in Unsloth's UD-IQ3_XXS. Only the order of the bits changes, not one weight. The exception is the router: F32 in the file, 8 bits here.
- **DDR4 never waits.** The next matrices are read while the present one is still being computed, exchanged or normalized.

## Speed

Simulated at 200 MHz, 8 tokens, UD-IQ3_XXS as in the file. The DDR4 model matches the 36.47 GB/s measured on a real board.

| Part of a step | 4 boards | 3 boards | 2 boards |
|---|---:|---:|---:|
| Experts, 40 layers, 45 different ones per layer | 17.6 ms | 23.4 ms (calculated) | 35.2 ms |
| Everything else in the 40 layers, with the linear attention | 13.6 ms | 18.3 ms | 26.9 ms |
| Output matrix (calculated) | 3.0 ms | 3.9 ms | 5.9 ms |
| Sparse attention, 16K window (products only, calculated; [what is built](#sparse-attention)) | 1.2 ms | 1.5 ms | 2.3 ms |
| Guessing on the RTX 2060 (assumed) | 3-5 ms | 3-5 ms | 3-5 ms |

45 different experts for 64 choices is an assumption. One outside measurement is lower: 21.9 different experts for 4 tokens x 8 choices = 0.68, on
Qwen3.5-35B, not Qwen4 ([2610.38981](https://arxiv.org/abs/2610.38981), table 20); here 4 tokens are assumed to be 0.80. tok/s: `python3 benchmarks/estimate_newcore.py`, table [below](#estimates).

**What the read-ahead is worth:** a layer has about 18,500 cycles of waiting (norms, exchange, linear attention); 92-95 % of them are hidden behind
reads. An exchange that takes 2 us longer costs 0.5 ms per step on 4 boards, 8 us longer 2.2 ms.

**The GPUs are the largest reserve.** Together they read about twice as fast as 4 boards. Computing the most used experts there would cut the 17.6 ms to about
8 (estimate), and 2 or 3 boards would be enough for the model. The boards are ready for it (`away` in `nc_moe.sv`, mailboxes in `nc_xchg.sv`); the
program for the GPUs does not exist.

## Step

1. The GPU guesses 7 tokens. The host looks up embeddings and n-gram rows for all 8 and sends them.
2. The boards compute 40 layers without the host. Every board holds a part of every matrix (rows, columns, heads); results go from board to board
   over PCIe.
3. The output matrix gives the best token per position, the host keeps the matching prefix (m tokens) and sends m with the next step.
   GDN states and KV cells of rejected tokens are never written, so there is nothing to undo.

## Blocks

| Block | File | Does | State |
|---|---|---|---|
| Matrix unit | `nc_mvu.sv`, `nc_mvu_ch.sv` | Y = W X for up to 8 tokens, one matrix after the other without a gap | simulated, bit-exact |
| Weight decoder | `nc_dec.sv`, `nc_grid_rom.sv` | the six formats, code books of the 3-bit ones | simulated, bit-exact |
| Memory | `nc_mem.sv` | one DDR4 interface for weights (read ahead) and GDN states | simulated |
| Matrix block | `nc_mat.sv` | matrix unit + job list + memory | simulated |
| Experts | `nc_moe.sv` | router, top 8, shared expert, all chosen experts, weighted sum | simulated against double precision |
| Linear attention | `nc_gdn.sv`, `nc_gdn_mem.sv` | one pass over the state for 8 tokens, next to the matrix unit | simulated |
| Around it | `nc_gdn_io.sv` | before: convolution over 4 tokens, SiLU, q and k to length 1; behind: norm and gate of the output | simulated, error below 1e-6 |
| Hyper-connections | `nc_hc.sv` | norm, gate, new residual stream; 16 values per cycle | simulated, error below 1e-6 |
| Functions | `nc_func.sv` | sigmoid, SiLU, softplus, exp, 1/sqrt | simulated, error below 1e-6 |
| Quantizer | `nc_quant.sv` | fp32 to 8 bit with a scale per 256 values | simulated |
| Exchange | `nc_xchg.sv` | 1 to 4 boards, up to 2 GPUs | simulated behind a model of PCIe |
| Probe | `nc_probe_core.sv` | the matrix unit behind today's shell, to measure it on a board | simulated |
| Sparse attention: choice of the cells | `nc_qsa_sel.sv` | score of every pool of 4 cells, the best 512, their cells ([below](#sparse-attention)) | simulated, the reference's cells except at equal scores |
| Sparse attention: softmax | `nc_qsa_softmax.sv` | exp(score - largest) and 1 / sum, one query head at a time | simulated against double precision |
| Sparse attention: the rest | - | products on the matrix unit, pooled keys, reading the cells, rotation, wiring | open |
| Output | `nc_topk.sv` | the best 64 of 248,320 tokens per position, from the matrix unit's stream | simulated against a full sort |
| Sequencer | - | runs the layer program, plus the compiler for it and the weight packer | open |
| Shell | - | a second PCIe window, DMA descriptors from the core | open |

## Matrix unit and formats

| Format | Bits per weight in DDR4 | Weights per cycle, 5-8 tokens | 1-4 tokens (x2) | DDR4 speed reached, 8 tokens |
|---|---:|---:|---:|---:|
| IQ3_XXS | 3.09 | 512 | 1,024 | 37.4 GB/s |
| IQ3_S | 3.52 | 512 | 1,024 | 37.2 GB/s |
| Q4_K | 4.5 | 512 | 1,024 | 37.0 GB/s |
| IQ4_XS | 4.5 | 256 | 512 | 28.8 GB/s, with x2 36.6 |
| Q6_K | 6.75 | 256 | 512 | 36.7 GB/s |
| Q8_0 | 9 | 256 | 512 | 36.6 GB/s |

- 1,024 DSP blocks: two weights of neighbouring rows share an activation, so one 18x19 multiplier gives two products (`nc_mac_tile`).
- **x2:** an expert is rarely chosen by more than one token of a pair (p, p + 4). Then both lanes of the pair work for the same token, on two halves of a
  block: twice the weights per cycle. Nearly all expert matrices run like that, so DDR4 is the limit for them too.
- IQ3_XXS: the outermost level of ggml's code book does not fit the multiplier (15.5 instead of 15). A second small sum adds the missing part, so it is exact.
- Q8_0: 8 scales of 32 weights become 16-bit integers times one fp16. Exact as long as no scale is above 2^-8.
- Integer sums are exact, then FP32 with the rounding of the Arria 10 DSP.
- The sum over the experts is made in the result memory of the unit (`old`), the router's weight sits in the scale of the activations. No extra adders.

## Linear attention

- The state of a head (128 x 128, fp32) is read and written **once** per step, not once per token. The effect of the 8 tokens on each other comes
  from 8 x 8 small products, see the header of `nc_gdn.sv`.
- The write-back contains only the tokens accepted in the step before, so a rejected guess never reaches the state.
- **Before and behind it** (`nc_gdn_io.sv`): the convolution takes one row of 8 tokens every 4 cycles, 512 cycles per vector of 128 rows, and keeps
  the 8 inputs of a step beside the 3 older ones. The next step picks the right 3 by the accepted count, so here too a rejected guess leaves nothing
  behind. q and k are shared by two heads, so a head costs 1,024 cycles on average; the gated norm needs 1,024 as well. Both are shorter than the
  state pass and run next to it. Tested alone; not yet wired to `nc_gdn_sys`, which needs the sequencer.
- 2,491 cycles per head. It starts when the first head's rows leave the matrix unit and runs next to it; the states share DDR4 with the weights. That saves
  1.8 ms per step on 4 boards against one after the other.
- Error against double precision over 400 steps with random acceptance: 1e-5 on average, 8e-5 at most. The 8-bit activations that follow are coarser.
  The effect on real text has not been measured.

## Sparse attention

Two parts of it are built, each alone, with the reference `qsa_sparse_fa.cpp`. Both are off by nature: nothing instantiates them yet, and the
bitstream of today does not hold them.

- **Cells** (`nc_qsa_sel.sv`): takes the dot products of the 4 index heads with every pooled key, adds max(q . k, 0) / sqrt(128) as the reference
  does and keeps the 512 pools with the largest scores, by radix over the stored scores (3 passes, one histogram). Then the cells of these pools
  and of the pool that is not full yet, ascending. Equal scores at the boundary: the lower pool wins; the reference leaves that to
  `std::partial_sort`, so there the two can differ. The dot products are meant to come from the matrix unit, in 8 bits; the host computes them in
  fp32, so the scores will differ a little. That effect is not measured.
- **Softmax** (`nc_qsa_softmax.sv`): e = exp(score - largest) per cell and 1 / sum(e). The weighted sum of V is not in it.
- **Too slow as they are.** Simulated cycles at an assumed 200 MHz, one unit of each: the choice takes 27K cycles per token and layer at 16K and
  334K at 256K, the softmax 5.2K per head. For one step (8 tokens, 10 layers, 16 heads) that is 11 ms (16K) or 134 ms (256K) for the choice and
  33 ms for the softmax. The 1.2 ms of the [table above](#speed) count only the products; they do not hold with these units. Several units,
  or fewer passes, are open.
- By hand: 7 and about 6 DSP blocks; block RAM for 65,536 scores (about 100 M20K). Not compiled in Quartus.

## Several users

Four user slots are part of the design. The sequencer that will run them is not built.

- Each of the 8 token positions of a step belongs to one user. Matrix unit, experts, norms, hyper-connections and output work per position and do not care.
- Linear attention: one job per user and head, with that user's tokens in the first positions and that user's accepted count. The unit needs nothing
  extra; `tb_gdnmem` runs users in turn with their own states, counts and new chats.
- A new chat in a slot: `start_fresh` reads the old state as zero, so no pass has to write zeros first.
- Each user has an own state in DDR4 (71 MB for the whole model), plus k, d, a of the last step and, once they exist, KV cells and convolution history.
- Price per extra user and step: 142 MB of state traffic (1 ms on 4 boards) and 3 ms of the linear attention unit on 4 boards, of which the matrix work
  hides a part. How large a part was not simulated.

## Output

- The scores of a part of the output matrix run past two chains of 64 stages, one value per cycle and DDR4 channel for all 8 positions. No result memory
  and no second read is needed. On 4 boards the matrix is slower (3 ms) than the chains (1.2 ms), so they cost no time.
- The host merges the 2 x 64 of every board; that is exact. Samplers that need every score (penalties, grammars) read the matrix unit's result memory
  instead. About 10K ALMs and no DSP block (by hand).

## Exchange

- Every board writes its part straight into the memory window of the others. A receiver only counts bytes per sender; all there = go on. No locks, and the
  order of the packets does not matter. Everybody sends at least 32 bytes per round, otherwise a board could be overtaken.
- 4 boards, 4 KiB each: 829 cycles on average = 4.1 us at 200 MHz, **if** the PCIe switch needs 0.5 to 1 us. That is an assumption; `nc_probe --p2p` measures it.
- **GPUs** get a round through a buffer in host memory: the block, then a flag. A program that stays on the GPU polls the flag and writes its answer into a mailbox
  on every board. There and back: 12 us with 4 boards and 2 GPUs, without computing time, with assumed delays.

## Does it fit?

Of 1,518 DSP blocks per board: matrix unit 1,104, linear attention 150 and about 32 around it, hyper-connections 132, quantizer 22, experts about 19 = **about 1,459**. The 59 left
have to do for the sparse attention, so its products must run on the matrix unit. That is tight.
Block RAM: about 1,050 of 2,713 (read-ahead 464, activations 240, code books 128, exchange 98, state buffers 60, rest).
Logic: the matrix unit needed 90-100K of 427K ALMs before the x2 mode. All counts come from yosys or by hand, not from Quartus.

## Test

```bash
third_party/tritfabric/fpga/sim/nc/run.sh                      # Verilator, everything: about 20 minutes on 2 cores
third_party/tritfabric/fpga/sim/nc/run.sh moe chain            # or by name: probe mvu moe gdn gdnpre gdnpost gdnmem chain func xchg hc quant topk qsasel qsasm
build-linux/nc_probe --mock             # the board tool without a board
```

| Test | Checks |
|---|---|
| `mvu`, `probe` | every format, 1 to 8 tokens, x2, jobs back to back: bit for bit what ggml's weights demand (845,000 results) |
| `moe` | a complete expert layer from random ggml blocks: relative error 2e-7 against doubles, up to 3e-4 when an activation lies exactly between two 8-bit steps; also with experts left to a GPU |
| `gdnmem` | states in DDR4 stay right over many steps while weights stream past, also with a full read-ahead memory; 4 users take turns and begin new chats |
| `gdnpre`, `gdnpost` | convolution history over 60 steps with random acceptance, rows with and without pauses, 60 heads back to back: largest error 5e-7 against doubles |
| `chain` | time of all matrices of a layer on N boards, real matrix unit, real linear attention, one DDR4 |
| `xchg` | random stalls, packets out of order, a dead board, GPUs that answer in shuffled pieces |
| `topk` | ties, NaN, infinities, padding rows, and output matrices straight from the matrix unit: every rank equals a full sort |
| `qsasel` | 120 tokens up to 256K, one after the other: the cells of the reference; where equal scores straddle the boundary, those of the lower pools |
| `qsasm` | 1 to 4,096 cells: e within 2e-7, 1 / sum within 1e-6 of doubles |

On real hardware:

```bash
third_party/tritfabric/fpga/shell/make_nc_probe.sh             # project for Quartus Prime Pro 25.1 (paid); the script names the commands
build-linux/nc_probe --live             # with output_files/nc_probe.sof on the board; goal: 30 GB/s with IQ3_XXS and 8 tokens
build-linux/nc_probe --p2p              # two boards, works with today's bitstream; goal: below 10 us
```

Not checked yet: the DSP instances (`NC_A10_DSP`) in Quartus, timing, and whether `tf_shell.sdc` still names registers that are gone.

<a id="estimates"></a>
## What it could bring: estimates

Open steps: [#61](https://github.com/BenediktChlopik/bun-engine/issues/61).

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
| Different experts 0.68 at 4 tokens as measured on Qwen3.5, other token counts estimated from it | 100 |
| Non-expert weights at 4 bits | 108 |
| Guessing in 2 ms | 99 |
| 256K window | 90 |
| Board exchange 10 us slower | 89 |
| Only 60 % of the DDR4 speed | 62 |

</details>

**Another open FPGA core, for comparison: [openTPU](https://github.com/FeSens/openTPU)** (Apache 2.0, SystemVerilog). Claimed by its authors, not
verified: Qwen3.6-35B-A3B at 34.7 tok/s on one VU9P card with DDR4; in a later test 65.1 on two cards against 33.3 on one. It uses a 4-bit format of its
own, only a few tokens were compared, and one mismatch between one and two cards is listed. Not comparable with the estimates above: other chip (not
Arria 10) and other files (not IQ3).

<a id="several-users-estimates"></a>
### Several users: estimates

Total tok/s of all users, estimated ([report](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/FPGA%20architectures%20for%20throughput%20and%20sharing.md)).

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
