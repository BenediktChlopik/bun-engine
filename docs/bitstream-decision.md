# Is a new bitstream worth it? (task 071)

> **Priority: [3 bit first](decisions/0008-three-bit-first.md).** Read UD-IQ3 results first; ternary (AitherZeal) results are about the secondary path.

> **Correction after an independent check:** the 3-board baseline below cuts the rows evenly (13.6 ms). The code cuts `down` rows first (10.6 ms),
> so the workaround gives 26-29 tok/s, not 24-27; options d/e add about 9 % (not 16-19 %) and `down` on the CPU about 10 % (not 20 %). Four boards and the
> "no" verdict hold.

**Decision: no, not now.** Calculated, nothing measured. No option gives the whole system 10 % more tok/s in the Qwen4 setups once the
software uses the CPU well. One exception: a double-rate Q4_K engine is worth about 13 % for Muse, and only for Muse.

Command: `python3 benchmarks/estimate_bitstream.py` (constants from `benchmarks/estimate_tps.py`). Every tok/s figure below comes from it.
Inputs that were measured on one real board: cycles, 36.47 GB/s of DDR4, 2.7 us round trip
([G4 report](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m4-gate-g4-onboard.md)), boards-only times ([M5 report](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m5-live-heterogeneous.md)).

## Verdict per option

Gate: at least 10 % more tok/s for the whole system. "Workaround" is the bitstream of today with four experts side by side per down job.
"Best software" may also move down matrices or more rows to the CPU, at an assumed 30 GB/s; the options may do the same.

| Option | One RTX 2060, 3-4 boards, UD-IQ3: over the workaround | over best software | Two GPUs, boards on misses | Muse, over best software | Boards only | Verdict |
|---|---:|---:|---:|---:|---:|---|
| a: Q4_K at 2 words per cycle | 9-11 % | 1 % | 0-2 % | **12-14 %** | 3-4 % | **no**; yes only if Muse is the main use |
| b: 200 MHz | 4-5 % | 0 % | 0-1 % | 4-5 % | 2-3 % | **no** |
| c: native IQ3 engine | 3-10 % | 0-1 % | 0-2 % | does not apply | 0 % | **no** |
| d: SwiGLU + down chained | 16-19 % (all of it from e) | 2-4 % | 0-2 % | 5 % | 0 % (ternary has it) | **no** |
| e: 512-column down legal | **16-19 %** | 2-4 % | 0-2 % | 5 % | 0 % | **no**, if down on the CPU works; else yes |

- **a** is not 2 x: DDR4 stops it at 1.45 words per cycle.
- **b**: even 250 MHz gives 1 % with one GPU and 6 % with AitherZeal on it. Only Muse would pass (13 %), and 250 MHz is out of reach.
- **c** needs 1.41 x the multipliers to be faster. With today's multipliers it only saves memory.
- **d** adds nothing to e. Chaining needs the whole down input on one board, so experts can no longer be cut evenly over 3 or 4 boards.
  The busiest board costs more than the saved trip.
- **e** wins against the workaround because a down job then reads a quarter of the words.

## tok/s today and with the best combination

Ranges: pessimistic to optimistic assumptions. "Best" leaves out options that add next to nothing.

| Setup | Workaround | Best software | Best new bitstream | Options in it |
|---|---:|---:|---:|---|
| RTX 2060, 3 boards, UD-IQ3 | 24-27 | 29-32 | 31-35 (+10 %) | a b c d |
| RTX 2060, 4 boards, UD-IQ3 | 24-27 | 29-32 | 32-36 (+12 %) | a b c d |
| RTX 2060, 3 / 4 boards, AitherZeal | 30-34 / 31-35 | the same | 31-35 / 31-36 (+2 %) | b |
| Two GPUs, 3 boards, 16K, 1 token | 37-44 | 38-45 | 38-45 (0 %) | - |
| Two GPUs, 3 boards, 16K, steps of 4 | 44-83 | 44-83 | 44-83 (0 %) | - |
| Two GPUs, 3 boards, 256K full, 1 token | 28-33 | 29-34 | 29-34 (1 %) | a d |
| Two GPUs, 3 boards, 256K full, steps of 4 | 33-63 | 34-63 | 34-63 (0 %) | - |
| Muse, 2 / 3 / 4 boards | 5.6 / 7.2 / 8.5 | 7.8 / 8.9 / 9.8 | 9.3 / 10.6 / 11.6 (+18-20 %) | a d |
| Boards only, AitherZeal, 1 / 3 boards | 20.8 / 29.8 | the same | 21.8 / 31.5 (+4 / +6 %) | a b |

All four options together just reach the gate with one GPU, for more than half a year of work. AitherZeal on the present bitstream gets
almost the same speed. For Muse, "best software" means that the CPU computes rows in parallel to the boards (task 086).

## How much depends on the assumptions

| Assumption (not measured here) | Range tried | Effect |
|---|---|---|
| **CPU speed on Q4_K rows** | 10-40 GB/s | **decides e**: 5-14 % at 10-20 GB/s, 2-4 % at 30, 0 % at 40. a with Muse stays at 11-20 % |
| Handoff per layer | 0.05-0.3 ms | moves one GPU from 34 to 26 tok/s; no single option passes |
| Miss rate, two GPUs | 5-40 % | each option stays below 3 % over best software, all together reach 5 % at 40 % |
| Acceptance, steps of 4 | 0.5-0.93 | 31-59 tok/s, the same for every option |
| Boards hidden behind the GPU | fully / not at all | without any overlap all options together give 2 % |

Assumed as well: a step of 4 tokens costs 1.9-2.35 x the GPU time of one, 80 % of its missing experts are distinct, 5 points fewer cache
hits at 256K. The boards-only model uses the 6-core host of the M5 report, so it is lower than [multicard.md](multicard.md).

## Room on the chip and effort

Used today ([fit report](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m4-wp22-rtl-fit.md), section 5.3): 280,661 of 427,200 ALMs (66 %), 1,017 of 1,518 DSPs, 637 of 2,713
M20K. That report calls about 70 % ALMs the comfortable limit. Wiring is the tight part: 150 % peak demand on long wires.

| Option | ALMs | DSPs | M20K | Fits? | People, rough |
|---|---:|---:|---:|---|---:|
| a | +40K (that report's estimate) = 75 % | +0 with multipliers in ALMs; +512 in DSPs is 11 too many | about +240 | tight | 8-12 weeks |
| b | registers only | 0 | 0 | 200 MHz failed in the first two fits; final Fmax 191 MHz | 3-6 weeks, may fail |
| c | about +30-45K = 73-76 % | about +210 | about +50 | tight; not together with a | 12-18 weeks |
| d | about +10-15K = 68-69 % | about 0-20 | small | yes | 8-12 weeks |
| e | below 1K | 0 | 0 | yes | 1-2 weeks |

ALM figures for c, d and e, all M20K figures and all weeks are my rough guesses, not synthesis results. Add 2-3 weeks once per bitstream
for regression, builds (5-6 hours each, five were needed last time) and a supervised test on a board. Quartus Prime Pro is paid.

e is small because the activation loader already extracts Q8_K blocks at 4-byte offsets (`tf_act_loader.sv`). What blocks it are the checks
in `tf_matrix_core.sv` and `tf_pcie_poll_ring.sv`, and beat counts that must round up. Read in the source, not simulated.

## What to do instead

1. Measure the CPU on Q4_K down matrices. Gate + up on the boards and down on the CPU needs no bitstream and beats the workaround by
   about 20 % at 30 GB/s, 10 % at 20 GB/s and not at all at 15 GB/s.
2. If the CPU stays near 15-20 GB/s and one GPU with UD-IQ3 is the main setup, build **e alone**.
3. If Muse becomes the main use: first task 086 (rows on the CPU, about +15-40 %), then reconsider a.
4. Measure the handoff and the miss rate (tasks 011, 012) and run the script again before anyone writes RTL.
