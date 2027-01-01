# Multi-card (N FPGA boards)

> **Priority: [3 bit first](decisions/0008-three-bit-first.md).** Read UD-IQ3 results first; ternary (AitherZeal) results are about the secondary path.

`--fpga-cards N` (1..8) shards the device side over N boards. Linux/VFIO only (card i = i-th vfio-pci 1172:E003 device).

- Each matrix's device rows `[M-D, M)` are cut into N consecutive slices, one per card; hot experts go round-robin by hotness rank.
- PCIe still carries only activations and partial sums. The host sums experts in router order, so output stays bit-identical to one card.
- Images: `CARDS=3 bin/bun-engine fpga pack` measures the CPU, chooses the shares of board and CPU for every kind of matrix and writes
  `runs/fpga-images-rebal/card0..card2`; `fpga tune` corrects them on the real boards.
- By hand: `fpga_pack_weights --model M --hotness H --out-dir DIR --cards 3 --bf16-raw --hc-down-fpga-frac ...`; run with `--fpga-images DIR`. Its default split
  `default_split_for_cards(N)` only knows the memory bandwidth and is much slower: the boards read one kind of matrix (`hc_up`) at 5 instead of 23 GB/s without
  `--bf16-raw`.
- Multi-card forces `--fpga-prefill off` and `--fpga-moe-host-share 0`. Telemetry/stats cover card 0 only; temperature is the hottest card.
- `CARDS=3 scripts/start_server.sh`.

## Tests
`test_multicard` (no model, no board): shard tiling, N=1..4 matmul bit-identical to the reference, expert residency union/overlap, tickets. **Not tested:** real boards, real model, tok/s.

## Speed estimate
`bin/bun-engine fpga table` prints it: a model with the speeds that were measured for every kind of matrix on one real board and on its i7-5820K
([`reports/m5-live-heterogeneous.md`](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m5-live-heterogeneous.md)). It is within 4 % of nine settings measured there. Several boards are calculated from that. tok/s, one chat, 64K window:

| CPU, relative to the i7-5820K (four memory channels) | none | 1 board | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 0.6 (for example half of the CPU in `dual`) | 9 | 15 | 18 | 20 | 22 |
| 1.0 | 15 | 21 (measured) | 24 | 27 | 28 |
| 1.3 | 19 | 25 | 28 | 30 | 32 |

Earlier versions of this file said 26-30 for two and 33-38 for three boards. That counted every board at full memory speed (36 GB/s), but the boards compute two
of the largest kinds of matrices at 22 to 24 GB/s, and about 15 ms per token stay with the CPU however many boards there are. The
[new core](new-fpga-core.md) removes both limits.

More RAM hardly changes the speed. It keeps the n-gram table (13 GB) in memory and allows longer texts.
