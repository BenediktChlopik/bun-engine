# Multi-card (N FPGA boards)

`--fpga-cards N` (1..8) shards the device side over N boards. Linux/VFIO only (card i = i-th vfio-pci 1172:E003 device).

- Each matrix's device rows `[M-D, M)` are cut into N consecutive slices, one per card; hot experts go round-robin by hotness rank.
- PCIe still carries only activations and partial sums. The host sums experts in router order, so output stays bit-identical to one card.
- Images: `fpga_pack_weights --model M --hotness H --out-dir DIR --cards 3` writes `DIR/card0..card2`; run with `--fpga-images DIR`.
- Default split `default_split_for_cards(N)`: host share 0.5 / 0.5 / 0.23 / 0.12 / 0.05 for N=1..5 (starting point, tune with telemetry).
- Multi-card forces `--fpga-prefill off` and `--fpga-moe-host-share 0`. Telemetry/stats cover card 0 only; temperature is the hottest card.
- `CARDS=3 scripts/start_server.sh`.

## Tests
`test_multicard` (no model, no board): shard tiling, N=1..4 matmul bit-identical to the reference, expert residency union/overlap, tickets. **Not tested:** real boards, real model, tok/s.

## Throughput estimate (R630, 128 GB DDR4) - model, not measurement
Per token 2.347 GB weights stream; one card 36.4 GB/s, host ~50 GB/s, fixed host work ~15 ms.

| cards | ideal tok/s | realistic |
|---|---|---|
| 1 | ~28 | ~22 |
| 2 | ~40 | 26-30 |
| 3 | ~51 | 33-38 |

128 GB RAM barely changes speed (keeps PLE table cached, allows longer context); bandwidth and core speed decide.
