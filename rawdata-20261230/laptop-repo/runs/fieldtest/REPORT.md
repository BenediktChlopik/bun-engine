# Field test of bun-engine

Commit `fdd8683fe097`, 2026-12-29 18:04. Made by `bin/bun-engine fieldtest`; every figure was measured on this PC.

| Step | Question | State | Minutes | Result |
|---|---|---|---:|---|
| pc | what this PC is and what holds it down | done | 0.0 |  |
| day | where a day of your server went, from its log | done | 0.0 |  |
| build | the engine with today's patches | done | 0 |  |
| usual | RustingStrata as it starts by itself, behind a new prompt | not run |  |  |
| strata | Strata on the same prompt (only if it is set up) | not run |  |  |
| load | how busy card, CPU and SSD are; is the SSD read during a prompt? | not run |  |  |
| tune | the fastest settings | done | 87.2 | best    : writes 47.4, reads 528, writes 35.7 behind the long prompt, reads the long prompt at 593 tok/s (as set up: writes 38.4, reads 553) / goal    : 30 tok/s writing and 300 reading: reached |
| check | does the tuned engine give the same answers? | not run |  |  |
| tuned | the tuned engine behind the same prompt | not run |  |  |

**Not in here,** because it takes more than one PC or a day: a coding agent for a day on RustingStrata (then `bin/bun-engine logs --day`), and laptop and server as one model
(`bin/bun-engine cluster --rusting me@laptop`) against one server on each.

## pc

```text
$ bin/bun-engine hardware
mainboard : LENOVO LNVNB161216 (BIOS FSCN18WW 01/01/2021)
CPU       : AMD Ryzen 7 4800H with Radeon Graphics, 8 cores, 16 threads, governor schedutil
RAM       : 15 GiB, swap 15 GiB; modules: 8 GiB at 3200 MT/s, 8 GiB at 3200 MT/s
NUMA      : 1 node(s)
IOMMU     : translates what goes to a card (DMA-FQ, identity)
GPU       : 0000:01:00.0 NVIDIA GeForce RTX 2060, 6144 MiB, 56 C; now gen1 x8, 2.0 GB/s, at best gen3 x8, 7.9 GB/s
GPU       : 0000:04:00.0; now gen4 x16, 31.5 GB/s, at best gen4 x16, 31.5 GB/s
sensors   : amdgpu 50 C, k10temp 66 C
free disk : 157 GiB

limits:
- GPU 0000:01:00.0: its slot gives x8 of x16. Data moves 2x slower; use a slot with more lanes.
- The IOMMU translates every copy to a card (DMA-FQ). On another PC prompts were read about 30 % faster with iommu=pt on the kernel command line; that changes the system, so ask its owner first.
```

## day

```text
$ bin/bun-engine logs qwen --day
no request in this log: Strata writes "[strata] request prompt ...", RustingStrata "done: key=... prompt=... tok (... cached)"
$ bin/bun-engine logs rusting --day
no request in this log: Strata writes "[strata] request prompt ...", RustingStrata "done: key=... prompt=... tok (... cached)"
```

## build

```text
the engine that was tuned
```

## tune

```text
best    : writes 47.4, reads 528, writes 35.7 behind the long prompt, reads the long prompt at 593 tok/s (as set up: writes 38.4, reads 553)
goal    : 30 tok/s writing and 300 reading: reached
start it: bin/bun-engine start rusting   (~/src/bun-engine/runs/rusting/start-tuned.sh)
then    : bin/bun-engine rusting check
all     : ~/src/bun-engine/runs/rusting/tune.json
patches : turned on: 03 10; turned off: 16; no gain: 01 08 09 11 15 20 32 40 49; always on: 13 18 31 34 39 41 43 44 50 51; only for "pool talk": 17; only with --boards: 25; only with --loops: 27; only for DeepSeek: 26 28; only on two PCs: 29; only with --shelf: 37; not tried here: 02 04 05 06 07 12 14 19 21 22 23 24 30 33 35 36 38 42 46 47 48 52   (patches/rustingstrata)
```
