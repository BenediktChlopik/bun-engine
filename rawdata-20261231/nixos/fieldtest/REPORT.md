# Field test of bun-engine

Commit `949a867ce0c8`, 2026-12-31 03:03. Made by `bin/bun-engine fieldtest`; every figure was measured on this PC.

| Step | Question | State | Minutes | Result |
|---|---|---|---:|---|
| pc | what this PC is and what holds it down | done | 0.0 |  |
| day | where a day of your server went, from its log | done | 0.0 | reading  : by how much a request had to read |
| build | the engine with today's patches | done | 0 |  |
| usual | RustingStrata as it starts by itself, behind a new prompt | not run |  |  |
| strata | Strata on the same prompt (only if it is set up) | not run |  |  |
| load | how busy card, CPU and SSD are; is the SSD read during a prompt? | not run |  |  |
| tune | the fastest settings | done | 136.7 | best    : writes 15.4, reads 283, writes 19.2 behind the long prompt, reads the long prompt at 817 tok/s (as set up: writes 2.8, reads 52) / goal    : 30 tok/s writing and 300 reading: missing 15 tok/s in writing |
| check | does the tuned engine give the same answers? | not run |  |  |
| tuned | the tuned engine behind the same prompt | not run |  |  |

**Not in here,** because it takes more than one PC or a day: a coding agent for a day on RustingStrata (then `bin/bun-engine logs --day`), and laptop and server as one model
(`bin/bun-engine cluster --rusting me@laptop`) against one server on each.

## pc

```text
$ bin/bun-engine hardware
mainboard : ASUSTeK COMPUTER INC. PRIME B450M-A II (BIOS 4604 03/22/2024)
CPU       : AMD Ryzen 7 5800X 8-Core Processor, 8 cores, 16 threads, governor performance
RAM       : 23 GiB, swap 16 GiB; modules: 8 GiB at 2133 MT/s, 16 GiB at 2133 MT/s
NUMA      : 1 node(s)
IOMMU     : translates what goes to a card (DMA-FQ)
NVMe      : 0000:01:00.0; now gen3 x4, 3.9 GB/s, at best gen3 x4, 3.9 GB/s
GPU       : 0000:09:00.0 NVIDIA GeForce RTX 3060, 12288 MiB, 57 C; now gen3 x16, 15.8 GB/s, at best gen3 x16, 15.8 GB/s
sensors   : nvme 65 C, k10temp 89 C
free disk : 25 GiB

limits:
- GPU 0000:09:00.0: the slot is gen3, the card gen4.
- The IOMMU translates every copy to a card (DMA-FQ). On another PC prompts were read about 30 % faster with iommu=pt on the kernel command line; that changes the system, so ask its owner first.
- NVIDIA GeForce RTX 3060: 1465 MiB of its memory are in use. If no engine runs now, that is a desktop or a browser, and a model has that much less: about 1054 experts of Qwen4 fewer fit on the card.
- k10temp is at 89 C (more than 85): check the cooling.
- 25 GiB free where the models go: a download may not fit (Qwen4 UD-IQ3_XXS is about 28 GB).
```

## day

```text
$ bin/bun-engine logs qwen --day
requests : 3, 74 s of work: 23 % reading prompts, 77 % writing answers
tokens   : 828 sent, 61.4 % of them known already; 320 read, 25 written
reading  : by how much a request had to read
           under 256 tokens            2 requests  100.0 % of the reading     2 tok/s
           256 to 1,024                1 requests    0.0 % of the reading     -
free     : 0.2 of 0.3 h, 0 pauses over 30 min (0 s), 2 shorter ones (14 min)
$ bin/bun-engine logs rusting --day
bun-engine: no log yet: nothing was started as rusting
```

## build

```text
the engine that was tuned
```

## tune

```text
best    : writes 15.4, reads 283, writes 19.2 behind the long prompt, reads the long prompt at 817 tok/s (as set up: writes 2.8, reads 52)
goal    : 30 tok/s writing and 300 reading: missing 15 tok/s in writing
start it: bin/bun-engine start rusting   (~/src/bun-engine/runs/rusting/start-tuned.sh)
then    : bin/bun-engine rusting check
all     : ~/src/bun-engine/runs/rusting/tune.json
patches : turned on: 01 03 10; turned off: 16; no gain: 08 11 20 40 49; always on: 13 18 31 34 39 41 43 44 50 51 52; only for "pool talk": 17; only with --boards: 25; only with --loops: 27; only for DeepSeek: 26 28; only on two PCs: 29 55; only with --shelf: 37; not tried here: 02 04 05 06 07 09 12 14 15 19 21 22 23 24 30 32 33 35 36 38 42 46 47 48 53 54 56 57 58 59 60   (patches/rustingstrata)
```
