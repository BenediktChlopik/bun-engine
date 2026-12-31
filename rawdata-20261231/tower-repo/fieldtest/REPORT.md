# Field test of bun-engine

Commit `c15f388684cb`, 2026-12-29 19:02. Made by `bin/bun-engine fieldtest`; every figure was measured on this PC.

| Step | Question | State | Minutes | Result |
|---|---|---|---:|---|
| pc | what this PC is and what holds it down | done | 0.0 |  |
| day | where a day of your server went, from its log | done | 0.0 | reading  : by how much a request had to read |
| build | the engine with today's patches | done | 0 |  |
| usual | RustingStrata as it starts by itself, behind a new prompt | not run |  |  |
| strata | Strata on the same prompt (only if it is set up) | not run |  |  |
| load | how busy card, CPU and SSD are; is the SSD read during a prompt? | not run |  |  |
| tune | the fastest settings | done | 56.5 | best    : writes 33.5, reads 497, writes 26.5 behind the long prompt, reads the long prompt at 465 tok/s (as set up: writes 34.9, reads 315) / goal    : 30 tok/s writing and 300 reading: missing 4 tok/s in writing |
| check | does the tuned engine give the same answers? | not run |  |  |
| tuned | the tuned engine behind the same prompt | not run |  |  |

**Not in here,** because it takes more than one PC or a day: a coding agent for a day on RustingStrata (then `bin/bun-engine logs --day`), and laptop and server as one model
(`bin/bun-engine cluster --rusting me@laptop`) against one server on each.

## pc

```text
$ bin/bun-engine hardware
mainboard : ASUSTeK COMPUTER INC. PRIME B350M-A (BIOS 5220 09/12/2019)
CPU       : AMD Ryzen 5 2600 Six-Core Processor, 6 cores, 12 threads, governor performance
RAM       : 31 GiB, swap 16 GiB; modules: unknown (udevadm says nothing)
NUMA      : 1 node(s)
IOMMU     : passes it through
GPU       : 0000:08:00.0 NVIDIA GeForce GTX 1660, 6144 MiB, 75 C; now gen3 x16, 15.8 GB/s, at best gen3 x16, 15.8 GB/s
sensors   : k10temp 67 C
free disk : 84 GiB

no limit found (a GPU's link slows down while it idles; that is normal)
```

## day

```text
$ bin/bun-engine logs qwen --day
requests : 13, 9 min of work: 69 % reading prompts, 31 % writing answers
tokens   : 189,516 sent, 63.0 % of them known already; 51,181 read, 1,396 written; answers of 200 tokens and more at 28.7 tok/s
reading  : by how much a request had to read
           under 256 tokens            5 requests    3.7 % of the reading     9 tok/s
           256 to 1,024                5 requests   34.5 % of the reading   148 tok/s
           16,384 to 65,536            2 requests   61.7 % of the reading   101 tok/s
long     : 2 reads of 20 s and more took 93 % of the reading, 65 % of all the time
           nothing known    2 reads, 6 min   (a new chat, a restart, or a chat that the engine had dropped)
           a part known     0 reads, 0 s   (the chat came back changed, or its last try was ended early)
free     : 1.5 of 1.6 h, 2 pauses over 30 min (76 min), 8 shorter ones (13 min)
ended    : 1 requests were ended by their program while the prompt was read: 0 s and 3,840 tokens read for them.
           A time limit in the program that is shorter than a long read does this; so does a new message while it reads
$ bin/bun-engine logs rusting --day
bun-engine: no log yet: nothing was started as rusting
```

## build

```text
the engine that was tuned
```

## tune

```text
best    : writes 33.5, reads 497, writes 26.5 behind the long prompt, reads the long prompt at 465 tok/s (as set up: writes 34.9, reads 315)
goal    : 30 tok/s writing and 300 reading: missing 4 tok/s in writing
start it: bin/bun-engine start rusting   (/work/repo/runs/rusting/start-tuned.sh)
then    : bin/bun-engine rusting check
all     : /work/repo/runs/rusting/tune.json
patches : stays on: 16; no gain: 01 03 08 09 10 11 15 20 40; always on: 13 18 31 34 39 41 43 44 50 51; only for "pool talk": 17; only with --boards: 25; only with --loops: 27; only for DeepSeek: 26 28; only on two PCs: 29; only with --shelf: 37; not tried here: 02 04 05 06 07 12 14 19 21 22 23 24 30 32 33 35 36 38 42 46 47 48 49   (patches/rustingstrata)
```
