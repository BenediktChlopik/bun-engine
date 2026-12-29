# Launcher, defaults and tuner against the measured logs

State: 29 December 2026, `main` at 3b9cb21. Labels: **M** = measured, by gredo11dev on his PCs; **C** = read in the code; **X** = I ran a counting script or one pure Python function of the repository here; **I** = inferred or calculated. Nothing was started, compiled or fetched. Paths are relative to `/home/claude/bun-engine`; `logs/` means `logs/2026-12-29/`; `engine/` means `third_party/rustingstrata/src/`.

## Ranked list of new changes

### Takeaway
The largest measured loss is not a missing patch: tuned files keep old limits (1,024-token pieces) after an update. Next come a RAM plan that spends the same free RAM twice and does not see a container's limit, and a tuner that decides by its noisiest figure.

### Cited Findings

| # | Change | Where | Evidence | Gain (estimate) | Risk | Test without a card |
|---|---|---|---|---|---|---|
| 1 | Write the source hash into `start-tuned.sh`; on start compare it and say "tuned with an older version, tune --quick again". At once on the laptop: `start rusting --set STRATA_CHUNK_MAX=4096` | `scripts/launchers/rusting_tune.py` `write_start` / `so_far`; `bin/bun-engine:1161-1173` (uses the file whatever its age) (C) | M: 1,024 was kept (the file itself is not in the logs; this is the only gain the run kept) (`logs/laptop/rusting-tune.log:8`); 4,096 read the long prompt at 605 instead of 416 tok/s and wrote 27.9 instead of 30.8 behind it (`:70`, `:72`). `rusting run` now sets 4,096 itself (`scripts/launchers/rusting.py`, `LONG_ENV`), but the tuned file wins | 22,500 tokens read + 500 written: 55 instead of 70 s, -22 % (I, from those two lines; one start each) | writing in the short test of that start was 29.0 against 36.0; noise or real is open | stand-in: old hash in the file, expect the note; `start rusting --dry-run` |
| 2 | RAM plan: take the window's growth off before giving the rest to `--cache-ram` | `scripts/launchers/rusting.py:855`; `ram_plan`; `WINDOW_COUNTED = 65536` | C: only 65,536 tokens of the window are counted (0.32 GiB in 4 bits), a full 256K takes 1.27; then `--cache-ram` gets *all* that is left. See the RAM table: 0.4 to 1.5 GiB too much | less swap in long chats; tok/s not derivable from the logs | a smaller cache means more chats read again, which was 79 % of the server's day. So show both numbers, do not cut blindly | `RUSTING_RAM_GIB=15.4 rusting run --dry-run` and compare |
| 3 | `ram_gib` / `ram_now` read the container's limit too | `scripts/launchers/rusting.py:624-637` (only `/proc/meminfo`); same in `strata.py:162`, `pools.py:146`, `dual.py:146`, `cluster.py:324` | C: the engine itself does it (`engine/memory.rs:69-82`), the launcher does not. The server runs in a Docker container (M, `logs/INDEX.md`). With `--memory=16g` on the 31 GiB host the launcher would choose the 8-bit window and leave the cache at the engine's 4,096 MB | avoids a wrong start; only if a limit is set (unknown) | small | fake `/sys/fs/cgroup/memory.max` through an environment variable, as `hardware.py` does with `BUN_ENGINE_SYS` |
| 4 | Tuner: judge reading by the long prompt from the start, or read one throw-away prompt first | `scripts/launchers/tries.py` `turn` (uses `prompt`); `benchmarks/bench_tps.py` `measure` (the first long read of a start is the counted one) | X from `rusting-tune.log`: 46 tries that should change little read the short prompt with a standard deviation of 43 at a median of 284 (15 %); 13 comparable tries read the long one with 5 at 421 (1.2 %). Writing: 2.4 at 34.0 (7 %) | reading gains of about 3 % become visible instead of about 30 % (I, 2 standard deviations); fewer repeats | each try takes about 40-55 s longer | replay the 105 lines of the log through the keep rule |
| 5 | Tuner: warm up until writing is steady (about 3,000 tokens), or count the last round only | `bench_tps.py` `rounds` (one warm-up round); tuner uses 256 tokens a text, so it counts tokens 768-1,536 | X from `logs/laptop/rusting-bench.json`: rounds of the same three texts wrote 29.3, 31.3, 36.0, 35.3 tok/s; steady only after about 3,000 tokens | no speed by itself; removes a bias of up to 13 % that is as large as most gains looked for | one server run only; longer tries (+30-60 s) | replay the JSON |
| 6 | Tuner writes page faults, swap-in and disk reads beside each try and repeats a try with swap-in | `scripts/launchers/rusting_tune.py` `Tries.measure`; the reader exists: `benchmarks/measure.py:81-98`, `benchmarks/load.py:97` | M: 3.9 to 4.9 GiB swap in use during the run (`rusting-tune.log:3`, `STATUS.md:24`); no try records it (C) | explains outliers instead of averaging them | none for answers | fake `/proc/vmstat` |
| 7 | Tuner must not train the user's expert list | tuner's environment: `XDG_CACHE_HOME` to a folder of its own plus `STRATA_CUBIN_CACHE_DIR` to the usual one (kernels stay compiled) | C: the engine saves which experts were used and fills the card from it at the next start (`engine/expert_cache.rs:341-351`, `:1154`). About 100 starts with "station reports" leave their list to the real chats. The name holds only architecture, layers, experts and number of tensors (`:222-225`), so two files of the same shape can share one list | first replies after a tune; size unknown. A start list was worth +4 to +30 % in Strata on 12 GB (`research_notes/rustingstrata_three_cards/05-output-speed.md:77`) | a new list starts empty for the tries | stand-in: file unchanged after `tune` |
| 8 | `hardware` becomes a doctor (list below), and `start` prints its lines | `scripts/tools/hardware.py:129` | C: only `tune` and `hardware` print them | per finding | reading only | `tests/checks/hardware_check.py` |
| 9 | Fix: the warning for a full disk never appears on a PC with a card | `scripts/tools/hardware.py:134` `speed, width = ...` overwrites the parameter `speed`, which `:170` asks | X: called with 5 GiB free: with a card no warning, without one it comes | none in speed; a 28 GB download fails later | none | that call as a test |
| 10 | Find out why 4 new tokens take 0.6-1.0 s | server log of one request; `--short` 0 / 32 | X: 12 requests with 4 new tokens took 577 to 1,042 ms, median 751 (`rusting-bench.json`), where writing 4 tokens takes about 115 ms. On the server (Strata) a line through 36 short reads gives 589 ms + 4.1 ms a token | up to about 0.6 s a tool call (I) | cause unknown; may be the first use of experts not on the card | needs a card |

### Inferences
- 1 to 3 and 9 are small changes in the launcher. 4 to 7 should come before the next full `tune`, or its result has the same weakness.
- To see a 5 % gain in writing at 7 % spread takes about 32 starts a side (80 % power, X). One or two starts cannot; the tuner's "no gain" for most patches is therefore "not seen".

### Gaps
- All gains rest on one laptop run with swap in use. None is measured for a GTX 1660 with RustingStrata, or for any PC with patches 25-48.

## Which defaults contradict the measurements, and what does the system need in RAM?

### Takeaway
Most defaults agree with the logs. The weak ones are the RAM split and the CPU's help while reading, which has one start for and one against it.

### Cited Findings

| Default of `rusting run`, 6 GB, below 24 GB RAM | Measured on the RTX 2060 (one start each) | Verdict |
|---|---|---|
| pieces up to 4,096 (GTX 16: 2,048) | long prompt 278 / 416 / 605 tok/s with 512 / 1,024 / 4,096 (`rusting-tune.log:73,70,72`) | agrees; the old tuned file does not (row 1) |
| one draft | `--mtp 1` 40.2 against 35.4, 16K window (`rusting-report.log`); 2 drafts 41.4, SpecFit 43.0 against 35.7 at 256K (`rusting-tune.log:12,13,16`) | open: 2 drafts and SpecFit deserve a clean repeat. Known in README |
| CPU helps to read | long prompt 488 against 416, short one 212 against 275 (`:87`), at 1,024 pieces | open; never measured together with 4,096 pieces |
| one thread a core | 35.4 with 7, 29.6 with 16 (`:18,19`), base 35.7 | agrees |
| window in 4 bits | 33.1 / 32.5 behind the long prompt against 36.0 / 30.8 (`:88`) | no clear speed difference; needed for RAM |
| 512 MB of the card free | 256 MB wrote 29.7 against 35.7, read 307 against 314 (`:11`) | agrees, one start |
| huge pages off | on: 8.5 / 40 tok/s (`:40`) | agrees |

**RAM at the defaults, 256K, GiB** (I; formula of `ram_plan`, X)

| Part | Laptop 15.4 | Server as 16 |
|---|---:|---:|
| model file outside the card (16.0 GiB file less 4.2 on the card; 15.3 if the 16.4 GB of `STATUS.md:9` are right) | 11.8 (11.1) | 11.8 (11.1) |
| window, 4 bits, full | 1.27 | 1.27 |
| chats put aside, as the launcher sets it | 1.75 (2.0) | 0.25 (0.25) |
| **engine together** | **14.8 (14.3)** | **13.3 (12.6)** |
| free for it: 1.5 for the system (assumed) / 4.2 in use without a model (M, `logs/tower/test-190k.log`, line 11:29:48, at that time with 31 GiB) | 13.9 | 11.8 |
| **too much by** | **0.9 (0.4)** | **1.5 (0.8)** |

- Not in the sum: embeddings (640 MB file), speech, `diet`, `ahead`, web page, the driver's own memory, pinned buffers. No number for them in the logs.
- A model page that does not fit is read from the SSD again; the window is page-locked, so the experts give way (C, patch 14).
- The floor of 256 MB for chats put aside is nearly full before any chat: patch 31 keeps two points at about 66 MB each and patch 44 one more, all from `--cache-ram` (C, preambles of 31 and 44). About 60 MB remain, some 12,000 tokens in 4 bits (I). Both skip the point when there is no room (C, `engine/gpu_model.rs:4841,4858`), so the gain of these two patches can vanish silently on the server. A log line would show it.

### Inferences
- The smaller file (UD-IQ2_S, 14.0 GB, about 3 GB less) is the only setting that makes both columns fit. Known in README; answers change a little.

### Gaps
- Real use of RAM by the engine on 16 GB: no log holds it.

## What do the raw logs show that nobody used yet?

### Takeaway
They tell a lot about time and noise, and almost nothing about the system: no governor, power limit, PCIe state, I/O scheduler or fault counts anywhere.

### Cited Findings
- **Where experts were found** (GTX 1660, Strata, 1,016 experts on the card): 56.8 % card, 18.2 % over PCIe, 25.0 % CPU (X, from the counts in `logs/tower/docker-bun-qwen4.log:1048`). Median of 220 replies: 69.5 % by Strata's own count, which leaves the PCIe share out.
- **Loading** 13.2 GiB ran at 0.12 to 0.41 GiB/s, 55 to 141 s a restart (M, lines "experts loaded" in both tower logs).
- **Pauses:** `run.log` spans 18.9 h with 4.8 h of work. 34 pauses of 10 to 600 s add up to 49 minutes (X): time that patch 44 or `rusting ahead` could use.
- **Exit code -9**, three times on 28 December (`run.log:820,1141,1307`): each falls on a restart of the tester's own script or its end (`test-190k.log` 11:29:03, 12:02:16, 12:26:48). Not proof of too little RAM. The three stops on 27 December have no status; the cause is open.
- **The card showed 100 %** in every sample while reading, with 5,446 to 5,454 of 6,144 MiB in use (M). README explains why this figure says little.
- **Build:** both PCs compiled RustingStrata with its own `target-cpu=native`, `lto=thin`, one unit (C, `.cargo/config.toml`, `Cargo.toml`); the log lines do not print it. The AVX2 build was not compared on either PC.
- German wrote 39.9 against 34-36 tok/s, but it ran last, after 11,000 tokens (X). It may be the warm engine, not the language.

### Inferences
- Tries are independent of their neighbours (correlation of one with the next 0.02 and -0.05, X), so the spread is not a slow drift such as heat.

### Gaps
- Page faults, swap traffic, power, clocks: not logged. Row 6 and `rusting load` would bring them.

## Does the launcher check system settings? A doctor step

### Takeaway
Partly: `bun-engine hardware` checks PCIe width, RAM clock, IOMMU, governor, video memory in use, heat; `tune` adds swap. `start` shows none of it.

### Cited Findings
Already there (C): `scripts/tools/hardware.py:129-180`, `scripts/launchers/tries.py:58-73`. The power limit is read (`hardware.py`, `gpus`) but never judged.

| New check | Command to read | Advice |
|---|---|---|
| RAM limit of a container | `cat /sys/fs/cgroup/memory.max` | plan with it (row 3) |
| model on a FUSE path (Unraid `/mnt/user`) | `findmnt -T MODEL -o FSTYPE,SOURCE` | use the disk's own path (`/mnt/cache/...`). The engine treats `fuse.*` as a network drive and does not read ahead (C, `engine/weights.rs`, `net_fs_in`). Where the tester's file lies is unknown |
| btrfs with compression | same | `chattr +m` on a new copy; the engine warns too (C) |
| swap traffic, not only swap in use | `vmstat 1 5` (si, so) | close programs; empty the swap only with enough free RAM |
| power limit below the card's default, laptop on battery | `nvidia-smi -q -d POWER`; `cat /sys/class/power_supply/A*/online` | charger; owner decides |
| PCIe speed **under load** | `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv -l 1` | a low value while idle is normal |
| platform profile | `cat /sys/firmware/acpi/platform_profile` | `performance` for measuring |
| persistence mode, I/O scheduler, read-ahead, swappiness | `nvidia-smi -q -d PERFORMANCE`; `/sys/block/*/queue/{scheduler,read_ahead_kb}`; `/proc/sys/vm/swappiness` | only show. No measurement for Qwen4 on these cards found in the repository, so no advice |

### Inferences
- The engine asks for weights in steps of 128 KB, the kernel's usual window (C, `will_need`), so a larger `read_ahead_kb` should bring little for experts.

### Gaps
- The state of all of these on both PCs. One paste of the commands would settle it.

## What does `rusting tune` waste, and what is never tried?

### Takeaway
Most of the 4 h 07 min went into tries that the method could not have told apart. The rewrite of 29 December fixes the number of starts, not the figure it judges by.

### Cited Findings
- 105 tries, 2.4 minutes each; one gain kept for a single chat, 1,024-token pieces (M, `rusting-tune.log`).
- The keep rule compares `turn`: 4,000 tokens at the short prompt's speed and 500 written (C, `tries.py`). At 284 and 34 tok/s half of that time comes from the figure with 15 % spread (I).
- Already changed on 29 December (C): lots of five, spread-based limits, drafts judged by writing, no huge pages below 24 GB.
- Never tried by the tuner although answers stay the same (C): `--cache-ram`, the engine's `--ram-margin` / `--max-ram` (it caps its own cache with them, `engine/main.rs:1121-1130`), and the memory needed by any setting. `--shelf` is tried and only told. `STRATA_NO_PAGEOUT` is left out below 24 GB for a good reason.
- Tried, off by default, same answers: 04, 05, 09, 11, 20, 21, 30's second switch, 06 and 32 on the RTX 2060 (rounding). Only 20 showed a clear gain, 531 against 416 at 4,096 tokens (`:75`), but less than pieces of 4,096 alone (605). So no new default follows. 21 cut a second question about the same text from 21.6 to 3.9 s (`:99`) and is worth a switch for several users.

### Inferences
- A shorter plan: two starts as set up, then only settings that act on the long prompt, each read once, then drafts with four starts a side.

### Gaps
- How the changed tuner behaves: never run on a card.

## Do patches 25-48 conflict with each other or with 6 GB / 16 GB?

### Takeaway
No conflict in video memory was found among those that are set by default; the shared limit is `--cache-ram`.

### Cited Findings
- Set by default here: 30, 31, 34, 39, 41, 43 (log), 44, 45 (report) (C, `scripts/launchers/rusting.py`). 41, 43 and 45 only count or report.
- 31 and 44 share `--cache-ram` with the chats put aside (above). With 37 (`--shelf`) the chats would lie on the SSD instead; never run on a card.
- 33 takes room for about 150 experts with two chats on 6 GB (simulated, `RUSTING_PATCHES.md`), and is off there.
- 46 (DFlash2) needs a second model on the card, the room of about 500 more experts than MTP (comment in `rusting_tune.py`, `tries`); on 6 GB only as a try.
- 47 keeps the window at half to three quarters: it would also cap the window's RAM (I). It changes answers.

### Inferences
- On the server as a 16 GB PC, `--shelf` is the natural partner of a small `--cache-ram`, once it has run on a card.

### Gaps
- I read the preambles and the overlap table, not every line of 25-48.
