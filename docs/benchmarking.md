# How to measure

Numbers in this repository are **measured**, **simulated** or **estimated**, and say which. A measured number can be repeated with the command that
made it. This page fixes that command (work package 001 of [#85](https://github.com/BenediktChlopik/bun-engine/issues/85)).

## Before

- One server at a time, started fresh. Close other programs that use the card (a desktop on the same card changes the numbers).
- The same model file and the same settings in every run you compare.
- `--json` keeps commit, GPUs, driver, server settings and every single request. Keep these files; `runs/` is git-ignored.

## What is measured

| Part | How |
|---|---|
| Texts | the three tasks of `benchmarks/bench_tps.py`: a story, a program, an edit of repeated code; temperature 0, 512 tokens each |
| Warm-up | the first round of the three is not counted (it also fills the expert cache) |
| Repetitions | 3 counted rounds (`--runs 3`): median, lowest, highest and spread |
| Window | then behind long prompts of 2K, 16K and 200K tokens (`--fill`), 256 tokens each; the server needs a window that holds them |
| Drafting | accepted share and tokens per step, where the server reports its drafts |

Results of one server against another are only comparable with the same answers: compare the texts too (`measure muse` keeps three answers).

## One run

Qwen4 on Strata (set up with `bin/bun-engine strata setup`):

```bash
mkdir -p runs/bench
bin/bun-engine start qwen --engine strata --ctx 262144
bin/bun-engine bench --runs 3 --json runs/bench/qwen.json
for n in 2000 16000 200000; do bin/bun-engine bench --fill $n --json runs/bench/qwen-$n.json; done
bin/bun-engine stop qwen
```

Muse on llama.cpp is the same with `start muse --llama` (a 256K window on one 12 GB card needs `--kv-host`), on Strata with `start muse --strata`.

A server that does not send llama.cpp's own timings is measured from outside, by the stream; `bench` says so.

## All measuring steps

`bin/bun-engine measure muse` and `measure qwen` start the server once per setting, measure it with the same texts, stop it, and write one
report in `runs/measure/`. `--list` shows the settings.

## Quality with and without a switch

A switch that changes answers is only turned on if they do not get worse ([#127](https://github.com/BenediktChlopik/bun-engine/issues/127), package E). `bin/bun-engine quality` asks a running engine 62 fixed tasks at
temperature 0: 24 sums over several steps, 16 programs whose output is asked for, 4 exact results of mathematics, 10 functions that are run on fixed inputs, and 8 requests with tools, where the calls and their
arguments have to be exactly right. The functions are the model's code: they run only in a jail (`bubblewrap`), without it they are left out.

```bash
bin/bun-engine start qwen
bin/bun-engine quality --save without.json                     # the server as it is
bin/bun-engine stop qwen
bin/bun-engine start qwen --fast                               # with the switch
bin/bun-engine quality --against without.json
bin/bun-engine quality --url http://127.0.0.1:8080 --with http://127.0.0.1:8081   # two engines that run at once
```

It names the tasks that were right only without and only with, counts the answers that are the same word for word, and ends with exit 1 if fewer are right with the switch. `--think` lets the model think first (longer).
62 tasks show a switch that breaks answers, not one that makes them a little worse. **Only checked with made-up replies, never against a model.**

## Switches never measured

Many switches are built and off, and no card has said whether they gain anything ([#127](https://github.com/BenediktChlopik/bun-engine/issues/127), package B). One command measures them on your PC:

```bash
bin/bun-engine switchbench --list        # the switches, their patches, what this PC lacks for each
bin/bun-engine switchbench               # all that can run here; stopped, the same command goes on
bin/bun-engine switchbench --only specfit,tiering --runs 5
```

- Each switch: one start that does not count, then three without and three with, in turn. Without means the settings of `rusting tune`, if it has run.
- **faster:** every run with the switch beat every run without it, by 2 % or more in the middle. Else **no gain**. Writing, writing behind a long prompt and reading that prompt are judged.
- **Swap:** a run with more than 0.5 GiB of swap in use before it, or with swap filling while it ran, does not count. Then there is no verdict. Empty the swap and measure again.
- About half an hour a switch (a guess), so all of them take many hours. The night shift does the same as part of [`cardtest`](quiet-hours.md#tests-that-need-a-graphics-card), but only after `bin/bun-engine cardtest --switches on`. The [newest switches](quiet-hours.md#new-switches) the night measures without being asked, and it compares their answers.
- The report is `runs/switch-bench/REPORT.md` (at night: in `runs/cardtest/REPORT.md`). Where answers can differ, `bin/bun-engine quality` is the other half.
- Not measured this way: the switches for several chats (`rusting tune` does those), chats on the SSD, `pool talk`, the loop guard and build options. `--list` says so too.

**Never run on a card.**

## Points that need real PCs

`benchmarks/pc_points.py` prepares the points of issue #136 under "Voice", "Cluster und Pool" and "Eine Karte und Engines" that only a card, a second PC or a
model file can answer. Each step runs the commands there are, or a test of [`cardtest`](quiet-hours.md#tests-that-need-a-graphics-card) as it stands. Beside every
step run `vmstat 1` and `nvidia-smi` (clock, temperature, power state, card memory, PCIe), and the most RAM and swap in use are noted.

```bash
python3 benchmarks/pc_points.py --dry-run          # the plan: every step, its commands and what this PC lacks for it; starts nothing
python3 benchmarks/pc_points.py --part card        # on each PC that has the model: one card
python3 benchmarks/pc_points.py --part voice       # on a PC with the voice assistant or NeuTTS set up
python3 benchmarks/pc_points.py --part cluster --pc me@laptop --helper me@gaming --kv-pc me@third   # from a PC without the model files; with "cluster pcs" set no --pc
python3 benchmarks/pc_points.py --long             # also what takes hours: fieldtest, featuretest, cardtest, switchbench, cluster tune
```

- Stop the servers on every PC first. Nothing is downloaded or sent, no system setting is changed, no update starts by itself on this PC. A step whose PC, model, build or program is missing is skipped with the reason.
- The results are `runs/pc-points/NAME/REPORT.md` (NAME: the PC's name, or `--name`). The same command goes on where it was stopped; `--only ID` measures a step again.
- `--long` changes what `fieldtest` changes: it builds the engine on this PC (the build is not copied to other PCs), tunes and keeps the best settings. `cluster tune` works on a copy of the pool file and takes the PCs named there, not those of `--pc` and `--helper`.
- **One card, two, three:** `ONE` (on a PC with the model), `CL-2`, `CL-3`: the same prompt of 22,500 tokens and the same questions, three runs each, side by side in the report. Only `--ctx 262144` and one chat; the cluster without what `rusting tune` found.
- **Read again or not:** `CKPT-...` asks how much of a chat is read anew after a changed message and after another chat, as it starts and with `STRATA_CKPT_EVERY`, `STRATA_CKPT_DIR` and chats on the SSD. `KV-...` asks the same with little and much `--cache-ram` and with a chat store on a third PC.
- Behind `--` come options of `rusting run` for the steps on this PC alone. On a PC with several cards give `-- --main 0`.
- `vmstat` and the card's figures are those of the PC that runs the script, not of the other PCs: `bin/bun-engine idletest cluster` beside it watches all of them.
- In a Docker container (Unraid): `docker exec -it -w /work/repo bun-qwen4 python3 benchmarks/pc_points.py --part card`.

**Only tried with stand-ins, never with an engine, a card or a second PC.**

## What stays unused

`idletest` watches a model that runs, while you use it as always or leave it alone. It asks the model nothing, so it shows what normal use leaves over
(issues [#66](https://github.com/BenediktChlopik/bun-engine/issues/66) and [#83](https://github.com/BenediktChlopik/bun-engine/issues/83)):

```bash
bin/bun-engine idletest                                    # this PC, 10 minutes
bin/bun-engine idletest cluster --minutes 60               # every PC of the running cluster ("pool": the same)
bin/bun-engine idletest cluster me@laptop you@gaming-pc    # with the PCs named
```

On each PC, every 2 seconds (`--every`): per card the power it does not draw, free video memory, idle share, memory bus and PCIe; CPU, RAM, swap, disk,
free disk space and network. `runs/idletest/REPORT.md` or `REPORT-pool.md` has it for the time at rest, at work and all together, and for a cluster how
many PCs worked at the same time. On this PC RustingStrata also tells how many chat places were taken and how long its CPU really computed.

The other PCs need SSH without a password, python3 and nvidia-smi, not the repository. Where the engine runs in a Docker container (Unraid), name the PC
as `root@pc2=CONTAINER`, or nothing if `cluster tune --docker` was told it before. Without names the PCs of the pool file, of `cluster --rusting` and of
`cluster tune` are taken. The watching takes a little CPU itself. **Tried with stand-ins only, never with a card or a second PC.**

**What counts as "at work":** a card above 5 % utilization (without a card: the CPU). While the pool or engine says that nobody asks it, such a card counts only if it draws at least
a third of its power limit: on 31 December 2026 an RTX 3060 without a single request showed 14 % at 41 of 170 W and was counted as at work for the whole 10 minutes
([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)). The report then says how often a card was busy like that and which programs computed on it (`nvidia-smi pmon`), and for each card how much video
memory was free at the fullest. That tells a waiting `rpc-worker` from the desktop; **which it is on that PC has not been measured yet.**

**One model over several PCs** ([`cluster pcs`](pools.md#one-model-over-all-pcs-rpc)): the PC with the model files and the helpers are watched with this one, and the
report says what each does in the model. Read it as one model, not as one per PC: a single chat goes through the PCs one after the other, so a card at rest while the
model answers is often only waiting for its turn. A game on a helper counts as that PC at work, although the cluster has left it out then.

## Time per layer on the boards' path

With llama.cpp and the bun-engine plugin (boards, or experts on the host CPU), `BUN_ENGINE_TRACE=FILE` writes one CSV line for every layer that
the plugin computes. Unset, nothing is timed.

| Column | Meaning |
|---|---|
| `t_us` | when the layer's input arrived, in microseconds since the first one |
| `mode` | `ptq1` (ternary experts), `kq` (Q4_K / IQ3 experts), `miss` (cache misses), `dense` (Muse feed-forward blocks) |
| `layer`, `tokens` | the layer and the tokens of this pass |
| `copy_us` | copying the input |
| `other_us` | until the output was due: the time of the other backends (router, GPU) |
| `lock_us` | waiting for the boards |
| `load_us` | copying a layer to the boards at its first miss |
| `compute_us` | the experts or the feed-forward block |
