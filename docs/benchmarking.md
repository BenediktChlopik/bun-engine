# How to measure

Numbers in this repository are **measured**, **simulated** or **estimated**, and say which. A measured number can be repeated with the command that
made it. This page fixes that command (work package 001 of [agent-tasks.md](agent-tasks.md)).

## Before

- One server at a time, started fresh. Close other programs that use the card (a desktop on the same card changes the numbers).
- The same model file and the same settings in every run you compare.
- `--json` keeps commit, GPUs, driver, server settings and every single request. Keep these files; `runs/` is git-ignored.

## What is measured

| Part | How |
|---|---|
| Texts | the three tasks of `scripts/bench_tps.py`: a story, a program, an edit of repeated code; temperature 0, 512 tokens each |
| Warm-up | the first round of the three is not counted (it also fills the expert cache) |
| Repetitions | 3 counted rounds (`--runs 3`): median, lowest, highest and spread |
| Window | then behind long prompts of 2K, 16K and 200K tokens (`--fill`), 256 tokens each; the server needs a window that holds them |
| Drafting | accepted share and tokens per step, where the server reports its drafts |

Results of one server against another are only comparable with the same answers: compare the texts too (`measure muse` keeps three answers).

## One run

Qwen4 on Strata (set up with `scripts/bantam.sh strata setup`):

```bash
mkdir -p runs/bench
bin/bun-engine start qwen --ctx 262144
scripts/bantam.sh bench --runs 3 --json runs/bench/qwen.json
for n in 2000 16000 200000; do scripts/bantam.sh bench --fill $n --json runs/bench/qwen-$n.json; done
bin/bun-engine stop qwen
```

Muse on llama.cpp is the same with `start muse` (a 256K window on one 12 GB card needs `--kv-host`), on Strata with `start muse --strata`.

A server that does not send llama.cpp's own timings is measured from outside, by the stream; `bench` says so.

## All steps of PLAN.md

`scripts/bantam.sh measure muse` and `measure qwen` start the server once per setting, measure it with the same texts, stop it, and write one
report in `runs/measure/`. `--list` shows the settings. `measure rusting` does the same for the drafting settings of
[RustingStrata](../INSTALLATION.md#rustingstrata-a-second-engine-for-the-gtx-1660-and-rtx-2060) on one card, and says in how many answers each
setting matches the one without drafting.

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
