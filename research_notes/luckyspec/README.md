# LuckySpec in Strata: research notes (issue #3)

**State, 2026-12-25:** measurement tools built and tested without a GPU. Nothing has been measured on the RTX cards, and no engine was changed.

**Question:** does decode get faster on one card with little VRAM, without noticeably worse code, if Strata loads fewer experts while it checks drafted tokens?

## What the sources say

**CoPrune**, the pruning rule of [LuckySpec](https://arxiv.org/abs/2612.19204), per layer and check (the drafted tokens verified together):

1. The first and last 2 layers are left alone.
2. The core is the first 3 experts of every token (Qwen4-35B). It always stays, also for the tokens that rank such an expert lower.
3. Every other expert is worth the sum of its router weights over the check, each token's top 8 scaled to 1. It stays from 0.18 on (optionally at most M of them).
4. Each token's remaining weights are scaled back to their old sum.

Its authors report 23.6 -> 13.4 distinct experts per check, +5.9-12.3 % decode and HumanEval 89.0 against 90.2 % (Qwen4-35B-A3B, Strata, a 24 GB L4).

**Their code** is public ([larryllr/LuckySpec](https://github.com/larryllr/LuckySpec), Apache-2.0), with a Strata patch named for SM89 (L4). Not tried: whether it applies to
our pin (`64056e7`) and works on the RTX 3060 (SM86).

**Strata already has a smaller form**, off by default: `STRATA_ROUTE_TAIL_SKIP=7`. An expert that is not in VRAM and that every token of a check has in slot 7
or later (of 0-7) is neither copied nor computed ([docs](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)). Its author measured decode x1.24-1.29 with answers that
differ slightly (UD-Q4_K_XL, RTX 5090); only rank 7 was measured.

- It does **not** act with a helper card, and our `strata run` uses the second card as one. Try it with `--helpers none` or `--split N`.
- Set it with `--set`: a value in the run config wins over the shell's environment.

**In the source** (pin `64056e7`, under `engine/`):

| What | Where |
|---|---|
| Router top-k | `src/core/layer.cpp` (~454), checks: `src/core/verify.cpp` (~4745, ~4833) |
| Experts of a check, and the tail skip: a likely place for CoPrune | `src/core/expert_source.cpp`, `expert_pool_dispatch_multi` |
| Router weights | **not handed to the host in checks** (`src/program/generate.cpp` ~2050): a CoPrune patch has to add that |
| Engine for UD-IQ3_XXS | the main `strata` program; `src/q4lite` is the older engine |

**Data Strata can already write** (read in the source, not run):

| Switch | Content |
|---|---|
| `--set STRATA_ROUTE_DUMP=FILE` | per layer and check: experts, how many tokens use each, VRAM / not / skipped |
| `-- --dump-routing FILE` | expert ids per layer and token; in checks the weights are 0 |

## Files

| File | Job |
|---|---|
| `hardware/collect.sh` | what PC and which code a result comes from |
| `profiler/analyze.py` | `summary`, `prune` (counts experts with and without CoPrune, budgets 10-40 %, tail skip), `events` |
| `profiler/events.schema.json` | one routing event per line, for a later engine hook |
| `results/baseline/` | results go here; raw traces stay out of git |

Test: `python3 tests/bantam/luckyspec_check.py`.

## Measuring on your PC

`N` is the RTX 3060's number in `nvidia-smi` (target PC with one card: `0`). Run from the repository folder, after `scripts/bantam.sh strata setup`.

```bash
R=$PWD/research_notes/luckyspec/results/baseline
research_notes/luckyspec/hardware/collect.sh > $R/hardware.txt

# one server per configuration; then, in a second terminal in the same folder:
#   scripts/bantam.sh bench --runs 5 --json research_notes/luckyspec/results/baseline/A.json     (B.json, C.json)
scripts/bantam.sh strata run --main N --helpers none --draft off                                        # A: no drafts
scripts/bantam.sh strata run --main N --helpers none --draft mtp:3                                      # B: drafts
scripts/bantam.sh strata run --main N --helpers none --draft mtp:3 --set STRATA_ROUTE_TAIL_SKIP=7       # C: drafts + Strata's skip

# experts per check, in a run of its own (writing slows it down)
scripts/bantam.sh strata run --main N --helpers none --set STRATA_ROUTE_DUMP=$R/route.txt
python3 research_notes/luckyspec/profiler/analyze.py summary $R/route.txt
```

**What CoPrune would remove** needs router weights. Record them with llama.cpp on the same model file ([how](../../docs/bantam.md#router-traces-and-the-cache-simulator), with
`--weights`), then:

```bash
python3 research_notes/luckyspec/profiler/analyze.py prune $R/code.rtr     # --resident N: the N most used experts count as in VRAM
```

- **Speed:** `bench` gives decode tok/s and time to first token. Peak VRAM: `nvidia-smi --query-gpu=memory.used --format=csv -l 1`; PCIe: `nvidia-smi dmon -s t`.
- **Time per check:** in a run of its own, `--set STRATA_DECODE_TIMING=1 --set STRATA_VERIFY_PROFILE=1`; the engine log then has it after each request
  ([docs](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)).
- **Quality:** the same coding tasks in B and C.
- **Keep pruning only if** decode is at least 5 % faster and no task that passed before fails.

## Limits

- Below 24 GB of RAM the experts are read from the SSD again and again (`strata run` warns). Speeds then say as much about the SSD as about the
  GPU. The target PC has 24 GB.
- `prune` takes 4 generated tokens as one check and counts every draft as accepted. It counts experts, not time.
- The weights come from llama.cpp; that it routes exactly like Strata is assumed, not compared.
- From `--dump-routing`, checks are rebuilt from the order of the records. Whether every layer appears there needs a run.

## Next

1. Baseline A and B on the RTX 3060, then C.
2. `prune` on a coding trace. If CoPrune removes little beyond Strata's skip, stop here.
3. Otherwise: CoPrune as a patch against the pin, off by default ([plan](../../PLAN.md#priority-1-luckyspec-expert-pruning-in-strata)).
