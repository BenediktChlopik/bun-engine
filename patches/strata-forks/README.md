Kernels out of forks of [Strata](https://github.com/Niko1221/Strata) (MIT, `LICENSE-Strata`; the forks keep that licence),
cut out of `persano/dangerous-strata`, branch `bleeding-edge` at `64663e549`, and applied to the commit in `scripts/strata.py`.
`strata build` applies them. Every one is off unless named; `strata tune --own` tries them on an RTX 30 card.

| patch | switch | cards | written by |
|---|---|---|---|
| 01 | `STRATA_I8_MMA=1`: prompt experts of the K-quant layers on the int8 tensor cores | sm_86 (RTX 30) | NentoR |
| 02 | `STRATA_HC_Q8_UP32=1`: hyper-connection read of the draft check with 32 columns a block | sm_86 | NentoR |
| 03 | `STRATA_Q8_HOIST=1`: several Q8_0 rows per load of the activations (on by default in the fork, not here) | sm_80 on | RubenTorney |

Their authors call all three exact. Here they are only compiled (sm_86, and the changed files for sm_75 too): no one has run them
on the cards of this project. `strata check` compares the answers with and without them.

Left out on purpose: `STRATA_HC_FAST` (the fork declares it, its GPU code is gone), `STRATA_MMVQ_IL_861` (cards with 80 or more
compute units, an RTX 3060 has 28), the sign trick of Strata PR 8517 (the pinned engine does the same on sm_75 and sm_86), LoRA code.
