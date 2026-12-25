# ⚡ TritFabric Linux

**A 35B model on a $100 graphics card. Old Microsoft FPGA boards as turbo and second brain.**

Runs Qwen4-35B-A3B and [Muse Glimmer 1.5 30B](docs/muse.md) on an RTX 2060 / GTX 1660, one or both, plus up to four FPGA 1768 boards.

> ⚠️ Tested only in simulation. No real GPU, board or model file yet. All speeds are estimates.

## 🚀 Speed

| Your hardware | Chat tok/s | Code tok/s |
|---|---:|---:|
| **RTX 2060 + GTX 1660** | **55-79** | **69-98** |
| RTX 2060 | 43-62 | 54-77 |
| GTX 1660 | 34-48 | 42-60 |
| New FPGA core, 4 boards + both GPUs 🚧 | 56-73 | 112-146 |

[All speed tables](INSTALLATION.md#speed-estimates-with-a-256k-window-toks)

## 🏁 Start

x86-64 Linux, NVIDIA driver 580+, 32 GB RAM, SSD.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
scripts/bantam.sh download UD-IQ3_XXS   # ~28 GB
scripts/bantam.sh strata setup          # ~20 GB more
scripts/bantam.sh strata run            # http://127.0.0.1:8080/v1
```

## 🧩 Pick your setup

- **Fastest chat:** `strata run`, then `strata tune`
- **A second model on an FPGA board:** `board pack`, then `dual --strata`
- **Share with friends:** `serve --users 4`
- **Muse Glimmer 30B:** `muse`

All run as `scripts/bantam.sh <command>`. [Full options](INSTALLATION.md#which-setup-fits)

## 🔬 Research ideas (December 2026)

Papers the engine could pick up. **Nothing here is built or measured here.** The numbers are the authors' own, mostly on large GPUs, and do not add up.
★ = I read passages of the paper, the others only from the abstract. **Output:** "exact" keeps the model's output, anything else conflicts with the
bit-exact default in [AGENTS.md](AGENTS.md) and belongs behind a switch. Effort (S days, M weeks, L months) is my guess. Ideas for Strata paths need a patch or an upstream change.

**Try first**

1. **Count the zeros** in AitherZeal's ternary weights. One script decides whether BITCOS is worth anything.
2. **Adaptive step length** (LibraSpec, then HybridSpec): the new core assumes 8, and each extra token can bring new experts.
3. **AgSpec-style n-gram drafting** in `speculative.cpp`: no weights, no hardware, best for code.
4. **LuckySpec on your Qwen4 + Strata setup**, opt-in, with a quality run.
5. **Smaller snapshots** (Tail-Replay or PrefixChain) once long chats and several users matter.

<details>
<summary><b>1. Verify fewer or cheaper draft tokens (MoE + GDN)</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [HybridSpec](https://arxiv.org/abs/2611.04055)★ | 1.30-1.33x over plain DFlash on three GDN-MoE models | Choose the step length per step instead of a fixed 8. Stop after the first router and keep the last draft only if its experts are cheap | exact | M |
| [SpecFit](https://arxiv.org/abs/2610.15417)★ | up to 21.6 % over EAGLE-3 with the same expert cache | Pick the draft tree by expected tokens per time, counting the distinct experts | exact | M |
| [EcoSpec](https://arxiv.org/abs/2607.12696) | up to 1.62x | Prefer drafts that reuse experts already chosen | exact | M |
| [LuckySpec](https://arxiv.org/abs/2612.19204) | +5.9-12.3 % decode on **Qwen4-35B-A3B in Strata** (24 GB L4) | The closest match to this repo: prune rarely useful experts in the verify window | **lossy** | S-M |
| [LibraSpec](https://arxiv.org/abs/2608.08721) | training-free length choice from draft confidence | Host-side rule for DFlash2: how many guesses to send | exact | S |
| [Sparse-MoE speculation model](https://arxiv.org/abs/2610.38981) | predicts distinct experts within 4 % | Replace the guess "45 different experts per 64 choices" in `estimate_newcore.py` | - | S |

</details>

<details>
<summary><b>2. Better drafts</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [LongSpark](https://arxiv.org/abs/2609.37029)★ | drafting stays near 3.5 ms from 32K to 128K (DSpark: 6.3 to 13.8 ms) | Fixed-cost drafter for long chats. Needs training for Qwen4 | exact | L |
| [D3D](https://arxiv.org/abs/2611.06425) | 5.0x (DFlash: 4.0x) on Qwen3-8B | Drafter that does not wait for the target: GPU guesses while the boards verify | exact | L |
| [D-Loop](https://arxiv.org/abs/2610.06011) | beats DFlash and DSpark on Qwen3-4B/8B | A second draft pass repairs the tail of a block. Needs a retrained drafter | exact | L |
| [DraftExpert](https://arxiv.org/abs/2607.24434) (cited in reports) | 1.45x decode on offloaded MoE | One small draft expert per layer instead of a separate draft model | exact | L |

</details>

<details>
<summary><b>3. Free drafts for code and agents (extends `speculative.cpp`)</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [AgSpec](https://arxiv.org/abs/2610.01108)★ | Gemma3-27B on SWE-bench, batch 16: 2.72x to 3.61x | Index session history and opened files, adapt the draft length from accepts | exact | M |
| [CalTree-LR](https://arxiv.org/abs/2612.31111) | 29-parameter model for draft trees | Draft trees instead of the single most recent n-gram match | exact | S-M |
| [Trajectory retrieval](https://arxiv.org/abs/2610.07350) | reuse of the model's own reasoning | Fuzzy matches inside long thinking blocks | exact | S-M |

</details>

<details>
<summary><b>4. Recurrent state: rollback, snapshots, prefix cache</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [Tail-Replay](https://arxiv.org/abs/2608.30310)★ | 92.8-99.9 % of full quality with 5-10 % replay, TTFT up to 14.3x faster at 32K | Snapshot without GDN state: keep KV + full-attention outputs, replay a tail | **approximate** | M |
| [PrefixChain](https://arxiv.org/abs/2611.40264) | checkpoints 31-56x smaller | Compress the GDN states in `.tfss` snapshots (60 MiB each today) | **lossy** | M |
| [TreeWY](https://arxiv.org/abs/2608.20961) | less state memory for draft trees | Verify branching drafts without one state per node | see paper | M-L |
| [LumoTree](https://arxiv.org/abs/2609.23900) | tree verification for hybrid models | State tiles per branch for the sequencer that is not built yet | see paper | L |
| [CoPI](https://arxiv.org/abs/2612.23679) | simulated: verification up to 22.6 % faster | Replay accepted updates next to the state memory, as `nc_gdn_mem.sv` could | see paper | M |
| [SinkState](https://arxiv.org/abs/2611.14246) | state memory up to 2.6x smaller, decode up to 1.58x | Low-rank states: more user slots per board | **lossy** | L |

</details>

<details>
<summary><b>5. Expert placement and offload</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [H-OPT](https://arxiv.org/abs/2612.35846) | 3.3-17.5 % less time per token | Draft further than you verify, only to see which experts come next | exact | M |
| [Bevy](https://arxiv.org/abs/2611.04794) | up to 3.46x llama.cpp decode | `serve --users 4`: run requests whose experts are loaded, fetch for the others | exact | M |
| [Apto](https://arxiv.org/abs/2611.01859) | adapts to other programs using the CPU | CPU and GPU take experts from both ends of one queue (`dual` shares the CPU) | exact | S-M |
| [Mira](https://arxiv.org/abs/2609.38090) | 5.71x on a small GPU, with quantized transfers | Predict the next layer's experts and stage them early | small loss | M |
| [CCAMoE](https://arxiv.org/abs/2611.28550) | up to 2.33x lower latency | Let the expert cache itself act as the draft model | see paper | L |

</details>

<details>
<summary><b>6. Long context and attention</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [ReTopK](https://arxiv.org/abs/2607.27692) | 3.07x faster attention at 128K, +0.5 % perplexity | Reuse the last Top-K candidates in the QSA path, refresh now and then | **approximate** | S-M |
| [KVSeal](https://arxiv.org/abs/2611.40469) | KV about 1.3x smaller, bit-exact | Compressed KV pages for 256K windows. Measure on Q8 KV first: their setup differs | exact | M |
| [JSSA](https://arxiv.org/abs/2610.19026) | up to 6.43x at 128K (B200) | Finer token selection. Changes what the model reads | **approximate** | L |

</details>

<details>
<summary><b>7. Fewer bytes per weight</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [BITCOS](https://arxiv.org/abs/2609.16338)★ | ternary decode up to 1.18x (CPU), 1.27x (GPU) | Bitmap + signs for AitherZeal. **Count its zeros first:** below about 40 % there is no gain over 1.6 bits | exact | S to check |
| [MINE](https://arxiv.org/abs/2611.09424) | entropy coding that speeds up single-stream decode (GPU) | Decoder in FPGA logic in front of the matrix unit: DDR4 is your limit | exact | L |
| [LazyWeights](https://arxiv.org/abs/2611.17108) | Huffman-coded GPTQ/GGUF-style codes | The same idea with fixed lanes. It retunes the weights | **changes weights** | L |
| [Mixture-of-Quants](https://arxiv.org/abs/2612.23031)★ | 4-bit/8-bit disagreements are predictable from the top-2 margin (AUROC 0.93-0.95, includes Muse Glimmer 30B) | Run 3/4-bit on the boards, redo only unsure tokens at higher precision | **near high precision** | M-L |
| [ProQuant](https://arxiv.org/abs/2610.30779) | better quality at very low bits for MoE | Offline requantization of experts, no engine change | **changes weights** | M |

</details>

<details>
<summary><b>8. Boards, links, FPGA arithmetic</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [BASIL](https://arxiv.org/abs/2612.19859) (cited in reports) | speculation on edge FPGAs | Compare its weight broadcast with `nc_mvu.sv` | exact | M |
| [flash-comm](https://arxiv.org/abs/2611.06634) | data carries its own ready signal | Check `nc_xchg.sv` and the GPU mailbox against it | exact | S |
| [SiFAR](https://arxiv.org/abs/2607.08973) | all-reduce without barriers | Same, for the partial sums | exact | S-M |
| [Cruella](https://arxiv.org/abs/2611.27323) | two products per DSP with exact correction | Ideas for packing more formats into the 90 spare DSPs | see paper | M |
| [HeteroLLM](https://arxiv.org/abs/2612.15731) (cited in reports) | automatic GPU/FPGA split | Let a cost model place operators instead of hand splits | exact | L |

</details>

<details>
<summary><b>9. Agents and tool calls</b></summary>

| Paper | Reported by its authors | What to build here | Output | Effort |
|---|---|---|---|---|
| [XGrammar-2](https://arxiv.org/abs/2601.04426) | fast structured output for tool calls | Grammar masks in `host/src/server/`. Forced tokens are also free drafts | constrained | M |
| [Speculative pre-positioning](https://arxiv.org/abs/2606.29565) | decodes ahead while the session is idle | Use the time a tool runs: prefill the likely next turn | see paper | M |
| [TomasuLLM](https://arxiv.org/abs/2609.38201) | runs predicted tool calls early, in isolated copies | An agent-side companion, not an engine change | exact | L |

</details>

### 🤪 Wild combinations (my own speculation, untested, no paper shows these)

- **Board-balanced drafting:** pick draft branches whose experts spread evenly over 4 boards, so the busiest board finishes sooner.
- **Second-opinion board:** the GPU answers at low precision, a spare board rechecks only low-margin tokens.
- **Frozen chats:** park a chat as KV only and let an idle board replay its recurrent state on return.
- **Tool-time dreaming:** while a compiler or test runs, an idle board prefills both the "passed" and the "failed" continuation.
- **Self-drafting boards:** a cut-down copy of the model on one board drafts for the other three, freeing the GPU draft model's VRAM.
- **Compressed DDR4:** boards store entropy-coded weights and unpack in logic, trading spare ALMs for bandwidth.
- **Moonshot:** [HALO](https://arxiv.org/abs/2612.33231), a hybrid block-diffusion model. It is another model, not a feature, but its blocks suit one weight pass per many tokens.

## 📚 More

- [Install step by step](INSTALLATION.md)
- [What the FPGAs are good for](INSTALLATION.md#what-the-fpgas-are-good-for)
- [Several users](INSTALLATION.md#several-users)
- [Roadmap](PLAN.md) · [new FPGA core](PLAN.md#new-fpga-core-the-whole-model-on-the-boards)
- [How it works](INSTALLATION.md#how-it-works) · [tests](PLAN.md#tests) · [problems](INSTALLATION.md#problems)

Built on [TritFabric](https://github.com/flufy3d/TritFabric), [Bantam](https://github.com/mohamed-rabee3/bantam) and
[Strata](https://github.com/Niko1221/Strata). [MIT](LICENSE).
