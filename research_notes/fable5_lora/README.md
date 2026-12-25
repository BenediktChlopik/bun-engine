# A coding LoRA for Qwen4: phase 1 report and proposal (issue #2)

**State, 2026-12-25:** the tools are built and tested on the CPU with a tiny model ([docs/lora.md](../../docs/lora.md)). No dataset downloaded,
no adapter trained, nothing run on a GPU. The report below is phase 1, from before the tools.

## The FABLE-5 data: preparation and training are not built

The [dataset card](https://huggingface.co/datasets/DSFFGFG456/fable-5-coding-and-debugging-traces) says Claude Fable 5 generated the traces (2,380 trajectories,
12,490 rows, Parquet 14 MB, CC BY 4.0). Anthropic [does not allow](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) using
Claude's outputs as training targets for a competing model, or helping someone else to, without its written permission. This report was written with Claude, Anthropic's
model, so it stops before that step. The dataset's CC BY 4.0 does not change Anthropic's terms; whether they bind you as a downloader is a legal question
that this report cannot answer.

The rest of the plan works unchanged with other data: traces of an open-weight model whose license allows training, your own code and sessions (without
Claude's answers in them), or FABLE-5 with Anthropic's written permission.

## What an adapter meets in this engine

| Engine | Adapters |
|---|---|
| Strata (main path, the RTX cards) | no general loader. `--loop-adapter` serves special "looped" models only (on NVIDIA only in a `q4_lite` build) |
| llama.cpp (pin `38eff1303`) | built in: `--lora`, `--lora-scaled`, `GET`/`POST /lora-adapters`, a `lora` field per request; also on MoE experts |

**Tested** on the CPU with `llama-server` of the pin, a random adapter and a tiny random Qwen3-MoE model with 4-bit experts:

- Scale 0: the answer and its probabilities are identical to a server without the adapter. Scale 1: they differ. Back to 0: identical again.
- The `lora` field of a request acts on that request only.
- `--lora-init-without-apply` has **no effect** on `llama-server` here: the adapter is on from the first request. Start with `--lora-scaled FILE:0` instead.
- An adapter stays in memory until the server stops; "off" means scale 0.

Not tested: Qwen4 itself, a GPU, IQ3 experts, `--mtp` drafts, the boards.

**A catch for Qwen4** (read in the code, not tried with a Qwen4 adapter): llama.cpp's converter writes some weights merged, among them `in_proj_qkv` with
`in_proj_z` and `in_proj_a` with `in_proj_b` of the linear-attention layers, but writes adapter tensors unmerged, and it rejects an adapter tensor that the
model file does not have. With a merged model file, an adapter on these modules would not load. Check the file before training, and leave these modules out if
it lists `attn_qkv_gate`:

    head -c 64M model.gguf | grep -a -o 'blk\.0\.attn_[a-z_]*' | sort -u

## Proposal

1. **Data** (your choice): a source that may be trained on. Group by trajectory, keep every trajectory in one of train or validation, keep roles and tool calls.
2. **Training** on a rented GPU with Transformers, PEFT and TRL: the unquantized Qwen4-35B-A3B (its weights alone are about 70 GB in 16 bit), rank 16, alpha 32.
   Read the module names from the real model first; do not guess them.
3. **Serving:** convert with `convert_lora_to_gguf.py`, then, after `scripts/bantam.sh build-fast` (the tested llama.cpp version),
   `ENGINE=fast CARDS=0 scripts/bantam.sh run --quant UD-IQ3_XXS -- --lora-scaled adapter.gguf:0` (one GPU, no boards), and switch it per request.
   The launcher passes options after `--` on to llama.cpp, so no code change (read in its code; this command was not run).
4. **Cost:** this is the llama.cpp path, which is slower than Strata (estimates in [PLAN.md](../../PLAN.md): 37-47 against 55-79 tok/s).
5. **Strata:** built since as `lora merge`, which adds the adapter to the weights in a copy of the model files (no engine change; switching is a restart,
   and part of a small change can get lost in rounding). Patching Strata's GPU and CPU kernels would be much more work and is not done.
6. **Test:** base against adapter on coding, debugging and tool tasks; time to first token, tok/s, VRAM, load and switch; the repository's tests.

The ternary AitherZeal path and the FPGA path stay untouched.
