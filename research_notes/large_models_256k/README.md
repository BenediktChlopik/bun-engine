# Models over 100B: memory for 256K, and Kimi

For [#67](https://github.com/BenediktChlopik/bun-engine/issues/67), section 1 (goal from [#13](https://github.com/BenediktChlopik/bun-engine/issues/13): 256K context, 2 connections). Written on 1 January 2027.
**Nothing here was measured by us, and no model was downloaded or run.** Units: 1 GB = 10^9 bytes, 1 MiB = 2^20 bytes.

## Short answer

- **Measured:** nothing. There is no measured window memory for any of these models, ours or a user's.
- The Qwen candidates need about **2 to 4 GB per chat** for 256K, so 4 to 8 GB for two.
- **DeepSeek V4.1 Flash as RustingStrata stores it needs about 25 GB of RAM for one 256K chat**, by our reading of its code. That does not fit in 16 GB, although the model itself would need only about 0.23 GB.
- GLM-5.3-Flash on RustingStrata needs about 9.4 GB per chat.
- **Kimi: drop it** (recommendation, the owner decides). No official Kimi lies between 100B and 1T, and the smallest file found is about 240 GB.

## Context memory at 262,144 tokens (calculated)

Without the weights. "2 chats" means each has its own 256K.

| Model | What is counted | 1 chat, KV q4 | 2 chats, KV q4 | 1 chat, KV q8 |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B (for comparison) | K/V + search index + state | 1.9 GB | 3.8 GB | 3.3 GB |
| Qwen3.5-122B-A10B | K/V + state | 2.0 GB | 3.9 GB | 3.6 GB |
| Qwen3.8-Flash-Next (any file) | K/V + search index + state | 2.3 GB | 4.7 GB | 3.9 GB |
| DeepSeek V4 Flash 0731 | K/V + search index, from the config only | 0.92 GB | 1.8 GB | 1.7 GB |

RustingStrata's DeepSeek and GLM code keeps the window in 32-bit floats; `--kv q4` does not apply there:

| Model | 1 chat | 2 chats |
|---|---:|---:|
| DeepSeek V4.1 Flash | 25.0 GB | 50 GB (the engine answers one at a time) |
| GLM-5.3-Flash | 9.4 GB | 18.8 GB |

Not counted anywhere: prompt buffers on the card, the draft head's window, copy buffers, saved states and checkpoints.

## How it is calculated

**Bytes per stored value** (`kv_mode_words` in RustingStrata's `src/cuda/mod.rs`, read in 1.9.1): q4 = 9/16, q8 = 17/16.

**Qwen** (hybrid: some layers have a window, the rest a state of fixed size). Layer counts and sizes from each model's `config.json`.

- K/V per token and window layer: K and V, each 2 heads x 256 = 1,024 values. That is 576 bytes in q4, 1,088 in q8.
- Search index (Qwen4 and Flash-Next only): 128 bytes per token and window layer.
- State per linear layer, in 32-bit floats: value heads x 128 x 128 x 4 bytes, plus a small convolution buffer.

| Model | Window / linear layers | Value heads | K/V q4 | K/V q8 | Index | State |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 10 / 30 | (state taken from [earlier notes](../rustingstrata_three_cards/07-context-window.md)) | 1,440 MiB | 2,720 MiB | 320 MiB | 63 MiB |
| Qwen3.5-122B-A10B ([config](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/raw/main/config.json)) | 12 / 36 | 64 | 1,728 MiB | 3,264 MiB | none | 149 MiB |
| Qwen3.8-Flash-Next ([config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json)) | 12 / 36 | 48 | 1,728 MiB | 3,264 MiB | 384 MiB | 112 MiB |

The 112 MiB (118 MB) agree with the state size of Flash-Next in [another note](<../Erhaltenes Denken ohne Neulesen/idle_prefill_and_checkpoints.md>). That engines store q4 for Qwen3.5-122B as for Qwen4 is an assumption.

**DeepSeek V4 Flash** ([config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)): 21 layers keep one row per 4 tokens and 20 one per 128, so 5.41 rows per token. A row is K and V of 512 values each,
plus (our assumption) one index key of 128. That is 3,503 bytes per token in q4 and 6,617 in q8. The last 128 tokens per layer in full add about 11 MB.

- It agrees with what others say, both indirectly: V4.1's [paper](https://arxiv.org/abs/2609.19969) gives 890 bytes per token and calls that roughly 1/4 of V4 (about 3,560), and
  [Abyss's manual](https://github.com/zephel01/Abyss/blob/main/docs/MANUAL.md) gives "0.44 GB at 65536", which is our q8 figure. What precision Abyss uses was not read.
- Only Abyss (not RustingStrata) is listed in #67 for this file.

**DeepSeek V4.1 Flash on RustingStrata** (`src/deepseek/forward.rs`; 1.9.1 read, the cache itself is the same in [1.9.3](https://github.com/RustingStudio/RustingStrata/blob/ed3145261752a677abc44b6aadb97d1e1a03a547/src/deepseek/forward.rs)):

- Every one of the 40 layers keeps a key of 512 floats for every token and never drops it: 81,920 bytes. This is the "about 82 KB a token" in [two PCs](../../docs/two-pcs.md#deepseek-v41-flash-on-two-pcs).
- Compressed rows on top: 6.5 per token x 2,048 bytes = 13,312 bytes. Which layers own them is taken from the config's `index_source_layer_ids`, not from the GGUF.
- Together 95,232 bytes per token: 3.1 GB at 32K, 6.2 GB at 64K, **25.0 GB at 256K**. The compressed keys are also copied to the card, about 2 GB at 256K by the same code.
- The model itself: [its paper](https://arxiv.org/abs/2609.19969) gives 890 bytes per token, 0.23 GB at 256K. The difference is the engine, not the model.
- The same file says the index's pick of rows is not implemented (it matters beyond 1,024 tokens), and the [engine's notes](https://github.com/RustingStudio/RustingStrata/blob/ed3145261752a677abc44b6aadb97d1e1a03a547/docs/MODELS.md)
  list no long-context check for DeepSeek (1.9.1: compared with llama.cpp up to 1,425 tokens). Do not count on good answers at 256K before a test.

**GLM-5.3-Flash on RustingStrata** ([config](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json); `src/glm/forward.rs`, 1.9.1, the stored fields are the same in 1.9.3): 11 layers keep per token a latent row of 512 floats and
index data of 288 floats: 35,200 bytes per token, 9.2 GB at 256K. 34 layers keep a state of 64 x 128 x 128 floats: 146 MiB.

## Beside the weights

File sizes are others' figures (Abyss README, #123, [our DeepSeek section](../../docs/rustingstrata.md#deepseek-v41-flash-with-rustingstrata)), not checked file by file. An n-gram table that stays on the SSD is not in the weights column.

| Model, file | Weights | With one 256K chat | Fits in about 60 GB of free SSD |
|---|---:|---:|---|
| Qwen3.5-122B IQ3_XXS | 51.4 GB | 53.4 GB | yes, barely |
| DeepSeek V4 Flash IQ1_S | 61.7 GB | 62.6 GB | no |
| Flash-Next IQ2_XS | 39.2 GB + 28.8 GB table | 41.5 GB + table | no (68 GB) |
| GLM-5.3-Flash IQ2_XS | 94.1 GB | 103.5 GB | no |
| DeepSeek V4.1 Flash (GSQ-RCO) | 104 GB + 111 GB table | 129 GB + table | no |

Every one is above the 22 GB of video memory plus RAM of one target PC, and above the 40 GB of all three cards plus 16 GB. Experts come from the SSD, so expect it to be slow.

## Kimi

#13 asks for 100B parameters or more.

- **Sizes:** Moonshot's [model list](https://huggingface.co/moonshotai/models) has K2, K2.5, K2.6 and K2.7-Code at 1T, K3 and K3.1-Pro at 2.8T, and below 100B only Kimi-Linear-48B, Kimi-Dev-72B and small ones.
- **Smallest files found:** K2.5 UD-TQ1_0 about 240 GB ([Unsloth](https://www.unsloth.ai/docs/models/kimi-k2.5)); K2.6 from 340 GB ([Unsloth](https://unsloth.ai/docs/models/kimi-k2.6)); a K3 with 55 % of its experts cut out is still 342 GB
  ([card](https://huggingface.co/prometheusAIR/Kimi-K3-REAP55-GGUF)). Cut-down K2 files found by a short search have 20B to about 60B and miss the goal.
- **Engines:** our pinned llama.cpp knows the Kimi architectures (`kimi-linear`, `kimi-k3`, `kimi-k31` in `llama-arch.cpp`). RustingStrata's model list and Abyss's README name no Kimi model.
- **Result:** an engine exists, a file that fits does not: 240 GB is four times the free SSD space and six times video memory plus RAM. **Drop Kimi.** Look again if Moonshot releases a model between 100B and about 200B.

Not checked: every third-party pruned or distilled Kimi on Hugging Face, and whether K2.5's 240 GB file runs on our llama.cpp.

## Open

- Measure: start the model that is on disk with `--ctx 262144` and read the window sizes from its log.
- DeepSeek V4.1 on 16 GB: a shorter window (`--ctx`), or a change in the engine that drops keys older than 128 tokens and stores fewer bits. Neither was tried.
- GLM and DeepSeek V4 Flash: whether any engine here stores them in fewer bits.
