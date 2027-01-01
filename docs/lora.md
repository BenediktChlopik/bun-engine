# A coding LoRA for Qwen4 (`lora`)

A LoRA adapter is a small add-on to the model's weights, trained on examples. These tools check the data, train the adapter and run it on
both engines.

> **No adapter has been trained or tried here, and nothing has run on a GPU or on real Qwen4.** The whole chain is tested on a CPU with a tiny
> random model of the same architecture, where llama.cpp with the adapter gives the same numbers as Transformers with it.
>
> That holds for prompts shorter than the token budget of the model's sparse attention. On a longer prompt the two differed a little on the
> tiny model (up to about 0.1 in the log probabilities), with or without an adapter. Not checked on real Qwen4.

**Data:** train only on text you may train on. Claude's outputs are not (Anthropic's terms forbid training competing models on them), so the
FABLE-5 traces of issue #2 are not used here ([why](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/fable5_lora/README.md)).

## The ready-made coding adapter (issue #2)

[DeepSeek-V4.1-Flash coding distill](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF): rank 32,
77 MB, Apache-2.0 and 400 training examples by its card, no benchmarks. **The file itself has not been downloaded or run here.** Its listing on
Hugging Face shows a format of its own (tensor names without `.weight`, rank and alpha inside the file) and weights of the linear attention that
llama.cpp holds in pairs. Both are handled below and tested with a look-alike on the tiny model.

On the PC (NixOS: inside `nix-shell`), after `llama build` and `download UD-IQ3_XXS`. Ask before the download.

```bash
python3 -m venv runs/lora/venv && . runs/lora/venv/bin/activate          # Python for converting and merging
pip install torch --index-url https://download.pytorch.org/whl/cpu       # the CPU build is enough
pip install transformers sentencepiece requests
hf download banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF adapter_bf16.safetensors --local-dir runs/lora/deepseek
bin/bun-engine lora convert runs/lora/deepseek/adapter_bf16.safetensors --base Qwen/Qwen4-35B-A3B --out runs/lora/deepseek.gguf
bin/bun-engine lora check runs/lora/deepseek.gguf                        # does it fit? If not, stop and report the message
bin/bun-engine lora merge runs/lora/deepseek.gguf --name deepseek        # -> models/lora/deepseek/UD-IQ3_XXS
deactivate
```

Then compare on Strata. The two models do not fit at once, so run one after the other (`lora compare` in a second terminal):

```bash
bin/bun-engine strata run                                 # the model as it was (set up once: "strata setup")
bin/bun-engine lora compare benchmarks/lora_tasks.jsonl --tokens 4096 --one --json runs/lora/base.json
# stop the server, then:
Q4_MODELS=$PWD/models/lora/deepseek bin/bun-engine strata setup --label deepseek
bin/bun-engine strata run --label deepseek
bin/bun-engine lora compare benchmarks/lora_tasks.jsonl --tokens 4096 --against runs/lora/base.json --json runs/lora/deepseek.json
```

## 1. Data

One chat per line, as in the OpenAI API:

```json
{"id": "task-7", "tools": [...], "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": null, "tool_calls": [...]}, {"role": "tool", "content": "..."}]}
```

`tools` and `id` are optional. Chats with the same `id` or the same first request stay on one side of the split.

```bash
bin/bun-engine lora prepare my-chats.jsonl --out runs/lora/data       # -> train.jsonl, val.jsonl (10 % for validation, --val)
```

## 2. Train (on a large rented GPU, not on your PC)

The unquantized [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is about 70 GB in 16 bit, so this needs GPU memory far beyond a
PC with a 12 GB card. There is no 4-bit (QLoRA) training here.

```bash
pip install torch transformers peft trl datasets accelerate
bin/bun-engine lora train runs/lora/data --base Qwen/Qwen4-35B-A3B --dry-run       # lists the modules; needs no weights
bin/bun-engine lora train runs/lora/data --base Qwen/Qwen4-35B-A3B                 # rank 16, alpha 32, 3 epochs
```

Only the assistant's answers are learned, one example per answer. The adapter and `train_report.json` (validation loss without and with it)
go to `runs/lora/adapter`. A loss that did not drop means: do not use it.

| Trained | Not trained, on purpose |
|---|---|
| attention (`q_proj`, `k_proj`, `v_proj`, `o_proj` on 10 layers, `out_proj` on 30) | the routed experts (thousands of small weights) |
| the shared expert of all 40 layers | `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` by default; `--targets` can add them ([pairs](#weights-that-llamacpp-holds-in-pairs)) |

## 3. Convert to GGUF

```bash
bin/bun-engine lora convert runs/lora/adapter --base Qwen/Qwen4-35B-A3B       # -> runs/lora/adapter.gguf
```

Run it where you trained: it needs llama.cpp's converter (`--llama DIR`, a checkout; default: the one of `llama build`), torch and transformers.
Copy `adapter.gguf` to your PC. In place of a PEFT folder it also takes a single `.safetensors` file whose tensors end in `.lora_A` and `.lora_B`
and whose metadata holds `rank` and `alpha` (the ready-made adapter).

### Weights that llama.cpp holds in pairs

llama.cpp writes `in_proj_qkv` and `in_proj_z` of a linear-attention layer as one weight (`attn_qkv_gate`), likewise `in_proj_b` and `in_proj_a`
(`ssm_beta_alpha`) and two weights of each hyper-connection. Its converter keeps an adapter's two apart, and `llama-server` then refuses to load
the file. `lora check` tells how many pairs an adapter touches, `lora merge` joins them by itself, and for `llama-server` `lora fit adapter.gguf`
writes `adapter-fit.gguf`. The joined adapter changes the same numbers by the same amount.

## 4a. llama.cpp: load it and switch it while it runs

```bash
CARDS=0 bin/bun-engine run --quant UD-IQ3_XXS -- --lora-scaled "$PWD/adapter.gguf:0"       # loaded, but off
bin/bun-engine lora on           # off | status | on --scale 0.5
```

If `lora check` reports pairs, load the file that `lora fit` writes. One request can also switch it for itself: `"lora": [{"id": 0, "scale": 1}]`.
To free its memory, restart without the option.
Start it with `--lora-scaled FILE:0`: `--lora-init-without-apply` has no effect on this server. The `run` command above was read in the
code, not run on a GPU; `lora on` and `off` are tested against a real `llama-server`.

## 4b. Strata: a second model with the adapter worked in

Strata, the faster engine, cannot load adapters. `lora merge` writes a copy of the model's files with the adapter added to the weights, and
Strata takes it as a model of your own, beside the official one:

```bash
bin/bun-engine lora check adapter.gguf                           # does it fit the downloaded model?
bin/bun-engine lora merge adapter.gguf --name coder              # -> models/lora/coder/UD-IQ3_XXS
Q4_MODELS=$PWD/models/lora/coder bin/bun-engine strata setup --label coder
bin/bun-engine strata run --label coder                          # with the adapter
bin/bun-engine strata run                                        # the model as it was
```

- Loading and unloading is a restart: stop one, start the other.
- [Pairs](#weights-that-llamacpp-holds-in-pairs) are joined on the way.
- After every `merge` run the `strata setup --label` line again, also for an adapter you merged under the same name.
- Disk: a second copy of each model file that holds changed weights (at worst the whole model, about 28 GB). The other files are links.
  Memory: only one of the two runs at a time, so it needs no more than before.
- It needs `numpy` and llama.cpp's `libggml-base` (`llama build` builds it), and runs on the CPU.
- **The model's weights are coarse, and part of a small change can get lost in rounding.** `merge` prints how much arrived. That has not
  been measured on Qwen4: compare the answers before you rely on it.
- `strata tune --label coder` tunes this model. A speed that `tune` found for the official model is not taken over.
- Strata's own setup warns that the files are not the published ones, and uses them as they are (read in its code at the pinned commit,
  not run).

## 5. Compare base and adapter

`tasks.jsonl`, one task per line: `{"id": "rename", "prompt": "...", "expect": "def new_name"}` (`expect`: a regular expression that the
answer must contain; `messages` works in place of `prompt`, `tools` are passed on). A check looks at the answer and at the tool calls, written as
`{"name": "read_file", "arguments": {...}}`, not at the model's thinking.
[`benchmarks/lora_tasks.jsonl`](../benchmarks/lora_tasks.jsonl) has 12 small tasks: coding, debugging and tool use. They are a first look, not a
benchmark: one task more or less says little.

```bash
bin/bun-engine lora compare tasks.jsonl --json result.json                   # one llama-server with the adapter loaded
bin/bun-engine lora compare tasks.jsonl --one --json base.json               # Strata: first the model as it was ...
bin/bun-engine lora compare tasks.jsonl --against base.json                  # ... then, restarted with --label coder
```

It prints passed checks, tok/s, seconds until the answer starts, the GPU memory in use (`nvidia-smi`, all cards) and how many answers are the
same; `--json` also keeps the answers and the thinking. Take tasks that were not in the training data. `lora compare` does not run code: judge
larger coding tasks yourself.

## Tests

```bash
python3 tests/checks/lora_check.py                          # data, formats, pairs, switching, comparing (merge needs numpy and --llama)
python3 tests/checks/lora_check.py --llama /path/llama.cpp  # also the whole chain: train, convert, load, switch, merge, pairs (some minutes)
```
