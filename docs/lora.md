# A coding LoRA for Qwen4 (`lora`)

A LoRA adapter is a small add-on to the model's weights, trained on examples. These tools check the data, train the adapter and run it on
both engines.

> **No adapter has been trained, and nothing here has run on a GPU or on real Qwen4.** The whole chain is tested on a CPU with a tiny random
> model of the same architecture, where llama.cpp with the adapter gives the same numbers as Transformers with it.
>
> That holds for prompts shorter than the token budget of the model's sparse attention. On a longer prompt the two differed a little on the
> tiny model (up to about 0.1 in the log probabilities), with or without an adapter. Not checked on real Qwen4.

**Data:** train only on text you may train on. Claude's outputs are not (Anthropic's terms forbid training competing models on them), so the
FABLE-5 traces of issue #2 are not used here ([why](../research_notes/fable5_lora/README.md)).

## 1. Data

One chat per line, as in the OpenAI API:

```json
{"id": "task-7", "tools": [...], "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": null, "tool_calls": [...]}, {"role": "tool", "content": "..."}]}
```

`tools` and `id` are optional. Chats with the same `id` or the same first request stay on one side of the split.

```bash
scripts/bantam.sh lora prepare my-chats.jsonl --out runs/lora/data    # -> train.jsonl, val.jsonl (10 % for validation, --val)
```

## 2. Train (on a large rented GPU, not on your PC)

The unquantized [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is about 70 GB in 16 bit, so this needs GPU memory far beyond a
PC with a 12 GB card. There is no 4-bit (QLoRA) training here.

```bash
pip install torch transformers peft trl datasets accelerate
scripts/bantam.sh lora train runs/lora/data --base Qwen/Qwen4-35B-A3B --dry-run    # lists the modules; needs no weights
scripts/bantam.sh lora train runs/lora/data --base Qwen/Qwen4-35B-A3B              # rank 16, alpha 32, 3 epochs
```

Only the assistant's answers are learned, one example per answer. The adapter and `train_report.json` (validation loss without and with it)
go to `runs/lora/adapter`. A loss that did not drop means: do not use it.

| Trained | Not trained, on purpose |
|---|---|
| attention (`q_proj`, `k_proj`, `v_proj`, `o_proj` on 10 layers, `out_proj` on 30) | the routed experts (thousands of small weights) |
| the shared expert of all 40 layers | `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`: llama.cpp stores them in pairs, so no adapter would fit |

## 3. Convert to GGUF

```bash
scripts/bantam.sh lora convert runs/lora/adapter --base Qwen/Qwen4-35B-A3B    # -> runs/lora/adapter.gguf
```

Run it where you trained: it needs llama.cpp's converter (`--llama DIR`, a checkout; default: the one of `build-fast`), torch and transformers.
Copy `adapter.gguf` to your PC.

## 4a. llama.cpp: load it and switch it while it runs

```bash
ENGINE=fast CARDS=0 scripts/bantam.sh run --quant UD-IQ3_XXS -- --lora-scaled "$PWD/adapter.gguf:0"    # loaded, but off
scripts/bantam.sh lora on        # off | status | on --scale 0.5
```

One request can also switch it for itself: `"lora": [{"id": 0, "scale": 1}]`. To free its memory, restart without the option.
Start it with `--lora-scaled FILE:0`: `--lora-init-without-apply` has no effect on this server. The `run` command above was read in the
code, not run on a GPU; `lora on` and `off` are tested against a real `llama-server`.

## 4b. Strata: a second model with the adapter worked in

Strata, the faster engine, cannot load adapters. `lora merge` writes a copy of the model's files with the adapter added to the weights, and
Strata takes it as a model of your own, beside the official one:

```bash
scripts/bantam.sh lora check adapter.gguf                        # does it fit the downloaded model?
scripts/bantam.sh lora merge adapter.gguf --name coder           # -> models/lora/coder/UD-IQ3_XXS
Q4_MODELS=$PWD/models/lora/coder scripts/bantam.sh strata setup --label coder
scripts/bantam.sh strata run --label coder                       # with the adapter
scripts/bantam.sh strata run                                     # the model as it was
```

- Loading and unloading is a restart: stop one, start the other.
- After every `merge` run the `strata setup --label` line again, also for an adapter you merged under the same name.
- Disk: a second copy of each model file that holds changed weights (at worst the whole model, about 28 GB). The other files are links.
  Memory: only one of the two runs at a time, so it needs no more than before.
- It needs `numpy` and llama.cpp's `libggml-base` (`build-fast` builds it), and runs on the CPU.
- **The model's weights are coarse, and part of a small change can get lost in rounding.** `merge` prints how much arrived. That has not
  been measured on Qwen4: compare the answers before you rely on it.
- `strata tune --label coder` tunes this model. A speed that `tune` found for the official model is not taken over.
- Strata's own setup warns that the files are not the published ones, and uses them as they are (read in its code at the pinned commit,
  not run).

## 5. Compare base and adapter

`tasks.jsonl`, one task per line: `{"id": "rename", "prompt": "...", "expect": "def new_name"}` (`expect`: a regular expression that the
answer must contain; `messages` works in place of `prompt`).

```bash
scripts/bantam.sh lora compare tasks.jsonl --json result.json                # one llama-server with the adapter loaded
scripts/bantam.sh lora compare tasks.jsonl --one --json base.json            # Strata: first the model as it was ...
scripts/bantam.sh lora compare tasks.jsonl --against base.json               # ... then, restarted with --label coder
```

It prints passed checks, tok/s, seconds until the answer starts and how many answers are the same; `--json` also keeps the answers and the
GPU memory in use. Take tasks that were not in the training data. `lora compare` does not run code: judge larger coding tasks yourself.

## Tests

```bash
python3 tests/bantam/lora_check.py                          # data, fit check, merge, switching (merge needs numpy and --llama)
python3 tests/bantam/lora_check.py --llama /path/llama.cpp  # also the whole chain: train, convert, load, switch, merge (some minutes)
```
