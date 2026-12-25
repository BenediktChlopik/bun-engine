# Ternary models from Hugging Face

`scripts/bantam.sh ternary` ([`scripts/ternary.py`](../scripts/ternary.py)) runs ternary GGUF files with
[PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp), pinned to `30256a29`, plus two small patches.
It does not use the host engine `host/`, which still loads AitherZeal v2 only, and it does not use the FPGA boards.

```bash
scripts/bantam.sh ternary list
scripts/bantam.sh ternary check org/repo          # reads the file header over the network, not the weights
scripts/bantam.sh ternary build                   # CUDA if nvcc is found, else CPU
scripts/bantam.sh ternary run org/repo -- -ngl 99 -c 32768
```

`run` downloads into `models/ternary/` (resumable, sha256 checked against the hub), checks the header, repairs repeated
metadata keys into a `.fixed.gguf` copy (needs the file's size in free disk), and starts `llama-server`.
It does not ask before downloading. `HF_TOKEN` is used if set.

## The two patches ([`patches/prism/`](../patches/prism))

| Patch | Why |
|---|---|
| `0001-hadamard-allow-qwen4exp` | The fork refuses Qwen4 files with Hadamard-rotated weights; `qwen4exp` is not on its list. |
| `0002-vocab-qwen4-pre-tokenizer` | The fork does not know the `qwen4` tokenizer preset. |

Both follow [MonkeyPuzzle's notes](https://gitlab.com/Lalaggi/MonkeyPuzzle/-/blob/main/docs/PRISM_PATCH.md).

## Models (from the model pages, 2026-12-25; none downloaded or run)

| Repo | State |
|---|---|
| `prism-ml/Ternary-Bonsai-2-9B-gguf`, `-2.5-27B-GGUF` | the fork's own models |
| `Tractorman/bitnet-b1.58-2B-4T-TQ2_0-GGUF` | small BitNet in `TQ2_0` |
| `MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary` | its authors need the two patches above; add `-ot per_layer_token_embd=CPU` |
| `g023/Ternary-Muse-Glimmer-1.5-30B-PTQ1_0` | page names no engine; unknown whether the fork loads it |
| `Aitherium/AitherZeal-35B-v2.1-PTQ1_0-MoTE` | authors use `awzeal-core`; unknown here |
| `DogukanUrker/loyal-6gb-PTQ1_0-GGUF` | blocked: needs sign mode `explicit-post` (patch in that repo) |
| `DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF` | blocked: new type `PTQ1_S` (patch in that repo) |
| `microsoft/bitnet-b1.58-2B-4T-gguf` | blocked: `i2_s` needs bitnet.cpp |

The blocked patches are other people's code and are not applied automatically.

## What was tested (CPU, x86, 2026-12-25)

All with a 2-layer random Qwen4 model made by the fork's `test-llama-archs -a qwen4exp -o DIR`:

- 18 weight tensors rotated (signs + 64-wide Walsh-Hadamard) with patch 0001: next-token logits match the unrotated
  model, relative error 1.2e-7. The same weights without the rotation metadata: 1.30.
- Its matrix weights quantized to `PTQ1_0` and, separately, `TQ2_0`: both load and compute.
- A repeated metadata key: llama.cpp refuses the file; the repaired copy gives bit-identical output.
- `ternary run` on such a file: repaired, served, answered a `/completion` request.
- `python3 tests/ternary/ternary_check.py` (header, verdicts, repair, download resume and checksum; no network).

**Not tested:** any released model, the CUDA kernels, answer quality, speed, the `qwen4` tokenizer preset, and downloading
from the real hub.
