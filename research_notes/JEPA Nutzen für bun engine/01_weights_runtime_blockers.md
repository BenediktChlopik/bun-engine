# JEPA weights, runtimes and practical blockers on small local hardware (as of 29 December 2026)

Labels: **[measured]** = number measured by the cited party (not by us); **[claimed]** = stated without a visible measurement; **[title only]** = seen only as a search result, page not opened; **[estimate]** = own calculation. Nothing was run and no weights were downloaded. Most pages came from stored copies dated between 30 September and 24 December 2026, so counts may have changed.

**Could not open (access not granted; not retried, not read through mirrors):**
- https://github.com/facebookresearch/vjepa2 (official V-JEPA 2 / 2-AC / 2.1 repository). Statements about it below come from the paper and third-party model cards.
- https://aselimc.github.io/jepa.cpp/ (jepa.cpp documentation with the full benchmark tables).

StepJEPA is excluded by assignment.

## Which JEPA models have public weights, under which licence, and how big are they?

### Takeaway
Weights are not the blocker: small to large JEPA vision encoders (11M to 1.3B parameters) are downloadable, many under MIT or Apache-2.0. The exceptions are I-JEPA ViT-H and LeVJEPA (non-commercial) and VL-JEPA, for which no official checkpoint was found.

### Cited Findings
Unless noted, parameters and licence in this table are as listed by the [jepa.cpp README](https://github.com/aselimc/jepa.cpp), a third party. Check the upstream licence before shipping.

| Model | Parameters | Licence | Location / evidence |
|---|---|---|---|
| LeJEPA ViT-S/16 | 22M | Apache-2.0 | listed in jepa.cpp README; upstream card not opened |
| H-JEPA (31 checkpoints) | 11-86M | MIT | listed in jepa.cpp README; [GGUF](https://huggingface.co/jepacpp/h-jepa-GGUF) [title only] |
| LeWorldModel (Push-T, Cube, TwoRooms, Reacher) | about 15M per authors; 18M per jepa.cpp | MIT | [official repo](https://github.com/lucas-maes/le-wm), Hugging Face `quentinll/lewm-*` |
| V-JEPA 2.1 ViT-B/16 @384 | 80M encoder per paper; 109.7M with predictor (86.8M + 22.9M) per port | MIT | [community port](https://huggingface.co/apiantonio/vjepa2.1-vit-base-384) |
| V-JEPA 2.1 ViT-L @384 | 300M per paper | not checked | [community port](https://huggingface.co/apiantonio/vjepa2.1-vit-large-384) [title only] |
| V-JEPA 2.1 ViT-g / ViT-G | 1B / 2B per paper | not checked | [paper](https://arxiv.org/html/2603.14482) |
| V-JEPA 2 ViT-L/16 | 326M | MIT | jepa.cpp README |
| V-JEPA 2 ViT-L, SSv2 classifier | 375M | MIT | jepa.cpp README |
| V-JEPA 2 ViT-g/16 | 1.03B | Apache-2.0 | jepa.cpp README |
| V-JEPA 2-AC ViT-g (action-conditioned) | 1.32B | MIT | [GGUF card](https://huggingface.co/jepacpp/vjepa2-ac-vitg-GGUF) |
| LeVJEPA ViT-L/16 (video) | 303M | CC BY-NC 4.0, non-commercial | [GGUF card](https://huggingface.co/jepacpp/levjepa-vitl16-GGUF), upstream `galilai-group/LeVJEPA-VideoMix-Large` |
| I-JEPA ViT-H/14 | 631M | CC BY-NC 4.0, non-commercial | jepa.cpp README |
| Open-VLJEPA (independent re-implementation, not Meta) | about 800M trainable, plus frozen V-JEPA 2 | Llama 3.2 and Gemma terms | [model card](https://huggingface.co/cun-bjy/open-vljepa) |

- V-JEPA 2.1: the authors say code and pretrained models are released, and the small ViT-B (80M) and ViT-L (300M) are distilled — [arXiv 2603.14482](https://arxiv.org/html/2603.14482)
- The V-JEPA 2.1 ViT-B port reports that all 416 tensors match Meta's checkpoint `vjepa2_1_vitb_dist_vitG_384.pt` exactly [measured by porter] — [model card](https://huggingface.co/apiantonio/vjepa2.1-vit-base-384)
- VL-JEPA (arXiv 2512.10942 v2): the paper contains no statement about releasing code or weights. It has 1.6B parameters: frozen V-JEPA 2 ViT-L (304M), a 490M predictor initialised from Llama-3.2-1B layers, and EmbeddingGemma-300M as target encoder — [paper](https://arxiv.org/pdf/2512.10942v2)
- Open-VLJEPA reaches 23.90 % text-to-video R@1 on MSRVTT with a 500-video pool [measured by author], who calls it a resource-poor re-implementation — [model card](https://huggingface.co/cun-bjy/open-vljepa)
- VLA-JEPA (robot policy using JEPA) has a [repository](https://github.com/ginwind/VLA-JEPA/), a [LeRobot documentation page](https://huggingface.co/docs/lerobot/vla_jepa) and a [GGUF for vla.cpp](https://huggingface.co/vrfai/vla-jepa-libero) [title only, all three]

### Inferences
- VL-JEPA is very probably not public: no release statement in the paper, no official checkpoint in the search, and an independent re-implementation exists. This is absence of evidence, not proof.
- LeWorldModel checkpoints are per environment (Push-T, cube and so on), so they are not general-purpose encoders.
- For this project the smallest sensible general video encoder is V-JEPA 2.1 ViT-B. It is newer and about three times smaller than the V-JEPA 2 ViT-L named in the prototype.

### Gaps
- V-JEPA 2 ViT-g licence: jepa.cpp lists Apache-2.0 for ViT-g but MIT for ViT-L and 2-AC. The official repository could not be opened to settle it.
- Audio and text JEPAs were not searched for separately; no statement can be made about their weights.
- Upstream release dates were mostly not shown on the pages. Paper dates: V-JEPA 2 June 2025, VL-JEPA December 2025, V-JEPA 2.1 and LeWorldModel March 2026 (by arXiv ID).

## How fast and how large are they on small GPUs, CPUs or edge devices?

### Takeaway
Size is not a blocker for ViT-S/B/L on 6 GB. Speed on the target cards is unknown: no measurement on a GTX 1660, RTX 2060 or RTX 3060 was found. Half precision on the GTX 1660 is a real, documented risk in PyTorch.

### Cited Findings
| Model | File size f16 / q8_0 | CPU, 32 threads, Threadripper PRO 7995WX, f16 | RTX 4500 Ada | Peak RAM, f16 |
|---|---|---|---|---|
| LeVJEPA ViT-L/16 (303M) [measured] | 578.8 / 310.3 MiB | 1496 ms per 16-frame clip (PyTorch 1752 ms) | 87.6 ms per clip | 779 MiB |
| V-JEPA 2-AC ViT-g (1.32B) [measured] | 2519.0 / 1344.1 MiB | 2228 ms (16 frames), 15747 ms (64 frames) | 27.8 ms, clip length not stated | 3092 MiB |

Sources: [LeVJEPA card](https://huggingface.co/jepacpp/levjepa-vitl16-GGUF), [V-JEPA 2-AC card](https://huggingface.co/jepacpp/vjepa2-ac-vitg-GGUF).

- V-JEPA 2.1 ViT-B @384: a 64-frame clip produces 18,432 tokens, and attention cost grows quadratically. The card gives no speed figures — [model card](https://huggingface.co/apiantonio/vjepa2.1-vit-base-384)
- Same checkpoint: float16 with the "eager" attention kernel overflows to NaN; SDPA attention is fine. This is not described as specific to a GPU model [measured by porter] — [model card](https://huggingface.co/apiantonio/vjepa2.1-vit-base-384)
- Quantisation, encoder: LeVJEPA q8_0 keeps the same k-NN accuracy as PyTorch, 81.90 % on a small UCF-101 subset (105 queries) [measured] — [card](https://huggingface.co/jepacpp/levjepa-vitl16-GGUF)
- Quantisation, world-model rollouts: worst-token cosine on a 2-step V-JEPA 2-AC rollout is 0.9925 at f16, 0.9368 at q8_0 and 0.5429 at q4_k. At q4_k on GPU the planner picked a different action [measured] — [card](https://huggingface.co/jepacpp/vjepa2-ac-vitg-GGUF)
- LeWorldModel: full planning in under one second, up to 48x faster than world models built on foundation models [claimed; hardware not named in the part read] — [paper](https://arxiv.org/html/2603.19312)
- GTX 1660 / 1660 Ti / 1660 Super: half-precision convolutions gave NaN in PyTorch 1.8.1 with CUDA 11.1. A 2080 Ti did not reproduce it — [PyTorch issue 58123](https://github.com/pytorch/pytorch/issues/58123)
- The issue is closed, with a fix attributed to cuDNN 8.2.2, but a user still reported NaN in 2023 with torch 2.0.1+cu117. The reliable workaround is float32 — [PyTorch issue 58123](https://github.com/pytorch/pytorch/issues/58123)
- Possibly related: an NVIDIA forum thread titled as GTX 1660 Super not exposing FP16 on driver 580.94.16 — [thread](https://forums.developer.nvidia.com/t/gtx-1660-super-tu116-not-exposing-fp16-on-driver-580-94-16/359199) [title only]

### Inferences
- [estimate] Weights only, float32 (4 bytes per parameter): ViT-S 22M about 0.09 GB; V-JEPA 2.1 ViT-B with predictor 110M about 0.44 GB; V-JEPA 2 ViT-L 326M about 1.3 GB; V-JEPA 2-AC 1.32B about 5.3 GB. So S, B and L fit a 6 GB card in float32, which avoids the half-precision problem. 2-AC in float32 does not realistically fit 6 GB; at f16 (2.5 GiB) it should, activations not counted.
- These figures assume the card is free. In this project the card is filled with Qwen4 experts, so every megabyte for JEPA displaces experts. That competition is a real blocker for running both at once; the encoder size as such is not.
- Two separate NaN causes should not be mixed up: the cuDNN convolution fault on GTX 16 cards, and the attention overflow of V-JEPA 2.1 in float16. A ViT has very few convolutions (patch embedding), so keeping that layer in float32 is a plausible but untested fix for the first.
- CPU numbers come from a 32-thread run on a workstation chip. A Ryzen 7 5800X (8 cores) will be clearly slower; expect several seconds per ViT-L clip. No reliable factor can be given.
- 27.8 ms for ViT-g against 87.6 ms for the smaller ViT-L is not comparable: different models (LeVJEPA uses tubelet size 1, so more tokens per frame) and one clip length is missing.

### Gaps
- No measurement found for GTX 1660, RTX 2060, RTX 3060, a Jetson or any other edge device. This is a "nobody published it" gap.
- GPU memory (VRAM) use was not given on any page read, only file size and RAM.
- jepa.cpp speeds for V-JEPA 2.1 ViT-B, LeJEPA ViT-S and LeWorldModel are probably in its documentation, which could not be opened.

## Which inference runtimes support JEPA models?

### Takeaway
A native runtime exists: jepa.cpp (ggml, C API, CPU and CUDA, MIT) with ready GGUF files. "No local runtime" is therefore no longer a real blocker; the open point is that nobody has published a run on the target cards.

### Cited Findings
- jepa.cpp covers LeJEPA, LeWorldModel, H-JEPA, V-JEPA 2, 2.1, 2-AC, LeVJEPA and I-JEPA. Backends are CPU and optional CUDA; Vulkan and Metal are not mentioned — [README](https://github.com/aselimc/jepa.cpp)
- It offers a C header (`include/jepa.h`), Python (`pip install cpp_jepa`) and an HTTP server with `/v1/embeddings`, `/classify` and `/rollout`. Prebuilt binaries are for Linux x86-64 only — [README](https://github.com/aselimc/jepa.cpp)
- It claims to be 1.1 to 1.8 times faster than PyTorch on CPU [claimed; one supporting measurement is the LeVJEPA row above] — [README](https://github.com/aselimc/jepa.cpp)
- Parity: V-JEPA 2-AC encoder passes at every quantisation level on CPU and GPU, and the planner matches Meta's CEM planner to 3e-08 [measured by project] — [card](https://huggingface.co/jepacpp/vjepa2-ac-vitg-GGUF)
- transformers: the V-JEPA 2.1 ViT-B port needs `transformers >= 4.50` and `trust_remote_code=True`, tested on 4.57.1 and 5.14.1 — [model card](https://huggingface.co/apiantonio/vjepa2.1-vit-base-384)
- Rust: `lewm-rs` checkpoints exist for Push-T and SO-100 — [Push-T](https://huggingface.co/abdelstark/lewm-rs-pusht), [SO-100](https://huggingface.co/abdelstark/lewm-rs-so100) [title only]
- Apple CoreAI conversion of VLA-JEPA — [card](https://huggingface.co/kevinqz/VLA-JEPA-Pretrain-CoreAI) [title only]

### Inferences
- The C header is the natural link to a Rust + CUDA engine such as RustingStrata (FFI), without Python at run time.
- `trust_remote_code=True` runs code from the model repository. The code should be read and pinned to a revision before use.
- jepa.cpp is a young third-party project and its parity figures are its own; they need a check against PyTorch on our side.

### Gaps
- One search combining vjepa.cpp, llama.cpp, ONNX and TensorRT returned no JEPA support in llama.cpp, no ONNX export and no TensorRT build. That is a weak negative. No specific issue or PR was found or checked.
- No project named "vjepa.cpp" turned up; the name found is jepa.cpp.
- candle and burn were not searched separately. Which framework lewm-rs uses was not checked.
- Windows builds of jepa.cpp and operation on Turing cards without tensor cores are not documented on the pages read.

## What do authors and critics name as open problems of JEPA?

### Takeaway
Authors themselves name collapse, short planning horizons, dependence on action-labelled data with good coverage, and very large pretraining cost. For an inference-only project the first and last matter little; missing action data and the missing language link matter most.

### Cited Findings
- **Collapse:** the LeWorldModel authors describe existing JEPAs as prone to mapping all inputs to nearly the same representation. They say EMA and stop-gradient do not in general minimise a well-defined objective, and that PLDM has known training instabilities — [arXiv 2603.19312](https://arxiv.org/html/2603.19312)
- **Horizon:** the same authors limit their planning to short horizons and point to hierarchical models as the next step — [arXiv 2603.19312](https://arxiv.org/html/2603.19312)
- **Data:** the method needs offline data with sufficient coverage. SIGReg gets weaker when the environment is simple and low-dimensional — [arXiv 2603.19312](https://arxiv.org/html/2603.19312)
- **Action labels:** dependence on them is a stated limitation; inverse dynamics modelling is suggested as relief — [arXiv 2603.19312](https://arxiv.org/html/2603.19312)
- **Language:** the VL-JEPA authors say it is not a universal replacement for vision-language models; reasoning, tool use and agent behaviour were not evaluated — [arXiv 2512.10942](https://arxiv.org/pdf/2512.10942v2)
- **Compute:** VL-JEPA pretraining took about 4 weeks on 24 nodes with 8 H200 GPUs each — [arXiv 2512.10942](https://arxiv.org/pdf/2512.10942v2). By contrast LeWorldModel (15M) trains on one GPU in a few hours [claimed; GPU not named] — [arXiv 2603.19312](https://arxiv.org/html/2603.19312)
- Further reading, [title only]: [Short Hops, Long Plans (2612.11606)](https://arxiv.org/pdf/2612.11606) on training-free long-horizon planning; [Understanding Early Collapse in Predictive World-Model Pretraining (ICLR 2026)](https://iclr.cc/virtual/2026/10018046); [V-JEPA-LM (2611.17831)](https://arxiv.org/pdf/2611.17831) on video-language models over V-JEPA features

### Inferences
- The SIGReg limitation fits the prototype's finding: a simulated 2-joint arm at 48x48 pixels is exactly a simple, low-dimensional environment. This is a second possible explanation next to "not LeJEPA's recipe"; it is not proven for our case.
- Real versus "nobody ran it yet":

| Blocker | Verdict |
|---|---|
| Weights not available | Not real, except VL-JEPA |
| Licence | Real only for I-JEPA ViT-H and LeVJEPA if used commercially |
| No native runtime | Not real any more (jepa.cpp) |
| ViT-S/B/L too big for 6 GB | Not real by calculation; nobody ran it |
| Speed on GTX 1660 | Unknown; nobody published it |
| float16 on GTX 1660 | Real risk in PyTorch; float32 avoids it |
| VRAM shared with Qwen4 experts | Real |
| Action-labelled demonstrations | Real, for planning and robotics |
| Link from JEPA features to Qwen4 | Real; no ready adapter for Qwen4 was found, though it was not searched for specifically |
| Pretraining from scratch | Real for large models; the project does not need it |

### Gaps
- Independent criticism is thin here: the opened sources are authors' own statements. The critical papers were seen by title only.
- The limitations section of the V-JEPA 2.1 paper was beyond the part read, as were its action-data hours.
- Meta and AMI Labs announcements were not checked.
