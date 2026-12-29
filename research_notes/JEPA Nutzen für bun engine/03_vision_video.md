# JEPA vision/video models for a local LLM engine that already takes pictures (as of 29 December 2026)

Labels: **[measured]** = figure measured by the paper's authors (not independently checked); **[claimed]** = authors' statement; **[estimate]** = mine.
**Reading depth:** "full text" = passages of the paper's body read through a paper index (not every page); "abstract only" = the abstract returned by that index, body NOT read; "page" = project page read through a summarising fetch tool.
StepJEPA is excluded. No downloaded code was run.

## 1. VL-JEPA: what it does, size, selective decoding, comparison with token-generating VLMs, availability

### Takeaway
VL-JEPA (1.6B) predicts a text *embedding* per clip and turns it into words only when wanted, which is the "watch cheaply, speak rarely" idea. The 2.85x figure counts text decodings, not video encoding, and was measured with clustering over whole recordings, not a live trigger. No official weights or code were found; one small independent re-implementation exists and is far weaker in scale.

### Cited Findings
Source for this list unless stated: [VL-JEPA, arXiv 2512.10942](https://arxiv.org/abs/2512.10942), full text via index.
- Parts: frozen V-JEPA 2 ViT-L (304M, 256 px); predictor = last 8 layers of Llama-3.2-1B (490M trainable); text encoder EmbeddingGemma-300M; shared 1,536-dimension space; 1.6B in total.
- Training: 4 weeks on 24 nodes x 8 H200 (192 GPUs) for pretraining, then about 2.5 days on 24 nodes for fine-tuning (25M VQA, 2.8M caption, 1.8M classification samples).
- Selective decoding [measured]: EgoExo4D validation, 218 videos of about 6 minutes, about 143 annotations each. Decoding at 0.35 Hz matches uniform decoding at 1 Hz in CIDEr, about 2.85x fewer decodings.
- How the points were chosen: agglomerative clustering (Ward) of the embedding sequence into a set number of segments, decoding at the midpoint. The baseline was uniform sampling only. A live variant (window variance over a threshold) is described [claimed], not the method behind the 2.85x figure.
- Controlled test against a token VLM (same frozen *Perception Encoder*, not V-JEPA; same data; 0.5B predictor vs 1B LLM) at 15M samples [measured]: captions 14.8 vs 7.1 CIDEr, classification 41.0 % vs 27.2 % top-5. Text generation latency was comparable; the gain comes from skipping the decoder.
- Zero-shot, average of 8 + 8 datasets [measured]: classification 52.5 vs 44.7, text-to-video recall@1 63.7 vs 58.1 against the best baseline, PE-Core-G (2.3B). Better on motion datasets, *weaker on appearance* (Kinetics-400, task recognition).
- VQA [measured]: GQA 61.5 (Qwen-VL-7B 59.3; InternVL-Chat-13B 66.6), TallyQA 69.9 (PaliGemma-3B 76.8), POPE 85.7 (SmolVLM-2B 87.5), POPEv2 86.3 (Qwen2-VL-2B 91.3). VQA is scored by picking the nearest candidate answer. The comparison models are old generations.
- Official repository: its README lists V-JEPA 2 and 2.1 encoders and V-JEPA 2-AC, and mentions no VL-JEPA and no video language model — [facebookresearch/vjepa2 README](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/README.md) (page, copy of 30 Nov 2026).
- Independent re-implementation "open-vljepa": same three parts, trained on CC3M (about 1M pairs) and MSRVTT with 8 x RTX 4090 over a few days; MSRVTT text-to-video R@1 23.9, R@5 51.4 on a 500-video pool, in-domain; the author calls it resource-poor. Llama 3.2 and Gemma terms apply — [cun-bjy/open-vljepa](https://huggingface.co/cun-bjy/open-vljepa) (page).
- Follow-up: JEPO adapts preference optimisation to VL-JEPA's embedding ranking — [arXiv 2612.21055](https://arxiv.org/abs/2612.21055) (abstract only).

### Inferences
- 2.85x is not a saving on total cost: the encoder and predictor still run on every window. An engine whose bottleneck is *reading prompts* gains only if frames never reach the big model.
- Since the baseline was uniform sampling, the paper does not show that JEPA embeddings pick moments better than SigLIP/DINO embeddings or a pixel difference with the same clustering.
- Without weights, VL-JEPA is an idea to borrow, not a component to install. Its pretraining is far outside this project (inference only).

### Gaps
- "No weights/code" rests on the README and one web search, not on a statement by Meta.
- No reproduction of the 2.85x result was found.

## 2. V-JEPA 2 / 2.1 with a language model; attaching to an existing Qwen-type model

### Takeaway
The strongest new evidence is V-JEPA-LM (Nov 2026): 1,024 visual tokens for a 32-frame clip, open weights on Qwen3 1.7B/4B/8B, and a matched comparison where V-JEPA beats SigLIP on motion questions. But the language model was **trained in full**; I found no evidence that a projector alone works on a frozen Qwen-type model, and it cannot read text in pictures.

### Cited Findings
Source for this list unless stated: [V-JEPA-LM, arXiv 2611.17831](https://arxiv.org/abs/2611.17831), full text via index.
- Attachment: frozen V-JEPA 2.1 (ViT-L for 1-2B models, ViT-g for 3-8B), 32 frames; a "spectral bridge" (fixed PCA rotation + trained MLP) reduces 9,216 patches to 1,024 tokens (32 per frame). After a bridge-only warm-up of 0.6-0.8 % of steps the **whole LLM is trained**, one stage, 4.53M public samples.
- Compute [measured]: 229 H100-hours (Qwen3-1.7B), 499 (Qwen3-4B), 648 (Qwen3-8B); 32-51 GB peak per GPU for the 3B-8B models.
- Matched encoder test, 2B model, same data and schedule, 12-score average [measured]:

| Encoder | captions + QA | + counterfactual clips |
|---|---|---|
| SigLIP so400m | 58.5 | 62.1 |
| V-JEPA 2.1 ViT-L | 61.5 | 66.0 |

- So the encoder gives about +3 to +4 points. Per ability at 8k steps with counterfactual clips: speed 65.3 vs 45.4, direction 63.3 vs 40.0, camera 47.4 vs 36.4, but **knowledge 63.7 vs 62.6 (no real difference)**.
- With ordinary caption/QA training the motion information goes unused: a probe reads speed from V-JEPA features at 87 %, the finished VLM answers at chance (33.7 %).
- Average scores [measured by the authors with their own protocol]: 4B 72.1 vs 61.1 for the best open 4B and 64.8 for the best open 8B.
- Meta's own V-JEPA 2 / 2.1 video LLMs (Llama-3.1-8B) used 88.5M / 72.5M samples and, for V-JEPA 2, 288 tokens per frame; they were not released. V-JEPA 2.1 scored slightly *below* V-JEPA 2 there (62.8 vs 63.3 on six benchmarks). These are quoted by the V-JEPA-LM paper, not read at the source.
- Encoder cost 14 or 38 TFLOPs per clip (ViT-L / ViT-g as I read it); first token 70-182 ms on an H100.
- Availability: weights and inference code are public, training code is not yet; bridge Apache-2.0, encoder MIT, but stated as research and non-commercial use. **OCR, documents, charts, slides and single pictures are out of scope**; hour-long video not trained or tested; no GGUF/llama.cpp mention — [project page](https://github.com/kkt94/Llama-V-JEPA-LM) (page, copy of 16 Nov 2026).
- Encoder sizes: V-JEPA 2.1 ViT-B 80M, L 300M, g 1B, G 2B, all 384 px; V-JEPA 2 ViT-L 300M at 256 px; mostly MIT — [vjepa2 README](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/README.md) (page).

### Inferences
- **Attach to Qwen4-35B-A3B without retraining the LLM? Not demonstrated.** Training only a projector is technically possible, but every result found here trained the LLM too, and the "information present but unused" result suggests a projector alone would mostly recover content a SigLIP-type reader already gives. A projector for this model still needs gradients through 35B weights: not possible on 6 or 12 GB cards [estimate].
- Practical route: run the ready 1.7B or 4B V-JEPA-LM as a *separate* tool that writes one line of text for Qwen4. By weight size [estimate]: 1.7B variant (2.03B parameters) about 4 GB in bf16; 4B variant (5.06B) about 10 GB in bf16, about 3 GB in 4 bits if somebody converts it. This fits the RTX 3060 PC only while nobody plays, not the GTX 1660 beside Qwen4.
- Token arithmetic [estimate]: README.md of this repository counts a 1920x1080 screenshot as about 2,000 prompt tokens. 32 such frames are about 64,000 tokens, i.e. over 7 minutes at 146 tok/s; 1,024 tokens are about 7 s; one line of text (about 50 tokens) well under 1 s. Not equal quality: V-JEPA sees 384 px and loses all small text.

### Gaps
- V-JEPA 2's own video-QA section (2506.09985) could not be opened (fetch refused), so projector type, LLM freezing and its DINOv2/SigLIP2/PE table are **not verified here**.
- V-JEPA-LM is a six-week-old preprint; no independent reproduction found.

## 3. JEPA features or "surprise" for events, anomalies, frame selection and token reduction

### Takeaway
There are real but narrow results. No paper found shows JEPA surprise beating simple baselines as a general wake-up signal, and one December 2026 paper warns that raw V-JEPA 2 prediction error is a poor quality signal. Visual-token savings with the best numbers come from non-JEPA methods.

### Cited Findings
All abstract only.
- **Warning on prediction error:** on Something-Something v2 a constant and V-JEPA 2 have nearly the same relative error (0.77 vs 0.76), yet retrieve the right continuation in 9.9 % vs 87.1 % of cases. Lower latent error does not mean a better forecast — [arXiv 2612.35131](https://arxiv.org/abs/2612.35131).
- PULS: V-JEPA 2 features mapped to Qwen3-VL-Embedding-2B space by a 490M bridge; chunk-level AUROC 0.899 on UCF-Crime (bridge trained on a subset of it) and 0.816 on XD-Violence; an L1-surprise gate gives up to +8.9 points at 0.5 s before the event — [arXiv 2607.03558](https://arxiv.org/abs/2607.03558). The abstract gives no SigLIP/DINO or pixel baseline.
- JEPA-Loc uses V-JEPA/I-JEPA prediction surprise to find faulty segments in AI-generated video; no figures in the abstract — [arXiv 2612.05238](https://arxiv.org/abs/2612.05238).
- ChangeJEPA (satellite pictures): up to +1.51 IoU points over a matched Siamese baseline: a small gain in another domain — [arXiv 2611.05570](https://arxiv.org/abs/2611.05570).
- Token reduction **without** JEPA:
  - StreamDelta: pixel-space change detector, re-encodes and appends only changed regions; training-free. Median 6 % of a surveillance frame changes per second. Median throughput of Qwen3.5-4B x3.2; 64 instead of 26 live streams on one H100; accuracy statistically unchanged on 4 of 5 benchmarks, within 1.5 % on the fifth. It handles the **Gated DeltaNet recurrence of hybrid LLMs** — [arXiv 2612.28013](https://arxiv.org/abs/2612.28013).
  - AdaCodec: full tokens only for frames that are hard to predict; 1/7 of the token budget beats the Qwen3-VL-8B baseline on all long-video benchmarks; first token 9.26 s to 1.62 s — [arXiv 2606.02569](https://arxiv.org/abs/2606.02569).
  - Ebb: training-free, about 25 % of visual tokens, 53.7 on OVO-Bench, first token 288 ms — [arXiv 2612.23948](https://arxiv.org/abs/2612.23948).
  - ESSENCE: training-free, 80 % of tokens matches full Qwen models at 1.6x faster first token; code public — [arXiv 2611.26933](https://arxiv.org/abs/2611.26933).

### Inferences
- StreamDelta is the closest fit found: the repository describes Qwen4 as having GDN recurrent state, and the method targets exactly that kind of hybrid model. It is a *non-JEPA* lead, and whether it carries over to RustingStrata is untested.
- A "surprise" trigger needs the predictor weights as well as the encoder; the README does not say whether the pretrained checkpoints contain them.

### Gaps
- Bodies of all papers in this section were not read. No JEPA-based *visual token reduction* or keyframe-selection paper with numbers was found in two paper searches; this is not proof that none exists.

## 4. Are simple baselines (frame difference, SigLIP/CLIP/DINO similarity) as good?

### Takeaway
For "has anything changed?" nothing found shows JEPA to be better, and pixel difference is the method the strongest streaming result uses. JEPA is measurably better only when the *kind of motion* matters (speed, direction, order).

### Cited Findings
- Frozen-feature linear probes [measured]: time direction 80.8 (V-JEPA ViT-L) vs 65.3 (SigLIP), speed 81.2 vs 73.5, motion direction 98.8 vs 97.4 — [arXiv 2611.17831](https://arxiv.org/abs/2611.17831), full text via index.
- In the same paper, mean absolute difference between consecutive frames agreed with the "faster/slower" label on 100 % of audited rows (300 per source): a plain pixel measure tracks *amount* of motion well.
- Event triage with DINOv3 plus a small learned predictor (not JEPA weights): keeps 78.8 % of reviewer-agreed events at 56.8 % trigger confirmation; compensating camera motion removes 45.5 % of false alarms — [DINO-Explorer, arXiv 2604.12933](https://arxiv.org/abs/2604.12933) (abstract only).
- Surveillance anomaly detection with CLIP/DINOv2/ResNet features: AUC 0.704 on the same scene, 0.499 (chance) on another; about 31,931 false alarms per hour at a favourable operating point — [arXiv 2606.29506](https://arxiv.org/abs/2606.29506) (abstract only). JEPA was not among the tested encoders.
- One-shot object finding: DINOv3 and V-JEPA 2.1 succeed on different queries, joining them gives a modest gain — [WALDO, arXiv 2608.28216](https://arxiv.org/abs/2608.28216) (abstract only).

### Inferences
- Sensible order for a watcher [estimate]: (1) pixel/tile difference on the CPU, practically free; (2) only if that fires, a small embedding compared with the last reported state, to drop flicker, clocks and cursors; (3) then the big model with the changed crop. JEPA would compete for step 2, and only for camera video with meaningful motion.
- Any trigger must be calibrated per camera or screen; a fixed threshold for all scenes is likely to fail.
- Cost of JEPA in step 2 [estimate, from 14 TFLOPs per 32-frame ViT-L clip]: at about 2.5 effective TFLOP/s on a GTX 1660, 5-6 s per clip; at about 0.5 on the 5800X, about 30 s. The 80M ViT-B should be several times cheaper. Weights in fp16: ViT-L about 0.6 GB, ViT-B about 0.16 GB. README.md gives about 570 MB free on a 6 GB card at 256K (simulated), so ViT-L does not fit beside Qwen4 and ViT-B is tight.

### Gaps
- No head-to-head of V-JEPA 2/2.1 against frame difference or SigLIP/DINOv3 similarity for wake-up, change detection or frame selection was found. This is the decisive missing experiment, and a small one: a few hours of the user's own recordings, hand-marked events, recall and false alarms per hour for each method.

## 5. Screen, desktop, GUI and document use of JEPAs

### Takeaway
Two late-2026 papers exist. GUI-JEPA is a fast step scorer for Android with code; UX-JEPA suggests that *screens need their own JEPA* because V-JEPA fits them badly. Neither is a ready desktop watcher, and no document/OCR use was found.

### Cited Findings
- GUI-JEPA — [arXiv 2610.36877](https://arxiv.org/abs/2610.36877), full text via index; authors state that [code](https://github.com/bcwang-sjtu/GUI-JEPA) is available (repository not opened):
  - 0.50B parameters, JEPA ViT-L trained on GUI screenshots, scores candidate actions without generating tokens.
  - 51.5-74 ms per step vs 207 ms for Qwen2.5-VL-7B in vLLM (one H20, batch 1), 4.6-6.4x less peak GPU memory [measured].
  - Accuracy 84.1 % (low-level) / 61.0 % (high-level) vs 91.0 / 70.9 for the 7B reference on the same inputs [measured].
  - It needs the accessibility tree, is limited to single steps on mobile, and was not tested on finishing tasks.
  - **The world-model part did not help:** a randomly initialised predictor does as well as a dynamics-pretrained one, and the predictor forecasts the next screen worse than copying the current one.
  - Its encoder after 0.76 GPU-hours of training is on par with DINOv3 ViT-L on a coarse localisation probe (67.2 vs 65.3; random initialisation already 58.8).
- UX-JEPA: encoder trained on web session recordings; says DINOv3 and V-JEPA 2.1 are a poor fit for web interfaces (flat backgrounds, irregular changes); better on average than V-JEPA 2/2.1, SigLIP 2 and DINOv3 over 24 web benchmarks at equal token count — [arXiv 2612.28897](https://arxiv.org/abs/2612.28897) (abstract only, 17 Dec 2026).

### Inferences
- The random-predictor result matches this repository's own finding in `jepa_vla` that an untrained encoder did as well: always test a random-weights control.
- For screen watching, tile difference plus the operating system's own signals (window title, accessibility tree) should beat a general V-JEPA; at 256-384 px a desktop's text is unreadable.

### Gaps
- UX-JEPA's sizes, figures and availability of weights could not be checked (page refused).

## 6. Ranking for this engine

### Takeaway
JEPA is not the first step for vision here. A non-JEPA watcher and changed-region reading address the actual bottleneck; JEPA is a later, optional comparison.

### Cited Findings
- The figures behind this ranking are cited in sections 1-5.

### Inferences
All [estimate], most useful first:
1. **Watcher without JEPA:** tile difference on the CPU, Qwen4 woken with the changed crop. No video memory, no training. An unchanged scene costs zero prompt tokens.
2. **Read only changed regions of a picture (StreamDelta idea):** attacks prompt reading directly; substantial engine work and unproven on this engine.
3. **Side-by-side trigger test** of pixel difference, a small SigLIP/DINOv3 and V-JEPA 2.1 ViT-B (80M), plus a random-weights control. Adopt JEPA only if it wins on the user's own recordings.
4. **V-JEPA-LM 1.7B/4B as a "what moved, and how" tool** on the RTX 3060 PC while it is free; motion questions only; check the non-commercial note first.
5. **Video search:** store one embedding per scene and search by text. VL-JEPA leads on paper but has no weights; a SigLIP2/PE-type model is the available choice. V-JEPA alone has no text side, so it supports only video-to-video similarity.
6. **Not worthwhile now:** training a JEPA projector for Qwen4-35B-A3B; reproducing VL-JEPA; JEPA for documents or OCR.

### Gaps
- Nothing here was run on a GTX 1660, RTX 2060 or RTX 3060 by any source found.
- **Pages refused by the fetch tool** (permission request unanswered): `arxiv.org/html/2512.10942v2`, `arxiv.org/abs/2612.28013`, `arxiv.org/abs/2612.28897`, `arxiv.org/pdf/2506.09985`. After the first refusal, the VL-JEPA text was read through the Firecrawl paper index instead. The other three were not read by another route; the Firecrawl account also ran out of credits.
