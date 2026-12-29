# Small JEPA world models and JEPA for agents (as of 29 December 2026)

How to read the evidence marks:
- **[body]** = I read passages of the paper's text or tables. **[abstract]** = only the abstract was read, so numbers are the authors' claim. **[page]** = web page read through a summarising fetch tool.
- **[repo]** = read in this repository. **[own estimate]** = my arithmetic, not measured by anyone.
- Nearly all papers are arXiv preprints. "Measured" below means "measured by the authors"; the only independent reproduction found is marked as such.
- StepJEPA is excluded as asked.

## 1. Why did this project's own JEPA experiments show no benefit?

### Takeaway
The test could not have shown a benefit: with 1,000 demonstrations both encoders hit the ceiling (100 %), with 100 both sat near the floor (12 % and 14 %). On top of that the training deviated from published recipes in at least five ways, and saw roughly 240 times fewer clips than the smallest LeWorldModel task. So the result says "this toy does not need learned features", not "JEPA does not work".

### Cited Findings
**What we did [repo]** (`/home/claude/TritFabric/research_notes/jepa_vla/README.md`, `jepa_vla.py`, `toy.py`)
- 0.8M parameters, 48x48 pixels, flat grey background, one two-joint arm, three coloured discs, no distractors, no change of light or camera, one seed.
- Trained vs untrained encoder: 100 % vs 100 % with 1,000 demonstrations per colour; 12 % vs 14 % with 100. Test: 300 scenes.
- Pretraining: 1,000 steps of batch 32 from 4,000 videos, masks of one recording as the two sides, EMA teacher, no actions in the objective.
- SIGReg was tried on every patch, with 32 examples a step and a teacher; success fell to 14 %.
- 94 % of each token was one vector shared by all tokens.

**Simple environments are a known weak spot**
- LeWorldModel (LeWM) does worse than PLDM and DINO-WM on TwoRoom, its simplest task. The authors suspect the low diversity and low intrinsic dimension of the data, which make a high-dimensional isotropic Gaussian hard to match, and call this a limit of SIGReg in very simple environments [body] — [LeWM, 2603.19312](https://arxiv.org/abs/2603.19312)
- The reported TwoRoom figures are about 87 % for LeWM against 97-100 % for the methods it is compared with [body, as quoted by the reproduction] — [2608.10145](https://arxiv.org/abs/2608.10145)

**SIGReg: what the papers actually use**
- LeJEPA recommends lambda 0.05, 2 global and 8 local views, batch size of at least 128, 1,024 slices, 17 integration points. ImageNet-1K linear accuracy by batch size: 128: 72.20, 256: 74.15, 512: 74.72, 1024: 74.07 [body] — [LeJEPA, 2511.08544](https://arxiv.org/abs/2511.08544)
- The mini-batch bias of the SIGReg loss and its gradient shrinks as 1/N (Theorem 6) [body] — [LeJEPA](https://arxiv.org/abs/2511.08544)
- One global view is much worse than two: 53.06 vs 72.26 at 4 views in total, 68.97 vs 74.06 at 10 [body] — [LeJEPA](https://arxiv.org/abs/2511.08544)
- LeWM applies SIGReg per time step across a batch of 128 sub-trajectories of 4 frames, to one 192-dimensional vector per image, without teacher or stop-gradient [body] — [LeWM](https://arxiv.org/abs/2603.19312)
- That vector first passes an MLP with batch normalisation; the original calls it necessary because the encoder's last LayerNorm otherwise hinders the anti-collapse loss [body, as reported by the reproduction] — [2608.10145](https://arxiv.org/abs/2608.10145)

**SIGReg used correctly can still give poor features for a policy**
- On LIBERO, raw LeWM features spend most variance on what stays constant within an episode; the changing part gets less than about 25 %. Applying SIGReg to the features minus their average over 4 frames (TC-LeWM) raises mean success from 63.6 % to 83.8 % (3 training seeds) [body] — [TC-LeWM, 2607.26924](https://arxiv.org/abs/2607.26924)
- Only lowering lambda does not repair it: best raw result on LIBERO-Long 50.3 % (lambda 0.01) against 63.6 % for TC-LeWM [body] — [TC-LeWM](https://arxiv.org/abs/2607.26924)

**Views and data diversity**
- With current and goal image from different camera or background, the original LeWM reaches 1.2 % mean planning success, training on both views without cross-view prediction 0.6 %, with cross-view prediction 28.6 %. Matched conditions give only 27.4 %, so these tasks are hard in general [abstract] — [MV-JEPA, 2612.39254](https://arxiv.org/abs/2612.39254)
- In Pokemon Red, pretraining on biased-random play gave more held-out reward than on a trained policy's play: 2.48 vs 1.82 (mixture 1.63). The authors warn that a possible observation-format error affects both sets with the trained policy [body] — [2612.24160](https://arxiv.org/abs/2612.24160)

**Silent implementation errors are common**
- An independent reproduction of LeWM needed four conventions that no released configuration file mentions: actions gathered densely over the skipped frames, action encoder width set from that, ImageNet pixel normalisation, z-scored actions. Without them its predictor did not converge [body] — [2608.10145](https://arxiv.org/abs/2608.10145)
- A 32-pixel test environment that looked almost the same gave below-random planning in three paid runs while a position probe still read R² 0.99 [body] — [2608.10145](https://arxiv.org/abs/2608.10145)

### Inferences
| Our setup | Published recipe | Likely effect |
|---|---|---|
| Ceiling at 1,000 demonstrations, floor at 100 | Baselines between about 25 and 85 % | Nothing can be told apart. At 12 vs 14 % in 300 scenes the standard error of the difference is about 2.7 points [own estimate] |
| 32,000 clips drawn | TwoRoom: about 780,000 clips x 10 epochs = 7.8M | About 240 times less training [own estimate from the two sources] |
| Masks of one recording, constant background | Next state given the action (LeWM), or several augmented views (LeJEPA) | The easy, constant part dominates |
| SIGReg per patch, N = 32, with teacher | One projected vector per image, N >= 128, no teacher | 4 times the bias; patches of one image are not independent samples; two anti-collapse mechanisms compete |
| No actions in the objective | Actions condition the predictor | Features need not encode what the arm does |

- Our "94 % shared vector" resembles the persistent component of TC-LeWM. Our fix (each channel to mean 0, spread 1) treats the symptom after training; temporal centring treats it in training. Plausible, not tested.
- Our separate predictor did work (error 0.16 against 0.28 for "nothing changes"; right action sequence out of 16 in 86 %). The dynamics half of JEPA is where this project already has a positive signal.

### Gaps
- Balestriero and LeCun (2610.39302), the source for "masks of one recording are bad views", was not opened here; the claim is taken from the repository's README.
- Which of the five deviations matters most is unknown. That needs an ablation.

## 2. Small JEPA world models trainable on one consumer GPU

### Takeaway
LeWM (about 15-18M parameters, MIT code, a few hours on one GPU) is the realistic entry point, and an outsider reproduced one task for about 6 US dollars a run. It beats DINO-WM on PushT, loses on the simplest task and slightly on the 3D cube. Results depend strongly on the evaluation protocol, and lower prediction error does not mean better planning.

### Cited Findings
| Model | Size, compute | Success | Beats simple baselines? | Code |
|---|---|---|---|---|
| **LeWM** [body] ([2603.19312](https://arxiv.org/abs/2603.19312)) | ViT-Tiny encoder + ViT-S predictor, 224 px, batch 128, 10 epochs; "15M, single GPU, a few hours" | PushT 96.0 ± 2.8 (DINO-WM 92.0 ± 1.6, PLDM 78.0 ± 5.0; 50 trajectories, 3 seeds) | Also compared with goal-conditioned cloning and offline RL; those values are only in a figure I could not read | [MIT](https://github.com/lucas-maes/le-wm) [page] |
| **LeWM reproduction** [body] ([2608.10145](https://arxiv.org/abs/2608.10145)) | 18.0M parameters; 4 runs at about 6 US dollars, "a few hours" each; all evaluation on a laptop CPU with 8 GB | TwoRoom 94.0 % [83.8, 97.9] against 84.0 % for the authors' checkpoint; one seed, 50 episodes, p = 0.0625 | At the longer goal distance the two most accurate models end farther from the goal than random actions | In its repository (not opened) |
| **TC-LeWM** [body] ([2607.26924](https://arxiv.org/abs/2607.26924)) | LeWM + one changed line in the loss; GPU not found | LIBERO mean 83.8 (raw LeWM 63.6) | Above Diffusion Policy 72.4 and OpenVLA 76.5, below pi0.5 96.9; these three are quoted from other papers, not rerun | not found |
| **GOLeWM** [abstract] ([2611.41536](https://arxiv.org/abs/2611.41536)) | not found | Mean of 4 tasks 93.2; LeWM 79.8, Sub-JEPA 86.1, DINO-WM 84.8 | not found | [GitHub](https://github.com/JunkyByte/GOLeWM), licence not checked |
| **LeWM + inverse dynamics + state alignment** [abstract] ([2609.03565](https://arxiv.org/abs/2609.03565)) | not found | TwoRoom 100, PushT 98, Cube 87 | not found | not found |
| **AC-MTM** (no SIGReg) [abstract] ([2608.17542](https://arxiv.org/abs/2608.17542)) | As LeWM at test time | OGBench Visual Scene 80 ± 2 vs 58 ± 2 with SIGReg; equal on average on 4 standard tasks | not found | not found |
| **JEPA-WMs** (Meta) [abstract] ([2512.24497](https://arxiv.org/abs/2512.24497)) | not found | Outperforms DINO-WM and V-JEPA 2-AC in navigation and manipulation | not found | [GitHub](https://github.com/facebookresearch/jepa-wms), licence not checked |
| **V-JEPA 2-AC** [abstract] ([2506.09985](https://arxiv.org/abs/2506.09985)) | Encoder pretrained on over 1M hours of video, then under 62 hours of robot video: not trainable at home | Zero-shot pick and place on Franka arms in two labs; rates not checked | not found | not checked |

**Planning time**
- LeWM plans in under one second, up to 48 times faster than DINO-WM, because it uses about 200 times fewer tokens per image [body] — [LeWM](https://arxiv.org/abs/2603.19312)
- On a laptop CPU an evaluation of 50 episodes takes 15 to 60 minutes [body] — [2608.10145](https://arxiv.org/abs/2608.10145)

**What limits these models**
- The appendix and the repository of LeWM state different goal distances and step budgets; with the authors' own weights that gives 14.0 % or 84.0 % [body, independent] — [2608.10145](https://arxiv.org/abs/2608.10145)
- Over 15 checkpoints after the first epoch, one-step error and planning success correlate with r = -0.010 [abstract] — [2610.19375](https://arxiv.org/abs/2610.19375)
- On detours a graph planner on a frozen model reaches 85.0 % where existing planners reach 8.0 %, with about 1,400 times fewer model calls than sampling [abstract] — [Preplay, 2612.21260](https://arxiv.org/abs/2612.21260)
- DINOv2 features keep an advantage for joint speed and gripper rotation on the 3D cube (linear r 0.763 vs 0.095 for joint velocity) [body] — [LeWM](https://arxiv.org/abs/2603.19312)

**Data and checkpoints**
- LeWM offers data and checkpoints for PushT, Cube, TwoRoom and Reacher on Hugging Face, and baselines including DINO-WM and goal-conditioned cloning on Google Drive. It runs on `stable-worldmodel` and `stable-pretraining` [page] — [le-wm](https://github.com/lucas-maes/le-wm)
- Data sizes: TwoRoom 10,000 episodes of about 92 steps, PushT 20,000 expert episodes of about 196, Cube 10,000 of 200 [body] — [LeWM](https://arxiv.org/abs/2603.19312)

### Inferences
- **Time on an RTX 3060 12 GB [own estimate, wide]:** TwoRoom is about 31M images through a ViT-Tiny (780,000 clips x 4 frames x 10 epochs). Assuming 1,000-2,000 images a second in mixed precision, that is 4 to 9 hours plus predictor and data loading. PushT has about 4 times the frames: one to two days. Batch 128 should fit in 12 GB. Measure 200 steps first.
- **GTX 1660 6 GB:** evaluation and small policy heads yes; LeWM training at batch 128 probably only with a smaller picture. Gradient accumulation does not help SIGReg, because the statistic needs the samples together.
- Pick checkpoints by closed-loop success, never by prediction loss.

### Gaps
- LeWM's GPU model and exact hours, and success values outside PushT, are not in the passages read.
- Licences of the LeWM data and of the other repositories were not checked.
- Full PDFs could not be opened (section 7), so "not found" means "not in what I read".

## 3. When does JEPA pretraining beat random or DINO features in robot policies?

### Takeaway
The gains appear with little data, changed light, background or layout, and tasks where motion matters; they shrink to zero where the baseline is already good. The best-documented case uses the large pretrained V-JEPA 2 as an additional input, not a small JEPA trained from scratch. A clean comparison "small JEPA vs random vs DINO, same policy, LIBERO" was not found.

### Cited Findings
**V-JEPA 2 added to a vision-language-action model** [body] — [JEPA-VLA, 2602.11832](https://arxiv.org/abs/2602.11832)

| Test | Without | With V-JEPA 2 |
|---|---:|---:|
| LIBERO, a tenth of the data, mean | 61.65 | 69.05 |
| of which Long | 25.8 | 41.0 |
| of which Goal | 87.8 | 87.8 |
| LIBERO-plus (changed scenes), total | 18.9 | 25.6 |
| of which light / background | 26.3 / 10.1 | 38.0 / 23.9 |
| of which camera / noise | 0.1 / 4.1 | 0.4 / 4.1 |
| RoboTwin2.0, clean / randomised | 54.8 / 9.3 | 73.5 / 17.7 |
| Real arm, one task | 50.0 | 80.0 (60.0 with a fifth of the data, 22 trajectories) |

- Same place in the model, LIBERO-Long: nothing 25.8, DINOv2 26.0 and 31.2 (the table lists it twice, without a difference I could see), SigLIP 33.6, V-JEPA 2 41.0.
- MetaWorld mean: CLIP 75.5, VC-1 88.8, V-JEPA 2 90.4. Against a good robot-specific encoder the lead is small.
- Changed camera and image noise are not solved by it.

**Frozen, trained in the domain, against DINO and random** [body] — [Pokemon Red, 2612.24160](https://arxiv.org/abs/2612.24160)
- Held-out reward, 3 seeds: JEPA started from DINOv3 4.48 ± 0.15; JEPA from scratch 1.63 ± 0.37; frozen DINOv3 0.81 ± 0.36; random 0.42 ± 0.04; JEPA fine-tuned with the policy 0.21; DreamerV3 4.19 ± 0.80.
- Pretraining took about 32 GPU-hours on RTX 5090 cards. Caution: a game, not a robot, and the JEPA also reads the game's memory; whether the DINOv3 and random rows do too was not clear to me.

**Other results**
- Frozen V-JEPA 2.1 features beat discriminative, reconstructive and video-understanding features under the same framework and budget, above all under distribution shift; 0.6B trainable parameters [abstract] — [V-JEPA Policy, 2609.37250](https://arxiv.org/abs/2609.37250)
- JEPA models including DINO-WM lose robustness with changed backgrounds and distractors; a bisimulation term helps on PointMaze and PushT [abstract] — [JEPA-Bisim, 2602.18639](https://arxiv.org/abs/2602.18639)
- ACT-JEPA (predicting actions and latent observations together) claims up to 10 % higher task success [abstract] — [2501.14622](https://arxiv.org/abs/2501.14622)
- LeJEPA trained only on the target data beats a frozen I-JEPA ViT-H on Galaxy10 (77.29 vs 62.93) but loses on natural images such as CIFAR-100 (70.44 vs 86.93) [body]: in-domain pretraining pays where pictures are unlike the internet's — [LeJEPA](https://arxiv.org/abs/2511.08544)

**Public data instead of own teleoperation**
- LIBERO in LeRobot format: `lerobot/libero`, 1.9 GB, 1,693 episodes, 273,465 frames, 40 tasks; ready commands for training and evaluation; the simulator needs Linux. No licence is stated on that page [page] — [LeRobot docs](https://huggingface.co/docs/lerobot/en/libero)
- `lerobot/pusht`: Apache 2.0 according to a mirror's page; episode count not given there [page] — [LanceDB mirror](https://docs.lancedb.com/datasets/lerobot-pusht)
- LIBERO-plus and RoboTwin2.0 add controlled changes of light, background, camera and clutter [body] — [JEPA-VLA](https://arxiv.org/abs/2602.11832)

### Inferences
- Conditions for a visible gain: baseline at 25-70 %, 5-50 demonstrations per task, test scenes that differ from training in light, background or layout.
- V-JEPA 2 ViT-L (304M parameters, 1.2 GB) can be run once over 273,465 frames and its features stored; the policy then trains on stored features. This is what `jepa_vla.py` already does, so an RTX 3060 suffices. At 0.13 MB a step (`--pool 2`) that is about 36 GB per camera [own estimate].

### Gaps
- No frozen random-encoder or DINOv2 row on LIBERO with a small from-scratch JEPA was found in the passages read. That is exactly the comparison this project could add.
- LIBERO's own licence was not verified.

## 4. JEPA for text, dialogue and agents

### Takeaway
Latent prediction works for agents where an action has a fairly determined visible result (screens, enterprise forms), and there it beats "nothing changes" clearly. For free text the evidence points the other way: many valid continuations average out to a meaningless centre. For loop detection, combining the call structure with cosine similarity is the best-supported method; no paper was found where a JEPA beats that.

### Cited Findings
**Screens: a real gain over persistence** [body] — [LGWM, 2610.11942](https://arxiv.org/abs/2610.11942)
- Predicted against true next screen: cosine 0.618; reusing the current screen: 0.230. Ten steps ahead: 0.562 vs 0.455.
- Right next screen among about 100: 68.3 %, against 44.6 % for the nearest training transition.
- Detecting a wrong transition (222 pairs with identical end screens): AUC 0.987 at 17.1 ms and 1.09 GB of memory. A classifier without the prediction reaches 0.833, Qwen3-VL-8B 0.907 at 1,098 ms.
- It cannot tell harmful from harmless surprises by distance alone (0.513); a linear head on the direction reaches 0.953.
- Cost: 1.85M transitions, batch 512, four A100-80GB, encoder started from DINOv2. Not a home project; running it would be.

**Other agents**
- GUI-JEPA is 2.8-4.0 times faster than a fine-tuned 7B model and reaches 86-92 % of its accuracy with 6 % of the parameters. But a randomly initialised predictor does as well as one pretrained on screen dynamics: the same finding as ours [abstract] — [2610.36877](https://arxiv.org/abs/2610.36877)
- ERP-JEPA picks the right action on unseen document types in 68.9 % of cases; the same network predicting values gets 1.6 %, a fine-tuned 2B language model 1.0 %. It comes with 218,509 recorded transitions [abstract] — [2612.38630](https://arxiv.org/abs/2612.38630)
- Language-Reasoning JEPA, trained from scratch, solves all problems of a synthetic deduction task, including longer ones than trained; language models trained on the same solutions rarely do [abstract] — [2612.35332](https://arxiv.org/abs/2612.35332)
- A linear probe on a coding agent's hidden states tells whether the code passes its tests with AUC up to 0.83, and predicts above chance up to about 25 steps ahead [abstract] — [2607.05188](https://arxiv.org/abs/2607.05188)

**Text: why plain latent prediction fails** [body] — [The JEPA Paradox in Language, 2607.23531](https://arxiv.org/abs/2607.23531)
- With squared error the best prediction is the average of all valid continuations. For masked text that average represents none of them; a text JEPA collapsed to chance-level classification and zero retrieval, consistently over five data seeds.
- Limits: masked words with 100,000 sentences, not whole messages from a frozen encoder. The authors do not rule out predictive learning for language and point to contrastive, mixture-based or sentence-level targets.

**Loops and redundancy** [body] — [Unsupervised Cycle Detection, 2511.10650](https://arxiv.org/abs/2511.10650)

| Method (1,575 runs, 57 bad loops) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Cosine above 0.85 alone | 0.16 | 0.91 | 0.28 |
| Repeated call pattern alone | 0.30 | 0.88 | 0.45 |
| Pattern first, then cosine above 0.83 | 0.62 | 0.86 | **0.72** |

- One application, thresholds chosen on the same data. Cosine fails on number tables, which look alike although the content differs.
- Cheap monitors trained only on healthy runs are studied on 2,823 episodes including small local models; results not read [abstract] — [2608.02464](https://arxiv.org/abs/2608.02464)
- A benchmark for redundant steps exists (RedundancyBench); numbers not read [abstract] — [2605.29893](https://arxiv.org/abs/2605.29893)

**Latent communication between agents** [body] — [LatentCommBench, 2612.03355](https://arxiv.org/abs/2612.03355)
- None of seven methods beats a single model or text. The best learned one scores 69.45 against 81.27 for text, with about 12,700 times the bytes.
- With private evidence: best latent method 31.71 F1, text 40.40, one model with everything 42.10.
- For every method but one, exchanging the message for another question's message changed no more than random noise. Tested with Qwen3 1.7B and 4B, not with a 35B model. CIPHER, the relative of our patch 17, is cited but not among the seven tested.

### Inferences
**For `pool talk`:**
- The threshold 0.9 on cosine alone will probably either miss loops or give false alarms; the paper's 0.83-0.85 belong to other encoders and must not be copied. Add a structural condition (the same speaker repeats its role, no new names, numbers or code since the last two messages), then calibrate on own talks.
- The predictor (ridge regression on 4 vectors, tried from 5 talks and 20 messages) already compares itself with four simple guesses on held-out talks. That is the right test. Expect it to stay silent: next messages are the ambiguous case. A fairer target is retrieval: does the guess rank the true next message above messages from other talks?
- `pool talk --check` already tests with a wrong message. That is the control LatentCommBench demands; keep it, and add "message set to zero".

**For tool-using agents:** predicting the result of a command (exit code, changed files, test outcome) has a determined target, unlike prose. This is the more promising agent use, but I found no paper on terminal or coding agents that does it with a JEPA and a cosine baseline.

### Gaps
- Nothing found on predicting the next chat message's embedding with a baseline comparison.
- No evidence at all that a latent predictor improves the answers of two talking models.

## 5. JEPA on time series, telemetry and logs

### Takeaway
No dependable benefit. The broadest study finds gains and losses of similar size depending on the network, and nothing was found on predicting server or GPU load. For this engine a simple rule or linear model should come first.

### Cited Findings
- Nine networks, eleven data sets, three seeds, equal total epochs: STGCN gains up to 8.26 % (MAE), STTN 12.31 % on one set; iTransformer loses on four of five, ASTGCN up to 10.36 %, Autoformer 15.54 % on Weather. The spread exceeds 25 points [body] — [2609.31680](https://arxiv.org/abs/2609.31680)
- The authors' advice: check it on your own network, do not assume a gain. Purely linear forecasters were left out, so there is no comparison with the simplest strong baseline [body] — [2609.31680](https://arxiv.org/abs/2609.31680)
- That study used SIGReg with an effective batch size of 8 and 64 slices [body], far below LeJEPA's advice of 128 and 1,024 — [2609.31680](https://arxiv.org/abs/2609.31680), [LeJEPA](https://arxiv.org/abs/2511.08544)
- Positive claims exist for rare events with few labels: HEPA (turbine failures, arrhythmias) and SC-JEPA (anomaly prediction, which also reports that plain self-distillation is unstable on time series) [abstract, no numbers read] — [HEPA, 2605.11130](https://arxiv.org/abs/2605.11130), [SC-JEPA, 2602.04643](https://arxiv.org/abs/2602.04643)
- DES-JEPA targets event sequences such as operational logs [abstract, no numbers read] — [2610.38445](https://arxiv.org/abs/2610.38445)

### Inferences
- The study's negative cases may partly come from its small batch; it does not settle the question.
- One home server has few users, few events and no labels. Predicting the next request or load is a case for "same as last time" or a table by hour, not for a JEPA.

### Gaps
- No paper found on CPU, GPU, memory or LLM-server load with a JEPA.

## 6. Which experiment has a realistic chance here?

### Takeaway
Best chance: LIBERO with few demonstrations and changed scenes, comparing stored V-JEPA 2 features with DINOv2, a random encoder and no extra encoder. It uses the code that exists, needs no own robot data, and tests the conditions where gains were published. Training a small world model (TC-LeWM) is the second step.

### Cited Findings
- Published gains to aim at: LIBERO-Long at a tenth of the data 25.8 to 41.0; changed background 10.1 to 23.9 [body] — [JEPA-VLA](https://arxiv.org/abs/2602.11832)
- LIBERO-Goal, small model from scratch: raw LeWM 53.4 ± 5.3, TC-LeWM 88.4 ± 7.5 [body] — [TC-LeWM](https://arxiv.org/abs/2607.26924)
- Evaluation of released LeWM checkpoints is possible on a laptop CPU [body] — [2608.10145](https://arxiv.org/abs/2608.10145)

### Inferences
All durations and odds are my own estimates.

| # | Experiment | Hardware | Computing time | Chance of a visible gain |
|---|---|---|---|---|
| 0 | Run the released LeWM PushT checkpoint against random actions and goal-conditioned cloning, 50 episodes | CPU | hours | Not a gain, but proves the tool chain |
| 1 | **Stored features on LIBERO:** V-JEPA 2 ViT-L, DINOv2, random ViT of the same size, no pictures; same policy head; 5, 10, 50 demonstrations; test normal and with changed light and background | RTX 3060 (GTX 1660 perhaps for the features) | 2-4 days | Good against random; moderate against DINOv2 |
| 2 | **TC-LeWM against raw LeWM** and the winners of 1, on LIBERO-Goal | RTX 3060 | 1-2 days a seed | Moderate; the published gap (35 points) is far above seed noise |
| 3 | Repair the toy: textured random backgrounds, distractors, two renderings of one scene as views, action-conditioned next-state loss, SIGReg on one vector at batch 128 or more, 200-500 demonstrations | CPU or GTX 1660 | a day | Good against random, but proves little beyond the toy |
| 4 | `pool talk`: cosine, structure, both, and the predictor on 50 or more saved talks labelled by hand | CPU | minutes; labelling is the work | Good for structure + cosine; low for the predictor |

**Fit to the two PCs** (`AGENTS.md`, [repo]): the RTX 3060 belongs to the gaming PC and games come first, so runs of days need checkpoints and must stop at once when somebody plays. The main PC has 16 GB of RAM and about 60 GB free on the SSD: stored features of all of LIBERO (about 36 GB per camera) barely fit, so start with one suite and one camera (about 9 GB).

**Rules for a fair test**
1. First find a setting where the random encoder scores 20-60 %. If it scores above 90 %, make the task harder before training anything.
2. Always include a random encoder, DINOv2 and "no pictures".
3. Three seeds, at least 200 test episodes per cell, the same episodes for all.
4. Write the goal distance, step budget and stop rule down before the run.
5. Stop rule for 1: if V-JEPA 2 leads DINOv2 by less than 5 points at 5 and 10 demonstrations and in changed scenes, JEPA is not worth more work here.

**Relevance for bun-engine:** none of these makes Qwen4 or Muse faster. The robot track is a side project; the only direct use in the engine is a better loop detector in `pool talk`, and that needs no JEPA.

### Gaps
- Speed of V-JEPA 2 on an RTX 3060 or GTX 1660 is not known; `jepa_vla.py inspect` measures it.
- `jepa_vla.py` has no closed-loop test for foreign data and LeRobot data must be converted first [repo]. That is programming work not included in the times above.

## 7. Limits of this research

### Takeaway
Eleven papers were read in the body, the rest only as abstracts. No PDF was read from start to end.

### Cited Findings
- Read in the body, in passages: 2603.19312, 2608.10145, 2607.26924, 2602.11832, 2612.24160, 2511.08544, 2609.31680, 2607.23531, 2610.11942, 2511.10650, 2612.03355 — through a paper index, linked above.

### Inferences
- Success rates marked [abstract] should be checked before they go into a README as facts.

### Gaps
- The scraping service ran out of credits, and direct fetches of the arXiv PDFs for 2603.19312, 2607.26924, 2609.31680, 2608.10145 and 2602.11832 were refused because a permission request had not been answered. The paper index delivered passages instead.
- About 20 web calls returned content, slightly above the limit of 18; about ten more were refused.
