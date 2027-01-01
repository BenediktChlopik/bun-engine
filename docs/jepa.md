# JEPA: what it can bring here and what is built

JEPA predicts a meaning as a row of numbers instead of the next word or pixel. It brings no tok/s here. Built: [`pool talk`](pools.md#two-qwen4-talk-with-each-other), [`math`](extras.md), [the simulated arm](../research_notes/jepa_vla/README.md), [StepJEPA](../research_notes/stepjepa/README.md).

The papers on shared representations are in [#114](https://github.com/BenediktChlopik/bun-engine/issues/114).

## Still open

The steps are in two issues. Everyday use of Qwen4 needs none of them.

- [Robots, and two models that talk in vectors (#71)](https://github.com/BenediktChlopik/bun-engine/issues/71): the real V-JEPA 2 weights, data of a real arm, `pool talk` on the PC.
- [StepJEPA against chain-of-thought (#70)](https://github.com/BenediktChlopik/bun-engine/issues/70): the repaired prototype with three seeds.

## What JEPA can bring here and what not (researched on 29 December 2026)

The whole report (in German): [JEPA hilft hier beim Sehen, nicht beim Tempo](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/JEPA%20Nutzen%20f%C3%BCr%20bun%20engine.md), sources in the [notes](https://github.com/BenediktChlopik/bun-engine/tree/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/JEPA%20Nutzen%20f%C3%BCr%20bun%20engine). StepJEPA was left out. **None of it is measured on our cards.**

**What holds us back, by weight:**

1. **The wrong bottleneck:** our time goes into long prompts and experts, not into seeing. We found no way to more tok/s.
2. **No bridge to Qwen4:** [V-JEPA-LM](https://arxiv.org/abs/2611.17831) trained the whole language model along for it, 229 to 648 hours on an H100.
3. **No room:** beside Qwen4 with 256K only about 60 MB are left on 6 GB (simulated). Every JEPA on the card pushes experts off it.
4. **Free text is hard to predict** ([JEPA Paradox](https://arxiv.org/abs/2607.23531)), see [`pool talk`](pools.md#two-qwen4-talk-with-each-other).
5. **No robot data.** And our own test could show nothing: with 1,000 demonstrations both encoders reached 100 %, with 100 only 12 and 14 %.

Weights and programs are **not** missing any more: [jepa.cpp](https://github.com/aselimc/jepa.cpp) runs without Python. Its tricks are in our [prototype](../research_notes/jepa_vla/README.md#what-we-took-from-jepacpp) now.

**Worth a small test:** stored V-JEPA 2 features on the robot data set LIBERO, and an alarm for camera pictures ([#71](https://github.com/BenediktChlopik/bun-engine/issues/71)). **Leave it:** JEPA losses for Qwen4, VL-JEPA, screens and documents, server load, more of `pool talk`; no proven gain, or no weights.

**Solved better without JEPA:** [agents in circles](long-chats.md#agents-in-circles) (built now), [DFlash2](rusting-research.md#rusting-dflash) (in the tuner now), changes in a camera picture with a comparison of pixels, and reading ahead from the SSD ([open](speed.md#bottlenecks)).

## The core: embeddings & A2A

- **JEPA embeddings:** pretrained JEPA backbones (V-JEPA, I-JEPA) give latent representations of space and time (`z_vis`) instead of rebuilt pixels. They stand noise better, but are not aligned with language or with a motor space by themselves.
- **No raw coupling:** other embeddings (text `e_txt`, proprioception `q_t`, actions `e_act`) must not be hung onto `z_vis` uncalibrated: dimensions, norms, time axes and representation spaces differ.
- **A2A interfaces (alignment / adapter-to-action, and agent-to-agent):**
  - **Alignment / adapter-to-action:** projection MLPs + `LayerNorm` + cross-attention or fusion turn `z_vis` + `e_txt` + `q_t` into the action space of the policy head (ACT, diffusion, flow matching).
  - **Conditioning the predictor on actions:** feed `e_act` into the predictor through AdaLN, FiLM or cross-attention, to estimate future latent states.
  - **Agent-to-agent (A2A):** where a planner or VLM agent hands subgoals or action plans to a JEPA agent that carries them out, decouple the two through fixed contracts for embeddings and tokens (with a version, what is masked, and the time horizon).

## Target architecture (hybrid VLA)

1. **JEPA encoder (frozen, LoRA optional):** makes `z_vis` (a sequence of patches over time and space).
2. **Embedding bridge:** separate projectors for text (`e_txt`), state (`q_t`) and goal or plan tokens onto `d_model`, with `LayerNorm` before the fusion.
3. **A2A layer:**
   - *Inside the stack (adapter-to-action):* fuses `z_vis`, `e_txt`, `q_t` -> policy head (`ACT` / `Diffusion` / `Flow Matching`).
   - *Between agents (agent-to-agent):* hands task embeddings and rollout feedback between the planning agent and the controlling agent.
4. **Predictor (optional):** latent rollouts conditioned on actions, for planning and simulation.

## Critical checks and failure modes

- **Embedding drift, one norm dominating:** vectors that are not normalised override the attention -> enforce `LayerNorm` and separate learning rates.
- **Frozen encoder + injected tokens:** do not inject foreign embeddings into frozen JEPA attention blocks (out of distribution); rather at the output or in the predictor.
- **Latency and rate:** at 30 to 50 Hz use action chunking; keep A2A communication asynchronous, apart from the control loop.
- **Checking the contract in A2A:** validate shape, `dtype`, time stamp and horizon, and the frame of reference (camera or robot base) at every handoff.

<a id="ergänzung-eigene-vla-architektur-auf-jepa-basis"></a>
## Addition: a VLA architecture of our own on JEPA

**What is JEPA?** A self-supervised architecture (I-JEPA for pictures, V-JEPA for videos, among others) that does not rebuild single pixels
but predicts abstract latent representations of masked or future parts.

**Why for robots?** It filters out noise that does not matter (light, background, textures), looks at how things move in space and time instead
of at photorealistic generation, and needs less compute than world models that work on pixels.

**Where it stands in a robot's stack**

- **A pure VLA:** picture + language -> motor action directly (a policy).
- **A world model (such as JEPA with a predictor):** state + (optionally) action -> future latent state.
- **WAM, or a hybrid of our own:** JEPA as the visual backbone or world model, a policy on it, language optional.

**Building blocks** (pretraining a JEPA takes enormous compute, so couple pretrained weights)

1. **Encoder:** a frozen V-JEPA (or one adapted with LoRA) gives `z_vis`; the predictor is optional.
2. **Language:** JEPA understands none. Attach an external, frozen text encoder (SigLIP, CLIP or a small language model) -> `e_txt`.
   With one or two fixed tasks language can be left out at first.
3. **Fusion:** small projection MLPs + `LayerNorm` onto one dimension, then cross-attention or concatenated sequences; in the predictor
   `e_act` through AdaLN, FiLM or cross-attention.
4. **Action head:** MLP or ACT (fast, stable, good for a first setup such as desktop arms in the LeRobot ecosystem), or a diffusion policy or
   flow matching (better for movements with several possible paths).

**Stumbling blocks** (beside the checks above)

- Large ViT backbones can be too slow for 30 to 50 Hz: action chunking (infer once, carry out 10 to 50 steps) or a smaller encoder.
- A `d_model` mismatch between external embeddings and JEPA tokens.
- Learning rates that are too high on new projections unsettle the policy head.

**The MVP, more exactly**

1. Freeze a pretrained V-JEPA encoder.
2. Build a small two-layer MLP + `LayerNorm` for the text and state embeddings.
3. Fuse with `z_vis` and train an ACT or diffusion head on teleoperation data of our own (for instance 50 to 100 demonstrations per task).
4. Only when that runs steadily: a predictor for latent conditioning on actions, or LoRA fine-tuning.

## Papers behind JEPA (from a video, part 1 of 3)

The list is from the description of [„The AI That Can Learn Anything.“](https://www.youtube.com/watch?v=adL6_uu-MMY) (mesanu, 24 December 2026), taken over from [#107](https://github.com/BenediktChlopik/bun-engine/issues/107); the video itself was not watched for this page.
Of the five arXiv papers the abstracts were read on 1 January 2027; the first one was not read. Results are the authors' own, nothing was run.

| Paper | Core | For this repository |
|---|---|---|
| [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf), LeCun 2022 | The proposal behind JEPA: learn from the world, plan with a world model (position paper, **not read here**) | background for the robot part |
| [I-JEPA](https://arxiv.org/abs/2301.08243), Assran et al. 2023 | predicts the representations of target blocks from one context block, without hand-made picture changes; large targets matter | model for our small JEPA ([prototype](../research_notes/jepa_vla/README.md)) |
| [Masked Autoencoders](https://arxiv.org/abs/2111.06377), He et al. 2021 | hides 75 % of a picture and rebuilds the pixels | the counter-example: pixels instead of meaning |
| [VICReg](https://arxiv.org/abs/2105.04906), Bardes, Ponce, LeCun 2021 | prevents collapse with variance and covariance terms in the loss, without tricks in the architecture | a candidate against collapse, beside a teacher network and SIGReg |
| [Intuitive physics from natural videos](https://arxiv.org/abs/2502.11831), Garrido et al. 2025 | video models that predict in representation space notice impossible events; pixel models and multimodal LLMs were closer to chance | supports the idea of an alarm for camera pictures |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985), Assran et al. 2025 | over 1 million hours of video; with under 62 hours of robot video a world model that picks and places | the weights that the robot test wants |

Parts 2 (predicting the future for a robot) and 3 of the video are to be added once they are out; part 3 announces a newer result without naming the paper.

<a id="papers-gemeinsame-repräsentationen-platonic-representation-hypothesis"></a>
## References (YouTube, English)

- [SO-101 Robot Arm: Testing 3 VLA Models and a World Model](https://www.youtube.com/watch?v=EqwGQjCfWFw)
- [How This Robot Thinks While It Moves](https://www.youtube.com/watch?v=sgh0_q-xCoQ) (`@jbhuang0604`)
- [WAMs and VLAs for Robot Learning | Cosmos Labs](https://www.youtube.com/watch?v=LagVL0KyGgo) (`@NVIDIADeveloper`)
- [Inside the World's Smartest Robot Brain [VLA]](https://www.youtube.com/watch?v=2mrGMMmrVNE) (`@WelchLabs`)

<a id="stepjepa"></a>
## StepJEPA: thinking in vectors

**Question:** does StepJEPA (latent step-by-step reasoning with a JEPA transition loss, arXiv 2611.40377) beat chain-of-thought (CoT) on a dense 30B model?
Feasibility and effect only, no engine integration.

**So far:** a prototype on a small model of our own, with its own toy tasks. With [three seeds](../research_notes/stepjepa/README.md#three-seeds) StepJEPA
did no better than answering directly (28-30 % right at the trained depths), and chain-of-thought is far ahead (90-100 %). **These runs had a fault of ours;** repaired, one seed
reaches 100 / 80 / 42 % with 1 / 2 / 3 steps ([numbers](../research_notes/stepjepa/README.md#29-december-a-fault-found)). The JEPA loss helped in two of three seeds. No sign of an advantage. The paper's results come from models of 19M to 164M parameters.

Open steps: [#70](https://github.com/BenediktChlopik/bun-engine/issues/70).

**Risks:** the effect may vanish or reverse at 30B; without the authors' code, a fault of the prototype cannot be told apart from a fault of the idea;
Muse Q4_K is not checked on this kind of task.
