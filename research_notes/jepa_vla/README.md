# A frozen V-JEPA 2 with text, joint state and a policy (item 0 of the plan)

[`jepa_vla.py`](jepa_vla.py) puts small adapters and a policy head on a frozen [V-JEPA 2](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)
encoder. [`a2a.py`](a2a.py) is the contract between a planner and the agent that moves the robot, [`planner.py`](planner.py) lets a language model
on a bun-engine server be that planner. It is a prototype in PyTorch beside the engines: Strata, RustingStrata and llama.cpp are not changed.

**State:** all four steps of the plan are built and work on a made-up arm in simulation ([numbers](#first-run)). **Never tried:** the real V-JEPA 2
weights, SigLIP or CLIP with real weights, a real robot or its demonstrations, a real language model as planner, a GPU.

```bash
# needs numpy, torch and transformers. Everything on the made-up arm: about 75 minutes on two CPU cores; goes on where it stopped
python3 research_notes/jepa_vla/jepa_vla.py all
python3 research_notes/jepa_vla/jepa_vla.py plan              # after "all" or "predictor": the arm goes to what a picture shows
python3 tests/checks/jepa_vla_check.py                        # about a minute; without torch only the contract and the planner
```

## The steps, one at a time

| Command (`jepa_vla.py ...`) | What it does |
|---|---|
| `pretrain` | a tiny V-JEPA 2 (0.8 million parameters) from scratch on videos of the made-up arm, to try everything without a download |
| `inspect` | freezes the encoder; logs shape, norms and time of `z_vis`, and how loud each input is before and after its adapter |
| `train [--head act\|flow]` | adapters and policy head on demonstrations, then a closed-loop test on new scenes |
| `agents` | planner and control loop in two threads, 30 Hz, over the A2A contract |
| `agents --order "..."` | a language model picks the task for a free order |
| `predictor`, `lora` | rollouts of `z_vis` for given actions; a small change to the encoder. Both refuse to start before a policy reaches 70 % (`--force`) |
| `plan` | after `predictor`: brings the arm to what a picture shows, without a policy and without demonstrations, by searching for actions in the predictor |

Two options for a small card and a small disk: `--half auto|on|off` (encoder in half precision) and `--store half|q8` (`z_vis` on the disk). [Where they come from](#what-we-took-from-jepacpp).

### With the real encoder and own demonstrations

One `.npz` per episode: `frames` (T, H, W, 3) uint8, `q` (T, joints), `action` (T, action dim), `text` (a string).

```bash
python3 research_notes/jepa_vla/jepa_vla.py inspect --encoder facebook/vjepa2-vitl-fpc64-256 --data DEMOS
python3 research_notes/jepa_vla/jepa_vla.py train --encoder facebook/vjepa2-vitl-fpc64-256 --pool 2 --text google/siglip-base-patch16-224 --data DEMOS
```

- The encoder alone has 304 million parameters: 1.2 GB on the card. It should fit a GTX 1660; its speed there is unknown, and `inspect` measures it.
- `z_vis` of every step is kept on the disk during training: 0.5 MB per step, 0.13 MB with `--pool 2`, and 47 % less with `--store q8`.
- There is no closed-loop test for own data, only the error on a tenth of the episodes. So `lora` needs `--force`, `agents` and `predictor` run on the
  made-up arm only. LeRobot data sets have to be converted first.
- `contract()` holds the made-up arm's units, frame, time step and limits. A real robot needs its own, and its own emergency stop: nothing here is a safety system.

## Agent to agent

The planner sends a `Task`: embedding with mask, horizon, confidence, fallback action, and what they mean (embedding space, action unit, frame of
reference, time step, time stamp, version). The executor checks all of it and answers `accepted`, `rejected` (with every reason), `finished` or `fallback`.

- **Equal shape is not equal meaning:** the embedding space is a fingerprint of the text encoder. Another encoder of the same width is refused.
- **The control loop never waits.** The newest message wins; without a usable task the arm carries out the fallback action (made-up arm: stay).
- **No pickle:** a JSON header and raw arrays, so reading a message runs no code.

### Qwen4 as the planner

```bash
bin/bun-engine start rusting                                  # Qwen4 on RustingStrata, port 8080
python3 research_notes/jepa_vla/jepa_vla.py agents --order "bring the arm to what has the colour of grass"
```

The model may only pick one of the known tasks or "none"; its answer is bound to a JSON schema and checked again. It never gives motor commands, and
its confidence is its own word, not a measured probability. RustingStrata 1.9.1 documents the fields used (`response_format`, `reasoning_effort`). Tried only
with a stand-in server that waits 3 s: the loop made 91 ticks meanwhile, then the arm touched the green block.

## First run

28 December 2026, two CPU cores, **one seed**. A two-joint arm seen from above (48 x 48 pixels), three coloured blocks, "touch the red block";
1000 demonstrations per colour, 5000 steps. Success: the tip is on the named block at the end, in 300 new scenes.

| Policy | Success | Wording never seen | Action error (always the mean action: 0.028) |
|---|---:|---:|---:|
| **ACT-like head** | **100 %** | 73 % | 0.012 |
| flow matching head | 99 % | 100 % | 0.015 |
| without text | 4 % | 4 % | 0.022 |
| without `z_vis` | 4 % | 4 % | 0.028 |
| without joint state | 88 % | 70 % | 0.014 |
| 100 demonstrations per colour | 12 % | 7 % | 0.042 |
| encoder never trained | 100 % | 87 % | 0.012 |
| encoder never trained, 100 demonstrations | 14 % | 11 % | 0.038 |

- **The JEPA training brought nothing here.** An untrained encoder of the same size does as well: the pictures are so simple that random features are enough.
  A second possible reason: it learned from masks of one recording, which [Balestriero and LeCun](https://arxiv.org/abs/2610.39302) call bad views. Two recordings of the same
  scene with different light and background would be good ones. Not tried.
  Whether V-JEPA 2 helps needs its real weights and real pictures.
- **100 demonstrations per task were far too few here:** the policy learned them by heart. The plan's 50-100 assume good features of a pretrained encoder.
- **Agents:** in 12 of 12 episodes the arm followed a change of the task halfway. 768 ticks, none too late for 30 Hz (median 1.3 ms, longest 14 ms).
  Looking after 1, 5 or 10 actions made no difference (100 % each).
- **Predictor:** 12 steps ahead its error is 0.16, against 0.28 for "nothing changes" and 0.27 when it is given wrong actions. It picks the action sequence that
  leads to a given picture out of 16 in 86 % (chance: 6 %).
- **LoRA:** no gain (error 0.0124 with and without). At 100 % there was nothing left to win.

## What we took from jepa.cpp

[jepa.cpp](https://github.com/aselimc/jepa.cpp) (MIT) runs JEPA models in C++ without PyTorch. We read its source on 29 December 2026 and wrote four of its ideas anew in
PyTorch; none of its code is copied. **We did not install or run it**, so its own figures are not checked here.

| Idea | Here | Checked |
|---|---|---|
| Cutting the picture into patches is a matrix product, not a convolution | always. PyTorch's convolution in half precision gave [invalid values on GTX 16 cards](https://github.com/pytorch/pytorch/issues/58123); this way there is none | the same numbers as the convolution, on the CPU. **Whether it cures a GTX 1660 is open** |
| A smaller number format has to prove itself against full precision | `--half auto`: on a card the encoder goes to half precision only if a few pictures give the same `z_vis`, by direction (cosine of the worst token at least 0.999) **and** by size. Else it stays in full precision and says so. A cosine alone does not notice when everything is ten times too large | with an encoder broken on purpose, by direction and by size |
| 8 bits in blocks of 32 numbers | `--store q8`, after taking out the vector that all tokens share, which would use up the 8 bits | error and size; **no policy trained on it yet** |
| Looking for actions with the predictor (cross-entropy method, first action carried out, then a new look) | `plan`, `World.search`: with momentum and the best actions of the step before as a start | works, but [weakly](#bringing-the-arm-to-a-picture): 6 of 20 scenes |

Also new, without a model: when the card's memory runs out, the encoder halves the batch instead of ending.

**Left out:** its cache between the predictor's steps (ours sees only the present, so there is nothing to keep), and sharing the context between candidates
(by its own measurement it changes the time by 0.2 %).

**What it could still bring:** its encoders as GGUF files next to the engines, without PyTorch on the server. That needs its program, so somebody has to try it first.

### Bringing the arm to a picture

The goal is only a picture of the arm on one of the blocks: no words, no demonstrations, no policy. The arm looks, searches for the 12 actions whose predicted
picture comes closest, carries out four, and looks again. 29 December 2026, two CPU cores, **one seed and 20 scenes**, encoder trained for 400 and predictor for 1000 steps
(both less than the defaults):

| How the actions are chosen | Reached | Distance of the tip to the goal: at the start | at the end |
|---|---:|---:|---:|
| **search** (6 rounds of 128 tries) | **6 of 20** | 0.60 | **0.31** |
| the best of 768 random tries, one round | 4 of 20 | 0.60 | 0.40 |
| random actions | 0 of 20 | 0.60 | 0.80 |

- **The predictor is good enough to steer by:** the arm halves the distance, where random actions lead away from the goal. Whether the rounds of the search beat one round is **not
  shown**: 6 against 4 of 20 can be chance.
- **It does not replace the policy,** which reached 100 % after 1000 demonstrations per colour. A plan took 1.2 s on the CPU, too slow for 30 Hz.
- Not tried: the full training steps, more seeds, a longer look ahead, a real encoder.

## What went wrong first, and why

1. **A LayerNorm alone does not calibrate `z_vis`.** 94 % of every token is one vector that all tokens share (`inspect`: "shared by all tokens"). The LayerNorm
   makes the inputs equally loud, but the content stays tiny. Now each channel is set to mean 0 and spread 1 before the adapter.
2. **Patches need a position.** V-JEPA 2 has relative positions only, so the head cannot tell where a patch is. The adapters add one.
3. **The queries need the task.** With queries that carry text and joint state the policy learned in 5000 steps; without, it was still at the start by then.
4. **SIGReg as we added it did harm.** It removed the shared vector, but the policy fell to 14 %. It is out again. That was not [LeJEPA](https://arxiv.org/abs/2511.08544)'s
   recipe: we applied it to every patch, with 32 examples a step and a teacher; the paper applies it to each view's embedding, from 128 examples, without a teacher.

These four are from single tries on the made-up arm. Check 1 and 2 with `inspect` before believing them for the real encoder.

## Simpler than the originals

- **ACT:** no variational part. **V-JEPA 2:** the original's masking, loss and slowly following teacher, but a tiny network, four frames and no real video.
- **Text:** `words` gives every word a fixed random vector and knows no meanings, so a new wording is partly noise. SigLIP and CLIP can be loaded with `--text`.
- **Frozen means frozen:** nothing is fed into the encoder's layers; its weights are compared before and after training (test).
