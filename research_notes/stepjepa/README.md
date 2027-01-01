# StepJEPA against Chain-of-Thought (issue #4)

[StepJEPA](https://arxiv.org/abs/2611.40377) replaces the written reasoning steps with predicted latent vectors. [`stepjepa.py`](stepjepa.py) is
written from the paper (version 3) and compares it with three controls on one causal LM: the same without the JEPA loss, Chain-of-Thought and
direct answering. No code of the authors or of others is used.

**State:** the parts work ([test](../../tests/checks/stepjepa_check.py): masks, cached inference equals the training pass, losses fall).
In short runs with three seeds StepJEPA did not get ahead of answering directly ([numbers](#three-seeds)). **Those runs had a fault of ours;** without it,
and from a model that can already reason in writing, it does much better in a single try ([numbers](#29-december-a-fault-found)). The comparison with three seeds is still to be run: a try on 1 January 2027 got
one seed to 2,400 of 6,000 steps, with StepJEPA level with direct answering ([results](results-2027-01-01.md)).

```bash
# tiny model from scratch, CPU; needs torch and transformers. 3,000 steps on one core: about 25 minutes for StepJEPA (and its control), 3 for Chain-of-Thought
bin/bun-engine rusting tune --jepa            # the comparison with three seeds; also the last step of a whole "rusting tune". Goes on after a stop
python3 research_notes/stepjepa/stepjepa.py compare --seeds 0,1,2 --jobs 6 --out runs/stepjepa_chain.json      # the same by hand, 6 cores
python3 research_notes/stepjepa/stepjepa.py compare --task pronto --steps 6000 --seeds 0,1,2 --out runs/stepjepa_pronto.json
# a pretrained model with LoRA (needs peft and a GPU); never run
python3 research_notes/stepjepa/stepjepa.py compare --backbone openbmb/MiniCPM5-1B --lr 8e-4 --head-lr 0.5 --cot-weight 1
```

The table at the end has the accuracy for each number of steps (`*`: deeper than in training), the forward passes, the time and the training time.

## 29 December: a fault found

**The latent vectors entered the model 25 times as strong as its words** (0.5 against 0.02) and drowned the words and the roles beside them. After 500 training steps not even a *true* step could be
read from its vectors (9-12 %, guessing); with vectors as strong as words, 100 %. `chain`, **one seed**, accuracy in %, 200 test problems per number:

| StepJEPA | 1 | 2 | 3 | 4* | 5* |
|---|---:|---:|---:|---:|---:|
| as before (mean of 3 seeds, 3,000 steps) | 32 | 26 | 29 | 20 | 16 |
| repaired, 4 vectors, slower JEPA weight, written steps learned beside it (6,000 steps) | 77 | 38 | 28 | 23 | 10 |
| the same, 3,000 steps, from a model that **already reasons in writing**, half of the answers read from true steps | **100** | **80** | **42** | 13 | 16 |

- **Why the start matters:** from nothing, the tiny model hardly learned the arithmetic itself while it learned everything else (26-38 % right in writing too). Alone it learns it in 1,500 steps (97-100 %).
- **Not finished learning:** steps 2 and 3 still got better when the last run ended. Chain-of-Thought was not run again with these settings; before, it had 100 / 90 / 99 %.
- **Deeper than trained** nothing has improved.
- **A single seed proves little,** and several things changed at once. `rusting tune --jepa` runs the comparison: three seeds, all four methods, 6,000 steps. It was started here and stopped after 1,500.

New defaults: `--loud 1 --k 4 --jepa-ramp 3000 --cot-weight 1 --gold 0.5 --written 1500 --steps 6000`. The first runs were `--loud 25 --k 2 --jepa-ramp 0.2 --cot-weight 0 --gold 0 --written 0 --steps 3000`.
The training now also says which part works: reading a step, predicting the next one, answering.

## First run

26 December 2026: the tiny model (0.7 million parameters), **one seed, 3,000 steps**, 200 test problems for each number of steps
(`*`: deeper than in training). Accuracy in %:

| Task | Method | 1 | 2 | 3 | 4* | 5* |
|---|---|---:|---:|---:|---:|---:|
| chain | StepJEPA | 32 | 24 | 28 | 16 | 13 |
| chain | StepJEPA without the JEPA loss (`nojepa`) | 21 | 22 | 18 | 14 | 10 |
| chain | Chain-of-Thought | 100 | 74 | 100 | 15 | 14 |
| chain | direct | 31 | 30 | 30 | 22 | 18 |
| pronto | StepJEPA | 50 | 47 | 60 | 50 | 47 |
| pronto | Chain-of-Thought | 51 | 46 | 57 | 52 | 48 |

- **chain:** StepJEPA stops after the right number of steps at the trained depths, but its latent steps mostly decode to wrong digits.
- **The control:** without the JEPA loss it is worse at the trained depths (18-22 against 24-32 %), so the loss seems to help, but not enough to beat
  answering directly. The control was run later the same day, in a second run of all four methods that gave the other three rows again, digit for digit.
- **pronto** (true or false, so 50 is guessing): neither method learned it, so it says nothing about either.
- **Not finished:** on pronto the control and direct answering. With one seed, a few points of difference mean nothing.

## Three seeds

27 December 2026: `chain` again with seeds 1 and 2, everything else as in the first run (3,000 steps, one CPU core). Accuracy in %, mean of the three
seeds, 600 test problems per number (about 4 points either way by chance alone):

| Method | 1 | 2 | 3 | 4* | 5* |
|---|---:|---:|---:|---:|---:|
| StepJEPA | 32 | 26 | 29 | 20 | 16 |
| without the JEPA loss (`nojepa`) | 26 | 22 | 21 | 16 | 14 |
| Chain-of-Thought | 100 | 90 | 99 | 12 | 13 |
| direct | 32 | 28 | 30 | 22 | 18 |

- **StepJEPA is as good as answering directly** at every number of steps, and Chain-of-Thought is far ahead of both where it was trained.
- **The JEPA loss** helped in two of three seeds (mean of 1 to 3 steps: 28 / 30 / 29 % with it, 20 / 29 / 19 % without). It lifts the method to the level of direct answering, not above.
- **Cost:** 20 minutes of training against 2 for Chain-of-Thought and direct answering.
- **By the plan's own rule** ("only if StepJEPA comes close to Chain-of-Thought at the trained depths") this does not justify going on to Muse. Open steps: [#70](https://github.com/BenediktChlopik/bun-engine/issues/70).
  A fault of the prototype cannot be excluded without the authors' code.

## Against the paper

(The first runs; what differs since then is [above](#29-december-a-fault-found).)

- **As in the paper:** one model in four roles told apart by role embeddings; 2 attention-pooled latent vectors per step with a LayerNorm without
  weights; block-causal predictor with 2 draft passes; halting head; step decoder on true and predicted latents; answer from predicted latents
  only; 2 self-rollouts, with the losses on the teacher-forced pass and on the last rollout; loss weights 1; SIGReg with 256 directions and 17 points; all latent steps at one rotary position, jitter up to 16.
- **Smaller or simpler here:** a 4-layer Llama of width 128; two small tasks of its own (a chain of operations mod 10, and a ProntoQA-like
  chain of "every A is a B"); batch 32 instead of 128; no dropout in the backbone; the JEPA weight rises over the first 20 % of the steps
  (paper: 3,000 steps); no mixing of true latents into the answer pass and no scheduled sampling.

So a result with the tiny model says how the method behaves on these toy tasks. It does not reproduce the paper's numbers.

## What others report (read, not checked)

- **Paper:** on GSM8K with a 1B model, StepJEPA reaches 46.7 % and Chain-of-Thought 62.0 % (table 2). It is ahead on some tasks with more steps
  than in training (iGSM with 8 steps: 80.5 % against 55.5 %) and on ProntoQA with a 19M model (98.6 % against 49.3 %). Training the 1B model on
  GSM8K took about 83 GPU-hours, Chain-of-Thought about 0.9 (table 17).
- **The [demo](https://huggingface.co/spaces/banyohavlusu23/MiniCPM5-1B-StepJEPA-Demo)** replays recorded traces. In 5 of its 6, StepJEPA takes
  longer than Chain-of-Thought, although it needs 3.7 to 7.4 times fewer forward passes. Its answer at depth 10 is wrong.
- **The [model behind the demo](https://huggingface.co/banyohavlusu23/MiniCPM5-1B-StepJEPA)** (its card calls it an independent implementation;
  4 latent vectors, LoRA rank 32): 15 % on 100 GSM8K problems against 46 % for Chain-of-Thought. On a synthetic depth task it falls from 91 % at
  2 steps to 7 % at 12, while Chain-of-Thought stays at 97 to 100 %.
