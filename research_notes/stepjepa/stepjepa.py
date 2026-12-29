#!/usr/bin/env python3
"""StepJEPA (arXiv 2611.40377) against Chain-of-Thought, on one causal LM (issue #4; README.md next to this file)

  stepjepa.py compare [--task chain|pronto] [--steps N] [--seeds 0,1] [--out FILE.json]
      trains StepJEPA, StepJEPA without its JEPA loss, Chain-of-Thought and direct answering from the same start and on the same
      data, then tests each at the trained depths and at deeper ones: accuracy, forward passes, generated tokens, seconds
  --backbone tiny (default: a small Llama, from scratch, runs on a CPU) or a Llama-like model of Hugging Face, for example
      openbmb/MiniCPM5-1B (only LoRA layers and the latent parts are trained; needs a GPU)

Needs: torch transformers (and peft for --backbone MODEL). Written from the paper; no code of its authors or of others.
"""
import argparse
import inspect
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from torch import nn

ROLES = PROB, STEP, LAT, DRAFT, CANVAS, ANSWER = range(6)
START = "start ."  # s0, the neutral first step

# ---- tasks: {"prompt": str, "steps": [str], "answer": str}; words are separated by spaces

OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b}
KINDS = ("wumpus yumpus zumpus dumpus rompus numpus tumpus vumpus impus jompus lempus brimpus gorpus shumpus sterpus yompus grimpus "
         "lorpus zorpus kerpus borpus felpus mirpus").split()
NAMES = "rex sally max wren tom".split()


def chain_task(rng, depth):
    """a number goes through `depth` operations mod 10"""
    x = start = rng.randrange(10)
    ops, steps = [], []
    for _ in range(depth):
        op, n = rng.choice(list(OPS)), rng.randrange(1, 10)
        x = OPS[op](x, n) % 10
        ops.append("%s %d ." % (op, n))
        steps.append("x = %d ." % x)
    return {"prompt": "x = %d . %s what is x ?" % (start, " ".join(ops)), "steps": steps, "answer": str(x)}


def pronto_task(rng, depth):
    """ProntoQA-like: a chain of "every A is a B" among a second, unrelated chain, in any order; true or false"""
    kinds = rng.sample(KINDS, 2 * depth + 2)
    one, other, name = kinds[:depth + 1], kinds[depth + 1:], rng.choice(NAMES)
    rules = ["every %s is a %s ." % p for c in (one, other) for p in zip(c, c[1:])]
    rng.shuffle(rules)
    truth = rng.random() < 0.5
    goal = one[-1] if truth else other[-1]
    return {"prompt": "%s %s is a %s . is %s a %s ?" % (" ".join(rules), name, one[0], name, goal),
            "steps": ["%s is a %s ." % (name, k) for k in one[1:]], "answer": "true" if truth else "false"}


TASKS = {"chain": chain_task, "pronto": pronto_task}


# ---- text to numbers

class Words:
    """one number for each word of the tiny tasks"""
    pad, bos, eos = 0, 1, 2

    def __init__(self):
        words = "x = . what is ? every a true false start answer".split() + list(OPS) + KINDS + NAMES + [str(i) for i in range(10)]
        self.words = ["<pad>", "<bos>", "<eos>"] + list(dict.fromkeys(words))
        self.id = {w: i for i, w in enumerate(self.words)}

    def __len__(self):
        return len(self.words)

    def encode(self, text):
        return [self.id[w] for w in text.split()]

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)


class Hub:
    """a Hugging Face tokenizer, with the same few calls"""

    def __init__(self, tok):
        self.tok = tok
        self.bos = tok.bos_token_id
        self.eos = tok.eos_token_id
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids).strip()


def pad(rows, value):
    n = max(map(len, rows))
    return torch.tensor([r + [value] * (n - len(r)) for r in rows]), torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows], dtype=torch.bool)


def batch(tok, examples, device="cpu"):
    """tensors of examples that have the same number of steps"""
    depth = len(examples[0]["steps"])
    assert all(len(e["steps"]) == depth for e in examples), "a batch holds one depth"
    start = [] if tok.bos is None else [tok.bos]
    x, xm = pad([start + tok.encode(e["prompt"]) for e in examples], tok.pad)
    s, sm = pad([tok.encode(t) + [tok.eos] for e in examples for t in [START] + e["steps"]], tok.pad)
    y, ym = pad([tok.encode(e["answer"]) + [tok.eos] for e in examples], tok.pad)
    out = {"x": x, "xm": xm, "s": s.view(len(examples), depth + 1, -1), "sm": sm.view(len(examples), depth + 1, -1), "y": y, "ym": ym}
    return {k: v.to(device) for k, v in out.items()}


# ---- the backbone

def tiny_backbone(vocab, size=128, layers=4):
    import transformers
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(vocab_size=vocab, hidden_size=size, intermediate_size=2 * size, num_hidden_layers=layers,
                                                                  num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024, rope_theta=10000.0))


def hidden(lm, embeds, positions, mask=None, cache=None):
    """last hidden states; mask: (batch, queries, keys) of bools, None: causal"""
    if mask is not None:
        mask = torch.zeros(mask.shape, dtype=embeds.dtype, device=mask.device).masked_fill(~mask, torch.finfo(embeds.dtype).min)[:, None]
    kv = {}
    if cache is not None:  # Transformers has renamed this argument
        kv = {"cache" if "cache" in inspect.signature(lm.model.forward).parameters else "past_key_values": cache}
    return lm.model(inputs_embeds=embeds, position_ids=positions, attention_mask=mask, use_cache=cache is not None, **kv).last_hidden_state


def greedy(lm, ids, eos, most):
    """ids: (1, n). The tokens that follow, up to eos or `most`; one forward pass each"""
    import transformers
    cache, out, n = transformers.DynamicCache(), [], 0
    embed = lm.get_input_embeddings()
    step = ids
    while len(out) < most:
        h = hidden(lm, embed(step), torch.arange(n, n + step.shape[1], device=ids.device)[None], cache=cache)
        n += step.shape[1]
        token = int(lm.lm_head(h[:, -1]).argmax(-1))
        out.append(token)
        if token == eos:
            break
        step = torch.tensor([[token]], device=ids.device)
    return out


# ---- SIGReg: are random 1-D views of the latents standard normal? (Epps-Pulley)

def sigreg(z, directions=256, points=17):
    """z: (n, d)"""
    z = z.float()
    a = torch.randn(z.shape[1], directions, device=z.device, dtype=z.dtype)
    p = z @ (a / a.norm(dim=0, keepdim=True))
    t = torch.linspace(-4, 4, points, device=z.device, dtype=z.dtype)
    normal = torch.exp(-t * t / 2)
    pt = p[..., None] * t
    err = (torch.cos(pt).mean(0) - normal) ** 2 + torch.sin(pt).mean(0) ** 2
    return torch.trapezoid(err * normal, t, dim=-1).mean()


class StepJEPA(nn.Module):
    """one causal LM in four roles: encode a step, predict the next latent step, decode a latent step, answer"""

    def __init__(self, lm, k=2, passes=2, rollouts=2, jitter=16, drop=0.0, loud=1.0, gold=0.0):
        """loud: how strong a latent vector enters the model at the start, measured against its token embeddings. At 25, as this prototype had it
        at first, the roles and words beside it were drowned, and not even the true latent steps could be read"""
        super().__init__()
        self.lm, self.k, self.passes, self.rollouts, self.jitter, self.drop, self.gold = lm, k, passes, rollouts, jitter, drop, gold
        d = lm.config.hidden_size
        self.role = nn.Embedding(len(ROLES), d)
        self.query = nn.Parameter(torch.randn(k, d))
        token = lm.get_input_embeddings().weight.detach().float().pow(2).mean().sqrt().item()  # how strong the model's own words are
        self.first = nn.Parameter(torch.randn(k, d) * token)  # the draft slots before the first pass
        self.w_in = nn.Linear(d, d, bias=False)
        self.w_out = nn.Linear(d, d, bias=False)
        self.halt = nn.Linear(d, 1)
        nn.init.normal_(self.role.weight, std=token)
        nn.init.normal_(self.w_in.weight, std=d ** -0.5 * token * loud)  # a latent has mean 0 and spread 1
        nn.init.normal_(self.w_out.weight, std=d ** -0.5 * 0.5)

    def heads(self):
        return [p for n, p in self.named_parameters() if not n.startswith("lm.")]

    def embed(self, ids, role):
        return self.lm.get_input_embeddings()(ids) + self.role.weight[role]

    def latent(self, z, role=LAT):
        return self.w_in(z) + self.role.weight[role]

    def encode(self, s, sm):
        """E: s, sm (n, len) -> (n, k, d): k attention-pooling queries over each step's hidden states, then a LayerNorm without weights"""
        was = self.lm.training
        self.lm.eval()  # targets without dropout
        h = hidden(self.lm, self.embed(s, STEP), torch.arange(s.shape[1], device=s.device)[None].expand_as(s))
        self.lm.train(was)
        score = (self.query @ h.transpose(1, 2)) / math.sqrt(h.shape[-1])
        score = score.masked_fill(~sm[:, None], torch.finfo(h.dtype).min)
        z = score.softmax(-1) @ h
        return F.layer_norm(z, z.shape[-1:])

    def predict(self, x, xm, committed, jitter=None):
        """P: committed (batch, T, k, d) = latent steps 0..T-1 -> predicted steps 1..T (batch, T, k, d) and halting logits (batch, T).
        All T steps at once: the draft of step t sees the prompt, the committed steps before t and itself"""
        b, t, k, d = committed.shape
        n = x.shape[1]
        length = xm.sum(1)
        jitter = torch.zeros_like(length) if jitter is None else jitter
        kind = torch.cat([torch.zeros(n), torch.ones(t * k), torch.full((t * k,), 2.0)]).to(x.device)  # prompt, committed, draft
        step = torch.cat([torch.zeros(n), torch.arange(t).repeat_interleave(k), torch.arange(1, t + 1).repeat_interleave(k)]).to(x.device)
        slot = torch.cat([torch.arange(n), torch.arange(k).repeat(2 * t)]).to(x.device)
        q, key = (lambda v: v[:, None]), (lambda v: v[None, :])
        see = ((q(kind) == 0) & (key(kind) == 0) & (key(slot) <= q(slot))) \
            | ((q(kind) == 1) & ((key(kind) == 0) | ((key(kind) == 1) & ((key(step) < q(step)) | ((key(step) == q(step)) & (key(slot) <= q(slot))))))) \
            | ((q(kind) == 2) & ((key(kind) == 0) | ((key(kind) == 1) & (key(step) < q(step))) | ((key(kind) == 2) & (key(step) == q(step)) & (key(slot) <= q(slot)))))
        valid = torch.cat([xm, torch.ones(b, 2 * t * k, dtype=torch.bool, device=x.device)], 1)
        mask = (see[None] & valid[:, None, :]) | torch.eye(len(kind), dtype=torch.bool, device=x.device)[None]
        at_x = torch.arange(n, device=x.device)[None].expand(b, n)
        at_z = (length + jitter)[:, None] + torch.arange(k, device=x.device).repeat(2 * t)[None]
        positions = torch.cat([at_x, at_z], 1)
        prompt = self.embed(x, PROB)
        fixed = self.latent(committed).reshape(b, t * k, d)
        draft = self.first.expand(b, t, k, d)
        for _ in range(self.passes):
            h = hidden(self.lm, torch.cat([prompt, fixed, draft.reshape(b, t * k, d)], 1), positions, mask)[:, n + t * k:].reshape(b, t, k, d)
            z = F.layer_norm(self.w_out(h), (d,))
            draft = self.latent(z, DRAFT)
        return z, self.halt(h.mean(2)).squeeze(-1)

    def decode_logits(self, z, s):
        """D: z (n, k, d), s (n, len) -> logits that predict s, token by token"""
        inputs = torch.cat([self.latent(z), self.embed(s[:, :-1], CANVAS)], 1)
        h = hidden(self.lm, inputs, torch.arange(inputs.shape[1], device=s.device)[None].expand(len(s), -1))
        return self.lm.lm_head(h[:, self.k - 1:])

    def answer_logits(self, x, xm, z, y, jitter=None, drop=0.0):
        """R: the prompt, latent steps 1..T, then the answer. With `drop`, each prompt token is hidden from all that follows it with that
        chance (training on tasks where the answer can be read off the prompt)"""
        b, t, k, d = z.shape
        n, m = x.shape[1], y.shape[1]
        length = xm.sum(1)
        jitter = torch.zeros_like(length) if jitter is None else jitter
        total = n + t * k + m - 1
        see = torch.ones(total, total, dtype=torch.bool, device=x.device).tril()
        valid = torch.cat([xm, torch.ones(b, total - n, dtype=torch.bool, device=x.device)], 1)
        mask = see[None] & valid[:, None, :]
        if drop:
            hide = (torch.rand(b, n, device=x.device) < drop) & xm
            mask[:, n:, :n] &= ~hide[:, None, :]
        mask = mask | torch.eye(total, dtype=torch.bool, device=x.device)[None]
        after = (length + jitter)[:, None]
        positions = torch.cat([torch.arange(n, device=x.device)[None].expand(b, n), after + torch.arange(k, device=x.device).repeat(t)[None],
                               after + k + torch.arange(m - 1, device=x.device)[None]], 1)
        inputs = torch.cat([self.embed(x, PROB), self.latent(z).reshape(b, t * k, d), self.embed(y[:, :-1], ANSWER)], 1)
        return self.lm.lm_head(hidden(self.lm, inputs, positions, mask)[:, n + t * k - 1:])

    def losses(self, data, jepa_weight=1.0, cot_weight=0.0):
        """{name: loss} and their weighted sum"""
        x, xm, s, sm, y, ym = (data[n] for n in ("x", "xm", "s", "sm", "y", "ym"))
        b, steps, ls = s.shape
        t = steps - 1
        z = self.encode(s.reshape(b * steps, ls), sm.reshape(b * steps, ls)).reshape(b, steps, self.k, -1)
        jitter = torch.randint(0, self.jitter + 1, (b,), device=x.device) if self.training else None
        first = first_stop = guess = None
        committed = z[:, :t]  # round 1: the true earlier steps; later rounds: its own predictions
        for r in range(self.rollouts):
            guess, stop = self.predict(x, xm, committed, jitter)
            first, first_stop = (guess, stop) if first is None else (first, first_stop)
            committed = torch.cat([z[:, :1], guess[:, :-1]], 1)
        labels = s[:, 1:].masked_fill(~sm[:, 1:], -100).reshape(b * t, ls)
        steps_in = s[:, 1:].reshape(b * t, ls)
        answer = y.masked_fill(~ym, -100)

        def on_pass(z_hat, halting):
            """the losses of one set of predicted steps (paper, A.1: on the teacher-forced pass and on the last rollout)"""
            target = torch.zeros_like(halting)
            target[:, -1] = 1
            seen = z_hat
            if self.gold and self.training:  # some answers are read from the true steps: while the predicted ones are wrong, nothing shows that they matter
                seen = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < self.gold, z[:, 1:], z_hat)
            read = self.answer_logits(x, xm, seen, y, jitter, self.drop if self.training else 0.0)
            return {"jepa": F.mse_loss(z_hat, z[:, 1:].detach()),
                    "decode": F.cross_entropy(self.decode_logits(z_hat.reshape(b * t, self.k, -1), steps_in).flatten(0, 1), labels.flatten()),
                    "halt": F.binary_cross_entropy_with_logits(halting, target),
                    "answer": F.cross_entropy(read.flatten(0, 1), answer.flatten())}

        passes = [on_pass(guess, stop)] + ([on_pass(first, first_stop)] if self.rollouts > 1 else [])
        out = {n: sum(p[n] for p in passes) for n in passes[0]}
        out["sigreg"] = (sigreg(z.flatten(0, 2)) + sigreg(first.flatten(0, 2)) + sigreg(guess.flatten(0, 2))) / 3
        true_steps = self.decode_logits(z[:, 1:].reshape(b * t, self.k, -1), steps_in)  # the decoder on the true latents: once
        out["decode"] = out["decode"] + F.cross_entropy(true_steps.flatten(0, 1), labels.flatten())
        total = jepa_weight * out["jepa"] + out["sigreg"] + out["decode"] + out["halt"] + out["answer"]
        if cot_weight:
            out["cot"] = cot_loss(self.lm, data)
            total = total + cot_weight * out["cot"]
        return out, total

    @torch.no_grad()
    def where(self, data):
        """which part works, in shares of right results: `read`: a true latent step says its text; `next`: so does the step predicted from true
        ones; `own`: from its own predictions; `answer`, `answer_own`: the answer from true and from its own latent steps"""
        x, xm, s, sm, y = (data[n] for n in ("x", "xm", "s", "sm", "y"))
        b, steps, ls = s.shape
        z = self.encode(s.flatten(0, 1), sm.flatten(0, 1)).reshape(b, steps, self.k, -1)
        text, there = s[:, 1:].flatten(0, 1), sm[:, 1:].flatten(0, 1)
        says = lambda v: ((self.decode_logits(v.flatten(0, 1), text).argmax(-1) == text) | ~there).all(-1).float().mean().item()
        answers = lambda v: (self.answer_logits(x, xm, v, y)[:, 0].argmax(-1) == y[:, 0]).float().mean().item()
        own = z[:, :1]
        for _ in range(steps - 1):
            own = torch.cat([own, self.predict(x, xm, own)[0][:, -1:]], 1)
        return {"read": says(z[:, 1:]), "next": says(self.predict(x, xm, z[:, :-1])[0]), "own": says(own[:, 1:]),
                "answer": answers(z[:, 1:]), "answer_own": answers(own[:, 1:])}

    @torch.no_grad()
    def infer(self, x, start, eos, max_steps=12, most=4):
        """x: (1, n). {"answer": ids, "z": predicted steps (T, k, d), "steps": T, "passes": forward passes}.
        Cached: each pass computes only what is new. The passes are those of the paper: 1 for z0, `passes` per step, 1 per answer token"""
        import transformers
        k, device = self.k, x.device
        n = x.shape[1]
        slots = torch.arange(n, n + k, device=device)[None]  # all latent steps share these positions
        z0 = self.encode(start, torch.ones_like(start, dtype=torch.bool))
        cache = transformers.DynamicCache()
        pending, at = [self.embed(x, PROB), self.latent(z0)], [torch.arange(n, device=device)[None], slots]  # not cached yet
        found, passes = [], 1
        for _ in range(max_steps):
            draft = self.first[None]
            for _ in range(self.passes):
                inputs = torch.cat(pending + [draft], 1)
                h = hidden(self.lm, inputs, torch.cat(at + [slots], 1), cache=cache)[:, -k:]
                cache.crop(-k)  # the drafts are private to their step
                pending, at = [], []
                z = F.layer_norm(self.w_out(h), h.shape[-1:])
                draft = self.latent(z, DRAFT)
                passes += 1
            found.append(z[0])
            pending, at = [self.latent(z)], [slots]
            if torch.sigmoid(self.halt(h.mean(1))).item() > 0.5:
                break
        # the answer reads the prompt and the latent steps 1..T (not z0)
        cache.crop(-len(found) * k)  # in the cache: the prompt, z0 and the steps before the last
        inputs = self.latent(torch.stack(found)).reshape(1, len(found) * k, -1)
        positions = slots.repeat(1, len(found))
        out, after = [], n + k
        while len(out) < most:
            h = hidden(self.lm, inputs, positions, cache=cache)
            passes += 1
            token = int(self.lm.lm_head(h[:, -1]).argmax(-1))
            out.append(token)
            if token == eos:
                break
            inputs, positions, after = self.embed(torch.tensor([[token]], device=device), ANSWER), torch.tensor([[after]], device=device), after + 1
        return {"answer": [t for t in out if t != eos], "z": torch.stack(found), "steps": len(found), "passes": passes}

    @torch.no_grad()
    def read(self, z, tok, most=16):
        """D on demand: what one latent step (k, d) says"""
        import transformers
        cache, at, ids = transformers.DynamicCache(), 0, []
        inputs = self.latent(z[None])
        while len(ids) < most:
            h = hidden(self.lm, inputs, torch.arange(at, at + inputs.shape[1], device=z.device)[None], cache=cache)
            at += inputs.shape[1]
            token = int(self.lm.lm_head(h[:, -1]).argmax(-1))
            if token == tok.eos:
                break
            ids.append(token)
            inputs = self.embed(torch.tensor([[token]], device=z.device), CANVAS)
        return tok.decode(ids)


# ---- the text baselines

def text_ids(data, cot):
    """(ids, labels) of prompt + (steps +) answer; only what follows the prompt is learned"""
    x, xm, s, sm, y, ym = (data[n] for n in ("x", "xm", "s", "sm", "y", "ym"))
    rows = []
    for i in range(len(x)):
        written = [s[i, t][sm[i, t]][:-1] for t in range(1, s.shape[1])] if cot else []  # without each step's eos
        rows.append((x[i][xm[i]].tolist(), sum((w.tolist() for w in written), []) + y[i][ym[i]].tolist()))
    n = max(len(a) + len(b) for a, b in rows)
    ids = torch.tensor([a + b + [0] * (n - len(a) - len(b)) for a, b in rows], device=x.device)
    labels = torch.tensor([[-100] * len(a) + b + [-100] * (n - len(a) - len(b)) for a, b in rows], device=x.device)
    return ids, labels


def cot_loss(lm, data, cot=True):
    ids, labels = text_ids(data, cot)
    h = hidden(lm, lm.get_input_embeddings()(ids[:, :-1]), torch.arange(ids.shape[1] - 1, device=ids.device)[None].expand(len(ids), -1))
    return F.cross_entropy(lm.lm_head(h).flatten(0, 1), labels[:, 1:].flatten())


# ---- training and testing

METHODS = ("stepjepa", "nojepa", "cot", "direct")


def rate_at(step, steps):
    """the learning rate's share: up over the first 5 %, then down along a cosine to 5 %"""
    warm = max(1, steps // 20)
    return (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))) * 0.95 + 0.05


def writer(a, tok, seed):
    """the tiny model of this seed; with --written N it has learned the written steps for N training steps before any method starts, as a
    pretrained model has. Kept beside --out, so that every method starts from the same one"""
    lm = tiny_backbone(len(tok), a.size, a.layers)
    if not a.written:
        return lm
    kept = "%s.start-%d.pt" % (a.out, seed) if a.out else None
    if kept and os.path.exists(kept):
        lm.load_state_dict(torch.load(kept, weights_only=True))
        return lm
    opt = torch.optim.AdamW(lm.parameters(), lr=a.lr, weight_decay=a.wd)
    rng = random.Random(500_000 + seed)
    for step in range(a.written):
        depth = rng.randint(1, a.train_depth)
        for g in opt.param_groups:
            g["lr"] = a.lr * rate_at(step, a.written)
        loss = cot_loss(lm, batch(tok, [TASKS[a.task](rng, depth) for _ in range(a.batch)]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 2.0)
        opt.step()
    if kept:
        torch.save(lm.state_dict(), kept)
    return lm


def build(method, a, tok, seed):
    """(model to train, its parameter groups); all methods start from the same backbone of this seed"""
    torch.manual_seed(seed)
    if a.backbone == "tiny":
        lm = writer(a, tok, seed)
        torch.manual_seed(seed)
        trained = list(lm.parameters())
    else:
        import peft
        import transformers
        device = "cuda" if torch.cuda.is_available() else "cpu"
        lm = transformers.AutoModelForCausalLM.from_pretrained(a.backbone, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
        lm = peft.get_peft_model(lm, peft.LoraConfig(r=a.lora_rank, lora_alpha=a.lora_alpha, lora_dropout=0.1,
                                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])).base_model.model
        trained = [p for p in lm.parameters() if p.requires_grad]
    if method in ("cot", "direct"):
        return lm, [{"params": trained}]
    like = next(lm.parameters())
    model = StepJEPA(lm, a.k, a.passes, a.rollouts, a.jitter, a.drop, a.loud, a.gold).to(like.device)
    for part in (model.role, model.w_in, model.w_out, model.halt):
        part.to(like.dtype)
    model.query.data, model.first.data = model.query.data.to(like.dtype), model.first.data.to(like.dtype)
    return model, [{"params": trained}, {"params": model.heads(), "lr_scale": a.head_lr}]


def settings(a):
    """what must be the same for a run to go on where it stopped"""
    return {k: v for k, v in vars(a).items() if k not in ("what", "out", "threads", "jobs", "methods", "seeds", "tests", "test_depth")}


def train(method, a, tok, seed, say=print):
    model, groups = build(method, a, tok, seed)
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.999), weight_decay=a.wd)
    rng = random.Random(1000 + seed)  # the same batches for every method
    ramp = max(1, int(a.steps * a.jepa_ramp if a.jepa_ramp <= 1 else a.jepa_ramp))
    begin, seen, before = 0, [], 0.0
    kept = "%s.%s-%d.pt" % (a.out, method, seed) if a.out else None  # goes on from here if the program was stopped
    if kept and os.path.exists(kept):
        was = torch.load(kept, map_location=device, weights_only=True)
        if was["settings"] == settings(a):
            model.load_state_dict(was["model"])
            opt.load_state_dict(was["opt"])
            rng.setstate(was["rng"])
            torch.set_rng_state(was["torch"].cpu())
            begin, seen, before = was["step"], was["seen"], was["seconds"]
            say("%-8s seed %d goes on after step %d" % (method, seed, begin), flush=True)
    model.train()
    start = time.time() - before
    for step in range(begin, a.steps):
        if kept and step % 200 == 0 and step > begin:
            torch.save({"settings": settings(a), "model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.getstate(), "torch": torch.get_rng_state(),
                        "step": step, "seen": seen, "seconds": time.time() - start}, kept + ".new")
            os.replace(kept + ".new", kept)
        depth = rng.randint(1, a.train_depth)
        data = batch(tok, [TASKS[a.task](rng, depth) for _ in range(a.batch)], device)
        rate = rate_at(step, a.steps)
        for g in opt.param_groups:
            g["lr"] = a.lr * rate * g.get("lr_scale", 1.0)
        if method in ("cot", "direct"):
            parts, loss = {}, cot_loss(model, data, method == "cot")
        else:
            parts, loss = model.losses(data, 0.0 if method == "nojepa" else a.jepa * min(1.0, step / ramp), a.cot_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 2.0)
        opt.step()
        if say and (step % max(1, a.steps // 8) == 0 or step == a.steps - 1):
            say("%-8s seed %d step %5d/%d loss %.3f %s" % (method, seed, step + 1, a.steps, loss.item(), " ".join("%s %.3f" % (n, v.item()) for n, v in parts.items())), flush=True)
            if method in ("stepjepa", "nojepa"):  # with the test problems of the greatest trained depth
                model.eval()
                seen.append(dict(model.where(batch(tok, examples(a, a.train_depth), device)), step=step + 1))
                model.train()
                say("         right: " + ", ".join("%s %.0f %%" % (n, 100 * v) for n, v in seen[-1].items() if n != "step"), flush=True)
    model.eval()
    model.seen = seen
    return model, time.time() - start


def examples(a, depth):
    """the test problems of a depth: the same for every method and seed, drawn apart from the training ones"""
    rng = random.Random(99_000 + depth)
    return [TASKS[a.task](rng, depth) for _ in range(a.tests)]


@torch.no_grad()
def test(method, model, a, tok, depth):
    device = next(model.parameters()).device
    right, passes, tokens, depth_right, seconds, shown = 0, 0, 0, 0, 0.0, []
    start = torch.tensor([tok.encode(START) + [tok.eos]], device=device)
    for e in examples(a, depth):
        x = torch.tensor([([] if tok.bos is None else [tok.bos]) + tok.encode(e["prompt"])], device=device)
        t0 = time.time()
        if method in ("cot", "direct"):
            out = greedy(model, x, tok.eos, most=(len(tok.encode(e["steps"][0])) * (depth + 4) if method == "cot" else 0) + 4)
            seconds += time.time() - t0
            answer = [t for t in out if t != tok.eos][-len(tok.encode(e["answer"])):]
            n, made = len(out), len(out)
        else:
            r = model.infer(x, start, tok.eos, max_steps=a.train_depth * 3)
            seconds += time.time() - t0
            answer, n, made = r["answer"], r["passes"], len(r["answer"]) + 1
            depth_right += r["steps"] == depth
            if len(shown) < 2:
                shown.append({"prompt": e["prompt"], "gold": e["steps"], "read": [model.read(z, tok) for z in r["z"]], "answer": tok.decode(answer)})
        right += tok.decode(answer) == e["answer"]
        passes += n
        tokens += made
    out = {"accuracy": right / a.tests, "passes": passes / a.tests, "tokens": tokens / a.tests, "ms": 1000 * seconds / a.tests}
    if method in ("stepjepa", "nojepa"):
        out["steps_right"] = depth_right / a.tests
        out["read"] = shown
    return out


def compare(a):
    tok = Words() if a.backbone == "tiny" else Hub(__import__("transformers").AutoTokenizer.from_pretrained(a.backbone))
    depths = list(range(1, a.test_depth + 1))
    out = {"args": {k: v for k, v in vars(a).items() if k != "what"}, "runs": []}
    if a.out and os.path.exists(a.out):
        with open(a.out) as f:
            old = json.load(f)
        if all(old["args"].get(k) == v for k, v in out["args"].items() if k not in ("out", "threads", "jobs", "methods", "seeds")):
            out["runs"] = old["runs"]
        else:
            sys.exit("%s holds runs with other settings: give --out another name" % a.out)
    for seed in [int(s) for s in a.seeds.split(",")]:
        for method in a.methods.split(","):
            if any((r["method"], r["seed"]) == (method, seed) for r in out["runs"]):
                continue
            model, seconds = train(method, a, tok, seed)
            trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
            heads = sum(p.numel() for p in model.heads()) if hasattr(model, "heads") else 0
            run = {"method": method, "seed": seed, "train_seconds": seconds, "where": model.seen, "parameters_trained": trained, "latent_part_parameters": heads, "depth": {}}
            for d in depths:
                run["depth"][d] = test(method, model, a, tok, d)
                print("%-8s seed %d depth %d%s: %3.0f %% right, %5.1f passes, %5.1f ms" % (method, seed, d, " (deeper than trained)" if d > a.train_depth else "",
                      100 * run["depth"][d]["accuracy"], run["depth"][d]["passes"], run["depth"][d]["ms"]), flush=True)
            out["runs"].append(run)
            if a.out:
                with open(a.out, "w") as f:
                    json.dump(out, f, indent=1)
                if os.path.exists("%s.%s-%d.pt" % (a.out, method, seed)):
                    os.remove("%s.%s-%d.pt" % (a.out, method, seed))
            del model
    table(out)
    return out


def side_by_side(a):
    """compare with --jobs N: every method and seed is a program of its own on one core, N at a time. Each keeps its place (OUT.METHOD-SEED.json)"""
    def one(job):
        method, seed = job
        file = "%s.%s-%s.json" % (a.out, method, seed)
        same = [w for k, v in vars(a).items() if k not in ("what", "out", "threads", "jobs", "methods", "seeds") for w in ("--" + k.replace("_", "-"), str(v))]
        with open(file[:-5] + ".log", "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "compare", "--methods", method, "--seeds", seed, "--threads", "1", "--out", file] + same,
                                   stdout=log, stderr=log)
        if code:
            print("%-8s seed %s stopped or failed: %s" % (method, seed, file[:-5] + ".log"), flush=True)
            return None
        with open(file) as f:
            run = json.load(f)["runs"][0]
        print("%-8s seed %s: %s %% right with 1 to %d steps, %.0f min" % (method, seed, " ".join("%.0f" % (100 * d["accuracy"]) for d in run["depth"].values()), a.test_depth,
                                                                         run["train_seconds"] / 60), flush=True)
        return run

    jobs = [(m, s) for s in a.seeds.split(",") for m in a.methods.split(",")]
    with ThreadPoolExecutor(a.jobs) as pool:
        runs = list(pool.map(one, jobs))
    if None in runs:
        sys.exit("not complete: the same command goes on")
    out = {"args": {k: v for k, v in vars(a).items() if k != "what"}, "runs": runs}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    table(out)


def table(out):
    """mean over seeds, one line per method"""
    runs = out["runs"]
    depths = sorted({int(d) for r in runs for d in r["depth"]})
    deep = out["args"]["train_depth"]
    print("\naccuracy in %% by number of steps (trained up to %d), mean of %d seed(s); passes and ms: mean over all depths" % (deep, len({r["seed"] for r in runs})))
    print("%-9s" % "method" + "".join("%7s" % ("%d%s" % (d, "*" if d > deep else "")) for d in depths) + "   passes      ms  train min")
    for method in dict.fromkeys(r["method"] for r in runs):
        mine = [r for r in runs if r["method"] == method]
        cell = lambda d, key: sum(r["depth"].get(d, r["depth"].get(str(d)))[key] for r in mine) / len(mine)
        print("%-9s" % method + "".join("%7.0f" % (100 * cell(d, "accuracy")) for d in depths)
              + "  %7.1f %7.1f %10.1f" % (sum(cell(d, "passes") for d in depths) / len(depths), sum(cell(d, "ms") for d in depths) / len(depths),
                                          sum(r["train_seconds"] for r in mine) / len(mine) / 60))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--task", choices=sorted(TASKS), default="chain")
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--seeds", default="0")
    p.add_argument("--steps", type=int, default=6000, help="training steps of each method")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--train-depth", type=int, default=3)
    p.add_argument("--test-depth", type=int, default=5)
    p.add_argument("--tests", type=int, default=200, help="test problems per depth")
    p.add_argument("--backbone", default="tiny")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--k", type=int, default=4, help="latent vectors per step")
    p.add_argument("--loud", type=float, default=1.0, help="how strong a latent enters the model at the start, against a word (the first runs: 25)")
    p.add_argument("--passes", type=int, default=2, help="draft passes per step (M)")
    p.add_argument("--rollouts", type=int, default=2, help="self-rollouts in training (S_ro)")
    p.add_argument("--jitter", type=int, default=16)
    p.add_argument("--gold", type=float, default=0.5, help="share of the answers that are read from the true latent steps in training")
    p.add_argument("--written", type=int, default=1500, help="the tiny model first learns the written steps for so many steps, whatever the method; 0: nothing")
    p.add_argument("--drop", type=float, default=None, help="prompt-token dropout of the readout (default: 0.5 for pronto, else 0)")
    p.add_argument("--jepa", type=float, default=1.0)
    p.add_argument("--jepa-ramp", type=float, default=3000, help="steps over which the JEPA weight rises; up to 1: a share of all steps")
    p.add_argument("--cot-weight", type=float, default=1.0, help="also learn the written steps with this weight (the answer still comes from latents)")
    p.add_argument("--head-lr", type=float, default=1.0)
    p.add_argument("--lora-rank", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--threads", type=int)
    p.add_argument("--jobs", type=int, default=1, help="so many methods and seeds at the same time, one core each; needs --out")
    p.add_argument("--out")
    a = ap.parse_args(argv)
    if a.drop is None:
        a.drop = 0.5 if a.task == "pronto" else 0.0
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.jobs > 1 and not a.out:
        ap.error("--jobs needs --out")
    side_by_side(a) if a.jobs > 1 else compare(a)


if __name__ == "__main__":
    main(sys.argv[1:])
