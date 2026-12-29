#!/usr/bin/env python3
"""A frozen V-JEPA 2 encoder with text, joint state and a policy head on top: item 0 of the plan (README.md in this folder).

  inspect     freeze the encoder; log shapes, norms and time of z_vis, and the norms of the other inputs before and after the adapters
  pretrain    a tiny V-JEPA 2 from scratch on the made-up arm (toy.py), for trying everything without a download
  train       adapters + policy head (act or flow) on demonstrations: the made-up ones or --data DIR
  agents      planner and executor in two threads over the A2A contract (a2a.py), made-up arm in real time; with --order TEXT the
              planner is a language model on a bun-engine server (planner.py)
  predictor   action-conditioned rollouts of z_vis        } only after a policy that works
  plan        no policy: the predictor searches the actions that lead to a goal picture (made-up arm), against random actions
  lora        adapt the encoder a little, with a control  } (or with --force)
  all         the whole order on the made-up arm, with controls; writes OUT/report.json

Four tricks are from jepa.cpp (MIT, https://github.com/aselimc/jepa.cpp), written anew here: patches without a convolution, half precision only after a
comparison with full precision, features kept in 8 bits (--store q8), and the search of "plan". README.md says what each brings.

--encoder takes a folder or a Hugging Face name (facebook/vjepa2-vitl-fpc64-256). Own demonstrations: one .npz per episode with
frames (T, H, W, 3) uint8, q (T, joints), action (T, action dim), text (a string).
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a2a  # noqa: E402
import planner  # noqa: E402
import toy  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CLIP = 2                       # frames per look: now and one step before (one time step of V-JEPA 2)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WORKS = 0.7                    # success rate from which predictor and lora may start


# ---- 1. the encoder, frozen

def fingerprint(module):
    h = hashlib.sha256()
    for name, p in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


class Patches(nn.Module):
    """the encoder's first step, a convolution whose stride is its width, as what it is: cut the clip into patches, then one matrix product. In half
    precision a convolution gives NaN on the GTX 16 series (https://github.com/pytorch/pytorch/issues/58123); a matrix product is not known to"""

    def __init__(self, conv):
        super().__init__()
        self.cut = conv.kernel_size
        self.weight, self.bias = nn.Parameter(conv.weight.detach().flatten(1), False), nn.Parameter(conv.bias.detach().clone(), False)

    def forward(self, x):          # (B, colours, T, H, W) -> (B, dim, t, h, w)
        (b, c, *size), cut = x.shape, self.cut
        n = [s // k for s, k in zip(size, cut)]
        x = x[:, :, :n[0] * cut[0], :n[1] * cut[1], :n[2] * cut[2]].reshape(b, c, n[0], cut[0], n[1], cut[1], n[2], cut[2])
        return F.linear(x.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4), self.weight, self.bias).permute(0, 4, 1, 2, 3)


class Encoder(nn.Module):
    """uint8 clips (B, frames, H, W, 3) -> z_vis (B, tokens, dim)"""

    def __init__(self, model, pool=1):
        super().__init__()
        self.net, self.cfg, self.pool = model.encoder, model.config, pool
        self.requires_grad_(False).eval()
        self.side = self.cfg.crop_size // self.cfg.patch_size // pool
        self.dim, self.tokens = self.cfg.hidden_size, self.side ** 2 * max(1, CLIP // self.cfg.tubelet_size)
        self.id = fingerprint(self.net)      # of the weights as they came
        first = self.net.embeddings.patch_embeddings
        first.proj = Patches(first.proj)

    def train(self, mode=True):    # stays in eval mode inside a model that trains
        return super().train(False)

    def pixels(self, clips):
        x = clips.to(DEV).float().div(255).permute(0, 1, 4, 2, 3)
        size = self.cfg.crop_size
        if x.shape[-2:] != (size, size):   # shorter side to size, middle cut out
            b, t, c, h, w = x.shape
            s = size / min(h, w)
            x = F.interpolate(x.flatten(0, 1), (max(size, round(h * s)), max(size, round(w * s))), mode="bilinear", antialias=True)
            top, left = (x.shape[-2] - size) // 2, (x.shape[-1] - size) // 2
            x = x[..., top:top + size, left:left + size].unflatten(0, (b, t))
        return (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]

    def forward(self, clips):
        z = self.net(pixel_values_videos=self.pixels(clips)).last_hidden_state.float()
        if self.pool > 1:
            n = self.side * self.pool
            z = F.avg_pool2d(z.unflatten(1, (-1, n, n)).flatten(0, 1).permute(0, 3, 1, 2), self.pool)
            z = z.permute(0, 2, 3, 1).reshape(len(clips), -1, self.dim)
        return z


COSINE, LARGEST = 0.999, 0.05   # half precision has to stay this close: every token's direction, and the largest difference against the largest value


def distance(a, b):
    """how far b is from a: the cosine of the worst token, and the largest difference as a part of the largest value. The cosine does not see a wrong scale"""
    if not b.isfinite().all():
        return -1.0, math.inf
    return F.cosine_similarity(a, b, dim=-1).min().item(), ((a - b).abs().max() / a.abs().max()).item()


def halve(encoder, clips, log=print):
    """half precision takes half the room and is faster on a card, but it can overflow or give NaN without a word. So both ways look at the same clips,
    and only an encoder that sees the same goes on in half precision"""
    full = encode(encoder, clips)
    keep = {k: v.detach().cpu().clone() for k, v in encoder.net.state_dict().items()}
    encoder.net.half()
    cosine, largest = distance(full, encode(encoder, clips))
    good = cosine >= COSINE and largest <= LARGEST
    if not good:
        encoder.net.float().load_state_dict(keep)
    log("half precision: %s (worst token's cosine %.5f, largest difference %.2g)" % ("on" if good else "NOT used, the encoder sees something else with it", cosine, largest))
    return good


def load_encoder(name, pool=1, half="off"):
    from transformers import VJEPA2Model
    if name == "random":           # the control: same tiny network, never trained
        torch.manual_seed(1)
        model = VJEPA2Model(tiny_config())
    else:
        model = VJEPA2Model.from_pretrained(name, dtype=torch.float32)
    encoder = Encoder(model, pool).to(DEV)
    if half == "on" or half == "auto" and DEV == "cuda":
        q, blocks = toy.scenes(np.random.default_rng(0), 4)
        halve(encoder, torch.from_numpy(np.stack([toy.render(q, blocks), toy.render(toy.move(q, toy.STEP), blocks)], 1)))
    return encoder


@torch.no_grad()
def encode(encoder, clips, batch=128):
    """in pieces; one that does not fit the card is halved, and so are those after it"""
    out, i = [], 0
    while i < len(clips):
        try:
            out.append(encoder(clips[i:i + batch]))
            i += batch
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch //= 2
            torch.cuda.empty_cache()
    return torch.cat(out)


def norms(x):
    n = x.float().norm(dim=-1).flatten()
    return {"mean": n.mean().item(), "std": n.std().item(), "min": n.min().item(), "max": n.max().item()}


def look(encoder, clips):
    """what comes out of the encoder: shape, norms, and whether it is alive"""
    times = []
    for i in range(6):             # one clip at a time, as on the robot; the first one warms up
        t = time.perf_counter()
        encode(encoder, clips[i % len(clips)][None])
        if DEV == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    z = encode(encoder, clips)
    flat = z.flatten(0, 1).float()
    ev = torch.linalg.eigvalsh(torch.cov(flat[torch.randperm(len(flat))[:20000]].T).double()).clamp(min=0)
    p = ev / ev.sum()
    moved = (z[1:] - z[:-1]).norm(dim=-1).mean() / z.norm(dim=-1).mean() if len(z) > 1 else torch.tensor(0.)
    return {"shape": list(z.shape), "grid (time, height, width)": [z.shape[1] // encoder.side ** 2, encoder.side, encoder.side],
            "dtype": str(z.dtype), "finite": bool(z.isfinite().all()), "token norm": norms(z),
            "shared by all tokens": (flat.mean(0).pow(2).mean() / flat.pow(2).mean()).item(), "effective rank": math.exp(-(p * p.clamp(min=1e-30).log()).sum().item()), "difference between clips / norm": moved.item(),
            "trainable parameters": sum(p.numel() for p in encoder.parameters() if p.requires_grad),
            "parameters": sum(p.numel() for p in encoder.parameters()), "ms per clip": 1000 * sorted(times[1:])[2]}


# ---- a tiny V-JEPA 2 of our own

def tiny_config():
    from transformers import VJEPA2Config
    return VJEPA2Config(patch_size=8, crop_size=toy.SIZE, frames_per_clip=4, tubelet_size=2, hidden_size=128, num_attention_heads=4,
                        num_hidden_layers=4, mlp_ratio=4.0, pred_hidden_size=64, pred_num_attention_heads=2, pred_num_hidden_layers=3,
                        pred_num_mask_tokens=1, pred_zero_init_mask_tokens=False)


def mask(rng, times, side):
    """-> token numbers seen and to predict: two blocks per time step, places drawn for each step"""
    hide = np.zeros((times, side, side), bool)
    for t in range(times):
        for _ in range(2):
            h, w = rng.integers(2, side // 2 + 2, 2)
            y, x = rng.integers(0, side - h + 1), rng.integers(0, side - w + 1)
            hide[t, y:y + h, x:x + w] = True
    return torch.from_numpy(np.flatnonzero(~hide)), torch.from_numpy(np.flatnonzero(hide))


def jepa_loss(model, teacher, x, see, want):
    """V-JEPA: the encoder sees a part of the clip, the predictor guesses the teacher's features of the rest."""
    b = len(x)
    see_b, want_b = see.expand(b, -1), want.expand(b, -1)
    h = model.encoder.embeddings(x)[:, see]          # hidden patches never enter the encoder
    for layer in model.encoder.layer:
        h = layer(h, see_b)[0]
    h = model.encoder.layernorm(h)
    full = h.new_zeros(b, len(see) + len(want), h.shape[-1]).index_copy(1, see, h)
    guess = model.predictor(full, [see_b], [want_b]).last_hidden_state
    with torch.no_grad():
        goal = F.layer_norm(teacher(pixel_values_videos=x).last_hidden_state[:, want], h.shape[-1:])
    return F.l1_loss(guess, goal)


def pretrain(out, steps=1000, batch=32, videos=4000, seed=0, log=print):
    from transformers import VJEPA2Model
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = VJEPA2Model(tiny_config()).to(DEV)
    teacher = copy.deepcopy(model.encoder).requires_grad_(False)
    pixels = Encoder(copy.deepcopy(model)).pixels
    data = np.concatenate([toy.play(rng, min(500, videos - i), 10, 3)[0] for i in range(0, videos, 500)])
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.04)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 200, 0.5 * (1 + math.cos(math.pi * s / steps)) + 0.01))
    side = toy.SIZE // 8
    t0, first, last = time.time(), None, None
    for s in range(steps):
        x = pixels(torch.from_numpy(data[rng.integers(len(data), size=batch)]))
        see, want = mask(rng, 2, side)
        loss = jepa_loss(model, teacher, x, see.to(DEV), want.to(DEV))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        keep = 0.996 + 0.004 * s / steps
        with torch.no_grad():
            for a, b in zip(teacher.parameters(), model.encoder.parameters()):
                a.lerp_(b, 1 - keep)
        last = loss.item() if last is None else 0.98 * last + 0.02 * loss.item()
        first = first or last
        if s % 250 == 0 or s == steps - 1:
            log("pretrain %5d  loss %.3f  %4.0f s" % (s, last, time.time() - t0))
    model.encoder.load_state_dict(teacher.state_dict())
    model.save_pretrained(out)
    return {"steps": steps, "videos": videos, "loss": [first, last], "seconds": time.time() - t0}


# ---- 2. text and joint state

class Words:
    """a frozen stand-in for a text encoder: every word gets a fixed random vector. It knows no meanings, so an unknown word is noise."""
    dim, most = 64, 12
    id = "words-64-v1"

    def __call__(self, text):
        out = [np.random.default_rng(int.from_bytes(hashlib.sha256(w.encode()).digest()[:8], "little")).normal(size=self.dim)
               for w in text.lower().split()[:self.most]]
        return np.array(out or np.zeros((1, self.dim)), np.float32)


class HubText:
    """SigLIP, CLIP or a small language model, frozen; -> (tokens, dim)"""
    most = 64

    def __init__(self, name):
        import transformers as T
        kind = T.AutoConfig.from_pretrained(name).model_type
        cls = {"clip": T.CLIPTextModel, "clip_text_model": T.CLIPTextModel, "siglip": T.SiglipTextModel,
               "siglip_text_model": T.SiglipTextModel}.get(kind, T.AutoModel)
        self.tok, self.net = T.AutoTokenizer.from_pretrained(name), cls.from_pretrained(name, dtype=torch.float32).eval().requires_grad_(False)
        self.dim, self.id = self.net.config.hidden_size, "%s-%s" % (kind, fingerprint(self.net))

    @torch.no_grad()
    def __call__(self, text):
        ids = self.tok(text, truncation=True, max_length=self.most, return_tensors="pt")["input_ids"]
        return self.net(input_ids=ids).last_hidden_state[0].numpy()


def text_encoder(name):
    return Words() if name == "words" else HubText(name)


def pad(embeddings):
    n = max(len(e) for e in embeddings)
    e = np.zeros((len(embeddings), n, embeddings[0].shape[1]), np.float32)
    m = np.zeros((len(embeddings), n), bool)
    for i, x in enumerate(embeddings):
        e[i, :len(x)], m[i, :len(x)] = x, True
    return torch.from_numpy(e).to(DEV), torch.from_numpy(m).to(DEV)


def places(tokens, side, d):
    """sine and cosine of time, row and column of each patch, about as large as the values after a LayerNorm. Without it the head
    cannot tell where a patch is: V-JEPA 2 has relative positions only."""
    n = torch.arange(tokens)
    each = d // 6
    f = torch.exp(-torch.linspace(0, math.log(4 * side), each))
    out = [g(2 * x[:, None] * f) for x in (n // side ** 2, n // side % side, n % side) for g in (torch.sin, torch.cos)]
    return F.pad(torch.cat(out, 1), (0, d - 6 * each))


def adapter(dim, d):
    return nn.Sequential(nn.Linear(dim, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))


class Bridge(nn.Module):
    """z_vis, e_txt and q_t -> one token sequence of width d. Each input has its own 2-layer MLP, and a LayerNorm after it, so that no
    input is louder than the others. Nothing goes into the encoder itself. Also returns text + state as one vector per example."""

    def __init__(self, d, tokens, side, vis, txt, joints, drop=()):
        super().__init__()
        self.vis, self.txt, self.q = adapter(vis, d), adapter(txt, d), adapter(joints, d)
        self.kind = nn.Parameter(torch.randn(3, d) * 0.5)
        self.place = nn.Parameter(places(tokens, side, d))
        self.drop = tuple(drop)    # inputs left out, for the controls

    def forward(self, z, e, m, q):
        parts = {"vis": (self.vis(z) + self.place + self.kind[0], m.new_ones(z.shape[:2])),
                 "txt": (self.txt(e) + self.kind[1], m),
                 "q": (self.q(q)[:, None] + self.kind[2], m.new_ones(len(q), 1))}
        parts = {k: v for k, v in parts.items() if k not in self.drop}
        ask = sum((x * keep[..., None]).sum(1) / keep.sum(1, keepdim=True) for k, (x, keep) in parts.items() if k != "vis")
        return torch.cat([x for x, _ in parts.values()], 1), ~torch.cat([keep for _, keep in parts.values()], 1), ask


# ---- 3. policy heads: a chunk of actions at once

class Policy(nn.Module):
    """The tokens of all inputs first look at each other (fusion, as in ACT: a patch learns there whether it is the named one).
    head "act": queries that already carry text and state then look for the fitting patch and give the chunk directly (ACT without its
    variational part);
    head "flow": the same decoder turns noise into the chunk in a few steps (flow matching)"""

    def __init__(self, tokens, side, vis, txt, joints, actions, chunk=10, head="act", d=96, fuse=1, layers=2, drop=()):
        super().__init__()
        self.args = dict(tokens=tokens, side=side, vis=vis, txt=txt, joints=joints, actions=actions, chunk=chunk, head=head, d=d, fuse=fuse, layers=layers,
                         drop=list(drop))
        self.head, self.chunk = head, chunk
        self.bridge = Bridge(d, tokens, side, vis, txt, joints, drop)
        self.query = nn.Parameter(torch.randn(chunk, d) * 0.5)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.fuse = nn.TransformerEncoder(layer, fuse, nn.LayerNorm(d), enable_nested_tensor=False)
        layer = nn.TransformerDecoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, nn.LayerNorm(d))
        self.out = nn.Linear(d, actions)
        if head == "flow":
            self.noisy, self.when = nn.Linear(actions, d), nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        for name, n in (("z", vis), ("q", joints), ("a", actions)):
            self.register_buffer(name + "_mean", torch.zeros(n))
            self.register_buffer(name + "_std", torch.ones(n))

    def scale(self, z, q, a):
        """mean and spread of the training data. For z_vis this matters most: nearly all of a raw token can be one vector that every
        token shares (look(): "shared by all tokens"), and a LayerNorm after the adapter does not take that away."""
        for name, x in (("z", z.flatten(0, -2)), ("q", q), ("a", a)):
            getattr(self, name + "_mean").copy_(x.mean(0))
            getattr(self, name + "_std").copy_(x.std(0).clamp(min=1e-3))

    def memory(self, z, e, m, q):
        x, gone, ask = self.bridge((z - self.z_mean) / self.z_std, e, m, (q - self.q_mean) / self.q_std)
        return self.fuse(x, src_key_padding_mask=gone), gone, ask

    def decode(self, memory, noisy=None, t=None):
        x = self.query + memory[2][:, None]
        if noisy is not None:
            f = t[:, None] * torch.exp(torch.linspace(0, math.log(1000), 32, device=t.device))
            x = x + self.noisy(noisy) + self.when(torch.cat([f.sin(), f.cos()], -1))[:, None]
        return self.out(self.decoder(x, memory[0], memory_key_padding_mask=memory[1]))

    def loss(self, z, e, m, q, a, valid):
        memory = self.memory(z, e, m, q)
        a = (a - self.a_mean) / self.a_std
        if self.head == "act":
            err = (self.decode(memory) - a).abs()
        else:
            noise, t = torch.randn_like(a), torch.rand(len(a), device=a.device)
            err = (self.decode(memory, noise + t[:, None, None] * (a - noise), t) - (a - noise)) ** 2
        return (err.mean(-1) * valid).sum() / valid.sum()

    @torch.no_grad()
    def act(self, z, e, m, q, steps=8):
        memory = self.memory(z, e, m, q)
        if self.head == "act":
            a = self.decode(memory)
        else:
            a = torch.randn(len(z), self.chunk, len(self.a_mean), device=z.device)
            for i in range(steps):
                a = a + self.decode(memory, a, a.new_full((len(a),), i / steps)) / steps
        return a * self.a_std + self.a_mean


def load_demos(folder):
    eps = []
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        with np.load(f, allow_pickle=False) as d:
            ep = {k: d[k] for k in ("frames", "q", "action")}
            ep["text"] = str(d["text"])
        n = len(ep["frames"])
        if ep["frames"].dtype != np.uint8 or ep["frames"].ndim != 4 or ep["frames"].shape[-1] != 3 or n < 2:
            raise SystemExit("%s: frames must be uint8 (T, H, W, 3), got %s %s" % (f, ep["frames"].dtype, ep["frames"].shape))
        for k in ("q", "action"):
            ep[k] = ep[k].astype(np.float32)
            if ep[k].ndim != 2 or len(ep[k]) != n or not np.isfinite(ep[k]).all():
                raise SystemExit("%s: %s must be (%d, n) and finite, got %s" % (f, k, n, ep[k].shape))
        eps.append(ep)
    if len(eps) < 2:
        raise SystemExit("%s: needs at least two .npz episodes" % folder)
    return eps


class Kept:
    """z_vis of every step in 8 bits, in files, as GGUF's Q8_0 keeps weights: blocks of 32 numbers with one scale in half precision, 1.06 bytes a number instead
    of 2. What all tokens share is taken off before and put back after: it is most of a token and would eat the 8 bits. For ViT-L: jepa.cpp found that Q8_0
    of the *weights* changes no result; of the features it is tried on the made-up arm only (README.md)"""
    BLOCK = 32

    def __init__(self, path, n, tokens, dim, shared):
        self.shape, self.shared, self.wide = (n, tokens, dim), shared.cpu(), -(-dim // self.BLOCK) * self.BLOCK
        self.files = path, path + ".scale"
        self.q = np.lib.format.open_memmap(self.files[0], "w+", np.int8, (n, tokens, self.wide))
        self.scale = np.lib.format.open_memmap(self.files[1], "w+", np.float16, (n, tokens, self.wide // self.BLOCK))

    def __len__(self):
        return self.shape[0]

    def put(self, i, z):
        x = F.pad(z.cpu() - self.shared, (0, self.wide - self.shape[2])).unflatten(-1, (-1, self.BLOCK))
        scale = (x.abs().amax(-1) / 127).half()
        self.scale[i:i + len(z)] = scale.numpy()
        self.q[i:i + len(z)] = (x / scale.float().clamp(min=1e-7)[..., None]).round().clamp(-127, 127).flatten(-2).to(torch.int8).numpy()

    def __getitem__(self, ids):
        x = torch.from_numpy(self.q[ids]).float().unflatten(-1, (-1, self.BLOCK)) * torch.from_numpy(self.scale[ids]).float()[..., None]
        return (x.flatten(-2)[..., :self.shape[2]] + self.shared).numpy()


class Steps:
    """every step of the episodes as one example: the clip, q, text, and the next `chunk` actions"""

    def __init__(self, eps, words, chunk):
        self.eps = eps
        self.at = np.array([(i, t) for i, ep in enumerate(eps) for t in range(len(ep["q"]))])
        self.q = torch.from_numpy(np.concatenate([ep["q"] for ep in eps])).to(DEV)
        self.actions = torch.from_numpy(np.concatenate([ep["action"] for ep in eps])).to(DEV)
        texts = sorted({ep["text"] for ep in eps})
        self.e, self.m = pad([words(t) for t in texts])
        self.text = torch.tensor([texts.index(eps[i]["text"]) for i, _ in self.at], device=DEV)
        ends = np.cumsum([len(ep["q"]) for ep in eps])
        end = torch.from_numpy(ends[self.at[:, 0]]).to(DEV)
        n = torch.arange(len(self.at), device=DEV)[:, None] + torch.arange(chunk, device=DEV)
        self.valid = (n < end[:, None]).float()
        self.a = self.actions[torch.minimum(n, end[:, None] - 1)]
        self.z = None

    def clips(self, ids):
        out = []
        for i, t in self.at[ids]:
            f = self.eps[i]["frames"]
            out.append(f[[max(0, t - k) for k in range(CLIP - 1, -1, -1)]])
        return torch.from_numpy(np.stack(out))

    def remember(self, encoder, path, store="half"):
        """the encoder is frozen, so each picture goes through it once; half precision or 8 bits (Kept), in a file"""
        if store == "q8":
            some = encode(encoder, self.clips(np.linspace(0, len(self.at) - 1, min(256, len(self.at))).astype(int)))
            z = Kept(path, len(self.at), encoder.tokens, encoder.dim, some.mean((0, 1)))
        else:
            z = np.lib.format.open_memmap(path, "w+", np.float16, (len(self.at), encoder.tokens, encoder.dim))
        for i in range(0, len(z), 256):
            got = encode(encoder, self.clips(np.arange(i, min(i + 256, len(z)))))
            if store == "q8":
                z.put(i, got)
            else:
                z[i:i + 256] = got.half().cpu().numpy()
        self.z = z
        return self

    def batch(self, ids, encoder=None):
        t = torch.from_numpy(ids).to(DEV)
        z = torch.from_numpy(self.z[ids]).to(DEV).float() if encoder is None else encoder(self.clips(ids))
        k = self.text[t]
        return z, self.e[k], self.m[k], self.q[t], self.a[t], self.valid[t]


def fit(policy, train, steps, batch=64, lr=1e-3, bridge_lr=5e-4, encoder=None, seed=0, log=print, name="train"):
    """the new adapters learn more slowly than the head; an encoder given here has LoRA parameters, everything else in it stays frozen"""
    rng = np.random.default_rng(seed)
    new = list(policy.bridge.parameters())
    ids = {id(p) for p in new}
    groups = [{"params": new, "lr": bridge_lr}, {"params": [p for p in policy.parameters() if id(p) not in ids], "lr": lr}]
    extra = [p for p in encoder.parameters() if p.requires_grad] if encoder is not None else []
    if extra:
        groups.append({"params": extra, "lr": bridge_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 100, 0.5 * (1 + math.cos(math.pi * s / steps)) + 0.01))
    policy.train()
    t0, mean = time.time(), None
    for s in range(steps):
        loss = policy.loss(*train.batch(np.sort(rng.integers(len(train.at), size=batch)), encoder))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step()
        plan.step()
        mean = loss.item() if mean is None else 0.98 * mean + 0.02 * loss.item()
        if s % 500 == 0 or s == steps - 1:
            log("%s %5d  loss %.3f  %4.0f s" % (name, s, mean, time.time() - t0))
    policy.eval()
    return mean


@torch.no_grad()
def error(policy, val, encoder=None, batch=256):
    """mean absolute error of the predicted chunk on demonstrations not trained on, and that of always giving the mean action"""
    got = base = n = 0.0
    for i in range(0, len(val.at), batch):
        z, e, m, q, a, valid = val.batch(np.arange(i, min(i + batch, len(val.at))), encoder)
        got += ((policy.act(z, e, m, q) - a).abs().mean(-1) * valid).sum().item()
        base += ((policy.a_mean - a).abs().mean(-1) * valid).sum().item()
        n += valid.sum().item()
    return {"action error": got / n, "action error of the mean action": base / n}


@torch.no_grad()
def drive(policy, encoder, words, n=100, replan=5, seed=1000, phrase=toy.PHRASES[0]):
    """closed loop on n new scenes per colour. Success: the tip is on the named block at the end of the episode"""
    torch.manual_seed(seed)
    want = np.repeat(np.arange(3), n)
    q, blocks = toy.scenes(np.random.default_rng(seed), 3 * n)
    e, m = pad([words(phrase % toy.COLORS[k]) for k in want])
    before = toy.render(q, blocks)
    for t in range(toy.LENGTH):
        now = toy.render(q, blocks)
        if t % replan == 0:
            z = encode(encoder, torch.from_numpy(np.stack([before, now], 1)))
            chunk = policy.act(z, e, m, torch.from_numpy(q.astype(np.float32)).to(DEV)).cpu().numpy()
        before, q = now, toy.move(q, chunk[:, t % replan])
    d = np.linalg.norm(toy.joints(q)[1][:, None] - blocks, axis=-1)
    hit = d < toy.REACH
    right = hit[np.arange(3 * n), want]
    return {"success": right.mean().item(), "wrong block": (hit.any(1) & ~right).mean().item(), "episodes": 3 * n}


def save(path, policy, **more):
    torch.save({"args": policy.args, "state": policy.state_dict(), **more}, path)


def load_policy(path):
    ck = torch.load(path, map_location=DEV, weights_only=True)
    policy = Policy(**ck["args"]).to(DEV).eval()
    policy.load_state_dict(ck["state"])
    return policy, ck


def new_policy(encoder, words, data, head, chunk, drop=(), seed=0):
    torch.manual_seed(seed)
    policy = Policy(encoder.tokens, encoder.side, encoder.dim, words.dim, data.q.shape[1], data.a.shape[-1], chunk, head, drop=drop).to(DEV)
    some = np.arange(0, len(data.at), max(1, len(data.at) // 1000))
    policy.scale(data.batch(some, encoder if data.z is None else None)[0], data.q, data.actions)
    return policy


def loudness(policy, encoder, data):
    """norms of the three inputs as they come, and after their adapters"""
    z, e, m, q = data.batch(np.arange(0, len(data.at), max(1, len(data.at) // 64)), encoder if data.z is None else None)[:4]
    b = policy.bridge
    with torch.no_grad():
        return {"raw": {"z_vis": norms(z)["mean"], "e_txt": norms(e[m])["mean"], "q_t": norms(q)["mean"]},
                "after the adapters": {"z_vis": norms(b.vis((z - policy.z_mean) / policy.z_std))["mean"], "e_txt": norms(b.txt(e)[m])["mean"],
                                       "q_t": norms(b.q((q - policy.q_mean) / policy.q_std))["mean"]}}


# ---- planner and executor

def contract(ck, words):
    """what the executor of the made-up arm accepts; a real robot needs its own numbers here"""
    return a2a.Contract(ck["args"]["txt"], words.most, ck["text"], ck["args"]["actions"], toy.ACTION_SPACE, toy.FRAME, toy.DT,
                        max_horizon=10 * toy.LENGTH, max_action=toy.STEP)


def task(words, text, number, horizon=toy.LENGTH, **change):
    e = words(text)
    return a2a.Task(**{**dict(task_id="task-%s" % number, embedding=e, mask=np.ones(len(e), bool), space=words.id, horizon=horizon, dt=toy.DT,
                              confidence=1.0, fallback=np.zeros(2, np.float32), action_space=toy.ACTION_SPACE, frame=toy.FRAME,
                              sent=time.time()), **change})


def chunk_policy(policy, encoder):
    """observation (clip uint8, q) + task embedding -> chunk, as a2a.Executor wants it"""
    def run(observation, e, m):
        clip, q = observation
        z = encode(encoder, torch.from_numpy(clip[None]))
        return policy.act(z, torch.from_numpy(e[None]).float().to(DEV), torch.from_numpy(m[None]).to(DEV),
                          torch.from_numpy(np.asarray(q, np.float32)[None]).to(DEV))[0].cpu().numpy()
    return run


def agents(policy, ck, encoder, words, episodes=12, think=0.4, realtime=True, seed=2000, replan=5):
    """each episode: the planner thinks, sends a colour, and after half the way another one. The control loop keeps its rate meanwhile."""
    rng = np.random.default_rng(seed)
    q, blocks = toy.scenes(rng, episodes)
    ex = a2a.Executor(contract(ck, words), chunk_policy(policy, encoder), replan)
    ex.policy((np.zeros((CLIP, toy.SIZE, toy.SIZE, 3), np.uint8), q[0]), words("x"), np.ones(1, bool))   # warm up
    ticks, late, hits, states = [], 0, 0, []
    for i in range(episodes):
        first, second = rng.permutation(3)[:2]

        def plan(i=i, first=first, second=second):
            for k, color in enumerate((first, second)):
                time.sleep(think)
                ex.inbox.put(a2a.encode(task(words, toy.PHRASES[0] % toy.COLORS[color], "%d-%d" % (i, k))))
        planner = threading.Thread(target=plan)
        at, before = q[i:i + 1], toy.render(q[i:i + 1], blocks[i:i + 1])
        planner.start()
        due, end, spent = time.perf_counter(), False, 0
        while not end and spent < 20 * toy.LENGTH:
            t = time.perf_counter()
            now = toy.render(at, blocks[i:i + 1])
            action = ex.tick((np.concatenate([before, now]), at[0]))
            before, at = now, toy.move(at, action[None])
            ticks.append(time.perf_counter() - t)
            spent += 1
            while (back := ex.outbox.take()) is not None:
                back = a2a.decode(back)
                states.append(back.state)
                end = end or (back.state == "finished" and back.task_id.endswith("-1"))
            due += toy.DT
            if realtime:
                late += time.perf_counter() > due
                time.sleep(max(0, due - time.perf_counter()))
                due = max(due, time.perf_counter() - toy.DT)
        planner.join()
        hits += np.linalg.norm(toy.joints(at)[1][0] - blocks[i, second]) < toy.REACH
    ms = 1000 * np.array(ticks)
    return {"episodes": episodes, "ends on the second colour": hits / episodes, "messages": {s: states.count(s) for s in sorted(set(states))},
            "tick ms (median, 99 %, max)": [float(np.median(ms)), float(np.quantile(ms, 0.99)), float(ms.max())],
            "ticks": len(ticks), "ticks too late for %.0f Hz" % (1 / toy.DT): int(late)}


def follow(policy, ck, encoder, words, order, url=planner.URL, realtime=True, seed=3000, replan=5):
    """one free order: the language model picks the task while the control loop runs on; no answer, no task, the arm stays where it is"""
    q, blocks = toy.scenes(np.random.default_rng(seed), 1)
    ex = a2a.Executor(contract(ck, words), chunk_policy(policy, encoder), replan)
    tasks, out = [toy.PHRASES[0] % c for c in toy.COLORS], {"order": order, "task": None}

    def think():
        t = time.perf_counter()
        try:
            out["task"], out["confidence"] = planner.plan(order, tasks, url)
            if out["task"]:
                ex.inbox.put(a2a.encode(task(words, out["task"], "order", confidence=out["confidence"])))
        except planner.PlannerError as e:
            out["planner"] = str(e)
        out["seconds of thinking"] = time.perf_counter() - t
    thread = threading.Thread(target=think, daemon=True)
    before, start, waited = toy.render(q, blocks), q, 0
    thread.start()
    while True:
        t, over = time.perf_counter(), not thread.is_alive()
        now = toy.render(q, blocks)
        action = ex.tick((np.concatenate([before, now]), q[0]))
        before, q = now, toy.move(q, action[None])
        waited += ex.task is None and "state" not in out
        while (back := ex.outbox.take()) is not None:
            back = a2a.decode(back)
            out["state"], out["reason"] = back.state, back.reason
        if out.get("state") in ("finished", "rejected", "fallback") or (over and "state" not in out):
            break
        if realtime:
            time.sleep(max(0, toy.DT - (time.perf_counter() - t)))
    near = np.linalg.norm(toy.joints(q)[1] - blocks[0], axis=-1)
    out.update({"control ticks while it thought": int(waited), "moved": bool(np.abs(q - start).max() > 1e-6),
                "touches": toy.COLORS[near.argmin()] if near.min() < toy.REACH else None})
    return out


# ---- 4. later: predictor and LoRA

class Block(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        s1, k1, g1, s2, k2, g2 = self.ada(c)[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + k1) + s1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        return x + g2 * self.mlp(self.n2(x) * (1 + k2) + s2)


class Predictor(nn.Module):
    """z_vis and q now, and the next k actions -> z_vis and q after them. The actions steer every block through AdaLN."""

    def __init__(self, tokens, side, vis, joints, actions, k, d=128, layers=3):
        super().__init__()
        self.inp, self.out = nn.Linear(vis, d), nn.Linear(d, vis)
        self.place = nn.Parameter(places(tokens, side, d))
        self.cond = nn.Sequential(nn.Linear(k * actions + joints, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.turn = nn.Linear(k * actions + joints, joints)
        nn.init.zeros_(self.out.weight)      # starts as "nothing changes"
        nn.init.zeros_(self.out.bias)

    def forward(self, z, q, a):
        given = torch.cat([a.flatten(1), q], -1)
        c, x = self.cond(given), self.inp(z) + self.place
        for b in self.blocks:
            x = b(x, c)
        return z + self.out(self.norm(x)), q + self.turn(given)

    def rollout(self, z, q, chunks):
        out = []
        for a in chunks.unbind(1):
            z, q = self(z, q, a)
            out.append((z, q))
        return out


def predictor(encoder, steps=2000, videos=1500, k=4, hops=3, batch=64, seed=0, log=print):
    """trained on videos without a task; judged on new ones against "nothing changes" and against wrong actions"""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    def data(n):
        f, q, a = toy.play(rng, n, k * hops + 2)
        at = 1 + k * np.arange(hops + 1)
        z = torch.stack([encode(encoder, torch.from_numpy(f[:, [t - 1, t]])) for t in at], 1)
        a = torch.from_numpy(np.stack([a[:, t:t + k] for t in at[:-1]], 1).astype(np.float32)).to(DEV)
        return z, torch.from_numpy(q[:, at].astype(np.float32)).to(DEV), a
    z, q, a = data(videos)
    zv, qv, av = data(300)
    zm, zs, am, sd, qm, qs = z.mean((0, 1, 2)), z.std((0, 1, 2)) + 1e-6, a.mean((0, 1, 2)), a.std((0, 1, 2)), q.mean((0, 1)), q.std((0, 1))
    z, zv, a, av, q, qv = (z - zm) / zs, (zv - zm) / zs, (a - am) / sd, (av - am) / sd, (q - qm) / qs, (qv - qm) / qs
    net = Predictor(z.shape[2], encoder.side, z.shape[3], q.shape[-1], a.shape[-1], k).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 100, 0.5 * (1 + math.cos(math.pi * s / steps)) + 0.01))
    t0 = time.time()
    for s in range(steps):
        i = torch.from_numpy(rng.integers(len(z), size=batch)).to(DEV)
        j = int(rng.integers(hops))          # one true step, and a rollout from its own predictions
        one, turn = net(z[i, j], q[i, j], a[i, j])
        loss = F.l1_loss(one, z[i, j + 1]) + F.mse_loss(turn, q[i, j + 1])
        for h, (zz, qq) in enumerate(net.rollout(z[i, 0], q[i, 0], a[i])):
            loss = loss + (F.l1_loss(zz, z[i, h + 1]) + F.mse_loss(qq, q[i, h + 1])) / hops
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if s % 500 == 0 or s == steps - 1:
            log("predictor %5d  loss %.3f  %4.0f s" % (s, loss.item(), time.time() - t0))
    net.eval()
    with torch.no_grad():
        true, wrong = net.rollout(zv[:, 0], qv[:, 0], av), net.rollout(zv[:, 0], qv[:, 0], av.roll(1, 0))
        rows = [{"steps ahead": k * (h + 1), "nothing changes": F.l1_loss(zv[:, 0], zv[:, h + 1]).item(),
                 "predicted": F.l1_loss(true[h][0], zv[:, h + 1]).item(), "predicted with wrong actions": F.l1_loss(wrong[h][0], zv[:, h + 1]).item()}
                for h in range(hops)]
        tries, right = 16, 0               # which of 16 action sequences leads to this picture?
        for i in range(len(zv)):
            c = [i] + [(i + 1 + r) % len(zv) for r in range(tries - 1)]
            end = net.rollout(zv[i, 0].expand(tries, -1, -1), qv[i, 0].expand(tries, -1), av[c])[-1][0]
            right += (end - zv[i, -1]).abs().mean((1, 2)).argmin().item() == 0
    state = {"state": net.state_dict(), "k": k, "encoder": encoder.id, "z": [zm, zs], "a": [am, sd], "q": [qm, qs]}
    return {"error": rows, "finds the right one of 16 action sequences": right / len(zv), "by chance": 1 / tries}, state


class World:
    """the trained predictor as a model of what actions do, and the search for actions that lead to a goal picture"""

    def __init__(self, state, encoder):
        w = state["state"]
        self.k, self.z, self.a, self.q = state["k"], state["z"], state["a"], state["q"]
        given, joints = w["turn.weight"].shape[1], w["turn.weight"].shape[0]
        self.net = Predictor(w["place"].shape[0], encoder.side, w["inp.weight"].shape[1], joints, (given - joints) // self.k, self.k).to(DEV).eval()
        self.net.load_state_dict(w)

    @torch.no_grad()
    def cost(self, z, q, goal, actions):
        """how far the last predicted picture of each candidate is from the goal. All candidates go through the predictor together"""
        n = len(actions)
        a = ((actions - self.a[0]) / self.a[1]).unflatten(1, (-1, self.k))
        end = self.net.rollout(z.expand(n, -1, -1), q.expand(n, -1), a)[-1][0]
        return (end - goal).abs().mean((1, 2))

    @torch.no_grad()
    def search(self, z, q, goal, hops=3, tries=128, best=12, rounds=6, keep_mean=0.25, keep_spread=0.5, limit=toy.STEP, seed=0, start=None):
        """the cross-entropy method as in V-JEPA 2-AC and jepa.cpp: draw actions, take the best, draw around those. Two details from there: mean and spread
        move with a momentum, and the spread of the best is the unbiased one (n - 1). z, q, goal: one scene, scaled as in training"""
        rng = torch.Generator(DEV).manual_seed(seed)
        mean = torch.zeros(hops * self.k, len(self.a[0]), device=DEV) if start is None else start.clone()
        spread = torch.full_like(mean, limit)
        # The arm moves smoothly, and so were the videos the predictor learned from: one draw for each hop, not for each step
        for _ in range(rounds):
            noise = torch.randn(tries, hops, mean.shape[1], device=DEV, generator=rng).repeat_interleave(self.k, 1)
            actions = (mean + spread * noise).clamp(-limit, limit)
            top = actions[self.cost(z, q, goal, actions).topk(best, largest=False).indices]
            mean = keep_mean * mean + (1 - keep_mean) * top.mean(0)
            if best > 1:
                spread = keep_spread * spread + (1 - keep_spread) * top.std(0)
        return mean


@torch.no_grad()
def reach(world, encoder, scenes=60, seed=4000, way="search", **how):
    """closed loop: the goal is a picture of the arm on one of the blocks; after every hop the arm looks and searches again. way: also "random" (as large
    actions, drawn) and "once" (the best of as many random candidates, without the rounds): what the search has to beat"""
    rng = np.random.default_rng(seed)
    q, blocks = toy.scenes(rng, scenes)
    target = blocks[np.arange(scenes), rng.integers(3, size=scenes)]
    see = lambda before, now: (encode(encoder, torch.from_numpy(np.stack([before, now], 1))) - world.z[0]) / world.z[1]
    end = toy.render(toy.inverse(target), blocks)
    goal, before, plans, spent = see(end, end), toy.render(q, blocks), [None] * scenes, 0.0
    first = np.linalg.norm(toy.joints(q)[1] - target, axis=-1)
    k, hops = world.k, how.get("hops", 3)
    for t in range(0, toy.LENGTH, k):
        now = toy.render(q, blocks)
        began = time.perf_counter()
        if way == "random":
            a = np.repeat(rng.uniform(-toy.STEP, toy.STEP, (scenes, 1, 2)), k, 1)
        else:
            z, state = see(before, now), (torch.from_numpy(q.astype(np.float32)).to(DEV) - world.q[0]) / world.q[1]
            for i in range(scenes):
                more = dict(how, rounds=1, best=1, keep_mean=0.0, tries=how.get("tries", 128) * how.get("rounds", 6)) if way == "once" else how
                # goes on from the rest of the last plan
                rest = None if plans[i] is None or way == "once" else torch.cat([plans[i][k:], plans[i][-k:]])
                plans[i] = world.search(z[i:i + 1], state[i:i + 1], goal[i:i + 1], seed=1000 * t + i, start=rest, **more)
            a = np.stack([p[:k].cpu().numpy() for p in plans])
        spent += time.perf_counter() - began
        for s in range(k):
            before, q = toy.render(q, blocks), toy.move(q, a[:, s])
    far = np.linalg.norm(toy.joints(q)[1] - target, axis=-1)
    return {"success": float((far < toy.REACH).mean()), "tip to goal at the start": float(first.mean()), "at the end": float(far.mean()), "scenes": scenes,
            "ms for one plan": 1000 * spent / (scenes * len(range(0, toy.LENGTH, k)))}


class LoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.base, self.scale = linear, alpha / rank
        self.down = nn.Parameter(torch.randn(rank, linear.in_features, device=linear.weight.device) / linear.in_features ** 0.5)
        self.up = nn.Parameter(torch.zeros(linear.out_features, rank, device=linear.weight.device))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.down), self.up) * self.scale


def add_lora(encoder, rank=8, alpha=16):
    """on query and value of every encoder layer; all weights of the encoder stay as they are"""
    for layer in encoder.net.layer:
        for name in ("query", "value"):
            setattr(layer.attention, name, LoRA(getattr(layer.attention, name), rank, alpha))
    return encoder


def lora_state(encoder):
    """only the added weights: they go into the policy file, the encoder's own stay where they are"""
    return {k: v for k, v in encoder.state_dict().items() if k.endswith((".down", ".up"))}


def lora(policy, encoder, words, train, steps=400, batch=64, val=None, log=print):
    """LoRA + policy against the same extra training of the policy alone, both from the same trained policy"""
    out, keep = {}, {}
    for name in ("policy only", "lora + policy"):
        p, e = copy.deepcopy(policy), copy.deepcopy(encoder)
        torch.manual_seed(0)
        if name != "policy only":
            add_lora(e)
        fit(p, train, steps, batch, 1e-4, 1e-4, e, log=log, name=name)
        out[name] = error(p, val, e) if val is not None else {}
        if words is not None:
            out[name].update(drive(p, e, words))
        keep[name] = (p, e)
    return out, keep["lora + policy"]


# ---- command line

def split(eps, seed=0):
    """a tenth of the episodes for checking"""
    order = np.random.default_rng(seed).permutation(len(eps))
    n = max(1, len(eps) // 10)
    return [eps[i] for i in order[n:]], [eps[i] for i in order[:n]]


def episodes(a):
    return load_demos(a.data) if a.data else toy.demos(np.random.default_rng(a.seed), a.demos)


def show(title, d):
    print("\n%s\n%s" % (title, json.dumps(d, indent=2)), flush=True)


def ready(a):
    """the order of the plan: predictor and LoRA only after a policy that works"""
    path = a.policy or os.path.join(a.out, "policy.pt")
    if not os.path.exists(path):
        raise SystemExit("no policy at %s: run \"train\" first" % path)
    policy, ck = load_policy(path)
    good = ck["result"].get("success")
    if not a.force and (good is None or good < WORKS):
        raise SystemExit("the policy %s; %s comes after one that reaches %.0f %% (--force: do it anyway)"
                         % ("was never tested in a closed loop" if good is None else "reaches its goal in %.0f %%" % (100 * good), a.command, 100 * WORKS))
    return policy, ck


def matching(a, ck):
    """encoder and text encoder the policy was trained with"""
    # LoRA's weights train, and that wants full precision
    enc = load_encoder(a.encoder or ck["encoder_name"], ck["pool"], "off" if "lora" in ck or a.command == "lora" else a.half)
    if enc.id != ck["encoder"]:
        raise SystemExit("this is not the encoder the policy was trained with (%s, policy: %s)" % (enc.id, ck["encoder"]))
    if "lora" in ck:
        left = add_lora(enc).load_state_dict(ck["lora"], strict=False)
        assert not left.unexpected_keys
    w = text_encoder(ck["text_name"])
    if w.id != ck["text"]:
        raise SystemExit("this is not the text encoder the policy was trained with (%s, policy: %s)" % (w.id, ck["text"]))
    return enc, w


def cmd_plan(a):
    path = os.path.join(a.out, "predictor.pt")
    if not os.path.exists(path):
        raise SystemExit("no predictor at %s: run \"predictor\" first" % path)
    state = torch.load(path, map_location=DEV, weights_only=True)
    enc = load_encoder(a.encoder or os.path.join(a.out, "encoder"), a.pool, a.half)
    if enc.id != state["encoder"]:
        raise SystemExit("this is not the encoder the predictor was trained with (%s, predictor: %s)" % (enc.id, state["encoder"]))
    world = World(state, enc)
    show("plan", {way: reach(world, enc, a.scenes, way=way) for way in ("search", "once", "random")})


def cmd_train(a):
    enc, words = load_encoder(a.encoder or os.path.join(a.out, "encoder"), a.pool, a.half), text_encoder(a.text)
    tr, va = split(episodes(a))
    train, val = Steps(tr, words, a.chunk), Steps(va, words, a.chunk)
    files = [os.path.join(a.out, f) for f in ("latents-train.npy", "latents-val.npy")]
    try:
        train.remember(enc, files[0], a.store)
        val.remember(enc, files[1], a.store)
        policy = new_policy(enc, words, train, a.head, a.chunk, a.drop, a.seed)
        fit(policy, train, a.steps or 5000, seed=a.seed)
        result = error(policy, val)
        if not a.data:
            result.update(drive(policy, enc, words, a.scenes))
        result["norms"] = loudness(policy, enc, val)
    finally:
        train.z = val.z = None
        for f in files + [f + ".scale" for f in files]:
            if os.path.exists(f):
                os.remove(f)
    save(os.path.join(a.out, "policy.pt"), policy, result=result, encoder=enc.id, encoder_name=a.encoder or os.path.join(a.out, "encoder"),
         pool=a.pool, text=words.id, text_name=a.text)
    show("policy (%s)" % a.head, result)


def cmd_inspect(a):
    enc, words = load_encoder(a.encoder or os.path.join(a.out, "encoder"), a.pool), text_encoder(a.text)
    data = Steps(split(episodes(a))[1], words, a.chunk)
    clips = data.clips(np.arange(0, len(data.at), max(1, len(data.at) // 64))[:64])
    log = look(enc, clips)
    if a.half == "on" or a.half == "auto" and DEV == "cuda":    # compared on these pictures, and timed both ways
        log["ms per clip in full precision"], log["half precision"] = log["ms per clip"], halve(enc, clips[:8])
        log["ms per clip"] = look(enc, clips)["ms per clip"]
    log["norms"] = loudness(new_policy(enc, words, data, "act", a.chunk), enc, data)
    log["encoder"], log["text encoder"] = enc.id, words.id
    log["control rate one look per chunk allows, Hz"] = 1000 * a.replan / log["ms per clip"]
    show("z_vis", log)
    with open(os.path.join(a.out, "inspect.json"), "w") as f:
        json.dump(log, f, indent=2)


def cmd_all(a):
    """every step in the order of the plan, with controls. What OUT/report.json already has is not done again."""
    file = os.path.join(a.out, "report.json")
    report = {"device": DEV, "threads": torch.get_num_threads(), "demonstrations per task": a.demos, "policy steps": a.steps or 5000}
    if os.path.exists(file):
        with open(file) as f:
            report = json.load(f)

    def step(key, work):
        if key not in report:
            t = time.time()
            report[key] = work()
            report.setdefault("minutes", {})[key] = round((time.time() - t) / 60, 1)
            show(key, report[key])
            with open(file, "w") as f:
                json.dump(report, f, indent=2)
        return report[key]
    path, words = os.path.join(a.out, "encoder"), Words()
    step("pretrain", lambda: pretrain(path, a.pretrain_steps))
    encs = {"jepa": load_encoder(path), "random": load_encoder("random")}
    tr, va = split(toy.demos(np.random.default_rng(0), a.demos))
    val = Steps(va, words, a.chunk)
    clips = val.clips(np.arange(0, len(val.at), max(1, len(val.at) // 64))[:64])
    cache = {}

    def data(enc, part=1):
        """the training examples with their z_vis; part: only every part-th demonstration"""
        if enc not in cache:
            cache.clear()
            cache[enc] = Steps(tr, words, a.chunk).remember(encs[enc], os.path.join(a.out, "z-train.npy")), \
                Steps(va, words, a.chunk).remember(encs[enc], os.path.join(a.out, "z-val.npy"))
        if part == 1:
            return cache[enc]
        return Steps(tr[::part], words, a.chunk).remember(encs[enc], os.path.join(a.out, "z-part.npy")), cache[enc][1]

    def one(head="act", enc="jepa", drop=(), part=1, main=False):
        train, check = data(enc, part)
        policy = new_policy(encs[enc], words, train, head, a.chunk, drop)
        fit(policy, train, a.steps or 5000, name=head)
        r = {**error(policy, check), **drive(policy, encs[enc], words, a.scenes)}
        r["success, wording never seen"] = drive(policy, encs[enc], words, a.scenes, phrase=toy.UNSEEN)["success"]
        if main:
            r["norms"] = loudness(policy, encs[enc], check)
            save(os.path.join(a.out, "policy.pt"), policy, result=r, encoder=encs[enc].id, encoder_name=path, pool=1, text=words.id, text_name="words")
        return r
    for name, enc in encs.items():
        step("z_vis, %s encoder" % name, lambda: look(enc, clips))
    step("act", lambda: one(main=True))
    step("flow", lambda: one("flow"))
    for d in ("txt", "vis", "q"):
        step("act without " + d, lambda: one(drop=(d,)))
    step("act, a tenth of the demonstrations", lambda: one(part=10))
    step("act, untrained encoder", lambda: one(enc="random"))
    step("act, untrained encoder, a tenth of the demonstrations", lambda: one(enc="random", part=10))
    policy, ck = load_policy(os.path.join(a.out, "policy.pt"))
    step("success by actions per look", lambda: {str(n): drive(policy, encs["jepa"], words, a.scenes, n)["success"] for n in (1, 5, 10)})
    step("agents", lambda: agents(policy, ck, encs["jepa"], words))
    ready(a)

    def ahead():
        res, state = predictor(encs["jepa"], a.predictor_steps)
        torch.save(state, os.path.join(a.out, "predictor.pt"))
        return res
    step("predictor", ahead)
    step("lora", lambda: lora(policy, encs["jepa"], words, Steps(tr, words, a.chunk), a.lora_steps, val=Steps(va[:100], words, a.chunk))[0])
    cache.clear()
    for f in glob.glob(os.path.join(a.out, "z-*.npy")):
        os.remove(f)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("inspect", "pretrain", "train", "agents", "predictor", "plan", "lora", "all"))
    p.add_argument("--out", default="runs/jepa_vla", help="folder for encoder, policy and reports")
    p.add_argument("--encoder", help="folder or Hugging Face name of a V-JEPA 2 model; random: untrained (default: OUT/encoder)")
    p.add_argument("--pool", type=int, default=1, help="average N x N patches of z_vis: fewer tokens, smaller cache")
    p.add_argument("--half", choices=("auto", "on", "off"), default="auto", help="encoder in half precision, if it then sees the same (auto: on a card)")
    p.add_argument("--store", choices=("half", "q8"), default="half", help="train: z_vis of every step in a file in half precision, or in 8 bits: 47 %% less disk")
    p.add_argument("--text", default="words", help="text encoder: words (made up), or folder/Hugging Face name of SigLIP, CLIP or a language model")
    p.add_argument("--data", help="folder with own demonstrations (.npz)")
    p.add_argument("--demos", type=int, default=1000, help="made-up demonstrations per task")
    p.add_argument("--head", choices=("act", "flow"), default="act")
    p.add_argument("--chunk", type=int, default=10, help="actions predicted at once")
    p.add_argument("--replan", type=int, default=5, help="actions carried out before looking again")
    p.add_argument("--drop", action="append", default=[], choices=("vis", "txt", "q"), help="leave an input out (control)")
    p.add_argument("--steps", type=int, help="training steps")
    p.add_argument("--scenes", type=int, default=100, help="closed-loop test scenes per colour")
    p.add_argument("--policy", help="policy file (default: OUT/policy.pt)")
    p.add_argument("--order", help="agents: a free order for the language model that plans (planner.py), e.g. on \"bun-engine start rusting\"")
    p.add_argument("--planner", default=planner.URL, metavar="URL", help="agents --order: its server (%(default)s)")
    p.add_argument("--force", action="store_true", help="predictor, lora: also after a policy that does not work")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain-steps", type=int, default=1000)
    p.add_argument("--predictor-steps", type=int, default=2000)
    p.add_argument("--lora-steps", type=int, default=400)
    a = p.parse_args(argv)
    if not 1 <= a.replan <= a.chunk:
        p.error("--replan must be between 1 and --chunk")
    os.makedirs(a.out, exist_ok=True)
    if a.command == "pretrain":
        return show("pretrain", pretrain(os.path.join(a.out, "encoder"), a.steps or a.pretrain_steps, seed=a.seed))
    if a.command in ("inspect", "train", "all"):
        return {"inspect": cmd_inspect, "train": cmd_train, "all": cmd_all}[a.command](a)
    if a.data and a.command in ("agents", "predictor", "plan"):
        p.error("%s runs on the made-up arm only" % a.command)
    if a.command == "plan":
        return cmd_plan(a)
    if a.command == "agents":
        policy, ck = load_policy(a.policy or os.path.join(a.out, "policy.pt"))
        if a.order:
            return show("agents", follow(policy, ck, *matching(a, ck), a.order, a.planner, replan=a.replan))
        return show("agents", agents(policy, ck, *matching(a, ck), replan=a.replan))
    policy, ck = ready(a)
    if "lora" in ck:
        p.error("%s starts from a policy without LoRA" % a.command)
    enc, words = matching(a, ck)
    if a.command == "predictor":
        res, state = predictor(enc, a.steps or a.predictor_steps, seed=a.seed)
        torch.save(state, os.path.join(a.out, "predictor.pt"))
        return show("predictor", res)
    tr, va = split(episodes(a))
    res, (p2, e2) = lora(policy, enc, None if a.data else words, Steps(tr, words, policy.chunk), a.steps or a.lora_steps, val=Steps(va, words, policy.chunk))
    save(os.path.join(a.out, "policy-lora.pt"), p2, result=res["lora + policy"], encoder=enc.id, encoder_name=ck["encoder_name"], pool=ck["pool"],
         text=ck["text"], text_name=ck["text_name"], lora=lora_state(e2))
    show("lora", res)


if __name__ == "__main__":
    main()
