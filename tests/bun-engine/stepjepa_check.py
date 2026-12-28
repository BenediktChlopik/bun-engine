#!/usr/bin/env python3
"""research_notes/stepjepa/stepjepa.py on small made-up data, on the CPU (skipped without torch and transformers)

  the tasks say what they claim; the masks let each part see only what it may; cached inference does what the training passes do;
  the losses fall in a short training
"""
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT + "/research_notes/stepjepa")

try:
    import torch
    import transformers  # noqa: F401
except ImportError as e:
    print("[PASS] stepjepa (skipped: %s)" % e)
    sys.exit(0)

import stepjepa as S  # noqa: E402

OK = True


def check(name, good, detail=""):
    global OK
    OK = OK and bool(good)
    print("[%s] %s%s" % ("PASS" if good else "FAIL", name, "" if good else "\n" + str(detail)), flush=True)


def close(a, b, atol=1e-4):
    return a.shape == b.shape and torch.allclose(a, b, atol=atol, rtol=0)


def task_checks():
    rng = random.Random(5)
    good = []
    for depth in (1, 3, 6):
        for _ in range(50):
            e = S.chain_task(rng, depth)
            x = int(re.match(r"x = (\d)", e["prompt"]).group(1))
            values = []
            for op, n in re.findall(r"(add|sub|mul) (\d) \.", e["prompt"]):
                x = S.OPS[op](x, int(n)) % 10
                values.append("x = %d ." % x)
            good.append(values == e["steps"] and len(values) == depth and e["answer"] == str(x))
    check("chain: the steps and the answer are what the operations give", all(good))
    good = []
    for depth in (1, 3, 6, 10):
        for _ in range(50):
            e = S.pronto_task(rng, depth)
            rules = dict(re.findall(r"every (\w+) is a (\w+) \.", e["prompt"]))
            name, kind = re.search(r"\. (\w+) is a (\w+) \. is", e["prompt"]).groups()
            goal = re.search(r"is (\w+) a (\w+) \?$", e["prompt"]).group(2)
            seen = []
            while kind in rules:
                kind = rules[kind]
                seen.append(kind)
            good.append(e["steps"] == ["%s is a %s ." % (name, k) for k in seen] and len(seen) == depth and e["answer"] == ("true" if goal in seen else "false"))
    check("pronto: the steps follow the rules, the answer says whether the goal is reached", all(good))
    tok = S.Words()
    texts = [t for f in (S.chain_task, S.pronto_task) for e in [f(rng, 4) for _ in range(30)] for t in [e["prompt"], e["answer"]] + e["steps"]] + [S.START]
    check("words: every text of the tasks has numbers and comes back", all(tok.decode(tok.encode(t)) == t for t in texts))


def model_of(seed=0, **kw):
    torch.manual_seed(seed)
    tok = S.Words()
    return S.StepJEPA(S.tiny_backbone(len(tok), 64, 2), **kw).eval(), tok


def mask_checks():
    m, tok = model_of(1)
    rng = random.Random(2)
    data = S.batch(tok, [S.chain_task(rng, 3) for _ in range(2)])
    x, xm, s, sm = (data[n] for n in ("x", "xm", "s", "sm"))
    with torch.no_grad():
        z = m.encode(s.flatten(0, 1), sm.flatten(0, 1)).reshape(2, 4, m.k, -1)
        check("shapes: k latent vectors of size d for each step, zero mean, unit variance", z.shape == (2, 4, 2, 64)
              and close(z.mean(-1), torch.zeros(2, 4, 2), 1e-5) and close(z.var(-1, unbiased=False), torch.ones(2, 4, 2), 1e-3))
        guess, stop = m.predict(x, xm, z[:, :3])
        check("shapes: one predicted step and one halting logit for each step", guess.shape == (2, 3, 2, 64) and stop.shape == (2, 3))
        for j in range(3):
            other = z[:, :3].clone()
            other[:, j] = torch.randn_like(other[:, j])
            changed = [not close(a, b, 1e-6) for a, b in zip(m.predict(x, xm, other)[0].unbind(1), guess.unbind(1))]
            # committed index j is z_j: predicted steps 1..j (indices below j) may not see it, the later ones do
            check("predictor: latent step %d reaches the steps after it and no earlier one" % j, changed == [i >= j for i in range(3)], changed)
        longer = S.batch(tok, [S.chain_task(rng, 6)])["x"]
        pad = longer.shape[1] - x.shape[1]
        wide = torch.cat([x[:1], torch.full((1, pad), tok.pad)], 1)
        wm = torch.cat([xm[:1], torch.zeros(1, pad, dtype=torch.bool)], 1)
        check("predictor: padding after a prompt changes nothing", pad > 0 and close(m.predict(wide, wm, z[:1, :3])[0], guess[:1]))
        a = m.answer_logits(x, xm, guess, data["y"])
        check("readout: logits for each token of the answer", a.shape == (2, data["y"].shape[1], len(tok)))
        check("readout: padding after a prompt changes nothing", close(m.answer_logits(wide, wm, guess[:1], data["y"][:1]), a[:1]))
        labels = s[:, 1]
        check("decoder: logits for each token of a step", m.decode_logits(z[:, 1], labels).shape == (2, labels.shape[1], len(tok)))
        a1 = m.answer_logits(x, xm, guess, data["y"], drop=0.999999)
        check("readout: dropping the prompt changes the answer logits", not close(a1, a))


def cache_checks():
    m, tok = model_of(3)
    with torch.no_grad():
        m.halt.weight.zero_()
        m.halt.bias.fill_(-20)  # never stop by itself
    rng = random.Random(4)
    e = S.chain_task(rng, 3)
    data = S.batch(tok, [e])
    start = torch.tensor([tok.encode(S.START) + [tok.eos]])
    r = m.infer(data["x"], start, tok.eos, max_steps=4, most=5)
    check("inference: stops at the cap when the halting head never fires", r["steps"] == 4 and r["z"].shape == (4, 2, 64))
    with torch.no_grad():
        z0 = m.encode(start, torch.ones_like(start, dtype=torch.bool))
        committed = torch.cat([z0[None], r["z"][None, :-1]], 1)
        guess, _ = m.predict(data["x"], data["xm"], committed)
    check("inference: the cached loop predicts what one training pass over all steps predicts", close(guess[0], r["z"]), (guess[0] - r["z"]).abs().max())
    said = r["answer"] + ([tok.eos] if len(r["answer"]) < 5 else [])
    with torch.no_grad():
        logits = m.answer_logits(data["x"], data["xm"], r["z"][None], torch.tensor([said]))
    check("inference: the cached readout says what the training pass says", logits.argmax(-1)[0].tolist() == said, (logits.argmax(-1)[0].tolist(), said))
    n_answer = len(said)
    check("inference: passes as the paper counts them (z0, 2 per step, 1 per answer token)", r["passes"] == 1 + 4 * 2 + n_answer, (r["passes"], n_answer))
    with torch.no_grad():
        m.halt.bias.fill_(20)
    r = m.infer(data["x"], start, tok.eos, max_steps=4, most=2)
    check("inference: stops after one step when the halting head fires", r["steps"] == 1 and r["passes"] == 1 + 2 + min(2, len(r["answer"]) + 1))
    with torch.no_grad():
        z = r["z"][0]
        text = m.read(z, tok, most=6)
        ids = tok.encode(text)
        said = ids + ([tok.eos] if len(ids) < 6 else [])
        seen = m.decode_logits(z[None], torch.tensor([said])).argmax(-1)[0].tolist()
    check("decoder: reading a latent step says what the training pass says", seen == said, (seen, said))


def loss_checks():
    torch.manual_seed(0)
    gauss = torch.randn(512, 32)
    same, noise = S.sigreg(torch.zeros(512, 32)), S.sigreg(gauss)
    narrow = S.sigreg(gauss * 0.1)
    check("SIGReg: near zero for a standard normal, large for a collapsed or narrow one", noise < 0.01 and same > 20 * noise and narrow > 20 * noise, (noise, same, narrow))
    tok = S.Words()
    data = S.batch(tok, [S.chain_task(random.Random(1), 2)])
    ids, labels = S.text_ids(data, cot=True)
    said = [t for t in labels[0].tolist() if t >= 0]
    check("CoT: learns the written steps and the answer, not the prompt", tok.decode(said).split()[-3:] == [".", tok.decode([int(data["y"][0, 0])]), "<eos>"]
          and tok.decode(said).count("x =") == 2 and (labels[0, :int(data["xm"].sum())] == -100).all(), tok.decode(said))
    ids, labels = S.text_ids(data, cot=False)
    check("direct: learns only the answer", [t for t in labels[0].tolist() if t >= 0] == data["y"][0].tolist())
    m, tok = model_of(0, jitter=4)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    rng = random.Random(0)
    first = None
    for step in range(200):
        d = S.batch(tok, [S.chain_task(rng, 1) for _ in range(16)])
        parts, loss = m.losses(d, jepa_weight=min(1.0, step / 40))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step()
        if step == 0:
            first = {n: v.item() for n, v in parts.items()}
    last = {n: v.item() for n, v in parts.items()}
    check("training: decoding, halting, SIGReg and answer losses fall in 200 steps", all(last[n] < 0.6 * first[n] for n in ("decode", "halt", "sigreg"))
          and last["answer"] < first["answer"], {n: (round(first[n], 3), round(last[n], 3)) for n in first})


def main():
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    task_checks()
    mask_checks()
    cache_checks()
    loss_checks()
    print("[%s] stepjepa" % ("PASS" if OK else "FAIL"))
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
