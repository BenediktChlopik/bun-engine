#!/usr/bin/env python3
"""bin/bun-engine lora train DATA_DIR --base MODEL      train a LoRA adapter with PEFT and TRL (docs/lora.md)

DATA_DIR holds train.jsonl and val.jsonl of "lora prepare". MODEL is the unquantized base model: a folder or a Hugging Face id.
Every answer of the assistant is one example, with the chat before it as context that is not learned.
--dry-run lists the modules the adapter would get; it needs the model's config, not its weights.
Needs a large GPU for Qwen4-35B-A3B and: pip install torch transformers peft trl datasets accelerate
"""
import argparse
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# attention and the shared expert. The routed experts stay out (one adapter for each of thousands). So do, by default, the weights that
# llama.cpp stores in pairs (in_proj_qkv with in_proj_z, in_proj_a with in_proj_b); --targets can add them, "lora fit" or "merge" joins them
TARGETS = "q_proj,k_proj,v_proj,o_proj,out_proj,shared_expert.gate_proj,shared_expert.up_proj,shared_expert.down_proj"
NOT_TEXT = re.compile(r"(^|\.)(visual|vision_model|vision_tower|mtp)(\.|$)")


def die(text):
    raise SystemExit("lora train: " + text)


def modules(model, wanted):
    """{wanted end: [names of the linear modules that end so]}"""
    import torch
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not NOT_TEXT.search(n)]
    return {w: [n for n in names if n == w or n.endswith("." + w)] for w in wanted}


def render(tok, messages, tools, ask):
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=ask)
    return tok(text, add_special_tokens=False)["input_ids"]


def examples(tok, path, max_length):
    """[{"input_ids", "labels"}] and how many answers were left out as too long or not renderable"""
    rows, long, odd = [], 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            messages, tools = c["messages"], c.get("tools")
            for i, m in enumerate(messages):
                if m["role"] != "assistant":
                    continue
                if i == 0:
                    odd += 1
                    continue
                prompt, full = render(tok, messages[:i], tools, True), render(tok, messages[:i + 1], tools, False)
                start = 0
                while start < min(len(prompt), len(full)) and prompt[start] == full[start]:
                    start += 1
                if start < len(prompt) - 8 or start >= len(full):  # the template writes the earlier chat in another way
                    odd += 1
                elif len(full) > max_length:  # cut off at the end, it would be the answer that is missing
                    long += 1
                else:
                    rows.append({"input_ids": full, "labels": [-100] * start + full[start:]})
    return rows, long, odd


def options(argv):
    ap = argparse.ArgumentParser(prog="bin/bun-engine lora train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("data")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", default=ROOT + "/runs/lora/adapter")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accumulate", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--targets", default=TARGETS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def read_sets(tok, a, datasets):
    """({"train": the examples, "val": those to compare with, or None}, the checksum of both files); datasets: the library"""
    sets, data_hash = {}, hashlib.sha256()
    for part in ("train", "val"):
        path = "%s/%s.jsonl" % (a.data, part)
        if not os.path.isfile(path):
            die("%s not found: run \"lora prepare\" first" % path)
        data_hash.update(open(path, "rb").read())
        rows, long, odd = examples(tok, path, a.max_length)
        print("%-8s: %d examples%s%s" % (part, len(rows), ", %d longer than --max-length left out" % long if long else "",
                                         ", %d left out, the chat template cannot show them as a next answer" % odd if odd else ""))
        sets[part] = datasets.Dataset.from_list(rows) if rows else None
    if sets["train"] is None:
        die("no example to train on")
    return sets, data_hash


def main(argv):
    a = options(argv)
    try:
        import torch
        import transformers
        from accelerate import init_empty_weights
    except ImportError as e:
        die("%s is missing: pip install torch transformers peft trl datasets accelerate" % e.name)

    config = transformers.AutoConfig.from_pretrained(a.base)
    arch = (config.architectures or [""])[0]
    cls = transformers.AutoModelForImageTextToText if arch.endswith("ForConditionalGeneration") else transformers.AutoModelForCausalLM
    with init_empty_weights():
        empty = cls.from_config(config)
    wanted = [w for w in a.targets.split(",") if w]
    hit = modules(empty, wanted)
    names = sorted({n for found in hit.values() for n in found})
    print("model   : %s (%s)" % (a.base, arch))
    for w, found in hit.items():
        print("modules : %4d x %s%s" % (len(found), w, "   e.g. " + found[0] if found else ""))
    if not names:
        die("none of --targets is a module of this model")
    del empty
    if a.dry_run:
        return

    import datasets
    import peft
    import trl
    transformers.set_seed(a.seed)
    tok = transformers.AutoTokenizer.from_pretrained(a.base)
    sets, data_hash = read_sets(tok, a, datasets)

    cuda = torch.cuda.is_available()
    if not cuda:
        print("warning : no GPU; this is only practical for a tiny test model")
    model = cls.from_pretrained(a.base, dtype=torch.bfloat16 if cuda else torch.float32, device_map="auto" if cuda else None)
    args = trl.SFTConfig(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
                         gradient_accumulation_steps=a.accumulate, gradient_checkpointing=cuda, bf16=cuda, use_cpu=not cuda, max_length=None, logging_steps=10,
                         save_strategy="no", eval_strategy="no", report_to=[], seed=a.seed, dataset_kwargs={"skip_prepare_dataset": True})
    trainer = trl.SFTTrainer(model=model, args=args, train_dataset=sets["train"], eval_dataset=sets["val"], processing_class=tok,
                             peft_config=peft.LoraConfig(r=a.rank, lora_alpha=a.alpha, target_modules=names, task_type="CAUSAL_LM"))
    one = sets["train"][0]  # another trl could build labels its own way and learn the whole chat
    if int((trainer.data_collator([dict(one)])["labels"] != -100).sum()) != sum(x != -100 for x in one["labels"]):
        die("this trl %s does not keep the labels it is given; trl 1.20 does" % trl.__version__)
    loss = lambda: trainer.evaluate()["eval_loss"] if sets["val"] is not None else None
    before = loss()  # a fresh adapter changes nothing: this is the base model
    trainer.train()
    after = loss()
    trainer.save_model(a.out)
    report = {"base": a.base, "architecture": arch, "targets": {w: len(found) for w, found in hit.items()}, "rank": a.rank, "alpha": a.alpha, "epochs": a.epochs,
              "lr": a.lr, "batch": a.batch, "accumulate": a.accumulate, "max_length": a.max_length, "seed": a.seed, "data_sha256": data_hash.hexdigest(),
              "examples": {part: len(s) if s is not None else 0 for part, s in sets.items()}, "val_loss_base": before, "val_loss_adapter": after,
              "versions": {m.__name__: m.__version__ for m in (torch, transformers, peft, trl)}}
    with open(a.out + "/train_report.json", "w") as f:
        json.dump(report, f, indent=1)
    if before is not None:
        print("val loss: %.4f without, %.4f with the adapter%s" % (before, after, "" if after < before else "   (not better: do not use it)"))
    print("adapter : %s\nnext    : bin/bun-engine lora convert %s --base %s" % (a.out, a.out, a.base))


if __name__ == "__main__":
    main(sys.argv[1:])
