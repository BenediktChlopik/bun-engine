"""A tiny random qwen4exp model (or, with --hole, the real shapes as an empty file) for the stand-in driver.
model.py MAKER OUT.gguf [--hole | [--echo] [--q8hc] [--call=WORD]]: MAKER is tests/checks/make_synthetic_model.py, whose functions are reused.
--echo: after word t mostly comes t + 1 (not where t is a multiple of 3), which the draft layer guesses: about two of three drafts are right.
--call=WORD: the word WORD is the token <tool_call> instead (run.py calls); the ids and the weights are as before.
--q8hc: the hyper-connection matrices in Q8_0 with a rank of 256, as the kernels of STRATA_HC_FUSE want them."""
import struct, sys, types
import numpy as np

maker, out, hole, echo = sys.argv[1], sys.argv[2], "--hole" in sys.argv, "--echo" in sys.argv
rank = 256 if "--q8hc" in sys.argv else 64
sys_argv = list(sys.argv)
sys.argv = ["m", out, "7", "iq3mtp"]
src = open(maker).read()


def words(n):
    """n words of up to three letters with the space before them, and the merges that build each from the shorter one: a text of them is cut again
    as it was written. Not so with the single bytes among the 4,096 tokens, as a real model now and then cuts a word its own way"""
    abc, out = "abcdefghijklmnopqrstuvwxyz", [""]
    for x in out:
        if len(out) > n:
            break
        out += [x + c for c in abc]
    out = out[1:n + 1]
    return ["\u0120" + w for w in out], ["\u0120%s %s" % (w[:-1], w[-1]) for w in out]


if not hole:
    E, V, L, N = 512, 4096, 8, 32
    special = ["<|im_start|>", "<think>", "</think>", "<|vision_start|>", "<|endoftext|>", "<|image_pad|>", "<|im_end|>", "<|vision_end|>"]
    heads = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097]
    rows = (sum(heads) + 31) // 32 * 32
    S = 4 * E
    for a, b in [("E, VOCAB, LAYERS = 2048, 248320, 40", f"E, VOCAB, LAYERS = {E}, {V}, {L}"),
                 ("[128, 160003584]", f"[{E//16}, {rows}]"), ('("embedding_length_per_layer_input", 128)', f'("embedding_length_per_layer_input", {E//16})'), ("8192, 256]", f"{S}, {rank}]"), ("[256, 8192]", f"[{rank}, {S}]"), ("[8192, 260]", f"[{S}, {rank + 4}]"), ("[8192]", f"[{S}]"),
                 ('("hyper_connection.low_rank", 256)', f'("hyper_connection.low_rank", {rank})'), ('("expert_count", 256)', f'("expert_count", {N})'),
                 ("F32, [E, 256])", f"F32, [E, {N}])"), ("[E, 512, 256]", f"[E, 512, {N}]"), ("[512, E, 256]", f"[512, E, {N}]"),
                 ('("attention.indexer.top_k", 2048)', '("attention.indexer.top_k", 64)'),
                 ('("ple.eos_token_id", 248044), ("ple.image_token_id", 248056)', f'("ple.eos_token_id", {V-4}), ("ple.image_token_id", {V-3})'),
                 ("[1] * 248044 + [3] * (VOCAB - 248044)", f"[1] * {V-8} + [4] * 4 + [3] * 4"), ("248046", str(V - 2)), ("U32, 248044", f"U32, {V-4}"),
                 ('("context_length", 1048576)', '("context_length", 262144)'),
                 ('toks += ["<f%d>" % i for i in range(256, VOCAB)]', "toks += WORDS[0] + SPECIAL"), ('(STR, ["\\u0120 \\u0120"])', "(STR, WORDS[1])"),
                 ('kv("tokenizer.ggml.add_bos_token", BOOL, False)]', 'kv("tokenizer.ggml.add_bos_token", BOOL, False), kv("tokenizer.chat_template", STR, "Reasoning effort is set to <think> content")]'),
                 ("if name == \"per_layer_token_embd.weight\":\n                continue", "if False: continue"),
                 ]:
        assert a in src, a
        src = src.replace(a, b)
    import re
    src = re.sub(r"heads = \[.*?\]", "heads = " + repr(heads), src, count=1, flags=re.S)
    # q_proj (16 heads of 2 x 256), qkv_gate, conv and ple_key keep their real widths where they do not depend on E
    src = src.replace('("ple_conv1d.weight", BF16, [4, 8192])', f'("ple_conv1d.weight", BF16, [4, {S}])').replace('("ple_key.weight", Q4_K, [E, 8192])', f'("ple_key.weight", Q4_K, [E, {S}])')
    src = src.replace(f'("attn_q.weight", Q4_K, [E, {S}])', '("attn_q.weight", Q4_K, [E, 8192])')
    src = src.replace(f'("ssm_conv1d.weight", F32, [4, {S}])', '("ssm_conv1d.weight", F32, [4, 8192])')
    src = src.replace('    else:               # PTQ1_0', '    elif ty == Q5_0:\n        scale(0, 1 / 200)\n    else:               # PTQ1_0')
else:
    src = src.replace("f.write(fill(rng, name, ty, ne))", "pass")
    # the sizes of UD-IQ3_XXS as an engine's log shows them (RustingStrata issue 468): 1.195 MiB an expert in layers 0-22, about 1.49 in 23-39
    a = '23 if n.startswith("blk.2.") else 21 if "down" in n else 18'
    assert a in src, a
    src = src.replace(a, '21 if "down" in n else 23 if int(n.split(".")[1]) >= 23 else 18')
if echo:
    a = '("output.weight", Q6_K, [E, VOCAB])'
    assert a in src, a
    src = src.replace(a, '("output.weight", Q4_K, [E, VOCAB])')
m = types.ModuleType("maker")
if not hole:
    m.SPECIAL, m.WORDS = special, words(V - 256 - len(special))
    for word in (a[7:] for a in sys_argv if a.startswith("--call=")):
        m.WORDS[0][m.WORDS[0].index("\u0120" + word)] = "<tool_call>"
exec(compile(src, maker, "exec"), m.__dict__)
if echo:
    plain, kept = m.fill, []

    def fill(rng, name, ty, ne):
        b = plain(rng, name, ty, ne)
        if name == "token_embd.weight":  # rows of two blocks: scale and minimum (halves) first
            rows = np.frombuffer(b, "u1").reshape(V, 2, 144).copy()
            kept.append(rows.copy())
            loud = np.arange(V) % 3 != 0
            rows[loud, :, :4] = (rows[loud, :, :4].copy().view("<f2") * 1000).astype("<f2").view("u1")
            return rows.tobytes()
        if name == "output.weight":  # word t + 1 looks like the input t
            return np.roll(kept[0], 1, axis=0).tobytes()
        if name.endswith("nextn.eh_proj.weight"):  # the draft layer sees the word, not the state before it
            x = np.zeros((E, 2 * E), "<f4")
            x[range(E), range(E)] = 44
            return (x.view("<u4") >> 16).astype("<u2").tobytes()
        return b

    m.fill = fill
if "--q8hc" in sys.argv:
    import re
    Q8_0, listed, filled = 8, m.tensors, m.fill
    m.BLK[Q8_0] = (32, 36)  # a float scale and 32 bytes

    def q8fill(rng, name, ty, ne):
        if ty != Q8_0:
            return filled(rng, name, ty, ne)
        b = np.zeros(ne[0] * ne[1] // 32, [("d", "<f4"), ("q", "i1", 32)])
        b["d"] = rng.uniform(0.7, 1.3, len(b)) / np.sqrt(ne[0]) / 64
        b["q"] = rng.integers(-127, 128, (len(b), 32))
        return b.tobytes()

    m.fill = q8fill
    m.tensors = lambda: [(n, Q8_0 if re.search(r"hc_(attn_|ffn_|head_)?(up|down)", n) else ty, ne) for n, ty, ne in listed()]
m.main()
