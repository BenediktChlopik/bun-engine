"""A loop adapter with drawn weights for the tiny model of model.py: loops.py FOLDER [PASSES [SIZE [real]]]. Used with LOOPS=FOLDER and
"run.py sessions". Layers 2 to 5 of its 8 run PASSES times (2). SIZE opens the gates (0.3). With 0 nothing of the adapter gets through:
every pass then starts from what entered the first and ends as it did, so the answers have the bits of the model without loops.
real: the shapes of Qwen4-35B-A3B's adapter, for "run.py plan ENGINE -- --loop-adapter FOLDER"."""
import json, os, struct, sys
import numpy as np

folder, passes, size = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2, float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
HC, N, RANK, CORE, MIXERS = (4, 2048, 128, (12, 28), [15, 19, 23, 27]) if sys.argv[4:] == ["real"] else (4, 512, 32, (2, 6), [3, 5])
rng = np.random.default_rng(5)
t = {}


def add(name, shape, scale, bias=0.0):
    v = (bias + scale * rng.uniform(-1, 1, shape)).astype("<f4")
    t[name] = (shape, (v.view("<u4") >> 16).astype("<u2").tobytes())  # BF16: the upper half


D = HC * N
add("workspace_entry.norm_a.weight", [HC, N], 0.1)
add("workspace_entry.norm_s.weight", [HC, N], 0.1)
add("workspace_entry.entry_a_t", [2 * D, RANK], 0.1)
add("workspace_entry.entry_b_t", [RANK, D], 0.1)
for l in MIXERS:
    add("mixer.%d.norm.weight" % l, [HC, N], 0.1)
    add("mixer.%d.mix_a_t" % l, [D, RANK], 0.1)
    add("mixer.%d.mix_b_t" % l, [RANK, D], 0.1)
for p in range(1, passes):
    add("pass.%d.workspace_entry.gs_tanh" % p, [HC, N], size, size)
    add("pass.%d.workspace_entry.gm" % p, [HC, N], size)
    for l in MIXERS:
        add("pass.%d.mixer.%d.one_plus_dkappa" % (p, l), [HC, N], size, 1.0)
        add("pass.%d.mixer.%d.gamma" % (p, l), [HC, N], size)
head, data = {}, b""
for name, (shape, raw) in t.items():
    head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
    data += raw
head = json.dumps(head).encode()
os.makedirs(folder, exist_ok=True)
with open(folder + "/loop_adapter_mlx.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(head)) + head + data)
with open(folder + "/loop_adapter_mlx.json", "w") as f:
    json.dump({"num_passes": passes, "core_start": CORE[0], "core_end": CORE[1], "hc_count": HC, "hidden_size": N, "mixer_layers": MIXERS, "mixer_source": "core_exit",
               "s_hat_mode": "rms_match", "delta_rms_match": True, "sushi_compat": True, "coda_lora_layers": 0, "loop_cd_omega": 0.0, "tensor_count": len(t)}, f)
