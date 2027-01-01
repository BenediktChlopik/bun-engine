# FPGA 1768 boards and our own engine

Optional: the target PCs have no board.

## What the FPGAs are good for

**With today's bitstream they do not make a single chat much faster.** They compute only the experts (5-9 ms of a 30-37 ms token) and take turns
with the GPU. A [new core](new-fpga-core.md#estimates) is in work.

**A second user or background agent:** `dual --strata` runs one server on the GPUs and one on the boards.

| Estimate, new chats | GPUs (Strata) | Boards (AitherZeal) | Together, at most |
|---|---:|---:|---:|
| **1 board** | 55-79 | 15-21 | 70-100 |
| 2 boards | 55-79 | 18-24 | 73-103 |
| 3 boards | 55-79 | 20-27 | 75-106 |
| 4 boards | 55-79 | 22-28 | 77-107 |

- Boards and CPU compute every matrix together. With one board and all of an i7-5820K the original project measured 20-21 tok/s. Here the boards get half of
  the CPU, counted as 60 to 100 % of that one.
- **`fpga pack` and `fpga tune`** divide the work so that neither side waits: with half of that CPU's speed 13 instead of 11 tok/s (estimate; the
  [model](multicard.md#speed-estimate) is within 4 % of nine settings measured on a real board).
- Both servers share CPU and RAM (about 43 GiB), so the sums are upper limits. AitherZeal answers worse ([comparison](faq.md#is-this-a-1-bit-model-how-good-is-it)).

**Muse Glimmer 1.5 30B**: ternary hybrid 9-12 tok/s on two GPUs (boards not usable). With the Q4_K file the boards help: 3-5 tok/s without
boards, 5 with one, 9 with four
([details](muse.md)).

**A faster GPU instead?** Others report [155-314 tok/s](https://github.com/feveromo/qwen4-3090) on a used RTX 3090 (about 925 EUR, December 2026).

Research: [first round, German](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/research_notes/Mehr%20Nutzen%20f%C3%BCr%20die%20FPGAs/bericht.md) ·
[uses for the boards](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/FPGA%20uses%20in%20the%20inference%20engine.md) ·
[architectures for speed and sharing](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/FPGA%20architectures%20for%20throughput%20and%20sharing.md)

## `fpga`: the fourth engine

Our own engine, written in C++: [TritFabric](https://github.com/flufy3d/TritFabric) (`third_party/`) with [our patches](../patches/tritfabric). It runs one model, the ternary **AitherZeal** (a smaller-precision Qwen4 that
[answers worse](faq.md#is-this-a-1-bit-model-how-good-is-it)), on FPGA 1768 boards, or without a board on the CPU alone.

```bash
bin/bun-engine fpga build                 # once; clang 17 or newer, cmake, ninja
bin/bun-engine download aitherzeal        # 23.5 GB, ask first
bin/bun-engine start fpga --dry-run       # check: a command, no error
bin/bun-engine start fpga                 # check: "ready   : http://127.0.0.1:8080/v1"
bin/bun-engine cluster add aitherzeal        # or in the pool; it takes the boards of this PC, if there are any
```

| TritFabric, the project it comes from: i7-5820K, 32 GB RAM, 64K | Output, tok/s | Input, 64K new tokens |
|---|---:|---:|
| CPU alone | 15.3 | 19.7 minutes, older code (about 55 tok/s) |
| CPU + 1 board | 20.9 | 11.3 minutes (about 97 tok/s) |

- **Not for the target PC:** it wants 32 GB of RAM, and Qwen4 on the GTX 1660 is faster and answers better. With 16 GB `pool plan` warns.
- **Our Linux version has not run with the real model or a board.** The figures were measured on Windows ([details](results.md#2-tritfabric-fpga-board-and-i7-5820k)).
- Setup of the boards: [the boards' setup](#set-up-the-boards).

<a id="rustingstrata-the-third-engine"></a>

## Build (host-only, always)

```bash
bin/bun-engine fpga build          # fetches TritFabric, puts patches/tritfabric on it, builds into build-linux/
```

- Further words are cmake options, the same flags as upstream: `-DTRITFABRIC_ENABLE_THINLTO=ON`, `-DTRITFABRIC_PGO_GEN=ON` / `-DTRITFABRIC_PGO_USE=ON`.

Checks (no model needed; all must print PASS / PASSED):

```bash
./build-linux/test_toolchain_smoke
./build-linux/test_qsa_kernels
./build-linux/test_multicard
./build-linux/test_gpu_pool
./build-linux/test_ctx256k
./build-linux/test_weights_memory
./build-linux/fpga_gate_g4_verify --mock --skip-golden
./build-linux/test_fpga1768_backend --skip-engine --skip-golden
```

If `test_trunk_xbyak` is run without the model it passes its model-free blocks and then stops at the first GGUF open;
that is expected.

## Get the model

Model: Hugging Face `Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE`, file `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`,
**23,550,832,512 bytes**. Ask the human before downloading (23.5 GB).

```bash
pip install -U huggingface_hub            # use a venv or --break-system-packages as the system requires
mkdir -p models/qwen4-ternary
hf download Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE AitherZeal-35B-v2-PTQ1_0-MoTE.gguf --local-dir models/qwen4-ternary
stat -c %s models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf     # must print 23550832512
```

Optional image input (614 MB), same directory:

```bash
hf download Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE mmproj-Qwen4-35B-A3B-Q8_0.gguf --local-dir models/qwen4-ternary
sha256sum models/qwen4-ternary/mmproj-Qwen4-35B-A3B-Q8_0.gguf
# a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491
```

Other mirrors and the 13-part release are described in `models/README.md`. Check: the file size matches exactly; if
it does not, delete and re-download.

## Run host-only (baseline) and verify

```bash
scripts/start_server.sh                     # background; BACKEND=host forces host-only
scripts/start_server.sh status              # prints /stats JSON
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"aitherzeal-35b","messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'
scripts/start_server.sh stop
```

Useful environment variables (all optional): `PORT` (8080), `HOST` (127.0.0.1; set `0.0.0.0` only with the human's
OK and set `API_KEY`), `CTX` (65536; 256K = `262144`), `THREADS`, `MODEL`, `BACKEND=auto|fpga|host`, `CACHE_GB`.
Full option list: `docs/server.md`. Command line without the script: `build-linux/bun-engine --help`.

First start is slow (13 GB table + 23 GB mapping, page cache cold). Wait for `/stats`; do not restart it in a loop.

Check: the chat request returns a JSON with non-empty `choices[0].message.content`. Record the reported tok/s from
`/stats`; do not invent numbers.

Optional hardening for memory pinning: raise the limit (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in systemd)
and reserve hugepages (`sudo sysctl vm.nr_hugepages=256`).

## Set up the boards

Prerequisites (human, hardware side; you cannot do these): board installed, `tf_shell.sof` loaded into the board (the
project never flashes it), BIOS: VT-d on, PCIe Gen3, MMIO above 4 GB; kernel command line contains
`intel_iommu=on iommu=pt`; warm reboot after loading the bitstream.

```bash
lspci -nn | grep -i 1172:e003                 # every board must be listed
sudo scripts/setup_linux_fpga.sh              # binds every 1172:E003 to vfio-pci (ask first), prints link speed + NUMA node
```

Check: each board prints `-> vfio-pci, link 8.0 GT/s PCIe x8`. If the link is lower, report it, do not continue.

Make the weight images for this PC. Board and CPU compute every matrix together; the shares must fit the CPU, so do not copy shares from somewhere else.
Needs `models/.../AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` ([the model](#get-the-model)), `ninja -C build-linux`, and about 11 GB of free disk space per board.

```bash
CARDS=1 bin/bun-engine fpga plan       # check: "CPU" shows a speed, "estimate" more tok/s than "CPU alone"
CARDS=1 bin/bun-engine fpga rank       # optional, 5 to 10 minutes. check: "counted : ... prompt and ... answer tokens". Own texts: fpga rank FILE FILE
CARDS=1 bin/bun-engine fpga pack       # check: the last line starts with "ready"
CARDS=1 bin/bun-engine fpga tune       # board bound, no server running, 15 minutes. check: the last line starts with "result"
```

- Report the whole output of `plan` and `tune`; all measurements are in `runs/board-tune.log`.
- Without `--alone` the shares are for half of the CPU, as `dual` divides it. If the board server is to run alone, use `--alone` with every command.
- `rank` counts which experts the model uses, because one board holds only about half of them. The server goes on counting in `runs/oracle/hotness_own.json`; a new
  `fpga pack` after some days of use can be a little faster. Without it every layer keeps the same number of experts on the board.
- Several boards: `CARDS=N` with every command. All experts fit then, so `rank` is not needed.

Run (the script uses the board automatically when one is bound to vfio-pci and the images exist; it reads their settings from `server.args` next to them):

```bash
BACKEND=fpga scripts/start_server.sh fg                # one board
CARDS=3 BACKEND=fpga scripts/start_server.sh fg        # three boards; images must be packed with CARDS=3
BACKEND=mock scripts/start_server.sh fg                # no board: a simulated one, to check images and settings (slow, 5 GB more RAM)
```

The first live run is the first real test of the VFIO transport. If `open()` fails its BAR0 contract check, stop and
report the exact message; do not retry blindly. More: `docs/linux.md`, `docs/multicard.md`.

### Before the new FPGA core: three measurements

The new core ([reference](new-fpga-core.md#estimates)) is only worth building on if these say so. Report all numbers.

1. **The GPUs alone, with Strata** ([Strata](strata.md#install-and-tune)). Start it, then in a second terminal:
   ```bash
   bin/bun-engine bench --runs 3 --json strata.json
   bin/bun-engine bench --fill 200000                # the same behind a long prompt (takes long)
   ```
2. **Board to board**, two boards, today's bitstream, both bound to vfio-pci:
   ```bash
   build-linux/nc_probe --p2p          # goal: below 10 us. An IOMMU error means that the mainboard blocks direct writes: report it
   ```
3. **Probe bitstream**, one board. Needs Quartus Prime Pro 25.1 with a licence (ask the human) and several hours:
   ```bash
   third_party/tritfabric/fpga/shell/make_nc_probe.sh   # writes nc_probe.qsf and prints the build commands
   build-linux/nc_probe --live         # after the HUMAN has loaded nc_probe.sof and rebooted warm. Goal: "PASS" and at least 30 GB/s with IQ3_XXS and 8 tokens
   ```
   The build has never been tried. If Quartus reports an error in `nc_prims.sv` (DSP blocks), report the message word for word.

<a id="7a-nvidia-gpus-with-strata-recommended-for-gpus"></a>

### The same in short

1. Get the bitstream: it is not in this repository, but in the [original project's releases](https://github.com/flufy3d/TritFabric/releases)
   as `tf_shell-175MHz.sof.zip`. Load `tf_shell.sof` into every board over JTAG, then reboot warm. Our scripts never program a board
   ([FAQ](faq.md#the-fpga-1768-card)).
2. Turn on VT-d and "MMIO above 4 GB" in the BIOS and add `intel_iommu=on iommu=pt` to the kernel command line.
3. `sudo scripts/setup_linux_fpga.sh` hands the boards to the server. Every board must show `link 8.0 GT/s PCIe x8`.
4. **Muse** needs nothing more: its weights are sent to the boards at every start (Q4_K file only). Qwen4 UD-IQ3_XXS works the same way.
5. **`dual` and boards without a GPU** need AitherZeal and images made for your CPU:

   ```bash
   bin/bun-engine fpga rank        # optional, 5 to 10 minutes: which experts do your texts use? Worth 1 to 4 %
   bin/bun-engine fpga pack        # measures the CPU, writes about 5.5 GB per board
   bin/bun-engine fpga tune        # measures the real board, corrects the shares, keeps what is faster
   ```

Every step with its check: [FPGA setup](#set-up-the-boards) ·
[`dual`](#two-servers-gpus-and-boards-side-by-side-dual).

## Two servers: GPUs and boards side by side (dual)
For two requests at a time; one chat does not get faster. Untested on hardware. Needs [the build](#build-host-only-always) (`bun-engine-server`), [the model](#get-the-model) (AitherZeal),
[the boards' setup](#set-up-the-boards) (boards bound, `fpga pack` done) and for the GPUs either Strata ([Strata](strata.md#install-and-tune), recommended) or `bin/bun-engine llama build`. The expert-only
images of `bin/bun-engine pack` do not work here.
```bash
CARDS=1 bin/bun-engine dual --strata --dry-run      # check: two "command" lines, no CPU number in both "taskset" lists, no "note"
CARDS=1 bin/bun-engine dual --strata                # check: "ready" for the GPUs and for the boards; Ctrl-C stops both
bin/bun-engine bench http://127.0.0.1:8080 --with http://127.0.0.1:8081      # in a second terminal
CARDS=1 bin/bun-engine dual --ctx 65536             # the same with llama.cpp on the GPUs
```
Window of the board server: 65536 tokens; `CTX=131072` in front of the command costs about 2 % of its speed (measured by the original project).

If the GPU server loses much speed in the "together" column, give the boards fewer CPU cores: `--board-cores N` (default: half), the same number for
`fpga pack` and `fpga tune`, because the shares depend on it.

## Old alternative: bun-engine's own CUDA shard (experimental, not recommended)

Note: `AGENTS.md` states "No GPU dependency, strictly CPU + FPGA". The GPU shard is off by default (`-DBUN_ENGINE_CUDA=OFF`) and nothing else depends on it; do not enable it unless the human asks.

Needs `nvcc` and a sm_75 card (GTX 1660 family; other cards: set `-DCMAKE_CUDA_ARCHITECTURES=<sm>`). **It compiles
since 27 December (nvcc 13.0, sm_75) and has never run on a card**: report errors verbatim.

GPU only, no boards yet (host + GPU; `--gpu` without `--fpga`):

```bash
bin/bun-engine fpga build -DBUN_ENGINE_CUDA=ON
BACKEND=gpu scripts/start_server.sh fg
```
At start-up it prints `[gpu] balance: host ... GPU ... -> share ...` (it measures both and balances the row split so they
finish together; `GPU_SHARE=0.8` forces a fixed share). Boards later: see below.

With boards (the GPU is an additional shard):

```bash
bin/bun-engine fpga build -DBUN_ENGINE_CUDA=ON
build-linux/fpga_pack_weights ... --out-dir runs/fpga-images-rebal --cards 3 --gpu-weight 5
GPU=1 CARDS=3 GPU_WEIGHT=5 scripts/start_server.sh fg
```

Limits: results are not bit-identical to host-only (about 1e-3 on GPU rows); the planner aborts when the GPU slices do
not fit the VRAM budget (lower `GPU_WEIGHT` or set `--gpu-vram-mb`). Details: `docs/gpu-pool.md`.
