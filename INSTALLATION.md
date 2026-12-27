# INSTALLATION.md - bun-engine on Linux (guide for AI agents)

Audience: an AI agent (or a script) that must install bun-engine end to end on a Linux machine.
Linux only. Every step has a **check** that must pass before you continue. Do not skip checks, do not improvise
around a failed check: report it.

**This PC's main path is [Qwen4 on a GTX 1660](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window)** (sometimes an RTX 2060). Start there.

On **NixOS** read [NixOS](#nixos) first: the packages come from `shell.nix`, not from `apt-get`.

## 1. Qwen4 on a GTX 1660 (16 GB RAM, 256K window)

The main path: a GTX 1660 (6 GB, no tensor cores). With an RTX 2060 in the PC too, or instead, see [With the RTX 2060](#with-the-rtx-2060).
Self-contained: follow this section and the ground rules in [section 0](#0-ground-rules-for-the-agent). Needs no FPGA board and no CUDA toolkit.
[`bin/bun-engine`](#bun-engine-start-stop-status-and-a-web-page) is the one command line: it downloads, sets up and runs the servers.

**What was tested (2026-12-26): only without hardware.** Stand-ins played an RTX 2060, a GTX 1660 and both. The dry runs of `strata setup` and `strata run`
and Strata's own PC check took the cards. No model was downloaded, installed or run, so there is **no measured speed**.

| Item | Need | Check |
|---|---|---|
| GPU | GTX 1660 (6 GB). It passes Strata's card check, but Strata has never run on it here | `nvidia-smi` lists it |
| Driver | 580 or newer | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| RAM | 16 GB is enough: what does not fit in it is read from the SSD (offloading), slower | `free -g` |
| Disk | SSD with about 50 GB free | `df -h .` |
| Tools | git, aria2, Python 3.10 or newer with venv | `python3 -c 'import venv, ensurepip'` prints nothing |

**The 256K window on 16 GB works by offloading.** The experts (about 14 GB) do not all stay in RAM; Strata reads what does not fit from the SSD by itself,
with nothing to set. The older part of the window is in RAM as well (about 3 GB at 256K). That is slower than with everything in RAM; how much is **not
measured**. Setup warns that the model may not load or may be very slow: go on, and report what happens. Close other programs first. To free about 1 GB of
RAM and keep 256K, add `--kv q4_0` to `start qwen` (answers change a little).

Ask the human before `download` (about 28 GB) and `setup` (about 3 GB more). On NixOS first do [the NixOS steps](#nixos).

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine strata setup --ctx 262144 --dry-run     # check: "model   : .../UD-IQ3_XXS (yours, not changed)"; "--gpu N" is the GTX 1660
bin/bun-engine strata setup --ctx 262144               # check: the last line starts with "ready"
bin/bun-engine start qwen --ctx 262144 --dry-run       # check: "cards" says the GTX 1660 computes;
                                                       # "window" says 262144 tokens, 32768 of them on the card. A RAM warning is expected
bin/bun-engine start qwen --ctx 262144                 # check: "ready   : http://127.0.0.1:8080/v1"; the first start takes a few minutes
```

The engine versions this was written for, and how to go back after a bad update: [Recorded versions](#recorded-versions-27-december-2026).

Then:

```bash
bin/bun-engine status                                 # check: "qwen   ready"
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'      # check: a sensible answer
```

`bin/bun-engine logs qwen` shows the server's output, `bin/bun-engine stop qwen` ends it. In the engine log (`runs/strata/src/terminal/strata-*.log`), `not enough RAM for the expert arena` or `experts via mmap` means it offloads to the SSD:
expected here. If a step fails, report its output word for word. All options and tuning: [7a (Strata)](#7a-nvidia-gpus-with-strata-recommended-for-gpus).
Also read [the notes on a GTX 1660](#a-gtx-1660-computes-the-model).

### With the RTX 2060

- **Only the RTX 2060 in the PC:** the same commands; it computes.
- **Both cards:** by itself Strata computes on the RTX 2060 and the GTX 1660 holds experts. To stay on the GTX 1660 alone, take its number from
  `nvidia-smi -L` and add `--main N` to `strata setup`, and `--main N --helpers none` to `start qwen`.

### Switches to try on the GTX 1660

Two changes of ours to Strata help cards like this one, at least on paper; **neither has run on a card**:
prompt attention in fp16 (`STRATA_PA_F16=1`, a GTX 16 only) and longer drafts from the text of the chat
(`STRATA_DRAFTBRIDGE=1`). `bin/bun-engine strata build`, then `bin/bun-engine strata tune --own`, tries both.

### Each card alone at 256K: tune and measure

For issues [#14](https://github.com/BenediktChlopik/bun-engine/issues/14) (RTX 2060) and [#16](https://github.com/BenediktChlopik/bun-engine/issues/16)
(GTX 1660). `nvidia-smi -L` gives the card numbers; below, with both cards in the PC, the RTX 2060 is `0` and the GTX 1660 is `1` (a card that is
alone is `0`). Stop a running server first (`bin/bun-engine stop qwen`). Finish one card
before the next: `tune` overwrites `runs/strata/start-tuned.sh`, and `measure` starts with it.

```bash
# GTX 1660 (issue #16), the card this PC mostly has
bin/bun-engine strata tune --main 1 --helpers none         # an hour or more; check: the last lines start with "best" and "start it"
bin/bun-engine strata check                                # check: "same answers" or "nothing to check"
MEASURE_DIR=runs/measure/1660 bin/bun-engine measure qwen --fill 245000 -- --main 1 --helpers none

# RTX 2060 (issue #14): the same with its number
bin/bun-engine strata tune --main 0 --helpers none
bin/bun-engine strata check
MEASURE_DIR=runs/measure/2060 bin/bun-engine measure qwen --fill 245000 -- --main 0 --helpers none
```

Send back `runs/measure/2060/qwen.md` and `runs/measure/1660/qwen.md`. Each has the speed in a new chat and behind 245,000 tokens, the most RAM
and swap in use, and the same with `--kv q4_0` beside the answers of both, to judge what the smaller window format changes.

**What `tune` does for 6 GB.** The part of the window that stays on the card (32,768 tokens) takes room from the experts. `tune` also tries 16,384,
8,192 and 4,096 (8,192 is what Strata's own setup takes on such a card; it frees about 340 MiB, roughly 250 experts) and keeps one only if it is
faster behind the long prompt. If 32,768 does not start at all, it goes on with 8,192. **Never run on either card:** no speed gain is known yet.

---

**For every other setup, install this way:**

| Want | Do |
|---|---|
| Qwen4-35B-A3B UD-IQ3_XXS on a GTX 1660 (main path) | [section 1](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window) |
| Qwen4 on other NVIDIA GPUs | sections 0, 1b, 2, then [7a (Strata)](#7a-nvidia-gpus-with-strata-recommended-for-gpus). Skip 3-6 |
| One RTX 3060 12 GB alone | [section 1a](#1a-one-rtx-3060-alone-12-gb) |
| Both models with an RTX 3060 12 GB (not this PC's card any more) | sections 0, 1b, 2, then [RTX 3060](#rtx-3060-12-gb-qwen4-and-muse) |
| Muse Glimmer 30B (ternary) | sections 0, 1b, 2, then [Muse, ternary](#muse-ternary) |
| Ternary AitherZeal (secondary) | sections 3-6 |
| Any other ternary GGUF from Hugging Face | sections 0, 1b, 2, then `bin/bun-engine ternary` ([docs/ternary.md](docs/ternary.md)). Ask before downloading |

### Model download pages

The commands below fetch the files from these Hugging Face pages. Read a model's license and usage policy on its page.

| Model | Page | Command |
|---|---|---|
| Qwen4-35B-A3B UD-IQ3_XXS (~28 GB) and its `--dflash` draft model | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `download UD-IQ3_XXS`, `download dflash2` |
| Muse Glimmer ternary hybrid (11.7 GB, default) | [HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF) | `download muse` |
| Muse Glimmer pure ternary (8.8 GB) | [HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF) | `download muse-ternary` |
| Muse Glimmer IQ3_XXS, 3 bit (11.1 GB), for one 12 GB card | [AtomicChat/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF) | `download muse-iq3` |
| Muse Glimmer for `--fast` on one 12 GB card: 3 bit (12.6 GB) and a small draft model (0.9 GB) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), [ARRANCORE](https://huggingface.co/ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM) | `download muse-fast` |
| Muse Glimmer Q4_K (15.7 GB) and its draft model | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `download muse-q4k`, `download muse-dflash` |
| AitherZeal, ternary Qwen4 (23.5 GB) | [Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE) | `hf download`, section 4 |

### Muse, ternary

Ask before downloading (11.7 GB). GPUs and CPU; the boards cannot take this file, so keep `CARDS=0`. Untested with the real file.

```bash
git submodule update --init
bin/bun-engine build                             # needs the CUDA toolkit
bin/bun-engine download muse                          # ternary hybrid
CARDS=0 bin/bun-engine start muse --dry-run           # check: a plan, no error
CARDS=0 bin/bun-engine start muse --ctx 16384         # check: "ready   : http://127.0.0.1:8080/v1"
```
Quality and the other files: [docs/muse.md](docs/muse.md#the-model-files).

---

Sections 3-6 are about the ternary model (7 and later cover both kinds): the `host/` engine runs ONE model, `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary, GGUF, 23.5 GB). Other models and
other quantisations do not load in it. That engine runs host-only (CPU) or with Microsoft FPGA 1768 boards (PCI `1172:E003`)
and optionally an NVIDIA GPU. **For the ternary path, host-only is the baseline: get it working first.**

Status of this port: built and unit-tested on Ubuntu 24.04 + clang 18 without the model and without any card. The VFIO
transport, the CUDA backend and all tok/s numbers are NOT verified on real hardware. Say so in your report.

## 1a. One RTX 3060 alone (12 GB)

For a PC whose only card is an RTX 3060 12 GB (not this PC's usual card). Follow this section and the ground rules in
[section 0](#0-ground-rules-for-the-agent). One model runs at a time: both listen on port 8080, and together they do not fit the card.
**Nothing here has run on an RTX 3060 with this repository**, so there is no measured speed of ours.

| Item | Qwen4 (Strata) | Muse Glimmer 30B (llama.cpp) |
|---|---|---|
| Driver | 580 or newer | current NVIDIA driver |
| CUDA toolkit | not needed for the ready-made engine | needed to build (on NixOS: `nix-shell`, [NixOS](#nixos)) |
| RAM | 16 GB works, what does not fit is read from the SSD | the 3-bit file fits the card whole |
| Disk | about 50 GB free on an SSD | about 12 GB free |
| Speed | 54-77 tok/s, 67-96 for code (estimate) | 21 tok/s without drafting ([measured by others](docs/muse.md#one-rtx-3060-alone)) |

Get the source once: `git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine`. With more than one card in
the PC, find the 3060's number with `nvidia-smi -L` (`N` below).

**Qwen4.** Ask the human before `download` (about 28 GB) and `setup` (about 3 GB more).

```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine strata setup --ctx 262144               # check: the last line starts with "ready"
bin/bun-engine start qwen --ctx 262144 --dry-run       # check: "cards" says the RTX 3060 computes
bin/bun-engine start qwen --ctx 262144                 # check: "ready   : http://127.0.0.1:8080/v1"
```

With more cards add `--main N` to `setup`, and `--main N --helpers none` to `start`.

**Muse, 3 bit.** Ask the human before the download (11.1 GB). Keep other programs off the card.

```bash
bin/bun-engine build                                   # check: no error at the end
bin/bun-engine download muse-iq3                       # check: "checksum ok"
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
CARDS=0 bin/bun-engine start muse --ctx 16384 --dry-run   # check: "CPU     : feed-forward weights of 0 layers"
CARDS=0 bin/bun-engine start muse --ctx 16384             # check: "ready   : http://127.0.0.1:8080/v1"
```

With more cards put `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` in front. Change models with `bin/bun-engine stop`, then `start` the
other one.

**Optional, after it runs:** more Muse tok/s with a [small draft model](#rtx-3060-12-gb-qwen4-and-muse), and
[faster Qwen4 kernels and a second Muse engine](#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060).

## 0. Ground rules for the agent

- Ask the human before: installing system packages with `sudo`, changing kernel command line / BIOS settings, binding
  PCI devices to `vfio-pci`, downloading the 23.5 GB model, opening network ports, creating a systemd service.
- Never program, flash or reset the FPGA board (the scripts never do). Never write the user's secrets (API keys,
  HF tokens) into files in the repo or into your replies.
- Verify downloads with the SHA-256 given below; never disable TLS verification.
- Work in a clone of this repository; all paths below are relative to the repo root (`$ROOT`).
- Start, stop and watch the Muse, Qwen4, embeddings, speech and pool servers with [`bin/bun-engine`](#bun-engine-start-stop-status-and-a-web-page). Both Muse and
  Qwen4 use port 8080: `bin/bun-engine stop` one before the other.

## 1b. Requirements

| Item | Need | Check |
|---|---|---|
| OS | Linux x86-64, glibc (tested: Ubuntu 24.04) | `uname -m` prints `x86_64` |
| CPU | AVX2 + FMA + F16C + BMI2 (Haswell or newer) | `grep -o -w -E 'avx2\|fma\|f16c\|bmi2' /proc/cpuinfo \| sort -u` lists all four |
| RAM | target PC: 16 GB; this host-only AitherZeal path (sections 3-6) needs 32 GB or more | `free -g` |
| Disk | 30 GB free **on an SSD** (the 13 GB PLE table is read at random; HDD is 2.5-4x slower) | `lsblk -d -o NAME,ROTA` shows `0` for the model disk |
| Compiler | **clang >= 17** (required: the numerics rely on `#pragma clang fp contract`; gcc is not supported) | `clang++ --version` |
| Build | cmake >= 3.20, ninja, git, python3 | `cmake --version; ninja --version` |
| Optional FPGA | Microsoft FPGA 1768 with `tf_shell.sof` loaded, VT-d/IOMMU on | section 6 |
| Optional GPU | NVIDIA, CUDA toolkit 12.x with `nvcc` (built for sm_75 = GTX 1660) | `nvcc --version` |

Ubuntu/Debian packages (needs sudo, ask first):

```bash
sudo apt-get update
sudo apt-get install -y clang lld cmake ninja-build git python3 python3-pip curl pciutils numactl
```

### NixOS

For Strata and Muse on NVIDIA cards (sections 0, 1b, 2, 7a, RTX 3060). `shell.nix` was only evaluated; **nothing here has run on a NixOS machine with a card.** The FPGA
sections are not covered. Ask the human before changing the system configuration.

1. Add to `/etc/nixos/configuration.nix`, then `sudo nixos-rebuild switch` and reboot:
```nix
{ pkgs, ... }: {
  nixpkgs.config.allowUnfree = true;
  hardware.graphics.enable = true;
  services.xserver.videoDrivers = [ "nvidia" ];       # also needed without a desktop
  hardware.nvidia.open = true;                        # GTX 16, RTX 20 and newer
  programs.nix-ld.enable = true;                      # Strata's setup installs a ready-made engine
  programs.nix-ld.libraries = with pkgs; [ stdenv.cc.cc zlib ];
}
```
2. Check, then work inside the shell of this repository (it brings CUDA 12, clang++ for the FPGA plugin, cmake, ninja, git, Python and aria2):
```bash
nvidia-smi --query-gpu=name,driver_version --format=csv   # check: every card, driver 580 or newer
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
nix-shell                                                 # the first time downloads several GB for CUDA
nvcc --version                                            # check: release 12.x
```
If `git` is missing for the clone: `nix-shell -p git`. With a driver older than 580 set
`hardware.nvidia.package = config.boot.kernelPackages.nvidiaPackages.latest;` (in `{ config, pkgs, ... }:`).

Instead of the `apt-get` lines of section 1b nothing else is installed. Run every later command inside `nix-shell`.

## 2. Get the source

```bash
git clone https://github.com/BenediktChlopik/bun-engine.git
cd bun-engine
export ROOT="$PWD"
git log --oneline | head -3
```

Check: `ls "$ROOT/host/CMakeLists.txt" "$ROOT/scripts/start_server.sh"` both exist.

### Recorded versions (27 December 2026)

| Engine | Upstream version | Commit |
|---|---|---|
| llama.cpp | b13729 | `a7309679fed956cbe27856a5e013835b8c658db5` |
| Strata | v0.2.44 (engine 0.1.96) | `464a7bde8c67caf98a65a971fa8bc9856720941c` |
| Bantam | your fork | `5e0d78bb08b51de05227965706634ca16803224d` |

A new release upstream changes nothing here: an engine moves only when this repository records another commit. `strata setup` takes the
ready-made engine of exactly that release, or compiles the recorded source (then it needs the CUDA toolkit and CMake).
`git ls-files -s third_party/llama.cpp third_party/strata` shows what your copy records.

If an update broke something, go back:

```bash
git log --oneline -- third_party patches        # find the last commit that worked
git restore --source=THAT_COMMIT --staged --worktree -- patches third_party/llama.cpp third_party/strata
bin/bun-engine build && bin/bun-engine strata setup
```

## 3. Build (host-only, always)

```bash
cmake -S host -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
ninja -C build-linux
```

- The full build takes a while on 2 cores; build only what you need first:
  `ninja -C build-linux bun-engine bun-engine-server fpga_pack_weights bench_decode_profile tf_cpu_speed`.
- Optional speedups, same flags as upstream: `-DBUN_ENGINE_ENABLE_THINLTO=ON`, `-DBUN_ENGINE_PGO_GEN=ON` / `-DBUN_ENGINE_PGO_USE=ON`.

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

## 4. Get the model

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

## 5. Run host-only (baseline) and verify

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

## 6. Optional: FPGA 1768 boards

Prerequisites (human, hardware side; you cannot do these): board installed, `tf_shell.sof` loaded into the board (the
project never flashes it), BIOS: VT-d on, PCIe Gen3, MMIO above 4 GB; kernel command line contains
`intel_iommu=on iommu=pt`; warm reboot after loading the bitstream.

```bash
lspci -nn | grep -i 1172:e003                 # every board must be listed
sudo scripts/setup_linux_fpga.sh              # binds every 1172:E003 to vfio-pci (ask first), prints link speed + NUMA node
```

Check: each board prints `-> vfio-pci, link 8.0 GT/s PCIe x8`. If the link is lower, report it, do not continue.

Make the weight images for this PC. Board and CPU compute every matrix together; the shares must fit the CPU, so do not copy shares from somewhere else.
Needs `models/.../AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (section 4), `ninja -C build-linux`, and about 11 GB of free disk space per board.

```bash
CARDS=1 bin/bun-engine board plan       # check: "CPU" shows a speed, "estimate" more tok/s than "CPU alone"
CARDS=1 bin/bun-engine board rank       # optional, 5 to 10 minutes. check: "counted : ... prompt and ... answer tokens". Own texts: board rank FILE FILE
CARDS=1 bin/bun-engine board pack       # check: the last line starts with "ready"
CARDS=1 bin/bun-engine board tune       # board bound, no server running, 15 minutes. check: the last line starts with "result"
```

- Report the whole output of `plan` and `tune`; all measurements are in `runs/board-tune.log`.
- Without `--alone` the shares are for half of the CPU, as `dual` divides it. If the board server is to run alone, use `--alone` with every command.
- `rank` counts which experts the model uses, because one board holds only about half of them. The server goes on counting in `runs/oracle/hotness_own.json`; a new
  `board pack` after some days of use can be a little faster. Without it every layer keeps the same number of experts on the board.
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

The new core ([reference](README.md#new-fpga-core-the-whole-model-on-the-boards)) is only worth building on if these say so. Report all numbers.

1. **The GPUs alone, with Strata** ([section 7a](#7a-nvidia-gpus-with-strata-recommended-for-gpus)). Start it, then in a second terminal:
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
   fpga/shell/make_nc_probe.sh         # writes nc_probe.qsf and prints the build commands
   build-linux/nc_probe --live         # after the HUMAN has loaded nc_probe.sof and rebooted warm. Goal: "PASS" and at least 30 GB/s with IQ3_XXS and 8 tokens
   ```
   The build has never been tried. If Quartus reports an error in `nc_prims.sv` (DSP blocks), report the message word for word.

## 7a. NVIDIA GPUs with Strata (recommended for GPUs)

[Strata](https://github.com/Niko1221/Strata) (MIT) is an engine written for models of this kind. `bin/bun-engine strata` fetches a pinned, unchanged version, lets Strata's own
setup install its ready-made engine and prepare the model, and starts it with settings for small cards. **Never run on a real GPU with these settings: report errors word for word.**

| Item | Need | Check |
|---|---|---|
| GPU | RTX 20 or newer, 6 GB or more. A GTX 16 (1660) works as second card or alone ([notes](#a-gtx-1660-computes-the-model)), never run here | `nvidia-smi` lists it |
| Driver | 580 or newer. With an older one the script picks Strata's experimental CUDA 12 engine | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| CUDA toolkit | not needed | - |
| Python | 3.10 or newer with venv; without it Strata's setup calls `sudo apt-get install` by itself, so check first | `python3 -c 'import venv, ensurepip, sys; print(sys.version_info >= (3, 10))'` prints `True` |
| RAM | 16 GB (target), also for the 256K window: experts that do not fit are read from the SSD (offloading), slower, not measured | `free -g` |
| Disk | SSD with about 50 GB free: 28 GB model, 20 GB prepared files | `df -h .` |

Ask the human before the first two commands: they download about 28 GB and 3 GB.

```bash
bin/bun-engine download UD-IQ3_XXS        # needs aria2 and the submodule
bin/bun-engine strata setup --dry-run     # check: "model   : .../UD-IQ3_XXS (yours, not changed)" and "--gpu N" with N = the fastest card
bin/bun-engine strata setup               # check: the last line starts with "ready"
bin/bun-engine start qwen --dry-run       # check: "cards" names the right cards, "window" the wanted size
bin/bun-engine start qwen                 # check: "ready   : http://127.0.0.1:8080/v1"; the first start takes a few minutes
```

The server runs in the background: `bin/bun-engine logs qwen` shows its output, `bin/bun-engine stop qwen` ends it. Then:

```bash
bin/bun-engine status                    # check: "qwen   ready"
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'     # check: a sensible answer
bin/bun-engine bench --runs 3 --json strata.json     # report the numbers
```

If the answer is nonsense, stop it and start it with `--helpers none` (main card only), then with `--set STRATA_SM75_PERF=0`, and report which of them helps.

**Two people at once:** does `--parallel 2` bring more tok/s in total, or does it only shorten the wait? Send the same two requests to both kinds of
server and compare the lines "in total":

```bash
bin/bun-engine bench --users 2 --json strata-queued.json        # server started as above (or with start-tuned.sh)
bin/bun-engine stop qwen && bin/bun-engine start qwen --parallel 2
bin/bun-engine bench --users 2 --json strata-parallel.json
```

**Find the fastest settings** (stop the server first; about an hour, nobody needs to be there). It keeps what makes answers faster, and an exact
switch also when it only reads prompts 10 % faster:

```bash
bin/bun-engine stop qwen                  # tune starts and stops the server itself
bin/bun-engine strata tune                # report the whole output and runs/strata/tune.json
bin/bun-engine strata check               # check: "same answers". Otherwise leave out switches as it says
bin/bun-engine start qwen                 # from now on: uses runs/strata/start-tuned.sh
```

`failed` behind a try is normal for settings that do not fit these cards.

#### A GTX 1660 computes the model

6 GB, no tensor cores. Same commands as above; **nothing here has run on one**.

- Strata turns its faster prompt path for these cards on by itself: nothing to set.
- `tune` also tries `STRATA_SM75_PERF=0` and `STRATA_Q8_V70=1` (same answers), and offers `STRATA_SELECT_SIMT=1` (answers change a little: add it with `--set` yourself).
- Memory is the tight part. `tune` tries the smaller draft layer (0.4 GB less on the card). A monitor on another card frees more.

**All numbers in one report** (with the tuned settings, if there are any): `bin/bun-engine measure qwen` writes `runs/measure/qwen.md`, send this back.
It also measures behind a long prompt, with the window in 4 bits and 2 requests at once, and notes the most RAM and swap in use. For an RTX 2060 or
GTX 1660 alone: [each card alone](#each-card-alone-at-256k-tune-and-measure).

**Two cards** can work together in three ways. `tune` tries them all:

| Option | Main card | Second card |
|---|---|---|
| default | the whole model and the most used experts | holds the next experts and computes them |
| `--helpers peer:N` | the same | also computes experts while a prompt is read |
| `--split 12 --pipeline` | layers 12 to 39 and the output | layers 0 to 11 with their experts; starts on the next step while the main card still checks this one |

**Large windows.** The default is 262144 tokens. What costs speed there, and what to change:

| Option | Effect |
|---|---|
| `--ctx 32768` | everything on the card: about as fast in a new chat, a little more room for experts |
| `--kv-resident N` | tokens of the window that stay on the card (32768; on a card of 8 GB or less `tune` also tries 16384, 8192 and 4096). `strata-*.log` in `runs/strata/src/terminal` says `OVERFLOW (too few resident cells)` if that is too little |
| `--kv q4_0` | half the space, answers change a little |
| `tune --fill 150000` | tunes behind a longer prompt than the default 70000 tokens; every such try takes several minutes |

**More speed from the PC itself:**

- **Monitor on another output:** `strata run` tells how much memory of the main card other programs use. A monitor on the second card or on the CPU's graphics frees it.
- **2 MB memory pages:** `strata run` prints the command with the right number. Ask the human (sudo). It needs 32 GB of RAM or more and works best right after booting.
- **Do not use** Strata's `STRATA_ROUTE_PRIOR`, `STRATA_ROUTE_TAIL_SKIP` or `STRATA_KVA` without the human's consent: they are faster because they change the answers.

**One board as well:** `CARDS=1 bin/bun-engine dual --strata` ([details](#two-servers-gpus-and-boards-side-by-side-dual)).

**Optional: guesses from your project** (for coding; [what it does and gains](docs/lookup.md)). Needs the CUDA toolkit (`nvcc`), CMake and a C++ compiler.
Never run on a real GPU: report errors word for word.

```bash
bin/bun-engine strata lookup build                           # check: the last lines start with "built" and "now"
bin/bun-engine start qwen --lookup /path/to/your/project     # check: the engine log says "strata store: workspace ... files"
```

**Optional: the engine compiled here** instead of the ready-made one, from the same pinned source, unchanged. Only needed to change the engine
later ([the plan](README.md#-plan)). Needs the CUDA toolkit (`nvcc`), CMake and a C++ compiler; the installed engine stays. It compiles with CUDA 12.8 for the
RTX 3060's generation (40 minutes on 2 CPU cores, less with more); **never run on a GPU**.

```bash
bin/bun-engine strata build                                  # check: the last lines start with "built" and "now"
bin/bun-engine start qwen --own                              # the same settings, our engine (stop a running one first)
bin/bun-engine measure qwen                                  # then also has the line "strata, our build" to compare
```

**Optional: a LoRA adapter** (a small trained add-on, for example for coding; [every step](docs/lora.md)). No adapter comes with this repository, and
nothing of it has run on a GPU. With an `adapter.gguf` for Qwen4:

```bash
bin/bun-engine lora merge adapter.gguf --name coder         # a copy of the model files with the adapter added; needs build
Q4_MODELS=$PWD/models/lora/coder bin/bun-engine strata setup --label coder
bin/bun-engine start qwen --label coder                     # without --label: the model as it was
```

**The coding adapter to try** (issue #2), ready-made ([model page](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF), 77 MB, Apache-2.0
by its card). Its card says: trained on 400 DeepSeek-V4.1-Flash examples, no benchmarks. **Untested here.** Every step, from the download (ask the
human first) to comparing the answers with and without it: [docs/lora.md](docs/lora.md#the-ready-made-coding-adapter-issue-2).

**Remove it:** delete `runs/strata`. Everything is in there: source, engine, settings, prepared model.

## 7. Optional: NVIDIA GPU through Bantam (llama.cpp; can use the boards in the same chat)

Bantam runs everything but the routed experts on the GPU, the FPGA boards run the experts. Needs the CUDA toolkit, clang,
cmake, ninja, Python 3 and ~16 GB of free disk space. Never run on a real GPU or board so far: report errors verbatim.

```bash
git submodule update --init
scripts/gpu_driver.sh           # check: last line "result    ready"; otherwise ask the human before: scripts/gpu_driver.sh install
bin/bun-engine build             # check: the last line starts with "BUN_ENGINE:"
bin/bun-engine split-model       # MODEL=... if the GGUF is elsewhere
CARDS=0 bin/bun-engine run --dry-run      # check: a line "plan    : AitherZeal ..."
CARDS=0 bin/bun-engine run       # GPU + CPU experts; test it with the curl command of section 5
```
With boards (after section 6 up to the vfio setup; the images here are different ones, experts only):
```bash
CARDS=3 bin/bun-engine pack
CARDS=3 bin/bun-engine run       # check: "[bun-engine] experts on 3 FPGA board(s): 10240 of 10240 resident"
```
Unsloth's UD-IQ3_XXS instead of AitherZeal (no `split-model` / `pack` step):
```bash
bin/bun-engine download UD-IQ3_XXS
CARDS=3 bin/bun-engine layers UD-IQ3_XXS              # check: "... layers go to the boards"; report the type list
CARDS=3 bin/bun-engine run --quant UD-IQ3_XXS         # check: "[bun-engine] N expert layers go to 3 FPGA board(s)"
```
Newer Bantam: `bin/bun-engine update` (goes back by itself if the new version does not work). Details: `docs/bantam.md`.

### Find the fastest settings (do this first on real hardware)
```bash
bin/bun-engine build                   # check: the GPUs are listed at the end
CARDS=0 bin/bun-engine tune            # CARDS = number of boards; one of two GPUs: CUDA_VISIBLE_DEVICES=0
runs/bantam/start-tuned.sh             # the fastest setup, OpenAI-compatible API on 127.0.0.1:8080
```
Every try loads the model again. Report the whole output and `runs/bantam/tune.json` to the human; the log of the last try is
`runs/bantam/tune.log`.

### Several GPUs and boards together (cluster)
```bash
CARDS=0 bin/bun-engine cluster --mtp          # two GPUs, no board: shared expert cache + draft head; needs ~18 GiB RAM (not on 16 GB)
CARDS=1 bin/bun-engine cluster --dry-run      # check: every GPU is listed; "cache misses of N layers" (needs ~18 GiB RAM)
CARDS=1 bin/bun-engine cluster                # OpenAI-compatible API on 127.0.0.1:8080
# check in the log: "[bun-engine] experts: N MoE layer calls on the FPGAs" with N > 0
```

### Several people at the same time (serve)
Ask the human before you open a port to the network: plain HTTP, no encryption.
```bash
bin/bun-engine build                                          # needed once after an update: contains the equal time split
bin/bun-engine users add NAME                                      # one key per person; hand it over privately
CARDS=0 bin/bun-engine serve --users 4 --mtp --dry-run             # check: "users   : 4 at a time" and no note about a missing time split
CARDS=0 Q4_HOST=<LAN address> bin/bun-engine serve --users 4 --mtp      # check: "ready   : http://..."
BENCH_KEYS=<key1>,<key2> bin/bun-engine bench http://<LAN address>:8080 --users 2      # check: similar tok/s for every user
```
Keys are in `runs/bantam/users.txt` (never commit it); adding and removing works while the server runs.

### Muse Glimmer 1.5 30B
Dense model, other files and another planner than Qwen4. Default file: ternary hybrid, see [Muse, ternary](#muse-ternary). **With boards** you
need the Q4_K file instead. Ask before downloading (15.7 GB). Needs ~16 GB of free RAM with `CARDS=0`, more than the 16 GB target PC has free. On one RTX 3060 the ternary hybrid is the
main path ([Muse ternary on one RTX 3060](#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)); Q4_K is the
[second option](#second-option-on-one-rtx-3060-12-gb-muse-glimmer-q4_k).
```bash
bin/bun-engine build                     # check: no "error:", prints "Linking CXX shared module libggml-bun-engine.so" (or "no work to do")
bin/bun-engine download muse-q4k
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
CARDS=4 bin/bun-engine start muse --dry-run   # check: "FPGA    : 4 board(s): feed-forward weights of N layers" with N > 0
CARDS=4 bin/bun-engine start muse             # check in "bin/bun-engine logs muse": "[bun-engine] N feed-forward layers (6656 x 19968) go to 4 FPGA board(s)"
```
Details and limits: `docs/muse.md`.

### Embeddings (for search in your own files)

A small model beside the chat model, [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) (Apache 2.0, many languages,
1024 numbers per text), served by llama-server on the CPU, so the card stays with the chat model. Ask before downloading (640 MB). Tried on a CPU
with a small stand-in model only, not yet with this one.

```bash
bin/bun-engine build                                    # if not done already
bin/bun-engine download embed                                # check: "checksum ok"
bin/bun-engine start embed                                   # check: "ready   : http://127.0.0.1:8081/v1/embeddings"
curl -s http://127.0.0.1:8081/v1/embeddings -H 'Content-Type: application/json' -d '{"input":["hello"]}'   # check: "embedding" with numbers
```

It takes about 2 GB of memory (estimated: the weights and the cache for 8192 tokens). `--gpu N` puts it on card N instead, which then has that much
less for the chat model; `--port` moves it. A text may have up to 8192 tokens. Queries work a
little better with a one-line instruction in front, as the model page shows.

### Speech (text to speech)

[NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) speaks text in nine languages (German and English among them) with 22 built-in
voices. It runs on the processor (AVX2), so the card stays with the chat model. Tried with stand-ins only, **not yet with the model**: nothing about
its speed or sound on this PC is measured.

**Before the download, the human does this:** accept the model's terms at the link above with their own Hugging Face account, read its licence
(NeuTTS Open License 1.1) and make a token with read access. Ask before downloading (the package about 125 MB, the model about 80 MB).

```bash
bin/bun-engine speak setup                           # its own Python environment in runs/speak, with neutts 2.0.1
runs/speak/venv/bin/hf auth login                    # once, the human: paste the token
bin/bun-engine download neutts                       # check: "downloaded into .../models/speak/neutts-mini-1"
bin/bun-engine start speak --language de             # check: "ready   : http://127.0.0.1:8082/v1/audio/speech"
curl -s http://127.0.0.1:8082/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Guten Morgen.","voice":"jonas","response_format":"wav"}' -o speech.wav   # check: speech.wav plays
bin/bun-engine speak measure                         # first audio, speed and memory: runs/measure/speak.md
```

On NixOS run these inside `nix-shell`: the package's libraries need what the shell puts into `LD_LIBRARY_PATH`.

| Request field | Meaning |
|---|---|
| `input` | the text, up to 4096 characters; long text is spoken sentence by sentence |
| `voice` | a voice from `GET /v1/audio/voices` (German: `jonas`, `lena`, `felix`); none or `alloy`: `--voice`, else the first voice of the language |
| `language` | the text's language (`de`, `en`, ...); without it the voice's, without a voice `--language` (`en`) |
| `response_format` | `mp3` (default), `wav`, `flac`, `opus`, or `pcm` (16 bit, 24 kHz, one channel), which is sent while it is made |

- **This PC only.** It listens on 127.0.0.1, also with `Q4_HOST`, and has no key: every program on this PC can use it.
- **Nothing is sent or fetched.** The library's usage report is off, and the server never downloads: all files come from the `download` commands.
- **Cloned voices:** clone a voice only with the speaker's permission. Run `download neutts-clone` (about 50 MB), then put a recording of 5 to 8
  seconds and its exact words into `models/speak/voices/` as `NAME.de.wav` and `NAME.de.txt` (without `.de`: the server's language). `NAME` is the
  voice after the next start. Recordings stay out of git.
- **Japanese** needs `download neutts-japanese` (107 MB).
- **Beside the chat model:** run `bin/bun-engine bench` once alone and once during `speak measure --repeat 20` to see what speaking costs it.

### bun-engine: start, stop, status and a web page
[`bin/bun-engine`](bin/bun-engine) is the one command line of the repo. `start` runs a server of the sections above in the background; build and
download first, as described there. It took over from `scripts/bantam.sh`, which is gone: the commands have the same names (only `model` is now
`split-model`), and `bun-engine help NAME` explains one. Tried with stand-ins only (`python3 tests/bantam/cli_check.py`), and the background
servers also with llama-server and a tiny model on the CPU; not with a card or a real model file.
On NixOS run it inside `nix-shell`.

```bash
export PATH="$PWD/bin:$PATH"          # once per shell, in the repo
bun-engine start muse --ctx 16384     # check: "ready   : http://127.0.0.1:8080/v1"
bun-engine status                     # check: "muse   ready"
bun-engine logs muse -f               # the server's output; Ctrl-C ends only the watching
bun-engine stop                       # check: "muse   stopped"
```

| Command | What it does |
|---|---|
| `start muse\|qwen\|bantam\|cluster\|ternary\|host\|embed\|speak [options]` | starts and returns when the server answers; options as for `muse`, `strata run`, `run`, `cluster`, `ternary run`, `host`, `embed`, `speak`. `--port N`; `--no-wait` returns at once; `--dry-run` only prints the plan. `qwen` uses `runs/strata/start-tuned.sh` of `strata tune` if it is there |
| `start pool` | all loaded models behind one address, port 8000 ([below](#hardware-pools-several-models)) |
| `stop [NAME]` | ends the server and everything it started; without a name all of them, the web page too |
| `status [--json]` | state (`loading`, `ready`, `stopped`), address, process, running time, video memory |
| `logs [NAME] [-f] [-n N]` | the server's output, also after it ended |
| `web [--port N]` | the web page, port 8090 |
| `help [NAME]`, `help --json` | all commands, or more about one; `--json` is what the web page is built from |
| `strata`, `muse`, `run`, `cluster`, `download`, `build...`, `bench`, `measure`, ... | run in this terminal; `help` lists them all |

`muse` and `qwen` both use port 8080: run one of them, or give the second `--port`. State, logs and the web page's key are in `runs/cli/`.
Nothing starts by itself after a reboot.

**Web page.** `bun-engine web` prints a link like `http://127.0.0.1:8090/#...`. The page shows the servers, the pool and the logs, and its buttons run
the commands above. The part after `#` is the key: whoever has the link can start and stop servers and set their options, so do not pass it on.
The page listens on this PC only; from another one, run `ssh -L 8090:127.0.0.1:8090 USER@THIS-PC` there and open the same link. Servers started from
the page get the environment (`CARDS`, `Q4_HOST`, ...) of the shell that ran `bun-engine web`.

**Updates.** The page has no list of commands of its own: its servers, buttons and forms come from the table in `bin/bun-engine`. After an update
(`git pull`) the running web server takes over the new table, restarts itself in place if `scripts/web.py` changed, and an open page loads itself
again; the link stays the same. A web server started before 26 December 2026 cannot do that yet: `bun-engine stop web`, then `bun-engine web`, once.
A running pool server keeps its old code until it is stopped and started.

### Hardware pools: several models
`bin/bun-engine start pool` (it runs [`scripts/pools.py`](scripts/pools.py)) starts one model server per pool and one address in front of them
(default port 8000). The `model` field of a request is the pool's name. First build and download what each engine needs, as in its own section.

```bash
bin/bun-engine pool example > runs/pools.json       # then edit
bin/bun-engine pool plan                            # check: every pool with its GPU, boards and cores, no "pools:" error
bin/bun-engine start pool                           # check: "ready   : NAME" for every model
```

#### Several Qwen4 models
There are two ways. Both work with `bin/bun-engine` and with its web page.

**Copies (fits one 12 GB card).** One model is loaded and answers under several names. Each copy counts as one more parallel user of that
server, so no second model is loaded. The names share its speed; with `cluster` and `muse` they also share the window equally.
Adding or removing a copy restarts that server.

```bash
bin/bun-engine pool add qwen --engine strata
bin/bun-engine pool add qwen-agent --like qwen
bin/bun-engine pool add qwen-chat --like qwen
bin/bun-engine start pool
```

**Separate models (one card each, or `cluster` with `vram`).** Each is its own process with its own files, chosen with `--quant`
(`strata`, `cluster`) or `--label` (`strata setup --label NAME`). Each may keep about 14 GB of expert weights in RAM, so two need
far more than 16 GB. Not tried on real cards.

```bash
bin/bun-engine pool add qwen --gpus 0
bin/bun-engine pool add qwen-own --gpus 1 --label mine
bin/bun-engine pool use qwen qwen-own     # run exactly these, unload all others
```

| Setting | Meaning |
|---|---|
| `engine` | `strata`, `cluster`, `muse`, `ternary` or `board` |
| `gpus` | card numbers of `nvidia-smi`, or the name of an entry in `gpu_pools` |
| `vram` | MiB per card (`cluster`, `muse`). Two pools may share a card only if both set it and the sum fits the card |
| `boards`, `cores` | how many FPGA boards and physical CPU cores |
| `args`, `model`, `env` | further options of the engine; the GGUF (`muse`) or repo (`ternary`); environment |
| `off` | `true`: in the file, but not loaded; it takes no card, board or core |
| `like` | name of another model: this one is a copy that shares its server (see above) |

- A shared card computes the two models in turns. Leave a few hundred MiB free for CUDA itself.
- Every model is its own process, so a crash stops only that pool.
- Not tested: real GPUs, boards and models. Check: `python3 tests/bantam/pools_check.py` and `cli_check.py` (stand-in servers).

#### Add, load, unload and swap models while the pool runs
With [`bin/bun-engine`](#bun-engine-start-stop-status-and-a-web-page), which edits `runs/pools.json`, checks it and tells the running pool server.
On one RTX 3060 one of the two big models fits at a time:

```bash
bin/bun-engine pool group main --gpus 0                     # optional: a name for a group of cards
bin/bun-engine pool add muse --pool main -- --ctx 16384    # check: "added   : model muse"
bin/bun-engine pool add qwen --pool main --off             # in the file, not loaded
bin/bun-engine start pool                                   # check: "ready   : muse"
bin/bun-engine pool switch qwen                            # check: "unloaded: muse" and "ready   : qwen"
bin/bun-engine pool                                         # card pools, models and what is loaded
```

| Command | What it does |
|---|---|
| `pool add NAME [--engine E] [--pool P \| --gpus 0,1] [--vram MiB] [--cores N] [--boards N] [--model FILE] [--off] [-- options]` | adds a model and loads it. `--engine` can be left out for the names `muse` and `qwen`, the card on a PC with one card |
| `pool load NAME...` / `unload NAME...` / `remove NAME` | the other models keep running |
| `pool switch NAME` | loads NAME and unloads the models on its cards |
| `pool group NAME --gpus 0 [--vram MiB]` / `pool ungroup NAME` | the named groups of cards (`gpu_pools`) |
| `pool swap OLD NEW` | unloads OLD, then loads NEW; a `muse` or `qwen...` not in the file yet takes OLD's cards |
| `pool reload` | takes over a `runs/pools.json` edited by hand |
| `pool mode per-card\|bundled` | writes the pool for this PC: one card per model, or all cards for one model ([below](#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)) |

- Cores are split equally unless a model has `--cores`. Loading a model can then take cores from a running one, which is restarted (the command
  says so). Unloading restarts nothing: a model keeps its cores until it is restarted (`pool unload`, then `pool load`).
- A request for a model that is not loaded gets HTTP 503; it is not loaded by itself. Requests to a model that is being unloaded are cut off.
- In the pool Qwen4 starts with plain `strata run`, not with `start-tuned.sh`: put the settings of `strata tune` into the model's `args` and `env`.

#### Muse ternary on one RTX 3060 12 GB (the main path for Muse)

The ternary files fit the 3060 whole, with no layer in system RAM, if enough of its memory is free: about 11,150 MiB for the hybrid and
8,500 MiB for the pure file (planned at 16K, not measured on a card). A desktop on the same card can leave too little for the hybrid: run the
PC without one, or take the pure file.

- **Hybrid** (default, 11.7 GB): estimated 22-23 tok/s on the 3060 alone, 16K, no draft. **Nothing measured.**
- **Pure ternary** (8.8 GB): estimated ~34 tok/s, same conditions. **Nothing measured.**

1. Find the 3060's number: `nvidia-smi -L` (call it `N` below), and its free memory: `nvidia-smi --query-gpu=memory.free --format=csv`.
2. Build, download and run:
```bash
bin/bun-engine build                                     # needs the CUDA toolkit; check: no error at the end
unset MUSE_MODEL                                              # if it is still set, muse would run that file
bin/bun-engine download muse                                  # hybrid, 11.7 GB; ask the human first. check: "checksum ok"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --ctx 16384 --dry-run   # check: "CPU     : feed-forward weights of 0 layers"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --ctx 16384
```

For the pure file, run `bin/bun-engine download muse-ternary` and set `MUSE_MODEL` to `models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf`
before the last command. The ternary kernels in CUDA have not been measured on these cards.

**Measure it** (nothing of this has been measured on a card yet). Stop the server first (`bin/bun-engine stop muse`); every setting loads the model again:

```bash
CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine measure muse --list      # the settings, and which download a missing one needs
CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine measure muse             # report: runs/measure/muse.md, send this back
```

It runs the hybrid at 16K, 64K, 128K, 256K and 256K with the KV cache in RAM (`--kv-host`), from 64K on also behind a long prompt, and keeps three
sample answers. With the files of `download muse-fast` and `download muse-iq3` it measures those too. A setting that does not start is noted in the
report and the next one still runs. `--lookup /your/project` adds drafts from your files, `--only 256K` runs a part.

The ternary files answer worse than Q4_K: perplexity 9.25 for the hybrid and 16.93 for the pure file, against 6.3 for Q4_K (the authors'
WikiText-2 numbers, [docs/muse.md](docs/muse.md#the-model-files)).

The server runs in the background: `bin/bun-engine status`, `logs muse`, `stop muse` ([commands](#bun-engine-start-stop-status-and-a-web-page)).

#### Second option on one RTX 3060 12 GB: Muse Glimmer Q4_K

The Q4_K file is 15.7 GB and the card has 12 GB of video memory, so some layers stay in system RAM and every token is slower.
The estimate is 4-7 tok/s at 16K, and it is probably too high ([docs/muse.md](docs/muse.md#with-an-rtx-3060-12-gb)). **Nothing measured.**
Needs about 24 GB RAM (more than the 16 GB target PC has) and the CUDA toolkit. Ask the human before the download (15.7 GB).

1. Find the 3060's number: `nvidia-smi -L` (call it `N` below).
2. Build and download:
```bash
bin/bun-engine build                         # check: no error at the end
bin/bun-engine download muse-q4k                  # check: "checksum ok"
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```
3. Check the memory plan before the first run. `--dry-run` shows what goes on the card and the video memory per part (the `VRAM    :`
   line). `--plan-compare` lists, per KV cache type and buffer size, how many layers stay off the card:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --ctx 16384 --dry-run
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --ctx 16384 --plan-compare
```
4. Run:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --ctx 16384
```

- `muse` picks the KV cache type and buffers to fit. `--kv q4_0` is the default; 256K is possible only if the plan says it fits.
- **Slower than the 3-bit file on the same card.** The 3-bit file fits the card whole and is the faster choice by estimate
  ([3-bit on one 3060](#rtx-3060-12-gb-qwen4-and-muse)). Use Q4_K when quality matters more than speed.
- Boards do not help a single 3060 setup on this path unless you add them as described under [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b).
- `unset MUSE_MODEL` before going back to the ternary files.

#### Muse on Strata, to compare (3-bit or Q4_K)

Nothing to build: Strata's setup downloads a ready-made engine (about 600 MB with CUDA 13, 900 MB with CUDA 12) and Python packages. **Nothing has run on a card**, and the ternary
files do not work here. Ask the human before the downloads. `N` is the 3060's number (`nvidia-smi -L`).

```bash
bin/bun-engine download muse-fast                          # check: "checksum ok" twice
bin/bun-engine strata setup --muse --main N                # check: the last line starts with "ready"
bin/bun-engine start muse --strata --main N                # check: "ready   : http://127.0.0.1:8080/v1"
```

Memory, options and limits: [docs/muse.md](docs/muse.md#muse-on-strata). Compare the two with `bin/bun-engine measure muse`
(row "3-bit in Strata").

#### RTX 3060 12 GB: Qwen4 and Muse
The 3060 is **added** to the RTX 2060 and the GTX 1660: Qwen4 runs on the 2060, Muse on the 3060 and the 1660. No board needed. Not tested on real cards.
Needs the CUDA toolkit (for Muse) and three PCIe slots. Ask the human before the downloads (about 28 GB, 11.7 GB and 3 GB).

1. Find the card numbers. [`configs/pools-rtx3060.json`](configs/pools-rtx3060.json) assumes `0` = 2060, `1` = 1660, `2` = 3060. If your list differs,
   change `gpus` in the file and `--main` in step 2.
```bash
nvidia-smi -L                                     # check: three cards, one of them "RTX 3060"
```
2. Prepare both models:
```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine strata setup --main 0              # check: the last line starts with "ready"
bin/bun-engine build                         # check: no error at the end
bin/bun-engine download muse
```
3. Check, then start. The file gives each model 3 physical CPU cores (a CPU with 6 or more); lower `cores` on a smaller one.
```bash
bin/bun-engine pool plan configs/pools-rtx3060.json       # check: "qwen ... GPU 0" and "muse ... GPU 2,1", no "pools:" error
mkdir -p runs && cp -i configs/pools-rtx3060.json runs/pools.json   # ask the human before replacing an existing one
bin/bun-engine start pool                                 # check: "ready   : qwen" and "ready   : muse"
```

- **With less than 24 GB RAM, or with the 3060 as the only card, run one model alone,** as below.
- **Muse alone:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 CARDS=0 bin/bun-engine start muse --ctx 16384` (`2,1` adds the 1660).
- **Qwen4 alone:** `bin/bun-engine strata setup` picks the fastest card (the 3060) if `--main` is left out. Estimated 54-77 tok/s, 67-96 for code.
- **3060 instead of the 2060, or as the only card:** skip the pools. Use the two "alone" lines with the number from `nvidia-smi -L`.
- Muse speed, estimated: about 22-23 tok/s on the 3060 alone, 25 with a second card ([table](docs/muse.md#with-an-rtx-3060-12-gb)).
- **Most tok/s for Muse on the 3060 alone:** a 3-bit file with a small draft model ([details](docs/muse.md#--fast-drafting-with-a-small-model)). Ask the human
  before the download (13.5 GB). On NixOS run the commands inside `nix-shell`. With more cards than the 3060, put
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` in front of the command (N: its number in `nvidia-smi -L`).
```bash
bin/bun-engine build                                          # check: no error at the end
bin/bun-engine download muse-fast                                  # check: "checksum ok" twice
CARDS=0 bin/bun-engine start muse --fast --ctx 16384 --dry-run     # check: "CPU     : feed-forward weights of 0 layers", "draft   :"
CARDS=0 bin/bun-engine start muse --fast --ctx 16384
```

#### Strata forks: faster kernels and a second Muse engine (RTX 3060)
Taken from forks of [Strata](https://github.com/Niko1221/Strata). Both parts are built here, **neither has run on a card of this project**, and what
they gain on an RTX 3060 is unknown: measure. The RTX 2060 and the GTX 1660 get nothing from them. All of it is optional.

**Qwen4:** three kernels ([`patches/strata-forks`](patches/strata-forks/README.md)) in our own build of Strata, after `strata setup`. In `nix-shell` on NixOS.
```bash
bin/bun-engine strata build             # check: the line starting with "built   :" (compiles for a long time)
bin/bun-engine strata tune --own        # check: lines starting with "fork:", then "best    :"
bin/bun-engine strata check             # check: "same answers"
```
`strata tune` without `--own` measures the installed engine; keep the start file of the faster of the two (`tune` overwrites it). `bin/bun-engine start qwen`
uses that file.

**Muse:** the engine of [alesha-pro/strata](https://github.com/alesha-pro/strata) for RTX 30 cards, on one card. It needs CUDA 13, which NixOS 25.05 does
not have: [`shell-glimmer.nix`](shell-glimmer.nix) takes it from nixos-26.05 and changes nothing on the system. Ask the human before the download (12.6 GB).
```bash
nix-shell shell-glimmer.nix                         # once, to build (NixOS; elsewhere: CUDA 13, cmake, OpenSSL, Python with jinja2 and tokenizers)
bin/bun-engine build-glimmer15                      # check: the line starting with "built   :"
bin/bun-engine download muse-glimmer15              # check: "checksum ok" twice
exit
bin/bun-engine start muse --glimmer15 --dry-run     # check: "on card" names the number of the RTX 3060
bin/bun-engine start muse --glimmer15               # check: "ready   : http://127.0.0.1:8080/v1"
```
- **Window:** 256K (`--ctx N` for less). Read off its code, it then takes up to about 8 GB of RAM. Its author's run on an **RTX 3090** read 260,656
  tokens in 11,760 MiB of video memory; whether that fits a 3060 that also drives a screen is not tested (`--ctx` smaller helps).
- One request at a time, no draft model, no images, no FPGA boards, and no key: leave the address at 127.0.0.1.

**One card per model, or all cards for one.** `pool mode` reads the cards of this PC and writes `runs/pools.json` (the old one stays as `.bak`).

| Command | What it sets up |
|---|---|
| `bin/bun-engine pool mode per-card` | two models at once: Muse on the 3060 (with the engine above if it is built, window 64K), Qwen4 on the next card |
| `bin/bun-engine pool mode bundled` | every card for one model, 256K for Muse (llama.cpp); `bin/bun-engine pool switch muse` or `qwen` changes over |

```bash
bin/bun-engine pool mode bundled        # check: "mode    : bundled"
bin/bun-engine start pool               # check: "ready   : qwen"
```
**On 16 GB of RAM use `bundled`.** `per-card` loads two models and wants 24 GB or more: expect swapping or a failed start.

#### Two models on two cards: Qwen4 on the RTX 2060, Muse on the GTX 1660
No board needed. Not tested on real cards. Needs the CUDA toolkit (for Muse). Ask the human before the downloads (about 28 GB, 11.7 GB and 3 GB).

1. Find the card numbers. In the steps below the 2060 is `0` and the 1660 is `1`; swap them if your list differs.
```bash
nvidia-smi -L                                     # check: one line per card, with number and name
```
2. Prepare Qwen4 (Strata, on the 2060):
```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine strata setup --main 0              # check: the last line starts with "ready"
```
3. Prepare Muse (llama.cpp, on the 1660):
```bash
bin/bun-engine build                         # check: no error at the end
bin/bun-engine download muse
CARDS=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 bin/bun-engine start muse --ctx 8192 --dry-run   # check: it names the GTX 1660, no error
```
4. Write `runs/pools.json` (`cores`: physical CPU cores per model; these are for a CPU with 6, adjust to yours):
```bash
mkdir -p runs
cat > runs/pools.json <<'JSON'
{"port": 8000,
 "gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}},
 "pools": {
  "qwen": {"engine": "strata", "gpus": "big", "cores": 4},
  "muse": {"engine": "muse", "gpus": "small", "cores": 2, "args": ["--ctx", "8192"]}}}
JSON
```
5. Check, then start:
```bash
bin/bun-engine pool plan        # check: "qwen ... GPU 0" and "muse ... GPU 1", no "pools:" error
bin/bun-engine start pool       # check: "ready   : qwen" and "ready   : muse"
```
6. One request per model:
```bash
for m in qwen muse; do
  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"'$m'","messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'; echo
done                            # check: a sensible answer from each
```

- Muse (11.7 GB) does not fit the 1660's 6 GB: most of it runs on the CPU from RAM, so expect it to be much slower than on the card alone.
- **With less than 24 GB RAM do not run both at once:** start one pool only (delete the other one from `runs/pools.json`).
- Both models need their RAM at the same time and share the CPU's memory bandwidth. Check `free -h` while both run; heavy swapping means too little RAM.
- `bin/bun-engine stop pool` stops both.

### Two servers: GPUs and boards side by side (dual)
For two requests at a time; one chat does not get faster. Untested on hardware. Needs section 3 (`bun-engine-server`), section 4 (AitherZeal),
section 6 (boards bound, `board pack` done) and for the GPUs either Strata (section 7a, recommended) or `bin/bun-engine build`. The expert-only
images of `bin/bun-engine pack` do not work here.
```bash
CARDS=1 bin/bun-engine dual --strata --dry-run      # check: two "command" lines, no CPU number in both "taskset" lists, no "note"
CARDS=1 bin/bun-engine dual --strata                # check: "ready" for the GPUs and for the boards; Ctrl-C stops both
bin/bun-engine bench http://127.0.0.1:8080 --with http://127.0.0.1:8081      # in a second terminal
CARDS=1 bin/bun-engine dual --ctx 65536             # the same with llama.cpp on the GPUs
```
Window of the board server: 65536 tokens; `CTX=131072` in front of the command costs about 2 % of its speed (measured by the original project).

If the GPU server loses much speed in the "together" column, give the boards fewer CPU cores: `--board-cores N` (default: half), the same number for
`board pack` and `board tune`, because the shares depend on it.

#### A laptop with a GPU as second machine (e.g. Lenovo Legion 5, RTX 2060 6 GB)
Untested on hardware. Wired Ethernet, not Wi-Fi; charger plugged in, performance mode (Fn+Q). Both machines: same repo commit and the
same engine. The laptop does not need the model file.
```bash
# laptop (no board in use):
bin/bun-engine build
bin/bun-engine worker <laptop LAN address>
# main PC (two GPUs):
bin/bun-engine build
CARDS=0 bin/bun-engine cluster --rpc <laptop LAN address>:50052 --mtp --dry-run      # check: an "RPC0" line with the laptop's GPU
CARDS=0 bin/bun-engine tune --rpc <laptop LAN address>:50052                         # also measures without the laptop
```
With `--rpc` the other GPUs (the laptop too) hold fixed layers with their experts, and only the main GPU caches experts, so that no expert
crosses the network. The link has no login and no encryption: ask the human before opening the port, trusted LAN only.
A report of crashes with MoE offload on this laptop type is open in llama.cpp (issue #33480): run a long test before relying on it.

## 7b. Old alternative: bun-engine's own CUDA shard (experimental, not recommended)

Note: `AGENTS.md` states "No GPU dependency, strictly CPU + FPGA". The GPU shard is off by default (`-DBUN_ENGINE_CUDA=OFF`) and nothing else depends on it; do not enable it unless the human asks.

Needs `nvcc` and a sm_75 card (GTX 1660 family; other cards: set `-DCMAKE_CUDA_ARCHITECTURES=<sm>`). **Never compiled or run
on a GPU so far**: expect first-build errors and report them verbatim.

GPU only, no boards yet (host + GPU; `--gpu` without `--fpga`):

```bash
cmake -S host -B build-linux -DBUN_ENGINE_CUDA=ON && ninja -C build-linux
BACKEND=gpu scripts/start_server.sh fg
```
At start-up it prints `[gpu] balance: host ... GPU ... -> share ...` (it measures both and balances the row split so they
finish together; `GPU_SHARE=0.8` forces a fixed share). Boards later: see below.

With boards (the GPU is an additional shard):

```bash
cmake -S host -B build-linux -DBUN_ENGINE_CUDA=ON
ninja -C build-linux
build-linux/fpga_pack_weights ... --out-dir runs/fpga-images-rebal --cards 3 --gpu-weight 5
GPU=1 CARDS=3 GPU_WEIGHT=5 scripts/start_server.sh fg
```

Limits: results are not bit-identical to host-only (about 1e-3 on GPU rows); the planner aborts when the GPU slices do
not fit the VRAM budget (lower `GPU_WEIGHT` or set `--gpu-vram-mb`). Details: `docs/gpu-pool.md`.

## 8. Optional: systemd service

The unit file expects the repo at `/opt/bun-engine`. Ask first, then:

```bash
sudo cp -r "$ROOT" /opt/bun-engine            # or symlink
sudo cp scripts/bun-engine-server.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bun-engine-server
systemctl status bun-engine-server --no-pager
```

Configure through `Environment=` lines (override with `systemctl edit bun-engine-server`): `PORT`, `HOST`, `API_KEY`,
`CTX`, `CARDS`, `GPU`. The unit runs `setup_linux_fpga.sh` before the server (the `-` prefix ignores its failure on
machines without a board).

## 9. Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| `clang++: not found`, or cmake picks gcc | Install clang; pass `-DCMAKE_CXX_COMPILER=clang++` on a **fresh** build dir. |
| Segfault in JIT tests | Must not happen: JIT is called through `ms_abi` (`jit_abi.hpp`). Report with the failing test name; do not change the ABI. |
| `model not found` (rc 2) | Model path wrong: set `MODEL=/path/file.gguf` or put it in `models/qwen4-ternary/`. |
| Very slow first tokens | Model on HDD or cold page cache. Move to SSD; wait for warm-up. |
| `IOMMU inactive` | VT-d off in BIOS or kernel lacks `intel_iommu=on`; needs a reboot (human). |
| `no 1172:E003 device found` | Bitstream not loaded / no warm reboot after loading / board not seated. |
| `image cache ... not usable` | Images made with other settings, another model or another number of boards. `bin/bun-engine board pack` again; it still runs, but starts slowly. |
| `planned weight slices exceed the VRAM budget` | Lower `GPU_WEIGHT` or raise `--gpu-vram-mb`. |
| `mlock` / pinning warnings | Raise `LimitMEMLOCK` / `ulimit -l`. |

## 11. Docker (Linux host only)

The image holds the binaries, not the model. Needs Docker on a Linux host (`docker build` compiles inside; the host CPU needs AVX2).

```bash
docker build -t bun-engine .                                   # host-only
docker run --rm -p 8080:8080 -v /path/to/models:/models:ro bun-engine
curl -s localhost:8080/v1/models                               # verify
```
GPU only (host + NVIDIA, needs nvidia-container-toolkit on the host):
```bash
docker build -t bun-engine-cuda --build-arg BASE=nvidia/cuda:12.4.1-devel-ubuntu22.04 --build-arg CUDA=1 .
docker run --rm --gpus all -e BACKEND=gpu -p 8080:8080 -v /path/to/models:/models:ro bun-engine-cuda
```
FPGA boards (after section 6 on the host: boards bound to `vfio-pci`, images packed): pass the VFIO devices through.
```bash
docker run --rm -p 8080:8080 -v /path/to/models:/models:ro -v $PWD/runs/fpga-images-rebal:/fpga-images:ro \
  --device /dev/vfio/vfio --device /dev/vfio/<group> --ulimit memlock=-1 --cap-add IPC_LOCK \
  -v /sys/bus/pci:/sys/bus/pci:ro -e BACKEND=fpga bun-engine
```
Settings are the same env vars as `scripts/start_server.sh` (`-e CARDS=3 -e GPU=1 -e GPU_SHARE=auto -e API_KEY=...`).
Notes: the server listens on 0.0.0.0 inside the container, so set `API_KEY` before publishing the port beyond localhost.
Hugepages / the host's IOMMU setup stay on the host. **The image was written but not built or run in this session**; report the first build error verbatim.

**A long-running container for Strata** (reported by gredo11dev from Unraid, [#26](https://github.com/BenediktChlopik/bun-engine/issues/26); not
reproduced here):

- Start it with `docker run --init ...`. Without an init that collects ended processes (`sleep infinity` as the first process), a killed server
  stays as a zombie and Strata refuses to start ("lost host child is still present"). Stop it with `strata launch --stop`, not `kill`;
  `docker restart NAME` clears the zombies.
- `docker exec -d` after your SSH session has ended can fail with `runc-process...: no such file or directory` or a misleading
  `"python3": executable file not found`, because the host removed `/run/user/0`. Keep the session open, or run `loginctl enable-linger root`
  on the host (not tried on Unraid).

## 10. What to report back to the human

1. Which sections you completed and the output of every check.
2. What was NOT verified (anything FPGA / GPU / tok/s unless you ran it on real hardware).
3. For a server that failed: the output of `bin/bun-engine logs NAME`.
4. Exact versions: `clang++ --version`, `cmake --version`, kernel (`uname -r`), `git rev-parse HEAD`.
5. Any deviation from this guide and why.

## 12. Reference: speed, FPGAs, users

Background for people; an agent installing the software can skip it. All tok/s figures are estimates unless marked as measured.

Runs Qwen4-35B-A3B on a used RTX 2060 or GTX 1660, on both together, or with old Microsoft FPGA 1768 boards.
Also runs [Muse Glimmer 1.5 30B](docs/muse.md).

**Status:** tested only in simulation so far. No real GPU, board or model file has been used with this fork yet.

> **UD-IQ3_XXS with FPGAs:** the bitstream refused one matrix size of this path. Fixed in simulation, not tested on a real board ([details](docs/muse.md#experts-of-ud-iq3_xxs-on-real-boards)).

### Which setup fits?

- **One or two GPUs:** [`strata`](#start), the fastest by estimate: 55-79 tok/s with both cards, 69-98 for code
- **GPUs + one board:** `dual --strata`, chat on the GPUs, a second model on the board at the same time
- **Several people, one model:** `serve --users N`, everybody gets the same share of the speed
- **GPUs and boards in the same chat:** `cluster --mtp` with `CARDS=1`, slower than `strata` without a board; not tested on a real board
- **Muse Glimmer 1.5 30B:** `muse`, a dense model; FPGAs help only with the Q4_K file (`download muse-q4k`). One RTX 3060: the ternary hybrid
  is the main path ([steps](#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)); other choices are Q4_K and
  [the 3-bit file](docs/muse.md#one-rtx-3060-alone) (`download muse-iq3`)
- **Only boards:** `start_server.sh`, works without a GPU, with the weaker AitherZeal model

Not sure? Start without FPGAs and let `strata tune` find the settings ([Start](#start)).

**Only one board?** It does not speed up a single chat on two GPUs noticeably. Use it as a second server ([why](#what-the-fpgas-are-good-for)).

### Speed estimates with a 256K window (tok/s)

> **Estimates, not measurements.** UD-IQ3_XXS (3-bit). They assume enough RAM for the experts: with the 16 GB of the target PC, expect Qwen4 to be slower.

**Strata, no FPGA**

| GPU | New chat | Code | Window full | Code, full |
|---|---:|---:|---:|---:|
| **RTX 2060 + GTX 1660** | **55-79** | **69-98** | 48-69 | 60-86 |
| RTX 3060 12 GB alone | 54-77 | 67-96 | 47-67 | 58-83 |
| RTX 2060 | 43-62 | 54-77 | 39-55 | 48-69 |
| GTX 1660 | 34-48 | 42-60 | 30-43 | 37-54 |

- Nobody has published a run with these cards. A laptop RTX 3060 (6 GB, about as fast as a 2060) reached 54-75
  ([report](https://github.com/niko1221/strata/issues/9394)). `scripts/estimate_strata.py` prints the calculation.
- A full 256K window costs about 13 %: only the last 32K tokens stay on the card, and only part of the window is read per word.
  `strata tune` tries the speed switches; `--kv q4_0` halves the window's memory and changes answers a little.

**llama.cpp** (needed for boards in the same chat) on both cards: about 37-47 tok/s without boards, 45-57 with them (never run on real boards).
All llama.cpp and AitherZeal tables: [the plan](README.md#speed-details).

- Code is faster only with `--mtp` (1.93 instead of 1.74 accepted tokens per step). All other rows are the same for code.
- **†** Needs our patch; never run. The FPGA paths are tested only in simulation. A 4th board does not help UD-IQ3.
- A long prompt takes a while (213K tokens: about 14 minutes on a 6 GB card, Bantam); later turns reuse it.
- **PCIe slots:** a GPU plus 3 boards needs 4, two GPUs plus 4 boards need 6.

**Muse Glimmer 1.5 30B** (ternary files, llama.cpp, 16K window, no drafting, chat and code alike; the boards cannot take these files)

| GPU | Hybrid | Pure ternary |
|---|---:|---:|
| **RTX 3060 12 GB** (target PC) | **22-23** | **~34** |
| RTX 3060 + GTX 1660 or RTX 2060 | ~25 | ~34 |
| RTX 2060 + GTX 1660 | 9-12 | ~23 |
| RTX 2060 | 3-6 | 6-10 |
| GTX 1660 | 3-5 | 5-9 |

With an RTX 3060 and an RTX 2060 the better **Q4_K** file (`download muse-q4k`) fits the two cards: about 18 tok/s.
One to four boards change none of the Strata and ternary figures (with both of RTX 2060 + GTX 1660: Strata 55-79 chat and 69-98 code, Muse 9-12
and ~23). A new FPGA core (not finished) with 4 boards: 56-73 chat, 112-146 code.

### What the FPGAs are good for

**With today's bitstream they do not make a single chat much faster.** They compute only the experts (5-9 ms of a 30-37 ms token) and take turns
with the GPU. A [new core](README.md#new-fpga-core-the-whole-model-on-the-boards) is in work.

**A second user or background agent:** `dual --strata` runs one server on the GPUs and one on the boards.

| Estimate, new chats | GPUs (Strata) | Boards (AitherZeal) | Together, at most |
|---|---:|---:|---:|
| **1 board** | 55-79 | 15-21 | 70-100 |
| 2 boards | 55-79 | 18-24 | 73-103 |
| 3 boards | 55-79 | 20-27 | 75-106 |
| 4 boards | 55-79 | 22-28 | 77-107 |

- Boards and CPU compute every matrix together. With one board and all of an i7-5820K the original project measured 20-21 tok/s. Here the boards get half of
  the CPU, counted as 60 to 100 % of that one.
- **`board pack` and `board tune`** divide the work so that neither side waits: with half of that CPU's speed 13 instead of 11 tok/s (estimate; the
  [model](docs/multicard.md#speed-estimate) is within 4 % of nine settings measured on a real board).
- Both servers share CPU and RAM (about 43 GiB), so the sums are upper limits. AitherZeal answers worse ([comparison](docs/faq.md#is-this-a-1-bit-model-how-good-is-it)).

**Muse Glimmer 1.5 30B**: ternary hybrid 9-12 tok/s on two GPUs (boards not usable). With the Q4_K file the boards help: 3-5 tok/s without
boards, 5 with one, 9 with four
([details](docs/muse.md)).

**A faster GPU instead?** Others report [155-314 tok/s](https://github.com/feveromo/qwen4-3090) on a used RTX 3090 (about 925 EUR, December 2026).

Research: [first round, German](<research_notes/Mehr Nutzen für die FPGAs/bericht.md>) ·
[uses for the boards](<reports/FPGA uses in the inference engine.md>) ·
[architectures for speed and sharing](<reports/FPGA architectures for throughput and sharing.md>)

### Start

| | Needed |
|---|---|
| System | x86-64 Linux (built on Ubuntu 24.04), CPU with AVX2 |
| GPU | NVIDIA RTX 20 / GTX 16 or newer, driver 525.60.13 or newer, CUDA 12 toolkit |
| Tools | clang 17 or newer, cmake, ninja, git, Python 3, aria2 |
| RAM | 16 GB (target, tight for Qwen4: parts are read from the SSD); about 43 GiB for `dual` |
| Disk | SSD with ~28 GB for UD-IQ3_XXS, 23.5 GB for AitherZeal, 11.7 GB for Muse |

#### GPUs: Strata

[Strata](https://github.com/Niko1221/Strata) (MIT) is an engine written for this kind of model. This repository fetches a fixed version of it, unchanged, and
starts it with settings for small cards: the faster card computes the model, the slower one holds experts or takes over some layers.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS       # ~28 GB
bin/bun-engine strata setup              # engine and prepared model, ~20 GB more; no CUDA toolkit needed
bin/bun-engine start qwen                # 256K window, http://127.0.0.1:8080/v1

bin/bun-engine stop qwen                 # tune needs the card free
bin/bun-engine strata tune               # about an hour: tries cards, drafts and speed switches, keeps what is faster
bin/bun-engine strata check              # do the chosen switches leave the answers unchanged?
bin/bun-engine start qwen                # starts with the tuned settings
CARDS=1 bin/bun-engine dual --strata     # or, with qwen stopped: the same with one board as a second server on port 8081
```

Needs driver 580 or newer, 16 GB of RAM (what does not fit is read from the SSD: slower, not measured) and an SSD. Everything is in `runs/strata`; deleting that folder removes it.
Every step with its check: [this guide](#7a-nvidia-gpus-with-strata-recommended-for-gpus).

#### GPUs: llama.cpp

```bash
scripts/gpu_driver.sh                    # checks card, driver and toolkit
bin/bun-engine build                     # llama.cpp and the boards' plugin
bin/bun-engine download UD-IQ3_XXS       # ~28 GB
bin/bun-engine download dflash2          # small draft model (optional)

CARDS=0 bin/bun-engine tune --ctx 262144      # tries the settings, keeps the fastest (CARDS = number of FPGAs)
runs/bantam/start-tuned.sh               # starts that one
```

`tune` tries both engines, where the experts live, `--mtp` and DFlash2, how much the CPU takes over, the CPU socket and the prompt
block size. Every try loads the model again, so it takes a while. For one of two GPUs: `CUDA_VISIBLE_DEVICES=0`.

#### By hand

```bash
CARDS=0 bin/bun-engine run --quant UD-IQ3_XXS --ctx 262144                  # one GPU
CARDS=3 bin/bun-engine run --quant UD-IQ3_XXS --ctx 262144                  # one GPU + 3 FPGAs
CARDS=0 bin/bun-engine cluster --ctx 262144 --mtp                           # two GPUs
CARDS=1 bin/bun-engine cluster --ctx 262144 --mtp                           # two GPUs + 1 FPGA
CARDS=4 bin/bun-engine dual --ctx 65536 --mtp                                # GPUs on port 8080, 4 FPGAs as a second server on 8081
CARDS=4 bin/bun-engine start muse --ctx 16384                                # Muse Glimmer 1.5 30B, first: download muse
bin/bun-engine bench http://127.0.0.1:8080 --with http://127.0.0.1:8081      # both alone, then at the same time
bin/bun-engine bench                                           # tok/s of the running server; please open an issue with yours
bin/bun-engine bench --fill 200000                                           # the same behind a nearly full window (takes long)
```

The server speaks the OpenAI API on `http://127.0.0.1:8080/v1`:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":64}'
```

To run it as a service or in a container: [systemd](#8-optional-systemd-service), [Docker](#11-docker-linux-host-only).

#### Several users

```bash
bin/bun-engine users add anna                                             # prints anna's key; one per person
CARDS=0 Q4_HOST=192.168.1.10 bin/bun-engine serve --users 4 --mtp         # your LAN address; port 8080
```

Everybody uses `http://192.168.1.10:8080/v1` with their own key (OpenAI API).

- Everyone gets an equal share. The speed is shared, not multiplied; measure with `bin/bun-engine bench --users 4`.
- `serve --muse --users 4` does the same with [Muse Glimmer](docs/muse.md#several-users). With the Q4_K file the boards make the total grow with the users.
- While someone sends a long text, the others keep about half their speed (simulated: 55 % instead of 12 %).
- `--ctx` is per person (default 16384). Trusted LAN, VPN or HTTPS proxy only: there is no encryption.
- After an update run `bin/bun-engine build` again.

#### FPGAs

1. Get the bitstream: it is not in this repository, but in the [original project's releases](https://github.com/flufy3d/TritFabric/releases)
   as `tf_shell-175MHz.sof.zip`. Load `tf_shell.sof` into every board over JTAG, then reboot warm. Our scripts never program a board
   ([FAQ](docs/faq.md#the-fpga-1768-card)).
2. Turn on VT-d and "MMIO above 4 GB" in the BIOS and add `intel_iommu=on iommu=pt` to the kernel command line.
3. `sudo scripts/setup_linux_fpga.sh` hands the boards to the server. Every board must show `link 8.0 GT/s PCIe x8`.
4. **Muse** needs nothing more: its weights are sent to the boards at every start (Q4_K file only). Qwen4 UD-IQ3_XXS works the same way.
5. **`dual` and boards without a GPU** need AitherZeal and images made for your CPU:

   ```bash
   bin/bun-engine board rank        # optional, 5 to 10 minutes: which experts do your texts use? Worth 1 to 4 %
   bin/bun-engine board pack        # measures the CPU, writes about 5.5 GB per board
   bin/bun-engine board tune        # measures the real board, corrects the shares, keeps what is faster
   ```

Every step with its check: [FPGA setup](#6-optional-fpga-1768-boards) ·
[`dual`](#two-servers-gpus-and-boards-side-by-side-dual).

#### Laptop as a third GPU

For example a Legion 5 with RTX 2060: `bin/bun-engine worker <its address>` there, `--rpc <address>:50052` here
([steps](#a-laptop-with-a-gpu-as-second-machine-eg-lenovo-legion-5-rtx-2060-6-gb)). It can also make things slower, so let
`tune --rpc ...` compare. The link has no login and no encryption: trusted LAN only.

### How it works

The model has 10,240 small "expert" networks and uses 8 per layer for each token. The GPU computes everything else; the experts sit on the GPUs,
in RAM or in the FPGAs' memory.

What this fork adds to [TritFabric](https://github.com/flufy3d/TritFabric):

- GPU support through [Bantam](https://github.com/BenediktChlopik/bantam) (unpatched submodule) and Strata for RTX 20 / GTX 16.
- 3-bit models on the FPGAs without a new bitstream; the weights change a little
  ([numbers](docs/bantam.md#ud-iq3_xxs-and-other-ordinary-quants)).
- Several boards and GPUs for one model, planned automatically.
- Linux (VFIO), several users (`serve`) and two servers side by side (`dual`), the boards' one fitted to your CPU (`board`).

### Measuring and analysis tools

```bash
bin/bun-engine bench --runs 3 --german --json result.json      # median and range, draft acceptance, every run saved
bin/bun-engine measure muse                                    # start, measure and stop one setting after another; also "qwen"
bin/bun-engine cpu-speed                                       # how fast the CPU can help the boards
python3 scripts/cache_sim.py sim TRACE --cache 22%             # expert cache policies on a router trace (docs/bantam.md)
python3 scripts/count_launches.py --help                       # GPU kernel launches per token, without a GPU
python3 scripts/estimate_bitstream.py                          # what a new FPGA bitstream could gain
python3 scripts/estimate_strata.py                             # speed model for Strata, compared with published runs
bin/bun-engine board table                                     # the boards' own server: slower and faster CPUs, 1 to 4 boards
bin/bun-engine lora compare tasks.jsonl --json result.json     # tasks with and without a LoRA adapter (docs/lora.md)
```

Which drafts work together with the boards: [table](docs/bantam.md#which-combinations-work-scriptsbantamsh-cluster).

### Problems?

- **`tune` prints `failed` for a setting:** normal for settings that do not fit; the last log is `runs/bantam/tune.log`
- **Out of GPU memory:** smaller `--ctx`, or use less of a card: `cluster --vram CUDA0=5000`
- **Very slow answers:** model on a hard disk or too little RAM: use an SSD, close other programs
- **`no 1172:E003 device found`:** bitstream not loaded, or no warm reboot afterwards
- **`IOMMU inactive`:** VT-d is off or the kernel option is missing
- **`dual`: the GPU server gets much slower:** fewer CPU cores for the boards: `--board-cores N`, the same number for `board pack`
- **`image cache ... is not usable`:** `bin/bun-engine board pack` again, and start with the same `CARDS`

More: [troubleshooting](#9-troubleshooting).

### More

[GPU + FPGA in detail](docs/bantam.md) · [Muse Glimmer](docs/muse.md) · [several boards](docs/multicard.md) · [Linux port](docs/linux.md) · [own server](docs/server.md) ·
[FAQ](docs/faq.md) · [architecture](docs/architecture.md) · [answer quality](reports/quality-benchmarks.md) ·
[original README](docs/README-upstream-windows.md)

**Credits:** [flufy3d/TritFabric](https://github.com/flufy3d/TritFabric) (engine, FPGA design),
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam) (35B on a 6 GB card), the Qwen team,
[Aitherium](https://github.com/Aitherium/aitherkvcache), Unsloth, llama.cpp, Xbyak. MIT ([LICENSE](LICENSE)); third-party parts keep
[their own licenses](third_party/README.md).
