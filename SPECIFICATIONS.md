# Hardware reported by gredo11dev

State: 27 December 2026. Taken from gredo11dev's issues and the branch
[`claude/strata-pin-0244`](https://github.com/BenediktChlopik/bun-engine/tree/claude/strata-pin-0244/bench) in this repository. It lists what was
reported, which need not be all the hardware there is. Nothing was checked on the machines. The reports do not say whether these are two
machines or one that was rebuilt.

| | NixOS machine | Unraid machine ("Tower") |
|---|---|---|
| Reported | 25 December | 27 December |
| CPU | AMD Ryzen 7 5800X, 8 cores / 16 threads (AVX2, FMA, F16C, BMI2) | AMD Ryzen 5 2600, 6 cores / 12 threads |
| RAM | 24 GB | 31 GiB, plus 15 GiB swap |
| Graphics card | NVIDIA RTX 3060, 12 GB (Ampere, sm_86) | NVIDIA GeForce GTX 1660, 6 GB (Turing, sm_75) |
| System disk or model disk | NVMe SSD, Toshiba KBG40ZNT512G, about 60 GB free | SATA SSD, Intenso, 466 GB (92-98 % full) |
| Other storage | not stated | a USB drive for spare model files (size not stated) |
| FPGA board | none mentioned | none mentioned |
| Source | [#5](https://github.com/BenediktChlopik/bun-engine/issues/5) | [#23](https://github.com/BenediktChlopik/bun-engine/issues/23), [#24](https://github.com/BenediktChlopik/bun-engine/issues/24), [#25](https://github.com/BenediktChlopik/bun-engine/issues/25), [#26](https://github.com/BenediktChlopik/bun-engine/issues/26) |

Not stated for either: mainboard, power supply, RAM speed, PCIe link.

## Software

| | NixOS machine | Unraid machine |
|---|---|---|
| System | NixOS 25.05, kernel 7.3.7, nix 2.35.6 | Unraid, kernel 6.18.38-Unraid, Docker |
| NVIDIA driver | 595.112.07 | 615.78.08 (CUDA 13.4) |
| Build and run | CUDA 12.9, CMake 4.5, clang, ninja (from `shell.nix`) | container `nvidia/cuda:12.4.1-devel-ubuntu22.04`, Python 3.10.12, rustc 1.101.0 |

## Against the project's target PC

[AGENTS.md](AGENTS.md#target-machine-nixos-gtx-1660-sometimes-rtx-2060-16-gb-of-ram) plans for NixOS 25.05, a Ryzen 7 5800X, **16 GB RAM**, a
GTX 1660 and sometimes an **RTX 2060**. Neither machine above matches it in full, and gredo11dev's reports mention no RTX 2060.

Speeds measured on these machines: [BENCHMARKS.md](BENCHMARKS.md#1-user-reports-gredo11dev).
