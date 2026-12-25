# ⚡ TritFabric Linux

**A 35B model on a $100 graphics card. Old Microsoft FPGA boards as turbo and second brain.**

Runs Qwen4-35B-A3B and [Muse Glimmer 1.5 30B](docs/muse.md) on an RTX 2060 / GTX 1660, one or both, plus up to four FPGA 1768 boards.

> ⚠️ Tested only in simulation. No real GPU, board or model file yet. All speeds are estimates.

## 🚀 Speed

| Your hardware | Chat tok/s | Code tok/s |
|---|---:|---:|
| **RTX 2060 + GTX 1660** | **55-79** | **69-98** |
| RTX 2060 | 43-62 | 54-77 |
| GTX 1660 | 34-48 | 42-60 |
| New FPGA core, 4 boards + both GPUs 🚧 | 56-73 | 112-146 |

[All speed tables](INSTALLATION.md#speed-estimates-with-a-256k-window-toks)

## 🏁 Start

x86-64 Linux, NVIDIA driver 580+, 32 GB RAM, SSD.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
scripts/bantam.sh download UD-IQ3_XXS   # ~28 GB
scripts/bantam.sh strata setup          # ~20 GB more
scripts/bantam.sh strata run            # http://127.0.0.1:8080/v1
```

## 🧩 Pick your setup

- **Fastest chat:** `strata run`, then `strata tune`
- **A second model on an FPGA board:** `board pack`, then `dual --strata`
- **Share with friends:** `serve --users 4`
- **Muse Glimmer 30B:** `muse`

All run as `scripts/bantam.sh <command>`. [Full options](INSTALLATION.md#which-setup-fits)

## 📚 More

- [Install step by step](INSTALLATION.md)
- [What the FPGAs are good for](INSTALLATION.md#what-the-fpgas-are-good-for)
- [Several users](INSTALLATION.md#several-users)
- [Roadmap](PLAN.md) · [new FPGA core](PLAN.md#new-fpga-core-the-whole-model-on-the-boards)
- [How it works](INSTALLATION.md#how-it-works) · [tests](PLAN.md#tests) · [problems](INSTALLATION.md#problems)

Built on [TritFabric](https://github.com/flufy3d/TritFabric), [Bantam](https://github.com/mohamed-rabee3/bantam) and
[Strata](https://github.com/Niko1221/Strata). [MIT](LICENSE).
