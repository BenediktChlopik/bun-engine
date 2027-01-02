# Installation, step by step

For Linux, also for AI agents.

Audience: an AI agent (or a script) that must install bun-engine end to end on a Linux machine.
Linux only. Every step has a **check** that must pass before you continue. Do not skip checks, do not improvise
around a failed check: report it.

**This PC's main path is [Qwen4 on a GTX 1660](#qwen4-on-a-gtx-1660-16-gb-ram-256k-window)** (sometimes an RTX 2060). Start there.

On **NixOS** read [NixOS](#nixos) first: the packages come from `shell.nix`, not from `apt-get`.

## Ground rules for the agent

- Ask the human before: installing system packages with `sudo`, changing kernel command line / BIOS settings, binding
  PCI devices to `vfio-pci`, downloading the 23.5 GB model, opening network ports, creating a systemd service.
- Never program, flash or reset the FPGA board (the scripts never do). Never write the user's secrets (API keys,
  HF tokens) into files in the repo or into your replies.
- Verify downloads with the SHA-256 given below; never disable TLS verification.
- Work in a clone of this repository; all paths below are relative to the repo root (`$ROOT`).
- Start, stop and watch the Muse, Qwen4, embeddings, speech and pool servers with [`bin/bun-engine`](commands.md#bun-engine-start-stop-status-and-a-web-page). Both Muse and
  Qwen4 use port 8080: `bin/bun-engine stop` one before the other.

## Requirements

| Item | Need | Check |
|---|---|---|
| OS | Linux x86-64, glibc (tested: Ubuntu 24.04) | `uname -m` prints `x86_64` |
| CPU | AVX2 + FMA + F16C + BMI2 (Haswell or newer) | `grep -o -w -E 'avx2\|fma\|f16c\|bmi2' /proc/cpuinfo \| sort -u` lists all four |
| RAM | target PC: 16 GB; the host-only AitherZeal path ([fpga.md](fpga.md)) needs 32 GB or more | `free -g` |
| Disk | 30 GB free **on an SSD** (the 13 GB PLE table is read at random; HDD is 2.5-4x slower) | `lsblk -d -o NAME,ROTA` shows `0` for the model disk |
| Compiler | **clang >= 17** (required: the numerics rely on `#pragma clang fp contract`; gcc is not supported) | `clang++ --version` |
| Build | cmake >= 3.20, ninja, git, python3 | `cmake --version; ninja --version` |
| Optional FPGA | Microsoft FPGA 1768 with `tf_shell.sof` loaded, VT-d/IOMMU on | [the boards' setup](fpga.md#set-up-the-boards) |
| Optional GPU | NVIDIA, CUDA toolkit 12.x with `nvcc` (built for sm_75 = GTX 1660) | `nvcc --version` |

Ubuntu/Debian packages (needs sudo, ask first):

```bash
sudo apt-get update
sudo apt-get install -y clang lld cmake ninja-build git python3 python3-pip curl pciutils numactl
```

## NixOS

For Strata and Muse on NVIDIA cards (the sections up to Get the source, [Strata](strata.md), [RTX 3060](pools.md#rtx-3060-12-gb-qwen4-and-muse)). `shell.nix` was only evaluated; **of the present state nothing has run on a NixOS machine with a card.** A user ran an earlier Muse setup on
NixOS 25.05 with an RTX 3060 on 25 December ([figures](results.md#12-muse-glimmer-30b-on-an-rtx-3060-25-december)) and built the engine there. The FPGA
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

Instead of the `apt-get` lines of [the requirements](#requirements) nothing else is installed. Run every later command inside `nix-shell`.

## Get the source

```bash
git clone https://github.com/BenediktChlopik/bun-engine.git
cd bun-engine
export ROOT="$PWD"
git log --oneline | head -3
```

Check: `ls "$ROOT/bin/bun-engine" "$ROOT/scripts/start_server.sh"` both exist. The engines are not in the repository, only our patches: every build
fetches the recorded version and patches it.

### Recorded versions (29 December 2026)

| Engine | Upstream version | Commit |
|---|---|---|
| llama.cpp | main, 29 December 2026; before: b13729 `a7309679fed956cbe27856a5e013835b8c658db5` | `fb89eb95f8936e56d5ca22241a37f5cb1075dadb` |
| Strata | v0.2.44 (engine 0.1.96) | `464a7bde8c67caf98a65a971fa8bc9856720941c` |
| RustingStrata | v1.9.3 (31 December 2026) with [our patches](../patches/rustingstrata/README.md), held on purpose ([why](rustingstrata.md)), not run on a card; before: v1.9.1 `5090dc56fc3c2c7c2618be8ec08003255ce6c7ca` | `ed3145261752a677abc44b6aadb97d1e1a03a547` |
| TritFabric (own engine and boards) | main, 16 December 2026 | `226e6ebb3290f54bfbf67be2c54cd452e4ab20bf` |
| Bantam | your fork: its launcher `run.sh` and the model download; its engine changes are llama.cpp patches 07-10, 15 and 16 | `5e0d78bb08b51de05227965706634ca16803224d` |

**llama.cpp moved on 29 December** ([#42](https://github.com/BenediktChlopik/bun-engine/issues/42)). Upstream had rewritten the CUDA kernels that seven of
our 16 patches touch, so those were carried over by hand (03, 04, 12-15) or merged anew (16). New from upstream: a table of kernel settings for each
card generation, a RAM tier between the expert cache and the model file (`--moe-cache-host-mib`), 16-bit activations (`--act-type bf16`). With
tandem.cpp's way (`LLAMA_TANDEM=1`) the RAM tier is ignored with a warning. Speed on a card: not measured.

A new release upstream changes nothing here: an engine moves only when this repository records another commit. `strata setup` takes the
ready-made engine of exactly that release, or compiles the recorded source (then it needs the CUDA toolkit and CMake).
`git ls-files -s third_party` shows what your copy records.

If an update broke something, go back:

```bash
git log --oneline -- third_party patches        # find the last commit that worked
git restore --source=THAT_COMMIT --staged --worktree -- patches third_party/llama.cpp third_party/strata third_party/rustingstrata third_party/tritfabric
bin/bun-engine llama build && bin/bun-engine strata setup
```

While such changes are in your checkout, nothing updates by itself.

### Updates

`bin/bun-engine update` pulls and builds. RustingStrata and llama.cpp are built beside what runs (a git worktree in `runs/update/tree`, RustingStrata
into `runs/rusting/next/`), and code and programs move over together, only once every one of those builds has worked and starts (`--version`: not tried
with a model or on a card). A build that fails changes nothing. The first such update compiles everything once more, and the second build folder takes
disk space (neither measured). Built in place as before: Strata, `fpga`, `glimmer15`, a PC with `RUSTING_BIN`, `RUSTING_SRC` or `Q4_BIN`, a
llama.cpp whose CMakeCache has switches of your own, and a
checkout with changes or files of its own. How long each compile of RustingStrata or llama.cpp took is in `runs/build-times.jsonl` (`kind` says what
it could build on: `first`, `new source`, `unchanged`, `other settings`, `unknown`).

`update` asks no questions. It ends with 0 when it is done and with another number when not. Where it would bring another version of an engine (the
recorded commit of llama.cpp, Strata, RustingStrata or TritFabric), it changes nothing and ends with 3; `bin/bun-engine update --new-engine` takes it.

`update --pcs` then runs `update` on the other PCs of `cluster pcs`, one after the other through SSH, and says for each whether it is at the same
commit as this PC (`--new-engine` goes along). It restarts no server, here or there. `status` and the web page show the last update, the last failure and
what the other PCs said then; they do not ask them again. Tried with stand-ins only, not on a second PC.

**`autoupdate` takes the PCs of `cluster pcs` along**: after it updated this PC it brings each of them to the same commit (never a newer one), only while
nothing runs there and the checkout there is unchanged; a busy PC is tried again an hour later. Each needs this version once by hand. Why one is behind
stays in `status` and on the page. Tried with stand-ins only.

**Ready-made programs**, off unless you say `bin/bun-engine releases on` (or on the web page): RustingStrata then comes from a GitHub release of this
repository instead of being compiled. One PC needs `gh` with your login (`gh auth login`); bun-engine keeps no token. That PC hands the program to
your other PCs through SSH, once their code is as new. Taken is only a release of the workflow, after all checks, of a commit on main with the same
engine commit and patches, whose SHA256 fits, and that starts here. The checksum comes from the same release: it finds a broken download, not a
changed one. GitHub keeps the 14 newest nightly releases; the release job deletes older ones. The program is for x86-64-v3, not for your CPU (speed against your own build: not measured). Built under Debian: on NixOS and Unraid it
is not tried, and where it does not start it is compiled.

**Updates by themselves are off** until you say `bin/bun-engine autoupdate on` (or on the web page); a PC that had already updated itself before 1 January 2027 goes on until `autoupdate off`. With them, code from main runs on your PC with
your rights without anybody there looking at it; the checks are what stands between. There is no service or timer beside what you have: the web page's
server asks every minute, and so does a small process (`autoupdate watch`) that runs beside every server started here, also a share, a front door or one
that started with the PC. A PC on which nothing of bun-engine runs does not update. It looks once an hour and updates at most once a day, only to the
commit of the newest release that passed the checks (known through `gh` here or on a PC you named; without either, nothing happens).

**A server that runs does not stand in the way while it is unused:** no connection to it, an engine says it is idle, the front door has no request, and
none of that for 15 minutes (`pool`, `share`, the front door and RustingStrata say when they were last asked; a short request to `embed`, `diet`,
`thoughts`, `speak` or `voice` between two looks can be missed, and what `diet` holds in RAM is then gone). It goes on while the new state is built beside it (building needs RAM and CPU next to a loaded model: not measured) and
switched, and is then started again with the same options, folder and environment variables (their values are read from the running server and are not
written down, except for settings that are never keys); loading a model takes its usual time then, and chats it held in RAM are read anew. If one does
not come up, the old code and programs come back. Where the settings cannot all be restored, it waits and says why; a server that was started before you
have this version waits like that until you stop and start it once. It waits, however long, while: a request or any connection is open (also an editor that keeps
one), `harness` runs, an engine does not say what it does (with a key), a server runs in a terminal (a `share` that systemd runs as your service, as
`share unit` makes it, is restarted through systemd), this PC serves as another one's worker (`cluster --rpc`, `worker`), a job or command of
bun-engine runs (also `job start later`), a game of Steam, Lutris or umu runs, or another program holds 1.5 GB of a card or uses 15 % of it (a browser
can be that). A request or a game that comes while it compiles ends the build. If an update is killed while it starts the servers again, `autoupdate` names the
ones that are down; it does not start them without your settings.

Another version of an engine is never taken by itself: `update --new-engine` takes it. Nor is anything while the program here is not made of the code
here (after a `git pull` without a build; a llama.cpp that was built before this version has no note: it waits for one `llama build`). Strata, `fpga` and `glimmer15` are not built by
themselves. Tried with stand-ins only (`tests/checks/update_check.py`), not on a PC with a card.

### Recommended tuning values

Off until `bin/bun-engine tuneupdate on` (or the switch on the web page). The web page's server then looks at most once a day, while nothing here is in use
and no model holds the card, at `configs/tuned-values.json` of this repository's `origin/main`. An entry that fits the card, RAM, model, engine and patches is
tried first: the same answers, and faster beyond what two runs differ by, else nothing changes. It goes into `start-tuned.sh`; your own options still win.
`tuneupdate now` tries it at once, `show` says what there is, `back` restores the settings from before. The file holds values only, from a fixed list with ranges
(`scripts/tools/tune_values.py`). **It has no entries yet, and none of this has run on a card.** While a model is always running, nothing is tried by itself.

### Measurements for the project

`bin/bun-engine telemetry metrics on` and `telemetry logs on` (both off by themselves, also on the web page) allow a package; **nothing is sent unless you
also switch sending on (below)**.
`telemetry show` prints what it would hold, `telemetry export` writes it to `runs/cli/telemetry/`, and you send it yourself if you want. It holds numbers and fixed
words: hardware, OS, commit, tuned options from the fixed list, per request tokens and speeds, counts of errors, panic places in the engine's source, build
times. Log lines are not copied: each known one is written anew from its numbers, all others are left out. The logs of `harness`, `talk` and `later` are not read: they hold what you or a model wrote. Not collected yet: draft acceptance, RAM limit and
slots, ratings of answers, cluster speeds, voice. Counted as errors too: a tool check that failed, and the exit code or signal of a server that ended by itself, where
the pool or the cluster names it (a server started on its own does not). Refusals of an engine or provider behind
the pool are counted by their HTTP code (429, 503, ...), from the pool's log; the pool's own refusals (no such model, an agent's tokens used up) are not.

**Sending by itself** (`bin/bun-engine telemetry send on`, or the switch on the web page; off) is a `git push` with the access that the checkout has already, only
to `origin`: no server, account or token of its own. It needs write access to that repository; without it nothing is sent and `telemetry` says so. What
"metrics" and "logs" allow goes as the file `telemetry.json`, at most 1 MB, to the branch `telemetry/<random number>` of this installation, which holds nothing
else. Its commits name no person or PC; `main`, your folder, index and local branches are not touched, nothing is forced, and no password is ever asked for (ssh
runs with `BatchMode`). **Whoever can read `origin` can read these branches,** the host sees the account that pushed, and every full clone
fetches them along.
It goes as soon as there is something that has not gone yet (the whole file each time): the process beside a running server looks every few seconds for a
written log, the web page's server every minute, while one of the two runs. At most one push a minute; what comes meanwhile goes together. After a failure the
pause doubles, up to an hour. It runs in its own process at low priority, one at a time, also while the PC is in use. A busy day can add a commit a minute to
the repository. `telemetry send now` tries at once (still at most one a minute).
`telemetry preview` prints the next file, and exactly its bytes are pushed; the last one stays in `runs/cli/telemetry-sent.json`. Switching off stops it, but
what was pushed stays on `origin` until somebody deletes the branch (`git push origin --delete telemetry/...`). **Tried with a repository on the same PC as
`origin` only.**

## Qwen4 on a GTX 1660 (16 GB RAM, 256K window)

The main path: a GTX 1660 (6 GB, no tensor cores), with Qwen4 first and then [a pool with Qwen4 and Muse](#pool-qwen-muse). With an RTX 2060 in the PC too, or instead, see [With the RTX 2060](#with-the-rtx-2060).
Self-contained: follow this section and the ground rules in [the ground rules](#ground-rules-for-the-agent). Needs no FPGA board, but Rust 1.95 and the CUDA toolkit.
[`bin/bun-engine`](commands.md#bun-engine-start-stop-status-and-a-web-page) is the one command line: it downloads, sets up and runs the servers.

**What was tested,** all by one user: on a GTX 1660 with 31 GiB of RAM RustingStrata 1.9.0 (28-32 tok/s) and Strata with chats of up to 206,523 tokens
([33 tok/s](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)); on an RTX 2060 with 15.4 GB of RAM RustingStrata 1.9.1 with our patches 01 to 24 ([36 tok/s](results.md#rtx-2060-measured)). **Not tested:** our patches on a GTX 1660, a GTX 1660 with
16 GB of RAM, patches 25 to 65 on any card, RustingStrata 1.9.3 (held now) on a card, Qwen4 on NixOS with a card. We ourselves tested only with stand-ins for the cards.

| Item | Need | Check |
|---|---|---|
| GPU | GTX 1660 (6 GB). RustingStrata and Strata run on it ([user report](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)) | `nvidia-smi` lists it |
| Driver | 580 or newer | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| RAM | 16 GB is enough: what does not fit in it is read from the SSD (offloading), slower | `free -g` |
| Disk | SSD with about 50 GB free; with Muse 12 GB more, and room for the CUDA toolkit and the build | `df -h .` |
| For RustingStrata | Rust 1.95 or newer and the CUDA toolkit (NixOS: `nix-shell shell-rusting.nix`) | `cargo --version`, `nvcc --version` |
| For llama.cpp | CUDA toolkit 12.x, clang, cmake, ninja ([packages](#requirements); NixOS: `nix-shell`) | `nvcc --version` |
| Tools | git, aria2, Python 3.10 or newer with venv | `python3 -c 'import venv, ensurepip'` prints nothing |

**The 256K window on 16 GB works by offloading.** The experts (about 14 GB) stay in the model file; Linux keeps as many of them in RAM as are free
and reads the rest from the SSD, with nothing to set ([how the RAM is used](strata.md#less-ram)). The older part of the window is in RAM as well and grows
with the chat, up to 3.4 GB at 256K. It works: a laptop with 15.4 GB of RAM and an RTX 2060 [wrote 36 tok/s this way](results.md#rtx-2060-measured), with 4 to 5 GiB of swap in use. How much faster more RAM
would be is not measured. If setup warns that the model may not load, go on and report what happens. Close other programs first. Below 24 GB of RAM
RustingStrata keeps the window in 4 bits by itself; with Strata add `--kv q4_0` (answers change a little).

Ask the human before `download` (about 28 GB) and `download muse` (11.7 GB). On NixOS first do [the NixOS steps](#nixos).

**Model files already on the disk?** Skip `download`. `strata setup` and `rusting` look for both parts of UD-IQ3_XXS in this repository, the current
folder, `~/models`, the caches of Hugging Face and LM Studio, `/models`, `/srv/models`, `/opt/models` and `/mnt/*/models`, and use them where they
are. For any other place set `Q4_MODELS` to the folder that holds `UD-IQ3_XXS/`, also for `start`:

```bash
Q4_MODELS=/path/to/unsloth bin/bun-engine start qwen --dry-run    # check: "command :" names /path/to/unsloth/UD-IQ3_XXS/...
```

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine rusting build                           # several minutes (5 to 7 on a tester's two PCs). NixOS: in "nix-shell shell-rusting.nix". Check: a line starting with "built   :"
bin/bun-engine start qwen --dry-run                    # check: "card    :" says GTX 1660, "command :" names the model file
bin/bun-engine start qwen                              # check: "ready   : http://127.0.0.1:8080/v1"; the window is 256K by itself
```

**On another engine:** `start qwen --llama` (llama.cpp, after `llama build`), or Strata, which needs no Rust and no CUDA toolkit, but about 3 GB more on the disk:

```bash
bin/bun-engine strata setup --ctx 262144               # check: the last line starts with "ready"
bin/bun-engine start qwen --engine strata --ctx 262144 # check: "ready   : http://127.0.0.1:8080/v1"; the first start takes a few minutes
```

The engine versions this was written for, and how to go back after a bad update: [Recorded versions](#recorded-versions-29-december-2026).

Then:

```bash
bin/bun-engine status                                 # check: "qwen   ready"
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'      # check: a sensible answer
```

`bin/bun-engine logs qwen` shows the server's output, `bin/bun-engine stop qwen` ends it. Faster settings for this PC: `bin/bun-engine rusting tune --quick`; `start qwen` uses them
from then on. In Strata's log (`runs/strata/src/terminal/strata-*.log`), `experts via mmap` means that they are read from the model file:
expected here. If a step fails, report its output word for word. All options and tuning: [7a (Strata)](strata.md#install-and-tune).
Also read [the notes on a GTX 1660](strata.md#a-gtx-1660-computes-the-model).

<a id="pool-qwen-muse"></a>
### Open a pool with Qwen4 and Muse

One address for both models. With 16 GB of RAM **one of them is loaded at a time** and gets every card; a command changes over. Do this after Qwen4 has answered above.

```bash
bin/bun-engine stop qwen                               # the pool needs the card
git submodule update --init                            # if the clone was made without the submodules
bin/bun-engine rusting build                           # the engine of both; several minutes. NixOS: in "nix-shell shell-rusting.nix". Check: "built   :"
bin/bun-engine download muse                           # 11.7 GB. Check: "checksum ok"
bin/bun-engine start muse --dry-run                    # check: "command :" names the model file, no error
bin/bun-engine cluster mode bundled                       # check: "mode    : bundled", then a line for qwen and one for muse
bin/bun-engine start pool                              # check: "ready   : qwen"
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'      # check: a sensible answer
bin/bun-engine cluster switch muse                        # unloads qwen, loads muse. Then the same request with "model":"muse"
bin/bun-engine cluster switch qwen                        # and back
bin/bun-engine cluster                                    # what there is and what is loaded
```

- **The address is port 8000**, not 8080. A request for the model that is not loaded gets HTTP 503; it does not load it.
- **Muse is slow on a 6 GB card:** on llama.cpp by our estimate 3-5 tok/s on a GTX 1660, 9-12 with an RTX 2060 beside it, at 16K. On RustingStrata nobody has measured or estimated it, and it has [limits](rustingstrata.md#rusting-muse).
  Muse has never run here with the real file.
- **Muse on llama.cpp instead** (`bin/bun-engine llama build` first): `bin/bun-engine cluster remove muse`, then `bin/bun-engine cluster add muse --llama --gpus 0 --off -- --ctx 65536` (both cards: `--gpus 0,1`).
- **Both models loaded at once** needs two cards and 24 GB of RAM or more: `bin/bun-engine cluster mode per-card`. On 16 GB expect swapping or a failed start.
- **In the pool both run on RustingStrata,** Qwen4 with the settings of `rusting tune` if you have run it. This time on llama.cpp: `bin/bun-engine start pool --llama`; for good, or on
  Strata: [how](pools.md#pool-engines). A pool file from before 29 December keeps its engine until you run `pool mode` again.
- `bin/bun-engine stop pool` ends it. `pool mode` replaces `runs/pools.json` and keeps the old one as `.bak`.

### With the RTX 2060

Qwen4 UD-IQ3_XXS with the 256K window on an RTX 2060 with 6 GB. **Measured by a user** on a laptop with 15.4 GB of RAM: RustingStrata with our patches writes
[36 tok/s and reads 275, a long prompt 416](results.md#rtx-2060-measured), after `rusting tune`. Strata has not run on this card (43-62 tok/s is an estimate). Another owner of an RTX 2060 reports 45-50 tok/s writing and 540-855 reading with RustingStrata, a larger file, a 128K
window in 4 bits and 31 GB of RAM ([what others found](https://github.com/BenediktChlopik/bun-engine/issues/115)). Requirements are those of the table above (driver 580 or newer,
16 GB of RAM, about 50 GB free on the SSD). The model files are the same as for the GTX 1660.

**1. The card's number.** With both cards in the PC, note the number of the RTX 2060; below it is `0`. Alone it is always `0`.

```bash
nvidia-smi -L                                          # check: "GPU 0: NVIDIA GeForce RTX 2060"
```

**2. With RustingStrata,** the standard (needs Rust 1.95 and the CUDA toolkit, on NixOS `nix-shell shell-rusting.nix`):

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS                     # about 28 GB, ask first; skip it if the files are there
bin/bun-engine rusting build                           # check: a line starting with "built   :"
bin/bun-engine start qwen --main 0                     # check: "card    : 0 (NVIDIA GeForce RTX 2060)" and "ready"
bin/bun-engine stop qwen                               # the tuning needs the card for itself
bin/bun-engine rusting tune --quick --main 0           # check: "best    :" and "goal    :"
bin/bun-engine rusting check
bin/bun-engine start qwen                              # the tuned settings remember the card
```

**3. Or with Strata** (needs neither Rust nor the CUDA toolkit):

```bash
bin/bun-engine strata setup --main 0 --dry-run         # check: "--gpu 0"
bin/bun-engine strata setup --main 0                   # check: the last line starts with "ready"
bin/bun-engine start qwen --engine strata --main 0 --helpers none      # check: "ready   : http://127.0.0.1:8080/v1"
bin/bun-engine stop qwen                               # the tuning needs the card for itself
bin/bun-engine strata tune --quick --main 0 --helpers none    # check: "best    :" and "goal    :"
bin/bun-engine strata check                            # check: "same answers"
bin/bun-engine start qwen --engine strata              # now with the tuned settings
```

- **Both cards in the PC:** without `--helpers none` Strata computes on the RTX 2060 and the GTX 1660 holds experts; that is the faster way by the
  estimate (55-79 tok/s). RustingStrata is started on one card here and takes the GTX 1660 by itself, so `--main` is needed for the RTX 2060.
- **To stay on the GTX 1660 alone:** its number with `--main N` in `strata setup`, and `--main N --helpers none` in `start qwen --engine strata`.
- **Settings for 6 GB come by themselves:** Strata keeps 8,192 tokens of the window on the card, RustingStrata keeps the window in RAM and
  lets a prompt borrow the experts' room ([what is set](../patches/rustingstrata/README.md)).
- **An RTX 2060 with 12 GB** counts as a larger card: Strata then keeps 32,768 tokens there, and RustingStrata decides by itself.
- **It does not start?** Close programs that use the card (`nvidia-smi` lists them), then try `--kv q4_0` with Strata; with RustingStrata first
  `--plain`, then `--kv q4`. Another `--kv` changes answers a little. Report the error word for word.

### Switches to try on the GTX 1660

Two changes of ours to Strata were meant for cards like this one. A user has tried both with `bin/bun-engine strata build` and `bin/bun-engine strata tune --own`
([every row](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)): DraftBridge (`STRATA_DRAFTBRIDGE=1`, longer drafts from the text of the chat) was as fast as without it (31.8 against 31.7 tok/s), and
prompt attention in fp16 (`STRATA_PA_F16=1`) read no faster (152 against 153).

**Reading prompts faster** ([#78](https://github.com/BenediktChlopik/bun-engine/issues/78)): a new prompt of 16,000 tokens was read at 154 tok/s on a user's GTX 1660; the goal is 300. With 8,192 tokens of
the window on the card (the default on 8 GB or less) the short prompt of `tune` was read at 368 tok/s, but [not a long one](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december). To search on:

```bash
bin/bun-engine strata build            # once, takes long; check: the line starting with "built   :"
bin/bun-engine strata tune --prompt    # up to an hour; check: the line starting with "goal    :" says reached or NOT reached
bin/bun-engine strata check            # are the answers still the same? Some of these settings round differently
```

Then `bin/bun-engine start qwen --engine strata` uses what it found. Run a plain `strata tune` before it, not after: that one starts over. Nobody has run `tune --prompt` on a card yet.

For long prompts try [RustingStrata, the standard engine](rustingstrata.md): on the same GTX 1660 it read a prompt of 22.5K tokens at 366 tok/s with 7.7 GiB of RAM. The user
is no longer sure that this prompt was new to the engine, so it should be measured again.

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

**The window on a 6 GB card.** 8,192 of its tokens stay on the card, as in Strata's own setup; the rest is in RAM. Until 27 December our launcher kept
32,768 there, which took the room of about 250 experts. A user's GTX 1660 wrote fastest with 8,192
([#31](https://github.com/BenediktChlopik/bun-engine/issues/31), [#39](https://github.com/BenediktChlopik/bun-engine/issues/39)). `tune` still tries 16,384 and 4,096 behind the long prompt and counts reading and writing
together. If 8,192 does not start, it goes on with 4,096.

---

**For every other setup, install this way:**

| Want | Do |
|---|---|
| Qwen4-35B-A3B UD-IQ3_XXS on a GTX 1660 (main path) | [Qwen4 on a GTX 1660](#qwen4-on-a-gtx-1660-16-gb-ram-256k-window) |
| Qwen4 and Muse in one pool | [Qwen4 on a GTX 1660](#qwen4-on-a-gtx-1660-16-gb-ram-256k-window), then [the pool](#pool-qwen-muse) |
| Qwen4 on other NVIDIA GPUs | [rules](#ground-rules-for-the-agent), [requirements](#requirements), [source](#get-the-source), then [Strata](strata.md#install-and-tune) |
| One RTX 3060 12 GB alone | [one RTX 3060 alone](#one-rtx-3060-alone-12-gb) |
| Both models with an RTX 3060 12 GB (not this PC's card any more) | [rules](#ground-rules-for-the-agent), [requirements](#requirements), [source](#get-the-source), then [RTX 3060](pools.md#rtx-3060-12-gb-qwen4-and-muse) |
| Muse Glimmer 30B (ternary) | [rules](#ground-rules-for-the-agent), [requirements](#requirements), [source](#get-the-source), then [Muse, ternary](#muse-ternary) |
| Ternary AitherZeal (secondary) | [fpga.md](fpga.md) |
| Any other ternary GGUF from Hugging Face | [rules](#ground-rules-for-the-agent), [requirements](#requirements), [source](#get-the-source), then `bin/bun-engine ternary` ([docs/ternary.md](ternary.md)). Ask before downloading |

### Model download pages

The commands below fetch the files from these Hugging Face pages. Read a model's license and usage policy on its page.

| Model | Page | Command |
|---|---|---|
| Qwen4-35B-A3B UD-IQ3_XXS (~28 GB) and its `--dflash` draft model | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `download UD-IQ3_XXS` ([fixed revision, checked](commands.md#a-model-from-a-hugging-face-link)), `download dflash2` |
| Muse Glimmer ternary hybrid (11.7 GB, default) | [HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF) | `download muse` |
| Muse Glimmer pure ternary (8.8 GB) | [HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF) | `download muse-ternary` |
| Muse Glimmer IQ3_XXS, 3 bit (11.1 GB), for one 12 GB card | [AtomicChat/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF) | `download muse-iq3` |
| Muse Glimmer for `--fast` on one 12 GB card: 3 bit (12.6 GB) and a small draft model (0.9 GB) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), [ARRANCORE](https://huggingface.co/ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM) | `download muse-fast` |
| Qwen4's image reader (614 MB) | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | `download vision`, for [pictures](rustingstrata.md#rusting-vision) |
| two loop adapters for Qwen4 (47 MB, MIT) | [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | `download loops`, for [`--loops`](rustingstrata.md#rusting-loops) |
| Muse Glimmer Q4_K (15.7 GB) and its draft model | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `download muse-q4k`, `download muse-dflash` |
| AitherZeal, ternary Qwen4 (23.5 GB) | [Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE) | `hf download`, [the model](fpga.md#get-the-model) |

### Muse, ternary

Ask before downloading (11.7 GB). GPUs and CPU; the boards cannot take this file, so keep `CARDS=0`. Untested with the real file.

```bash
git submodule update --init
bin/bun-engine llama build                       # needs the CUDA toolkit
bin/bun-engine download muse                          # ternary hybrid
CARDS=0 bin/bun-engine start muse --llama --dry-run           # check: a plan, no error
CARDS=0 bin/bun-engine start muse --llama --ctx 16384         # check: "ready   : http://127.0.0.1:8080/v1"
```
Quality and the other files: [docs/muse.md](muse.md#the-model-files).

---

Sections 3-6 are about the ternary model (7 and later cover both kinds): the `third_party/tritfabric/host/` engine runs ONE model, `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary, GGUF, 23.5 GB). Other models and
other quantisations do not load in it. That engine runs host-only (CPU) or with Microsoft FPGA 1768 boards (PCI `1172:E003`)
and optionally an NVIDIA GPU. **For the ternary path, host-only is the baseline: get it working first.**

Status of this port: built and unit-tested on Ubuntu 24.04 + clang 18 without the model and without any card. The VFIO
transport, the CUDA backend and all tok/s numbers are NOT verified on real hardware. Say so in your report.

## One RTX 3060 alone (12 GB)

For a PC whose only card is an RTX 3060 12 GB (not this PC's usual card). Follow this section and the ground rules in
[the ground rules](#ground-rules-for-the-agent). One model runs at a time: both listen on port 8080, and together they do not fit the card.
**Nothing here has run on an RTX 3060 with this repository**, so there is no measured speed of ours.

| Item | Qwen4 (here on Strata; standard: RustingStrata, `rusting build`, then `start qwen`) | Muse Glimmer 30B (here on llama.cpp: it fits the card whole) |
|---|---|---|
| Driver | 580 or newer | current NVIDIA driver |
| CUDA toolkit | not needed for the ready-made engine | needed to build (on NixOS: `nix-shell`, [NixOS](#nixos)) |
| RAM | 16 GB works, what does not fit is read from the SSD | the 3-bit file fits the card whole |
| Disk | about 50 GB free on an SSD | about 12 GB free |
| Speed | 54-77 tok/s, 67-96 for code (estimate) | 21 tok/s without drafting ([measured by others](muse.md#one-rtx-3060-alone)) |

Get the source once: `git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine`. With more than one card in
the PC, find the 3060's number with `nvidia-smi -L` (`N` below).

**Qwen4.** Ask the human before `download` (about 28 GB) and `setup` (about 3 GB more).

```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine strata setup --ctx 262144               # check: the last line starts with "ready"
bin/bun-engine start qwen --engine strata --ctx 262144 --dry-run       # check: "cards" says the RTX 3060 computes
bin/bun-engine start qwen --engine strata --ctx 262144                 # check: "ready   : http://127.0.0.1:8080/v1"
```

With more cards add `--main N` to `setup`, and `--main N --helpers none` to `start`.

**Muse, 3 bit.** Ask the human before the download (11.1 GB). Keep other programs off the card.

```bash
bin/bun-engine llama build                             # check: no error at the end
bin/bun-engine download muse-iq3                       # check: "checksum ok"
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
CARDS=0 bin/bun-engine start muse --llama --ctx 16384 --dry-run   # check: "CPU     : feed-forward weights of 0 layers"
CARDS=0 bin/bun-engine start muse --llama --ctx 16384             # check: "ready   : http://127.0.0.1:8080/v1"
```

With more cards put `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` in front. Change models with `bin/bun-engine stop`, then `start` the
other one.

**Optional, after it runs:** more Muse tok/s with a [small draft model](pools.md#rtx-3060-12-gb-qwen4-and-muse), and
[faster Qwen4 kernels and a second Muse engine](strata.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060).

## Which setup fits?

- **One or two GPUs:** `start qwen` on [RustingStrata](rustingstrata.md). With both cards Strata is estimated at 55-79 tok/s, 69-98 for code; neither engine has been measured on both
- **GPUs + one board:** `dual --strata`, chat on the GPUs, a second model on the board at the same time
- **Several people, one model:** `serve --users N`, everybody gets the same share of the speed
- **GPUs and boards in the same chat:** `cluster --mtp` with `CARDS=1`, slower than `strata` without a board; not tested on a real board
- **Muse Glimmer 1.5 30B:** `muse`, a dense model; FPGAs help only with the Q4_K file (`download muse-q4k`). One RTX 3060: the ternary hybrid
  is the main path ([steps](pools.md#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)); other choices are Q4_K and
  [the 3-bit file](muse.md#one-rtx-3060-alone) (`download muse-iq3`)
- **Only boards:** `start_server.sh`, works without a GPU, with the weaker AitherZeal model

Not sure? Start without FPGAs and let `rusting tune` find the settings ([Start](../README.md#-start)).

**Only one board?** It does not speed up a single chat on two GPUs noticeably. Use it as a second server ([why](fpga.md#what-the-fpgas-are-good-for)).

## What each engine needs

| | Needed |
|---|---|
| System | x86-64 Linux (built on Ubuntu 24.04), CPU with AVX2 |
| GPU | NVIDIA RTX 20 / GTX 16 or newer, driver 525.60.13 or newer, CUDA 12 toolkit |
| Tools | clang 17 or newer, cmake, ninja, git, Python 3, aria2 |
| RAM | 16 GB (target, tight for Qwen4: parts are read from the SSD); about 43 GiB for `dual` |
| Disk | SSD with ~28 GB for UD-IQ3_XXS, 23.5 GB for AitherZeal, 11.7 GB for Muse |

## Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| `clang++: not found`, or cmake picks gcc | Install clang; pass `-DCMAKE_CXX_COMPILER=clang++` on a **fresh** build dir. |
| Segfault in JIT tests | Must not happen: JIT is called through `ms_abi` (`jit_abi.hpp`). Report with the failing test name; do not change the ABI. |
| `model not found` (rc 2) | Model path wrong: set `MODEL=/path/file.gguf` or put it in `models/qwen4-ternary/`. |
| Very slow first tokens | Model on HDD or cold page cache. Move to SSD; wait for warm-up. |
| `IOMMU inactive` | VT-d off in BIOS or kernel lacks `intel_iommu=on`; needs a reboot (human). |
| `no 1172:E003 device found` | Bitstream not loaded / no warm reboot after loading / board not seated. |
| `image cache ... not usable` | Images made with other settings, another model or another number of boards. `bin/bun-engine fpga pack` again; it still runs, but starts slowly. |
| `planned weight slices exceed the VRAM budget` | Lower `GPU_WEIGHT` or raise `--gpu-vram-mb`. |
| `mlock` / pinning warnings | Raise `LimitMEMLOCK` / `ulimit -l`. |
| `strata build` on a GTX 16: `multiple definition of tu11x_m16n8k8_f16_call` | A checkout from before the fix (pull request 29): `git pull`, then `bin/bun-engine strata build` again. |
| `STRATA_EXPERIMENTAL_SM60=ON` in the build of a GTX 1660, which is sm_75 | Correct. The name is Strata's: a switch that its setup sets for every CUDA 12 toolkit. It allows older cards and extra kernels. The architecture comes from `CMAKE_CUDA_ARCHITECTURES`; the build log shows `compute_75,sm_75`. |
| `strata setup` wants to download 28 GB although the files are there | It names the folders it looked in. `Q4_MODELS=/folder bin/bun-engine strata setup`, where the folder holds `UD-IQ3_XXS/` with both files ([installation](#qwen4-on-a-gtx-1660-16-gb-ram-256k-window)). |
| `pkill -f "strata tune"` ends your own shell (exit 143) | It matches itself: `pkill -f "strata[.]py tune"`. |
| Strata: `lost host child is still present` in a container | A killed server is left as a zombie: `docker restart NAME`, and start containers with `--init` ([Docker](#docker-linux-host-only)). |

- **Strata seems to hang while it reads a long prompt** (`reading the prompt: 16,896 of 47,912 tokens`, the same count for 30 s, [#43](https://github.com/BenediktChlopik/bun-engine/issues/43)): by the engine's source it is not stuck. It
  reports a piece only when the whole piece is done, up to 8,192 tokens at a time, and a GTX 1660 reads about 130 to 155 new tokens a second: 30 to 60 s for one piece, about 3.5 minutes for the
  31,016 new tokens there. Since 29 December the line goes on meanwhile: `(this piece for 20 s, by now about 19,900; ...)`, an estimate ([patch 10](../patches/strata/README.md); get it with
  `bin/bun-engine strata setup`). **Reading is not faster by it.** Under 10 s for 31,000 tokens would take 3,100 tok/s, which this card is far from. What can shorten the wait:
  - `bin/bun-engine strata tune --prompt` searches the fastest reading for this card; on a GTX 16 build first (`strata build`), so that patches 07 to 09 take part. Their speed is not measured.
  - RustingStrata: 343 to 366 tok/s were reported on a GTX 1660, perhaps partly from its cache ([numbers](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)).
  - Keep the start of the prompt the same, so that it stays cached: no clock or changing list at the top of the system prompt.
  - `--prefill 2048` gives a report about every 15 s; the whole prompt may take longer. `STRATA_PF_WAVE` and `--chunk` are RustingStrata's and do nothing here.

### Short answers

- **`tune` prints `failed` for a setting:** normal for settings that do not fit; the last log is `runs/bantam/tune.log`
- **Out of GPU memory:** smaller `--ctx`, or use less of a card: `cluster --vram CUDA0=5000`
- **Very slow answers:** model on a hard disk or too little RAM: use an SSD, close other programs
- **`no 1172:E003 device found`:** bitstream not loaded, or no warm reboot afterwards
- **`IOMMU inactive`:** VT-d is off or the kernel option is missing
- **`dual`: the GPU server gets much slower:** fewer CPU cores for the boards: `--board-cores N`, the same number for `fpga pack`
- **`image cache ... is not usable`:** `bin/bun-engine fpga pack` again, and start with the same `CARDS`

More: [troubleshooting](#troubleshooting).

## Docker (Linux host only)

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
FPGA boards (after [the boards' setup](fpga.md#set-up-the-boards) on the host: boards bound to `vfio-pci`, images packed): pass the VFIO devices through.
```bash
docker run --rm -p 8080:8080 -v /path/to/models:/models:ro -v $PWD/runs/fpga-images-rebal:/fpga-images:ro \
  --device /dev/vfio/vfio --device /dev/vfio/<group> --ulimit memlock=-1 --cap-add IPC_LOCK \
  -v /sys/bus/pci:/sys/bus/pci:ro -e BACKEND=fpga bun-engine
```
Settings are the same env vars as `scripts/start_server.sh` (`-e CARDS=3 -e GPU=1 -e GPU_SHARE=auto -e API_KEY=...`).
Notes: the server listens on 0.0.0.0 inside the container, so set `API_KEY` before publishing the port beyond localhost.
Hugepages / the host's IOMMU setup stay on the host. **The image was written but not built or run in this session**; report the first build error verbatim.

**A long-running container for Strata** (reported by a tester from Unraid, [#26](https://github.com/BenediktChlopik/bun-engine/issues/26); not
reproduced here):

- Start it with `docker run --init ...`. Without an init that collects ended processes (`sleep infinity` as the first process), a killed server
  stays as a zombie and Strata refuses to start ("lost host child is still present"). Stop it with `strata launch --stop`, not `kill`;
  `docker restart NAME` clears the zombies.
- `docker exec -d` after your SSH session has ended can fail with `runc-process...: no such file or directory` or a misleading
  `"python3": executable file not found`, because the host removed `/run/user/0`. Keep the session open, or run `loginctl enable-linger root`
  on the host (not tried on Unraid; whether it survives a reboot there is open).
- What worked for the reporter: a loop on the host that keeps the folder, after which a detached start worked at the first try:
  `nohup bash -c 'while true; do mkdir -p /run/user/0; chmod 700 /run/user/0; sleep 2; done' >/dev/null 2>&1 &`
- Not looked at: the Docker daemon's log (`journalctl -u docker`) for the exact path of the error.

## systemd service of our own engine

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

## What to report back to the human

1. Which sections you completed and the output of every check.
2. What was NOT verified (anything FPGA / GPU / tok/s unless you ran it on real hardware).
3. For a server that failed: the output of `bin/bun-engine logs NAME`.
4. Exact versions: `clang++ --version`, `cmake --version`, kernel (`uname -r`), `git rev-parse HEAD`.
5. Any deviation from this guide and why.
