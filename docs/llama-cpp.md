# llama.cpp, the second engine

For Muse, any GGUF file, and boards in the same chat. The standard engine is [RustingStrata](rustingstrata.md).

## One GPU, with or without boards

Bantam runs everything but the routed experts on the GPU, the FPGA boards run the experts. Needs the CUDA toolkit, clang,
cmake, ninja, Python 3 and ~16 GB of free disk space. Never run on a real GPU or board so far: report errors verbatim.

```bash
git submodule update --init
scripts/gpu_driver.sh           # check: last line "result    ready"; otherwise ask the human before: scripts/gpu_driver.sh install
bin/bun-engine llama build       # check: the last line starts with "BUN_ENGINE:"
bin/bun-engine split-model       # MODEL=... if the GGUF is elsewhere
CARDS=0 bin/bun-engine run --dry-run      # check: a line "plan    : AitherZeal ..."
CARDS=0 bin/bun-engine run       # GPU + CPU experts; test it with the curl command of docs/fpga.md
```
With boards (after [the boards' setup](fpga.md#set-up-the-boards) up to the vfio setup; the images here are different ones, experts only):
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
bin/bun-engine llama build             # check: the GPUs are listed at the end
CARDS=0 bin/bun-engine llama tune      # CARDS = number of boards; one of two GPUs: CUDA_VISIBLE_DEVICES=0
runs/bantam/start-tuned.sh             # the fastest setup, OpenAI-compatible API on 127.0.0.1:8080
```
Every try loads the model again. Report the whole output and `runs/bantam/tune.json` to the human; the log of the last try is
`runs/bantam/tune.log`.

### Several GPUs and boards together (cluster)
Once [`cluster pcs`](pools.md#one-model-over-all-pcs-rpc) names other PCs, `cluster` starts RustingStrata over them; add `--llama` then for the commands here without `--mtp`, `--rpc`, `--dflash` or `CARDS`.

```bash
CARDS=0 bin/bun-engine cluster --mtp          # two GPUs, no board: shared expert cache + draft head; needs ~18 GiB RAM (not on 16 GB)
CARDS=1 bin/bun-engine cluster --dry-run      # check: every GPU is listed; "cache misses of N layers" (needs ~18 GiB RAM)
CARDS=1 bin/bun-engine cluster                # OpenAI-compatible API on 127.0.0.1:8080
# check in the log: "[bun-engine] experts: N MoE layer calls on the FPGAs" with N > 0
```

### Several people at the same time (serve)
Ask the human before you open a port to the network: plain HTTP, no encryption.
```bash
bin/bun-engine llama build                                    # needed once after an update: contains the equal time split
bin/bun-engine users add NAME                                      # one key per person; hand it over privately
CARDS=0 bin/bun-engine serve --users 4 --mtp --dry-run             # check: "users   : 4 at a time" and no note about a missing time split
CARDS=0 Q4_HOST=<LAN address> bin/bun-engine serve --users 4 --mtp      # check: "ready   : http://..."
BENCH_KEYS=<key1>,<key2> bin/bun-engine bench http://<LAN address>:8080 --users 2      # check: similar tok/s for every user
```
Keys are in `runs/bantam/users.txt` (never commit it); adding and removing works while the server runs.

## In short

```bash
scripts/gpu_driver.sh                    # checks card, driver and toolkit
bin/bun-engine llama build               # llama.cpp and the boards' plugin
bin/bun-engine download UD-IQ3_XXS       # ~28 GB
bin/bun-engine download dflash2          # small draft model (optional)

CARDS=0 bin/bun-engine llama tune --ctx 262144      # tries the settings, keeps the fastest (CARDS = number of FPGAs)
runs/bantam/start-tuned.sh               # starts that one
```

`tune` tries both engines, where the experts live, `--mtp` and DFlash2, how much the CPU takes over, the CPU socket and the prompt
block size. Every try loads the model again, so it takes a while. For one of two GPUs: `CUDA_VISIBLE_DEVICES=0`.

### By hand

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

To run it as a service or in a container: [systemd](install.md#systemd-service-of-our-own-engine), [Docker](install.md#docker-linux-host-only).

## Muse Glimmer 1.5 30B
Dense model, other files and another planner than Qwen4. Default file: ternary hybrid, see [Muse, ternary](install.md#muse-ternary). **With boards** you
need the Q4_K file instead. Ask before downloading (15.7 GB). Needs ~16 GB of free RAM with `CARDS=0`, more than the 16 GB target PC has free. On one RTX 3060 the ternary hybrid is the
main path ([Muse ternary on one RTX 3060](pools.md#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)); Q4_K is the
[second option](pools.md#second-option-on-one-rtx-3060-12-gb-muse-glimmer-q4_k).
```bash
bin/bun-engine llama build               # check: no "error:", prints "Linking CXX shared module libggml-bun-engine.so" (or "no work to do")
bin/bun-engine download muse-q4k
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
CARDS=4 bin/bun-engine start muse --dry-run   # check: "FPGA    : 4 board(s): feed-forward weights of N layers" with N > 0
CARDS=4 bin/bun-engine start muse             # check in "bin/bun-engine logs muse": "[bun-engine] N feed-forward layers (6656 x 19968) go to 4 FPGA board(s)"
```
Details and limits: `docs/muse.md`.

## Several users with keys

```bash
bin/bun-engine users add anna                                             # prints anna's key; one per person
CARDS=0 Q4_HOST=192.168.1.10 bin/bun-engine serve --users 4 --mtp         # your LAN address; port 8080
```

Everybody uses `http://192.168.1.10:8080/v1` with their own key (OpenAI API).

- Everyone gets an equal share. The speed is shared, not multiplied; measure with `bin/bun-engine bench --users 4`.
- `serve --muse --users 4` does the same with [Muse Glimmer](muse.md#several-users). With the Q4_K file the boards make the total grow with the users.
- While someone sends a long text, the others keep about half their speed (simulated: 55 % instead of 12 %).
- `--ctx` is per person (default 16384). Trusted LAN, VPN or HTTPS proxy only: there is no encryption.
- After an update run `bin/bun-engine llama build` again.

## A laptop with a GPU as second machine (e.g. Lenovo Legion 5, RTX 2060 6 GB)
Untested on hardware. Wired Ethernet, not Wi-Fi; charger plugged in, performance mode (Fn+Q). Both machines: same repo commit and the
same engine. The laptop does not need the model file.
```bash
# laptop (no board in use):
bin/bun-engine llama build
bin/bun-engine worker <laptop LAN address>
# main PC (two GPUs):
bin/bun-engine llama build
CARDS=0 bin/bun-engine cluster --rpc <laptop LAN address>:50052 --mtp --dry-run      # check: an "RPC0" line with the laptop's GPU
CARDS=0 bin/bun-engine llama tune --rpc <laptop LAN address>:50052                         # also measures without the laptop
```
With `--rpc` the other GPUs (the laptop too) hold fixed layers with their experts, and only the main GPU caches experts, so that no expert
crosses the network. The link has no login and no encryption: ask the human before opening the port, trusted LAN only.
A report of crashes with MoE offload on this laptop type is open in llama.cpp (issue #33480): run a long test before relying on it.

### Laptop as a third GPU

For example a Legion 5 with RTX 2060: `bin/bun-engine worker <its address>` there, `--rpc <address>:50052` here
([steps](#a-laptop-with-a-gpu-as-second-machine-eg-lenovo-legion-5-rtx-2060-6-gb)). It can also make things slower, so let
`tune --rpc ...` compare. The link has no login and no encryption: trusted LAN only.
