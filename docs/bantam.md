# Bantam on the GPU, experts on the FPGAs

## UD-IQ3_XXS and other ordinary quants
> The first layout of the down matrices was refused by the shipped bitstream. Fixed in simulation, not tested on a real board ([details](muse.md#experts-of-ud-iq3_xxs-on-real-boards)).

```bash
bin/bun-engine download UD-IQ3_XXS                    # a fixed revision of Unsloth's, checked
CARDS=3 bin/bun-engine layers UD-IQ3_XXS              # which layers can go to the boards
CARDS=3 bin/bun-engine run --quant UD-IQ3_XXS         # CARDS=0: plain Bantam
```
No `model` or `pack` step: the original file is used, and the experts are converted and sent to the boards while it loads (at every start).

- **Conversion:** the boards have no 3-bit engine, so the experts run on their Q4_K engine. IQ3_S has the same evenly spaced 16 levels and
  converts without loss (0.04 % RMS, rounding). IQ3_XXS differs only in its outermost level (62 becomes 60): 1.9 % RMS change on random
  weights. The effect on answer quality has not been measured.
- **Row split:** every expert is cut by rows over all boards, so all boards finish together. With whole experts per board, 3 boards would
  wait for the busiest one, which gets about 4 of the 8 experts.
- **Down matrices:** the core takes activation rows in whole 32-byte beats, so columns in steps of 2,048; `down` has 512. Four neighbouring
  experts lie side by side as one matrix, and the activation has zeros outside the quarter of its expert. No extra memory, but 4 times the
  words per job. Selected experts of one group share a job (up to 4 rows cost the same).
  Address of a layer's expert `e` on a board with `g` gate / up rows and `2d` down rows per channel, in 72-byte words:
  `S = 8 + (256 slot + e - e % 4) (16 g + 8 d)`; gate / up at `S + (e % 4) 16 g`, the group's down matrix at `S + 64 g`.
  Example: 4 boards, `g = d = 128`, slot 0, expert 6: `S = 8 + 4 * 3072 = 12296`, gate / up at 16392, down at 20488.
- **Capacity:** Q4_K needs 4.5 bits per weight. Without the CPU, 1 / 2 / 3 / 4 boards hold 10 / 21 / 31 / 40 of the 40 layers. By default the
  CPU computes the rows that do not fit, at most half of them, in parallel to the boards: then 2 or more boards serve all 40 layers (CPU part
  47 % with 2 boards, 20 % with 3), and one board serves 21. `CPU_SHARE=0` turns this off, `CPU_SHARE=0.3` sets another limit.
  Layers that are left stay with Bantam (GPU expert cache, then CPU).
- **CPU speed:** when llama.cpp has no experts of its own on the CPU, the plugin measures at the start how fast the CPU works through Q4_K rows and
  gives it more `down` rows than the boards leave over, as long as that shortens a layer in the speed model. That takes up to 5.6 GiB of RAM; it
  stops where less than 20 GiB would stay free (n-gram table, rest of the model). The log says what it chose. `CPU_BW=0` turns it off,
  `CPU_BW=25` skips the measurement, `bin/bun-engine cpu-speed` prints it.
- **Threads:** in the same case the expert threads stay awake for 2 ms after a layer (`BUN_ENGINE_SPIN_US`) instead of 0.2 ms, because waking them in every
  layer cost 2-3 ms per token on the test machine. `tune` tries both.
- **Types:** a layer qualifies when its gate, up and down experts are IQ3_XXS, IQ3_S, IQ4_XS or Q4_K. Others (Q3_K, IQ2_*, ...) stay with
  Bantam. `layers` reads the types from the file.
- **The real UD-IQ3_XXS** (header read from Hugging Face on 2026-12-24): all 40 layers qualify.

  | Layers | gate, up | down |
  |---|---|---|
  | 0-23 | IQ3_XXS | IQ3_S |
  | 24-31 | IQ4_XS | Q4_K |
  | 32-39 | IQ3_S | IQ4_XS |

- **IQ4_XS** has 16 levels that are not evenly spaced, so it is rounded to the evenly spaced ones of Q4_K. On bell-shaped random weights the distance to
  the original weights grows from 7.7 % to 10.1 % (IQ3_XXS itself has 21 %, Q4_K 7.1 %). `IQ4XS=0` keeps these 16 layers off the boards. When the boards do not
  hold all layers, those that convert without this loss go first. The effect on answers has not been measured.
- **Two trips** per layer (gate + up, then down) instead of one with the ternary experts. They overlap: the second trip of an expert starts
  as soon as its first one is back, while the boards work on the next expert.
- **Speed model:** `python3 benchmarks/estimate_tps.py`, based on measured board cycles and Bantam's measured GPU profile. Not a measurement.

## AitherZeal (ternary, secondary path)

[Bantam](https://github.com/BenediktChlopik/bantam) (llama.cpp, tuned for a 6 GB card) computes everything except the routed
experts: attention, delta-net layers, hyper-connections, router, shared expert, KV cache, `lm_head`, sampling, server. The
FPGA boards compute the routed experts. This replaces bun-engine's own CUDA code (`docs/gpu-pool.md`) for GPU use.

```bash
bin/bun-engine llama build                    # Bantam's own build.sh (CUDA toolkit) + the plugin
MODEL=/path/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf bin/bun-engine split-model  # once, ~16 GB of extra disk space
CARDS=0 bin/bun-engine run                    # GPU first: experts on the CPU, no board needed
CARDS=3 bin/bun-engine pack                   # later: experts-only images, then
CARDS=3 bin/bun-engine run --ctx 262144       # GPU + 3 boards
```
`run` takes the options of Bantam's `run.sh` (`--ctx`, `--port`, `--cli`, `--dry-run`, `-- llama.cpp options`). Set `MODEL`
for `pack` and `run` too if the file is not in `models/qwen4-ternary/`.

## Where Bantam is
What Bantam changes in the engine are [patches on our llama.cpp](../patches/llama.cpp/README.md) (07 - 10, 15, 16). Of `third_party/bantam` only the
launcher `run.sh` and the model download are used. The boards come in through `libggml-bun-engine.so`, an external ggml backend that llama.cpp
loads through its own `GGML_BACKEND_PATH` hook. An update of llama.cpp can change its backend ABI or its MoE graph: the build then asks it whether
it accepts the backend. That does not run a model, so run the end-to-end test below after an update.

## How it works
- **Model:** stock llama.cpp cannot read the experts' PTQ1_0 type. `scripts/tools/make_trunk_gguf.py` writes a second GGUF with
  placeholder experts (holes in the file) and everything else unchanged. The placeholders contain NaN: if the plugin were
  missing, the output would be visibly broken instead of subtly wrong. Keep the original file, the experts are read from it.
- **Placement:** the plugin claims the three expert matmuls and the SwiGLU between them, and computes them as one fused expert
  FFN. Per layer and token 8 KB go to the experts and 64 KB come back; the router-weighted sum runs on the GPU.
- **Capacity:** no trunk rows go to the boards, so one board holds 6,988 of the 10,240 experts (68 %) and two or more hold all.
  With one board the CPU computes the missing ones, and at least 4 of the 8 per layer (`CPU_EXPERTS`), at the same time as the board. A ranking of the
  experts (`HOTNESS`) then helps a little; without one every layer keeps the same number of them on the board.
- **VRAM:** Bantam reserves about 1 GB for an expert cache that is not needed here; the launcher gives it to the context and
  micro-batch when Bantam's own plan confirms that it fits.
- **Model choice:** this section is about AitherZeal; ordinary quants such as UD-IQ3_XXS work differently, see the section above.

## GPUs
Bantam runs on NVIDIA cards from Pascal on. `scripts/gpu_driver.sh` checks the card, the driver (525.60.13 or newer for CUDA 12.x) and the
toolkit; `scripts/gpu_driver.sh install` installs Ubuntu's recommended driver after asking. Bantam sizes its memory plan from the VRAM it
finds (6 or 12 GB). Not tested on a real card.

**RTX 20 and GTX 16** are both Turing (sm_75), but only the RTX 20 has tensor cores, and `llama build` compiles the Pascal code for both.
`bin/bun-engine llama build --rtx20` compiles sm_75 code instead (`75-virtual;80-virtual` in place of `61-virtual;80-virtual`), only if there is
an RTX 20 and every NVIDIA card is an RTX 20 or newer; for a build shared with other PCs that holds for all of them that answer. A PC with a
GTX 16, an older card or no answer from `nvidia-smi` takes no such build, also later. Give the switch each time it compiles, also after an
update; after a change of cards run `llama build` again (a folder copied by hand is not checked). Own cmake options
(`-DCMAKE_CUDA_ARCHITECTURES=...`) win. Neither compiled nor tried on a card, and answers may differ in rounding.

## Sharing a GPU over the network (llama.cpp RPC)
The plugin works with llama.cpp's RPC backend: the trunk runs on the remote GPU, the experts on the boards of the machine that runs
`llama-server`. Tested with an RPC server on the same machine (CPU) and mock boards, not over a real network and not with a GPU.

Bantam does not build or plan for RPC. Build it in addition on both machines, and start `llama-server` yourself:
```bash
cd third_party/bantam/llama.cpp && cmake -B build -DGGML_RPC=ON && cmake --build build -j --target llama-server ggml-rpc-server
build/bin/ggml-rpc-server -H <LAN address> -p 50052          # on the GPU machine
# on the FPGA machine: take the command that `bin/bun-engine run --dry-run` prints and add  --rpc <LAN address>:50052
```
- Both machines need the same llama.cpp commit.
- The RPC protocol has no login and no encryption: use it only in a trusted network, never on a public address.
- With a remote GPU for the whole trunk, each layer sends its expert inputs and results (about 72 KB) over the network and waits for them. That is about 0.6 ms per
  layer of transfer time on 1 Gbit/s, or 24 ms per token for 40 layers, before any latency; about 2.5 ms on 10 Gbit/s.

## What has been tested
On a random-weight model with the real shapes (`tests/checks/make_synthetic_model.py`), CPU build of Bantam's llama.cpp:

| Check | Result |
|---|---|
| Bantam + plugin vs. bun-engine's own engine, experts on the CPU | 12 of 12 greedy tokens equal, log-probabilities within 0.05 |
| The same with one *mock* board (69 % of the expert runs on it), low-memory flags | same numbers as with CPU experts and those flags |
| Mock board vs. CPU experts, decode / batches / warm-up shape (`test_expert_server`) | bit-identical |
| Two mock boards | 10,240 of 10,240 experts resident; the generation run did not fit into the test machine's 8 GB |
| UD-IQ3 imitation (IQ3_XXS / IQ3_S experts) vs. plain Bantam: 4 layers on 3 mock boards; 12 layers on 1 board with CPU rows | 11 and 9 of 12 tokens equal, the others near ties (margins below 0.02) |
| The mock's RTL arithmetic, 2 layers on 3 boards (before the row split) | 10 of 12 equal, two near ties (margins below 0.02) |
| IQ3 to Q4_K against ggml's decoder; 1, 2, 3 boards with and without CPU rows (`test_kquant_experts`) | within the limits above; all layouts bit-identical |
| `update`: good commit adopted, broken commit rolled back | works (with stub commits) |

**Not tested:** any GPU, any real board, the real model, any speed. The trunk's small differences come from llama.cpp's own
kernels, which round differently from bun-engine's.

```bash
# repeat it (12 GB RAM or more for two mock boards; needs numpy and ~26 GB of disk)
python3 tests/checks/make_synthetic_model.py /tmp/orig.gguf && python3 scripts/tools/make_trunk_gguf.py /tmp/orig.gguf /tmp/trunk.gguf
python3 -c "import json,random; json.dump([random.randrange(248000) for _ in range(40)], open('/tmp/p.json','w'))"
build-linux/bun-engine --model /tmp/orig.gguf --tokens-file /tmp/p.json --n-ctx 512 --n-gen 12 --no-stop --trace-out /tmp/ref.trace
python3 tests/checks/e2e_check.py --server third_party/bantam/llama.cpp/build/bin/llama-server --plugin build-bantam/libggml-bun-engine.so \
  --trunk /tmp/trunk.gguf --experts /tmp/orig.gguf --tokens /tmp/p.json --trace /tmp/ref.trace
```

## Emergency stop

A board that reports an error, does not answer, or is hotter than **90 °C** is not used again: llama.cpp answers "Compute error." and no
result of that batch is used. The server then has to be started again, after checking the cooling. `BUN_ENGINE_TEMP_LIMIT` sets the limit
(0: none). The die temperature is read at most every 10 ms, before new work and before results are taken.
In the miss path (`--experts misses`) a failure stops the server itself, because llama.cpp has no way to
answer with an error there. That path needs CUDA and has not run.
Checked with simulated boards (`test_board_guard`); the mock's faults: `--fpga-mock-temp`, `--fpga-mock-hot-after`, `--fpga-mock-fail-after`.

## Limits
- GPU and boards take turns within a layer (the experts need the attention result), so their times add up.
- Prompt processing sends every token's experts to the boards; expect it to be slower than Bantam's GPU-only prefill numbers.
- Check the PCIe slots, space and power of the server: three boards and a GPU need four slots.
- The `Dockerfile` does not cover this mode yet.

## Draft head (MTP)

`bin/bun-engine run --quant UD-IQ3_XXS --mtp` adds llama.cpp's `--spec-type draft-mtp` (one token per step, `MTP_N` to change) and
puts the draft layer's experts (blk.40) on the boards. Untested on hardware; `tests/checks/mtp_check.py` checks with simulated
boards that the greedy tokens stay those of llama.cpp alone, up to near ties.

## Cluster: several GPUs + the boards
`bin/bun-engine cluster` runs `scripts/launchers/cluster.py`, which plans the layers and starts `llama-server` directly (not through Bantam's
`run.sh`, which plans for one GPU). Ordinary quants only.

- **Main GPU:** the fastest local card (`--main CUDA1` overrides it). It has the last layers and the output, and talks to the boards.
- **Every other GPU:** a block of whole layers with their experts, as many as fit. So data crosses to it once per token, not per layer.
- **Boards:** the layers whose experts fit no GPU. Whatever is still left runs on the CPU.
- **`tune`** also tries the llama.cpp settings of
  [one user's report](https://forum.level1techs.com/t/rustingstrata-ate-my-llama-4-6x-prefill-2-3x-decode-speed-on-an-rx-6800-xt/262432)
  (16 GB card, Vulkan): 2 MTP drafts, `--kv q8_0`, `--threads 8`, `--lazy-mode on`, per-layer embeddings on the CPU, and
  `mmap+mlock` (30 GiB of RAM or more). Each is kept only if it is faster; not measured on a card here.
- **Without boards (`--experts cache`, the default for `CARDS=0`):** no expert has a fixed place. They wait in pinned RAM, and all GPUs
  share Bantam's expert cache; the layers are split so that the common cache is largest. Needs RAM for all experts + 6 GiB (UD-IQ3_XXS:
  ~18 GiB), otherwise the file is read through the page cache and misses get slow. llama.cpp turns Bantam's prefetch off with two GPUs.
  `--experts place` gives every layer a fixed home instead.
- **One llama.cpp** (`bin/bun-engine llama build`): `third_party/llama.cpp` with `patches/llama.cpp`, built into `runs/llama.cpp`; `run`,
  `cluster` and `worker` all use it (since 27 December 2026; before, Bantam's build and a second, newer one). With pinned experts and CUDA it
  looks up the cache within the GPU graph for up to 8 tokens
  ([upstream's docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)); `LLAMA_MOE_CACHE_IN_GRAPH=0` turns that off for
  comparison. With `--rpc`, the lookup within the graph does not apply to the remote GPU. The in-graph path needs CUDA and is untested here.
- **`bin/bun-engine bench`** measures the running server (prose, code, editing). `--runs 3` counts three rounds and prints median and
  range, `--german` adds a German text (never part of the mean), `--json FILE` keeps commit, model, GPUs and every single run. If the server
  drafts, it prints per text how many drafted tokens were accepted and the tokens per step. A step is one pass of the model:
  `predicted_n - 1 - draft_n_accepted`. The "mean len" in the server's log is higher, it leaves out the passes without a draft.
  Commit and GPUs are those of the machine that runs `bench`. `/props` does not tell the draft type (it always says `none`) or the other
  start options: note the start command next to the file.
- **Memory:** `llama-fit-params` estimates every candidate plan; `cluster.py` keeps Bantam's reserve for CUDA free on each card.
- **Options:** `--ctx` (default 16384), `--ub` (512), `--kv f16|q8_0|q4_0`, `--port`, `--mtp`, `--vram CUDA0=5000` (use less of a card),
  `--board-layers N`, `--dry-run`. Another quant: `QUANT_NAME=...`.

Second machine: `bin/bun-engine llama build --rpc` on both, `worker <LAN address>` there, `cluster --rpc <LAN address>:50052` here. RPC has no
login and no encryption: trusted LAN only, and block the port in the firewall for everyone else.

Tested with `tests/checks/cluster_check.py`: two CPU RPC servers in place of the GPUs, one mock board or (`--cache`) the shared cache, all on one machine. No draft was accepted
(random weights), and pinned loading (`-lm none`) did not fit the test machine. Real GPUs, CUDA
over RPC and a real network are untested.

### Boards compute the cache misses (`--experts misses`)
The default with boards when all experts fit pinned in RAM. The other GPUs hold whole layers, the main GPU caches the experts of the rest
(`--moe-cache-mib`), and llama.cpp's `--moe-cache-cpu-share` (`--miss-share`, default 0.8; [`tune`](#tuning-binbun-engine-llama-tune) picks
it by measuring) marks the misses that are not uploaded. The
plugin (`BUN_ENGINE_MISSES=1`) claims exactly these (their ids come from `moe_cache.cpu_map`) and copies a layer to the boards at its first
miss. The rest of the misses keeps the cache up to date. Bantam's engine needs no patch. The newer engine computes misses inside the graph
with a CPU backend of its own; `patches/llama.cpp` hands that part to the boards. That patch is compiled but has never run (CUDA only).
Without it, or without pinned RAM, check the log for the number of `MoE layer calls on the FPGAs`.

### Cache on the main GPU only (`--experts main`)
The other GPUs hold whole layers with their experts, the main GPU caches the experts of the rest. No expert moves between GPUs, so this is
the default with `--rpc` (when the experts fit pinned in RAM and do not all fit the GPUs). All cached layers are on one GPU, which the
newer engine needs for its lookup inside the graph. `--cache-cpu-share F` lets the CPU compute part of the misses (cache or main).

## Two servers (`bin/bun-engine dual`)
Within one token the boards can only save expert time: GPU and boards take turns, and the GPU's part is bound by kernel launches.
`benchmarks/estimate_tps.py` prints that ceiling. `dual` (`scripts/launchers/dual.py`) avoids the turns by running two models side by side:

- **GPUs:** `cluster` with `CARDS=0`, port 8080. All other options go to it (`--ctx`, `--mtp`, `--dflash`, ...).
- **Boards:** `scripts/start_server.sh` with `BACKEND=fpga` and AitherZeal, port 8081 (`--board-port`). Its variables (`CTX`, `FPGA_IMAGES`,
  `MODEL`, ...) work as usual.
- **CPU:** the board server computes about half of the trunk on the CPU. Each physical core belongs to one server only (`--board-cores`,
  default half; cores on the boards' socket first). RAM bandwidth is still shared.
- **Stopping:** Ctrl-C stops both; if one server ends, the other is stopped too.
- **Measuring:** `bench URL --with URL2` measures each server alone and then both at once.

Tested with stand-in servers only (`tests/checks/dual_check.py`).

## Tuning (`bin/bun-engine llama tune`)
Starts `cluster` with one change after another and keeps a change if generation gets at least 2 % faster (`--ub`: if the prompt gets 10 %
faster and generation does not get slower). Measures with `bench_tps.py`. The order matters and not every combination is tried. Where the
boards compute cache misses, it also tries 50, 65, 95 and 100 % of the misses for them (`--miss-share`) and keeps the fastest. With one
GPU, Bantam's own `run.sh` plan (`bin/bun-engine run`) is not part of it: compare with `bench` while that server runs.

## DFlash2 draft model (`cluster --dflash`)
`bin/bun-engine download dflash2` fetches it (`DFLASH_MODEL` picks another file), `DFLASH_N` sets the drafted tokens (default 3). Newer
engine only, instead of `--mtp`. It sits on the main GPU and takes its VRAM from the expert cache. Planned and started with a stand-in file
only: neither the real draft model nor the download has been tried.

### Which combinations work (`bin/bun-engine cluster`)
From the launcher's command lines (`tests/checks/spec_matrix_check.py --table`, stand-in binaries, two 6 GB GPUs) and the engine's source.
No GPU or board was involved. "Boards" means `CARDS` of 1 or more.

| Engine | Draft | `--experts` | Without boards | With boards |
|---|---|---|---|---|
| any | any | `misses` | refused | see below |
| any | `--mtp` and `--dflash` | any | refused | refused: one of them |
| `bantam` | `--dflash` | any | refused: needs the newer engine | refused |
| `bantam` | none, `--mtp` | `cache`, `main` | works | starts, **boards idle** (a note says so) |
| `bantam` | none, `--mtp` | `misses` | - | boards compute misses, with a stop at the CPU in every layer |
| `bantam` | none, `--mtp` | `place` | works | boards hold fixed layers and, with `--mtp`, the draft head |
| `fast` | none, `--mtp`, `--dflash` | `cache`, `main` | works | starts, **boards idle** (a note says so) |
| `fast` | none, `--mtp`, `--dflash` | `misses` | - | boards compute misses, within the GPU graph if the conditions below hold |
| `fast` | none, `--mtp`, `--dflash` | `place` | works | boards hold fixed layers (and the MTP draft head) |

`--experts auto` takes `misses` with boards and enough RAM, otherwise `place`. With `misses`, the MTP draft head's experts are on the main GPU
and take their VRAM from the cache. `misses` and `main` are refused when less than 300 MiB are left for the cache.

What the newer engine does with one step (ubatch) of N tokens, `--experts misses`:

| Tokens | Cache lookup | Misses |
|---|---|---|
| 1-8 | within the GPU graph | about 80 % to the boards, the rest is uploaded |
| 9-31 | on the host, one stop per layer | the same split |
| 32 | on the host | all uploaded, **boards idle** |
| 33 and more | no cache | needed experts are uploaded, **boards idle** |

- `DFLASH_N` / `MTP_N` up to 7 stay in the first row (N = drafted + 1). `cluster` prints a note above that.
- `ngram-mod`, which `cluster` puts before both drafts, proposes 48-64 tokens for repeated text: such a step is in the last row.
- Within the graph also needs: CUDA, pinned experts (`-lm none`), all cached layers on one GPU, two free CPU threads. Otherwise the host looks up.

## Router traces and the cache simulator
Which experts does the model pick, and what would another cache policy gain? Two ways to record, neither changes llama.cpp:

**1. From real chats, with the server.** llama.cpp writes a trace itself when `LLAMA_MOE_CACHE_TRACE` is set (format MCT1):

    mkdir -p runs/traces
    CARDS=0 LLAMA_MOE_CACHE_TRACE=$PWD/runs/traces/chat.mct bin/bun-engine cluster
    # chat as usual, one topic per file (German, code, chat); then Ctrl-C, not kill -9

Only batches of at most 32 tokens and layers that use the expert cache are in it, so generated tokens but not long prompts. The lookup inside the
GPU graph is off while recording: slower, and not a speed measurement. Every start replaces the file.

**2. From a text file**, with every token of the prompt, all layers and optionally the router weights (format RTR1, 24 bytes per token and layer):

    LC=$PWD/runs/llama.cpp                      # after bin/bun-engine llama build
    g++ -std=c++17 -O2 benchmarks/router_trace.cpp -o runs/router_trace -I$LC/include -I$LC/ggml/include -I$LC/common -I$LC/vendor \
        -L$LC/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$LC/build/bin
    runs/router_trace runs/traces/code.rtr -m MODEL.gguf -f code.txt -n 2000 -c 16384 -ngl 99 -cmoe -lm none --moe-cache-mib 1000 --fit off
    # without a GPU: leave out everything from -ngl on. --weights after the output file adds the router weights.

**Read them:**

    python3 benchmarks/cache_sim.py sim runs/traces/chat.mct --cache 1000MiB,1967MiB   # MiB only with MCT1; else 11%,22% or a number of experts
    python3 benchmarks/cache_sim.py sim runs/traces/code.rtr --max-batch 32 --step 1   # the prompt's tokens too, as if generated one by one
    python3 benchmarks/cache_sim.py sim runs/traces/chat.mct --train runs/traces/code.mct --policies static,engine,belady   # ranking from another topic
    python3 benchmarks/cache_sim.py sim runs/traces/chat.mct --cpu-share 0.8           # --experts misses: how many misses go to the boards
    python3 benchmarks/cache_sim.py steps runs/traces/chat.mct                         # steps of 1, 2, 4, 8 tokens
    python3 benchmarks/cache_sim.py predict runs/traces/chat.mct --cache 22%           # next-layer guesses

Check first: `sim FILE --cache <the server's --moe-cache-mib>MiB --policies engine --skip 0` should give the hit rate that the server logs when it
stops (`llama_moe_cache: ... hits =`, needs `-lv 4`). If not, the cache lent layers to the compute buffer (log: `moved N layers`); the trace does not say so.
At least 4,000 tokens per trace, better 10,000. `tests/checks/cache_sim_check.py` tests the simulator without a model.

**Groups of four for the boards:** a board job computes the down matrix of a whole group of four experts, by default experts 0-3, 4-7, ...
Experts that are chosen together can share a group instead:

    python3 benchmarks/expert_groups.py runs/traces/*.mct --out runs/groups.json
    BUN_ENGINE_EXPERT_GROUPS=$PWD/runs/groups.json bin/bun-engine cluster       # or any other Qwen run with boards

The script reports, on tokens it held out, how many groups a token touches compared with today's layout and with random groups; the fewer,
the fewer down matrices the boards compute. Tested on a mock board and on made-up traces (`tests/checks/expert_groups_check.py`); the gain on
real traces has not been measured. Outputs stay the same up to rounding (`test_kquant_experts`).

## Several users (`bin/bun-engine serve`)
`scripts/servers/users.py` starts `cluster --users N` (with `--muse`: `muse --users N`, [docs](muse.md#several-users)) on a local port and a gate in front of it.
- **Engine:** `-np N -kvu --kv-unified-per-slot CTX/N`. llama.cpp puts all answers into one batch, so every slot gets a step in turn. With a
  draft (`--mtp`) a step brings more tokens where the draft is right, so users can differ a little.
- **Time split** (`patches/llama.cpp/02-equal-shares-for-users.patch`, `LLAMA_FAIR_PROMPT` = prompt tokens per step, 256 with
  `--users`, off otherwise): after a step with prompt tokens, the answering slots get steps of their own until the time is split like the
  number of people on each side. Several prompts share the room in a step. Bantam's engine lacks it: there only `-b` is made smaller.
- **Gate:** keys in `runs/bantam/users.txt`; only the OpenAI and Anthropic generation paths, `/v1/models` and `/health` are open, because
  `/slots` shows the chats of others. No web page.
- **Above 8 tokens per step** (users x (1 + draft)) the newer engine leaves its fast expert lookup; `cluster` prints a note.
- **Tested:** `tests/checks/users_check.py`; with `--bin` and `--model` also the time split on a CPU (55 % against 12 % of the speed kept with
  two answers and one prompt; two thirds would be ideal). `cluster_check.py --users 2`. Not on a GPU.

## The host's part of the time
`bench_board_host` (target in `third_party/tritfabric/host/CMakeLists.txt`) replaces the boards by ones that answer at once, so only our own work on the CPU is left. **Measured** on
the test machine (2 cores of a cloud Xeon, 2.1 GHz, 0.4 ms pause between two layers), ms per token over all layers; before = commit ea75fda:

| | before | now | now, threads awake |
|---|---:|---:|---:|
| UD-IQ3, 1 board, 73 % of the rows on the CPU | 52 | 25-26 | 21-24 |
| UD-IQ3, 2 boards, 47 % | 36 | 17 | 14-15 |
| UD-IQ3, 3 boards, 20 % | 18.6 | 10 | 7-7.5 |
| UD-IQ3, 4 boards, 0 % | 1.5 | 1.1 | 1.1-1.4 |
| Muse, 2 boards, 26 % | 159 | 56-64 | 45-46 |

Most of it comes from the Q4_K kernel: the plugin used the reference one, now it uses the generated one that the original engine has had all along
(`xbyak/q4k_q6k_jit.cpp`): 4.5 -> 10.8 GB/s per thread for one token, bit-identical results (`test_dense_ffn` compares them). A step takes as long as
the slower of CPU and boards, so this shortens a token only where the CPU was the slower one. Your numbers will differ: run it, and `cpu-speed`.

```bash
cmake --build build-fast --target bench_board_host && BUN_ENGINE_SPIN_US=2000 build-fast/bench_board_host 4
```
