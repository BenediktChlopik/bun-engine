# Scripts

Everything starts through [`../bin/bun-engine`](../bin/bun-engine) (`help` lists its commands). These are the parts behind it; what measures or
estimates is in [`../benchmarks`](../benchmarks).

| Script | Purpose |
|---|---|
| [`cluster.py`](cluster.py), [`muse.py`](muse.py), [`dual.py`](dual.py) | plan and start Qwen4 quants on GPUs + boards, Muse, two independent servers |
| [`share.py`](share.py), [`remote.py`](remote.py) | a gaming PC's card for the pool of another PC while nobody plays: the watcher there, and the pool's side here |
| [`pools.py`](pools.py), [`web.py`](web.py), [`web.html`](web.html), [`web_service.py`](web_service.py) | several models behind one address; the web page of `bun-engine`, built from its command table, and the page as a systemd service (`web install`) |
| [`live.py`](live.py) | what an engine does right now: reading, writing, speed, window; for `status` and the web page |
| [`ternary.py`](ternary.py) | check, repair, download and serve ternary GGUF models ([`docs/ternary.md`](../docs/ternary.md)) |
| [`strata.py`](strata.py), [`strata_tune.py`](strata_tune.py), [`strata_lookup.py`](strata_lookup.py) | set up, run and tune Strata; drafts from project files and earlier requests ([`docs/lookup.md`](../docs/lookup.md)) |
| [`engines.py`](engines.py) | the engines of other repositories: fetched, patched and local edits saved as patches, without anyone running it |
| [`diet.py`](diet.py) | a server between a program and its model that shortens long chats to what fits the question, with the embedding model; also with its database on another PC ([guide](../docs/long-chats.md#context-diet)) |
| [`math_tool.py`](math_tool.py) | mathematics that is checked, for the command line and as a tool of Qwen4 (MCP) ([guide](../docs/extras.md#mathematics-that-is-checked)) |
| [`math_core.py`](math_core.py) | its calculating half: reads formulas, SymPy, the checks; one process per question |
| [`math_jepa.py`](math_jepa.py) | its proposing half: Func-JEPA on the CPU |
| [`speak.py`](speak.py) | text to speech with NeuTTS Mini 1 on the CPU, an OpenAI-compatible server on this PC ([guide](../docs/extras.md#speech-text-to-speech)) |
| [`glimmer15.py`](glimmer15.py) | Muse on the engine of a Strata fork, on one RTX 30 card ([guide](../docs/strata.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)) |
| [`lora.py`](lora.py), [`lora_train.py`](lora_train.py) | data, training, conversion, switching, merging and comparing of a LoRA adapter ([`docs/lora.md`](../docs/lora.md)) |
| [`launchlib.py`](launchlib.py) | what the planners share: GGUF headers, GPUs, memory estimate, CPU speed |
| [`bantam_layers.py`](bantam_layers.py), [`draft_layer.py`](draft_layer.py), [`make_trunk_gguf.py`](make_trunk_gguf.py) | which layers fit the boards; the draft head; the trunk file for AitherZeal |
| [`tries.py`](tries.py) | what `strata tune` and `rusting tune` share: saved tries, progress, the second look at a gain, the goal |
| [`rusting.py`](rusting.py), [`rusting_tune.py`](rusting_tune.py) | build, run, tune and check RustingStrata, the standard engine |
| [`front.py`](front.py) | what the servers in front of an engine share (`users.py`, `pools.py`, `diet.py`, `read_ahead.py`, `door.py`): who may ask, what goes on, refusals, passing an answer back |
| [`ports.py`](ports.py) | every standard port (engine 8080, embed 8081, speak 8082, diet 8088, web 8090, ahead 8091, door 8092, share 8100, pool 8000, worker 50052) |
| [`door.py`](door.py) | `door`: one address in front of the engine that holds requests while it loads or restarts, and knows how long nobody has asked ([guide](../docs/quiet-hours.md)) |
| [`later.py`](later.py) | `later`: tasks for the model that run only while nobody asks, through the front door ([guide](../docs/quiet-hours.md)) |
| [`night.py`](night.py) | `night`: `rusting tune` in slices while nobody asks; stops the server and always brings it back |
| [`read_ahead.py`](read_ahead.py) | `rusting ahead`: a server in front of the engine that lets it read a tool's result while the tool still runs |
| [`qwen4_files.py`](qwen4_files.py) | files of Qwen4 that are not Unsloth's quants (`download abliterated`, `--model abliterated`): where they come from, their checksums, the n-gram table beside them |
| [`rusting_cluster.py`](rusting_cluster.py) | `cluster --rusting` and `cluster --deepseek`: one model on two PCs with RustingStrata, started through SSH from the PC without the model files |
| [`binaries.py`](binaries.py) | an engine compiled on one PC, used by all PCs of the pool: what `rusting build`, `build` and the starts do through SSH |
| [`engine_choice.py`](engine_choice.py) | which engine `start` takes: the one that measured faster on these cards |
| [`link_test.py`](link_test.py) | joins the built Strata and llama.cpp, both with CUDA, into one program (plan section 2, step 4) |
| [`tune.py`](tune.py) | finds the fastest settings of `cluster` |
| [`gpu_driver.sh`](gpu_driver.sh), [`setup_linux_fpga.sh`](setup_linux_fpga.sh), [`start_server.sh`](start_server.sh) | checks the NVIDIA driver, hands the boards to VFIO, starts the original engine |

Rules: scripts write outputs to `runs/` (git-ignored) and never commit model files; every script records the git
commit and its inputs; nothing downloads weights without a checksum; **no script programs, flashes or reboots the
FPGA** (the board must already run its bitstream).

TritFabric's scripts for Windows (one-click server, build and verification) are in `third_party/tritfabric/scripts`.
