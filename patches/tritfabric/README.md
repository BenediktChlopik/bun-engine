Our changes to [TritFabric](https://github.com/flufy3d/TritFabric) (MIT: [LICENSE-TritFabric](LICENSE-TritFabric)), applied in order to the commit that the submodule
`third_party/tritfabric` records. `bin/bun-engine fpga build` builds the engine with all of them, `bin/bun-engine llama build` the plugin for the boards.

| patch | what |
|---|---|
| 01 | TritFabric on Linux (VFIO instead of the Windows driver), several boards and GPUs in one pool and the balance between them, NUMA, large pages, the temperature limit, expert counts. Also the build file for 02 - 04 |
| 02 | `libggml-bun-engine.so`: the boards as a ggml backend for llama.cpp ([Qwen4](../../docs/bantam.md), [Muse](../../docs/muse.md)), and its tests |
| 03 | experts on NVIDIA GPUs, `-DBUN_ENGINE_CUDA=ON` ([docs](../../docs/gpu-pool.md)). Never run on a card |
| 04 | the [new FPGA core](../../docs/new-fpga-core.md) for 3-bit weights, its simulation and a probe for one board. Simulated only |
| 05 | `libbun-engine-experts.so`: whole expert layers on the boards behind a small C interface, for engines that are not llama.cpp. [RustingStrata](../../docs/rustingstrata.md#rusting-boards) uses it. Tried with simulated boards |
| 06 | who may use `bun-engine-server`: no CORS header unless `--cors-origin` names a page, without a key only requests to this PC and none of a foreign web page, shutdown only without `Origin` and with the key ([rules](../../docs/server.md#who-may-use-it)). Tested over a real socket, without the model |
| 07 | the API key also as `BUN_ENGINE_API_KEY` in the environment, so that `scripts/start_server.sh` keeps it out of the process list. Not compiled with this patch |
| 08 | two parts of the [new core's sparse attention](../../docs/new-fpga-core.md#sparse-attention): the choice of the KV cells and the softmax. Nothing instantiates them. Simulated only |
| 09 | a behavioural stand-in for Intel's atom `twentynm_mac` (`fpga/sim/twentynm_mac_stub.sv`), for Verilator. A new file, in no build |

The code keeps TritFabric's names (`tritfabric::`, `TRITFABRIC_*`); on Linux the programs are called `bun-engine` and `bun-engine-server`.
