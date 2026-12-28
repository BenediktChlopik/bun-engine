Our changes to [TritFabric](https://github.com/flufy3d/TritFabric) (MIT), applied in order to the commit that the submodule
`third_party/tritfabric` records. `bin/bun-engine build-host` builds the engine with all of them, `bin/bun-engine build` the plugin for the boards.

| patch | what |
|---|---|
| 01 | TritFabric on Linux (VFIO instead of the Windows driver), several boards and GPUs in one pool and the balance between them, NUMA, large pages, the temperature limit, expert counts. Also the build file for 02 - 04 |
| 02 | `libggml-bun-engine.so`: the boards as a ggml backend for llama.cpp ([Qwen4](../../docs/bantam.md), [Muse](../../docs/muse.md)), and its tests |
| 03 | experts on NVIDIA GPUs, `-DBUN_ENGINE_CUDA=ON` ([docs](../../docs/gpu-pool.md)). Never run on a card |
| 04 | the [new FPGA core](../../docs/new-fpga-core.md) for 3-bit weights, its simulation and a probe for one board. Simulated only |
| 05 | `libbun-engine-experts.so`: whole expert layers on the boards behind a small C interface, for engines that are not llama.cpp. [RustingStrata](../../README.md#rusting-boards) uses it. Tried with simulated boards |

The code keeps TritFabric's names (`tritfabric::`, `TRITFABRIC_*`); on Linux the programs are called `bun-engine` and `bun-engine-server`.
