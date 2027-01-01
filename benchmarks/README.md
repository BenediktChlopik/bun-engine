# Benchmarks

Everything that measures, simulates or estimates. Results of a run go to `runs/` (git-ignored); what is worth keeping is in the
[README's benchmark section](../docs/results.md) and, for the FPGA milestones, in issue [#140](https://github.com/BenediktChlopik/bun-engine/issues/140). How to measure: [`docs/benchmarking.md`](../docs/benchmarking.md).

## Measure

| File | What it does |
|---|---|
| [`bench_tps.py`](bench_tps.py) | tok/s of a running server, prompt and answer apart: `bin/bun-engine bench` |
| [`measure.py`](measure.py) | all measuring steps in one report: `bin/bun-engine bench muse\|qwen\|rusting --report` |
| [`idletest.py`](idletest.py) | what of the hardware stays unused while a model runs, on this PC or all of the cluster: `bin/bun-engine idletest [cluster]` ([how](../docs/benchmarking.md#what-stays-unused)). [`sampler.py`](sampler.py) reads one PC, and is sent to the others through SSH |
| [`cardtest.py`](cardtest.py) | the open points that need a graphics card, as tests with time limits (table: `cardtest_cases.py`, points: [`cardtest_points.md`](cardtest_points.md)): `bin/bun-engine cardtest` ([how](../docs/quiet-hours.md#tests-that-need-a-graphics-card)) |
| [`switch_quality.py`](switch_quality.py) | do the answers get worse with a switch: fixed tasks (sums, program output, exact mathematics, code run in a jail, tool calls), one right result each, against a running engine, without and with: `bin/bun-engine quality` ([how](../docs/benchmarking.md#quality-with-and-without-a-switch)) |
| [`switch_bench.py`](switch_bench.py) | is a switch that was built and never measured faster on this PC: without and with, three runs each, "faster" or "no gain", with a warning where swap was in use: `bin/bun-engine switchbench` ([how](../docs/benchmarking.md#switches-never-measured)). The night shift runs it as part of `cardtest` (AB-...) |
| [`night_switches.py`](night_switches.py) | the switches that the night shift measures by itself, answers and speed without and with: one line each ([how](../docs/quiet-hours.md#new-switches)), tests `NEW-...` of `cardtest` |
| [`pc_points.py`](pc_points.py) | the points of issue #136 that only real PCs can measure (voice, several PCs, one card), one step after the other, with `vmstat` and the card's clock beside each: `python3 benchmarks/pc_points.py` ([how](../docs/benchmarking.md#points-that-need-real-pcs)) |
| [`fieldtest.py`](fieldtest.py) | the measurements that are missing most, one after the other, in one file to send back: `bin/bun-engine fieldtest` |
| [`featuretest.py`](featuretest.py) | whether every special feature works with the real model, several hours, all logs in one file: `bin/bun-engine featuretest` ([how](../docs/fieldtest.md#featuretest)). The cases are in `featuretest_cases.py`, what they use in `featuretest_tools.py` |
| [`unlock_gain.py`](unlock_gain.py) | is the GPU unlock of issue #125 worth asking about: the cards' IDs, and on an RTX 20 the share of reading that goes to FP16 on the tensor cores, with a computed bound ([how](../docs/speed.md#gpu-unlock)). Changes nothing; the night shift runs it as part of `cardtest` |
| [`server_day.py`](server_day.py) | where the time of a server went, from its log: reading prompts or writing answers, what the cache saved, which reads were long and why, requests that were ended early; Strata and RustingStrata: `bin/bun-engine logs --day` ([what it found](../docs/results.md#gtx-1660-server-day)) |
| [`load.py`](load.py) | how busy card, CPU, RAM and SSD are while a running RustingStrata reads and writes, and one chat against several at once: `bin/bun-engine rusting load` ([how](../docs/fieldtest.md#hardware-load)) |
| [`math_bench.py`](math_bench.py) | does the tool [`math`](../docs/extras.md#mathematics-that-is-checked) pay for this model: twelve questions at once, after thinking, with the tool: `bin/bun-engine math bench`, `rusting tune --math` |
| [`jepa_sources.py`](jepa_sources.py) | does `jepa` find the right sources more often: made-up sources and chats (`jepa_sources.json`), without and with it, against a running server: `bin/bun-engine jepa bench` ([how](../docs/extras.md#jepa-bench)). The night shift runs it |
| [`tandem_compare.py`](tandem_compare.py) | llama.cpp with and without tandem.cpp's changes: `bin/bun-engine tandem MODEL.gguf` |
| [`run_quality_bench.py`](run_quality_bench.py) | Standard benchmarks through any OpenAI-compatible server (stdlib only): BFCL v4 function calling, HumanEval+, IFEval, GSM8K, MMLU-Pro on the fixed items of [`quality_bench_items.json`](quality_bench_items.json); per-item seeds, client-side loop detection, Wilson intervals, paired McNemar comparison of two servers. Grading HumanEval+ runs the model's code, in a jail: needs `bubblewrap` |
| [`run_server_sampling.py`](run_server_sampling.py) | Served model through the HTTP API: 40 auto-graded short tasks (arithmetic chains, Python output prediction) per sampling setting / reasoning effort and seed; reports correct answers, responses that **hit the token limit** and responses with a **repeated block** (loops) separately, paired McNemar comparison of two runs |
| [`lora_tasks.jsonl`](lora_tasks.jsonl) | the coding tasks that `lora compare` asks with and without the adapter |
| [`gtx1660-strata/`](gtx1660-strata/qwen4-slow-gtx1660.md) | A tester's runs of Strata on a GTX 1660 at 256K: script, log, results |

## Simulate and estimate, no model or card needed

| File | What it does |
|---|---|
| [`cache_sim.py`](cache_sim.py), [`router_trace.cpp`](router_trace.cpp) | record which experts a model picks; what other cache policies would gain ([how](../docs/bantam.md#router-traces-and-the-cache-simulator)) |
| [`expert_groups.py`](expert_groups.py) | experts that are chosen together, for the boards |
| [`count_launches.py`](count_launches.py) | GPU kernel launches per token ([`docs/gpu-launches.md`](../docs/gpu-launches.md)) |
| [`estimate_tps.py`](estimate_tps.py), [`estimate_strata.py`](estimate_strata.py) | speed models: GPU + boards on llama.cpp, two GPUs on Strata |
| [`estimate_bitstream.py`](estimate_bitstream.py), [`estimate_newcore.py`](estimate_newcore.py) | what a new FPGA bitstream could gain; the [new core](../docs/new-fpga-core.md) |

The long-context quality runs of the ternary engine (32K, 128K, BF16 entropy) are TritFabric's: `third_party/tritfabric/benchmarks`.

## Rules

- The median of 3 runs or more, and the single runs.
- Always say: context, KV type, model file, batch, which engine and which settings.
- No other program during a timed run. For long prompts, one untimed run first (file cache).
- A quality number needs its counterpart measured the same way.
- For sampled answers: the share that hit the token limit and the share with a repeated block next to the correct ones (`run_server_sampling.py report`).
