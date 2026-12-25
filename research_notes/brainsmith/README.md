# Embeddings on an FPGA with Brainsmith (issue #1)

**State, 2026-12-25:** Brainsmith runs up to its resource estimates (no Vivado, no board, nothing synthesized). It cannot build for this repository's
Arria 10 boards. For embeddings on this PC, use the CPU or a GPU.

## Why not the FPGA 1768 boards

Brainsmith builds through AMD's FINN and Vivado. Its BERT example targets AMD's Alveo V80, and the part lists of its FINN hold AMD chips only. The 1768
boards carry an Intel Arria 10 (Quartus). An embedding model on them would need its own path in this repository's FPGA and host code; none exists.

## What was run

BERT demo of [Brainsmith](https://github.com/microsoft/brainsmith) `f420330`, output `estimates`, board V80, 5 ns clock:

| | Quicktest | MiniLM size, 8 bit | MiniLM size, 4 bit |
|---|---|---|---|
| Layers / width / tokens | 1 / 64 / 32 | 6 / 384 / 128 | 6 / 384 / 128 |
| LUT | 37 k | 1.92 M (74 % of a V80) | 867 k (33 %) |
| BRAM18K | 14 | 4,920 (65 %) | 2,460 (33 %) |
| UltraRAM | 0 | 0 | 105 (5 %) |
| DSP | 9 | 456 | 336 |
| Embeddings per second | 381 | 127 | 127 |
| Time for one text | 5.5 ms | 338 ms | 338 ms |

V80 capacity from [AMD's product page](https://www.amd.com/en/products/accelerators/alveo/v80/a-v80-p64g-pq-g.html): 2.6 M LUTs, 132 Mb block RAM,
541 Mb UltraRAM.

- All nodes of the graph became hardware kernels (210 for the MiniLM size): no operator was missing.
- The demo cuts off the embedding layers at the start and the pooler at the end; the host would compute those.
- Weights are random: no quality check, and no cosine comparison with the original model (step 4 of the issue).
- The speed target was 1 (quicktest) or 100 per second. Speed and size are estimates from before synthesis; LUT counts move slightly between runs.

## Against the CPU

`cpu_time.py` runs a model of the same size (random weights, 32-bit floats) here, on 2 virtual cores of a 2.1 GHz Xeon: **22 ms per text** (46 per second),
69 per second in batches of 16. The V80 estimate delivers more texts per second, but each one takes about 15 times as long. On the i7-5820K, not measured:

    python3 research_notes/brainsmith/cpu_time.py 6

To serve a real model, the pinned llama.cpp can convert BERT models and has `llama-server --embeddings` with `/v1/embeddings` (read in its source and
help, not run).

## Reproduce

Set up as Brainsmith's README says (Python 3.11, `docker/fetch-repos.sh` for the dependencies, `brainsmith project init`). The install failed on
`finn-experimental` here until `wheel<0.46` and `poetry-core` were installed and the local packages went in with `pip install --no-build-isolation`.

Without Vivado, FINN does not load because the simulator module `xsi` is missing. [`no-vivado/xsi.py`](no-vivado/xsi.py) stands in for it: the build steps
load, nothing can be simulated. With `BUN` as the path of this repository, in the Brainsmith checkout:

    source .venv/bin/activate && source .brainsmith/env.sh
    export FINN_ROOT=$PWD/deps/finn PYTHONPATH=$BUN/research_notes/brainsmith/no-vivado:$PWD/deps/finn/finn_xsi
    cp $BUN/research_notes/brainsmith/bert_*.yaml examples/bert/ && cd examples/bert
    python bert_demo.py -o estimates -n 4 -l 1 -z 64 -i 256 -b 4 -q 32 --blueprint bert_estimates.yaml
    python bert_demo.py -o minilm -n 12 -l 6 -z 384 -i 1536 -b 8 -q 128 --blueprint bert_minilm.yaml

Each run **ends with an error** at `step_hw_ipgen`, where Vitis HLS is needed; the reports are then already in `build/<name>/root/report/`. A MiniLM-sized
run took about 6 minutes on 2 cores.

## If an AMD card is bought

Load real weights, quantize them with Brevitas, check the cosine similarity against the original, then synthesize with Vivado and Vitis HLS 2024.2 and tune
clock and parallelism.
