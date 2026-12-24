# New core (NC): the whole model on the boards

**State: in work, simulated only.** No Quartus run, no board. Today's bitstream (`../core`) stays as it is.

## Idea

A token reads 2.3 GB of weights; the experts that today's boards compute are 0.22 GB of that. NC computes everything on the boards, and DDR4 (36 GB/s
per board) is the limit, not the arithmetic. So every pass over the weights computes **8 tokens**: the last one plus 7 guesses of a DFlash2 draft
model on the GPU. Accepted guesses are free tokens. Numbers and assumptions: `python3 scripts/estimate_newcore.py`.

## Step

1. The GPU drafts 7 tokens. The host looks up embeddings and n-gram rows for all 8 and sends them.
2. The boards compute 40 layers without the host. Every board holds a part of every matrix (rows, heads, experts); after a matrix they exchange
   results board to board over PCIe.
3. The output matrix gives the best token per position, the host keeps the matching prefix (m tokens) and sends m with the next step.
   GDN states and KV cells of rejected tokens are never written, so there is nothing to undo.

## Blocks

| Block | File | Does | State |
|---|---|---|---|
| Matrix unit | `nc_mvu.sv`, `nc_mvu_ch.sv` | Y = W X, 4- or 8-bit weights, 8 tokens per pass | simulated, bit-exact, keeps up with DDR4 |
| Probe | `nc_probe_core.sv` | the matrix unit behind today's shell, to measure it on a board | simulated |
| GDN unit | `nc_gdn.sv` | linear attention, one pass over the state for 8 tokens | simulated |
| Functions | `nc_func.sv`, tables from `scripts/gen_nc_func_rom.py` | sigmoid, SiLU, softplus, exp, 1/sqrt; one value per cycle and lane | simulated, error below 1e-6 |
| Hyper-connections | `nc_hc.sv` | norm, gate, new residual stream; 16 values per cycle | simulated, error below 1e-6 |
| Quantizer | `nc_quant.sv` | fp32 to 8 bit with a scale per 256 values; 16 values per cycle, no pauses | simulated |
| Exchange | `nc_xchg.sv` | board to board for 1 to 4 boards | simulated behind a model of PCIe |
| Attention | - | sparse attention over the selected KV rows, indexer, softmax, rotation | open |
| Experts | - | router top 8, ternary experts with Hadamard transform | open |
| Sequencer | - | runs the layer program, plus the compiler for it and the weight packer | open |
| Shell | - | a second PCIe window for the peers, DMA descriptors from the core | open |

## Matrix unit

- 2 x 256 weights per cycle (one Q4_K block per DDR4 channel) times 8 tokens = 4,096 products per cycle in 1,024 DSP blocks: two weights of
  neighbouring rows share an activation, so one 18x19 multiplier gives two products (`nc_mac_tile`).
- Weights: Q4_K without loss, only reordered (`nc_mvu_ch.sv`, packer in `../../sim/nc/nc_ref.hpp`). 8-bit weights use the same multipliers as two
  nibbles at half the speed. They are meant for the hyper-connection matrices (BF16 in the release).
- Integer sums are exact, then FP32 with the rounding of the Arria 10 DSP.
- Simulation at 175 MHz: 36 GB/s, the limit of the DDR4 model (refresh, 1 % random stalls); today's core reaches 24 GB/s on Q4_K with 4 tokens.
- Area from yosys, not Quartus: about 60-70K of 427K ALMs, 1,104 of 1,518 DSP blocks.

## GDN unit

- The state of a head (128 x 128, fp32) is read and written **once** per step, not once per token. The effect of the 8 tokens on each other comes
  from 8 x 8 small products (`k_n k_t`, `k_n q_t`), see the header of `nc_gdn.sv`.
- The write-back contains only the tokens accepted in the step before, so a rejected guess never reaches the state.
- Dot products use 18-bit fixed point with a shared exponent (two per DSP block), the recurrence fp32.
- Simulation, 400 steps with random acceptance against double precision: relative error 1e-5 on average, 8e-5 at most (fp32 token by token:
  2e-7). The 8-bit activations that follow are coarser than that. The effect on real text has not been measured.
- 2,491 cycles per head and step. That is twice what the first speed model assumed; the model now uses the simulated number.

## Exchange

- Every board writes its part straight into the memory window of the other boards. A receiver only counts bytes per sender; all there = go on. No
  locks, and the order of the packets does not matter.
- The simulation found a hole in the first version: a board with nothing to send could be overtaken. Now everybody sends at least 32 bytes.
- 4 boards, 4 KiB each: 829 cycles on average = 4.1 us at 200 MHz, **if** the PCIe switch needs 0.5 to 1 us. That number is an assumption;
  `nc_probe --p2p` measures it.

## Does it fit?

DSP blocks per board, of 1,518 (netlist from yosys, the quantizer by hand; not from Quartus): matrix unit 1,104, GDN 150, hyper-connections 132,
quantizer 22 = **1,408**. The 110 left have to do for attention and experts. That is tight: the experts must share the matrix unit's multipliers.

## Test

```bash
fpga/sim/nc/run.sh                      # Verilator; all units (or name them: probe gdn func xchg hc quant)
build-linux/nc_probe --mock             # the board tool without a board
```

On real hardware:

```bash
fpga/shell/make_nc_probe.sh             # project for Quartus Prime Pro 25.1 (paid); the script names the commands
build-linux/nc_probe --live             # with output_files/nc_probe.sof on the board; goal: 30 GB/s at 8 tokens
build-linux/nc_probe --p2p              # two boards, works with today's bitstream; goal: below 10 us
```

Not checked yet: the DSP instances (`NC_A10_DSP`) in Quartus, timing, and whether `tf_shell.sdc` still names registers that are gone.
