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
| GDN unit | - | linear attention, one pass over the state for 8 tokens | open |
| Vector unit | - | norms, SiLU, sigmoid, hyper-connections | open |
| Attention | - | sparse attention over the selected KV rows, indexer | open |
| Experts | - | router top 8, ternary experts with Hadamard transform | open |
| Exchange | - | board to board | open |
| Sequencer | - | runs the layer program | open |

## Matrix unit

- 2 x 256 weights per cycle (one Q4_K block per DDR4 channel) times 8 tokens = 4,096 products per cycle in 1,024 DSP blocks: two weights of
  neighbouring rows share an activation, so one 18x19 multiplier gives two products (`nc_mac_tile`).
- Weights: Q4_K without loss, only reordered (`nc_mvu_ch.sv`, packer in `../../sim/nc/nc_ref.hpp`). 8-bit weights use the same multipliers as two
  nibbles at half the speed. They are meant for the hyper-connection matrices (BF16 in the release).
- Integer sums are exact, then FP32 with the rounding of the Arria 10 DSP.
- Simulation at 175 MHz: 36 GB/s, the limit of the DDR4 model (refresh, 1 % random stalls); today's core reaches 24 GB/s on Q4_K with 4 tokens.
- Area from yosys, not Quartus: about 60-70K of 427K ALMs, 1,104 of 1,518 DSP blocks.

## Test

```bash
fpga/sim/nc/run.sh                      # Verilator; every result against the reference, bit for bit
build-linux/nc_probe --mock             # the board tool without a board
```

On real hardware:

```bash
fpga/shell/make_nc_probe.sh             # project for Quartus Prime Pro 25.1 (paid); the script names the commands
build-linux/nc_probe --live             # with output_files/nc_probe.sof on the board; goal: 30 GB/s at 8 tokens
build-linux/nc_probe --p2p              # two boards, works with today's bitstream; goal: below 10 us
```

Not checked yet: the DSP instances (`NC_A10_DSP`) in Quartus, timing, and whether `tf_shell.sdc` still names registers that are gone.
