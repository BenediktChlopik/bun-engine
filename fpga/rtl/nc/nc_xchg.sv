// TritFabric new core (NC) - exchange between up to 4 boards over PCIe, without the CPU ("all to all, then go on").
//
// Every round each board has one block of beats (its part of a vector for all tokens). The unit keeps the block, has the PCIe DMA engine
// write it into the memory window of every other board (a peer-to-peer write), and reports `ready` when the blocks of ALL boards are
// here. The core reads them, releases the round, and starts the next one.
//
// Why this needs no locks and no handshake packets:
//   - A receiver counts the bytes that have arrived per sender. All there = the round is complete. The order of the packets is irrelevant.
//   - Two banks, chosen by the lowest bit of the round. A board enters round r + 2 only when it has everything of round r + 1, and a peer
//     sends r + 1 only after it has released r. So bank r mod 2 is always free when somebody writes into it.
//   - That only holds if every board sends something in every round. A board with an empty block therefore sends one dummy beat.
// PCIe never loses a posted write (link-level retry). If a board stops, `timeout` rises instead of a silent hang.
//
// Up to 2 GPUs can take part of the work off the boards, for example the experts that are chosen most often:
//   - A round with `to_gpu` also goes into a buffer in host memory, followed by a flag with the number of the GPU round. PCIe keeps the order of these writes,
//     so whoever sees the flag has the data. A kernel that stays on the GPU can poll it there.
//   - The GPU writes its part of the result into the mailbox of every board, in any order; the board counts the bytes. One bank is enough: the GPU answers round
//     n + 1 only after it has got it, and the board sends it only after it has released the answer to round n. That only holds if there always is an answer:
//     a GPU without a result sends one dummy beat.
`default_nettype none
module nc_xchg #(
  parameter int AW = 9,                                // beats of 32 bytes per block and bank: 512 = 16 KiB
  parameter int TIMEOUT = 2_000_000                    // cycles, 10 ms at 200 MHz
) (
  input  wire logic          clk, rst_n,
  // configuration by the host: my number, number of boards, bus address of the window of every board, address of our TX memory for the DMA
  input  wire logic [1:0]    me,
  input  wire logic [2:0]    boards,
  input  wire logic [63:0]   win [4],
  input  wire logic [63:0]   tx_base,
  // round
  input  wire logic          start,                    // allowed while !active
  input  wire logic [AW:0]   len [4],                  // beats of every board's block in this round (0 = none)
  output logic               active,                   // from start to release
  output logic               ready,                    // everything has arrived
  input  wire logic          release_i,
  output logic               timeout,
  // GPUs: bus address of my buffer per GPU (block, then the flag at 64 x 2^AW bytes), which of them get this round, length of their answers
  input  wire logic [63:0]   gwin [2],
  input  wire logic [1:0]    to_gpu,                   // with start
  input  wire logic [AW+1:0] g_len,                    // beats per GPU, up to 2^(AW+1); 0 = one dummy beat
  output logic [1:0]         g_ready,                  // the answer is complete
  input  wire logic          g_release,                // both answers have been read
  input  wire logic [AW:0]   g_a, output logic [255:0] g_d [2],                       // data 2 cycles after the address
  // my block, in order
  input  wire logic          tx_v,
  output logic               tx_r,
  input  wire logic [255:0]  tx_d,
  // the blocks of all boards (my own too): data 2 cycles after the address
  input  wire logic [1:0]    rd_src,
  input  wire logic [AW-1:0] rd_a,
  output logic [255:0]       rd_d,
  // PCIe DMA write engine: descriptors ...
  output logic               dsc_v,
  input  wire logic          dsc_r,
  output logic [63:0]        dsc_src, dsc_dst,
  output logic [17:0]        dsc_dw,
  // ... and its reads from our TX memory (Avalon-MM, bursts, never waits)
  input  wire logic          m_rd,
  input  wire logic [AW+1:0] m_a,                      // {0, bank, beat}; 2^(AW+1): the flag
  input  wire logic [4:0]    m_n,
  output logic               m_wait,
  output logic               m_v,
  output logic [255:0]       m_d,
  // window for the others (PCIe BAR, Avalon-MM writes): {0, source, bank, beat} for boards, {10, GPU, beat} for GPUs
  input  wire logic          w_we,
  input  wire logic [AW+3:0] w_a,
  input  wire logic [31:0]   w_be,
  input  wire logic [255:0]  w_d
);
  localparam int D = 1 << AW;
  logic bank;                                          // of the present round
  logic [AW:0] ln [4], txn;
  logic [AW+3:0] got [4][2];                           // dwords that have arrived, per source and bank
  // ---- memories ----------------------------------------------------------------------------------------------------------------
  (* ramstyle = "M20K" *) logic [255:0] txm [2*D];
  logic tx_we, dummy;
  assign tx_r = active && !dummy && (txn != ln[me]);
  assign tx_we = (tx_v && tx_r) || (active && dummy && txn == 0);
  always_ff @(posedge clk) if (tx_we) txm[{bank, txn[AW-1:0]}] <= tx_d;
  logic [255:0] rq [4]; logic [1:0] rs0, rs1; logic [255:0] rq1 [4];
  for (genvar s = 0; s < 4; s++) begin : g_rx
    // window writes for source s; our own block goes into slot `me`
    (* ramstyle = "M20K, no_rw_check" *) logic [255:0] m [2*D];
    wire logic mine = tx_we && (me == 2'(s));
    wire logic peer = w_we && !w_a[AW+3] && (w_a[AW+2:AW+1] == 2'(s)) && (me != 2'(s));
    wire logic [31:0] be = mine ? '1 : w_be;
    wire logic [AW:0] wa = mine ? {bank, txn[AW-1:0]} : w_a[AW:0];
    wire logic [255:0] wd = mine ? tx_d : w_d;
    for (genvar b = 0; b < 32; b++) begin : g_b
      always_ff @(posedge clk) if ((mine || peer) && be[b]) m[wa][8*b +: 8] <= wd[8*b +: 8];
    end
    always_ff @(posedge clk) begin rq[s] <= m[{bank, rd_a}]; rq1[s] <= rq[s]; end
    logic [3:0] n;
    always_comb begin n = '0; for (int d = 0; d < 8; d++) n = n + 4'(w_be[4*d]); end
    for (genvar k = 0; k < 2; k++) begin : g_k
      always_ff @(posedge clk) begin
        if (!rst_n || (release_i && active && bank == 1'(k))) got[s][k] <= '0;
        else if (peer && w_a[AW] == 1'(k)) got[s][k] <= got[s][k] + (AW+4)'(n);
      end
    end
  end
  always_ff @(posedge clk) begin rs0 <= rd_src; rs1 <= rs0; end
  assign rd_d = rq1[rs1];
  // ---- mailboxes of the GPUs ------------------------------------------------------------------------------------------------------
  logic [1:0] gwait; logic [31:0] gseq; logic [AW+4:0] gg [2]; logic [AW+1:0] gl;
  for (genvar h = 0; h < 2; h++) begin : g_gpu
    (* ramstyle = "M20K, no_rw_check" *) logic [255:0] m [2*D]; logic [255:0] q;
    wire logic hit = w_we && w_a[AW+3] && (w_a[AW+1] == 1'(h));
    for (genvar b = 0; b < 32; b++) begin : g_b
      always_ff @(posedge clk) if (hit && w_be[b]) m[w_a[AW:0]][8*b +: 8] <= w_d[8*b +: 8];
    end
    logic [3:0] n;
    always_comb begin n = '0; for (int d = 0; d < 8; d++) n = n + 4'(w_be[4*d]); end
    always_ff @(posedge clk) begin
      q <= m[g_a]; g_d[h] <= q;
      if (!rst_n || g_release) gg[h] <= '0; else if (hit) gg[h] <= gg[h] + (AW+5)'(n);
      g_ready[h] <= gwait[h] && !g_release && (gg[h] == {gl, 3'b000});
    end
  end

  // ---- round -------------------------------------------------------------------------------------------------------------------
  logic [3:0] here;
  always_comb for (int s = 0; s < 4; s++) begin
    if (2'(s) == me) here[s] = (txn == ln[s]);
    else here[s] = (3'(s) >= boards) || (got[s][bank] == {ln[s], 3'b000});
  end
  logic [3:0] step; logic [1:0] gpu_r; logic sending; logic [$clog2(TIMEOUT)-1:0] wd_c, wg_c;
  always_ff @(posedge clk) begin
    if (start && !active) begin
      active <= 1'b1; txn <= '0; ready <= 1'b0; step <= '0; sending <= (boards > 3'd1) || (to_gpu != 0); dummy <= (len[me] == 0);
      gpu_r <= to_gpu; gwait <= gwait | to_gpu; if (to_gpu != 0) begin gseq <= gseq + 32'd1; gl <= (g_len == 0) ? (AW+2)'(1) : g_len; end
      for (int s = 0; s < 4; s++) ln[s] <= (len[s] == 0) ? (AW+1)'(1) : len[s];
    end else if (active) begin
      if (tx_we) txn <= txn + (AW+1)'(1);
      // one descriptor per board, then two per GPU (block, flag), as soon as the block is complete
      if (sending && txn == ln[me] && !dsc_v) begin
        step <= step + 4'd1;
        dsc_src <= tx_base + 64'({bank, {AW{1'b0}}, 5'd0}); dsc_dw <= 18'({ln[me], 3'b000});
        if (!step[2] && !step[3]) begin
          if (step[2:0] >= boards) step <= 4'd4;
          else if (step[1:0] != me) begin dsc_v <= 1'b1; dsc_dst <= win[step[1:0]] + 64'({me, bank, {AW{1'b0}}, 5'd0}); end
        end else if (step[3] || gpu_r == 0) sending <= 1'b0;
        else if (gpu_r[step[1]]) begin
          dsc_v <= 1'b1; dsc_dst <= gwin[step[1]] + (step[0] ? 64'(2 * D * 32) : 64'd0);
          if (step[0]) begin dsc_src <= tx_base + 64'(2 * D * 32); dsc_dw <= 18'd8; end
        end
      end
      // The DMA engine may still be reading our block: its bank is written again in round r + 2, which needs the peers' blocks of r + 1,
      // and they send those only after they have received this one.
      ready <= (&here) && !sending && !dsc_v;
      if (release_i) begin active <= 1'b0; ready <= 1'b0; bank <= ~bank; end
    end
    if (dsc_v && dsc_r) dsc_v <= 1'b0;
    wd_c <= (!active || ready) ? '0 : (wd_c == TIMEOUT - 1) ? wd_c : wd_c + 1'b1;
    wg_c <= (gwait == 0 || g_ready == gwait || g_release) ? '0 : (wg_c == TIMEOUT - 1) ? wg_c : wg_c + 1'b1;
    if (wd_c == TIMEOUT - 1 || wg_c == TIMEOUT - 1) timeout <= 1'b1;
    if (g_release) gwait <= '0;
    if (!rst_n) begin active <= 1'b0; ready <= 1'b0; bank <= 1'b0; dsc_v <= 1'b0; sending <= 1'b0; timeout <= 1'b0; wd_c <= '0; txn <= '0; wg_c <= '0; gwait <= '0; gseq <= '0; end
  end

  // ---- TX memory for the DMA engine ---------------------------------------------------------------------------------------------
  logic run; logic [AW+1:0] ra; logic [4:0] rn; logic v0, f0; logic [255:0] q0;
  assign m_wait = run;
  always_ff @(posedge clk) begin
    if (!run) begin
      if (m_rd) begin run <= 1'b1; ra <= m_a; rn <= m_n; end
    end else begin
      ra <= ra + (AW+2)'(1); rn <= rn - 5'd1;
      if (rn == 5'd1) run <= 1'b0;
    end
    v0 <= run; q0 <= txm[ra[AW:0]]; f0 <= ra[AW+1]; m_v <= v0; m_d <= f0 ? {8{gseq}} : q0;
    if (!rst_n) begin run <= 1'b0; v0 <= 1'b0; m_v <= 1'b0; end
  end
endmodule

// N boards for the simulation; the PCIe switch and the DMA engines are in tb_xchg.cpp
module nc_xchg_sim #(parameter int N = 4) (
  input wire logic clk, rst_n, input wire logic [2:0] boards,
  input wire logic start [N], release_i [N], tx_v [N], dsc_r [N], m_rd [N], w_we [N],
  input wire logic [9:0] len [N][4], input wire logic [255:0] tx_d [N], w_d [N], input wire logic [1:0] rd_src [N], input wire logic [8:0] rd_a [N],
  input wire logic [10:0] m_a [N], input wire logic [4:0] m_n [N], input wire logic [12:0] w_a [N], input wire logic [31:0] w_be [N],
  input wire logic [1:0] to_gpu [N], input wire logic [10:0] g_len [N], output logic [1:0] g_ready [N], input wire logic g_release [N], input wire logic [9:0] g_a [N], output logic [255:0] g_d [N][2],
  output logic active [N], ready [N], timeout [N], tx_r [N], dsc_v [N], m_wait [N], m_v [N], output logic [255:0] rd_d [N], m_d [N],
  output logic [63:0] dsc_src [N], dsc_dst [N], output logic [17:0] dsc_dw [N]
);
  logic [63:0] win [4], gwin [4][2];                                   // the buffers of the GPUs in host memory: 1 MiB per board, 16 MiB per GPU
  for (genvar s = 0; s < 4; s++) for (genvar h = 0; h < 2; h++) assign gwin[s][h] = 64'h50_0000_0000 + 64'(h) * 64'h100_0000 + 64'(s) * 64'h10_0000;
  for (genvar s = 0; s < 4; s++) assign win[s] = 64'h40_0000_0000 + 64'(s) * 64'h100_0000;
  for (genvar i = 0; i < N; i++) begin : g
    nc_xchg #(.TIMEOUT(20000)) u (.clk, .rst_n, .me(2'(i)), .boards, .win, .tx_base(64'h10_0000), .start(start[i]), .len(len[i]), .active(active[i]), .ready(ready[i]), .release_i(release_i[i]),
      .gwin(gwin[i]), .to_gpu(to_gpu[i]), .g_len(g_len[i]), .g_ready(g_ready[i]), .g_release(g_release[i]), .g_a(g_a[i]), .g_d(g_d[i]),
      .timeout(timeout[i]), .tx_v(tx_v[i]), .tx_r(tx_r[i]), .tx_d(tx_d[i]), .rd_src(rd_src[i]), .rd_a(rd_a[i]), .rd_d(rd_d[i]), .dsc_v(dsc_v[i]), .dsc_r(dsc_r[i]),
      .dsc_src(dsc_src[i]), .dsc_dst(dsc_dst[i]), .dsc_dw(dsc_dw[i]), .m_rd(m_rd[i]), .m_a(m_a[i]), .m_n(m_n[i]), .m_wait(m_wait[i]), .m_v(m_v[i]), .m_d(m_d[i]),
      .w_we(w_we[i]), .w_a(w_a[i]), .w_be(w_be[i]), .w_d(w_d[i]));
  end
endmodule
`default_nettype wire
