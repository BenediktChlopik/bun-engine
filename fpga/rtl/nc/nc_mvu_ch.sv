// TritFabric new core (NC) - matrix-vector datapath of one DDR4 channel: 2 words = 256 weights per cycle, times TOK = 8 tokens.
//
// Weight words (72 bytes, a loss-free reordering of ggml's Q4_K blocks, 144 bytes = 256 columns of one row = 2 words):
//   [511:0]   128 weights of columns 128h .. 128h+127 (h = 0, 1), each stored as q - 8 (two's complement; Q4_K keeps q = 0 .. 15)
//   [559:512] 4 x {lm[5:0], ls[5:0]} of the four 32-column sub-blocks       [575:560] fp16: d in half 0, dmin in half 1
// Order: groups of 8 rows; in a group all 256-column blocks one after the other; in a block the row pairs (0,1) (2,3) (4,5) (6,7);
// per pair half 0 of both rows, then half 1. So the same row comes back after 8 cycles, which hides the latency of the accumulator.
// 8-bit weights (mode8, "NC8"): one row takes both words of a cycle: word 0 = low nibbles - 8 with the header, word 1 = high nibbles
// (signed); four rows per group.
//
// Value of a row for token t:  sum over blocks of  da * d * I1 - da * dmin * I2,   I1 = sum ls * sum q a,  I2 = sum lm * sum a
// I1, I2 exact; the rest FP32 in this order: x = I1 * (d * da); y = x - I2 * (dmin * da); acc = acc + y.
`default_nettype none
module nc_mvu_ch import nc_pkg::*; #(parameter int RW = 16) (
  input  wire logic               clk,
  input  wire logic               rst_n,
  input  wire logic               in_v,
  input  wire logic               in_mode8,
  input  wire logic               in_h,          // half
  input  wire logic               in_first,      // first / last 256-column block of the row
  input  wire logic               in_last,
  input  wire logic [1:0]         in_pair,
  input  wire logic [RW-1:0]      in_row,        // row of word 0
  input  wire logic [575:0]       in_w0, in_w1,
  input  wire logic [1023:0]      in_a  [TOK],   // 128 x int8
  input  wire logic [31:0]        in_da [TOK],   // fp32 scale of the token's 256-column block
  input  wire logic [51:0]        in_bs [TOK],   // 4 x signed 13 bit: sums of 32 activations
  output logic                    out_v,
  output logic [RW-1:0]           out_row,
  output logic [31:0]             out_y [TOK]
);
  // ---- integer part ------------------------------------------------------------------------------------------------------
  // latency from in_*: tile 4, sum of 4 tiles 5, bias 6, times ls 8, sum of 4 sub-blocks 9, both halves 10
  logic v5, v9, v10, h9, m5, m9;
  nc_dly #(.W(1), .N(5)) u_v5 (.clk, .d(in_v & rst_n), .q(v5));
  nc_dly #(.W(1), .N(5)) u_m5 (.clk, .d(in_mode8), .q(m5));
  nc_dly #(.W(2), .N(9)) u_v9 (.clk, .d({in_v & rst_n, in_h}), .q({v9, h9}));
  logic [47:0] hdr0, hdr1;                                  // scales, aligned with the products
  nc_dly #(.W(96), .N(6)) u_hdr (.clk, .d({in_w1[559:512], in_w0[559:512]}), .q({hdr1, hdr0}));
  logic m6;
  always_ff @(posedge clk) m6 <= m5;

  logic signed [29:0] i1a [TOK], i1b [TOK];                 // both rows, complete blocks
  logic signed [22:0] i2a [TOK], i2b [TOK];
  for (genvar t = 0; t < TOK; t++) begin : g_t
    logic signed [28:0] h1a, h1b;                           // first half
    logic signed [21:0] h2a, h2b;
    logic signed [27:0] pa [4], pb [4];
    logic signed [18:0] qa [4], qb [4];
    for (genvar s = 0; s < 4; s++) begin : g_s
      logic signed [13:0] t0 [4], t1 [4];
      for (genvar k = 0; k < 4; k++) begin : g_k
        nc_mac_tile u (.clk, .w0(in_w0[128*s + 32*k +: 32]), .w1(in_w1[128*s + 32*k +: 32]), .a(in_a[t][256*s + 64*k +: 64]), .s0(t0[k]), .s1(t1[k]));
      end
      logic signed [15:0] s0, s1;
      logic signed [12:0] bs5, bs6;
      nc_dly #(.W(13), .N(5)) u_bs (.clk, .d(in_bs[t][13*s +: 13]), .q(bs5));
      logic signed [20:0] ia, ib, ra, rb;
      logic [5:0] lsa, lsb, lma, lmb;
      logic signed [12:0] bq;
      always_ff @(posedge clk) begin
        s0  <= 16'(t0[0]) + 16'(t0[1]) + 16'(t0[2]) + 16'(t0[3]);            // 5
        s1  <= 16'(t1[0]) + 16'(t1[1]) + 16'(t1[2]) + 16'(t1[3]);
        bs6 <= bs5;                                                          // 6
        ia  <= 21'(s0) + (21'(bs5) <<< 3) + (m5 ? 21'(s1) <<< 4 : 21'sd0);
        ib  <= 21'(s1) + (21'(bs5) <<< 3);
        ra  <= ia; rb <= ib; bq <= bs6;                                      // 7
        lsa <= hdr0[12*s +: 6]; lma <= hdr0[12*s+6 +: 6];
        lsb <= hdr1[12*s +: 6]; lmb <= hdr1[12*s+6 +: 6];
        pa[s] <= 28'(ra * $signed({1'b0, lsa}));                             // 8
        pb[s] <= 28'(rb * $signed({1'b0, lsb}));
        qa[s] <= 19'(bq * $signed({1'b0, lma}));
        qb[s] <= 19'(bq * $signed({1'b0, lmb}));
      end
    end
    logic signed [28:0] n1a, n1b;
    logic signed [21:0] n2a, n2b;
    always_ff @(posedge clk) begin                                            // 9
      n1a <= 29'(pa[0]) + 29'(pa[1]) + 29'(pa[2]) + 29'(pa[3]);
      n1b <= 29'(pb[0]) + 29'(pb[1]) + 29'(pb[2]) + 29'(pb[3]);
      n2a <= 22'(qa[0]) + 22'(qa[1]) + 22'(qa[2]) + 22'(qa[3]);
      n2b <= 22'(qb[0]) + 22'(qb[1]) + 22'(qb[2]) + 22'(qb[3]);
      if (v9 && !h9) begin h1a <= n1a; h1b <= n1b; h2a <= n2a; h2b <= n2b; end
      if (v9 && h9) begin                                                     // 10
        i1a[t] <= 30'(h1a) + 30'(n1a); i1b[t] <= 30'(h1b) + 30'(n1b);
        i2a[t] <= 23'(h2a) + 23'(n2a); i2b[t] <= 23'(h2b) + 23'(n2b);
      end
    end
  end

  // ---- block scales: d with half 0, dmin with half 1, both at 10 -----------------------------------------------------------
  logic [15:0] d0, d1, dq0, dq1, dm0, dm1;
  logic [15:0] x0, x1;
  nc_dly #(.W(32), .N(9)) u_x (.clk, .d({in_w1[575:560], in_w0[575:560]}), .q({x1, x0}));
  always_ff @(posedge clk) begin
    if (v9 && !h9) begin d0 <= x0; d1 <= x1; end
    if (v9 && h9) begin dq0 <= d0; dq1 <= d1; dm0 <= x0; dm1 <= x1; end
  end

  // ---- FP part: row 0 in the first cycle after a block, row 1 in the next ---------------------------------------------------
  logic c10_first, c10_last, c10_m8; logic [1:0] c10_pair; logic [RW-1:0] c10_row;
  nc_dly #(.W(5 + RW), .N(10)) u_c (.clk, .d({in_mode8, in_first, in_last, in_pair, in_row}), .q({c10_m8, c10_first, c10_last, c10_pair, c10_row}));
  nc_dly #(.W(1), .N(10)) u_v10 (.clk, .d(in_v & in_h & rst_n), .q(v10));
  logic v11b, f11, l11; logic [1:0] p11; logic [RW-1:0] r11;
  always_ff @(posedge clk) begin
    v11b <= v10 & ~c10_m8;
    f11 <= c10_first; l11 <= c10_last; p11 <= c10_pair; r11 <= c10_row;
  end
  wire logic          fv = v10 | v11b;
  wire logic          ff = v10 ? c10_first : f11;
  wire logic          fl = v10 ? c10_last : l11;
  wire logic [2:0]    fs = v10 ? (c10_m8 ? {1'b0, c10_pair} : {c10_pair, 1'b0}) : {p11, 1'b1};    // row within the group
  wire logic [RW-1:0] fr = v10 ? c10_row : r11 + RW'(1);
  logic [31:0] fd, fdm;
  assign fd  = half2fp(v10 ? dq0 : dq1);
  assign fdm = half2fp(v10 ? dm0 : dm1);

  localparam int L_T = 1 + FP_MUL + FP_MUL + FP_MAD;       // operand register, scale product, x, y
  logic tv, tf, tl; logic [2:0] ts; logic [RW-1:0] tr;
  nc_dly #(.W(6 + RW), .N(L_T)) u_tc (.clk, .d({fv & rst_n, ff, fl, fs, fr}), .q({tv, tf, tl, ts, tr}));
  logic wv, wl; logic [2:0] ws; logic [RW-1:0] wr;
  nc_dly #(.W(5 + RW), .N(FP_ADD)) u_wc (.clk, .d({tv & rst_n, tl, ts, tr}), .q({wv, wl, ws, wr}));
  assign out_v = wv & wl;
  assign out_row = wr;
  for (genvar t = 0; t < TOK; t++) begin : g_f
    logic [31:0] da10;
    nc_dly #(.W(32), .N(10)) u_da (.clk, .d(in_da[t]), .q(da10));            // the same in both halves
    logic [31:0] da_h, da_r, dr, dmr;
    logic signed [29:0] i1r; logic signed [22:0] i2r;
    always_ff @(posedge clk) begin
      if (v10) da_h <= da10;
      da_r <= v10 ? da10 : da_h;
      dr <= fd; dmr <= fdm;
      i1r <= v10 ? i1a[t] : i1b[t];
      i2r <= v10 ? i2a[t] : i2b[t];
    end
    logic [31:0] dd, dmd, i1f, i2f, i2q, dmq, x, y, z;
    nc_fp_mul u_dd (.clk, .a(dr), .b(da_r), .r(dd));
    nc_fp_mul u_dm (.clk, .a(dmr), .b(da_r), .r(dmd));
    nc_int2fp #(.W(30)) u_i1 (.clk, .a(i1r), .r(i1f));                      // FP_CNV = FP_MUL
    nc_int2fp #(.W(23)) u_i2 (.clk, .a(i2r), .r(i2f));
    nc_fp_mul u_x (.clk, .a(i1f), .b(dd), .r(x));
    nc_dly #(.W(64), .N(FP_MUL)) u_q (.clk, .d({i2f, dmd}), .q({i2q, dmq}));
    nc_fp_mad #(.NEG(1'b1)) u_y (.clk, .a(i2q), .b(dmq), .c(x), .r(y));
    logic [31:0] acc [GROUP];
    nc_fp_add u_acc (.clk, .a(tf ? 32'd0 : acc[ts]), .b(y), .r(z));
    always_ff @(posedge clk) if (wv) acc[ws] <= z;
    assign out_y[t] = z;
  end
`ifndef SYNTHESIS
  initial if (FP_CNV != FP_MUL || FP_ADD + 2 > GROUP) $fatal(1, "nc_mvu_ch: latencies do not fit");
`endif
endmodule
`default_nettype wire
