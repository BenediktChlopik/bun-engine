// TritFabric new core (NC) - matrix-vector datapath of one DDR4 channel: 2 x 128 weights of 4 bit per cycle, times TOK = 8 lanes.
//
//   normal    lane t = token t. Per cycle one phase (128 columns of two rows; wide formats: of one row). All lanes get the same weights.
//   x2        for matrices that at most one token of every pair (p, p + 4) needs, as nearly all experts: lanes p and p + 4 work for the same token.
//             Lane p gets half 0 and lane p + 4 half 1 of the block, so a whole block of both rows takes one cycle: twice the weights per cycle.
//
// Order: groups of 8 rows (wide: 4); in a group all 256-column blocks one after the other; in a block the row pairs (0,1) (2,3) (4,5) (6,7).
// The same row comes back after 8 cycles (wide: 8, x2: 4), which hides the latency of the accumulator (4).
//
// Value of a row:  sum over blocks of  da * d * I1 - da * dmin * I2.   I1, I2 are exact integers:
//   Q4_K        I1 = sum ls * (sum n a + 8 sum a)            I2 = sum lm * sum a         (n = q - 8)
//   IQ3_XXS/S   I1 = sum ls * (4 sum n a + 2 sum a + C)      d / 2                       (weight 2n + 1)
//   Q8_0        I1 = sum ls * sum q a                        ls 16 bit: low byte through the multiplier of row a, high byte through that of row b
//   IQ4_XS      the same with a signed 6-bit ls
//   Q6_K        I1 = sum over 16-column blocks: the first of every 32 through the multiplier of row a, the second through that of row b
// C belongs to the outermost level of IQ3_XXS, which is +-15.5 and not +-15: C = sum of +-a over the weights with n = 7 or -8. The code book never
// has two of them in columns 2k, 2k + 1 (scripts/gen_nc_grid_rom.py checks it), so 16 values per 32 columns are enough.
// Then FP32 in this order: x = I1 * (d * da); y = x - I2 * (dmin * da); acc = acc + y, starting from 0 or from the old result.
`default_nettype none
module nc_mvu_ch import nc_pkg::*; #(parameter int RW = 16) (
  input  wire logic               clk,
  input  wire logic               rst_n,
  input  wire logic               in_v,
  input  wire logic [2:0]         in_fmt,
  input  wire logic               in_x2,
  input  wire logic               in_h,          // half (x2: irrelevant)
  input  wire logic               in_first,      // first / last 256-column block of the row
  input  wire logic               in_last,
  input  wire logic               in_end,        // last cycle of the job
  input  wire logic [1:0]         in_pair,
  input  wire logic [RW-1:0]      in_row,        // (first) row of this cycle
  input  wire logic [2:0]         in_jid,
  input  wire half_t              in_w  [2],     // weights of the lanes 0 .. 3 and 4 .. 7
  input  wire logic [1023:0]      in_a  [TOK],   // 128 x int8
  input  wire logic [31:0]        in_da [TOK],   // fp32 scale of the 256-column block
  input  wire logic [103:0]       in_bs [TOK],   // 8 x signed 13 bit: sums of 16 activations
  // old results: request at the first block of a row, answer (0 = start from nothing) 4 cycles later
  output logic                    rq_v,
  output logic [RW-1:0]           rq_row,
  output logic [2:0]              rq_jid,
  input  wire logic [31:0]        old   [TOK],
  // results: row out_row; if out_two the lanes 4 .. 7 carry out_row + 1
  output logic                    out_v, out_two, out_end,
  output logic [RW-1:0]           out_row,
  output logic [2:0]              out_jid,
  output logic [31:0]             out_y [TOK]
);
  // ---- control, by the cycle in which it is needed (0 = inputs) ---------------------------------------------------------------------------
  wire logic i_wide = fmt_wide(in_fmt), i_m3 = (in_fmt == F_IQ3XXS) || (in_fmt == F_IQ3S);
  logic m3_5, q6_5, m3_6, sum_6, sum_7, wd_10, q6_10;
  nc_dly #(.W(2), .N(5)) u_c5 (.clk, .d({i_m3, in_fmt == F_Q6K}), .q({m3_5, q6_5}));
  always_ff @(posedge clk) begin m3_6 <= m3_5; sum_7 <= sum_6; end
  nc_dly #(.W(1), .N(6)) u_c6 (.clk, .d(i_wide && in_fmt != F_Q6K), .q(sum_6));                        // both nibbles of all 32 columns
  nc_dly #(.W(2), .N(10)) u_c10 (.clk, .d({i_wide, in_fmt == F_Q6K}), .q({wd_10, q6_10}));

  // ---- outermost level of IQ3_XXS: where it is, its sign, how many are negative (the same for all tokens) --------------------------------------
  logic f [2][2][128]; logic neg [2][2][64]; logic [4:0] nn1 [2][2][4], nn2 [2][2][4], nn3 [2][2][4];
  wire logic i_xxs = (in_fmt == F_IQ3XXS);
  for (genvar q = 0; q < 2; q++) for (genvar r = 0; r < 2; r++) begin : g_o
    wire logic [511:0] w = r ? in_w[q].n1 : in_w[q].n0;
    for (genvar j = 0; j < 128; j++) begin : g_j
      always_ff @(posedge clk) f[q][r][j] <= i_xxs && (w[4*j +: 3] == {3{~w[4*j+3]}});
    end
    for (genvar k = 0; k < 64; k++) begin : g_k                         // sign of the one that counts, 0 if there is none
      always_ff @(posedge clk) neg[q][r][k] <= i_xxs && ((w[8*k +: 3] == {3{~w[8*k+3]}}) ? w[8*k+3] : ((w[8*k+4 +: 3] == {3{~w[8*k+7]}}) & w[8*k+7]));
    end
    for (genvar s = 0; s < 4; s++) begin : g_c
      logic [4:0] n; always_comb begin n = '0; for (int k = 0; k < 16; k++) n = n + 5'(neg[q][r][16*s + k]); end
      always_ff @(posedge clk) begin nn1[q][r][s] <= n; nn2[q][r][s] <= nn1[q][r][s]; nn3[q][r][s] <= nn2[q][r][s]; end
    end
  end

  // ---- integer part ------------------------------------------------------------------------------------------------------------------------
  // tiles 4, 16-column sums 5, 32-column sums 6 and 7, operands 8, times scales 9, sums of 4 sub-blocks 10, row 11, both halves 12
  logic signed [39:0] n1a [TOK]; logic signed [31:0] n1b [TOK]; logic signed [21:0] n2a [TOK], n2b [TOK];      // 11
  for (genvar t = 0; t < TOK; t++) begin : g_t
    localparam int Q = t / 4;
    logic [119:0] ls7;                                                  // factors, aligned with the products
    nc_dly #(.W(120), .N(7)) u_ls (.clk, .d({in_w[Q].lmb, in_w[Q].lma, in_w[Q].lsb, in_w[Q].lsa}), .q(ls7));
    logic signed [29:0] pa [4], pb [4]; logic signed [18:0] qa [4], qb [4];
    logic [1023:0] a1;
    always_ff @(posedge clk) a1 <= in_a[t];
    for (genvar s = 0; s < 4; s++) begin : g_s
      logic signed [13:0] t0 [4], t1 [4];
      for (genvar k = 0; k < 4; k++) begin : g_k
        nc_mac_tile u (.clk, .w0(in_w[Q].n0[128*s + 32*k +: 32]), .w1(in_w[Q].n1[128*s + 32*k +: 32]), .a(in_a[t][256*s + 64*k +: 64]), .s0(t0[k]), .s1(t1[k]));
      end
      // C: 16 selected activations per row, one's complement if negative; + number of negatives
      logic signed [12:0] cor [2];
      for (genvar r = 0; r < 2; r++) begin : g_cor
        logic signed [7:0] x [16]; logic signed [9:0] y [5]; logic signed [7:0] y5; logic signed [12:0] z;
        for (genvar k = 0; k < 16; k++) begin : g_x
          localparam int J = 32*s + 2*k;
          always_ff @(posedge clk) x[k] <= $signed((a1[8*J +: 8] & {8{f[Q][r][J]}} | a1[8*J + 8 +: 8] & {8{f[Q][r][J + 1]}}) ^ {8{neg[Q][r][J / 2]}});             // 2
        end
        always_ff @(posedge clk) begin
          for (int k = 0; k < 5; k++) y[k] <= 10'(x[3*k]) + 10'(x[3*k+1]) + 10'(x[3*k+2]);                                                                          // 3
          y5 <= x[15];
          z <= 13'(y[0]) + 13'(y[1]) + 13'(y[2]) + 13'(y[3]) + 13'(y[4]) + 13'(y5);                                                                                // 4
          cor[r] <= z + 13'($signed({1'b0, nn3[Q][r][s]}));                                                                                                        // 5
        end
      end
      logic signed [12:0] b0, b1;                                       // sums of the activations of both 16-column halves
      nc_dly #(.W(26), .N(5)) u_bs (.clk, .d(in_bs[t][26*s +: 26]), .q({b1, b0}));
      logic signed [14:0] u0, u1, v0, v1;
      logic signed [20:0] A, C, B0, B1, ia, ib, ra, rb; logic signed [13:0] bq6, bq7; logic signed [13:0] bq;
      logic signed [8:0] lsa, lsb; logic [5:0] lma, lmb;
      wire logic signed [13:0] bs = 14'(b0) + 14'(b1);
      always_ff @(posedge clk) begin
        u0 <= 15'(t0[0]) + 15'(t0[1]); u1 <= 15'(t0[2]) + 15'(t0[3]);                                                                    // 5
        v0 <= 15'(t1[0]) + 15'(t1[1]); v1 <= 15'(t1[2]) + 15'(t1[3]);
        A   <= 21'(u0) + (q6_5 ? 21'(v0) <<< 4 : 21'(u1));                                                                                // 6
        C   <= q6_5 ? 21'(u1) + (21'(v1) <<< 4) : 21'(v0) + 21'(v1);
        B0  <= m3_5 ? (21'(bs) <<< 1) + 21'(cor[0]) : q6_5 ? 21'(b0) <<< 3 : 21'(bs) <<< 3;
        B1  <= m3_5 ? (21'(bs) <<< 1) + 21'(cor[1]) : q6_5 ? 21'(b1) <<< 3 : 21'(bs) <<< 3;
        bq6 <= bs;
        ia  <= (m3_6 ? A <<< 2 : A) + B0 + (sum_6 ? C <<< 4 : 21'sd0);                                                                    // 7
        ib  <= (m3_6 ? C <<< 2 : C) + B1;
        bq7 <= bq6;
        ra  <= ia; rb <= sum_7 ? ia : ib; bq <= bq7;                                                                                      // 8
        lsa <= ls7[9*s +: 9]; lsb <= ls7[36 + 9*s +: 9]; lma <= ls7[72 + 6*s +: 6]; lmb <= ls7[96 + 6*s +: 6];
        pa[s] <= 30'(ra * lsa);                                                                                                           // 9
        pb[s] <= 30'(rb * lsb);
        qa[s] <= 19'(bq * $signed({1'b0, lma}));
        qb[s] <= 19'(bq * $signed({1'b0, lmb}));
      end
    end
    logic signed [31:0] Sa, Sb; logic signed [21:0] Qa, Qb;
    always_ff @(posedge clk) begin
      Sa <= 32'(pa[0]) + 32'(pa[1]) + 32'(pa[2]) + 32'(pa[3]);                                                                            // 10
      Sb <= 32'(pb[0]) + 32'(pb[1]) + 32'(pb[2]) + 32'(pb[3]);
      Qa <= 22'(qa[0]) + 22'(qa[1]) + 22'(qa[2]) + 22'(qa[3]);
      Qb <= 22'(qb[0]) + 22'(qb[1]) + 22'(qb[2]) + 22'(qb[3]);
      n1a[t] <= 40'(Sa) + (!wd_10 ? 40'sd0 : q6_10 ? 40'(Sb) : 40'(Sb) <<< 8);                                                            // 11
      n1b[t] <= Sb; n2a[t] <= Qa; n2b[t] <= Qb;
    end
  end

  // ---- both halves of the block: from two cycles, or (x2) from the lanes p and p + 4 -------------------------------------------------------------
  logic v11, h11, x11, m11, wd11; logic v12, x12, m12;
  nc_dly #(.W(5), .N(11)) u_c11 (.clk, .d({in_v & rst_n, in_h, in_x2, i_m3, i_wide}), .q({v11, h11, x11, m11, wd11}));
  wire logic full11 = v11 && (x11 || h11);
  logic [31:0] dw0, dw1;                                                  // {db, da} of the lanes 0 .. 3 and 4 .. 7
  nc_dly #(.W(64), .N(11)) u_d (.clk, .d({in_w[1].db, in_w[1].da, in_w[0].db, in_w[0].da}), .q({dw1, dw0}));
  logic [31:0] ds;                                                        // of half 0
  logic [15:0] dqa, dqb, dma, dmb;
  wire logic [31:0] e0 = x11 ? dw0 : ds, e1 = dw1;                        // half 0, half 1 (normal: both groups of lanes have the same)
  logic signed [39:0] h1a [TOK], i1a [TOK]; logic signed [31:0] h1b [TOK]; logic signed [39:0] i1b [TOK];
  logic signed [21:0] h2a [TOK], h2b [TOK]; logic signed [22:0] i2a [TOK], i2b [TOK];
  always_ff @(posedge clk) begin
    v12 <= full11 & rst_n; x12 <= x11;
    if (v11 && !x11 && !h11) ds <= dw0;
    if (full11) begin                                                     // stays for the second row, one cycle later
      m12 <= m11;
      dqa <= e0[15:0]; dqb <= m11 ? e1[15:0] : e0[31:16];
      dma <= (m11 || wd11) ? 16'd0 : e1[15:0]; dmb <= m11 ? 16'd0 : e1[31:16];
    end
    for (int t = 0; t < TOK; t++) begin
      if (v11 && !x11 && !h11) begin h1a[t] <= n1a[t]; h1b[t] <= n1b[t]; h2a[t] <= n2a[t]; h2b[t] <= n2b[t]; end
      if (full11) begin
        i1a[t] <= n1a[t] + (x11 ? n1a[t ^ 4] : h1a[t]); i1b[t] <= 40'(n1b[t]) + 40'(x11 ? n1b[t ^ 4] : h1b[t]);
        i2a[t] <= 23'(n2a[t]) + 23'(x11 ? n2a[t ^ 4] : h2a[t]); i2b[t] <= 23'(n2b[t]) + 23'(x11 ? n2b[t ^ 4] : h2b[t]);
      end
    end
  end

  // ---- FP part: normal: row a when the block is complete, row b one cycle later. x2: row a in the lanes 0 .. 3, row b in 4 .. 7 ---------------------
  logic c_first, c_last, c_wide, c_end; logic [1:0] c_pair; logic [RW-1:0] c_row; logic [2:0] c_jid;                  // 12
  nc_dly #(.W(9 + RW), .N(12)) u_c (.clk, .d({in_first, in_last, i_wide, in_end, in_pair, in_row, in_jid}), .q({c_first, c_last, c_wide, c_end, c_pair, c_row, c_jid}));
  logic v13b, b_first, b_last, b_end; logic [1:0] b_pair; logic [RW-1:0] b_row; logic [2:0] b_jid;
  always_ff @(posedge clk) begin
    v13b <= v12 & ~c_wide & ~x12;
    b_first <= c_first; b_last <= c_last; b_end <= c_end; b_pair <= c_pair; b_row <= c_row; b_jid <= c_jid;
  end
  wire logic          fv = v12 | v13b;
  wire logic          ff = v12 ? c_first : b_first;
  wire logic          fl = v12 ? c_last : b_last;
  wire logic          fe = v12 ? (c_end && (c_wide || x12)) : b_end;
  wire logic          ft = v12 && x12 && !c_wide;                          // two rows at once
  wire logic [2:0]    fsa = v12 ? (c_wide ? {1'b0, c_pair} : {c_pair, 1'b0}) : {b_pair, 1'b1};    // row within the group
  wire logic [2:0]    fsb = ft ? {c_pair, 1'b1} : fsa;
  wire logic [RW-1:0] fr = v12 ? c_row : b_row + RW'(1);
  wire logic [2:0]    fj = v12 ? c_jid : b_jid;
  function automatic logic [31:0] halve(input logic [31:0] x, input logic h); return {x[31], (h && x[30:23] != 0) ? x[30:23] - 8'd1 : x[30:23], x[22:0]}; endfunction
  wire logic [31:0] fda = halve(half2fp(dqa), m12), fdb = halve(half2fp(dqb), m12), fma = half2fp(dma), fmb = half2fp(dmb);

  localparam int L_T = 1 + FP_MUL + FP_MUL + FP_MAD;       // operand register, scale product, x, y
  nc_dly #(.W(1), .N(L_T - 4)) u_rv (.clk, .d(fv & ff & rst_n), .q(rq_v));
  nc_dly #(.W(3 + RW), .N(L_T - 4)) u_rr (.clk, .d({fj, fr}), .q({rq_jid, rq_row}));
  logic tv, tf, tl; logic [2:0] tsa, tsb; logic wv, wl; logic [2:0] wsa, wsb;
  nc_dly #(.W(9), .N(L_T)) u_tc (.clk, .d({fv & rst_n, ff, fl, fsa, fsb}), .q({tv, tf, tl, tsa, tsb}));
  nc_dly #(.W(8), .N(FP_ADD)) u_wc (.clk, .d({tv & rst_n, tl, tsa, tsb}), .q({wv, wl, wsa, wsb}));
  nc_dly #(.W(5 + RW), .N(L_T + FP_ADD)) u_oc (.clk, .d({fe, ft, fj, fr}), .q({out_end, out_two, out_jid, out_row}));
  assign out_v = wv & wl;
  for (genvar t = 0; t < TOK; t++) begin : g_f
    logic [31:0] da12;
    nc_dly #(.W(32), .N(12)) u_da (.clk, .d(in_da[t]), .q(da12));            // the same in both halves
    logic [31:0] da_h, da_r, dr, dmr;
    logic signed [39:0] i1r; logic signed [22:0] i2r;
    wire logic a = v12 && !(x12 && t >= 4);                                    // this lane takes row a now
    localparam int S = t & 3;
    always_ff @(posedge clk) begin
      if (v12) da_h <= da12;
      da_r <= v12 ? da12 : da_h;
      dr <= a ? fda : fdb; dmr <= a ? fma : fmb;
      i1r <= a ? i1a[t] : (v12 && t >= 4) ? i1b[S] : i1b[t];
      i2r <= a ? i2a[t] : (v12 && t >= 4) ? i2b[S] : i2b[t];
    end
    logic [31:0] dd, dmd, i1f, i2f, i2q, dmq, x, y, z;
    nc_fp_mul u_dd (.clk, .a(dr), .b(da_r), .r(dd));
    nc_fp_mul u_dm (.clk, .a(dmr), .b(da_r), .r(dmd));
    nc_dly #(.W(32), .N(FP_CNV)) u_i1 (.clk, .d(int2fpe(42'(i1r), 11'sd0)), .q(i1f));                  // FP_CNV = FP_MUL
    nc_int2fp #(.W(23)) u_i2 (.clk, .a(i2r), .r(i2f));
    nc_fp_mul u_x (.clk, .a(i1f), .b(dd), .r(x));
    nc_dly #(.W(64), .N(FP_MUL)) u_q (.clk, .d({i2f, dmd}), .q({i2q, dmq}));
    nc_fp_mad #(.NEG(1'b1)) u_y (.clk, .a(i2q), .b(dmq), .c(x), .r(y));
    logic [31:0] acc [GROUP];
    wire logic [2:0] ts = t < 4 ? tsa : tsb, ws = t < 4 ? wsa : wsb;
    nc_fp_add u_acc (.clk, .a(tf ? old[t] : acc[ts]), .b(y), .r(z));
    always_ff @(posedge clk) if (wv) acc[ws] <= z;
    assign out_y[t] = z;
  end
`ifndef SYNTHESIS
  initial if (FP_CNV != FP_MUL || FP_ADD + 1 > 4) $fatal(1, "nc_mvu_ch: latencies do not fit");
`endif
endmodule
`default_nettype wire
