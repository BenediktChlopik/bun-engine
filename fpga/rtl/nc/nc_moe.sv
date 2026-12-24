// TritFabric new core (NC) - the experts of one layer: x -> router -> top 8 -> gate, up -> SwiGLU -> 8 bit -> down -> weighted sum, for up to 8 tokens.
//
//   nc_moe       program of the layer: job list, addresses, start conditions
//   nc_router    8 largest of 256 logits per token, softmax over them, list of the distinct experts
//   nc_hpath     takes gate and up results from the matrix unit, h = silu(g) * u
//   nc_hquant    h -> activation lines (8 bit, one scale per 256 values, times the router's weight)
//
// The matrix unit works through one long chain of matrices: router, shared expert, gate + up of every selected expert (channel 0: gate rows, channel 1:
// up rows), then down of the shared and of every selected expert. Every matrix is requested from DDR4 as soon as its address is known, and a down matrix starts as
// soon as ITS activations are ready. So DDR4 never waits, except once for the router's decision. The sum over the experts is made by the
// accumulators of the matrix unit (job.old), with the router's weight already in the scale of the activations.
`default_nettype none
package nc_moe_pkg;
  import nc_pkg::*;
  typedef struct packed {                                       // one matrix type of the layer
    logic [2:0]  fmt;
    logic [5:0]  n_blk;
    logic [12:0] n_grp;                                         // per channel
    logic [24:0] a1, a0;                                        // address per channel (of expert 0)
    logic [15:0] words;                                         // per matrix and channel
  } mat_t;
  typedef struct packed {
    mat_t        router, sh_gu, sh_dn, ex_gu, ex_dn;
    logic [7:0]  tokens;                                        // active tokens
    logic        has_sh, has_router;                            // shared expert; router (0: the list comes from outside)
    logic [9:0]  h_rows, h_off;                                 // rows of h that this board computes: h_off .. h_off + h_rows - 1
    logic [7:0]  x_line, h_line;                                // first activation line of x and of the h vectors (9 x 4 lines per token)
  } moe_cfg_t;
  typedef struct packed { logic [7:0][3:0] k; logic [7:0] mask, id; } ent_t;       // expert id, tokens that chose it, as their k-th
  localparam logic [1:0] T_GU = 2'd0, T_RT = 2'd1, T_DN = 2'd2;                     // kind of job in tag[9:8]
endpackage

// first word falls through, block RAM
module nc_fifo #(parameter int W = 32, parameter int D = 512) (
  input wire logic clk, rst_n, push, input wire logic [W-1:0] din, input wire logic pop, output logic [W-1:0] dout, output logic v, output logic [$clog2(D):0] cnt
);
  localparam int A = $clog2(D);
  logic [W-1:0] mem [D]; logic [A:0] wp, rp;
  wire logic rd = (wp != rp) && (!v || pop);
  assign cnt = (wp - rp) + (A+1)'(v);
  always_ff @(posedge clk) begin
    if (push) begin mem[wp[A-1:0]] <= din; wp <= wp + 1'b1; end
    if (rd) begin dout <= mem[rp[A-1:0]]; rp <= rp + 1'b1; v <= 1'b1; end
    else if (pop) v <= 1'b0;
    if (!rst_n) begin wp <= '0; rp <= '0; v <= 1'b0; end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n && push && (wp - rp) == (A+1)'(D)) $error("%m: overflow");
`endif
endmodule

// ---- gate and up rows -> h --------------------------------------------------------------------------------------------------------------------------
module nc_hpath import nc_pkg::*, nc_moe_pkg::*; (
  input  wire logic            clk, rst_n,
  input  wire logic            st_v, st_two, input wire logic [15:0] st_row, input wire logic [7:0] st_en, input wire logic [7:0][2:0] st_tok, input wire logic [9:0] st_tag,
  input  wire logic [31:0]     st_y [2][TOK],
  output logic                 stall,
  input  wire logic [9:0]      h_rows, h_off,
  output logic [6:0]           k_idx, input wire logic [7:0][3:0] k_ent,           // place of the expert in the tokens' lists; combinational
  input  wire logic            busy [TOK][2],                                       // block still being quantized
  output logic                 set_busy, output logic [2:0] sb_tok, output logic sb_blk,
  output logic                 h_v, h_end, h_last, output logic [2:0] h_tok, output logic [3:0] h_k, output logic [8:0] h_i, output logic [31:0] h_d,
  output logic                 l_v, input wire logic l_r, output logic [2:0] l_tok, output logic [8:0] l_id, output logic [31:0] l_d      // logits for the router
);
  typedef struct packed { logic [1:0] kind; logic [6:0] idx; logic two; logic [9:0] row; logic [7:0] en; logic [7:0][2:0] tok; logic [7:0][31:0] g, u; } en_t;
  en_t e, d; logic ev, pop; logic [9:0] cnt;
  always_comb begin
    d.kind = st_tag[9:8]; d.idx = st_tag[6:0]; d.two = st_two; d.row = st_row[9:0]; d.en = st_en; d.tok = st_tok;
    for (int l = 0; l < 8; l++) begin d.g[l] = st_y[0][l]; d.u[l] = st_y[1][l]; end
  end
  nc_fifo #(.W($bits(en_t)), .D(512)) u_f (.clk, .rst_n, .push(st_v && st_en != 0), .din(d), .pop, .dout(e), .v(ev), .cnt);
  always_ff @(posedge clk) stall <= cnt > 10'd400;                                  // the pipeline of the matrix unit holds fewer than 100
  // one lane per cycle (router: two values per lane, one after the other)
  logic [7:0] done_l; logic half; logic [2:0] l; logic any, more;
  wire logic [7:0] left = e.en & ~done_l;
  always_comb begin
    l = '0; for (int i = 7; i >= 0; i--) if (left[i]) l = 3'(i);
    any = ev && (left != 0);
    more = |(left & ~(8'd1 << l));
  end
  wire logic is_rt = (e.kind == T_RT);
  wire logic [9:0] row = e.row + 10'(e.two && l[2]);
  wire logic [9:0] i = row + h_off;
  wire logic [2:0] tok = e.tok[l];
  wire logic go = any && (is_rt ? l_r : !busy[tok][i[8]]);
  wire logic lane_done = go && (!is_rt || half);
  assign pop = lane_done && !more;
  assign l_v = any && is_rt; assign l_tok = tok; assign l_d = half ? e.u[l] : e.g[l]; assign l_id = !row[7] ? {1'b0, half, row[6:0]} : (row[6:0] == 0 && !half) ? 9'd256 : 9'd257;   // 256: gate of the shared expert, 257: padding
  assign k_idx = e.idx;
  wire logic last = (row == h_rows - 10'd1);
  wire logic blk_end = last || (i[7:0] == 8'hFF);
  assign set_busy = go && !is_rt && blk_end; assign sb_tok = tok; assign sb_blk = i[8];
  always_ff @(posedge clk) begin
    if (go && is_rt) half <= ~half;
    if (pop) done_l <= '0; else if (lane_done) done_l <= done_l | (8'd1 << l);
    if (!rst_n) begin done_l <= '0; half <= 1'b0; end
  end
  // silu(g) * u
  localparam int L = nc_func_pkg::LAT;
  logic [31:0] g1, u1, s, u2; logic v1; logic [17:0] c1;
  always_ff @(posedge clk) begin g1 <= e.g[l]; u1 <= e.u[l]; v1 <= go && !is_rt && rst_n; c1 <= {blk_end, last, tok, k_ent[tok], i[8:0]}; end
  nc_func #(.FULL(1'b0)) u_s (.clk, .f(2'd0), .a(g1), .b(g1), .r(s));
  nc_dly #(.W(32), .N(L)) u_u (.clk, .d(u1), .q(u2));
  nc_fp_mul u_m (.clk, .a(s), .b(u2), .r(h_d));
  nc_dly #(.W(1), .N(L + FP_MUL)) u_v (.clk, .d(v1 & rst_n), .q(h_v));
  nc_dly #(.W(18), .N(L + FP_MUL)) u_c (.clk, .d(c1), .q({h_end, h_last, h_tok, h_k, h_i}));
endmodule

// ---- h -> activation lines ----------------------------------------------------------------------------------------------------------------------------
module nc_hquant import nc_pkg::*; (
  input  wire logic            clk, rst_n,
  input  wire logic            h_v, h_end, h_last, input wire logic [2:0] h_tok, input wire logic [3:0] h_k, input wire logic [8:0] h_i, input wire logic [31:0] h_d,
  input  wire logic            set_busy, input wire logic [2:0] sb_tok, input wire logic sb_blk, output logic busy [TOK][2],
  input  wire logic [9:0]      h_rows, h_off, input wire logic [7:0] h_line,
  output logic [2:0]           p_tok, output logic [3:0] p_k, input wire logic [31:0] p_d,      // router weight, combinational
  output logic                 aw_v, output logic [2:0] aw_tok, output logic [7:0] aw_line, output logic [1183:0] aw_data,
  output logic                 fin                                                              // one block is in the activation memory
);
  localparam logic [31:0] C127 = 32'h42FE0000, R127 = 32'h3C010204;
  logic [31:0] buf_m [4096]; logic [30:0] mx [TOK][2]; logic fresh [TOK][2];
  always_ff @(posedge clk) begin
    if (h_v) begin
      buf_m[{h_tok, h_i}] <= h_d;
      mx[h_tok][h_i[8]] <= (fresh[h_tok][h_i[8]] || h_d[30:0] > mx[h_tok][h_i[8]]) ? h_d[30:0] : mx[h_tok][h_i[8]];
      fresh[h_tok][h_i[8]] <= h_end;                                               // the next value belongs to the next vector
    end
    if (!rst_n) for (int t = 0; t < TOK; t++) for (int b = 0; b < 2; b++) fresh[t][b] <= 1'b1;
  end
  // queue of complete blocks; `zero`: the other block of the vector has no rows on this board
  wire logic one = (h_off[8] == ((h_off + h_rows - 10'd1) >> 8 & 10'd1));           // all rows in one block
  logic [8:0] rq, rqd; logic rqv, rqp; logic [6:0] rqc;
  logic h_e1; logic [8:0] h_r1;
  always_ff @(posedge clk) begin h_e1 <= h_v && h_end && rst_n; h_r1 <= {one, h_tok, h_k, h_i[8]}; end       // mx is up to date one cycle later
  nc_fifo #(.W(9), .D(64)) u_q (.clk, .rst_n, .push(h_e1), .din(h_r1), .pop(rqp), .dout(rq), .v(rqv), .cnt(rqc));
  wire logic q_z = rq[8]; wire logic [2:0] q_t = rq[7:5]; wire logic [3:0] q_k = rq[4:1]; wire logic q_b = rq[0];
  assign p_tok = q_t; assign p_k = q_k;
  // scale: 127 / max = 127 (1 / sqrt(max))^2, d = max / 127 * p. One block at a time, while the block before it is read
  localparam int LS = nc_func_pkg::LAT + 2 * FP_MUL;
  logic [31:0] a, p, rs, ri, is, d0, d1, ad; logic sv, sq, z, zq; logic pend, rdy; logic [8:0] pr; logic [31:0] is_r, d_r; logic take;
  assign rqp = rqv && !pend && !rdy;
  always_ff @(posedge clk) begin
    a <= {1'b0, mx[q_t][q_b]}; p <= p_d; z <= mx[q_t][q_b][30:23] == 0; sv <= rqp & rst_n;
    if (rqp) begin pend <= 1'b1; pr <= rq; end
    if (sq) begin pend <= 1'b0; rdy <= 1'b1; is_r <= zq ? 32'd0 : is; d_r <= zq ? 32'd0 : d1; end
    if (take) rdy <= 1'b0;
    if (!rst_n) begin pend <= 1'b0; rdy <= 1'b0; end
  end
  nc_func u_f (.clk, .f(2'd3), .a, .b(32'h3F800000), .r(rs));
  nc_fp_mul u_sq (.clk, .a(rs), .b(rs), .r(ri));
  nc_fp_mul u_is (.clk, .a(ri), .b(C127), .r(is));
  nc_dly #(.W(32), .N(LS - 2 * FP_MUL)) u_a (.clk, .d(a), .q(ad));
  nc_fp_mul u_d0 (.clk, .a(ad), .b(R127), .r(d0));
  logic [31:0] pd; nc_dly #(.W(32), .N(LS - FP_MUL)) u_p (.clk, .d(p), .q(pd));
  nc_fp_mul u_d1 (.clk, .a(d0), .b(pd), .r(d1));
  nc_dly #(.W(1), .N(LS)) u_v (.clk, .d(sv & rst_n), .q(sq));
  nc_dly #(.W(1), .N(LS)) u_z (.clk, .d(z), .q(zq));
  // read the block, one value per cycle
  logic run; logic [7:0] j; logic [8:0] cr; logic [31:0] cis, cd; logic r1, r2, r5, r6; logic [31:0] q0, q1, pq; logic in1, in2;
  assign take = rdy && (!run || j == 8'd255);
  wire logic [8:0] ji = {cr[0], j};
  always_ff @(posedge clk) begin
    if (run) j <= j + 8'd1;
    if (take) begin run <= 1'b1; j <= '0; cr <= pr; cis <= is_r; cd <= d_r; end else if (j == 8'd255) run <= 1'b0;
    q0 <= buf_m[{cr[7:5], ji}]; in1 <= (10'(ji) >= h_off) && (10'(ji) < h_off + h_rows); r1 <= run & rst_n;
    q1 <= q0; in2 <= in1; r2 <= r1 & rst_n;
    if (!rst_n) begin run <= 1'b0; j <= '0; end
  end
  logic [31:0] is2; nc_dly #(.W(32), .N(2)) u_is2 (.clk, .d(cis), .q(is2));
  nc_fp_mul u_m (.clk, .a(in2 ? q1 : 32'd0), .b(is2), .r(pq));
  nc_dly #(.W(1), .N(FP_MUL)) u_r5 (.clk, .d(r2 & rst_n), .q(r5));
  logic signed [7:0] v6; logic [7:0] j6; logic [8:0] c6; logic [31:0] d6;
  always_ff @(posedge clk) begin v6 <= fp2i8(pq); r6 <= r5 & rst_n; end
  nc_dly #(.W(49), .N(3 + FP_MUL)) u_j (.clk, .d({j, cr, cd}), .q({j6, c6, d6}));
  // line
  logic [1015:0] ln; logic signed [15:0] s16; logic [6:0][15:0] sums;
  wire logic signed [15:0] s_now = ((j6[3:0] == 0) ? 16'sd0 : s16) + 16'(v6);
  always_ff @(posedge clk) begin
    aw_v <= 1'b0; fin <= 1'b0;
    if (r6) begin
      ln <= {v6, ln[1015:8]};
      s16 <= s_now;
      if (j6[3:0] == 4'd15) sums <= {s_now, sums[6:1]};
      if (j6[6:0] == 7'd127) begin
        aw_v <= 1'b1; aw_tok <= c6[7:5]; aw_line <= h_line + {2'b00, c6[4:1], c6[0], j6[7]}; aw_data <= {s_now, sums, d6, v6, ln};
        fin <= j6[7];
      end
      // the empty block of the vector
      if (c6[8] && (j6 == 8'd40 || j6 == 8'd50)) begin aw_v <= 1'b1; aw_tok <= c6[7:5]; aw_line <= h_line + {2'b00, c6[4:1], ~c6[0], j6[1]}; aw_data <= '0; end
    end
    if (!rst_n) begin aw_v <= 1'b0; fin <= 1'b0; end
  end
  // a block may be overwritten when its last value has been read
  always_ff @(posedge clk) begin
    if (run && j == 8'd255) busy[cr[7:5]][cr[0]] <= 1'b0;
    if (set_busy) busy[sb_tok][sb_blk] <= 1'b1;
    if (!rst_n) for (int t = 0; t < TOK; t++) for (int b = 0; b < 2; b++) busy[t][b] <= 1'b0;
  end
endmodule

// ---- router --------------------------------------------------------------------------------------------------------------------------------------------
module nc_router import nc_pkg::*, nc_moe_pkg::*; (
  input  wire logic            clk, rst_n, start,
  input  wire logic [7:0]      tokens,
  input  wire logic            l_v, output logic l_r, input wire logic [2:0] l_tok, input wire logic [8:0] l_id, input wire logic [31:0] l_d,
  input  wire logic            l_end,                                                // the last logit has been taken
  output logic                 p_we, output logic [2:0] p_tok, output logic [3:0] p_k, output logic [31:0] p_d,
  output logic                 e_we, output logic [5:0] e_idx, output ent_t e_d,     // entries of the list, several writes per entry, the last one counts
  output logic                 done, output logic [6:0] n
);
  typedef struct packed { logic [31:0] v; logic [7:0] id; } it_t;
  it_t top [TOK][8]; logic [3:0] nt [TOK]; logic [31:0] sg [TOK];
  function automatic logic signed [31:0] ord(input logic [31:0] x); return $signed(x[31] ? {1'b1, ~x[30:0]} : x); endfunction
  // insertion into the sorted list: compare, then shift. A token may come back after 2 cycles
  logic av; logic [2:0] at; it_t ai; logic [7:0] lt;
  assign l_r = !(av && at == l_tok);
  always_ff @(posedge clk) begin
    av <= l_v && l_r && !l_id[8] && rst_n; at <= l_tok; ai <= '{v: l_d, id: l_id[7:0]};
    if (l_v && l_r && l_id == 9'd256) sg[l_tok] <= l_d;                               // gate of the shared expert
    for (int i = 0; i < 8; i++) lt[i] <= (4'(i) >= nt[l_tok]) || (ord(l_d) > ord(top[l_tok][i].v));
    if (av) begin
      for (int i = 0; i < 8; i++) if (lt[i]) top[at][i] <= (i == 0 || !lt[i-1]) ? ai : top[at][i-1];
      if (nt[at] != 4'd8) nt[at] <= nt[at] + 4'd1;
    end
    if (start || !rst_n) for (int t = 0; t < TOK; t++) nt[t] <= '0;
  end
  // p_k = exp(l_k - l_0) / sum. 72 slots {k, t}: k = 8 is the shared expert (sigmoid). First pass: exp and sum; second pass: times 1 / sum
  logic r1; logic [6:0] c1; logic e1, e2;
  logic a1v; logic [6:0] a1c; logic [31:0] a1x, a1y, df, sg3, fo; logic f_v; logic [6:0] f_c; logic d_v; logic [6:0] d_c;
  localparam int LF = nc_func_pkg::LAT;
  always_ff @(posedge clk) begin
    e1 <= l_end & rst_n; e2 <= e1 & rst_n;                                             // the last insertion is through
    if (e2) begin r1 <= 1'b1; c1 <= '0; end else if (r1) begin c1 <= c1 + 7'd1; if (c1 == 7'd71) r1 <= 1'b0; end
    a1v <= r1 & rst_n; a1c <= c1;
    a1x <= c1[6] ? sg[c1[2:0]] : top[c1[2:0]][c1[5:3]].v; a1y <= c1[6] ? 32'd0 : {~top[c1[2:0]][0].v[31], top[c1[2:0]][0].v[30:0]};
    if (!rst_n) r1 <= 1'b0;
  end
  nc_fp_add u_df (.clk, .a(a1x), .b(a1y), .r(df));
  nc_dly #(.W(1), .N(FP_ADD)) u_dv (.clk, .d(a1v & rst_n), .q(d_v)); nc_dly #(.W(7), .N(FP_ADD)) u_dc (.clk, .d(a1c), .q(d_c));
  // the function unit: exp / sigmoid in the first pass, 1 / sqrt(sum) between the passes
  logic [31:0] ex [64], acc [TOK], sum; logic iv; logic [2:0] it; logic i_v; logic [6:0] i_c; logic is_i; logic [31:0] fa;
  assign fa = iv ? acc[it] : df;
  nc_func u_f (.clk, .f(iv ? 2'd3 : d_c[6] ? 2'd0 : 2'd2), .a(fa), .b(32'h3F800000), .r(fo));
  nc_dly #(.W(1), .N(LF)) u_fv (.clk, .d((d_v | iv) & rst_n), .q(f_v)); nc_dly #(.W(8), .N(LF)) u_fc (.clk, .d(iv ? {1'b1, 4'd0, it} : {1'b0, d_c}), .q({is_i, f_c}));
  nc_fp_add u_s (.clk, .a(f_c[5:3] == 0 ? 32'd0 : acc[f_c[2:0]]), .b(fo), .r(sum));
  logic s_v; logic [2:0] s_t; logic s_l;
  nc_dly #(.W(1), .N(FP_ADD)) u_sv (.clk, .d(f_v && !is_i && !f_c[6] && rst_n), .q(s_v)); nc_dly #(.W(4), .N(FP_ADD)) u_st (.clk, .d({f_c[5:0] == 6'd63, f_c[2:0]}), .q({s_l, s_t}));
  logic [31:0] inv [TOK], isq; logic q_v; logic [2:0] q_t; logic r2; logic [5:0] c2;
  nc_fp_mul u_iq (.clk, .a(fo), .b(fo), .r(isq));
  nc_dly #(.W(1), .N(FP_MUL)) u_qv (.clk, .d(f_v && is_i && rst_n), .q(q_v)); nc_dly #(.W(3), .N(FP_MUL)) u_qt (.clk, .d(f_c[2:0]), .q(q_t));
  logic [31:0] m1, m2, mr; logic m_v, w_v; logic [5:0] m_c, w_c; logic go_i;
  always_ff @(posedge clk) begin
    if (f_v && !is_i && !f_c[6]) ex[f_c[5:0]] <= fo;
    if (s_v) acc[s_t] <= sum;
    go_i <= s_v && s_l && rst_n;
    if (go_i) begin iv <= 1'b1; it <= '0; end else if (iv) begin it <= it + 3'd1; if (it == 3'd7) iv <= 1'b0; end
    if (q_v) inv[q_t] <= isq;
    if (q_v && q_t == 3'd7) begin r2 <= 1'b1; c2 <= '0; end else if (r2) begin c2 <= c2 + 6'd1; if (c2 == 6'd63) r2 <= 1'b0; end
    m_v <= r2 & rst_n; m_c <= c2; m1 <= ex[c2]; m2 <= inv[c2[2:0]];
    if (!rst_n) begin iv <= 1'b0; r2 <= 1'b0; go_i <= 1'b0; end
  end
  nc_fp_mul u_m (.clk, .a(m1), .b(m2), .r(mr));
  nc_dly #(.W(1), .N(FP_MUL)) u_wv (.clk, .d(m_v & rst_n), .q(w_v)); nc_dly #(.W(6), .N(FP_MUL)) u_wc (.clk, .d(m_c), .q(w_c));
  always_ff @(posedge clk) begin                                                       // the sigmoid leaves the function unit long before the second pass
    p_we <= (w_v || (f_v && !is_i && f_c[6])) && rst_n;
    p_tok <= w_v ? w_c[2:0] : f_c[2:0]; p_k <= w_v ? {1'b0, w_c[5:3]} : 4'd8; p_d <= w_v ? mr : fo;
  end
  // list of the distinct experts, in the order in which the tokens name them
  logic [255:0] seen; logic [5:0] place [256]; ent_t lst [64]; logic r3; logic [5:0] c3; logic r3_d;
  wire logic [2:0] t3 = c3[5:3]; wire logic [2:0] k3 = c3[2:0]; wire logic [7:0] id3 = top[t3][k3].id;
  wire logic [5:0] ix = seen[id3] ? place[id3] : n[5:0];
  always_ff @(posedge clk) begin
    e_we <= 1'b0; done <= 1'b0; r3_d <= r3;
    if (start) begin seen <= '0; n <= '0; end
    if (e2) begin r3 <= 1'b1; c3 <= '0; end
    else if (r3) begin
      ent_t x;
      c3 <= c3 + 6'd1; if (c3 == 6'd63) r3 <= 1'b0;
      if (tokens[t3]) begin
        x = seen[id3] ? lst[ix] : '0;
        x.id = id3; x.mask[t3] = 1'b1; x.k[t3] = {1'b0, k3};
        lst[ix] <= x; e_we <= 1'b1; e_idx <= ix; e_d <= x;
        if (!seen[id3]) begin seen[id3] <= 1'b1; place[id3] <= n[5:0]; n <= n + 7'd1; end
      end
    end
    done <= r3_d && !r3 && rst_n;
    if (!rst_n) r3 <= 1'b0;
  end
endmodule

// ---- the layer ---------------------------------------------------------------------------------------------------------------------------------------------
module nc_moe import nc_pkg::*, nc_moe_pkg::*; #(parameter int RING_WORDS = 2048, parameter int MAX_OUTSTANDING = 64) (
  input  wire logic            clk, rst_n,
  input  wire logic            start, input wire moe_cfg_t cfg, output logic busy, done,
  output logic [6:0]           n_ex,                                                   // distinct experts of the layer
  // activation lines of x (and anything else) while the unit is idle
  input  wire logic            xw_v, input wire logic [2:0] xw_tok, input wire logic [7:0] xw_line, input wire logic [1183:0] xw_data,
  // list and weights from outside (cfg.has_router = 0)
  input  wire logic            le_we, input wire logic [5:0] le_idx, input wire ent_t le_d, input wire logic [6:0] le_n,
  input  wire logic            lp_we, input wire logic [2:0] lp_tok, input wire logic [3:0] lp_k, input wire logic [31:0] lp_d,
  // y: rows r .. r + 7 of a token, latency 4
  input  wire logic            or_re, or_ch, input wire logic [2:0] or_tok, input wire logic [11:0] or_row8, output logic [255:0] or_data,
  // DDR4
  input  wire logic            ch_clk [2], ch_rst_n [2], output logic [24:0] ch_addr [2], output logic ch_read [2], input wire logic ch_ready [2],
  input  wire logic [575:0]    ch_rdata [2], input wire logic ch_rvalid [2]
);
  // ---- matrix unit and its weights ----------------------------------------------------------------------------------------------------------------
  logic jv, jr, sv, sr; job_t j_in, j_q; logic [9:0] cum_in, cum_q; logic jqv, jqr; logic [4:0] jqc; logic fence; logic [24:0] seg_a [2]; logic [24:0] seg_w;
  logic [31:0] avail [2], rel [2], win_base [2]; logic win_req [2], win_valid [2]; logic [2303:0] win_data [2];
  logic st_v, st_two, st_end, stall, m_idle, jd_v; logic [15:0] st_row; logic [7:0] st_en; logic [7:0][2:0] st_tok; logic [9:0] st_tag, jd_tag; logic [31:0] st_y [2][TOK];
  logic aw_v, hw_v; logic [2:0] aw_tok, hw_tok; logic [7:0] aw_line, hw_line; logic [1183:0] aw_data, hw_data;
  nc_fifo #(.W($bits(job_t) + 10), .D(16)) u_jq (.clk, .rst_n, .push(jv), .din({cum_in, j_in}), .pop(jqv && jqr), .dout({cum_q, j_q}), .v(jqv), .cnt(jqc));
  nc_mvu u_mvu (.clk, .rst_n, .aw_v, .aw_tok, .aw_line, .aw_data, .job_v(jqv), .job_r(jqr), .job(j_q), .fence_ok(fence), .stall, .idle(m_idle), .avail, .win_req, .win_base,
                .win_valid, .win_data, .rel, .st_v, .st_two, .st_end, .st_row, .st_en, .st_tok, .st_tag, .st_y, .jd_v, .jd_tag, .or_re, .or_ch, .or_tok, .or_row8, .or_data);
  nc_stream #(.RING_WORDS(RING_WORDS), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u_str (.clk, .rst_n, .seg_v(sv), .seg_r(sr), .seg_addr(seg_a), .seg_words(seg_w), .avail, .rel, .win_req, .win_base,
                .win_valid, .win_data, .ch_clk, .ch_rst_n, .ch_addr, .ch_read, .ch_ready, .ch_rdata, .ch_rvalid);
  always_ff @(posedge clk) begin
    aw_v <= (xw_v | hw_v) & rst_n; aw_tok <= hw_v ? hw_tok : xw_tok; aw_line <= hw_v ? hw_line : xw_line; aw_data <= hw_v ? hw_data : xw_data;
  end
  // ---- list of the experts, router weights ------------------------------------------------------------------------------------------------------------
  ent_t lst [64]; logic [31:0] pm [128]; logic rt_we; logic [2:0] rp_t; logic [3:0] rp_k; logic [31:0] rp_d; logic re_we; logic [5:0] re_i; ent_t re_d; logic r_done; logic [6:0] r_n;
  logic [6:0] k_idx; logic [7:0][3:0] k_ent; logic [2:0] pq_t; logic [3:0] pq_k; logic [31:0] pq_d;
  always_ff @(posedge clk) begin
    if (re_we | le_we) lst[le_we ? le_idx : re_i] <= le_we ? le_d : re_d;
    if (rt_we | lp_we) pm[lp_we ? {lp_k, lp_tok} : {rp_k, rp_t}] <= lp_we ? lp_d : rp_d;
  end
  assign k_ent = k_idx[6] ? {8{4'd8}} : lst[k_idx[5:0]].k;                                // entry 64: the shared expert
  assign pq_d = pm[{pq_k, pq_t}];
  // ---- h -----------------------------------------------------------------------------------------------------------------------------------------------
  logic bsy [TOK][2]; logic sb, sb_b; logic [2:0] sb_t; logic h_v, h_end, h_last, l_v, l_r, l_end, fin; logic [2:0] h_tok, l_tok; logic [3:0] h_k; logic [8:0] h_i, l_id; logic [31:0] h_d, l_d;
  nc_hpath u_h (.clk, .rst_n, .st_v, .st_two, .st_row, .st_en, .st_tok, .st_tag, .st_y, .stall, .h_rows(cfg.h_rows), .h_off(cfg.h_off), .k_idx, .k_ent, .busy(bsy), .set_busy(sb), .sb_tok(sb_t), .sb_blk(sb_b),
                .h_v, .h_end, .h_last, .h_tok, .h_k, .h_i, .h_d, .l_v, .l_r, .l_tok, .l_id, .l_d);
  nc_hquant u_q (.clk, .rst_n, .h_v, .h_end, .h_last, .h_tok, .h_k, .h_i, .h_d, .set_busy(sb), .sb_tok(sb_t), .sb_blk(sb_b), .busy(bsy), .h_rows(cfg.h_rows), .h_off(cfg.h_off), .h_line(cfg.h_line),
                 .p_tok(pq_t), .p_k(pq_k), .p_d(pq_d), .aw_v(hw_v), .aw_tok(hw_tok), .aw_line(hw_line), .aw_data(hw_data), .fin);
  nc_router u_r (.clk, .rst_n, .start, .tokens(cfg.tokens), .l_v, .l_r, .l_tok, .l_id, .l_d, .l_end, .p_we(rt_we), .p_tok(rp_t), .p_k(rp_k), .p_d(rp_d), .e_we(re_we), .e_idx(re_i), .e_d(re_d),
                 .done(r_done), .n(r_n));
  // all logits taken: count them (two values per row and token; the router is a matrix with 4 rows per group: Q8_0, Q6_K)
  logic [11:0] lc, lc_all;
  always_ff @(posedge clk) begin
    if (start) lc <= '0; else if (l_v && l_r) lc <= lc + 12'd1;
    lc_all <= 12'(cfg.router.n_grp[5:0]) * 12'd8 * 12'(4'(cfg.tokens[0]) + 4'(cfg.tokens[1]) + 4'(cfg.tokens[2]) + 4'(cfg.tokens[3]) + 4'(cfg.tokens[4]) + 4'(cfg.tokens[5]) + 4'(cfg.tokens[6]) + 4'(cfg.tokens[7]));
    l_end <= busy && cfg.has_router && l_v && l_r && (lc + 12'd1 == lc_all);
  end
  // ---- program ---------------------------------------------------------------------------------------------------------------------------------------------
  typedef enum logic [3:0] {IDLE, ROUTER, SH_GU, WAIT_R, EX_GU, SH_DN, EX_DN, DRAIN} st_e;
  st_e st; logic [6:0] ei, en; logic [9:0] cum, fin_c; logic [6:0] nj, nd; logic two;
  logic [7:0] fresh;                                                                         // tokens without a result yet
  // one job: entry -> address and job (2 cycles), then into both queues
  logic p1v, p2v; ent_t p1e; logic [1:0] p1k; logic p1s; logic [6:0] p1i; mat_t p1m; logic p1l; logic [9:0] cums [128];
  function automatic logic [3:0] pop8(input logic [7:0] x); logic [3:0] n; n = '0; for (int i = 0; i < 8; i++) n = n + 4'(x[i]); return n; endfunction
  wire logic room = sr && (jqc < 5'd12) && !p1v && !p2v;                                  // issue one at a time: a job is worth hundreds of cycles
  wire logic cfl = |(p1e.mask[3:0] & p1e.mask[7:4]);                                      // two tokens of a pair want it
  always_ff @(posedge clk) begin
    done <= 1'b0; p1v <= 1'b0; p2v <= p1v & rst_n; jv <= 1'b0; sv <= 1'b0;
    if (fin) fin_c <= fin_c + 10'd1;
    if (jd_v) nd <= nd + 7'd1;
    if (p2v) nj <= nj + 7'd1;
    two <= !(cfg.h_off[8] == ((cfg.h_off + cfg.h_rows - 10'd1) >> 8 & 10'd1));               // blocks to quantize per vector: 2 or 1
    case (st)
      IDLE: if (start) begin
        busy <= 1'b1; st <= cfg.has_router ? ROUTER : cfg.has_sh ? SH_GU : EX_GU; ei <= '0; en <= le_n; cum <= '0; fin_c <= '0; nj <= '0; nd <= '0;
      end
      ROUTER: if (room) begin p1v <= 1'b1; p1k <= T_RT; p1s <= 1'b1; p1m <= cfg.router; p1e <= '{k: '0, mask: cfg.tokens, id: 8'd0}; p1i <= '0; p1l <= 1'b0; st <= cfg.has_sh ? SH_GU : WAIT_R; end
      SH_GU: if (room) begin p1v <= 1'b1; p1k <= T_GU; p1s <= 1'b1; p1m <= cfg.sh_gu; p1e <= '{k: {8{4'd8}}, mask: cfg.tokens, id: 8'd0}; p1i <= 7'd64; p1l <= 1'b0; st <= cfg.has_router ? WAIT_R : EX_GU; end
      WAIT_R: if (r_done) begin en <= r_n; st <= EX_GU; end
      EX_GU: if (room) begin
        p1v <= 1'b1; p1k <= T_GU; p1s <= 1'b0; p1m <= cfg.ex_gu; p1e <= lst[ei[5:0]]; p1i <= ei; p1l <= 1'b0;
        ei <= ei + 7'd1; if (ei == en - 7'd1) begin ei <= '0; st <= cfg.has_sh ? SH_DN : EX_DN; end
      end
      SH_DN: if (room) begin p1v <= 1'b1; p1k <= T_DN; p1s <= 1'b1; p1m <= cfg.sh_dn; p1e <= '{k: {8{4'd8}}, mask: cfg.tokens, id: 8'd0}; p1i <= 7'd64; p1l <= 1'b1; st <= EX_DN; end
      EX_DN: if (room) begin
        p1v <= 1'b1; p1k <= T_DN; p1s <= 1'b0; p1m <= cfg.ex_dn; p1e <= lst[ei[5:0]]; p1i <= ei; p1l <= !cfg.has_sh && ei == 0;
        ei <= ei + 7'd1; if (ei == en - 7'd1) st <= DRAIN;
      end
      DRAIN: if (!p1v && !p2v && nd == nj) begin st <= IDLE; busy <= 1'b0; done <= 1'b1; end
      default: st <= IDLE;
    endcase
    if (p1v) begin                                                                           // addresses and job
      logic x2; x2 = !cfl;
      seg_a[0] <= p1m.a0 + 25'(p1s ? 24'd0 : 24'(p1e.id) * 24'(p1m.words)); seg_a[1] <= p1m.a1 + 25'(p1s ? 24'd0 : 24'(p1e.id) * 24'(p1m.words)); seg_w <= 25'(p1m.words);
      j_in.fmt <= p1m.fmt; j_in.x2 <= x2; j_in.n_blk <= p1m.n_blk; j_in.n_grp <= p1m.n_grp; j_in.sel <= p1e.mask[7:4]; j_in.en <= p1e.mask;
      j_in.mem <= (p1k == T_DN); j_in.strm <= (p1k != T_DN); j_in.fence <= (p1k == T_DN); j_in.obase <= '0; j_in.tag <= {p1k, 1'b0, p1i};
      for (int t = 0; t < 8; t++) j_in.line[t] <= (p1k == T_DN) ? cfg.h_line + {2'b00, p1e.k[t], 2'b00} : cfg.x_line;
      // tokens without a result yet start from 0: the first down job does so for its tokens (all of them, if there is a shared expert)
      j_in.old <= ~fresh;
      if (p1k == T_DN) fresh <= fresh & ~p1e.mask;
      if (p1k == T_GU) begin cum <= cum + (10'(pop8(p1e.mask)) << two); cums[p1i] <= cum + (10'(pop8(p1e.mask)) << two); end
      cum_in <= cums[p1i];
    end
    if (p2v) begin jv <= 1'b1; sv <= 1'b1; end
    if (start) fresh <= 8'hFF;
    if (!rst_n) begin st <= IDLE; busy <= 1'b0; end
  end
  assign n_ex = en;
  assign fence = 10'(fin_c - cum_q) < 10'd512;                                               // its h blocks are in the activation memory
endmodule
`default_nettype wire
