// bun-engine new core (NC) - what stands before and behind the state unit nc_gdn: from the projections q, k, v to its inputs
// (nc_gdn_pre: causal convolution, SiLU, length 1 for q and k) and from its output to the output projection (nc_gdn_post: gated norm).
// The arithmetic is that of host/src/kernels/gdn_f32.cpp.
`default_nettype none

// One vector = 128 rows of q, k or v of one head, all 8 tokens per row, one row every 4 cycles (512 cycles per vector, no gap between vectors).
//   y_t = SiLU(h_t w0 + h_(t+1) w1 + h_(t+2) w2 + x_t w3)    with the three inputs before the first token in front
//   q, k: y / sqrt(sum of y^2 over the 128 rows + eps);      v: y
// Rejected tokens: `in_last` holds what this row kept in the step before (its 3 older inputs and its 8 tokens), `in_m` how many of those 8 tokens
// were accepted; the 3 inputs before the first token are picked from that. `keep` is the word to store for the next step.
module nc_gdn_pre import nc_pkg::*; (
  input  wire logic          clk,
  input  wire logic          rst_n,
  input  wire logic [31:0]   eps,
  // a row: taken when in_v and in_r
  input  wire logic          in_v,
  output logic               in_r,
  input  wire logic          in_norm,       // 1: q, k; the same for a whole vector
  input  wire logic [31:0]   in_x [TOK],
  input  wire logic [31:0]   in_w [4],
  input  wire logic [31:0]   in_last [TOK+3],
  input  wire logic [3:0]    in_m,
  output logic               keep_v,
  output logic [31:0]        keep [TOK+3],
  // to nc_gdn's load port: 8 rows of one token per beat, tokens 0 .. 7, then the next chunk
  input  wire logic          hold,          // do not start to send a vector
  output logic               o_v,
  output logic [2:0]         o_tok,
  output logic [3:0]         o_chunk,
  output logic [255:0]       o_d,
  output logic               o_end          // the last beat of a vector
);
  import nc_func_pkg::*;
  // ---- rows in, two lanes: tokens p and p + 4 in cycle p ------------------------------------------------------------------------------
  logic [31:0] h [TOK+3], w [4];
  logic [1:0] p; logic act, norm, bk; logic [6:0] row;
  logic [1:0] busy_b;                                                        // the bank holds a vector that is not being sent yet
  logic ibk; logic [6:0] irow;                                               // of the next row that comes in
  wire logic last_p = !act || p == 2'd3;
  assign in_r = last_p && !(irow == 0 && busy_b[ibk]) && rst_n;
  wire logic take = in_v && in_r;
  always_ff @(posedge clk) begin
    keep_v <= 1'b0;
    p <= p + 2'd1;
    if (last_p) act <= 1'b0;
    if (take) begin
      act <= 1'b1; p <= '0; norm <= in_norm; bk <= ibk; row <= irow; w <= in_w;
      for (int i = 0; i < 3; i++) begin h[i] <= in_last[4'(i) + in_m]; keep[i] <= in_last[4'(i) + in_m]; end
      for (int i = 0; i < TOK; i++) begin h[i+3] <= in_x[i]; keep[i+3] <= in_x[i]; end
      keep_v <= 1'b1;
      irow <= irow + 7'd1;
      if (irow == 7'd127) ibk <= ~ibk;
    end
    if (!rst_n) begin act <= 1'b0; irow <= '0; ibk <= 1'b0; keep_v <= 1'b0; end
  end

  // ---- convolution and SiLU ---------------------------------------------------------------------------------------------------------
  localparam int L_C = FP_MUL + 3 * FP_MAD, L_Y = L_C + LAT;
  logic [31:0] y [2];
  for (genvar g = 0; g < 2; g++) begin : g_l
    logic [31:0] a [4], b [4], s [4];
    always_comb for (int i = 0; i < 4; i++) begin a[i] = h[4'(i) + 4'(p) + 4'(4 * g)]; b[i] = w[i]; end
    nc_fp_mul u_0 (.clk, .a(a[0]), .b(b[0]), .r(s[0]));
    for (genvar i = 1; i < 4; i++) begin : g_t
      logic [31:0] ad, bd;
      nc_dly #(.W(64), .N(FP_MUL + (i-1) * FP_MAD)) u_d (.clk, .d({a[i], b[i]}), .q({ad, bd}));
      nc_fp_mad u_m (.clk, .a(ad), .b(bd), .c(s[i-1]), .r(s[i]));
    end
    nc_func #(.FULL(1'b0)) u_s (.clk, .f(2'd0), .a(s[3]), .b(s[3]), .r(y[g]));
  end
  logic y_v, y_n, y_b; logic [6:0] y_row; logic [1:0] y_p;
  logic [L_Y-1:0] vs;
  always_ff @(posedge clk) begin vs <= {vs[L_Y-2:0], act}; if (!rst_n) vs <= '0; end
  assign y_v = vs[L_Y-1];
  nc_dly #(.W(11), .N(L_Y)) u_t (.clk, .d({norm, bk, row, p}), .q({y_n, y_b, y_row, y_p}));

  // ---- buffer and sums of squares ------------------------------------------------------------------------------------------------------
  (* ramstyle = "M20K" *) logic [63:0] mem [1024];                          // {bank, row, p}: tokens p + 4, p
  always_ff @(posedge clk) if (y_v) mem[{y_b, y_row, y_p}] <= {y[1], y[0]};
  logic [31:0] ac [2][4], ar [2]; logic a_v, a_l, a_n, a_b; logic [1:0] a_p;
  nc_dly #(.W(5), .N(FP_MAD)) u_at (.clk, .d({y_row == 7'd127, y_n, y_b, y_p}), .q({a_l, a_n, a_b, a_p}));
  logic [FP_MAD-1:0] as;
  always_ff @(posedge clk) begin as <= {as[FP_MAD-2:0], y_v}; if (!rst_n) as <= '0; end
  assign a_v = as[FP_MAD-1];
  for (genvar g = 0; g < 2; g++) begin : g_a                                 // the same token comes back after 4 cycles or later: FP_MAD = 4
    wire logic [31:0] c = y_row == 0 ? 32'd0 : (a_v && a_p == y_p) ? ar[g] : ac[g][y_p];
    nc_fp_mad u_q (.clk, .a(y[g]), .b(y[g]), .c, .r(ar[g]));
    always_ff @(posedge clk) if (a_v) ac[g][a_p] <= ar[g];
  end

  // ---- 1 / sqrt(sum + eps), one token per cycle -------------------------------------------------------------------------------------------
  logic q_go, q_run, q_b, q_n; logic [2:0] q_t; logic [31:0] q_s, q_r;
  localparam int L_Q = 1 + FP_ADD + LAT;
  logic r_v, r_b, r_n; logic [2:0] r_t; logic [31:0] rs [2][TOK]; logic [1:0] rdy, nrm;
  logic [L_Q-2:0] qs;
  logic [31:0] q_x, sum [TOK];                                               // copied at the last row: the next vector's sums follow at once
  always_ff @(posedge clk) begin
    q_go <= a_v && a_l && a_p == 2'd3;
    if (a_v && a_l) begin q_b <= a_b; q_n <= a_n; sum[{1'b0, a_p}] <= ar[0]; sum[{1'b1, a_p}] <= ar[1]; end
    if (q_go) begin q_run <= 1'b1; q_t <= '0; end
    else if (q_run) begin q_t <= q_t + 3'd1; if (q_t == 3'd7) q_run <= 1'b0; end
    q_x <= sum[q_t];
    qs <= {qs[L_Q-3:0], q_run};
    if (!rst_n) begin q_run <= 1'b0; q_go <= 1'b0; qs <= '0; end
  end
  nc_fp_add u_e (.clk, .a(q_x), .b(eps), .r(q_s));
  nc_func u_r (.clk, .f(2'd3), .a(q_s), .b(32'h3F800000), .r(q_r));
  logic [4:0] rt; nc_dly #(.W(5), .N(L_Q)) u_rt (.clk, .d({q_b, q_n, q_t}), .q(rt));
  logic r_last;
  nc_dly #(.W(1), .N(1)) u_rv (.clk, .d(qs[L_Q-2] & rst_n), .q(r_v));
  assign {r_b, r_n, r_t} = rt;

  // ---- send: buffer x scale, gathered to 8 rows of a token -------------------------------------------------------------------------------
  logic s_run, s_b; logic [8:0] s_c;
  logic s1_v; logic s1_b; logic [8:0] s1_c; logic [63:0] s1_d; logic [31:0] s1_r [2], m_r [2]; logic m_v; logic [8:0] m_c;
  wire logic s_go = !s_run && rdy[s_b] && !hold;
  always_ff @(posedge clk) begin
    if (r_v) begin
      rs[r_b][r_t] <= r_n ? q_r : 32'h3F800000;
      if (r_t == 3'd7) rdy[r_b] <= 1'b1;
    end
    if (s_go) begin s_run <= 1'b1; s_c <= '0; rdy[s_b] <= 1'b0; end
    else if (s_run) begin s_c <= s_c + 9'd1; if (s_c == 9'd511) begin s_run <= 1'b0; s_b <= ~s_b; end end
    if (take && irow == 0) busy_b[ibk] <= 1'b1;
    if (s_go) busy_b[s_b] <= 1'b0;                                          // read ahead of the new writes, never slower
    s1_v <= s_run; s1_c <= s_c; s1_d <= mem[{s_b, s_c}];
    for (int g = 0; g < 2; g++) s1_r[g] <= rs[s_b][{1'(g), s_c[1:0]}];
    if (!rst_n) begin s_run <= 1'b0; s_b <= 1'b0; rdy <= '0; busy_b <= '0; s1_v <= 1'b0; end
  end
  for (genvar g = 0; g < 2; g++) begin : g_m
    nc_fp_mul u_m (.clk, .a(s1_d[32*g +: 32]), .b(s1_r[g]), .r(m_r[g]));
  end
  nc_dly #(.W(9), .N(FP_MUL)) u_mc (.clk, .d(s1_c), .q(m_c));
  logic [FP_MUL-1:0] ms;
  always_ff @(posedge clk) begin ms <= {ms[FP_MUL-2:0], s1_v}; if (!rst_n) ms <= '0; end
  assign m_v = ms[FP_MUL-1];
  // m_c = {row, p}; 8 rows fill one side of the small memories while the other side is sent
  (* ramstyle = "MLAB" *) logic [31:0] gm [8][2][8];
  logic e_run, e_s; logic [2:0] e_t; logic [3:0] e_c;
  always_ff @(posedge clk) begin
    if (m_v) for (int g = 0; g < 2; g++) gm[m_c[4:2]][g][{m_c[5], m_c[1:0]}] <= m_r[g];
    if (m_v && m_c[4:0] == 5'd31) begin e_run <= 1'b1; e_t <= '0; e_s <= m_c[5]; e_c <= m_c[8:5]; end
    else if (e_run) begin e_t <= e_t + 3'd1; if (e_t == 3'd7) e_run <= 1'b0; end
    o_v <= e_run & rst_n; o_tok <= e_t; o_chunk <= e_c; o_end <= e_run && e_t == 3'd7 && e_c == 4'd15;
    for (int r = 0; r < 8; r++) o_d[32*r +: 32] <= gm[r][e_t[2]][{e_s, e_t[1:0]}];
    if (!rst_n) e_run <= 1'b0;
  end
endmodule

// Gated norm of one head's output: y = (o / sqrt(mean of o^2 over the 128 rows + eps) * w) * sigmoid(z).
// nc_gdn gives S^T q without the host's factor 1/sqrt(128). It cancels if `eps` is 128 times the host's. Two banks: the next head comes in while this one goes out.
module nc_gdn_post import nc_pkg::*; (
  input  wire logic          clk,
  input  wire logic          rst_n,
  input  wire logic [31:0]   eps,           // 128 x the model's
  input  wire logic          w_v,           // the 128 factors of the layer
  input  wire logic [6:0]    w_row,
  input  wire logic [31:0]   w_d,
  input  wire logic          z_v,           // gates, a row of 8 tokens; before the head's `go`
  input  wire logic          z_bank,
  input  wire logic [6:0]    z_row,
  input  wire logic [31:0]   z_d [TOK],
  input  wire logic          i_v,           // from nc_gdn, no back-pressure: 8 rows at once at most, one per 16 cycles on average
  input  wire logic [6:0]    i_row,
  input  wire logic [31:0]   i_d [TOK],
  output logic               o_v,
  output logic               o_bank,        // heads take turns, the first is 0
  output logic [6:0]         o_row,
  output logic [2:0]         o_tok,
  output logic [31:0]        o_y,
  output logic               o_end
);
  import nc_func_pkg::*;
  (* ramstyle = "M20K" *) logic [31:0] om [2048], zm [TOK][256];             // om: {bank, row, token}
  (* ramstyle = "MLAB" *) logic [31:0] wm [128];
  always_ff @(posedge clk) if (w_v) wm[w_row] <= w_d;
  for (genvar t = 0; t < TOK; t++) begin : g_z
    always_ff @(posedge clk) if (z_v) zm[t][{z_bank, z_row}] <= z_d[t];
  end
  // ---- one token per cycle into the memory and the sum -------------------------------------------------------------------------------------
  logic [262:0] fi, fo; logic f_v, f_pop; logic [4:0] f_n;
  always_comb begin fi[262:256] = i_row; for (int t = 0; t < TOK; t++) fi[32*t +: 32] = i_d[t]; end
  nc_fifo #(.W(263), .D(16)) u_f (.clk, .rst_n, .push(i_v), .din(fi), .pop(f_pop), .dout(fo), .v(f_v), .cnt(f_n));
  logic [2:0] t; logic ib; logic [6:0] n;                                    // n: rows of this head so far; their order does not matter
  assign f_pop = f_v && t == 3'd7;
  logic x_v, x_f, x_l, x_b; logic [2:0] x_t; logic [31:0] x_d;
  always_ff @(posedge clk) begin
    x_v <= f_v; x_t <= t; x_d <= fo[32*t +: 32]; x_f <= n == 0; x_l <= n == 7'd127; x_b <= ib;
    if (f_v) begin
      t <= t + 3'd1; om[{ib, fo[262:256], t}] <= fo[32*t +: 32];
      if (t == 3'd7) begin n <= n + 7'd1; if (n == 7'd127) ib <= ~ib; end
    end
    if (!rst_n) begin t <= '0; n <= '0; ib <= 1'b0; x_v <= 1'b0; end
  end
  logic [31:0] ac [TOK], ar; logic [FP_MAD-1:0] as; logic a_l, a_b; logic [2:0] a_t;
  nc_fp_mad u_q (.clk, .a(x_d), .b(x_d), .c(x_f ? 32'd0 : ac[x_t]), .r(ar));          // a token comes back after 8 cycles
  nc_dly #(.W(5), .N(FP_MAD)) u_at (.clk, .d({x_l, x_b, x_t}), .q({a_l, a_b, a_t}));
  always_ff @(posedge clk) begin as <= {as[FP_MAD-2:0], x_v}; if (!rst_n) as <= '0; end
  wire logic a_v = as[FP_MAD-1];
  always_ff @(posedge clk) if (a_v) ac[a_t] <= ar;
  // ---- 1 / sqrt(sum / 128 + eps), as the last row's sums come out ----------------------------------------------------------------------------
  localparam int L_Q = FP_ADD + LAT;
  logic [31:0] q_s, q_r, rs [2][TOK]; logic [L_Q-1:0] qs; logic r_b; logic [2:0] r_t; logic [1:0] rdy;
  wire logic [31:0] mean = ar[30:23] <= 8'd7 ? 32'd0 : {ar[31], ar[30:23] - 8'd7, ar[22:0]};
  nc_fp_add u_e (.clk, .a(mean), .b(eps), .r(q_s));
  nc_func u_r (.clk, .f(2'd3), .a(q_s), .b(32'h3F800000), .r(q_r));
  nc_dly #(.W(4), .N(L_Q)) u_rt (.clk, .d({a_b, a_t}), .q({r_b, r_t}));
  // ---- out: 1,024 cycles per head ------------------------------------------------------------------------------------------------------------
  logic s_run, sb; logic [9:0] c;
  wire logic s_go = !s_run && rdy[sb];
  logic s1_v, s1_b; logic [9:0] s1_c; logic [31:0] s1_o, s1_z, s1_r, s1_w;
  always_ff @(posedge clk) begin
    qs <= {qs[L_Q-2:0], a_v && a_l};
    if (qs[L_Q-1]) begin rs[r_b][r_t] <= q_r; if (r_t == 3'd7) rdy[r_b] <= 1'b1; end
    if (s_go) begin s_run <= 1'b1; c <= '0; rdy[sb] <= 1'b0; end
    else if (s_run) begin c <= c + 10'd1; if (c == 10'd1023) begin s_run <= 1'b0; sb <= ~sb; end end
    s1_v <= s_run; s1_b <= sb; s1_c <= c; s1_o <= om[{sb, c}]; s1_z <= zm[c[2:0]][{sb, c[9:3]}]; s1_r <= rs[sb][c[2:0]]; s1_w <= wm[c[9:3]];
    if (!rst_n) begin qs <= '0; s_run <= 1'b0; sb <= 1'b0; rdy <= '0; s1_v <= 1'b0; end
  end
  logic [31:0] n1, n2, w2, z2;
  nc_fp_mul u_1 (.clk, .a(s1_o), .b(s1_r), .r(n1));
  nc_dly #(.W(32), .N(FP_MUL)) u_w (.clk, .d(s1_w), .q(w2));
  nc_fp_mul u_2 (.clk, .a(n1), .b(w2), .r(n2));
  nc_dly #(.W(32), .N(2 * FP_MUL)) u_z (.clk, .d(s1_z), .q(z2));
  nc_func #(.FULL(1'b0)) u_s (.clk, .f(2'd0), .a(z2), .b(n2), .r(o_y));
  localparam int L_O = 2 * FP_MUL + LAT;
  logic [L_O-1:0] os; logic [9:0] oc;
  always_ff @(posedge clk) begin os <= {os[L_O-2:0], s1_v}; if (!rst_n) os <= '0; end
  nc_dly #(.W(11), .N(L_O)) u_oc (.clk, .d({s1_b, s1_c}), .q({o_bank, oc}));
  assign o_v = os[L_O-1]; assign {o_row, o_tok} = oc; assign o_end = o_v && &oc;
endmodule
`default_nettype wire
