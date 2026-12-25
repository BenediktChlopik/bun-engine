// bun-engine new core (NC) - hyper-connections: the residual stream has 4 copies of 2,048 values per token. Three passes, 4 rows x 4 copies
// per cycle (host/src/kernels/norm_rope_hc.cpp):
//   NORM  o[s][i]  = r[s][i] * sc[t][s] * w[s][i]                       input of the matrices (sc = 1 / rms)
//   PRE   o[0][i]  = mean over s of (r sc w)[s][i] * sigmoid(g[s][i])    input of the block (attention / feed-forward)
//   POST  o[s][i]  = r[s][i] + x[i] * post[t][s]                         new residual stream
// NORM and POST also add up the squares per token and copy (`ss`), POST for the norm that comes next. The sums of all boards are added
// before nc_func makes 1 / sqrt of them. A token may return after 4 cycles at the earliest (accumulator); 8 tokens in turn always fit.
`default_nettype none
module nc_hc import nc_pkg::*; #(parameter int R = 4) (
  input  wire logic         clk, rst_n,
  // scalars per token and copy
  input  wire logic         s_we, s_post,
  input  wire logic [2:0]   s_tok,
  input  wire logic [31:0]  s_d [4],
  // rows
  input  wire logic         i_v, i_first,               // first beat of the token in this pass: clears its sums
  input  wire logic [1:0]   i_op,                       // 0 NORM, 1 PRE, 2 POST
  input  wire logic [2:0]   i_tok,
  input  wire logic [31:0]  i_r [4][R], i_w [4][R], i_g [4][R], i_x [R],
  output logic              o_v,
  output logic [1:0]        o_op,
  output logic [2:0]        o_tok,
  output logic [31:0]       o_d [4][R],
  // sums of squares, valid L_SS cycles after the last beat
  input  wire logic [2:0]   ss_tok,
  output logic [31:0]       ss [4]
);
  localparam int L_Y = 1 + 2 * FP_MUL, L_P = 1 + FP_MAD, L_G = L_Y + nc_func_pkg::LAT, L_O = L_G + 2 * FP_ADD;
  (* ramstyle = "MLAB" *) logic [127:0] sc_m [8], po_m [8];
  always_ff @(posedge clk) if (s_we) begin
    if (s_post) po_m[s_tok] <= {s_d[3], s_d[2], s_d[1], s_d[0]};
    else sc_m[s_tok] <= {s_d[3], s_d[2], s_d[1], s_d[0]};
  end
  logic [127:0] sc1, po1; logic [31:0] r1 [4][R], w1 [4][R], x1 [R];
  always_ff @(posedge clk) begin sc1 <= sc_m[i_tok]; po1 <= po_m[i_tok]; r1 <= i_r; w1 <= i_w; x1 <= i_x; end
  // everything leaves after the longest path, so that the passes may follow each other without gaps
  logic v_o; logic [1:0] op_o; logic [2:0] tok_o;
  nc_dly #(.W(1), .N(L_O)) u_v (.clk, .d(i_v & rst_n), .q(v_o));
  nc_dly #(.W(5), .N(L_O)) u_t (.clk, .d({i_op, i_tok}), .q({op_o, tok_o}));
  assign o_v = v_o; assign o_op = op_o; assign o_tok = tok_o;
  logic [31:0] y [4][R], p [4][R], yo [4][R], po [4][R], g [4][R], mx [R];
  for (genvar s = 0; s < 4; s++) for (genvar i = 0; i < R; i++) begin : g_l
    logic [31:0] a, wd, gd;
    nc_fp_mul u1 (.clk, .a(r1[s][i]), .b(sc1[32*s +: 32]), .r(a));
    nc_dly #(.W(32), .N(FP_MUL)) uw (.clk, .d(w1[s][i]), .q(wd));
    nc_fp_mul u2 (.clk, .a, .b(wd), .r(y[s][i]));
    nc_dly #(.W(32), .N(L_Y)) ug (.clk, .d(i_g[s][i]), .q(gd));
    nc_func #(.FULL(1'b0)) uf (.clk, .f(2'd0), .a(gd), .b(y[s][i]), .r(g[s][i]));
    nc_fp_mad u3 (.clk, .a(x1[i]), .b(po1[32*s +: 32]), .c(r1[s][i]), .r(p[s][i]));
    nc_dly #(.W(32), .N(L_O - L_Y)) uy (.clk, .d(y[s][i]), .q(yo[s][i]));
    nc_dly #(.W(32), .N(L_O - L_P)) up (.clk, .d(p[s][i]), .q(po[s][i]));
  end
  for (genvar i = 0; i < R; i++) begin : g_m
    logic [31:0] a, b, c;
    nc_fp_add u0 (.clk, .a(g[0][i]), .b(g[1][i]), .r(a));
    nc_fp_add u1 (.clk, .a(g[2][i]), .b(g[3][i]), .r(b));
    nc_fp_add u2 (.clk, .a, .b, .r(c));
    assign mx[i] = (c[30:23] < 8'd3) ? 32'd0 : {c[31], c[30:23] - 8'd2, c[22:0]};           // times 1/4
  end
  always_comb for (int s = 0; s < 4; s++) for (int i = 0; i < R; i++) o_d[s][i] = (op_o == 2'd0) ? yo[s][i] : (op_o == 2'd1) ? (s == 0 ? mx[i] : 32'd0) : po[s][i];

  // ---- squares: of the input in NORM, of the new residual in POST ------------------------------------------------------------------------
  localparam int L_Q = L_P + 1 + FP_MUL + 2 * FP_ADD;                                          // -> input of the accumulator
  logic [31:0] ssm [8][4]; logic q_v, q_f, a_v; logic [2:0] q_t, a_t; logic [1:0] op_p; logic v_p;
  nc_dly #(.W(3), .N(L_P)) u_op (.clk, .d({i_op, i_v & rst_n}), .q({op_p, v_p}));
  nc_dly #(.W(1), .N(L_Q)) u_qv (.clk, .d(i_v & rst_n & (i_op != 2'd1)), .q(q_v));
  nc_dly #(.W(4), .N(L_Q)) u_qt (.clk, .d({i_first, i_tok}), .q({q_f, q_t}));
  nc_dly #(.W(1), .N(FP_ADD)) u_av (.clk, .d(q_v & rst_n), .q(a_v));
  nc_dly #(.W(3), .N(FP_ADD)) u_at (.clk, .d(q_t), .q(a_t));
  for (genvar s = 0; s < 4; s++) begin : g_s
    logic [31:0] sq [4], h0, h1, h, acc; logic [31:0] rp [R], e [R];
    for (genvar i = 0; i < R; i++) begin : g_i
      nc_dly #(.W(32), .N(L_P - 1)) u_r (.clk, .d(r1[s][i]), .q(rp[i]));
      always_ff @(posedge clk) e[i] <= (op_p == 2'd2) ? p[s][i] : rp[i];
      nc_fp_mul u (.clk, .a(e[i]), .b(e[i]), .r(sq[i]));
    end
    nc_fp_add u0 (.clk, .a(sq[0]), .b(sq[1]), .r(h0));
    nc_fp_add u1 (.clk, .a(sq[2]), .b(sq[3]), .r(h1));
    nc_fp_add u2 (.clk, .a(h0), .b(h1), .r(h));
    nc_fp_add u3 (.clk, .a(q_f ? 32'd0 : ssm[q_t][s]), .b(h), .r(acc));
    always_ff @(posedge clk) begin if (a_v) ssm[a_t][s] <= acc; ss[s] <= ssm[ss_tok][s]; end
  end
endmodule
`default_nettype wire
