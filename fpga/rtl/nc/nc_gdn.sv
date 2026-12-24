// TritFabric new core (NC) - GDN (gated delta net) state of ONE head, up to 8 tokens in ONE pass over the 128 x 128 state.
//
// Token by token (host/src/kernels/gdn_f32.cpp):  S *= a_t;  d_t = (v_t - S^T k_t) b_t;  S += k_t d_t^T;  o_t = S^T q_t
// Here, with the state S0 from memory, A_t = a_0 .. a_t and c_tn = a_(n+1) .. a_t:
//     x_t = A_t (S0^T k_t) + sum_(n<t)  c_tn (k_n k_t) d_n        d_t = (v_t - x_t) b_t
//     o_t = A_t (S0^T q_t) + sum_(n<=t) c_tn (k_n q_t) d_n
// The new state is NOT written. The next step learns how many tokens m were accepted and writes S = A_(m-1) S0 + sum_(n<m) c_(m-1)n k_n d_n^T
// while it reads the state. Rejected tokens therefore cost nothing and never touch the state.
//
// Vectors k, q (length 1) are 1.17 fixed point; the state takes part in the dot products with 18 bits and one exponent per 8 elements.
// Order of the state stream (in and out): 16 groups of 8 rows; per group 16 chunks; per chunk rows 0 .. 7; 8 x fp32 per beat (2,048 beats).
// Row j of the stream = column j of S (as the host stores it). Two buffer banks: the next head loads while this one runs.
`default_nettype none
module nc_gdn import nc_pkg::*; (
  input  wire logic          clk,
  input  wire logic          rst_n,
  // buffer load: 8 x fp32 per cycle
  input  wire logic          ld_v,
  input  wire logic          ld_bank,
  input  wire logic [2:0]    ld_sel,        // 0 k of the last step, 1 d of the last step, 2 k, 3 q, 4 v, 5 scalars
  input  wire logic [2:0]    ld_tok,
  input  wire logic [3:0]    ld_chunk,
  input  wire logic [255:0]  ld_data,       // scalars: {.., b, a, a of the last step}
  // job
  input  wire logic          start,
  input  wire logic          start_bank,
  input  wire logic [3:0]    start_m,       // accepted tokens of the last step (0: the state is taken as it is)
  output logic               busy,
  output logic               done,
  // state
  input  wire logic          si_v,
  output logic               si_r,
  input  wire logic [255:0]  si_d,
  output logic               so_v,          // no back-pressure: 2,048 beats per job, at most one per cycle
  output logic [255:0]       so_d,
  // results: one row of all 8 tokens per cycle
  output logic               o_v,
  output logic [6:0]         o_row,
  output logic [31:0]        o_o [TOK],
  output logic [31:0]        o_d [TOK]
);
  logic bank;
  // ---- buffers ----------------------------------------------------------------------------------------------------------------
  (* ramstyle = "MLAB" *) logic [143:0] kp_m [TOK][32];      // 8 x 18 bit
  (* ramstyle = "MLAB" *) logic [143:0] k_m  [TOK][32];
  (* ramstyle = "MLAB" *) logic [143:0] q_m  [TOK][32];
  (* ramstyle = "MLAB" *) logic [31:0]  dp_m [TOK][8][32];   // token, row % 8, {bank, row / 8}
  (* ramstyle = "MLAB" *) logic [31:0]  v_m  [TOK][8][32];
  logic [31:0] ap [2][TOK], a [2][TOK], b [2][TOK];
  logic l_v, l_b; logic [2:0] l_s, l_t; logic [3:0] l_c; logic [255:0] l_d; logic [143:0] l_q;
  always_ff @(posedge clk) begin
    l_v <= ld_v & rst_n; l_b <= ld_bank; l_s <= ld_sel; l_t <= ld_tok; l_c <= ld_chunk; l_d <= ld_data;
    for (int i = 0; i < 8; i++) l_q[18*i +: 18] <= fp2q17(ld_data[32*i +: 32]);
    if (l_v) case (l_s)
      3'd0: kp_m[l_t][{l_b, l_c}] <= l_q;
      3'd2: k_m[l_t][{l_b, l_c}] <= l_q;
      3'd3: q_m[l_t][{l_b, l_c}] <= l_q;
      3'd5: begin ap[l_b][l_t] <= l_d[31:0]; a[l_b][l_t] <= l_d[63:32]; b[l_b][l_t] <= l_d[95:64]; end
      default: ;
    endcase
  end
  for (genvar t = 0; t < TOK; t++) for (genvar r = 0; r < 8; r++) begin : g_ld
    always_ff @(posedge clk) if (l_v && l_t == 3'(t)) begin
      if (l_s == 3'd1) dp_m[t][r][{l_b, l_c}] <= l_d[32*r +: 32];
      if (l_s == 3'd4) v_m[t][r][{l_b, l_c}] <= l_d[32*r +: 32];
    end
  end

  // ---- control -----------------------------------------------------------------------------------------------------------------
  // PC: products of the a'; GR: k_n k_t, k_n q_t through the dot-product array; CO: coefficients; ST: the state
  typedef enum logic [2:0] {IDLE, PC, GR, GW, CO, ST, DR} st_e;
  st_e st;
  logic [3:0] m;
  logic [10:0] cnt;                         // {group, chunk, row}
  logic [7:0]  w;
  wire logic si_take = (st == ST) && si_v;
  assign si_r = (st == ST);
  logic co_done, rec_last;
  logic pc_done;
  always_ff @(posedge clk) begin
    done <= 1'b0;
    case (st)
      IDLE: if (start) begin bank <= start_bank; m <= start_m; st <= PC; busy <= 1'b1; end
      PC: if (pc_done) begin st <= GR; cnt <= '0; end
      GR: begin cnt <= cnt + 11'd1; if (cnt[6:0] == 7'd127) begin st <= GW; w <= '0; cnt <= '0; end end
      GW: begin w <= w + 8'd1; if (w == 8'd24) st <= CO; end                       // the last sums leave the accumulators
      CO: if (co_done) begin st <= ST; cnt <= '0; end
      ST: if (si_take) begin cnt <= cnt + 11'd1; if (cnt == 11'd2047) st <= DR; end
      DR: if (rec_last) begin st <= IDLE; done <= 1'b1; busy <= 1'b0; end
      default: st <= IDLE;
    endcase
    if (!rst_n) begin st <= IDLE; busy <= 1'b0; end
  end

  // ---- products of the decays ------------------------------------------------------------------------------------------------------
  // up[n] = c'_(m-1)n for n < m, else 0; Ap = A'_(m-1).   ct[t][n] = c_tn, At[t] = A_t.
  logic [31:0] up [TOK], Ap, ct [TOK][TOK], At [TOK];
  logic du_v, dt_v, du_b, dt_b; logic [2:0] du_t, dt_t; logic [31:0] du_A, dt_A, du_c [TOK], dt_c [TOK];
  wire logic pc_go = (st == IDLE) && start;
  nc_decay u_up (.clk, .rst_n, .start(pc_go && start_m != 0), .last(3'(start_m - 4'd1)), .a(ap[pc_go ? start_bank : bank]), .busy(du_b), .o_v(du_v), .o_t(du_t), .o_A(du_A), .o_c(du_c));
  nc_decay u_ct (.clk, .rst_n, .start(pc_go), .last(3'd7), .a(a[pc_go ? start_bank : bank]), .busy(dt_b), .o_v(dt_v), .o_t(dt_t), .o_A(dt_A), .o_c(dt_c));
  assign pc_done = (st == PC) && !du_b && !dt_b;
  always_ff @(posedge clk) begin
    if (pc_go) begin Ap <= 32'h3F800000; for (int n = 0; n < TOK; n++) up[n] <= '0; end
    if (du_v) begin Ap <= du_A; up <= du_c; end
    if (dt_v) begin At[dt_t] <= dt_A; ct[dt_t] <= dt_c; end
  end

  // ---- stream pipeline: update of the state, then dot products -----------------------------------------------------------------------
  localparam int L_U  = 1 + FP_MUL;                    // read, c' d'
  localparam int L_W  = L_U + 2 + 2 + 2 + 3;           // exponent + align, products, sums, conversion -> correction w
  localparam int L_N  = L_W + FP_MAD;                  // new state
  localparam int L_M  = L_N + 2;                       // mantissas
  localparam int L_A  = L_M + 2 + 2 + 3;               // products, sums, conversion -> accumulator input
  localparam int L_E  = L_A + FP_ADD;                  // sum
  logic p_v, p_g; logic [10:0] p_c; logic [255:0] p_s;
  always_ff @(posedge clk) begin
    p_v <= (si_take || st == GR) & rst_n; p_g <= (st == GR); p_c <= cnt; p_s <= si_d;
  end
  wire logic [3:0] p_grp = p_c[10:7], p_ch = p_c[6:3]; wire logic [2:0] p_r = p_c[2:0];

  logic [31:0] dq [TOK], uq [TOK]; logic [7:0] ue; logic [31:0] uq2 [TOK]; logic signed [17:0] um [TOK]; logic [7:0] ue2;
  logic [143:0] kpq [TOK], kpd [TOK];
  for (genvar n = 0; n < TOK; n++) begin : g_u
    always_ff @(posedge clk) begin dq[n] <= dp_m[n][p_r][{bank, p_grp}]; kpq[n] <= kp_m[n][{bank, p_ch}]; end
    nc_fp_mul u (.clk, .a(dq[n]), .b(up[n]), .r(uq[n]));
    nc_dly #(.W(144), .N(L_U + 1)) u_k (.clk, .d(kpq[n]), .q(kpd[n]));
    always_ff @(posedge clk) begin uq2[n] <= uq[n]; um[n] <= fp2m18(uq2[n], ue); end
  end
  always_ff @(posedge clk) begin
    logic [7:0] e; e = '0;
    for (int n = 0; n < TOK; n++) if (uq[n][30:23] > e) e = uq[n][30:23];
    ue <= e; ue2 <= ue;
  end
  logic [7:0] ue_w;
  nc_dly #(.W(8), .N(4)) u_uew (.clk, .d(ue2), .q(ue_w));
  logic [255:0] s_w;
  nc_dly #(.W(256), .N(L_W)) u_sw (.clk, .d(p_s), .q(s_w));
  logic [31:0] ns [8]; logic [255:0] ns_f;
  for (genvar i = 0; i < 8; i++) begin : g_c
    logic signed [35:0] pr [TOK]; logic signed [36:0] pr2 [4]; logic signed [38:0] su; logic signed [37:0] su0, su1; logic signed [17:0] uu [TOK], kk [TOK];
    logic [31:0] wf;
    always_ff @(posedge clk) begin
      for (int n = 0; n < TOK; n++) begin uu[n] <= um[n]; kk[n] <= $signed(kpd[n][18*i +: 18]); end
      for (int n = 0; n < 4; n++) pr2[n] <= 37'(uu[2*n] * kk[2*n]) + 37'(uu[2*n+1] * kk[2*n+1]);           // one DSP block each
      su0 <= 38'(pr2[0]) + 38'(pr2[1]); su1 <= 38'(pr2[2]) + 38'(pr2[3]);
      su <= 39'(su0) + 39'(su1);
    end
    nc_dly #(.W(32), .N(3)) u_wf (.clk, .d(int2fpe(42'(su), 11'(ue_w) - 11'sd160)), .q(wf));                // 127 + 16 + 17
    nc_fp_mad u_n (.clk, .a(s_w[32*i +: 32]), .b(Ap), .c(wf), .r(ns[i]));
    assign ns_f[32*i +: 32] = ns[i];
  end
  logic n_v, n_g; logic [10:0] n_c;
  nc_dly #(.W(1), .N(L_N)) u_nv (.clk, .d(p_v & rst_n), .q(n_v));
  nc_dly #(.W(12), .N(L_N)) u_nc (.clk, .d({p_g, p_c}), .q({n_g, n_c}));
  assign so_v = n_v & ~n_g;
  assign so_d = ns_f;

  logic [7:0] ne, ne2; logic [31:0] ns1 [8]; logic signed [17:0] nm [8]; logic g1; logic [10:0] c1;
  logic [143:0] kq [TOK], qq [TOK], kq2 [TOK], qq2 [TOK];
  always_ff @(posedge clk) begin
    logic [7:0] e; e = '0;
    for (int i = 0; i < 8; i++) begin ns1[i] <= ns[i]; if (ns[i][30:23] > e) e = ns[i][30:23]; end
    ne <= e; g1 <= n_g; c1 <= n_c;
    ne2 <= g1 ? 8'd126 : ne;
    for (int i = 0; i < 8; i++) nm[i] <= g1 ? $signed(kq[c1[2:0]][18*i +: 18]) : fp2m18(ns1[i], ne);       // GR: row n = vector k_n
    for (int t = 0; t < TOK; t++) begin
      kq[t] <= k_m[t][{bank, n_c[6:3]}]; qq[t] <= q_m[t][{bank, n_c[6:3]}];
      kq2[t] <= kq[t]; qq2[t] <= qq[t];
    end
  end
  logic [7:0] ne_a;
  nc_dly #(.W(8), .N(4)) u_nea (.clk, .d(ne2), .q(ne_a));
  logic a_v; logic [10:0] a_c; logic a_g;
  nc_dly #(.W(1), .N(L_A)) u_av (.clk, .d(p_v & rst_n), .q(a_v));
  nc_dly #(.W(12), .N(L_A)) u_ac (.clk, .d({p_g, p_c}), .q({a_g, a_c}));
  logic e_v, e_g; logic [10:0] e_c;
  nc_dly #(.W(1), .N(FP_ADD)) u_ev (.clk, .d(a_v & rst_n), .q(e_v));
  nc_dly #(.W(12), .N(FP_ADD)) u_ec (.clk, .d({a_g, a_c}), .q({e_g, e_c}));
  logic [31:0] sum [2*TOK];
  for (genvar x = 0; x < 2 * TOK; x++) begin : g_x                                    // 0 .. 7: with k_t, 8 .. 15: with q_t
    logic signed [36:0] pr2 [4]; logic signed [37:0] su0, su1; logic signed [38:0] su; logic signed [17:0] mm [8], vv [8]; logic [31:0] y; logic [31:0] acc [8];
    always_ff @(posedge clk) begin
      for (int i = 0; i < 8; i++) begin mm[i] <= nm[i]; vv[i] <= $signed(x < TOK ? kq2[x % TOK][18*i +: 18] : qq2[x % TOK][18*i +: 18]); end
      for (int n = 0; n < 4; n++) pr2[n] <= 37'(mm[2*n] * vv[2*n]) + 37'(mm[2*n+1] * vv[2*n+1]);
      su0 <= 38'(pr2[0]) + 38'(pr2[1]); su1 <= 38'(pr2[2]) + 38'(pr2[3]);
      su <= 39'(su0) + 39'(su1);
    end
    nc_dly #(.W(32), .N(3)) u_y (.clk, .d(int2fpe(42'(su), 11'(ne_a) - 11'sd160)), .q(y));
    nc_fp_add u_acc (.clk, .a(a_c[6:3] == 0 ? 32'd0 : acc[a_c[2:0]]), .b(y), .r(sum[x]));
    always_ff @(posedge clk) if (e_v) acc[e_c[2:0]] <= sum[x];
  end
  wire logic e_last = e_v && (e_c[6:3] == 4'd15);

  // ---- coefficients: Ckk[t][n] = c_tn (k_n k_t) for n < t, Ckq[t][n] = c_tn (k_n q_t) for n <= t -------------------------------------------
  logic [31:0] gk [TOK][TOK], gq [TOK][TOK], Ckk [TOK][TOK], Ckq [TOK][TOK];           // [t][n]
  logic [6:0] ci; logic cv; logic [5:0] cq; logic cqv; logic [31:0] c1a, c1b, c1c, c1r, c2r;
  nc_fp_mul u_c1 (.clk, .a(c1a), .b(c1b), .r(c1r));
  nc_fp_mul u_c2 (.clk, .a(c1a), .b(c1c), .r(c2r));
  nc_dly #(.W(7), .N(FP_MUL + 1)) u_cq (.clk, .d({(st == CO) && !ci[6] && rst_n, ci[5:0]}), .q({cqv, cq}));
  always_ff @(posedge clk) begin
    if (e_last && e_g) for (int t = 0; t < TOK; t++) begin gk[t][e_c[2:0]] <= sum[t]; gq[t][e_c[2:0]] <= sum[TOK + t]; end
    c1a <= ct[ci[5:3]][ci[2:0]]; c1b <= gk[ci[5:3]][ci[2:0]]; c1c <= gq[ci[5:3]][ci[2:0]];
    if (st != CO) ci <= '0; else if (!ci[6]) ci <= ci + 7'd1;
    if (cqv) begin Ckk[cq[5:3]][cq[2:0]] <= c1r; Ckq[cq[5:3]][cq[2:0]] <= c2r; end
    co_done <= cqv && (cq == 6'd63);
  end

  // ---- recurrence over the 8 tokens for 8 rows at a time (one group per 128 beats) ------------------------------------------------------
  // step -1: X_t = A_t s_t, O_t = A_t r_t.  step n: d_n = (v_n - X_n) b_n, then X_t += Ckk[t][n] d_n, O_t += Ckq[t][n] d_n for all t.
  logic [31:0] sk [TOK][8], sq [TOK][8], X [TOK][8], O [TOK][8], dl [TOK][8];
  logic rrun; logic [3:0] rn; logic [3:0] rc; logic [3:0] rgrp;
  localparam int L_D = FP_ADD + FP_MUL + 1;                              // operand register, v - X, times b
  localparam int L_X = L_D + FP_MAD;                                     // -> the same row may be used again after this
  localparam int SLOT = (L_X + 2 > 8) ? L_X + 2 : 8;
  always_ff @(posedge clk) begin
    if (e_last && !e_g) begin
      for (int t = 0; t < TOK; t++) begin sk[t][e_c[2:0]] <= sum[t]; sq[t][e_c[2:0]] <= sum[TOK + t]; end
      if (e_c[2:0] == 3'd7) begin rrun <= 1'b1; rn <= 4'd15; rc <= '0; rgrp <= e_c[10:7]; end
    end
    if (rrun) begin
      rc <= rc + 4'd1;
      if (rc == 4'(SLOT - 1)) begin
        rc <= '0; rn <= rn + 4'd1;
        if (rn == 4'd7) rrun <= 1'b0;
      end
    end
    if (!rst_n) rrun <= 1'b0;
  end
  // issue: row rc[2:0] in the first 8 cycles of a slot
  wire logic ri = rrun && (rc < 4'd8);
  logic [31:0] d1v, d1x, d1b, dd, dr, db; logic i_v, i_init, x_v, x_init, y_v; logic [2:0] i_n, i_r, x_n, x_r, y_n, y_r; logic i_last, y_last; logic [3:0] i_g, y_g;
  always_ff @(posedge clk) begin
    d1v <= v_m[rn[2:0]][rc[2:0]][{bank, rgrp}]; d1x <= {~X[rn[2:0]][rc[2:0]][31], X[rn[2:0]][rc[2:0]][30:0]}; d1b <= b[bank][rn[2:0]];
    i_v <= ri & rst_n; i_init <= rn[3]; i_n <= rn[2:0]; i_r <= rc[2:0]; i_g <= rgrp;
  end
  nc_fp_add u_ds (.clk, .a(d1v), .b(d1x), .r(dd));
  nc_dly #(.W(32), .N(FP_ADD)) u_db (.clk, .d(d1b), .q(db));
  nc_fp_mul u_dm (.clk, .a(dd), .b(db), .r(dr));
  nc_dly #(.W(1), .N(FP_ADD + FP_MUL)) u_xv (.clk, .d(i_v & rst_n), .q(x_v));
  nc_dly #(.W(11), .N(FP_ADD + FP_MUL)) u_xc (.clk, .d({i_init, i_n, i_r, i_g}), .q({x_init, x_n, x_r, y_g}));
  nc_dly #(.W(1), .N(FP_MAD)) u_yv (.clk, .d(x_v & rst_n), .q(y_v));
  logic [3:0] z_g; logic z_init;
  nc_dly #(.W(11), .N(FP_MAD)) u_yc (.clk, .d({x_init, x_n, x_r, y_g}), .q({z_init, y_n, y_r, z_g}));
  for (genvar t = 0; t < TOK; t++) begin : g_r
    logic [31:0] xr, yr;
    nc_fp_mad u_x (.clk, .a(x_init ? sk[t][x_r] : dr), .b(x_init ? At[t] : (3'(t) > x_n ? Ckk[t][x_n] : 32'd0)), .c(x_init ? 32'd0 : X[t][x_r]), .r(xr));
    nc_fp_mad u_o (.clk, .a(x_init ? sq[t][x_r] : dr), .b(x_init ? At[t] : (3'(t) >= x_n ? Ckq[t][x_n] : 32'd0)), .c(x_init ? 32'd0 : O[t][x_r]), .r(yr));
    always_ff @(posedge clk) begin
      if (y_v) begin X[t][y_r] <= xr; O[t][y_r] <= yr; end
      if (x_v && !x_init && x_n == 3'(t)) dl[t][x_r] <= dr;
    end
    // last step: the row is complete
    always_ff @(posedge clk) begin o_o[t] <= yr; o_d[t] <= dl[t][y_r]; end
  end
  always_ff @(posedge clk) begin
    o_v <= y_v && !z_init && y_n == 3'd7 && rst_n;
    o_row <= {z_g, y_r};
    rec_last <= y_v && !z_init && y_n == 3'd7 && y_r == 3'd7 && z_g == 4'd15 && rst_n;
  end
endmodule

// Row by row for t = 0 .. last: A_t = a_0 .. a_t, c_tn = a_(n+1) .. a_t for n < t, c_tt = 1, c_tn = 0 for n > t. About 9 cycles per row.
module nc_decay import nc_pkg::*; (
  input  wire logic        clk, rst_n, start,
  input  wire logic [2:0]  last,
  input  wire logic [31:0] a [TOK],
  output logic             busy, o_v,
  output logic [2:0]       o_t,
  output logic [31:0]      o_A, o_c [TOK]
);
  logic [2:0] t; logic [3:0] n; logic iv, qv; logic [3:0] qn, in; logic [31:0] ma, mb, r;
  nc_fp_mul u (.clk, .a(ma), .b(mb), .r);
  nc_dly #(.W(5), .N(FP_MUL)) u_q (.clk, .d({iv & rst_n, in}), .q({qv, qn}));
  always_ff @(posedge clk) begin
    iv <= 1'b0; o_v <= 1'b0;
    if (start) begin
      busy <= 1'b1; t <= '0; n <= '0; o_t <= '0; o_v <= 1'b1; o_A <= a[0];
      for (int i = 0; i < TOK; i++) o_c[i] <= (i == 0) ? 32'h3F800000 : 32'd0;
    end else if (busy) begin
      if (t == last) busy <= o_v;                                   // the last row leaves first
      else begin
        if (n <= {1'b0, t} + 4'd1) begin                            // n = 0: A, n = i + 1: c_i, all from row t
          iv <= 1'b1; in <= n; ma <= (n == 0) ? o_A : o_c[3'(n - 4'd1)]; mb <= a[t + 3'd1]; n <= n + 4'd1;
        end
        if (qv) begin
          if (qn == 0) o_A <= r; else o_c[3'(qn - 4'd1)] <= r;
          if (qn == {1'b0, t} + 4'd1) begin o_c[t + 3'd1] <= 32'h3F800000; t <= t + 3'd1; o_t <= t + 3'd1; o_v <= 1'b1; n <= '0; end
        end
      end
    end
    if (!rst_n) busy <= 1'b0;
  end
endmodule
`default_nettype wire
