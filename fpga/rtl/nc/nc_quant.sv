// bun-engine new core (NC) - fp32 activations -> signed 8 bit with one scale per 256 values (as ggml's Q8_K): d = max |x| / 127,
// q = round(x / d). 16 values per cycle: 4 streams of 4 values; 8 tokens take turns. 64 beats per token are one block of every stream.
// While one set of 32 blocks arrives, the set before it leaves; nothing ever waits.
`default_nettype none
module nc_quant import nc_pkg::*; (
  input  wire logic         clk, rst_n,
  input  wire logic         i_v,
  input  wire logic [31:0]  i_d [4][4],                  // [stream][value]; order: beat 0 of tokens 0 .. 7, beat 1 of tokens 0 .. 7, ...
  output logic              o_v,                         // the same order
  output logic [2:0]        o_tok,
  output logic [5:0]        o_beat,
  output logic signed [7:0] o_q [4][4],
  output logic              d_v,                         // scales: 32 per set, before the first beat of the set leaves
  output logic [2:0]        d_tok,
  output logic [1:0]        d_s,
  output logic [31:0]       d_d
);
  localparam logic [31:0] C127 = 32'h42FE0000, R127 = 32'h3C010204;
  logic wb; logic [8:0] wc;                              // {beat, token}
  logic [30:0] mx [8][4];
  (* ramstyle = "M20K" *) logic [511:0] m [1024];
  logic [511:0] flat; always_comb for (int s = 0; s < 4; s++) for (int i = 0; i < 4; i++) flat[32*(4*s+i) +: 32] = i_d[s][i];
  // largest magnitude: two levels of compare, then the running maximum
  logic v1, v2; logic [8:0] c1, c2; logic [30:0] h1 [4][2], h2 [4]; logic set_done;
  always_ff @(posedge clk) begin
    if (i_v) begin m[{wb, wc}] <= flat; wc <= wc + 9'd1; if (wc == 9'd511) wb <= ~wb; end
    v1 <= i_v & rst_n; c1 <= wc; v2 <= v1 & rst_n; c2 <= c1;
    for (int s = 0; s < 4; s++) begin
      for (int k = 0; k < 2; k++) h1[s][k] <= (i_d[s][2*k][30:0] > i_d[s][2*k+1][30:0]) ? i_d[s][2*k][30:0] : i_d[s][2*k+1][30:0];
      h2[s] <= (h1[s][0] > h1[s][1]) ? h1[s][0] : h1[s][1];
      if (v2) mx[c2[2:0]][s] <= (c2[8:3] == 0 || h2[s] > mx[c2[2:0]][s]) ? h2[s] : mx[c2[2:0]][s];
    end
    set_done <= v2 && (c2 == 9'd511) && rst_n;
    if (!rst_n) begin wc <= '0; wb <= 1'b0; end
  end
  // 127 / max = 127 * (1 / sqrt(max))^2 and max / 127 for the 32 blocks. The maxima are copied: the next set overwrites them.
  logic [30:0] mc [8][4]; logic [5:0] sc; logic sb;      // sc[5]: idle
  localparam int L_S = nc_func_pkg::LAT + 2 * FP_MUL;
  logic [31:0] a, rs, ri, is, dd; logic av, sv; logic [4:0] at, st; logic az, sz;
  always_ff @(posedge clk) begin
    if (set_done) begin mc <= mx; sc <= '0; sb <= ~wb; end
    else if (!sc[5]) sc <= sc + 6'd1;
    a <= {1'b0, mc[sc[4:2]][sc[1:0]]}; av <= !sc[5] && !set_done && rst_n; at <= sc[4:0]; az <= mc[sc[4:2]][sc[1:0]][30:23] == 0;
    if (!rst_n) sc <= 6'd32;
  end
  nc_func u_f (.clk, .f(2'd3), .a, .b(32'h3F800000), .r(rs));
  nc_fp_mul u_sq (.clk, .a(rs), .b(rs), .r(ri));
  nc_fp_mul u_is (.clk, .a(ri), .b(C127), .r(is));
  logic [31:0] ad;
  nc_dly #(.W(32), .N(L_S - FP_MUL)) u_ad (.clk, .d(a), .q(ad));
  nc_fp_mul u_d (.clk, .a(ad), .b(R127), .r(dd));
  nc_dly #(.W(1), .N(L_S)) u_sv (.clk, .d(av & rst_n), .q(sv));
  nc_dly #(.W(6), .N(L_S)) u_st (.clk, .d({az, at}), .q({sz, st}));
  logic [31:0] ism [2][8][4];                             // the scales of the next set arrive while this one is still leaving
  logic go; logic rb;
  always_ff @(posedge clk) begin
    if (sv) ism[sb][st[4:2]][st[1:0]] <= sz ? 32'd0 : is;
    d_v <= sv & rst_n; d_tok <= st[4:2]; d_s <= st[1:0]; d_d <= sz ? 32'd0 : dd;
    go <= sv && (st == 5'd31) && rst_n;
  end
  // out: 512 beats
  logic run; logic [8:0] rc; logic r1v, r2v, r1b; logic [8:0] r1c, r2c; logic [511:0] rq; logic [31:0] x2 [4][4], is2 [4];
  always_ff @(posedge clk) begin
    if (go) begin run <= 1'b1; rc <= '0; rb <= sb; end
    else if (run) begin rc <= rc + 9'd1; if (rc == 9'd511) run <= 1'b0; end
    r1v <= run & rst_n; r1c <= rc; r1b <= rb; rq <= m[{rb, rc}];
    r2v <= r1v & rst_n; r2c <= r1c; is2 <= ism[r1b][r1c[2:0]];
    for (int s = 0; s < 4; s++) for (int i = 0; i < 4; i++) x2[s][i] <= rq[32*(4*s+i) +: 32];
    if (!rst_n) run <= 1'b0;
  end
  logic pv; logic [8:0] pc;
  nc_dly #(.W(1), .N(FP_MUL)) u_pv (.clk, .d(r2v & rst_n), .q(pv));
  nc_dly #(.W(9), .N(FP_MUL)) u_pc (.clk, .d(r2c), .q(pc));
  for (genvar s = 0; s < 4; s++) for (genvar i = 0; i < 4; i++) begin : g_q
    logic [31:0] p;
    nc_fp_mul u (.clk, .a(x2[s][i]), .b(is2[s]), .r(p));
    always_ff @(posedge clk) o_q[s][i] <= fp2i8(p);
  end
  always_ff @(posedge clk) begin o_v <= pv & rst_n; o_tok <= pc[2:0]; o_beat <= pc[8:3]; end
endmodule
`default_nettype wire
