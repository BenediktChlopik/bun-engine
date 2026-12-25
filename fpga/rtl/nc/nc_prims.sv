// bun-engine new core (NC) - arithmetic primitives. In synthesis (NC_A10_DSP) the multipliers are Arria 10 DSP atoms, in simulation
// and for area estimates plain SystemVerilog with the same results and latencies. The atom instances have NOT been compiled in Quartus.
`default_nettype none

module nc_dly #(parameter int W = 1, parameter int N = 1) (input wire logic clk, input wire logic [W-1:0] d, output logic [W-1:0] q);
  if (N == 0) assign q = d;
  else begin : g
    logic [W-1:0] s [N];
    always_ff @(posedge clk) begin
      s[0] <= d;
      for (int i = 1; i < N; i++) s[i] <= s[i-1];
    end
    assign q = s[N-1];
  end
endmodule

// r = a * b, latency FP_MUL
module nc_fp_mul import nc_pkg::*; (input wire logic clk, input wire logic [31:0] a, b, output logic [31:0] r);
`ifdef NC_A10_DSP
  twentynm_fp_mac #(.operation_mode("sp_mult"), .ay_clock("0"), .az_clock("0"), .mult_pipeline_clock("0"), .output_clock("0"))
    u (.clk({2'b00, clk}), .ena(3'b111), .aclr(2'b00), .ay(a), .az(b), .resulta(r));
`else
  nc_dly #(.W(32), .N(FP_MUL)) u (.clk, .d(fp_mul(a, b)), .q(r));
`endif
endmodule

// r = a + b, latency FP_ADD
module nc_fp_add import nc_pkg::*; (input wire logic clk, input wire logic [31:0] a, b, output logic [31:0] r);
`ifdef NC_A10_DSP
  twentynm_fp_mac #(.operation_mode("sp_add"), .ax_clock("0"), .ay_clock("0"), .adder_input_clock("0"), .output_clock("0"))
    u (.clk({2'b00, clk}), .ena(3'b111), .aclr(2'b00), .ax(a), .ay(b), .resulta(r));
`else
  nc_dly #(.W(32), .N(FP_ADD)) u (.clk, .d(fp_add(a, b)), .q(r));
`endif
endmodule

// r = c + a * b (NEG: c - a * b), product and sum rounded separately, latency FP_MAD
module nc_fp_mad import nc_pkg::*; #(parameter bit NEG = 1'b0) (input wire logic clk, input wire logic [31:0] a, b, c, output logic [31:0] r);
`ifdef NC_A10_DSP
  twentynm_fp_mac #(.operation_mode("sp_mult_add"), .ax_clock("0"), .ay_clock("0"), .az_clock("0"), .mult_pipeline_clock("0"),
                    .ax_chainin_pl_clock("0"), .adder_input_clock("0"), .output_clock("0"))
    u (.clk({2'b00, clk}), .ena(3'b111), .aclr(2'b00), .ax(c), .ay({a[31] ^ NEG, a[30:0]}), .az(b), .resulta(r));
`else
  nc_dly #(.W(32), .N(FP_MAD)) u (.clk, .d(fp_add(c, fp_mul({a[31] ^ NEG, a[30:0]}, b))), .q(r));
`endif
endmodule

module nc_int2fp import nc_pkg::*; #(parameter int W = 32) (input wire logic clk, input wire logic signed [W-1:0] a, output logic [31:0] r);
  nc_dly #(.W(32), .N(FP_CNV)) u (.clk, .d(int2fp(32'(a))), .q(r));
endmodule

// Eight columns of two rows: FOUR 4b x 8b products per DSP block (two per 18x19 multiplier, two multipliers per block).
// The weights of both rows share the activation, so they share a multiplier: op = w1 * 2^14 + w0 needs 19 bits (18 overflow at
// w1 = -8). The packed products are added first and separated afterwards: |sum of 8| <= 8 * 8 * 127 = 8128 < 2^13. Latency 4.
module nc_mac_tile (
  input  wire logic               clk,
  input  wire logic [31:0]        w0, w1,        // 8 x signed 4 bit
  input  wire logic [63:0]        a,             // 8 x signed 8 bit, -127 .. 127
  output logic signed [13:0]      s0, s1
);
  logic signed [27:0] p [4];
  logic signed [28:0] q [2];
  logic signed [29:0] sum;
  for (genvar i = 0; i < 4; i++) begin : g
    wire logic signed [18:0] x0 = 19'($signed({w1[8*i +: 4], 14'd0})) + 19'($signed(w0[8*i +: 4]));
    wire logic signed [18:0] x1 = 19'($signed({w1[8*i+4 +: 4], 14'd0})) + 19'($signed(w0[8*i+4 +: 4]));
`ifdef NC_A10_DSP
    tf_dsp_sumof2 #(.XW(8), .YW(19), .RW(28)) u (.clk, .ax(a[16*i +: 8]), .ay(x0), .bx(a[16*i+8 +: 8]), .by(x1), .r(p[i]));
`else
    logic signed [18:0] y0, y1; logic signed [7:0] a0, a1;
    always_ff @(posedge clk) begin
      y0 <= x0; y1 <= x1; a0 <= a[16*i +: 8]; a1 <= a[16*i+8 +: 8];
      p[i] <= 28'(y0 * a0) + 28'(y1 * a1);
    end
`endif
  end
  always_ff @(posedge clk) begin
    q[0] <= 29'(p[0]) + 29'(p[1]);
    q[1] <= 29'(p[2]) + 29'(p[3]);
    sum  <= 30'(q[0]) + 30'(q[1]);
  end
  assign s0 = sum[13:0];
  assign s1 = sum[27:14] + 14'(sum[13]);           // undo the borrow of a negative lower sum
endmodule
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
`default_nettype wire
