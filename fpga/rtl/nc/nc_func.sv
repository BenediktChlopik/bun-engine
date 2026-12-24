// TritFabric new core (NC) - one lane of r = f(a) * b, one result per cycle, latency NC_FUNC_LAT.
//   f = 0 sigmoid, 1 softplus, 2 exp (a <= 0), 3 1/sqrt (a > 0).   SiLU: f = 0, b = a.   Gate: f = 0, b = the gated value.
// Quadratic pieces in fixed point (scripts/gen_nc_func_rom.py); FULL = 0 has only the sigmoid table (for the many gate lanes).
`default_nettype none
package nc_func_pkg;
  localparam int LAT = 15;
endpackage
module nc_func import nc_pkg::*; #(parameter bit FULL = 1'b1) (
  input  wire logic        clk,
  input  wire logic [1:0]  f,
  input  wire logic [31:0] a, b,
  output logic [31:0]      r
);
  // a -> x = a + 16 in Q5.20, clamped to [0, 32)
  logic [1:0] f1, f2; logic [31:0] a1, a2; logic [25:0] m1; logic neg1, big1; logic [24:0] x2; logic lo2, hi2;
  always_ff @(posedge clk) begin
    f1 <= FULL ? f : 2'd0; a1 <= a; neg1 <= a[31];
    big1 <= a[30:23] >= 8'd131;                                                    // |a| >= 16
    m1 <= 26'((27'(27'({1'b1, a[22:0], 2'b00}) >> (8'd131 - a[30:23])) + 27'd1) >> 1);          // round(|a| * 2^20), |a| < 16
    if (a[30:23] < 8'd105) m1 <= 26'd0;
    f2 <= f1; a2 <= a1;
    lo2 <= neg1 && big1; hi2 <= !neg1 && big1;
    if (big1) x2 <= neg1 ? '0 : '1;
    else x2 <= neg1 ? 25'(26'h1000000 - m1) : 25'(26'h1000000 + m1);
  end
  // table address and position in the piece
  wire logic odd = ~a2[23];                                                        // of the exponent without bias
  wire logic signed [9:0] e2 = 10'($signed({2'b00, a2[30:23]})) - 10'sd127;
  logic [10:0] ad; logic signed [15:0] u3; logic [68:0] q; logic signed [8:0] k3; logic lo3, hi3;
  always_ff @(posedge clk) begin
    lo3 <= lo2; hi3 <= hi2 || (f2 == 2'd2 && (x2[24] || !a2[31]));
    k3 <= '0;
    case (f2)
      2'd3: begin                                                                  // a = m 2^(2k), m in [1, 4)
        ad <= {3'b110, odd, a2[22:16]};
        u3 <= {~a2[15], a2[14:0]};
        k3 <= 9'(e2 >>> 1);
        lo3 <= 1'b0; hi3 <= 1'b0;
      end
      2'd2: begin ad <= {2'b10, x2[23:15]}; u3 <= {~x2[14], x2[13:0], 1'b0}; end
      default: begin ad <= {1'b0, f2[0], x2[24:16]}; u3 <= {~x2[15], x2[14:0]}; end
    endcase
  end
  nc_func_rom #(.FULL(FULL)) u_rom (.clk, .a(ad), .q);
  // y = C0 + u (C1 + u C2)
  logic signed [15:0] u5, u6, u7; logic [30:0] c0_6, c0_7, c0_8, c0_9; logic signed [21:0] c1_6; logic signed [31:0] p6; logic signed [22:0] s7; logic signed [38:0] p8; logic signed [32:0] y9;
  nc_dly #(.W(16), .N(2)) u_u (.clk, .d(u3), .q(u5));
  always_ff @(posedge clk) begin
    p6 <= u5 * $signed(q[15:0]); c1_6 <= $signed(q[37:16]); c0_6 <= q[68:38]; u6 <= u5;
    s7 <= 23'(c1_6) + 23'((p6 + 32'sd16384) >>> 15); c0_7 <= c0_6; u7 <= u6;
    p8 <= u7 * s7; c0_8 <= c0_7;
    y9 <= $signed({2'b00, c0_8}) + 33'((p8 + 39'sd16384) >>> 15);
  end
  logic signed [8:0] k9; logic lo9, hi9; logic [1:0] f9; logic [31:0] a9, y12, a12, b12; logic lo12, hi12; logic [1:0] f12;
  nc_dly #(.W(9), .N(6)) u_k (.clk, .d(k3), .q(k9));
  nc_dly #(.W(32), .N(FP_CNV)) u_c (.clk, .d(int2fpe(42'(y9), -11'sd26 - 11'(k9))), .q(y12));
  nc_dly #(.W(2), .N(9)) u_lh (.clk, .d({lo3, hi3}), .q({lo12, hi12}));
  nc_dly #(.W(2), .N(10)) u_f (.clk, .d(f2), .q(f12));
  nc_dly #(.W(32), .N(10)) u_a (.clk, .d(a2), .q(a12));
  nc_dly #(.W(32), .N(12)) u_b (.clk, .d(b), .q(b12));
  // outside the tables: 0 on the left; on the right 1 (sigmoid, exp) or a (softplus)
  wire logic [31:0] y = lo12 ? 32'd0 : hi12 ? (f12 == 2'd1 ? a12 : 32'h3F800000) : y12;
  nc_fp_mul u_m (.clk, .a(y), .b(b12), .r);
endmodule
`default_nettype wire
