// TritFabric new core (NC) - weight decoder of one DDR4 channel, in front of the multipliers (nc_mvu_ch.sv). Latency DEC_LAT = 5.
//
// The multipliers want 256 weights of 4 bit per cycle. DDR4 delivers about 1.27 words of 72 bytes per cycle at 200 MHz: 144 weights of Q4_K,
// but 188 of IQ3_XXS. So the 3-bit formats of ggml are read as they are and widened here. Nothing is lost:
//
//   format     words : cycles   weights per cycle    bits per weight in DDR4 (ggml)
//   Q4_K           2 : 1        2 rows x 128         4.5    (4.5)
//   NC8            2 : 1        1 row  x 128         9      (-)       8-bit weights, low and high nibbles
//   IQ3_XXS       11 : 8        2 rows x 128         3.09   (3.0625)
//   IQ3_S         25 : 16       2 rows x 128         3.52   (3.4375)
//   IQ4_XS         1 : 1        1 row  x 128         4.5    (4.25)    16 levels that are not evenly spaced: looked up as 8-bit values
//
// 3-bit cycle (from bit p * 784 / p * 880 of the unit; LSB first), columns 128h .. 128h + 127 of rows r and r + 1:
//   IQ3_XXS  per row 384 bits: 32 x 8 bit code book index, 4 x {scale[3:0], 4 x 7 sign bits}; then 16 bit d of row r + h
//   IQ3_S    per row 432 bits: 32 x 9 bit code book index, 128 sign bits, 4 x 4 bit scale;     then 16 bit d of row r + h
// A magnitude is 2l + 1 (l = 0 .. 7), so with its sign it is 2n + 1 with n = -8 .. 7: exactly the 4 bits of the multipliers.
// (The outermost level of IQ3_XXS is 15.5 instead of 15; nc_mvu_ch.sv adds the missing half.)
// IQ4_XS word: 128 x 4 bit, 4 x {0, scale[5:0]}, d.
`default_nettype none
module nc_dec import nc_pkg::*; (
  input  wire logic          clk,
  input  wire logic [2:0]    fmt,
  input  wire logic [3:0]    ph,                 // cycle within the unit (3-bit formats)
  input  wire logic [2303:0] win,                // 4 consecutive words from fmt_word(ph) on
  output logic [575:0]       w0, w1              // as nc_mvu_ch.sv wants them
);
  // ---- alignment in two steps: 0 .. 224, then 0 / 208 / 304 / 416 ------------------------------------------------------------------------
  logic [2:0] f1, f2; logic [1:0] c1; logic [1199:0] a1; logic [879:0] a2; logic [1151:0] raw1, raw2;
  logic [7:0] fine; logic [1:0] coarse;
  always_comb begin
    fine = '0; coarse = '0;
    if (fmt == F_IQ3S) begin fine = {ph[3:1], 5'd0}; coarse = {1'b0, ph[0]} << 1; end
    else case (ph[2:0])
      3'd0: ;
      3'd1: coarse = 2'd1;
      3'd2: coarse = 2'd3;
      3'd3: fine = 8'd48;
      3'd4: begin fine = 8'd48; coarse = 2'd1; end
      3'd5: begin fine = 8'd48; coarse = 2'd3; end
      3'd6: fine = 8'd96;
      3'd7: begin fine = 8'd96; coarse = 2'd1; end
    endcase
  end
  always_ff @(posedge clk) begin
    f1 <= fmt; c1 <= coarse; raw1 <= win[1151:0];
    case (fine)
      8'd32:  a1 <= win[32 +: 1200];
      8'd48:  a1 <= win[48 +: 1200];
      8'd64:  a1 <= win[64 +: 1200];
      8'd96:  a1 <= win[96 +: 1200];
      8'd128: a1 <= win[128 +: 1200];
      8'd160: a1 <= win[160 +: 1200];
      8'd192: a1 <= win[192 +: 1200];
      8'd224: a1 <= win[224 +: 1200];
      default: a1 <= win[0 +: 1200];
    endcase
    f2 <= f1; raw2 <= raw1;
    case (c1)
      2'd1: a2 <= 880'(a1[208 +: 784]);
      2'd2: a2 <= a1[304 +: 880];
      2'd3: a2 <= 880'(a1[416 +: 784]);
      default: a2 <= a1[879:0];
    endcase
  end
  // ---- code book (2 cycles), signs and scales alongside ----------------------------------------------------------------------------------------
  logic [2:0] f4; logic [1151:0] raw4; logic [255:0] sg4; logic [31:0] sc4; logic [15:0] d4; logic [767:0] lv;
  logic [255:0] sg2; logic [31:0] sc2; logic [15:0] d2;
  wire logic s2 = (f2 == F_IQ3S);
  for (genvar r = 0; r < 2; r++) begin : g_r
    for (genvar b = 0; b < 4; b++) begin : g_b
      wire logic [31:0] x = a2[384*r + 256 + 32*b +: 32];
      for (genvar l = 0; l < 4; l++) begin : g_l
        assign sg2[128*r + 32*b + 8*l +: 8] = s2 ? a2[432*r + 288 + 32*b + 8*l +: 8] : {^x[7*l +: 7], x[7*l +: 7]};
      end
      assign sc2[16*r + 4*b +: 4] = s2 ? a2[432*r + 416 + 4*b +: 4] : x[31:28];
    end
    for (genvar k = 0; k < 16; k++) begin : g_k
      wire logic [9:0] ia = s2 ? {1'b1, a2[432*r + 18*k +: 9]} : {2'b00, a2[384*r + 16*k +: 8]};
      wire logic [9:0] ib = s2 ? {1'b1, a2[432*r + 18*k + 9 +: 9]} : {2'b00, a2[384*r + 16*k + 8 +: 8]};
      nc_grid_rom u (.clk, .a(ia), .b(ib), .qa(lv[384*r + 24*k +: 12]), .qb(lv[384*r + 24*k + 12 +: 12]));
    end
  end
  assign d2 = s2 ? a2[879:864] : a2[783:768];
  nc_dly #(.W(3), .N(2)) u_f (.clk, .d(f2), .q(f4));
  nc_dly #(.W(1152), .N(2)) u_raw (.clk, .d(raw2), .q(raw4));
  nc_dly #(.W(304), .N(2)) u_sg (.clk, .d({sg2, sc2, d2}), .q({sg4, sc4, d4}));
  // ---- output register ---------------------------------------------------------------------------------------------------------------------------
  // IQ4_XS: value of the level, negated if the scale (6 bit - 32) is negative
  function automatic logic [7:0] nl4(input logic [3:0] q, input logic neg);
    logic signed [7:0] v;
    case (q)
      4'd0: v = -8'sd127; 4'd1: v = -8'sd104; 4'd2: v = -8'sd83; 4'd3: v = -8'sd65; 4'd4: v = -8'sd49; 4'd5: v = -8'sd35; 4'd6: v = -8'sd22; 4'd7: v = -8'sd10;
      4'd8: v = 8'sd1; 4'd9: v = 8'sd13; 4'd10: v = 8'sd25; 4'd11: v = 8'sd38; 4'd12: v = 8'sd53; 4'd13: v = 8'sd69; 4'd14: v = 8'sd89; default: v = 8'sd113;
    endcase
    return neg ? -v : v;
  endfunction
  logic [1151:0] o;
  always_comb begin
    o = raw4;
    if (f4 == F_IQ3XXS || f4 == F_IQ3S) begin
      o = '0;
      for (int r = 0; r < 2; r++) begin
        for (int j = 0; j < 128; j++) o[576*r + 4*j +: 4] = {sg4[128*r + j], lv[384*r + 3*j +: 3] ^ {3{sg4[128*r + j]}}};
        for (int b = 0; b < 4; b++) o[576*r + 512 + 12*b +: 6] = {1'b0, sc4[16*r + 4*b +: 4], 1'b1};           // 2s + 1
        o[576*r + 560 +: 16] = d4;
      end
    end else if (f4 == F_IQ4XS) begin
      o = '0;
      for (int b = 0; b < 4; b++) begin
        for (int j = 32*b; j < 32*b + 32; j++) {o[576 + 4*j +: 4], o[4*j +: 4]} = nl4(raw4[4*j +: 4], ~raw4[517 + 12*b]) ^ 8'h08;
        o[512 + 12*b +: 6] = raw4[517 + 12*b] ? {1'b0, raw4[512 + 12*b +: 5]} : 6'd32 - {1'b0, raw4[512 + 12*b +: 5]};
      end
      o[575:560] = raw4[575:560];
    end
  end
  always_ff @(posedge clk) {w1, w0} <= o;
endmodule
`default_nettype wire
