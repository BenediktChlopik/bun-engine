// TritFabric new core (NC) - weight decoder for one phase (128 columns) of one DDR4 channel, in front of the multipliers. Latency DEC_LAT = 5.
//
// DDR4 is the limit of the whole design, so the weights are read exactly as ggml packs them and widened here. Nothing is lost:
//
//   format     words : phases    rows per phase    bits per weight in DDR4 (ggml)
//   Q4_K           2 : 1         2                 4.5    (4.5)
//   Q8_0           2 : 1         1                 9      (8.5)      scales as 16-bit integers times a common d
//   IQ3_XXS       11 : 8         2                 3.09   (3.0625)
//   IQ3_S         25 : 16        2                 3.52   (3.4375)
//   IQ4_XS         1 : 1         1                 4.5    (4.25)     16 levels that are not evenly spaced: looked up as 8-bit values
//   Q6_K           3 : 2         1                 6.75   (6.5625)
//
// 3-bit phase (from bit p * 784 / p * 880 of the unit; LSB first), columns 128h .. 128h + 127 of rows r and r + 1:
//   IQ3_XXS  per row 384 bits: 32 x 8 bit code book index, 4 x {scale[3:0], 4 x 7 sign bits}; then 16 bit d of row r + h
//   IQ3_S    per row 432 bits: 32 x 9 bit code book index, 128 sign bits, 4 x 4 bit scale;     then 16 bit d of row r + h
// A magnitude is 2l + 1 (l = 0 .. 7), so with its sign it is 2n + 1 with n = -8 .. 7: exactly the 4 bits of the multipliers.
// (The outermost level of IQ3_XXS is 15.5 instead of 15; nc_mvu_ch.sv adds the missing half.)
// Q4_K phase: 2 words, one per row: 128 x (q - 8), 4 x {lm[5:0], ls[5:0]}, d in half 0 / dmin in half 1.
// Q8_0 phase: 2 words: low nibbles - 8 with 4 x scale[7:0], high nibbles with 4 x scale[15:8]; d in half 0.
// IQ4_XS phase: 1 word: 128 x 4 bit, 4 x {0, scale[5:0]}, d in half 0.
// Q6_K phase (from bit 880h of the 3 words): 128 x 6 bit (q - 32), 8 x signed 8 bit scale, d in half 0.
`default_nettype none
module nc_dec import nc_pkg::*; (
  input  wire logic          clk,
  input  wire logic [2:0]    fmt,
  input  wire logic [3:0]    ph,                 // phase within the unit
  input  wire logic [1727:0] win,                // 3 consecutive words from fmt_word(ph) on
  output half_t              o
);
  // ---- alignment in two steps: 0 .. 224, then 0 / 208 / 304 / 416 ------------------------------------------------------------------------
  logic [2:0] f1, f2; logic [1:0] c1; logic [1199:0] a1; logic [879:0] a2; logic [1151:0] raw1, raw2;
  logic [7:0] fine; logic [1:0] coarse;
  always_comb begin
    fine = '0; coarse = '0;
    if (fmt == F_IQ3S) begin fine = {ph[3:1], 5'd0}; coarse = {ph[0], 1'b0}; end
    else if (fmt == F_Q6K) coarse = {ph[0], 1'b0};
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
  logic [2:0] f4; logic [1151:0] raw4; logic [255:0] sg4; logic [31:0] sc4; logic [15:0] d4; logic [767:0] lv; logic [847:0] q6;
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
  nc_dly #(.W(848), .N(2)) u_q6 (.clk, .d(a2[847:0]), .q(q6));
  // ---- output register ---------------------------------------------------------------------------------------------------------------------------
  function automatic logic [7:0] nl4(input logic [3:0] q);                         // ggml: kvalues_iq4nl
    case (q)
      4'd0: return -8'sd127; 4'd1: return -8'sd104; 4'd2: return -8'sd83; 4'd3: return -8'sd65; 4'd4: return -8'sd49; 4'd5: return -8'sd35; 4'd6: return -8'sd22;
      4'd7: return -8'sd10; 4'd8: return 8'sd1; 4'd9: return 8'sd13; 4'd10: return 8'sd25; 4'd11: return 8'sd38; 4'd12: return 8'sd53; 4'd13: return 8'sd69;
      4'd14: return 8'sd89; default: return 8'sd113;
    endcase
  endfunction
  half_t n;
  always_comb begin
    n = '0;
    case (f4)
      F_IQ3XXS, F_IQ3S: begin
        for (int j = 0; j < 128; j++) begin
          n.n0[4*j +: 4] = {sg4[j], lv[3*j +: 3] ^ {3{sg4[j]}}};
          n.n1[4*j +: 4] = {sg4[128 + j], lv[384 + 3*j +: 3] ^ {3{sg4[128 + j]}}};
        end
        for (int b = 0; b < 4; b++) begin n.lsa[b] = {4'd0, sc4[4*b +: 4], 1'b1}; n.lsb[b] = {4'd0, sc4[16 + 4*b +: 4], 1'b1}; end      // 2s + 1
        n.da = d4; n.db = d4;
      end
      F_IQ4XS: begin
        for (int j = 0; j < 128; j++) {n.n1[4*j +: 4], n.n0[4*j +: 4]} = nl4(raw4[4*j +: 4]) ^ 8'h08;
        for (int b = 0; b < 4; b++) n.lsa[b] = {{4{~raw4[517 + 12*b]}}, raw4[512 + 12*b +: 5]};                                        // - 32
        n.da = raw4[575:560];
      end
      F_Q6K: begin
        for (int j = 0; j < 128; j++) begin n.n0[4*j +: 4] = q6[6*j +: 4] ^ 4'h8; n.n1[4*j +: 4] = {{2{q6[6*j + 5]}}, q6[6*j + 4 +: 2]}; end
        for (int b = 0; b < 4; b++) begin n.lsa[b] = {q6[768 + 16*b + 7], q6[768 + 16*b +: 8]}; n.lsb[b] = {q6[776 + 16*b + 7], q6[776 + 16*b +: 8]}; end
        n.da = q6[847:832];
      end
      default: begin
        n.n0 = raw4[511:0]; n.n1 = raw4[576 +: 512];
        for (int b = 0; b < 4; b++) begin
          n.lsa[b] = (f4 == F_Q8) ? {1'b0, raw4[512 + 12*b +: 8]} : {3'd0, raw4[512 + 12*b +: 6]};
          n.lsb[b] = (f4 == F_Q8) ? {1'b0, raw4[1088 + 12*b +: 8]} : {3'd0, raw4[1088 + 12*b +: 6]};
          n.lma[b] = (f4 == F_Q8) ? 6'd0 : raw4[518 + 12*b +: 6];
          n.lmb[b] = (f4 == F_Q8) ? 6'd0 : raw4[1094 + 12*b +: 6];
        end
        n.da = raw4[575:560]; n.db = raw4[1151:1136];
      end
    endcase
  end
  always_ff @(posedge clk) o <= n;
endmodule
`default_nettype wire
