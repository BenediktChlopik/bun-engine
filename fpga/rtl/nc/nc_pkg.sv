// TritFabric new core (NC) - shared parameters and IEEE-754 binary32 helpers. Design: fpga/rtl/nc/README.md
//
// FP32 here follows the Arria 10 floating-point DSP: round to nearest even after the multiplier AND after the adder
// (not fused), subnormal inputs and results are zero.
`ifndef NC_PKG_SV
`define NC_PKG_SV
package nc_pkg;
  localparam int TOK     = 8;    // tokens computed per pass over the weights
  localparam int COLS    = 128;  // columns per cycle and row
  localparam int GROUP   = 8;    // cycles between two blocks of the same row (> latency of the accumulator loop)
  localparam int FP_MUL  = 3;    // latencies of nc_fp_mul / nc_fp_add / nc_fp_mad / nc_int2fp
  localparam int FP_ADD  = 3;
  localparam int FP_MAD  = 4;
  localparam int FP_CNV  = 3;

  function automatic logic [31:0] fp_mul(input logic [31:0] a, input logic [31:0] b);
    logic s; logic [47:0] p; logic signed [10:0] e; logic [23:0] m; logic g, st; logic [24:0] r;
    s = a[31] ^ b[31];
    if (a[30:23] == 0 || b[30:23] == 0) return {s, 31'd0};
    if (a[30:23] == 8'hFF || b[30:23] == 8'hFF) return {s, 8'hFF, 23'd0};
    p = {24'd0, 1'b1, a[22:0]} * {24'd0, 1'b1, b[22:0]};
    e = $signed({3'b0, a[30:23]}) + $signed({3'b0, b[30:23]}) - 11'sd127;
    if (p[47]) begin m = p[47:24]; g = p[23]; st = |p[22:0]; e = e + 11'sd1; end
    else       begin m = p[46:23]; g = p[22]; st = |p[21:0]; end
    r = {1'b0, m} + 25'((g & (st | m[0])) ? 1 : 0);
    if (r[24]) begin r = r >> 1; e = e + 11'sd1; end
    if (e <= 0) return {s, 31'd0};
    if (e >= 255) return {s, 8'hFF, 23'd0};
    return {s, e[7:0], r[22:0]};
  endfunction

  function automatic logic [31:0] fp_add(input logic [31:0] a, input logic [31:0] b);
    logic [31:0] x, y; logic [7:0] d; logic [49:0] mx, my, sum; logic signed [10:0] e; logic s; int lz; logic [24:0] r; logic g, st;
    if (a[30:23] == 0) a = {a[31], 31'd0};
    if (b[30:23] == 0) b = {b[31], 31'd0};
    if (a[30:0] >= b[30:0]) begin x = a; y = b; end else begin x = b; y = a; end
    if (x[30:23] == 8'hFF) return x;
    if (y[30:23] == 0) return (x[30:23] == 0) ? {a[31] & b[31], 31'd0} : x;
    d = x[30:23] - y[30:23];
    mx = {1'b0, 1'b1, x[22:0], 25'd0};
    my = {1'b0, 1'b1, y[22:0], 25'd0};
    if (d > 8'd49) my = 50'd1;                       // only a sticky bit is left
    else begin
      st = 1'b0;
      for (int i = 0; i < 50; i++) if (8'(i) < d && my[i]) st = 1'b1;
      my = (my >> d) | 50'(st);
    end
    s = x[31];
    sum = (x[31] == y[31]) ? mx + my : mx - my;
    if (sum == 0) return 32'd0;
    lz = 0;
    for (int i = 0; i < 50; i++) if (sum[i]) lz = 49 - i;
    e = $signed({3'b0, x[30:23]}) + 11'sd1 - 11'(lz);
    sum = sum << lz;
    g = sum[25]; st = |sum[24:0];
    r = {1'b0, sum[49:26]} + 25'((g & (st | sum[26])) ? 1 : 0);
    if (r[24]) begin r = r >> 1; e = e + 11'sd1; end
    if (e <= 0) return {s, 31'd0};
    if (e >= 255) return {s, 8'hFF, 23'd0};
    return {s, e[7:0], r[22:0]};
  endfunction

  function automatic logic [31:0] int2fp(input logic signed [31:0] v);
    logic s; logic [31:0] m; int lz; logic [24:0] r; logic [8:0] e;
    s = v[31];
    m = s ? 32'(-v) : 32'(v);
    if (m == 0) return 32'd0;
    lz = 0;
    for (int i = 0; i < 32; i++) if (m[i]) lz = 31 - i;
    m = m << lz;
    e = 9'(158 - lz);
    r = {1'b0, m[31:8]} + 25'((m[7] & ((|m[6:0]) | m[8])) ? 1 : 0);
    if (r[24]) begin r = r >> 1; e = e + 9'd1; end
    return {s, e[7:0], r[22:0]};
  endfunction

  // fp16 scale of a weight block -> fp32 (block scales are never subnormal in fp32; fp16 subnormals are kept)
  function automatic logic [31:0] half2fp(input logic [15:0] h);
    logic [9:0] m; int k;
    if (h[14:10] == 5'd31) return {h[15], 8'hFF, 23'd0};
    if (h[14:10] != 0) return {h[15], 8'(h[14:10]) + 8'd112, h[9:0], 13'd0};
    if (h[9:0] == 0) return {h[15], 31'd0};
    k = 0;
    for (int i = 0; i < 10; i++) if (h[i]) k = 10 - i;
    m = 10'(h[9:0] << k);
    return {h[15], 8'(113 - k), m, 13'd0};
  endfunction

  // ---- shared-exponent fixed point (18 bit) for long dot products: two 18x19 multipliers fit one DSP block ----------------------
  // x -> m with x ~ m * 2^(emax - 127 - 16), |m| < 2^17, round to nearest (ties away from zero); emax >= exponent of x
  function automatic logic signed [17:0] fp2m18(input logic [31:0] x, input logic [7:0] emax);
    logic [7:0] d; logic [25:0] m; logic [17:0] r;
    d = emax - x[30:23];
    if (x[30:23] == 0 || d > 8'd18) return 18'sd0;
    m = {1'b1, x[22:0], 2'b0} >> d;                  // 26 bits, the result is m / 2^9
    r = {1'b0, m[25:9]} + 18'(m[8]);
    if (r[17]) r = 18'h1FFFF;
    return x[31] ? -$signed(r) : $signed(r);
  endfunction

  // v * 2^e -> fp32, round to nearest even
  function automatic logic [31:0] int2fpe(input logic signed [41:0] v, input logic signed [10:0] e);
    logic s; logic [41:0] m; int lz; logic [24:0] r; logic signed [11:0] x;
    s = v[41];
    m = s ? 42'(-v) : 42'(v);
    if (m == 0) return 32'd0;
    lz = 0;
    for (int i = 0; i < 42; i++) if (m[i]) lz = 41 - i;
    m = m << lz;
    x = 12'(e) + 12'sd168 - 12'(lz);                 // exponent of bit 41
    r = {1'b0, m[41:18]} + 25'((m[17] & ((|m[16:0]) | m[18])) ? 1 : 0);
    if (r[24]) begin r = r >> 1; x = x + 12'sd1; end
    if (x <= 0) return {s, 31'd0};
    if (x >= 255) return {s, 8'hFF, 23'd0};
    return {s, x[7:0], r[22:0]};
  endfunction

  // x (|x| <= 1) -> 1.17 fixed point; +1 saturates to 1 - 2^-17
  function automatic logic signed [17:0] fp2q17(input logic [31:0] x);
    if (x[30:23] > 8'd126) return x[31] ? -18'sd131071 : 18'sd131071;
    return fp2m18(x, 8'd126);
  endfunction

  // fp32 -> integer, round to nearest even, saturated to +-127
  function automatic logic signed [7:0] fp2i8(input logic [31:0] x);
    logic [31:0] m; logic [7:0] q; logic [4:0] sh;
    if (x[30:23] >= 8'd134) return x[31] ? -8'sd127 : 8'sd127;       // >= 128
    if (x[30:23] < 8'd126) return 8'sd0;                             // < 0.5
    sh = 5'(8'd134 - x[30:23]);                                      // 1 .. 8
    m = {1'b1, x[22:0], 8'd0} >> sh;                                 // integer part in [31:24]
    q = m[31:24] + 8'(m[23] & ((|m[22:0]) | m[24]));
    if (q > 8'd127) q = 8'd127;
    return x[31] ? -$signed(q) : $signed(q);
  endfunction

  // ---- weight formats of the matrix unit (nc_dec.sv) --------------------------------------------------------------------------------
  typedef enum logic [2:0] {F_Q4K = 3'd0, F_Q8 = 3'd1, F_IQ3XXS = 3'd2, F_IQ3S = 3'd3, F_IQ4XS = 3'd4, F_Q6K = 3'd5} fmt_e;
  localparam int DEC_LAT = 5;
  // one row per half block (8-bit products) instead of two
  function automatic logic fmt_wide(input logic [2:0] f); return f == F_Q8 || f == F_IQ4XS || f == F_Q6K; endfunction
  // A half block (128 columns of one or two rows) is one "phase". 8 phases are a unit (IQ3_S: 16) of fmt_unit() words.
  function automatic logic [4:0] fmt_unit(input logic [2:0] f);
    case (f)
      F_IQ3XXS: return 5'd11;
      F_IQ3S:   return 5'd25;
      F_IQ4XS:  return 5'd8;
      F_Q6K:    return 5'd12;
      default:  return 5'd16;
    endcase
  endfunction
  function automatic logic [4:0] fmt_word(input logic [2:0] f, input logic [3:0] p);    // first word of phase p in its unit
    case (f)
      F_IQ3XXS: return 5'((14'(p[2:0]) * 14'd49) / 14'd36);          // bit p * 784
      F_IQ3S:   return 5'((14'(p) * 14'd55) / 14'd36);               // bit p * 880
      F_IQ4XS:  return {2'b00, p[2:0]};
      F_Q6K:    return 5'(p[2:1]) * 5'd3 + 5'(p[0]);
      default:  return {1'b0, p[2:0], 1'b0};
    endcase
  endfunction
  function automatic logic [1:0] fmt_need(input logic [2:0] f, input logic [3:0] p);    // words from there on
    case (f)
      F_IQ3XXS: return (p[2:0] == 3'd2 || p[2:0] == 3'd5) ? 2'd3 : 2'd2;
      F_IQ3S:   return p[0] ? 2'd3 : 2'd2;
      F_IQ4XS:  return 2'd1;
      default:  return 2'd2;
    endcase
  endfunction
  // a decoded phase as the multipliers want it: two rows (wide: low and high nibbles of one row)
  typedef struct packed {
    logic [511:0]    n1, n0;                                          // 128 x signed 4 bit
    logic [3:0][8:0] lsb, lsa;                                        // signed factors of the 32-column sub-blocks (Q6_K: of 16 columns)
    logic [3:0][5:0] lmb, lma;
    logic [15:0]     db, da;                                          // fp16
  } half_t;

  // ---- one matrix (nc_mvu.sv) -----------------------------------------------------------------------------------------------------------
  typedef struct packed {
    logic [2:0]      fmt;
    logic            x2;                                              // two phases per cycle, for at most one token of every pair (p, p + 4)
    logic [5:0]      n_blk;                                           // 256-column blocks per row (IQ3_S: even)
    logic [12:0]     n_grp;                                           // groups of 8 rows (wide formats: 4) per channel
    logic [3:0]      sel;                                             // x2: pair p computes token {sel[p], p}
    logic [7:0]      en;                                              // tokens that want the result
    logic [7:0]      old;                                             // tokens whose result is added to what the result memory holds
    logic            mem, strm;                                       // where the results go: result memory, stream
    logic            fence;                                           // wait for fence_ok before the first cycle
    logic [7:0][7:0] line;                                            // first activation line of every token
    logic [8:0]      obase;                                           // first row / 8 in the result memory
    logic [9:0]      tag;
  } job_t;
endpackage
`endif
