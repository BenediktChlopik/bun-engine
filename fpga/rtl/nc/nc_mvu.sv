// TritFabric new core (NC) - matrix-vector unit: Y = W * X for up to 8 vectors in ONE pass over the weights.
// Activation banks (one per token), issue logic, both DDR4 channels in lockstep, result memory. Channel c computes its own rows.
`default_nettype none
module nc_mvu import nc_pkg::*; #(
  parameter int ACT_AW = 6,            // activation lines per token: 2 per 256 columns (6: 8,192 columns)
  parameter int OUT_AW = 12            // result words per token bank (12: 4,096 rows per channel at 8 tokens)
) (
  input  wire logic           clk,
  input  wire logic           rst_n,
  // activation lines (layout of tf_act_loader: 128 x int8, fp32 scale, 8 x int16 sums of 16)
  input  wire logic           aw_v,
  input  wire logic [2:0]     aw_tok,
  input  wire logic [ACT_AW-1:0] aw_line,
  input  wire logic [1183:0]  aw_data,
  // job
  input  wire logic           start,
  input  wire logic [2:0]     fmt,         // nc_pkg::fmt_e
  input  wire logic [5:0]     n_blk,       // 256-column blocks per row (1 .. 32; IQ3_S: even)
  input  wire logic [15:0]    n_grp,       // row groups per channel (8 rows; NC8, IQ4_XS: 4 rows)
  input  wire logic [31:0]    ring_base [2],
  output logic                busy,
  output logic                done,        // pulse: the last result is in the result memory
  // DDR4 ring (ddr_burst_streamer)
  input  wire logic [31:0]    avail    [2],
  output logic                win_req  [2],
  output logic [31:0]         win_base [2],
  input  wire logic           win_valid[2],
  input  wire logic [2303:0]  win_data [2],
  output logic [31:0]         rel      [2],
  // results: rows r .. r+7 (r a multiple of 8) of token t, latency 3
  input  wire logic           or_re,
  input  wire logic           or_ch,
  input  wire logic [2:0]     or_tok,
  input  wire logic [OUT_AW-1:0] or_row8,  // r / 8
  output logic [255:0]        or_data
);
  // ---- issue -----------------------------------------------------------------------------------------------------------------
  logic run, h; logic [2:0] fm;
  wire logic m8 = fmt_wide(fm), m3 = (fm == F_IQ3XXS) || (fm == F_IQ3S), is_s = (fm == F_IQ3S);
  logic [3:0] ph;                                 // cycle within a unit of the 3-bit formats
  logic [31:0] uptr;                              // its first word
  logic [1:0] pair;
  logic [5:0] blk;
  logic [15:0] grp;
  logic [31:0] ptr; logic [1:0] need;             // first word of this cycle (the same in both channels), words it needs
  logic [31:0] have [2];
  logic ok;
  always_ff @(posedge clk) begin
    for (int c = 0; c < 2; c++) have[c] <= avail[c] - ring_base[c];
  end
  logic [31:0] ptr_n; logic [1:0] need_n; logic [3:0] ph_n; logic [31:0] uptr_n;
  always_comb begin
    ph_n = ph + 4'd1; uptr_n = uptr; ptr_n = ptr + (fm == F_IQ4XS ? 32'd1 : 32'd2); need_n = need;
    if (m3) begin
      if (is_s ? ph == 4'd15 : ph == 4'd7) begin ph_n = '0; uptr_n = uptr + (is_s ? 32'd25 : 32'd11); end
      ptr_n = uptr_n + 32'(fmt_word(is_s, ph_n)); need_n = fmt_need(is_s, ph_n);
    end
  end
  always_comb ok = run && $signed(have[0] - ptr) >= $signed(32'(need)) && $signed(have[1] - ptr) >= $signed(32'(need));
  wire logic last_blk = (blk == n_blk - 6'd1);
  wire logic last = h && (pair == 2'd3) && last_blk && (grp == n_grp - 16'd1);
  always_ff @(posedge clk) begin
    if (start) begin
      run <= 1'b1; h <= 1'b0; pair <= '0; blk <= '0; grp <= '0; ptr <= '0; fm <= fmt; ph <= '0; uptr <= '0; need <= (fmt == F_IQ4XS) ? 2'd1 : 2'd2;
    end else if (ok) begin
      ptr <= ptr_n; need <= need_n; ph <= ph_n; uptr <= uptr_n;
      h <= ~h;
      if (h) begin
        pair <= pair + 2'd1;
        if (pair == 2'd3) begin
          blk <= last_blk ? 6'd0 : blk + 6'd1;
          if (last_blk) grp <= grp + 16'd1;
        end
      end
      if (last) run <= 1'b0;
    end
    if (!rst_n) run <= 1'b0;
  end
  // rows of the pair within the channel
  logic [15:0] row;
  always_comb row = m8 ? {grp[13:0], pair} : {grp[12:0], pair, 1'b0};

  // request registers, then 3 cycles of ring latency, then one register, then the decoder: data at issue + 10
  localparam int L_IN = 5 + DEC_LAT;
  logic q_v;
  logic [31:0] q_ptr;
  always_ff @(posedge clk) begin
    q_v <= ok & rst_n;
    q_ptr <= ptr;
    // words below q_ptr were requested earlier. Only with a request: between two jobs ring_base is new and q_ptr old, their sum would free
    // words that nobody has read
    if (q_v) for (int c = 0; c < 2; c++) rel[c] <= ring_base[c] + q_ptr;
    if (!rst_n) for (int c = 0; c < 2; c++) rel[c] <= '0;
  end
  for (genvar c = 0; c < 2; c++) begin : g_rq
    assign win_req[c]  = q_v;
    assign win_base[c] = ring_base[c] + q_ptr;
  end

  // ---- activation banks --------------------------------------------------------------------------------------------------------
  logic [1183:0] al [TOK]; logic a_re; logic [ACT_AW-1:0] a_ra;
  nc_dly #(.W(1), .N(L_IN - 5)) u_are (.clk, .d(ok & rst_n), .q(a_re));
  nc_dly #(.W(ACT_AW), .N(L_IN - 5)) u_ara (.clk, .d(ACT_AW'({blk, h})), .q(a_ra));
  for (genvar t = 0; t < TOK; t++) begin : g_a
    logic [1183:0] rd, r1;
    tf_sdp_ram #(.W(1184), .D(2**ACT_AW), .OREG(1'b1)) u (.clk, .we(aw_v && aw_tok == 3'(t)), .waddr(aw_line), .wdata(aw_data),
                                                         .re(a_re), .raddr(a_ra), .rdata(rd));                // read at issue + L_IN - 5
    always_ff @(posedge clk) r1 <= rd;
    nc_dly #(.W(1184), .N(2)) u_d (.clk, .d(r1), .q(al[t]));                                                    // issue + L_IN
  end
  logic [1023:0] a [TOK]; logic [31:0] da [TOK]; logic [51:0] bs [TOK];
  for (genvar t = 0; t < TOK; t++) begin : g_l
    assign a[t]  = al[t][1023:0];
    assign da[t] = al[t][1055:1024];
    for (genvar s = 0; s < 4; s++) begin : g_s
      assign bs[t][13*s +: 13] = 13'($signed(al[t][1056 + 32*s +: 16])) + 13'($signed(al[t][1072 + 32*s +: 16]));
    end
  end

  // ---- channels ----------------------------------------------------------------------------------------------------------------
  logic c_v, c_m8, c_m3, c_xx, c_h, c_f, c_l; logic [1:0] c_p; logic [15:0] c_r; logic c_end;
  nc_dly #(.W(1), .N(L_IN)) u_cv (.clk, .d(ok & rst_n), .q(c_v));
  nc_dly #(.W(25), .N(L_IN)) u_cc (.clk, .d({m8, m3, fm == F_IQ3XXS, h, blk == 0, last_blk, pair, row, ok & last}), .q({c_m8, c_m3, c_xx, c_h, c_f, c_l, c_p, c_r, c_end}));
  logic [3:0] d_ph; logic [2:0] d_fm;
  nc_dly #(.W(7), .N(L_IN - DEC_LAT)) u_dp (.clk, .d({fm, ph}), .q({d_fm, d_ph}));
  logic         o_v  [2]; logic [15:0] o_row [2]; logic [31:0] o_y [2][TOK];
  logic [255:0] o_rd [2];
  for (genvar c = 0; c < 2; c++) begin : g_c
    logic [2303:0] wq; logic [575:0] w0, w1;
    always_ff @(posedge clk) wq <= win_data[c];
    nc_dec u_dec (.clk, .fmt(d_fm), .ph(d_ph), .win(wq), .w0, .w1);
    nc_mvu_ch #(.RW(16)) u (.clk, .rst_n, .in_v(c_v), .in_mode8(c_m8), .in_m3(c_m3), .in_xxs(c_xx), .in_h(c_h), .in_first(c_f), .in_last(c_l), .in_pair(c_p), .in_row(c_r),
                            .in_w0(w0), .in_w1(w1), .in_a(a), .in_da(da), .in_bs(bs), .out_v(o_v[c]), .out_row(o_row[c]), .out_y(o_y[c]));
    // result memory: 8 banks, bank = (token + row) mod 8. One row of 8 tokens is written, 8 rows of one token are read per cycle.
    logic [31:0] bq [8];
    for (genvar b = 0; b < 8; b++) begin : g_b
      wire logic [2:0] wt = 3'(b) - o_row[c][2:0];                             // token that goes to bank b
      logic we; logic [OUT_AW-1:0] wa, ra; logic [31:0] wd; logic re;
      always_ff @(posedge clk) begin
        we <= o_v[c] & rst_n; wa <= {wt, o_row[c][OUT_AW-1:3]} & {OUT_AW{1'b1}}; wd <= o_y[c][wt];
        re <= or_re && (or_ch == 1'(c)); ra <= {or_tok, or_row8[OUT_AW-4:0]};
      end
      tf_sdp_ram #(.W(32), .D(2**OUT_AW)) u_r (.clk, .we, .waddr(wa), .wdata(wd), .re, .raddr(ra), .rdata(bq[b]));
    end
    logic [2:0] rt;
    nc_dly #(.W(3), .N(2)) u_rt (.clk, .d(or_tok), .q(rt));
    always_ff @(posedge clk) for (int i = 0; i < 8; i++) o_rd[c][32*i +: 32] <= bq[3'(i) + rt];               // row i of token t: bank t + i
  end
  logic rc;
  nc_dly #(.W(1), .N(3)) u_rc (.clk, .d(or_ch), .q(rc));
  assign or_data = o_rd[rc];

  // ---- end of job: the last block's result is written 11 + L_T + FP_ADD + 2 cycles after its data ---------------------------------
  localparam int L_END = 12 + 1 + FP_MUL + FP_MUL + FP_MAD + FP_ADD + 3;
  logic e;
  nc_dly #(.W(1), .N(L_END)) u_e (.clk, .d(c_end & c_v & rst_n), .q(e));
  always_ff @(posedge clk) begin
    done <= e & rst_n;
    if (start) busy <= 1'b1; else if (e) busy <= 1'b0;
    if (!rst_n) busy <= 1'b0;
  end
`ifndef SYNTHESIS
  // the ring must answer exactly 3 cycles after the request
  logic q3;
  nc_dly #(.W(1), .N(3)) u_q3 (.clk, .d(q_v & rst_n), .q(q3));
  always_ff @(posedge clk) if (rst_n && (win_valid[0] != q3 || win_valid[1] != q3)) $error("nc_mvu: window latency");
`endif
endmodule
`default_nettype wire
