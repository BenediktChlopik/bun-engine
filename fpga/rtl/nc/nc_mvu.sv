// TritFabric new core (NC) - matrix-vector unit: Y = W * X for up to 8 vectors in ONE pass over the weights.
// Takes one matrix after the other (job_t) without a gap; the weights must arrive in the ring in the same order, one matrix right behind the
// other (nc_stream.sv). Both DDR4 channels run in lockstep, channel c computes its own rows.
//
// Activation memory: 8 banks. The banks p and p + 4 hold the same, namely the lines of the tokens p and p + 4 (two regions). So in the x2 mode the
// lanes p and p + 4 can read the two halves of a block for the same token, whichever of the two tokens it is.
// Result memory: 8 banks per channel, row r of token t in bank {t[1:0] ^ r[2:1], t[2] ^ r[0]}. That is free of collisions for all three accesses:
// 8 tokens x 1 row (normal), 4 tokens x 2 rows (x2; one token of every pair), 1 token x 8 rows (reading the results).
// A job may add its results to the old ones (job.old): that sums up the experts of a layer without any additional adder.
`default_nettype none
module nc_mvu import nc_pkg::*; #(
  parameter int ACT_AW = 8,            // activation lines per token: 2 per 256 columns
  parameter int OUT_AW = 12            // result words per bank (12: 4,096 rows per channel and token)
) (
  input  wire logic           clk,
  input  wire logic           rst_n,
  // activation lines (layout of tf_act_loader: 128 x int8, fp32 scale, 8 x int16 sums of 16)
  input  wire logic           aw_v,
  input  wire logic [2:0]     aw_tok,
  input  wire logic [ACT_AW-1:0] aw_line,
  input  wire logic [1183:0]  aw_data,
  // jobs
  input  wire logic           job_v,
  output logic                job_r,
  input  wire job_t           job,
  input  wire logic           fence_ok,
  input  wire logic           stall,       // no new cycle for jobs that stream
  output logic                idle,        // nothing in the unit
  // weights
  input  wire logic [31:0]    avail    [2],
  output logic                win_req  [2],
  output logic [31:0]         win_base [2],
  input  wire logic           win_valid[2],
  input  wire logic [2303:0]  win_data [2],
  output logic [31:0]         rel      [2],
  // stream of the results of jobs with .strm: lane l belongs to token st_tok[l], row st_row (st_two: lanes 4 .. 7 row + 1)
  output logic                st_v, st_two, st_end,
  output logic [15:0]         st_row,
  output logic [7:0]          st_en,
  output logic [7:0][2:0]     st_tok,
  output logic [9:0]          st_tag,
  output logic [31:0]         st_y [2][TOK],
  // the last result of a job has been written / streamed
  output logic                jd_v,
  output logic [9:0]          jd_tag,
  // results: rows r .. r+7 (r a multiple of 8) of token t, latency 4. Not while a job with .old runs
  input  wire logic           or_re,
  input  wire logic           or_ch,
  input  wire logic [2:0]     or_tok,
  input  wire logic [OUT_AW-1:0] or_row8,  // r / 8
  output logic [255:0]        or_data
);
  // ---- issue -----------------------------------------------------------------------------------------------------------------
  job_t j;
  logic run, h, hold;
  logic [1:0] pair; logic [5:0] blk; logic [12:0] grp; logic [15:0] row;
  logic [3:0] ph;                                 // phase within the unit
  logic [31:0] uptr, ptr;                         // first word of the unit and of this cycle (the same in both channels)
  logic [2:0] need;                               // words this cycle needs from ptr on
  logic [11:0] av [2];
  logic [2:0] jid;
  wire logic wide = fmt_wide(j.fmt), m3s = (j.fmt == F_IQ3S);
  function automatic logic [2:0] need2(input logic [2:0] f, input logic x2, input logic [3:0] p);
    return x2 ? 3'(fmt_word(f, p + 4'd1) - fmt_word(f, p)) + 3'(fmt_need(f, p + 4'd1)) : 3'(fmt_need(f, p));
  endfunction
  always_ff @(posedge clk) for (int c = 0; c < 2; c++) av[c] <= avail[c][11:0];
  logic ok, last, last_blk, wrap, load;
  logic [31:0] uptr_n, ptr_n; logic [3:0] ph_n;
  logic [2:0] cnt_ok;
  always_comb begin
    last_blk = (blk == j.n_blk - 6'd1);
    last = (j.x2 || h) && (pair == 2'd3) && last_blk && (grp == j.n_grp - 13'd1);
    for (int c = 0; c < 2; c++) cnt_ok[c] = (av[c] - ptr[11:0]) >= 12'(need);              // the ring holds at most 2,048 words
    cnt_ok[2] = !(stall && j.strm);
    ok = run && !hold && (&cnt_ok);
    wrap = j.x2 ? (m3s ? ph == 4'd14 : ph[2:0] == 3'd6) : (m3s ? ph == 4'd15 : ph[2:0] == 3'd7);
    ph_n = wrap ? 4'd0 : ph + (j.x2 ? 4'd2 : 4'd1);
    uptr_n = wrap ? uptr + 32'(fmt_unit(j.fmt)) : uptr;
    ptr_n = uptr_n + 32'(fmt_word(j.fmt, ph_n));
    load = job_v && (!job.fence || fence_ok) && (!run || (ok && last));
  end
  assign job_r = (!job.fence || fence_ok) && (!run || (ok && last));
  logic [7:0] lrg; logic [7:0][7:0] lln;          // region and first line of every lane
  typedef struct packed { logic x2, wide, mem, strm; logic [3:0] sel; logic [7:0] en, old; logic [9:0] tag; } ocfg_t;
  ocfg_t ocfg [8];
  always_ff @(posedge clk) begin
    hold <= 1'b0;
    if (ok) begin
      ptr <= ptr_n; uptr <= uptr_n; ph <= ph_n; need <= need2(j.fmt, j.x2, ph_n);
      h <= j.x2 ? 1'b0 : ~h;
      if (j.x2 || h) begin
        pair <= pair + 2'd1;
        row <= row + (wide ? 16'd1 : 16'd2);
        if (pair == 2'd3) begin
          blk <= last_blk ? 6'd0 : blk + 6'd1;
          if (last_blk) grp <= grp + 13'd1; else row <= row - (wide ? 16'd3 : 16'd6);      // the same rows again
        end
      end
      if (last) run <= 1'b0;
    end
    if (load) begin
      j <= job; run <= 1'b1; h <= 1'b0; pair <= '0; blk <= '0; grp <= '0; row <= {4'd0, job.obase, 3'd0}; ph <= '0; jid <= jid + 3'd1;
      need <= need2(job.fmt, job.x2, 4'd0);
      // the second row of a pair uses the FP part one cycle later: a job that uses it in every cycle must wait for that
      hold <= run && !j.x2 && !wide && job.x2;
      for (int l = 0; l < 8; l++) begin
        lrg[l] <= job.x2 ? job.sel[l & 3] : l[2];
        lln[l] <= job.x2 ? job.line[{job.sel[l & 3], 2'(l)}] : job.line[l];
      end
      ocfg[jid + 3'd1] <= '{x2: job.x2, wide: fmt_wide(job.fmt), mem: job.mem, strm: job.strm, sel: job.sel, en: job.en, old: job.old, tag: job.tag};
    end
    if (!rst_n) begin run <= 1'b0; ptr <= '0; uptr <= '0; jid <= '0; hold <= 1'b0; end
  end

  // request registers, 3 cycles of ring latency, one register, the decoder, one register with the distribution to the lanes
  localparam int L_IN = 6 + DEC_LAT;
  logic q_v;
  logic [31:0] q_ptr;
  always_ff @(posedge clk) begin
    q_v <= ok & rst_n;
    q_ptr <= ptr;
    // words below q_ptr were requested earlier
    if (q_v) for (int c = 0; c < 2; c++) rel[c] <= q_ptr;
    if (!rst_n) for (int c = 0; c < 2; c++) rel[c] <= '0;
  end
  for (genvar c = 0; c < 2; c++) begin : g_rq
    assign win_req[c]  = q_v;
    assign win_base[c] = q_ptr;
  end

  // ---- activation banks --------------------------------------------------------------------------------------------------------
  logic [1023:0] a [TOK]; logic [31:0] da [TOK]; logic [103:0] bs [TOK];

  logic a_we [2]; logic [ACT_AW:0] a_wa [2]; logic [1:0] a_wb [2]; logic [1183:0] a_wd [2];              // one copy of the write port per half
  always_ff @(posedge clk) for (int k = 0; k < 2; k++) begin a_we[k] <= aw_v & rst_n; a_wa[k] <= {aw_tok[2], aw_line}; a_wb[k] <= aw_tok[1:0]; a_wd[k] <= aw_data; end
  for (genvar l = 0; l < TOK; l++) begin : g_a
    logic re; logic [ACT_AW:0] ra; logic [1183:0] rd, r1, al;
    nc_dly #(.W(ACT_AW + 2), .N(L_IN - 5)) u_ra (.clk, .d({ok & rst_n, lrg[l], ACT_AW'(lln[l]) + ACT_AW'({blk, j.x2 ? 1'(l / 4) : h})}), .q({re, ra}));
    tf_sdp_ram #(.W(1184), .D(2**(ACT_AW+1)), .OREG(1'b1)) u (.clk, .we(a_we[l / 4] && a_wb[l / 4] == 2'(l)), .waddr(a_wa[l / 4]), .wdata(a_wd[l / 4]), .re, .raddr(ra), .rdata(rd));
    always_ff @(posedge clk) r1 <= rd;
    nc_dly #(.W(1184), .N(2)) u_d (.clk, .d(r1), .q(al));
    assign a[l]  = al[1023:0];
    assign da[l] = al[1055:1024];
    for (genvar s = 0; s < 8; s++) assign bs[l][13*s +: 13] = al[1056 + 16*s +: 13];
  end

  // ---- channels ----------------------------------------------------------------------------------------------------------------
  logic c_v, c_x2, c_h, c_f, c_l, c_e; logic [2:0] c_fm, c_j; logic [1:0] c_p; logic [15:0] c_r;
  nc_dly #(.W(1), .N(L_IN)) u_cv (.clk, .d(ok & rst_n), .q(c_v));
  nc_dly #(.W(29), .N(L_IN)) u_cc (.clk, .d({j.fmt, j.x2, h, blk == 0, last_blk, last, pair, row, jid}), .q({c_fm, c_x2, c_h, c_f, c_l, c_e, c_p, c_r, c_j}));
  logic [2:0] d_fm; logic [3:0] d_ph; logic d_x2, m_x2; logic [1:0] k4;
  nc_dly #(.W(2), .N(4)) u_k (.clk, .d(j.x2 ? 2'(fmt_word(j.fmt, ph + 4'd1) - fmt_word(j.fmt, ph)) : 2'd0), .q(k4));
  nc_dly #(.W(8), .N(5)) u_dp (.clk, .d({j.fmt, ph, j.x2}), .q({d_fm, d_ph, d_x2}));
  nc_dly #(.W(1), .N(DEC_LAT)) u_mx (.clk, .d(d_x2), .q(m_x2));
  logic         rq_v, o_v, o_two, o_end; logic [15:0] rq_row, o_row; logic [2:0] rq_jid, o_jid; logic [31:0] o_y [2][TOK], old [2][TOK];
  logic [255:0] o_rd [2];
  for (genvar c = 0; c < 2; c++) begin : g_c
    logic [1727:0] w0, w1; half_t d0, d1, hw [2];
    always_ff @(posedge clk) begin
      w0 <= win_data[c][1727:0];
      w1 <= (k4 == 2'd2) ? 1728'(win_data[c][2303:1152]) : win_data[c][576 +: 1728];
      hw[0] <= d0; hw[1] <= m_x2 ? d1 : d0;
    end
    nc_dec u_d0 (.clk, .fmt(d_fm), .ph(d_ph), .win(w0), .o(d0));
    nc_dec u_d1 (.clk, .fmt(d_fm), .ph(d_ph | 4'd1), .win(w1), .o(d1));
    logic rv, ov, ot, oe; logic [15:0] rr, orw; logic [2:0] rj, oj;
    nc_mvu_ch #(.RW(16)) u (.clk, .rst_n, .in_v(c_v), .in_fmt(c_fm), .in_x2(c_x2), .in_h(c_h), .in_first(c_f), .in_last(c_l), .in_end(c_e), .in_pair(c_p), .in_row(c_r), .in_jid(c_j),
                            .in_w(hw), .in_a(a), .in_da(da), .in_bs(bs), .rq_v(rv), .rq_row(rr), .rq_jid(rj), .old(old[c]),
                            .out_v(ov), .out_two(ot), .out_end(oe), .out_row(orw), .out_jid(oj), .out_y(o_y[c]));
    if (c == 0) begin : g_k
      assign rq_v = rv; assign rq_row = rr; assign rq_jid = rj; assign o_v = ov; assign o_two = ot; assign o_end = oe; assign o_row = orw; assign o_jid = oj;
    end
  end

  // ---- result memory ---------------------------------------------------------------------------------------------------------------
  // bank b: which lane / token it serves for row r of a job
  typedef struct packed { logic ok; logic [2:0] tok, lane; } bk_t;
  function automatic bk_t serve(input logic [2:0] b, input logic [2:0] r, input ocfg_t o);
    bk_t k; logic [1:0] p;
    p = b[2:1] ^ r[2:1];
    if (!o.x2) begin k.tok = {b[0] ^ r[0], p}; k.lane = k.tok; k.ok = 1'b1; end
    else begin
      k.tok = {o.sel[p], p};
      if (o.wide) begin k.lane = {1'b0, p}; k.ok = (b[0] == (o.sel[p] ^ r[0])); end
      else begin k.lane = {b[0] ^ o.sel[p], p}; k.ok = 1'b1; end
    end
    return k;
  endfunction
  function automatic logic [2:0] lane_bank(input logic [2:0] l, input logic [2:0] r, input ocfg_t o);
    if (!o.x2) return {l[1:0] ^ r[2:1], l[2] ^ r[0]};
    return {l[1:0] ^ r[2:1], o.sel[l[1:0]] ^ (o.wide ? r[0] : l[2])};
  endfunction
  ocfg_t oc, rc;
  assign oc = ocfg[o_jid]; assign rc = ocfg[rq_jid];
  logic r_use1, r_use2, r_use3; logic [2:0] rl1 [TOK], rl2 [TOK], rl3 [TOK]; logic [7:0] rm1, rm2, rm3;   // lane -> bank, and whether an old result counts
  logic [2:0] ot1, ot2, ot3; logic oc1, oc2, oc3;
  always_ff @(posedge clk) begin
    for (int l = 0; l < 8; l++) begin
      rl1[l] <= lane_bank(3'(l), rq_row[2:0], rc);
      rm1[l] <= rq_v && rc.mem && (rc.x2 ? rc.old[{rc.sel[l & 3], 2'(l)}] : rc.old[l]);
    end
    rl2 <= rl1; rl3 <= rl2; rm2 <= rm1; rm3 <= rm2;
    ot1 <= or_tok; ot2 <= ot1; ot3 <= ot2; oc1 <= or_ch; oc2 <= oc1; oc3 <= oc2;
  end
  for (genvar c = 0; c < 2; c++) begin : g_r
    logic [31:0] bq [8];
    for (genvar b = 0; b < 8; b++) begin : g_b
      logic we, re; logic [OUT_AW-1:0] wa, ra; logic [31:0] wd;
      bk_t kw, kr;
      assign kw = serve(3'(b), o_row[2:0], oc);
      assign kr = serve(3'(b), rq_row[2:0], rc);
      always_ff @(posedge clk) begin
        we <= o_v && oc.mem && kw.ok && oc.en[kw.tok] && rst_n; wa <= {kw.tok, o_row[3 +: OUT_AW-3]}; wd <= o_y[c][kw.lane];
        re <= rq_v | or_re; ra <= rq_v ? {kr.tok, rq_row[3 +: OUT_AW-3]} : {or_tok, or_row8[OUT_AW-4:0]};
      end
      tf_sdp_ram #(.W(32), .D(2**OUT_AW), .OREG(1'b1)) u_r (.clk, .we, .waddr(wa), .wdata(wd), .re, .raddr(ra), .rdata(bq[b]));
    end
    always_ff @(posedge clk) begin
      for (int l = 0; l < 8; l++) old[c][l] <= rm3[l] ? bq[rl3[l]] : 32'd0;
      for (int i = 0; i < 8; i++) o_rd[c][32*i +: 32] <= bq[{2'(i >> 1) ^ ot3[1:0], 1'(i) ^ ot3[2]}];                // row i of the token
    end
  end
  logic oc4;
  always_ff @(posedge clk) oc4 <= oc3;
  assign or_data = o_rd[oc4];

  // ---- stream and end of job -----------------------------------------------------------------------------------------------------------
  always_ff @(posedge clk) begin
    st_v <= o_v && oc.strm && rst_n; st_two <= o_two; st_row <= o_row; st_tag <= oc.tag; st_y <= o_y;
    st_end <= o_v && o_end && oc.strm && rst_n;
    for (int l = 0; l < 8; l++) begin
      st_tok[l] <= oc.x2 ? {oc.sel[l & 3], 2'(l)} : 3'(l);
      st_en[l]  <= oc.x2 ? oc.en[{oc.sel[l & 3], 2'(l)}] && (l < 4 || !oc.wide) : oc.en[l];
    end
    jd_v <= o_v && o_end && rst_n; jd_tag <= oc.tag;
  end
  logic [5:0] busy;                               // jobs that were loaded and have not ended
  always_ff @(posedge clk) begin
    busy <= busy + 6'(load) - 6'(jd_v);
    if (!rst_n) busy <= '0;
  end
  assign idle = (busy == 0);
`ifndef SYNTHESIS
  // the ring must answer exactly 3 cycles after the request
  logic q3;
  nc_dly #(.W(1), .N(3)) u_q3 (.clk, .d(q_v & rst_n), .q(q3));
  always_ff @(posedge clk) if (rst_n && (win_valid[0] != q3 || win_valid[1] != q3)) $error("nc_mvu: window latency");
`endif
endmodule
`default_nettype wire
