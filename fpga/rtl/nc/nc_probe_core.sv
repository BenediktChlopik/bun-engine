// TritFabric new core (NC) - probe: only the matrix-vector unit, with the ports of tf_matrix_core, so that the existing shell (PCIe, DDR4,
// descriptor ring) runs it unchanged. It answers one question on a real board: does the unit keep up with DDR4 while it computes 8 tokens?
//
//   OP_NOP                                completion only
//   OP_GEMM_Q4K, act Q8_K, B = 1 .. 8     Y = W X, output as from tf_matrix_core (token t: channel 0 rows, channel 1 rows; fp32)
//       K = 2048, 4096, 6144 or 8192 (the old activation loader needs rows of whole 32-byte beats)
//       aux16[4:2] = weight format (nc_pkg::fmt_e: 0 Q4_K, 1 Q8_0, 2 IQ3_XXS, 3 IQ3_S, 4 IQ4_XS, 5 Q6_K); aux16[5] = 1: x2 mode, B <= 4
//       Rows per channel: a multiple of 8 (Q8_0, IQ4_XS, Q6_K: of 4), at most 4,096. Weights in the NC order (nc_dec.sv, nc_mvu_ch.sv), NOT ggml's.
//       aux16[1] = 1: `cycles` counts only the matrix-vector unit (start to last result) instead of the whole descriptor
//   anything else                         ERR_BAD_OP
`default_nettype none
module nc_probe_core import nc_pkg::*, tf_abi_pkg::*; #(parameter int RING_WORDS = 2048, parameter int MAX_OUTSTANDING = 64) (
  input  wire logic          clk, rst_n,
  input  wire logic          desc_valid,
  input  wire logic [511:0]  desc,
  output logic               desc_ready,
  input  wire logic          act_wr_valid,
  input  wire logic [255:0]  act_wr_data,
  output logic               act_wr_ready,
  output logic               out_rd_valid,
  input  wire logic          out_rd_ready,
  output logic [255:0]       out_rd_data,
  output logic [3:0]         out_rd_nwords,
  output logic               out_rd_last,
  output logic               done,
  output logic [31:0]        done_seq, err_flags,
  output logic [63:0]        cycles,
  output logic               busy,
  output logic [63:0]        cycle_counter,
  input  wire logic          ch0_clk, ch0_rst_n,
  output logic [24:0]        ch0_addr,
  output logic               ch0_read,
  input  wire logic          ch0_ready,
  input  wire logic [575:0]  ch0_rdata,
  input  wire logic          ch0_rvalid,
  output logic [31:0]        ch0_rd_words,
  input  wire logic          ch1_clk, ch1_rst_n,
  output logic [24:0]        ch1_addr,
  output logic               ch1_read,
  input  wire logic          ch1_ready,
  input  wire logic [575:0]  ch1_rdata,
  input  wire logic          ch1_rvalid,
  output logic [31:0]        ch1_rd_words
);
  tf_fpga_desc_t d;
  wire logic [3:0]  B    = d.batch_b[3:0];
  wire logic [15:0] K    = d.cols_k[15:0];
  wire logic [15:0] R    = d.rows_per_ch[15:0];
  wire logic [2:0]  fmt  = d.aux16[4:2];
  wire logic        x2   = d.aux16[5];
  wire logic        m8   = fmt_wide(fmt);
  logic [31:0] rk, need;                                               // words per channel
  always_ff @(posedge clk) begin
    rk <= 32'(R) * 32'(K[15:8]);                                       // blocks of 256 weights
    case (fmt)
      F_Q8:     need <= rk << 2;
      F_Q6K:    need <= rk * 32'd3;
      F_IQ3XXS: need <= (rk >> 3) * 32'd11;
      F_IQ3S:   need <= (rk >> 4) * 32'd25;
      default:  need <= rk << 1;                                       // Q4_K, IQ4_XS
    endcase
  end
  logic [31:0] need_q, err_c;
  always_comb begin
    err_c = '0;
    if (d.op != TF_OP_NOP) begin
      if (d.op != TF_OP_GEMM_Q4K || d.act_fmt != TF_ACT_Q8_K || fmt > 3'd5) err_c[TF_ERR_BAD_OP] = 1'b1;
      if (d.batch_b == 0 || d.batch_b > (x2 ? 16'd4 : 16'd8) || d.cols_k == 0 || d.cols_k > 32'd8192 || d.cols_k[10:0] != 0) err_c[TF_ERR_BAD_SHAPE] = 1'b1;
      if (d.rows_per_ch == 0 || d.rows_per_ch > 32'd4096 || (m8 ? |R[1:0] : |R[2:0])) err_c[TF_ERR_BAD_SHAPE] = 1'b1;
      if (d.ch0_word_count != need_q || d.ch1_word_count != need_q) err_c[TF_ERR_WORD_COUNT] = 1'b1;
      if (64'(d.ch0_word_addr) + 64'(d.ch0_word_count) > 64'(TF_DDR_WORDS_PER_CH) || 64'(d.ch1_word_addr) + 64'(d.ch1_word_count) > 64'(TF_DDR_WORDS_PER_CH))
        err_c[TF_ERR_BAD_ADDR] = 1'b1;
    end
  end

  typedef enum logic [2:0] {IDLE, DEC, LOAD, RUN, OUT, FIN} st_e;
  st_e st;
  logic [2:0] dec;
  logic [63:0] t0, t_run;
  logic ld_start, mv_start, mv_done, ld_busy, ld_seen;
  assign desc_ready = (st == IDLE);
  assign busy = (st != IDLE);

  // ---- activations: the existing loader writes token t to bank t % 4, line (t / 4) * lines + n --------------------------------------
  logic lw_v; logic [1:0] lw_bank; logic [8:0] lw_addr; logic [1199:0] lw_data;
  wire logic [8:0] lpt = {2'b0, K[14:8], 1'b0} & 9'h7F;                // 2 lines per 256 columns, at most 64
  tf_act_loader u_ld (.clk, .rst_n, .start(ld_start), .lmode(3'd1), .K, .n_tok({3'b0, B}), .act_base(9'd0), .lpt,
                      .act_valid(act_wr_valid), .act_data(act_wr_data), .act_ready(act_wr_ready), .lw_valid(lw_v), .lw_bank, .lw_addr, .lw_data,
                      .em_we(), .em_tok(), .em_val(), .fx_valid(), .fx_data(), .fx_tag(), .busy(ld_busy));
  logic aw_v; logic [2:0] aw_tok; logic [7:0] aw_line; logic [1183:0] aw_data;
  always_ff @(posedge clk) begin
    aw_v <= lw_v & rst_n;
    aw_tok <= {lw_addr >= lpt, lw_bank};
    aw_line <= 8'(lw_addr >= lpt ? lw_addr - lpt : lw_addr);
    aw_data <= lw_data[1183:0];
  end

  // ---- DDR4 ---------------------------------------------------------------------------------------------------------------------------
  logic [24:0] cfg_base [2]; logic [31:0] cfg_words [2]; logic [31:0] avail [2], rel [2], win_base [2];
  logic win_req [2], win_valid [2]; logic [2303:0] win_data [2];
  logic ch_clk [2], ch_rst_n [2], ch_read [2], ch_ready [2], ch_rvalid [2]; logic [24:0] ch_addr [2]; logic [575:0] ch_rdata [2]; logic [31:0] ch_w [2];
  assign ch_clk[0] = ch0_clk; assign ch_clk[1] = ch1_clk; assign ch_rst_n[0] = ch0_rst_n; assign ch_rst_n[1] = ch1_rst_n;
  assign ch_ready[0] = ch0_ready; assign ch_ready[1] = ch1_ready; assign ch_rvalid[0] = ch0_rvalid; assign ch_rvalid[1] = ch1_rvalid;
  assign ch_rdata[0] = ch0_rdata; assign ch_rdata[1] = ch1_rdata; assign ch0_addr = ch_addr[0]; assign ch1_addr = ch_addr[1];
  assign ch0_read = ch_read[0]; assign ch1_read = ch_read[1]; assign ch0_rd_words = ch_w[0]; assign ch1_rd_words = ch_w[1];
  assign cfg_base[0] = d.ch0_word_addr[24:0]; assign cfg_base[1] = d.ch1_word_addr[24:0];
  assign cfg_words[0] = need_q; assign cfg_words[1] = need_q;
  logic str_start;
  ddr_burst_streamer #(.RING_WORDS(RING_WORDS), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u_str (
    .clk, .rst_n, .start(str_start), .cfg_base, .cfg_words, .cfg_passes(16'd1), .cfg_seg_len(16'd0), .cfg_seg_stride(16'd0),
    .avail, .rel, .win_req, .win_base, .win_valid, .win_data,
    .ch_clk, .ch_rst_n, .ch_addr, .ch_read, .ch_ready, .ch_rdata, .ch_rvalid, .ch_rd_words(ch_w));

  // ---- unit -----------------------------------------------------------------------------------------------------------------------------
  logic or_re, or_ch; logic [2:0] or_tok; logic [11:0] or_row8; logic [255:0] or_data; logic mv_busy;
  job_t job;
  always_comb begin
    job = '0;
    job.fmt = fmt; job.x2 = x2; job.n_blk = K[13:8]; job.n_grp = m8 ? 13'(R >> 2) : 13'(R >> 3); job.en = 8'((9'd1 << B) - 9'd1); job.mem = 1'b1;
  end
  logic mv_r;
  nc_mvu u_mvu (.clk, .rst_n, .aw_v, .aw_tok, .aw_line, .aw_data, .job_v(mv_start), .job_r(mv_r), .job, .fence_ok(1'b1), .stall(1'b0), .idle(mv_busy),
                .avail, .win_req, .win_base, .win_valid, .win_data, .rel, .st_v(), .st_two(), .st_end(), .st_row(), .st_en(), .st_tok(), .st_tag(), .st_y(),
                .jd_v(mv_done), .jd_tag(), .or_re, .or_ch, .or_tok, .or_row8, .or_data);

  // ---- results: 8 words per beat, through a small FIFO (read latency 4) --------------------------------------------------------------------
  logic [15:0] orow; logic [3:0] on; logic oend; logic oissue; logic [3:0] infl; logic [3:0] ov; logic [4:0] otag [4];
  logic fe; logic [260:0] fq; logic [3:0] fcnt;
  assign on = (R - orow >= 16'd8) ? 4'd8 : 4'(R - orow);
  assign oend = (4'(or_tok) == B - 4'd1) && or_ch && (orow + 16'(on) == R);
  assign oissue = (st == OUT) && !ov_all && (fcnt + infl < 4'd8);
  logic ov_all;
  assign or_re = oissue;
  assign or_row8 = 12'(orow >> 3);
  assign infl = 4'(ov[0]) + 4'(ov[1]) + 4'(ov[2]) + 4'(ov[3]);
  tf_fifo_reg #(.W(261), .D(8)) u_of (.clk, .rst_n, .push(ov[3]), .din({otag[3], or_data}), .pop(out_rd_valid & out_rd_ready), .dout(fq), .empty(fe), .full(), .count(fcnt));
  assign out_rd_valid = !fe;
  assign {out_rd_last, out_rd_nwords, out_rd_data} = fq;
  always_ff @(posedge clk) begin
    ov <= {ov[2:0], oissue};
    otag[0] <= {oend, on}; otag[1] <= otag[0]; otag[2] <= otag[1]; otag[3] <= otag[2];
    if (st != OUT) begin
      or_tok <= '0; or_ch <= 1'b0; orow <= '0; ov_all <= 1'b0;
    end else if (oissue) begin
      orow <= orow + 16'(on);
      if (orow + 16'(on) == R) begin
        orow <= '0; or_ch <= ~or_ch;
        if (or_ch) or_tok <= or_tok + 3'd1;
      end
      if (oend) ov_all <= 1'b1;
    end
    if (!rst_n) ov <= '0;
  end

  always_ff @(posedge clk) begin
    cycle_counter <= cycle_counter + 64'd1;
    ld_start <= 1'b0; mv_start <= 1'b0; str_start <= 1'b0; done <= 1'b0;
    need_q <= need;
    case (st)
      IDLE: if (desc_valid) begin d <= desc; st <= DEC; dec <= '0; t0 <= cycle_counter; err_flags <= '0; end
      DEC: begin
        dec <= dec + 3'd1;
        if (dec == 3'd6) begin
          done_seq <= d.seq_id;
          if (err_c != 0) begin err_flags <= err_c | (32'd1 << TF_ERR_ANY); st <= FIN; end
          else if (d.op == TF_OP_NOP) st <= FIN;
          else begin ld_start <= 1'b1; str_start <= 1'b1; ld_seen <= 1'b0; st <= LOAD; end
        end
      end
      LOAD: begin                                                      // the DDR4 ring fills in the meantime
        ld_seen <= ld_seen | ld_busy;
        if (ld_seen && !ld_busy && !lw_v && !aw_v) begin mv_start <= 1'b1; t_run <= cycle_counter; st <= RUN; end
      end
      RUN: if (mv_done) begin
        t_run <= cycle_counter - t_run;
        st <= OUT;
      end
      OUT: if (ov_all && ov == 0 && fe) st <= FIN;
      FIN: begin done <= 1'b1; cycles <= (d.aux16[1] && d.op != TF_OP_NOP) ? t_run : cycle_counter - t0; st <= IDLE; end
      default: st <= IDLE;
    endcase
    if (!rst_n) begin
      st <= IDLE; cycle_counter <= '0; err_flags <= '0; done_seq <= '0; cycles <= '0;
    end
  end
endmodule

// The shell instantiates "tf_matrix_core": compile this file instead of core/tf_matrix_core.sv (fpga/shell/nc_probe.qsf).
`ifdef NC_PROBE_SHELL
module tf_matrix_core #(parameter int RING_WORDS = 2048, parameter int MAX_OUTSTANDING = 64) (
  input wire logic clk, rst_n, desc_valid, input wire logic [511:0] desc, output logic desc_ready, input wire logic act_wr_valid, input wire logic [255:0] act_wr_data,
  output logic act_wr_ready, out_rd_valid, input wire logic out_rd_ready, output logic [255:0] out_rd_data, output logic [3:0] out_rd_nwords, output logic out_rd_last, done,
  output logic [31:0] done_seq, err_flags, output logic [63:0] cycles, output logic busy, output logic [63:0] cycle_counter,
  input wire logic ch0_clk, ch0_rst_n, output logic [24:0] ch0_addr, output logic ch0_read, input wire logic ch0_ready, input wire logic [575:0] ch0_rdata,
  input wire logic ch0_rvalid, output logic [31:0] ch0_rd_words, input wire logic ch1_clk, ch1_rst_n, output logic [24:0] ch1_addr, output logic ch1_read,
  input wire logic ch1_ready, input wire logic [575:0] ch1_rdata, input wire logic ch1_rvalid, output logic [31:0] ch1_rd_words);
  nc_probe_core #(.RING_WORDS(RING_WORDS), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u (.*);
endmodule
`endif
`default_nettype wire
