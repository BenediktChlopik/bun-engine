// TritFabric new core (NC) - weight streamer: DDR4 -> ring buffers, both channels, from a QUEUE of segments.
//
// Difference to core/ddr_burst_streamer.sv: the next matrix is read as soon as it is known, not when the present one is finished. The DDR4 bus
// therefore never waits for the pipelines, for the exchange between the boards or for a start command; the matrix unit is faster than DDR4 and catches
// up. Clock domain crossings, ring and window are those of the proven streamer.
`default_nettype none
module nc_stream #(
  parameter int RING_WORDS = 2048, parameter int MAX_OUTSTANDING = 64, parameter int QUEUE = 16
) (
  input  wire logic          clk, rst_n,
  // segments: the same number of words from both channels
  input  wire logic          seg_v,
  output logic               seg_r,
  input  wire logic [24:0]   seg_addr [2],
  input  wire logic [24:0]   seg_words,
  // ring (absolute word counters, never reset per matrix)
  output logic [31:0]        avail     [2],
  input  wire logic [31:0]   rel       [2],
  input  wire logic          win_req   [2],
  input  wire logic [31:0]   win_base  [2],
  output logic               win_valid [2],
  output logic [2303:0]      win_data  [2],
  // DDR4 read masters, burst 1
  input  wire logic          ch_clk    [2],
  input  wire logic          ch_rst_n  [2],
  output logic [24:0]        ch_addr   [2],
  output logic               ch_read   [2],
  input  wire logic          ch_ready  [2],
  input  wire logic [575:0]  ch_rdata  [2],
  input  wire logic          ch_rvalid [2]
);
  logic r [2];
  assign seg_r = r[0] & r[1];
  for (genvar c = 0; c < 2; c++) begin : g_c
    nc_stream_ch #(.RING_WORDS(RING_WORDS), .MAX_OUTSTANDING(MAX_OUTSTANDING), .QUEUE(QUEUE)) u (
      .clk, .rst_n, .seg_v(seg_v & seg_r), .seg_r(r[c]), .seg_addr(seg_addr[c]), .seg_words, .avail(avail[c]), .rel(rel[c]), .win_req(win_req[c]), .win_base(win_base[c]),
      .win_valid(win_valid[c]), .win_data(win_data[c]), .ch_clk(ch_clk[c]), .ch_rst_n(ch_rst_n[c]), .ch_addr(ch_addr[c]), .ch_read(ch_read[c]), .ch_ready(ch_ready[c]),
      .ch_rdata(ch_rdata[c]), .ch_rvalid(ch_rvalid[c]));
  end
endmodule

module nc_stream_ch #(parameter int RING_WORDS = 2048, parameter int MAX_OUTSTANDING = 64, parameter int QUEUE = 16) (
  input  wire logic clk, rst_n, seg_v, output logic seg_r, input wire logic [24:0] seg_addr, seg_words,
  output logic [31:0] avail, input wire logic [31:0] rel, input wire logic win_req, input wire logic [31:0] win_base, output logic win_valid, output logic [2303:0] win_data,
  input  wire logic ch_clk, ch_rst_n, output logic [24:0] ch_addr, output logic ch_read, input wire logic ch_ready, input wire logic [575:0] ch_rdata, input wire logic ch_rvalid
);
  import tf_core_pkg::*;
  localparam int RW = $clog2(RING_WORDS / 4), QW = $clog2(QUEUE);
  // ---- queue of segments, core clock -> channel clock (Gray pointers) -------------------------------------------------------------------
  (* ramstyle = "MLAB" *) logic [49:0] q [QUEUE];
  logic [QW:0] wp, rp, wg, rg, wg_s, rg_s;
  function automatic logic [QW:0] g2b(input logic [QW:0] g); logic [QW:0] b; b[QW] = g[QW]; for (int i = QW - 1; i >= 0; i--) b[i] = b[i+1] ^ g[i]; return b; endfunction
  tf_sync #(QW+1) u_rg (.clk, .d(rg), .q(rg_s));
  tf_sync #(QW+1) u_wg (.clk(ch_clk), .d(wg), .q(wg_s));
  assign seg_r = (QW+1)'(wp - g2b(rg_s)) < (QW+1)'(QUEUE - 1);
  always_ff @(posedge clk) begin
    if (seg_v) begin q[wp[QW-1:0]] <= {seg_words, seg_addr}; wp <= wp + 1'b1; end
    wg <= wp ^ (wp >> 1);                                               // one cycle after the data
    if (!rst_n) begin wp <= '0; wg <= '0; end
  end
  // ---- requests --------------------------------------------------------------------------------------------------------------------------
  logic [31:0] rel_ch, issued, written; logic credit_ok, active; logic [24:0] addr, left; logic nv; logic [49:0] nx;   // nx: the next segment, ready
  tf_cdc_bus #(32) u_rel (.a_clk(clk), .a_rst_n(rst_n), .a_data(rel), .b_clk(ch_clk), .b_rst_n(ch_rst_n), .b_data(rel_ch));
  assign ch_read = active & credit_ok;
  assign ch_addr = addr;
  wire logic accept = ch_read & ch_ready, fin = accept && (left == 25'd1), take = nv && (!active || fin);
  always_ff @(posedge ch_clk) begin
    // registered: at most 2 requests are accepted before the counters show them, hence the margin
    credit_ok <= ((issued - rel_ch) + 32'd2 < 32'(RING_WORDS)) && ((issued - written) + 32'd2 < 32'(MAX_OUTSTANDING));
    if (accept) begin issued <= issued + 32'd1; addr <= addr + 25'd1; left <= left - 25'd1; end
    if (fin) active <= 1'b0;
    if (take) begin {left, addr} <= nx; active <= 1'b1; end
    if ((!nv || take) && (wg_s != (rp ^ (rp >> 1)))) begin nx <= q[rp[QW-1:0]]; nv <= 1'b1; rp <= rp + 1'b1; end
    else if (take) nv <= 1'b0;
    rg <= rp ^ (rp >> 1);
    if (!ch_rst_n) begin active <= 1'b0; nv <= 1'b0; rp <= '0; rg <= '0; issued <= '0; credit_ok <= 1'b0; end
  end
  // ---- read data -> ring, count -> core clock ----------------------------------------------------------------------------------------------
  logic [575:0] wd_p, wd_r, bq [4]; logic wv_p, wv_r; logic [31:0] wgray, wgray_s; logic [RW-1:0] rrow [4];
  always_ff @(posedge ch_clk) begin
    wv_p <= ch_rvalid; wd_p <= ch_rdata; wv_r <= wv_p; wd_r <= wd_p;
    if (wv_r) written <= written + 32'd1;
    wgray <= bin2gray(written + 32'(wv_r));
    if (!ch_rst_n) begin wv_p <= 1'b0; wv_r <= 1'b0; written <= '0; wgray <= '0; end
  end
  for (genvar b = 0; b < 4; b++) begin : g_b
    wire logic [31:0] w = win_base + 32'((2'(b) - win_base[1:0]) & 2'b11);
    assign rrow[b] = w[RW+1:2];
    tf_sdp_ram_dc #(.W(576), .D(RING_WORDS / 4), .OREG(1'b1)) u (.wclk(ch_clk), .we(wv_r && written[1:0] == 2'(b)), .waddr(written[RW+1:2]), .wdata(wd_r),
                                                                  .rclk(clk), .re(win_req), .raddr(rrow[b]), .rdata(bq[b]));
  end
  tf_sync #(32) u_wc (.clk, .d(wgray), .q(wgray_s));
  logic [1:0] v, rot [2];
  always_ff @(posedge clk) begin
    avail <= gray2bin(wgray_s);
    v <= {v[0], win_req}; rot[0] <= win_base[1:0]; rot[1] <= rot[0]; win_valid <= v[1];
    for (int k = 0; k < 4; k++) win_data[576*k +: 576] <= bq[(rot[1] + 2'(k)) & 2'b11];
    if (!rst_n) begin avail <= '0; v <= '0; win_valid <= 1'b0; end
  end
endmodule
`default_nettype wire
