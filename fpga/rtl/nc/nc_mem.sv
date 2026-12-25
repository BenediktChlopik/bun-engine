// TritFabric new core (NC) - DDR4 of the board, both channels, shared by three users:
//   weights       a queue of segments, read far ahead into ring buffers (absolute word counters, a window of 4 words per cycle)
//   state reads   a queue of segments -> FIFO; before the weights, they are few and somebody waits for them
//   state writes  a queue of segments and a data FIFO; in bursts of 64 words and more, because every change of direction costs DDR4 time
// The next matrix is read as soon as it is known, not when the present one is finished. So the DDR4 bus does not wait for pipelines, for norms or for the exchange
// between the boards; the matrix unit is faster than DDR4 and catches up. Both channels always transfer the same number of words.
`default_nettype none
module nc_mem #(
  parameter int RING_WORDS = 8192, parameter int MAX_OUTSTANDING = 64, parameter int QUEUE = 16
) (
  input  wire logic          clk, rst_n,
  // weights
  input  wire logic          seg_v, output logic seg_r, input wire logic [24:0] seg_addr [2], input wire logic [24:0] seg_words,
  output logic [31:0]        avail [2], input wire logic [31:0] rel [2],
  input  wire logic          win_req [2], input wire logic [31:0] win_base [2], output logic win_valid [2], output logic [2303:0] win_data [2],     // latency 3
  // states: a pair of words (channel 0, channel 1) at a time
  input  wire logic          rs_v, output logic rs_r, input wire logic [24:0] rs_addr [2], input wire logic [24:0] rs_words,
  output logic               rd_v, input wire logic rd_pop, output logic [575:0] rd_d [2],
  input  wire logic          ws_v, output logic ws_r, input wire logic [24:0] ws_addr [2], input wire logic [24:0] ws_words,
  input  wire logic          wd_v, output logic wd_room, input wire logic [575:0] wd_d [2],                                                   // room for 64 more
  // DDR4, burst 1
  input  wire logic          ch_clk [2], ch_rst_n [2], output logic [24:0] ch_addr [2], output logic ch_read [2], ch_write [2], output logic [575:0] ch_wdata [2],
  input  wire logic          ch_ready [2], input wire logic [575:0] ch_rdata [2], input wire logic ch_rvalid [2]
);
  logic sr [2], rr [2], wr [2], rv [2], room [2];
  assign seg_r = sr[0] & sr[1]; assign rs_r = rr[0] & rr[1]; assign ws_r = wr[0] & wr[1]; assign rd_v = rv[0] & rv[1]; assign wd_room = room[0] & room[1];
  for (genvar c = 0; c < 2; c++) begin : g_c
    nc_mem_ch #(.RING_WORDS(RING_WORDS), .MAX_OUTSTANDING(MAX_OUTSTANDING), .QUEUE(QUEUE)) u (
      .clk, .rst_n, .seg_v(seg_v & seg_r), .seg_r(sr[c]), .seg({seg_words, seg_addr[c]}), .avail(avail[c]), .rel(rel[c]), .win_req(win_req[c]), .win_base(win_base[c]), .win_valid(win_valid[c]),
      .win_data(win_data[c]), .rs_v(rs_v & rs_r), .rs_r(rr[c]), .rs({rs_words, rs_addr[c]}), .rd_v(rv[c]), .rd_pop(rd_pop & rd_v), .rd_d(rd_d[c]), .ws_v(ws_v & ws_r), .ws_r(wr[c]), .ws({ws_words, ws_addr[c]}),
      .wd_v, .wd_room(room[c]), .wd_d(wd_d[c]), .ch_clk(ch_clk[c]), .ch_rst_n(ch_rst_n[c]), .ch_addr(ch_addr[c]), .ch_read(ch_read[c]), .ch_write(ch_write[c]), .ch_wdata(ch_wdata[c]),
      .ch_ready(ch_ready[c]), .ch_rdata(ch_rdata[c]), .ch_rvalid(ch_rvalid[c]));
  end
endmodule

// queue of segments, core clock -> channel clock (Gray pointers), and the walk through them: one address per pop
module nc_seg #(parameter int QUEUE = 16) (
  input wire logic clk, rst_n, push, input wire logic [49:0] din, output logic room, input wire logic rclk, rrst_n, output logic v, output logic [24:0] addr, left, input wire logic pop
);
  localparam int QW = $clog2(QUEUE);
  (* ramstyle = "MLAB" *) logic [49:0] q [QUEUE];
  logic [QW:0] wp, rp, wg, rg, wg_s, rg_s; logic nv; logic [49:0] nx;
  function automatic logic [QW:0] g2b(input logic [QW:0] g); logic [QW:0] b; b[QW] = g[QW]; for (int i = QW - 1; i >= 0; i--) b[i] = b[i+1] ^ g[i]; return b; endfunction
  tf_sync #(QW+1) u_rg (.clk, .d(rg), .q(rg_s));
  tf_sync #(QW+1) u_wg (.clk(rclk), .d(wg), .q(wg_s));
  assign room = (QW+1)'(wp - g2b(rg_s)) < (QW+1)'(QUEUE - 1);
  always_ff @(posedge clk) begin
    if (push) begin q[wp[QW-1:0]] <= din; wp <= wp + 1'b1; end
    wg <= wp ^ (wp >> 1);                                               // one cycle after the data
    if (!rst_n) begin wp <= '0; wg <= '0; end
  end
  wire logic take = nv && (!v || (pop && left == 25'd1));
  always_ff @(posedge rclk) begin
    if (pop) begin addr <= addr + 25'd1; left <= left - 25'd1; if (left == 25'd1) v <= 1'b0; end
    if (take) begin {left, addr} <= nx; v <= 1'b1; end
    if ((!nv || take) && (wg_s != (rp ^ (rp >> 1)))) begin nx <= q[rp[QW-1:0]]; nv <= 1'b1; rp <= rp + 1'b1; end
    else if (take) nv <= 1'b0;
    rg <= rp ^ (rp >> 1);
    if (!rrst_n) begin v <= 1'b0; nv <= 1'b0; rp <= '0; rg <= '0; end
  end
endmodule

// dual-clock FIFO in block RAM, first word falls through; cnt / space are seen a few cycles late, on the safe side
module nc_fifo_dc #(parameter int W = 576, parameter int A = 9) (
  input wire logic wclk, wrst_n, push, input wire logic [W-1:0] din, output logic [A:0] used, input wire logic rclk, rrst_n, output logic v, output logic [W-1:0] dout, input wire logic pop, output logic [A:0] cnt
);
  import tf_core_pkg::*;
  logic [W-1:0] mem [2**A]; logic [A:0] wp, rp, wg, rg, wg_s, rg_s, wb;
  tf_sync #(A+1) u_r (.clk(wclk), .d(rg), .q(rg_s));
  tf_sync #(A+1) u_w (.clk(rclk), .d(wg), .q(wg_s));
  always_ff @(posedge wclk) begin
    if (push) begin mem[wp[A-1:0]] <= din; wp <= wp + 1'b1; end
    wg <= wp ^ (wp >> 1); used <= wp - (A+1)'(gray2bin(32'(rg_s)));
    if (!wrst_n) begin wp <= '0; wg <= '0; used <= '0; end
  end
  wire logic rd = (wb != rp) && (!v || pop);
  assign cnt = (wb - rp) + (A+1)'(v);
  always_ff @(posedge rclk) begin
    wb <= (A+1)'(gray2bin(32'(wg_s)));
    if (rd) begin dout <= mem[rp[A-1:0]]; rp <= rp + 1'b1; v <= 1'b1; end else if (pop) v <= 1'b0;
    rg <= rp ^ (rp >> 1);
    if (!rrst_n) begin wb <= '0; rp <= '0; rg <= '0; v <= 1'b0; end
  end
endmodule

module nc_mem_ch #(parameter int RING_WORDS = 8192, parameter int MAX_OUTSTANDING = 64, parameter int QUEUE = 16) (
  input  wire logic clk, rst_n,
  input  wire logic seg_v, output logic seg_r, input wire logic [49:0] seg,
  output logic [31:0] avail, input wire logic [31:0] rel, input wire logic win_req, input wire logic [31:0] win_base, output logic win_valid, output logic [2303:0] win_data,
  input  wire logic rs_v, output logic rs_r, input wire logic [49:0] rs, output logic rd_v, input wire logic rd_pop, output logic [575:0] rd_d,
  input  wire logic ws_v, output logic ws_r, input wire logic [49:0] ws, input wire logic wd_v, output logic wd_room, input wire logic [575:0] wd_d,
  input  wire logic ch_clk, ch_rst_n, output logic [24:0] ch_addr, output logic ch_read, ch_write, output logic [575:0] ch_wdata, input wire logic ch_ready, input wire logic [575:0] ch_rdata, input wire logic ch_rvalid
);
  import tf_core_pkg::*;
  localparam int RW = $clog2(RING_WORDS / 4), SA = 9;                      // state FIFOs: 512 words
  // ---- three request generators ----------------------------------------------------------------------------------------------------------------------
  logic wv, sv, xv, wp, sp, xp; logic [24:0] wa, sa, xa, wl, sl, xl;
  nc_seg #(.QUEUE(QUEUE)) u_w (.clk, .rst_n, .push(seg_v), .din(seg), .room(seg_r), .rclk(ch_clk), .rrst_n(ch_rst_n), .v(wv), .addr(wa), .left(wl), .pop(wp));
  nc_seg #(.QUEUE(QUEUE)) u_s (.clk, .rst_n, .push(rs_v), .din(rs), .room(rs_r), .rclk(ch_clk), .rrst_n(ch_rst_n), .v(sv), .addr(sa), .left(sl), .pop(sp));
  nc_seg #(.QUEUE(QUEUE)) u_x (.clk, .rst_n, .push(ws_v), .din(ws), .room(ws_r), .rclk(ch_clk), .rrst_n(ch_rst_n), .v(xv), .addr(xa), .left(xl), .pop(xp));
  logic [31:0] rel_ch, issued, written; logic [SA:0] s_used, x_cnt, s_cnt, x_used; logic s_push, xdv; logic [575:0] xd; logic [7:0] fly, s_fly; logic w_ok, s_ok;
  tf_cdc_bus #(32) u_rel (.a_clk(clk), .a_rst_n(rst_n), .a_data(rel), .b_clk(ch_clk), .b_rst_n(ch_rst_n), .b_data(rel_ch));
  // ---- choice: register in front of DDR4 -----------------------------------------------------------------------------------------------------------------
  logic o_v; logic wmode; logic [6:0] wburst; logic kind [256]; logic [7:0] kw, kr;
  wire logic next = !o_v || ch_ready;
  wire logic do_x = next && wmode && xv && xdv;
  wire logic do_s = next && !do_x && !wmode && sv && s_ok;
  wire logic do_w = next && !do_x && !wmode && !do_s && wv && w_ok;
  assign xp = do_x; assign sp = do_s; assign wp = do_w;
  assign ch_read = o_v & ~ch_write;
  always_ff @(posedge ch_clk) begin
    // the counters are one request behind, hence the margins
    w_ok <= ((issued - rel_ch) + 32'd3 < 32'(RING_WORDS)) && (fly + 8'd3 < 8'(MAX_OUTSTANDING));
    s_ok <= (10'(s_used) + 10'(s_fly) + 10'd3 < 10'd512) && (fly + 8'd3 < 8'(MAX_OUTSTANDING));
    if (next) begin
      o_v <= do_x | do_s | do_w; ch_write <= do_x; ch_addr <= do_x ? xa : do_s ? sa : wa; ch_wdata <= xd;
    end
    if (do_w) issued <= issued + 32'd1;
    if (do_s | do_w) begin kind[kw] <= do_s; kw <= kw + 8'd1; end
    fly <= fly + 8'(do_s | do_w) - 8'(ch_rvalid);
    s_fly <= s_fly + 8'(do_s) - 8'(s_push);
    // writing: 64 words or the rest of the segment are there; at most 64 at a time
    if (!wmode) begin if (xv && (x_cnt >= 10'd64 || 25'(x_cnt) >= xl)) begin wmode <= 1'b1; wburst <= 7'd64; end end
    else if (do_x) begin wburst <= wburst - 7'd1; if (wburst == 7'd1 || xl == 25'd1) wmode <= 1'b0; end
    if (!ch_rst_n) begin o_v <= 1'b0; ch_write <= 1'b0; issued <= '0; w_ok <= 1'b0; s_ok <= 1'b0; fly <= '0; s_fly <= '0; kw <= '0; wmode <= 1'b0; end
  end
  // ---- read data: to the ring or to the state FIFO -----------------------------------------------------------------------------------------------------------
  logic [575:0] wd_p, wd_r, bq [4]; logic wv_p, wv_r, sv_p; logic [31:0] wgray, wgray_s; logic [RW-1:0] rrow [4];
  assign s_push = sv_p;
  always_ff @(posedge ch_clk) begin
    wv_p <= ch_rvalid && !kind[kr]; sv_p <= ch_rvalid && kind[kr]; wd_p <= ch_rdata; wv_r <= wv_p; wd_r <= wd_p;
    if (ch_rvalid) kr <= kr + 8'd1;
    if (wv_r) written <= written + 32'd1;
    wgray <= bin2gray(written + 32'(wv_r));
    if (!ch_rst_n) begin wv_p <= 1'b0; sv_p <= 1'b0; wv_r <= 1'b0; written <= '0; wgray <= '0; kr <= '0; end
  end
  nc_fifo_dc #(.W(576), .A(SA)) u_sf (.wclk(ch_clk), .wrst_n(ch_rst_n), .push(s_push), .din(wd_p), .used(s_used), .rclk(clk), .rrst_n(rst_n), .v(rd_v), .dout(rd_d), .pop(rd_pop), .cnt(s_cnt));
  nc_fifo_dc #(.W(576), .A(SA)) u_xf (.wclk(clk), .wrst_n(rst_n), .push(wd_v), .din(wd_d), .used(x_used), .rclk(ch_clk), .rrst_n(ch_rst_n), .v(xdv), .dout(xd), .pop(do_x), .cnt(x_cnt));
  assign wd_room = (x_used < 10'd440);
  // ---- ring, core side --------------------------------------------------------------------------------------------------------------------------------------------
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
