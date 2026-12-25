// bun-engine new core (NC) - the GDN unit (nc_gdn.sv) with its states in DDR4. A state (one head of one layer, 64 KiB) is read, brought up to date and written back to the same
// place, while the matrix unit goes on with its weights: both share the memory interface in nc_mat.sv. Several users have states of their own and take turns,
// one job per user; `start_fresh` begins a new chat in a state without writing zeros first: the old content counts as zero, nothing of it is pending.
// Memory: 512 words per channel and state, 512 of the 576 bits used; beats 4i, 4i + 1 in word i of channel 0, 4i + 2, 4i + 3 in word i of channel 1.
`default_nettype none
module nc_gdn_mem import nc_pkg::*; (
  input  wire logic          clk, rst_n,
  input  wire logic          ld_v, ld_bank, input wire logic [2:0] ld_sel, ld_tok, input wire logic [3:0] ld_chunk, input wire logic [255:0] ld_data,
  // the state should be asked for early (`want`), long before the job itself (`start`), in the same order
  input  wire logic          want, output logic want_r, input wire logic [24:0] want_addr [2],
  input  wire logic          start, start_bank, start_fresh, input wire logic [3:0] start_m, output logic busy, done,
  output logic               o_v, output logic [6:0] o_row, output logic [31:0] o_o [TOK], o_d [TOK],
  output logic               rs_v, input wire logic rs_r, output logic [24:0] rs_addr [2], rs_words, input wire logic rd_v, output logic rd_pop, input wire logic [575:0] rd_d [2],
  output logic               ws_v, input wire logic ws_r, output logic [24:0] ws_addr [2], ws_words, output logic wd_v, input wire logic wd_room, output logic [575:0] wd_d [2]
);
  assign want_r = rs_r & ws_r;
  assign rs_v = want & want_r; assign ws_v = want & want_r; assign rs_addr = want_addr; assign ws_addr = want_addr; assign rs_words = 25'd512; assign ws_words = 25'd512;
  logic si_v, si_r, so_v, fresh; logic [255:0] si_d, so_d; logic [1:0] ib, ob; logic [767:0] sh;
  always_ff @(posedge clk) if (start) fresh <= start_fresh;                  // the state of this job arrives after its start
  assign si_v = rd_v && wd_room;                                             // the result comes back a few cycles later and cannot wait
  assign si_d = fresh ? 256'd0 : ib[1] ? (ib[0] ? rd_d[1][511:256] : rd_d[1][255:0]) : (ib[0] ? rd_d[0][511:256] : rd_d[0][255:0]);
  assign rd_pop = si_v && si_r && (ib == 2'd3);
  always_ff @(posedge clk) begin
    if (si_v && si_r) ib <= ib + 2'd1;
    wd_v <= so_v && (ob == 2'd3) && rst_n;
    if (so_v) begin sh <= {so_d, sh[767:256]}; ob <= ob + 2'd1; end
    if (so_v && ob == 2'd3) begin wd_d[0] <= {64'd0, sh[511:0]}; wd_d[1] <= {64'd0, so_d, sh[767:512]}; end
    if (!rst_n) begin ib <= '0; ob <= '0; end
  end
  nc_gdn u (.clk, .rst_n, .ld_v, .ld_bank, .ld_sel, .ld_tok, .ld_chunk, .ld_data, .start, .start_bank, .start_m(start_fresh ? 4'd0 : start_m), .busy, .done, .si_v, .si_r, .si_d, .so_v, .so_d, .o_v, .o_row, .o_o, .o_d);
endmodule

// for the simulation: the unit next to the matrix unit, on the same DDR4
module nc_gdn_sys import nc_pkg::*; (
  input  wire logic clk, rst_n, input wire logic jv, output logic jr, input wire job_t job, input wire logic [24:0] addr [2], input wire logic [24:0] words, output logic jd_v,
  output logic head_v, input wire logic fence_ok, output logic st_v, output logic [15:0] st_row, output logic [9:0] st_tag, output logic [31:0] st_y [2][TOK],
  input  wire logic aw_v, input wire logic [2:0] aw_tok, input wire logic [7:0] aw_line, input wire logic [1183:0] aw_data,
  input  wire logic ld_v, ld_bank, input wire logic [2:0] ld_sel, ld_tok, input wire logic [3:0] ld_chunk, input wire logic [255:0] ld_data,
  input  wire logic want, output logic want_r, input wire logic [24:0] want_addr [2], input wire logic start, start_bank, start_fresh, input wire logic [3:0] start_m, output logic busy, done,
  output logic o_v, output logic [6:0] o_row, output logic [31:0] o_o [TOK], o_d [TOK],
  input  wire logic ch_clk [2], ch_rst_n [2], output logic [24:0] ch_addr [2], output logic ch_read [2], ch_write [2], output logic [575:0] ch_wdata [2], input wire logic ch_ready [2],
  input  wire logic [575:0] ch_rdata [2], input wire logic ch_rvalid [2]
);
  logic rs_v, rs_r, rd_v, rd_pop, ws_v, ws_r, wd_v, wd_room; logic [24:0] rs_addr [2], ws_addr [2], rs_words, ws_words; logic [575:0] rd_d [2], wd_d [2];
  nc_mat u_mat (.clk, .rst_n, .jv, .jr, .job, .side('0), .addr, .words, .head_v, .head(), .head_side(), .fence_ok, .aw_v, .aw_tok, .aw_line, .aw_data, .stall(1'b0),
                .st_v, .st_two(), .st_end(), .st_row, .st_en(), .st_tok(), .st_tag, .st_y, .jd_v, .jd_tag(), .idle(), .or_re(1'b0), .or_ch(1'b0), .or_tok('0), .or_row8('0), .or_data(),
                .rs_v, .rs_r, .rs_addr, .rs_words, .rd_v, .rd_pop, .rd_d, .ws_v, .ws_r, .ws_addr, .ws_words, .wd_v, .wd_room, .wd_d, .ch_clk, .ch_rst_n, .ch_addr, .ch_read, .ch_write, .ch_wdata, .ch_ready,
                .ch_rdata, .ch_rvalid);
  nc_gdn_mem u_gdn (.clk, .rst_n, .ld_v, .ld_bank, .ld_sel, .ld_tok, .ld_chunk, .ld_data, .want, .want_r, .want_addr, .start, .start_bank, .start_fresh, .start_m, .busy, .done, .o_v, .o_row, .o_o, .o_d,
                    .rs_v, .rs_r, .rs_addr, .rs_words, .rd_v, .rd_pop, .rd_d, .ws_v, .ws_r, .ws_addr, .ws_words, .wd_v, .wd_room, .wd_d);
endmodule
`default_nettype wire
