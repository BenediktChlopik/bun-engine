// bun-engine new core (NC) - matrix unit with its job list and the memory interface of the board: the block that reads all weights of the model.
// A job is accepted long before it runs. Its weights are requested from DDR4 at once, behind those of the jobs before it; it starts when the matrix before it has
// been issued and, if it has .fence, when `fence_ok` says so for the job at the head (`head`).
`default_nettype none
module nc_mat import nc_pkg::*; #(parameter int RING_WORDS = 8192, parameter int MAX_OUTSTANDING = 64, parameter int SW = 10) (
  input  wire logic            clk, rst_n,
  input  wire logic            jv, output logic jr,                                          // jr: room for at least one more after a push in flight
  input  wire job_t            job, input wire logic [SW-1:0] side,                          // side: anything that belongs to the job, for the fence
  input  wire logic [24:0]     addr [2], input wire logic [24:0] words,
  output logic                 head_v, output job_t head, output logic [SW-1:0] head_side, input wire logic fence_ok,
  input  wire logic            aw_v, input wire logic [2:0] aw_tok, input wire logic [7:0] aw_line, input wire logic [1183:0] aw_data,
  input  wire logic            stall,
  output logic                 st_v, st_two, st_end, output logic [15:0] st_row, output logic [7:0] st_en, output logic [7:0][2:0] st_tok, output logic [9:0] st_tag,
  output logic [31:0]          st_y [2][TOK],
  output logic                 jd_v, output logic [9:0] jd_tag, output logic idle,
  input  wire logic            or_re, or_ch, input wire logic [2:0] or_tok, input wire logic [11:0] or_row8, output logic [255:0] or_data,
  // states of the linear attention (nc_mem.sv)
  input  wire logic            rs_v, output logic rs_r, input wire logic [24:0] rs_addr [2], input wire logic [24:0] rs_words, output logic rd_v, input wire logic rd_pop, output logic [575:0] rd_d [2],
  input  wire logic            ws_v, output logic ws_r, input wire logic [24:0] ws_addr [2], input wire logic [24:0] ws_words, input wire logic wd_v, output logic wd_room, input wire logic [575:0] wd_d [2],
  input  wire logic            ch_clk [2], ch_rst_n [2], output logic [24:0] ch_addr [2], output logic ch_read [2], ch_write [2], output logic [575:0] ch_wdata [2], input wire logic ch_ready [2],
  input  wire logic [575:0]    ch_rdata [2], input wire logic ch_rvalid [2]
);
  logic sr, pop; logic [4:0] cnt; logic [31:0] avail [2], rel [2], win_base [2]; logic win_req [2], win_valid [2]; logic [2303:0] win_data [2];
  assign jr = sr && (cnt < 5'd12);
  nc_fifo #(.W($bits(job_t) + SW), .D(16)) u_q (.clk, .rst_n, .push(jv), .din({side, job}), .pop(head_v && pop), .dout({head_side, head}), .v(head_v), .cnt);
  nc_mvu u_mvu (.clk, .rst_n, .aw_v, .aw_tok, .aw_line, .aw_data, .job_v(head_v), .job_r(pop), .job(head), .fence_ok, .stall, .idle, .avail, .win_req, .win_base,
                .win_valid, .win_data, .rel, .st_v, .st_two, .st_end, .st_row, .st_en, .st_tok, .st_tag, .st_y, .jd_v, .jd_tag, .or_re, .or_ch, .or_tok, .or_row8, .or_data);
  nc_mem #(.RING_WORDS(RING_WORDS), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u_mem (.clk, .rst_n, .seg_v(jv), .seg_r(sr), .seg_addr(addr), .seg_words(words), .avail, .rel, .win_req, .win_base,
                .win_valid, .win_data, .rs_v, .rs_r, .rs_addr, .rs_words, .rd_v, .rd_pop, .rd_d, .ws_v, .ws_r, .ws_addr, .ws_words, .wd_v, .wd_room, .wd_d,
                .ch_clk, .ch_rst_n, .ch_addr, .ch_read, .ch_write, .ch_wdata, .ch_ready, .ch_rdata, .ch_rvalid);
endmodule
`default_nettype wire
