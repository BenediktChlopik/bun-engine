// bun-engine new core (NC) - the output: the K best tokens of every position, out of the output matrix that the matrix unit streams (nc_mvu.sv,
// jobs with .strm). Per channel a chain of K stages, one value per cycle for all 8 positions: every stage keeps the better of its own entry and
// the one that comes in, and hands the other on. After the stream stage r holds rank r of each position. The host merges channels and boards,
// which is exact: a token outside the top K of its part is not in the top K of the whole. Samplers that need every score (penalties, grammars)
// read the matrix unit's result memory instead.
// Order: score, then the lower token id. NaN is never ranked.
// A row of 2,048 columns gives at most one value per cycle and channel, what the chain takes; the bursts wait in a FIFO. `stall` holds the matrix
// unit back if a FIFO fills up (narrower rows).
`default_nettype none
module nc_topk import nc_pkg::*; #(parameter int K = 64, parameter int DEPTH = 64, parameter int STALL_AT = 8) (     // DEPTH - STALL_AT > 40 cycles from issue to stream
  input  wire logic        clk, rst_n,
  input  wire logic        clear,               // a new step: forget all entries; only while !busy
  input  wire logic [17:0] base [2],            // token id of row 0 of each channel ) both hold while the
  input  wire logic [15:0] rows [2],            // rows of each channel             ) results of a job stream; rows behind them are padding
  output logic             stall,               // to the matrix unit (nc_mvu.sv)
  // the matrix unit's stream
  input  wire logic        i_v, i_two,          // i_two: lanes 4 .. 7 are row + 1
  input  wire logic [15:0] i_row,
  input  wire logic [7:0]  i_en,
  input  wire logic [7:0][2:0] i_tok,           // position (token of the step) of each lane
  input  wire logic [31:0] i_y [2][TOK],
  output logic             busy,
  // read while !busy: rank rd_rank (0 = best) of position rd_tok in channel rd_ch, latency 3
  input  wire logic        rd_re, rd_ch,
  input  wire logic [2:0]  rd_tok,
  input  wire logic [$clog2(K)-1:0] rd_rank,
  output logic             rd_v,
  output logic             rd_ok,               // there is an entry (fewer rows than K: not every rank has one)
  output logic [31:0]      rd_score,
  output logic [17:0]      rd_id
);
  localparam int W = 18 + 1 + 8 + 24 + 32 * TOK;           // token id of the first row, two rows, lane enables, positions, scores
  function automatic logic [31:0] to_key(input logic [31:0] x);                                                          // unsigned order = float order
    return x[30:0] == 0 ? 32'h8000_0000 : x[31] ? ~x : {1'b1, x[30:0]};
  endfunction
  function automatic logic [31:0] from_key(input logic [31:0] k); return k[31] ? {1'b0, k[30:0]} : ~k; endfunction

  logic [1:0] fv, pop, s_v;
  logic [31:0] st_key [2][K]; logic [17:0] st_idx [2][K]; logic st_ok [2][K];                                            // readout of the stages
  logic [$clog2(DEPTH):0] used [2];
  assign stall = used[0] >= ($clog2(DEPTH)+1)'(STALL_AT) || used[1] >= ($clog2(DEPTH)+1)'(STALL_AT);
  for (genvar c = 0; c < 2; c++) begin : g_c
    wire logic [7:0] in_en = i_row >= rows[c] ? 8'd0 : (i_two && rows[c] - i_row == 16'd1) ? i_en & 8'h0F : i_en;      // without the padding
    logic [W-1:0] head;
    nc_fifo #(.W(W), .D(DEPTH)) u_f (.clk, .rst_n, .push(i_v && in_en != 8'd0), .din({base[c] + 18'(i_row), i_two, in_en, i_tok, i_y[c][7], i_y[c][6], i_y[c][5], i_y[c][4],
                                     i_y[c][3], i_y[c][2], i_y[c][1], i_y[c][0]}), .pop(pop[c]), .dout(head), .v(fv[c]), .cnt(used[c]));
    wire logic [17:0] h_id = head[W-1 -: 18];
    wire logic h_two = head[W-19];
    wire logic [7:0] h_en = head[W-20 -: 8];
    wire logic [23:0] h_tok = head[256 +: 24];
    logic [7:0] done;                                          // lanes of the head entry that are in the chain already
    wire logic [7:0] left = h_en & ~done;
    wire logic [7:0] one = left & (~left + 8'd1);              // the lowest of them
    logic [2:0] l;
    always_comb begin
      l = '0;
      for (int i = 7; i >= 0; i--) if (left[i]) l = 3'(i);
    end
    assign pop[c] = fv[c] && (left & ~one) == 8'd0;
    logic [2:0] v_id; logic [31:0] v_key; logic [17:0] v_idx;
    wire logic [31:0] y = head[32*l +: 32];
    always_ff @(posedge clk) begin
      s_v[c] <= fv[c] && left != 8'd0 && !(y[30:23] == 8'hFF && y[22:0] != 0) && rst_n;
      v_id <= h_tok[3*l +: 3]; v_key <= to_key(y); v_idx <= h_id + 18'(h_two & l[2]);
      done <= (pop[c] || !fv[c]) ? 8'd0 : done | one;
      if (!rst_n) done <= 8'd0;
    end

    // ---- the chain -------------------------------------------------------------------------------------------------------------------
    logic n_v [K+1]; logic [2:0] n_id [K+1]; logic [31:0] n_key [K+1]; logic [17:0] n_idx [K+1];
    assign n_v[0] = s_v[c]; assign n_id[0] = v_id; assign n_key[0] = v_key; assign n_idx[0] = v_idx;
    for (genvar s = 0; s < K; s++) begin : g_s
      nc_topk_stage u (.clk, .rst_n, .clear, .i_v(n_v[s]), .i_id(n_id[s]), .i_key(n_key[s]), .i_idx(n_idx[s]), .o_v(n_v[s+1]), .o_id(n_id[s+1]), .o_key(n_key[s+1]), .o_idx(n_idx[s+1]),
                       .rd_re(rd_re && rd_ch == 1'(c)), .rd_id(rd_tok), .rd_ok(st_ok[c][s]), .rd_key(st_key[c][s]), .rd_idx(st_idx[c][s]));
    end
  end

  // ---- busy: something in the FIFOs or still on its way down the chains -----------------------------------------------------------------
  localparam int QW = $clog2(K + 4);
  logic [QW-1:0] quiet;
  always_ff @(posedge clk) begin
    if (i_v || fv != 0 || s_v != 0) quiet <= QW'(K + 2);
    else if (quiet != 0) quiet <= quiet - 1'b1;
    if (!rst_n) quiet <= '0;
  end
  assign busy = i_v || fv != 0 || s_v != 0 || quiet != 0;

  // ---- readout: every stage reads, then two levels of multiplexers ---------------------------------------------------------------------
  localparam int RW = $clog2(K);
  localparam int G = (K + 7) / 8;
  logic r1, r2; logic c1, c2; logic [RW-1:0] k1, k2;
  logic [50:0] gm [G];
  always_ff @(posedge clk) begin
    r1 <= rd_re & rst_n; c1 <= rd_ch; k1 <= rd_rank; r2 <= r1; c2 <= c1; k2 <= k1;
    for (int g = 0; g < G; g++) begin
      logic [RW-1:0] s;
      s = RW'(g * 8) + RW'(k1 & RW'(7));
      gm[g] <= (int'(s) < K) ? {st_ok[c1][s], st_key[c1][s], st_idx[c1][s]} : 51'd0;
    end
    rd_v <= r2 & rst_n;
    begin
      logic [50:0] m;
      m = gm[int'(k2) >> 3];
      rd_ok <= m[50]; rd_score <= from_key(m[49:18]); rd_id <= m[17:0];
    end
  end
endmodule

// One stage: an entry per position. The better one of the own entry and the incoming one stays, the other one goes on to the next stage.
module nc_topk_stage (
  input  wire logic        clk, rst_n, clear,
  input  wire logic        i_v,
  input  wire logic [2:0]  i_id,
  input  wire logic [31:0] i_key,
  input  wire logic [17:0] i_idx,
  output logic             o_v,
  output logic [2:0]       o_id,
  output logic [31:0]      o_key,
  output logic [17:0]      o_idx,
  input  wire logic        rd_re,
  input  wire logic [2:0]  rd_id,
  output logic             rd_ok,
  output logic [31:0]      rd_key,
  output logic [17:0]      rd_idx
);
  (* ramstyle = "MLAB, no_rw_check" *) logic [49:0] mem [8];
  logic [7:0] full;
  wire logic [2:0] a = rd_re ? rd_id : i_id;                   // one read port: readout only while the chain is empty
  wire logic [49:0] m = mem[a];
  wire logic better = !full[i_id] || {i_key, ~i_idx} > {m[49:18], ~m[17:0]};
  always_ff @(posedge clk) begin
    o_v <= i_v && (!better || full[i_id]) && rst_n;            // a first entry stays, nothing goes on
    o_id <= i_id;
    {o_key, o_idx} <= better ? m : {i_key, i_idx};
    if (i_v && better) begin mem[i_id] <= {i_key, i_idx}; full[i_id] <= 1'b1; end
    if (rd_re) begin rd_ok <= full[rd_id]; {rd_key, rd_idx} <= m; end
    if (!rst_n || clear) full <= '0;
  end
endmodule

// for the simulation: the output unit behind the matrix unit, or fed by hand
module nc_topk_sim import nc_pkg::*; #(parameter int K = 64) (
  input  wire logic clk, rst_n, clear, input wire logic [17:0] base [2], input wire logic [15:0] rows [2],
  input  wire logic by_hand, input wire logic h_v, h_two, input wire logic [15:0] h_row, input wire logic [7:0] h_en, input wire logic [23:0] h_tok, input wire logic [31:0] h_y [2][TOK],
  output logic busy, stall, input wire logic rd_re, rd_ch, input wire logic [2:0] rd_tok, input wire logic [$clog2(K)-1:0] rd_rank,
  output logic rd_v, rd_ok, output logic [31:0] rd_score, output logic [17:0] rd_id,
  // the matrix unit
  input  wire logic aw_v, input wire logic [2:0] aw_tok, input wire logic [7:0] aw_line, input wire logic [1183:0] aw_data,
  input  wire logic job_v, output logic job_r, input wire job_t job, output logic idle,
  input  wire logic [31:0] avail [2], output logic win_req [2], output logic [31:0] win_base [2], input wire logic win_valid [2], input wire logic [2303:0] win_data [2],
  output logic [31:0] rel [2]
);
  logic st_v, st_two, st_end, jd_v; logic [15:0] st_row; logic [7:0] st_en; logic [7:0][2:0] st_tok; logic [9:0] st_tag, jd_tag; logic [31:0] st_y [2][TOK]; logic [255:0] or_data;
  nc_mvu u_mvu (.clk, .rst_n, .aw_v, .aw_tok, .aw_line, .aw_data, .job_v, .job_r, .job, .fence_ok(1'b1), .stall, .idle, .avail, .win_req, .win_base, .win_valid, .win_data, .rel,
                .st_v, .st_two, .st_end, .st_row, .st_en, .st_tok, .st_tag, .st_y, .jd_v, .jd_tag, .or_re(1'b0), .or_ch(1'b0), .or_tok('0), .or_row8('0), .or_data);
  logic [31:0] i_y [2][TOK];
  for (genvar c = 0; c < 2; c++) for (genvar t = 0; t < TOK; t++) assign i_y[c][t] = by_hand ? h_y[c][t] : st_y[c][t];
  nc_topk #(.K(K)) u (.clk, .rst_n, .clear, .base, .rows, .stall, .i_v(by_hand ? h_v : st_v), .i_two(by_hand ? h_two : st_two), .i_row(by_hand ? h_row : st_row), .i_en(by_hand ? h_en : st_en),
                      .i_tok(by_hand ? h_tok : st_tok), .i_y, .busy, .rd_re, .rd_ch, .rd_tok, .rd_rank, .rd_v, .rd_ok, .rd_score, .rd_id);
endmodule
`default_nettype wire
