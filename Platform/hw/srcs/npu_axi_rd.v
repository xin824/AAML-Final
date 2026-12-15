`timescale 1ns / 1ps

// B: AXI read DMA. Each command names one contiguous DDR byte span
// [addr, addr+len). The span is fetched with 32-bit INCR bursts (at most
// MAX_BURST beats, never crossing a 4 KiB boundary) and returned in order as
// bytes (byte mode) or as aligned words (word mode: addr and len multiples of
// 4). Several spans and bursts may be in flight; a burst is issued only when
// the data FIFO has room for all of its beats, so RREADY never stalls.
//
// Multi-byte mode (C, step 9): in byte mode with `out_multi` high, one
// handshake returns all bytes left in the current word (`out_cnt`, 1..4, in
// `out_pack` from lane 0 on), so an aligned span streams at 4 bytes/cycle.
//
// Any RRESP error or malformed burst (RLAST in the wrong beat) sets `error`.
// With `abort` high no new bursts start, queued spans and buffered data are
// dropped, and remaining R beats are drained; `quiet` reports that nothing is
// outstanding on AR/R any more. `clear` (only while quiet) resets the error.
module npu_axi_rd #(
    parameter integer DEPTH_LOG2 = 6,
    parameter integer MAX_BURST = 16,
    parameter integer META_LOG2 = 2,
    parameter integer BURST_LOG2 = 2
) (
    input  wire clk, rst_n,
    input  wire clear, abort,

    input  wire cmd_valid,
    output wire cmd_ready,
    input  wire [31:0] cmd_addr,
    input  wire [15:0] cmd_len,
    input  wire cmd_word,

    output wire out_valid,
    input  wire out_ready,
    output wire [7:0] out_byte,
    output wire [31:0] out_word,
    output wire out_last,
    input  wire out_multi,
    output wire [2:0] out_cnt,
    output wire [31:0] out_pack,

    output wire quiet,
    output reg  error,

    output wire [31:0] araddr,
    output wire [7:0] arlen,
    output wire arvalid,
    input  wire arready,
    input  wire [31:0] rdata,
    input  wire [1:0] rresp,
    input  wire rvalid, rlast,
    output wire rready
);
    localparam integer DEPTH = 1 << DEPTH_LOG2;
    localparam integer META = 1 << META_LOG2;
    localparam integer BURSTS = 1 << BURST_LOG2;
    localparam [DEPTH_LOG2+1:0] DEPTH_W = DEPTH[DEPTH_LOG2+1:0];
    localparam [BURST_LOG2:0] BURSTS_W = BURSTS[BURST_LOG2:0];
    localparam [META_LOG2:0] META_W = META[META_LOG2:0];
    localparam [15:0] MAX_BURST_W = MAX_BURST[15:0];

    // ---------------- span metadata FIFO (AR side -> unpack side) ----------
    reg [1:0]  meta_off  [0:META-1];
    reg [15:0] meta_len  [0:META-1];
    reg        meta_word [0:META-1];
    reg [META_LOG2-1:0] meta_wr, meta_rd;
    reg [META_LOG2:0] meta_count;

    // ---------------- AR generator ------------------------------------------
    reg        ar_active;          // a span still has words to request
    reg [31:0] ar_next;            // next word-aligned address to request
    reg [15:0] ar_words;           // words of the span not yet requested
    reg        ar_pending;         // registered AR, held until ARREADY
    reg [31:0] ar_addr_r;
    reg [7:0]  ar_len_r;
    reg [DEPTH_LOG2:0] fifo_count;
    reg [DEPTH_LOG2:0] reserved;   // beats requested, not yet received
    reg [BURST_LOG2:0] bursts;     // bursts requested, RLAST not yet seen
    reg [7:0]  burst_len [0:BURSTS-1];
    reg [BURST_LOG2-1:0] burst_wr, burst_rd;
    reg [7:0]  beat;               // beat index inside the oldest burst

    wire [10:0] to_boundary = 11'd1024 - {1'b0, ar_next[11:2]};
    wire [15:0] boundary_words = {5'b0, to_boundary};
    wire [15:0] cap = boundary_words < MAX_BURST_W ? boundary_words : MAX_BURST_W;
    wire [15:0] next_len = ar_words < cap ? ar_words : cap;
    wire [DEPTH_LOG2+1:0] after_burst = {1'b0, fifo_count} + {1'b0, reserved} +
                                        next_len[DEPTH_LOG2+1:0];
    wire [DEPTH_LOG2:0] next_beats = next_len[DEPTH_LOG2:0];
    wire can_issue = ar_active && !ar_pending && !abort && !error &&
                     bursts != BURSTS_W && after_burst <= DEPTH_W;

    assign cmd_ready = !ar_active && meta_count != META_W && !abort && !error;
    wire cmd_fire = cmd_valid && cmd_ready;
    wire [17:0] span_bytes = {16'b0, cmd_addr[1:0]} + {2'b0, cmd_len} + 18'd3;

    assign araddr = ar_addr_r;
    assign arlen = ar_len_r;
    assign arvalid = ar_pending;
    wire ar_fire = arvalid && arready;

    // ---------------- R side -------------------------------------------------
    assign rready = 1'b1; // Space was reserved before the burst was issued.
    wire r_fire = rvalid && rready;
    wire no_burst = bursts == 0;
    wire expect_last = !no_burst && beat == burst_len[burst_rd];
    wire bad_beat = r_fire && (no_burst || rlast != expect_last || rresp != 2'b00);
    wire drop = abort || error || bad_beat;
    wire push = r_fire && !drop;

    reg [31:0] fifo [0:DEPTH-1];
    reg [DEPTH_LOG2-1:0] fifo_wr, fifo_rd;

    // ---------------- unpack side --------------------------------------------
    reg [15:0] pos;    // bytes (byte mode) or words (word mode) already returned
    reg [1:0]  bpos_r;
    wire       has_meta = meta_count != 0;
    wire [1:0] head_off = meta_off[meta_rd];
    wire [15:0] head_len = meta_len[meta_rd];
    wire       head_word = meta_word[meta_rd];
    wire [1:0] bpos = pos == 0 ? head_off : bpos_r;
    wire [31:0] head_data = fifo[fifo_rd];

    assign out_valid = has_meta && fifo_count != 0 && !abort && !error;
    assign out_word = head_data;
    assign out_byte = head_data[8 * bpos +: 8];
    assign out_pack = head_data >> {bpos, 3'b000};
    wire multi = out_multi && !head_word;
    wire [15:0] remain = head_len - pos;
    wire [2:0] avail = 3'd4 - {1'b0, bpos};
    wire multi_last = remain <= {13'b0, avail};
    assign out_cnt = !multi ? 3'd1 : multi_last ? remain[2:0] : avail;
    assign out_last = head_word ? pos == (head_len >> 2) - 16'd1 :
                      multi ? multi_last : pos == head_len - 16'd1;
    wire out_fire = out_valid && out_ready;
    wire pop = out_fire && (head_word || multi || bpos == 2'd3 || out_last);
    wire meta_pop = out_fire && out_last;

    assign quiet = !ar_pending && bursts == 0;

    always @(posedge clk) begin
        if (cmd_fire) begin
            meta_off[meta_wr] <= cmd_addr[1:0];
            meta_len[meta_wr] <= cmd_len;
            meta_word[meta_wr] <= cmd_word;
        end
        if (push) fifo[fifo_wr] <= rdata;
        if (can_issue) burst_len[burst_wr] <= next_len[7:0] - 8'd1;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            meta_wr <= 0; meta_rd <= 0; meta_count <= 0;
            ar_active <= 0; ar_pending <= 0;
            fifo_count <= 0; reserved <= 0; fifo_wr <= 0; fifo_rd <= 0;
            bursts <= 0; burst_wr <= 0; burst_rd <= 0; beat <= 0;
            pos <= 0; bpos_r <= 0;
            error <= 0;
        end else begin
            // AR generator.
            if (cmd_fire) begin
                ar_active <= 1;
                ar_next <= {cmd_addr[31:2], 2'b00};
                ar_words <= span_bytes[17:2];
                meta_wr <= meta_wr + 1'b1;
            end
            if (can_issue) begin
                ar_pending <= 1;
                ar_addr_r <= ar_next;
                ar_len_r <= next_len[7:0] - 8'd1;
                ar_next <= ar_next + {14'b0, next_len, 2'b00};
                ar_words <= ar_words - next_len;
                if (ar_words == next_len) ar_active <= 0;
                burst_wr <= burst_wr + 1'b1;
            end
            if (ar_fire) ar_pending <= 0;

            // Outstanding bursts and reserved FIFO space.
            if (r_fire && !no_burst) begin
                if (rlast) begin
                    burst_rd <= burst_rd + 1'b1;
                    beat <= 0;
                end else beat <= beat + 1'b1;
            end
            bursts <= bursts + {{BURST_LOG2{1'b0}}, can_issue} -
                      {{BURST_LOG2{1'b0}}, r_fire && rlast && !no_burst};
            if (bad_beat) error <= 1;

            // FIFO occupancy. Reserved space is released by every beat that
            // belongs to a requested burst, kept or dropped.
            if (abort || error) begin
                fifo_count <= 0;
                fifo_rd <= fifo_wr;
                meta_count <= 0;
                meta_rd <= meta_wr;
                ar_active <= 0;
                pos <= 0;
            end else begin
                fifo_count <= fifo_count + {{DEPTH_LOG2{1'b0}}, push} -
                              {{DEPTH_LOG2{1'b0}}, pop};
                if (pop) fifo_rd <= fifo_rd + 1'b1;
                meta_count <= meta_count + {{META_LOG2{1'b0}}, cmd_fire} -
                              {{META_LOG2{1'b0}}, meta_pop};
                if (meta_pop) meta_rd <= meta_rd + 1'b1;
                if (out_fire) begin
                    pos <= out_last ? 16'd0 : pos + {13'b0, out_cnt};
                    bpos_r <= bpos + out_cnt[1:0];
                end
            end
            if (push) fifo_wr <= fifo_wr + 1'b1;
            reserved <= reserved + (can_issue ? next_beats : {(DEPTH_LOG2+1){1'b0}}) -
                        {{DEPTH_LOG2{1'b0}}, r_fire && reserved != 0};

            if (clear && quiet) begin
                error <= 0;
                reserved <= 0;
                beat <= 0;
            end
        end
    end
endmodule
