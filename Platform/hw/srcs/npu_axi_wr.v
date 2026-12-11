`timescale 1ns / 1ps

// B: AXI write DMA for INT8 result row segments. A segment is 1..16 bytes
// that are contiguous in DDR at an arbitrary byte address. It is written as
// one INCR burst of aligned 32-bit words (split once if it crosses 4 KiB);
// WSTRB enables exactly the segment's bytes, so bytes outside Y keep their
// DDR value and every Y byte is stored once. AW is sent before its W beats.
// Up to MAX_OUTSTANDING bursts may wait for B; any BRESP error sets `error`.
// `abort` stops accepting new segments; a started segment always finishes so
// AXI valid signals are never withdrawn. `idle` = nothing left to send or to
// acknowledge. `clear` (while idle) resets the error.
module npu_axi_wr #(
    parameter integer MAX_OUTSTANDING = 8
) (
    input  wire clk, rst_n,
    input  wire clear, abort,

    input  wire seg_valid,
    output wire seg_ready,
    input  wire [31:0] seg_addr,
    input  wire [4:0] seg_len,
    input  wire [127:0] seg_data,

    output wire idle,
    output reg  error,

    output wire [31:0] awaddr,
    output wire [7:0] awlen,
    output wire awvalid,
    input  wire awready,
    output wire [31:0] wdata,
    output wire [3:0] wstrb,
    output wire wlast,
    output wire wvalid,
    input  wire wready,
    input  wire [1:0] bresp,
    input  wire bvalid,
    output wire bready
);
    localparam [7:0] OUTSTANDING_LIMIT = MAX_OUTSTANDING[7:0];
    localparam [1:0] S_IDLE = 2'd0, S_AW = 2'd1, S_W = 2'd2;
    reg [1:0] state;

    reg [159:0] bytes;      // Segment shifted to its offset in the first word.
    reg [19:0]  strobes;
    reg [31:0]  word_addr;  // Word address of the current burst.
    reg [2:0]   beat;       // Beat index from the start of the segment.
    reg [2:0]   beats_left; // Beats of the segment not yet sent.
    reg [2:0]   burst_left; // Beats of the current burst not yet sent.
    reg [7:0]   outstanding;

    wire [10:0] to_boundary = 11'd1024 - {1'b0, word_addr[11:2]};
    wire [2:0] burst = {8'b0, beats_left} > to_boundary ? to_boundary[2:0] : beats_left;

    assign seg_ready = state == S_IDLE && !abort;
    wire seg_fire = seg_valid && seg_ready;
    wire [5:0] seg_span = {4'b0, seg_addr[1:0]} + {1'b0, seg_len} + 6'd3;

    assign awaddr = word_addr;
    assign awlen = {5'b0, burst - 3'd1};
    assign awvalid = state == S_AW && outstanding != OUTSTANDING_LIMIT;
    assign wvalid = state == S_W;
    assign wdata = bytes[32 * beat +: 32];
    assign wstrb = strobes[4 * beat +: 4];
    assign wlast = burst_left == 3'd1;
    assign bready = 1'b1;
    wire aw_fire = awvalid && awready;
    wire w_fire = wvalid && wready;
    wire b_fire = bvalid && bready;

    assign idle = state == S_IDLE && outstanding == 0;

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            outstanding <= 0;
            error <= 0;
        end else begin
            outstanding <= outstanding + (aw_fire ? 8'd1 : 8'd0) - (b_fire ? 8'd1 : 8'd0);
            if (b_fire && bresp != 2'b00) error <= 1;
            case (state)
                S_IDLE: if (seg_fire) begin
                    bytes <= {32'b0, seg_data} << (8 * seg_addr[1:0]);
                    strobes <= ((20'd1 << seg_len) - 20'd1) << seg_addr[1:0];
                    word_addr <= {seg_addr[31:2], 2'b00};
                    beat <= 0;
                    beats_left <= seg_span[4:2];
                    state <= S_AW;
                end
                S_AW: if (aw_fire) begin
                    burst_left <= burst;
                    state <= S_W;
                end
                S_W: if (w_fire) begin
                    beat <= beat + 3'd1;
                    beats_left <= beats_left - 3'd1;
                    burst_left <= burst_left - 3'd1;
                    word_addr <= word_addr + 32'd4;
                    if (burst_left == 3'd1) state <= beats_left == 3'd1 ? S_IDLE : S_AW;
                end
                default: state <= S_IDLE;
            endcase
            if (clear && idle) error <= 0;
        end
    end
endmodule
