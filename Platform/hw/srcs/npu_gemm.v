`timescale 1ns / 1ps

// Local A/B interface. Load X[row,k], W[slab_col,k], and Q[slab_col] by
// valid/ready; each A-owned slot has full K. With shared_qparams use Q[0].
// tile_group selects 16 of the 64 slab columns; a valid tile has 1..8 rows,
// 1..16 columns and 1..2048 K elements. Results use microtile-local
// coordinates, row-major, and retain their values until accepted.
// tile_ready returns as soon as a tile's sums are copied out of the PE array
// (after FEED and FLUSH), so the next tile can start while this tile's
// results still stream; tile_done marks this tile's last accepted result.
// While a tile computes (tile_ready low) its X/W/Q slots are locked; its Q
// slot stays locked until its last result has entered the output pipeline.
module npu_gemm (
    input  wire clk, rst_n,

    input  wire x_valid, x_slot,
    input  wire [2:0] x_row,
    input  wire [10:0] x_k,
    input  wire [31:0] x_data,   // x_cnt bytes for k = x_k, x_k+1, ... (lane 0 first)
    input  wire [2:0] x_cnt,
    output wire x_ready,

    input  wire w_valid, w_slot,
    input  wire [5:0] w_col,
    input  wire [10:0] w_k,
    input  wire [31:0] w_data,
    input  wire [2:0] w_cnt,
    output wire w_ready,

    input  wire q_valid, q_slot,
    input  wire [5:0] q_col,
    input  wire signed [31:0] q_bias, q_mult, q_shift,
    output wire q_ready,

    input  wire tile_valid, tile_x_slot, tile_w_slot,
    input  wire [1:0] tile_group,
    input  wire [3:0] tile_m,
    input  wire [4:0] tile_n,
    input  wire [11:0] tile_k,
    input  wire tile_shared_qparams,
    input  wire signed [8:0] tile_x_offset, tile_w_offset,
    input  wire signed [31:0] tile_zero_point, tile_min, tile_max,
    output wire tile_ready,
    output reg  tile_done,

    output wire result_valid,
    input  wire result_ready,
    output wire [2:0] result_row,
    output wire [3:0] result_col,
    output wire signed [7:0] result_data,
    output wire signed [31:0] result_acc, result_biased,

    // LayerNorm table lookups (npu_ln.v), only while no tile runs: ln_mode
    // gives the W buffers' read side to four independent 64 KB tables.
    // Byte o of table T is stored at slot o[15], w_col {o[14:13], T, o[12:11]},
    // w_k o[10:0], so table T owns banks 4T..4T+3 and every table answers one
    // lookup per cycle. lk_dataT belongs to the lk_idxT of two cycles before;
    // everything holds while lk_en is low.
    input  wire ln_mode, lk_en,
    input  wire [15:0] lk_idx0, lk_idx1, lk_idx2, lk_idx3,
    output wire [7:0] lk_data0, lk_data1, lk_data2, lk_data3,

    // Softmax engine (npu_softmax.v), only while no tile runs: ext_mode feeds
    // the requantization pipeline with ext_a * ext_b instead of the sums, and
    // result_value = RoundingDivideByPOT(SRDHM(ext_a, ext_b), ext_shift) - 128
    // comes out with result_valid/result_ready (result_data: clamped to int8).
    input  wire ext_mode, ext_valid,
    output wire ext_ready,
    input  wire signed [31:0] ext_a, ext_b,
    input  wire [4:0] ext_shift,
    output wire signed [31:0] result_value
);
    localparam integer ROWS = 8;
    localparam integer COLS = 16;
    // Last BRAM issue -> skew input -> ROWS-1/COLS-1 hops -> product -> sum.
    localparam integer DRAIN = ROWS - 1 + COLS - 1 + 3;
    localparam integer DRAIN_WIDTH = $clog2(DRAIN + 1);
    localparam integer STAGES = 7;

    localparam [1:0] IDLE = 2'd0, FEED = 2'd1, FLUSH = 2'd2, COPY = 2'd3;
    reg [1:0] state;

    reg active_x_slot, active_w_slot, shared_qparams;
    reg [1:0] active_group;
    reg [3:0] active_m;
    reg [4:0] active_n;
    reg [11:0] active_k, issue_k;
    reg signed [8:0] x_offset, w_offset;
    reg signed [31:0] zero_point, clamp_min, clamp_max;
    reg [DRAIN_WIDTH-1:0] drain_left;

    wire accept_tile = tile_valid && tile_ready;
    wire issue = state == FEED;
    reg bram_valid;
    wire [7:0] x_read [0:ROWS-1];
    wire [7:0] w_read [0:COLS-1];

    // Output engine.  When a tile's FLUSH is over, its sums are copied to
    // hold[][] (state COPY, once the previous tile's results have all been
    // issued) and the PE array returns to IDLE for the next tile while the
    // results stream out of hold through the requantization pipeline.
    // o_* are the copied tile's parameters.
    reg signed [31:0] hold [0:ROWS-1][0:COLS-1];
    reg o_active;                    // hold has results not yet issued
    reg o_w_slot, o_shared;
    reg [1:0] o_group;
    reg [3:0] o_m;
    reg [4:0] o_n;
    reg [2:0] o_row;
    reg [3:0] o_col;
    reg signed [31:0] o_zero_point, o_min, o_max;

    assign tile_ready = state == IDLE;
    assign x_ready = tile_ready || x_slot != active_x_slot;
    assign w_ready = tile_ready || w_slot != active_w_slot;
    // The output engine still reads the copied tile's Qparams (o_w_slot).
    assign q_ready = (tile_ready || q_slot != active_w_slot) && !(o_active && q_slot == o_w_slot);

    // Bank by PE row/column, put both slots in each dual-port RAM.
    // Read and write addresses use separate ports; active slots are immutable.
    // Each bank is split into 4 byte lanes (lane = k mod 4) so up to 4
    // consecutive k can be written in one cycle at any alignment: lane L
    // takes byte (L - k0) mod 4 of the write, at word k0/4 or k0/4 + 1.
    genvar r, c, l;
    reg [1:0] read_lane;
    always @(posedge clk) if (issue) read_lane <= issue_k[1:0];
    wire [15:0] lk_idx [0:3];
    assign lk_idx[0] = lk_idx0;
    assign lk_idx[1] = lk_idx1;
    assign lk_idx[2] = lk_idx2;
    assign lk_idx[3] = lk_idx3;
    reg [1:0] w_lane [0:3];     // W byte lane per bank group (= per table)
    integer tl;
    always @(posedge clk) if (ln_mode ? lk_en : issue)
        for (tl = 0; tl < 4; tl = tl + 1)
            w_lane[tl] <= ln_mode ? lk_idx[tl][1:0] : issue_k[1:0];
    generate
    for (r = 0; r < ROWS; r = r + 1) begin : gen_x_bank
        wire [7:0] lane_data [0:3];
        assign x_read[r] = lane_data[read_lane];
        for (l = 0; l < 4; l = l + 1) begin : gen_lane
            localparam [1:0] LANE = l;
            (* ram_style = "block" *) reg [7:0] mem [0:1023];
            reg [7:0] read_data;
            wire [1:0] off = LANE - x_k[1:0];
            wire [10:0] at = x_k + {9'b0, off};
            assign lane_data[l] = read_data;
            always @(posedge clk) begin
                if (x_valid && x_ready && x_row == r && {1'b0, off} < x_cnt)
                    mem[{x_slot, at[10:2]}] <= x_data[8 * off +: 8];
                if (issue)
                    read_data <= mem[{active_x_slot, issue_k[10:2]}];
            end
        end
    end
    for (c = 0; c < COLS; c = c + 1) begin : gen_w_bank
        wire [7:0] lane_data [0:3];
        assign w_read[c] = lane_data[w_lane[c[3:2]]];
        wire [15:0] o = lk_idx[c[3:2]];
        wire w_en = ln_mode ? lk_en : issue;
        wire [11:0] w_at = ln_mode ? {o[15:13], o[10:2]}
                                   : {active_w_slot, active_group, issue_k[10:2]};
        for (l = 0; l < 4; l = l + 1) begin : gen_lane
            localparam [1:0] LANE = l;
            (* ram_style = "block" *) reg [7:0] mem [0:4095];
            reg [7:0] read_data;
            wire [1:0] off = LANE - w_k[1:0];
            wire [10:0] at = w_k + {9'b0, off};
            assign lane_data[l] = read_data;
            always @(posedge clk) begin
                if (w_valid && w_ready && w_col[3:0] == c && {1'b0, off} < w_cnt)
                    mem[{w_slot, w_col[5:4], at[10:2]}] <= w_data[8 * off +: 8];
                if (w_en) read_data <= mem[w_at];
            end
        end
    end
    endgenerate

    // Lookup data: lane by w_lane, bank of the table by the registered index.
    genvar t;
    generate
    for (t = 0; t < 4; t = t + 1) begin : gen_lookup
        reg [1:0] bank;
        reg [7:0] data;
        wire [7:0] b0 = w_read[4 * t], b1 = w_read[4 * t + 1],
                   b2 = w_read[4 * t + 2], b3 = w_read[4 * t + 3];
        always @(posedge clk) if (lk_en) begin
            bank <= lk_idx[t][12:11];
            data <= bank[1] ? (bank[0] ? b3 : b2) : (bank[0] ? b1 : b0);
        end
    end
    endgenerate
    assign lk_data0 = gen_lookup[0].data;
    assign lk_data1 = gen_lookup[1].data;
    assign lk_data2 = gen_lookup[2].data;
    assign lk_data3 = gen_lookup[3].data;

    // Operand validity travels with each centered operand. Skew makes X[r,k]
    // and W[c,k] arrive at PE(r,c) together, without feeding padded K bytes.
    // Each path word is {valid, signed 9-bit operand}.
    wire [9:0] x_path [0:ROWS-1][0:COLS];
    wire [9:0] w_path [0:ROWS][0:COLS-1];
    wire signed [31:0] sums [0:ROWS-1][0:COLS-1];

    generate
    for (r = 0; r < ROWS; r = r + 1) begin : gen_x_skew
        reg [9:0] delay_line [0:r];
        integer step;
        always @(posedge clk) begin
            delay_line[0] <= {bram_valid && active_m > r,
                              $signed({x_read[r][7], x_read[r]}) + x_offset};
            for (step = 1; step <= r; step = step + 1)
                delay_line[step] <= delay_line[step-1];
        end
        assign x_path[r][0] = delay_line[r];
    end
    for (c = 0; c < COLS; c = c + 1) begin : gen_w_skew
        reg [9:0] delay_line [0:c];
        integer step;
        always @(posedge clk) begin
            delay_line[0] <= {bram_valid && active_n > c,
                              $signed({w_read[c][7], w_read[c]}) + w_offset};
            for (step = 1; step <= c; step = step + 1)
                delay_line[step] <= delay_line[step-1];
        end
        assign w_path[0][c] = delay_line[c];
    end
    for (r = 0; r < ROWS; r = r + 1) begin : gen_pe_row
        for (c = 0; c < COLS; c = c + 1) begin : gen_pe_col
            // Keep the operand forwarding in fabric flip-flops. Absorbed into
            // DSP48 A/B registers they form ACOUT/BCOUT->ACIN/BCIN cascades
            // with ~0.5 ns of delay, which fail hold (-0.007 ns) against the
            // template's duplicate CLK100MHZ definition (.xdc may not change).
            (* keep = "true" *) reg [9:0] x_forward, w_forward;
            reg signed [31:0] sum;
            (* use_dsp = "yes" *) reg signed [17:0] product;
            reg product_valid;
            assign x_path[r][c+1] = x_forward;
            assign w_path[r+1][c] = w_forward;
            assign sums[r][c] = sum;
            always @(posedge clk) begin
                x_forward <= x_path[r][c];
                w_forward <= w_path[r][c];
                product <= $signed(x_path[r][c][8:0]) * $signed(w_path[r][c][8:0]);
                product_valid <= x_path[r][c][9] && w_path[r][c][9];
                if (accept_tile)
                    sum <= 0;
                else if (product_valid && (state == FEED || state == FLUSH))
                    sum <= sum + {{14{product[17]}}, product};
            end
        end
    end
    endgenerate

    reg [95:0] q_mem [0:127];
    reg signed [31:0] bias_read, mult_read, shift_read;
    reg [STAGES-1:0] y_valid, y_last;
    reg [2:0] y_row [0:STAGES-1];
    reg [3:0] y_col [0:STAGES-1];
    reg signed [31:0] raw [0:STAGES-1];
    reg signed [31:0] biased [1:STAGES-1];

    wire advance = !result_valid || result_ready;
    wire select_result = o_active;          // never in ext_mode
    wire last_result = {1'b0, o_row} + 4'd1 == o_m &&
                       {1'b0, o_col} + 5'd1 == o_n;
    assign ext_ready = advance;
    assign result_value = with_offset;
    reg signed [31:0] ext_b_q;
    reg [4:0] ext_shift_q;
    always @(posedge clk) if (advance) begin
        ext_b_q <= ext_b;
        ext_shift_q <= ext_shift;
    end
    wire [5:0] q_index = o_shared ? 6'b0 : {o_group, o_col};

    always @(posedge clk) begin
        if (q_valid && q_ready) q_mem[{q_slot, q_col}] <= {q_bias, q_mult, q_shift};
        if (advance && select_result)
            {bias_read, mult_read, shift_read} <= q_mem[{o_w_slot, q_index}];
    end

    reg signed [31:0] mult_bias, mult_shift, mult_left, mult_ready;
    reg [4:0] right_left, right_mul, right_high;
    reg signed [63:0] product_q;
    reg signed [31:0] high, shifted, with_offset;
    wire signed [63:0] nudged = product_q + 64'sd1073741824;
    wire [31:0] mask = (32'd1 << right_high) - 32'd1;
    wire [31:0] remainder = $unsigned(high) & mask;
    wire [31:0] threshold = (mask >> 1) + {31'b0, high[31]};
    wire signed [31:0] rounded = (high >>> right_high) +
                                  $signed({31'b0, remainder > threshold});

    // All epilogue stages stall together so data, coordinates and final
    // completion stay aligned through arbitrary downstream backpressure.
    integer stage, rr, cc;
    always @(posedge clk) begin
        if (advance) begin
            raw[0] <= ext_mode ? ext_a : hold[o_row][o_col];
            biased[1] <= raw[0] + (ext_mode ? 32'sd0 : bias_read);
            mult_bias <= ext_mode ? ext_b_q : mult_read;
            mult_shift <= ext_mode ? -$signed({27'b0, ext_shift_q}) : shift_read;
            mult_ready <= mult_bias;
            mult_left <= mult_shift > 0 ? biased[1] <<< mult_shift[4:0] : biased[1];
            right_left <= mult_shift < 0 ? -mult_shift[4:0] : 5'b0;
            product_q <= mult_left * mult_ready;
            right_mul <= right_left;
            // gemmlowp's signed nudge + division toward zero is equivalent
            // to adding 2^30 then doing an arithmetic shift, except MIN*MIN.
            high <= product_q == 64'sh4000000000000000 ? 32'sh7fffffff : $signed(nudged[62:31]);
            right_high <= right_mul;
            shifted <= rounded;
            with_offset <= shifted + o_zero_point;
            // Final clamp is combinational on the held output stage.
            y_row[0] <= o_row;
            y_col[0] <= o_col;
            for (stage = 1; stage < STAGES; stage = stage + 1) begin
                raw[stage] <= raw[stage-1];
                y_row[stage] <= y_row[stage-1];
                y_col[stage] <= y_col[stage-1];
            end
            for (stage = 2; stage < STAGES; stage = stage + 1)
                biased[stage] <= biased[stage-1];
        end
    end

    assign result_valid = y_valid[STAGES-1];
    assign result_row = y_row[STAGES-1];
    assign result_col = y_col[STAGES-1];
    assign result_acc = raw[STAGES-1];
    assign result_biased = biased[STAGES-1];
    assign result_data = with_offset < o_min ? o_min[7:0] :
                         with_offset > o_max ? o_max[7:0] : with_offset[7:0];

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            bram_valid <= 0;
            y_valid <= 0;
            y_last <= 0;
            tile_done <= 0;
            o_active <= 0;
        end else begin
            bram_valid <= issue;
            tile_done <= 0;
            if (ext_mode) begin
                o_zero_point <= -32'sd128;
                o_min <= -32'sd128;
                o_max <= 32'sd127;
            end
            if (advance) begin
                y_valid <= {y_valid[STAGES-2:0], ext_mode ? ext_valid : select_result};
                y_last <= {y_last[STAGES-2:0], select_result && last_result};
            end
            if (result_valid && result_ready && y_last[STAGES-1]) tile_done <= 1;
            if (advance && select_result) begin
                if (last_result) o_active <= 0;
                else if ({1'b0, o_col} + 5'd1 == o_n) begin
                    o_col <= 0;
                    o_row <= o_row + 1'b1;
                end else o_col <= o_col + 1'b1;
            end
            case (state)
                IDLE: if (accept_tile) begin
                    active_x_slot <= tile_x_slot;
                    active_w_slot <= tile_w_slot;
                    active_group <= tile_group;
                    active_m <= tile_m;
                    active_n <= tile_n;
                    active_k <= tile_k;
                    shared_qparams <= tile_shared_qparams;
                    x_offset <= tile_x_offset;
                    w_offset <= tile_w_offset;
                    zero_point <= tile_zero_point;
                    clamp_min <= tile_min;
                    clamp_max <= tile_max;
                    issue_k <= 0;
                    state <= FEED;
                end
                FEED: if (issue_k + 12'd1 == active_k) begin
                    drain_left <= DRAIN[DRAIN_WIDTH-1:0];
                    state <= FLUSH;
                end else begin
                    issue_k <= issue_k + 12'd1;
                end
                FLUSH: if (drain_left == 1) state <= COPY;
                    else drain_left <= drain_left - 1'b1;
                // Sums are final (no updates outside FEED/FLUSH).
                COPY: if (!o_active) begin
                    for (rr = 0; rr < ROWS; rr = rr + 1)
                        for (cc = 0; cc < COLS; cc = cc + 1)
                            hold[rr][cc] <= sums[rr][cc];
                    o_active <= 1;
                    o_row <= 0;
                    o_col <= 0;
                    o_w_slot <= active_w_slot;
                    o_shared <= shared_qparams;
                    o_group <= active_group;
                    o_m <= active_m;
                    o_n <= active_n;
                    o_zero_point <= zero_point;
                    o_min <= clamp_min;
                    o_max <= clamp_max;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
