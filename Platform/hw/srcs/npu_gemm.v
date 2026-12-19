`timescale 1ns / 1ps

// Local A/B interface. Load X[row,k], W[slab_col,k], and Q[slab_col] by
// valid/ready; each A-owned slot has full K. With shared_qparams use Q[0].
// A W slot holds a slab of up to 16 * 2048 / 2^kw_log columns of 4 * 2^kw_log
// bytes each (kw_log is fixed for a job, 2^kw_log >= K/4); tile_group selects
// 32 of its columns. A valid tile has 1..7 rows, 1..32 columns and 1..2048 K
// elements. Results use microtile-local coordinates, row-major, and retain
// their values until accepted.
// tile_ready returns as soon as a tile's last K element has been issued, so
// the next tile computes while this one drains out of the PE array and its
// results stream; tile_done marks this tile's last accepted result.
// While a tile computes (tile_ready low) its X/W/Q slots are locked; its Q
// slot stays locked until its last result has entered the output pipeline.
// tile_swap (X-stationary FC, see npu_dispatch.v): the W buffer holds the
// activations and the X slots stream weight rows, so a result row is an output
// feature and a column a token; Qparams are taken by row and the results are
// read out column by column.
module npu_gemm (
    input  wire clk, rst_n,

    input  wire sparse_x,
    input  wire [3:0] kw_log,   // job constant: words per W column = 2^kw_log

    input  wire x_valid, x_slot,
    input  wire [2:0] x_row,
    input  wire [10:0] x_k,
    input  wire [31:0] x_data,   // x_cnt bytes for k = x_k, x_k+1, ... (lane 0 first)
    input  wire [2:0] x_cnt,
    output wire x_ready,

    input  wire w_valid, w_slot,
    input  wire [7:0] w_col,
    input  wire [10:0] w_k,
    input  wire [31:0] w_data,
    input  wire [2:0] w_cnt,
    // 0: w_cnt bytes of column w_col for k = w_k, w_k+1, ...
    // 1: w_cnt bytes of k = w_k for columns w_col, w_col+1, ... (w_col % 4 == 0)
    input  wire w_spread,
    output wire w_ready,

    input  wire q_valid, q_slot,
    input  wire [7:0] q_col,
    input  wire signed [31:0] q_bias, q_mult, q_shift,
    output wire q_ready,

    input  wire tile_valid, tile_x_slot, tile_w_slot, tile_q_slot, tile_swap,
    input  wire [2:0] tile_group,
    input  wire [2:0] tile_m,
    input  wire [5:0] tile_n,
    input  wire [11:0] tile_k,
    input  wire tile_shared_qparams,
    input  wire signed [8:0] tile_x_offset, tile_w_offset,
    input  wire signed [31:0] tile_zero_point, tile_min, tile_max,
    output wire tile_ready,
    output reg  tile_done,

    output wire result_valid,
    input  wire result_ready,
    output wire [2:0] result_row,
    output wire [4:0] result_col,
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
    localparam integer ROWS = 7;
    localparam integer COLS = 32;
    // Last K element issued -> BRAM -> skew -> ROWS-1/COLS-1 hops -> DSP A/B,
    // M and P registers -> result register of PE(ROWS-1, COLS-1).
    localparam integer DRAIN = ROWS - 1 + COLS - 1 + 7;
    localparam integer DRAIN_WIDTH = $clog2(DRAIN + 1);
    localparam integer STAGES = 7;

    localparam IDLE = 1'b0, FEED = 1'b1;
    reg state;

    reg active_x_slot, active_w_slot, active_q_slot, active_swap, shared_qparams;
    reg [2:0] active_group;
    reg [2:0] active_m;
    reg [5:0] active_n;
    reg [11:0] active_k, issue_k;
    reg [10:0] rd_base0, rd_base1;   // W word of slab column 32g / 32g + 16, k = 0
    reg signed [8:0] x_offset, w_offset;
    reg signed [31:0] zero_point, clamp_min, clamp_max;

    // A tile whose last K element has been issued but whose sums are still on
    // their way to the PEs' result registers. Its output parameters wait here;
    // the readout below starts when every PE has its sum.
    reg cap_pending;
    reg [DRAIN_WIDTH-1:0] drain_left;
    reg p_q_slot, p_swap, p_shared;
    reg [2:0] p_group, p_m;
    reg [5:0] p_n;
    reg signed [31:0] p_zero_point, p_min, p_max;

    // Output engine: the PEs' result registers hold the drained tile; o_* are
    // its parameters.
    reg o_active;                    // results not yet issued
    reg o_q_slot, o_swap, o_shared;
    reg [2:0] o_group;
    reg [2:0] o_m;
    reg [5:0] o_n;
    reg [2:0] o_row;
    reg [4:0] o_col;
    reg signed [31:0] o_zero_point, o_min, o_max;

    // A tile's last K element is issued only when the tile before it has
    // issued all its results to the output pipeline: from then on the PEs
    // overwrite their result registers with the new tile.
    wire accept_tile = tile_valid && tile_ready;
    reg active_sparse;
    (* ram_style = "distributed" *) reg [3:0] nonzero_mask [0:2047];
    wire [10:0] mask_wr = {w_slot, w_col[5], w_k[10:2]};
    wire [10:0] mask_rd = {active_w_slot, active_group[0], issue_k[10:2]};
    wire [3:0] seen_bytes = {w_data[31:24] != 8'h80, w_data[23:16] != 8'h80,
                             w_data[15:8] != 8'h80, w_data[7:0] != 8'h80};

    // Store a union over the 32 tokens. The first token initializes the
    // word, so back-to-back jobs do not reuse a previous tile's mask.
    always @(posedge clk)
        if (sparse_x && w_valid && w_ready)
            nonzero_mask[mask_wr] <= seen_bytes |
                                    (w_col[4:0] == 0 ? 4'd0 : nonzero_mask[mask_wr]);

    // Keep the first and last K even for an all-zero tile. They initialize
    // the accumulator and use the existing drain and result protocol.
    wire [3:0] endpoints = {issue_k[10:2] == 9'd511, 2'b0, issue_k[10:2] == 0};
    wire [3:0] k_mask = (nonzero_mask[mask_rd] | endpoints) & (4'hf << issue_k[1:0]);
    wire [1:0] lane = k_mask[0] ? 2'd0 : k_mask[1] ? 2'd1 : k_mask[2] ? 2'd2 : 2'd3;
    wire [11:0] k_index = active_sparse ? {issue_k[11:2], lane} : issue_k;
    wire skip_word = active_sparse && k_mask == 0;
    wire last_k = k_index + 12'd1 == active_k;
    wire issue = state == FEED && !skip_word && (!last_k || (!o_active && !cap_pending));
    // BRAM read enable: every FEED cycle, not just `issue` cycles. A read's
    // data is used only in the cycle after an issue (bram_valid), so extra
    // reads are ignored; this keeps the sparse-mask lookup and last_k compare
    // off the enable of all X/W BRAMs (timing). Active slots are never
    // written during FEED, so these reads never collide with a write.
    wire feed = state == FEED;
    reg bram_valid, bram_first, bram_last;
    wire [7:0] x_read [0:ROWS-1];
    wire [7:0] w_read [0:COLS-1];

    assign tile_ready = state == IDLE;
    assign x_ready = tile_ready || x_slot != active_x_slot;
    assign w_ready = tile_ready || w_slot != active_w_slot;
    // The output engine still reads the drained tiles' Qparams.
    assign q_ready = (tile_ready || q_slot != active_q_slot) &&
                     !(o_active && q_slot == o_q_slot) && !(cap_pending && q_slot == p_q_slot);

    // X: bank by PE row, both slots in each dual-port RAM. Read and write
    // addresses use separate ports; active slots are immutable. Each bank is
    // split into 4 byte lanes (lane = k mod 4) so up to 4 consecutive k can be
    // written in one cycle at any alignment: lane L takes byte (L - k0) mod 4
    // of the write, at word k0/4 or k0/4 + 1.
    // W: 16 banks of 4 byte lanes. Slab column c lives in bank c mod 16 at word
    // (c / 16) * 2^kw_log + k/4 of its slot, with byte k in lane
    // (k + 2 * c[4]) mod 4: in every cycle the 32 columns of a tile read 32
    // different lanes (columns c and c + 16 two lanes apart). A write takes
    // up to 4 consecutive k of one column, or (w_spread, transposed W) one k
    // of up to 4 consecutive columns from a multiple of 4 (4 banks).
    genvar r, c, l;
    reg [1:0] read_lane;
    always @(posedge clk) if (issue) read_lane <= k_index[1:0];
    wire [15:0] lk_idx [0:3];
    assign lk_idx[0] = lk_idx0;
    assign lk_idx[1] = lk_idx1;
    assign lk_idx[2] = lk_idx2;
    assign lk_idx[3] = lk_idx3;
    reg [1:0] w_lane [0:3];     // LayerNorm: W byte lane per bank group (= per table)
    integer tl;
    always @(posedge clk) if (ln_mode && lk_en)
        for (tl = 0; tl < 4; tl = tl + 1) w_lane[tl] <= lk_idx[tl][1:0];
    // W write. LayerNorm tables keep unrotated lanes at word {col[5:4], k/4}.
    wire w_rot = !ln_mode && w_col[4];
    wire [10:0] w_base = ln_mode ? {w_col[5:4], 9'b0} : {7'b0, w_col[7:4]} << kw_log;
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
                if (feed)
                    read_data <= mem[{active_x_slot, k_index[10:2]}];
            end
        end
    end
    // Read word per lane: lane (k + 2h) mod 4 holds byte k of the tile's
    // columns with c[4] = h; the other two lanes are idle this cycle.
    wire [10:0] lane_word [0:3];
    for (l = 0; l < 4; l = l + 1) begin : gen_lane_word
        localparam [1:0] LANE = l;
        wire [1:0] d = LANE - k_index[1:0];
        assign lane_word[l] = (d[1] ? rd_base1 : rd_base0) | {2'b0, k_index[10:2]};
    end
    for (c = 0; c < 16; c = c + 1) begin : gen_w_bank
        wire [7:0] lane_data [0:3];
        wire [1:0] lane_hi = read_lane + 2'd2;
        assign w_read[c] = lane_data[ln_mode ? w_lane[c / 4] : read_lane];
        assign w_read[c + 16] = lane_data[lane_hi];
        wire [15:0] o = lk_idx[c / 4];
        wire w_en = ln_mode ? lk_en : feed;
        localparam [3:0] BANK = c;
        // Spread write: byte J of the word is column w_col + J (bank group
        // BANK[3:2] = w_col[3:2]); all its columns share w_col[7:4], so one
        // lane (off == 0) at one word takes it in each of the group's banks.
        localparam [1:0] J = BANK[1:0];
        wire spread_hit = w_col[3:2] == BANK[3:2] && {1'b0, J} < w_cnt;
        for (l = 0; l < 4; l = l + 1) begin : gen_lane
            localparam [1:0] LANE = l;
            (* ram_style = "block" *) reg [7:0] mem [0:4095];
            reg [7:0] read_data;
            wire [1:0] off = LANE - w_k[1:0] - {w_rot, 1'b0};
            wire [10:0] at = w_k + {9'b0, off};
            wire [11:0] w_at = ln_mode ? {o[15:13], o[10:2]} : {active_w_slot, lane_word[l]};
            wire hit = w_spread ? spread_hit && off == 2'd0
                                : w_col[3:0] == BANK && {1'b0, off} < w_cnt;
            assign lane_data[l] = read_data;
            always @(posedge clk) begin
                if (w_valid && w_ready && hit)
                    mem[{w_slot, w_base | {2'b0, at[10:2]}}] <=
                        w_spread ? w_data[8 * J +: 8] : w_data[8 * off +: 8];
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

    // Skew makes X[r,k] and W[c,k] arrive at PE(r,c) together. Rows beyond M,
    // columns beyond N and idle cycles carry 0, so a PE may keep adding.
    // The X path also carries the first/last flags of a tile's K run:
    // {first, last, signed 9-bit operand}.
    wire [10:0] x_path [0:ROWS-1][0:COLS];
    wire [8:0] w_path [0:ROWS][0:COLS-1];
    wire signed [31:0] sums [0:ROWS-1][0:COLS-1];

    generate
    for (r = 0; r < ROWS; r = r + 1) begin : gen_x_skew
        reg [10:0] delay_line [0:r];
        integer step;
        always @(posedge clk) begin
            delay_line[0] <= {bram_first, bram_last,
                              bram_valid && active_m > r ?
                                  $signed({x_read[r][7], x_read[r]}) + x_offset : 9'sd0};
            for (step = 1; step <= r; step = step + 1)
                delay_line[step] <= delay_line[step-1];
        end
        assign x_path[r][0] = delay_line[r];
    end
    for (c = 0; c < COLS; c = c + 1) begin : gen_w_skew
        reg [8:0] delay_line [0:c];
        integer step;
        always @(posedge clk) begin
            delay_line[0] <= bram_valid && active_n > c ?
                                 $signed({w_read[c][7], w_read[c]}) + w_offset : 9'sd0;
            for (step = 1; step <= c; step = step + 1)
                delay_line[step] <= delay_line[step-1];
        end
        assign w_path[0][c] = delay_line[c];
    end
    // One DSP48 per PE: operand registers, product register and an
    // accumulator that restarts on the first K element of a tile (P = M
    // instead of P + M). After the last K element the accumulator is copied
    // to the PE's result register (sum).
    for (r = 0; r < ROWS; r = r + 1) begin : gen_pe_row
        for (c = 0; c < COLS; c = c + 1) begin : gen_pe_col
            // Keep the operand forwarding in fabric flip-flops. Absorbed into
            // DSP48 A/B registers they form ACOUT/BCOUT->ACIN/BCIN cascades
            // with ~0.5 ns of delay, which fail hold (-0.007 ns) against the
            // template's duplicate CLK100MHZ definition (.xdc may not change).
            (* keep = "true" *) reg [10:0] x_forward;
            (* keep = "true" *) reg [8:0] w_forward;
            reg signed [8:0] a, b;
            (* use_dsp = "yes" *) reg signed [17:0] m;
            (* use_dsp = "yes" *) reg signed [31:0] p;
            reg first_a, last_a, first_m, last_m, last_p;
            reg signed [31:0] sum;
            wire signed [31:0] m_wide = {{14{m[17]}}, m};   // sign-extended product
            assign x_path[r][c+1] = x_forward;
            assign w_path[r+1][c] = w_forward;
            assign sums[r][c] = sum;
            always @(posedge clk) begin
                x_forward <= x_path[r][c];
                w_forward <= w_path[r][c];
                a <= x_path[r][c][8:0];
                b <= w_path[r][c];
                {first_a, last_a} <= x_path[r][c][10:9];
                m <= a * b;
                {first_m, last_m} <= {first_a, last_a};
                p <= (first_m ? 32'sd0 : p) + m_wide;
                last_p <= last_m;
                if (last_p) sum <= p;
            end
        end
    end
    endgenerate

    reg [95:0] q_mem [0:511];
    reg signed [31:0] bias_read, mult_read, shift_read;
    reg [STAGES-1:0] y_valid, y_last;
    reg [2:0] y_row [0:STAGES-1];
    reg [4:0] y_col [0:STAGES-1];
    reg signed [31:0] raw [0:STAGES-1];
    reg signed [31:0] biased [1:STAGES-1];

    wire advance = !result_valid || result_ready;
    wire select_result = o_active;          // never in ext_mode
    wire last_result = {1'b0, o_row} + 4'd1 == {1'b0, o_m} &&
                       {1'b0, o_col} + 6'd1 == o_n;
    wire [7:0] q_index = o_shared ? 8'b0 : o_swap ? {5'b0, o_row} : {o_group, o_col};
    reg signed [31:0] mult_bias, mult_shift, mult_left, mult_ready;
    reg [4:0] right_left, right_mul, right_high;
    reg signed [63:0] product_q;
    reg signed [31:0] high, shifted, with_offset;
    assign ext_ready = advance;
    assign result_value = with_offset;
    reg signed [31:0] ext_b_q;
    reg [4:0] ext_shift_q;
    always @(posedge clk) if (advance) begin
        ext_b_q <= ext_b;
        ext_shift_q <= ext_shift;
    end

    always @(posedge clk) begin
        if (q_valid && q_ready) q_mem[{q_slot, q_col}] <= {q_bias, q_mult, q_shift};
        if (advance && select_result)
            {bias_read, mult_read, shift_read} <= q_mem[{o_q_slot, q_index}];
    end

    wire signed [63:0] nudged = product_q + 64'sd1073741824;
    wire [31:0] mask = (32'd1 << right_high) - 32'd1;
    wire [31:0] remainder = $unsigned(high) & mask;
    wire [31:0] threshold = (mask >> 1) + {31'b0, high[31]};
    wire signed [31:0] rounded = (high >>> right_high) +
                                  $signed({31'b0, remainder > threshold});

    // All epilogue stages stall together so data, coordinates and final
    // completion stay aligned through arbitrary downstream backpressure.
    integer stage;
    always @(posedge clk) begin
        if (advance) begin
            raw[0] <= ext_mode ? ext_a : sums[o_row][o_col];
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
            bram_first <= 0;
            bram_last <= 0;
            y_valid <= 0;
            y_last <= 0;
            tile_done <= 0;
            cap_pending <= 0;
            o_active <= 0;
        end else begin
            bram_valid <= issue;
            bram_first <= issue && k_index == 0;
            bram_last <= issue && last_k;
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
                else if (o_swap) begin                  // column by column
                    if ({1'b0, o_row} + 4'd1 == {1'b0, o_m}) begin
                        o_row <= 0;
                        o_col <= o_col + 1'b1;
                    end else o_row <= o_row + 1'b1;
                end else if ({1'b0, o_col} + 6'd1 == o_n) begin
                    o_col <= 0;
                    o_row <= o_row + 1'b1;
                end else o_col <= o_col + 1'b1;
            end
            // Every PE has its sum: start the readout.
            if (cap_pending) begin
                if (drain_left != 0) drain_left <= drain_left - 1'b1;
                else begin
                    cap_pending <= 0;
                    o_active <= 1;
                    o_row <= 0;
                    o_col <= 0;
                    o_q_slot <= p_q_slot;
                    o_swap <= p_swap;
                    o_shared <= p_shared;
                    o_group <= p_group;
                    o_m <= p_m;
                    o_n <= p_n;
                    o_zero_point <= p_zero_point;
                    o_min <= p_min;
                    o_max <= p_max;
                end
            end
            case (state)
                IDLE: if (accept_tile) begin
                    active_x_slot <= tile_x_slot;
                    active_w_slot <= tile_w_slot;
                    active_q_slot <= tile_q_slot;
                    active_swap <= tile_swap;
                    active_sparse <= sparse_x;
                    active_group <= tile_group;
                    active_m <= tile_m;
                    active_n <= tile_n;
                    active_k <= tile_k;
                    rd_base0 <= {7'b0, tile_group, 1'b0} << kw_log;
                    rd_base1 <= {7'b0, tile_group, 1'b1} << kw_log;
                    shared_qparams <= tile_shared_qparams;
                    x_offset <= tile_x_offset;
                    w_offset <= tile_w_offset;
                    zero_point <= tile_zero_point;
                    clamp_min <= tile_min;
                    clamp_max <= tile_max;
                    issue_k <= 0;
                    state <= FEED;
                end
                FEED: if (skip_word) begin
                    issue_k <= {issue_k[11:2] + 10'd1, 2'b0};
                end else if (issue) begin
                    if (last_k) begin
                        cap_pending <= 1;
                        drain_left <= DRAIN[DRAIN_WIDTH-1:0];
                        p_q_slot <= active_q_slot;
                        p_swap <= active_swap;
                        p_shared <= shared_qparams;
                        p_group <= active_group;
                        p_m <= active_m;
                        p_n <= active_n;
                        p_zero_point <= zero_point;
                        p_min <= clamp_min;
                        p_max <= clamp_max;
                        state <= IDLE;
                    end else issue_k <= k_index + 12'd1;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
