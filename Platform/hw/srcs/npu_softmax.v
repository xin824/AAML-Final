`timescale 1ns / 1ps

// B: int8 softmax engine. Same arithmetic as the CPU kernel (softmax.cc, i.e.
// TFLM's reference softmax with its exp() values tabulated in Prepare), so
// each output byte equals the CPU kernel's. For each row of n int8 values:
//   y[c] = lut[x[c] ^ 80]                     (identity, or the fused MUL)
//   k[c] = max(y) - y[c]
//   s    = sum(exp_acc[k[c]])                 (Q12.19)
//   h    = leading zeros of s;  d = (s << h) >> 1
//   r    = 1 / (2 d) by three Newton steps    (gemmlowp, Q0.31)
//   out  = min(127, RoundingDivideByPOT(SRDHM(exp0[k[c]], r), 35 - h) - 128)
// All multiplications run in the GEMM's requantization pipeline, which is
// idle during a softmax job. Three rows are in flight: while the output unit
// issues row r one element per cycle, the sum unit adds up row r+1 and runs
// its seven Newton multiplications (they go first, so each delays row r by
// one cycle), and the loader fills a free buffer with a later row. The
// pipeline returns results in order; a tag per request tells Newton results
// from output bytes.
module npu_softmax (
    input  wire clk, rst_n,
    input  wire start,              // one cycle; the job inputs hold until done
    input  wire abort,              // drop everything, return to idle
    output wire idle,
    output reg  done,               // one cycle

    // Job (descriptor fields).
    input  wire [31:0] x_addr, y_addr, tab_addr,
    input  wire [31:0] rows,        // >= 1
    input  wire [31:0] n,           // 1..256
    input  wire [31:0] x_stride, y_stride,

    // AXI read DMA (byte mode, multi-byte beats).
    output reg         rd_cmd_valid,
    input  wire        rd_cmd_ready,
    output reg  [31:0] rd_cmd_addr,
    output reg  [15:0] rd_cmd_len,
    input  wire        rd_valid,
    output wire        rd_ready,
    input  wire [2:0]  rd_cnt,
    input  wire [31:0] rd_pack,
    input  wire        rd_last,

    // Requantization pipeline:
    // rq_out = RoundingDivideByPOT(SRDHM(rq_a, rq_b), rq_shift) - 128.
    output wire        rq_valid,
    input  wire        rq_ready,
    output wire signed [31:0] rq_a, rq_b,
    output wire [4:0]  rq_shift,
    input  wire        rq_out_valid,
    output wire        rq_out_ready,
    input  wire signed [31:0] rq_out,
    input  wire [7:0]  rq_out_byte, // rq_out clamped to int8

    // Y segments.
    output reg         seg_valid,
    input  wire        seg_ready,
    output reg  [31:0] seg_addr,
    output reg  [4:0]  seg_len,
    output reg  [127:0] seg_data
);
    // Table block at tab_addr: exp0 (256 int32 >= 0), exp_acc (256 int32,
    // <= 2^19), lut (256 int8); the exp tables are indexed by k.
    localparam [15:0] TAB_ACC = 16'd1024, TAB_LUT = 16'd2048, TAB_BYTES = 16'd2304;

    // ---------------------------------------------------------------- loads
    // One DMA command at a time: the table block, then one per row.
    localparam [1:0] L_IDLE = 2'd0, L_TAB = 2'd1, L_WAIT = 2'd2, L_ROW = 2'd3;
    reg [1:0] l_state;
    reg [31:0] l_row, l_ptr;
    reg [1:0] l_buf;                // row buffer being filled (of four)
    reg [15:0] l_pos;
    reg [3:0] full;                 // row buffers holding a complete row
    reg signed [7:0] row_max [0:3];
    wire in_tab = l_state == L_TAB;
    assign rd_ready = in_tab || l_state == L_ROW;
    wire rd_fire = rd_valid && rd_ready;
    wire tab_fire = rd_fire && in_tab;

    reg row_free;                   // free_buf's row has been issued
    reg [1:0] free_buf;

    // exp0/exp_acc words arrive whole (tab_addr is word aligned). Tables are
    // single-port LUTRAMs: written while loading, read while computing.
    (* ram_style = "distributed" *) reg [30:0] exp0 [0:255];
    reg [7:0] k0;                   // exp0 index
    wire [7:0] exp0_at = in_tab ? l_pos[9:2] : k0;
    always @(posedge clk) if (tab_fire && l_pos < TAB_ACC) exp0[exp0_at] <= rd_pack[30:0];
    wire [30:0] exp0_q = exp0[exp0_at];

    reg [31:0] s1_k;                // exp_acc indices, four per cycle
    wire [79:0] acc_q;
    wire [31:0] lut_q;              // lut of each byte of rd_pack
    genvar g, l;
    generate
    for (g = 0; g < 4; g = g + 1) begin : gen_port
        (* ram_style = "distributed" *) reg [19:0] acc [0:255];
        wire [7:0] acc_at = in_tab ? l_pos[9:2] : s1_k[8 * g +: 8];
        always @(posedge clk)
            if (tab_fire && l_pos >= TAB_ACC && l_pos < TAB_LUT) acc[acc_at] <= rd_pack[19:0];
        assign acc_q[20 * g +: 20] = acc[acc_at];

        wire [7:0] x_at = rd_pack[8 * g +: 8] ^ 8'h80;
        wire [7:0] lane_q [0:3];
        for (l = 0; l < 4; l = l + 1) begin : gen_lane
            (* ram_style = "distributed" *) reg [7:0] lut [0:63];
            wire [5:0] lut_at = in_tab ? l_pos[7:2] : x_at[7:2];
            always @(posedge clk)
                if (tab_fire && l_pos >= TAB_LUT) lut[lut_at] <= rd_pack[8 * l +: 8];
            assign lane_q[l] = lut[lut_at];
        end
        assign lut_q[8 * g +: 8] = lane_q[x_at[1:0]];
    end
    endgenerate

    // Row bytes after the lut, one beat per cycle: rotate onto the buffer's
    // byte lanes (lane = position mod 4) and keep the running maximum.
    reg b_valid, b_last;
    reg [1:0] b_buf;
    reg [2:0] b_cnt;
    reg [7:0] b_pos;
    reg [31:0] b_y;
    reg signed [7:0] b_max;
    function signed [7:0] max8(input signed [7:0] a, input signed [7:0] b);
        max8 = a > b ? a : b;
    endfunction
    wire signed [7:0] b_max4 = max8(
        max8(b_y[7:0], b_cnt > 1 ? b_y[15:8] : 8'h80),
        max8(b_cnt > 2 ? b_y[23:16] : 8'h80, b_cnt > 3 ? b_y[31:24] : 8'h80));
    wire signed [7:0] b_max_next = max8(b_max, b_max4);

    wire [31:0] b_rot = b_pos[1:0] == 2'd0 ? b_y :
                        b_pos[1:0] == 2'd1 ? {b_y[23:0], b_y[31:24]} :
                        b_pos[1:0] == 2'd2 ? {b_y[15:0], b_y[31:16]} :
                                             {b_y[7:0], b_y[31:8]};
    // Each buffer is read by one unit at a time: the sum unit (s_buf) or the
    // output unit (o_buf), never both, and never while it is being filled.
    reg [5:0] sum_word;             // word of s_buf being summed
    reg [8:0] o_c;                  // elements of o_buf read so far
    reg [1:0] s_buf, o_buf;
    reg o_on;                       // the output unit is issuing o_buf
    wire [31:0] buf_q [0:3];
    generate
    for (g = 0; g < 4; g = g + 1) begin : gen_buf
        for (l = 0; l < 4; l = l + 1) begin : gen_lane
            localparam [1:0] L = l;
            wire [1:0] off = L - b_pos[1:0];
            wire [2:0] lane_sum = {1'b0, b_pos[1:0]} + {1'b0, off};
            (* ram_style = "distributed" *) reg [7:0] mem [0:63];
            wire we = b_valid && b_buf == g && {1'b0, off} < b_cnt;
            wire [5:0] at = b_valid && b_buf == g ? b_pos[7:2] + {5'b0, lane_sum[2]} :
                            o_on && o_buf == g ? o_c[7:2] : sum_word;
            always @(posedge clk) if (we) mem[at] <= b_rot[8 * l +: 8];
            assign buf_q[g][8 * l +: 8] = mem[at];
        end
    end
    endgenerate

    always @(posedge clk) begin
        if (!rst_n || abort) begin
            l_state <= L_IDLE;
            rd_cmd_valid <= 1'b0;
            full <= 4'b0000;
            b_valid <= 1'b0;
        end else begin
            if (rd_cmd_valid && rd_cmd_ready) rd_cmd_valid <= 1'b0;
            if (rd_fire) l_pos <= l_pos + {13'b0, rd_cnt};
            if (row_free) full[free_buf] <= 1'b0;

            b_valid <= rd_fire && l_state == L_ROW;
            b_last <= rd_last;
            b_buf <= l_buf;
            b_cnt <= rd_cnt;
            b_pos <= l_pos[7:0];
            b_y <= lut_q;
            if (b_valid) begin
                b_max <= b_max_next;
                if (b_last) begin
                    row_max[b_buf] <= b_max_next;
                    full[b_buf] <= 1'b1;
                end
            end

            case (l_state)
                L_IDLE: if (start) begin
                    l_row <= 0;
                    l_ptr <= x_addr;
                    l_buf <= 2'd0;
                    l_pos <= 0;
                    rd_cmd_valid <= 1'b1;
                    rd_cmd_addr <= tab_addr;
                    rd_cmd_len <= TAB_BYTES;
                    l_state <= L_TAB;
                end
                L_TAB: if (rd_fire && rd_last) l_state <= L_WAIT;
                // Wait for a free buffer (b_valid: its last beat is landing).
                L_WAIT: if (l_row == rows) l_state <= L_IDLE;
                    else if (!full[l_buf] && !b_valid) begin
                        l_pos <= 0;
                        b_max <= -8'sd128;
                        rd_cmd_valid <= 1'b1;
                        rd_cmd_addr <= l_ptr;
                        rd_cmd_len <= n[15:0];
                        l_state <= L_ROW;
                    end
                L_ROW: if (rd_fire && rd_last) begin
                    l_row <= l_row + 1;
                    l_ptr <= l_ptr + x_stride;
                    l_buf <= l_buf + 2'd1;
                    l_state <= L_WAIT;
                end
            endcase
        end
    end

    // ------------------------------------------------------------ sum unit
    // Per row: wait for the buffer, sum exp_acc over it, normalise, run the
    // Newton steps, then hold the reciprocal until the output unit takes it.
    localparam [2:0] S_IDLE = 3'd0, S_WAIT = 3'd1, S_SUM = 3'd2, S_NORM = 3'd3,
                     S_NEWTON = 3'd4, S_HOLD = 3'd5;
    reg [2:0] s_state;
    reg [31:0] s_row;
    wire signed [7:0] s_max = row_max[s_buf];
    wire [7:0] last_elem = n[7:0] - 8'd1;       // n = 256 wraps to 255
    wire [5:0] last_word = last_elem[7:2];

    // Row sum: buffer word -> k -> exp_acc -> sum.
    reg s_on, s1_v, s2_v;
    reg [3:0] s1_mask;
    reg [79:0] s2_e;
    reg [31:0] sum;                 // then normalised: MSB set
    reg [4:0] lz;                   // leading zeros of the sum
    wire s_last = sum_word == last_word;
    wire [3:0] last_mask = n[1:0] == 2'd0 ? 4'b1111 : n[1:0] == 2'd1 ? 4'b0001 :
                           n[1:0] == 2'd2 ? 4'b0011 : 4'b0111;
    integer i;

    // Reciprocal: step 0: x = 48/17 - 32/17 d; then three times
    // u = 1 - d x (odd steps), x = x + x u (even steps); Q2.29.
    reg [2:0] nw_step;
    reg nw_sent;
    reg signed [31:0] nw_x, nw_u;
    wire signed [31:0] nw_d = {1'b0, sum[31:1]};
    wire signed [31:0] nw_r = rq_out + 32'sd128;     // undo the -128 offset
    // gemmlowp SaturatingRoundingMultiplyByPOT<1 or 2>.
    function signed [31:0] satshl(input signed [31:0] v, input two);
        reg signed [31:0] lim;
        begin
            lim = two ? 32'sh1fffffff : 32'sh3fffffff;
            satshl = v > lim ? 32'sh7fffffff : v < -lim ? 32'sh80000000 :
                     two ? v <<< 2 : v <<< 1;
        end
    endfunction

    // --------------------------------------------------------- output unit
    // Element -> k -> exp0 * r, one per cycle unless a Newton step goes first.
    reg [31:0] o_row;
    reg signed [31:0] r_out;        // reciprocal and leading zeros of that row
    reg [4:0] lz_out;
    reg k_v;                        // k0 holds an element's index
    wire nw_req = s_state == S_NEWTON && !nw_sent;
    wire k_adv = !k_v || (rq_ready && !nw_req);
    wire [1:0] o_lane = o_c[1:0];
    wire [7:0] o_byte = buf_q[o_buf][8 * o_lane +: 8];

    assign rq_valid = nw_req || k_v;
    assign rq_a = nw_req ? (nw_step == 0 || nw_step[0] ? nw_d : nw_x) : {1'b0, exp0_q};
    assign rq_b = nw_req ? (nw_step == 0 ? -32'sd1010580540 : nw_step[0] ? nw_x : nw_u) : r_out;
    assign rq_shift = nw_req ? 5'd0 : 5'd3 - lz_out;  // 35 - lz mod 32 (lz >= 4)
    wire rq_fire = rq_valid && rq_ready;

    // Tags of the requests in the pipeline (it holds at most 7): 1 = Newton.
    // A result while none is outstanding is left over from an aborted job
    // (the pipeline keeps it while the dispatcher drains) and is dropped; it
    // leaves within 7 cycles of the next start, long before the table block
    // has loaded and the first request is sent.
    reg [7:0] tags;
    reg [2:0] t_wr, t_rd;
    reg [3:0] t_cnt;
    wire head_nw = tags[t_rd];
    wire mine = t_cnt != 4'd0;

    // Collected output bytes, in order; a row's last byte ends a segment.
    reg [8:0] o_got;                // bytes of the current output row
    reg [3:0] fill;
    reg [127:0] sbuf;
    reg [31:0] y_row, sbase;
    wire res_nw = rq_out_valid && mine && head_nw;
    wire res_out = rq_out_valid && mine && !head_nw;
    wire got_last = o_got + 9'd1 == n[8:0];
    wire emit = res_out && (fill == 4'd15 || got_last);
    assign rq_out_ready = !(emit && seg_valid && !seg_ready);
    wire out_fire = rq_out_valid && rq_out_ready;
    reg [127:0] sbuf_next;
    always @* begin
        sbuf_next = sbuf;
        sbuf_next[8 * fill +: 8] = rq_out_byte;
    end

    reg running;
    assign idle = l_state == L_IDLE && !running && !b_valid;
    always @(posedge clk) begin
        done <= 1'b0;
        row_free <= 1'b0;
        if (!rst_n || abort) begin
            running <= 1'b0;
            s_state <= S_IDLE;
            o_on <= 1'b0;
            seg_valid <= 1'b0;
            s_on <= 1'b0; s1_v <= 1'b0; s2_v <= 1'b0;
            k_v <= 1'b0;
            t_wr <= 0; t_rd <= 0; t_cnt <= 0;
        end else begin
            if (seg_valid && seg_ready) seg_valid <= 1'b0;

            // ---------------- tags
            if (rq_fire) begin
                tags[t_wr] <= nw_req;
                t_wr <= t_wr + 3'd1;
            end
            if (out_fire && mine) t_rd <= t_rd + 3'd1;
            t_cnt <= t_cnt + {3'b0, rq_fire} - {3'b0, out_fire && mine};

            // ---------------- row sum
            s1_v <= s_on;
            s1_mask <= s_last ? last_mask : 4'b1111;
            for (i = 0; i < 4; i = i + 1)
                s1_k[8 * i +: 8] <= s_max - buf_q[s_buf][8 * i +: 8];
            s2_v <= s1_v;
            for (i = 0; i < 4; i = i + 1)
                s2_e[20 * i +: 20] <= s1_mask[i] ? acc_q[20 * i +: 20] : 20'd0;
            if (s2_v) sum <= sum + {12'b0, s2_e[19:0]} + {12'b0, s2_e[39:20]} +
                             {12'b0, s2_e[59:40]} + {12'b0, s2_e[79:60]};

            // ---------------- output bytes
            if (res_out && out_fire) begin
                sbuf <= sbuf_next;
                fill <= fill + 4'd1;
                o_got <= o_got + 9'd1;
                if (emit) begin
                    seg_valid <= 1'b1;
                    seg_addr <= sbase;
                    seg_len <= {1'b0, fill} + 5'd1;
                    seg_data <= sbuf_next;
                    sbase <= sbase + 32'd16;
                    fill <= 4'd0;
                end
                if (got_last) begin
                    o_got <= 0;
                    y_row <= y_row + y_stride;
                    sbase <= y_row + y_stride;
                end
            end

            // ---------------- sum unit
            case (s_state)
                S_IDLE: if (start) begin
                    s_row <= 0;
                    s_buf <= 2'd0;
                    s_state <= S_WAIT;
                end
                S_WAIT: if (s_row == rows) s_state <= S_IDLE;
                    else if (full[s_buf]) begin
                        s_on <= 1'b1;
                        sum_word <= 0;
                        sum <= 0;
                        lz <= 0;
                        s_state <= S_SUM;
                    end
                S_SUM: begin
                    sum_word <= sum_word + 6'd1;
                    if (s_last) begin
                        s_on <= 1'b0;
                        s_state <= S_NORM;
                    end
                end
                S_NORM: if (!s1_v && !s2_v) begin
                    if (sum[31] || lz == 5'd31) begin
                        nw_step <= 0;
                        nw_sent <= 1'b0;
                        s_state <= S_NEWTON;
                    end else begin
                        sum <= sum << 1;
                        lz <= lz + 5'd1;
                    end
                end
                S_NEWTON: begin
                    if (rq_fire && nw_req) nw_sent <= 1'b1;
                    if (res_nw) begin               // always taken (no emit)
                        nw_sent <= 1'b0;
                        nw_step <= nw_step + 3'd1;
                        if (nw_step == 0) nw_x <= 32'sd1515870810 + nw_r;
                        else if (nw_step[0]) nw_u <= 32'sh20000000 - nw_r;
                        else if (nw_step != 6) nw_x <= nw_x + satshl(nw_r, 1'b1);
                        else begin
                            nw_x <= satshl(nw_x + satshl(nw_r, 1'b1), 1'b0);
                            s_state <= S_HOLD;
                        end
                    end
                end
                S_HOLD: if (!o_on && !k_v) begin    // the output unit takes it
                    o_on <= 1'b1;
                    o_c <= 0;
                    r_out <= nw_x;
                    lz_out <= lz;
                    s_row <= s_row + 1;
                    s_buf <= s_buf + 2'd1;
                    s_state <= S_WAIT;
                end
                default: s_state <= S_IDLE;
            endcase

            // ---------------- output unit
            if (start) begin
                running <= 1'b1;
                o_row <= 0;
                o_buf <= 2'd0;
                o_got <= 0;
                fill <= 0;
                y_row <= y_addr;
                sbase <= y_addr;
            end
            if (o_on && k_adv) begin
                k_v <= o_c != n[8:0];
                k0 <= row_max[o_buf] - o_byte;
                if (o_c != n[8:0]) o_c <= o_c + 9'd1;
                else begin                          // last element issued
                    o_on <= 1'b0;
                    row_free <= 1'b1;
                    free_buf <= o_buf;
                    o_row <= o_row + 1;
                    o_buf <= o_buf + 2'd1;
                end
            end
            if (running && !start && !o_on && !k_v && o_row == rows && t_cnt == 0 &&
                !seg_valid) begin
                running <= 1'b0;
                done <= 1'b1;
            end
        end
    end
endmodule
