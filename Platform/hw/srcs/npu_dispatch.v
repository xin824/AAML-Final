`timescale 1ns / 1ps

// B: v1 command entry, DMA scheduler and cache-coherence sequencer.
//
// One START runs a whole FC/BMM operator:
//   1. coherence: ask the CPU D-cache to clean every dirty line (descriptor,
//      X, W, Qparams and the lines Y shares with other data reach DDR);
//   2. read the 96-byte descriptor with one burst and validate it;
//   3. run the operator. Three engines work concurrently:
//        generator - walks batch / W slab / X stripe / row and issues one DMA
//                    span per DDR row (W [N][K] rows, W [K][N] rows that are
//                    reordered into the slab on the fly, Qparams, X rows);
//        sink      - writes the returned bytes into A's W/Q/X slots;
//        compute   - starts A's microtiles, assembles each tile row into a
//                    Y segment and hands it to the AXI writer.
//      Slots are ping-pong: the generator may fill slot s again only after
//      compute has finished every tile that reads the previous content, so
//      the next X stripe / W slab loads while the current one is computed.
//      One W slab (and its Qparams) is loaded once per batch and reused by
//      all M stripes.
//   4. after the last Y write response, write back + invalidate the D-cache
//      lines that cover Y's address range, and report DONE only after that
//      acknowledgement.
module npu_dispatch (
    input  wire clk, rst_n,
    input  wire [31:0] rs1, rs2, funct7,
    input  wire [3:0] funct3,
    input  wire cmd_valid,
    output reg  [31:0] cmd_response,
    output reg  cmd_done,

    output wire [31:0] araddr,
    output wire [7:0] arlen,
    output wire arvalid,
    input  wire arready,
    input  wire [31:0] rdata,
    input  wire [1:0] rresp,
    input  wire rvalid, rlast,
    output wire rready,

    output wire [31:0] awaddr, wdata,
    output wire [7:0] awlen,
    output wire [3:0] wstrb,
    output wire awvalid, wvalid, wlast,
    input  wire awready, wready,
    input  wire [1:0] bresp,
    input  wire bvalid,
    output wire bready,

    // CPU D-cache coherence request; level until the one-cycle ack.
    // op 0: write back every dirty line. op 1: write back and invalidate
    // every line that holds a byte of [lo, hi].
    output reg  coh_req,
    output reg  coh_op,
    output reg  [31:0] coh_lo, coh_hi,
    input  wire coh_ack,
    input  wire coh_err
);
    localparam [31:0] DDR_FIRST = 32'h6000_0000;
    localparam [31:0] DDR_END   = 32'h7000_0000; // Exclusive, MMIO.bd / linker.ld
    localparam [31:0] ACCEPTED = 0, REJECT_BUSY = 1, BAD_ARG = 2;
    localparam [31:0] BUSY = 1, DONE = 2;
    localparam [31:0] BAD_DESCRIPTOR = 32'h0103, READ_ERROR = 32'h0203,
                      WRITE_ERROR = 32'h0303, COHERENCE_ERROR = 32'h0403;

    localparam [2:0] T_IDLE  = 3'd0,
                     T_PRE   = 3'd1, // clean D-cache before any DDR read
                     T_DESC  = 3'd2,
                     T_CHECK = 3'd3,
                     T_RUN   = 3'd4,
                     T_DRAIN = 3'd5, // error: let every AXI transaction finish
                     T_POST  = 3'd6; // invalidate Y lines, then terminal status
    reg [2:0] state;
    reg [31:0] job_status, err_code, descriptor_addr;
    reg y_touched;

    // ------------------------------------------------------------ descriptor
    reg [31:0] desc [0:23];
    reg [4:0] desc_index;
    reg desc_requested;

    wire transposed_w = desc[1][0]; // DDR [K][N] instead of [N][K].
    wire per_column_q = desc[1][1];
    wire [31:0] m = desc[6], n = desc[7], k = desc[8], batches = desc[9];
    wire [31:0] x_stride = desc[10], w_stride = desc[11], y_stride = desc[12];
    wire [31:0] x_bstride = desc[13], w_bstride = desc[14], y_bstride = desc[15];
    wire [31:0] w_rows = transposed_w ? k : n;
    wire [31:0] w_row_bytes = transposed_w ? n : k;
    wire [31:0] q_bytes = per_column_q ? 32'd12 * n : 32'd12;

    function int8_range(input [31:0] value);
        int8_range = $signed(value) >= -128 && $signed(value) <= 127;
    endfunction

    function offset_range(input [31:0] value);
        offset_range = $signed(value) >= -127 && $signed(value) <= 128;
    endfunction

    wire static_valid =
        desc[0] == 1 && desc[1][31:2] == 0 && desc[5][1:0] == 0 &&
        desc[21] == 0 && desc[22] == 0 && desc[23] == 0 &&
        m >= 1 && m <= 125 &&
        (n == 2 || n == 64 || n == 125 || n == 512 || n == 2048) &&
        (k == 64 || k == 125 || k == 512 || k == 2048) && batches != 0 &&
        x_stride >= k && w_stride >= w_row_bytes && y_stride >= n &&
        (batches == 1 || y_bstride != 0) &&
        offset_range(desc[16]) && offset_range(desc[17]) &&
        int8_range(desc[18]) && int8_range(desc[19]) && int8_range(desc[20]) &&
        $signed(desc[19]) <= $signed(desc[20]);

    // DDR range check, one tensor at a time with a shift-add multiplier, so
    // the 32x32 products do not sit on a single-cycle path. Exact arithmetic:
    // an invalid descriptor cannot wrap into another address region.
    // Range end = base + (rows-1)*row_stride + (count-1)*batch_stride + row_bytes.
    reg [1:0] chk_tensor;   // 0 X, 1 W, 2 Y, 3 Q
    reg chk_term;           // 0 row term, 1 batch term
    reg chk_load;
    reg [65:0] chk_sum;
    reg [63:0] mul_acc, mul_a;
    reg [31:0] mul_b;
    reg [31:0] y_last;      // Last byte address of Y's bounding range.

    reg [31:0] t_base, t_rows, t_rstride, t_bytes, t_bstride, t_count;
    always @* begin
        case (chk_tensor)
            2'd0: begin t_base = desc[2]; t_rows = m; t_rstride = x_stride;
                        t_bytes = k; t_bstride = x_bstride; t_count = batches; end
            2'd1: begin t_base = desc[3]; t_rows = w_rows; t_rstride = w_stride;
                        t_bytes = w_row_bytes; t_bstride = w_bstride; t_count = batches; end
            2'd2: begin t_base = desc[4]; t_rows = m; t_rstride = y_stride;
                        t_bytes = n; t_bstride = y_bstride; t_count = batches; end
            default: begin t_base = desc[5]; t_rows = 1; t_rstride = 0;
                        t_bytes = q_bytes; t_bstride = 0; t_count = 1; end
        endcase
    end
    wire [65:0] chk_end = {34'b0, t_base} + chk_sum + {2'b0, mul_acc} + {34'b0, t_bytes};
    wire chk_ok = t_base >= DDR_FIRST && chk_end <= {34'b0, DDR_END};

    // ------------------------------------------------------------ DMA engines
    wire run = state == T_RUN;
    wire abort = state == T_DRAIN;
    wire start_job;

    wire rd_cmd_ready, rd_out_valid, rd_out_last, rd_quiet, rd_error;
    wire [7:0] rd_byte;
    wire [31:0] rd_word;
    wire [2:0] rd_cnt;    // bytes in this handshake (multi-byte mode)
    wire [31:0] rd_pack;
    wire rd_multi;
    reg rd_cmd_valid, rd_cmd_word, rd_out_ready;
    reg [31:0] rd_cmd_addr;
    reg [15:0] rd_cmd_len;

    npu_axi_rd reader (
        .clk(clk), .rst_n(rst_n), .clear(start_job), .abort(abort),
        .cmd_valid(rd_cmd_valid), .cmd_ready(rd_cmd_ready), .cmd_addr(rd_cmd_addr),
        .cmd_len(rd_cmd_len), .cmd_word(rd_cmd_word),
        .out_valid(rd_out_valid), .out_ready(rd_out_ready), .out_byte(rd_byte),
        .out_word(rd_word), .out_last(rd_out_last),
        .out_multi(rd_multi), .out_cnt(rd_cnt), .out_pack(rd_pack),
        .quiet(rd_quiet), .error(rd_error),
        .araddr(araddr), .arlen(arlen), .arvalid(arvalid), .arready(arready),
        .rdata(rdata), .rresp(rresp), .rvalid(rvalid), .rlast(rlast), .rready(rready)
    );

    reg seg_pending;
    reg [31:0] seg_addr;
    reg [4:0] seg_len;
    reg [127:0] seg_data;
    wire seg_ready, wr_idle, wr_error;

    npu_axi_wr writer (
        .clk(clk), .rst_n(rst_n), .clear(start_job), .abort(abort),
        .seg_valid(seg_pending), .seg_ready(seg_ready), .seg_addr(seg_addr),
        .seg_len(seg_len), .seg_data(seg_data),
        .idle(wr_idle), .error(wr_error),
        .awaddr(awaddr), .awlen(awlen), .awvalid(awvalid), .awready(awready),
        .wdata(wdata), .wstrb(wstrb), .wlast(wlast), .wvalid(wvalid), .wready(wready),
        .bresp(bresp), .bvalid(bvalid), .bready(bready)
    );

    // ------------------------------------------------------------ generator
    localparam [1:0] G_W = 2'd0, G_Q = 2'd1, G_X = 2'd2, G_DONE = 2'd3;
    reg [1:0] g_phase;
    reg [31:0] g_batch;
    reg [11:0] g_slab, g_stripe, g_row;
    reg [31:0] g_wb, g_xb, g_wslab_ptr, g_xstripe_ptr, g_row_ptr, g_q_ptr;
    reg [31:0] g_wseq, g_xseq;     // Index of the W slab / X stripe being issued.
    reg [31:0] w_loaded, x_loaded; // Fully written into a slot by the sink.
    reg [31:0] w_consumed, x_consumed;

    wire [31:0] g_slab_left = n - {20'b0, g_slab};
    wire [31:0] g_stripe_left = m - {20'b0, g_stripe};
    wire [6:0] g_slab_n = g_slab_left > 64 ? 7'd64 : g_slab_left[6:0];
    wire [3:0] g_tile_m = g_stripe_left > 8 ? 4'd8 : g_stripe_left[3:0];
    wire [31:0] slab_step = transposed_w ? 32'd64 : w_stride << 6;
    wire [11:0] g_w_rows = transposed_w ? k[11:0] : {5'b0, g_slab_n};
    wire g_w_last = g_row + 12'd1 == g_w_rows;
    wire g_x_last = g_row + 12'd1 == {8'b0, g_tile_m};
    wire w_slot_free = g_wseq - w_consumed < 2;
    wire x_slot_free = g_xseq - x_consumed < 2;

    // Span tags let the sink route returned bytes without re-deriving the
    // generator's position: {type, slot, row, last span of the slot load}.
    localparam [1:0] TAG_W = 2'd0, TAG_Q = 2'd1, TAG_X = 2'd2;
    reg [1:0]  tag_type [0:7];
    reg        tag_slot [0:7];
    reg [11:0] tag_row  [0:7];
    reg        tag_last [0:7];
    reg [2:0] tag_wr, tag_rd;
    reg [3:0] tag_count;

    wire g_ready = g_phase == G_W ? (g_row != 0 || w_slot_free) :
                   g_phase == G_Q ? 1'b1 :
                   g_phase == G_X ? (g_row != 0 || x_slot_free) : 1'b0;
    wire g_valid = run && g_ready && tag_count != 8;
    wire g_fire = g_valid && rd_cmd_ready && state == T_RUN;

    reg [1:0] g_tag_type;
    reg g_tag_slot, g_tag_last;
    always @* begin
        g_tag_type = TAG_W;
        g_tag_slot = g_wseq[0];
        g_tag_last = 1'b0;
        rd_cmd_valid = 1'b0;
        rd_cmd_addr = g_row_ptr;
        rd_cmd_len = k[15:0];
        rd_cmd_word = 1'b0;
        if (state == T_DESC) begin
            rd_cmd_valid = !desc_requested;
            rd_cmd_addr = descriptor_addr;
            rd_cmd_len = 16'd96;
            rd_cmd_word = 1'b1;
        end else begin
            rd_cmd_valid = g_valid;
            case (g_phase)
                G_W: rd_cmd_len = transposed_w ? {9'b0, g_slab_n} : k[15:0];
                G_Q: begin
                    g_tag_type = TAG_Q;
                    g_tag_last = 1'b1;
                    rd_cmd_addr = per_column_q ? g_q_ptr : desc[5];
                    rd_cmd_len = per_column_q ? {6'b0, g_slab_n, 3'b0} + {7'b0, g_slab_n, 2'b0}
                                              : 16'd12;
                    rd_cmd_word = 1'b1;
                end
                default: begin
                    g_tag_type = TAG_X;
                    g_tag_slot = g_xseq[0];
                    g_tag_last = g_x_last;
                end
            endcase
        end
    end

    // ------------------------------------------------------------ sink
    wire [1:0]  s_type = tag_type[tag_rd];
    wire        s_slot = tag_slot[tag_rd];
    wire [11:0] s_row  = tag_row[tag_rd];
    wire        s_last = tag_last[tag_rd];
    reg [11:0] s_idx;       // Byte index inside the current span.
    reg [1:0] q_word;
    reg [5:0] q_col;
    reg [31:0] q_bias, q_mult;
    wire q_good = $signed(rd_word) >= -31 && $signed(rd_word) <= 30 && !q_mult[31];
    wire x_ready, w_ready, q_ready;
    wire sink_on = run && tag_count != 0;
    wire q_bad = sink_on && s_type == TAG_Q && rd_out_valid && q_word == 2 && !q_good;

    always @* begin
        if (state == T_DESC) rd_out_ready = 1'b1;
        else if (!sink_on) rd_out_ready = 1'b0;
        else case (s_type)
            TAG_W: rd_out_ready = w_ready;
            TAG_X: rd_out_ready = x_ready;
            default: rd_out_ready = q_word != 2 || (q_ready && q_good);
        endcase
    end
    wire s_fire = sink_on && rd_out_valid && rd_out_ready;
    // X rows and untransposed W rows go to one bank at consecutive k: take
    // up to 4 bytes per cycle.  Transposed W spreads a span over the column
    // banks and stays at one byte per cycle.
    assign rd_multi = sink_on && (s_type == TAG_X || (s_type == TAG_W && !transposed_w));

    // ------------------------------------------------------------ compute
    localparam [1:0] C_WAIT = 2'd0, C_TILE = 2'd1, C_RES = 2'd2, C_DONE = 2'd3;
    reg [1:0] c_state;
    reg [31:0] c_batch;
    reg [11:0] c_slab, c_stripe;
    reg [1:0] c_group;
    reg [31:0] c_yb, c_ystripe_ptr, c_row_ptr;
    reg [127:0] row_bytes;

    wire [31:0] c_slab_left = n - {20'b0, c_slab};
    wire [31:0] c_stripe_left = m - {20'b0, c_stripe};
    wire [6:0] c_slab_n = c_slab_left > 64 ? 7'd64 : c_slab_left[6:0];
    wire [3:0] c_tile_m = c_stripe_left > 8 ? 4'd8 : c_stripe_left[3:0];
    wire [6:0] c_group_left = c_slab_n - {1'b0, c_group, 4'b0};
    wire [4:0] c_tile_n = c_group_left > 16 ? 5'd16 : c_group_left[4:0];

    wire tile_ready, tile_done, result_valid;
    wire [2:0] result_row;
    wire [3:0] result_col;
    wire [7:0] result_data;
    wire row_end = {1'b0, result_col} + 5'd1 == c_tile_n;
    wire result_ready = c_state == C_RES && (abort || !(seg_pending && row_end));
    wire result_fire = result_valid && result_ready;
    wire tile_valid = c_state == C_TILE && !abort;
    wire inputs_loaded = x_loaded != x_consumed && w_loaded != w_consumed;

    npu_gemm engine (
        .clk(clk), .rst_n(rst_n),
        .x_valid(s_fire && s_type == TAG_X), .x_slot(s_slot),
        .x_row(s_row[2:0]), .x_k(s_idx[10:0]), .x_data(rd_pack), .x_cnt(rd_cnt),
        .x_ready(x_ready),
        .w_valid(s_fire && s_type == TAG_W), .w_slot(s_slot),
        .w_col(transposed_w ? s_idx[5:0] : s_row[5:0]),
        .w_k(transposed_w ? s_row[10:0] : s_idx[10:0]),
        .w_data(rd_pack), .w_cnt(rd_cnt), .w_ready(w_ready),
        .q_valid(sink_on && s_type == TAG_Q && rd_out_valid && q_word == 2 && q_good),
        .q_slot(s_slot), .q_col(q_col), .q_bias(q_bias), .q_mult(q_mult),
        .q_shift(rd_word), .q_ready(q_ready),
        .tile_valid(tile_valid), .tile_x_slot(x_consumed[0]), .tile_w_slot(w_consumed[0]),
        .tile_group(c_group), .tile_m(c_tile_m), .tile_n(c_tile_n), .tile_k(k[11:0]),
        .tile_shared_qparams(!per_column_q),
        .tile_x_offset(desc[16][8:0]), .tile_w_offset(desc[17][8:0]),
        .tile_zero_point(desc[18]), .tile_min(desc[19]), .tile_max(desc[20]),
        .tile_ready(tile_ready), .tile_done(tile_done),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_row(result_row), .result_col(result_col), .result_data(result_data),
        .result_acc(), .result_biased()
    );

    reg [127:0] row_next;
    always @* begin
        row_next = row_bytes;
        row_next[8 * result_col +: 8] = result_data;
    end

    // ------------------------------------------------------------ control
    wire run_error = rd_error || wr_error || q_bad;
    wire [31:0] run_error_code = rd_error ? READ_ERROR : wr_error ? WRITE_ERROR : BAD_DESCRIPTOR;
    wire run_finished = c_state == C_DONE && !seg_pending && wr_idle && rd_quiet;
    wire start_ok = rs2 == 96 && rs1[1:0] == 0 && rs1 >= DDR_FIRST && rs1 <= DDR_END - 96;
    assign start_job = cmd_valid && funct3 == 3 && funct7 == 0 && state == T_IDLE && start_ok;

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= T_IDLE;
            job_status <= 0;
            cmd_done <= 0;
            cmd_response <= 0;
            coh_req <= 0;
            coh_op <= 0;
            seg_pending <= 0;
            tag_count <= 0;
            tag_wr <= 0;
            tag_rd <= 0;
            c_state <= C_DONE;
            g_phase <= G_DONE;
        end else begin
            // ---------------- CPU instructions: reply next cycle.
            cmd_done <= cmd_valid;
            if (cmd_valid) begin
                cmd_response <= BAD_ARG;
                if (funct3 == 3 && funct7 == 1) cmd_response <= job_status;
                else if (funct3 == 3 && funct7 == 0) begin
                    if (state != T_IDLE) cmd_response <= REJECT_BUSY;
                    else if (start_ok) cmd_response <= ACCEPTED;
                end
            end

            // ---------------- span tags
            if (g_fire) begin
                tag_type[tag_wr] <= g_tag_type;
                tag_slot[tag_wr] <= g_tag_slot;
                tag_row[tag_wr] <= g_row;
                tag_last[tag_wr] <= g_tag_last;
                tag_wr <= tag_wr + 1'b1;
            end
            if (s_fire && rd_out_last) tag_rd <= tag_rd + 1'b1;
            tag_count <= tag_count + {3'b0, g_fire} - {3'b0, s_fire && rd_out_last};

            // ---------------- generator
            if (g_fire) case (g_phase)
                G_W: if (g_w_last) begin
                    g_row <= 0;
                    g_phase <= G_Q;
                end else begin
                    g_row <= g_row + 12'd1;
                    g_row_ptr <= g_row_ptr + w_stride;
                end
                G_Q: begin
                    g_wseq <= g_wseq + 1;
                    g_phase <= G_X;
                    g_stripe <= 0;
                    g_row <= 0;
                    g_row_ptr <= g_xb;
                    g_xstripe_ptr <= g_xb;
                end
                G_X: if (!g_x_last) begin
                    g_row <= g_row + 12'd1;
                    g_row_ptr <= g_row_ptr + x_stride;
                end else begin
                    g_row <= 0;
                    g_xseq <= g_xseq + 1;
                    if (g_stripe_left > 8) begin
                        g_stripe <= g_stripe + 12'd8;
                        g_xstripe_ptr <= g_xstripe_ptr + (x_stride << 3);
                        g_row_ptr <= g_xstripe_ptr + (x_stride << 3);
                    end else if (g_slab_left > 64) begin
                        g_slab <= g_slab + 12'd64;
                        g_wslab_ptr <= g_wslab_ptr + slab_step;
                        g_row_ptr <= g_wslab_ptr + slab_step;
                        g_q_ptr <= g_q_ptr + 32'd768;
                        g_phase <= G_W;
                    end else if (g_batch + 1 != batches) begin
                        g_batch <= g_batch + 1;
                        g_slab <= 0;
                        g_wb <= g_wb + w_bstride;
                        g_xb <= g_xb + x_bstride;
                        g_wslab_ptr <= g_wb + w_bstride;
                        g_row_ptr <= g_wb + w_bstride;
                        g_q_ptr <= desc[5];
                        g_phase <= G_W;
                    end else g_phase <= G_DONE;
                end
                default: ;
            endcase

            // ---------------- sink
            if (s_fire) begin
                s_idx <= rd_out_last ? 12'd0 : s_idx + {9'b0, rd_cnt};
                if (s_type == TAG_Q) begin
                    case (q_word)
                        2'd0: begin q_bias <= rd_word; q_word <= 2'd1; end
                        2'd1: begin q_mult <= rd_word; q_word <= 2'd2; end
                        default: begin q_word <= 2'd0; q_col <= q_col + 6'd1; end
                    endcase
                end
                if (rd_out_last) begin
                    q_col <= 0;
                    if (s_last && s_type == TAG_Q) w_loaded <= w_loaded + 1;
                    if (s_last && s_type == TAG_X) x_loaded <= x_loaded + 1;
                end
            end

            // ---------------- compute + Y row assembly
            if (result_fire && !abort) begin
                row_bytes <= row_next;
                if (row_end) begin
                    seg_pending <= 1;
                    seg_addr <= c_row_ptr;
                    seg_len <= c_tile_n;
                    seg_data <= row_next;
                    c_row_ptr <= c_row_ptr + y_stride;
                end
            end
            if (seg_pending && seg_ready) seg_pending <= 0;
            if (abort) seg_pending <= 0; // Not yet handed to the writer.

            case (c_state)
                C_WAIT: if (abort) c_state <= C_DONE;
                    else if (inputs_loaded) c_state <= C_TILE;
                C_TILE: if (abort) c_state <= C_DONE;
                    else if (tile_ready) begin
                        c_row_ptr <= c_ystripe_ptr + {20'b0, c_slab} + {26'b0, c_group, 4'b0};
                        c_state <= C_RES;
                    end
                C_RES: if (tile_done) begin
                    if (abort) c_state <= C_DONE;
                    else if (c_group_left > 16) begin
                        c_group <= c_group + 2'd1;
                        c_state <= C_TILE;
                    end else begin
                        c_group <= 0;
                        x_consumed <= x_consumed + 1;
                        c_state <= C_WAIT;
                        if (c_stripe_left > 8) begin
                            c_stripe <= c_stripe + 12'd8;
                            c_ystripe_ptr <= c_ystripe_ptr + (y_stride << 3);
                        end else begin
                            w_consumed <= w_consumed + 1;
                            c_stripe <= 0;
                            if (c_slab_left > 64) begin
                                c_slab <= c_slab + 12'd64;
                                c_ystripe_ptr <= c_yb;
                            end else if (c_batch + 1 != batches) begin
                                c_batch <= c_batch + 1;
                                c_slab <= 0;
                                c_yb <= c_yb + y_bstride;
                                c_ystripe_ptr <= c_yb + y_bstride;
                            end else c_state <= C_DONE;
                        end
                    end
                end
                default: ;
            endcase

            // ---------------- job sequence
            case (state)
                T_IDLE: if (start_job) begin
                    job_status <= BUSY;
                    descriptor_addr <= rs1;
                    err_code <= 0;
                    y_touched <= 0;
                    coh_req <= 1;
                    coh_op <= 0;
                    state <= T_PRE;
                end
                T_PRE: if (coh_ack) begin
                    coh_req <= 0;
                    if (coh_err) begin
                        job_status <= COHERENCE_ERROR;
                        state <= T_IDLE;
                    end else begin
                        desc_index <= 0;
                        desc_requested <= 0;
                        state <= T_DESC;
                    end
                end
                T_DESC: begin
                    if (rd_cmd_valid && rd_cmd_ready) desc_requested <= 1;
                    if (rd_error) begin
                        err_code <= READ_ERROR;
                        state <= T_DRAIN;
                    end else if (rd_out_valid) begin
                        desc[desc_index] <= rd_word;
                        desc_index <= desc_index + 5'd1;
                        if (rd_out_last) begin
                            chk_tensor <= 0;
                            chk_term <= 0;
                            chk_load <= 1;
                            chk_sum <= 0;
                            state <= T_CHECK;
                        end
                    end
                end
                T_CHECK: if (!static_valid) begin
                    job_status <= BAD_DESCRIPTOR;
                    state <= T_IDLE;
                end else if (chk_load) begin
                    mul_acc <= 0;
                    mul_a <= {32'b0, chk_term ? t_count - 1 : t_rows - 1};
                    mul_b <= chk_term ? t_bstride : t_rstride;
                    chk_load <= 0;
                end else if (mul_b != 0) begin
                    if (mul_b[0]) mul_acc <= mul_acc + mul_a;
                    mul_a <= mul_a << 1;
                    mul_b <= mul_b >> 1;
                end else if (!chk_term) begin
                    chk_sum <= chk_sum + {2'b0, mul_acc};
                    chk_term <= 1;
                    chk_load <= 1;
                end else if (!chk_ok) begin
                    job_status <= BAD_DESCRIPTOR;
                    state <= T_IDLE;
                end else begin
                    if (chk_tensor == 2'd2) y_last <= chk_end[31:0] - 32'd1;
                    chk_sum <= 0;
                    chk_term <= 0;
                    chk_load <= 1;
                    chk_tensor <= chk_tensor + 2'd1;
                    if (chk_tensor == 2'd3) begin
                        y_touched <= 1;
                        g_phase <= G_W;
                        g_batch <= 0; g_slab <= 0; g_stripe <= 0; g_row <= 0;
                        g_wb <= desc[3]; g_xb <= desc[2];
                        g_wslab_ptr <= desc[3]; g_row_ptr <= desc[3];
                        g_q_ptr <= desc[5];
                        g_wseq <= 0; g_xseq <= 0;
                        w_loaded <= 0; x_loaded <= 0;
                        w_consumed <= 0; x_consumed <= 0;
                        s_idx <= 0; q_word <= 0; q_col <= 0;
                        c_state <= C_WAIT;
                        c_batch <= 0; c_slab <= 0; c_stripe <= 0; c_group <= 0;
                        c_yb <= desc[4]; c_ystripe_ptr <= desc[4];
                        state <= T_RUN;
                    end
                end
                T_RUN: if (run_error) begin
                    err_code <= run_error_code;
                    state <= T_DRAIN;
                end else if (run_finished) begin
                    coh_req <= 1;
                    coh_op <= 1;
                    coh_lo <= desc[4];
                    coh_hi <= y_last;
                    state <= T_POST;
                end
                T_DRAIN: if (c_state == C_DONE && wr_idle && rd_quiet) begin
                    if (y_touched) begin
                        coh_req <= 1;
                        coh_op <= 1;
                        coh_lo <= desc[4];
                        coh_hi <= y_last;
                        state <= T_POST;
                    end else begin
                        job_status <= err_code;
                        state <= T_IDLE;
                    end
                end
                T_POST: if (coh_ack) begin
                    coh_req <= 0;
                    job_status <= err_code != 0 ? err_code :
                                  coh_err ? COHERENCE_ERROR : DONE;
                    state <= T_IDLE;
                end
                default: state <= T_IDLE;
            endcase
            if (state != T_RUN && state != T_DRAIN) begin
                tag_count <= 0;
                tag_rd <= tag_wr;
            end
        end
    end
endmodule
