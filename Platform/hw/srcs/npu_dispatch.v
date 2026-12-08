`timescale 1ns / 1ps

// Section 3 bring-up controller: one operator, one outstanding aligned AXI
// word at a time. No burst prefetch, write coalescing, or cache coherence yet.
module npu_dispatch (
    input  wire clk, rst_n,
    input  wire [31:0] rs1, rs2, funct7,
    input  wire [3:0] funct3,
    input  wire cmd_valid,
    output reg  [31:0] cmd_response,
    output reg  cmd_done,

    output wire [31:0] araddr,
    output wire arvalid,
    input  wire arready,
    input  wire [31:0] rdata,
    input  wire [1:0] rresp,
    input  wire rvalid, rlast,
    output wire rready,

    output wire [31:0] awaddr, wdata,
    output wire [3:0] wstrb,
    output wire awvalid, wvalid,
    input  wire awready, wready,
    input  wire [1:0] bresp,
    input  wire bvalid,
    output wire bready
);
    localparam [31:0] DDR_FIRST = 32'h6000_0000;
    localparam [31:0] DDR_END   = 32'h7000_0000; // Exclusive, MMIO.bd / linker.ld
    localparam [31:0] ACCEPTED = 0, REJECT_BUSY = 1, BAD_ARG = 2;
    localparam [31:0] BUSY = 1, DONE = 2;
    localparam [31:0] BAD_DESCRIPTOR = 32'h0103, READ_ERROR = 32'h0203,
                      WRITE_ERROR = 32'h0303;

    localparam [3:0] IDLE       = 4'd0,
                     DESC       = 4'd1,
                     CHECK_DESC = 4'd2,
                     LOAD_W     = 4'd3,
                     LOAD_Q     = 4'd4,
                     LOAD_X     = 4'd5,
                     START_TILE = 4'd6,
                     RESULTS    = 4'd7,
                     WRITE_Y    = 4'd8,
                     ABORT_TILE = 4'd9;
    reg [3:0] state;
    reg [31:0] job_status, descriptor_addr;
    reg [31:0] desc [0:23];
    reg [4:0] desc_index;

    wire transposed_w = desc[1][0]; // DDR [K][N] instead of [N][K].
    wire per_column_q = desc[1][1];
    wire [31:0] m = desc[6], n = desc[7], k = desc[8], batches = desc[9];
    wire [31:0] x_stride = desc[10], w_stride = desc[11], y_stride = desc[12];
    wire [31:0] w_rows = transposed_w ? k : n;
    wire [31:0] w_row_bytes = transposed_w ? n : k;

    // Exact end-of-range arithmetic; an invalid descriptor cannot wrap around
    // into another address region. Non-aliasing of Y is the caller's contract
    // (interleaved but disjoint batch rows are legal).
    function automatic ddr_range(
        input [31:0] base, row_stride, batch_stride, rows, row_bytes, count
    );
        reg [64:0] end_addr;
        begin
            end_addr = {33'b0, base} +
                       ({33'b0, rows} - 65'd1) * row_stride +
                       ({33'b0, count} - 65'd1) * batch_stride + {33'b0, row_bytes};
            ddr_range = base >= DDR_FIRST && end_addr <= {33'b0, DDR_END};
        end
    endfunction

    function automatic int8_range(input signed [31:0] value);
        int8_range = value >= -128 && value <= 127;
    endfunction

    function automatic offset_range(input signed [31:0] value);
        offset_range = value >= -127 && value <= 128;
    endfunction

    wire desc_valid =
        desc[0] == 1 && desc[1][31:2] == 0 && desc[5][1:0] == 0 &&
        desc[21] == 0 && desc[22] == 0 && desc[23] == 0 &&
        m >= 1 && m <= 125 &&
        (n == 2 || n == 64 || n == 125 || n == 512 || n == 2048) &&
        (k == 64 || k == 125 || k == 512 || k == 2048) && batches != 0 &&
        x_stride >= k && w_stride >= w_row_bytes && y_stride >= n &&
        (batches == 1 || desc[15] != 0) &&
        offset_range(desc[16]) && offset_range(desc[17]) &&
        int8_range(desc[18]) && int8_range(desc[19]) && int8_range(desc[20]) &&
        $signed(desc[19]) <= $signed(desc[20]) &&
        ddr_range(desc[2], x_stride, desc[13], m, k, batches) &&
        ddr_range(desc[3], w_stride, desc[14], w_rows, w_row_bytes, batches) &&
        ddr_range(desc[4], y_stride, desc[15], m, n, batches) &&
        ddr_range(desc[5], 0, 0, 1, per_column_q ? 12 * n : 12, 1);

    reg [31:0] batch, x_base, w_base, y_base;
    reg [11:0] slab, stripe;
    reg [1:0] group_idx;
    reg ws, xs;
    reg [5:0] load_lane;
    reg [11:0] load_k;
    reg [1:0] q_word;
    reg [31:0] bias, multiplier;
    wire [31:0] slab_remaining = n - {20'b0, slab};
    wire [31:0] stripe_remaining = m - {20'b0, stripe};
    wire [6:0] slab_n = slab_remaining > 64 ? 7'd64 : slab_remaining[6:0];
    wire [3:0] tile_m = stripe_remaining > 8 ? 4'd8 : stripe_remaining[3:0];
    wire [6:0] group_remaining = slab_n - {1'b0, group_idx, 4'b0};
    wire [4:0] tile_n = group_remaining > 16 ? 5'd16 : group_remaining[4:0];
    wire lane_w_last = {1'b0, load_lane} + 7'd1 == slab_n;
    wire lane_x_last = {1'b0, load_lane} + 7'd1 == {3'b0, tile_m};
    wire k_last = {20'b0, load_k} + 32'd1 == k;

    reg [31:0] read_addr;
    always @* begin
        case (state)
            DESC: read_addr = descriptor_addr + {25'b0, desc_index, 2'b0};
            LOAD_W: if (transposed_w)
                read_addr = w_base + load_k * w_stride + {20'b0, slab} + {26'b0, load_lane};
            else
                read_addr = w_base + ({20'b0, slab} + {26'b0, load_lane}) * w_stride +
                            {20'b0, load_k};
            LOAD_X: read_addr = x_base + ({20'b0, stripe} + {26'b0, load_lane}) * x_stride +
                                {20'b0, load_k};
            LOAD_Q: read_addr = desc[5] + (per_column_q ?
                             12 * ({20'b0, slab} + {26'b0, load_lane}) : 32'b0) +
                             {28'b0, q_word, 2'b0};
            default: read_addr = 0;
        endcase
    end

    reg word_valid, reading, read_bad;
    reg [31:0] cached_addr, cached_word;
    wire load_byte = state == LOAD_W || state == LOAD_X;
    wire read_request = load_byte || state == DESC || state == LOAD_Q;
    // Reuse the last fetched word when extracting consecutive valid INT8 bytes.
    wire cache_hit = load_byte && word_valid && araddr == cached_addr;
    wire x_ready, w_ready, q_ready, tile_ready, result_valid;
    wire consumer_ready = state == LOAD_X ? x_ready : state == LOAD_W ? w_ready :
                          state == LOAD_Q && q_word == 2 ? q_ready : 1'b1;
    assign araddr = {read_addr[31:2], 2'b0};
    assign arvalid = read_request && !reading && !cache_hit;
    assign rready = reading && consumer_ready;
    wire r_transfer = rvalid && rready;
    wire read_finished = r_transfer && rlast;
    wire read_failed = read_finished && (read_bad || rresp != 0);
    wire word_available = cache_hit || (read_finished && !read_failed);
    wire [31:0] loaded_word = cache_hit ? cached_word : rdata;
    wire [7:0] loaded_byte = loaded_word[8 * read_addr[1:0] +: 8];
    wire valid_q_shift = $signed(loaded_word) >= -31 && $signed(loaded_word) <= 30;

    wire [2:0] result_row;
    wire [3:0] result_col;
    wire [7:0] result_data;
    wire [31:0] result_addr = y_base + ({20'b0, stripe} + {29'b0, result_row}) * y_stride +
                              {20'b0, slab} + {26'b0, group_idx, result_col};
    wire result_ready = state == RESULTS || state == ABORT_TILE;
    reg [31:0] write_addr;
    reg [7:0] write_byte;
    reg aw_sent, w_sent, tile_last;
    assign awaddr = {write_addr[31:2], 2'b00};
    assign wdata = {4{write_byte}};
    assign wstrb = 4'b0001 << write_addr[1:0];
    assign awvalid = state == WRITE_Y && !aw_sent;
    assign wvalid = state == WRITE_Y && !w_sent;
    assign bready = state == WRITE_Y && aw_sent && w_sent;

    npu_gemm engine (
        .clk(clk), .rst_n(rst_n),
        .x_valid(state == LOAD_X && word_available), .x_slot(xs),
        .x_row(load_lane[2:0]), .x_k(load_k[10:0]), .x_data(loaded_byte), .x_ready(x_ready),
        .w_valid(state == LOAD_W && word_available), .w_slot(ws),
        .w_col(load_lane), .w_k(load_k[10:0]), .w_data(loaded_byte), .w_ready(w_ready),
        .q_valid(state == LOAD_Q && word_available && q_word == 2 && valid_q_shift),
        .q_slot(ws), .q_col(load_lane), .q_bias(bias), .q_mult(multiplier),
        .q_shift(loaded_word), .q_ready(q_ready),
        .tile_valid(state == START_TILE), .tile_x_slot(xs), .tile_w_slot(ws),
        .tile_group(group_idx), .tile_m(tile_m), .tile_n(tile_n), .tile_k(k[11:0]),
        .tile_shared_qparams(!per_column_q),
        .tile_x_offset(desc[16][8:0]), .tile_w_offset(desc[17][8:0]),
        .tile_zero_point(desc[18]), .tile_min(desc[19]), .tile_max(desc[20]),
        .tile_ready(tile_ready), .tile_done(),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_row(result_row), .result_col(result_col), .result_data(result_data),
        .result_acc(), .result_biased()
    );

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            job_status <= 0;
            cmd_done <= 0;
            cmd_response <= 0;
            reading <= 0;
            read_bad <= 0;
            word_valid <= 0;
            xs <= 0;
            ws <= 0;
        end else begin
            cmd_done <= cmd_valid;
            if (cmd_valid) begin
                cmd_response <= BAD_ARG;
                if (funct3 == 3 && funct7 == 1) begin
                    cmd_response <= job_status;
                end else if (funct3 == 3 && funct7 == 0) begin
                    if (state != IDLE) cmd_response <= REJECT_BUSY;
                    else if (rs2 == 96 && rs1[1:0] == 0 &&
                             rs1 >= DDR_FIRST && rs1 <= DDR_END - 96) begin
                        cmd_response <= ACCEPTED;
                        job_status <= BUSY;
                        descriptor_addr <= rs1;
                        desc_index <= 0;
                        word_valid <= 0;
                        state <= DESC;
                    end
                end
            end

            if (arvalid && arready) begin
                reading <= 1;
                read_bad <= 0;
            end
            if (r_transfer && !rlast) read_bad <= 1; // Drain malformed single-beat response.
            if (read_finished) begin
                reading <= 0;
                if (load_byte && !read_failed) begin
                    cached_addr <= araddr;
                    cached_word <= rdata;
                    word_valid <= 1;
                end
            end

            if (read_failed) begin
                job_status <= READ_ERROR;
                state <= IDLE;
            end else case (state)
                DESC: if (word_available) begin
                    desc[desc_index] <= loaded_word;
                    if (desc_index == 23) state <= CHECK_DESC;
                    else desc_index <= desc_index + 1'b1;
                end
                CHECK_DESC: if (desc_valid) begin
                    x_base <= desc[2];
                    w_base <= desc[3];
                    y_base <= desc[4];
                    batch <= 0;
                    slab <= 0;
                    stripe <= 0;
                    group_idx <= 0;
                    load_lane <= 0;
                    load_k <= 0;
                    state <= LOAD_W;
                end else begin
                    job_status <= BAD_DESCRIPTOR;
                    state <= IDLE;
                end
                LOAD_W: if (word_available && w_ready) begin
                    if (lane_w_last && k_last) begin
                        load_lane <= 0;
                        load_k <= 0;
                        q_word <= 0;
                        state <= LOAD_Q;
                    end else if (transposed_w) begin
                        load_lane <= lane_w_last ? 6'b0 : load_lane + 1'b1;
                        if (lane_w_last) load_k <= load_k + 1'b1;
                    end else begin
                        load_k <= k_last ? 12'b0 : load_k + 1'b1;
                        if (k_last) load_lane <= load_lane + 1'b1;
                    end
                end
                LOAD_Q: if (word_available && consumer_ready) begin
                    case (q_word)
                        0: begin bias <= loaded_word; q_word <= 1; end
                        1: begin multiplier <= loaded_word; q_word <= 2; end
                        default: begin
                            q_word <= 0;
                            if (!valid_q_shift || multiplier[31]) begin
                                job_status <= BAD_DESCRIPTOR;
                                state <= IDLE;
                            end else if (!per_column_q || lane_w_last) begin
                                load_lane <= 0;
                                state <= LOAD_X;
                            end else load_lane <= load_lane + 1'b1;
                        end
                    endcase
                end
                LOAD_X: if (word_available && x_ready) begin
                    load_k <= k_last ? 12'b0 : load_k + 1'b1;
                    if (k_last) begin
                        load_lane <= lane_x_last ? 6'b0 : load_lane + 1'b1;
                        if (lane_x_last) state <= START_TILE;
                    end
                end
                START_TILE: if (tile_ready) state <= RESULTS;
                RESULTS: if (result_valid) begin
                    write_addr <= result_addr;
                    write_byte <= result_data;
                    tile_last <= {1'b0, result_row} + 4'd1 == tile_m &&
                                 {1'b0, result_col} + 5'd1 == tile_n;
                    aw_sent <= 0;
                    w_sent <= 0;
                    state <= WRITE_Y;
                end
                WRITE_Y: begin
                    if (awvalid && awready) aw_sent <= 1;
                    if (wvalid && wready) w_sent <= 1;
                    if (bvalid && bready) begin
                        if (bresp != 0) state <= ABORT_TILE;
                        else if (!tile_last) state <= RESULTS;
                        else if (group_remaining > 16) begin
                            group_idx <= group_idx + 1'b1;
                            state <= START_TILE;
                        end else begin
                            group_idx <= 0;
                            xs <= !xs;
                            if (stripe_remaining > 8) begin
                                stripe <= stripe + 12'd8; // Reuse W + Q in ws.
                                state <= LOAD_X;
                            end else begin
                                stripe <= 0;
                                ws <= !ws;
                                if (slab_remaining > 64) begin
                                    slab <= slab + 12'd64;
                                    state <= LOAD_W;
                                end else if (batch + 1'b1 != batches) begin
                                    batch <= batch + 1'b1;
                                    slab <= 0;
                                    x_base <= x_base + desc[13];
                                    w_base <= w_base + desc[14];
                                    y_base <= y_base + desc[15];
                                    state <= LOAD_W;
                                end else begin
                                    job_status <= DONE;
                                    state <= IDLE;
                                end
                            end
                        end
                    end
                end
                ABORT_TILE: if (tile_ready) begin
                    job_status <= WRITE_ERROR;
                    state <= IDLE;
                end
                default: ; // IDLE preserves terminal status until accepted START.
            endcase
        end
    end
endmodule
