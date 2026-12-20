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
// A LAYERNORM descriptor (flags bit 2, DESIGN.md) runs npu_ln.v in step 3
// instead: it shares the read DMA and the write DMA, so GEMM and LayerNorm
// never overlap.
// A SOFTMAX descriptor (flags bit 4) runs npu_softmax.v the same way; it uses
// the GEMM's requantization pipeline for its multiplications.
// X reuse (flags bit 6, DESIGN.md): a successful X-stationary FC (K <= 512)
// leaves its activations in W slot 0, and a successful LayerNorm writes its
// Y there as well (npu_ln wb_*). The tag below names that block of DDR rows;
// the next job, if it is an X-stationary FC whose descriptor sets bit 6 and
// whose X is exactly that block, skips the activation load. The tag lives
// only from a job's DONE to the next START: every other outcome drops it.
// Bit 6 is the driver's promise that the CPU wrote none of those bytes since.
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
                      WRITE_ERROR = 32'h0303, COHERENCE_ERROR = 32'h0403,
                      LAYERNORM_ERROR = 32'h0503, // a row's RSQRT is undefined
                      GATHER_ERROR = 32'h0603;    // a gather row offset > desc[14]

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
    // W slab width S: a W slot keeps 2048 words per lane, so it holds
    // 16 * 2048 / 2^kw_log columns of 4 * 2^kw_log >= K bytes; at most 256
    // (Qparams memory): 256 columns for K <= 512, 64 for K = 2048.
    // kw_log, slab_log, slab_cols, xs and sparse_x depend on descriptor
    // fields only, so they are registered (timing): a job uses them from
    // T_CHECK on, several cycles after those words were written.
    // A LAYERNORM job writes its Y rows into the W buffer as columns of n bytes.
    wire [31:0] kk = ln_mode ? n : k;
    wire [3:0] kw_log_c = kk <= 64 ? 4'd4 : kk <= 128 ? 4'd5 : kk <= 256 ? 4'd6 :
                          kk <= 512 ? 4'd7 : kk <= 1024 ? 4'd8 : 4'd9;
    wire [3:0] slab_log_c = kw_log_c <= 4'd7 ? 4'd8 : kw_log_c == 4'd8 ? 4'd7 : 4'd6;
    reg [3:0] kw_log, slab_log;
    reg [8:0] slab_cols;
    // M stripes of 7 rows (the PE array's height).
    wire [31:0] x_stride7 = (x_stride << 3) - x_stride;
    wire [31:0] y_stride7 = (y_stride << 3) - y_stride;
    wire [31:0] w_stride7 = (w_stride << 3) - w_stride;
    // X-stationary FC (M >= 32, one batch, per-column Qparams): the activations
    // (M <= 125 rows of K bytes) are loaded once into the W buffer, as its
    // columns, and the weight rows stream through the X slots in stripes of 7
    // output features, each followed by its 7 Qparams records. A result row is
    // then a feature and a column a token; the engine reads results column by
    // column, so a token's features leave as one segment. Every byte of X and
    // W is read once (W-stationary reads X once per W slab).
    wire xs_c = !ln_mode && !sm_mode && per_column_q && !transposed_w && batches == 1 &&
                m >= 32;
    // A centered activation is zero when its INT8 representation is -128.
    // The dense path still supports arbitrary alignments and offsets.
    wire sparse_x_c = xs_c && k == 2048 && desc[16] == 128 && desc[17] == 0 &&
                      desc[2][1:0] == 0 && x_stride[1:0] == 0;
    // Transposed W with every span word aligned (W address, row and batch
    // strides multiples of 4; slab steps are powers of 2 >= 64): a returned
    // word is 4 adjacent columns at one k, written to 4 column banks at once.
    // Otherwise the span is taken one byte per cycle.
    wire tw_multi_c = transposed_w && desc[3][1:0] == 0 && w_stride[1:0] == 0 &&
                      (batches == 1 || w_bstride[1:0] == 0);
    reg xs, sparse_x, tw_multi;
    always @(posedge clk) begin
        kw_log <= kw_log_c;
        slab_log <= slab_log_c;
        slab_cols <= 9'd1 << slab_log_c;
        xs <= xs_c;
        sparse_x <= sparse_x_c;
        tw_multi <= tw_multi_c;
    end
    // LAYERNORM job: X/other/Y rows of n bytes, strides 10..12 (other stride 0
    // = one row for all), small-table block at desc[5], MUL zero points in
    // desc[13], row tables 17..19. Gather (bit 5, fused only): X row r is at
    // desc[2] + off[r] (small-table block), off[r] <= desc[14] < 2^28.
    wire ln_mode = desc[1][2];
    wire ln_fused = desc[1][3];
    wire ln_gather = desc[1][5];
    wire ln_one_other = desc[11] == 0;
    // SOFTMAX job: X/Y rows of n bytes, strides 10 and 12, tables at desc[5].
    wire sm_mode = desc[1][4];

    function int8_range(input [31:0] value);
        int8_range = $signed(value) >= -128 && $signed(value) <= 127;
    endfunction

    function offset_range(input [31:0] value);
        offset_range = $signed(value) >= -127 && $signed(value) <= 128;
    endfunction

    localparam [31:0] TABLE_END = DDR_END - 32'h2_0000; // room for any table
    function table_ok(input [31:0] a);
        table_ok = a >= DDR_FIRST && a <= TABLE_END && a[1:0] == 2'b00;
    endfunction
    wire ln_static =
        desc[0] == 1 && desc[1][31:6] == 0 && desc[1][4] == 0 && desc[1][1:0] == 0 &&
        desc[1][2] && (!ln_gather || ln_fused) &&
        m >= 1 && m <= 125 && n >= 1 && n <= 512 && desc[8] == 0 &&
        desc[9] == 0 && x_stride >= n && y_stride >= n &&
        (ln_one_other || w_stride >= n) &&
        table_ok(desc[5]) && desc[13][31:16] == 0 &&
        (ln_gather ? desc[14][31:28] == 0 : desc[14] == 0) &&
        desc[15] == 0 && desc[16] == 0 &&
        table_ok(desc[17]) && table_ok(desc[18]) && table_ok(desc[19]) &&
        desc[20] == 0 && desc[21] == 0 && desc[22] == 0 && desc[23] == 0;

    wire sm_static =
        desc[0] == 1 && desc[1] == 32'd16 && desc[3] == 0 && table_ok(desc[5]) &&
        m >= 1 && m <= 32'd65535 && n >= 1 && n <= 256 && desc[8] == 0 && desc[9] == 0 &&
        x_stride >= n && desc[11] == 0 && y_stride >= n && desc[13] == 0 &&
        desc[14] == 0 && desc[15] == 0 && desc[16] == 0 && desc[17] == 0 &&
        desc[18] == 0 && desc[19] == 0 && desc[20] == 0 && desc[21] == 0 &&
        desc[22] == 0 && desc[23] == 0;

    wire static_valid = sm_mode ? sm_static : ln_mode ? ln_static :
        desc[0] == 1 && desc[1][31:7] == 0 && desc[1][5:2] == 0 && desc[5][1:0] == 0 &&
        desc[21] == 0 && desc[22] == 0 && desc[23] == 0 &&
        m >= 1 && m <= 125 &&
        (n == 2 || n == 64 || n == 125 || n == 512 || n == 2048) &&
        (k == 64 || k == 125 || k == 512 || k == 2048) && batches != 0 &&
        x_stride >= k && w_stride >= w_row_bytes && y_stride >= n &&
        (batches == 1 || y_bstride != 0) &&
        offset_range(desc[16]) && offset_range(desc[17]) &&
        int8_range(desc[18]) && int8_range(desc[19]) && int8_range(desc[20]) &&
        $signed(desc[19]) <= $signed(desc[20]);

    // Descriptor check: the static fields, then the DDR range of one tensor at
    // a time with a shift-add multiplier, so the 32x32 products do not sit on a
    // single-cycle path (the sum and its comparison have a cycle each as well).
    // Exact arithmetic: an invalid descriptor cannot wrap into another address
    // region.
    // Range end = base + (rows-1)*row_stride + (count-1)*batch_stride + row_bytes.
    localparam [2:0] CK_FIELDS = 3'd0, CK_VERDICT = 3'd1, CK_LOAD = 3'd2, CK_MUL = 3'd3,
                     CK_END = 3'd4, CK_RANGE = 3'd5;
    reg [2:0] chk_step;
    reg fields_ok;
    reg [1:0] chk_tensor;   // 0 X, 1 W, 2 Y, 3 Q
    reg chk_term;           // 0 row term, 1 batch term
    reg [65:0] chk_sum, chk_end;
    reg chk_low;            // base below the DDR region
    reg [63:0] mul_acc, mul_a;
    reg [31:0] mul_b;
    reg [31:0] y_last;      // Last byte address of Y's bounding range.
    reg [31:0] x_last;      // The same for X (matrix jobs).
    reg xy_apart;           // X and Y ranges share no byte.

    // X reuse tag (see the header): W slot 0 holds the rows of xt_k bytes at
    // xt_addr + r * xt_stride, r < xt_m, exactly as DDR has them now.
    reg xt_valid, xt_hold;  // xt_hold: xt_valid when this job started
    reg [31:0] xt_addr, xt_stride;
    reg [6:0] xt_m;
    reg [9:0] xt_k;
    reg x_reuse;            // this job takes its activations from W slot 0
    wire x_reuse_c = xs && kw_log <= 4'd7 && desc[1][6] && xt_hold &&
                     xt_addr == desc[2] && xt_stride == x_stride &&
                     {25'b0, xt_m} == m && {22'b0, xt_k} == k;

    reg [31:0] t_base, t_rows, t_rstride, t_bytes, t_bstride, t_count;
    always @* begin
        if (sm_mode) case (chk_tensor)
            2'd2: begin t_base = desc[4]; t_rows = m; t_rstride = y_stride;
                        t_bytes = n; t_bstride = 0; t_count = 1; end
            2'd3: begin t_base = desc[5]; t_rows = 1; t_rstride = 0;
                        t_bytes = 32'd2304; t_bstride = 0; t_count = 1; end
            default: begin t_base = desc[2]; t_rows = m; t_rstride = x_stride;
                        t_bytes = n; t_bstride = 0; t_count = 1; end
        endcase else if (ln_mode) case (chk_tensor)
            2'd0: begin t_base = desc[2]; t_rows = ln_gather ? 32'd1 : m;
                        t_rstride = ln_gather ? 32'd0 : x_stride;
                        t_bytes = ln_gather ? desc[14] + n : n;
                        t_bstride = 0; t_count = 1; end
            2'd1: begin t_base = ln_fused ? desc[3] : desc[2];
                        t_rows = ln_one_other ? 32'd1 : m; t_rstride = w_stride;
                        t_bytes = n; t_bstride = 0; t_count = 1; end
            2'd2: begin t_base = desc[4]; t_rows = m; t_rstride = y_stride;
                        t_bytes = n; t_bstride = 0; t_count = 1; end
            default: begin t_base = desc[5]; t_rows = 1; t_rstride = 0;
                        t_bytes = ln_gather ? 32'd14336 : ln_fused ? 32'd13312 : 32'd10240;
                        t_bstride = 0; t_count = 1; end
        endcase else case (chk_tensor)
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

    // ------------------------------------------------------------ DMA engines
    wire run = state == T_RUN;
    wire abort = state == T_DRAIN;
    wire start_job;
    wire ln_run = run && ln_mode;
    wire sm_run = run && sm_mode;

    reg ln_start, ln_finished;
    wire ln_idle, ln_done, ln_error, ln_gerr;
    wire ln_cmd_valid, ln_rd_ready, ln_seg_valid;
    wire [31:0] ln_cmd_addr, ln_seg_addr;
    wire [15:0] ln_cmd_len;
    wire [4:0] ln_seg_len;
    wire [127:0] ln_seg_data;
    wire ln_wb_valid;
    wire [6:0] ln_wb_row;
    wire [8:0] ln_wb_col;
    wire [7:0] ln_wb_byte;

    reg sm_start;
    wire sm_idle, sm_done, sm_cmd_valid, sm_rd_ready, sm_seg_valid;
    wire sm_rq_valid, sm_rq_ready, sm_rq_take;
    wire [31:0] sm_cmd_addr, sm_rq_a, sm_rq_b, sm_seg_addr, result_value;
    wire [15:0] sm_cmd_len;
    wire [4:0] sm_rq_shift, sm_seg_len;
    wire [127:0] sm_seg_data;

    wire rd_cmd_ready, rd_out_valid, rd_out_last, rd_quiet, rd_error;
    wire [7:0] rd_byte;
    wire [31:0] rd_word;
    wire [2:0] rd_cnt;    // bytes in this handshake (multi-byte mode)
    wire [31:0] rd_pack;
    wire rd_multi;
    reg rd_cmd_valid, rd_cmd_word, rd_out_ready;
    reg [31:0] rd_cmd_addr;
    reg [15:0] rd_cmd_len;

    // 64-beat (256-byte) bursts, up to 4 in flight with a 1 KiB FIFO: with
    // 16-beat bursts (256 bytes in flight) streaming reads reached only about
    // 3.2 of the 4 bytes/cycle on the board (DDR latency); AXI4 allows 256 beats.
    npu_axi_rd #(.DEPTH_LOG2(8), .MAX_BURST(64)) reader (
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
        .seg_valid(ln_run ? ln_seg_valid : sm_run ? sm_seg_valid : seg_pending),
        .seg_ready(seg_ready),
        .seg_addr(ln_run ? ln_seg_addr : sm_run ? sm_seg_addr : seg_addr),
        .seg_len(ln_run ? ln_seg_len : sm_run ? sm_seg_len : seg_len),
        .seg_data(ln_run ? ln_seg_data : sm_run ? sm_seg_data : seg_data),
        .idle(wr_idle), .error(wr_error),
        .awaddr(awaddr), .awlen(awlen), .awvalid(awvalid), .awready(awready),
        .wdata(wdata), .wstrb(wstrb), .wlast(wlast), .wvalid(wvalid), .wready(wready),
        .bresp(bresp), .bvalid(bvalid), .bready(bready)
    );

    // ------------------------------------------------------------ generator
    // Two walkers share the read port.  The W walker loads, per batch and W
    // slab, the slab's W rows and then its Qparams; the X walker loads, per
    // batch, slab and M stripe, the stripe's X rows (in compute order).  Each
    // runs up to two slot loads ahead of the compute (ping-pong slots).  W goes
    // first only while the compute has no W slab issued for its next tile;
    // otherwise X goes first and W rows fill the time the X slots are full, so
    // the next slab loads during the current slab's compute.
    localparam [1:0] WP_W = 2'd0, WP_Q = 2'd1, WP_DONE = 2'd3;
    reg [1:0] w_phase;
    reg x_run;
    reg [31:0] w_batch, x_batch;
    reg [11:0] w_left, w_row, x_slab, x_stripe, x_row;
    reg [31:0] w_wb, w_slab_ptr, w_row_ptr, w_q_ptr;
    reg [31:0] x_xb, x_stripe_ptr, x_row_ptr, x_q_ptr;
    reg x_qnext;                   // X-stationary: the stripe's Qparams are next
    reg [31:0] g_wseq, g_xseq;     // W slabs / X stripes issued so far.
    reg [31:0] w_loaded, x_loaded; // Fully written into a slot by the sink.
    reg [31:0] w_consumed, x_consumed;

    // W columns from the current slab on (N <= 2048), counted down per slab
    // rather than N - slab: no 32-bit subtraction in front of the slab width
    // and w_last_row on the generator's issue path (timing).
    wire w_more = w_left > {3'b0, slab_cols};
    wire [8:0] w_slab_n = w_more ? slab_cols : w_left[8:0];
    wire [31:0] slab_step = transposed_w ? {23'b0, slab_cols} : w_stride << slab_log;
    wire [11:0] w_slab_rows = xs ? m[11:0] : transposed_w ? k[11:0] : {3'b0, w_slab_n};
    wire w_last_row = w_row + 12'd1 == w_slab_rows;
    wire [31:0] x_slab_left = n - {20'b0, x_slab};
    wire [31:0] x_stripe_left = (xs ? n : m) - {20'b0, x_stripe};
    wire [2:0] x_tile_m = x_stripe_left > 7 ? 3'd7 : x_stripe_left[2:0];
    wire x_last_row = x_row + 12'd1 == {9'b0, x_tile_m};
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

    wire w_can = w_phase == WP_W ? (w_row != 0 || w_slot_free) : w_phase == WP_Q;
    wire x_can = x_run && (x_row != 0 || x_qnext || x_slot_free);
    wire w_urgent = g_wseq == c_wseq;       // nothing issued for the next tile
    wire pick_w = w_can && (w_urgent || !x_can);
    wire g_valid = run && (w_can || x_can) && tag_count != 8;
    wire g_fire = g_valid && rd_cmd_ready && state == T_RUN;

    reg [1:0] g_tag_type;
    reg g_tag_slot, g_tag_last;
    reg [11:0] g_tag_row;
    // X-stationary: activation row r is W-buffer column r, slot r / S.
    wire [11:0] xs_w_slot = w_row >> slab_log;
    wire [11:0] xs_w_col = w_row & {3'b0, slab_cols - 9'd1};
    always @* begin
        g_tag_type = TAG_W;
        g_tag_slot = xs ? xs_w_slot[0] : g_wseq[0];
        g_tag_last = xs && w_last_row;
        g_tag_row = xs ? xs_w_col : w_row;
        rd_cmd_valid = 1'b0;
        rd_cmd_addr = w_row_ptr;
        rd_cmd_len = k[15:0];
        rd_cmd_word = 1'b0;
        if (state == T_DESC) begin
            rd_cmd_valid = !desc_requested;
            rd_cmd_addr = descriptor_addr;
            rd_cmd_len = 16'd96;
            rd_cmd_word = 1'b1;
        end else begin
            rd_cmd_valid = ln_run ? ln_cmd_valid : sm_run ? sm_cmd_valid : g_valid;
            if (ln_run) begin
                rd_cmd_addr = ln_cmd_addr;
                rd_cmd_len = ln_cmd_len;
            end else if (sm_run) begin
                rd_cmd_addr = sm_cmd_addr;
                rd_cmd_len = sm_cmd_len;
            end else if (!pick_w && x_qnext) begin
                g_tag_type = TAG_Q;
                g_tag_slot = g_xseq[0];
                g_tag_last = 1'b1;
                g_tag_row = 0;
                rd_cmd_addr = x_q_ptr;
                rd_cmd_len = {10'b0, x_tile_m, 3'b0} + {11'b0, x_tile_m, 2'b0};
                rd_cmd_word = 1'b1;
            end else if (!pick_w) begin
                g_tag_type = TAG_X;
                g_tag_slot = g_xseq[0];
                g_tag_last = !xs && x_last_row;
                g_tag_row = x_row;
                rd_cmd_addr = x_row_ptr;
            end else if (w_phase == WP_Q) begin
                g_tag_type = TAG_Q;
                g_tag_last = 1'b1;
                rd_cmd_addr = per_column_q ? w_q_ptr : desc[5];
                rd_cmd_len = per_column_q ? {4'b0, w_slab_n, 3'b0} + {5'b0, w_slab_n, 2'b0}
                                          : 16'd12;
                rd_cmd_word = 1'b1;
            end else begin
                rd_cmd_len = transposed_w ? {7'b0, w_slab_n} : k[15:0];
            end
        end
    end

    // ------------------------------------------------------------ sink
    wire [1:0]  s_type = tag_type[tag_rd];
    wire        s_slot = tag_slot[tag_rd];
    wire [11:0] s_row  = tag_row[tag_rd];
    wire        s_last = tag_last[tag_rd];
    reg [11:0] s_idx;       // Byte index inside the current span.
    reg [1:0] q_word;
    reg [7:0] q_col;
    reg [31:0] q_bias, q_mult;
    wire q_good = $signed(rd_word) >= -31 && $signed(rd_word) <= 30 && !q_mult[31];
    wire x_ready, w_ready, q_ready;
    wire sink_on = run && tag_count != 0;
    wire q_bad = sink_on && s_type == TAG_Q && rd_out_valid && q_word == 2 && !q_good;

    always @* begin
        if (state == T_DESC) rd_out_ready = 1'b1;
        else if (ln_run) rd_out_ready = ln_rd_ready;
        else if (sm_run) rd_out_ready = sm_rd_ready;
        else if (!sink_on) rd_out_ready = 1'b0;
        else case (s_type)
            TAG_W: rd_out_ready = w_ready;
            TAG_X: rd_out_ready = x_ready;
            default: rd_out_ready = q_word != 2 || (q_ready && q_good);
        endcase
    end
    wire s_fire = sink_on && rd_out_valid && rd_out_ready;
    // The X/W slot writes, equal to s_fire && s_type == TAG_X/W (a matrix job
    // is the only one that issues spans), without rd_out_ready: its Qparams
    // check sits on a long path from the read FIFO to the bank enables.
    wire gemm_sink = sink_on && rd_out_valid && !ln_mode && !sm_mode;
    wire x_fire = gemm_sink && s_type == TAG_X && x_ready;
    wire w_fire = gemm_sink && s_type == TAG_W && w_ready;
    // X rows and untransposed W rows go to one bank at consecutive k: take
    // up to 4 bytes per cycle.  Transposed W spreads a span over the column
    // banks: 4 bytes (columns) per cycle when its words are aligned
    // (tw_multi), else one byte per cycle.
    assign rd_multi = ln_run || sm_run ||
                      (sink_on && (s_type == TAG_X ||
                                   (s_type == TAG_W && (!transposed_w || tw_multi))));

    // ------------------------------------------------------------ compute
    // Tiles are handed to the engine as soon as it is idle; the engine streams
    // a tile's results while it already computes the next one, so results
    // belong to the oldest tile in the context FIFO below.
    localparam [1:0] C_WAIT = 2'd0, C_TILE = 2'd1, C_END = 2'd2, C_DONE = 2'd3;
    reg [1:0] c_state;
    reg [31:0] c_batch;
    reg [11:0] c_slab, c_stripe;
    reg [2:0] c_group;
    reg [31:0] c_yb, c_ystripe_ptr, c_ygroup_ptr;
    reg [31:0] c_xseq, c_wseq;    // X stripe / W slab the next tile reads
    reg x_rel_pending;            // last tile of an X stripe is in the engine
    reg [127:0] row_bytes;
    // One context per tile accepted by the engine whose results are not all
    // collected: Y address of its next result row, width, and whether it is
    // the last tile of a W slab (whose slot, with its Qparams, is freed when
    // the tile's results are done).
    reg [31:0] ctx_ptr [0:3];
    reg [5:0]  ctx_n [0:3];
    reg        ctx_wrel [0:3];
    reg [1:0] ctx_rd, ctx_wr;
    reg [2:0] ctx_count;

    wire [31:0] c_slab_left = n - {20'b0, c_slab};
    wire [31:0] c_stripe_left = (xs ? n : m) - {20'b0, c_stripe};
    wire [8:0] c_slab_n = c_slab_left > {23'b0, slab_cols} ? slab_cols : c_slab_left[8:0];
    wire [2:0] c_tile_m_c = c_stripe_left > 7 ? 3'd7 : c_stripe_left[2:0];
    wire [31:0] c_xs_left = m - {24'b0, c_group, 5'b0};        // tokens left
    wire [8:0] c_group_left = xs ? c_xs_left[8:0] : c_slab_n - {1'b0, c_group, 5'b0};
    // X-stationary: token group g is W-buffer column 32g of slot 32g / S.
    wire [7:0] xs_col = {c_group, 5'b0};
    wire [7:0] xs_slot_c = xs_col >> slab_log;
    wire [7:0] xs_group_c = (xs_col & (slab_cols[7:0] - 8'd1)) >> 5;
    wire [5:0] c_tile_n_c = c_group_left > 32 ? 6'd32 : c_group_left[5:0];
    // The next tile's sizes and "last" flags are registered (timing: the
    // subtract/compare chain from n, m and the counters was a critical
    // path). They are functions of c_slab, c_stripe, c_group, c_batch and
    // descriptor fields only. The counters change only on tile_fire or at
    // job start, and the cycle after either never has a tile_fire (the
    // engine is in FEED for at least one cycle after accepting a tile; a
    // new job waits in C_WAIT for its loads), so the registered values are
    // current whenever tile_fire uses them.
    reg [2:0] c_tile_m;
    reg [5:0] c_tile_n;
    reg [7:0] xs_slot, xs_group;
    reg c_last_group, c_last_stripe, c_slab_more, c_batch_more;
    always @(posedge clk) begin
        c_tile_m <= c_tile_m_c;
        c_tile_n <= c_tile_n_c;
        xs_slot <= xs_slot_c;
        xs_group <= xs_group_c;
        c_last_group <= c_group_left <= 32;
        c_last_stripe <= c_stripe_left <= 7;
        c_slab_more <= c_slab_left > {23'b0, slab_cols};
        c_batch_more <= c_batch + 1 != batches;
    end

    wire tile_ready, tile_done, result_valid;
    wire [2:0] result_row;
    wire [4:0] result_col;
    wire [7:0] result_data;
    // A tile row of up to 32 results leaves as two segments of up to 16 bytes
    // (X-stationary: a token's features, column by column).
    wire [4:0] r_byte = xs ? {2'b0, result_row} : result_col;
    wire [5:0] r_tile_n = ctx_n[ctx_rd];
    wire row_end = {1'b0, r_byte} + 6'd1 == r_tile_n;
    wire half_end = row_end || r_byte[3:0] == 4'd15;
    wire result_ready = ctx_count != 0 && (abort || !(seg_pending && half_end));
    wire result_fire = result_valid && result_ready;
    wire tile_valid = c_state == C_TILE && !abort && ctx_count != 4;
    wire tile_fire = tile_valid && tile_ready;
    wire inputs_loaded = x_loaded != c_xseq && w_loaded != c_wseq;

    npu_gemm engine (
        .clk(clk), .rst_n(rst_n), .kw_log(kw_log), .sparse_x(sparse_x),
        .x_valid(x_fire), .x_slot(s_slot),
        .x_row(s_row[2:0]), .x_k(s_idx[10:0]), .x_data(rd_pack), .x_cnt(rd_cnt),
        .x_ready(x_ready),
        // A LAYERNORM job's Y bytes (no DMA data then): row r is column r of
        // W slot 0, one byte per cycle; the engine is idle, so w_ready is 1.
        .w_valid(w_fire || (ln_run && ln_wb_valid)),
        .w_slot(!ln_run && s_slot),
        .w_col(ln_run ? {1'b0, ln_wb_row} : transposed_w ? s_idx[7:0] : s_row[7:0]),
        .w_k(ln_run ? {2'b0, ln_wb_col} : transposed_w ? s_row[10:0] : s_idx[10:0]),
        // One byte (w_cnt 1) is taken from w_data[7:0].
        .w_data({rd_pack[31:8], ln_run ? ln_wb_byte : rd_pack[7:0]}),
        .w_cnt(ln_run ? 3'd1 : rd_cnt),
        .w_spread(!ln_run && transposed_w && tw_multi),
        .w_ready(w_ready),
        .q_valid(sink_on && s_type == TAG_Q && rd_out_valid && q_word == 2 && q_good),
        .q_slot(s_slot), .q_col(q_col), .q_bias(q_bias), .q_mult(q_mult),
        .q_shift(rd_word), .q_ready(q_ready),
        .tile_valid(tile_valid), .tile_x_slot(c_xseq[0]),
        .tile_w_slot(xs ? xs_slot[0] : c_wseq[0]), .tile_q_slot(xs ? c_xseq[0] : c_wseq[0]),
        .tile_swap(xs), .tile_group(xs ? xs_group[2:0] : c_group),
        .tile_m(c_tile_m), .tile_n(c_tile_n), .tile_k(k[11:0]),
        .tile_shared_qparams(!per_column_q),
        .tile_x_offset(xs ? desc[17][8:0] : desc[16][8:0]),
        .tile_w_offset(xs ? desc[16][8:0] : desc[17][8:0]),
        .tile_zero_point(desc[18]), .tile_min(desc[19]), .tile_max(desc[20]),
        .tile_ready(tile_ready), .tile_done(tile_done),
        .result_valid(result_valid), .result_ready(sm_run ? sm_rq_take : result_ready),
        .result_row(result_row), .result_col(result_col), .result_data(result_data),
        .result_acc(), .result_biased(),
        .ext_mode(sm_run), .ext_valid(sm_rq_valid), .ext_ready(sm_rq_ready),
        .ext_a(sm_rq_a), .ext_b(sm_rq_b), .ext_shift(sm_rq_shift),
        .result_value(result_value)
    );

    npu_softmax softmax (
        .clk(clk), .rst_n(rst_n), .start(sm_start), .abort(abort),
        .idle(sm_idle), .done(sm_done),
        .x_addr(desc[2]), .y_addr(desc[4]), .tab_addr(desc[5]), .rows(m), .n(n),
        .x_stride(x_stride), .y_stride(y_stride),
        .rd_cmd_valid(sm_cmd_valid), .rd_cmd_ready(rd_cmd_ready && sm_run),
        .rd_cmd_addr(sm_cmd_addr), .rd_cmd_len(sm_cmd_len),
        .rd_valid(rd_out_valid && sm_run), .rd_ready(sm_rd_ready),
        .rd_cnt(rd_cnt), .rd_pack(rd_pack), .rd_last(rd_out_last),
        .rq_valid(sm_rq_valid), .rq_ready(sm_rq_ready), .rq_a(sm_rq_a), .rq_b(sm_rq_b),
        .rq_shift(sm_rq_shift), .rq_out_valid(result_valid && sm_run),
        .rq_out_ready(sm_rq_take), .rq_out(result_value), .rq_out_byte(result_data),
        .seg_valid(sm_seg_valid), .seg_ready(seg_ready && sm_run),
        .seg_addr(sm_seg_addr), .seg_len(sm_seg_len), .seg_data(sm_seg_data)
    );

    npu_ln layernorm (
        .clk(clk), .rst_n(rst_n), .start(ln_start), .abort(abort),
        .idle(ln_idle), .done(ln_done), .error(ln_error), .gather_error(ln_gerr),
        .fused(ln_fused), .gather(ln_gather), .gather_max(desc[14]),
        .x_addr(desc[2]), .o_addr(desc[3]), .y_addr(desc[4]),
        .small_addr(desc[5]), .rows(m), .n(n),
        .x_stride(x_stride), .o_stride(w_stride), .y_stride(y_stride),
        .mul_zp(desc[13][15:0]), .sqall_addr(desc[17]), .t127_addr(desc[18]),
        .t129_addr(desc[19]),
        .rd_cmd_valid(ln_cmd_valid), .rd_cmd_ready(rd_cmd_ready),
        .rd_cmd_addr(ln_cmd_addr), .rd_cmd_len(ln_cmd_len),
        .rd_valid(rd_out_valid && ln_run), .rd_ready(ln_rd_ready),
        .rd_cnt(rd_cnt), .rd_pack(rd_pack), .rd_last(rd_out_last),
        .seg_valid(ln_seg_valid), .seg_ready(seg_ready && ln_run),
        .seg_addr(ln_seg_addr), .seg_len(ln_seg_len), .seg_data(ln_seg_data),
        .wb_valid(ln_wb_valid), .wb_row(ln_wb_row), .wb_col(ln_wb_col), .wb_byte(ln_wb_byte)
    );

    reg [127:0] row_next;
    always @* begin
        row_next = row_bytes;
        row_next[8 * r_byte[3:0] +: 8] = result_data;
    end

    // ------------------------------------------------------------ control
    wire run_error = rd_error || wr_error || q_bad || (ln_done && ln_error);
    wire [31:0] run_error_code = rd_error ? READ_ERROR : wr_error ? WRITE_ERROR :
                                 q_bad ? BAD_DESCRIPTOR :
                                 ln_gerr ? GATHER_ERROR : LAYERNORM_ERROR;
    wire run_finished = (ln_mode || sm_mode ? ln_finished : c_state == C_DONE && !seg_pending) &&
                        wr_idle && rd_quiet;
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
            ctx_count <= 0;
            ln_start <= 1'b0;
            sm_start <= 1'b0;
            ln_finished <= 1'b0;
            w_phase <= WP_DONE;
            x_run <= 0;
            xt_valid <= 1'b0;
            xt_hold <= 1'b0;
            x_reuse <= 1'b0;
        end else begin
            ln_start <= 1'b0;
            sm_start <= 1'b0;
            if ((ln_done && !ln_error) || sm_done) ln_finished <= 1'b1;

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
                tag_row[tag_wr] <= g_tag_row;
                tag_last[tag_wr] <= g_tag_last;
                tag_wr <= tag_wr + 1'b1;
            end
            if (s_fire && rd_out_last) tag_rd <= tag_rd + 1'b1;
            tag_count <= tag_count + {3'b0, g_fire} - {3'b0, s_fire && rd_out_last};

            // ---------------- generator
            if (g_fire && !pick_w && x_qnext) begin
                // X-stationary: a stripe of weight rows and its Qparams issued.
                x_qnext <= 0;
                g_xseq <= g_xseq + 1;
                if (x_stripe_left > 7) begin
                    x_stripe <= x_stripe + 12'd7;
                    x_stripe_ptr <= x_stripe_ptr + w_stride7;
                    x_row_ptr <= x_stripe_ptr + w_stride7;
                    x_q_ptr <= x_q_ptr + 32'd84;
                end else x_run <= 0;
            end else if (g_fire && !pick_w) begin
                if (!x_last_row) begin
                    x_row <= x_row + 12'd1;
                    x_row_ptr <= x_row_ptr + (xs ? w_stride : x_stride);
                end else if (xs) begin
                    x_row <= 0;
                    x_qnext <= 1;
                end else begin
                    x_row <= 0;
                    g_xseq <= g_xseq + 1;
                    if (x_stripe_left > 7) begin
                        x_stripe <= x_stripe + 12'd7;
                        x_stripe_ptr <= x_stripe_ptr + x_stride7;
                        x_row_ptr <= x_stripe_ptr + x_stride7;
                    end else if (x_slab_left > {23'b0, slab_cols}) begin
                        x_slab <= x_slab + {3'b0, slab_cols};
                        x_stripe <= 0;
                        x_stripe_ptr <= x_xb;
                        x_row_ptr <= x_xb;
                    end else if (x_batch + 1 != batches) begin
                        x_batch <= x_batch + 1;
                        x_slab <= 0;
                        x_stripe <= 0;
                        x_xb <= x_xb + x_bstride;
                        x_stripe_ptr <= x_xb + x_bstride;
                        x_row_ptr <= x_xb + x_bstride;
                    end else x_run <= 0;
                end
            end
            if (g_fire && pick_w) case (w_phase)
                WP_W: if (w_last_row) begin
                    w_row <= 0;
                    // X-stationary: the activations are all in; no Qparams.
                    w_phase <= xs ? WP_DONE : WP_Q;
                    if (xs) g_wseq <= g_wseq + 1;
                end else begin
                    w_row <= w_row + 12'd1;
                    w_row_ptr <= w_row_ptr + (xs ? x_stride : w_stride);
                end
                WP_Q: begin
                    g_wseq <= g_wseq + 1;
                    if (w_more) begin
                        w_left <= w_left - {3'b0, slab_cols};
                        w_slab_ptr <= w_slab_ptr + slab_step;
                        w_row_ptr <= w_slab_ptr + slab_step;
                        w_q_ptr <= w_q_ptr + {20'b0, slab_cols, 3'b0} + {21'b0, slab_cols, 2'b0};
                        w_phase <= WP_W;
                    end else if (w_batch + 1 != batches) begin
                        w_batch <= w_batch + 1;
                        w_left <= n[11:0];
                        w_wb <= w_wb + w_bstride;
                        w_slab_ptr <= w_wb + w_bstride;
                        w_row_ptr <= w_wb + w_bstride;
                        w_q_ptr <= desc[5];
                        w_phase <= WP_W;
                    end else w_phase <= WP_DONE;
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
                        default: begin q_word <= 2'd0; q_col <= q_col + 8'd1; end
                    endcase
                end
                if (rd_out_last) begin
                    q_col <= 0;
                    // W slab: its Qparams end it (X-stationary: the last
                    // activation row). X stripe: its last row (X-stationary:
                    // its Qparams).
                    if (s_last && (xs ? s_type == TAG_W : s_type == TAG_Q))
                        w_loaded <= w_loaded + 1;
                    if (s_last && (xs ? s_type == TAG_Q : s_type == TAG_X))
                        x_loaded <= x_loaded + 1;
                end
            end

            // ---------------- compute + Y row assembly
            if (result_fire && !abort) begin
                row_bytes <= row_next;
                if (half_end) begin
                    seg_pending <= 1;
                    seg_addr <= ctx_ptr[ctx_rd] + {27'b0, r_byte[4], 4'b0};
                    seg_len <= {1'b0, r_byte[3:0]} + 5'd1;
                    seg_data <= row_next;
                    if (row_end) ctx_ptr[ctx_rd] <= ctx_ptr[ctx_rd] + y_stride;
                end
            end
            if (seg_pending && seg_ready) seg_pending <= 0;
            if (abort) seg_pending <= 0; // Not yet handed to the writer.

            if (tile_fire) begin
                ctx_ptr[ctx_wr] <= xs ? c_ygroup_ptr
                                      : c_ystripe_ptr + {20'b0, c_slab} + {24'b0, c_group, 5'b0};
                ctx_n[ctx_wr] <= xs ? {3'b0, c_tile_m} : c_tile_n;
                ctx_wrel[ctx_wr] <= !xs && c_last_group && c_last_stripe;
                ctx_wr <= ctx_wr + 1'b1;
            end
            if (tile_done) begin
                ctx_rd <= ctx_rd + 1'b1;
                if (ctx_wrel[ctx_rd]) w_consumed <= w_consumed + 1;
            end
            ctx_count <= ctx_count + {2'b0, tile_fire} - {2'b0, tile_done};
            // The engine is idle again after the last tile of an X stripe:
            // that tile's FEED is over, so the X slot may be reloaded.
            if (x_rel_pending && tile_ready) begin
                x_consumed <= x_consumed + 1;
                x_rel_pending <= 0;
            end
            if (tile_fire && c_last_group) x_rel_pending <= 1;

            case (c_state)
                C_WAIT: if (abort) c_state <= C_END;
                    else if (inputs_loaded) c_state <= C_TILE;
                C_TILE: if (abort) c_state <= C_END;
                    else if (tile_fire) begin
                        if (!c_last_group) begin
                            c_group <= c_group + 3'd1;
                            c_ygroup_ptr <= c_ygroup_ptr + (y_stride << 5);
                        end else if (xs) begin
                            // X-stationary: next stripe of 7 output features.
                            c_group <= 0;
                            c_xseq <= c_xseq + 1;
                            c_state <= C_WAIT;
                            c_stripe <= c_stripe + 12'd7;
                            c_ystripe_ptr <= c_ystripe_ptr + 32'd7;
                            c_ygroup_ptr <= c_ystripe_ptr + 32'd7;
                            if (c_last_stripe) c_state <= C_END;
                        end else begin
                            c_group <= 0;
                            c_xseq <= c_xseq + 1;
                            c_state <= C_WAIT;
                            if (!c_last_stripe) begin
                                c_stripe <= c_stripe + 12'd7;
                                c_ystripe_ptr <= c_ystripe_ptr + y_stride7;
                            end else begin
                                c_wseq <= c_wseq + 1;
                                c_stripe <= 0;
                                if (c_slab_more) begin
                                    c_slab <= c_slab + {3'b0, slab_cols};
                                    c_ystripe_ptr <= c_yb;
                                end else if (c_batch_more) begin
                                    c_batch <= c_batch + 1;
                                    c_slab <= 0;
                                    c_yb <= c_yb + y_bstride;
                                    c_ystripe_ptr <= c_yb + y_bstride;
                                end else c_state <= C_END;
                            end
                        end
                    end
                // Every accepted tile's results collected (or dropped on abort).
                C_END: if (ctx_count == 0) c_state <= C_DONE;
                default: ;
            endcase

            // ---------------- job sequence
            case (state)
                T_IDLE: if (start_job) begin
                    xt_hold <= xt_valid;
                    xt_valid <= 1'b0;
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
                            chk_step <= CK_FIELDS;
                            chk_sum <= 0;
                            state <= T_CHECK;
                        end
                    end
                end
                T_CHECK: case (chk_step)
                CK_FIELDS: begin
                    fields_ok <= static_valid;
                    x_reuse <= x_reuse_c;
                    chk_step <= CK_VERDICT;
                end
                CK_VERDICT: if (fields_ok) chk_step <= CK_LOAD;
                else begin
                    job_status <= BAD_DESCRIPTOR;
                    state <= T_IDLE;
                end
                CK_LOAD: begin
                    mul_acc <= 0;
                    mul_a <= {32'b0, chk_term ? t_count - 1 : t_rows - 1};
                    mul_b <= chk_term ? t_bstride : t_rstride;
                    chk_step <= CK_MUL;
                end
                CK_MUL: if (mul_b != 0) begin
                    if (mul_b[0]) mul_acc <= mul_acc + mul_a;
                    mul_a <= mul_a << 1;
                    mul_b <= mul_b >> 1;
                end else begin
                    chk_sum <= chk_sum + {2'b0, mul_acc};
                    chk_term <= 1;
                    chk_step <= chk_term ? CK_END : CK_LOAD;
                end
                CK_END: begin
                    chk_end <= {34'b0, t_base} + chk_sum + {34'b0, t_bytes};
                    chk_low <= t_base < DDR_FIRST;
                    chk_step <= CK_RANGE;
                end
                default: if (chk_low || chk_end > {34'b0, DDR_END}) begin  // CK_RANGE
                    job_status <= BAD_DESCRIPTOR;
                    state <= T_IDLE;
                end else begin
                    if (chk_tensor == 2'd0) x_last <= chk_end[31:0] - 32'd1;
                    if (chk_tensor == 2'd2) y_last <= chk_end[31:0] - 32'd1;
                    chk_sum <= 0;
                    chk_term <= 0;
                    chk_step <= CK_LOAD;
                    chk_tensor <= chk_tensor + 2'd1;
                    if (chk_tensor == 2'd3) begin
                        y_touched <= 1;
                        ln_start <= ln_mode;
                        sm_start <= sm_mode;
                        ln_finished <= 1'b0;
                        // X reuse: the activations are already in W slot 0.
                        w_phase <= ln_mode || sm_mode || x_reuse ? WP_DONE : WP_W;
                        xy_apart <= y_last < desc[2] || desc[4] > x_last;
                        w_batch <= 0; w_left <= n[11:0]; w_row <= 0;
                        // X-stationary: the W walker loads the activations
                        // and the X walker the weight rows.
                        w_wb <= xs ? desc[2] : desc[3];
                        w_slab_ptr <= xs ? desc[2] : desc[3];
                        w_row_ptr <= xs ? desc[2] : desc[3];
                        w_q_ptr <= desc[5];
                        x_run <= !ln_mode && !sm_mode;
                        x_batch <= 0; x_slab <= 0; x_stripe <= 0; x_row <= 0;
                        x_xb <= xs ? desc[3] : desc[2];
                        x_stripe_ptr <= xs ? desc[3] : desc[2];
                        x_row_ptr <= xs ? desc[3] : desc[2];
                        x_q_ptr <= desc[5];
                        x_qnext <= 0;
                        g_wseq <= {31'b0, x_reuse}; g_xseq <= 0;
                        w_loaded <= {31'b0, x_reuse}; x_loaded <= 0;
                        w_consumed <= 0; x_consumed <= 0;
                        c_xseq <= 0; c_wseq <= 0; x_rel_pending <= 0;
                        ctx_rd <= 0; ctx_wr <= 0; ctx_count <= 0;
                        s_idx <= 0; q_word <= 0; q_col <= 0;
                        c_state <= ln_mode || sm_mode ? C_DONE : C_WAIT;
                        c_batch <= 0; c_slab <= 0; c_stripe <= 0; c_group <= 0;
                        c_yb <= desc[4]; c_ystripe_ptr <= desc[4]; c_ygroup_ptr <= desc[4];
                        state <= T_RUN;
                    end
                end
                endcase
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
                T_DRAIN: if (c_state == C_DONE && ln_idle && sm_idle && wr_idle && rd_quiet) begin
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
                    // DONE: W slot 0 holds this job's activations (X-stationary,
                    // K <= 512, Y apart from X) or its LayerNorm Y.
                    if (err_code == 0 && !coh_err) begin
                        xt_valid <= ln_mode || (xs && kw_log <= 4'd7 && xy_apart);
                        xt_addr <= ln_mode ? desc[4] : desc[2];
                        xt_stride <= ln_mode ? y_stride : x_stride;
                        xt_m <= m[6:0];
                        xt_k <= ln_mode ? n[9:0] : k[9:0];
                    end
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
