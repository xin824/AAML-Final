`timescale 1ns / 1ps

// B: LayerNorm engine. Runs the fused int8 LayerNorm (custom op
// AAML_LAYERNORM) purely by table lookup, with the tables the CPU kernel
// builds in Prepare (tflm_patches/.../aaml_layernorm.cc), so each output
// byte equals the CPU kernel's. For each row r of n int8 values:
//   x    = fused ? addx[a ^ 80][b ^ 80] : a     (a = X row, b = other row)
//   mean = thr1 search of sum(x)                (largest i with thr1[i] <= sum)
//   var  = thr2 search of sum(sqall[mean][x ^ 80]); rsqok[var] must be 1
//   r    = rsqtab[var] ^ 80;  t7 = t127all[r][c];  t9 = t129all[mean][t7 ^ 80]
//   y[c] = addtab[mul128[t7 ^ 80][x[c] ^ 80] ^ 80][subtab[idx[c]][t9 ^ 80] ^ 80]
// ("^ 80" maps an int8 byte to its table index v + 128).
//
// The four 64 KB tables addx, subtab, mul128 and addtab (T0..T3) are loaded
// once per job into the GEMM's idle W buffers: table T owns W banks
// 4T..4T+3, so every table answers one lookup per cycle (lk_idx -> lk_data,
// two cycles later). Everything smaller lives in LUTRAM here. Rows stream
// through the shared AXI read DMA (up to 4 bytes per beat) and leave as
// 16-byte write segments.
module npu_ln (
    input  wire clk, rst_n,
    input  wire start,              // one cycle; the job inputs hold until done
    input  wire abort,              // drop everything, return to idle
    output wire idle,
    output reg  done,               // one cycle; `error` valid with it
    output reg  error,              // a row's variance has no RSQRT (rsqok = 0)

    // Job (descriptor fields).
    input  wire fused,
    input  wire [31:0] x_addr, o_addr, y_addr, small_addr,
    input  wire [31:0] rows,
    input  wire [31:0] n,           // 1..512
    input  wire [31:0] nb,          // subtab rows, 1..256
    input  wire [31:0] x_stride, o_stride, y_stride,   // o_stride 0: one row
    input  wire [31:0] addx_addr, subtab_addr, mul_addr, addtab_addr,
    input  wire [31:0] sqall_addr, t127_addr, t129_addr,

    // AXI read DMA (byte mode, multi-byte beats).
    output wire        rd_cmd_valid,
    input  wire        rd_cmd_ready,
    output wire [31:0] rd_cmd_addr,
    output wire [15:0] rd_cmd_len,
    input  wire        rd_valid,
    output wire        rd_ready,
    input  wire [2:0]  rd_cnt,
    input  wire [31:0] rd_pack,
    input  wire        rd_last,

    // Table loads into the GEMM W buffers.
    output wire        tw_valid, tw_slot,
    output wire [5:0]  tw_col,
    output wire [10:0] tw_k,
    output wire [31:0] tw_data,
    output wire [2:0]  tw_cnt,
    input  wire        tw_ready,

    // Table lookups (index [15:0] = {row, column} of a 256 x 256 table).
    output wire        lk_en,
    output wire [15:0] lk_idx0, lk_idx1, lk_idx2, lk_idx3,
    input  wire [7:0]  lk_data0, lk_data1, lk_data2, lk_data3,

    // Y segments.
    output reg         seg_valid,
    input  wire        seg_ready,
    output reg  [31:0] seg_addr,
    output reg  [4:0]  seg_len,
    output reg  [127:0] seg_data
);
    // ---------------------------------------------------------------- loads
    // Each queue item is one DDR span (one DMA command). Items complete in
    // order; the data side writes byte `pos` = item base + offset to `dest`.
    localparam [3:0] D_T0 = 4'd0, D_T1 = 4'd1, D_T2 = 4'd2, D_T3 = 4'd3,
                     D_SMALL = 4'd4, D_A = 4'd5, D_B = 4'd6, D_X = 4'd7,
                     D_SQ = 4'd8, D_T9 = 4'd9, D_T7 = 4'd10;
    // Small-table block at small_addr: thr1 (256 int32), thr2 (256 int32),
    // rsqtab (256 int8), rsqok (256 uint8), idx (n uint8: subtab row of c).
    localparam [15:0] SM_THR2 = 16'd1024, SM_RSQ = 16'd2048, SM_OK = 16'd2304,
                      SM_IDX = 16'd2560;

    reg [3:0]  cq_dest [0:3];
    reg [31:0] cq_addr [0:3];
    reg [15:0] cq_len  [0:3];
    reg [15:0] cq_base [0:3];
    reg [1:0] cq_wr, cq_rd;
    reg [2:0] cq_cnt;
    reg [3:0]  dq_dest [0:7];
    reg [15:0] dq_base [0:7];
    reg [2:0] dq_wr, dq_rd;
    reg [3:0] dq_cnt;

    reg push;
    reg [3:0]  push_dest;
    reg [31:0] push_addr;
    reg [15:0] push_len, push_base;
    wire can_push = cq_cnt != 4 && !push;
    wire loads_pending = cq_cnt != 0 || dq_cnt != 0 || push;

    assign rd_cmd_valid = cq_cnt != 0 && dq_cnt != 8 && !abort;
    assign rd_cmd_addr = cq_addr[cq_rd];
    assign rd_cmd_len = cq_len[cq_rd];
    wire cmd_fire = rd_cmd_valid && rd_cmd_ready;

    reg [15:0] off;
    wire [3:0] dest = dq_dest[dq_rd];
    wire to_w = dest[3:2] == 2'b00;
    assign rd_ready = dq_cnt != 0 && (!to_w || tw_ready);
    wire rd_fire = rd_valid && rd_ready;
    wire [15:0] pos = dq_base[dq_rd] + off;

    assign tw_valid = rd_fire && to_w;
    assign tw_slot = pos[15];
    assign tw_col = {pos[14:13], dest[1:0], pos[12:11]};
    assign tw_k = pos[10:0];
    assign tw_data = rd_pack;
    assign tw_cnt = rd_cnt;

    always @(posedge clk) begin
        if (!rst_n || abort) begin
            cq_wr <= 0; cq_rd <= 0; cq_cnt <= 0;
            dq_wr <= 0; dq_rd <= 0; dq_cnt <= 0;
            off <= 0;
        end else begin
            if (push) begin
                cq_dest[cq_wr] <= push_dest;
                cq_addr[cq_wr] <= push_addr;
                cq_len[cq_wr] <= push_len;
                cq_base[cq_wr] <= push_base;
                cq_wr <= cq_wr + 1'b1;
            end
            cq_cnt <= cq_cnt + {2'b0, push} - {2'b0, cmd_fire};
            if (cmd_fire) begin
                cq_rd <= cq_rd + 1'b1;
                dq_dest[dq_wr] <= cq_dest[cq_rd];
                dq_base[dq_wr] <= cq_base[cq_rd];
                dq_wr <= dq_wr + 1'b1;
            end
            if (rd_fire) off <= rd_last ? 16'd0 : off + {13'b0, rd_cnt};
            if (rd_fire && rd_last) dq_rd <= dq_rd + 1'b1;
            dq_cnt <= dq_cnt + {3'b0, cmd_fire} - {3'b0, rd_fire && rd_last};
        end
    end

    // ------------------------------------------------------- row buffers
    // 512-byte buffers in 4 byte lanes (lane = position mod 4). A beat of
    // 1..4 bytes starting at any position is rotated onto the lanes.
    wire [8:0] wp = pos[8:0];
    wire [31:0] rot = wp[1:0] == 2'd0 ? rd_pack :
                      wp[1:0] == 2'd1 ? {rd_pack[23:0], rd_pack[31:24]} :
                      wp[1:0] == 2'd2 ? {rd_pack[15:0], rd_pack[31:16]} :
                                        {rd_pack[7:0], rd_pack[31:8]};
    wire [3:0] hit, over;   // lane written; lane's byte lies in the next word
    genvar l;
    generate
    for (l = 0; l < 4; l = l + 1) begin : gen_rot
        localparam [1:0] L = l;
        wire [1:0] b = L - wp[1:0];
        wire [2:0] at = {1'b0, wp[1:0]} + {1'b0, b};
        assign hit[l] = {1'b0, b} < rd_cnt;
        assign over[l] = at[2];
    end
    endgenerate
    wire [6:0] wa0 = wp[8:2];
    wire [6:0] wa1 = wp[8:2] + 7'd1;

    // X row written by the fused ADD pass (one byte per cycle) or directly
    // by the DMA when the op has no residual ADD.
    reg x_wr;
    reg [8:0] x_wr_at;
    reg [7:0] x_wr_byte;

    wire [31:0] a_q, b_q, x_q, t7_q, ix_q;    // word at the read addresses
    reg  [6:0] ab_ra, x_ra, t7_ra;
    generate
    for (l = 0; l < 4; l = l + 1) begin : gen_row_lane
        localparam [1:0] L = l;
        (* ram_style = "distributed" *) reg [7:0] a_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] b_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] x_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] t7_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] ix_mem [0:127];
        wire [6:0] dma_wa = over[l] ? wa1 : wa0;
        wire dma_we = rd_fire && hit[l];
        wire [7:0] dma_wd = rot[8 * l +: 8];
        always @(posedge clk) begin
            if (dma_we && dest == D_A) a_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_B) b_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_T7) t7_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_SMALL && pos >= SM_IDX) ix_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_X) x_mem[dma_wa] <= dma_wd;
            else if (x_wr && x_wr_at[1:0] == L) x_mem[x_wr_at[8:2]] <= x_wr_byte;
        end
        assign a_q[8 * l +: 8] = a_mem[ab_ra];
        assign b_q[8 * l +: 8] = b_mem[ab_ra];
        assign x_q[8 * l +: 8] = x_mem[x_ra];
        assign t7_q[8 * l +: 8] = t7_mem[t7_ra];
        assign ix_q[8 * l +: 8] = ix_mem[t7_ra];
    end
    endgenerate

    // --------------------------------------------------- 256-entry tables
    // thr1/thr2 hold the thresholds saturated to 18 bits, which keeps every
    // comparison with a sum of 512 int8 values (|sum| <= 2^16).
    function [17:0] sat18(input [31:0] v);
        sat18 = (v[31] && !(&v[30:17])) ? 18'h20000 :
                (!v[31] && |v[30:17]) ? 18'h1ffff : v[17:0];
    endfunction
    (* ram_style = "distributed" *) reg [17:0] thr1 [0:255];
    (* ram_style = "distributed" *) reg [17:0] thr2 [0:255];
    reg [7:0] srch_at;
    reg srch_var;
    wire [17:0] thr_q = srch_var ? thr2[srch_at] : thr1[srch_at];

    reg [7:0] rsq_at;
    wire [7:0] rsq_q;
    wire rsqok_q;
    wire [31:0] sq_q;       // four lookups per cycle
    wire [7:0] t9_q;
    reg [31:0] sq_ra;       // four byte addresses
    reg [7:0] t9_ra;
    generate
    for (l = 0; l < 4; l = l + 1) begin : gen_tab_lane
        localparam [1:0] L = l;
        (* ram_style = "distributed" *) reg [7:0] rsq_mem [0:63];
        (* ram_style = "distributed" *) reg ok_mem [0:63];
        (* ram_style = "distributed" *) reg [7:0] t9_mem [0:63];
        always @(posedge clk) if (rd_fire && hit[l]) begin
            if (dest == D_SMALL && pos >= SM_RSQ && pos < SM_OK)
                rsq_mem[wa0[5:0]] <= rot[8 * l +: 8];
            if (dest == D_SMALL && pos >= SM_OK && pos < SM_IDX)
                ok_mem[wa0[5:0]] <= rot[8 * l];
            if (dest == D_T9) t9_mem[wa0[5:0]] <= rot[8 * l +: 8];
        end
        // One copy of the SQDIFF row per read port.
        genvar p;
        for (p = 0; p < 4; p = p + 1) begin : gen_sq_port
            (* ram_style = "distributed" *) reg [7:0] sq_mem [0:63];
            always @(posedge clk)
                if (rd_fire && hit[l] && dest == D_SQ) sq_mem[wa0[5:0]] <= rot[8 * l +: 8];
            wire [7:0] lane_byte = sq_mem[sq_ra[8 * p + 2 +: 6]];
        end
    end
    for (l = 0; l < 4; l = l + 1) begin : gen_sq_read
        wire [1:0] lane = sq_ra[8 * l +: 2];
        assign sq_q[8 * l +: 8] =
            lane == 2'd0 ? gen_tab_lane[0].gen_sq_port[l].lane_byte :
            lane == 2'd1 ? gen_tab_lane[1].gen_sq_port[l].lane_byte :
            lane == 2'd2 ? gen_tab_lane[2].gen_sq_port[l].lane_byte :
                           gen_tab_lane[3].gen_sq_port[l].lane_byte;
    end
    endgenerate
    wire [7:0] rsq_l0 = gen_tab_lane[0].rsq_mem[rsq_at[7:2]];
    wire [7:0] rsq_l1 = gen_tab_lane[1].rsq_mem[rsq_at[7:2]];
    wire [7:0] rsq_l2 = gen_tab_lane[2].rsq_mem[rsq_at[7:2]];
    wire [7:0] rsq_l3 = gen_tab_lane[3].rsq_mem[rsq_at[7:2]];
    assign rsq_q = rsq_at[1] ? (rsq_at[0] ? rsq_l3 : rsq_l2)
                             : (rsq_at[0] ? rsq_l1 : rsq_l0);
    wire ok_l0 = gen_tab_lane[0].ok_mem[rsq_at[7:2]];
    wire ok_l1 = gen_tab_lane[1].ok_mem[rsq_at[7:2]];
    wire ok_l2 = gen_tab_lane[2].ok_mem[rsq_at[7:2]];
    wire ok_l3 = gen_tab_lane[3].ok_mem[rsq_at[7:2]];
    assign rsqok_q = rsq_at[1] ? (rsq_at[0] ? ok_l3 : ok_l2)
                               : (rsq_at[0] ? ok_l1 : ok_l0);
    wire [7:0] t9_l0 = gen_tab_lane[0].t9_mem[t9_ra[7:2]];
    wire [7:0] t9_l1 = gen_tab_lane[1].t9_mem[t9_ra[7:2]];
    wire [7:0] t9_l2 = gen_tab_lane[2].t9_mem[t9_ra[7:2]];
    wire [7:0] t9_l3 = gen_tab_lane[3].t9_mem[t9_ra[7:2]];
    assign t9_q = t9_ra[1] ? (t9_ra[0] ? t9_l3 : t9_l2)
                           : (t9_ra[0] ? t9_l1 : t9_l0);

    always @(posedge clk) if (rd_fire && dest == D_SMALL && pos < SM_RSQ) begin
        if (pos < SM_THR2) thr1[pos[9:2]] <= sat18(rd_pack);
        else thr2[pos[9:2]] <= sat18(rd_pack);
    end

    function [7:0] byte_of(input [31:0] word, input [1:0] at);
        byte_of = at[1] ? (at[0] ? word[31:24] : word[23:16])
                        : (at[0] ? word[15:8] : word[7:0]);
    endfunction
    function signed [17:0] sx(input [7:0] v);
        sx = {{10{v[7]}}, v};
    endfunction

    // ------------------------------------------------------------- control
    localparam [3:0] S_IDLE = 4'd0, S_TAB = 4'd1, S_TABW = 4'd2, S_ROW = 4'd3,
                     S_ADD = 4'd4, S_MEAN = 4'd5, S_MROW = 4'd6, S_SQ = 4'd7,
                     S_VAR = 4'd8, S_RSQ = 4'd9, S_R = 4'd10, S_T7 = 4'd11,
                     S_OUT = 4'd12, S_NEXT = 4'd13, S_END = 4'd14;
    reg [3:0] state;
    assign idle = state == S_IDLE;

    reg [2:0] tab;             // table being queued
    reg tab_half;              // second 32 KB half of a full table
    reg row_step;              // S_ROW: 0 = queue a (or x), 1 = queue b
    reg [31:0] row;
    reg [31:0] xp, op, yp;
    reg b_loaded;              // a one-row `other` stays in b_mem
    wire one_other = o_stride == 0;
    wire [8:0] n_last = n[8:0] - 9'd1;

    reg [9:0] a_cnt, b_cnt, x_cnt;   // bytes of the current row received
    reg signed [17:0] sum, sum2;
    reg [7:0] srch_i;
    reg [2:0] srch_step;
    wire [7:0] srch_cand = srch_i | (8'd1 << srch_step);
    always @* srch_at = srch_cand;
    wire srch_take = $signed(thr_q) <= (srch_var ? sum2 : sum);
    wire [7:0] srch_next = srch_take ? srch_cand : srch_i;

    reg [7:0] mean_i, cached_mean, cached_r;
    reg mean_cached, r_cached;
    reg [7:0] r_i;
    // t127all row address: r_i * n, shift-add over the 8 bits of r_i.
    reg [3:0] mul_cnt;
    reg [17:0] mul_acc;

    // Pass 1 (fused ADD): buffer read -> T0 index -> data two cycles later.
    reg [9:0] a_c;
    reg a1_v, a2_v, a3_v;
    reg [8:0] a1_c, a2_c, a3_c;
    reg [7:0] a1_a, a1_b;
    assign lk_idx0 = {a1_a ^ 8'h80, a1_b ^ 8'h80};

    // Pass 2 (row SQDIFF sum): one x word per cycle.
    reg [7:0] w_c;
    reg w1_v;
    reg [3:0] w1_mask;
    reg [31:0] w1_val;
    wire [7:0] w_words = n[9:2] + {7'b0, |n[1:0]};
    integer q;
    reg signed [17:0] w1_sum;
    always @* begin
        w1_sum = 18'sd0;
        for (q = 0; q < 4; q = q + 1)
            if (w1_mask[q]) w1_sum = w1_sum + sx(w1_val[8 * q +: 8]);
    end

    // Pass 3 (output): stages 1..6, all advance together.
    reg [9:0] o_c;
    reg [6:1] v;
    reg [6:1] last;
    reg [7:0] p1_t7, p1_x, p1_ix, p2_t9, p2_ix, p4_t128;
    assign lk_idx2 = {p1_t7 ^ 8'h80, p1_x ^ 8'h80};
    assign lk_idx1 = {p2_ix, p2_t9 ^ 8'h80};
    assign lk_idx3 = {p4_t128 ^ 8'h80, lk_data1 ^ 8'h80};
    reg [3:0] fill;
    reg [127:0] sbuf;
    reg [31:0] sbase;
    wire emit = v[6] && (fill == 4'd15 || last[6]);
    wire adv = !(emit && seg_valid && !seg_ready);
    assign lk_en = state != S_OUT || adv;
    reg [127:0] sbuf_next;
    always @* begin
        sbuf_next = sbuf;
        sbuf_next[8 * fill +: 8] = lk_data3;
    end

    // Buffer read addresses.
    always @* begin
        ab_ra = a_c[8:2];
        t7_ra = o_c[8:2];
        x_ra = state == S_SQ ? w_c[6:0] : o_c[8:2];
        sq_ra = x_q ^ 32'h80808080;
        t9_ra = p1_t7 ^ 8'h80;
        rsq_at = srch_i;
    end

    wire [31:0] tab_base = tab == 3'd0 ? addx_addr :
                           tab == 3'd1 ? subtab_addr :
                           tab == 3'd2 ? mul_addr : addtab_addr;
    wire [31:0] tab_bytes = tab == 3'd1 ? {nb[23:0], 8'b0} : 32'd65536;

    always @(posedge clk) begin
        push <= 1'b0;
        done <= 1'b0;
        x_wr <= 1'b0;
        if (!rst_n || abort) begin
            state <= S_IDLE;
            seg_valid <= 1'b0;
            error <= 1'b0;
            a1_v <= 0; a2_v <= 0; a3_v <= 0;
            w1_v <= 0;
            v <= 0;
        end else begin
            if (seg_valid && seg_ready) seg_valid <= 1'b0;

            // ---------------- received row bytes
            if (rd_fire && dest == D_A) a_cnt <= a_cnt + {7'b0, rd_cnt};
            if (rd_fire && dest == D_B) b_cnt <= b_cnt + {7'b0, rd_cnt};
            if (rd_fire && dest == D_X) begin
                x_cnt <= x_cnt + {7'b0, rd_cnt};
                sum <= sum + (rd_cnt > 0 ? sx(rd_pack[7:0]) : 18'sd0)
                           + (rd_cnt > 1 ? sx(rd_pack[15:8]) : 18'sd0)
                           + (rd_cnt > 2 ? sx(rd_pack[23:16]) : 18'sd0)
                           + (rd_cnt > 3 ? sx(rd_pack[31:24]) : 18'sd0);
            end

            // ---------------- pass 1 pipeline
            a1_v <= 1'b0;
            if (state == S_ADD && fused && a_cnt == n[9:0] && a_c < n[9:0] &&
                a_c < b_cnt) begin
                a1_v <= 1'b1;
                a1_c <= a_c[8:0];
                a1_a <= byte_of(a_q, a_c[1:0]);
                a1_b <= byte_of(b_q, a_c[1:0]);
                a_c <= a_c + 10'd1;
            end
            a2_v <= a1_v; a2_c <= a1_c;
            a3_v <= a2_v; a3_c <= a2_c;
            if (a3_v) begin
                x_wr <= 1'b1;
                x_wr_at <= a3_c;
                x_wr_byte <= lk_data0;
                sum <= sum + sx(lk_data0);
            end

            // ---------------- pass 2 pipeline
            w1_v <= 1'b0;
            if (state == S_SQ && w_c < w_words) begin
                w1_v <= 1'b1;
                w1_val <= sq_q;
                w1_mask <= (w_c == w_words - 8'd1 && n[1:0] != 0) ?
                           (n[1:0] == 2'd1 ? 4'b0001 : n[1:0] == 2'd2 ? 4'b0011 : 4'b0111)
                           : 4'b1111;
                w_c <= w_c + 8'd1;
            end
            if (w1_v) sum2 <= sum2 + w1_sum;

            // ---------------- pass 3 pipeline
            if (state == S_OUT && adv) begin
                v <= {v[5:1], o_c < n[9:0]};
                last <= {last[5:1], o_c[8:0] == n_last};
                if (o_c < n[9:0]) o_c <= o_c + 10'd1;
                p1_t7 <= byte_of(t7_q, o_c[1:0]);
                p1_x <= byte_of(x_q, o_c[1:0]);
                p1_ix <= byte_of(ix_q, o_c[1:0]);
                p2_t9 <= t9_q;
                p2_ix <= p1_ix;
                p4_t128 <= lk_data2;
                if (v[6]) begin
                    sbuf <= sbuf_next;
                    fill <= fill + 4'd1;
                    if (emit) begin
                        seg_valid <= 1'b1;
                        seg_addr <= sbase;
                        seg_len <= {1'b0, fill} + 5'd1;
                        seg_data <= sbuf_next;
                        sbase <= sbase + 32'd16;
                        fill <= 4'd0;
                    end
                end
            end

            case (state)
                S_IDLE: if (start) begin
                    error <= 1'b0;
                    tab <= fused ? 3'd0 : 3'd1;
                    tab_half <= 1'b0;
                    row <= 0;
                    xp <= x_addr; op <= o_addr; yp <= y_addr;
                    b_loaded <= 1'b0;
                    row_step <= 1'b0;
                    mean_cached <= 1'b0; r_cached <= 1'b0;
                    state <= S_TAB;
                end
                // Queue the four big tables (32 KB halves; subtab nb rows)
                // and the small block.
                S_TAB: if (can_push) begin
                    push <= 1'b1;
                    if (tab == 3'd4) begin
                        push_dest <= D_SMALL;
                        push_addr <= small_addr;
                        push_len <= SM_IDX[15:0] + n[15:0];
                        push_base <= 16'd0;
                        state <= S_TABW;
                    end else begin
                        push_dest <= {2'b00, tab[1:0]};
                        push_addr <= tab_base + (tab_half ? 32'd32768 : 32'd0);
                        push_base <= tab_half ? 16'h8000 : 16'd0;
                        if (tab_bytes <= 32'd32768) begin
                            push_len <= tab_bytes[15:0];
                            tab <= tab + 3'd1;
                        end else if (!tab_half) begin
                            push_len <= 16'h8000;
                            tab_half <= 1'b1;
                        end else begin
                            push_len <= tab_bytes[15:0] - 16'h8000;
                            tab_half <= 1'b0;
                            tab <= tab + 3'd1;
                        end
                    end
                end
                S_TABW: if (!loads_pending) state <= S_ROW;
                // Queue this row's input(s): x itself without a residual ADD,
                // else a then b (b only once when it is one row for all).
                S_ROW: if (can_push) begin
                    push_len <= n[15:0];
                    push_base <= 16'd0;
                    if (!fused) begin
                        push <= 1'b1;
                        push_dest <= D_X;
                        push_addr <= xp;
                        x_cnt <= 0;
                        sum <= 0;
                        state <= S_ADD;
                    end else if (!row_step) begin
                        push <= 1'b1;
                        push_dest <= D_A;
                        push_addr <= xp;
                        a_cnt <= 0;
                        a_c <= 0;
                        sum <= 0;
                        row_step <= 1'b1;
                    end else begin
                        row_step <= 1'b0;
                        state <= S_ADD;
                        if (!(one_other && b_loaded)) begin
                            push <= 1'b1;
                            push_dest <= D_B;
                            push_addr <= op;
                            b_cnt <= 0;
                            b_loaded <= 1'b1;
                        end
                    end
                end
                S_ADD: begin
                    if (!fused ? (x_cnt == n[9:0]) : (a3_v && a3_c == n_last)) begin
                        srch_i <= 0; srch_step <= 3'd7; srch_var <= 1'b0;
                        state <= S_MEAN;
                    end
                end
                S_MEAN: begin
                    srch_i <= srch_next;
                    srch_step <= srch_step - 3'd1;
                    if (srch_step == 0) begin
                        mean_i <= srch_next;
                        sum2 <= 0; w_c <= 0;
                        if (mean_cached && cached_mean == srch_next) state <= S_SQ;
                        else begin
                            mul_cnt <= 0;
                            state <= S_MROW;
                        end
                    end
                end
                // Load the SQDIFF and MUL(mean, .) rows of this mean.
                S_MROW: if (mul_cnt != 2) begin
                    if (can_push) begin
                        push <= 1'b1;
                        push_len <= 16'd256;
                        push_base <= 16'd0;
                        push_dest <= mul_cnt[0] ? D_T9 : D_SQ;
                        push_addr <= (mul_cnt[0] ? t129_addr : sqall_addr) +
                                     {16'b0, mean_i, 8'b0};
                        mul_cnt <= mul_cnt + 4'd1;
                    end
                end else if (!loads_pending) begin
                    cached_mean <= mean_i;
                    mean_cached <= 1'b1;
                    state <= S_SQ;
                end
                S_SQ: if (w_c == w_words && !w1_v) begin
                    srch_i <= 0; srch_step <= 3'd7; srch_var <= 1'b1;
                    state <= S_VAR;
                end
                S_VAR: begin
                    srch_i <= srch_next;
                    srch_step <= srch_step - 3'd1;
                    if (srch_step == 0) state <= S_RSQ;   // srch_i = var index
                end
                S_RSQ: begin
                    r_i <= rsq_q ^ 8'h80;
                    mul_cnt <= 0;
                    mul_acc <= 0;
                    if (!rsqok_q) begin
                        error <= 1'b1;
                        done <= 1'b1;
                        state <= S_IDLE;
                    end else state <= S_R;
                end
                // Load t127all[r] unless it is still in the buffer.
                S_R: if (r_cached && cached_r == r_i) begin
                    o_c <= 0; v <= 0; fill <= 0; sbase <= yp;
                    state <= S_OUT;
                end else if (mul_cnt != 8) begin
                    if (r_i[mul_cnt[2:0]]) mul_acc <= mul_acc + ({8'b0, n[9:0]} << mul_cnt[2:0]);
                    mul_cnt <= mul_cnt + 4'd1;
                end else if (can_push) begin
                    push <= 1'b1;
                    push_dest <= D_T7;
                    push_addr <= t127_addr + {14'b0, mul_acc};
                    push_len <= n[15:0];
                    push_base <= 16'd0;
                    state <= S_T7;
                end
                S_T7: if (!loads_pending) begin
                    cached_r <= r_i;
                    r_cached <= 1'b1;
                    o_c <= 0; v <= 0; fill <= 0; sbase <= yp;
                    state <= S_OUT;
                end
                S_OUT: if (adv && o_c == n[9:0] && v == 0) state <= S_NEXT;
                S_NEXT: begin
                    row <= row + 1;
                    xp <= xp + x_stride;
                    op <= op + o_stride;
                    yp <= yp + y_stride;
                    state <= row + 1 == rows ? S_END : S_ROW;
                end
                S_END: if (!seg_valid) begin
                    done <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
