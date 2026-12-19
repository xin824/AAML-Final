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
    output reg         tw_valid, tw_slot,
    output reg  [5:0]  tw_col,
    output reg  [10:0] tw_k,
    output reg  [31:0] tw_data,
    output reg  [2:0]  tw_cnt,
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
                     D_SMALL = 4'd4, D_A = 4'd5, D_B = 4'd6, D_A1 = 4'd7,
                     D_SQ = 4'd8, D_T9 = 4'd9, D_T7 = 4'd10, D_B1 = 4'd11;
    // D_A / D_B load bank 0 of the a / b row buffers, D_A1 / D_B1 bank 1.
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
    wire loads_pending = cq_cnt != 0 || dq_cnt != 0 || push || tw_valid;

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

    // Table writes leave one cycle after the beat arrives (timing: the
    // queue read and the 16-bit add above fed the W BRAMs' write enables).
    // During a LayerNorm job the GEMM is idle, so tw_ready is always 1 and
    // a registered write is never refused. loads_pending covers it, so the
    // lookups (J_RUN) start only after the last table byte is written.
    always @(posedge clk) begin
        tw_valid <= rst_n && !abort && rd_fire && to_w;
        tw_slot <= pos[15];
        tw_col <= {pos[14:13], dest[1:0], pos[12:11]};
        tw_k <= pos[10:0];
        tw_data <= rd_pack;
        tw_cnt <= rd_cnt;
    end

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

    // The input row(s) go to a (and b), two banks each: stage 1 loads the
    // next row into one bank while pass 1 reads the other. Pass 1 writes the
    // x row, one byte per cycle (the ADD result, or a itself without a
    // residual ADD). Three stages work on three
    // consecutive rows (see "control"), so x has three banks (row mod 3:
    // stage 1 writes one, stage 2 and the output pass read the others), and
    // t7 / t9 have two (stage 2 fills one, the output pass reads the other).
    reg x_wr;
    reg [8:0] x_wr_at;
    reg [7:0] x_wr_byte;
    reg pb;                  // a / b bank pass 1 reads
    wire bb = pb && o_stride != 0;   // one `other` row for all: always bank 0
    reg [1:0] xb1, xb2, ob;  // x banks of stage 1, stage 2, the output pass
    reg ob7, ob9;            // t7 / t9 banks the output pass reads
    reg t7_wb, t9_wb;        // bank the pending T7 / T9 row load writes

    wire [31:0] a_q, b_q, xf_q, xo_q, t7_q, ix_q;   // word at the read addresses
    reg  [6:0] ab_ra, xf_ra, o_ra;   // stage 1 (a/b), stage 2 (x), output
    generate
    for (l = 0; l < 4; l = l + 1) begin : gen_row_lane
        localparam [1:0] L = l;
        (* ram_style = "distributed" *) reg [7:0] a0_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] a1_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] b0_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] b1_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] x0_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] x1_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] x2_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] t70_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] t71_mem [0:127];
        (* ram_style = "distributed" *) reg [7:0] ix_mem [0:127];
        wire [6:0] dma_wa = over[l] ? wa1 : wa0;
        wire dma_we = rd_fire && hit[l];
        wire [7:0] dma_wd = rot[8 * l +: 8];
        wire x_we = x_wr && x_wr_at[1:0] == L;
        wire [6:0] x_wa = x_wr_at[8:2];
        wire [7:0] x_wd = x_wr_byte;
        always @(posedge clk) begin
            if (dma_we && dest == D_A) a0_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_A1) a1_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_B) b0_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_B1) b1_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_T7 && !t7_wb) t70_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_T7 && t7_wb) t71_mem[dma_wa] <= dma_wd;
            if (dma_we && dest == D_SMALL && pos >= SM_IDX) ix_mem[dma_wa] <= dma_wd;
            if (x_we && xb1 == 2'd0) x0_mem[x_wa] <= x_wd;
            if (x_we && xb1 == 2'd1) x1_mem[x_wa] <= x_wd;
            if (x_we && xb1 == 2'd2) x2_mem[x_wa] <= x_wd;
        end
        // Each bank has one read address: stage 2's (pass 2) if it is stage
        // 2's bank, else the output pass's.
        wire [7:0] x0_q = x0_mem[xb2 == 2'd0 ? xf_ra : o_ra];
        wire [7:0] x1_q = x1_mem[xb2 == 2'd1 ? xf_ra : o_ra];
        wire [7:0] x2_q = x2_mem[xb2 == 2'd2 ? xf_ra : o_ra];
        assign a_q[8 * l +: 8] = pb ? a1_mem[ab_ra] : a0_mem[ab_ra];
        assign b_q[8 * l +: 8] = bb ? b1_mem[ab_ra] : b0_mem[ab_ra];
        assign xf_q[8 * l +: 8] = xb2 == 2'd0 ? x0_q : xb2 == 2'd1 ? x1_q : x2_q;
        assign xo_q[8 * l +: 8] = ob == 2'd0 ? x0_q : ob == 2'd1 ? x1_q : x2_q;
        assign t7_q[8 * l +: 8] = ob7 ? t71_mem[o_ra] : t70_mem[o_ra];
        assign ix_q[8 * l +: 8] = ix_mem[o_ra];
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
        (* ram_style = "distributed" *) reg [7:0] t90_mem [0:63];
        (* ram_style = "distributed" *) reg [7:0] t91_mem [0:63];
        always @(posedge clk) if (rd_fire && hit[l]) begin
            if (dest == D_SMALL && pos >= SM_RSQ && pos < SM_OK)
                rsq_mem[wa0[5:0]] <= rot[8 * l +: 8];
            if (dest == D_SMALL && pos >= SM_OK && pos < SM_IDX)
                ok_mem[wa0[5:0]] <= rot[8 * l];
            if (dest == D_T9 && !t9_wb) t90_mem[wa0[5:0]] <= rot[8 * l +: 8];
            if (dest == D_T9 && t9_wb) t91_mem[wa0[5:0]] <= rot[8 * l +: 8];
        end
        wire [7:0] t9_lane = ob9 ? t91_mem[t9_ra[7:2]] : t90_mem[t9_ra[7:2]];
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
    wire [7:0] t9_l0 = gen_tab_lane[0].t9_lane;
    wire [7:0] t9_l1 = gen_tab_lane[1].t9_lane;
    wire [7:0] t9_l2 = gen_tab_lane[2].t9_lane;
    wire [7:0] t9_l3 = gen_tab_lane[3].t9_lane;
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
    // The rows flow through four parts:
    //   loader (ls)   queues each row's input(s) into a free a/b bank, in
    //                 64-byte pieces with at most two in the DMA at a time;
    //   pass 1 (ps)   runs the fused ADD (or copies a) into the row's x bank
    //                 and sums the row, as the bytes arrive;
    //   stage 2 (s2)  finds mean, variance and r, loads the SQDIFF, t129all
    //                 and t127all rows they select (unless still on chip) and
    //                 runs pass 2;
    //   output (o_run) runs pass 3 from on-chip data only.
    // Pass 1, stage 2 and the output pass hand a row on when the next part is
    // free. Stage 2's loads go first in the DMA queue; the loader's small
    // pieces keep them from waiting long behind a whole row. The table
    // lookups have one enable (lk_en): when the output pass stalls on a full
    // write channel, pass 1 holds with it.
    localparam [2:0] J_IDLE = 3'd0, J_TAB = 3'd1, J_TABW = 3'd2, J_RUN = 3'd3,
                     J_ERR = 3'd4;
    localparam [1:0] L_IDLE = 2'd0, L_WAIT = 2'd1, L_A = 2'd2, L_B = 2'd3;
    localparam [1:0] P_IDLE = 2'd0, P_WAIT = 2'd1, P_RUN = 2'd2, P_HAND = 2'd3;
    localparam [3:0] S2_IDLE = 4'd0, S2_MEAN = 4'd1, S2_SQROW = 4'd2, S2_T9ROW = 4'd3,
                     S2_ROWW = 4'd4, S2_SQ = 4'd5, S2_VAR = 4'd6, S2_RSQ = 4'd7,
                     S2_R = 4'd8, S2_T7 = 4'd9, S2_HAND = 4'd10;
    localparam [9:0] PIECE = 10'd64;
    reg [2:0] jstate;
    reg [1:0] ls, ps;
    reg [3:0] s2;
    reg o_run;                 // the output pass works on a row
    assign idle = jstate == J_IDLE;

    reg [2:0] tab;             // table being queued
    reg tab_half;              // second 32 KB half of a full table
    reg [31:0] rows_l;         // rows the loader has started
    reg [31:0] rows_p;         // pass 1's row
    reg [31:0] rows_out;       // rows the output pass finished
    reg [31:0] xp, op, yp1, yp2;
    reg [9:0] l_off;           // loader: next byte of the row to queue
    reg lb;                    // loader: bank of its row
    reg b_loaded;              // a one-row `other` stays in bank 0 of b
    wire one_other = o_stride == 0;
    wire [8:0] n_last = n[8:0] - 9'd1;
    wire [9:0] l_rem = n[9:0] - l_off;
    wire [9:0] l_len = l_rem > PIECE ? PIECE : l_rem;
    wire l_lastp = l_rem <= PIECE;

    reg [9:0] a_cnt0, a_cnt1, b_cnt0, b_cnt1;   // bytes received per bank
    wire [9:0] a_cnt = pb ? a_cnt1 : a_cnt0;
    wire [9:0] b_cnt = bb ? b_cnt1 : b_cnt0;
    reg signed [17:0] sum1, sum, sum2;   // pass 1's row sum; stage 2's sums
    reg [7:0] srch_i;
    reg [2:0] srch_step;
    wire [7:0] srch_cand = srch_i | (8'd1 << srch_step);
    always @* srch_at = srch_cand;
    wire srch_take = $signed(thr_q) <= (srch_var ? sum2 : sum);
    wire [7:0] srch_next = srch_take ? srch_cand : srch_i;

    reg [7:0] mean_i, r_i;
    // Row caches: which mean the SQDIFF row holds, which mean / r each T9 /
    // T7 bank holds; f9 / f7 = the banks stage 2's row uses.
    reg [7:0] sq_tag, t9_tag0, t9_tag1, t7_tag0, t7_tag1;
    reg sq_val, t9_val0, t9_val1, t7_val0, t7_val1;
    reg f9, f7;
    wire sq_hit = sq_val && sq_tag == mean_i;
    wire t9_hit0 = t9_val0 && t9_tag0 == mean_i;
    wire t9_hit1 = t9_val1 && t9_tag1 == mean_i;
    wire t7_hit0 = t7_val0 && t7_tag0 == r_i;
    wire t7_hit1 = t7_val1 && t7_tag1 == r_i;
    // t127all row address: r_i * n, shift-add over the 8 bits of r_i.
    reg [3:0] mul_cnt;
    reg [17:0] mul_acc;

    // DMA items of stage 2 (SQ, T9, T7) and of the loader (a, b) queued or
    // in flight.
    reg [2:0] tr_out, ld_out;
    wire push_tr = push_dest == D_SQ || push_dest == D_T9 || push_dest == D_T7;
    wire dest_tr = dest == D_SQ || dest == D_T9 || dest == D_T7;
    wire push_ld = push_dest == D_A || push_dest == D_A1 ||
                   push_dest == D_B || push_dest == D_B1;
    wire dest_ld = dest == D_A || dest == D_A1 || dest == D_B || dest == D_B1;
    wire tr_busy = tr_out != 0 || (push && push_tr);
    wire ld_room = ld_out + {2'b0, push && push_ld} < 3'd2;

    // ---------------- DMA command requests and arbitration
    // Stage 2 first, else the table loads at the start of the job or the
    // loader's pieces.
    wire [31:0] tab_base = tab == 3'd0 ? addx_addr :
                           tab == 3'd1 ? subtab_addr :
                           tab == 3'd2 ? mul_addr : addtab_addr;
    wire [31:0] tab_bytes = tab == 3'd1 ? {nb[23:0], 8'b0} : 32'd65536;
    wire tab_full = tab_bytes > 32'd32768;

    reg        r2_req, r1_req;
    reg [3:0]  r2_dest, r1_dest;
    reg [31:0] r2_addr, r1_addr;
    reg [15:0] r2_len, r1_len, r1_base;
    always @* begin
        r2_req = 1'b0; r2_dest = D_SQ; r2_addr = 32'd0; r2_len = 16'd256;
        case (s2)
            S2_SQROW: if (!sq_hit) begin
                r2_req = 1'b1; r2_dest = D_SQ;
                r2_addr = sqall_addr + {16'b0, mean_i, 8'b0};
            end
            S2_T9ROW: if (!t9_hit0 && !t9_hit1) begin
                r2_req = 1'b1; r2_dest = D_T9;
                r2_addr = t129_addr + {16'b0, mean_i, 8'b0};
            end
            S2_R: if (!t7_hit0 && !t7_hit1 && mul_cnt == 8) begin
                r2_req = 1'b1; r2_dest = D_T7;
                r2_addr = t127_addr + {14'b0, mul_acc};
                r2_len = n[15:0];
            end
            default: ;
        endcase
        r1_req = 1'b0; r1_dest = D_A; r1_addr = xp + {22'b0, l_off};
        r1_len = {6'b0, l_len}; r1_base = {6'b0, l_off};
        if (jstate == J_TAB) begin
            r1_req = 1'b1;
            if (tab == 3'd4) begin
                r1_dest = D_SMALL;
                r1_addr = small_addr;
                r1_len = SM_IDX[15:0] + n[15:0];
                r1_base = 16'd0;
            end else begin
                r1_dest = {2'b00, tab[1:0]};
                r1_addr = tab_base + (tab_half ? 32'd32768 : 32'd0);
                r1_base = tab_half ? 16'h8000 : 16'd0;
                r1_len = !tab_full ? tab_bytes[15:0] :
                         tab_half ? tab_bytes[15:0] - 16'h8000 : 16'h8000;
            end
        end else if (jstate == J_RUN && ls == L_A && ld_room) begin
            r1_req = 1'b1;
            r1_dest = lb ? D_A1 : D_A;
        end else if (jstate == J_RUN && ls == L_B && ld_room) begin
            r1_req = 1'b1;
            r1_dest = lb && !one_other ? D_B1 : D_B;
            r1_addr = op + {22'b0, l_off};
        end
    end
    wire g2 = can_push && r2_req;
    wire g1 = can_push && r1_req && !r2_req;

    // Pass 1: buffer read -> T0 index -> data two cycles later (fused ADD),
    // or a itself.
    reg [9:0] a_c;
    reg a1_v, a2_v, a3_v;
    reg [8:0] a1_c, a2_c, a3_c;
    reg [7:0] a1_a, a1_b, a2_a, a3_a;
    assign lk_idx0 = {a1_a ^ 8'h80, a1_b ^ 8'h80};
    wire [7:0] p1_byte = fused ? lk_data0 : a3_a;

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
    assign lk_en = adv;
    wire o_finish = o_run && adv && o_c == n[9:0] && v == 0;
    reg [127:0] sbuf_next;
    always @* begin
        sbuf_next = sbuf;
        sbuf_next[8 * fill +: 8] = lk_data3;
    end

    // Buffer read addresses.
    always @* begin
        ab_ra = a_c[8:2];
        o_ra = o_c[8:2];
        xf_ra = w_c[6:0];
        sq_ra = xf_q ^ 32'h80808080;
        t9_ra = p1_t7 ^ 8'h80;
        rsq_at = srch_i;
    end

    wire [1:0] xb1_next = xb1 == 2'd2 ? 2'd0 : xb1 + 2'd1;

    always @(posedge clk) begin
        push <= 1'b0;
        done <= 1'b0;
        x_wr <= 1'b0;
        if (!rst_n || abort) begin
            jstate <= J_IDLE;
            ls <= L_IDLE;
            ps <= P_IDLE;
            s2 <= S2_IDLE;
            o_run <= 1'b0;
            seg_valid <= 1'b0;
            error <= 1'b0;
            a1_v <= 0; a2_v <= 0; a3_v <= 0;
            w1_v <= 0;
            v <= 0;
            tr_out <= 0;
            ld_out <= 0;
        end else begin
            if (seg_valid && seg_ready) seg_valid <= 1'b0;

            // ---------------- DMA commands
            if (g2 || g1) begin
                push <= 1'b1;
                push_dest <= g2 ? r2_dest : r1_dest;
                push_addr <= g2 ? r2_addr : r1_addr;
                push_len <= g2 ? r2_len : r1_len;
                push_base <= g2 ? 16'd0 : r1_base;
            end
            tr_out <= tr_out + {2'b0, push && push_tr}
                             - {2'b0, rd_fire && rd_last && dest_tr};
            ld_out <= ld_out + {2'b0, push && push_ld}
                             - {2'b0, rd_fire && rd_last && dest_ld};

            // ---------------- received row bytes
            if (rd_fire && dest == D_A) a_cnt0 <= a_cnt0 + {7'b0, rd_cnt};
            if (rd_fire && dest == D_A1) a_cnt1 <= a_cnt1 + {7'b0, rd_cnt};
            if (rd_fire && dest == D_B) b_cnt0 <= b_cnt0 + {7'b0, rd_cnt};
            if (rd_fire && dest == D_B1) b_cnt1 <= b_cnt1 + {7'b0, rd_cnt};

            // ---------------- pass 1 pipeline (holds with the lookups)
            if (lk_en) begin
                a1_v <= 1'b0;
                if (ps == P_RUN && a_c < n[9:0] && a_c < a_cnt &&
                    (!fused || a_c < b_cnt)) begin
                    a1_v <= 1'b1;
                    a1_c <= a_c[8:0];
                    a1_a <= byte_of(a_q, a_c[1:0]);
                    a1_b <= byte_of(b_q, a_c[1:0]);
                    a_c <= a_c + 10'd1;
                end
                a2_v <= a1_v; a2_c <= a1_c; a2_a <= a1_a;
                a3_v <= a2_v; a3_c <= a2_c; a3_a <= a2_a;
                if (a3_v) begin
                    x_wr <= 1'b1;
                    x_wr_at <= a3_c;
                    x_wr_byte <= p1_byte;
                    sum1 <= sum1 + sx(p1_byte);
                end
            end

            // ---------------- pass 2 pipeline
            w1_v <= 1'b0;
            if (s2 == S2_SQ && w_c < w_words) begin
                w1_v <= 1'b1;
                w1_val <= sq_q;
                w1_mask <= (w_c == w_words - 8'd1 && n[1:0] != 0) ?
                           (n[1:0] == 2'd1 ? 4'b0001 : n[1:0] == 2'd2 ? 4'b0011 : 4'b0111)
                           : 4'b1111;
                w_c <= w_c + 8'd1;
            end
            if (w1_v) sum2 <= sum2 + w1_sum;

            // ---------------- pass 3 pipeline
            if (o_run && adv) begin
                v <= {v[5:1], o_c < n[9:0]};
                last <= {last[5:1], o_c[8:0] == n_last};
                if (o_c < n[9:0]) o_c <= o_c + 10'd1;
                p1_t7 <= byte_of(t7_q, o_c[1:0]);
                p1_x <= byte_of(xo_q, o_c[1:0]);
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
            if (o_finish) begin
                o_run <= 1'b0;
                rows_out <= rows_out + 1;
            end

            // ---------------- job
            case (jstate)
                J_IDLE: if (start) begin
                    error <= 1'b0;
                    tab <= fused ? 3'd0 : 3'd1;
                    tab_half <= 1'b0;
                    rows_l <= 0; rows_p <= 0; rows_out <= 0;
                    pb <= 1'b0;
                    xb1 <= 2'd0; xb2 <= 2'd3;
                    xp <= x_addr; op <= o_addr; yp1 <= y_addr;
                    b_loaded <= 1'b0;
                    sum1 <= 0; a_c <= 0;
                    sq_val <= 1'b0;
                    t9_val0 <= 1'b0; t9_val1 <= 1'b0;
                    t7_val0 <= 1'b0; t7_val1 <= 1'b0;
                    jstate <= J_TAB;
                end
                // Queue the four big tables (32 KB halves; subtab nb rows)
                // and the small block.
                J_TAB: if (g1) begin
                    if (tab == 3'd4) jstate <= J_TABW;
                    else if (!tab_full || tab_half) begin
                        tab <= tab + 3'd1;
                        tab_half <= 1'b0;
                    end else tab_half <= 1'b1;
                end
                J_TABW: if (!loads_pending) begin
                    ls <= L_WAIT;
                    ps <= P_WAIT;
                    jstate <= J_RUN;
                end
                J_RUN: if (rows_out == rows && !o_run && !seg_valid) begin
                    done <= 1'b1;
                    ls <= L_IDLE;
                    ps <= P_IDLE;
                    jstate <= J_IDLE;
                end
                // A row's variance has no RSQRT: queue nothing more, let the
                // output pass finish the rows before it and the loads in
                // flight drain, then report.
                J_ERR: if (!o_run && !seg_valid && !loads_pending) begin
                    error <= 1'b1;
                    done <= 1'b1;
                    jstate <= J_IDLE;
                end
                default: jstate <= J_IDLE;
            endcase

            // ---------------- loader
            case (ls)
                // Start the next row once pass 1 has finished the row that
                // used its bank (two rows back).
                L_WAIT: if (rows_l == rows) ls <= L_IDLE;
                else if (rows_l <= rows_p + 1) begin
                    lb <= rows_l[0];
                    l_off <= 10'd0;
                    ls <= L_A;
                end
                // Pass 1 may start on the row with its first piece, so the
                // row's a and b counts are cleared together here.
                L_A: if (g1) begin
                    if (l_off == 0) begin
                        if (lb) a_cnt1 <= 0; else a_cnt0 <= 0;
                        if (fused && !(one_other && b_loaded)) begin
                            if (lb && !one_other) b_cnt1 <= 0; else b_cnt0 <= 0;
                        end
                        rows_l <= rows_l + 1;
                    end
                    l_off <= l_lastp ? 10'd0 : l_off + l_len;
                    if (l_lastp) begin
                        if (fused && !(one_other && b_loaded)) ls <= L_B;
                        else begin
                            xp <= xp + x_stride;
                            op <= op + o_stride;
                            ls <= L_WAIT;
                        end
                    end
                end
                L_B: if (g1) begin
                    l_off <= l_lastp ? 10'd0 : l_off + l_len;
                    if (l_lastp) begin
                        b_loaded <= 1'b1;
                        xp <= xp + x_stride;
                        op <= op + o_stride;
                        ls <= L_WAIT;
                    end
                end
                default: ;
            endcase

            // ---------------- pass 1
            case (ps)
                P_WAIT: if (rows_l > rows_p) ps <= P_RUN;
                P_RUN: if (lk_en && a3_v && a3_c == n_last) ps <= P_HAND;
                // Hand the row to stage 2 once it is free, then start the
                // next row (the last x byte is written this cycle).
                P_HAND: if (s2 == S2_IDLE && jstate == J_RUN) begin
                    sum <= sum1;
                    xb2 <= xb1;
                    yp2 <= yp1;
                    srch_i <= 0; srch_step <= 3'd7; srch_var <= 1'b0;
                    s2 <= S2_MEAN;
                    sum1 <= 0;
                    a_c <= 0;
                    rows_p <= rows_p + 1;
                    pb <= !pb;
                    xb1 <= xb1_next;
                    yp1 <= yp1 + y_stride;
                    ps <= rows_p + 1 == rows ? P_IDLE : P_WAIT;
                end
                default: ;
            endcase

            // ---------------- stage 2
            case (s2)
                S2_MEAN: begin
                    srch_i <= srch_next;
                    srch_step <= srch_step - 3'd1;
                    if (srch_step == 0) begin
                        mean_i <= srch_next;
                        sum2 <= 0; w_c <= 0;
                        s2 <= S2_SQROW;
                    end
                end
                // Load the SQDIFF and MUL(mean, .) rows of this mean unless
                // they are still on chip. A new T9 row goes to the bank the
                // output pass does not read.
                S2_SQROW: if (sq_hit) s2 <= S2_T9ROW;
                else if (g2) begin
                    sq_tag <= mean_i;
                    sq_val <= 1'b1;
                    s2 <= S2_T9ROW;
                end
                S2_T9ROW: if (t9_hit0 || t9_hit1) begin
                    f9 <= t9_hit1;
                    s2 <= S2_ROWW;
                end else if (g2) begin
                    t9_wb <= !ob9;
                    f9 <= !ob9;
                    if (ob9) begin t9_tag0 <= mean_i; t9_val0 <= 1'b1; end
                    else begin t9_tag1 <= mean_i; t9_val1 <= 1'b1; end
                    s2 <= S2_ROWW;
                end
                S2_ROWW: if (!tr_busy) s2 <= S2_SQ;
                S2_SQ: if (w_c == w_words && !w1_v) begin
                    srch_i <= 0; srch_step <= 3'd7; srch_var <= 1'b1;
                    s2 <= S2_VAR;
                end
                S2_VAR: begin
                    srch_i <= srch_next;
                    srch_step <= srch_step - 3'd1;
                    if (srch_step == 0) s2 <= S2_RSQ;   // srch_i = var index
                end
                S2_RSQ: begin
                    r_i <= rsq_q ^ 8'h80;
                    mul_cnt <= 0;
                    mul_acc <= 0;
                    if (rsqok_q) s2 <= S2_R;
                    else begin
                        ls <= L_IDLE;
                        ps <= P_IDLE;
                        s2 <= S2_IDLE;
                        jstate <= J_ERR;
                    end
                end
                // Load t127all[r] unless a bank holds it; a new row goes to
                // the bank the output pass does not read.
                S2_R: if (t7_hit0 || t7_hit1) begin
                    f7 <= t7_hit1;
                    s2 <= S2_HAND;
                end else if (mul_cnt != 8) begin
                    if (r_i[mul_cnt[2:0]]) mul_acc <= mul_acc + ({8'b0, n[9:0]} << mul_cnt[2:0]);
                    mul_cnt <= mul_cnt + 4'd1;
                end else if (g2) begin
                    t7_wb <= !ob7;
                    f7 <= !ob7;
                    if (ob7) begin t7_tag0 <= r_i; t7_val0 <= 1'b1; end
                    else begin t7_tag1 <= r_i; t7_val1 <= 1'b1; end
                    s2 <= S2_T7;
                end
                S2_T7: if (!tr_busy) s2 <= S2_HAND;
                // Hand the row to the output pass once it has finished the
                // previous one.
                S2_HAND: if (!o_run) begin
                    o_run <= 1'b1;
                    o_c <= 0; v <= 0; fill <= 0; sbase <= yp2;
                    ob <= xb2; ob7 <= f7; ob9 <= f9;
                    xb2 <= 2'd3;   // no bank: stage 2 reads none until its next row
                    s2 <= S2_IDLE;
                end
                default: ;
            endcase
        end
    end
endmodule
