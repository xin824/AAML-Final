`timescale 1ns / 1ps

// D-cache port shared by the CPU's MEM stage and the NPU's coherence
// requests (NPU.v coh_*). The NPU gets the cache only when it is idle and the
// CPU has no memory instruction in flight (cpu_mem_busy_i): the CPU keeps
// executing after dispatching a load/store, so START can run while an older
// store is still on its way (a slow-path one reaches the cache ~3 cycles
// later). Waiting for MEM to drain puts every store issued before START into
// the cache before the walk. It then runs one dcache_pro walk:
//   op 0: write back every dirty line (the fence.i walk);
//   op 1: write back + invalidate every line in [lo, hi] (range walk).
// The walk's clean_done is turned into npu_ack_o (with the walk error) and is
// not shown to the CPU. A CPU request pulse that arrives while the NPU owns
// the cache is held and replayed afterwards, with its address/data/mask kept
// until the response, so the CPU only sees a longer access.
// Loads/stores are one-cycle pulses answered by one dc_vld_i (MEM.v
// serialises accesses). CBO flush/clean/inval requests are levels that
// lsu.v holds until two cycles after their response; only the rising edge
// is a request, so each CBO reaches dcache_pro.v exactly once and gets one
// response (a level still held after its response is never replayed).
// fence.i is a level answered by clean_done.
module dcache_npu_arb (
    input  wire        clk,
    input  wire        rst_n,

    // CPU (MEM.v) side
    input  wire [31:0] cpu_addr_i,
    input  wire [31:0] cpu_data_i,
    input  wire [ 3:0] cpu_mask_i,
    input  wire        cpu_rd_i,
    input  wire        cpu_wr_i,
    input  wire        cpu_flush_i,
    input  wire        cpu_invalidate_i,
    input  wire        cpu_writeback_i,
    input  wire        cpu_clean_all_i,
    output wire        cpu_clean_done_o,
    input  wire        cpu_mem_busy_i,   // MEM.v: a memory instruction is in flight

    // NPU side
    input  wire        npu_req_i,
    input  wire        npu_op_i,
    input  wire [31:0] npu_lo_i,
    input  wire [31:0] npu_hi_i,
    output reg         npu_ack_o,
    output reg         npu_err_o,

    // dcache_pro side
    output wire [31:0] dc_addr_o,
    output wire [31:0] dc_data_o,
    output wire [ 3:0] dc_mask_o,
    output wire        dc_rd_o,
    output wire        dc_wr_o,
    output wire        dc_flush_o,
    output wire        dc_invalidate_o,
    output wire        dc_writeback_o,
    output wire        dc_clean_all_o,
    output wire        dc_range_flush_o,
    output wire [26:0] dc_range_lo_o,
    output wire [26:0] dc_range_hi_o,
    input  wire        dc_rdy_i,
    input  wire        dc_vld_i,
    input  wire        dc_clean_done_i,
    input  wire        dc_walk_error_i
);
    reg npu_active, npu_op;
    reg [26:0] npu_lo, npu_hi;
    reg cpu_busy;            // A CPU request reached the cache, no response yet.
    reg cbo_seen;            // The CBO level now held was already accepted.
    reg replay_valid, replay_issued;
    // Copy of replay_valid that only selects dc_addr_o: the address feeds the
    // cache's tag lookup and hit compare, so its select gets a register of its
    // own instead of a branch of replay_valid's 70-load net (timing). Same
    // next-state logic; dont_touch keeps synthesis from merging the two.
    (* dont_touch = "true" *) reg replay_addr;
    reg [31:0] r_addr, r_data;
    reg [3:0] r_mask;
    reg r_rd, r_wr, r_flush, r_invalidate, r_writeback;

    wire cbo_new = (cpu_flush_i | cpu_invalidate_i | cpu_writeback_i) & ~cbo_seen;
    wire cpu_pulse = cpu_rd_i | cpu_wr_i | cbo_new;
    wire npu_start = npu_req_i && !npu_active && !npu_ack_o && !cpu_busy &&
                     !cpu_mem_busy_i && !cpu_clean_all_i && !replay_valid && dc_rdy_i;
    wire pass = !npu_active && !npu_start && !replay_valid;
    wire replay_fire = replay_valid && !replay_issued && !npu_active && !npu_start &&
                       !cpu_busy && dc_rdy_i;

    assign dc_addr_o = replay_addr ? r_addr : cpu_addr_i;
    assign dc_data_o = replay_valid ? r_data : cpu_data_i;
    assign dc_mask_o = replay_valid ? r_mask : cpu_mask_i;
    assign dc_rd_o         = pass ? cpu_rd_i         : replay_fire & r_rd;
    assign dc_wr_o         = pass ? cpu_wr_i         : replay_fire & r_wr;
    assign dc_flush_o      = pass ? cbo_new & cpu_flush_i      : replay_fire & r_flush;
    assign dc_invalidate_o = pass ? cbo_new & cpu_invalidate_i : replay_fire & r_invalidate;
    assign dc_writeback_o  = pass ? cbo_new & cpu_writeback_i  : replay_fire & r_writeback;
    assign dc_clean_all_o  = npu_active ? !npu_op : cpu_clean_all_i;
    assign dc_range_flush_o = npu_active && npu_op;
    assign dc_range_lo_o = npu_lo;
    assign dc_range_hi_o = npu_hi;
    assign cpu_clean_done_o = dc_clean_done_i && !npu_active;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            npu_active <= 1'b0;
            npu_op <= 1'b0;
            npu_lo <= 27'd0;
            npu_hi <= 27'd0;
            npu_ack_o <= 1'b0;
            npu_err_o <= 1'b0;
            cpu_busy <= 1'b0;
            cbo_seen <= 1'b0;
            replay_valid <= 1'b0;
            replay_addr <= 1'b0;
            replay_issued <= 1'b0;
            r_addr <= 32'd0;
            r_data <= 32'd0;
            r_mask <= 4'd0;
            {r_rd, r_wr, r_flush, r_invalidate, r_writeback} <= 5'd0;
        end else begin
            npu_ack_o <= 1'b0;
            npu_err_o <= 1'b0;
            if (npu_start) begin
                npu_active <= 1'b1;
                npu_op <= npu_op_i;
                npu_lo <= npu_lo_i[31:5];
                npu_hi <= npu_hi_i[31:5];
            end
            if (npu_active && dc_clean_done_i) begin
                npu_active <= 1'b0;
                npu_ack_o <= 1'b1;
                npu_err_o <= dc_walk_error_i;
            end

            if (!(cpu_flush_i | cpu_invalidate_i | cpu_writeback_i)) cbo_seen <= 1'b0;
            else if (cbo_new) cbo_seen <= 1'b1;

            if (cpu_pulse && !pass) begin
                replay_valid <= 1'b1;
                replay_addr <= 1'b1;
                replay_issued <= 1'b0;
                r_addr <= cpu_addr_i;
                r_data <= cpu_data_i;
                r_mask <= cpu_mask_i;
                {r_rd, r_wr, r_flush, r_invalidate, r_writeback} <=
                    {cpu_rd_i, cpu_wr_i, cpu_flush_i, cpu_invalidate_i, cpu_writeback_i};
            end
            if (replay_fire) replay_issued <= 1'b1;
            if (replay_valid && replay_issued && dc_vld_i) begin
                replay_valid <= 1'b0;
                replay_addr <= 1'b0;
            end

            if ((pass && cpu_pulse) || replay_fire) cpu_busy <= 1'b1;
            else if (dc_vld_i) cpu_busy <= 1'b0;
        end
    end
endmodule
