`timescale 1ns / 1ps

// Test top: the CPU-side coherence path exactly as Backend_top.v wires it,
// dcache_npu_arb in front of dcache_pro, with the D-cache memory bus exposed.
module dcache_coh_top (
    input  wire         clk, rst_n,
    input  wire [31:0]  cpu_addr, cpu_wdata,
    input  wire [3:0]   cpu_mask,
    input  wire         cpu_rd, cpu_wr, cpu_flush, cpu_invalidate, cpu_writeback,
    input  wire         cpu_clean_all,
    output wire         cpu_clean_done,
    input  wire         cpu_mem_busy,
    output wire [31:0]  cpu_rdata,
    output wire         cpu_vld,
    output wire         cpu_hit,

    input  wire         npu_req, npu_op,
    input  wire [31:0]  npu_lo, npu_hi,
    output wire         npu_ack, npu_err,

    output wire [31:0]  mem_addr,
    input  wire         rm_rdy, rm_success, rm_complete,
    input  wire [255:0] rm_data,
    output wire         rm_vld,
    input  wire         wm_rdy, wm_success, wm_complete,
    output wire [255:0] wm_data,
    output wire         wm_vld
);
    wire [31:0] dc_addr, dc_data;
    wire [3:0] dc_mask;
    wire dc_rd, dc_wr, dc_flush, dc_invalidate, dc_writeback, dc_clean_all;
    wire dc_range_flush, dc_rdy, dc_clean_done, dc_walk_error;
    wire [26:0] dc_range_lo, dc_range_hi;

    dcache_npu_arb arb (
        .clk(clk), .rst_n(rst_n),
        .cpu_addr_i(cpu_addr), .cpu_data_i(cpu_wdata), .cpu_mask_i(cpu_mask),
        .cpu_rd_i(cpu_rd), .cpu_wr_i(cpu_wr), .cpu_flush_i(cpu_flush),
        .cpu_invalidate_i(cpu_invalidate), .cpu_writeback_i(cpu_writeback),
        .cpu_clean_all_i(cpu_clean_all), .cpu_clean_done_o(cpu_clean_done),
        .cpu_mem_busy_i(cpu_mem_busy),
        .npu_req_i(npu_req), .npu_op_i(npu_op), .npu_lo_i(npu_lo), .npu_hi_i(npu_hi),
        .npu_ack_o(npu_ack), .npu_err_o(npu_err),
        .dc_addr_o(dc_addr), .dc_data_o(dc_data), .dc_mask_o(dc_mask),
        .dc_rd_o(dc_rd), .dc_wr_o(dc_wr), .dc_flush_o(dc_flush),
        .dc_invalidate_o(dc_invalidate), .dc_writeback_o(dc_writeback),
        .dc_clean_all_o(dc_clean_all), .dc_range_flush_o(dc_range_flush),
        .dc_range_lo_o(dc_range_lo), .dc_range_hi_o(dc_range_hi),
        .dc_rdy_i(dc_rdy), .dc_vld_i(cpu_vld),
        .dc_clean_done_i(dc_clean_done), .dc_walk_error_i(dc_walk_error)
    );

    dcache_pro cache (
        .clk(clk), .rst_n(rst_n),
        .cpu_daddr_i(dc_addr), .cpu_data_i(dc_data), .mask_i(dc_mask),
        .cpu_req_wr(dc_wr), .cpu_req_rd(dc_rd), .cpu_data_o(cpu_rdata),
        .dcache_rdy_o(dc_rdy), .dcache_data_vld_o(cpu_vld), .d_exception(),
        .hit_o(cpu_hit),
        .cpu_data_w0_o(), .cpu_data_w1_o(), .way1_o(),
        .invalidate_i(dc_invalidate), .flush_i(dc_flush), .writeback_i(dc_writeback),
        .clean_all_i(dc_clean_all), .clean_done_o(dc_clean_done),
        .range_flush_i(dc_range_flush), .range_lo_i(dc_range_lo), .range_hi_i(dc_range_hi),
        .walk_error_o(dc_walk_error),
        .mem_addr(mem_addr),
        .rm_rdy(rm_rdy), .rm_data(rm_data), .rm_success(rm_success),
        .rm_complete(rm_complete), .rm_vld(rm_vld),
        .wm_rdy(wm_rdy), .wm_data(wm_data), .wm_vld(wm_vld),
        .wm_success(wm_success), .wm_complete(wm_complete)
    );
endmodule
