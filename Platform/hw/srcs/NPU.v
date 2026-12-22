`timescale 1ns / 1ps

module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output wire [31:0] NPU_out,
    input             NPU_start,
    output wire        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    //output  [3:0] M_AXI_AWID,
    output wire [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output wire M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output wire [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output wire M_AXI_WLAST,
    output wire M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
    output wire [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output wire M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY,

    // CPU D-cache coherence (separate from AXI). The NPU holds coh_req_o and
    // its operands until the D-cache pulses coh_ack_i (coh_err_i with it).
    // coh_op_o 0: write back every dirty line.
    // coh_op_o 1: write back and invalidate every line holding a byte of
    //             [coh_lo_o, coh_hi_o].
    output wire        coh_req_o,
    output wire        coh_op_o,
    output wire [31:0] coh_lo_o,
    output wire [31:0] coh_hi_o,
    input              coh_ack_i,
    input              coh_err_i
);
    // Existing 32-bit AXI interface: aligned 4-byte INCR bursts that never
    // cross 4 KiB (reads <= 64 beats, writes <= 5); partial words use WSTRB.
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    npu_dispatch dispatch (
        .clk(clk), .rst_n(rst_n), .rs1(rs1_i), .rs2(rs2_i),
        .funct3(funct3_i), .funct7(funct7_i), .cmd_valid(NPU_start),
        .cmd_response(NPU_out), .cmd_done(NPU_done),
        .araddr(M_AXI_ARADDR), .arlen(M_AXI_ARLEN), .arvalid(M_AXI_ARVALID), .arready(M_AXI_ARREADY),
        .rdata(M_AXI_RDATA), .rresp(M_AXI_RRESP), .rvalid(M_AXI_RVALID),
        .rlast(M_AXI_RLAST), .rready(M_AXI_RREADY),
        .awaddr(M_AXI_AWADDR), .awlen(M_AXI_AWLEN), .awvalid(M_AXI_AWVALID), .awready(M_AXI_AWREADY),
        .wdata(M_AXI_WDATA), .wstrb(M_AXI_WSTRB), .wvalid(M_AXI_WVALID), .wlast(M_AXI_WLAST),
        .wready(M_AXI_WREADY), .bresp(M_AXI_BRESP), .bvalid(M_AXI_BVALID),
        .bready(M_AXI_BREADY),
        .coh_req(coh_req_o), .coh_op(coh_op_o), .coh_lo(coh_lo_o), .coh_hi(coh_hi_o),
        .coh_ack(coh_ack_i), .coh_err(coh_err_i)
    );
endmodule
