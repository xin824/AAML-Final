`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:55:42 PM
// Design Name: 
// Module Name: way_32Bx512
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////



// D-cache way: 2^IDX_W sets of 32-byte lines (the name is from the original
// 512-set geometry; dcache_pro.v sets the size).
module way_32Bx512 #(
    parameter IDX_W = 9,
    parameter TAG_W = 18
)(
    input clk,
    input cpu_wr,
    input st_pre,
    input st_hit,
    input mem_wr,
	input wr_vld,
	input wr_dty,
    input [3:0]mask, //
    input [TAG_W-1:0]tag_i,
    input [IDX_W-1:0]index,
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
	input vld_i,
	input dty_i,
    
    output [31:0]cpu_data_o,
    output [255:0]mem_data_o,
    output vld_o,
    output dty_o,
    output [TAG_W-1:0]tag_o
);
    // parameter definition //
    // wire write = cpu_wr | mem_wr;
    
    // instance struction //
    DistributedRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(IDX_W)
    ) vld_arr (
        .a(index),
        .d(vld_i),
        .clk(clk),
        .we(wr_vld),
        .spo(vld_o)
    );
    
    DistributedRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(IDX_W)
    ) dty_arr (
        .a(index),
        .d(dty_i),
        .clk(clk),
        .we(wr_dty),
        .spo(dty_o)
    );
    
    tag_block18b #(.TAG_W(TAG_W), .IDX_W(IDX_W)) t_arr (.clk(clk), .write(mem_wr), .index(index), .tag_i(tag_i), .tag_o(tag_o));
    data_block32B #(.IDX_W(IDX_W)) d_arr (.clk(clk), .cpu_wr(cpu_wr), .st_pre(st_pre), .st_hit(st_hit), .mem_wr(mem_wr), .mask(mask), .index(index), .word_offset(word_offset), .cpu_data_i(cpu_data_i), .mem_data_i(mem_data_i), .cpu_data_o(cpu_data_o), .mem_data_o(mem_data_o));
    
    // input logic //
    
    
    // output logic //
    
endmodule