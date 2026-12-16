`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:56:36 PM
// Design Name: 
// Module Name: tag_block18b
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


module tag_block18b #(
    parameter TAG_W = 18,
    parameter IDX_W = 9
)(
    input clk,
    input write,
    input [IDX_W-1:0]index,
    input [TAG_W-1:0]tag_i,
    output [TAG_W-1:0]tag_o
);
    
    DistributedRAM #(
        .DATA_WIDTH(TAG_W),
        .ADDR_WIDTH(IDX_W)
    ) tag_arr (
        .a(index),
        .d(tag_i),
        .clk(clk),
        .we(write),
        .spo(tag_o)
    );
    
endmodule
