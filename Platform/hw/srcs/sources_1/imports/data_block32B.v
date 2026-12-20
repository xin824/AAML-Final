`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:57:22 PM
// Design Name: 
// Module Name: data_block32B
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


module data_block32B #(
    parameter IDX_W = 9
)(
    input clk,
    input cpu_wr,      // CPU write decided early (RECOMP)
    input st_pre,      // store hit in IDLE: writes this way if st_hit
    input st_hit,      // this way's tag compare, the latest input
    input mem_wr,
    input [3:0]mask,
    input [IDX_W-1:0]index,
    input [2:0]word_offset, 
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
    output [31:0]cpu_data_o,
    output [255:0]mem_data_o
    );
    
    // parameter definition //
    wire [7:0] word_ena = (1 << word_offset);
    wire [31:0] word_o [0:7];
    reg  [3:0] wea [0:7];
    reg  [3:0] we_st [0:7];
    reg  [3:0] we_ot [0:7];
    reg [31:0] data_i[0:7];
    
    // write policy //
    // A CPU write is cpu_wr | (st_pre & st_hit). The store-hit part keeps
    // st_hit, the tag compare, as the last input of each write enable: at
    // 80 MHz the compare went through three LUT levels before the BRAM.
    // The data input does not depend on the write enable (a byte is only
    // used where its enable is set), and mem_wr (RMEND) never coincides
    // with a CPU write (IDLE or RECOMP).
    integer i;
    always@(*)begin
        for(i = 0; i < 8 ; i = i + 1)begin
            we_st[i] = (st_pre & word_ena[i]) ? mask : 4'b0000;
            if(cpu_wr)
                we_ot[i] = word_ena[i] ? mask : 4'b0000;
            else if(mem_wr)
                we_ot[i] = 4'hf;
            else
                we_ot[i] = 4'b0000;
            wea[i] = (st_hit ? we_st[i] : 4'b0000) | we_ot[i];
            data_i[i] = mem_wr ? mem_data_i[i*32 + 31 -: 32] : cpu_data_i;
        end 
    end    

    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            SDPBRAMD #(
                .ADDR_WIDTH(IDX_W)
            ) b (
                .clk(clk), 
                .we(wea[j]), 
                .waddr(index), 
                .din(data_i[j]), 
                .raddr(index), 
                .dout(word_o[j])
            );
        end
    endgenerate
    
    // read policy //
    assign cpu_data_o = word_o[word_offset];
    assign mem_data_o = {word_o[7],word_o[6],word_o[5],word_o[4],word_o[3],word_o[2],word_o[1],word_o[0]};
    
    
endmodule