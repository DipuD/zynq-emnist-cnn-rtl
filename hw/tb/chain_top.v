`timescale 1ns / 1ps
// wrapper that gives pl_layers (sel = 6, chain mode) the port list of a layer slot, so that tb_multi.sv can test it
module chain_top (
    input  wire clk, input wire rstn,
    input  wire [7:0] s_tdata, input wire s_tvalid, output wire s_tready, input wire s_tlast,
    output wire [7:0] m_tdata, output wire m_tvalid, input wire m_tready, output wire m_tlast
);
    wire [31:0] cycles;
    pl_layers u (.clk(clk), .rstn(rstn), .sel(8'd6),
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready), .s_axis_tlast(s_tlast),
        .m_axis_tdata(m_tdata), .m_axis_tvalid(m_tvalid), .m_axis_tready(m_tready), .m_axis_tlast(m_tlast), .cycles(cycles));
endmodule
