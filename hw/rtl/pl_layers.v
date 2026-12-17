`timescale 1ns / 1ps
// Top of all PL layer logic.  One AXI-Stream in (from DMA MM2S), one out (to DMA S2MM).
// `sel` (from AXI GPIO) chooses which layer slot processes the stream:
//   0 = layer1_conv  1 = layer2_dwconv  2 = layer3_conv  3 = layer4_dwconv  4 = layer5_conv  5 = layer6_meanfc
// Developers normally only edit the files in rtl/layers/.  Edit this file only to chain layers
// directly (layer3 -> layer4 -> ...) once the individual layers are verified.
module pl_layers (
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axis:m_axis, ASSOCIATED_RESET rstn, FREQ_HZ 100000000" *)
    input  wire        clk,
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        rstn,
    input  wire [7:0]  sel,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TDATA" *)  input  wire [7:0] s_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TVALID" *) input  wire       s_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TREADY" *) output wire       s_axis_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TLAST" *)  input  wire       s_axis_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TDATA" *)  output wire [7:0] m_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TVALID" *) output wire       m_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TREADY" *) input  wire       m_axis_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TLAST" *)  output wire       m_axis_tlast,
    output wire [31:0] cycles
);
    localparam N = 6;
    wire [N*8-1:0] to_slot_d,   from_slot_d;
    wire [N-1:0]   to_slot_v,   from_slot_v;
    wire [N-1:0]   to_slot_r,   from_slot_r;
    wire [N-1:0]   to_slot_l,   from_slot_l;

    layer_router #(.N(N)) u_router (
        .clk(clk), .rstn(rstn), .sel(sel),
        .s_tdata(s_axis_tdata), .s_tvalid(s_axis_tvalid), .s_tready(s_axis_tready), .s_tlast(s_axis_tlast),
        .m_tdata(to_slot_d), .m_tvalid(to_slot_v), .m_tready(to_slot_r), .m_tlast(to_slot_l),
        .r_tdata(from_slot_d), .r_tvalid(from_slot_v), .r_tready(from_slot_r), .r_tlast(from_slot_l),
        .o_tdata(m_axis_tdata), .o_tvalid(m_axis_tvalid), .o_tready(m_axis_tready), .o_tlast(m_axis_tlast),
        .cycles(cycles)
    );

    layer1_conv   u_l1 (.clk(clk), .rstn(rstn),
        .s_tdata(to_slot_d[0*8 +: 8]), .s_tvalid(to_slot_v[0]), .s_tready(to_slot_r[0]), .s_tlast(to_slot_l[0]),
        .m_tdata(from_slot_d[0*8 +: 8]), .m_tvalid(from_slot_v[0]), .m_tready(from_slot_r[0]), .m_tlast(from_slot_l[0]));
    layer2_dwconv u_l2 (.clk(clk), .rstn(rstn),
        .s_tdata(to_slot_d[1*8 +: 8]), .s_tvalid(to_slot_v[1]), .s_tready(to_slot_r[1]), .s_tlast(to_slot_l[1]),
        .m_tdata(from_slot_d[1*8 +: 8]), .m_tvalid(from_slot_v[1]), .m_tready(from_slot_r[1]), .m_tlast(from_slot_l[1]));
    layer3_conv   u_l3 (.clk(clk), .rstn(rstn),
        .s_tdata(to_slot_d[2*8 +: 8]), .s_tvalid(to_slot_v[2]), .s_tready(to_slot_r[2]), .s_tlast(to_slot_l[2]),
        .m_tdata(from_slot_d[2*8 +: 8]), .m_tvalid(from_slot_v[2]), .m_tready(from_slot_r[2]), .m_tlast(from_slot_l[2]));
    layer4_dwconv u_l4 (.clk(clk), .rstn(rstn),
        .s_tdata(to_slot_d[3*8 +: 8]), .s_tvalid(to_slot_v[3]), .s_tready(to_slot_r[3]), .s_tlast(to_slot_l[3]),
        .m_tdata(from_slot_d[3*8 +: 8]), .m_tvalid(from_slot_v[3]), .m_tready(from_slot_r[3]), .m_tlast(from_slot_l[3]));
    layer5_conv   u_l5 (.clk(clk), .rstn(rstn),
        .s_tdata(to_slot_d[4*8 +: 8]), .s_tvalid(to_slot_v[4]), .s_tready(to_slot_r[4]), .s_tlast(to_slot_l[4]),
        .m_tdata(from_slot_d[4*8 +: 8]), .m_tvalid(from_slot_v[4]), .m_tready(from_slot_r[4]), .m_tlast(from_slot_l[4]));
    layer6_meanfc u_l6 (.clk(clk), .rstn(rstn),
        .s_tdata(to_slot_d[5*8 +: 8]), .s_tvalid(to_slot_v[5]), .s_tready(to_slot_r[5]), .s_tlast(to_slot_l[5]),
        .m_tdata(from_slot_d[5*8 +: 8]), .m_tvalid(from_slot_v[5]), .m_tready(from_slot_r[5]), .m_tlast(from_slot_l[5]));
endmodule
