`timescale 1ns / 1ps
// Top of all PL layer logic.  One AXI-Stream in (from DMA MM2S), one out (to DMA S2MM).
// `sel` (from AXI GPIO) chooses what processes the stream:
//   0 = layer1_conv  1 = layer2_dwconv  2 = layer3_conv  3 = layer4_dwconv  4 = layer5_conv  5 = layer6_meanfc
//   6 = CHAIN: the whole network inside the PL.  784 bytes (quantised image) in -> Conv1 -> DW2 -> Conv3 -> DW4 ->
//       Conv5 -> Mean+FC -> 36 bytes out.  The layers are connected directly with AXI-Stream (ready/valid), the
//       intermediate tensors never go back to DDR.  Every layer buffers exactly one image, so while layer N works on
//       image k, layer N-1 can already work on image k+1 (frame-level pipeline).
// Developers normally only edit the files in rtl/layers/.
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
    wire chain = (sel == 8'd6);

    // router side
    wire [N*8-1:0] to_slot_d;   wire [N-1:0] to_slot_v, to_slot_r, to_slot_l;
    wire [N*8-1:0] from_slot_d; wire [N-1:0] from_slot_v, from_slot_r, from_slot_l;
    // layer side: input of layer i (lin_*), output of layer i (lout_*)
    wire [N*8-1:0] lin_d,  lout_d;
    wire [N-1:0]   lin_v,  lout_v, lin_r, lout_r, lin_l, lout_l;

    layer_router #(.N(N)) u_router (
        .clk(clk), .rstn(rstn),
        .sel(chain ? 8'd0 : sel),            // input side: chain starts at layer 1
        .sel_o(chain ? 8'd5 : sel),          // output side: chain ends at layer 6
        .s_tdata(s_axis_tdata), .s_tvalid(s_axis_tvalid), .s_tready(s_axis_tready), .s_tlast(s_axis_tlast),
        .m_tdata(to_slot_d), .m_tvalid(to_slot_v), .m_tready(to_slot_r), .m_tlast(to_slot_l),
        .r_tdata(from_slot_d), .r_tvalid(from_slot_v), .r_tready(from_slot_r), .r_tlast(from_slot_l),
        .o_tdata(m_axis_tdata), .o_tvalid(m_axis_tvalid), .o_tready(m_axis_tready), .o_tlast(m_axis_tlast),
        .cycles(cycles)
    );

    // ---- the connections between router, layers and (in chain mode) neighbouring layers
    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : conn
            if (i == 0) begin : first
                assign lin_d[7:0] = to_slot_d[7:0];  assign lin_v[0] = to_slot_v[0];  assign lin_l[0] = to_slot_l[0];
            end else begin : next
                assign lin_d[i*8 +: 8] = chain ? lout_d[(i-1)*8 +: 8] : to_slot_d[i*8 +: 8];
                assign lin_v[i]        = chain ? lout_v[i-1]          : to_slot_v[i];
                assign lin_l[i]        = chain ? lout_l[i-1]          : to_slot_l[i];
            end
            assign to_slot_r[i] = lin_r[i];
            if (i == N - 1) begin : last
                assign lout_r[i] = from_slot_r[i];
            end else begin : mid
                assign lout_r[i] = chain ? lin_r[i+1] : from_slot_r[i];
            end
            assign from_slot_d[i*8 +: 8] = lout_d[i*8 +: 8];
            assign from_slot_v[i]        = lout_v[i];
            assign from_slot_l[i]        = lout_l[i];
        end
    endgenerate

    layer1_conv   u_l1 (.clk(clk), .rstn(rstn),
        .s_tdata(lin_d[0*8 +: 8]), .s_tvalid(lin_v[0]), .s_tready(lin_r[0]), .s_tlast(lin_l[0]),
        .m_tdata(lout_d[0*8 +: 8]), .m_tvalid(lout_v[0]), .m_tready(lout_r[0]), .m_tlast(lout_l[0]));
    layer2_dwconv u_l2 (.clk(clk), .rstn(rstn),
        .s_tdata(lin_d[1*8 +: 8]), .s_tvalid(lin_v[1]), .s_tready(lin_r[1]), .s_tlast(lin_l[1]),
        .m_tdata(lout_d[1*8 +: 8]), .m_tvalid(lout_v[1]), .m_tready(lout_r[1]), .m_tlast(lout_l[1]));
    layer3_conv   u_l3 (.clk(clk), .rstn(rstn),
        .s_tdata(lin_d[2*8 +: 8]), .s_tvalid(lin_v[2]), .s_tready(lin_r[2]), .s_tlast(lin_l[2]),
        .m_tdata(lout_d[2*8 +: 8]), .m_tvalid(lout_v[2]), .m_tready(lout_r[2]), .m_tlast(lout_l[2]));
    layer4_dwconv u_l4 (.clk(clk), .rstn(rstn),
        .s_tdata(lin_d[3*8 +: 8]), .s_tvalid(lin_v[3]), .s_tready(lin_r[3]), .s_tlast(lin_l[3]),
        .m_tdata(lout_d[3*8 +: 8]), .m_tvalid(lout_v[3]), .m_tready(lout_r[3]), .m_tlast(lout_l[3]));
    layer5_conv   u_l5 (.clk(clk), .rstn(rstn),
        .s_tdata(lin_d[4*8 +: 8]), .s_tvalid(lin_v[4]), .s_tready(lin_r[4]), .s_tlast(lin_l[4]),
        .m_tdata(lout_d[4*8 +: 8]), .m_tvalid(lout_v[4]), .m_tready(lout_r[4]), .m_tlast(lout_l[4]));
    layer6_meanfc u_l6 (.clk(clk), .rstn(rstn),
        .s_tdata(lin_d[5*8 +: 8]), .s_tvalid(lin_v[5]), .s_tready(lin_r[5]), .s_tlast(lin_l[5]),
        .m_tdata(lout_d[5*8 +: 8]), .m_tvalid(lout_v[5]), .m_tready(lout_r[5]), .m_tlast(lout_l[5]));
endmodule
