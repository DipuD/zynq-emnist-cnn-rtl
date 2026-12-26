`timescale 1ns / 1ps
// Routes the single DMA stream to one of N layer slots (chosen by `sel`) and merges the slot
// outputs back into the single DMA return stream.  Also counts PL cycles per transfer.
// `sel` picks the slot that receives the input stream, `sel_o` the slot whose output goes to the DMA
// (normally equal; in CHAIN mode, see pl_layers.v, sel = first layer and sel_o = last layer).
module layer_router #(parameter N = 6) (
    input  wire               clk,
    input  wire               rstn,
    input  wire [7:0]         sel,
    input  wire [7:0]         sel_o,
    // from DMA MM2S
    input  wire [7:0]         s_tdata,
    input  wire               s_tvalid,
    output wire               s_tready,
    input  wire               s_tlast,
    // to slots
    output wire [N*8-1:0]     m_tdata,
    output wire [N-1:0]       m_tvalid,
    input  wire [N-1:0]       m_tready,
    output wire [N-1:0]       m_tlast,
    // from slots
    input  wire [N*8-1:0]     r_tdata,
    input  wire [N-1:0]       r_tvalid,
    output wire [N-1:0]       r_tready,
    input  wire [N-1:0]       r_tlast,
    // to DMA S2MM
    output wire [7:0]         o_tdata,
    output wire               o_tvalid,
    input  wire               o_tready,
    output wire               o_tlast,
    // cycles from first input beat to last output beat of the last transfer
    output reg  [31:0]        cycles
);
    wire [N-1:0] hit;
    wire [N-1:0] hit_o;
    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : g
            assign hit[i]            = (sel == i);
            assign hit_o[i]          = (sel_o == i);
            assign m_tdata[i*8 +: 8] = s_tdata;
            assign m_tvalid[i]       = s_tvalid & hit[i];
            assign m_tlast[i]        = s_tlast;
            assign r_tready[i]       = o_tready & hit_o[i];
        end
    endgenerate

    assign s_tready = |(m_tready & hit);
    assign o_tvalid = |(r_tvalid & hit_o);
    assign o_tlast  = |(r_tlast  & hit_o);

    reg [7:0] od;
    integer k;
    always @* begin
        od = 8'd0;
        for (k = 0; k < N; k = k + 1)
            if (hit_o[k]) od = r_tdata[k*8 +: 8];
    end
    assign o_tdata = od;

    // cycle counter for benchmarking the PL part
    reg running;
    wire in_beat  = s_tvalid & s_tready;
    wire out_last = o_tvalid & o_tready & o_tlast;
    always @(posedge clk) begin
        if (!rstn) begin
            running <= 1'b0;
            cycles  <= 32'd0;
        end else begin
            if (!running && in_beat) begin
                running <= 1'b1;
                cycles  <= 32'd1;
            end else if (running) begin
                cycles <= cycles + 32'd1;
                if (out_last) running <= 1'b0;
            end
        end
    end
endmodule
