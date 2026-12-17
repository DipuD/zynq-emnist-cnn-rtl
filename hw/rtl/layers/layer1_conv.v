`timescale 1ns / 1ps
// ============================================================================
// PL slot 1:  Conv 1   : CONV_2D 3x3 s2 SAME,  in [28,28,1]  -> out [14,14,16]   (L1_*.hex)
//
// STREAM CONTRACT (same for every slot, see docs/RTL_GUIDE.md):
//   * 8-bit AXI-Stream, one tensor element (int8, raw TFLite value) per beat, NHWC order
//   * input  tensor: 784 bytes, tlast on the last byte
//   * output tensor: 3136 bytes, tlast on the last byte  (the DMA stops on tlast)
//   * weights / bias / multipliers live inside this module (hex files in hw/mem, e.g. L1_weights.hex)
//   * expected results: hw/mem/L1_out_imgK.hex for input hw/mem/L1_in_imgK.hex (K = 0..7)
//
// STATUS: STUB (loopback).  It just registers the stream, so output == input.
// To implement the layer: replace everything between the two marker lines below.
// Keep the module name and the port list unchanged.
// ============================================================================
module layer1_conv (
    input  wire       clk,
    input  wire       rstn,          // active low
    input  wire [7:0] s_tdata,
    input  wire       s_tvalid,
    output wire       s_tready,
    input  wire       s_tlast,
    output wire [7:0] m_tdata,
    output wire       m_tvalid,
    input  wire       m_tready,
    output wire       m_tlast
);
    // ----------------- REPLACE FROM HERE (stub: 1-stage registered loopback) -----------------
    reg       v;
    reg [7:0] d;
    reg       l;
    assign s_tready = ~v | m_tready;
    always @(posedge clk) begin
        if (!rstn) v <= 1'b0;
        else if (s_tready) begin
            v <= s_tvalid;
            d <= s_tdata;
            l <= s_tlast;
        end
    end
    assign m_tdata  = d;
    assign m_tvalid = v;
    assign m_tlast  = l;
    // ----------------- REPLACE UNTIL HERE ----------------------------------------------------
endmodule
