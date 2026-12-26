`timescale 1ns / 1ps
// ============================================================================
// PL slot 5:  Conv 5 : CONV_2D 1x1 s1,  in [7,7,32] -> out [7,7,64]   (L5_*.hex)
//
// STREAM CONTRACT (same for every slot, see docs/RTL_GUIDE.md):
//   * 8-bit AXI-Stream, one tensor element (int8, raw TFLite value) per beat, NHWC order
//   * input  tensor: 1568 bytes, output tensor: 3136 bytes (tlast on the last byte)
//   * expected results: hw/mem/L5_out_imgK.hex for input hw/mem/L5_in_imgK.hex (K = 0..7)
//
// STATUS: REAL IMPLEMENTATION (raw direct convolution, no algorithmic tricks on purpose)
//
// ARCHITECTURE: same engine as layer3_conv.v, only simpler (1x1 kernel -> the window is ONE pixel = 32 bytes)
//   input bytes --> [32-byte pixel assembler] --> img RAM (49 words x 256 bit)
//   prefetch     : the next pixel word is copied into 'Wn' (x+128 = sign bit flipped) while the current one is used
//   issue engine : holds the current pixel in 'W' and steps oc = 0..63. Every clock the 32 weights of channel oc
//                  meet the 32 pixel bytes in 32 multipliers (int8 x uint8), 5 pipelined adder levels, + bias,
//                  requantise (same pipeline as layer 3), + output offset (-128), clamp
//   output FIFO  : 64 entries with credit flow control
//   Throughput: 64 clocks per pixel = 3136 clocks per image = 1 byte/clock of the output stream (stream limited).
//   DSPs      : 32 (conv MACs) + 2 (requantisation multiply 25x31 bit as two 25x17 multiplies) = 34
//
// FILES: layer5_conv.v (this) + layer5_rom.v (GENERATED: python model/make_wrows.py 5)
// LIMITS (checked by make_wrows.py): |bias| < 2^22, shifts in [-24,0]
// ============================================================================
module layer5_conv (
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
    localparam NPIX  = 49;              // 7 x 7
    localparam CIN   = 32;
    localparam COUT  = 64;
    localparam DEPTH = 64;              // output FIFO depth = max items in flight
    localparam signed [8:0] OUT_OFF = -9'sd128;

    // ---------------------------------------------------------------- parameter ROM (generated constants)
    wire [255:0] wrow_w;               // weights of channel oc_nxt
    wire [31:0]  bias_w;
    wire [31:0]  mult_w;
    wire [7:0]   shift_w;
    wire [5:0]   oc_nxt, ba_w, ma_w;
    l5_rom rom (.wa(oc_nxt), .w(wrow_w), .ba(ba_w), .bias(bias_w), .ma(ma_w), .mult(mult_w), .shift(shift_w));

    // ---------------------------------------------------------------- input side: 32 bytes -> one pixel word
    (* ram_style = "distributed" *) reg [255:0] img [0:63];
    reg [255:0] sh;
    reg [4:0]   ic;
    reg [6:0]   wp;                    // pixels written (0..49)
    reg         in_full;
    reg         img_done;
    assign s_tready = ~in_full;
    wire in_fire = s_tvalid & ~in_full;

    always @(posedge clk) begin
        if (!rstn || img_done) begin
            ic <= 5'd0; wp <= 7'd0; in_full <= 1'b0;
        end else if (in_fire) begin
            sh <= {s_tdata, sh[255:8]};
            ic <= ic + 5'd1;
            if (ic == 5'd31) begin
                img[wp[5:0]] <= {s_tdata, sh[255:8]};
                wp <= wp + 7'd1;
                if (wp == NPIX - 1) in_full <= 1'b1;
            end
        end
    end

    // ---------------------------------------------------------------- prefetch of the next pixel
    reg [5:0]   fp;                    // pixel to fetch next
    reg [255:0] Wn;
    reg         wn_valid, wn_last;
    wire        load_w;
    wire [255:0] rd_x = img[fp] ^ {32{8'h80}};      // stored raw int8, the MAC wants x+128

    always @(posedge clk) begin
        if (!rstn) begin
            fp <= 6'd0; wn_valid <= 1'b0; wn_last <= 1'b0; img_done <= 1'b0;
        end else begin
            img_done <= 1'b0;
            if (load_w) wn_valid <= 1'b0;
            if ((!wn_valid || load_w) && (wp > {1'b0, fp}) && !img_done) begin
                Wn <= rd_x; wn_valid <= 1'b1; wn_last <= (fp == NPIX - 1);
                if (fp == NPIX - 1) begin fp <= 6'd0; img_done <= 1'b1; end
                else fp <= fp + 6'd1;
            end
        end
    end

    // ---------------------------------------------------------------- issue engine: oc = 0..63 for the current pixel
    reg  [255:0] W;
    reg  [255:0] wreg;
    reg          w_valid, w_last;
    reg  [5:0]   oc;
    reg  [6:0]   occ;
    wire         pop;

    wire can_issue = w_valid && (occ < DEPTH);
    wire at_last   = (oc == 6'd63);
    assign load_w  = wn_valid && (!w_valid || (can_issue && at_last));
    assign oc_nxt  = (can_issue && !at_last) ? (oc + 6'd1) : ((can_issue || !w_valid) ? 6'd0 : oc);

    always @(posedge clk) begin
        wreg <= wrow_w;
        if (!rstn) begin
            w_valid <= 1'b0; w_last <= 1'b0; oc <= 6'd0; occ <= 7'd0;
        end else begin
            oc  <= oc_nxt;
            occ <= occ + {6'd0, can_issue} - {6'd0, pop};
            if (load_w) begin W <= Wn; w_last <= wn_last; w_valid <= 1'b1; end
            else if (can_issue && at_last) w_valid <= 1'b0;
        end
    end

    // ---------------------------------------------------------------- tag pipeline {valid, last, oc[5:0]}
    reg [7:0] tg [1:13];
    integer ti;
    always @(posedge clk) begin
        if (!rstn) begin
            for (ti = 1; ti <= 13; ti = ti + 1) tg[ti] <= 8'd0;
        end else begin
            tg[1] <= {can_issue, (can_issue && at_last && w_last), oc};
            for (ti = 2; ti <= 13; ti = ti + 1) tg[ti] <= tg[ti-1];
        end
    end

    // ---------------------------------------------------------------- stage 1: 32 multipliers (int8 x uint8 -> int16)
    wire [32*16-1:0] pflat;
    genvar k;
    generate for (k = 0; k < 32; k = k + 1) begin : mul
        (* use_dsp = "yes" *) reg signed [15:0] p;
        wire signed [16:0] pr = $signed({1'b0, W[k*8 +: 8]}) * $signed(wreg[k*8 +: 8]);
        always @(posedge clk) p <= pr[15:0];
        assign pflat[k*16 +: 16] = p;
    end endgenerate

    // ---------------------------------------------------------------- stages 2..6: pipelined adder tree 32 -> 1
    wire [16*17-1:0] l1;  wire [8*18-1:0] l2;  wire [4*19-1:0] l3;  wire [2*20-1:0] l4;  wire [1*21-1:0] l5;
    l5_addlvl #(32, 16) a1 (clk, pflat, l1);
    l5_addlvl #(16, 17) a2 (clk, l1,    l2);
    l5_addlvl #(8,  18) a3 (clk, l2,    l3);
    l5_addlvl #(4,  19) a4 (clk, l3,    l4);
    l5_addlvl #(2,  20) a5 (clk, l4,    l5);

    // ---------------------------------------------------------------- stage 7: + bias
    reg signed [24:0] acc;
    assign ba_w = tg[6][5:0];
    always @(posedge clk) acc <= {{4{l5[20]}}, l5} + bias_w[24:0];

    // ---------------------------------------------------------------- stage 8: operands of the requantisation multiply
    reg signed [24:0] a_r;
    reg signed [16:0] mlo_r, mhi_r;
    reg [4:0]         e_r;
    assign ma_w = tg[7][5:0];
    always @(posedge clk) begin
        a_r   <= acc;
        mlo_r <= {1'b0, mult_w[15:0]};
        mhi_r <= {2'b00, mult_w[30:16]};
        e_r   <= 5'd0 - shift_w[4:0];
    end

    // ---------------------------------------------------------------- stage 9: acc * mult as two 25x17 DSP multiplies
    (* use_dsp = "yes" *) reg signed [41:0] plo;
    (* use_dsp = "yes" *) reg signed [41:0] phi;
    reg [4:0] e12;
    always @(posedge clk) begin
        plo <= a_r * mlo_r;
        phi <= a_r * mhi_r;
        e12 <= e_r;
    end

    // ---------------------------------------------------------------- stage 10: (acc*mult + 2^30) >>> 31
    reg signed [25:0] x13;
    reg [4:0]         e13;
    wire signed [57:0] nsum = {phi, 16'd0} + {{16{plo[41]}}, plo} + 58'h000_0000_4000_0000;
    always @(posedge clk) begin
        x13 <= nsum[56:31];
        e13 <= e12;
    end

    // ---------------------------------------------------------------- stages 11/12: RoundingDivideByPOT(x, e)
    wire [25:0] mask = (26'd1 << e13) - 26'd1;
    reg signed [25:0] q14;
    reg [25:0]        rem14, thr14;
    reg signed [25:0] r15;
    always @(posedge clk) begin
        q14   <= x13 >>> e13;
        rem14 <= x13[25:0] & mask;
        thr14 <= (mask >> 1) + {25'd0, x13[25]};
        r15   <= q14 + ((rem14 > thr14) ? 26'sd1 : 26'sd0);
    end

    // ---------------------------------------------------------------- stage 13: + output offset, clamp to int8
    wire signed [26:0] yv = {r15[25], r15} + {{18{OUT_OFF[8]}}, OUT_OFF};
    reg  [7:0] y16;
    always @(posedge clk) y16 <= (yv > 27'sd127) ? 8'h7F : (yv < -27'sd128) ? 8'h80 : yv[7:0];

    // ---------------------------------------------------------------- output FIFO + output register
    (* ram_style = "distributed" *) reg [8:0] fifo [0:DEPTH-1];
    reg [5:0] fwp, frp;
    reg [6:0] fcnt;
    reg [7:0] md;
    reg       ml, mv;
    wire push     = tg[13][7];
    wire out_free = !mv || m_tready;
    assign pop    = out_free && (fcnt != 7'd0);

    always @(posedge clk) begin
        if (push) fifo[fwp] <= {tg[13][6], y16};
        if (!rstn) begin
            fwp <= 6'd0; frp <= 6'd0; fcnt <= 7'd0; mv <= 1'b0;
        end else begin
            if (push) fwp <= fwp + 6'd1;
            if (pop)  frp <= frp + 6'd1;
            fcnt <= fcnt + {6'd0, push} - {6'd0, pop};
            if (out_free) mv <= pop;
        end
        if (pop) begin md <= fifo[frp][7:0]; ml <= fifo[frp][8]; end
    end

    assign m_tdata  = md;
    assign m_tvalid = mv;
    assign m_tlast  = ml;
endmodule

// one level of the pipelined adder tree: N_IN signed W_IN-bit values -> ceil(N_IN/2) values of W_IN+1 bit
module l5_addlvl #(parameter N_IN = 32, parameter W_IN = 16) (
    input  wire                                clk,
    input  wire [N_IN*W_IN-1:0]                din,
    output reg  [((N_IN+1)/2)*(W_IN+1)-1:0]    dout
);
    localparam N_OUT = (N_IN + 1) / 2;
    localparam W_OUT = W_IN + 1;
    genvar i;
    generate for (i = 0; i < N_OUT; i = i + 1) begin : g
        wire [W_IN-1:0] a = din[(2*i)*W_IN +: W_IN];
        if (2*i + 1 < N_IN) begin : pair
            wire [W_IN-1:0] b = din[(2*i+1)*W_IN +: W_IN];
            always @(posedge clk) dout[i*W_OUT +: W_OUT] <= {a[W_IN-1], a} + {b[W_IN-1], b};
        end else begin : single
            always @(posedge clk) dout[i*W_OUT +: W_OUT] <= {a[W_IN-1], a};
        end
    end endgenerate
endmodule
