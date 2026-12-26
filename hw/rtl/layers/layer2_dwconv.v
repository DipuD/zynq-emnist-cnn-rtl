`timescale 1ns / 1ps
// ============================================================================
// PL slot 2:  Depthwise 2 : DEPTHWISE_CONV_2D 3x3 s1 SAME,  in [14,14,16] -> out [14,14,16]   (L2_*.hex)
//
// STREAM CONTRACT (same for every slot, see docs/RTL_GUIDE.md):
//   * 8-bit AXI-Stream, one tensor element (int8, raw TFLite value) per beat, NHWC order
//   * input  tensor: 3136 bytes, output tensor: 3136 bytes (tlast on the last byte)
//   * expected results: hw/mem/L2_out_imgK.hex for input hw/mem/L2_in_imgK.hex (K = 0..7)
//
// STATUS: REAL IMPLEMENTATION (raw direct depthwise convolution, no algorithmic tricks on purpose)
//
// ARCHITECTURE: same engine as layer3_conv.v, but every output channel only needs its OWN input channel
//   input bytes --> [16-byte pixel assembler] --> img RAM (196 words x 128 bit, one pixel per word)
//   fetch engine : builds the 3x3x16 window (9 pixel words) of the NEXT output pixel in 'Wn' (9 reads, 2 register stages)
//   issue engine : holds the window of the CURRENT pixel in 'W', steps oc = c = 0..15.
//                  Every clock: 9 bytes (channel c of the 9 window positions) x 9 weights of channel c in 9 multipliers
//                  (uint8 x+128 times int8), 4 adder levels, + bias, requantise (as in layer 3), + (-128), clamp
//   output FIFO  : 64 entries with credit flow control
//   Throughput: 16 clocks per pixel = 3136 clocks per image = 1 byte/clock (stream limited).  DSPs: 9 + 2 = 11.
//
// FILES: layer2_dwconv.v (this) + layer2_rom.v (GENERATED: python model/make_wrows.py 2)
// ============================================================================
module layer2_dwconv (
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
    localparam NPIX  = 196;             // 14 x 14
    localparam DEPTH = 64;
    localparam signed [8:0] OUT_OFF = -9'sd128;

    // ---------------------------------------------------------------- parameter ROM (generated constants)
    wire [71:0] wrow_w;                // the 9 weights of channel oc_nxt, byte k = ky*3+kx
    wire [31:0] bias_w, mult_w;
    wire [7:0]  shift_w;
    wire [3:0]  oc_nxt, ba_w, ma_w;
    l2_rom rom (.wa(oc_nxt), .w(wrow_w), .ba(ba_w), .bias(bias_w), .ma(ma_w), .mult(mult_w), .shift(shift_w));

    // ---------------------------------------------------------------- input side: bytes -> pixel words
    (* ram_style = "distributed" *) reg [127:0] img [0:255];
    reg [127:0] sh;
    reg [3:0]   ic;
    reg [7:0]   wp;                    // pixels written (0..196)
    reg         in_full;
    reg         img_done;
    assign s_tready = ~in_full;
    wire in_fire = s_tvalid & ~in_full;

    always @(posedge clk) begin
        if (!rstn || img_done) begin
            ic <= 4'd0; wp <= 8'd0; in_full <= 1'b0;
        end else if (in_fire) begin
            sh <= {s_tdata, sh[127:8]};
            ic <= ic + 4'd1;
            if (ic == 4'd15) begin
                img[wp] <= {s_tdata, sh[127:8]};
                wp <= wp + 8'd1;
                if (wp == NPIX - 1) in_full <= 1'b1;
            end
        end
    end

    // ---------------------------------------------------------------- fetch engine: window of the next pixel
    reg  [3:0]    fk;
    reg           fbusy, fissue;
    reg  [3:0]    fx, fy;
    reg  [7:0]    fbase;               // fy*14+fx
    reg  [1151:0] Wn;                  // 9 pixel words
    reg           wn_valid, wn_last;
    wire          load_w;

    wire [7:0] need    = fbase + ((fy != 4'd13) ? 8'd14 : 8'd0) + ((fx != 4'd13) ? 8'd1 : 8'd0);
    wire       data_ok = (wp > need);

    reg [1:0] ky, kx;
    always @* begin
        case (fk)
            4'd0: begin ky = 2'd0; kx = 2'd0; end
            4'd1: begin ky = 2'd0; kx = 2'd1; end
            4'd2: begin ky = 2'd0; kx = 2'd2; end
            4'd3: begin ky = 2'd1; kx = 2'd0; end
            4'd4: begin ky = 2'd1; kx = 2'd1; end
            4'd5: begin ky = 2'd1; kx = 2'd2; end
            4'd6: begin ky = 2'd2; kx = 2'd0; end
            4'd7: begin ky = 2'd2; kx = 2'd1; end
            default: begin ky = 2'd2; kx = 2'd2; end
        endcase
    end
    wire in_rng = ((ky != 2'd0) || (fy != 4'd0)) && ((ky != 2'd2) || (fy != 4'd13)) &&
                  ((kx != 2'd0) || (fx != 4'd0)) && ((kx != 2'd2) || (fx != 4'd13));
    wire [7:0] offs = ((ky == 2'd0) ? 8'hF2 : (ky == 2'd2) ? 8'd14 : 8'd0)     // -14 / +14
                    + ((kx == 2'd0) ? 8'hFF : (kx == 2'd2) ? 8'd1  : 8'd0);    // -1  / +1
    wire [7:0] ridx = fbase + offs;

    // two register stages between the address logic and Wn (timing)
    reg         v1, v2, flast;
    reg [7:0]   ridx_q;  reg inr_q;  reg [3:0] fk_q1, fk_q2;
    reg [127:0] rd_q;
    always @(posedge clk) begin
        ridx_q <= ridx;  inr_q <= in_rng;  fk_q1 <= fk;
        // stored raw int8; the MAC wants x+128 (unsigned) = flip the sign bit. Padding is 0 in this domain.
        rd_q   <= inr_q ? (img[ridx_q] ^ {16{8'h80}}) : 128'd0;
        fk_q2  <= fk_q1;
    end

    always @(posedge clk) begin
        if (!rstn) begin
            fbusy <= 1'b0; fissue <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; flast <= 1'b0; fk <= 4'd0;
            fx <= 4'd0; fy <= 4'd0; fbase <= 8'd0;
            wn_valid <= 1'b0; wn_last <= 1'b0; img_done <= 1'b0;
        end else begin
            img_done <= 1'b0;
            v1 <= fissue;
            v2 <= v1;
            if (load_w) wn_valid <= 1'b0;
            if (!fbusy) begin
                if (!wn_valid && data_ok) begin fbusy <= 1'b1; fissue <= 1'b1; fk <= 4'd0; end
            end else if (fissue) begin
                if (fk == 4'd8) begin
                    fissue <= 1'b0; flast <= (fbase == NPIX - 1);
                    if (fbase == NPIX - 1) begin
                        fbase <= 8'd0; fx <= 4'd0; fy <= 4'd0;
                    end else begin
                        fbase <= fbase + 8'd1;
                        if (fx == 4'd13) begin fx <= 4'd0; fy <= fy + 4'd1; end
                        else fx <= fx + 4'd1;
                    end
                end else fk <= fk + 4'd1;
            end
            if (v2) begin
                Wn[fk_q2*128 +: 128] <= rd_q;
                if (fk_q2 == 4'd8) begin
                    fbusy <= 1'b0; wn_valid <= 1'b1; wn_last <= flast;
                    if (flast) img_done <= 1'b1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- issue engine: c = 0..15 for the current pixel
    reg  [1151:0] W;
    reg  [71:0]   wreg, wreg2;
    reg  [71:0]   asel;                // the 9 activation bytes of channel oc
    reg           w_valid, w_last;
    reg  [3:0]    oc;
    reg  [6:0]    occ;
    wire          pop;

    wire can_issue = w_valid && (occ < DEPTH);
    wire at_last   = (oc == 4'd15);
    assign load_w  = wn_valid && (!w_valid || (can_issue && at_last));
    assign oc_nxt  = (can_issue && !at_last) ? (oc + 4'd1) : ((can_issue || !w_valid) ? 4'd0 : oc);

    integer q;
    always @(posedge clk) begin
        wreg  <= wrow_w;               // weights of channel oc
        wreg2 <= wreg;                 // aligned with asel
        for (q = 0; q < 9; q = q + 1) asel[q*8 +: 8] <= W[q*128 + oc*8 +: 8];
        if (!rstn) begin
            w_valid <= 1'b0; w_last <= 1'b0; oc <= 4'd0; occ <= 7'd0;
        end else begin
            oc  <= oc_nxt;
            occ <= occ + {6'd0, can_issue} - {6'd0, pop};
            if (load_w) begin W <= Wn; w_last <= wn_last; w_valid <= 1'b1; end
            else if (can_issue && at_last) w_valid <= 1'b0;
        end
    end

    // ---------------------------------------------------------------- tag pipeline {valid, last, oc[3:0]}
    reg [5:0] tg [0:12];
    integer ti;
    always @(posedge clk) begin
        if (!rstn) begin
            for (ti = 0; ti <= 12; ti = ti + 1) tg[ti] <= 6'd0;
        end else begin
            tg[0] <= {can_issue, (can_issue && at_last && w_last), oc};
            for (ti = 1; ti <= 12; ti = ti + 1) tg[ti] <= tg[ti-1];
        end
    end

    // ---------------------------------------------------------------- stage 1: 9 multipliers (uint8 x int8 -> int16)
    wire [9*16-1:0] pflat;
    genvar k;
    generate for (k = 0; k < 9; k = k + 1) begin : mul
        (* use_dsp = "yes" *) reg signed [15:0] p;
        wire signed [16:0] pr = $signed({1'b0, asel[k*8 +: 8]}) * $signed(wreg2[k*8 +: 8]);
        always @(posedge clk) p <= pr[15:0];
        assign pflat[k*16 +: 16] = p;
    end endgenerate

    // ---------------------------------------------------------------- stages 2..5: pipelined adder tree 9 -> 1
    wire [5*17-1:0] l1;  wire [3*18-1:0] l2;  wire [2*19-1:0] l3;  wire [1*20-1:0] l4;
    l2_addlvl #(9, 16) a1 (clk, pflat, l1);
    l2_addlvl #(5, 17) a2 (clk, l1,    l2);
    l2_addlvl #(3, 18) a3 (clk, l2,    l3);
    l2_addlvl #(2, 19) a4 (clk, l3,    l4);

    // ---------------------------------------------------------------- stage 6: + bias
    reg signed [24:0] acc;
    assign ba_w = tg[5][3:0];
    always @(posedge clk) acc <= {{5{l4[19]}}, l4} + bias_w[24:0];

    // ---------------------------------------------------------------- stage 7: operands of the requantisation multiply
    reg signed [24:0] a_r;
    reg signed [16:0] mlo_r, mhi_r;
    reg [4:0]         e_r;
    assign ma_w = tg[6][3:0];
    always @(posedge clk) begin
        a_r   <= acc;
        mlo_r <= {1'b0, mult_w[15:0]};
        mhi_r <= {2'b00, mult_w[30:16]};
        e_r   <= 5'd0 - shift_w[4:0];
    end

    // ---------------------------------------------------------------- stage 8: acc * mult as two 25x17 DSP multiplies
    (* use_dsp = "yes" *) reg signed [41:0] plo;
    (* use_dsp = "yes" *) reg signed [41:0] phi;
    reg [4:0] e12;
    always @(posedge clk) begin
        plo <= a_r * mlo_r;
        phi <= a_r * mhi_r;
        e12 <= e_r;
    end

    // ---------------------------------------------------------------- stage 9: (acc*mult + 2^30) >>> 31
    reg signed [25:0] x13;
    reg [4:0]         e13;
    wire signed [57:0] nsum = {phi, 16'd0} + {{16{plo[41]}}, plo} + 58'h000_0000_4000_0000;
    always @(posedge clk) begin
        x13 <= nsum[56:31];
        e13 <= e12;
    end

    // ---------------------------------------------------------------- stages 10/11: RoundingDivideByPOT(x, e)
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

    // ---------------------------------------------------------------- stage 12: + output offset, clamp to int8
    wire signed [26:0] yv = {r15[25], r15} + {{18{OUT_OFF[8]}}, OUT_OFF};
    reg  [7:0] y16;
    always @(posedge clk) y16 <= (yv > 27'sd127) ? 8'h7F : (yv < -27'sd128) ? 8'h80 : yv[7:0];

    // ---------------------------------------------------------------- output FIFO + output register
    (* ram_style = "distributed" *) reg [8:0] fifo [0:DEPTH-1];
    reg [5:0] fwp, frp;
    reg [6:0] fcnt;
    reg [7:0] md;
    reg       ml, mv;
    wire push     = tg[12][5];
    wire out_free = !mv || m_tready;
    assign pop    = out_free && (fcnt != 7'd0);

    always @(posedge clk) begin
        if (push) fifo[fwp] <= {tg[12][4], y16};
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
module l2_addlvl #(parameter N_IN = 9, parameter W_IN = 16) (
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
