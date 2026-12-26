`timescale 1ns / 1ps
// ============================================================================
// PL slot 4:  Depthwise 4 : DEPTHWISE_CONV_2D 3x3 stride 2 SAME,  in [14,14,32] -> out [7,7,32]   (L4_*.hex)
//
// STREAM CONTRACT (same for every slot, see docs/RTL_GUIDE.md):
//   * 8-bit AXI-Stream, one tensor element (int8, raw TFLite value) per beat, NHWC order
//   * input  tensor: 6272 bytes, output tensor: 1568 bytes (tlast on the last byte)
//   * expected results: hw/mem/L4_out_imgK.hex for input hw/mem/L4_in_imgK.hex (K = 0..7)
//
// STATUS: REAL IMPLEMENTATION (raw direct depthwise convolution, no algorithmic tricks on purpose)
//
// ARCHITECTURE: like layer2_dwconv.v, but with only THREE multipliers (one window row per clock)
//   The stream is the limit here: 6272 input bytes need 6272 clocks, but only 1568 output bytes exist.
//   9 multipliers (1 output/clock) would be 4x faster than needed, so each output takes 3 clocks:
//   clock kr = 0,1,2 : products of window row ky = kr (3 taps), 2 adder levels, running sum over the 3 clocks.
//   49 pixels x 32 channels x 3 clocks = 4704 clocks  <  6272 clocks of the input stream  (no loss of throughput)
//   DSPs: 3 + 2 (requantisation) = 5   instead of 11.
//   Padding for 14 -> 7, stride 2: 0 before, 1 after (row/column 14 is padding = 0).
//
// FILES: layer4_dwconv.v (this) + layer4_rom.v (GENERATED: python model/make_wrows.py 4)
// ============================================================================
module layer4_dwconv (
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
    localparam NIPIX = 196;             // 14 x 14 input pixels
    localparam DEPTH = 64;
    localparam signed [8:0] OUT_OFF = -9'sd128;

    // ---------------------------------------------------------------- parameter ROM (generated constants)
    wire [71:0] wrow_w;                // the 9 weights of channel oc_nxt, byte k = ky*3+kx
    wire [31:0] bias_w, mult_w;
    wire [7:0]  shift_w;
    wire [4:0]  oc_nxt, ba_w, ma_w;
    l4_rom rom (.wa(oc_nxt), .w(wrow_w), .ba(ba_w), .bias(bias_w), .ma(ma_w), .mult(mult_w), .shift(shift_w));

    // ---------------------------------------------------------------- input side: bytes -> pixel words (32 channels)
    (* ram_style = "distributed" *) reg [255:0] img [0:255];
    reg [255:0] sh;
    reg [4:0]   ic;
    reg [7:0]   wp;                    // pixels written (0..196)
    reg         in_full;
    reg         img_done;
    assign s_tready = ~in_full;
    wire in_fire = s_tvalid & ~in_full;

    always @(posedge clk) begin
        if (!rstn || img_done) begin
            ic <= 5'd0; wp <= 8'd0; in_full <= 1'b0;
        end else if (in_fire) begin
            sh <= {s_tdata, sh[255:8]};
            ic <= ic + 5'd1;
            if (ic == 5'd31) begin
                img[wp] <= {s_tdata, sh[255:8]};
                wp <= wp + 8'd1;
                if (wp == NIPIX - 1) in_full <= 1'b1;
            end
        end
    end

    // ---------------------------------------------------------------- fetch engine: window of the next OUTPUT pixel
    reg  [3:0]    fk;
    reg           fbusy, fissue;
    reg  [2:0]    fx, fy;              // output pixel 0..6
    reg  [7:0]    pbase;               // input pixel index of the window origin = 2*fy*14 + 2*fx
    reg  [7:0]    rbase;               // 28*fy
    reg  [2303:0] Wn;                  // 9 pixel words of 256 bit
    reg           wn_valid, wn_last;
    wire          load_w;

    // needs input pixels up to row min(2fy+2,13), col min(2fx+2,13)
    wire [8:0] need    = {1'b0, pbase} + ((fy != 3'd6) ? 9'd28 : 9'd14) + ((fx != 3'd6) ? 9'd2 : 9'd1);
    wire       data_ok = ({1'b0, wp} > need);

    reg [1:0] ky, kx;
    reg [7:0] offs;
    always @* begin
        case (fk)
            4'd0: begin ky = 2'd0; kx = 2'd0; offs = 8'd0;  end
            4'd1: begin ky = 2'd0; kx = 2'd1; offs = 8'd1;  end
            4'd2: begin ky = 2'd0; kx = 2'd2; offs = 8'd2;  end
            4'd3: begin ky = 2'd1; kx = 2'd0; offs = 8'd14; end
            4'd4: begin ky = 2'd1; kx = 2'd1; offs = 8'd15; end
            4'd5: begin ky = 2'd1; kx = 2'd2; offs = 8'd16; end
            4'd6: begin ky = 2'd2; kx = 2'd0; offs = 8'd28; end
            4'd7: begin ky = 2'd2; kx = 2'd1; offs = 8'd29; end
            default: begin ky = 2'd2; kx = 2'd2; offs = 8'd30; end
        endcase
    end
    wire in_rng = !((ky == 2'd2) && (fy == 3'd6)) && !((kx == 2'd2) && (fx == 3'd6));
    wire [7:0] ridx = pbase + offs;

    // two register stages between the address logic and Wn (timing)
    reg          v1, v2, flast;
    reg [7:0]    ridx_q;  reg inr_q;  reg [3:0] fk_q1, fk_q2;
    reg [255:0]  rd_q;
    always @(posedge clk) begin
        ridx_q <= ridx;  inr_q <= in_rng;  fk_q1 <= fk;
        // stored raw int8; the MAC wants x+128 (unsigned) = flip the sign bit. Padding is 0 in this domain.
        rd_q   <= inr_q ? (img[ridx_q] ^ {32{8'h80}}) : 256'd0;
        fk_q2  <= fk_q1;
    end

    always @(posedge clk) begin
        if (!rstn) begin
            fbusy <= 1'b0; fissue <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; flast <= 1'b0; fk <= 4'd0;
            fx <= 3'd0; fy <= 3'd0; pbase <= 8'd0; rbase <= 8'd0;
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
                    fissue <= 1'b0; flast <= (fx == 3'd6) && (fy == 3'd6);
                    if (fx == 3'd6) begin
                        fx <= 3'd0;
                        if (fy == 3'd6) begin fy <= 3'd0; pbase <= 8'd0; rbase <= 8'd0; end
                        else begin fy <= fy + 3'd1; pbase <= rbase + 8'd28; rbase <= rbase + 8'd28; end
                    end else begin
                        fx <= fx + 3'd1; pbase <= pbase + 8'd2;
                    end
                end else fk <= fk + 4'd1;
            end
            if (v2) begin
                Wn[fk_q2*256 +: 256] <= rd_q;
                if (fk_q2 == 4'd8) begin
                    fbusy <= 1'b0; wn_valid <= 1'b1; wn_last <= flast;
                    if (flast) img_done <= 1'b1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- issue engine: (channel oc, window row kr) per clock
    reg  [2303:0] W;
    reg  [71:0]   wreg;
    reg  [23:0]   wsel;                // the 3 weights of window row kr, channel oc
    reg  [23:0]   asel;                // the 3 activation bytes of window row kr, channel oc
    reg           w_valid, w_last;
    reg  [4:0]    oc;
    reg  [1:0]    kr;
    reg  [6:0]    occ;
    wire          pop;

    wire can_issue = w_valid && (occ < DEPTH);
    wire at_row    = (kr == 2'd2);
    wire at_last   = at_row && (oc == 5'd31);                 // last clock of this pixel
    wire fin_issue = can_issue && at_row;                     // an output is completed by this issue
    assign load_w  = wn_valid && (!w_valid || (can_issue && at_last));
    // weights of the channel that the NEXT clock works on
    assign oc_nxt  = (can_issue && at_row && oc != 5'd31) ? (oc + 5'd1)
                   : ((can_issue && at_last) || !w_valid) ? 5'd0 : oc;

    integer q, j;
    always @(posedge clk) begin
        wreg <= wrow_w;                // weights of channel oc
        wsel <= wreg[kr*24 +: 24];
        for (j = 0; j < 3; j = j + 1) asel[j*8 +: 8] <= W[(kr*3 + j)*256 + oc*8 +: 8];
        if (!rstn) begin
            w_valid <= 1'b0; w_last <= 1'b0; oc <= 5'd0; kr <= 2'd0; occ <= 7'd0;
        end else begin
            oc  <= oc_nxt;
            if (can_issue) kr <= at_row ? 2'd0 : kr + 2'd1;
            else if (!w_valid) kr <= 2'd0;
            occ <= occ + {6'd0, fin_issue} - {6'd0, pop};
            if (load_w) begin W <= Wn; w_last <= wn_last; w_valid <= 1'b1; end
            else if (can_issue && at_last) w_valid <= 1'b0;
        end
    end

    // ---------------------------------------------------------------- tag pipeline {valid, last, kr[1:0], oc[4:0]}
    reg [8:0] tg [0:11];
    integer ti;
    always @(posedge clk) begin
        if (!rstn) begin
            for (ti = 0; ti <= 11; ti = ti + 1) tg[ti] <= 9'd0;
        end else begin
            tg[0] <= {can_issue, (can_issue && at_last && w_last), kr, oc};
            for (ti = 1; ti <= 11; ti = ti + 1) tg[ti] <= tg[ti-1];
        end
    end

    // ---------------------------------------------------------------- stage 1: 3 multipliers (uint8 x int8 -> int16)
    wire [3*16-1:0] pflat;
    genvar k;
    generate for (k = 0; k < 3; k = k + 1) begin : mul
        (* use_dsp = "yes" *) reg signed [15:0] p;
        wire signed [16:0] pr = $signed({1'b0, asel[k*8 +: 8]}) * $signed(wsel[k*8 +: 8]);
        always @(posedge clk) p <= pr[15:0];
        assign pflat[k*16 +: 16] = p;
    end endgenerate

    // ---------------------------------------------------------------- stages 2,3: adder tree 3 -> 1 (one window row)
    wire [2*17-1:0] l1;  wire [1*18-1:0] l2;
    l4_addlvl #(3, 16) a1 (clk, pflat, l1);
    l4_addlvl #(2, 17) a2 (clk, l1,    l2);

    // ---------------------------------------------------------------- stage 4: running sum over the 3 window rows
    reg signed [20:0] accr;
    always @(posedge clk) begin
        if (tg[3][8]) accr <= (tg[3][6:5] == 2'd0) ? {{3{l2[17]}}, l2} : (accr + {{3{l2[17]}}, l2});
    end

    // ---------------------------------------------------------------- stage 5: + bias   (valid for kr == 2 only)
    reg signed [24:0] acc;
    assign ba_w = tg[4][4:0];
    always @(posedge clk) acc <= {{4{accr[20]}}, accr} + bias_w[24:0];

    // ---------------------------------------------------------------- stage 6: operands of the requantisation multiply
    reg signed [24:0] a_r;
    reg signed [16:0] mlo_r, mhi_r;
    reg [4:0]         e_r;
    assign ma_w = tg[5][4:0];
    always @(posedge clk) begin
        a_r   <= acc;
        mlo_r <= {1'b0, mult_w[15:0]};
        mhi_r <= {2'b00, mult_w[30:16]};
        e_r   <= 5'd0 - shift_w[4:0];
    end

    // ---------------------------------------------------------------- stage 7: acc * mult as two 25x17 DSP multiplies
    (* use_dsp = "yes" *) reg signed [41:0] plo;
    (* use_dsp = "yes" *) reg signed [41:0] phi;
    reg [4:0] e12;
    always @(posedge clk) begin
        plo <= a_r * mlo_r;
        phi <= a_r * mhi_r;
        e12 <= e_r;
    end

    // ---------------------------------------------------------------- stage 8: (acc*mult + 2^30) >>> 31
    reg signed [25:0] x13;
    reg [4:0]         e13;
    wire signed [57:0] nsum = {phi, 16'd0} + {{16{plo[41]}}, plo} + 58'h000_0000_4000_0000;
    always @(posedge clk) begin
        x13 <= nsum[56:31];
        e13 <= e12;
    end

    // ---------------------------------------------------------------- stages 9/10: RoundingDivideByPOT(x, e)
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

    // ---------------------------------------------------------------- stage 11: + output offset, clamp to int8
    wire signed [26:0] yv = {r15[25], r15} + {{18{OUT_OFF[8]}}, OUT_OFF};
    reg  [7:0] y16;
    always @(posedge clk) y16 <= (yv > 27'sd127) ? 8'h7F : (yv < -27'sd128) ? 8'h80 : yv[7:0];

    // ---------------------------------------------------------------- output FIFO + output register
    (* ram_style = "distributed" *) reg [8:0] fifo [0:DEPTH-1];
    reg [5:0] fwp, frp;
    reg [6:0] fcnt;
    reg [7:0] md;
    reg       ml, mv;
    wire push     = tg[11][8] && (tg[11][6:5] == 2'd2);       // only the third window row completes an output
    wire out_free = !mv || m_tready;
    assign pop    = out_free && (fcnt != 7'd0);

    always @(posedge clk) begin
        if (push) fifo[fwp] <= {tg[11][7], y16};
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
module l4_addlvl #(parameter N_IN = 3, parameter W_IN = 16) (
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
