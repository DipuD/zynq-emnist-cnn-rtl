`timescale 1ns / 1ps
// ============================================================================
// Conv 3, 16-bit stream, PACKED (step 4 of the story): TWO MACs per DSP48E1.
//   Both output channels of a pair (2k, 2k+1) multiply the SAME input byte x (uint8, x+128).  One DSP computes
//     A*B  with  A = (w_odd << 16) + w_even  (25 bit signed),  B = x (unsigned, 9 bit signed)
//     P = x*w_even + (x*w_odd) << 16      lo = P[15:0] (signed),  hi = P[31:16] + P[15]  (borrow of a negative lo)
//   Each product fits 16 bit signed (|x*w| <= 255*128), so the two halves never overlap.  Bit exact, no precision lost.
//   DSPs: 144 packed multipliers + 2 x 2 requantisation = 148 (the unpacked 16-bit version needs 292).
// (the text below is the header of the unpacked 16-bit version)
// Conv 3, 16-bit stream version (step 3 of the story): 2 bytes per clock in and out, TWO output channels per clock.
// Same algorithm as layer3_conv.v, the datapath is simply duplicated (lane 0 = even channel, lane 1 = odd channel).
//   input  : 3136 bytes = 1568 beats of {byte1, byte0}   (byte0 = first byte of the NHWC stream = low byte)
//   output : 6272 bytes = 3136 beats
//   DSPs   : 2 x 144 multipliers + 2 x 2 requantisation = 292   (the DSP wall: the chip has 220)
// ============================================================================
module layer3_conv16p (
    input  wire        clk,
    input  wire        rstn,
    input  wire [15:0] s_tdata,
    input  wire        s_tvalid,
    output wire        s_tready,
    input  wire        s_tlast,
    output wire [15:0] m_tdata,
    output wire        m_tvalid,
    input  wire        m_tready,
    output wire        m_tlast
);
    localparam NPIX    = 196;
    localparam DEPTH   = 64;
    localparam signed [8:0] OUT_OFF = -9'sd128;

    wire [3:0]    oc_nxt;
    wire [1151:0] wrow_w [0:1];
    wire [31:0]   bias_w [0:1];
    wire [31:0]   mult_w [0:1];
    wire [7:0]    shift_w[0:1];
    wire [3:0]    ba_p, ma_p;               // channel pair index of the bias / multiplier lookup

    genvar L;
    generate for (L = 0; L < 2; L = L + 1) begin : rom
        l3_rom r (.wa({oc_nxt, L[0]}), .w(wrow_w[L]), .ba({ba_p, L[0]}), .bias(bias_w[L]),
                  .ma({ma_p, L[0]}), .mult(mult_w[L]), .shift(shift_w[L]));
    end endgenerate

    // ---------------------------------------------------------------- input side: 2 bytes per beat -> pixel words
    (* ram_style = "distributed" *) reg [127:0] img [0:255];
    reg [127:0] sh;
    reg [2:0]   ic;
    reg [7:0]   wp;
    reg         in_full;
    reg         img_done;
    assign s_tready = ~in_full;
    wire in_fire = s_tvalid & ~in_full;

    always @(posedge clk) begin
        if (!rstn || img_done) begin
            ic <= 3'd0; wp <= 8'd0; in_full <= 1'b0;
        end else if (in_fire) begin
            sh <= {s_tdata, sh[127:16]};
            ic <= ic + 3'd1;
            if (ic == 3'd7) begin
                img[wp] <= {s_tdata, sh[127:16]};
                wp <= wp + 8'd1;
                if (wp == NPIX - 1) in_full <= 1'b1;
            end
        end
    end

    // ---------------------------------------------------------------- fetch engine (identical to layer3_conv.v)
    reg  [3:0]    fk;
    reg           fbusy;
    reg  [3:0]    fx, fy;
    reg  [7:0]    fbase;
    reg  [1151:0] Wn;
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
    wire [7:0] offs = ((ky == 2'd0) ? 8'hF2 : (ky == 2'd2) ? 8'd14 : 8'd0)
                    + ((kx == 2'd0) ? 8'hFF : (kx == 2'd2) ? 8'd1  : 8'd0);
    wire [7:0] ridx = fbase + offs;

    reg         fissue, v1, v2, flast;
    reg [7:0]   ridx_q;  reg inr_q;  reg [3:0] fk_q1, fk_q2;
    reg [127:0] rd_q;
    always @(posedge clk) begin
        ridx_q <= ridx;  inr_q <= in_rng;  fk_q1 <= fk;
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

    // ---------------------------------------------------------------- issue engine: channel PAIR 0..15
    reg  [1151:0] W;
    reg           w_valid, w_last;
    reg  [3:0]    oc;
    reg  [6:0]    occ;
    wire          pop;

    wire can_issue = w_valid && (occ < DEPTH);
    wire at_last   = (oc == 4'd15);
    assign load_w  = wn_valid && (!w_valid || (can_issue && at_last));
    assign oc_nxt  = (can_issue && !at_last) ? (oc + 4'd1) : ((can_issue || !w_valid) ? 4'd0 : oc);

    always @(posedge clk) begin
        if (!rstn) begin
            w_valid <= 1'b0; w_last <= 1'b0; oc <= 4'd0; occ <= 7'd0;
        end else begin
            oc  <= oc_nxt;
            occ <= occ + {6'd0, can_issue} - {6'd0, pop};
            if (load_w) begin W <= Wn; w_last <= wn_last; w_valid <= 1'b1; end
            else if (can_issue && at_last) w_valid <= 1'b0;
        end
    end

    // tag pipeline {valid, last, pair[3:0]}
    localparam EX = 1;                     // extra pipeline stage: split the packed products
    reg [5:0] tg [1:17];
    integer ti;
    always @(posedge clk) begin
        if (!rstn) begin
            for (ti = 1; ti <= 17; ti = ti + 1) tg[ti] <= 6'd0;
        end else begin
            tg[1] <= {can_issue, (can_issue && at_last && w_last), oc};
            for (ti = 2; ti <= 17; ti = ti + 1) tg[ti] <= tg[ti-1];
        end
    end
    assign ba_p = tg[9+EX][3:0];
    assign ma_p = tg[10+EX][3:0];

    // ---------------------------------------------------------------- packed multipliers: 144 DSPs for BOTH channels
    reg [144*25-1:0] wpk;                 // packed weights {w_odd - borrow, sext16(w_even)}, aligned with oc like wreg was
    genvar kk;
    generate for (kk = 0; kk < 144; kk = kk + 1) begin : pk
        wire [7:0] w0 = wrow_w[0][kk*8 +: 8];
        wire [7:0] w1 = wrow_w[1][kk*8 +: 8];
        wire [8:0] hi9 = {w1[7], w1} - {8'd0, w0[7]};
        always @(posedge clk) wpk[kk*25 +: 25] <= {hi9, {8{w0[7]}}, w0};
    end endgenerate

    wire [144*16-1:0] lo_flat, hi_flat;
    generate for (kk = 0; kk < 144; kk = kk + 1) begin : mul
        (* use_dsp = "yes" *) reg signed [31:0] p;
        wire signed [33:0] pr = $signed({1'b0, W[kk*8 +: 8]}) * $signed(wpk[kk*25 +: 25]);
        always @(posedge clk) p <= pr[31:0];
        reg signed [15:0] lo, hi;             // extra stage: separate the two products
        always @(posedge clk) begin
            lo <= p[15:0];
            hi <= p[31:16] + {15'd0, p[15]};
        end
        assign lo_flat[kk*16 +: 16] = lo;
        assign hi_flat[kk*16 +: 16] = hi;
    end endgenerate

    // ---------------------------------------------------------------- two datapath lanes (even / odd output channel)
    wire [7:0] y16 [0:1];
    generate for (L = 0; L < 2; L = L + 1) begin : lane
        wire [144*16-1:0] pflat = (L == 0) ? lo_flat : hi_flat;

        wire [72*17-1:0] l1;  wire [36*18-1:0] l2;  wire [18*19-1:0] l3;  wire [9*20-1:0] l4;
        wire [5*21-1:0]  l5;  wire [3*22-1:0]  l6;  wire [2*23-1:0]  l7;  wire [1*24-1:0] l8;
        l3w_addlvl #(144, 16) a1 (clk, pflat, l1);
        l3w_addlvl #(72,  17) a2 (clk, l1,    l2);
        l3w_addlvl #(36,  18) a3 (clk, l2,    l3);
        l3w_addlvl #(18,  19) a4 (clk, l3,    l4);
        l3w_addlvl #(9,   20) a5 (clk, l4,    l5);
        l3w_addlvl #(5,   21) a6 (clk, l5,    l6);
        l3w_addlvl #(3,   22) a7 (clk, l6,    l7);
        l3w_addlvl #(2,   23) a8 (clk, l7,    l8);

        reg signed [24:0] acc;
        always @(posedge clk) acc <= {l8[23], l8} + bias_w[L][24:0];

        reg signed [24:0] a_r;
        reg signed [16:0] mlo_r, mhi_r;
        reg [4:0]         e_r;
        always @(posedge clk) begin
            a_r   <= acc;
            mlo_r <= {1'b0, mult_w[L][15:0]};
            mhi_r <= {2'b00, mult_w[L][30:16]};
            e_r   <= 5'd0 - shift_w[L][4:0];
        end

        (* use_dsp = "yes" *) reg signed [41:0] plo;
        (* use_dsp = "yes" *) reg signed [41:0] phi;
        reg [4:0] e12;
        always @(posedge clk) begin
            plo <= a_r * mlo_r;
            phi <= a_r * mhi_r;
            e12 <= e_r;
        end

        reg signed [25:0] x13;
        reg [4:0]         e13;
        wire signed [57:0] nsum = {phi, 16'd0} + {{16{plo[41]}}, plo} + 58'h000_0000_4000_0000;
        always @(posedge clk) begin
            x13 <= nsum[56:31];
            e13 <= e12;
        end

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

        wire signed [26:0] yv = {r15[25], r15} + {{18{OUT_OFF[8]}}, OUT_OFF};
        reg  [7:0] yq;
        always @(posedge clk) yq <= (yv > 27'sd127) ? 8'h7F : (yv < -27'sd128) ? 8'h80 : yv[7:0];
        assign y16[L] = yq;
    end endgenerate

    // ---------------------------------------------------------------- output FIFO (pairs) + output register
    (* ram_style = "distributed" *) reg [16:0] fifo [0:DEPTH-1];
    reg [5:0] fwp, frp;
    reg [6:0] fcnt;
    reg [15:0] md;
    reg        ml, mv;
    wire push     = tg[16+EX][5];
    wire out_free = !mv || m_tready;
    assign pop    = out_free && (fcnt != 7'd0);

    always @(posedge clk) begin
        if (push) fifo[fwp] <= {tg[16+EX][4], y16[1], y16[0]};
        if (!rstn) begin
            fwp <= 6'd0; frp <= 6'd0; fcnt <= 7'd0; mv <= 1'b0;
        end else begin
            if (push) fwp <= fwp + 6'd1;
            if (pop)  frp <= frp + 6'd1;
            fcnt <= fcnt + {6'd0, push} - {6'd0, pop};
            if (out_free) mv <= pop;
        end
        if (pop) begin md <= fifo[frp][15:0]; ml <= fifo[frp][16]; end
    end

    assign m_tdata  = md;
    assign m_tvalid = mv;
    assign m_tlast  = ml;
endmodule

module l3w_addlvl #(parameter N_IN = 144, parameter W_IN = 16) (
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
