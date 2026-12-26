`timescale 1ns / 1ps
// ============================================================================
// PL slot 1:  Conv 1 : CONV_2D 3x3 stride 2 SAME,  in [28,28,1] -> out [14,14,16]   (L1_*.hex)
//
// STREAM CONTRACT (same for every slot, see docs/RTL_GUIDE.md):
//   * 8-bit AXI-Stream, one tensor element (int8, raw TFLite value) per beat, NHWC order
//   * input  tensor: 784 bytes, output tensor: 3136 bytes (tlast on the last byte)
//   * expected results: hw/mem/L1_out_imgK.hex for input hw/mem/L1_in_imgK.hex (K = 0..7)
//
// STATUS: REAL IMPLEMENTATION (raw direct convolution, no algorithmic tricks on purpose)
//
// ARCHITECTURE: same engine as layer3_conv.v / layer5_conv.v
//   input bytes --> img RAM (784 x 8 bit)
//   fetch engine : builds the 3x3 window (9 bytes) of the NEXT output pixel in 'Wn' (9 reads, 2 register stages),
//                  activation = x + 1 (TFLM input offset, 9 bit signed), padding (row/col 28) = 0
//                  SAME padding for 28 -> 14 with stride 2: 0 before, 1 after
//   issue engine : holds the window of the CURRENT pixel in 'W', steps oc = 0..15. Every clock the 9 weights of
//                  channel oc meet the 9 window values in 9 multipliers (9 bit x int8), 4 adder levels, + bias,
//                  requantise (same pipeline as layer 3), + output offset (-128), clamp
//   output FIFO  : 64 entries with credit flow control
//   Throughput: 16 clocks per pixel = 3136 clocks per image = 1 byte/clock of the output stream (stream limited).
//   DSPs      : 9 (conv MACs) + 2 (requantisation multiply) = 11
//
// FILES: layer1_conv.v (this) + layer1_rom.v (GENERATED: python model/make_wrows.py 1)
// LIMITS (checked by make_wrows.py): |bias| < 2^22, shifts in [-24,0]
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
    localparam NIN   = 784;             // 28 x 28 x 1
    localparam NPIX  = 196;             // 14 x 14 output pixels
    localparam DEPTH = 64;              // output FIFO depth = max items in flight
    localparam signed [8:0] OUT_OFF = -9'sd128;

    // ---------------------------------------------------------------- parameter ROM (generated constants)
    wire [71:0] wrow_w;                // 9 weights of channel oc_nxt, byte k = ky*3+kx
    wire [31:0] bias_w, mult_w;
    wire [7:0]  shift_w;
    wire [3:0]  oc_nxt, ba_w, ma_w;
    l1_rom rom (.wa(oc_nxt), .w(wrow_w), .ba(ba_w), .bias(bias_w), .ma(ma_w), .mult(mult_w), .shift(shift_w));

    // ---------------------------------------------------------------- input side: bytes -> RAM
    (* ram_style = "distributed" *) reg [7:0] img [0:1023];
    reg [10:0] wp;                     // bytes written (0..784)
    reg        in_full;
    reg        img_done;
    assign s_tready = ~in_full;
    wire in_fire = s_tvalid & ~in_full;

    always @(posedge clk) begin
        if (!rstn || img_done) begin
            wp <= 11'd0; in_full <= 1'b0;
        end else if (in_fire) begin
            img[wp[9:0]] <= s_tdata;
            wp <= wp + 11'd1;
            if (wp == NIN - 1) in_full <= 1'b1;
        end
    end

    // ---------------------------------------------------------------- fetch engine: window of the next pixel
    reg  [3:0]  fk;                    // window position being read (0..8 = ky*3+kx)
    reg         fbusy, fissue;
    reg  [3:0]  fx, fy;                // output pixel to fetch
    reg  [9:0]  ibase;                 // input index of the window origin = 2*fy*28 + 2*fx
    reg  [9:0]  rbase;                 // start of the current input row pair
    reg  [80:0] Wn;                    // 9 x 9 bit
    reg         wn_valid, wn_last;
    wire        load_w;

    // the window of (fy,fx) needs input up to row min(2fy+2,27), col min(2fx+2,27)
    wire [10:0] need    = {1'b0, ibase} + ((fy != 4'd13) ? 11'd56 : 11'd28) + ((fx != 4'd13) ? 11'd2 : 11'd1);
    wire        data_ok = (wp > need);

    reg [1:0] ky, kx;
    reg [9:0] offs;
    always @* begin
        case (fk)
            4'd0: begin ky = 2'd0; kx = 2'd0; offs = 10'd0;  end
            4'd1: begin ky = 2'd0; kx = 2'd1; offs = 10'd1;  end
            4'd2: begin ky = 2'd0; kx = 2'd2; offs = 10'd2;  end
            4'd3: begin ky = 2'd1; kx = 2'd0; offs = 10'd28; end
            4'd4: begin ky = 2'd1; kx = 2'd1; offs = 10'd29; end
            4'd5: begin ky = 2'd1; kx = 2'd2; offs = 10'd30; end
            4'd6: begin ky = 2'd2; kx = 2'd0; offs = 10'd56; end
            4'd7: begin ky = 2'd2; kx = 2'd1; offs = 10'd57; end
            default: begin ky = 2'd2; kx = 2'd2; offs = 10'd58; end
        endcase
    end
    wire in_rng = !((ky == 2'd2) && (fy == 4'd13)) && !((kx == 2'd2) && (fx == 4'd13));
    wire [9:0] ridx = ibase + offs;

    // two register stages between the address logic and Wn (timing)
    reg         v1, v2, flast;
    reg [9:0]   ridx_q;  reg inr_q;  reg [3:0] fk_q1, fk_q2;
    reg [8:0]   rd_q;
    wire [7:0]  rd_b = img[ridx_q];
    always @(posedge clk) begin
        ridx_q <= ridx;  inr_q <= in_rng;  fk_q1 <= fk;
        // activation = x + 1 (9 bit signed); padding is 0 in this domain
        rd_q   <= inr_q ? ({rd_b[7], rd_b} + 9'sd1) : 9'd0;
        fk_q2  <= fk_q1;
    end

    always @(posedge clk) begin
        if (!rstn) begin
            fbusy <= 1'b0; fissue <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; flast <= 1'b0; fk <= 4'd0;
            fx <= 4'd0; fy <= 4'd0; ibase <= 10'd0; rbase <= 10'd0;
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
                    fissue <= 1'b0; flast <= (fx == 4'd13) && (fy == 4'd13);
                    if (fx == 4'd13) begin
                        fx <= 4'd0;
                        if (fy == 4'd13) begin fy <= 4'd0; ibase <= 10'd0; rbase <= 10'd0; end
                        else begin fy <= fy + 4'd1; ibase <= rbase + 10'd56; rbase <= rbase + 10'd56; end
                    end else begin
                        fx <= fx + 4'd1; ibase <= ibase + 10'd2;
                    end
                end else fk <= fk + 4'd1;
            end
            if (v2) begin
                Wn[fk_q2*9 +: 9] <= rd_q;
                if (fk_q2 == 4'd8) begin
                    fbusy <= 1'b0; wn_valid <= 1'b1; wn_last <= flast;
                    if (flast) img_done <= 1'b1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- issue engine: oc = 0..15 for the current pixel
    reg  [80:0] W;
    reg  [71:0] wreg;
    reg         w_valid, w_last;
    reg  [3:0]  oc;
    reg  [6:0]  occ;
    wire        pop;

    wire can_issue = w_valid && (occ < DEPTH);
    wire at_last   = (oc == 4'd15);
    assign load_w  = wn_valid && (!w_valid || (can_issue && at_last));
    assign oc_nxt  = (can_issue && !at_last) ? (oc + 4'd1) : ((can_issue || !w_valid) ? 4'd0 : oc);

    always @(posedge clk) begin
        wreg <= wrow_w;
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
    reg [5:0] tg [1:12];
    integer ti;
    always @(posedge clk) begin
        if (!rstn) begin
            for (ti = 1; ti <= 12; ti = ti + 1) tg[ti] <= 6'd0;
        end else begin
            tg[1] <= {can_issue, (can_issue && at_last && w_last), oc};
            for (ti = 2; ti <= 12; ti = ti + 1) tg[ti] <= tg[ti-1];
        end
    end

    // ---------------------------------------------------------------- stage 1: 9 multipliers (9 bit signed x int8 -> 17 bit)
    wire [9*17-1:0] pflat;
    genvar k;
    generate for (k = 0; k < 9; k = k + 1) begin : mul
        (* use_dsp = "yes" *) reg signed [16:0] p;
        wire signed [16:0] pr = $signed(W[k*9 +: 9]) * $signed(wreg[k*8 +: 8]);
        always @(posedge clk) p <= pr;
        assign pflat[k*17 +: 17] = p;
    end endgenerate

    // ---------------------------------------------------------------- stages 2..5: pipelined adder tree 9 -> 1
    wire [5*18-1:0] l1;  wire [3*19-1:0] l2;  wire [2*20-1:0] l3;  wire [1*21-1:0] l4;
    l1_addlvl #(9, 17) a1 (clk, pflat, l1);
    l1_addlvl #(5, 18) a2 (clk, l1,    l2);
    l1_addlvl #(3, 19) a3 (clk, l2,    l3);
    l1_addlvl #(2, 20) a4 (clk, l3,    l4);

    // ---------------------------------------------------------------- stage 6: + bias
    reg signed [24:0] acc;
    assign ba_w = tg[5][3:0];
    always @(posedge clk) acc <= {{4{l4[20]}}, l4} + bias_w[24:0];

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
module l1_addlvl #(parameter N_IN = 9, parameter W_IN = 17) (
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
