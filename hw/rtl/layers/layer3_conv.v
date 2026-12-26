`timescale 1ns / 1ps
// ============================================================================
// PL slot 3:  Conv 3   : CONV_2D 3x3 s1 SAME,  in [14,14,16] -> out [14,14,32]   (L3_*.hex)
//
// STREAM CONTRACT (same for every slot, see docs/RTL_GUIDE.md):
//   * 8-bit AXI-Stream, one tensor element (int8, raw TFLite value) per beat, NHWC order
//   * input  tensor: 3136 bytes, tlast on the last byte (ignored here, the byte count is used)
//   * output tensor: 6272 bytes, tlast on the last byte
//   * expected results: hw/mem/L3_out_imgK.hex for input hw/mem/L3_in_imgK.hex (K = 0..7)
//
// STATUS: REAL IMPLEMENTATION  (bit exact with TFLM, verified against all 8 golden images)
//
// ARCHITECTURE (one output channel per clock, 144 DSP multipliers working in parallel)
// -----------------------------------------------------------------------------------
//   input bytes --> [16-byte pixel assembler] --> img RAM (196 words x 128 bit, one pixel per word)
//
//   fetch engine : builds the 3x3x16 window (144 bytes) of the NEXT output pixel in 'Wn'
//                  (9 reads of the img RAM, zero for the padding), as soon as the input rows it needs have
//                  arrived. This overlaps with the computation of the current pixel, so it costs no time.
//   issue engine : holds the window of the CURRENT pixel in 'W' and steps oc = 0..31.
//                  Every clock the weights of channel oc (144 x int8, one ROM word 'wrow[oc]') meet the 144
//                  window bytes in 144 multipliers (int8 x uint8, uint8 = x+128 = the TFLM input offset).
//   adder tree   : 8 pipelined levels, 144 products -> 1 sum (24 bit)
//   + bias       : 25 bit accumulator
//   requantise   : (acc*mult + 2^30) >>> 31  (gemmlowp SaturatingRoundingDoublingHighMul, the rounding nudge
//                  of negative numbers folds into the same constant), rounding right shift by -shift,
//                  + output offset (-128), clamp to int8   (fused ReLU is inside the clamp)
//   output FIFO  : 64 entries, credit based flow control (never overflows, pipeline needs no stall signal)
//
//   Throughput: 32 clocks per output pixel = 6272 clocks per image = the 1 byte/clock of the output stream.
//   Latency   : ~292 clocks until the first output byte (the first 2 image rows must arrive), ~6.6k in total.
//   DSPs      : 144 (conv MACs) + 2 (requantisation multiplier 25x31 bit split in two 25x17 multiplies).
//
// FILES: layer3_conv.v (this) + layer3_rom.v (generated constants, see below). Both must be in the project.
// LIMITS used (checked by model/make_wrows.py): |bias| < 2^22, all shifts in [-24,0] (right shifts only).
// ============================================================================
module layer3_conv (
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
    // ----------------- REPLACE FROM HERE (real implementation of Conv 3) -----------------
    localparam NPIX    = 196;           // 14 x 14
    localparam COUT    = 32;
    localparam DEPTH   = 64;            // output FIFO depth = max items in flight
    localparam signed [8:0] OUT_OFF = -9'sd128;   // output zero point

    // ---------------------------------------------------------------- parameter ROM (generated, constants in the source)
    // layer3_rom.v is produced by  python model/make_wrows.py 3  from hw/mem/L3_*.hex
    wire [1151:0] wrow_w;              // weights of channel oc_nxt   (read at the issue stage)
    wire [31:0]   bias_w;              // bias of the channel in pipeline stage 9
    wire [31:0]   mult_w;              // multiplier / shift of the channel in stage 10
    wire [7:0]    shift_w;
    wire [4:0]    oc_nxt;
    wire [4:0]    ba_w, ma_w;
    l3_rom rom (.wa(oc_nxt), .w(wrow_w), .ba(ba_w), .bias(bias_w), .ma(ma_w), .mult(mult_w), .shift(shift_w));

    // ---------------------------------------------------------------- input side: bytes -> pixel words
    (* ram_style = "distributed" *) reg [127:0] img [0:255];
    reg [127:0] sh;                    // byte shift register (channel 0 ends up in bits [7:0])
    reg [3:0]   ic;
    reg [7:0]   wp;                    // pixels written so far (0..196)
    reg         in_full;
    reg         img_done;              // pulse from the fetch engine: whole image was read, accept the next one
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
    reg  [3:0]    fk;                  // window position being read (0..8 = ky*3+kx)
    reg           fbusy;
    reg  [3:0]    fx, fy;              // pixel to fetch
    reg  [7:0]    fbase;               // fy*14+fx
    reg  [1151:0] Wn;
    reg           wn_valid, wn_last;
    wire          load_w;              // issue engine takes Wn this clock

    // the 3x3 neighbourhood of (fy,fx) needs pixels up to (fy+1,fx+1) (clamped) -> wait until they are written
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

    // Two register stages between the address logic and Wn (timing: address -> RAM read -> mux was one 10 ns path)
    //   A: ridx_q / inr_q / fk_q1     B: rd_q (RAM read + sign flip)     C: write into Wn
    reg         fissue, v1, v2, flast;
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

    // ---------------------------------------------------------------- issue engine: oc = 0..31 for the current pixel
    reg  [1151:0] W;                   // window of the current pixel (x+128, 0..255 per byte)
    reg  [1151:0] wreg;                // weights of channel oc (aligned with oc and W)
    reg           w_valid, w_last;
    reg  [4:0]    oc;
    reg  [6:0]    occ;                 // items issued and not yet popped from the FIFO (credit counter)
    wire          pop;

    wire can_issue = w_valid && (occ < DEPTH);
    wire at_last   = (oc == 5'd31);
    assign load_w  = wn_valid && (!w_valid || (can_issue && at_last));
    assign oc_nxt = (can_issue && !at_last) ? (oc + 5'd1) : ((can_issue || !w_valid) ? 5'd0 : oc);

    always @(posedge clk) begin
        wreg <= wrow_w;
        if (!rstn) begin
            w_valid <= 1'b0; w_last <= 1'b0; oc <= 5'd0; occ <= 7'd0;
        end else begin
            oc  <= oc_nxt;
            occ <= occ + {6'd0, can_issue} - {6'd0, pop};
            if (load_w) begin W <= Wn; w_last <= wn_last; w_valid <= 1'b1; end
            else if (can_issue && at_last) w_valid <= 1'b0;
        end
    end

    // ---------------------------------------------------------------- tag pipeline {valid, last, oc[4:0]}
    reg [6:0] tg [1:16];
    integer ti;
    always @(posedge clk) begin
        if (!rstn) begin
            for (ti = 1; ti <= 16; ti = ti + 1) tg[ti] <= 7'd0;
        end else begin
            tg[1] <= {can_issue, (can_issue && at_last && w_last), oc};
            for (ti = 2; ti <= 16; ti = ti + 1) tg[ti] <= tg[ti-1];
        end
    end

    // ---------------------------------------------------------------- stage 1: 144 multipliers (int8 x uint8 -> int16)
    wire [144*16-1:0] pflat;
    genvar k;
    generate for (k = 0; k < 144; k = k + 1) begin : mul
        (* use_dsp = "yes" *) reg signed [15:0] p;
        wire signed [16:0] pr = $signed({1'b0, W[k*8 +: 8]}) * $signed(wreg[k*8 +: 8]);
        always @(posedge clk) p <= pr[15:0];
        assign pflat[k*16 +: 16] = p;
    end endgenerate

    // ---------------------------------------------------------------- stages 2..9: pipelined adder tree
    wire [72*17-1:0] l1;  wire [36*18-1:0] l2;  wire [18*19-1:0] l3;  wire [9*20-1:0] l4;
    wire [5*21-1:0]  l5;  wire [3*22-1:0]  l6;  wire [2*23-1:0]  l7;  wire [1*24-1:0] l8;
    l3_addlvl #(144, 16) a1 (clk, pflat, l1);
    l3_addlvl #(72,  17) a2 (clk, l1,    l2);
    l3_addlvl #(36,  18) a3 (clk, l2,    l3);
    l3_addlvl #(18,  19) a4 (clk, l3,    l4);
    l3_addlvl #(9,   20) a5 (clk, l4,    l5);
    l3_addlvl #(5,   21) a6 (clk, l5,    l6);
    l3_addlvl #(3,   22) a7 (clk, l6,    l7);
    l3_addlvl #(2,   23) a8 (clk, l7,    l8);

    // ---------------------------------------------------------------- stage 10: + bias
    reg signed [24:0] acc;
    assign ba_w = tg[9][4:0];
    always @(posedge clk) acc <= {l8[23], l8} + bias_w[24:0];

    // ---------------------------------------------------------------- stage 11: operands of the requantisation multiply
    reg signed [24:0] a_r;
    reg signed [16:0] mlo_r, mhi_r;
    reg [4:0]         e_r;
    assign ma_w = tg[10][4:0];
    always @(posedge clk) begin
        a_r   <= acc;
        mlo_r <= {1'b0, mult_w[15:0]};
        mhi_r <= {2'b00, mult_w[30:16]};
        e_r   <= 5'd0 - shift_w[4:0];             // right shift amount (shift is -24..0)
    end

    // ---------------------------------------------------------------- stage 12: acc * mult as two 25x17 DSP multiplies
    (* use_dsp = "yes" *) reg signed [41:0] plo;
    (* use_dsp = "yes" *) reg signed [41:0] phi;
    reg [4:0] e12;
    always @(posedge clk) begin
        plo <= a_r * mlo_r;
        phi <= a_r * mhi_r;
        e12 <= e_r;
    end

    // ---------------------------------------------------------------- stage 13: (acc*mult + 2^30) >>> 31
    reg signed [25:0] x13;
    reg [4:0]         e13;
    wire signed [57:0] nsum = {phi, 16'd0} + {{16{plo[41]}}, plo} + 58'h000_0000_4000_0000;
    always @(posedge clk) begin
        x13 <= nsum[56:31];
        e13 <= e12;
    end

    // ---------------------------------------------------------------- stage 14/15: RoundingDivideByPOT(x, e)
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

    // ---------------------------------------------------------------- stage 16: + output offset, clamp to int8
    wire signed [26:0] yv = {r15[25], r15} + {{18{OUT_OFF[8]}}, OUT_OFF};
    reg  [7:0] y16;
    always @(posedge clk) y16 <= (yv > 27'sd127) ? 8'h7F : (yv < -27'sd128) ? 8'h80 : yv[7:0];

    // ---------------------------------------------------------------- output FIFO + output register
    (* ram_style = "distributed" *) reg [8:0] fifo [0:DEPTH-1];
    reg [5:0] fwp, frp;
    reg [6:0] fcnt;
    reg [7:0] md;
    reg       ml, mv;
    wire push     = tg[16][6];
    wire out_free = !mv || m_tready;
    assign pop    = out_free && (fcnt != 7'd0);

    always @(posedge clk) begin
        if (push) fifo[fwp] <= {tg[16][5], y16};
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
    // ----------------- UNTIL HERE ------------------------------------------------------------
endmodule

// one level of the pipelined adder tree: N_IN signed W_IN-bit values -> ceil(N_IN/2) values of W_IN+1 bit
module l3_addlvl #(parameter N_IN = 144, parameter W_IN = 16) (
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
