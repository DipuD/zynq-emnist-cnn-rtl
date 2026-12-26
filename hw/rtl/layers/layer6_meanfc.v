`timescale 1ns / 1ps
// ============================================================================
// PL slot 6:  Mean+FC : MEAN over 7x7 (requantised) then FULLY_CONNECTED 64 -> 36, in [7,7,64] -> out [36]
//
// STREAM CONTRACT (same for every slot, see docs/RTL_GUIDE.md):
//   * 8-bit AXI-Stream, one tensor element (int8, raw TFLite value) per beat, NHWC order
//   * input  tensor: 3136 bytes, output tensor: 36 bytes, tlast on the last byte
//   * expected results: hw/mem/L6_out_imgK.hex for input hw/mem/L6_in_imgK.hex (K = 0..7)
//
// STATUS: REAL IMPLEMENTATION (raw, one multiplier for the whole FC)
//
// ARCHITECTURE (four phases, one image at a time)
//   1. IN   : every input byte is added into the sum of its channel:  sum[c] += x+128   (x+128 = x - zp, zp = -128)
//             64 sums of 14 bit (49 pixels x 255), 1 byte per clock
//   2. MEAN : the 64 sums go through the requantiser: q = RDPOT(SRDHM(sum, mult_adj), 1) - 128, clamp.   64 clocks
//   3. FC   : out[o] = requant( bias[o] + sum_j w[o][j] * (q[j]+128) ), offset +100:  ONE multiplier (DSP) and a
//             running sum, 36 x 64 = 2304 clocks, the weights come from a ROM (1 BRAM)
//   4. OUT  : the 36 results are streamed out, tlast on the last one
//   The requantiser (acc*mult as two 25x17 DSP multiplies, same arithmetic as layers 1..5) is shared by phases 2 and 3.
//   Throughput: about 3136 + 64 + 2304 + 36 + pipeline = ~5.6k clocks per image.   DSPs: 1 (FC MAC) + 2 (requantiser) = 3.
//
// FILES: layer6_meanfc.v (this) + layer6_rom.v (GENERATED: python model/make_l6_rom.py)
// ============================================================================
module layer6_meanfc (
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
    localparam [1:0] S_IN = 2'd0, S_MEAN = 2'd1, S_FC = 2'd2, S_OUT = 2'd3;
    reg [1:0] state;

    // ---------------------------------------------------------------- ROM
    wire [30:0] mean_mult, fc_mult;
    wire [4:0]  mean_e, fc_e;
    wire [7:0]  w_q;
    wire [31:0] bias_q;
    reg  [11:0] wa;
    reg  [5:0]  ba;
    l6_rom rom (.clk(clk), .wa(wa), .w(w_q), .ba(ba), .bias(bias_q),
                .mean_mult(mean_mult), .mean_e(mean_e), .fc_mult(fc_mult), .fc_e(fc_e));

    // ---------------------------------------------------------------- shared requantiser (6 clocks latency)
    reg         rq_v;
    reg  [24:0] rq_a;
    reg  [30:0] rq_m;
    reg  [4:0]  rq_e;
    reg  [8:0]  rq_off;                      // signed
    reg  [5:0]  rq_tag;
    wire        rq_ov;
    wire [7:0]  rq_y;
    wire [5:0]  rq_otag;
    l6_requant rq (.clk(clk), .rstn(rstn), .v(rq_v), .a(rq_a), .mult(rq_m), .e(rq_e), .off(rq_off), .tag(rq_tag),
                   .ov(rq_ov), .y(rq_y), .otag(rq_otag));

    // ---------------------------------------------------------------- phase 1: channel sums
    (* ram_style = "distributed" *) reg [13:0] sum [0:63];
    reg [5:0]  ch;
    reg        first;                        // first pixel: overwrite instead of accumulate
    reg [11:0] cnt;
    assign s_tready = (state == S_IN);
    wire in_fire = s_tvalid && (state == S_IN);
    wire [13:0] sum_old = first ? 14'd0 : sum[ch];

    // ---------------------------------------------------------------- phase 2: mean results  (xm = q + 128, unsigned)
    (* ram_style = "distributed" *) reg [7:0] xm [0:63];
    reg [6:0]  mi;                           // mean values issued
    reg [6:0]  got;                          // results received (mean, later fc)

    // ---------------------------------------------------------------- phase 3: FC
    reg [5:0]  fo;                           // output being issued 0..35
    reg [5:0]  fj;                           // input index 0..63
    reg        f_run;                        // issuing
    reg [7:0]  u_q;                          // xm[j] aligned with the ROM output
    reg        t1_v, t1_j0, t1_jl;  reg [5:0] t1_o;
    reg        t2_v, t2_j0, t2_jl;  reg [5:0] t2_o;
    reg        t3_v, t3_j0, t3_jl;  reg [5:0] t3_o;
    (* use_dsp = "yes" *) reg signed [16:0] prod;
    reg signed [24:0] facc;
    reg        facc_v;  reg [5:0] facc_o;
    (* ram_style = "distributed" *) reg [7:0] res [0:63];
    reg [5:0]  oidx;

    wire [24:0] mean_a = {11'd0, sum[mi[5:0]]};

    always @(posedge clk) begin
        // ---- stage between ROM address and product
        u_q  <= xm[wa[5:0]];                       // aligned with the ROM output w_q (both visible 2 clocks after the issue)
        prod <= $signed({1'b0, u_q}) * $signed(w_q);
        // ---- running sum
        if (t3_v) facc <= (t3_j0 ? $signed(bias_q[24:0]) : facc) + prod;
        if (in_fire) sum[ch] <= sum_old + {6'd0, s_tdata ^ 8'h80};
        if (rq_ov && state == S_MEAN) xm[rq_otag] <= rq_y ^ 8'h80;
        if (rq_ov && state == S_FC)   res[rq_otag] <= rq_y;
    end

    always @(posedge clk) begin
        if (!rstn) begin
            state <= S_IN; ch <= 6'd0; first <= 1'b1; cnt <= 12'd0; mi <= 7'd0; got <= 7'd0;
            fo <= 6'd0; fj <= 6'd0; f_run <= 1'b0; oidx <= 6'd0;
            t1_v <= 1'b0; t2_v <= 1'b0; t3_v <= 1'b0; facc_v <= 1'b0; rq_v <= 1'b0;
            t1_j0 <= 1'b0; t1_jl <= 1'b0; t1_o <= 6'd0; t2_j0 <= 1'b0; t2_jl <= 1'b0; t2_o <= 6'd0; t3_j0 <= 1'b0; t3_jl <= 1'b0; t3_o <= 6'd0;
            wa <= 12'd0; ba <= 6'd0; facc_o <= 6'd0;
        end else begin
            rq_v <= 1'b0;
            t1_v <= 1'b0; t1_j0 <= 1'b0; t1_jl <= 1'b0;
            t2_v <= t1_v; t2_j0 <= t1_j0; t2_jl <= t1_jl; t2_o <= t1_o;
            t3_v <= t2_v; t3_j0 <= t2_j0; t3_jl <= t2_jl; t3_o <= t2_o;
            ba   <= t1_o;                                   // bias of the output that is in stage 1
            facc_v <= t3_v && t3_jl; facc_o <= t3_o;
            case (state)
                S_IN: if (in_fire) begin
                    ch <= ch + 6'd1;
                    if (ch == 6'd63) first <= 1'b0;
                    if (cnt == 12'd3135) begin
                        cnt <= 12'd0; state <= S_MEAN; mi <= 7'd0; got <= 7'd0;
                    end else cnt <= cnt + 12'd1;
                end
                S_MEAN: begin
                    if (mi != 7'd64) begin
                        rq_v <= 1'b1; rq_a <= mean_a; rq_m <= mean_mult; rq_e <= mean_e; rq_off <= 9'h180; // -128
                        rq_tag <= mi[5:0]; mi <= mi + 7'd1;
                    end
                    if (rq_ov) begin
                        got <= got + 7'd1;
                        if (got == 7'd63) begin state <= S_FC; fo <= 6'd0; fj <= 6'd0; f_run <= 1'b1; got <= 7'd0; end
                    end
                end
                S_FC: begin
                    if (f_run) begin
                        wa <= {fo, fj};
                        t1_v <= 1'b1; t1_j0 <= (fj == 6'd0); t1_jl <= (fj == 6'd63); t1_o <= fo;
                        if (fj == 6'd63) begin
                            fj <= 6'd0;
                            if (fo == 6'd35) f_run <= 1'b0; else fo <= fo + 6'd1;
                        end else fj <= fj + 6'd1;
                    end
                    if (facc_v) begin                       // final sum of one output -> requantiser
                        rq_v <= 1'b1; rq_a <= facc; rq_m <= fc_mult; rq_e <= fc_e; rq_off <= 9'd100; rq_tag <= facc_o;
                    end
                    if (rq_ov) begin
                        got <= got + 7'd1;
                        if (got == 7'd35) begin state <= S_OUT; oidx <= 6'd0; end
                    end
                end
                S_OUT: if (m_tready) begin
                    if (oidx == 6'd35) begin state <= S_IN; first <= 1'b1; ch <= 6'd0; end
                    else oidx <= oidx + 6'd1;
                end
            endcase
        end
    end

    assign m_tdata  = res[oidx];
    assign m_tvalid = (state == S_OUT);
    assign m_tlast  = (state == S_OUT) && (oidx == 6'd35);
endmodule

// ----------------------------------------------------------------------------
// shared requantiser: y = clamp( RDPOT( SRDHM(a, mult), e ) + off ), 6 clocks latency, tag travels along
// (same arithmetic as the tail of layers 1..5; acc*mult is split into two 25x17 DSP multiplies)
// ----------------------------------------------------------------------------
module l6_requant (
    input  wire        clk, input wire rstn,
    input  wire        v,
    input  wire [24:0] a,
    input  wire [30:0] mult,
    input  wire [4:0]  e,
    input  wire [8:0]  off,
    input  wire [5:0]  tag,
    output wire        ov,
    output wire [7:0]  y,
    output wire [5:0]  otag
);
    reg [6:0] vt [1:6];   // {valid, tag}
    integer i;
    always @(posedge clk) begin
        if (!rstn) for (i = 1; i <= 6; i = i + 1) vt[i] <= 7'd0;
        else begin
            vt[1] <= {v, tag};
            for (i = 2; i <= 6; i = i + 1) vt[i] <= vt[i-1];
        end
    end
    assign ov = vt[6][6];  assign otag = vt[6][5:0];

    reg signed [24:0] a_r;
    reg signed [16:0] mlo_r, mhi_r;
    reg [4:0]         e1;
    reg [8:0]         o1, o2, o3, o4, o5;
    always @(posedge clk) begin
        a_r <= a; mlo_r <= {1'b0, mult[15:0]}; mhi_r <= {2'b00, mult[30:16]}; e1 <= e;
        o1 <= off; o2 <= o1; o3 <= o2; o4 <= o3; o5 <= o4;
    end
    (* use_dsp = "yes" *) reg signed [41:0] plo;
    (* use_dsp = "yes" *) reg signed [41:0] phi;
    reg [4:0] e2;
    always @(posedge clk) begin plo <= a_r * mlo_r; phi <= a_r * mhi_r; e2 <= e1; end
    reg signed [25:0] x3;  reg [4:0] e3;
    wire signed [57:0] nsum = {phi, 16'd0} + {{16{plo[41]}}, plo} + 58'h000_0000_4000_0000;
    always @(posedge clk) begin x3 <= nsum[56:31]; e3 <= e2; end
    wire [25:0] mask = (26'd1 << e3) - 26'd1;
    reg signed [25:0] q4;  reg [25:0] rem4, thr4;  reg signed [25:0] r5;
    always @(posedge clk) begin
        q4   <= x3 >>> e3;
        rem4 <= x3[25:0] & mask;
        thr4 <= (mask >> 1) + {25'd0, x3[25]};
        r5   <= q4 + ((rem4 > thr4) ? 26'sd1 : 26'sd0);
    end
    wire signed [26:0] yv = {r5[25], r5} + {{18{o5[8]}}, o5};
    reg [7:0] y6;
    always @(posedge clk) y6 <= (yv > 27'sd127) ? 8'h7F : (yv < -27'sd128) ? 8'h80 : yv[7:0];
    assign y = y6;
endmodule
