`timescale 1ns / 1ps
// Generic testbench for one layer slot.  Streams a hex input tensor in, compares the output stream with the
// golden hex file and checks tlast.  Random back-pressure on the output and optional gaps on the input
// make sure the handshake is implemented correctly.
//   xvlog -sv -d LAYER_MOD=layer3_conv  rtl/layers/layer3_conv.v tb/tb_layer.sv
//   xsim ... -testplusarg in=mem/L3_in_img0.hex -testplusarg out=mem/L3_out_img0.hex -testplusarg nin=3136 -testplusarg nout=6272
// (hw/scripts/sim_layer.bat does all of this:  sim_layer.bat 3 0)
module tb_multi;
    reg clk = 0, rstn = 0;
    always #5 clk = ~clk;                       // 100 MHz

    reg [7:0] mem_in  [0:65535];
    reg [7:0] mem_exp [0:65535];
    string in_file, out_file;
    integer nin, nout, gaps, loopback, bp, per;

    reg  [7:0] s_tdata;  reg s_tvalid;  wire s_tready;  reg s_tlast;
    wire [7:0] m_tdata;  wire m_tvalid; reg  m_tready;  wire m_tlast;

    `LAYER_MOD dut (.clk(clk), .rstn(rstn),
        .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready), .s_tlast(s_tlast),
        .m_tdata(m_tdata), .m_tvalid(m_tvalid), .m_tready(m_tready), .m_tlast(m_tlast));

    integer i, o, errors, cyc, first_cyc, last_cyc;
    reg started;

    initial begin
        if (!$value$plusargs("in=%s", in_file))  in_file  = "in.hex";
        if (!$value$plusargs("out=%s", out_file)) out_file = "out.hex";
        if (!$value$plusargs("nin=%d", nin))   nin = 784;
        if (!$value$plusargs("nout=%d", nout)) nout = 3136;
        if (!$value$plusargs("gaps=%d", gaps)) gaps = 1;            // 1 = random gaps on input
        if (!$value$plusargs("bp=%d", bp)) bp = 1;             // 0 = output always ready, 1 = random back-pressure
        if (!$value$plusargs("per=%d", per)) per = 6272;
        if (!$value$plusargs("loopback=%d", loopback)) loopback = 0; // 1 = expect output == input (stub test)
        $readmemh(in_file, mem_in);
        if (loopback) begin nout = nin; for (i = 0; i < nin; i = i + 1) mem_exp[i] = mem_in[i]; end
        else $readmemh(out_file, mem_exp);
        s_tvalid = 0; s_tdata = 0; s_tlast = 0; m_tready = 0;
        repeat (10) @(posedge clk);
        rstn = 1;
        repeat (5) @(posedge clk);
        // ---- drive input ----
        i = 0; started = 0;
        while (i < nin) begin
            @(posedge clk); #1;
            if (gaps && ($random & 3) == 0) begin s_tvalid = 0; end
            else begin
                s_tvalid = 1; s_tdata = mem_in[i]; s_tlast = (i == nin - 1);
                // handshake completes at the next clock edge if tready is high
                @(negedge clk);
                if (s_tready) i = i + 1;
                else begin end
            end
        end
        @(posedge clk); #1; s_tvalid = 0; s_tlast = 0;
    end

    // ---- sink with random back-pressure + checking ----
    initial begin
        o = 0; errors = 0; cyc = 0; first_cyc = 0; last_cyc = 0;
        wait (rstn);
        forever begin
            @(posedge clk); #1;
            m_tready = bp ? (($random & 3) != 0) : 1'b1;
        end
    end
    always @(posedge clk) if (rstn) begin
        cyc <= cyc + 1;
        if (s_tvalid && s_tready && !started) begin started <= 1; first_cyc <= cyc; end
        if (m_tvalid && m_tready) begin
            if (o < nout) begin
                if (m_tdata !== mem_exp[o]) begin
                    errors = errors + 1;
                    if (errors <= 10) $display("MISMATCH at byte %0d: got %0d expected %0d", o, $signed(m_tdata), $signed(mem_exp[o]));
                end
            end
            if (((o % per) == per-1) !== (m_tlast === 1'b1)) begin
                errors = errors + 1; $display("TLAST wrong at output byte %0d (tlast=%b)", o, m_tlast);
            end
            o = o + 1;
            if (o == nout) last_cyc = cyc;
        end
    end

    initial begin
        #200000000;                                           // 200 ms safety timeout
        $display("TIMEOUT: only %0d of %0d output bytes received", o, nout);
        $finish;
    end
    // finish when all outputs are seen (+ a few cycles to catch extra bytes)
    initial begin
        wait (o >= nout && nout > 0);
        repeat (50) @(posedge clk);
        if (o != nout) begin errors = errors + 1; $display("EXTRA output bytes: got %0d expected %0d", o, nout); end
        if (errors == 0) $display("PASS: %0d bytes match.  latency ~%0d cycles (first input beat to last output byte)", nout, last_cyc - first_cyc);
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule
