`timescale 1ns / 1ps
// 16-bit stream testbench: same golden byte files as tb_layer.sv, two bytes per beat (byte0 low).
// nin / nout are in BYTES (must be even).  Back-pressure and input gaps as in tb_layer.sv.
module tb_layer16;
    reg clk = 0, rstn = 0;
    always #5 clk = ~clk;
    reg [7:0] mem_in  [0:8191];
    reg [7:0] mem_exp [0:8191];
    string in_file, out_file;
    integer nin, nout, gaps, bp;
    reg  [15:0] s_tdata;  reg s_tvalid;  wire s_tready;  reg s_tlast;
    wire [15:0] m_tdata;  wire m_tvalid; reg  m_tready;  wire m_tlast;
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
        if (!$value$plusargs("gaps=%d", gaps)) gaps = 1;
        if (!$value$plusargs("bp=%d", bp)) bp = 1;
        $readmemh(in_file, mem_in);
        $readmemh(out_file, mem_exp);
        s_tvalid = 0; s_tdata = 0; s_tlast = 0; m_tready = 0;
        repeat (10) @(posedge clk);
        rstn = 1;
        repeat (5) @(posedge clk);
        i = 0; started = 0;
        while (i < nin/2) begin
            @(posedge clk); #1;
            if (gaps && ($random & 3) == 0) begin s_tvalid = 0; end
            else begin
                s_tvalid = 1; s_tdata = {mem_in[2*i+1], mem_in[2*i]}; s_tlast = (i == nin/2 - 1);
                @(negedge clk);
                if (s_tready) i = i + 1;
            end
        end
        @(posedge clk); #1; s_tvalid = 0; s_tlast = 0;
    end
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
            if (o < nout/2) begin
                if (m_tdata !== {mem_exp[2*o+1], mem_exp[2*o]}) begin
                    errors = errors + 1;
                    if (errors <= 10) $display("MISMATCH at beat %0d: got %04h expected %02h%02h", o, m_tdata, mem_exp[2*o+1], mem_exp[2*o]);
                end
            end
            if ((o == nout/2 - 1) !== (m_tlast === 1'b1)) begin
                errors = errors + 1; $display("TLAST wrong at beat %0d (tlast=%b)", o, m_tlast);
            end
            o = o + 1;
            if (o == nout/2) last_cyc = cyc;
        end
    end
    initial begin #200000000; $display("TIMEOUT: only %0d of %0d beats", o, nout/2); $finish; end
    initial begin
        wait (o >= nout/2 && nout > 0);
        repeat (50) @(posedge clk);
        if (o != nout/2) begin errors = errors + 1; $display("EXTRA beats: got %0d expected %0d", o, nout/2); end
        if (errors == 0) $display("PASS: %0d bytes match (%0d beats). latency ~%0d cycles", nout, nout/2, last_cyc - first_cyc);
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule
