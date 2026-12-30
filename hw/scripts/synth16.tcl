# Out-of-context synthesis of one 16-bit layer to read its resource use (no block design, no bitstream).
#   vivado -mode batch -source scripts/synth16.tcl -tclargs layer3_conv16
set top [lindex $argv 0]
if {$top eq ""} { set top layer3_conv16 }
set here [file dirname [file normalize [info script]]]
set rtl  [file normalize $here/../rtl]
set files [list $rtl/layers16/$top.v]
foreach f {layer3_rom.v layer5_rom.v layer1_rom.v layer2_rom.v layer4_rom.v} {
    if {[file exists $rtl/layers/$f]} { lappend files $rtl/layers/$f }
}
read_verilog $files
set_param general.maxThreads 4
synth_design -top $top -part xc7z020clg400-1 -mode out_of_context
create_clock -period 10 -name clk [get_ports clk]
file mkdir $here/../output
report_utilization -file $here/../output/${top}_util.txt
report_utilization
puts "DSP48E1 used by $top: see output/${top}_util.txt   (chip has 220)"
