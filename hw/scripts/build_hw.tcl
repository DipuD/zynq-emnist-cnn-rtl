# ============================================================================
# Builds (or rebuilds) the whole PL design for the MicroZed 7Z020 and exports the XSA.
#   vivado -mode batch -source hw/scripts/build_hw.tcl           (or double-click build_hw.bat)
# Re-running after editing rtl/layers/*.v re-synthesises and re-implements the existing project.
# Outputs:  hw/output/dnn_fpga.xsa   hw/output/utilization.rpt   hw/output/timing.rpt   sw/app_src/hw_addresses.h
# ============================================================================
set script_dir [file dirname [file normalize [info script]]]
set hw_dir     [file normalize [file join $script_dir ..]]
set repo_dir   [file normalize [file join $hw_dir ..]]
set proj_name  dnn_fpga
set proj_dir   [file join $hw_dir vivado]
set out_dir    [file join $hw_dir output]
file mkdir $out_dir

# board files shipped with the repo (so nobody has to install them)
set_param board.repoPaths [list [file join $hw_dir board_files]]

proc add_rtl {hw_dir} {
    set files [concat [glob -nocomplain [file join $hw_dir rtl *.v]] [glob -nocomplain [file join $hw_dir rtl layers *.v]]]
    foreach f $files { if {[llength [get_files -quiet $f]] == 0} { add_files -norecurse $f } }
    foreach f [glob -nocomplain [file join $hw_dir mem *.hex]] {
        if {[llength [get_files -quiet $f]] == 0} { add_files -norecurse $f }
    }
}

if {[file exists [file join $proj_dir $proj_name.xpr]]} {
    puts "== Project exists: reopening and rebuilding =="
    open_project [file join $proj_dir $proj_name.xpr]
    add_rtl $hw_dir
    update_compile_order -fileset sources_1
    catch {update_module_reference [get_ips -quiet]}
    catch {update_module_reference design_1_pl_layers_0_0}
    reset_run synth_1
} else {
    puts "== Creating project =="
    create_project $proj_name $proj_dir -part xc7z020clg400-1 -force
    set bp [lindex [get_board_parts -quiet *microzed_7020*] 0]
    if {$bp eq ""} { error "MicroZed board part not found in hw/board_files" }
    set_property board_part $bp [current_project]
    add_rtl $hw_dir
    update_compile_order -fileset sources_1

    create_bd_design design_1
    # ---- Processing system ----
    set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 processing_system7_0]
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
        -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps
    set_property -dict [list \
        CONFIG.PCW_USE_M_AXI_GP0 {1} \
        CONFIG.PCW_USE_S_AXI_HP0 {1} \
        CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
        CONFIG.PCW_EN_CLK0_PORT {1} \
        CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100}] $ps

    # ---- DMA (simple mode, 8-bit streams) ----
    set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma axi_dma_0]
    set_property -dict [list \
        CONFIG.c_include_sg {0} \
        CONFIG.c_sg_include_stscntrl_strm {0} \
        CONFIG.c_sg_length_width {20} \
        CONFIG.c_m_axi_mm2s_data_width {32} \
        CONFIG.c_m_axis_mm2s_tdata_width {8} \
        CONFIG.c_m_axi_s2mm_data_width {32} \
        CONFIG.c_s_axis_s2mm_tdata_width {8} \
        CONFIG.c_include_mm2s_dre {1} \
        CONFIG.c_include_s2mm_dre {1} \
        CONFIG.c_mm2s_burst_size {16} \
        CONFIG.c_s2mm_burst_size {16}] $dma

    # ---- GPIO: ch1 out = layer select, ch2 in = PL cycle counter ----
    set gpio [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio axi_gpio_0]
    set_property -dict [list \
        CONFIG.C_IS_DUAL {1} \
        CONFIG.C_GPIO_WIDTH {8}  CONFIG.C_ALL_OUTPUTS {1} \
        CONFIG.C_GPIO2_WIDTH {32} CONFIG.C_ALL_INPUTS_2 {1}] $gpio

    # ---- interconnects + reset ----
    set sc0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect smartconnect_0]
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] $sc0
    set sc1 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect smartconnect_1]
    set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $sc1
    set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset proc_sys_reset_0]

    # ---- the RTL layer block ----
    set pl [create_bd_cell -type module -reference pl_layers pl_layers_0]

    # clocks
    set clk [get_bd_pins processing_system7_0/FCLK_CLK0]
    connect_bd_net $clk \
        [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK] \
        [get_bd_pins processing_system7_0/S_AXI_HP0_ACLK] \
        [get_bd_pins axi_dma_0/s_axi_lite_aclk] [get_bd_pins axi_dma_0/m_axi_mm2s_aclk] [get_bd_pins axi_dma_0/m_axi_s2mm_aclk] \
        [get_bd_pins axi_gpio_0/s_axi_aclk] \
        [get_bd_pins smartconnect_0/aclk] [get_bd_pins smartconnect_1/aclk] \
        [get_bd_pins proc_sys_reset_0/slowest_sync_clk] \
        [get_bd_pins pl_layers_0/clk]
    # resets
    connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins proc_sys_reset_0/ext_reset_in]
    connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] \
        [get_bd_pins axi_dma_0/axi_resetn] [get_bd_pins axi_gpio_0/s_axi_aresetn] \
        [get_bd_pins smartconnect_0/aresetn] [get_bd_pins smartconnect_1/aresetn] [get_bd_pins pl_layers_0/rstn]
    # control path: PS GP0 -> DMA regs + GPIO
    connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] [get_bd_intf_pins smartconnect_0/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M00_AXI] [get_bd_intf_pins axi_dma_0/S_AXI_LITE]
    connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M01_AXI] [get_bd_intf_pins axi_gpio_0/S_AXI]
    # data path: DMA masters -> PS HP0 (DDR)
    connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins smartconnect_1/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] [get_bd_intf_pins smartconnect_1/S01_AXI]
    connect_bd_intf_net [get_bd_intf_pins smartconnect_1/M00_AXI] [get_bd_intf_pins processing_system7_0/S_AXI_HP0]
    # streams
    connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins pl_layers_0/s_axis]
    connect_bd_intf_net [get_bd_intf_pins pl_layers_0/m_axis]    [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]
    # layer select / cycle counter
    connect_bd_net [get_bd_pins axi_gpio_0/gpio_io_o]  [get_bd_pins pl_layers_0/sel]
    connect_bd_net [get_bd_pins pl_layers_0/cycles]    [get_bd_pins axi_gpio_0/gpio2_io_i]

    assign_bd_address
    validate_bd_design
    save_bd_design

    make_wrapper -files [get_files design_1.bd] -top
    add_files -norecurse [file join $proj_dir $proj_name.gen sources_1 bd design_1 hdl design_1_wrapper.v]
    set_property top design_1_wrapper [current_fileset]
    update_compile_order -fileset sources_1
}

# ---- synthesis / implementation / bitstream ----
launch_runs synth_1 -jobs 8
wait_on_runs synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "Synthesis failed - see $proj_dir/$proj_name.runs/synth_1/runme.log" }
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_runs impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "Implementation failed - see $proj_dir/$proj_name.runs/impl_1/runme.log" }

open_run impl_1
report_utilization    -file [file join $out_dir utilization.rpt]
report_timing_summary -file [file join $out_dir timing.rpt]
set wns [get_property STATS.WNS [get_runs impl_1]]
puts "== Worst negative slack: $wns ns =="

write_hw_platform -fixed -include_bit -force [file join $out_dir $proj_name.xsa]

# ---- keep the Vitis run configuration in sync: it programs the FPGA from its own copy of the bitstream ----
set bitf [glob -nocomplain [file join [get_property DIRECTORY [get_runs impl_1]] *.bit]]
if {$bitf ne ""} {
    file copy -force [lindex $bitf 0] [file join $out_dir $proj_name.bit]
    foreach d [list [file join $repo_dir sw vitis_ws dnn_bench _ide bitstream] \
                    [file join $repo_dir sw vitis_ws dnn_platform export dnn_platform hw]] {
        if {[file isdirectory $d]} {
            if {[catch {file copy -force [file join $out_dir $proj_name.bit] [file join $d $proj_name.bit]} e]} {
                puts "WARNING: could not update $d ($e)"
            } else { puts "bitstream copied to $d" }
        }
    }
}

# ---- export register addresses for the C code ----
if {[catch {
    open_bd_design [get_files design_1.bd]
    set fh [open [file join $repo_dir sw app_src hw_addresses.h] w]
    puts $fh "// generated by hw/scripts/build_hw.tcl - do not edit"
    puts $fh "#pragma once"
    foreach {pat macro} {SEG_axi_dma_0_Reg PL_DMA_BASE SEG_axi_gpio_0_Reg PL_GPIO_BASE} {
        set seg [get_bd_addr_segs /processing_system7_0/Data/$pat]
        puts $fh "#define $macro 0x[format %08X [get_property OFFSET $seg]]u"
    }
    close $fh
} err]} { puts "WARNING: could not export addresses ($err) - keeping default hw_addresses.h" }
puts "DONE: XSA in $out_dir   (WNS $wns ns)"
