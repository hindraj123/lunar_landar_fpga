# Complete ZC702 design: Zynq processor + rtl/lander_axi.v, bitstream and hardware file for Vitis.
#   vivado -mode batch -source scripts/build_zc702.tcl -tclargs <repo> <build directory>
# Registers at 0x43C00000 (M_AXI_GP0), replay buffer through S_AXI_HP0, clock FCLK_CLK0 = 100 MHz.
# Needs the ZC702 board files, which set up the DDR3 and the UART.
lassign $argv repo build
create_project lander $build -part xc7z020clg484-1 -force
set boards [get_board_parts -quiet xilinx.com:zc702:part0:*]
if {$boards eq ""} { error "ZC702 board files not found: install them from the Vivado Store" }
set_property board_part [lindex [lsort $boards] end] [current_project]
foreach f [glob $repo/rtl/*.v] {
    # earlier acting-only engine, not part of this design
    if {[file tail $f] ni {act_engine.v pe_bank.v}} { add_files -norecurse $f }
}
update_compile_order -fileset sources_1

create_bd_design system
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "1"} $ps
set_property -dict [list CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ 100 CONFIG.PCW_USE_M_AXI_GP0 1 \
    CONFIG.PCW_USE_S_AXI_HP0 1 CONFIG.PCW_S_AXI_HP0_DATA_WIDTH 64] $ps
create_bd_cell -type module -reference lander_axi lander
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Master "/ps7/M_AXI_GP0" Clk "/ps7/FCLK_CLK0 (100 MHz)"} [get_bd_intf_pins lander/s_axi]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Master "/lander/m_axi" Clk "/ps7/FCLK_CLK0 (100 MHz)"} [get_bd_intf_pins ps7/S_AXI_HP0]
set regs [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data] -filter {NAME =~ *lander*}]
set_property offset 0x43C00000 $regs
validate_bd_design
save_bd_design
make_wrapper -files [get_files system.bd] -top -import
set_property top system_wrapper [current_fileset]

set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "build failed, see $build/lander.runs" }
open_run impl_1
report_utilization -hierarchical -file $build/util.rpt
report_timing_summary -file $build/timing.rpt
report_power -file $build/power.rpt
set wns [get_property SLACK [get_timing_paths -delay_type max]]
set whs [get_property SLACK [get_timing_paths -delay_type min]]
puts "RESULT WNS=$wns WHS=$whs"
if {$wns < 0 || $whs < 0} { puts "WARNING: timing not met, do not trust results from this bitstream" }
write_hw_platform -fixed -include_bit -force $build/lander.xsa
