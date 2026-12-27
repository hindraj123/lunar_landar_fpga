# Complete KC705 design: MicroBlaze + rtl/lander_axi.v + DDR3, bitstream and hardware file for Vitis.
#   vivado -mode batch -source scripts/build_kc705.tcl -tclargs <repo> <build directory> [1g|2g] [check]
# 1g: board with the MT8JTF12864HZ DDR3 module, 2g: with the MT4KTF25664HZ (see the label on the module).
# check: stop after validating the block design (needs no license for the XC7K325T).
# Registers at 0x43C00000, UART at 0x40600000, replay buffer at 0x80000000 (DDR3), MicroBlaze program
# in 128 KB of block RAM. MicroBlaze and accelerator run at 100 MHz, the DDR3 controller at 200 MHz.
lassign $argv repo build mem mode
if {$mem eq ""} { set mem 1g }
if {$mem ni {1g 2g}} { error "memory must be 1g or 2g" }
set ddr [expr {$mem eq "2g" ? "ddr3_sdram_2g" : "ddr3_sdram"}]
create_project lander $build -part xc7k325tffg900-2 -force
set_property board_part xilinx.com:kc705:part0:1.7 [current_project]
foreach f [glob $repo/rtl/*.v] {
    # earlier acting-only engine, not part of this design
    if {[file tail $f] ni {act_engine.v pe_bank.v}} { add_files -norecurse $f }
}
update_compile_order -fileset sources_1

create_bd_design system
# DDR3 controller; its 200 MHz user clock also feeds the 100 MHz clock of everything else
create_bd_cell -type ip -vlnv xilinx.com:ip:mig_7series mig
apply_bd_automation -rule xilinx.com:bd_rule:mig_7series -config "Board_Interface $ddr" [get_bd_cells mig]
apply_bd_automation -rule xilinx.com:bd_rule:board -config {Board_Interface "reset"} [get_bd_pins mig/sys_rst]
create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz clk
set_property -dict [list CONFIG.PRIM_SOURCE No_buffer CONFIG.PRIM_IN_FREQ 200 \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ 100 CONFIG.USE_RESET true CONFIG.USE_LOCKED true] [get_bd_cells clk]
connect_bd_net [get_bd_pins mig/ui_clk] [get_bd_pins clk/clk_in1]
connect_bd_net [get_bd_pins mig/ui_clk_sync_rst] [get_bd_pins clk/reset]
foreach {name clock} {rst100 clk/clk_out1 rst200 mig/ui_clk} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset $name
    set_property CONFIG.C_EXT_RST_WIDTH 4 [get_bd_cells $name]
    connect_bd_net [get_bd_pins $clock] [get_bd_pins $name/slowest_sync_clk]
    connect_bd_net [get_bd_pins mig/ui_clk_sync_rst] [get_bd_pins $name/ext_reset_in]
    connect_bd_net [get_bd_pins clk/locked] [get_bd_pins $name/dcm_locked]
}
connect_bd_net [get_bd_pins rst200/peripheral_aresetn] [get_bd_pins mig/aresetn]

# MicroBlaze with local memory and debug module
create_bd_cell -type ip -vlnv xilinx.com:ip:microblaze:11.0 mb
apply_bd_automation -rule xilinx.com:bd_rule:microblaze -config {local_mem "128KB" ecc "None" cache "None" \
    debug_module "Debug Only" axi_periph "Enabled" axi_intc "0" clk "/clk/clk_out1 (100 MHz)"} [get_bd_cells mb]
set_property -dict [list CONFIG.C_USE_HW_MUL 2 CONFIG.C_USE_DIV 1 CONFIG.C_USE_BARREL 1] [get_bd_cells mb]

# UART and accelerator
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite uart
apply_board_connection -board_interface rs232_uart -ip_intf uart/UART -diagram system
set_property CONFIG.C_BAUDRATE 115200 [get_bd_cells uart]
create_bd_cell -type module -reference lander_axi lander
foreach slave {uart/S_AXI lander/s_axi} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
        -config {Master "/mb (Periph)" Clk "/clk/clk_out1 (100 MHz)"} [get_bd_intf_pins $slave]
}
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect ddr_bus
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_MI 1 CONFIG.NUM_CLKS 2] [get_bd_cells ddr_bus]
connect_bd_net [get_bd_pins clk/clk_out1] [get_bd_pins ddr_bus/aclk]
connect_bd_net [get_bd_pins mig/ui_clk] [get_bd_pins ddr_bus/aclk1]
connect_bd_net [get_bd_pins rst100/peripheral_aresetn] [get_bd_pins ddr_bus/aresetn]
connect_bd_intf_net [get_bd_intf_pins lander/m_axi] [get_bd_intf_pins ddr_bus/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ddr_bus/M00_AXI] [get_bd_intf_pins mig/S_AXI]

assign_bd_address
foreach {space name offset} {mb/Data *lander* 0x43C00000 mb/Data *uart* 0x40600000 lander/m_axi *mig* 0x80000000} {
    set seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces $space] -filter "NAME =~ $name"]
    if {[llength $seg] != 1} { error "address segment $name in $space: found '$seg'" }
    set_property offset $offset $seg
}
validate_bd_design
save_bd_design
foreach s [get_bd_addr_segs -of_objects [get_bd_addr_spaces]] {
    puts "ADDRESS $s [get_property OFFSET $s] [get_property RANGE $s]"
}
foreach r {rst100 rst200} {
    if {[get_property CONFIG.C_EXT_RESET_HIGH [get_bd_cells $r]] != 1} { error "$r: reset polarity is wrong" }
}
if {$mode eq "check"} { puts "RESULT block design valid"; return }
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
