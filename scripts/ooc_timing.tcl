# Out-of-context build of one module on the ZC702 part: real timing and resources.
#   vivado -mode batch -source scripts/ooc_timing.tcl -tclargs <repo> <top> <period_ns> [generic=value ...]
lassign $argv repo top period
set_param general.maxThreads 2
read_verilog [glob $repo/rtl/*.v]
set g {}
foreach kv [lrange $argv 3 end] { lappend g -generic $kv }
synth_design -top $top -part xc7z020clg484-1 -mode out_of_context {*}$g
create_clock -name clk -period $period [get_ports clk]
opt_design
place_design
phys_opt_design
route_design
report_utilization -file util.rpt
report_timing -max_paths 3 -file timing.rpt
puts "RESULT top=$top $g period=$period WNS=[get_property SLACK [get_timing_paths -delay_type max]] WHS=[get_property SLACK [get_timing_paths -delay_type min]]"
