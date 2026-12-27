#!/bin/sh
# Views of the design like Vivado's, for reading only; the bitstream comes from build.sh.
#   kc705/netlist.sh <build directory>
#   netlist.html      schematics of all modules in one page: open it in a browser
#   netlist.v         synthesized netlist of Xilinx cells with the module hierarchy kept
#   utilization.txt   resources of each module, as a tree
# Needs Node; fetches the layout library elkjs into the build directory the first time.
set -e
[ -n "$1" ] || { sed -n 2,7p "$0"; exit 2; }
mkdir -p "$1"; dir=$(cd "$1" && pwd); cd "$(dirname "$0")/.."; repo=$(pwd)
sh kc705/fw/build.sh "$dir/firmware.hex"
src=""
for m in mac pe opt_lane optimizer dnn_engine control accel cordic physics physics_rom lander_accel replay lander_axi; do
    src="$src $repo/rtl/$m.v"
done
src="$src $repo/kc705/VexRiscv_Lite.v $repo/kc705/replay_ram.v $repo/kc705/soc.v $repo/kc705/top.v"
cd "$dir"
yosys -q -l netlist.log -p "read_verilog $src; synth_xilinx -abc9 -arch xc7 -top top;
    write_verilog -noattr netlist.v; tee -q -o stat.json stat -json" > netlist.out 2>&1 &
synth=$!
yosys -q -p "read_verilog $src; read_verilog -lib +/xilinx/cells_sim.v +/xilinx/cells_xtra.v; hierarchy -top top -purge_lib;
    proc; opt; memory_collect; opt_clean; write_json rtl.json" > elaborated.out 2>&1 || { tail elaborated.out; exit 1; }
[ -d node_modules/elkjs ] || npm install --prefix . --no-audit --no-fund --ignore-scripts elkjs@0.12.2 > npm.out 2>&1 || { tail npm.out; exit 1; }
wait $synth || { tail netlist.out; exit 1; }
python3 "$repo/kc705/utilization.py" stat.json > utilization.txt
node "$repo/kc705/schematic.mjs" rtl.json stat.json "$dir/node_modules/elkjs" netlist.html
echo "$dir/netlist.html"
