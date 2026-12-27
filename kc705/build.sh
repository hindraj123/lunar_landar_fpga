#!/bin/sh
# Builds the KC705 bitstream <build directory>/top.bit with openXC7. Does not touch the board.
#   kc705/build.sh <build directory> [clock divider=10: clock = 1000 MHz / divider] [seed=1]
# Fails, without a bitstream, if the clock speed is not reached.
set -e
[ -n "$1" ] || { sed -n 2,4p "$0"; exit 2; }
mkdir -p "$1"; dir=$(cd "$1" && pwd); cd "$(dirname "$0")/.."; repo=$(pwd)
div=${2:-10} seed=${3:-1} mhz=$((1000 / ${2:-10}))
[ $((mhz * div)) = 1000 ] || { echo "the clock must be a whole number of MHz"; exit 2; }
. "${OPENXC7:-$HOME/opt/openxc7}/export.sh"
part=xc7k325tffg900-2 db=${CHIPDB:-$NEXTPNR_XILINX_DIR/chipdb}/xc7k325tffg900.bin
[ -f "$db" ] || { echo "chip database $db not found"; exit 1; }
rm -f "$dir/top.fasm" "$dir/top.bit"

sh kc705/fw/build.sh "$dir/firmware.hex" $mhz
src=""
for m in mac pe opt_lane optimizer dnn_engine control accel cordic physics physics_rom lander_accel replay lander_axi; do
    src="$src $repo/rtl/$m.v"
done
# In the build directory, where soc.v finds firmware.hex
(cd "$dir" && yosys -q -l synth.log -p "read_verilog $src $repo/kc705/VexRiscv_Lite.v $repo/kc705/replay_ram.v $repo/kc705/soc.v $repo/kc705/top.v;
    chparam -set CLOCK_DIV $div top;
    synth_xilinx -flatten -abc9 -arch xc7 -top top; write_json top.json; stat -tech xilinx") > "$dir/synth.out" 2>&1 \
    || { tail "$dir/synth.out"; exit 1; }
echo "synthesis done"
nextpnr-xilinx --chipdb "$db" --xdc kc705/kc705.xdc --json "$dir/top.json" --fasm "$dir/top.fasm" --freq $mhz \
    --seed $seed --report "$dir/report.json" $PNR_ARGS > "$dir/pnr.log" 2>&1 \
    || { grep -E 'ERROR|Max frequency' "$dir/pnr.log" | tail -5; rm -f "$dir/top.fasm"; exit 1; }
grep 'Max frequency' "$dir/pnr.log" | tail -1
fpga-as --prjxray_db_path="$PRJXRAY_DB_DIR/kintex7" --part $part "$dir/top.fasm" > "$dir/top.bit.tmp"
mv "$dir/top.bit.tmp" "$dir/top.bit"
echo "$dir/top.bit"
