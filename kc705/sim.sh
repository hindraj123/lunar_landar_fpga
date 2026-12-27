#!/bin/sh
# Simulates the KC705 system, processor included (soc_tb.cpp), with Verilator.
#   kc705/sim.sh <build directory> [episodes=10] [eps=32768] [replay_log2=14] [eval_episodes=3]
set -e
[ -n "$1" ] || { sed -n 2,3p "$0"; exit 2; }
mkdir -p "$1"; dir=$(cd "$1" && pwd); cd "$(dirname "$0")/.."; repo=$(pwd)
episodes=${2:-10} eps=${3:-32768} log2=${4:-14} evals=${5:-3} div=4
mkdir -p "$dir/sw"; cp sw/main.c "$dir/sw/"        # main.c with shorter runs than sw/dqn.h and sw/eval.h
python3 scripts/assemble.py programs/dqn.asm "$dir/sw/dqn.h" H=64 EPISODES=$episodes EPS0=$eps
python3 scripts/assemble.py programs/eval.asm "$dir/sw/eval.h" H=64 EPISODES=$evals
sh kc705/fw/build.sh "$dir/firmware.hex" 100 "$dir/sw"
src=""
for m in mac pe opt_lane optimizer dnn_engine control accel cordic physics physics_rom lander_accel replay lander_axi; do
    src="$src $repo/rtl/$m.v"
done
verilator --cc --exe --build -j 0 -O3 -Wno-fatal -Wno-lint -CFLAGS "-O3 -DHIDDEN=64" --top-module soc \
    -GREPLAY_LOG2=$log2 -GUART_DIV=$div "-GFIRMWARE=\"$dir/firmware.hex\"" -Mdir "$dir/obj" $src \
    "$repo/kc705/VexRiscv_Lite.v" "$repo/kc705/replay_ram.v" "$repo/kc705/soc.v" "$repo/kc705/soc_tb.cpp" \
    > "$dir/build.log" 2>&1 || { tail -30 "$dir/build.log"; exit 1; }
"$dir/obj/Vsoc" "$dir/run" $episodes $eps $log2 $evals $div
