#!/bin/sh
# Simulates the complete system (tb/axi_loop.cpp) with Verilator.
#   scripts/sim_axi.sh <build directory> [hidden=64] [episodes=10] [eps=32768] [seed=0] [replay_log2=17] [eval_episodes=3]
set -e
[ -n "$1" ] || { sed -n 2,3p "$0"; exit 2; }
mkdir -p "$1"; dir=$(cd "$1" && pwd); cd "$(dirname "$0")/.."; repo=$(pwd)
hidden=${2:-64} episodes=${3:-10} eps=${4:-32768} seed=${5:-0} log2=${6:-17} evals=${7:-3}
python3 scripts/assemble.py programs/dqn.asm "$dir/dqn.hex" H=$hidden EPISODES=$episodes EPS0=$eps
python3 scripts/assemble.py programs/eval.asm "$dir/eval.hex" H=$hidden EPISODES=$evals
src=""
for m in mac pe opt_lane optimizer dnn_engine control accel cordic physics physics_rom lander_accel replay lander_axi; do
    src="$src $repo/rtl/$m.v"
done
verilator --cc --exe --build -j 0 -O3 -Wno-fatal -Wno-lint -CFLAGS "-O3 -DHIDDEN=$hidden" --top-module lander_axi \
    -GREPLAY_LOG2=$log2 -Mdir "$dir/obj" $src "$repo/tb/axi_loop.cpp" "$repo/sw/lander.c" > "$dir/build.log" 2>&1 \
    || { tail -30 "$dir/build.log"; exit 1; }
"$dir/obj/Vlander_axi" "$dir/dqn.hex" "$dir/eval.hex" $episodes $eps $seed $log2 $evals
