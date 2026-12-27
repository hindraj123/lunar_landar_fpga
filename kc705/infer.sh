#!/bin/sh
# Lands with the network trained on the FPGA and shows it in the terminal. Runs on this
# computer with the exact integer model; the board is not needed and nothing is trained.
#   kc705/infer.sh [landings=100] [seed=777] [landings drawn=3] [log=kc705/build/train_50mhz_seed0.log]
set -e
case "$1" in -h|--help) sed -n 2,4p "$0"; exit;; esac
here=$(cd "$(dirname "$0")" && pwd)
for v in "${1:-100}" "${2:-777}" "${3:-3}"; do
    case "$v" in *[!0-9]*) sed -n 2,4p "$0"; exit 2;; esac
done
[ "${1:-100}" -gt 0 ] || { echo "at least 1 landing"; exit 2; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"; [ -t 1 ] && printf "\033[?25h"' EXIT; trap 'exit 130' INT
c++ -std=c++17 -O3 -w -DHIDDEN=64 "$here/infer.cpp" -o "$tmp/infer"
[ -t 1 ] && printf '\033[?25l'
"$tmp/infer" "${4:-$here/build/train_50mhz_seed0.log}" "${1:-100}" "${2:-777}" "${3:-3}"
