#!/bin/sh
# Compiles the RISC-V program to a hex file for the RAM in soc.v.
#   kc705/fw/build.sh <output.hex> [clock MHz=100] [directory of main.c and its headers=sw]
# Needs Homebrew llvm and lld.
set -e
[ -n "$1" ] || { sed -n 2,4p "$0"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); src=${3:-$here/../../sw}
llvm=${LLVM:-$(brew --prefix llvm)/bin} lld=${LLD:-$(brew --prefix lld)/bin/ld.lld}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
for f in "$src/main.c" "$here/../../sw/lander.c" "$here/runtime.c" "$here/start.S"; do
    "$llvm/clang" --target=riscv32-unknown-elf -march=rv32im -mabi=ilp32 -mno-relax -Os -Wall -ffreestanding \
        -fno-builtin -DCLOCK_MHZ=${2:-100} -I"$here" -I"$here/../../sw" -c "$f" -o "$tmp/$(basename "$f").o"
done
"$lld" -T "$here/link.ld" "$tmp"/*.o -o "$tmp/fw.elf"
"$llvm/llvm-objcopy" -O binary "$tmp/fw.elf" "$tmp/fw.bin"
python3 - "$tmp/fw.bin" "$1" <<'P'
import sys
b = open(sys.argv[1], "rb").read()
b += bytes(-len(b) % 4)
with open(sys.argv[2], "w") as f:
    for i in range(0, len(b), 4):
        f.write("%08x\n" % int.from_bytes(b[i:i + 4], "little"))
print("firmware: %d bytes" % len(b))
P
