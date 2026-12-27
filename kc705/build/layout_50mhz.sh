#!/bin/bash
# Same place and route as the 100 MHz run (seed 1, 100 MHz effort), real clock 50 MHz.
set -e
cd /Users/hindrajprakashmali/lunar_landar_fpga
d=/private/tmp/claude-501/s/267730521435/scratchpad/b50f
. "$HOME/opt/openxc7/export.sh"
nextpnr-xilinx --chipdb "$HOME/opt/openxc7/chipdb/xc7k325tffg900.bin" --xdc kc705/kc705.xdc --json $d/top.json \
  --fasm $d/top.fasm --freq 100 --seed 1 --timing-allow-fail --report $d/report.json > $d/pnr.log 2>&1 || { grep ERROR $d/pnr.log | tail -5; exit 1; }
python3 -c "import json;f=json.load(open('$d/report.json'))['fmax']['clk']['achieved'];print('fmax %.2f MHz, need 50'%f);assert f>=50"
fpga-as --prjxray_db_path="$PRJXRAY_DB_DIR/kintex7" --part xc7k325tffg900-2 $d/top.fasm > $d/top.bit.tmp
mv $d/top.bit.tmp $d/top.bit; ls -l $d/top.bit
