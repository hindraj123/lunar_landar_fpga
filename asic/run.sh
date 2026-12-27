#!/bin/sh
# Chip layout of one block. Needs Docker (on a Mac: brew install colima docker; colima start) and LibreLane:
#   python3 -m venv ~/librelane-venv && . ~/librelane-venv/bin/activate && pip install librelane==3.1.0
#
#   asic/run.sh pe           make the layout (the first run also downloads the tools and the PDK)
#   asic/run.sh pe magic     open the last layout in Magic
#   asic/run.sh pe klayout   open the last layout in KLayout
# Results: asic/<block>/runs/<run>/final/ (gds/, mag/, metrics.csv)
set -e
[ -n "$1" ] || { sed -n 2,9p "$0"; exit 2; }
cd "$(dirname "$0")/.."                # the container sees the current directory: start at the repo
config=asic/$1/config.yaml
[ -f "$config" ] || { echo "no $config"; exit 2; }
tty=""; [ -t 0 ] || tty="--docker-no-tty"      # no terminal: script or background run
case "$2" in
    "")      python3 -m librelane $tty --dockerized "$config" ;;
    magic)   python3 -m librelane $tty --dockerized --last-run --flow OpenInMagic "$config" ;;
    klayout) python3 -m librelane $tty --dockerized --last-run --flow OpenInKLayout "$config" ;;
    *)       echo "unknown viewer $2"; exit 2 ;;
esac
