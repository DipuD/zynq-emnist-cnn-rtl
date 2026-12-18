#!/usr/bin/env bash
# Simulate one layer slot with Verilator (Linux / WSL / macOS, no Vivado needed:  pip install verilator).
#   hw/scripts/sim_verilator.sh <slot 1..6> [image 0..7] [extra plusargs, e.g. +bp=0 +gaps=0]
set -e
SLOT=$1; IMG=${2:-0}; shift 2 2>/dev/null || true
case $SLOT in
 1) MOD=layer1_conv;   NIN=784;  NOUT=3136;;
 2) MOD=layer2_dwconv; NIN=3136; NOUT=3136;;
 3) MOD=layer3_conv;   NIN=3136; NOUT=6272;;
 4) MOD=layer4_dwconv; NIN=6272; NOUT=1568;;
 5) MOD=layer5_conv;   NIN=1568; NOUT=3136;;
 6) MOD=layer6_meanfc; NIN=3136; NOUT=36;;
 *) echo "usage: $0 <1..6> [image] [plusargs]"; exit 1;;
esac
HW=$(cd "$(dirname "$0")/.." && pwd)
OUT=$HW/output/sim_verilator/$MOD; mkdir -p "$OUT"; cd "$OUT"
cp "$HW"/mem/*.hex .                                   # the RTL reads its weights from the current directory
VL="verilator"; command -v verilator >/dev/null || VL="python3 -m verilator"
ROM=""; [ -f "$HW/rtl/layers/layer${SLOT}_rom.v" ] && ROM="$HW/rtl/layers/layer${SLOT}_rom.v"   # generated parameter ROM, if any
$VL --binary --timing -Wno-fatal -Wno-lint -Wno-style -Wno-WIDTH -Wno-MULTIDRIVEN -DLAYER_MOD=$MOD --top-module tb_layer -O3 \
    "$HW/rtl/layers/$MOD.v" $ROM "$HW/tb/tb_layer.sv" > build.log 2>&1 || { tail -30 build.log; exit 1; }
./obj_dir/Vtb_layer +in=L${SLOT}_in_img$IMG.hex +out=L${SLOT}_out_img$IMG.hex +nin=$NIN +nout=$NOUT "$@"
