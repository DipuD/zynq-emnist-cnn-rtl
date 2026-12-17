# dnn_fpga – EMNIST CNN on Zynq-7000 (MicroZed 7Z020), layer by layer in RTL

Course 1DT109. The int8 `st_emnist_cnn` (28x28 input, 36 classes) runs with tflite-micro on the ARM.
Each convolution/FC layer can be **replaced by a hand-written Verilog module in the PL** without touching
anything else. Start state: every slot is an empty loopback stub, the ARM still computes everything.

    DDR --AXI DMA (8-bit stream)--> layer_router --> [ slot 1..6 ] --> layer_router --AXI DMA--> DDR
                                        ^ sel (AXI GPIO)             cycles counter -> AXI GPIO

## Layer slots (one file each, one person per file => no merge conflicts)

| Slot | File (`hw/rtl/layers/`) | Op | In bytes | Out bytes | MACs | ARM time |
|---|---|---|---|---|---|---|
| 1 | `layer1_conv.v`   | CONV 3x3 s2, 1->16   | 784  | 3136 | 28,224  | 3.9 ms |
| 2 | `layer2_dwconv.v` | DEPTHWISE 3x3, 16    | 3136 | 3136 | 28,224  | 3.0 ms |
| 3 | `layer3_conv.v`   | CONV 3x3, 16->32     | 3136 | 6272 | 903,168 | 79.8 ms |
| 4 | `layer4_dwconv.v` | DEPTHWISE 3x3 s2, 32 | 6272 | 1568 | 14,112  | 1.5 ms |
| 5 | `layer5_conv.v`   | CONV 1x1, 32->64     | 1568 | 3136 | 100,352 | 10.0 ms |
| 6 | `layer6_meanfc.v` | MEAN 7x7 + FC 64->36 | 3136 | 36   | 2,304+  | 0.5 ms |

Baseline (PS only): 98.7 ms/image, 89/100 correct (`measurements/`). Softmax and (de)quantize stay on the ARM.

## Quick start
1. **Hardware:** double-click `hw\scripts\build_hw.bat` (10-15 min). Needs Vivado 2025.2 at
   `C:\AMDDesignTools\2025.2` (else set env var `VIVADO_BIN`). Result: `hw\output\dnn_fpga.xsa`,
   `utilization.rpt`, `timing.rpt`, `build.log`.
2. **Software:** follow `docs/VITIS_SETUP.md`.
3. Run on the board (115200 baud). With all stubs: loopback PASS for slots 1..6 and 89/100 correct.

## Implementing a layer
See `docs/RTL_GUIDE.md`. Short version:
1. edit only your `hw/rtl/layers/layerN_*.v` (between the REPLACE markers),
2. simulate: `hw\scripts\sim_layer.bat N 0` (compares with the golden output of the real model),
3. rebuild hardware, update platform in Vitis,
4. set your slot's bit in `PL_MASK` in `sw/app_src/pl_config.h`, run, compare time and accuracy.

## Layout
    hw/rtl/          pl_layers.v (top), layer_router.v, layers/layerN_*.v   <- YOUR FILES
    hw/mem/          golden weights/inputs/outputs as hex + layers.json
    hw/tb/           tb_layer.sv generic testbench
    hw/scripts/      build_hw.tcl/.bat, sim_layer.bat
    hw/board_files/  MicroZed board definition
    sw/app_src/      ARM benchmark app, PL driver, TFLM op wrappers, pl_config.h
    sw/third_party/  minimal tflite-micro copy
    sw/vitis_files/  UserConfig.cmake, lscript.ld for the Vitis app
    model/           python bit-exact reference model + exporters
    measurements/    results
    docs/            guides
