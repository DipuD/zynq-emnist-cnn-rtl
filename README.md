# dnn_fpga – EMNIST CNN on Zynq-7000 (MicroZed 7Z020), layer by layer in RTL

Course 1DT109. The int8 `st_emnist_cnn` (28x28 input, 36 classes) runs with tflite-micro on the ARM.
Each convolution/FC layer can be **replaced by a hand-written Verilog module in the PL** without touching
anything else. Slots without RTL are empty loopback stubs and the ARM keeps computing those layers.
**Status: slot 3 (Conv3, 81% of the ARM time) is implemented and verified on the board; the other slots are open.**

    DDR --AXI DMA (8-bit stream)--> layer_router --> [ slot 1..6 ] --> layer_router --AXI DMA--> DDR
                                        ^ sel (AXI GPIO)             cycles counter -> AXI GPIO

## Results so far (MicroZed 7Z020, PL clock 100 MHz, 100 test images)

| Configuration | Time / image | Images/s | Speedup | Accuracy | Conv3 time | PL resources |
|---|---|---|---|---|---|---|
| PS only (ARM Cortex-A9, tflite-micro) | 98.4 ms | 10.2 | 1.0x | 89/100 | 79,453 us | - |
| **Conv3 in the PL (RTL)** | **19.0 ms** | **52.6** | **5.2x** | 89/100 | **121.9 us** (PL compute 65.6 us = 6,557 cycles, rest is DMA/cache overhead) | 146 DSP (66%), 8.7k LUT (16%), 9.4k FF (9%), 2 BRAM, WNS +0.06 ns |

Per-layer time (us), ARM only -> with Conv3 in the PL:

| Layer | PS only | Conv3 in PL |
|---|---|---|
| Quantize | 4.2 | 4.5 |
| Conv1 3x3 s2 | 3,860 | 3,860 |
| Depthwise2 | 2,982 | 2,982 |
| **Conv3 3x3 16->32** | **79,453** | **122** |
| Depthwise4 | 1,492 | 1,492 |
| Conv5 1x1 | 10,082 | 10,030 |
| Mean | 480 | 480 |
| FC / Softmax / Dequant | 37 | 37 |
| **Total** | **98,392** | **19,010** |

Raw serial outputs: `measurements/ps_only_baseline_repo_build.txt`, `measurements/layer3_rtl.txt`.
Next layers by remaining time: Conv5 (10.0 ms = 53%), Conv1 (20%), Depthwise2 (16%), Depthwise4 (8%), Mean+FC (2.5%).

## Layer slots (one file each, one person per file => no merge conflicts)

| Slot | File (`hw/rtl/layers/`) | Op | In bytes | Out bytes | MACs | ARM time (-> PL) |
|---|---|---|---|---|---|---|
| 1 | `layer1_conv.v`   | CONV 3x3 s2, 1->16   | 784  | 3136 | 28,224  | 3.9 ms |
| 2 | `layer2_dwconv.v` | DEPTHWISE 3x3, 16    | 3136 | 3136 | 28,224  | 3.0 ms |
| 3 | `layer3_conv.v` (**done**) | CONV 3x3, 16->32 | 3136 | 6272 | 903,168 | 79.5 ms -> 0.12 ms |
| 4 | `layer4_dwconv.v` | DEPTHWISE 3x3 s2, 32 | 6272 | 1568 | 14,112  | 1.5 ms |
| 5 | `layer5_conv.v`   | CONV 1x1, 32->64     | 1568 | 3136 | 100,352 | 10.0 ms |
| 6 | `layer6_meanfc.v` | MEAN 7x7 + FC 64->36 | 3136 | 36   | 2,304+  | 0.5 ms |

Baseline (PS only): 98.4 ms/image, 89/100 correct (`measurements/`). Softmax and (de)quantize stay on the ARM.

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
