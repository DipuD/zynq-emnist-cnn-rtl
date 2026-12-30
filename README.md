# dnn_fpga – EMNIST CNN on Zynq-7000 (MicroZed 7Z020), layer by layer in RTL

Course 1DT109. The int8 `st_emnist_cnn` (28x28 input, 36 classes) runs with tflite-micro on the ARM.
Each convolution/FC layer can be **replaced by a hand-written Verilog module in the PL** without touching
anything else. Slots without RTL are empty loopback stubs and the ARM keeps computing those layers.
**Status: the whole network runs in the PL as ONE chained DMA transfer per image (v3-chain): 130.5 us per image, 7,661 inferences/s, 754x faster than the ARM only, byte-exact on the board.** All six layers are RTL (v2-all-layers: 515 us when every layer is its own DMA call). Next: overlap images (software pipelining), then a wider stream and algorithms (see docs/PROJECT_STATUS.md).

    DDR --AXI DMA (8-bit stream)--> layer_router --> [ slot 1..6 ] --> layer_router --AXI DMA--> DDR
                                        ^ sel (AXI GPIO)             cycles counter -> AXI GPIO

## Results so far (MicroZed 7Z020, PL clock 100 MHz, 100 test images)

| Configuration | Time / image | Images/s | Speedup | Accuracy | Conv3 time | PL resources |
|---|---|---|---|---|---|---|
| PS only (ARM Cortex-A9, tflite-micro) | 98.4 ms | 10.2 | 1.0x | 89/100 | 79,453 us | - |
| Conv3 in the PL (RTL) | 19.0 ms | 52.6 | 5.2x | 89/100 | 121.9 us (PL compute 65.6 us = 6,557 cycles, rest is DMA/cache overhead) | 146 DSP (66%), 8.7k LUT (16%), 9.4k FF (9%), 2 BRAM, WNS +0.06 ns |
| Conv3 + Conv5 in the PL | 9.04 ms | 110.6 | 10.9x | 89/100 | 121.9 us | 180 DSP (82%), 9.8k LUT (18%), 9.9k FF (9%), 2 BRAM, WNS +1.03 ns |
| Conv1 + Conv3 + Conv5 in the PL (all convs) | 5.24 ms | 190.7 | 18.8x | 89/100 | 121.8 us | 191 DSP (87%), 10.5k LUT (20%), 10.4k FF (10%), 2 BRAM, WNS +1.20 ns |
| ALL 6 layers in the PL (raw RTL) | 0.516 ms | 1,940 | 191x | 89/100 | 121.6 us | 210 DSP (95%), 15.6k LUT (29%), 19.3k FF (18%), 3 BRAM, WNS +0.52 ns |
| CHAIN: all 6 layers connected inside the PL, 1 DMA call per image | 0.1305 ms | 7,661 | 754x | 89/100 | - | 210 DSP (95%), 15.7k LUT (29%), 19.3k FF (18%), 3 BRAM, WNS +0.31 ns |
| **CHAIN + overlapped images (up to 3 images in the PL pipeline, firmware only)** | **0.0671 ms** | **14,902** | **1,466x** | 89/100 | - | same hardware as CHAIN (210 DSP, 95%) |

Per-layer time (us), ARM only -> with RTL layers (PL cycles at 100 MHz):

| Layer | PS only | Conv3 | Conv3+5 | Conv1+3+5 | **All 6** | PL cycles | PL compute | DMA/cache overhead |
|---|---|---|---|---|---|---|---|---|
| Quantize | 4.2 | 4.5 | 4.5 | 3.7 | 4.3 | (ARM) | | |
| Conv1 3x3 s2 1->16 | 3,860 | 3,860 | 3,859 | 61 | **61** | 3,222 | 32 us | 29 us |
| Depthwise2 | 2,982 | 2,982 | 2,983 | 2,983 | **71** | 3,420 | 34 us | 37 us |
| Conv3 3x3 16->32 | 79,453 | 122 | 122 | 122 | **122** | 6,559 | 66 us | 56 us |
| Depthwise4 s2 | 1,492 | 1,492 | 1,492 | 1,492 | **106** | 6,843 | 68 us | 38 us |
| Conv5 1x1 32->64 | 10,082 | 10,030 | 63 | 63 | **63** | 3,185 | 32 us | 31 us |
| Mean + FC | 502 | 502 | 502 | 502 | **72** | 5,558 | 56 us | 16 us |
| Softmax / Dequant | 15.6 | 15.6 | 15.6 | 15.6 | 15.6 | (ARM) | | |
| **Total** | **98,392** | **19,010** | **9,042** | **5,243** | **516** | 28,787 | 288 us | ~210 us |

Raw serial outputs: `measurements/ps_only_baseline_repo_build.txt`, `measurements/layer3_rtl.txt`, `layer3_5_rtl.txt`, `layer1_3_5_rtl.txt`, `all_layers_rtl.txt`, `chain_rtl.txt`.
Chain mode (v3): one image = 130.5 us = 108.7 us PL call (100 us PL chain latency = 10,003 cycles, 8.7 us DMA/cache) + 3.7 us quantize + 14.1 us softmax + 1.3 us dequantize (ARM). In simulation a new image leaves the chain every 6,650 cycles (66.5 us) when images overlap, so the PL alone could do about 15,000 images/s; the ARM part (about 19 us) and the DMA handling would be the next limits.

## Layer slots (one file each, one person per file => no merge conflicts)

| Slot | File (`hw/rtl/layers/`) | Op | In bytes | Out bytes | MACs | ARM time (-> PL) |
|---|---|---|---|---|---|---|
| 1 | `layer1_conv.v` (**done**) | CONV 3x3 s2, 1->16 | 784 | 3136 | 28,224 | 3.9 ms -> 0.06 ms |
| 2 | `layer2_dwconv.v` (**done**) | DEPTHWISE 3x3, 16 | 3136 | 3136 | 28,224 | 3.0 ms -> 0.07 ms |
| 3 | `layer3_conv.v` (**done**) | CONV 3x3, 16->32 | 3136 | 6272 | 903,168 | 79.5 ms -> 0.12 ms |
| 4 | `layer4_dwconv.v` (**done**) | DEPTHWISE 3x3 s2, 32 | 6272 | 1568 | 14,112 | 1.5 ms -> 0.11 ms |
| 5 | `layer5_conv.v` (**done**) | CONV 1x1, 32->64 | 1568 | 3136 | 100,352 | 10.0 ms -> 0.06 ms |
| 6 | `layer6_meanfc.v` (**done**) | MEAN 7x7 + FC 64->36 | 3136 | 36 | 2,304+ | 0.5 ms -> 0.07 ms |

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


## Step 3 and 4: 16-bit stream, DSP wall, two MACs per DSP (Conv3, synthesis + simulation)

The 8-bit stream moves 1 byte per clock, so Conv3 (6,272 output bytes per image) takes 6,272+ clocks. With a 16-bit stream it must
produce two output channels per clock. Measured with out-of-context synthesis on the XC7Z020 (220 DSP48E1):

| Conv3 version | Stream | Multipliers asked for | DSP48E1 | LUTs | Latency (sim) |
|---|---|---|---|---|---|
| 8-bit (on the board today) | 1 B/clk | 144 + 2 | 146 | | 6,558 cycles |
| 16-bit raw (`layer3_conv16.v`) | 2 B/clk | 288 + 4 = 292 | **220 (100 %, the wall)** | 13,768 | 3,294 cycles |
| 16-bit packed (`layer3_conv16p.v`) | 2 B/clk | 144 + 4 | **148 (67 %)** | 9,893 | 3,295 cycles |

* Raw 16-bit: the tool fills all 220 DSPs and builds the other ~72 multipliers from LUTs. The other five layers need ~66 more DSPs, so the full chain cannot be built this way.
* Packed: both output channels of a pair multiply the same input byte, so one DSP48E1 computes `x*w_even + (x*w_odd)<<16` and the two halves are separated in fabric. Bit exact, same speed, 72 fewer DSPs.
* Files: `measurements/conv3_16bit_raw_synth.txt`, `measurements/conv3_16bit_packed_synth.txt`. Not run on the board (the rest of the chain is still 8 bit).
