# Project status and teamwork guide (state: 17 Dec 2026)

Goal: run the TA's int8 `st_emnist_cnn` (28x28 -> 36 classes) on a Zynq-7000 and accelerate it with hand-written RTL in the PL.
Grading: 3 = PS-only + per-layer time analysis, 4 = FPGA accelerator + PS-PL communication explained, 5 = speedup/throughput, % resource use, design-choice analysis. Presentation 12 Jan (boards returned).

## 1. What is done
| Item | State |
|---|---|
| Vivado 2025.2 + Vitis 2025.2 on MicroZed 7Z020, JTAG, UART (COM, 115200) | working |
| PS-only tflite-micro benchmark (ARM Cortex-A9, per-layer timing with the global timer) | working: **98.4 ms/image (10.2 inf/s), 89/100 correct** |
| Bit-exact Python reference model of all layers (`model/ref_model.py`), checked against 800 real TFLM tensors, 0 mismatches | done |
| Golden data for RTL (`hw/mem/*.hex`: weights, bias, mult, shift, 8 test images in/out per layer) | done |
| PL infrastructure: PS7 -> AXI DMA (8-bit stream) -> `layer_router` -> 6 layer slots -> DMA -> DDR; AXI GPIO for slot select and a PL cycle counter | built, **timing met at 100 MHz (WNS +2.27 ns)**, 8% LUT, 6% FF, 2 BRAM, **0 of 220 DSP used** |
| Software hooks: TFLM op wrappers (`pl_ops.cc`) that send a layer to the PL when its bit is set in `PL_MASK`, optional ARM cross-check (`PL_VERIFY`) | working, loopback self-test PASS for all 6 slots (1001 PL cycles) |
| Layer slots, generic testbench, sim scripts | ready |
| **Slot 3 (Conv3) RTL** | **done and measured on the board**: 6,557 PL cycles (65.6 us), 121.9 us per call incl. DMA, 0 wrong bytes in 100 images x 6272 bytes. Whole network **98.4 ms -> 19.0 ms (5.2x, 52.6 inf/s)**, accuracy 89/100. 146 DSP (66%), 8.7k LUT, 9.4k FF, timing met (WNS +0.06 ns, tight). Raw output: `measurements/layer3_rtl.txt` |

## 2. Baseline per-layer time on the ARM (the target list)
| Slot | Layer | MACs | ARM time | share |
|---|---|---|---|---|
| 3 | CONV 3x3 16->32 on 14x14 | 903,168 | 79.5 ms | 81% |
| 5 | CONV 1x1 32->64 on 7x7 | 100,352 | 10.1 ms | 10% |
| 1 | CONV 3x3 s2 1->16 | 28,224 | 3.9 ms | 4% |
| 2 | DEPTHWISE 3x3 16 | 28,224 | 3.0 ms | 3% |
| 4 | DEPTHWISE 3x3 s2 32 | 14,112 | 1.5 ms | 1.5% |
| 6 | MEAN 7x7 + FC 64->36 | ~2,300 | 0.5 ms | 0.5% |
Quantize, softmax, dequantize (~20 us) stay on the ARM.

## 3. Plan we agreed
1. Implement layers in **RTL (Verilog)**, one at a time, biggest compute first, and benchmark after each one (PL cycles are printed, ARM time is measured).
2. Put as many layers in the PL as the 220 DSP48E1 allow (1 MAC per DSP; DSP48E1 cannot pack two int8 MACs).
3. Only if there is still headroom afterwards: pipeline between layers and try the dual-core idea (core 0 = first half, core 1 = second half).
Order: **3, 5, 1, 2, 4, 6**. Rough DSP plan for a streaming pipeline of ~6,300 cycles per image per stage: L3 144, L5 16, L1 5, L2 5, L4 3, FC 1 (+ ~12 for requantisation) = about 186 of 220. This is theory until we synthesise, and the real numbers go in the final presentation.

## 3b. The story we want to tell (agreed 26 Dec) - keep this order
1. **Raw RTL first**: every layer implemented as plain direct convolution (parallel MACs, no clever algorithm), each as a separate PL call through DDR (Grade 4). Balance the MAC counts so that every layer needs about 6.3k cycles (= the 1 byte/clock output of Conv3 on the 8-bit stream): Conv3 144, Conv5 16, Conv1 5, Dw2 5, Dw4 3, FC 1 -> about 180 of 220 DSP. Expect that it FITS. Record DSP/LUT/BRAM/timing of every layer.
2. **Chain the layers inside the PL** (no DDR between layers) -> removes the ~56 us DMA/cache overhead per call.
3. **Increase throughput: 16-bit stream** (2 bytes/clock). Every layer now has to do twice the work per clock -> roughly 2x the MACs (Conv3 alone ~288) -> **we hit the DSP wall** (220).
4. **Algorithms that give the same bit-exact output with fewer multiplications** (two MACs per DSP48E1 by packing, Winograd F(2x2,3x3) for the 3x3 convs, ...), each measured on its own: DSPs freed, timing, speedup.
Git: tag the state after every step (`v1-raw-all-layers`, `v2-chained`, `v3-16bit`, `v4-algo`), save reports and serial output in `measurements/`.

### Progress on the story (updated 27 Dec)
| Step | State | Result (100 images, 89/100 correct) |
|---|---|---|
| PS only | done | 98.4 ms, 10.2 inf/s |
| 1. Raw RTL, every layer its own DMA call (`v2-all-layers`) | **done, byte-exact on the board** | 515 us, 1,940 inf/s, 210 of 220 DSP (no DSP wall at this throughput) |
| 2. Chain the layers inside the PL (`v3-chain`, `PL_CHAIN 1`) | **done, byte-exact on the board** | 130.5 us, 7,661 inf/s (754x), PL latency 10,003 cycles |
| 2b. Overlap images (software pipelining, several DMA transfers in flight) | open | PL could do one image every 6,650 cycles (66.5 us) = ~15,000 inf/s |
| 3. 16-bit stream, hit the DSP wall | open | needs ~2x MACs per layer -> more than 220 DSP |
| 4. Algorithms (2 MACs per DSP, Winograd), bit exact | open | free DSPs, fit the 16-bit design |

## 4. How a layer is integrated (nothing else has to change)
```
DDR --DMA--> layer_router --sel--> [layerN_*.v]  --> layer_router --DMA--> DDR
```
* Your whole job is **one file**: `hw/rtl/layers/layerN_*.v`, body between the `REPLACE FROM HERE / UNTIL HERE` markers. Ports are fixed (8-bit AXI-Stream in and out, `clk`, `rstn`).
* Router, DMA, GPIO, block design, driver and TFLM glue already handle everything around it.
* The ARM sends the layer's input tensor (int8 NHWC bytes) to your module and expects the output tensor (int8 NHWC bytes, `tlast` on the last byte).
* Math is exactly TFLM's: `acc = bias + sum(w*(x+in_off))`, then gemmlowp requantisation with per-channel `mult/shift`, `+out_off`, clamp to int8. Details and constants: `docs/RTL_GUIDE.md`, `hw/mem/layers.json`, `model/ref_model.py`.

### Steps for one layer
1. `git pull`, create a branch: `git checkout -b layer3`.
2. Edit only your `layerN_*.v`. Weights via `$readmemh` from `hw/mem` (file names are in the stub header).
3. Simulate: `hw\scripts\sim_layer.bat N 0` (images 0..7). Must print `PASS`. It also prints the latency in cycles.
4. Rebuild hardware: `hw\scripts\build_hw.bat` (~10-15 min). Read `hw\output\utilization.rpt` (DSP/LUT/BRAM) and `timing.rpt` (WNS must be >= 0).
5. Vitis: right-click `dnn_platform` -> Update hardware specification (new XSA), build platform, build `dnn_bench`.
6. In `sw/app_src/pl_config.h` set your slot's bit in `PL_MASK` (bit 0 = slot 1, bit 2 = slot 3 -> 0x04, slot 5 -> 0x10, ...) and keep `PL_VERIFY 1`. Run and read the serial output: loopback test, "PL layer summary" (mismatches must be 0, PL cycles), ARM time of the layer vs before, accuracy must stay 89/100.
7. Save the printout in `measurements/` (e.g. `layer3_rtl.txt`), commit, push, open a pull request.

### Combining the work of two people
* Different layer files => no merge conflicts. The only shared files are `pl_config.h` (`PL_MASK`) and the generated `hw_addresses.h`; agree on who changes them, and after merging set `PL_MASK` to the OR of the finished slots.
* After merging, rebuild the hardware once with both layers inside and check total DSP use and timing.
* Both people need to build the same design to reproduce numbers: always rebuild the XSA after pulling RTL changes.

## 5. Facts that matter when writing the RTL
* Layer shapes (NHWC): L1 [28,28,1]->[14,14,16] stride 2; L2 dw [14,14,16]->same; L3 [14,14,16]->[14,14,32]; L4 dw [14,14,32]->[7,7,32] stride 2; L5 1x1 [7,7,32]->[7,7,64]; L6 mean over 7x7 then FC 64->36. SAME padding for 3x3.
* Activations after layer 1 have zero point -128, so `x+128` is unsigned 8 bit. Layer 1 input offset is +1.
* Requant multipliers are in [2^30, 2^31), shifts -3..-11. Design the accumulator for the worst case (L3 up to ~25 bits).
* Weights per layer: L3 4608, L5 2048, L1 144, dw layers 144/288 bytes. They fit in LUT/BRAM, no DDR access needed.
* L3 idea: line buffers (2 rows x 16 ch), 3x3x16 = 144 parallel MACs for one output channel per cycle, 32 cycles per output pixel -> ~6.3k cycles per image (~63 us at 100 MHz). Fewer MACs just trade DSPs for cycles; measure both and discuss the trade-off for grade 5.
* The 8-bit stream moves one byte per clock; slot 3 needs 3136 bytes in and 6272 out, which is fine compared to its compute time but matters once the other layers get fast.

## 6. Open points
* Real RTL for all six slots (nothing but stubs yet).
* Dual-core idea only after the PL layers are done and only if it measurably helps.
* Possible later step: chain slots directly in the PL (no DDR round trip) by changing `layer_router.v`.
* For the presentation: speedup per layer and total, DSP/LUT/BRAM %, timing, why PS-PL communication is done with AXI DMA (simple mode, 8-bit stream, HP port) and why the design choices were made.

## 7. Where things are
See `README.md` for the layout, `docs/VITIS_SETUP.md` for the Vitis project setup, `docs/RTL_GUIDE.md` for the stream contract and arithmetic, `measurements/arm_ps_only_baseline.txt` for the first baseline run.


### Update 28 Dec: overlapped images (step 2b)
Firmware only, same bitstream as v3-chain. 67.1 us per image, 14,902 inf/s, 1,466x vs ARM only, wrong_bytes=0 against the one-at-a-time pass (measurements/chain_pipelined.txt). The PL is now the limit (Conv3 moves 6,272 bytes per image over the 8-bit stream). Next: 16-bit stream.
