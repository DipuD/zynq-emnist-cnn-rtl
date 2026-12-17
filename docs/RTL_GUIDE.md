# RTL guide – how to replace a layer

## 1. Where to insert RTL
Only the body of `hw/rtl/layers/layerN_*.v`, between `REPLACE FROM HERE` and `UNTIL HERE`. Ports must not change:

    clk, rstn (active low)
    s_tdata[7:0], s_tvalid, s_tready, s_tlast     input stream  (from DMA)
    m_tdata[7:0], m_tvalid, m_tready, m_tlast     output stream (to DMA)

Weights live inside your module (`$readmemh` of `hw/mem/L<n>_weights.hex`, bias, mult, shift; the header of the stub
shows the file names). Nothing else in the project needs editing.

## 2. Stream contract
- 8-bit AXI-Stream with full handshake (transfer when valid && ready).
- Tensor is int8 NHWC raster order (row, col, channel); `tlast` on the last byte.
- One input tensor in -> one output tensor out, then ready for the next image.
- Back-pressure must work; the testbench randomly stalls both sides.

## 3. Arithmetic (bit-exact with TFLM)
Per output value (reference: `model/ref_model.py`, constants in `hw/mem/layers.json`):

    acc = bias[oc] + sum(w * (x + input_offset))          // int32, worst case ~25 bits
    q   = MultiplyByQuantizedMultiplier(acc, mult[oc], shift[oc])   // gemmlowp, double rounding
    out = clamp(q + output_offset, -128, 127)             // fused ReLU is inside the clamp

Offsets: layer 1 input offset +1, layers 2-5 +128. SAME padding: taps outside the image add 0.
Multipliers are in [2^30, 2^31), shifts -3..-11 (right shifts only).

## 4. Simulate
    hw\scripts\sim_layer.bat 3 0            slot 3, golden image 0 (images 0..7)
    hw\scripts\sim_layer.bat 3 0 loopback   check the testbench with the unmodified stub

Prints `PASS ... latency ~X cycles` or the first mismatching bytes.

## 5. On the board
1. `build_hw.bat`; check `utilization.rpt` (DSP/LUT/BRAM) and `timing.rpt` (WNS >= 0 at 100 MHz).
2. Vitis: update platform, rebuild app.
3. `sw/app_src/pl_config.h`: bit (n-1) of `PL_MASK` sends slot n to the PL. `PL_VERIFY 1` also runs the ARM kernel and counts mismatches.
4. Run, note per-layer time and accuracy in `measurements/`.

## 6. Hints
- 220 DSP48E1 on the Z-7020, 1 MAC each. Report DSPs per layer; that is the point of the project.
- Slot 3 is 84% of the MACs and 81% of the time: 144 MACs/cycle (3x3x16) gives one output channel per cycle.
- If the 8-bit stream is the bottleneck, widen it in `build_hw.tcl` and all slot ports together (coordinate with the teammate).
- Chaining slots directly without DDR is a later step in `layer_router.v`.
