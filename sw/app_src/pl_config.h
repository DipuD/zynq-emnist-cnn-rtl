// ============================================================================
//  PL layer configuration - EDIT THIS FILE to choose what runs in the FPGA.
//  Slot numbers:  0 = Conv1   1 = Depthwise2   2 = Conv3   3 = Depthwise4   4 = Conv5   5 = Mean+FC
//  (they match the RTL files hw/rtl/layers/layer1_conv.v ... layer6_meanfc.v)
// ============================================================================
#pragma once

// 1 = CHAIN mode: the whole network (Conv1 ... Mean+FC) runs inside the PL, layers connected directly with AXI-Stream.
//     ONE DMA transfer per image (784 bytes in, 36 bytes out).  PL_MASK is ignored in this mode.
// 0 = every layer in PL_MASK is its own DMA round trip through DDR (slot mode).
#ifndef PL_CHAIN
#define PL_CHAIN 1
#endif

// 1 = after the normal benchmark, run a SECOND pass with overlapped images (needs PL_CHAIN=1, PL_VERIFY=0):
//     the ARM keeps up to PL_PIPE_DEPTH images in the PL pipeline at once (image k+1 enters layer 1 while image k is
//     in layer 2 ...).  Results are compared byte by byte with the ones of the first pass.
#ifndef PL_PIPE
#define PL_PIPE 1
#endif
// images in flight beyond the one being submitted (2 = results of image k are collected when image k+2 is submitted)
#ifndef PL_PIPE_DEPTH
#define PL_PIPE_DEPTH 2
#endif

// Bit k = 1  ->  the layer of slot k is computed by the PL (via DMA) instead of the ARM.
//   e.g. 0x04 = only Conv3 in PL,  0x14 = Conv3 + Conv5.   0x00 = everything on the ARM (baseline).
#ifndef PL_MASK
#define PL_MASK 0x3F
#endif

// 1 = debug mode: the ARM kernel ALSO runs, the PL result is compared byte by byte with it and any
//     mismatch is printed.  The (correct) ARM result is used, so accuracy stays 89/100 while you debug RTL.
// 0 = real mode: only the PL result is used (this is the mode for the final benchmark).
#ifndef PL_VERIFY
#define PL_VERIFY 0
#endif

// Slots that are still the empty loopback stub in the RTL: at start-up the program pushes test bytes
// through them to check the DMA path.  CLEAR the bit of a slot once you put real RTL in it.
#ifndef PL_LOOPBACK_TEST_MASK
#define PL_LOOPBACK_TEST_MASK 0x00
#endif

// number of test images used for the benchmark (1..100)
#ifndef NUM_IMAGES_USED
#define NUM_IMAGES_USED 100
#endif
