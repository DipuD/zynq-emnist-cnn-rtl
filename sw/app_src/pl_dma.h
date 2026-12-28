// Minimal register-level driver for the AXI DMA (simple mode) + layer-select GPIO.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace pl {
constexpr int kSlots = 6;
constexpr int kChain = 6;                     // select value of the chain mode (whole network in the PL)
bool init();                                  // reset DMA, returns false on failure
// Sends in_len bytes through layer slot `slot` (0..5) or through the whole chain (slot = kChain), receives out_len bytes.  Returns 0 on success.
// pl_cycles (optional) = clock cycles counted by the PL from first input beat to last output beat.
int run(int slot, const int8_t* in, size_t in_len, int8_t* out, size_t out_len, uint32_t* pl_cycles = nullptr);
const char* last_error();

// ---- pipelined (overlapped) chain transfers: several images in flight, the ARM does not wait for each result ----
bool pipe_begin();                                           // chain select, DMA reset, S2MM armed for the first result
int  pipe_submit(const int8_t* in, size_t in_len);           // start sending one image (waits only for the previous MM2S)
int  pipe_collect(int8_t* out, size_t out_len);              // wait for the oldest result, copy it, re-arm S2MM
void pipe_end();                                             // DMA reset
}
