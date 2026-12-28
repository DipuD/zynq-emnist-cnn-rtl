#include "pl_dma.h"
#include <stdio.h>
#include <string.h>
#include "xil_io.h"
#include "xil_cache.h"
#include "hw_addresses.h"

namespace {
// AXI DMA register offsets (PG021, direct register mode)
constexpr uint32_t MM2S_DMACR = 0x00, MM2S_DMASR = 0x04, MM2S_SA = 0x18, MM2S_LEN = 0x28;
constexpr uint32_t S2MM_DMACR = 0x30, S2MM_DMASR = 0x34, S2MM_DA = 0x48, S2MM_LEN = 0x58;
constexpr uint32_t CR_RS = 1u << 0, CR_RESET = 1u << 2;
constexpr uint32_t SR_HALTED = 1u << 0, SR_IDLE = 1u << 1, SR_ERR_MASK = 0x70u, SR_IOC = 1u << 12;
// GPIO: channel 1 data (out) = slot select, channel 2 data (in) = PL cycle counter
constexpr uint32_t GPIO_SEL = 0x00, GPIO_CYC = 0x08;

constexpr size_t kBuf = 8192;
alignas(64) int8_t g_in[kBuf];
alignas(64) int8_t g_out[kBuf];
const char* g_err = "";

inline uint32_t rd(uint32_t off) { return Xil_In32(PL_DMA_BASE + off); }
inline void wr(uint32_t off, uint32_t v) { Xil_Out32(PL_DMA_BASE + off, v); }

bool reset_channels() {
  wr(MM2S_DMACR, CR_RESET);
  wr(S2MM_DMACR, CR_RESET);
  for (int i = 0; i < 100000; i++)
    if (!(rd(MM2S_DMACR) & CR_RESET) && !(rd(S2MM_DMACR) & CR_RESET)) return true;
  g_err = "DMA reset timeout";
  return false;
}
}  // namespace

namespace pl {
bool init() { return reset_channels(); }
const char* last_error() { return g_err; }

int run(int slot, const int8_t* in, size_t in_len, int8_t* out, size_t out_len, uint32_t* pl_cycles) {
  if (slot < 0 || slot > kChain) { g_err = "bad slot"; return -1; }
  if (in_len > kBuf || out_len > kBuf) { g_err = "tensor too large for DMA buffer"; return -2; }
  Xil_Out32(PL_GPIO_BASE + GPIO_SEL, (uint32_t)slot);

  memcpy(g_in, in, in_len);
  memset(g_out, 0, out_len);
  Xil_DCacheFlushRange((UINTPTR)g_in, (in_len + 63) & ~63u);
  Xil_DCacheFlushRange((UINTPTR)g_out, (out_len + 63) & ~63u);   // push stale lines out so they cannot overwrite the DMA data later

  // clear done flags, start both channels (S2MM first so no output beat is lost)
  wr(MM2S_DMASR, SR_IOC); wr(S2MM_DMASR, SR_IOC);
  wr(MM2S_DMACR, rd(MM2S_DMACR) | CR_RS);
  wr(S2MM_DMACR, rd(S2MM_DMACR) | CR_RS);
  wr(S2MM_DA, (uint32_t)(UINTPTR)g_out);
  wr(S2MM_LEN, (uint32_t)out_len);
  wr(MM2S_SA, (uint32_t)(UINTPTR)g_in);
  wr(MM2S_LEN, (uint32_t)in_len);

  // wait for both channels to finish
  uint32_t guard = 0;
  while (true) {
    uint32_t sm = rd(MM2S_DMASR), ss = rd(S2MM_DMASR);
    if ((sm | ss) & SR_ERR_MASK) { g_err = "DMA error flag set"; reset_channels(); return -3; }
    if ((sm & SR_IOC) && (ss & SR_IOC)) break;
    if (++guard > 20000000u) { g_err = "timeout (PL did not consume/produce the expected bytes)"; reset_channels(); return -4; }
  }
  uint32_t got = rd(S2MM_LEN);
  Xil_DCacheInvalidateRange((UINTPTR)g_out, (out_len + 63) & ~63u);
  if (pl_cycles) *pl_cycles = Xil_In32(PL_GPIO_BASE + GPIO_CYC);
  if (got != out_len) { g_err = "PL produced a different number of bytes than expected"; return -5; }
  memcpy(out, g_out, out_len);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Pipelined chain mode.  MM2S and S2MM are independent simple-mode channels: MM2S streams the next image in while
// S2MM is armed for the oldest result.  One input buffer is enough (an image is copied only after the previous
// MM2S transfer completed), one output buffer is enough (the result is copied out before S2MM is re-armed).
// ------------------------------------------------------------------------------------------------
namespace {
bool g_mm2s_busy = false;
size_t g_pipe_out_len = 0;
void s2mm_arm(size_t out_len) {
  wr(S2MM_DMASR, SR_IOC);
  wr(S2MM_DA, (uint32_t)(UINTPTR)g_out);
  wr(S2MM_LEN, (uint32_t)out_len);
}
}  // namespace

bool pipe_begin() {
  if (!reset_channels()) return false;
  Xil_Out32(PL_GPIO_BASE + GPIO_SEL, (uint32_t)kChain);
  memset(g_out, 0, sizeof g_out);
  Xil_DCacheFlushRange((UINTPTR)g_out, sizeof g_out);
  Xil_DCacheInvalidateRange((UINTPTR)g_out, sizeof g_out);
  g_mm2s_busy = false;
  g_pipe_out_len = 36;
  wr(S2MM_DMACR, rd(S2MM_DMACR) | CR_RS);
  wr(MM2S_DMACR, rd(MM2S_DMACR) | CR_RS);
  s2mm_arm(g_pipe_out_len);                    // armed first so that no output beat is lost
  return true;
}

int pipe_submit(const int8_t* in, size_t in_len) {
  if (in_len > kBuf) { g_err = "tensor too large for DMA buffer"; return -2; }
  if (g_mm2s_busy) {                           // previous image must be fully accepted by the PL before the buffer is reused
    uint32_t guard = 0;
    while (!(rd(MM2S_DMASR) & SR_IOC)) {
      if (rd(MM2S_DMASR) & SR_ERR_MASK) { g_err = "DMA error flag set (MM2S)"; return -3; }
      if (++guard > 20000000u) { g_err = "timeout waiting for MM2S (pipeline stalled)"; return -4; }
    }
  }
  memcpy(g_in, in, in_len);
  Xil_DCacheFlushRange((UINTPTR)g_in, (in_len + 63) & ~63u);
  wr(MM2S_DMASR, SR_IOC);
  wr(MM2S_SA, (uint32_t)(UINTPTR)g_in);
  wr(MM2S_LEN, (uint32_t)in_len);
  g_mm2s_busy = true;
  return 0;
}

int pipe_collect(int8_t* out, size_t out_len) {
  uint32_t guard = 0;
  while (!(rd(S2MM_DMASR) & SR_IOC)) {
    if (rd(S2MM_DMASR) & SR_ERR_MASK) { g_err = "DMA error flag set (S2MM)"; return -3; }
    if (++guard > 40000000u) { g_err = "timeout waiting for a result (S2MM)"; return -4; }
  }
  uint32_t got = rd(S2MM_LEN);
  Xil_DCacheInvalidateRange((UINTPTR)g_out, (out_len + 63) & ~63u);
  memcpy(out, g_out, out_len);
  s2mm_arm(out_len);                           // ready for the next result
  if (got != out_len) { g_err = "PL produced a different number of bytes than expected"; return -5; }
  return 0;
}

void pipe_end() { reset_channels(); g_mm2s_busy = false; }
}  // namespace pl
