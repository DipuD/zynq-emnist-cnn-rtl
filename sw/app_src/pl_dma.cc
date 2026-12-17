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
  if (slot < 0 || slot >= kSlots) { g_err = "bad slot"; return -1; }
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
}  // namespace pl
