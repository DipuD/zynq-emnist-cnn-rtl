// PS (+ optional PL) DNN benchmark on the MicroZed (Cortex-A9, bare metal).
// Which layers run in the FPGA is chosen in pl_config.h.  Output goes to UART1 (COM port, 115200 8N1).
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <stdint.h>

#include "xil_cache.h"
#include "xil_io.h"
#include "xtimer_config.h"   // COUNTS_PER_SECOND (global timer = CPU clock / 2)

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/micro/debug_log.h"
#include "tensorflow/lite/micro/micro_time.h"

#include "pl_config.h"
#include "pl_dma.h"
#include "pl_ops.h"
#include "st_emnist_cnn/model_data.hh"
#include "inputs_all.h"

// ---- Cortex-A9 global timer, read directly (the xiltimer API returns 0 in this BSP) ----
#define GTC_BASE 0xF8F00200u
typedef uint64_t Ticks;
static inline Ticks now() {
  uint32_t hi, lo, hi2;
  do { hi = Xil_In32(GTC_BASE + 4); lo = Xil_In32(GTC_BASE); hi2 = Xil_In32(GTC_BASE + 4); } while (hi != hi2);
  return ((uint64_t)hi << 32) | lo;
}
#define TICKS_PER_S ((double)(COUNTS_PER_SECOND))
static double us(uint64_t t) { return 1e6 * (double)t / TICKS_PER_S; }

// ---- hooks required by TFLM ----
extern "C" void DebugLog(const char* format, va_list args) { vprintf(format, args); }
int DebugVsnprintf(char* buffer, size_t buf_size, const char* format, va_list vlist) { return vsnprintf(buffer, buf_size, format, vlist); }
namespace tflite { namespace micro {
uint32_t ticks_per_second() { return (uint32_t)(COUNTS_PER_SECOND); }
uint32_t GetCurrentTimeTicks() { return (uint32_t)now(); }
}}

// ---- per-layer profiler ----
#define MAX_EVENTS 16
class TickProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override { uint32_t h = n_ < MAX_EVENTS ? n_++ : MAX_EVENTS - 1; tag_[h] = tag; start_[h] = now(); return h; }
  void EndEvent(uint32_t h) override { ticks_[h] = now() - start_[h]; }
  void Reset() { n_ = 0; }
  uint32_t n_ = 0; const char* tag_[MAX_EVENTS]; Ticks start_[MAX_EVENTS]; uint64_t ticks_[MAX_EVENTS];
};

static uint8_t tensor_arena[64 * 1024] __attribute__((aligned(16)));
static TickProfiler profiler;
static uint64_t sum_ticks[MAX_EVENTS];
#define DO_PIPE (PL_PIPE && PL_CHAIN && !PL_VERIFY)
#if DO_PIPE
static int8_t g_ref[NUM_IMAGES_USED][36];     // results of the normal (one image at a time) pass = reference for the overlapped pass
#endif

// push test bytes through the slots that are still empty stubs: checks DMA + routing + cycle counter
static void loopback_test() {
  static int8_t a[1000], b[1000];
  for (int i = 0; i < 1000; i++) a[i] = (int8_t)(i * 7 + 3);
  for (int k = 0; k < pl::kSlots; k++) {
    if (!((PL_LOOPBACK_TEST_MASK >> k) & 1) || ((PL_MASK >> k) & 1)) continue;
    memset(b, 0, sizeof b);
    uint32_t cyc = 0;
    int e = pl::run(k, a, 1000, b, 1000, &cyc);
    bool ok = (e == 0) && memcmp(a, b, 1000) == 0;
    printf("loopback slot %d: %s  (PL cycles %u)%s%s\r\n", k, ok ? "PASS" : "FAIL", (unsigned)cyc, e ? "  err: " : "", e ? pl::last_error() : "");
  }
}

int main(void) {
  Xil_Out32(GTC_BASE + 8, Xil_In32(GTC_BASE + 8) | 1u);   // enable global timer
  Xil_DCacheEnable();
  Xil_ICacheEnable();
  printf("\r\n=== DNN benchmark (Cortex-A9 + PL layers) PL_CHAIN=%d PL_MASK=0x%02X PL_VERIFY=%d ===\r\n", PL_CHAIN, PL_MASK, PL_VERIFY);
  printf("timer ticks/s = %lu\r\n", (unsigned long)(COUNTS_PER_SECOND));
  if (!pl::init()) { printf("PL DMA init failed: %s\r\n", pl::last_error()); return 1; }
  loopback_test();

  const tflite::Model* model = tflite::GetModel(st_mnistv1_28_tfs_int8_tflite);
  tflite::MicroMutableOpResolver<9> r;
  r.AddConv2D(plops::Conv2D());
  r.AddDepthwiseConv2D(plops::DepthwiseConv2D());
  r.AddMean(plops::Mean());
  r.AddFullyConnected(plops::FullyConnected());
  r.AddDequantize(); r.AddQuantize(); r.AddRelu(); r.AddRelu6(); r.AddSoftmax();

  tflite::MicroInterpreter interp(model, r, tensor_arena, sizeof(tensor_arena), nullptr, &profiler);
  if (interp.AllocateTensors() != kTfLiteOk) { printf("AllocateTensors FAILED\r\n"); return 1; }
  printf("arena used: %u bytes\r\n", (unsigned)interp.arena_used_bytes());

  TfLiteTensor* in = interp.input(0);
  TfLiteTensor* out = interp.output(0);
  int n_ev = 0, correct = 0;
  uint64_t total_ticks = 0;

  for (int i = 0; i < NUM_IMAGES_USED; i++) {
    memcpy(in->data.data, g_images[i], in->bytes);
    profiler.Reset();
    Ticks t0 = now();
    if (interp.Invoke() != kTfLiteOk) { printf("Invoke FAILED (image %d)\r\n", i); return 1; }
    total_ticks += now() - t0;
#if DO_PIPE
    memcpy(g_ref[i], plops::last_chain_result(), 36);
#endif
    n_ev = profiler.n_;
    for (int e = 0; e < n_ev; e++) sum_ticks[e] += profiler.ticks_[e];

    int best = 0; float bv = -1e9f;
    int ne = out->bytes / 4;                       // float32 output (DEQUANTIZE)
    for (int k = 0; k < ne; k++) { float v = out->data.f[k]; if (v > bv) { bv = v; best = k; } }
    if (best == g_labels[i]) correct++;
    if (i < 3) printf("img %d: pred=%d label=%d score=%f\r\n", i, best, g_labels[i], (double)bv);
  }

  printf("\r\nAccuracy: %d / %d\r\n", correct, NUM_IMAGES_USED);
  printf("Avg Invoke: %.1f us  (%.1f inf/s)\r\n", us(total_ticks) / NUM_IMAGES_USED, 1e6 / (us(total_ticks) / NUM_IMAGES_USED));
  printf("Per-layer average (us)%s:\r\n", PL_VERIFY && PL_MASK ? "  [PL_VERIFY=1: layer time = ARM + PL, not representative]" : "");
  for (int e = 0; e < n_ev; e++) printf("  L%02d %-22s %9.1f us\r\n", e, profiler.tag_[e], us(sum_ticks[e]) / NUM_IMAGES_USED);
  plops::print_summary();

#if DO_PIPE
  // ---------------- pass 2: overlapped images (up to PL_PIPE_DEPTH+1 images inside the PL pipeline) ----------------
  {
    const int D = PL_PIPE_DEPTH;
    plops::pipe_begin(D);
    int correct2 = 0;
    Ticks t0 = now();
    for (int i = 0; i < NUM_IMAGES_USED + D; i++) {
      bool flush = i >= NUM_IMAGES_USED;
      int img = i - D;                             // the result that this Invoke returns belongs to image i-D
      if (!flush) memcpy(in->data.data, g_images[i], in->bytes);
      plops::pipe_next(flush, (img >= 0) ? g_ref[img] : nullptr);
      if (interp.Invoke() != kTfLiteOk) { printf("Invoke FAILED (pipelined, i=%d)\r\n", i); break; }
      if (img >= 0) {
        int best = 0; float bv = -1e9f; int ne = out->bytes / 4;
        for (int k = 0; k < ne; k++) { float v = out->data.f[k]; if (v > bv) { bv = v; best = k; } }
        if (best == g_labels[img]) correct2++;
      }
    }
    uint64_t tt = now() - t0;
    plops::pipe_end();
    printf("\r\n=== PIPELINED (overlapped images, depth %d) ===\r\n", D);
    printf("Accuracy: %d / %d\r\n", correct2, NUM_IMAGES_USED);
    printf("Total for %d images: %.1f us   =>   %.2f us per image  (%.1f inf/s)\r\n", NUM_IMAGES_USED, us(tt), us(tt) / NUM_IMAGES_USED, 1e6 * NUM_IMAGES_USED / us(tt));
    printf("Result check against the one-at-a-time pass: wrong_bytes=%u  errors=%u\r\n", (unsigned)plops::pipe_wrong_bytes(), (unsigned)plops::pipe_errors());
  }
#endif
  printf("=== DONE ===\r\n");
  return 0;
}
