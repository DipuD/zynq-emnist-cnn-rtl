#include "pl_ops.h"
#include <stdio.h>
#include <string.h>
#include "pl_config.h"
#include "pl_dma.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"

namespace plops {
Stats g_stats[7];
namespace {
size_t nbytes(const TfLiteEvalTensor* t);
TFLMRegistration g_conv, g_dw, g_mean, g_fc;
int8_t g_tmp[8192];
int8_t g_fc_result[64];
bool g_chain_ready = false;                    // PL_CHAIN: the PL already produced the 36 FC outputs of this image

// CHAIN mode: the first conv (its input is the quantised image) sends the image through the whole PL chain;
// all following layers do nothing (their work is already inside the 36 bytes), FC copies the result.
// returns true if the layer must be skipped (PL result is used), false if the ARM kernel has to run (VERIFY, error)
bool chain_start(const TfLiteEvalTensor* in) {
  Stats& s = g_stats[6]; s.calls++;
  uint32_t cyc = 0;
  s.last_err = pl::run(pl::kChain, tflite::micro::GetTensorData<int8_t>(in), nbytes(in), g_fc_result, 36, &cyc);
  if (s.last_err) { if (s.calls <= 3) printf("  [chain] PL error: %s\r\n", pl::last_error()); g_chain_ready = false; return false; }
  s.last_cycles = cyc; s.sum_cycles += cyc; g_chain_ready = true;
  return !PL_VERIFY;
}

size_t nbytes(const TfLiteEvalTensor* t) {
  size_t n = 1;
  for (int i = 0; i < t->dims->size; i++) n *= (size_t)t->dims->data[i];
  return n;                                    // int8 tensors
}
int slot_conv(const TfLiteEvalTensor* in, const TfLiteEvalTensor* out) {
  int h = in->dims->data[1], c = in->dims->data[3], oc = out->dims->data[3];
  if (h == 28 && c == 1) return 0;
  if (h == 14 && c == 16 && oc == 32) return 2;
  if (h == 7 && c == 32) return 4;
  return -1;
}
int slot_dw(const TfLiteEvalTensor* in) {
  int h = in->dims->data[1], c = in->dims->data[3];
  if (h == 14 && c == 16) return 1;
  if (h == 14 && c == 32) return 3;
  return -1;
}
inline bool enabled(int slot) { return slot >= 0 && ((PL_MASK >> slot) & 1); }

void compare(int slot, const int8_t* sw, const int8_t* plr, size_t n) {
  Stats& s = g_stats[slot];
  uint32_t bad = 0;
  for (size_t i = 0; i < n; i++) {
    if (sw[i] != plr[i]) {
      if (bad < 4 && s.mismatched_calls < 2) printf("  [slot %d] byte %u: ARM=%d PL=%d\r\n", slot, (unsigned)i, sw[i], plr[i]);
      bad++;
    }
  }
  if (bad) { s.mismatched_bytes += bad; s.mismatched_calls++; }
}

// Common path for the 1-in-1-out layers.
TfLiteStatus run_slot(TFLMRegistration& orig, int slot, TfLiteContext* ctx, TfLiteNode* node,
                      const TfLiteEvalTensor* in, TfLiteEvalTensor* out) {
  const int8_t* ip = tflite::micro::GetTensorData<int8_t>(in);
  int8_t* op = tflite::micro::GetTensorData<int8_t>(out);
  size_t il = nbytes(in), ol = nbytes(out);
  Stats& s = g_stats[slot];
  s.calls++;
  uint32_t cyc = 0;
  if (!PL_VERIFY) {
    s.last_err = pl::run(slot, ip, il, op, ol, &cyc);
  } else {
    TfLiteStatus st = orig.invoke(ctx, node);               // ARM result stays in `out`
    if (st != kTfLiteOk) return st;
    s.last_err = pl::run(slot, ip, il, g_tmp, ol, &cyc);
    if (s.last_err == 0) compare(slot, op, g_tmp, ol);
  }
  if (s.last_err) { if (s.calls <= 3) printf("  [slot %d] PL error: %s\r\n", slot, pl::last_error()); if (!PL_VERIFY) return kTfLiteError; }
  s.last_cycles = cyc; s.sum_cycles += cyc;
  return kTfLiteOk;
}

TfLiteStatus ConvInvoke(TfLiteContext* ctx, TfLiteNode* node) {
  const TfLiteEvalTensor* in = tflite::micro::GetEvalInput(ctx, node, 0);
  TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(ctx, node, 0);
  int slot = slot_conv(in, out);
  if (PL_CHAIN) {
    if (slot == 0) { if (chain_start(in)) return kTfLiteOk; else if (!PL_VERIFY) return kTfLiteError; }
    else if (g_chain_ready && !PL_VERIFY) return kTfLiteOk;
    return g_conv.invoke(ctx, node);
  }
  if (!enabled(slot)) return g_conv.invoke(ctx, node);
  return run_slot(g_conv, slot, ctx, node, in, out);
}
TfLiteStatus DwInvoke(TfLiteContext* ctx, TfLiteNode* node) {
  const TfLiteEvalTensor* in = tflite::micro::GetEvalInput(ctx, node, 0);
  TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(ctx, node, 0);
  int slot = slot_dw(in);
  if (PL_CHAIN) { if (g_chain_ready && !PL_VERIFY) return kTfLiteOk; return g_dw.invoke(ctx, node); }
  if (!enabled(slot)) return g_dw.invoke(ctx, node);
  return run_slot(g_dw, slot, ctx, node, in, out);
}
// Slot 5 covers MEAN + FULLY_CONNECTED: the PL receives the MEAN input and returns the FC output.
bool g_fc_ready = false;
TfLiteStatus MeanInvoke(TfLiteContext* ctx, TfLiteNode* node) {
  if (PL_CHAIN) { if (g_chain_ready && !PL_VERIFY) return kTfLiteOk; return g_mean.invoke(ctx, node); }
  if (!enabled(5)) return g_mean.invoke(ctx, node);
  const TfLiteEvalTensor* in = tflite::micro::GetEvalInput(ctx, node, 0);
  Stats& s = g_stats[5]; s.calls++;
  uint32_t cyc = 0;
  s.last_err = pl::run(5, tflite::micro::GetTensorData<int8_t>(in), nbytes(in), g_fc_result, 36, &cyc);
  if (s.last_err) { if (s.calls <= 3) printf("  [slot 5] PL error: %s\r\n", pl::last_error()); if (!PL_VERIFY) return kTfLiteError; }
  s.last_cycles = cyc; s.sum_cycles += cyc; g_fc_ready = (s.last_err == 0);
  return PL_VERIFY ? g_mean.invoke(ctx, node) : kTfLiteOk;
}
TfLiteStatus FcInvoke(TfLiteContext* ctx, TfLiteNode* node) {
  if (PL_CHAIN) {
    if (!g_chain_ready) return g_fc.invoke(ctx, node);
    TfLiteEvalTensor* o = tflite::micro::GetEvalOutput(ctx, node, 0);
    int8_t* p = tflite::micro::GetTensorData<int8_t>(o);
    g_chain_ready = false;
    if (PL_VERIFY) {
      TfLiteStatus st = g_fc.invoke(ctx, node);
      if (st == kTfLiteOk) compare(6, p, g_fc_result, 36);
      return st;
    }
    memcpy(p, g_fc_result, 36);
    return kTfLiteOk;
  }
  if (!enabled(5) || !g_fc_ready) return g_fc.invoke(ctx, node);
  TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(ctx, node, 0);
  int8_t* op = tflite::micro::GetTensorData<int8_t>(out);
  g_fc_ready = false;
  if (PL_VERIFY) {
    TfLiteStatus st = g_fc.invoke(ctx, node);
    if (st == kTfLiteOk) compare(5, op, g_fc_result, 36);
    return st;
  }
  memcpy(op, g_fc_result, 36);
  return kTfLiteOk;
}
}  // namespace

TFLMRegistration Conv2D()          { g_conv = tflite::Register_CONV_2D();            TFLMRegistration r = g_conv; r.invoke = ConvInvoke; return r; }
TFLMRegistration DepthwiseConv2D() { g_dw   = tflite::Register_DEPTHWISE_CONV_2D();  TFLMRegistration r = g_dw;   r.invoke = DwInvoke;   return r; }
TFLMRegistration Mean()            { g_mean = tflite::Register_MEAN();               TFLMRegistration r = g_mean; r.invoke = MeanInvoke; return r; }
TFLMRegistration FullyConnected()  { g_fc   = tflite::Register_FULLY_CONNECTED();    TFLMRegistration r = g_fc;   r.invoke = FcInvoke;   return r; }

void print_summary() {
  static const char* names[6] = {"Conv1", "Depthwise2", "Conv3", "Depthwise4", "Conv5", "Mean+FC"};
  if (PL_CHAIN) {
    const Stats& c = g_stats[6];
    printf("\r\nPL chain summary (whole network in the PL, PL_VERIFY=%d):\r\n", PL_VERIFY);
    printf("  chain  calls=%u  wrong_bytes=%u (in %u calls)  PL cycles last=%u avg=%u  last_err=%d\r\n", (unsigned)c.calls,
           (unsigned)c.mismatched_bytes, (unsigned)c.mismatched_calls, (unsigned)c.last_cycles,
           c.calls ? (unsigned)(c.sum_cycles / c.calls) : 0u, c.last_err);
    return;
  }
  printf("\r\nPL layer summary (PL_MASK=0x%02X, PL_VERIFY=%d):\r\n", PL_MASK, PL_VERIFY);
  for (int k = 0; k < 6; k++) {
    if (!((PL_MASK >> k) & 1)) continue;
    const Stats& s = g_stats[k];
    printf("  slot %d %-10s calls=%u  wrong_bytes=%u (in %u calls)  PL cycles last=%u avg=%u  last_err=%d\r\n", k, names[k],
           (unsigned)s.calls, (unsigned)s.mismatched_bytes, (unsigned)s.mismatched_calls, (unsigned)s.last_cycles,
           s.calls ? (unsigned)(s.sum_cycles / s.calls) : 0u, s.last_err);
  }
}
}  // namespace plops
