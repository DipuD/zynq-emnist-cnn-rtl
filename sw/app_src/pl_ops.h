// TFLM operator wrappers that redirect selected layers to the PL (see pl_config.h).
#pragma once
#include "tensorflow/lite/micro/micro_common.h"
#include <stdint.h>

namespace plops {
TFLMRegistration Conv2D();
TFLMRegistration DepthwiseConv2D();
TFLMRegistration Mean();
TFLMRegistration FullyConnected();

struct Stats { uint32_t calls; uint32_t mismatched_bytes; uint32_t mismatched_calls; uint32_t last_cycles; uint64_t sum_cycles; int last_err; };
extern Stats g_stats[7];                      // 0..5 = slots, 6 = chain
void print_summary();

// ---- pipelined chain mode (see pl_config.h PL_PIPE) ----
const int8_t* last_chain_result();             // the 36 FC bytes of the last normal chain call (copy them right after Invoke)
void pipe_begin(int depth);                    // switch to overlapped images
void pipe_end();
void pipe_next(bool flush, const int8_t* expected36);   // call before every Invoke: flush = no new image (drain), expected = reference of the result that this Invoke will return (or nullptr)
uint32_t pipe_wrong_bytes();
uint32_t pipe_errors();
}
