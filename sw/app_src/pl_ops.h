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
}
