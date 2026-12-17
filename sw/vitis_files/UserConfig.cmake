# Copyright (C) 2023-2025 Advanced Micro Devices, Inc.  All rights reserved.
# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.16)
enable_language(C ASM CXX)

###    USER SETTINGS  START    ###
# Below settings can be customized
# User needs to edit it manually as per their needs.
###    DO NOT ADD OR REMOVE VARIABLES FROM THIS SECTION    ###
# -----------------------------------------
# Add any compiler definitions, they will be added as extra definitions
# Example : Adding VERBOSE=1 will pass -DVERBOSE=1 to the compiler.
set(USER_COMPILE_DEFINITIONS
"TF_LITE_STATIC_MEMORY"
"TF_LITE_DISABLE_X86_NEON"
)

# Undefine any previously specified compiler definitions, either built in or provided with a -D option
# Example : Adding MY_SYMBOL will pass -UMY_SYMBOL to the compiler.
set(USER_UNDEFINED_SYMBOLS
"__clang__"
)


# Add any directories below, they will be added as extra include directories.
# Example 1: Adding /proj/data/include will pass -I/proj/data/include.
# Example 2: Adding ../../common/include will consider the path as relative to this component directory.
# Example 3: Adding ${CMAKE_SOURCE_DIR}/data/include to add data/include from this project.

set(USER_INCLUDE_DIRECTORIES
"${CMAKE_SOURCE_DIR}/../../../app_src"
"${CMAKE_SOURCE_DIR}/../../../app_src/st_emnist_cnn"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/tools/make/downloads/flatbuffers/include"
)

#Add any source below, they will be added as Compile sources.
#Example 1: Adding /proj/data/helloworld.c will pass /proj/data/helloworld.c
#Example 2: Adding ../../common/helloworld.c will consider the path as relative to this component directory
#Example 3: Adding ${MY_ENV}/data/helloworld.c are expanded using project-specific environment settings.
set(USER_COMPILE_SOURCES
"${CMAKE_SOURCE_DIR}/../../../app_src/main.cc"
"${CMAKE_SOURCE_DIR}/../../../app_src/pl_dma.cc"
"${CMAKE_SOURCE_DIR}/../../../app_src/pl_ops.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/arena_allocator/non_persistent_arena_buffer_allocator.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/arena_allocator/persistent_arena_buffer_allocator.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/arena_allocator/recording_single_arena_buffer_allocator.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/arena_allocator/single_arena_buffer_allocator.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/fake_micro_context.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/flatbuffer_conversions.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/flatbuffer_utils.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/hexdump.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/activations.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/activations_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/add.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/add_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/add_n.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/arg_min_max.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/assign_variable.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/basic_classifier.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/batch_matmul.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/batch_matmul_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/batch_to_space_nd.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/broadcast_args.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/broadcast_to.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/call_once.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/cast.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/ceil.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/circular_buffer.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/circular_buffer_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/circular_buffer_flexbuffers_generated_data.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/comparisons.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/concatenation.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/conv.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/conv_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/cumsum.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/decode.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/decode_state.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/decode_state_huffman.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/decode_state_lut.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/decode_state_prune.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/decompress.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/decompress_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/depth_to_space.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/depthwise_conv.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/depthwise_conv_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/dequantize.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/dequantize_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/detection_postprocess.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/detection_postprocess_flexbuffers_generated_data.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/div.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/dynamic_update_slice.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/elementwise.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/elu.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/embedding_lookup.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/ethosu.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/exp.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/expand_dims.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/fill.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/floor.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/floor_div.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/floor_mod.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/fully_connected.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/fully_connected_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/gather.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/gather_nd.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/hard_swish.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/hard_swish_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/if.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/internal/common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/internal/portable_tensor_utils.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/internal/quantization_util.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/internal/tensor_ctypes.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/kernel_util.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/l2_pool_2d.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/l2norm.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/leaky_relu.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/leaky_relu_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/log_softmax.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/logical.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/logical_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/logistic.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/logistic_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/lstm_eval.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/lstm_eval_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/maximum_minimum.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/mirror_pad.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/mul.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/mul_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/neg.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/pack.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/pad.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/pad_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/pooling.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/pooling_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/prelu.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/prelu_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/quantize.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/quantize_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/read_variable.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/reduce.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/reduce_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/reshape.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/reshape_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/resize_bilinear.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/resize_nearest_neighbor.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/reverse.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/round.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/select.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/shape.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/slice.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/softmax.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/softmax_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/space_to_batch_nd.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/space_to_depth.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/split.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/split_v.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/squared_difference.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/squeeze.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/strided_slice.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/strided_slice_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/sub.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/sub_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/svdf.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/svdf_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/tanh.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/transpose.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/transpose_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/transpose_conv.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/unidirectional_sequence_lstm.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/unpack.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/var_handle.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/while.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/kernels/zeros_like.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/memory_helpers.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/memory_planner/greedy_memory_planner.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/memory_planner/linear_memory_planner.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/memory_planner/non_persistent_buffer_planner_shim.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_allocation_info.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_allocator.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_common.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_context.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_interpreter.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_interpreter_context.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_interpreter_graph.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_log.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_op_resolver.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_profiler.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_resource_variable.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/micro_utils.cc"
"${CMAKE_SOURCE_DIR}/../../../third_party/tflm/tensorflow/lite/micro/recording_micro_allocator.cc"
)

# -----------------------------------------

# Turn on all optional warnings (-Wall)
set(USER_COMPILE_WARNINGS_ALL -Wall)

# Enable extra warning flags (-Wextra)
set(USER_COMPILE_WARNINGS_EXTRA -Wextra)

# Make all warnings into hard errors (-Werror)
set(USER_COMPILE_WARNINGS_AS_ERRORS )

# Check the code for syntax errors, but don't do anything beyond that (-fsyntax-only)
set(USER_COMPILE_WARNINGS_CHECK_SYNTAX_ONLY )

# Issue all the mandatory diagnostics listed in the C standard (-pedantic)
set(USER_COMPILE_WARNINGS_PEDANTIC )

# Issue all the mandatory diagnostics, and make all mandatory diagnostics into errors. (-pedantic-errors)
set(USER_COMPILE_WARNINGS_PEDANTIC_AS_ERRORS )

# Suppress all warnings (-w)
set(USER_COMPILE_WARNINGS_INHIBIT_ALL -w)

# -----------------------------------------

# Optimization level   "-O0" [None], "-O1" [Optimize] , "-O2" [Optimize More], "-O3" [Optimize Most] or "-Os" [Optimize Size]
set(USER_COMPILE_OPTIMIZATION_LEVEL -O2)

# Other flags related to optimization
set(USER_COMPILE_OPTIMIZATION_OTHER_FLAGS )

# -----------------------------------------

# Debug level "" [None], "-g1" [Minimum], "g2" [Default], "g3" [Maximum]
set(USER_COMPILE_DEBUG_LEVEL -g)

# Other flags related to debugging
set(USER_COMPILE_DEBUG_OTHER_FLAGS )

# -----------------------------------------

# Enable profiling (-pg) (This feature is not supported currently)
# set(USER_COMPILE_PROFILING_ENABLE )

# -----------------------------------------

# Verbose (-v)
set(USER_COMPILE_VERBOSE )

# Support ANSI_PROGRAM (-ansi)
set(USER_COMPILE_ANSI )
set(USER_COMPILE_RELAXATION "-Wl,--no-relax")
set(USER_COMPILE_GARBAGE "")
# Add any compiler options that are not covered by the above variables, they will be added as extra compiler options
# To enable profiling -pg [ for gprof ]  or -p [ for prof information ]
set(USER_COMPILE_OTHER_FLAGS "-std=c++17 -fno-rtti -fno-exceptions -fno-threadsafe-statics -fno-unwind-tables -ffunction-sections -fdata-sections")

# -----------------------------------------

# Linker options
# Do not use the standard system startup files when linking.
# The standard system libraries are used normally, unless -nostdlib or -nodefaultlibs is used. (-nostartfiles)
set(USER_LINK_NO_START_FILES )

# Do not use the standard system libraries when linking. (-nodefaultlibs)
set(USER_LINK_NO_DEFAULT_LIBS )

# Do not use the standard system startup files or libraries when linking. (-nostdlib)
set(USER_LINK_NO_STDLIB )

# Omit all symbol information. (-s)
set(USER_LINK_OMIT_ALL_SYMBOL_INFO )


# -----------------------------------------

# Add any libraries to be linked below, they will be added as extra libraries.
# User needs to update USER_LINK_DIRECTORIES below with these library search paths.
set(USER_LINK_LIBRARIES
)

# Add any directories to look for the libraries to be linked.
# Example 1: Adding /proj/compression/lib will pass -L/proj/compression/lib to the linker.
# Example 2: Adding ../../common/lib will consider the path as relative to this directory and will pass the path to -L option.
set(USER_LINK_DIRECTORIES
)

# -----------------------------------------

set(USER_LINKER_SCRIPT "${CMAKE_SOURCE_DIR}/lscript.ld")

# Add linker options to be passed, they will be added as extra linker options
# Example : Adding -s will pass -s to the linker.
set(USER_LINK_OTHER_FLAGS
)

# -----------------------------------------

###   END OF USER SETTINGS SECTION ###
###   DO NOT EDIT BEYOND THIS LINE ###

set(USER_COMPILE_OPTIONS
    " ${USER_COMPILE_WARNINGS_ALL}"
    " ${USER_COMPILE_WARNINGS_EXTRA}"
    " ${USER_COMPILE_WARNINGS_AS_ERRORS}"
    " ${USER_COMPILE_WARNINGS_CHECK_SYNTAX_ONLY}"
    " ${USER_COMPILE_WARNINGS_PEDANTIC}"
    " ${USER_COMPILE_WARNINGS_PEDANTIC_AS_ERRORS}"
    " ${USER_COMPILE_WARNINGS_INHIBIT_ALL}"
    " ${USER_COMPILE_OPTIMIZATION_LEVEL}"
    " ${USER_COMPILE_OPTIMIZATION_OTHER_FLAGS}"
    " ${USER_COMPILE_DEBUG_LEVEL}"
    " ${USER_COMPILE_DEBUG_OTHER_FLAGS}"
    " ${USER_COMPILE_VERBOSE}"
    " ${USER_COMPILE_ANSI}"
    " ${USER_COMPILE_OTHER_FLAGS}"
)
foreach(entry ${USER_UNDEFINED_SYMBOLS})
    list(APPEND USER_COMPILE_OPTIONS " -U${entry}")
endforeach()

# Process USER_LINK_DIRECTORIES to generate proper -L flags
if(USER_LINK_DIRECTORIES)
    # Convert list to string with proper -L flag formatting
    string(REPLACE ";" "\" -L\"" _formatted_dirs "${USER_LINK_DIRECTORIES}")
    set(USER_LINK_DIRECTORIES "${_formatted_dirs}")
endif()

set(USER_LINK_OPTIONS
    " ${USER_LINKER_NO_START_FILES}"
    " ${USER_LINKER_NO_DEFAULT_LIBS}"
    " ${USER_LINKER_NO_STDLIB}"
    " ${USER_LINKER_OMIT_ALL_SYMBOL_INFO}"
    " ${USER_LINK_OTHER_FLAGS}"
)
if(("${CMAKE_SYSTEM_PROCESSOR}" STREQUAL "microblaze") OR ("${CMAKE_SYSTEM_PROCESSOR}" STREQUAL "microblaze_riscv"))
	if(USER_COMPILE_RELAXATION)
		string(FIND "${CMAKE_C_LINK_FLAGS}" "-Wl,--no-relax" POSITION)
		if(POSITION EQUAL -1)
		    set(CMAKE_C_LINK_FLAGS "  -Wl,--no-relax ${CMAKE_C_LINK_FLAGS}" CACHE STRING "CMAKE C LINK FLAGS" FORCE)
		    set(CMAKE_ASM_LINK_FLAGS "  -Wl,--no-relax ${CMAKE_ASM_LINK_FLAGS}" CACHE STRING "CMAKE ASM LINK FLAGS" FORCE)
		    set(CMAKE_CXX_LINK_FLAGS "  -Wl,--no-relax ${CMAKE_CXX_LINK_FLAGS}" CACHE STRING "CMAKE CXX LINK FLAGS" FORCE)
		endif()
	else()
		string(REPLACE "-Wl,--no-relax" "" CMAKE_C_LINK_FLAGS "${CMAKE_C_LINK_FLAGS}")
		string(REPLACE "-Wl,--no-relax" "" CMAKE_ASM_LINK_FLAGS "${CMAKE_ASM_LINK_FLAGS}")
		string(REPLACE "-Wl,--no-relax" "" CMAKE_CXX_LINK_FLAGS "${CMAKE_CXX_LINK_FLAGS}")
	endif()
	if(USER_COMPILE_GARBAGE)
		string(FIND "${CMAKE_C_FLAGS}" "-ffunction-sections -fdata-sections" POSITION)
		if(POSITION EQUAL -1)
		    set(CMAKE_C_FLAGS " -ffunction-sections -fdata-sections ${CMAKE_C_FLAGS}" CACHE STRING "CMAKE C FLAGS" FORCE)
		    set(CMAKE_CXX_FLAGS " -ffunction-sections -fdata-sections ${CMAKE_CXX_FLAGS}" CACHE STRING "CMAKE CXX FLAGS" FORCE)
		    set(CMAKE_ASM_FLAGS " -ffunction-sections -fdata-sections ${CMAKE_ASM_FLAGS}" CACHE STRING "CMAKE ASM FLAGS" FORCE)
		endif()
	else()
		string(REPLACE "-ffunction-sections -fdata-sections" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
		string(REPLACE "-ffunction-sections -fdata-sections" "" CMAKE_CXX_FLAGS "${CMAKE_ASM_FLAGS}")
		string(REPLACE "-ffunction-sections -fdata-sections" "" CMAKE_ASM_FLAGS "${CMAKE_ASM_FLAGS}")
	endif()
endif()
