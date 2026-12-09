//===----------------------------------------------------------------------===//
// Copyright 2026 Leandro Lacerda Campos
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// Kernel entry points for binary math functions.
//
//===----------------------------------------------------------------------===//

#ifndef GPU_LIBM_BENCH_KERNELS_LIBM_BINARY_KERNELS_INC
#define GPU_LIBM_BENCH_KERNELS_LIBM_BINARY_KERNELS_INC

#ifdef LIBM_FUNCTION_NAME
#include "Evaluation.hpp"
#include "FPUtil.hpp"
#include "Latency.hpp"
#include "Macros.hpp"
#include "Throughput.hpp"

#include <gpuintrin.h>

#include <stdint.h>

namespace gpu_libm_bench::libm::LIBM_FUNCTION_NAME {

using FirstInputType = LIBM_FUNCTION_ARG1_TYPE;
using SecondInputType = LIBM_FUNCTION_ARG2_TYPE;
using ReturnType = LIBM_FUNCTION_RETURN_TYPE;
using StorageType = gpu_libm_bench::fputil::FPBits<ReturnType>::StorageType;

extern "C" ReturnType LIBM_FUNCTION_SYMBOL(FirstInputType, SecondInputType);

extern "C" __gpu_kernel void LIBM_KERNEL_NAME(LIBM_FUNCTION_NAME, Evaluation)(
    uint64_t BatchSize, ReturnType *Output, const FirstInputType *X,
    const SecondInputType *Y) {
  gpu_libm_bench::evaluate<LIBM_FUNCTION_SYMBOL>(BatchSize, Output, X, Y);
}

#define DEFINE_UNROLLED_BINARY_KERNELS(UnrollFactor)                           \
  extern "C" __gpu_kernel void LIBM_KERNEL_NAME(LIBM_FUNCTION_NAME,            \
                                                Latency##UnrollFactor)(        \
      uint32_t NumPasses, uint32_t ChainLength, uint64_t BatchSize,            \
      const StorageType *ZeroMask, uint64_t *ElapsedTicks,                     \
      StorageType *Output, const FirstInputType *X,                            \
      const SecondInputType *Y) {                                              \
    gpu_libm_bench::measureLatency<LIBM_FUNCTION_SYMBOL, UnrollFactor>(        \
        NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output, X,  \
        Y);                                                                    \
  }                                                                            \
                                                                               \
  extern "C" __gpu_kernel void LIBM_KERNEL_NAME(LIBM_FUNCTION_NAME,            \
                                                Throughput##UnrollFactor)(     \
      uint32_t NumPasses, uint32_t ZeroMask, uint64_t BatchSize,               \
      StorageType *Checksums, const FirstInputType *X,                         \
      const SecondInputType *Y) {                                              \
    gpu_libm_bench::measureThroughput<LIBM_FUNCTION_SYMBOL, UnrollFactor>(     \
        NumPasses, ZeroMask, BatchSize, Checksums, X, Y);                      \
  }

DEFINE_UNROLLED_BINARY_KERNELS(1)
DEFINE_UNROLLED_BINARY_KERNELS(2)
DEFINE_UNROLLED_BINARY_KERNELS(4)
DEFINE_UNROLLED_BINARY_KERNELS(8)

#undef DEFINE_UNROLLED_BINARY_KERNELS

} // namespace gpu_libm_bench::libm::LIBM_FUNCTION_NAME

#endif // LIBM_FUNCTION_NAME
#endif // GPU_LIBM_BENCH_KERNELS_LIBM_BINARY_KERNELS_INC
