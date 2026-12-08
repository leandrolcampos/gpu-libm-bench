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
// Latency control kernel entry points for identity functions.
//
//===----------------------------------------------------------------------===//

#ifndef GPU_LIBM_BENCH_KERNELS_LIBM_IDENTITY_KERNELS_INC
#define GPU_LIBM_BENCH_KERNELS_LIBM_IDENTITY_KERNELS_INC

#ifdef LIBM_FUNCTION_NAME
#include "FPUtil.hpp"
#include "Latency.hpp"
#include "Macros.hpp"

#include <gpuintrin.h>

#include <stdint.h>

namespace gpu_libm_bench::libm::LIBM_FUNCTION_NAME {

using InputType = LIBM_FUNCTION_ARG_TYPE;
using ReturnType = LIBM_FUNCTION_RETURN_TYPE;
using StorageType = gpu_libm_bench::fputil::FPBits<ReturnType>::StorageType;

extern "C" ReturnType LIBM_FUNCTION_SYMBOL(InputType);

extern "C" __gpu_kernel void LIBM_KERNEL_NAME(LIBM_FUNCTION_NAME, Latency16)(
    uint32_t NumPasses, uint32_t ChainLength, uint64_t BatchSize,
    const StorageType *ZeroMask, uint64_t *ElapsedTicks, StorageType *Output,
    const InputType *X) {
  gpu_libm_bench::measureLatency<LIBM_FUNCTION_SYMBOL, 16>(
      NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output, X);
}

extern "C" __gpu_kernel void LIBM_KERNEL_NAME(LIBM_FUNCTION_NAME, Latency64)(
    uint32_t NumPasses, uint32_t ChainLength, uint64_t BatchSize,
    const StorageType *ZeroMask, uint64_t *ElapsedTicks, StorageType *Output,
    const InputType *X) {
  gpu_libm_bench::measureLatency<LIBM_FUNCTION_SYMBOL, 64>(
      NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output, X);
}

} // namespace gpu_libm_bench::libm::LIBM_FUNCTION_NAME

#endif // LIBM_FUNCTION_NAME
#endif // GPU_LIBM_BENCH_KERNELS_LIBM_IDENTITY_KERNELS_INC
