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
// Latency validation kernels for dependent calls.
//
//===----------------------------------------------------------------------===//

#include "Latency.hpp"
#include "FPUtil.hpp"
#include "GPU.hpp"

#include <gpuintrin.h>

#include <stdint.h>

using namespace gpu_libm_bench;

namespace {

// Probes in this module share this state and must run serially; only thread 0
// accesses it.
uint64_t *Trace;
uint32_t NumCalls;

} // namespace

template <typename InputType> static uint64_t asUInt(InputType Input) {
  if constexpr (__is_integral(InputType))
    return static_cast<__make_unsigned(InputType)>(Input);
  else
    return fputil::FPBits(Input).storage();
}

template <typename FloatType, typename... OtherInputTypes>
static FloatType observeInputs(FloatType FirstInput,
                               OtherInputTypes... OtherInputs) {
  const uint64_t Call = NumCalls++;
  uint64_t *Entry = Trace + Call * (1 + sizeof...(OtherInputs));
  *Entry++ = asUInt(FirstInput);
  ((*Entry++ = asUInt(OtherInputs)), ...);

  return FirstInput;
}

template <typename StorageType, typename FloatType, typename... OtherInputTypes>
static void probeInputs(uint32_t NumPasses, uint32_t ChainLength,
                        uint64_t BatchSize, const StorageType *ZeroMask,
                        uint64_t *ElapsedTicks, StorageType *Output,
                        uint64_t *ObservedInputs, uint32_t *NumObservedCalls,
                        const FloatType *FirstInput,
                        const OtherInputTypes *...OtherInputs) {
  if (gpu::globalThreadId() != 0)
    return;

  Trace = ObservedInputs;
  NumCalls = 0;

  measureLatency<observeInputs<FloatType, OtherInputTypes...>, 4>(
      NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output,
      FirstInput, OtherInputs...);

  NumObservedCalls[0] = NumCalls;
}

extern "C" __gpu_kernel void
latencyProbe(uint32_t NumPasses, uint32_t ChainLength, uint64_t BatchSize,
             const uint32_t *ZeroMask, uint64_t *ElapsedTicks, uint32_t *Output,
             uint64_t *ObservedInputs, uint32_t *NumObservedCalls,
             const float *X) {
  probeInputs(NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output,
              ObservedInputs, NumObservedCalls, X);
}

extern "C" __gpu_kernel void
halfBinaryLatencyProbe(uint32_t NumPasses, uint32_t ChainLength,
                       uint64_t BatchSize, const uint16_t *ZeroMask,
                       uint64_t *ElapsedTicks, uint16_t *Output,
                       uint64_t *ObservedInputs, uint32_t *NumObservedCalls,
                       const _Float16 *X, const _Float16 *Y) {
  probeInputs(NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output,
              ObservedInputs, NumObservedCalls, X, Y);
}

extern "C" __gpu_kernel void
halfIntLatencyProbe(uint32_t NumPasses, uint32_t ChainLength,
                    uint64_t BatchSize, const uint16_t *ZeroMask,
                    uint64_t *ElapsedTicks, uint16_t *Output,
                    uint64_t *ObservedInputs, uint32_t *NumObservedCalls,
                    const _Float16 *X, const int *Exponent) {
  probeInputs(NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output,
              ObservedInputs, NumObservedCalls, X, Exponent);
}

extern "C" __gpu_kernel void
doubleIntLatencyProbe(uint32_t NumPasses, uint32_t ChainLength,
                      uint64_t BatchSize, const uint64_t *ZeroMask,
                      uint64_t *ElapsedTicks, uint64_t *Output,
                      uint64_t *ObservedInputs, uint32_t *NumObservedCalls,
                      const double *X, const int *Exponent) {
  probeInputs(NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output,
              ObservedInputs, NumObservedCalls, X, Exponent);
}

extern "C" __gpu_kernel void
doubleTernaryLatencyProbe(uint32_t NumPasses, uint32_t ChainLength,
                          uint64_t BatchSize, const uint64_t *ZeroMask,
                          uint64_t *ElapsedTicks, uint64_t *Output,
                          uint64_t *ObservedInputs, uint32_t *NumObservedCalls,
                          const double *X, const double *Y, const double *Z) {
  probeInputs(NumPasses, ChainLength, BatchSize, ZeroMask, ElapsedTicks, Output,
              ObservedInputs, NumObservedCalls, X, Y, Z);
}

extern "C" __gpu_kernel void probeDependentInputs(uint64_t Mask, uint64_t State,
                                                  uint64_t *ObservedInputs,
                                                  double X, double Y,
                                                  int Exponent) {
  if (gpu::globalThreadId() != 0)
    return;

  Trace = ObservedInputs;
  NumCalls = 0;

  // A nonzero mask makes each input's dependence on the state observable.
  const auto DependentCall =
      detail::latency::makeDependentCall<observeInputs<double, double, int>>(
          Mask, X, Y, Exponent);
  DependentCall(State);
}
