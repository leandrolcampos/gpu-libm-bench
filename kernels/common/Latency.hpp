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
// Latency measurement wrappers for GPU math functions.
//
//===----------------------------------------------------------------------===//

#ifndef GPU_LIBM_BENCH_KERNELS_COMMON_LATENCY_HPP
#define GPU_LIBM_BENCH_KERNELS_COMMON_LATENCY_HPP

#include "FPUtil.hpp"
#include "GPU.hpp"

#include <stdint.h>

namespace gpu_libm_bench {

namespace detail::latency {

template <typename FirstType, typename... OtherTypes>
constexpr FirstType getFirstInput(FirstType First,
                                  const OtherTypes &...) noexcept {
  return First;
}

// Keep each step dependent on the previous result even for the identity.
// A zero mask selects every bit from the original input.
inline uint32_t makeDependentWord(uint32_t Input, uint32_t State,
                                  uint32_t Mask) {
  uint32_t Selected;

#if defined(__AMDGCN__)
  asm volatile("v_bfi_b32 %0, %1, %2, %3"
               : "=v"(Selected)
               : "s"(Mask), "v"(State), "v"(Input));
#elif defined(__NVPTX__)
  asm volatile("lop3.b32 %0, %1, %2, %3, 0xca;"
               : "=r"(Selected)
               : "r"(Mask), "r"(State), "r"(Input));
#else
#error "unsupported GPU target"
#endif

  return Selected;
}

template <typename InputStorageType, typename StateStorageType>
inline InputStorageType makeDependentBits(InputStorageType Input,
                                          StateStorageType State,
                                          StateStorageType Mask) {
  const uint32_t Low = makeDependentWord(static_cast<uint32_t>(Input),
                                         static_cast<uint32_t>(State),
                                         static_cast<uint32_t>(Mask));

  if constexpr (sizeof(InputStorageType) == sizeof(uint64_t)) {
    uint32_t HighState = static_cast<uint32_t>(State);
    uint32_t HighMask = static_cast<uint32_t>(Mask);
    if constexpr (sizeof(StateStorageType) == sizeof(uint64_t)) {
      HighState = static_cast<uint32_t>(State >> 32U);
      HighMask = static_cast<uint32_t>(Mask >> 32U);
    }

    const uint32_t High = makeDependentWord(static_cast<uint32_t>(Input >> 32U),
                                            HighState, HighMask);
    return (static_cast<uint64_t>(High) << 32U) | Low;
  }

  return static_cast<InputStorageType>(Low);
}

template <typename InputType, typename StateStorageType>
inline InputType makeDependentInput(InputType Input, StateStorageType State,
                                    StateStorageType Mask) {
  if constexpr (__is_same(InputType, int)) {
    const uint32_t InputBits = __builtin_bit_cast(uint32_t, Input);
    return __builtin_bit_cast(InputType,
                              makeDependentBits(InputBits, State, Mask));
  } else if constexpr (__is_same(InputType, _Float16) ||
                       __is_same(InputType, float) ||
                       __is_same(InputType, double)) {
    using FPBits = fputil::FPBits<InputType>;
    return FPBits(makeDependentBits(FPBits(Input).storage(), State, Mask))
        .value();
  } else {
    static_assert(!__is_same(InputType, InputType),
                  "unsupported latency input type");
  }
}

template <auto Function, typename StorageType, typename... InputTypes>
inline auto makeDependentCall(StorageType Mask, InputTypes... Inputs) {
  // Keep wordwise dependencies to avoid merging the state in unary chains.
  if constexpr (sizeof...(InputTypes) == 1) {
    return [Mask, Inputs...](StorageType State) {
      return Function(makeDependentInput(Inputs, State, Mask)...);
    };
  } else {
    constexpr bool HasWiderInput =
        ((sizeof(InputTypes) > sizeof(StorageType)) || ...);
    uint32_t MaskWord = static_cast<uint32_t>(Mask);

    // Keep the upper mask bits unknown to the compiler for wider inputs.
    if constexpr (sizeof(StorageType) == sizeof(uint16_t) && HasWiderInput)
      MaskWord |= MaskWord << 16U;

    return [MaskWord, Inputs...](StorageType State) {
      uint32_t StateWord = static_cast<uint32_t>(State);

      // Even a one-word consumer must wait for both halves of the result.
      if constexpr (sizeof(StorageType) == sizeof(uint64_t))
        StateWord |= static_cast<uint32_t>(State >> 32U);

      return Function(makeDependentInput(Inputs, StateWord, MaskWord)...);
    };
  }
}

// Ensure the start timestamp is ready before the chain starts.
template <typename StorageType>
inline uint64_t beginTiming(StorageType &State, StorageType Mask) {
  const uint64_t Timestamp = gpu::readSteadyCounter();
  const StorageType Dependency = static_cast<StorageType>(Timestamp) & Mask;
  State ^= Dependency;

  return Timestamp;
}

// Ensure the end timestamp is read after the chain finishes.
template <typename StorageType>
inline uint64_t endTiming(StorageType &State,
                          [[maybe_unused]] StorageType Mask) {
#if defined(__AMDGCN__)
  if constexpr (sizeof(StorageType) == sizeof(uint64_t)) {
    uint32_t Consumed;
    asm volatile("v_or_b32 %0, %1, %2"
                 : "=v"(Consumed)
                 : "v"(static_cast<uint32_t>(State)),
                   "v"(static_cast<uint32_t>(State >> 32U))
                 : "memory");
  } else {
    asm volatile("v_or_b32 %0, 0, %0"
                 :
                 : "v"(static_cast<uint32_t>(State))
                 : "memory");
  }
#elif defined(__NVPTX__)
  // Use a runtime zero mask because ptxas can eliminate the AMD-style OR.
  State ^= Mask;

  // NOLINTNEXTLINE(bugprone-branch-clone)
  if constexpr (sizeof(StorageType) == sizeof(uint64_t)) {
    asm volatile("" : : "l"(State) : "memory");
  } else if constexpr (sizeof(StorageType) == sizeof(uint32_t)) {
    asm volatile("" : : "r"(State) : "memory");
  } else {
    asm volatile("" : : "h"(State) : "memory");
  }
#else
#error "unsupported GPU target"
#endif

  return gpu::readSteadyCounter();
}

template <auto Function, unsigned UnrollFactor, typename StorageType,
          typename... InputTypes>
void measureChain(uint32_t NumPasses, uint32_t ChainLength, StorageType Mask,
                  uint64_t *ElapsedTicks, StorageType *Output,
                  InputTypes... Inputs) {
  static_assert(UnrollFactor > 0, "unroll factor must be positive");
  static_assert(sizeof...(InputTypes) > 0, "at least one input is required");

  const auto FirstInput = getFirstInput(Inputs...);
  using ReturnType = decltype(Function(Inputs...));

  static_assert(__is_same(decltype(FirstInput), const ReturnType),
                "return type must match the first input type");
  static_assert(__is_same(ReturnType, _Float16) ||
                    __is_same(ReturnType, float) ||
                    __is_same(ReturnType, double),
                "first input type must be _Float16, float, or double");

  using FPBits = fputil::FPBits<ReturnType>;
  static_assert(__is_same(StorageType, typename FPBits::StorageType),
                "mask and output storage type must match the first input type");

  auto State = FPBits(FirstInput).storage();
  const auto DependentCall = makeDependentCall<Function>(Mask, Inputs...);

  uint64_t Start = 0;
  uint64_t Stop = 0;

#pragma clang loop unroll(disable)
  for (uint32_t Pass = 0; Pass < NumPasses; ++Pass) {
    Start = beginTiming(State, Mask);

#pragma clang loop unroll_count(UnrollFactor)
    for (uint32_t Step = 0; Step < ChainLength; ++Step)
      State = FPBits(DependentCall(State)).storage();

    Stop = endTiming(State, Mask);
  }

  ElapsedTicks[0] = Stop - Start;
  Output[0] = State;
}

} // namespace detail::latency

// The mask must be zero at runtime to preserve input bits and chain state.
// Pass it indirectly to encourage a single load before the timed loop.
template <auto Function, unsigned UnrollFactor, typename StorageType,
          typename... InputTypes>
void measureLatency(uint32_t NumPasses, uint32_t ChainLength,
                    uint64_t BatchSize, const StorageType *ZeroMask,
                    uint64_t *ElapsedTicks, StorageType *Output,
                    const InputTypes *...Inputs) {
  static_assert(UnrollFactor > 0, "unroll factor must be positive");
  static_assert(sizeof...(InputTypes) > 0, "at least one input is required");

  if (gpu::globalThreadId() != 0)
    return;

  const StorageType Mask = ZeroMask[0];

#pragma clang loop unroll(disable)
  for (uint64_t Index = 0; Index < BatchSize; ++Index) {
    detail::latency::measureChain<Function, UnrollFactor>(
        NumPasses, ChainLength, Mask, ElapsedTicks + Index, Output + Index,
        Inputs[Index]...);
  }
}

} // namespace gpu_libm_bench

#endif // GPU_LIBM_BENCH_KERNELS_COMMON_LATENCY_HPP
