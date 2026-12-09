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

//===----------------------------------------------------------------------===//
// Bit encoding
//===----------------------------------------------------------------------===//

template <typename InputType> inline auto toInputBits(InputType Input) {
  if constexpr (__is_same(InputType, int)) {
    return __builtin_bit_cast(uint32_t, Input);
  } else if constexpr (__is_same(InputType, _Float16) ||
                       __is_same(InputType, float) ||
                       __is_same(InputType, double)) {
    return fputil::FPBits<InputType>(Input).storage();
  } else {
    static_assert(!__is_same(InputType, InputType),
                  "unsupported latency input type");
  }
}

template <typename InputType, typename StorageType>
inline InputType fromInputBits(StorageType Bits) {
  if constexpr (__is_same(InputType, int)) {
    return __builtin_bit_cast(InputType, static_cast<uint32_t>(Bits));
  } else {
    using FPBits = fputil::FPBits<InputType>;
    return FPBits(static_cast<typename FPBits::StorageType>(Bits)).value();
  }
}

//===----------------------------------------------------------------------===//
// Dependency chaining
//===----------------------------------------------------------------------===//

// Every input depends on the previous result via conditional selection on a
// runtime zero mask, preserving the original input bits while preventing the
// compiler from breaking the dependency chain.

#if defined(__AMDGCN__)

template <typename InputType>
constexpr unsigned NumInputWords =
    sizeof(decltype(toInputBits(InputType{}))) == sizeof(uint64_t) ? 2 : 1;

template <unsigned NumWords> struct PackedInputWords {
  uint32_t Values[NumWords];
};

template <typename... InputTypes>
inline auto packInputWords(InputTypes... Inputs) {
  PackedInputWords<(NumInputWords<InputTypes> + ...)> Words;
  unsigned Index = 0;

  (
      [&] {
        const auto Bits = toInputBits(Inputs);
        Words.Values[Index++] = static_cast<uint32_t>(Bits);
        if constexpr (NumInputWords<InputTypes> == 2)
          Words.Values[Index++] = static_cast<uint32_t>(Bits >> 32U);
      }(),
      ...);

  return Words;
}

template <typename InputType, unsigned Offset, unsigned NumWords>
inline InputType unpackInput(const PackedInputWords<NumWords> &Words) {
  if constexpr (NumInputWords<InputType> == 2) {
    const uint64_t High = Words.Values[Offset + 1];
    return fromInputBits<InputType>((High << 32U) | Words.Values[Offset]);
  }

  return fromInputBits<InputType>(Words.Values[Offset]);
}

template <auto Function, unsigned Offset, typename InputType,
          typename... OtherInputTypes, unsigned NumWords,
          typename... ReadyInputTypes>
inline auto unpackAndCall(const PackedInputWords<NumWords> &Words,
                          ReadyInputTypes... ReadyInputs) {
  const InputType Input = unpackInput<InputType, Offset>(Words);

  if constexpr (sizeof...(OtherInputTypes) == 0) {
    return Function(ReadyInputs..., Input);
  } else {
    return unpackAndCall<Function, Offset + NumInputWords<InputType>,
                         OtherInputTypes...>(Words, ReadyInputs..., Input);
  }
}

// Keep the comparison and selections in one block so the AMD backend
// cannot interleave arithmetic, control flow, or waits between them.
#define GPU_LIBM_BENCH_DEPENDENCY_BLOCK(Selections, ...)                       \
  asm volatile(".macro .Lmake_dependent%= vcc\n"                               \
               "v_cmp_ne_u32 \\vcc, %[Condition], 0\n" Selections ".endm\n"    \
               ".if %c[Wave32]\n"                                              \
               ".Lmake_dependent%= vcc_lo\n"                                   \
               ".else\n"                                                       \
               ".Lmake_dependent%= vcc\n"                                      \
               ".endif\n"                                                      \
               ".purgem .Lmake_dependent%=" __VA_ARGS__)

#define GPU_LIBM_BENCH_DEPENDENT_WORD(Index)                                   \
  "v_cndmask_b32 %[Out" #Index "], %[In" #Index "], %[State], \\vcc\n"

template <bool Wave32, unsigned Offset = 0, unsigned NumWords>
inline void makeDependentWords(const PackedInputWords<NumWords> &InputWords,
                               PackedInputWords<NumWords> &DependentWords,
                               uint32_t State, uint32_t Condition) {
  constexpr unsigned NumRemainingWords = NumWords - Offset;
  uint32_t *Output = DependentWords.Values + Offset;
  const uint32_t *Input = InputWords.Values + Offset;

  // Early clobber keeps later input words and the state live.
  // clang-format off
  if constexpr (NumRemainingWords == 1) {
    GPU_LIBM_BENCH_DEPENDENCY_BLOCK(
        GPU_LIBM_BENCH_DEPENDENT_WORD(0),
        : [Out0] "=&v"(Output[0])
        : [Wave32] "i"(Wave32), [Condition] "v"(Condition), [State] "v"(State),
          [In0] "v"(Input[0])
        : "vcc");
  } else if constexpr (NumRemainingWords == 2) {
    GPU_LIBM_BENCH_DEPENDENCY_BLOCK(
        GPU_LIBM_BENCH_DEPENDENT_WORD(0) GPU_LIBM_BENCH_DEPENDENT_WORD(1),
        : [Out0] "=&v"(Output[0]), [Out1] "=&v"(Output[1])
        : [Wave32] "i"(Wave32), [Condition] "v"(Condition), [State] "v"(State),
          [In0] "v"(Input[0]), [In1] "v"(Input[1])
        : "vcc");
  } else if constexpr (NumRemainingWords == 3) {
    GPU_LIBM_BENCH_DEPENDENCY_BLOCK(
        GPU_LIBM_BENCH_DEPENDENT_WORD(0) GPU_LIBM_BENCH_DEPENDENT_WORD(1)
        GPU_LIBM_BENCH_DEPENDENT_WORD(2),
        : [Out0] "=&v"(Output[0]), [Out1] "=&v"(Output[1]),
          [Out2] "=&v"(Output[2])
        : [Wave32] "i"(Wave32), [Condition] "v"(Condition), [State] "v"(State),
          [In0] "v"(Input[0]), [In1] "v"(Input[1]),
          [In2] "v"(Input[2])
        : "vcc");
  } else if constexpr (NumRemainingWords == 4) {
    GPU_LIBM_BENCH_DEPENDENCY_BLOCK(
        GPU_LIBM_BENCH_DEPENDENT_WORD(0) GPU_LIBM_BENCH_DEPENDENT_WORD(1)
        GPU_LIBM_BENCH_DEPENDENT_WORD(2) GPU_LIBM_BENCH_DEPENDENT_WORD(3),
        : [Out0] "=&v"(Output[0]), [Out1] "=&v"(Output[1]),
          [Out2] "=&v"(Output[2]), [Out3] "=&v"(Output[3])
        : [Wave32] "i"(Wave32), [Condition] "v"(Condition), [State] "v"(State),
          [In0] "v"(Input[0]), [In1] "v"(Input[1]),
          [In2] "v"(Input[2]), [In3] "v"(Input[3])
        : "vcc");
  } else if constexpr (NumRemainingWords == 5) {
    GPU_LIBM_BENCH_DEPENDENCY_BLOCK(
        GPU_LIBM_BENCH_DEPENDENT_WORD(0) GPU_LIBM_BENCH_DEPENDENT_WORD(1)
        GPU_LIBM_BENCH_DEPENDENT_WORD(2) GPU_LIBM_BENCH_DEPENDENT_WORD(3)
        GPU_LIBM_BENCH_DEPENDENT_WORD(4),
        : [Out0] "=&v"(Output[0]), [Out1] "=&v"(Output[1]),
          [Out2] "=&v"(Output[2]), [Out3] "=&v"(Output[3]),
          [Out4] "=&v"(Output[4])
        : [Wave32] "i"(Wave32), [Condition] "v"(Condition), [State] "v"(State),
          [In0] "v"(Input[0]), [In1] "v"(Input[1]),
          [In2] "v"(Input[2]), [In3] "v"(Input[3]),
          [In4] "v"(Input[4])
        : "vcc");
  } else {
    GPU_LIBM_BENCH_DEPENDENCY_BLOCK(
        GPU_LIBM_BENCH_DEPENDENT_WORD(0) GPU_LIBM_BENCH_DEPENDENT_WORD(1)
        GPU_LIBM_BENCH_DEPENDENT_WORD(2) GPU_LIBM_BENCH_DEPENDENT_WORD(3)
        GPU_LIBM_BENCH_DEPENDENT_WORD(4) GPU_LIBM_BENCH_DEPENDENT_WORD(5),
        : [Out0] "=&v"(Output[0]), [Out1] "=&v"(Output[1]),
          [Out2] "=&v"(Output[2]), [Out3] "=&v"(Output[3]),
          [Out4] "=&v"(Output[4]), [Out5] "=&v"(Output[5])
        : [Wave32] "i"(Wave32), [Condition] "v"(Condition), [State] "v"(State),
          [In0] "v"(Input[0]), [In1] "v"(Input[1]),
          [In2] "v"(Input[2]), [In3] "v"(Input[3]),
          [In4] "v"(Input[4]), [In5] "v"(Input[5])
        : "vcc");
    // clang-format on

    // Three binary64 inputs fit in one block. Wider tuples use another block.
    if constexpr (NumRemainingWords > 6)
      makeDependentWords<Wave32, Offset + 6>(InputWords, DependentWords, State,
                                             Condition);
  }
}

#undef GPU_LIBM_BENCH_DEPENDENT_WORD
#undef GPU_LIBM_BENCH_DEPENDENCY_BLOCK

template <auto Function, typename... InputTypes>
inline auto makeDependentInvoker(InputTypes... Inputs) {
  const auto InputWords = packInputWords(Inputs...);

  return [InputWords](uint32_t StateWord, uint32_t Condition) {
    PackedInputWords<(NumInputWords<InputTypes> + ...)> DependentWords;

    if (gpu::warpSize() == 32)
      makeDependentWords<true>(InputWords, DependentWords, StateWord,
                               Condition);
    else
      makeDependentWords<false>(InputWords, DependentWords, StateWord,
                                Condition);

    return unpackAndCall<Function, 0, InputTypes...>(DependentWords);
  };
}

#elif defined(__NVPTX__)

inline uint32_t makeDependentWord(uint32_t Input, uint32_t State,
                                  uint32_t Condition) {
  uint32_t Dependent;

  // Inline PTX has no predicate constraint. ptxas shares the comparison
  // across selections that use the same condition.
  asm volatile("{ .reg .pred p;\n"
               "  setp.ne.u32 p, %3, 0;\n"
               "  selp.b32 %0, %2, %1, p; }"
               : "=r"(Dependent)
               : "r"(Input), "r"(State), "r"(Condition));

  return Dependent;
}

template <typename StorageType>
inline StorageType makeDependentBits(StorageType Input, uint32_t State,
                                     uint32_t Condition) {
  const uint32_t Low =
      makeDependentWord(static_cast<uint32_t>(Input), State, Condition);

  if constexpr (sizeof(StorageType) == sizeof(uint64_t)) {
    const uint32_t High = makeDependentWord(static_cast<uint32_t>(Input >> 32U),
                                            State, Condition);
    return (static_cast<uint64_t>(High) << 32U) | Low;
  }

  return static_cast<StorageType>(Low);
}

template <typename InputType>
inline InputType makeDependentInput(InputType Input, uint32_t State,
                                    uint32_t Condition) {
  return fromInputBits<InputType>(
      makeDependentBits(toInputBits(Input), State, Condition));
}

template <auto Function, typename... InputTypes>
inline auto makeDependentInvoker(InputTypes... Inputs) {
  return [Inputs...](uint32_t StateWord, uint32_t Condition) {
    return Function(makeDependentInput(Inputs, StateWord, Condition)...);
  };
}

#else
#error "unsupported GPU target"
#endif // __AMDGCN__

template <typename StorageType> inline uint32_t foldState(StorageType State) {
  uint32_t StateWord = static_cast<uint32_t>(State);

  // Even a 32-bit input must depend on both halves of a 64-bit result.
  if constexpr (sizeof(StorageType) == sizeof(uint64_t))
    StateWord |= static_cast<uint32_t>(State >> 32U);

  return StateWord;
}

template <auto Function, typename StorageType, typename... InputTypes>
inline auto makeDependentCall(StorageType Mask, InputTypes... Inputs) {
  const auto Invoke = makeDependentInvoker<Function>(Inputs...);
  const uint32_t MaskWord = static_cast<uint32_t>(Mask);

  return [MaskWord, Invoke](StorageType State) {
    const uint32_t StateWord = foldState(State);
    return Invoke(StateWord, StateWord & MaskWord);
  };
}

//===----------------------------------------------------------------------===//
// Timing anchors
//===----------------------------------------------------------------------===//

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
#endif // __AMDGCN__

  return gpu::readSteadyCounter();
}

//===----------------------------------------------------------------------===//
// Latency measurement
//===----------------------------------------------------------------------===//

template <typename FirstType, typename... OtherTypes>
constexpr FirstType getFirstInput(FirstType First,
                                  const OtherTypes &...) noexcept {
  return First;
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

// Pass the runtime zero mask indirectly to encourage one load before timing.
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
