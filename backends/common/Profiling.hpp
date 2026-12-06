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
// Device timer information and kernel profiling metrics and results.
//
//===----------------------------------------------------------------------===//

#ifndef GPU_LIBM_BENCH_COMMON_PROFILING_HPP
#define GPU_LIBM_BENCH_COMMON_PROFILING_HPP

#include <cstdint>
#include <optional>
#include <string>

#ifndef GPU_LIBM_BENCH_BACKEND
#error "GPU_LIBM_BENCH_BACKEND must be defined"
#endif

namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND {

struct TimerInfo {
  std::string Source;
  std::uint32_t CounterBits;
  std::uint64_t FrequencyHz;
};

enum class KernelMetric : std::uint8_t {
  ClockFrequency,
  Duration,
};

struct KernelProfile {
  std::optional<double> ClockFrequencyHz;
  std::optional<double> DurationMs;
};

} // namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND

#endif // GPU_LIBM_BENCH_COMMON_PROFILING_HPP
