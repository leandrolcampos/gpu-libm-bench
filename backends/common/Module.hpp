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
// Loaded device modules and kernel resources.
//
//===----------------------------------------------------------------------===//

#ifndef GPU_LIBM_BENCH_COMMON_MODULE_HPP
#define GPU_LIBM_BENCH_COMMON_MODULE_HPP

#include "Expected.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

#ifndef GPU_LIBM_BENCH_BACKEND
#error "GPU_LIBM_BENCH_BACKEND must be defined"
#endif

namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND {

namespace detail {
class DeviceStateTy;
class KernelProfiler;
class ModuleState;
} // namespace detail

enum class KernelAttribute : std::uint8_t {
  MaxThreadsPerBlock,
  StaticSharedMemoryBytes,

  RegistersPerThread,
  LocalMemoryBytesPerThread,
};

class DeviceKernel {
public:
  DeviceKernel(const DeviceKernel &) = delete;
  DeviceKernel &operator=(const DeviceKernel &) = delete;
  DeviceKernel(DeviceKernel &&) noexcept = default;
  DeviceKernel &operator=(DeviceKernel &&) = delete;

  Expected<std::uint64_t> getAttribute(KernelAttribute Attribute) const;
  Expected<int> getMaxActiveBlocksPerMultiprocessor(
      int ThreadsPerBlock, std::size_t DynamicSharedMemoryBytes = 0) const;

private:
  friend class DeviceContext;
  friend class DeviceModule;
  friend class detail::KernelProfiler;

  DeviceKernel(std::shared_ptr<detail::ModuleState> Module, void *Function);
  const std::shared_ptr<detail::DeviceStateTy> &getDeviceState() const;

  std::shared_ptr<detail::ModuleState> Module;
  void *Function;
};

class DeviceModule {
public:
  DeviceModule(const DeviceModule &) = delete;
  DeviceModule &operator=(const DeviceModule &) = delete;
  DeviceModule(DeviceModule &&) noexcept = default;
  DeviceModule &operator=(DeviceModule &&) = delete;

  Expected<DeviceKernel> getKernel(const std::string &Symbol) const;

private:
  friend class DeviceContext;
  friend class detail::KernelProfiler;

  explicit DeviceModule(std::shared_ptr<detail::ModuleState> Storage);
  static Expected<DeviceModule>
  load(std::shared_ptr<detail::DeviceStateTy> DeviceState,
       const std::string &Path);

  std::shared_ptr<detail::ModuleState> Storage;
};

} // namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND

#endif // GPU_LIBM_BENCH_COMMON_MODULE_HPP
