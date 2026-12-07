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
// GPU execution stream interface.
//
//===----------------------------------------------------------------------===//

#ifndef GPU_LIBM_BENCH_COMMON_STREAM_HPP
#define GPU_LIBM_BENCH_COMMON_STREAM_HPP

#include "Device.hpp"
#include "Launch.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <set>
#include <variant>
#include <vector>

#ifndef GPU_LIBM_BENCH_BACKEND
#error "GPU_LIBM_BENCH_BACKEND must be defined"
#endif

namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND {

namespace detail {
class KernelProfiler;
} // namespace detail

using KernelArgument = std::variant<const DeviceBuffer *, const void *>;
using ProfilingImageResolver = std::function<Expected<std::filesystem::path>()>;

class DeviceStream {
public:
  DeviceStream(DeviceStream &&Other) noexcept;
  ~DeviceStream() noexcept;

  DeviceStream(const DeviceStream &) = delete;
  DeviceStream &operator=(const DeviceStream &) = delete;
  DeviceStream &operator=(DeviceStream &&) = delete;

  Device getDevice() const noexcept { return SelectedDevice; }
  bool isReleased() const noexcept { return !StreamHandle; }
  Error release();

  // For copies and kernel launches, keep the host and device resources used by
  // each operation valid until it completes.
  Error copyToDevice(DeviceBuffer &Destination, const void *Source,
                     std::size_t NumBytes);
  Error copyFromDevice(void *Destination, const DeviceBuffer &Source,
                       std::size_t NumBytes);

  Error launch(const DeviceKernel &Kernel,
               const std::vector<KernelArgument> &KernelArguments,
               const LaunchConfig &Config);

  Expected<KernelProfile>
  launchAndProfile(const DeviceKernel &Kernel,
                   const std::vector<KernelArgument> &KernelArguments,
                   const LaunchConfig &Config,
                   const std::set<KernelMetric> &Metrics,
                   const ProfilingImageResolver &ImageResolver);

private:
  friend class Device;

  struct PreparedKernelLaunch;

  DeviceStream(Device SelectedDevice,
               std::shared_ptr<detail::DeviceStateTy> DeviceState,
               void *StreamHandle);

  Expected<PreparedKernelLaunch>
  prepareKernelLaunch(const DeviceKernel &Kernel,
                      const std::vector<KernelArgument> &KernelArguments,
                      const LaunchConfig &Config) const;
  Error initializeProfiler(const ProfilingImageResolver &ImageResolver);
  Error enqueueKernel(PreparedKernelLaunch &Launch) const;

  Error ensureActive() const;
  Error validateBuffer(const DeviceBuffer &Buffer) const;
  Error validateKernel(const DeviceKernel &Kernel) const;

  Device SelectedDevice;
  std::shared_ptr<detail::DeviceStateTy> DeviceState;
  void *StreamHandle;
  std::unique_ptr<detail::KernelProfiler> Profiler;
};

} // namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND

#endif // GPU_LIBM_BENCH_COMMON_STREAM_HPP
