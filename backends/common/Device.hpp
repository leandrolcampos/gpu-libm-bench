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
// GPU device interface.
//
//===----------------------------------------------------------------------===//

#ifndef GPU_LIBM_BENCH_COMMON_DEVICE_HPP
#define GPU_LIBM_BENCH_COMMON_DEVICE_HPP

#include "Expected.hpp"
#include "Memory.hpp"
#include "Module.hpp"
#include "Profiling.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

#ifndef GPU_LIBM_BENCH_BACKEND
#error "GPU_LIBM_BENCH_BACKEND must be defined"
#endif

namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND {

enum class DeviceAttribute : std::uint8_t {
  MultiprocessorCount,
  WarpSize,
  DefaultClockFrequencyHz,

  TotalMemoryBytes,
  L2CacheSizeBytes,

  MaxGridDimX,
  MaxGridDimY,
  MaxGridDimZ,
  MaxBlockDimX,
  MaxBlockDimY,
  MaxBlockDimZ,
  MaxThreadsPerBlock,
  MaxSharedMemoryBytesPerBlock,
};

class DeviceStream;

class Device {
public:
  int getID() const noexcept { return DeviceID; }
  Expected<std::string> getName() const;
  Expected<std::string> getArchitecture() const;
  Expected<std::uint64_t> getAttribute(DeviceAttribute Attribute) const;
  Expected<TimerInfo> getTimerInfo() const;

  Expected<DeviceBuffer> createBuffer(std::size_t NumBytes) const;
  Expected<DeviceModule>
  loadModule(const std::filesystem::path &ImagePath) const;
  Expected<DeviceStream> createStream() const;

private:
  friend Expected<Device> getDevice(int DeviceID);

  explicit Device(int DeviceID) noexcept : DeviceID(DeviceID) {}

  int DeviceID;
  int DeviceHandle = 0;
};

Expected<int> getDeviceCount();
Expected<Device> getDevice(int DeviceID);

} // namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND

#endif // GPU_LIBM_BENCH_COMMON_DEVICE_HPP
