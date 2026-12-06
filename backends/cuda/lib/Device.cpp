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
// Implements CUDA device selection, attributes, and resource creation.
//
//===----------------------------------------------------------------------===//

#include "Device.hpp"
#include "Driver.hpp"
#include "Stream.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <type_traits>
#include <utility>

namespace gpu_libm_bench::cuda {

//===----------------------------------------------------------------------===//
// Device selection
//===----------------------------------------------------------------------===//

static_assert(std::is_same_v<CUdevice, int>,
              "Device::Handle must match the CUDA device handle type");

Expected<int> getDeviceCount() {
  CUresult Result = cuInit(0);
  if (Result == CUDA_ERROR_NO_DEVICE)
    return 0;
  if (auto Err = check(Result, "cuInit"))
    return Err;

  int NumDevices = 0;
  if (auto Err = check(cuDeviceGetCount(&NumDevices), "cuDeviceGetCount"))
    return Err;

  return NumDevices;
}

Expected<Device> getDevice(int DeviceID) {
  if (DeviceID < 0)
    return Error{ErrorKind::InvalidArgument, "device ID must be nonnegative"};

  auto NumDevices = getDeviceCount();
  if (!NumDevices)
    return std::move(NumDevices).error();
  if (DeviceID >= *NumDevices)
    return Error{ErrorKind::InvalidArgument,
                 "device ID " + std::to_string(DeviceID) +
                     " is out of range; available device count is " +
                     std::to_string(*NumDevices)};

  Device SelectedDevice(DeviceID);
  if (auto Err =
          check(cuDeviceGet(&SelectedDevice.Handle, DeviceID), "cuDeviceGet"))
    return Err;

  return SelectedDevice;
}

//===----------------------------------------------------------------------===//
// Device information
//===----------------------------------------------------------------------===//

static Expected<std::uint64_t>
queryDeviceAttribute(CUdevice Device, CUdevice_attribute Attribute,
                     const char *AttributeName, int Minimum = 1) {
  int Value = 0;
  const auto Result = cuDeviceGetAttribute(&Value, Attribute, Device);
  if (Result == CUDA_SUCCESS && Value >= Minimum)
    return static_cast<std::uint64_t>(Value);

  const auto Operation =
      std::string("cuDeviceGetAttribute(") + AttributeName + ")";
  if (Result != CUDA_SUCCESS)
    return check(Result, Operation.c_str());
  return Error{ErrorKind::Runtime, Operation + " returned " +
                                       std::to_string(Value) + " (minimum " +
                                       std::to_string(Minimum) + ")"};
}

Expected<std::string> Device::getName() const {
  char Name[256] = {};
  if (auto Err =
          check(cuDeviceGetName(Name, sizeof(Name), Handle), "cuDeviceGetName"))
    return Err;

  return std::string(Name);
}

Expected<std::string> Device::getArchitecture() const {
  auto Major =
      queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                           "COMPUTE_CAPABILITY_MAJOR");
  if (!Major)
    return std::move(Major).error();

  auto Minor =
      queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                           "COMPUTE_CAPABILITY_MINOR", 0);
  if (!Minor)
    return std::move(Minor).error();

  return "sm_" + std::to_string(*Major) + std::to_string(*Minor);
}

Expected<std::uint64_t> Device::getAttribute(DeviceAttribute Attribute) const {
  switch (Attribute) {
  case DeviceAttribute::MultiprocessorCount:
    return queryDeviceAttribute(Handle,
                                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                "MULTIPROCESSOR_COUNT");
  case DeviceAttribute::WarpSize:
    return queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_WARP_SIZE,
                                "WARP_SIZE");
  case DeviceAttribute::DefaultClockFrequencyHz: {
    auto ClockKHz = queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
                                         "CLOCK_RATE", 0);
    if (!ClockKHz)
      return std::move(ClockKHz).error();
    return *ClockKHz * 1000;
  }
  case DeviceAttribute::TotalMemoryBytes: {
    std::size_t NumBytes = 0;
    if (auto Err =
            check(cuDeviceTotalMem(&NumBytes, Handle), "cuDeviceTotalMem"))
      return Err;
    return NumBytes;
  }
  case DeviceAttribute::L2CacheSizeBytes:
    return queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                                "L2_CACHE_SIZE", 0);
  case DeviceAttribute::MaxGridDimX:
    return queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                "MAX_GRID_DIM_X");
  case DeviceAttribute::MaxGridDimY:
    return queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
                                "MAX_GRID_DIM_Y");
  case DeviceAttribute::MaxGridDimZ:
    return queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
                                "MAX_GRID_DIM_Z");
  case DeviceAttribute::MaxBlockDimX:
    return queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
                                "MAX_BLOCK_DIM_X");
  case DeviceAttribute::MaxBlockDimY:
    return queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
                                "MAX_BLOCK_DIM_Y");
  case DeviceAttribute::MaxBlockDimZ:
    return queryDeviceAttribute(Handle, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
                                "MAX_BLOCK_DIM_Z");
  case DeviceAttribute::MaxThreadsPerBlock:
    return queryDeviceAttribute(Handle,
                                CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                "MAX_THREADS_PER_BLOCK");
  case DeviceAttribute::MaxSharedMemoryBytesPerBlock:
    return queryDeviceAttribute(Handle,
                                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                                "MAX_SHARED_MEMORY_PER_BLOCK");
  }
  return Error{ErrorKind::InvalidArgument, "unsupported device attribute"};
}

Expected<TimerInfo> Device::getTimerInfo() const {
  // %globaltimer reports nanoseconds, independently of the GPU core clock.
  return TimerInfo{"%globaltimer", 64, 1'000'000'000};
}

//===----------------------------------------------------------------------===//
// Resource creation
//===----------------------------------------------------------------------===//

Expected<DeviceBuffer> Device::createBuffer(std::size_t NumBytes) const {
  auto DeviceState = detail::DeviceStateTy::create(Handle);
  if (!DeviceState)
    return std::move(DeviceState).error();

  return DeviceBuffer::create(*std::move(DeviceState), NumBytes);
}

Expected<DeviceModule>
Device::loadModule(const std::filesystem::path &ImagePath) const {
  auto DeviceState = detail::DeviceStateTy::create(Handle);
  if (!DeviceState)
    return std::move(DeviceState).error();

  return DeviceModule::load(*std::move(DeviceState), ImagePath.string());
}

Expected<DeviceStream> Device::createStream() const {
  auto DeviceState = detail::DeviceStateTy::create(Handle);
  if (!DeviceState)
    return std::move(DeviceState).error();

  auto Guard =
      detail::CurrentContextGuard::create((*DeviceState)->getContext());
  if (!Guard)
    return std::move(Guard).error();

  CUstream Stream = nullptr;
  if (auto Err = check(cuStreamCreate(&Stream, CU_STREAM_NON_BLOCKING),
                       "cuStreamCreate"))
    return Err;

  return DeviceStream(*this, *std::move(DeviceState), Stream);
}

} // namespace gpu_libm_bench::cuda
