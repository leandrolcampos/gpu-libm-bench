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
// Implements CUDA device information and execution contexts.
//
//===----------------------------------------------------------------------===//

#include "Context.hpp"
#include "KernelProfiler.hpp"
#include "Utils.hpp"

#include <array>
#include <limits>

namespace gpu_libm_bench::cuda {

//===----------------------------------------------------------------------===//
// Context lifecycle
//===----------------------------------------------------------------------===//

DeviceContext::DeviceContext(DeviceContext &&Other) noexcept
    : DeviceState(std::move(Other.DeviceState)),
      Stream(std::exchange(Other.Stream, nullptr)),
      Profiler(std::move(Other.Profiler)) {}

DeviceContext::~DeviceContext() noexcept { reportCleanupError(release()); }

Expected<DeviceContext> DeviceContext::create(int DeviceID) {
  auto DeviceState = detail::DeviceStateTy::create(DeviceID);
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

  return DeviceContext(*std::move(DeviceState), Stream);
}

Error DeviceContext::release() {
  if (isReleased())
    return Error::success();

  Error Failure;
  {
    auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
    if (!Guard)
      return std::move(Guard).error();

    Failure = check(cuStreamSynchronize(static_cast<CUstream>(Stream)),
                    "cuStreamSynchronize");

    // The profiler uses the stream during cleanup.
    Profiler.reset();

    auto DestroyFailure = check(cuStreamDestroy(static_cast<CUstream>(Stream)),
                                "cuStreamDestroy");
    if (DestroyFailure) {
      if (Failure)
        Failure.Message += "; " + DestroyFailure.Message;
      else
        Failure = std::move(DestroyFailure);
    } else {
      Stream = nullptr;
    }
  }

  if (!Stream)
    DeviceState.reset();

  return Failure;
}

//===----------------------------------------------------------------------===//
// Device queries
//===----------------------------------------------------------------------===//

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

static Expected<std::uint32_t> getDeviceAttribute(CUdevice Device,
                                                  CUdevice_attribute Attribute,
                                                  const char *Operation,
                                                  int Minimum = 1) {
  int Value = 0;
  if (auto Err =
          check(cuDeviceGetAttribute(&Value, Attribute, Device), Operation))
    return Err;
  if (Value < Minimum)
    return Error{ErrorKind::Runtime,
                 std::string(Operation) + " for CUDA attribute " +
                     std::to_string(Attribute) + " returned " +
                     std::to_string(Value) + " (minimum " +
                     std::to_string(Minimum) + ")"};
  return static_cast<std::uint32_t>(Value);
}

static Expected<Dim3>
getLaunchDimLimit(CUdevice Device,
                  const std::array<CUdevice_attribute, 3> &Attributes,
                  const char *Operation) {
  std::array<std::uint32_t, 3> Limits{};
  for (std::size_t Axis = 0; Axis < Limits.size(); ++Axis) {
    auto Limit = getDeviceAttribute(Device, Attributes[Axis], Operation);
    if (!Limit)
      return std::move(Limit).error();
    Limits[Axis] = *Limit;
  }

  return Dim3{Limits[0], Limits[1], Limits[2]};
}

Expected<DeviceInfoTy> getDeviceInfo(int DeviceID) {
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

  CUdevice Device;
  if (auto Err = check(cuDeviceGet(&Device, DeviceID), "cuDeviceGet"))
    return Err;

  char Name[256] = {};
  if (auto Err =
          check(cuDeviceGetName(Name, sizeof(Name), Device), "cuDeviceGetName"))
    return Err;

  auto Major =
      getDeviceAttribute(Device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                         "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)");
  if (!Major)
    return std::move(Major).error();

  auto Minor =
      getDeviceAttribute(Device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                         "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)", 0);
  if (!Minor)
    return std::move(Minor).error();

  auto MultiprocessorCount =
      getDeviceAttribute(Device, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                         "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)");
  if (!MultiprocessorCount)
    return std::move(MultiprocessorCount).error();

  auto WarpSize = getDeviceAttribute(Device, CU_DEVICE_ATTRIBUTE_WARP_SIZE,
                                     "cuDeviceGetAttribute(WARP_SIZE)");
  if (!WarpSize)
    return std::move(WarpSize).error();

  auto ClockFrequencyKHz =
      getDeviceAttribute(Device, CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
                         "cuDeviceGetAttribute(CLOCK_RATE)", 0);
  if (!ClockFrequencyKHz)
    return std::move(ClockFrequencyKHz).error();

  std::size_t TotalMemoryBytes = 0;
  if (auto Err = check(cuDeviceTotalMem(&TotalMemoryBytes, Device),
                       "cuDeviceTotalMem"))
    return Err;

  auto L2CacheSizeBytes =
      getDeviceAttribute(Device, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                         "cuDeviceGetAttribute(L2_CACHE_SIZE)", 0);
  if (!L2CacheSizeBytes)
    return std::move(L2CacheSizeBytes).error();

  auto MaxGridDim = getLaunchDimLimit(Device,
                                      {CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                       CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
                                       CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z},
                                      "cuDeviceGetAttribute(MAX_GRID_DIM)");
  if (!MaxGridDim)
    return std::move(MaxGridDim).error();

  auto MaxBlockDim = getLaunchDimLimit(Device,
                                       {CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
                                        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
                                        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z},
                                       "cuDeviceGetAttribute(MAX_BLOCK_DIM)");
  if (!MaxBlockDim)
    return std::move(MaxBlockDim).error();

  auto MaxThreadsPerBlock =
      getDeviceAttribute(Device, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                         "cuDeviceGetAttribute(MAX_THREADS_PER_BLOCK)");
  if (!MaxThreadsPerBlock)
    return std::move(MaxThreadsPerBlock).error();

  auto MaxSharedMemoryBytesPerBlock = getDeviceAttribute(
      Device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
      "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK)");
  if (!MaxSharedMemoryBytesPerBlock)
    return std::move(MaxSharedMemoryBytesPerBlock).error();

  LaunchLimitsTy LaunchLimits{*MaxGridDim, *MaxBlockDim, *MaxThreadsPerBlock,
                              *MaxSharedMemoryBytesPerBlock};

  // %globaltimer reports nanoseconds, independently of the GPU core clock.
  return DeviceInfoTy{DeviceID,
                      Name,
                      "sm_" + std::to_string(*Major) + std::to_string(*Minor),
                      *MultiprocessorCount,
                      *WarpSize,
                      std::uint64_t{*ClockFrequencyKHz} * 1000,
                      TotalMemoryBytes,
                      *L2CacheSizeBytes,
                      LaunchLimits,
                      {"%globaltimer", 64, 1'000'000'000}};
}

//===----------------------------------------------------------------------===//
// Resources and memory transfers
//===----------------------------------------------------------------------===//

Expected<DeviceBuffer> DeviceContext::createBuffer(std::size_t NumBytes) const {
  if (auto Err = ensureActive())
    return Err;

  return DeviceBuffer::create(DeviceState, NumBytes);
}

Error DeviceContext::copyToDevice(DeviceBuffer &Destination, const void *Source,
                                  std::size_t NumBytes) const {
  if (auto Err = validateBuffer(Destination))
    return Err;
  if (NumBytes > Destination.getNumBytes())
    return Error{ErrorKind::InvalidArgument,
                 "copy exceeds destination device buffer capacity"};
  if (!NumBytes)
    return Error::success();
  if (!Source)
    return Error{ErrorKind::InvalidArgument, "copy source is null"};

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  if (auto Err = check(cuMemcpyHtoDAsync(Destination.Pointer, Source, NumBytes,
                                         static_cast<CUstream>(Stream)),
                       "cuMemcpyHtoDAsync"))
    return Err;

  return check(cuStreamSynchronize(static_cast<CUstream>(Stream)),
               "cuStreamSynchronize");
}

Error DeviceContext::copyToHost(void *Destination, const DeviceBuffer &Source,
                                std::size_t NumBytes) const {
  if (auto Err = validateBuffer(Source))
    return Err;
  if (NumBytes > Source.getNumBytes())
    return Error{ErrorKind::InvalidArgument,
                 "copy exceeds source device buffer capacity"};
  if (!NumBytes)
    return Error::success();
  if (!Destination)
    return Error{ErrorKind::InvalidArgument, "copy destination is null"};

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  if (auto Err = check(cuMemcpyDtoHAsync(Destination, Source.Pointer, NumBytes,
                                         static_cast<CUstream>(Stream)),
                       "cuMemcpyDtoHAsync"))
    return Err;

  return check(cuStreamSynchronize(static_cast<CUstream>(Stream)),
               "cuStreamSynchronize");
}

Expected<DeviceModule>
DeviceContext::loadModule(const std::string &Path) const {
  if (auto Err = ensureActive())
    return Err;

  return DeviceModule::load(DeviceState, Path);
}

//===----------------------------------------------------------------------===//
// Kernel execution
//===----------------------------------------------------------------------===//

struct DeviceContext::PreparedKernelLaunch {
  CUfunction Function;
  LaunchConfig Config;
  std::vector<CUdeviceptr> DevicePointers;
  std::vector<void *> Arguments;

  PreparedKernelLaunch(CUfunction Function, const LaunchConfig &Config,
                       std::size_t NumArguments)
      : Function(Function), Config(Config), DevicePointers(NumArguments) {
    Arguments.reserve(NumArguments);
  }

  // Argument addresses into DevicePointers remain valid when its storage moves.
  PreparedKernelLaunch(PreparedKernelLaunch &&Other) noexcept = default;
  PreparedKernelLaunch(const PreparedKernelLaunch &) = delete;
};

Error DeviceContext::launch(const DeviceKernel &Kernel,
                            const std::vector<KernelArgument> &KernelArguments,
                            const LaunchConfig &Config) const {
  auto Launch = prepareKernelLaunch(Kernel, KernelArguments, Config);
  if (!Launch)
    return std::move(Launch).error();

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  if (auto Err = enqueueKernel(*Launch))
    return Err;

  return check(cuStreamSynchronize(static_cast<CUstream>(Stream)),
               "cuStreamSynchronize");
}

Expected<KernelProfile>
DeviceContext::profile(const DeviceKernel &Kernel,
                       const std::vector<KernelArgument> &KernelArguments,
                       const LaunchConfig &Config,
                       const std::set<KernelMetric> &Metrics,
                       const ProfilingImageResolver &ImageResolver) const {
  auto Launch = prepareKernelLaunch(Kernel, KernelArguments, Config);
  if (!Launch)
    return std::move(Launch).error();

  auto SelectedMetrics = detail::KernelProfiler::selectMetrics(Metrics);
  if (!SelectedMetrics)
    return std::move(SelectedMetrics).error();

  if (!Profiler)
    if (auto Err = initializeProfiler(ImageResolver))
      return Err;

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  return Profiler->profile([&] { return enqueueKernel(*Launch); },
                           *SelectedMetrics);
}

//===----------------------------------------------------------------------===//
// Internal helpers
//===----------------------------------------------------------------------===//

DeviceContext::DeviceContext(std::shared_ptr<detail::DeviceStateTy> DeviceState,
                             void *Stream)
    : DeviceState(std::move(DeviceState)), Stream(Stream) {}

Expected<DeviceContext::PreparedKernelLaunch>
DeviceContext::prepareKernelLaunch(
    const DeviceKernel &Kernel,
    const std::vector<KernelArgument> &KernelArguments,
    const LaunchConfig &Config) const {
  if (auto Err = validateKernel(Kernel))
    return Err;
  if (!Config.isValid())
    return Error{ErrorKind::InvalidArgument,
                 "invalid kernel launch configuration"};
  if (Config.DynamicSharedMemoryBytes >
      std::numeric_limits<unsigned int>::max())
    return Error{ErrorKind::InvalidArgument,
                 "dynamic_shared_memory_bytes exceeds CUDA launch limit (" +
                     std::to_string(std::numeric_limits<unsigned int>::max()) +
                     " bytes)"};

  PreparedKernelLaunch Launch(static_cast<CUfunction>(Kernel.Function), Config,
                              KernelArguments.size());
  for (std::size_t Index = 0; Index < KernelArguments.size(); ++Index) {
    if (const auto *Buffer =
            std::get_if<const DeviceBuffer *>(&KernelArguments[Index])) {
      if (!*Buffer)
        return Error{ErrorKind::InvalidArgument,
                     "kernel argument has a null buffer"};
      if (auto Err = validateBuffer(**Buffer))
        return Err;

      Launch.DevicePointers[Index] = (*Buffer)->Pointer;
      Launch.Arguments.push_back(&Launch.DevicePointers[Index]);
    } else {
      const auto *Scalar = std::get<const void *>(KernelArguments[Index]);
      if (!Scalar)
        return Error{ErrorKind::InvalidArgument,
                     "kernel scalar storage is null"};

      // The driver takes a mutable pointer to caller-owned scalar storage.
      Launch.Arguments.push_back(const_cast<void *>(Scalar));
    }
  }
  return Launch;
}

Error DeviceContext::initializeProfiler(
    const ProfilingImageResolver &ImageResolver) const {
  if (!ImageResolver)
    return Error{ErrorKind::InvalidArgument,
                 "profiling image resolver is empty"};

  // Resolve without making this CUDA context current across a caller callback.
  auto Path = ImageResolver();
  if (!Path)
    return std::move(Path).error();
  if (Profiler)
    return Error::success();
  if (!Path->is_absolute())
    return Error{ErrorKind::InvalidArgument,
                 "profiling image path must be absolute: " + Path->string()};

  auto Module = loadModule(Path->string());
  if (!Module)
    return std::move(Module).error();

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  auto Created = detail::KernelProfiler::create(
      DeviceState->getContext(), static_cast<CUstream>(Stream), *Module);
  if (!Created)
    return std::move(Created).error();

  Profiler = *std::move(Created);
  return Error::success();
}

Error DeviceContext::enqueueKernel(PreparedKernelLaunch &Launch) const {
  const auto &Config = Launch.Config;
  return check(
      cuLaunchKernel(
          Launch.Function, Config.GridDim.X, Config.GridDim.Y, Config.GridDim.Z,
          Config.BlockDim.X, Config.BlockDim.Y, Config.BlockDim.Z,
          static_cast<unsigned int>(Config.DynamicSharedMemoryBytes),
          static_cast<CUstream>(Stream), Launch.Arguments.data(), nullptr),
      "cuLaunchKernel");
}

Error DeviceContext::ensureActive() const {
  if (isReleased())
    return Error{ErrorKind::Runtime, "device context has been released"};

  return Error::success();
}

Error DeviceContext::validateBuffer(const DeviceBuffer &Buffer) const {
  if (auto Err = ensureActive())
    return Err;

  if (!Buffer.DeviceState)
    return Error{ErrorKind::InvalidArgument, "device buffer is invalid"};
  if (Buffer.DeviceState->getContext() != DeviceState->getContext())
    return Error{ErrorKind::InvalidArgument,
                 "device buffer belongs to a different CUDA device"};

  return Error::success();
}

Error DeviceContext::validateKernel(const DeviceKernel &Kernel) const {
  if (auto Err = ensureActive())
    return Err;

  if (!Kernel.Module)
    return Error{ErrorKind::InvalidArgument, "kernel is invalid"};
  if (Kernel.getDeviceState()->getContext() != DeviceState->getContext())
    return Error{ErrorKind::InvalidArgument,
                 "kernel belongs to a different CUDA device"};

  return Error::success();
}

} // namespace gpu_libm_bench::cuda
