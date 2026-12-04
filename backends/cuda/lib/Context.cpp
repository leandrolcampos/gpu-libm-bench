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
#include <filesystem>

namespace gpu_libm_bench::cuda {

//===----------------------------------------------------------------------===//
// Context lifecycle
//===----------------------------------------------------------------------===//

DeviceContext::DeviceContext(DeviceContext &&Other) noexcept
    : DeviceState(std::move(Other.DeviceState)),
      Stream(std::exchange(Other.Stream, nullptr)),
      SupportImagePath(std::move(Other.SupportImagePath)),
      SupportModule(std::move(Other.SupportModule)),
      Profiler(std::move(Other.Profiler)) {}

DeviceContext::~DeviceContext() noexcept { reportCleanupError(release()); }

Expected<DeviceContext> DeviceContext::create(int DeviceID) {
  auto DeviceState = detail::DeviceStateTy::create(DeviceID);
  if (!DeviceState)
    return std::move(DeviceState).error();

  auto DeviceInfo = getDeviceInfo(DeviceID);
  if (!DeviceInfo)
    return std::move(DeviceInfo).error();

  auto Guard =
      detail::CurrentContextGuard::create((*DeviceState)->getContext());
  if (!Guard)
    return std::move(Guard).error();

  CUstream Stream = nullptr;
  if (auto Err = check(cuStreamCreate(&Stream, CU_STREAM_NON_BLOCKING),
                       "cuStreamCreate"))
    return Err;

  return DeviceContext(*std::move(DeviceState), Stream,
                       DeviceInfo->Architecture);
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

    // The profiler uses the support module and stream during cleanup.
    Profiler.reset();
    SupportModule.reset();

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

static Expected<Dim3>
getLaunchDimLimit(CUdevice Device,
                  const std::array<CUdevice_attribute, 3> &Attributes,
                  const char *Operation) {
  std::array<int, 3> Limits{};
  for (std::size_t Axis = 0; Axis < Limits.size(); ++Axis) {
    if (auto Err =
            check(cuDeviceGetAttribute(&Limits[Axis], Attributes[Axis], Device),
                  Operation))
      return Err;
  }

  return Dim3{static_cast<std::uint32_t>(Limits[0]),
              static_cast<std::uint32_t>(Limits[1]),
              static_cast<std::uint32_t>(Limits[2])};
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

  int Major = 0;
  int Minor = 0;
  if (auto Err = check(
          cuDeviceGetAttribute(
              &Major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, Device),
          "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)"))
    return Err;
  if (auto Err = check(
          cuDeviceGetAttribute(
              &Minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, Device),
          "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)"))
    return Err;

  int MultiprocessorCount = 0;
  if (auto Err = check(cuDeviceGetAttribute(
                           &MultiprocessorCount,
                           CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, Device),
                       "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)"))
    return Err;

  int WarpSize = 0;
  if (auto Err = check(cuDeviceGetAttribute(
                           &WarpSize, CU_DEVICE_ATTRIBUTE_WARP_SIZE, Device),
                       "cuDeviceGetAttribute(WARP_SIZE)"))
    return Err;

  int ClockFrequencyKHz = 0;
  if (auto Err =
          check(cuDeviceGetAttribute(&ClockFrequencyKHz,
                                     CU_DEVICE_ATTRIBUTE_CLOCK_RATE, Device),
                "cuDeviceGetAttribute(CLOCK_RATE)"))
    return Err;

  std::size_t TotalMemoryBytes = 0;
  if (auto Err = check(cuDeviceTotalMem(&TotalMemoryBytes, Device),
                       "cuDeviceTotalMem"))
    return Err;

  int L2CacheSizeBytes = 0;
  if (auto Err =
          check(cuDeviceGetAttribute(&L2CacheSizeBytes,
                                     CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, Device),
                "cuDeviceGetAttribute(L2_CACHE_SIZE)"))
    return Err;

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

  int MaxThreadsPerBlock = 0;
  if (auto Err = check(cuDeviceGetAttribute(
                           &MaxThreadsPerBlock,
                           CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, Device),
                       "cuDeviceGetAttribute(MAX_THREADS_PER_BLOCK)"))
    return Err;

  int MaxSharedMemoryBytesPerBlock = 0;
  if (auto Err =
          check(cuDeviceGetAttribute(
                    &MaxSharedMemoryBytesPerBlock,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, Device),
                "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK)"))
    return Err;

  LaunchLimitsTy LaunchLimits{
      *MaxGridDim, *MaxBlockDim, static_cast<std::uint32_t>(MaxThreadsPerBlock),
      static_cast<std::size_t>(MaxSharedMemoryBytesPerBlock)};

  // %globaltimer reports nanoseconds, independently of the GPU core clock.
  return DeviceInfoTy{DeviceID,
                      Name,
                      "sm_" + std::to_string(Major) + std::to_string(Minor),
                      static_cast<std::uint32_t>(MultiprocessorCount),
                      static_cast<std::uint32_t>(WarpSize),
                      static_cast<std::uint64_t>(ClockFrequencyKHz) * 1000,
                      TotalMemoryBytes,
                      static_cast<std::size_t>(L2CacheSizeBytes),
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

Error DeviceContext::launch(const DeviceKernel &Kernel,
                            const std::vector<KernelArgument> &KernelArguments,
                            const LaunchConfig &Config) const {
  if (auto Err = ensureActive())
    return Err;

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  if (auto Err = enqueueKernel(Kernel, KernelArguments, Config))
    return Err;

  return check(cuStreamSynchronize(static_cast<CUstream>(Stream)),
               "cuStreamSynchronize");
}

Expected<KernelProfile>
DeviceContext::profile(const DeviceKernel &Kernel,
                       const std::vector<KernelArgument> &KernelArguments,
                       const LaunchConfig &Config,
                       const std::set<KernelMetric> &Metrics) const {
  if (auto Err = validateKernel(Kernel))
    return Err;

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  if (!Profiler) {
    if (auto Err = detail::KernelProfiler::validateMetrics(Metrics))
      return Err;

    auto Module = getSupportModule();
    if (!Module)
      return std::move(Module).error();

    auto Created = detail::KernelProfiler::create(
        DeviceState->getContext(), static_cast<CUstream>(Stream), **Module);
    if (!Created)
      return std::move(Created).error();

    Profiler = *std::move(Created);
  }

  return Profiler->profile(
      [&] { return enqueueKernel(Kernel, KernelArguments, Config); }, Metrics);
}

//===----------------------------------------------------------------------===//
// Support image configuration
//===----------------------------------------------------------------------===//

static std::filesystem::path ImagesBuildRoot;

static std::string getSupportImagePath(const std::string &Architecture) {
  if (ImagesBuildRoot.empty())
    return {};

  return (ImagesBuildRoot / "cuda" / Architecture / "support" / "support.cubin")
      .string();
}

Error detail::setImagesBuildRoot(const std::string &Root) {
  std::filesystem::path Path(Root);
  if (Path.empty() || !Path.is_absolute())
    return Error{ErrorKind::InvalidArgument,
                 "kernel images build root must be an absolute path"};

  Path = Path.lexically_normal();
  if (!ImagesBuildRoot.empty() && ImagesBuildRoot != Path)
    return Error{ErrorKind::InvalidArgument,
                 "kernel images build root is already configured"};

  ImagesBuildRoot = std::move(Path);
  return Error::success();
}

//===----------------------------------------------------------------------===//
// Internal helpers
//===----------------------------------------------------------------------===//

DeviceContext::DeviceContext(std::shared_ptr<detail::DeviceStateTy> DeviceState,
                             void *Stream, const std::string &Architecture)
    : DeviceState(std::move(DeviceState)), Stream(Stream),
      SupportImagePath(getSupportImagePath(Architecture)) {}

Expected<const DeviceModule *> DeviceContext::getSupportModule() const {
  if (auto Err = ensureActive())
    return Err;

  if (!SupportModule) {
    if (SupportImagePath.empty())
      return Error{ErrorKind::Runtime,
                   "kernel images build root is not configured"};

    auto Module = loadModule(SupportImagePath);
    if (!Module)
      return std::move(Module).error();

    SupportModule.emplace(*std::move(Module));
  }

  return &*SupportModule;
}

Error DeviceContext::enqueueKernel(
    const DeviceKernel &Kernel,
    const std::vector<KernelArgument> &KernelArguments,
    const LaunchConfig &Config) const {
  if (auto Err = validateKernel(Kernel))
    return Err;
  if (!Config.isValid())
    return Error{ErrorKind::InvalidArgument,
                 "invalid kernel launch configuration"};
  if (auto Err = validateKernelArguments(KernelArguments))
    return Err;

  // Keep device pointer values alive while the driver copies the arguments.
  std::vector<CUdeviceptr> DevicePointers(KernelArguments.size());
  std::vector<void *> Pointers;
  Pointers.reserve(KernelArguments.size());

  for (std::size_t Index = 0; Index < KernelArguments.size(); ++Index) {
    if (const auto *Buffer =
            std::get_if<const DeviceBuffer *>(&KernelArguments[Index])) {
      DevicePointers[Index] = (*Buffer)->Pointer;
      Pointers.push_back(&DevicePointers[Index]);
    } else {
      const void *Scalar = std::get<const void *>(KernelArguments[Index]);
      // The driver reads argument values through a non-const C interface.
      Pointers.push_back(const_cast<void *>(Scalar));
    }
  }

  return check(
      cuLaunchKernel(static_cast<CUfunction>(Kernel.Function), Config.GridDim.X,
                     Config.GridDim.Y, Config.GridDim.Z, Config.BlockDim.X,
                     Config.BlockDim.Y, Config.BlockDim.Z,
                     static_cast<unsigned int>(Config.SharedMemoryBytes),
                     static_cast<CUstream>(Stream), Pointers.data(), nullptr),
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

Error DeviceContext::validateKernelArguments(
    const std::vector<KernelArgument> &KernelArguments) const {
  for (const auto &Argument : KernelArguments) {
    if (const auto *Buffer = std::get_if<const DeviceBuffer *>(&Argument)) {
      if (!*Buffer)
        return Error{ErrorKind::InvalidArgument,
                     "kernel argument has a null buffer"};
      if (auto Err = validateBuffer(**Buffer))
        return Err;
    } else if (!std::get<const void *>(Argument)) {
      return Error{ErrorKind::InvalidArgument, "kernel scalar storage is null"};
    }
  }

  return Error::success();
}

} // namespace gpu_libm_bench::cuda
