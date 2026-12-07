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
// Implements CUDA execution streams.
//
//===----------------------------------------------------------------------===//

#include "Stream.hpp"
#include "Driver.hpp"
#include "KernelProfiler.hpp"

#include <cstddef>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace gpu_libm_bench::cuda {

//===----------------------------------------------------------------------===//
// Stream lifecycle
//===----------------------------------------------------------------------===//

DeviceStream::DeviceStream(Device SelectedDevice,
                           std::shared_ptr<detail::DeviceStateTy> DeviceState,
                           void *StreamHandle)
    : SelectedDevice(SelectedDevice), DeviceState(std::move(DeviceState)),
      StreamHandle(StreamHandle) {}

DeviceStream::DeviceStream(DeviceStream &&Other) noexcept
    : SelectedDevice(Other.SelectedDevice),
      DeviceState(std::move(Other.DeviceState)),
      StreamHandle(std::exchange(Other.StreamHandle, nullptr)),
      Profiler(std::move(Other.Profiler)) {}

DeviceStream::~DeviceStream() noexcept { reportCleanupError(release()); }

Error DeviceStream::release() {
  if (isReleased())
    return Error::success();

  Error Failure;
  {
    auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
    if (!Guard)
      return std::move(Guard).error();

    Failure = check(cuStreamSynchronize(static_cast<CUstream>(StreamHandle)),
                    "cuStreamSynchronize");

    // The profiler uses the stream during cleanup.
    Profiler.reset();

    auto DestroyFailure =
        check(cuStreamDestroy(static_cast<CUstream>(StreamHandle)),
              "cuStreamDestroy");
    if (DestroyFailure) {
      if (Failure)
        Failure.Message += "; " + DestroyFailure.Message;
      else
        Failure = std::move(DestroyFailure);
    } else {
      StreamHandle = nullptr;
    }
  }

  if (!StreamHandle)
    DeviceState.reset();

  return Failure;
}

//===----------------------------------------------------------------------===//
// Memory transfers
//===----------------------------------------------------------------------===//

Error DeviceStream::copyToDevice(DeviceBuffer &Destination, const void *Source,
                                 std::size_t NumBytes) {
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
                                         static_cast<CUstream>(StreamHandle)),
                       "cuMemcpyHtoDAsync"))
    return Err;

  return check(cuStreamSynchronize(static_cast<CUstream>(StreamHandle)),
               "cuStreamSynchronize");
}

Error DeviceStream::copyFromDevice(void *Destination,
                                   const DeviceBuffer &Source,
                                   std::size_t NumBytes) {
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
                                         static_cast<CUstream>(StreamHandle)),
                       "cuMemcpyDtoHAsync"))
    return Err;

  return check(cuStreamSynchronize(static_cast<CUstream>(StreamHandle)),
               "cuStreamSynchronize");
}

//===----------------------------------------------------------------------===//
// Kernel execution
//===----------------------------------------------------------------------===//

struct DeviceStream::PreparedKernelLaunch {
  CUfunction KernelHandle;
  LaunchConfig Config;
  std::vector<CUdeviceptr> DevicePointers;
  std::vector<void *> ArgumentAddresses;

  PreparedKernelLaunch(CUfunction KernelHandle, const LaunchConfig &Config,
                       std::size_t NumArguments)
      : KernelHandle(KernelHandle), Config(Config),
        DevicePointers(NumArguments) {
    ArgumentAddresses.reserve(NumArguments);
  }

  // Moving DevicePointers transfers its allocation, preserving addresses in
  // ArgumentAddresses.
  PreparedKernelLaunch(PreparedKernelLaunch &&Other) noexcept = default;
  PreparedKernelLaunch(const PreparedKernelLaunch &) = delete;
};

Error DeviceStream::launch(const DeviceKernel &Kernel,
                           const std::vector<KernelArgument> &KernelArguments,
                           const LaunchConfig &Config) {
  auto Launch = prepareKernelLaunch(Kernel, KernelArguments, Config);
  if (!Launch)
    return std::move(Launch).error();

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  if (auto Err = enqueueKernel(*Launch))
    return Err;

  return check(cuStreamSynchronize(static_cast<CUstream>(StreamHandle)),
               "cuStreamSynchronize");
}

Expected<KernelProfile> DeviceStream::launchAndProfile(
    const DeviceKernel &Kernel,
    const std::vector<KernelArgument> &KernelArguments,
    const LaunchConfig &Config, const std::set<KernelMetric> &Metrics,
    const ProfilingImageResolver &ImageResolver) {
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

Expected<DeviceStream::PreparedKernelLaunch> DeviceStream::prepareKernelLaunch(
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

  PreparedKernelLaunch Launch(static_cast<CUfunction>(Kernel.KernelHandle),
                              Config, KernelArguments.size());
  for (std::size_t ArgumentIndex = 0; ArgumentIndex < KernelArguments.size();
       ++ArgumentIndex) {
    if (const auto *Buffer = std::get_if<const DeviceBuffer *>(
            &KernelArguments[ArgumentIndex])) {
      if (!*Buffer)
        return Error{ErrorKind::InvalidArgument,
                     "kernel argument has a null buffer"};
      if (auto Err = validateBuffer(**Buffer))
        return Err;

      Launch.DevicePointers[ArgumentIndex] = (*Buffer)->Pointer;
      Launch.ArgumentAddresses.push_back(&Launch.DevicePointers[ArgumentIndex]);
    } else {
      const auto *ScalarAddress =
          std::get<const void *>(KernelArguments[ArgumentIndex]);
      if (!ScalarAddress)
        return Error{ErrorKind::InvalidArgument,
                     "kernel scalar storage is null"};

      // The launch API takes void* for scalar argument storage, which is
      // read-only.
      Launch.ArgumentAddresses.push_back(const_cast<void *>(ScalarAddress));
    }
  }
  return Launch;
}

Error DeviceStream::initializeProfiler(
    const ProfilingImageResolver &ImageResolver) {
  if (!ImageResolver)
    return Error{ErrorKind::InvalidArgument,
                 "profiling image resolver is empty"};

  // Resolve without making this CUDA context current across a caller callback.
  auto Path = ImageResolver();
  if (!Path)
    return std::move(Path).error();
  if (auto Err = ensureActive())
    return Err;
  if (Profiler)
    return Error::success();
  if (!Path->is_absolute())
    return Error{ErrorKind::InvalidArgument,
                 "profiling image path must be absolute: " + Path->string()};

  auto Module = SelectedDevice.loadModule(*Path);
  if (!Module)
    return std::move(Module).error();

  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  auto Created = detail::KernelProfiler::create(
      DeviceState->getContext(), static_cast<CUstream>(StreamHandle), *Module);
  if (!Created)
    return std::move(Created).error();

  Profiler = *std::move(Created);
  return Error::success();
}

Error DeviceStream::enqueueKernel(PreparedKernelLaunch &Launch) const {
  const auto &Config = Launch.Config;
  return check(
      cuLaunchKernel(Launch.KernelHandle, Config.GridDim.X, Config.GridDim.Y,
                     Config.GridDim.Z, Config.BlockDim.X, Config.BlockDim.Y,
                     Config.BlockDim.Z,
                     static_cast<unsigned int>(Config.DynamicSharedMemoryBytes),
                     static_cast<CUstream>(StreamHandle),
                     Launch.ArgumentAddresses.data(), nullptr),
      "cuLaunchKernel");
}

Error DeviceStream::ensureActive() const {
  if (isReleased())
    return Error{ErrorKind::Runtime, "device stream has been released"};

  return Error::success();
}

Error DeviceStream::validateBuffer(const DeviceBuffer &Buffer) const {
  if (auto Err = ensureActive())
    return Err;

  if (!Buffer.DeviceState)
    return Error{ErrorKind::InvalidArgument, "device buffer is invalid"};
  if (Buffer.DeviceState->getContext() != DeviceState->getContext())
    return Error{ErrorKind::InvalidArgument,
                 "device buffer belongs to a different CUDA device"};

  return Error::success();
}

Error DeviceStream::validateKernel(const DeviceKernel &Kernel) const {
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
