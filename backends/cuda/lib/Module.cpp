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
// Implements CUDA modules.
//
//===----------------------------------------------------------------------===//

#include "Module.hpp"
#include "Driver.hpp"

namespace gpu_libm_bench::cuda {

//===----------------------------------------------------------------------===//
// Module state
//===----------------------------------------------------------------------===//

namespace detail {

class ModuleState {
public:
  ModuleState(std::shared_ptr<DeviceStateTy> DeviceState, CUmodule ModuleHandle)
      : DeviceState(std::move(DeviceState)), ModuleHandle(ModuleHandle) {}

  ~ModuleState() noexcept {
    auto Guard = CurrentContextGuard::create(DeviceState->getContext());
    if (!Guard) {
      reportCleanupError(Guard.error());
      return;
    }

    reportCleanupError(check(cuModuleUnload(ModuleHandle), "cuModuleUnload"));
  }

  ModuleState(const ModuleState &) = delete;
  ModuleState &operator=(const ModuleState &) = delete;

  std::shared_ptr<DeviceStateTy> DeviceState;
  CUmodule ModuleHandle;
};

} // namespace detail

//===----------------------------------------------------------------------===//
// Kernels
//===----------------------------------------------------------------------===//

DeviceKernel::DeviceKernel(std::shared_ptr<detail::ModuleState> Module,
                           void *KernelHandle)
    : Module(std::move(Module)), KernelHandle(KernelHandle) {}

Expected<std::uint64_t>
DeviceKernel::getAttribute(KernelAttribute Attribute) const {
  if (!Module)
    return Error{ErrorKind::InvalidArgument, "kernel is invalid"};

  auto Guard =
      detail::CurrentContextGuard::create(getDeviceState()->getContext());
  if (!Guard)
    return std::move(Guard).error();

  auto Query = [KernelHandle = static_cast<CUfunction>(KernelHandle)](
                   CUfunction_attribute NativeAttribute, const char *Operation,
                   int Minimum) -> Expected<std::uint64_t> {
    int Value = 0;
    if (auto Err =
            check(cuFuncGetAttribute(&Value, NativeAttribute, KernelHandle),
                  Operation))
      return Err;
    if (Value < Minimum)
      return Error{ErrorKind::Runtime, std::string(Operation) + " returned " +
                                           std::to_string(Value) +
                                           " (minimum " +
                                           std::to_string(Minimum) + ")"};
    return static_cast<std::uint64_t>(Value);
  };

  switch (Attribute) {
  case KernelAttribute::MaxThreadsPerBlock:
    return Query(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                 "cuFuncGetAttribute(MAX_THREADS_PER_BLOCK)", 1);
  case KernelAttribute::StaticSharedMemoryBytes:
    return Query(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                 "cuFuncGetAttribute(SHARED_SIZE_BYTES)", 0);

  case KernelAttribute::RegistersPerThread:
    return Query(CU_FUNC_ATTRIBUTE_NUM_REGS, "cuFuncGetAttribute(NUM_REGS)", 0);
  case KernelAttribute::LocalMemoryBytesPerThread:
    return Query(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                 "cuFuncGetAttribute(LOCAL_SIZE_BYTES)", 0);
  }
  return Error{ErrorKind::InvalidArgument, "unsupported kernel attribute"};
}

Expected<int> DeviceKernel::getMaxActiveBlocksPerMultiprocessor(
    int ThreadsPerBlock, std::size_t DynamicSharedMemoryBytes) const {
  if (!Module)
    return Error{ErrorKind::InvalidArgument, "kernel is invalid"};
  if (ThreadsPerBlock <= 0)
    return Error{ErrorKind::InvalidArgument,
                 "threads per block must be positive"};

  auto Guard =
      detail::CurrentContextGuard::create(getDeviceState()->getContext());
  if (!Guard)
    return std::move(Guard).error();

  int Blocks = 0;
  if (auto Err = check(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                           &Blocks, static_cast<CUfunction>(KernelHandle),
                           ThreadsPerBlock, DynamicSharedMemoryBytes),
                       "cuOccupancyMaxActiveBlocksPerMultiprocessor"))
    return Err;
  return Blocks;
}

const std::shared_ptr<detail::DeviceStateTy> &
DeviceKernel::getDeviceState() const {
  return Module->DeviceState;
}

//===----------------------------------------------------------------------===//
// Modules
//===----------------------------------------------------------------------===//

DeviceModule::DeviceModule(std::shared_ptr<detail::ModuleState> Storage)
    : Storage(std::move(Storage)) {}

Expected<DeviceModule>
DeviceModule::load(std::shared_ptr<detail::DeviceStateTy> DeviceState,
                   const std::string &Path) {
  auto Guard = detail::CurrentContextGuard::create(DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  CUmodule ModuleHandle = nullptr;
  std::string Operation = "cuModuleLoad(" + Path + ")";
  if (auto Err =
          check(cuModuleLoad(&ModuleHandle, Path.c_str()), Operation.c_str()))
    return Err;

  return DeviceModule(std::make_shared<detail::ModuleState>(
      std::move(DeviceState), ModuleHandle));
}

Expected<DeviceKernel>
DeviceModule::getKernel(const std::string &Symbol) const {
  if (!Storage)
    return Error{ErrorKind::InvalidArgument,
                 "device module has no loaded image"};
  if (Symbol.empty())
    return Error{ErrorKind::InvalidArgument, "invalid kernel symbol"};

  auto Guard =
      detail::CurrentContextGuard::create(Storage->DeviceState->getContext());
  if (!Guard)
    return std::move(Guard).error();

  CUfunction KernelHandle = nullptr;
  std::string Operation = "cuModuleGetFunction(" + Symbol + ")";
  if (auto Err = check(cuModuleGetFunction(&KernelHandle, Storage->ModuleHandle,
                                           Symbol.c_str()),
                       Operation.c_str()))
    return Err;

  Operation = "cuFuncLoad(" + Symbol + ")";
  if (auto Err = check(cuFuncLoad(KernelHandle), Operation.c_str()))
    return Err;

  return DeviceKernel(Storage, KernelHandle);
}

} // namespace gpu_libm_bench::cuda
