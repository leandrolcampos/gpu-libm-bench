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
// Implements internal CUDA driver support.
//
//===----------------------------------------------------------------------===//

#include "Driver.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <utility>

namespace gpu_libm_bench::cuda {

Error check(CUresult Result, const char *Operation) {
  if (Result == CUDA_SUCCESS)
    return Error::success();

  const char *Name = nullptr;
  const char *Description = nullptr;
  if (cuGetErrorName(Result, &Name) != CUDA_SUCCESS)
    Name = nullptr;
  if (cuGetErrorString(Result, &Description) != CUDA_SUCCESS)
    Description = nullptr;

  return Error{
      ErrorKind::Runtime,
      std::string(Operation) + ": " + (Name ? Name : "unknown CUDA error") +
          " (" + std::to_string(static_cast<int>(Result)) +
          "): " + (Description ? Description : "no description available")};
}

void reportCleanupError(const Error &Failure) noexcept {
  if (Failure)
    std::fprintf(stderr, "gpu-libm-bench cleanup: %s\n",
                 Failure.Message.c_str());
}

detail::CurrentContextGuard::~CurrentContextGuard() noexcept {
  if (Active) {
    CUcontext PoppedContextHandle = nullptr;
    reportCleanupError(
        check(cuCtxPopCurrent(&PoppedContextHandle), "cuCtxPopCurrent"));
  }
}

detail::CurrentContextGuard::CurrentContextGuard(
    CurrentContextGuard &&Other) noexcept
    : Active(std::exchange(Other.Active, false)) {}

Expected<detail::CurrentContextGuard>
detail::CurrentContextGuard::create(CUcontext ContextHandle) {
  if (auto Err = check(cuCtxPushCurrent(ContextHandle), "cuCtxPushCurrent"))
    return Err;
  return CurrentContextGuard();
}

detail::DeviceStateTy::~DeviceStateTy() noexcept {
  reportCleanupError(check(cuDevicePrimaryCtxRelease(DeviceHandle),
                           "cuDevicePrimaryCtxRelease"));
}

Expected<std::shared_ptr<detail::DeviceStateTy>>
detail::DeviceStateTy::create(CUdevice DeviceHandle) {
  CUcontext ContextHandle = nullptr;
  if (auto Err = check(cuDevicePrimaryCtxRetain(&ContextHandle, DeviceHandle),
                       "cuDevicePrimaryCtxRetain"))
    return Err;

  return std::shared_ptr<DeviceStateTy>(
      new DeviceStateTy(DeviceHandle, ContextHandle));
}

} // namespace gpu_libm_bench::cuda
