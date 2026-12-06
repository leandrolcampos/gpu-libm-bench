# ===----------------------------------------------------------------------=== #
# Copyright 2026 Leandro Lacerda Campos
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Temporary device context adapter over the GPU execution API."""

from collections.abc import Set
from types import TracebackType
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from numpy.typing import DTypeLike, NDArray

from gpu_libm_bench.backends import Backend
from gpu_libm_bench.gpu import (
    DeviceBuffer,
    DeviceInfo,
    DeviceKernel,
    DeviceModule,
    KernelMetric,
    KernelProfile,
    LaunchConfig,
    get_device,
    get_device_count,
    get_device_info,
    get_supported_backends,
)
from gpu_libm_bench.types import Scalar

if TYPE_CHECKING:
    from gpu_libm_bench.compiler.images import DeviceImage


class DeviceContext:
    def __init__(
        self, device_id: int = 0, *, backend: Backend | str = Backend.CUDA
    ) -> None:
        self._device = get_device(device_id, backend=backend)
        self._stream = self._device.create_stream()
        self._device_info: DeviceInfo | None = None

    def __enter__(self) -> "DeviceContext":
        self._stream.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stream.__exit__(exc_type, exc_value, traceback)

    @property
    def released(self) -> bool:
        return self._stream.is_released()

    @property
    def backend(self) -> Backend:
        return self._device.backend

    @property
    def device_id(self) -> int:
        return self._device.get_id()

    @property
    def device_info(self) -> DeviceInfo:
        if self._device_info is None:
            self._device_info = get_device_info(self._device)
        return self._device_info

    def release(self) -> None:
        self._stream.release()

    @overload
    def create_buffer[T: Scalar](
        self, size: int, *, dtype: type[T] | np.dtype[T]
    ) -> DeviceBuffer[T]: ...

    @overload
    def create_buffer(self, size: int, *, dtype: DTypeLike) -> DeviceBuffer[Any]: ...

    def create_buffer(self, size: int, *, dtype: DTypeLike) -> DeviceBuffer[Any]:
        self._ensure_active()

        return self._device.create_buffer(size, dtype=dtype)

    def copy_to_device[T: Scalar](
        self, destination: DeviceBuffer[T], source: NDArray[T]
    ) -> None:
        self._stream.copy_to_device(destination=destination, source=source)

    def copy_to_host[T: Scalar](
        self, destination: NDArray[T], source: DeviceBuffer[T]
    ) -> None:
        self._stream.copy_from_device(destination=destination, source=source)

    def load_module(self, image: "DeviceImage") -> DeviceModule:
        self._ensure_active()
        return self._device.load_module(image)

    def launch(
        self,
        kernel: DeviceKernel,
        *kernel_arguments: DeviceBuffer[Any] | Scalar,
        config: LaunchConfig,
    ) -> None:
        self._stream.launch(kernel, *kernel_arguments, config=config)

    def launch_and_profile(
        self,
        kernel: DeviceKernel,
        *kernel_arguments: DeviceBuffer[Any] | Scalar,
        config: LaunchConfig,
        metrics: Set[KernelMetric],
    ) -> KernelProfile:
        return self._stream.launch_and_profile(
            kernel, *kernel_arguments, config=config, metrics=metrics
        )

    @staticmethod
    def supported_backends() -> tuple[Backend, ...]:
        return get_supported_backends()

    @staticmethod
    def device_count(*, backend: Backend | str = Backend.CUDA) -> int:
        return get_device_count(backend=backend)

    @staticmethod
    def get_device_info(
        device_id: int = 0, *, backend: Backend | str = Backend.CUDA
    ) -> DeviceInfo:
        return get_device_info(get_device(device_id, backend=backend))

    def _ensure_active(self) -> None:
        if self.released:
            raise RuntimeError("device context has been released")
