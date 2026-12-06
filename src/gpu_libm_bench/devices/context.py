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

"""GPU device information and execution contexts."""

from collections.abc import Set
from dataclasses import dataclass
from math import isfinite
from operator import index
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from numpy.typing import DTypeLike, NDArray

from gpu_libm_bench.backends import Backend, get_backend_module, resolve_profiling_image
from gpu_libm_bench.types import Scalar

from .launch import LaunchConfig
from .memory import DeviceBuffer, _buffer_dtype
from .module import DeviceKernel, DeviceModule
from .profiling import KernelMetric, KernelProfile

if TYPE_CHECKING:
    from gpu_libm_bench.backends import NativeBackendModule, NativeDeviceBuffer
    from gpu_libm_bench.compiler.images import DeviceImage

_SUPPORTED_BACKENDS = (Backend.CUDA,)


@dataclass(frozen=True, slots=True, kw_only=True)
class LaunchLimits:
    max_grid_dim: tuple[int, int, int]
    max_block_dim: tuple[int, int, int]
    max_threads_per_block: int
    max_shared_memory_bytes_per_block: int


@dataclass(frozen=True, slots=True, kw_only=True)
class TimerInfo:
    source: str
    counter_bits: int
    frequency_hz: int

    def __post_init__(self) -> None:
        if self.frequency_hz <= 0:
            raise ValueError("timer frequency must be positive")

    def to_ns(self, ticks: NDArray[np.uint64]) -> NDArray[np.float64]:
        return ticks.astype(np.float64) * (1_000_000_000 / self.frequency_hz)


@dataclass(frozen=True, slots=True, kw_only=True)
class DeviceInfo:
    backend: Backend
    id: int
    name: str
    architecture: str
    multiprocessor_count: int
    warp_size: int
    default_clock_frequency_hz: int
    total_memory_bytes: int
    l2_cache_size_bytes: int
    launch_limits: LaunchLimits
    timer_info: TimerInfo

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", Backend(self.backend))


class DeviceContext:
    def __init__(
        self, device_id: int = 0, *, backend: Backend | str = Backend.CUDA
    ) -> None:
        self._native = _load_backend_module(backend).DeviceContext(device_id)

        self._backend = Backend(backend)
        self._device_id = device_id
        self._device_info: DeviceInfo | None = None

    def __enter__(self) -> "DeviceContext":
        self._ensure_active()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self.release()
        except RuntimeError as error:
            if exc_value is None:
                raise

            exc_value.add_note(f"device context cleanup failed: {error}")

    def release(self) -> None:
        self._native.release()

    @property
    def released(self) -> bool:
        return self._native.released

    @property
    def backend(self) -> Backend:
        return self._backend

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def device_info(self) -> DeviceInfo:
        if self._device_info is None:
            self._device_info = self.get_device_info(
                self.device_id, backend=self.backend
            )
        return self._device_info

    @staticmethod
    def supported_backends() -> tuple[Backend, ...]:
        return _SUPPORTED_BACKENDS

    @staticmethod
    def device_count(*, backend: Backend | str = Backend.CUDA) -> int:
        return _load_backend_module(backend).device_count()

    @staticmethod
    def get_device_info(
        device_id: int = 0, *, backend: Backend | str = Backend.CUDA
    ) -> DeviceInfo:
        properties = _load_backend_module(backend).get_device_info(device_id)
        return DeviceInfo(
            backend=Backend(backend),
            id=properties["id"],
            name=properties["name"],
            architecture=properties["architecture"],
            multiprocessor_count=properties["multiprocessor_count"],
            warp_size=properties["warp_size"],
            default_clock_frequency_hz=properties["default_clock_frequency_hz"],
            total_memory_bytes=properties["total_memory_bytes"],
            l2_cache_size_bytes=properties["l2_cache_size_bytes"],
            launch_limits=LaunchLimits(**properties["launch_limits"]),
            timer_info=TimerInfo(**properties["timer_info"]),
        )

    @overload
    def create_buffer[T: Scalar](
        self, size: int, *, dtype: type[T] | np.dtype[T]
    ) -> DeviceBuffer[T]: ...

    @overload
    def create_buffer(self, size: int, *, dtype: DTypeLike) -> DeviceBuffer[Any]: ...

    def create_buffer(self, size: int, *, dtype: DTypeLike) -> DeviceBuffer[Any]:
        self._ensure_active()

        size = index(size)
        if size < 0:
            raise ValueError("device buffer size must be nonnegative")

        resolved = _buffer_dtype(dtype)
        return DeviceBuffer(
            self._native.create_buffer(size * resolved.itemsize), resolved
        )

    def copy_to_device[T: Scalar](
        self, destination: DeviceBuffer[T], source: NDArray[T]
    ) -> None:
        self._ensure_active()

        if not isinstance(destination, DeviceBuffer):
            raise TypeError("destination must be a DeviceBuffer")
        if not isinstance(source, np.ndarray):
            raise TypeError("source must be a NumPy array")

        if source.ndim != 1 or not source.flags.c_contiguous:
            raise ValueError("source must be a contiguous one-dimensional array")

        if destination.dtype != source.dtype:
            raise ValueError("source and destination must have the same dtype")
        if destination.size < source.size:
            raise ValueError("copy exceeds destination capacity")

        self._native.copy_to_device(destination._native, source)

    def copy_to_host[T: Scalar](
        self, destination: NDArray[T], source: DeviceBuffer[T]
    ) -> None:
        self._ensure_active()

        if not isinstance(destination, np.ndarray):
            raise TypeError("destination must be a NumPy array")
        if not isinstance(source, DeviceBuffer):
            raise TypeError("source must be a DeviceBuffer")

        if destination.ndim != 1 or not destination.flags.c_contiguous:
            raise ValueError("destination must be a contiguous one-dimensional array")
        if not destination.flags.writeable:
            raise ValueError("destination must be writable")

        if destination.dtype != source.dtype:
            raise ValueError("source and destination must have the same dtype")
        if destination.size < source.size:
            raise ValueError("copy exceeds destination capacity")

        self._native.copy_to_host(destination, source._native)

    def load_module(self, image: "DeviceImage") -> DeviceModule:
        self._ensure_active()

        if image.target.backend != self.backend:
            raise ValueError("device image backend does not match the device context")
        if not image.image_path.is_file():
            raise FileNotFoundError(f"device image was not found: {image.image_path}")

        return DeviceModule(self._native.load_module(str(image.image_path)), image)

    def launch(
        self,
        kernel: DeviceKernel,
        *kernel_arguments: DeviceBuffer[Any] | Scalar,
        config: LaunchConfig,
    ) -> None:
        native_kernel_arguments = self._prepare_kernel_arguments(
            kernel, kernel_arguments
        )

        self._native.launch(
            kernel._native,
            native_kernel_arguments,
            config.grid_dim,
            config.block_dim,
            config.dynamic_shared_memory_bytes,
        )

    def launch_and_profile(
        self,
        kernel: DeviceKernel,
        *kernel_arguments: DeviceBuffer[Any] | Scalar,
        config: LaunchConfig,
        metrics: Set[KernelMetric],
    ) -> KernelProfile:
        metrics = frozenset(metrics)
        if not metrics:
            raise ValueError("kernel profiling requires at least one metric")
        if any(not isinstance(metric, KernelMetric) for metric in metrics):
            raise TypeError("kernel profiling metrics must be KernelMetric values")

        native_kernel_arguments = self._prepare_kernel_arguments(
            kernel, kernel_arguments
        )
        backend = _load_backend_module(self.backend)
        native_metrics = {backend.KernelMetric[metric.name] for metric in metrics}

        result = self._native.profile(
            kernel._native,
            native_kernel_arguments,
            config.grid_dim,
            config.block_dim,
            config.dynamic_shared_memory_bytes,
            native_metrics,
            profiling_image_resolver=self._resolve_profiling_image,
        )

        clock_hz = (
            result.get("clock_frequency_hz")
            if KernelMetric.CLOCK_FREQUENCY in metrics
            else None
        )
        if clock_hz is not None and (not isfinite(clock_hz) or clock_hz <= 0.0):
            clock_hz = None

        duration_ms = None
        if KernelMetric.DURATION in metrics:
            duration_ms = result.get("duration_ms")
            if duration_ms is None:
                raise RuntimeError("profiling did not return the requested duration_ms")

        return KernelProfile(clock_frequency_hz=clock_hz, duration_ms=duration_ms)

    def _prepare_kernel_arguments(
        self,
        kernel: DeviceKernel,
        kernel_arguments: tuple[DeviceBuffer[Any] | Scalar, ...],
    ) -> "tuple[NativeDeviceBuffer | Scalar, ...]":
        self._ensure_active()
        kernel._validate_arguments(kernel_arguments)

        return tuple(
            argument._native if isinstance(argument, DeviceBuffer) else argument
            for argument in kernel_arguments
        )

    def _ensure_active(self) -> None:
        if self.released:
            raise RuntimeError("device context has been released")

    def _resolve_profiling_image(self) -> Path:
        return resolve_profiling_image(
            backend=self.backend, architecture=self.device_info.architecture
        )


def _load_backend_module(backend: Backend | str) -> "NativeBackendModule":
    try:
        return get_backend_module(backend)
    except (ImportError, OSError) as error:
        raise RuntimeError(
            f"the {backend} backend could not be loaded: {error}"
        ) from error
