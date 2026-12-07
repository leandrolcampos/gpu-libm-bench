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

"""Synchronous GPU execution streams."""

from collections.abc import Set
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench.backends import Backend, get_backend_module, resolve_profiling_image
from gpu_libm_bench.types import Scalar

from .device import Device
from .launch import LaunchConfig
from .memory import DeviceBuffer
from .module import DeviceKernel
from .profiling import KernelMetric, KernelProfile

if TYPE_CHECKING:
    from gpu_libm_bench.backends import NativeDeviceBuffer, NativeDeviceStream


class DeviceStream:
    def __init__(self, native: "NativeDeviceStream", /, *, backend: Backend) -> None:
        self._native = native
        self._backend = backend

    def __enter__(self) -> "DeviceStream":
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

            exc_value.add_note(f"device stream cleanup failed: {error}")

    def get_device(self) -> Device:
        return Device(self._native.get_device(), backend=self._backend)

    def is_released(self) -> bool:
        return self._native.is_released()

    def release(self) -> None:
        self._native.release()

    def copy_to_device[T: Scalar](
        self, *, destination: DeviceBuffer[T], source: NDArray[T]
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
        if destination.num_elements < source.size:
            raise ValueError("copy exceeds destination capacity")

        self._native.copy_to_device(destination=destination._native, source=source)

    def copy_from_device[T: Scalar](
        self, *, destination: NDArray[T], source: DeviceBuffer[T]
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
        if destination.size < source.num_elements:
            raise ValueError("copy exceeds destination capacity")

        self._native.copy_from_device(destination=destination, source=source._native)

    def launch(
        self,
        kernel: DeviceKernel,
        /,
        *kernel_arguments: DeviceBuffer[Any] | Scalar,
        config: LaunchConfig,
    ) -> None:
        native_kernel_arguments = self._prepare_kernel_arguments(
            kernel, kernel_arguments
        )

        self._native.launch(
            kernel._native,
            native_kernel_arguments,
            grid_dim=config.grid_dim,
            block_dim=config.block_dim,
            dynamic_shared_memory_bytes=config.dynamic_shared_memory_bytes,
        )

    def launch_and_profile(
        self,
        kernel: DeviceKernel,
        /,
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
        backend = get_backend_module(self._backend)
        native_metrics = {backend.KernelMetric[metric.name] for metric in metrics}

        native_profile = self._native.launch_and_profile(
            kernel._native,
            native_kernel_arguments,
            grid_dim=config.grid_dim,
            block_dim=config.block_dim,
            dynamic_shared_memory_bytes=config.dynamic_shared_memory_bytes,
            metrics=native_metrics,
            profiling_image_resolver=self._resolve_profiling_image,
        )

        clock_frequency_hz = (
            native_profile.get("clock_frequency_hz")
            if KernelMetric.CLOCK_FREQUENCY in metrics
            else None
        )
        if clock_frequency_hz is not None and (
            not isfinite(clock_frequency_hz) or clock_frequency_hz <= 0.0
        ):
            clock_frequency_hz = None

        duration_ms = None
        if KernelMetric.DURATION in metrics:
            duration_ms = native_profile.get("duration_ms")
            if duration_ms is None:
                raise RuntimeError("profiling did not return the requested duration_ms")

        return KernelProfile(
            clock_frequency_hz=clock_frequency_hz, duration_ms=duration_ms
        )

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
        if self.is_released():
            raise RuntimeError("device stream has been released")

    def _resolve_profiling_image(self) -> Path:
        return resolve_profiling_image(
            backend=self._backend, architecture=self.get_device().get_architecture()
        )
