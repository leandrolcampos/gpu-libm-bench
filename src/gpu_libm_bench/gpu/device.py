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

"""GPU selection, device attributes, and resource creation."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from numpy.typing import DTypeLike

from gpu_libm_bench.backends import Backend, get_backend_module
from gpu_libm_bench.types import Scalar

from ._validation import normalize_buffer_dtype, normalize_integer
from .memory import DeviceBuffer
from .module import DeviceModule
from .profiling import TimerInfo

if TYPE_CHECKING:
    from gpu_libm_bench.backends import NativeBackendModule, NativeDevice
    from gpu_libm_bench.compiler.images import DeviceImage

    from .stream import DeviceStream


_SUPPORTED_BACKENDS = (Backend.CUDA,)


def get_supported_backends() -> tuple[Backend, ...]:
    return _SUPPORTED_BACKENDS


def get_device_count(*, backend: Backend | str = Backend.CUDA) -> int:
    return _load_backend_module(backend).get_device_count()


def get_device(
    device_id: int = 0, *, backend: Backend | str = Backend.CUDA
) -> "Device":
    device_id = normalize_integer(device_id, message="device_id must be an integer")
    return Device(
        _load_backend_module(backend).get_device(device_id), backend=Backend(backend)
    )


def get_device_info(device: "Device") -> "DeviceInfo":
    get_attribute = device.get_attribute
    return DeviceInfo(
        backend=device.backend,
        id=device.get_id(),
        name=device.get_name(),
        architecture=device.get_architecture(),
        multiprocessor_count=get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT),
        warp_size=get_attribute(DeviceAttribute.WARP_SIZE),
        default_clock_frequency_hz=get_attribute(
            DeviceAttribute.DEFAULT_CLOCK_FREQUENCY_HZ
        ),
        total_memory_bytes=get_attribute(DeviceAttribute.TOTAL_MEMORY_BYTES),
        l2_cache_size_bytes=get_attribute(DeviceAttribute.L2_CACHE_SIZE_BYTES),
        launch_limits=LaunchLimits(
            max_grid_dim=(
                get_attribute(DeviceAttribute.MAX_GRID_DIM_X),
                get_attribute(DeviceAttribute.MAX_GRID_DIM_Y),
                get_attribute(DeviceAttribute.MAX_GRID_DIM_Z),
            ),
            max_block_dim=(
                get_attribute(DeviceAttribute.MAX_BLOCK_DIM_X),
                get_attribute(DeviceAttribute.MAX_BLOCK_DIM_Y),
                get_attribute(DeviceAttribute.MAX_BLOCK_DIM_Z),
            ),
            max_threads_per_block=get_attribute(DeviceAttribute.MAX_THREADS_PER_BLOCK),
            max_shared_memory_bytes_per_block=get_attribute(
                DeviceAttribute.MAX_SHARED_MEMORY_BYTES_PER_BLOCK
            ),
        ),
        timer_info=device.get_timer_info(),
    )


class DeviceAttribute(Enum):
    MULTIPROCESSOR_COUNT = auto()
    WARP_SIZE = auto()
    DEFAULT_CLOCK_FREQUENCY_HZ = auto()

    TOTAL_MEMORY_BYTES = auto()
    L2_CACHE_SIZE_BYTES = auto()

    MAX_GRID_DIM_X = auto()
    MAX_GRID_DIM_Y = auto()
    MAX_GRID_DIM_Z = auto()
    MAX_BLOCK_DIM_X = auto()
    MAX_BLOCK_DIM_Y = auto()
    MAX_BLOCK_DIM_Z = auto()
    MAX_THREADS_PER_BLOCK = auto()
    MAX_SHARED_MEMORY_BYTES_PER_BLOCK = auto()


@dataclass(frozen=True, slots=True, kw_only=True)
class LaunchLimits:
    max_grid_dim: tuple[int, int, int]
    max_block_dim: tuple[int, int, int]
    max_threads_per_block: int
    max_shared_memory_bytes_per_block: int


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


class Device:
    def __init__(self, native: "NativeDevice", *, backend: Backend) -> None:
        self._native = native
        self._backend = backend

    @property
    def backend(self) -> Backend:
        return self._backend

    def get_id(self) -> int:
        return self._native.get_id()

    def get_name(self) -> str:
        return self._native.get_name()

    def get_architecture(self) -> str:
        return self._native.get_architecture()

    def get_attribute(self, attribute: DeviceAttribute) -> int:
        if not isinstance(attribute, DeviceAttribute):
            raise TypeError("attribute must be a DeviceAttribute")
        native_attribute = get_backend_module(self.backend).DeviceAttribute[
            attribute.name
        ]
        return self._native.get_attribute(native_attribute)

    def get_timer_info(self) -> TimerInfo:
        return TimerInfo(**self._native.get_timer_info())

    @overload
    def create_buffer[T: Scalar](
        self, num_elements: int, *, dtype: type[T] | np.dtype[T]
    ) -> DeviceBuffer[T]: ...

    @overload
    def create_buffer(
        self, num_elements: int, *, dtype: DTypeLike
    ) -> DeviceBuffer[Any]: ...

    def create_buffer(
        self, num_elements: int, *, dtype: DTypeLike
    ) -> DeviceBuffer[Any]:
        num_elements = normalize_integer(
            num_elements, message="num_elements must be an integer"
        )
        if num_elements < 0:
            raise ValueError("num_elements must be nonnegative")

        resolved = normalize_buffer_dtype(dtype)
        return DeviceBuffer(
            self._native.create_buffer(num_elements * resolved.itemsize), resolved
        )

    def load_module(self, image: "DeviceImage") -> DeviceModule:
        if image.target.backend != self.backend:
            raise ValueError("device image backend does not match the device")
        if not image.image_path.is_file():
            raise FileNotFoundError(f"device image was not found: {image.image_path}")

        return DeviceModule(self._native.load_module(image.image_path), image)

    def create_stream(self) -> "DeviceStream":
        from .stream import DeviceStream

        return DeviceStream(self._native.create_stream(), backend=self.backend)


def _load_backend_module(backend: Backend | str) -> "NativeBackendModule":
    try:
        return get_backend_module(backend)
    except (ImportError, OSError) as error:
        raise RuntimeError(
            f"the {backend} backend could not be loaded: {error}"
        ) from error
