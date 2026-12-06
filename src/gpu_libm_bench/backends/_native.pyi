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

"""Python interface to native GPU backend extensions."""

from collections.abc import Callable, Set
from enum import Enum
from pathlib import Path
from typing import Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

class LaunchLimits(TypedDict):
    max_grid_dim: tuple[int, int, int]
    max_block_dim: tuple[int, int, int]
    max_threads_per_block: int
    max_shared_memory_bytes_per_block: int

class TimerInfo(TypedDict):
    source: str
    counter_bits: int
    frequency_hz: int

class DeviceInfo(TypedDict):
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

class KernelMetric(Enum):
    CLOCK_FREQUENCY = ...
    DURATION = ...

class KernelProfile(TypedDict):
    clock_frequency_hz: float | None
    duration_ms: float | None

class DeviceBuffer:
    @property
    def num_bytes(self) -> int: ...

class KernelAttribute(Enum):
    MAX_THREADS_PER_BLOCK = ...
    STATIC_SHARED_MEMORY_BYTES = ...

    REGISTERS_PER_THREAD = ...
    LOCAL_MEMORY_BYTES_PER_THREAD = ...

class DeviceKernel:
    def get_attribute(self, attribute: KernelAttribute) -> int: ...
    def get_max_active_blocks_per_multiprocessor(
        self, *, threads_per_block: int, dynamic_shared_memory_bytes: int = 0
    ) -> int: ...

class DeviceModule:
    def get_kernel(self, symbol: str) -> DeviceKernel: ...

class DeviceContext:
    def __init__(self, device_id: int = 0) -> None: ...
    def release(self) -> None: ...
    @property
    def released(self) -> bool: ...
    def create_buffer(self, num_bytes: int) -> DeviceBuffer: ...
    def copy_to_device(
        self, destination: DeviceBuffer, source: NDArray[np.generic]
    ) -> None: ...
    def copy_to_host(
        self, destination: NDArray[np.generic], source: DeviceBuffer
    ) -> None: ...
    def load_module(self, path: str) -> DeviceModule: ...
    def launch(
        self,
        kernel: DeviceKernel,
        kernel_arguments: tuple[DeviceBuffer | np.generic, ...],
        grid_dim: tuple[int, int, int],
        block_dim: tuple[int, int, int],
        dynamic_shared_memory_bytes: int,
    ) -> None: ...
    def profile(
        self,
        kernel: DeviceKernel,
        kernel_arguments: tuple[DeviceBuffer | np.generic, ...],
        grid_dim: tuple[int, int, int],
        block_dim: tuple[int, int, int],
        dynamic_shared_memory_bytes: int,
        metrics: Set[KernelMetric],
        *,
        profiling_image_resolver: Callable[[], Path],
    ) -> KernelProfile: ...

class NativeBackendModule(Protocol):
    DeviceContext: type[DeviceContext]
    KernelMetric: type[KernelMetric]
    KernelAttribute: type[KernelAttribute]

    def device_count(self) -> int: ...
    def get_device_info(self, device_id: int = 0) -> DeviceInfo: ...
