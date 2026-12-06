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

"""Integration tests for stream blocking and clock counter kernels."""

import ctypes
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from gpu_libm_bench.compiler.images import resolve_device_image
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.gpu import (
    DeviceModule,
    DeviceStream,
    LaunchConfig,
    get_device,
    get_device_count,
)
from gpu_libm_bench.kernels import KernelArgument, KernelSpec

pytestmark = [pytest.mark.cuda, pytest.mark.execution]


@pytest.fixture
def stream() -> Iterator[DeviceStream]:
    if get_device_count() == 0:
        pytest.skip("No NVIDIA devices are visible to the CUDA driver.")

    with get_device().create_stream() as stream:
        yield stream


@pytest.fixture
def profiling_module(stream: DeviceStream) -> DeviceModule:
    device = stream.get_device()
    target = CompilationTarget(
        device.backend,
        "nvptx64-nvidia-cuda",
        device.get_architecture(),
    )
    configured = os.environ.get("GPU_LIBM_BENCH_PROFILING_IMAGE")
    image = resolve_device_image(
        "support", target=target, image_path=Path(configured) if configured else None
    )
    return device.load_module(image)


@pytest.mark.parametrize(("released", "timed_out"), [(1, 0), (0, 1)])
def test_block_stream_release_and_timeout(
    stream: DeviceStream,
    profiling_module: DeviceModule,
    released: int,
    timed_out: int,
) -> None:
    device = stream.get_device()
    released_buffer = device.create_buffer(1, dtype=np.uint32)
    timeout_buffer = device.create_buffer(1, dtype=np.uint32)
    result = np.array([99], dtype=np.uint32)
    stream.copy_to_device(
        destination=released_buffer, source=np.array([released], dtype=np.uint32)
    )
    stream.copy_to_device(destination=timeout_buffer, source=result)

    kernel = profiling_module.get_kernel(
        "blockStream",
        spec=KernelSpec(
            (
                KernelArgument("released", "uint32", True),
                KernelArgument("timed_out", "uint32", True),
                KernelArgument("timeout_ticks", "uint64", False),
            )
        ),
    )

    stream.launch(
        kernel,
        released_buffer,
        timeout_buffer,
        np.uint64(100_000),
        config=LaunchConfig(block_dim=(2, 2, 2)),
    )
    stream.copy_from_device(destination=result, source=timeout_buffer)

    assert result[0] == timed_out


def test_clock_counters_recorded_on_processor_id_zero(
    stream: DeviceStream, profiling_module: DeviceModule
) -> None:
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    multiprocessor_count = ctypes.c_int()
    assert driver.cuDeviceGet(ctypes.byref(device), stream.get_device().get_id()) == 0
    assert (
        driver.cuDeviceGetAttribute(ctypes.byref(multiprocessor_count), 16, device) == 0
    )

    steady = np.zeros(1, dtype=np.uint64)
    cycles = np.zeros(1, dtype=np.uint64)
    recorded = np.zeros(1, dtype=np.uint32)
    arrays = (steady, cycles, recorded)
    buffers = tuple(
        stream.get_device().create_buffer(1, dtype=array.dtype) for array in arrays
    )
    for buffer, array in zip(buffers, arrays, strict=True):
        stream.copy_to_device(destination=buffer, source=array)

    kernel = profiling_module.get_kernel(
        "recordClockCounters",
        spec=KernelSpec(
            (
                KernelArgument("steady_counter", "uint64", True),
                KernelArgument("cycle_counter", "uint64", True),
                KernelArgument("recorded", "uint32", True),
            )
        ),
    )

    stream.launch(
        kernel,
        *buffers,
        config=LaunchConfig(grid_dim=(multiprocessor_count.value, 1, 1)),
    )
    for buffer, array in zip(buffers, arrays, strict=True):
        stream.copy_from_device(destination=array, source=buffer)

    assert recorded[0] == 1
    assert steady[0] > 0
    assert cycles[0] > 0
