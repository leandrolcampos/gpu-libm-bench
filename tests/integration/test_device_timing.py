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

"""Integration tests for device timer readings."""

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from gpu_libm_bench.compiler.images import DeviceImage
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.gpu import (
    DeviceModule,
    DeviceStream,
    LaunchConfig,
    get_device,
)
from gpu_libm_bench.kernels import KernelArgument, KernelSpec

pytestmark = [pytest.mark.cuda, pytest.mark.execution]


@pytest.fixture
def stream() -> Iterator[DeviceStream]:
    with get_device().create_stream() as value:
        yield value


@pytest.fixture
def timer_module(stream: DeviceStream, cuda_probe_directory) -> DeviceModule:
    device = stream.get_device()
    target = CompilationTarget(
        device.backend, "nvptx64-nvidia-cuda", device.get_architecture()
    )

    configured = os.environ.get("GPU_LIBM_BENCH_TIMER_IMAGE")
    if configured is not None:
        path = Path(configured)
    else:
        path = cuda_probe_directory(target) / "timer.cubin"

    return device.load_module(DeviceImage(path, target, "tests", (), None))


def test_timer_readings_advance_without_going_backwards(
    stream: DeviceStream, timer_module: DeviceModule
) -> None:
    num_reading_pairs = 4096
    readings = np.empty(2 * num_reading_pairs, dtype=np.uint64)
    buffer = stream.get_device().create_buffer(readings.size, dtype=readings.dtype)

    spec = KernelSpec(
        (
            KernelArgument("readings", "uint64", True),
            KernelArgument("num_reading_pairs", "uint32", False),
        )
    )
    kernel = timer_module.get_kernel("timerReadings", spec=spec)

    stream.launch(kernel, buffer, np.uint32(num_reading_pairs), config=LaunchConfig())
    stream.copy_from_device(destination=readings, source=buffer)

    assert (readings[1:] >= readings[:-1]).all()
    assert readings[-1] > readings[0]
