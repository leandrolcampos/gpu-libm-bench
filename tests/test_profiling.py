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

"""Tests for the GPU profiling API."""

from enum import Enum
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from gpu_libm_bench.backends import Backend
from gpu_libm_bench.gpu import (
    DeviceBuffer,
    DeviceStream,
    KernelMetric,
    KernelProfile,
    LaunchConfig,
)
from gpu_libm_bench.gpu import stream as stream_module


@pytest.fixture
def backend() -> Mock:
    backend = Mock()
    backend.KernelMetric = Enum(
        "NativeKernelMetric", {"CLOCK_FREQUENCY": 0, "DURATION": 1}
    )
    return backend


@pytest.fixture
def native_stream() -> Mock:
    native = Mock()
    native.is_released.return_value = False
    return native


@pytest.fixture
def stream(
    backend: Mock, native_stream: Mock, monkeypatch: pytest.MonkeyPatch
) -> DeviceStream:
    monkeypatch.setattr(stream_module, "get_backend_module", lambda name: backend)
    return DeviceStream(native_stream, backend=Backend.CUDA)


@pytest.mark.parametrize(
    "metrics",
    [
        {KernelMetric.CLOCK_FREQUENCY},
        {KernelMetric.DURATION},
        {KernelMetric.CLOCK_FREQUENCY, KernelMetric.DURATION},
    ],
)
def test_profile_converts_arguments_metrics_and_result(
    stream: DeviceStream, native_stream: Mock, backend: Mock, metrics: set[KernelMetric]
) -> None:
    kernel = Mock()
    buffer = DeviceBuffer(Mock(), dtype=np.dtype(np.float32))
    scalar = np.uint64(1)
    config = LaunchConfig(block_dim=(32, 1, 1))
    native_stream.launch_and_profile.return_value = {
        "clock_frequency_hz": 2e9,
        "duration_ms": 0.25,
    }

    profile = stream.launch_and_profile(
        kernel, buffer, scalar, config=config, metrics=metrics
    )

    assert profile == KernelProfile(
        clock_frequency_hz=2e9 if KernelMetric.CLOCK_FREQUENCY in metrics else None,
        duration_ms=0.25 if KernelMetric.DURATION in metrics else None,
    )
    native_stream.launch_and_profile.assert_called_once_with(
        kernel._native,
        (buffer._native, scalar),
        grid_dim=config.grid_dim,
        block_dim=config.block_dim,
        dynamic_shared_memory_bytes=config.dynamic_shared_memory_bytes,
        metrics={backend.KernelMetric[metric.name] for metric in metrics},
        profiling_image_resolver=stream._resolve_profiling_image,
    )
    kernel._validate_arguments.assert_called_once_with((buffer, scalar))
    native_stream.launch.assert_not_called()


def test_profile_resolves_image_only_when_requested_by_native_profiler(
    stream: DeviceStream,
    native_stream: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    get_architecture = native_stream.get_device.return_value.get_architecture
    get_architecture.return_value = "sm_90"
    image_path = tmp_path / "support.cubin"
    image_resolver = Mock(return_value=image_path)
    monkeypatch.setattr(stream_module, "resolve_profiling_image", image_resolver)
    native_stream.launch_and_profile.return_value = {"duration_ms": 1.0}

    stream.launch_and_profile(
        Mock(), config=LaunchConfig(), metrics={KernelMetric.DURATION}
    )

    native_stream.get_device.assert_not_called()
    get_architecture.assert_not_called()
    image_resolver.assert_not_called()
    profiler_arguments = native_stream.launch_and_profile.call_args.kwargs
    assert profiler_arguments["profiling_image_resolver"]() == image_path
    get_architecture.assert_called_once_with()
    image_resolver.assert_called_once_with(backend=Backend.CUDA, architecture="sm_90")


def test_profiling_rejects_empty_metrics(stream: DeviceStream) -> None:
    with pytest.raises(ValueError, match="at least one metric"):
        stream.launch_and_profile(Mock(), config=LaunchConfig(), metrics=set())


def test_profiling_rejects_string_metrics(stream: DeviceStream) -> None:
    with pytest.raises(TypeError, match="KernelMetric"):
        stream.launch_and_profile(Mock(), config=LaunchConfig(), metrics={"duration"})


@pytest.mark.parametrize("clock_hz", [0.0, -1.0, float("nan"), float("inf")])
def test_kernel_profile_rejects_invalid_clock_and_normalizes_native_result(
    stream: DeviceStream, native_stream: Mock, clock_hz: float
) -> None:
    with pytest.raises(ValueError, match="clock_frequency_hz"):
        KernelProfile(clock_frequency_hz=clock_hz)

    native_stream.launch_and_profile.return_value = {
        "clock_frequency_hz": clock_hz,
        "duration_ms": 0.0,
    }
    profile = stream.launch_and_profile(
        Mock(), config=LaunchConfig(), metrics={KernelMetric.CLOCK_FREQUENCY}
    )
    assert profile == KernelProfile()


@pytest.mark.parametrize("result", [{}, {"duration_ms": None}])
def test_profiling_rejects_missing_requested_duration(
    stream: DeviceStream, native_stream: Mock, result: dict[str, float | None]
) -> None:
    native_stream.launch_and_profile.return_value = result

    with pytest.raises(RuntimeError, match="requested duration_ms"):
        stream.launch_and_profile(
            Mock(), config=LaunchConfig(), metrics={KernelMetric.DURATION}
        )


def test_profiling_accepts_zero_duration(
    stream: DeviceStream, native_stream: Mock
) -> None:
    native_stream.launch_and_profile.return_value = {"duration_ms": 0.0}

    profile = stream.launch_and_profile(
        Mock(), config=LaunchConfig(), metrics={KernelMetric.DURATION}
    )

    assert profile == KernelProfile(duration_ms=0.0)


def test_kernel_profile_requires_keyword_arguments() -> None:
    with pytest.raises(TypeError, match="positional"):
        KernelProfile(2e9, 0.25)


@pytest.mark.parametrize("duration_ms", [-0.1, float("nan"), float("inf")])
def test_kernel_profile_rejects_invalid_duration(duration_ms: float) -> None:
    with pytest.raises(ValueError, match="duration_ms"):
        KernelProfile(duration_ms=duration_ms)
