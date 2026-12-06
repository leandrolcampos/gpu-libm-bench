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

"""Tests for kernel profiling argument conversion and validation."""

from enum import Enum
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from gpu_libm_bench.devices import (
    DeviceBuffer,
    DeviceContext,
    KernelMetric,
    KernelProfile,
    LaunchConfig,
)
from gpu_libm_bench.devices import context as context_module


@pytest.fixture
def backend() -> Mock:
    backend = Mock()
    backend.KernelMetric = Enum(
        "NativeKernelMetric", {"CLOCK_FREQUENCY": 0, "DURATION": 1}
    )
    backend.DeviceContext.return_value.released = False
    return backend


@pytest.fixture
def context(backend: Mock, monkeypatch: pytest.MonkeyPatch) -> DeviceContext:
    monkeypatch.setattr(context_module, "get_backend_module", lambda name: backend)
    return DeviceContext()


@pytest.mark.parametrize(
    "metrics",
    [
        {KernelMetric.CLOCK_FREQUENCY},
        {KernelMetric.DURATION},
        {KernelMetric.CLOCK_FREQUENCY, KernelMetric.DURATION},
    ],
)
def test_profile_converts_arguments_metrics_and_result(
    context: DeviceContext, backend: Mock, metrics: set[KernelMetric]
) -> None:
    kernel = Mock()
    buffer = DeviceBuffer(Mock(), np.dtype(np.float32))
    scalar = np.uint64(1)
    config = LaunchConfig(block_dim=(32, 1, 1))
    context._native.profile.return_value = {
        "clock_frequency_hz": 2e9,
        "duration_ms": 0.25,
    }

    profile = context.launch_and_profile(
        kernel, buffer, scalar, config=config, metrics=metrics
    )

    assert profile == KernelProfile(
        clock_frequency_hz=2e9 if KernelMetric.CLOCK_FREQUENCY in metrics else None,
        duration_ms=0.25 if KernelMetric.DURATION in metrics else None,
    )
    context._native.profile.assert_called_once_with(
        kernel._native,
        (buffer._native, scalar),
        config.grid_dim,
        config.block_dim,
        config.dynamic_shared_memory_bytes,
        {backend.KernelMetric[metric.name] for metric in metrics},
        profiling_image_resolver=context._resolve_profiling_image,
    )
    kernel._validate_arguments.assert_called_once_with((buffer, scalar))
    context._native.launch.assert_not_called()


def test_profile_resolves_image_only_when_requested_by_native_profiler(
    context: DeviceContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    get_device_info = Mock(return_value=Mock(architecture="sm_90"))
    monkeypatch.setattr(DeviceContext, "get_device_info", get_device_info)
    image_path = tmp_path / "support.cubin"
    image_resolver = Mock(return_value=image_path)
    monkeypatch.setattr(context_module, "resolve_profiling_image", image_resolver)
    context._native.profile.return_value = {"duration_ms": 1.0}

    context.launch_and_profile(
        Mock(), config=LaunchConfig(), metrics={KernelMetric.DURATION}
    )

    get_device_info.assert_not_called()
    image_resolver.assert_not_called()
    profiler_arguments = context._native.profile.call_args.kwargs
    assert profiler_arguments["profiling_image_resolver"]() == image_path
    get_device_info.assert_called_once_with(context.device_id, backend=context.backend)
    image_resolver.assert_called_once_with(
        backend=context.backend, architecture="sm_90"
    )


def test_profiling_rejects_empty_metrics(context: DeviceContext) -> None:
    with pytest.raises(ValueError, match="at least one metric"):
        context.launch_and_profile(Mock(), config=LaunchConfig(), metrics=set())


def test_profiling_rejects_string_metrics(context: DeviceContext) -> None:
    with pytest.raises(TypeError, match="KernelMetric"):
        context.launch_and_profile(Mock(), config=LaunchConfig(), metrics={"duration"})


@pytest.mark.parametrize("clock_hz", [0.0, -1.0, float("nan"), float("inf")])
def test_kernel_profile_rejects_invalid_clock_and_normalizes_native_result(
    context: DeviceContext, clock_hz: float
) -> None:
    with pytest.raises(ValueError, match="clock_frequency_hz"):
        KernelProfile(clock_frequency_hz=clock_hz)

    context._native.profile.return_value = {
        "clock_frequency_hz": clock_hz,
        "duration_ms": 0.0,
    }
    profile = context.launch_and_profile(
        Mock(), config=LaunchConfig(), metrics={KernelMetric.CLOCK_FREQUENCY}
    )
    assert profile == KernelProfile()


@pytest.mark.parametrize("result", [{}, {"duration_ms": None}])
def test_profiling_rejects_missing_requested_duration(
    context: DeviceContext, result: dict[str, float | None]
) -> None:
    context._native.profile.return_value = result

    with pytest.raises(RuntimeError, match="requested duration_ms"):
        context.launch_and_profile(
            Mock(), config=LaunchConfig(), metrics={KernelMetric.DURATION}
        )


def test_profiling_accepts_zero_duration(context: DeviceContext) -> None:
    context._native.profile.return_value = {"duration_ms": 0.0}

    profile = context.launch_and_profile(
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
