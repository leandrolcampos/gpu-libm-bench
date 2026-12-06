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

"""Tests for independent-call throughput measurement, analysis, and launch planning."""

import weakref
from dataclasses import replace
from time import monotonic
from unittest.mock import Mock

import numpy as np
import pytest

from gpu_libm_bench.benchmarks import throughput
from gpu_libm_bench.benchmarks._statistics import (
    RatioBounds,
    compute_paired_ratio_bounds,
    compute_relative_error_of_mean,
)
from gpu_libm_bench.benchmarks.throughput._analysis import analyze
from gpu_libm_bench.benchmarks.throughput._calibration import (
    ThroughputCalibration,
    _select_num_passes,
    calibrate_workload,
)
from gpu_libm_bench.benchmarks.throughput._measurement import (
    ThroughputCollector,
    ThroughputMeasurement,
)
from gpu_libm_bench.benchmarks.throughput._planning import (
    ThroughputLaunchPlan,
    ThroughputSearchPlan,
    plan_throughput_geometries,
)
from gpu_libm_bench.benchmarks.throughput._runner import NUM_PASSES_MAX, KernelRunner
from gpu_libm_bench.benchmarks.throughput._stationarity import (
    ThroughputContrastResult,
    ThroughputStationarityResult,
    ThroughputStationarityStatus,
    evaluate_stationarity,
    plan_stationarity_variants,
)
from gpu_libm_bench.configs import (
    CollectionConfig,
    StationarityCheckConfig,
    ThrottleConfig,
    ThroughputBatchConfig,
    ThroughputConfig,
    ThroughputGeometryConfig,
    ThroughputPassesConfig,
    ThroughputSearchConfig,
    WarmupConfig,
)
from gpu_libm_bench.gpu import (
    Device,
    DeviceBuffer,
    DeviceInfo,
    DeviceKernel,
    DeviceStream,
    KernelAttribute,
    KernelMetric,
    KernelProfile,
    LaunchConfig,
    LaunchLimits,
    TimerInfo,
)
from gpu_libm_bench.inputs import InputBatch, InputGenerator
from gpu_libm_bench.kernels import (
    KernelArgument,
    KernelSpec,
)

# ===----------------------------------------------------------------------=== #
# KernelRunner
# ===----------------------------------------------------------------------=== #


def _runner_spec(
    *,
    checksum_dtype: str = "uint32",
    input_arguments: tuple[KernelArgument, ...] = (
        KernelArgument("x", "float32", True),
    ),
) -> KernelSpec:
    return KernelSpec(
        (
            KernelArgument("num_passes", "uint32", False),
            KernelArgument("mask", "uint32", False),
            KernelArgument("batch_size", "uint64", False),
            KernelArgument("checksums", checksum_dtype, True),
            *input_arguments,
        )
    )


def _runner_device_info(
    *,
    multiprocessor_count: int = 4,
    warp_size: int = 32,
    default_clock_frequency_hz: int = 2_000_000_000,
    total_memory_bytes: int = 4 << 30,
    l2_cache_size_bytes: int = 0,
    max_grid_dim: tuple[int, int, int] = (2**31 - 1, 65_535, 65_535),
    max_block_dim: tuple[int, int, int] = (1024, 1024, 64),
    max_threads_per_block: int = 1024,
) -> DeviceInfo:
    return DeviceInfo(
        backend="cuda",
        id=0,
        name="test GPU",
        architecture="sm_120",
        multiprocessor_count=multiprocessor_count,
        warp_size=warp_size,
        default_clock_frequency_hz=default_clock_frequency_hz,
        total_memory_bytes=total_memory_bytes,
        l2_cache_size_bytes=l2_cache_size_bytes,
        launch_limits=LaunchLimits(
            max_grid_dim=max_grid_dim,
            max_block_dim=max_block_dim,
            max_threads_per_block=max_threads_per_block,
            max_shared_memory_bytes_per_block=48 * 1024,
        ),
        timer_info=TimerInfo(
            source="%globaltimer", counter_bits=64, frequency_hz=10**9
        ),
    )


def _fake_kernel(
    spec: KernelSpec,
    *,
    symbol: str = "expfThroughput4",
    max_threads_per_block: int = 1024,
    resident_blocks_by_size: dict[int, int] | None = None,
) -> Mock:
    kernel = Mock(spec=DeviceKernel)
    kernel.spec = spec
    kernel.symbol = symbol
    kernel.get_attribute.side_effect = {
        KernelAttribute.MAX_THREADS_PER_BLOCK: max_threads_per_block
    }.__getitem__
    if resident_blocks_by_size is None:
        kernel.get_max_active_blocks_per_multiprocessor.side_effect = (
            lambda *, threads_per_block: 2
        )
    else:
        kernel.get_max_active_blocks_per_multiprocessor.side_effect = (
            lambda *, threads_per_block: resident_blocks_by_size.get(
                threads_per_block, 0
            )
        )
    return kernel


def _make_buffer(size: int, dtype: str) -> Mock:
    resolved = np.dtype(dtype)
    buffer = Mock(spec=DeviceBuffer)
    buffer.dtype = resolved
    buffer.num_elements = size
    buffer.num_bytes = size * resolved.itemsize
    return buffer


def _fake_runner_stream(device_info: DeviceInfo) -> Mock:
    stream = Mock(spec=DeviceStream)
    stream.device_info = device_info
    stream.get_device.return_value = Mock(spec=Device)
    stream.get_device.return_value.create_buffer.side_effect = lambda size, *, dtype: (
        _make_buffer(size, dtype)
    )
    stream.copy_to_device.side_effect = lambda destination, source: None
    return stream


class _TrackedBuffer:
    def __init__(self, size: int, *, dtype: np.dtype[np.generic]) -> None:
        self.dtype = dtype
        self.num_elements = size
        self.num_bytes = size * dtype.itemsize


class _BufferTrackingStream:
    def __init__(self, *, device_info: DeviceInfo) -> None:
        self.device_info = device_info
        self.num_allocations = 0
        self.live_bytes = 0
        self.peak_live_bytes = 0
        self.copied_inputs: list[np.ndarray] = []
        self.profiled_metrics: list[set[KernelMetric]] = []

    def get_device(self) -> Mock:
        return Mock(create_buffer=self._create_buffer)

    def _create_buffer(self, size: int, *, dtype: str) -> _TrackedBuffer:
        buffer = _TrackedBuffer(size, dtype=np.dtype(dtype))
        self.num_allocations += 1
        self.live_bytes += buffer.num_bytes
        self.peak_live_bytes = max(self.peak_live_bytes, self.live_bytes)
        weakref.finalize(buffer, self._release_bytes, buffer.num_bytes)
        return buffer

    def copy_to_device(
        self, *, destination: _TrackedBuffer, source: np.ndarray
    ) -> None:
        self.copied_inputs.append(source.copy())

    def launch_and_profile(
        self,
        kernel: DeviceKernel,
        *arguments: object,
        config: LaunchConfig,
        metrics: set[KernelMetric],
    ) -> KernelProfile:
        self.profiled_metrics.append(set(metrics))
        return KernelProfile(clock_frequency_hz=2_500_000_000.0, duration_ms=2.5)

    def _release_bytes(self, num_bytes: int) -> None:
        self.live_bytes -= num_bytes


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (KernelSpec(()), "'num_passes'"),
        (
            KernelSpec((KernelArgument("num_passes", "uint64", False),)),
            "num_passes must have dtype uint32",
        ),
        (
            _runner_spec(checksum_dtype="float32"),
            "checksums must have dtype uint16, uint32, or uint64",
        ),
        (
            _runner_spec(input_arguments=()),
            "at least one input argument",
        ),
        (
            _runner_spec(input_arguments=(KernelArgument("x", "float32", False),)),
            "input arguments must be pointers",
        ),
    ],
)
def test_parse_throughput_spec_rejects_invalid_abi(
    spec: KernelSpec, match: str
) -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import parse_throughput_spec

    with pytest.raises(ValueError, match=match):
        parse_throughput_spec(spec)


@pytest.mark.parametrize(
    ("input_dtypes", "size", "extra_domain", "match"),
    [
        ({"x": "float32"}, 1, None, r"missing \['y'\]"),
        (
            {"x": "float32", "y": "float32", "z": "float32"},
            1,
            None,
            r"unexpected \['z'\]",
        ),
        ({"x": "float64", "y": "float32"}, 1, None, "must have dtype float32"),
        ({"x": "float32", "y": "float32"}, 0, None, "must be nonempty"),
        ({"x": "float32", "y": "float32"}, 1, "other", "extra batch domain 'other'"),
    ],
)
def test_runner_rejects_invalid_input_batches_before_copying(
    input_dtypes: dict[str, str], size: int, extra_domain: str | None, match: str
) -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec(
        input_arguments=(
            KernelArgument("x", "float32", True),
            KernelArgument("y", "float32", True),
        ),
    )
    stream = _fake_runner_stream(_runner_device_info())
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    arrays = {name: np.ones(size, dtype=dtype) for name, dtype in input_dtypes.items()}
    batch = InputBatch(domain="core", inputs=arrays)
    extra_batch = (
        replace(batch, domain=extra_domain) if extra_domain is not None else None
    )

    with pytest.raises(ValueError, match=match):
        runner.load_inputs(batch, extra_batch=extra_batch)
    stream.get_device.return_value.create_buffer.assert_not_called()
    stream.copy_to_device.assert_not_called()


def test_runner_warmup_skips_zero_launches_and_uses_loaded_inputs() -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    stream = _fake_runner_stream(_runner_device_info())
    kernel = _fake_kernel(spec)
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    launch_config = LaunchConfig(grid_dim=(2, 1, 1), block_dim=(32, 1, 1))

    runner.warmup(
        kernel,
        num_passes=8,
        batch_size=4,
        launch_config=launch_config,
        launches=0,
        domain="core",
        deadline=monotonic() - 1.0,
    )
    stream.get_device.return_value.create_buffer.assert_not_called()
    stream.launch.assert_not_called()

    runner.load_inputs(
        InputBatch(domain="core", inputs={"x": np.ones(4, dtype=np.float32)})
    )
    runner.warmup(
        kernel,
        num_passes=8,
        batch_size=4,
        launch_config=launch_config,
        launches=2,
        domain="core",
        deadline=monotonic() + 10.0,
    )

    assert stream.copy_to_device.call_count == 1
    assert stream.get_device.return_value.create_buffer.call_count == 2
    assert stream.launch.call_count == 2
    stream.launch_and_profile.assert_not_called()
    input_buffer = stream.copy_to_device.call_args.kwargs["destination"]
    for launch in stream.launch.call_args_list:
        launched_kernel, num_passes, mask, batch_size, checksum_buffer, loaded_input = (
            launch.args
        )
        assert launched_kernel is kernel
        assert type(num_passes) is np.uint32 and num_passes == 8
        assert type(mask) is np.uint32 and mask == 0
        assert type(batch_size) is np.uint64 and batch_size == 4
        assert (
            checksum_buffer.dtype == np.dtype("uint32")
            and checksum_buffer.num_elements == 64
        )
        assert loaded_input is input_buffer
        assert launch.kwargs == {"config": launch_config}


def test_runner_releases_old_buffers_before_growing_and_reuses_capacity() -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    kernel = _fake_kernel(spec)
    stream = _BufferTrackingStream(device_info=_runner_device_info())
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)  # type: ignore[arg-type]
    primary = InputBatch(
        domain="core", inputs={"x": np.array([1.0, 2.0], dtype=np.float32)}
    )
    extra = InputBatch(
        domain="core", inputs={"x": np.array([3.0, 4.0], dtype=np.float32)}
    )
    small_grid = LaunchConfig(grid_dim=(1, 1, 1), block_dim=(32, 1, 1))
    large_grid = LaunchConfig(grid_dim=(2, 1, 1), block_dim=(32, 1, 1))

    runner.load_inputs(primary)
    duration_ms, clock_hz = runner.measure_launch(
        kernel,
        num_passes=8,
        batch_size=2,
        launch_config=small_grid,
        domain="core",
        deadline=monotonic() + 10.0,
    )
    assert duration_ms == pytest.approx(2.5)
    assert clock_hz == pytest.approx(2_500_000_000.0)
    assert stream.live_bytes == 2 * 4 + 32 * 4

    runner.load_inputs(primary, extra_batch=extra)
    # Check the input peak before checksum growth can mask overlapping inputs.
    assert stream.peak_live_bytes == 4 * 4 + 32 * 4
    assert stream.live_bytes == 4 * 4 + 32 * 4
    np.testing.assert_array_equal(
        stream.copied_inputs[-1], np.array([1.0, 2.0, 3.0, 4.0])
    )

    runner.measure_launch(
        kernel,
        num_passes=8,
        batch_size=4,
        launch_config=large_grid,
        domain="core",
        deadline=monotonic() + 10.0,
    )
    runner.measure_launch(
        kernel,
        num_passes=8,
        batch_size=2,
        launch_config=small_grid,
        domain="core",
        deadline=monotonic() + 10.0,
    )

    assert stream.peak_live_bytes == 4 * 4 + 64 * 4
    assert stream.live_bytes == 4 * 4 + 64 * 4
    assert len(stream.copied_inputs) == 2
    assert stream.num_allocations == 4
    assert stream.profiled_metrics == [
        {KernelMetric.DURATION, KernelMetric.CLOCK_FREQUENCY},
        {KernelMetric.DURATION, KernelMetric.CLOCK_FREQUENCY},
        {KernelMetric.DURATION, KernelMetric.CLOCK_FREQUENCY},
    ]

    runner.release_buffers()
    assert stream.live_bytes == 0
    with pytest.raises(RuntimeError, match="must be loaded before launching"):
        runner.measure_launch(
            kernel,
            num_passes=8,
            batch_size=2,
            launch_config=small_grid,
            domain="core",
            deadline=monotonic() + 10.0,
        )


def test_runner_release_buffers_keeps_phase_transition_within_memory_budget() -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    device_info = _runner_device_info(
        multiprocessor_count=1, warp_size=32, total_memory_bytes=4_352
    )
    kernel = _fake_kernel(
        spec, symbol="expfThroughput1", resident_blocks_by_size={32: 1}
    )
    plan = plan_throughput_geometries(
        device_info,
        {1: kernel},
        unroll_factors=[1],
        block_sizes=[32],
        waves_per_grid=[1, 3],
        min_batch_size=256,
        max_memory_ratio=1.0,
    )
    assert len(plan.candidates) == 2
    smaller_grid, larger_grid = plan.candidates
    # Search must retain more checksum bytes than the confirmation reserve.
    assert larger_grid.num_threads > 2 * smaller_grid.num_threads
    assert smaller_grid.batch_size > larger_grid.batch_size

    stream = _BufferTrackingStream(device_info=device_info)
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)  # type: ignore[arg-type]
    search_batch = InputBatch(
        domain="core", inputs={"x": np.zeros(plan.max_batch_size, dtype=np.float32)}
    )
    runner.load_inputs(search_batch)
    runner.measure_launch(
        kernel,
        num_passes=2,
        batch_size=larger_grid.batch_size,
        launch_config=larger_grid.launch_config,
        domain="core",
        deadline=monotonic() + 10.0,
    )
    assert stream.peak_live_bytes < plan.memory_limit_bytes

    runner.release_buffers()
    ref_batch = InputBatch(
        domain="core", inputs={"x": np.zeros(smaller_grid.batch_size, dtype=np.float32)}
    )
    extra_batch = InputBatch(
        domain="core", inputs={"x": np.zeros(smaller_grid.batch_size, dtype=np.float32)}
    )
    runner.load_inputs(ref_batch, extra_batch=extra_batch)
    runner.measure_launch(
        kernel,
        num_passes=2,
        batch_size=2 * smaller_grid.batch_size,
        launch_config=smaller_grid.launch_config,
        domain="core",
        deadline=monotonic() + 10.0,
    )
    assert stream.peak_live_bytes <= plan.memory_limit_bytes


def test_runner_retries_throttled_and_missing_clock_without_recopying_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gpu_libm_bench.benchmarks._throttle import ThrottlePolicy
    from gpu_libm_bench.benchmarks.throughput import _runner

    spec = _runner_spec()
    stream = _fake_runner_stream(_runner_device_info())
    kernel = _fake_kernel(spec)
    sleeps: list[float] = []
    monkeypatch.setattr(_runner, "sleep", sleeps.append)

    stream.launch_and_profile.side_effect = [
        KernelProfile(clock_frequency_hz=None, duration_ms=1.0),
        KernelProfile(clock_frequency_hz=1_000_000_000.0, duration_ms=1.2),
        KernelProfile(clock_frequency_hz=1_900_000_000.0, duration_ms=1.5),
    ]

    runner = _runner.KernelRunner(
        spec,
        stream=stream,
        device_info=stream.device_info,
        throttle=ThrottlePolicy(min_clock_ratio=0.75, initial_delay_s=0.05),
    )
    runner.load_inputs(
        InputBatch(domain="core", inputs={"x": np.ones(4, dtype=np.float32)})
    )

    duration_ms, clock_hz = runner.measure_launch(
        kernel,
        num_passes=8,
        batch_size=4,
        launch_config=LaunchConfig(grid_dim=(1, 1, 1), block_dim=(32, 1, 1)),
        domain="core",
        deadline=monotonic() + 10.0,
    )

    assert duration_ms == pytest.approx(1.5)
    assert clock_hz == pytest.approx(1_900_000_000.0)
    assert stream.copy_to_device.call_count == 1
    assert stream.launch_and_profile.call_count == 3
    assert sleeps == [0.05, 0.05]


def test_runner_accepts_missing_clock_without_throttle_and_rejects_bad_duration() -> (
    None
):
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    stream = _fake_runner_stream(_runner_device_info())
    kernel = _fake_kernel(spec)
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    runner.load_inputs(
        InputBatch(domain="core", inputs={"x": np.ones(4, dtype=np.float32)})
    )
    launch_config = LaunchConfig(grid_dim=(1, 1, 1), block_dim=(32, 1, 1))

    stream.launch_and_profile.return_value = KernelProfile(
        clock_frequency_hz=None, duration_ms=1.25
    )
    duration_ms, clock_hz = runner.measure_launch(
        kernel,
        num_passes=8,
        batch_size=4,
        launch_config=launch_config,
        domain="core",
        deadline=monotonic() + 10.0,
    )
    assert duration_ms == pytest.approx(1.25)
    assert clock_hz is None

    stream.launch_and_profile.return_value = KernelProfile(
        clock_frequency_hz=2_000_000_000.0, duration_ms=0.0
    )
    with pytest.raises(RuntimeError, match="invalid GPU duration"):
        runner.measure_launch(
            kernel,
            num_passes=8,
            batch_size=4,
            launch_config=launch_config,
            domain="core",
            deadline=monotonic() + 10.0,
        )


def test_runner_timeout_includes_discard_summary_and_warmup_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gpu_libm_bench.benchmarks._throttle import ThrottlePolicy
    from gpu_libm_bench.benchmarks.throughput import _runner

    spec = _runner_spec()
    stream = _fake_runner_stream(_runner_device_info())
    kernel = _fake_kernel(spec)
    clock = iter([0.0, 0.0, 0.0, 1.0, 1.0])
    monkeypatch.setattr(_runner, "monotonic", lambda: next(clock))
    monkeypatch.setattr(_runner, "sleep", lambda _: None)
    stream.launch_and_profile.return_value = KernelProfile(
        clock_frequency_hz=1_000_000_000.0, duration_ms=1.0
    )

    runner = _runner.KernelRunner(
        spec,
        stream=stream,
        device_info=stream.device_info,
        throttle=ThrottlePolicy(min_clock_ratio=0.75, initial_delay_s=0.01),
    )
    batch = InputBatch(domain="core", inputs={"x": np.ones(4, dtype=np.float32)})
    runner.load_inputs(batch)
    launch_config = LaunchConfig(grid_dim=(1, 1, 1), block_dim=(32, 1, 1))

    with pytest.raises(throughput.ThroughputDeadlineExceeded, match="below 1.5 GHz"):
        runner.measure_launch(
            kernel,
            num_passes=8,
            batch_size=4,
            launch_config=launch_config,
            domain="core",
            deadline=0.5,
        )

    with pytest.raises(throughput.ThroughputDeadlineExceeded, match="during warmup"):
        runner.warmup(
            kernel,
            num_passes=8,
            batch_size=4,
            launch_config=launch_config,
            launches=2,
            domain="core",
            deadline=0.5,
        )


def test_runner_validates_launch_parameters_and_loaded_state() -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import (
        BATCH_SIZE_MAX,
        NUM_PASSES_MAX,
        KernelRunner,
        check_deadline,
    )

    spec = _runner_spec()
    stream = _fake_runner_stream(_runner_device_info())
    kernel = _fake_kernel(spec)
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    launch_config = LaunchConfig(grid_dim=(1, 1, 1), block_dim=(32, 1, 1))

    with pytest.raises(ValueError, match="must be finite"):
        check_deadline(float("inf"), "core")
    with pytest.raises(RuntimeError, match="must be loaded before launching"):
        runner.measure_launch(
            kernel,
            num_passes=8,
            batch_size=4,
            launch_config=launch_config,
            domain="core",
            deadline=monotonic() + 10.0,
        )
    for bad_passes in (0, True, NUM_PASSES_MAX + 1):
        with pytest.raises(ValueError, match="num_passes"):
            runner.validate_launch_parameters(
                num_passes=bad_passes, batch_size=4, launch_config=launch_config
            )
    for bad_batch_size in (0, True, BATCH_SIZE_MAX + 1):
        with pytest.raises(ValueError, match="batch_size"):
            runner.validate_launch_parameters(
                num_passes=8, batch_size=bad_batch_size, launch_config=launch_config
            )


@pytest.mark.parametrize(
    ("domain", "batch_size", "match"),
    [
        ("other", 4, "loaded throughput inputs belong to domain 'core'"),
        ("core", 5, "exceeds loaded inputs"),
    ],
)
def test_runner_rejects_launch_outside_loaded_batch(
    domain: str, batch_size: int, match: str
) -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    stream = _fake_runner_stream(_runner_device_info())
    kernel = _fake_kernel(spec)
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    batch = InputBatch(domain="core", inputs={"x": np.ones(8, dtype=np.float32)})
    runner.load_inputs(batch)
    runner.load_inputs(batch[:4])

    with pytest.raises(ValueError, match=match):
        runner.measure_launch(
            kernel,
            num_passes=8,
            batch_size=batch_size,
            launch_config=LaunchConfig(block_dim=(32, 1, 1)),
            domain=domain,
            deadline=monotonic() + 10.0,
        )
    stream.launch_and_profile.assert_not_called()


def test_runner_accepts_launch_at_device_limits() -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    device_info = _runner_device_info(
        max_grid_dim=(4, 2, 2),
        max_block_dim=(64, 4, 4),
        max_threads_per_block=1024,
    )
    stream = _fake_runner_stream(device_info)
    runner = KernelRunner(_runner_spec(), stream=stream, device_info=stream.device_info)
    limits = device_info.launch_limits

    runner.validate_launch_parameters(
        num_passes=8,
        batch_size=4,
        launch_config=LaunchConfig(
            grid_dim=limits.max_grid_dim,
            block_dim=limits.max_block_dim,
            dynamic_shared_memory_bytes=limits.max_shared_memory_bytes_per_block,
        ),
    )


@pytest.mark.parametrize(
    ("launch_config", "match"),
    [
        (LaunchConfig(grid_dim=(5, 1, 1), block_dim=(32, 1, 1)), r"grid_dim\[0\]"),
        (LaunchConfig(grid_dim=(1, 3, 1), block_dim=(32, 1, 1)), r"grid_dim\[1\]"),
        (LaunchConfig(grid_dim=(1, 1, 1), block_dim=(1, 1, 5)), r"block_dim\[2\]"),
        (
            LaunchConfig(grid_dim=(1, 1, 1), block_dim=(32, 32, 2)),
            "max_threads_per_block",
        ),
        (
            LaunchConfig(
                grid_dim=(1, 1, 1),
                block_dim=(32, 1, 1),
                dynamic_shared_memory_bytes=48 * 1024 + 1,
            ),
            "dynamic_shared_memory_bytes",
        ),
    ],
)
def test_runner_rejects_launch_above_device_limits_before_allocating_checksums(
    launch_config: LaunchConfig, match: str
) -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    device_info = _runner_device_info(
        max_grid_dim=(4, 2, 2),
        max_block_dim=(64, 64, 4),
        max_threads_per_block=1024,
    )
    stream = _fake_runner_stream(device_info)
    kernel = _fake_kernel(spec)
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    runner.load_inputs(
        InputBatch(domain="core", inputs={"x": np.ones(4, dtype=np.float32)})
    )
    stream.get_device.return_value.create_buffer.reset_mock()

    with pytest.raises(ValueError, match=match):
        runner.measure_launch(
            kernel,
            num_passes=8,
            batch_size=4,
            launch_config=launch_config,
            domain="core",
            deadline=monotonic() + 10.0,
        )
    stream.get_device.return_value.create_buffer.assert_not_called()
    stream.launch_and_profile.assert_not_called()


# ===----------------------------------------------------------------------=== #
# Geometry planning
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"unroll_factors": (True,)}, "unroll_factors must contain"),
        ({"block_sizes": (True,)}, "block_sizes must contain"),
        ({"waves_per_grid": (True,)}, "waves_per_grid must contain"),
        ({"min_batch_size": True}, "min_batch_size must be a positive integer"),
        ({"max_memory_ratio": True}, "max_memory_ratio must be"),
        ({"block_sizes": (32, 32)}, "distinct positive integers"),
        ({"unroll_factors": (1, 2)}, r"missing throughput kernels.*\[2\]"),
        ({"unroll_factors": (1, 4)}, "must share the same kernel spec"),
    ],
)
def test_plan_throughput_geometries_rejects_invalid_inputs(
    overrides, match: str
) -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )

    incompatible_spec = _runner_spec(checksum_dtype="uint64")
    kernels = {
        1: _fake_kernel(_runner_spec(), symbol="expfThroughput1"),
        4: _fake_kernel(incompatible_spec, symbol="expfThroughput4"),
    }
    options = {
        "unroll_factors": (1,),
        "block_sizes": (32,),
        "waves_per_grid": (1,),
        "min_batch_size": 256,
        "max_memory_ratio": 0.05,
    }
    with pytest.raises(ValueError, match=match):
        plan_throughput_geometries(
            _runner_device_info(), kernels, **(options | overrides)
        )


def test_throughput_plans_and_loads_heterogeneous_inputs() -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec(
        checksum_dtype="uint64",
        input_arguments=(
            KernelArgument("x", "float64", True),
            KernelArgument("exponent", "int32", True),
        ),
    )
    kernel = _fake_kernel(
        spec, symbol="ldexpThroughput1", resident_blocks_by_size={32: 1}
    )
    # Counting only the float64 input would let 16 groups fit in this budget.
    device_info = _runner_device_info(multiprocessor_count=1, total_memory_bytes=9_728)
    plan = plan_throughput_geometries(
        device_info,
        {1: kernel},
        unroll_factors=[1],
        block_sizes=[32],
        waves_per_grid=[1],
        min_batch_size=256,
        max_memory_ratio=1.0,
    )
    assert plan.input_tuple_bytes == 12
    assert plan.max_batch_size == 384

    values = np.arange(plan.max_batch_size, dtype=np.float64)
    exponents = np.arange(plan.max_batch_size, dtype=np.int32)
    batch = InputBatch(domain="core", inputs={"exponent": exponents, "x": values})
    stream = _fake_runner_stream(device_info)
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)

    runner.load_inputs(batch)
    x_copy, exponent_copy = stream.copy_to_device.call_args_list
    for transfer, expected in ((x_copy, values), (exponent_copy, exponents)):
        buffer = transfer.kwargs["destination"]
        source = transfer.kwargs["source"]
        assert buffer.dtype == source.dtype == expected.dtype
        np.testing.assert_array_equal(source, expected)


@pytest.mark.parametrize(
    ("warp_size", "expected_blocks"),
    [
        (32, {96, 128, 256, 512, 1024}),
        (64, {128, 256, 512, 1024}),
    ],
)
def test_plan_throughput_geometries_supports_wave32_and_wave64_in_canonical_order(
    warp_size: int, expected_blocks: set[int]
) -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )

    spec = _runner_spec()
    device_info = _runner_device_info(
        multiprocessor_count=8, warp_size=warp_size, total_memory_bytes=8 << 30
    )
    kernels = {
        factor: _fake_kernel(spec, symbol=f"expfThroughput{factor}")
        for factor in (1, 2, 4, 8)
    }

    plan_a = plan_throughput_geometries(
        device_info,
        kernels,
        unroll_factors=[1, 2, 4, 8],
        block_sizes=[96, 128, 256, 512, 1024, 2048],
        waves_per_grid=[1, 2],
        min_batch_size=1 << 20,
        max_memory_ratio=0.05,
    )
    plan_b = plan_throughput_geometries(
        replace(device_info, l2_cache_size_bytes=64 << 20),
        kernels,
        unroll_factors=[8, 1, 4, 2],
        block_sizes=[2048, 1024, 128, 96, 512, 256],
        waves_per_grid=[2, 1],
        min_batch_size=1 << 20,
        max_memory_ratio=0.05,
    )

    assert plan_a == plan_b
    assert plan_a.probe_candidate.unroll_factor == 4
    assert {c.block_size for c in plan_a.candidates} == expected_blocks
    assert len(plan_a.candidates) == 4 * len(expected_blocks) * 2
    keys = [(c.unroll_factor, -c.block_size, c.grid_size) for c in plan_a.candidates]
    assert keys == sorted(keys)
    for candidate in plan_a.candidates:
        assert candidate.block_size <= 1024
        assert candidate.block_size % warp_size == 0
        assert candidate.num_groups_per_thread >= 16
        assert candidate.num_groups_per_thread % 4 == 0
        assert candidate.batch_size >= (1 << 20)
        peak_bytes = (
            2 * candidate.batch_size * plan_a.input_tuple_bytes
            + 2 * candidate.num_threads * plan_a.checksum_bytes_per_thread
        )
        assert peak_bytes <= plan_a.memory_limit_bytes


@pytest.mark.parametrize(
    ("unroll_factors", "resident_blocks_by_size", "expected_probe"),
    [
        ((8, 2, 5), {128: 6, 256: 2, 384: 2}, (2, 384, 2)),
        ((16, 8), {128: 4, 256: 2, 384: 1}, (8, 256, 2)),
    ],
)
def test_plan_selects_probe_by_unroll_resident_threads_block_size_and_grid_size(
    unroll_factors: tuple[int, ...],
    resident_blocks_by_size: dict[int, int],
    expected_probe: tuple[int, int, int],
) -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )

    spec = _runner_spec()
    kernels = {
        factor: _fake_kernel(spec, resident_blocks_by_size=resident_blocks_by_size)
        for factor in unroll_factors
    }
    plan = plan_throughput_geometries(
        _runner_device_info(multiprocessor_count=1),
        kernels,
        unroll_factors=unroll_factors,
        block_sizes=[128, 384, 256],
        waves_per_grid=[2, 1],
        min_batch_size=1,
        max_memory_ratio=1.0,
    )
    probe = plan.probe_candidate
    assert (probe.unroll_factor, probe.block_size, probe.grid_size) == expected_probe


def test_plan_selects_probe_only_from_candidates_that_fit_in_memory() -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )

    spec = _runner_spec()
    kernels = {
        factor: _fake_kernel(spec, resident_blocks_by_size={32: 1}) for factor in (1, 4)
    }
    plan = plan_throughput_geometries(
        _runner_device_info(multiprocessor_count=1, total_memory_bytes=1280),
        kernels,
        unroll_factors=[4, 1],
        block_sizes=[32],
        waves_per_grid=[1],
        min_batch_size=128,
        max_memory_ratio=1.0,
    )
    # The minimum four groups need 512 tuples for factor 4 and 128 for factor 1.
    (candidate,) = plan.candidates
    assert candidate.unroll_factor == 1
    assert plan.probe_candidate == candidate


def test_plan_throughput_geometries_respects_memory_cap_fallback_and_dedup() -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )

    spec = _runner_spec()
    # total_memory_bytes == 0 falls back to 256 MiB.
    fallback_device = _runner_device_info(
        multiprocessor_count=2, total_memory_bytes=0, max_grid_dim=(4, 1, 1)
    )
    kernels = {4: _fake_kernel(spec, symbol="expfThroughput4")}

    fallback_plan = plan_throughput_geometries(
        fallback_device,
        kernels,
        unroll_factors=[4],
        block_sizes=[256],
        waves_per_grid=[1, 2],
        min_batch_size=1 << 20,
        max_memory_ratio=0.05,
    )
    assert fallback_plan.memory_limit_bytes == 256 << 20
    # waves=1 gives grid=4 and waves=2 clamps to max_grid_dim[0]=4 -> deduplicated.
    assert len(fallback_plan.candidates) == 1
    assert fallback_plan.candidates[0].grid_size == 4

    # Tight memory clamps num_groups_per_thread down from 16 to 12 while still
    # satisfying min_batch_size (8_192 <= 12_288).
    tight_device = _runner_device_info(
        multiprocessor_count=1, total_memory_bytes=1 << 20
    )
    tight_plan = plan_throughput_geometries(
        tight_device,
        kernels,
        unroll_factors=[4],
        block_sizes=[128],
        waves_per_grid=[1],
        min_batch_size=8_192,
        max_memory_ratio=0.1,
    )
    geometry = tight_plan.candidates[0]
    assert geometry.num_groups_per_thread == 12
    assert geometry.num_groups_per_thread % 4 == 0
    assert geometry.batch_size >= 8_192
    assert (
        2 * geometry.batch_size * tight_plan.input_tuple_bytes
        + 2 * geometry.num_threads * tight_plan.checksum_bytes_per_thread
        <= tight_plan.memory_limit_bytes
    )

    # When memory cannot fit min_batch_size, the geometry is discarded.
    with pytest.raises(RuntimeError, match="min_batch_size=1048576"):
        plan_throughput_geometries(
            tight_device,
            kernels,
            unroll_factors=[4],
            block_sizes=[128],
            waves_per_grid=[1],
            min_batch_size=1 << 20,
            max_memory_ratio=0.1,
        )


def test_plan_throughput_geometries_falls_back_to_largest_viable_warp_block() -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )

    spec = _runner_spec()
    device_info = _runner_device_info(multiprocessor_count=2, warp_size=32)
    kernel = _fake_kernel(
        spec,
        symbol="tgammaThroughput2",
        max_threads_per_block=256,
        resident_blocks_by_size={96: 1, 64: 2},
    )

    plan = plan_throughput_geometries(
        device_info,
        {2: kernel},
        unroll_factors=[2],
        block_sizes=[128, 256],
        waves_per_grid=[1],
        min_batch_size=1024,
        max_memory_ratio=0.05,
    )
    assert len(plan.candidates) == 1
    assert plan.candidates[0].block_size == 96


def test_plan_throughput_geometries_raises_when_no_candidate_survives() -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        plan_throughput_geometries,
    )

    spec = _runner_spec()
    device_info = _runner_device_info(multiprocessor_count=4, total_memory_bytes=4096)
    no_block_kernel = _fake_kernel(spec, resident_blocks_by_size={})
    with pytest.raises(RuntimeError, match="no viable block size"):
        plan_throughput_geometries(
            device_info,
            {4: no_block_kernel},
            unroll_factors=[4],
            block_sizes=[128, 256],
            waves_per_grid=[1],
            min_batch_size=1024,
            max_memory_ratio=0.05,
        )

    with pytest.raises(RuntimeError, match="memory limit"):
        plan_throughput_geometries(
            device_info,
            {4: _fake_kernel(spec)},
            unroll_factors=[4],
            block_sizes=[128],
            waves_per_grid=[1],
            min_batch_size=1024,
            max_memory_ratio=0.05,
        )


def test_throughput_launch_and_search_plans_enforce_invariants() -> None:
    from gpu_libm_bench.benchmarks.throughput._planning import (
        ThroughputSearchPlan,
    )

    with pytest.raises(ValueError, match="multiple of 4"):
        ThroughputLaunchPlan(
            unroll_factor=4,
            block_size=128,
            grid_size=2,
            num_groups_per_thread=6,
        )
    launch_plan = ThroughputLaunchPlan(
        unroll_factor=4,
        block_size=128,
        grid_size=2,
        num_groups_per_thread=16,
    )
    assert launch_plan.batch_size == 16 * 256 * 4

    with pytest.raises(ValueError, match="duplicate triples"):
        ThroughputSearchPlan(
            candidates=(launch_plan, launch_plan),
            probe_candidate=launch_plan,
            input_tuple_bytes=4,
            checksum_bytes_per_thread=4,
            memory_limit_bytes=1 << 20,
        )

    required_bytes = 2 * launch_plan.batch_size * 4 + 2 * launch_plan.num_threads * 4
    exact_plan = ThroughputSearchPlan(
        candidates=(launch_plan,),
        probe_candidate=launch_plan,
        input_tuple_bytes=4,
        checksum_bytes_per_thread=4,
        memory_limit_bytes=required_bytes,
    )
    assert exact_plan.memory_limit_bytes == required_bytes

    smaller_plan = replace(launch_plan, grid_size=1)
    with pytest.raises(ValueError, match="probe_candidate must be one of"):
        replace(exact_plan, probe_candidate=smaller_plan)

    with pytest.raises(
        ValueError,
        match=r"candidate launch plan \(4, 128, 2\).*exceeding memory_limit_bytes",
    ):
        replace(
            exact_plan,
            candidates=(smaller_plan, launch_plan),
            memory_limit_bytes=required_bytes - 1,
        )


# ===----------------------------------------------------------------------=== #
# Sequential confirmation
# ===----------------------------------------------------------------------=== #


def _confirmation_workload(*, num_passes: int = 4) -> ThroughputCalibration:
    return ThroughputCalibration(
        launch_plan=ThroughputLaunchPlan(
            unroll_factor=1,
            block_size=32,
            grid_size=1,
            num_groups_per_thread=4,
        ),
        num_passes=num_passes,
    )


def _confirmation_generator(batch_size: int, *values: float) -> Mock:
    generator = Mock(spec=InputGenerator, domain="core")
    generator.batches.return_value = iter(
        InputBatch(
            domain="core", inputs={"x": np.full(batch_size, value, dtype=np.float32)}
        )
        for value in values
    )
    return generator


def test_stationarity_plans_contrasts_within_the_combined_resident_budget() -> None:
    calibration = _confirmation_workload()
    limits = _runner_device_info(max_grid_dim=(2, 1, 1)).launch_limits
    input_bytes = calibration.batch_size * 4
    checksum_bytes = calibration.launch_plan.num_threads * 4
    peak_bytes = 2 * input_bytes + 2 * checksum_bytes

    reference, passes, groups, grid = plan_stationarity_variants(
        calibration,
        enabled=True,
        launch_limits=limits,
        input_tuple_bytes=4,
        checksum_bytes_per_thread=4,
        memory_limit_bytes=peak_bytes,
    )
    assert passes == replace(reference, name="2x_passes", num_passes=8)
    assert groups == replace(reference, name="2x_groups", batch_size=256)
    assert grid == replace(
        reference,
        name="2x_grid",
        launch_config=replace(reference.launch_config, grid_dim=(2, 1, 1)),
    )
    # Four groups per thread in the reference become two in 2x_grid.
    assert grid.batch_size == reference.batch_size


@pytest.mark.parametrize(
    ("memory_limit_bytes", "expected_variants"),
    [
        (640, ("ref", "2x_passes")),
        (768, ("ref", "2x_passes", "2x_grid")),
        (1279, ("ref", "2x_passes", "2x_groups")),
    ],
)
def test_stationarity_omits_contrasts_that_exceed_resident_budget(
    memory_limit_bytes: int, expected_variants: tuple[str, ...]
) -> None:
    variants = plan_stationarity_variants(
        _confirmation_workload(),
        enabled=True,
        launch_limits=_runner_device_info().launch_limits,
        input_tuple_bytes=4,
        checksum_bytes_per_thread=4,
        memory_limit_bytes=memory_limit_bytes,
    )
    assert tuple(variant.name for variant in variants) == expected_variants


def test_stationarity_rejects_budget_that_cannot_fit_reference() -> None:
    with pytest.raises(ValueError, match="reference requires 640 bytes"):
        plan_stationarity_variants(
            _confirmation_workload(),
            enabled=True,
            launch_limits=_runner_device_info().launch_limits,
            input_tuple_bytes=4,
            checksum_bytes_per_thread=4,
            memory_limit_bytes=639,
        )


def test_stationarity_corrects_only_the_lower_paired_bound() -> None:
    calibration = _confirmation_workload()
    variants = plan_stationarity_variants(
        calibration,
        enabled=True,
        launch_limits=_runner_device_info().launch_limits,
        input_tuple_bytes=4,
        checksum_bytes_per_thread=4,
        memory_limit_bytes=1280,
    )
    stationarity = evaluate_stationarity(
        variants,
        {
            "ref": [1.0, 1.0, 1.0, 1.0],
            "2x_passes": [2.0, 1.0, 4.0, 2.0],
            "2x_groups": [2.0, 2.0, 2.0, 2.0],
            "2x_grid": [1.0, 1.0, 1.0, 1.0],
        },
        relative_tolerance=0.03,
        stage_alpha=0.025,
        at_observation_limit=True,
    )

    assert stationarity is not None
    assert stationarity.status is ThroughputStationarityStatus.INCONCLUSIVE
    assert stationarity.inconclusive_reason == (
        "maximum observations reached without a stationarity decision"
    )
    expected = compute_paired_ratio_bounds(
        reference_observations=[1.0, 1.0, 1.0, 1.0],
        contrast_observations=[1.0, 2.0, 0.5, 1.0],
        lower_alpha=0.025 / 3,
        upper_alpha=0.025,
    )
    bounds = stationarity.contrasts[0].bounds
    assert bounds.estimate == pytest.approx(expected.estimate)
    assert bounds.lower_bound == pytest.approx(expected.lower_bound)
    assert bounds.upper_bound == pytest.approx(expected.upper_bound)


def test_measurement_requires_contrasts_to_match_its_calibration() -> None:
    calibration = _confirmation_workload()
    contrast = ThroughputContrastResult(
        name="2x_groups",
        num_passes=calibration.num_passes,
        batch_size=2 * calibration.batch_size,
        launch_config=calibration.launch_plan.launch_config,
        bounds=RatioBounds(estimate=1.0, lower_bound=1.0, upper_bound=1.0),
    )
    measurement = ThroughputMeasurement(
        domain="core",
        device_info=_runner_device_info(),
        calibration=calibration,
        durations_ms=(1.0, 1.0),
        clock_hz_by_batch=(None, None),
        stage_alpha=0.05,
        stationarity=ThroughputStationarityResult(
            status=ThroughputStationarityStatus.STATIONARY,
            num_rounds=2,
            contrasts=(contrast,),
        ),
    )

    with pytest.raises(ValueError, match="contrast names must be unique"):
        replace(measurement.stationarity, contrasts=(contrast, contrast))

    for invalid, message in (
        (replace(contrast, name="ref"), "contrast 'ref' is unavailable"),
        (replace(contrast, num_passes=8), "must use num_passes=4"),
        (replace(contrast, batch_size=128), "must use .*batch_size=256"),
        (
            replace(contrast, launch_config=LaunchConfig(grid_dim=(2, 1, 1))),
            "must use .*launch_config=",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            replace(
                measurement,
                stationarity=replace(measurement.stationarity, contrasts=(invalid,)),
            )


@pytest.mark.parametrize("residency", ["retained", "replaced", "released"])
def test_collector_retries_whole_round_with_its_original_inputs(residency: str) -> None:
    calibration = _confirmation_workload()
    batch_size = calibration.batch_size
    stream = _fake_runner_stream(_runner_device_info())
    spec = _runner_spec()
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    generator = _confirmation_generator(batch_size, 1.0, 2.0)
    stationarity_generator = _confirmation_generator(batch_size, 11.0, 12.0)
    collector = ThroughputCollector(
        runner,
        _fake_kernel(spec, symbol="expfThroughput1"),
        calibration=calibration,
        input_generator=generator,
        stationarity_generator=stationarity_generator,
        memory_limit_bytes=1280,
        stationarity_check=StationarityCheckConfig(
            enabled=True, confidence_level=0.95, relative_tolerance=0.03
        ),
        config=CollectionConfig(
            min_observations=2,
            max_observations=2,
            confidence_level=0.95,
            max_relative_error=0.01,
        ),
    )

    launches = []

    def copy_inputs(destination, source):
        destination.values = source.copy()

    def profile(
        kernel, num_passes, mask, size, checksums, device_input, *, config, metrics
    ):
        source = device_input.values[: int(size)]
        value = int(source[0])
        np.testing.assert_array_equal(source[:batch_size], value)
        if size == 2 * batch_size:
            np.testing.assert_array_equal(source[batch_size:], value + 10)
        launches.append((value, int(num_passes), int(size), config.grid_dim[0]))
        if len(launches) == 2:
            raise throughput.ThroughputDeadlineExceeded("core", None)

        work_ratio = int(num_passes) * int(size) / (calibration.num_passes * batch_size)
        duration_ms = 30.0 if len(launches) == 1 else value * work_ratio
        return KernelProfile(duration_ms=duration_ms, clock_frequency_hz=value * 1e9)

    stream.copy_to_device.side_effect = copy_inputs
    stream.launch_and_profile.side_effect = profile

    with pytest.raises(throughput.ThroughputDeadlineExceeded):
        collector.measure_next_round(deadline=monotonic() + 10)
    with pytest.raises(RuntimeError, match="has not finished"):
        collector.build_measurement()

    if residency == "replaced":
        other_batch = _confirmation_generator(batch_size, 99.0, 109.0).batches(
            batch_size
        )
        runner.load_inputs(next(other_batch), extra_batch=next(other_batch))
    elif residency == "released":
        runner.release_buffers()

    copies_before_retry = stream.copy_to_device.call_count
    collector.measure_next_round(deadline=monotonic() + 10)
    assert stream.copy_to_device.call_count - copies_before_retry == (
        residency != "retained"
    )
    collector.measure_next_round(deadline=monotonic() + 10)
    assert stream.copy_to_device.call_count - copies_before_retry == 1 + (
        residency != "retained"
    )
    generator.batches.assert_called_once_with(batch_size)
    stationarity_generator.batches.assert_called_once_with(batch_size)

    ref = (4, batch_size, 1)
    passes = (8, batch_size, 1)
    groups = (4, 2 * batch_size, 1)
    grid = (4, batch_size, 2)
    assert launches == [
        (1, *ref),
        (1, *passes),
        (1, *ref),
        (1, *passes),
        (1, *groups),
        (1, *grid),
        (2, *passes),
        (2, *groups),
        (2, *grid),
        (2, *ref),
    ]
    measurement = collector.build_measurement()
    assert measurement.durations_ms == (1.0, 2.0)
    assert measurement.clock_hz_by_batch == (1e9, 2e9)
    assert measurement.stationarity.status is ThroughputStationarityStatus.STATIONARY
    assert measurement.stationarity.num_rounds == measurement.num_observations == 2

    result = analyze(measurement)
    assert result.aggregate == pytest.approx((2 * 4 * batch_size) / (3 * 1e6))
    duration_relative_error = compute_relative_error_of_mean(
        sample_mean=1.5,
        sample_stdev=np.sqrt(0.5),
        num_observations=2,
        alpha=measurement.stage_alpha,
    )
    assert result.standard_error_of_aggregate == pytest.approx(result.aggregate / 3)
    assert result.aggregate_lower_bound == pytest.approx(
        result.aggregate / (1.0 + duration_relative_error)
    )
    assert result.aggregate_upper_bound == float("inf")
    assert result.relative_error_of_aggregate == float("inf")
    assert result.mean_clock_hz == pytest.approx(5e9 / 3)
    assert result.min == 4 * batch_size / (2 * 1e6)
    assert result.max == 4 * batch_size / 1e6
    assert result.stdev == pytest.approx((result.max - result.min) / np.sqrt(2))


def test_collector_stays_terminal_after_a_launch_error() -> None:
    calibration = _confirmation_workload()
    stream = _fake_runner_stream(_runner_device_info())
    spec = _runner_spec()
    collector = ThroughputCollector(
        KernelRunner(spec, stream=stream, device_info=stream.device_info),
        _fake_kernel(spec),
        calibration=calibration,
        input_generator=_confirmation_generator(calibration.batch_size, 1.0, 2.0),
        memory_limit_bytes=1280,
        stationarity_check=StationarityCheckConfig(
            enabled=False, confidence_level=0.95, relative_tolerance=0.03
        ),
        config=CollectionConfig(
            min_observations=2,
            max_observations=2,
            confidence_level=0.95,
            max_relative_error=0.01,
        ),
    )
    launch_error = RuntimeError("kernel launch failed")
    stream.launch_and_profile.side_effect = launch_error
    deadline = monotonic() + 10

    with pytest.raises(RuntimeError, match="kernel launch failed") as failure:
        collector.measure_next_round(deadline=deadline)
    assert failure.value is launch_error
    with pytest.raises(RuntimeError, match="collection failed") as retry:
        collector.measure_next_round(deadline=deadline)
    with pytest.raises(RuntimeError, match="collection failed") as result:
        collector.build_measurement()
    assert retry.value.__cause__ is result.value.__cause__ is launch_error
    assert not collector.is_finished
    assert stream.copy_to_device.call_count == stream.launch_and_profile.call_count == 1


@pytest.mark.parametrize(
    ("gain", "expected_rounds", "status"),
    [
        (True, 2, ThroughputStationarityStatus.GAIN_DETECTED),
        (False, 4, ThroughputStationarityStatus.STATIONARY),
    ],
)
def test_collector_stops_for_gain_or_stationarity_with_precision(
    gain: bool, expected_rounds: int, status: ThroughputStationarityStatus
) -> None:
    calibration = _confirmation_workload()
    batch_size = calibration.batch_size
    stream = _fake_runner_stream(_runner_device_info())
    spec = _runner_spec()
    collector = ThroughputCollector(
        KernelRunner(spec, stream=stream, device_info=stream.device_info),
        _fake_kernel(spec),
        calibration=calibration,
        input_generator=_confirmation_generator(batch_size, 0.986, 1.014, 0.986, 1.014),
        stationarity_generator=_confirmation_generator(batch_size, 3.0, 4.0, 3.0, 4.0),
        memory_limit_bytes=1280,
        stationarity_check=StationarityCheckConfig(
            enabled=True, confidence_level=0.95, relative_tolerance=0.03
        ),
        config=CollectionConfig(
            min_observations=2,
            max_observations=8,
            confidence_level=0.90,
            max_relative_error=0.2,
        ),
    )

    def profile(
        kernel, num_passes, mask, size, checksums, device_input, *, config, metrics
    ):
        duration_ms = float(stream.copy_to_device.call_args.kwargs["source"][0])
        if (num_passes == 8 and not gain) or size == 2 * batch_size:
            duration_ms *= 2
        return KernelProfile(duration_ms=duration_ms)

    stream.launch_and_profile.side_effect = profile
    for _ in range(2):
        collector.measure_next_round(deadline=monotonic() + 10)

    # At stage one, the duration interval meets 20% while the inverted CI does not.
    duration_relative_error = compute_relative_error_of_mean(
        sample_mean=1.0,
        sample_stdev=0.014 * np.sqrt(2),
        num_observations=2,
        alpha=0.05,
    )
    assert (
        duration_relative_error
        < 0.2
        < (duration_relative_error / (1.0 - duration_relative_error))
    )
    assert collector.is_finished is gain
    for _ in range(2):
        collector.measure_next_round(deadline=monotonic() + 10)

    measurement = collector.build_measurement()
    assert measurement.stage_alpha == pytest.approx(0.05 if gain else 0.025)
    assert measurement.stationarity.status is status
    assert measurement.stationarity.num_rounds == expected_rounds
    assert measurement.num_observations == expected_rounds
    assert stream.copy_to_device.call_count == expected_rounds
    assert stream.launch_and_profile.call_count == 4 * expected_rounds
    result = analyze(measurement)
    assert (result.relative_error_of_aggregate > 0.2) is gain
    assert result.relative_error_of_aggregate == pytest.approx(
        (result.aggregate_upper_bound - result.aggregate) / result.aggregate
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_collector_measures_precision_only_without_active_contrasts(
    enabled: bool,
) -> None:
    calibration = _confirmation_workload(num_passes=NUM_PASSES_MAX)
    batch_size = calibration.batch_size
    stream = _fake_runner_stream(_runner_device_info(max_grid_dim=(1, 1, 1)))
    spec = _runner_spec()
    stationarity_generator = Mock(spec=InputGenerator)
    collector = ThroughputCollector(
        KernelRunner(spec, stream=stream, device_info=stream.device_info),
        _fake_kernel(spec),
        calibration=calibration,
        input_generator=_confirmation_generator(batch_size, 1.0, 2.0),
        stationarity_generator=stationarity_generator,
        memory_limit_bytes=(batch_size + calibration.launch_plan.num_threads) * 4,
        stationarity_check=StationarityCheckConfig(
            enabled=enabled, confidence_level=0.95, relative_tolerance=0.03
        ),
        config=CollectionConfig(
            min_observations=2,
            max_observations=4,
            confidence_level=0.95,
            max_relative_error=0.01,
        ),
    )
    stream.launch_and_profile.side_effect = [
        KernelProfile(duration_ms=1.0, clock_frequency_hz=2e9),
        KernelProfile(duration_ms=1.0),
    ]
    for _ in range(2):
        collector.measure_next_round(deadline=monotonic() + 10)

    measurement = collector.build_measurement()
    status = (
        ThroughputStationarityStatus.INCONCLUSIVE
        if enabled
        else ThroughputStationarityStatus.DISABLED
    )
    assert measurement.stationarity.status is status
    assert measurement.stationarity.inconclusive_reason == (
        "no viable stationarity contrast" if enabled else None
    )
    assert measurement.stationarity.num_rounds == 0
    stationarity_generator.batches.assert_not_called()
    assert stream.launch_and_profile.call_count == measurement.num_observations == 2
    result = analyze(measurement)
    assert (
        result.aggregate_lower_bound == result.aggregate_upper_bound == result.aggregate
    )
    assert (
        result.standard_error_of_aggregate == result.relative_error_of_aggregate == 0.0
    )
    assert result.mean_clock_hz is None


def test_collector_rejects_reusing_the_reference_stream_for_doubled_groups() -> None:
    calibration = _confirmation_workload()
    generator = _confirmation_generator(calibration.batch_size)
    spec = _runner_spec()
    with pytest.raises(ValueError, match="requires a separate stationarity stream"):
        ThroughputCollector(
            KernelRunner(
                spec,
                stream=_fake_runner_stream(_runner_device_info()),
                device_info=_fake_runner_stream(_runner_device_info()).device_info,
            ),
            _fake_kernel(spec),
            calibration=calibration,
            input_generator=generator,
            stationarity_generator=generator,
            memory_limit_bytes=1280,
            stationarity_check=StationarityCheckConfig(
                enabled=True, confidence_level=0.95, relative_tolerance=0.03
            ),
            config=CollectionConfig(
                min_observations=2,
                max_observations=2,
                confidence_level=0.95,
                max_relative_error=0.01,
            ),
        )
    generator.batches.assert_not_called()


# ===----------------------------------------------------------------------=== #
# Workload calibration
# ===----------------------------------------------------------------------=== #


@pytest.fixture
def throughput_config() -> ThroughputConfig:
    return ThroughputConfig(
        name="throughput",
        unit="Gcall/s",
        case_timeout_s=60.0,
        batch=ThroughputBatchConfig(min_size=128, max_memory_ratio=0.05),
        geometry=ThroughputGeometryConfig(
            unroll_factors=[1], block_sizes=[32, 64, 96], waves_per_grid=[1]
        ),
        passes=ThroughputPassesConfig(
            min_passes=1,
            max_passes=256,
            min_launch_duration_ms=1.0,
            max_launch_duration_ms=10.0,
            max_fixed_cost_ratio=0.01,
        ),
        search=ThroughputSearchConfig(
            num_finalists=2,
            screening_launches=3,
            min_screening_duration_ms=0.35,
            max_screening_duration_ms=2.0,
        ),
        collection=CollectionConfig(
            min_observations=2,
            max_observations=2,
            confidence_level=0.95,
            max_relative_error=0.01,
        ),
        stationarity_check=StationarityCheckConfig(
            enabled=False, confidence_level=0.95, relative_tolerance=0.03
        ),
        warmup=WarmupConfig(initial_launches=1, between_kernel_launches=1),
        throttle=ThrottleConfig(min_clock_ratio=0.0, initial_delay_s=0.0),
    )


@pytest.mark.parametrize(
    ("symbols", "error"),
    [
        (
            {1: "expfThroughput1"},
            r"missing throughput kernels for unroll factors: \[4\]",
        ),
        (
            {1: "expfThroughput2", 4: "expfThroughput4"},
            r"must match <function>Throughput1",
        ),
        ({1: "expfThroughput1", 4: "sinfThroughput4"}, r"must name the same function"),
    ],
)
def test_benchmark_rejects_invalid_kernel_mappings_before_querying_occupancy(
    throughput_config: ThroughputConfig, symbols: dict[int, str], error: str
) -> None:
    config = replace(
        throughput_config,
        geometry=replace(throughput_config.geometry, unroll_factors=[1, 4]),
    )
    stream = _fake_runner_stream(_runner_device_info())
    spec = _runner_spec()
    kernels = {
        factor: _fake_kernel(spec, symbol=symbol) for factor, symbol in symbols.items()
    }
    with pytest.raises(ValueError, match=error):
        throughput.ThroughputBenchmark(
            kernels, stream=stream, device_info=stream.device_info, config=config
        )
    for kernel in kernels.values():
        kernel.get_max_active_blocks_per_multiprocessor.assert_not_called()


def test_calibration_skips_input_generation_and_launches_for_fixed_workload(
    throughput_config: ThroughputConfig,
) -> None:
    config = replace(
        throughput_config,
        geometry=replace(throughput_config.geometry, block_sizes=[32]),
        passes=replace(throughput_config.passes, min_passes=32, max_passes=32),
    )
    stream = _fake_runner_stream(_runner_device_info())
    kernel = _fake_kernel(_runner_spec(), symbol="expfThroughput1")
    benchmark = throughput.ThroughputBenchmark(
        {1: kernel}, stream=stream, device_info=stream.device_info, config=config
    )
    generator = Mock(spec=InputGenerator, domain="core")

    calibration = benchmark.calibrate_workload(generator, deadline=monotonic() + 10)

    assert benchmark.is_fixed_workload
    assert calibration.launch_plan.block_size == 32
    assert calibration.num_passes == 32
    assert calibration.fixed_cost_ms is calibration.pass_step_ms is None
    generator.batches.assert_not_called()
    generator.batch.assert_not_called()
    stream.get_device.return_value.create_buffer.assert_not_called()
    stream.copy_to_device.assert_not_called()
    stream.launch.assert_not_called()
    stream.launch_and_profile.assert_not_called()


@pytest.mark.parametrize(
    ("outside_plan", "error"),
    [
        (True, "calibrated launch plan is outside the search plan"),
        (False, r"calibrated num_passes must be in \[32, 32\] \(got 33\)"),
    ],
)
def test_benchmark_rejects_calibration_outside_its_workload(
    throughput_config: ThroughputConfig, outside_plan: bool, error: str
) -> None:
    config = replace(
        throughput_config,
        geometry=replace(throughput_config.geometry, block_sizes=[32]),
        passes=replace(throughput_config.passes, min_passes=32, max_passes=32),
    )
    stream = _fake_runner_stream(_runner_device_info())
    kernel = _fake_kernel(_runner_spec(), symbol="expfThroughput1")
    benchmark = throughput.ThroughputBenchmark(
        {1: kernel}, stream=stream, device_info=stream.device_info, config=config
    )
    generator = Mock(spec=InputGenerator, domain="core")
    calibration = benchmark.calibrate_workload(generator, deadline=monotonic() + 10)
    incompatible = (
        replace(calibration, launch_plan=replace(calibration.launch_plan, grid_size=1))
        if outside_plan
        else replace(calibration, num_passes=33)
    )

    with pytest.raises(ValueError, match=error):
        benchmark.create_collector(
            incompatible, generator, stationarity_generator=generator
        )

    generator.batches.assert_not_called()
    stream.get_device.return_value.create_buffer.assert_not_called()


@pytest.mark.parametrize(
    ("max_duration_ms", "min_duration_ms", "max_fixed_cost_ratio", "expected"),
    [
        (2.9, 2.0, 0.01, 2),  # Even the minimum pass count exceeds the ceiling.
        (6.9, 2.0, 0.01, 5),  # The ceiling takes precedence over amortization.
        (8.0, 5.0, None, 4),  # Round up to a power of two within the ceiling.
        (8.0, 6.5, None, 6),  # Retain the integer minimum if that rounding exceeds it.
        (14.0, 3.0, 0.2, 4),  # The fixed-cost term dominates the minimum duration.
    ],
)
def test_calibration_pass_selection_precedence(
    max_duration_ms: float,
    min_duration_ms: float,
    max_fixed_cost_ratio: float | None,
    expected: int,
) -> None:
    assert (
        _select_num_passes(
            min_passes=2,
            max_passes=32,
            min_duration_ms=min_duration_ms,
            max_duration_ms=max_duration_ms,
            fixed_cost_ms=1.0,
            pass_step_ms=1.0,
            max_fixed_cost_ratio=max_fixed_cost_ratio,
        )
        == expected
    )


def test_calibration_screens_and_remeasures_finalists_by_median(
    throughput_config: ThroughputConfig,
) -> None:
    config = throughput_config
    stream = _fake_runner_stream(_runner_device_info(multiprocessor_count=1))
    spec = _runner_spec()
    kernel = _fake_kernel(
        spec, symbol="expfThroughput1", resident_blocks_by_size={32: 1, 64: 1, 96: 1}
    )
    benchmark = throughput.ThroughputBenchmark(
        {1: kernel}, stream=stream, device_info=stream.device_info, config=config
    )
    generator = _confirmation_generator(1536, 1.0)
    launches: list[tuple[int, int]] = []
    pass_steps = {32: 0.01, 64: 0.04, 96: 0.1}

    def profile(
        kernel, num_passes, mask, size, checksums, device_input, *, config, metrics
    ):
        block_size = config.block_dim[0]
        duration_ms = 0.05 + pass_steps[block_size] * int(num_passes)
        launch = (block_size, int(num_passes))
        if block_size == 32 and launches.count(launch) % 3 == 0:
            duration_ms += 100.0
        launches.append(launch)
        return KernelProfile(duration_ms=duration_ms)

    stream.launch_and_profile.side_effect = profile

    calibration = benchmark.calibrate_workload(generator, deadline=monotonic() + 10)

    assert calibration.launch_plan.block_size == 32
    assert calibration.num_passes == 256
    assert calibration.fixed_cost_ms == pytest.approx(0.05)
    assert calibration.pass_step_ms == pytest.approx(0.01)
    stream.copy_to_device.assert_called_once()
    generator.batches.assert_called_once_with(1536, num_batches=1)
    stream.launch.assert_called_once()
    assert stream.launch.call_args.kwargs["config"].block_dim == (96, 1, 1)
    contiguous_launches = [
        (96, 2),
        (96, 16),
        (96, 4),
        (64, 8),
        (32, 16),
        (64, 2),
        (64, 64),
        (32, 2),
        (32, 64),
    ]
    assert launches[:-6] == [launch for launch in contiguous_launches for _ in range(3)]
    assert launches[-6:] == [
        (64, 128),
        (32, 256),
        (32, 256),
        (64, 128),
        (64, 128),
        (32, 256),
    ]


@pytest.mark.parametrize(
    ("smaller_rate", "smaller_unroll", "expected_block_size"),
    [
        (0.9926, 1, 32),
        (0.9924, 1, 64),
        (0.9975, 2, 32),  # Equal batch sizes favor the smaller checksum buffer.
    ],
)
def test_calibration_prefers_smaller_finalist_within_rate_tolerance(
    throughput_config: ThroughputConfig,
    smaller_rate: float,
    smaller_unroll: int,
    expected_block_size: int,
) -> None:
    config = replace(
        throughput_config,
        passes=replace(throughput_config.passes, min_passes=32, max_passes=32),
    )
    stream = _fake_runner_stream(_runner_device_info(multiprocessor_count=1))
    spec = _runner_spec()
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    larger = ThroughputLaunchPlan(
        unroll_factor=1, block_size=64, grid_size=1, num_groups_per_thread=16
    )
    smaller = ThroughputLaunchPlan(
        unroll_factor=smaller_unroll,
        block_size=32,
        grid_size=1,
        num_groups_per_thread=16,
    )
    plan = ThroughputSearchPlan(
        candidates=(larger, smaller),
        probe_candidate=larger,
        input_tuple_bytes=4,
        checksum_bytes_per_thread=4,
        memory_limit_bytes=1 << 20,
    )
    kernels = {
        factor: _fake_kernel(spec, symbol=f"expfThroughput{factor}")
        for factor in {1, smaller_unroll}
    }

    def profile(
        kernel, num_passes, mask, size, checksums, device_input, *, config, metrics
    ):
        rate = smaller_rate if config.block_dim[0] == 32 else 1.0
        return KernelProfile(duration_ms=int(num_passes) * int(size) / (rate * 1e6))

    stream.launch_and_profile.side_effect = profile
    calibration = calibrate_workload(
        runner,
        kernels,
        search_plan=plan,
        input_generator=_confirmation_generator(plan.max_batch_size, 1.0),
        deadline=monotonic() + 10,
        config=config,
    )

    assert calibration.launch_plan.block_size == expected_block_size


def test_calibration_releases_loaded_inputs_on_timeout(
    throughput_config: ThroughputConfig,
) -> None:
    stream = _fake_runner_stream(_runner_device_info(multiprocessor_count=1))
    spec = _runner_spec()
    kernel = _fake_kernel(spec, resident_blocks_by_size={32: 1})
    runner = KernelRunner(spec, stream=stream, device_info=stream.device_info)
    plan = plan_throughput_geometries(
        stream.device_info,
        {1: kernel},
        unroll_factors=[1],
        block_sizes=[32],
        waves_per_grid=[1],
        min_batch_size=128,
        max_memory_ratio=0.05,
    )
    stream.launch_and_profile.side_effect = throughput.ThroughputDeadlineExceeded(
        "core", "during profiling"
    )
    with pytest.raises(throughput.ThroughputDeadlineExceeded, match="during profiling"):
        calibrate_workload(
            runner,
            {1: kernel},
            search_plan=plan,
            input_generator=_confirmation_generator(plan.max_batch_size, 1.0),
            deadline=monotonic() + 10,
            config=throughput_config,
        )
    stream.copy_to_device.assert_called_once()
    assert runner.loaded_inputs_token is None


def test_calibration_rejects_a_probe_with_nonpositive_pass_step(
    throughput_config: ThroughputConfig,
) -> None:
    config = replace(
        throughput_config,
        geometry=replace(throughput_config.geometry, block_sizes=[32]),
    )
    stream = _fake_runner_stream(_runner_device_info(multiprocessor_count=1))
    kernel = _fake_kernel(
        _runner_spec(), symbol="expfThroughput1", resident_blocks_by_size={32: 1}
    )
    benchmark = throughput.ThroughputBenchmark(
        {1: kernel}, stream=stream, device_info=stream.device_info, config=config
    )
    generator = _confirmation_generator(512, 1.0)
    stream.launch_and_profile.return_value = KernelProfile(duration_ms=1.0)

    with pytest.raises(
        RuntimeError, match=r"domain 'core'.*invalid pass step of 0.0 ms.*P1=2, P2=16"
    ):
        benchmark.calibrate_workload(generator, deadline=monotonic() + 10)

    assert stream.launch_and_profile.call_count == 2 * config.search.screening_launches
