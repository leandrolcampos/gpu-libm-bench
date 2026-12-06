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
)
from gpu_libm_bench.benchmarks.throughput._analysis import analyze
from gpu_libm_bench.benchmarks.throughput._calibration import ThroughputCalibration
from gpu_libm_bench.benchmarks.throughput._measurement import (
    ThroughputCollector,
    ThroughputMeasurement,
)
from gpu_libm_bench.benchmarks.throughput._planning import ThroughputLaunchPlan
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
    FunctionConfig,
    StationarityCheckConfig,
    ThroughputSearchConfig,
    load_function_signature_config,
)
from gpu_libm_bench.devices import (
    DeviceBuffer,
    DeviceContext,
    DeviceInfo,
    DeviceKernel,
    KernelInfo,
    KernelMetric,
    KernelProfile,
    LaunchConfig,
    LaunchLimits,
    TimerInfo,
)
from gpu_libm_bench.inputs import InputBatch, InputGenerator
from gpu_libm_bench.kernels import (
    KernelArgument,
    KernelKind,
    KernelRequest,
    KernelSpec,
)


@pytest.fixture
def throughput_device() -> tuple[Mock, DeviceKernel, KernelRequest]:
    context = Mock(spec=DeviceContext)
    context.device_info = DeviceInfo(
        "cuda",
        0,
        "test device",
        "sm_120",
        1,
        32,
        2_000_000_000,
        1 << 24,
        0,
        LaunchLimits((1024, 1, 1), (1024, 1, 1), 1024, 0),
        TimerInfo("test timer", 64, 10**9),
    )
    native = Mock()
    native.info = {
        "max_threads_per_block": 256,
        "registers_per_thread": 32,
        "static_shared_memory_bytes": 0,
        "local_memory_bytes_per_thread": 0,
    }
    native.max_active_blocks_per_multiprocessor.return_value = 1
    function = FunctionConfig("expf", load_function_signature_config("expf"), {})
    kernel = DeviceKernel(
        native, KernelSpec.from_config(function, kind=KernelKind.THROUGHPUT)
    )
    return (
        context,
        kernel,
        KernelRequest("llvm-libm", "expf", KernelKind.THROUGHPUT, unroll_factor=4),
    )


@pytest.fixture
def search() -> ThroughputSearchConfig:
    return ThroughputSearchConfig(
        max_candidates=64,
        batch_volume_to_l2_ratios=[0.75, 2.25],
        fallback_batch_volumes_mib=[32, 64],
        warps_per_block=[4, 8, 16, 32],
        waves_per_grid=[1, 2],
    )


# Measurement and analysis


@pytest.mark.parametrize("num_passes", (0, 2**32))
def test_benchmark_rejects_num_passes_outside_positive_uint32_range(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest], num_passes: int
) -> None:
    context, kernel, request = throughput_device
    launch = throughput.try_plan_throughput_launch(
        context.device_info,
        kernel,
        request,
        batch_size=1024,
        threads_per_block=256,
        blocks_in_grid=1,
    )
    assert launch is not None
    with pytest.raises(ValueError, match="num_passes must"):
        throughput.ThroughputBenchmark(
            context, kernel, launch, sample_size=2, num_passes=num_passes, warmup_runs=0
        )


def test_measure_retries_throttled_batches_and_analyze_uses_accepted_gpu_time(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest],
) -> None:
    context, kernel, request = throughput_device
    num_passes = 64
    launch = throughput.try_plan_throughput_launch(
        context.device_info,
        kernel,
        request,
        batch_size=1024,
        threads_per_block=256,
        blocks_in_grid=1,
    )
    assert launch is not None
    benchmark = throughput.ThroughputBenchmark(
        context,
        kernel,
        launch,
        sample_size=2,
        num_passes=num_passes,
        warmup_runs=1,
        min_clock_ratio=0.75,
    )
    context.launch_and_profile.side_effect = [
        KernelProfile(clock_frequency_hz=1e9, duration_ms=7.0),
        KernelProfile(clock_frequency_hz=1.5e9, duration_ms=1.0),
        KernelProfile(clock_frequency_hz=2e9, duration_ms=3.0),
    ]
    first = np.ones(1024, dtype=np.float32)
    second = np.full(1024, 2, dtype=np.float32)
    batches = [InputBatch("core", {"x": array}) for array in (first, second)]

    measurement = benchmark.measure("core", batches)

    context.launch.assert_called_once()
    copies = [transfer.args[1] for transfer in context.copy_to_device.call_args_list]
    assert [array[0] for array in copies] == [1, 1, 1, 2]
    assert [attempt.discard_reason for attempt in measurement.attempts] == [
        "clock below threshold",
        None,
        None,
    ]
    assert context.launch_and_profile.call_args.kwargs["metrics"] == {
        KernelMetric.DURATION,
        KernelMetric.CLOCK_FREQUENCY,
    }
    assert context.launch_and_profile.call_args.args[1:3] == (
        np.uint32(num_passes),
        np.uint32(0),
    )

    result = throughput.analyze(measurement)
    assert result is not None
    assert result.aggregate == pytest.approx(2048 * num_passes / (4 * 1e6))
    assert result.min == pytest.approx(1024 * num_passes / (3 * 1e6))
    assert result.max == pytest.approx(1024 * num_passes / 1e6)
    assert result.stdev == pytest.approx((result.max - result.min) / np.sqrt(2))


def test_measure_keeps_partial_sample_and_analyze_rejects_it_on_timeout(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, kernel, request = throughput_device
    launch = throughput.try_plan_throughput_launch(
        context.device_info,
        kernel,
        request,
        batch_size=1024,
        threads_per_block=256,
        blocks_in_grid=1,
    )
    assert launch is not None
    benchmark = throughput.ThroughputBenchmark(
        context, kernel, launch, sample_size=3, timeout_s=1, warmup_runs=0
    )
    elapsed = 0.0
    monkeypatch.setattr(throughput, "monotonic", lambda: elapsed)

    def profile(*args, **kwargs) -> KernelProfile:
        nonlocal elapsed
        elapsed += 0.6
        return KernelProfile(duration_ms=1)

    context.launch_and_profile.side_effect = profile
    batch = InputBatch("core", {"x": np.zeros(1024, dtype=np.float32)})
    measurement = benchmark.measure("core", (batch, batch))

    assert measurement.timed_out
    assert measurement.num_observations == 1
    assert measurement.attempts[-1].discard_reason == "timeout"
    assert context.launch_and_profile.call_args.kwargs["metrics"] == {
        KernelMetric.DURATION
    }
    assert throughput.analyze(measurement) is None


# Launch geometry


@pytest.mark.parametrize(
    ("occupancy", "batch_size", "expected"),
    [
        ((2, 4), 2048, (256, 2)),
        ((2, 4), 1023, (128, 1)),
        ((2, 4), 511, None),
        ((1, 3), 8192, (128, 3)),
    ],
)
def test_launch_planner_prioritizes_residency_and_checks_batch_capacity(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest],
    search: ThroughputSearchConfig,
    monkeypatch: pytest.MonkeyPatch,
    occupancy: tuple[int, int],
    batch_size: int,
    expected: tuple[int, int] | None,
) -> None:
    context, kernel, request = throughput_device
    monkeypatch.setattr(
        kernel, "max_active_blocks_per_multiprocessor", Mock(side_effect=occupancy)
    )

    device_info = context.device_info
    planner = throughput._LaunchPlanner(
        device_info, kernel, request, warps_per_block=search.warps_per_block
    )
    budget = throughput._LaunchBufferBudget.from_device(kernel.spec, device_info)
    launches, exclusions = planner.plan_launches(
        (batch_size,), budget, waves_per_grid=search.waves_per_grid
    )
    if expected is None:
        assert not launches
        assert exclusions
        assert all(
            item.reason.endswith("too few input tuples for a full group per thread")
            for item in exclusions
        )
    else:
        block_size, grid_size = expected
        assert launches[0].config == LaunchConfig(
            grid_dim=(grid_size, 1, 1), block_dim=(block_size, 1, 1)
        )


def test_try_increase_throughput_batch_caps_growth_at_input_and_checksum_budget(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest],
    search: ThroughputSearchConfig,
) -> None:
    context, kernel, request = throughput_device
    native = kernel._native
    native.info["max_threads_per_block"] = 512
    cache_bytes = 256 << 20
    device_info = replace(
        context.device_info,
        l2_cache_size_bytes=cache_bytes,
        total_memory_bytes=8 << 30,
    )

    plan = throughput.plan_throughput_search(
        device_info, {request: kernel}, search=replace(search, max_candidates=80)
    )

    largest = max(plan.candidates, key=lambda launch: launch.batch_size)
    larger_batch = throughput.try_increase_throughput_batch(
        largest, device_info, kernel, batch_volume_growth_ratio=0.5
    )
    assert larger_batch is not None and larger_batch.batch_size > largest.batch_size
    assert larger_batch.config == largest.config
    assert (larger_batch.batch_size + larger_batch.num_threads) * 4 == 512 << 20


# Search planning


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_candidates", 3),
        ("batch_volume_to_l2_ratios", [float("inf")]),
        ("fallback_batch_volumes_mib", [0]),
        ("warps_per_block", [8, 8]),
        ("waves_per_grid", []),
    ],
)
def test_plan_throughput_search_rejects_invalid_parameters(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest],
    search: ThroughputSearchConfig,
    field: str,
    value: int | list[int] | list[float],
) -> None:
    context, kernel, request = throughput_device
    with pytest.raises(ValueError, match=f"{field} must"):
        throughput.plan_throughput_search(
            context.device_info,
            {request: kernel},
            search=replace(search, **{field: value}),
        )


def test_plan_throughput_search_falls_back_to_largest_resident_block(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest],
    search: ThroughputSearchConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, kernel, request = throughput_device
    monkeypatch.setattr(
        kernel,
        "max_active_blocks_per_multiprocessor",
        lambda *, threads_per_block: 2 if threads_per_block in (224, 192) else 0,
    )

    device_info = replace(context.device_info, total_memory_bytes=1 << 30)
    plan = throughput.plan_throughput_search(
        device_info, {request: kernel}, search=replace(search, max_candidates=4)
    )

    assert plan.candidates
    assert {launch.config.block_dim[0] for launch in plan.candidates} == {224}


def test_plan_throughput_search_interleaves_unroll_factors_within_budget(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest],
    search: ThroughputSearchConfig,
) -> None:
    context, kernel, request = throughput_device
    device_info = replace(
        context.device_info,
        total_memory_bytes=1 << 30,
        l2_cache_size_bytes=48 << 20,
        launch_limits=replace(
            context.device_info.launch_limits, max_grid_dim=(2, 1, 1)
        ),
    )
    kernels = {
        replace(request, unroll_factor=factor): kernel for factor in (8, 4, 2, 1)
    }

    plan = throughput.plan_throughput_search(
        device_info, kernels, search=replace(search, max_candidates=24)
    )
    short = throughput.plan_throughput_search(
        device_info,
        dict(reversed(tuple(kernels.items()))),
        search=replace(search, max_candidates=4),
    )

    assert len(plan.candidates) == 24
    assert short.candidates == plan.candidates[:4]
    assert [launch.request.unroll_factor for launch in short.candidates] == [1, 2, 4, 8]
    assert {launch.batch_size for launch in plan.eligible} == {9 << 20, 15 << 20}
    assert {
        (launch.config.block_dim[0], launch.config.grid_dim[0])
        for launch in plan.eligible
    } == {(256, 1), (128, 1), (256, 2), (128, 2)}
    assert len(plan.eligible) == len(set(plan.eligible))


def test_plan_throughput_search_preserves_fallback_volume_order_without_l2_size(
    throughput_device: tuple[Mock, DeviceKernel, KernelRequest],
    search: ThroughputSearchConfig,
) -> None:
    context, kernel, request = throughput_device
    device_info = replace(context.device_info, total_memory_bytes=12 << 30)
    fallback_volumes_mib = [48, 16]

    plan = throughput.plan_throughput_search(
        device_info,
        {request: kernel},
        search=replace(
            search, max_candidates=4, fallback_batch_volumes_mib=fallback_volumes_mib
        ),
    )

    assert plan.batch_source == "fallback batch volumes (L2 cache size unavailable)"
    assert [launch.batch_size for launch in plan.candidates] == [
        volume * (1 << 20) // np.dtype(np.float32).itemsize
        for volume in fallback_volumes_mib
        for _ in range(2)
    ]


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
        timer_info=TimerInfo("%globaltimer", 64, 10**9),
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
    kernel.info = KernelInfo(
        max_threads_per_block=max_threads_per_block,
        registers_per_thread=32,
        static_shared_memory_bytes=0,
        local_memory_bytes_per_thread=0,
    )
    if resident_blocks_by_size is None:
        kernel.max_active_blocks_per_multiprocessor.side_effect = (
            lambda *, threads_per_block: 2
        )
    else:
        kernel.max_active_blocks_per_multiprocessor.side_effect = (
            lambda *, threads_per_block: resident_blocks_by_size.get(
                threads_per_block, 0
            )
        )
    return kernel


def _make_buffer(size: int, dtype: str) -> Mock:
    resolved = np.dtype(dtype)
    buffer = Mock(spec=DeviceBuffer)
    buffer.dtype = resolved
    buffer.size = size
    buffer.num_bytes = size * resolved.itemsize
    return buffer


def _fake_runner_context(device_info: DeviceInfo) -> Mock:
    context = Mock(spec=DeviceContext)
    context.device_info = device_info
    context.create_buffer.side_effect = lambda size, *, dtype: _make_buffer(size, dtype)
    context.copy_to_device.side_effect = lambda destination, source: None
    return context


class _TrackedBuffer:
    def __init__(self, size: int, *, dtype: np.dtype[np.generic]) -> None:
        self.dtype = dtype
        self.size = size
        self.num_bytes = size * dtype.itemsize


class _BufferTrackingContext:
    def __init__(self, *, device_info: DeviceInfo) -> None:
        self.device_info = device_info
        self.num_allocations = 0
        self.live_bytes = 0
        self.peak_live_bytes = 0
        self.copied_inputs: list[np.ndarray] = []
        self.profiled_metrics: list[set[KernelMetric]] = []

    def create_buffer(self, size: int, *, dtype: str) -> _TrackedBuffer:
        buffer = _TrackedBuffer(size, dtype=np.dtype(dtype))
        self.num_allocations += 1
        self.live_bytes += buffer.num_bytes
        self.peak_live_bytes = max(self.peak_live_bytes, self.live_bytes)
        weakref.finalize(buffer, self._release_bytes, buffer.num_bytes)
        return buffer

    def copy_to_device(self, destination: _TrackedBuffer, source: np.ndarray) -> None:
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
    context = _fake_runner_context(_runner_device_info())
    runner = KernelRunner(context, spec)
    arrays = {name: np.ones(size, dtype=dtype) for name, dtype in input_dtypes.items()}
    batch = InputBatch(domain="core", inputs=arrays)
    extra_batch = (
        replace(batch, domain=extra_domain) if extra_domain is not None else None
    )

    with pytest.raises(ValueError, match=match):
        runner.load_inputs(batch, extra_batch=extra_batch)
    context.create_buffer.assert_not_called()
    context.copy_to_device.assert_not_called()


def test_runner_warmup_skips_zero_launches_and_uses_loaded_inputs() -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    context = _fake_runner_context(_runner_device_info())
    kernel = _fake_kernel(spec)
    runner = KernelRunner(context, spec)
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
    context.create_buffer.assert_not_called()
    context.launch.assert_not_called()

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

    assert context.copy_to_device.call_count == 1
    assert context.create_buffer.call_count == 2
    assert context.launch.call_count == 2
    context.launch_and_profile.assert_not_called()
    input_buffer = context.copy_to_device.call_args.args[0]
    for launch in context.launch.call_args_list:
        launched_kernel, num_passes, mask, batch_size, checksum_buffer, loaded_input = (
            launch.args
        )
        assert launched_kernel is kernel
        assert type(num_passes) is np.uint32 and num_passes == 8
        assert type(mask) is np.uint32 and mask == 0
        assert type(batch_size) is np.uint64 and batch_size == 4
        assert (
            checksum_buffer.dtype == np.dtype("uint32") and checksum_buffer.size == 64
        )
        assert loaded_input is input_buffer
        assert launch.kwargs == {"config": launch_config}


def test_runner_releases_old_buffers_before_growing_and_reuses_capacity() -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    kernel = _fake_kernel(spec)
    context = _BufferTrackingContext(device_info=_runner_device_info())
    runner = KernelRunner(context, spec)  # type: ignore[arg-type]
    primary = InputBatch(
        domain="core", inputs={"x": np.array([1.0, 2.0], dtype=np.float32)}
    )
    extra = InputBatch(
        domain="core", inputs={"x": np.array([3.0, 4.0], dtype=np.float32)}
    )
    small_grid = LaunchConfig(grid_dim=(1, 1, 1), block_dim=(32, 1, 1))
    large_grid = LaunchConfig(grid_dim=(2, 1, 1), block_dim=(32, 1, 1))

    assert runner.load_inputs(primary) == 2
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
    assert context.live_bytes == 2 * 4 + 32 * 4

    assert runner.load_inputs(primary, extra_batch=extra) == 4
    # Check the input peak before checksum growth can mask overlapping inputs.
    assert context.peak_live_bytes == 4 * 4 + 32 * 4
    assert context.live_bytes == 4 * 4 + 32 * 4
    np.testing.assert_array_equal(
        context.copied_inputs[-1], np.array([1.0, 2.0, 3.0, 4.0])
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

    assert context.peak_live_bytes == 4 * 4 + 64 * 4
    assert context.live_bytes == 4 * 4 + 64 * 4
    assert len(context.copied_inputs) == 2
    assert context.num_allocations == 4
    assert context.profiled_metrics == [
        {KernelMetric.DURATION, KernelMetric.CLOCK_FREQUENCY},
        {KernelMetric.DURATION, KernelMetric.CLOCK_FREQUENCY},
        {KernelMetric.DURATION, KernelMetric.CLOCK_FREQUENCY},
    ]

    runner.release_buffers()
    assert context.live_bytes == 0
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

    context = _BufferTrackingContext(device_info=device_info)
    runner = KernelRunner(context, spec)  # type: ignore[arg-type]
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
    assert context.peak_live_bytes < plan.memory_limit_bytes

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
    assert context.peak_live_bytes <= plan.memory_limit_bytes


def test_runner_retries_throttled_and_missing_clock_without_recopying_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gpu_libm_bench.benchmarks._throttle import ThrottlePolicy
    from gpu_libm_bench.benchmarks.throughput import _runner

    spec = _runner_spec()
    context = _fake_runner_context(_runner_device_info())
    kernel = _fake_kernel(spec)
    sleeps: list[float] = []
    monkeypatch.setattr(_runner, "sleep", sleeps.append)

    context.launch_and_profile.side_effect = [
        KernelProfile(clock_frequency_hz=None, duration_ms=1.0),
        KernelProfile(clock_frequency_hz=1_000_000_000.0, duration_ms=1.2),
        KernelProfile(clock_frequency_hz=1_900_000_000.0, duration_ms=1.5),
    ]

    runner = _runner.KernelRunner(
        context,
        spec,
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
    assert context.copy_to_device.call_count == 1
    assert context.launch_and_profile.call_count == 3
    assert sleeps == [0.05, 0.05]


def test_runner_accepts_missing_clock_without_throttle_and_rejects_bad_duration() -> (
    None
):
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    spec = _runner_spec()
    context = _fake_runner_context(_runner_device_info())
    kernel = _fake_kernel(spec)
    runner = KernelRunner(context, spec)
    runner.load_inputs(
        InputBatch(domain="core", inputs={"x": np.ones(4, dtype=np.float32)})
    )
    launch_config = LaunchConfig(grid_dim=(1, 1, 1), block_dim=(32, 1, 1))

    context.launch_and_profile.return_value = KernelProfile(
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

    context.launch_and_profile.return_value = KernelProfile(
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
    context = _fake_runner_context(_runner_device_info())
    kernel = _fake_kernel(spec)
    clock = iter([0.0, 0.0, 0.0, 1.0, 1.0])
    monkeypatch.setattr(_runner, "monotonic", lambda: next(clock))
    monkeypatch.setattr(_runner, "sleep", lambda _: None)
    context.launch_and_profile.return_value = KernelProfile(
        clock_frequency_hz=1_000_000_000.0, duration_ms=1.0
    )

    runner = _runner.KernelRunner(
        context,
        spec,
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
    context = _fake_runner_context(_runner_device_info())
    kernel = _fake_kernel(spec)
    runner = KernelRunner(context, spec)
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
    context = _fake_runner_context(_runner_device_info())
    kernel = _fake_kernel(spec)
    runner = KernelRunner(context, spec)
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
    context.launch_and_profile.assert_not_called()


def test_runner_accepts_launch_at_device_limits() -> None:
    from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner

    device_info = _runner_device_info(
        max_grid_dim=(4, 2, 2),
        max_block_dim=(64, 4, 4),
        max_threads_per_block=1024,
    )
    context = _fake_runner_context(device_info)
    runner = KernelRunner(context, _runner_spec())
    limits = device_info.launch_limits

    runner.validate_launch_parameters(
        num_passes=8,
        batch_size=4,
        launch_config=LaunchConfig(
            grid_dim=limits.max_grid_dim,
            block_dim=limits.max_block_dim,
            shared_memory_bytes=limits.max_shared_memory_bytes_per_block,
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
                shared_memory_bytes=48 * 1024 + 1,
            ),
            "shared_memory_bytes",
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
    context = _fake_runner_context(device_info)
    kernel = _fake_kernel(spec)
    runner = KernelRunner(context, spec)
    runner.load_inputs(
        InputBatch(domain="core", inputs={"x": np.ones(4, dtype=np.float32)})
    )
    context.create_buffer.reset_mock()

    with pytest.raises(ValueError, match=match):
        runner.measure_launch(
            kernel,
            num_passes=8,
            batch_size=4,
            launch_config=launch_config,
            domain="core",
            deadline=monotonic() + 10.0,
        )
    context.create_buffer.assert_not_called()
    context.launch_and_profile.assert_not_called()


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
    context = _fake_runner_context(device_info)
    runner = KernelRunner(context, spec)

    assert runner.load_inputs(batch) == plan.max_batch_size
    x_copy, exponent_copy = context.copy_to_device.call_args_list
    for transfer, expected in ((x_copy, values), (exponent_copy, exponents)):
        buffer, source = transfer.args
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
    context = _fake_runner_context(_runner_device_info())
    spec = _runner_spec()
    runner = KernelRunner(context, spec)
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
            max_relative_error_of_mean=0.01,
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

    context.copy_to_device.side_effect = copy_inputs
    context.launch_and_profile.side_effect = profile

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

    copies_before_retry = context.copy_to_device.call_count
    collector.measure_next_round(deadline=monotonic() + 10)
    assert context.copy_to_device.call_count - copies_before_retry == (
        residency != "retained"
    )
    collector.measure_next_round(deadline=monotonic() + 10)
    assert context.copy_to_device.call_count - copies_before_retry == 1 + (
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
    assert result.relative_error_of_mean > 1.0
    assert result.aggregate_lower_bound == pytest.approx(
        result.aggregate / (1.0 + result.relative_error_of_mean)
    )
    assert result.aggregate_upper_bound == float("inf")
    assert result.mean_clock_hz == pytest.approx(5e9 / 3)
    assert result.min == 4 * batch_size / (2 * 1e6)
    assert result.max == 4 * batch_size / 1e6
    assert result.stdev == pytest.approx((result.max - result.min) / np.sqrt(2))


def test_collector_stays_terminal_after_a_launch_error() -> None:
    calibration = _confirmation_workload()
    context = _fake_runner_context(_runner_device_info())
    spec = _runner_spec()
    collector = ThroughputCollector(
        KernelRunner(context, spec),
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
            max_relative_error_of_mean=0.01,
        ),
    )
    launch_error = RuntimeError("kernel launch failed")
    context.launch_and_profile.side_effect = launch_error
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
    assert (
        context.copy_to_device.call_count == context.launch_and_profile.call_count == 1
    )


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
    context = _fake_runner_context(_runner_device_info())
    spec = _runner_spec()
    collector = ThroughputCollector(
        KernelRunner(context, spec),
        _fake_kernel(spec),
        calibration=calibration,
        input_generator=_confirmation_generator(batch_size, 1.0, 1.12, 1.0, 1.12),
        stationarity_generator=_confirmation_generator(batch_size, 3.0, 4.0, 3.0, 4.0),
        memory_limit_bytes=1280,
        stationarity_check=StationarityCheckConfig(
            enabled=True, confidence_level=0.95, relative_tolerance=0.03
        ),
        config=CollectionConfig(
            min_observations=2,
            max_observations=8,
            confidence_level=0.90,
            max_relative_error_of_mean=0.2,
        ),
    )

    def profile(
        kernel, num_passes, mask, size, checksums, device_input, *, config, metrics
    ):
        duration_ms = float(context.copy_to_device.call_args.args[1][0])
        if (num_passes == 8 and not gain) or size == 2 * batch_size:
            duration_ms *= 2
        return KernelProfile(duration_ms=duration_ms)

    context.launch_and_profile.side_effect = profile
    for _ in range(4):
        collector.measure_next_round(deadline=monotonic() + 10)

    measurement = collector.build_measurement()
    assert measurement.stage_alpha == pytest.approx(0.05 if gain else 0.025)
    assert measurement.stationarity.status is status
    assert measurement.stationarity.num_rounds == expected_rounds
    assert measurement.num_observations == expected_rounds
    assert context.copy_to_device.call_count == expected_rounds
    assert context.launch_and_profile.call_count == 4 * expected_rounds
    result = analyze(measurement)
    assert (result.relative_error_of_mean > 0.2) is gain
    assert result.relative_error_of_mean < 1.0
    assert result.aggregate_upper_bound == pytest.approx(
        result.aggregate / (1.0 - result.relative_error_of_mean)
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_collector_measures_precision_only_without_active_contrasts(
    enabled: bool,
) -> None:
    calibration = _confirmation_workload(num_passes=NUM_PASSES_MAX)
    batch_size = calibration.batch_size
    context = _fake_runner_context(_runner_device_info(max_grid_dim=(1, 1, 1)))
    spec = _runner_spec()
    stationarity_generator = Mock(spec=InputGenerator)
    collector = ThroughputCollector(
        KernelRunner(context, spec),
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
            max_relative_error_of_mean=0.01,
        ),
    )
    context.launch_and_profile.side_effect = [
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
    assert context.launch_and_profile.call_count == measurement.num_observations == 2
    result = analyze(measurement)
    assert (
        result.aggregate_lower_bound == result.aggregate_upper_bound == result.aggregate
    )
    assert result.mean_clock_hz is None


def test_collector_rejects_reusing_the_reference_stream_for_doubled_groups() -> None:
    calibration = _confirmation_workload()
    generator = _confirmation_generator(calibration.batch_size)
    spec = _runner_spec()
    with pytest.raises(ValueError, match="requires a separate stationarity stream"):
        ThroughputCollector(
            KernelRunner(_fake_runner_context(_runner_device_info()), spec),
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
                max_relative_error_of_mean=0.01,
            ),
        )
    generator.batches.assert_not_called()
