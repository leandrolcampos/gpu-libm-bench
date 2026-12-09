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

"""Tests for dependent-call latency benchmarks."""

from collections.abc import Callable
from dataclasses import replace
from math import exp, inf, nan, sqrt
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gpu_libm_bench import inputs
from gpu_libm_bench.benchmarks import latency
from gpu_libm_bench.benchmarks._statistics import RatioBounds
from gpu_libm_bench.benchmarks._throttle import ThrottlePolicy
from gpu_libm_bench.benchmarks.latency import DependencyCostDiscount, _calibration
from gpu_libm_bench.benchmarks.latency._observations import compute_latencies
from gpu_libm_bench.configs import (
    ArgumentConfig,
    CollectionConfig,
    FunctionConfig,
    LatencyBatchConfig,
    LatencyChainConfig,
    LatencyConfig,
    SignatureConfig,
    StationarityCheckConfig,
    ThrottleConfig,
    WarmupConfig,
)
from gpu_libm_bench.distributions import Uniform
from gpu_libm_bench.gpu import (
    DeviceBuffer,
    DeviceInfo,
    KernelMetric,
    KernelProfile,
    LaunchConfig,
    LaunchLimits,
    TimerInfo,
)
from gpu_libm_bench.kernels import KernelArgument, KernelKind, KernelSpec


def _device_info(
    *,
    timer_hz: int = 1_000_000_000,
    default_clock_hz: int = 2_000_000_000,
) -> DeviceInfo:
    return DeviceInfo(
        backend="cuda",
        device_id=0,
        name="Synthetic GPU",
        architecture="sm_120",
        multiprocessor_count=48,
        warp_size=32,
        default_clock_frequency_hz=default_clock_hz,
        total_memory_bytes=12 << 30,
        l2_cache_size_bytes=48 << 20,
        launch_limits=LaunchLimits(
            max_threads_per_block=1024,
            max_block_dim=(1024, 1024, 64),
            max_grid_dim=(2**31 - 1, 65535, 65535),
            max_shared_memory_bytes_per_block=49152,
        ),
        timer_info=TimerInfo(
            source="globaltimer", frequency_hz=timer_hz, counter_bits=64
        ),
    )


def _metric_config(**overrides) -> LatencyConfig:
    config = LatencyConfig(
        name="latency",
        unit="ns/call",
        case_timeout_s=60.0,
        batch=LatencyBatchConfig(
            min_size=1,
            max_size=2048,
            min_duration_ms=2.0,
            max_duration_ms=10.0,
        ),
        chain=LatencyChainConfig(
            unroll_factors=[1, 2, 4, 8],
            num_passes=2,
            min_length=64,
            max_length=16384,
            min_pass_duration_us=32.0,
            max_pass_duration_us=200.0,
            max_fixed_cost_ratio=0.002,
            max_quantization_error=0.001,
            discount_dependency_cost=True,
        ),
        collection=CollectionConfig(
            min_observations=64,
            max_observations=256,
            confidence_level=0.95,
            max_relative_error=0.015,
        ),
        stationarity_check=StationarityCheckConfig(
            enabled=True,
            confidence_level=0.95,
            relative_tolerance=0.02,
        ),
        warmup=WarmupConfig(initial_launches=2, between_kernel_launches=1),
        throttle=ThrottleConfig(min_clock_ratio=0.75, initial_delay_s=0.0),
    )
    return replace(config, **overrides)


def _latency_spec(input_type: str = "float") -> KernelSpec:
    function = FunctionConfig(
        name="expf",
        signature=SignatureConfig(
            input_type, [ArgumentConfig("x", input_type, "input")]
        ),
        domains={},
    )
    return KernelSpec.from_config(function, kind=KernelKind.LATENCY)


def _make_kernel(name: str, spec: KernelSpec | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        name=name, symbol=name, spec=_latency_spec() if spec is None else spec
    )


def _make_kernels(
    factors: tuple[int, ...] = (1, 2, 4, 8), spec: KernelSpec | None = None
) -> dict[int, SimpleNamespace]:
    resolved = _latency_spec() if spec is None else spec
    return {
        factor: _make_kernel(f"expfLatency{factor}", resolved) for factor in factors
    }


class _FakeStream:
    def __init__(
        self,
        on_launch,
        *,
        device_info: DeviceInfo | None = None,
    ) -> None:
        self.device_info = _device_info() if device_info is None else device_info
        self._on_launch = on_launch
        self._storage: dict[int, np.ndarray] = {}
        self.created_buffers: list[tuple[int, np.dtype]] = []
        self.launches: list[tuple[str, int, int, int]] = []

    def get_device(self) -> Mock:
        return Mock(create_buffer=self._create_buffer)

    def _create_buffer(self, size: int, *, dtype) -> DeviceBuffer:
        resolved = np.dtype(dtype)
        array = np.zeros(size, dtype=resolved)
        native = SimpleNamespace(num_bytes=size * resolved.itemsize)
        buffer = DeviceBuffer(native, dtype=resolved)
        self._storage[id(buffer)] = array
        self.created_buffers.append((size, resolved))
        return buffer

    def copy_to_device(self, *, destination: DeviceBuffer, source: np.ndarray) -> None:
        target = self._storage[id(destination)]
        if target.size < source.size:
            raise ValueError("copy exceeds destination capacity")
        target[: source.size] = source

    def copy_from_device(
        self, *, destination: np.ndarray, source: DeviceBuffer
    ) -> None:
        backing = self._storage[id(source)]
        if destination.size < backing.size:
            raise ValueError("copy exceeds destination capacity")
        destination[: backing.size] = backing

    def launch(self, kernel, *arguments, config: LaunchConfig) -> None:
        assert config.grid_dim == (1, 1, 1)
        assert config.block_dim == (1, 1, 1)
        assert config.dynamic_shared_memory_bytes == 0
        self._execute(kernel, arguments, profile_clock=False)

    def launch_and_profile(
        self,
        kernel,
        *arguments,
        config: LaunchConfig,
        metrics: set[KernelMetric],
    ) -> KernelProfile:
        assert config.grid_dim == (1, 1, 1)
        assert config.block_dim == (1, 1, 1)
        assert config.dynamic_shared_memory_bytes == 0
        assert metrics == {KernelMetric.CLOCK_FREQUENCY}
        clock_hz = self._execute(kernel, arguments, profile_clock=True)
        return KernelProfile(clock_frequency_hz=clock_hz)

    def _execute(self, kernel, arguments, *, profile_clock: bool) -> float | None:
        num_passes = int(arguments[0])
        chain_length = int(arguments[1])
        batch_size = int(arguments[2])
        elapsed_buffer = arguments[4]
        input_buffers = arguments[6:]
        input_values = tuple(
            self._storage[id(buf)][:batch_size].copy() for buf in input_buffers
        )
        self.launches.append((kernel.name, num_passes, chain_length, batch_size))
        ticks, clock_hz = self._on_launch(
            kernel.name,
            num_passes,
            chain_length,
            batch_size,
            input_values,
            profile_clock,
        )
        backing = self._storage[id(elapsed_buffer)]
        backing[:batch_size] = ticks
        return clock_hz


def _input_generator(seed: int = 42) -> inputs.RandomGenerator:
    return inputs.RandomGenerator(
        {"x": Uniform(low=-10.0, high=10.0, dtype=np.float32)},
        domain="core",
        rng=np.random.Generator(np.random.PCG64DXSM(seed)),
    )


# ===----------------------------------------------------------------------=== #
# Latency observations
# ===----------------------------------------------------------------------=== #


def test_dependency_cost_discount_defaults_to_inactive() -> None:
    assert not DependencyCostDiscount().is_active


@pytest.mark.parametrize(
    ("cycles_per_call", "skip_reason", "message"),
    [
        (0.0, None, "finite and positive"),
        (-1.0, None, "finite and positive"),
        (nan, None, "finite and positive"),
        (inf, None, "finite and positive"),
        (4.0, "discount disabled", "cannot have a skip reason"),
    ],
)
def test_dependency_cost_discount_rejects_invalid_values(
    cycles_per_call: float, skip_reason: str | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DependencyCostDiscount(cycles_per_call=cycles_per_call, skip_reason=skip_reason)


@pytest.mark.parametrize(
    ("ticks", "num_observations_by_batch", "clock_hz_by_batch", "discount", "message"),
    [
        ([[100]], (1,), (2e9,), DependencyCostDiscount(), "one-dimensional"),
        ([100], (1,), (2e9, 2e9), DependencyCostDiscount(), "one clock entry"),
        ([100], (1.0,), (2e9,), DependencyCostDiscount(), "positive integers"),
        ([100], (0, 1), (2e9, 2e9), DependencyCostDiscount(), "positive integers"),
        (
            [100],
            (2,),
            (2e9,),
            DependencyCostDiscount(4.0),
            "counts sum to 2, but elapsed_ticks has size 1",
        ),
        ([100], (1,), (0.0,), DependencyCostDiscount(), "finite and positive"),
        ([100], (1,), (-1.0,), DependencyCostDiscount(), "finite and positive"),
        ([100], (1,), (nan,), DependencyCostDiscount(), "finite and positive"),
        ([100], (1,), (inf,), DependencyCostDiscount(), "finite and positive"),
        ([100], (1,), (None,), DependencyCostDiscount(4.0), "requires a clock"),
    ],
)
def test_measurement_and_converter_reject_invalid_metadata(
    ticks, num_observations_by_batch, clock_hz_by_batch, discount, message
) -> None:
    device = _device_info()
    elapsed_ticks = np.array(ticks, dtype=np.uint64)
    with pytest.raises(ValueError, match=message):
        latency.LatencyMeasurement(
            domain="core",
            device_info=device,
            calibration=latency.LatencyCalibration(
                unroll_factor=4,
                num_passes=2,
                chain_length=64,
                batch_size=4,
                timer_quantum_ns=32.0,
            ),
            elapsed_ticks=elapsed_ticks,
            num_observations_by_batch=num_observations_by_batch,
            clock_hz_by_batch=clock_hz_by_batch,
            stage_alpha=0.05,
            stationarity=latency.LatencyStationarityResult(
                latency.LatencyStationarityStatus.DISABLED, 0
            ),
            discount=discount,
        )
    with pytest.raises(ValueError, match=message):
        compute_latencies(
            elapsed_ticks,
            timer_info=device.timer_info,
            chain_length=64,
            num_observations_by_batch=num_observations_by_batch,
            clock_hz_by_batch=clock_hz_by_batch,
            discount=discount,
        )


@pytest.mark.parametrize("read_only", [False, True])
def test_latency_measurement_keeps_immutable_tick_snapshot(read_only) -> None:
    original = np.array([100, 200], dtype=np.uint64)
    source = original.view()
    if read_only:
        source.setflags(write=False)
    measurement = latency.LatencyMeasurement(
        domain="core",
        device_info=_device_info(),
        calibration=latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=2,
            timer_quantum_ns=32.0,
        ),
        elapsed_ticks=source,
        num_observations_by_batch=(2,),
        clock_hz_by_batch=(None,),
        stage_alpha=0.05,
        stationarity=latency.LatencyStationarityResult(
            latency.LatencyStationarityStatus.DISABLED, 0
        ),
    )
    original[0] = 0
    np.testing.assert_array_equal(measurement.elapsed_ticks, [100, 200])
    with pytest.raises(ValueError, match="WRITEABLE"):
        measurement.elapsed_ticks.setflags(write=True)

    with pytest.raises(ValueError, match="dtype uint64"):
        replace(measurement, elapsed_ticks=np.array([-10, 200], dtype=np.int64))


def test_compute_latencies_rejects_zero_chain_length() -> None:
    with pytest.raises(ValueError, match="chain length must be positive"):
        compute_latencies(
            np.array([100, 100], dtype=np.uint64),
            timer_info=_device_info().timer_info,
            chain_length=0,
            num_observations_by_batch=(2,),
            clock_hz_by_batch=(None,),
        )


def test_compute_latencies_defaults_to_raw_latencies() -> None:
    observations = compute_latencies(
        np.array([640, 768], dtype=np.uint64),
        timer_info=_device_info().timer_info,
        chain_length=64,
        num_observations_by_batch=(2,),
        clock_hz_by_batch=(None,),
    )

    np.testing.assert_array_equal(observations.latencies, [10.0, 12.0])
    assert observations.mean_dependency_cost_discount is None


# ===----------------------------------------------------------------------=== #
# Workload calibration
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("num_passes", 0),
        ("batch_size", 0),
        ("timer_quantum_ns", 0.0),
        ("timer_quantum_ns", -1.0),
        ("timer_quantum_ns", nan),
        ("timer_quantum_ns", inf),
        ("chain_step_ns", 0.0),
        ("chain_step_ns", -1.0),
        ("chain_step_ns", nan),
        ("chain_step_ns", inf),
        ("fixed_cost_ns", -1.0),
        ("fixed_cost_ns", nan),
        ("fixed_cost_ns", inf),
    ],
)
def test_latency_calibration_rejects_invalid_values(
    field_name: str, value: float
) -> None:
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=64,
        batch_size=8,
        timer_quantum_ns=32.0,
    )
    with pytest.raises(ValueError, match=field_name):
        replace(calibration, **{field_name: value})


def test_latency_calibration_accepts_zero_fixed_cost() -> None:
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=64,
        batch_size=8,
        timer_quantum_ns=32.0,
        fixed_cost_ns=0.0,
    )

    assert calibration.fixed_cost_ns == 0.0


def test_calibrate_workload_skips_probes_in_fixed_mode() -> None:
    stream = _FakeStream(lambda *_: (np.zeros(1, dtype=np.uint64), 2e9))
    metric = _metric_config(
        batch=LatencyBatchConfig(
            min_size=16, max_size=16, min_duration_ms=2.0, max_duration_ms=10.0
        ),
        chain=LatencyChainConfig(
            unroll_factors=[4],
            num_passes=2,
            min_length=512,
            max_length=512,
            min_pass_duration_us=32.0,
            max_pass_duration_us=200.0,
            max_fixed_cost_ratio=0.002,
            max_quantization_error=0.001,
            discount_dependency_cost=True,
        ),
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels((4,)),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=metric,
    )
    calibration_batch = _input_generator().batch(8)

    calibration = benchmark.calibrate_workload(
        calibration_batch, timer_quantum_ns=32.0, deadline=monotonic() + 60.0
    )

    assert stream.launches == []
    assert calibration.unroll_factor == 4
    assert calibration.num_passes == 2
    assert calibration.chain_length == 512
    assert calibration.batch_size == 16


def test_calibrate_batch_only_leaves_chain_step_unset() -> None:
    def on_launch(_name, _num_passes, chain_length, batch_size, _inputs, _profile):
        return np.full(batch_size, 10 * chain_length, dtype=np.uint64), 2e9

    metric = _metric_config()
    metric.chain = replace(
        metric.chain, unroll_factors=[4], min_length=64, max_length=64
    )
    metric.warmup = replace(metric.warmup, initial_launches=0)
    benchmark = latency.LatencyBenchmark(
        _make_kernels((4,)),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=metric,
    )

    calibration = benchmark.calibrate_workload(
        _input_generator().batch(8), timer_quantum_ns=32.0, deadline=monotonic() + 60.0
    )

    assert calibration.chain_step_ns is None
    assert calibration.fixed_cost_ns is None
    assert metric.batch.min_size <= calibration.batch_size <= metric.batch.max_size


def test_calibrate_batch_only_rejects_zero_duration() -> None:
    def on_launch(_name, _num_passes, _chain_length, batch_size, _inputs, _profile):
        return np.zeros(batch_size, dtype=np.uint64), 2e9

    metric = _metric_config()
    metric.chain = replace(
        metric.chain, unroll_factors=[4], min_length=64, max_length=64
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels((4,)),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=metric,
    )

    with pytest.raises(
        RuntimeError,
        match=r"'core'.*median pass time of 0 ns with 64 calls.*multiple of 4",
    ):
        benchmark.calibrate_workload(
            _input_generator().batch(8),
            timer_quantum_ns=32.0,
            deadline=monotonic() + 60.0,
        )


@pytest.mark.parametrize(
    ("cycles_by_unroll", "expected_unroll"),
    [
        # 4 and 8 are within 0.5% tie tolerance -> prefer 4 to avoid I-cache bloat.
        ({1: 24.0, 2: 21.0, 4: 20.05, 8: 20.00}, 4),
        # 8 beats 4 by > 0.5% -> select 8.
        ({1: 24.0, 2: 21.5, 4: 20.5, 8: 20.0}, 8),
        # 2 is clearly fastest (e.g. large body spilling I-cache at 4 and 8).
        ({1: 55.0, 2: 50.0, 4: 60.0, 8: 75.0}, 2),
        # U=1 has a zero slope and must be ignored.
        ({1: 0.0, 2: 21.5, 4: 20.5, 8: 20.0}, 8),
    ],
)
def test_calibrate_workload_selects_unroll_chain_and_batch_size(
    cycles_by_unroll: dict[int, float], expected_unroll: int
) -> None:
    clock_hz = 2_000_000_000.0

    def on_launch(name, _num_passes, chain_length, batch_size, _inputs, _profile):
        unroll = int(name.removeprefix("expfLatency"))
        chain_step_ns = cycles_by_unroll[unroll] * (1e9 / clock_hz)
        fixed_cost_ns = 15.0
        ticks = np.full(
            batch_size,
            round(fixed_cost_ns + chain_step_ns * chain_length),
            dtype=np.uint64,
        )
        return ticks, clock_hz

    stream = _FakeStream(on_launch)
    metric = _metric_config(
        collection=CollectionConfig(
            min_observations=2048,
            max_observations=32768,
            confidence_level=0.95,
            max_relative_error=0.015,
        )
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=metric,
    )
    calibration_batch = _input_generator().batch(16)

    calibration = benchmark.calibrate_workload(
        calibration_batch, timer_quantum_ns=32.0, deadline=monotonic() + 60.0
    )

    assert calibration.unroll_factor == expected_unroll
    assert (
        metric.chain.min_length <= calibration.chain_length <= metric.chain.max_length
    )
    assert calibration.chain_length & (calibration.chain_length - 1) == 0
    assert metric.batch.min_size <= calibration.batch_size <= metric.batch.max_size
    assert calibration.batch_size & (calibration.batch_size - 1) == 0
    assert metric.collection.min_observations % calibration.batch_size == 0
    assert calibration.chain_step_ns == pytest.approx(
        cycles_by_unroll[expected_unroll] * (1e9 / clock_hz), rel=1e-2
    )
    assert calibration.fixed_cost_ns == pytest.approx(15.0, abs=1.0)


def test_calibrate_workload_rejects_all_invalid_unroll_probes() -> None:
    def on_launch(_name, _num_passes, _chain_length, batch_size, _inputs, _profile):
        return np.full(batch_size, 100, dtype=np.uint64), 2e9

    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=_metric_config(),
    )

    with pytest.raises(
        RuntimeError,
        match=r"'core'.*mean cycles per call.*\[1, 2, 4, 8\].*64 and 2048 calls",
    ):
        benchmark.calibrate_workload(
            _input_generator().batch(8),
            timer_quantum_ns=32.0,
            deadline=monotonic() + 60.0,
        )


def test_calibrate_workload_ignores_single_preempted_probe_tuple() -> None:
    clock_hz = 2_000_000_000.0

    def on_launch(name, _num_passes, chain_length, batch_size, _inputs, _profile):
        unroll = int(name.removeprefix("expfLatency"))
        chain_step_ns = {1: 70.5, 2: 67.3, 4: 67.2, 8: 66.0}[unroll]
        ticks = np.full(
            batch_size, round(chain_step_ns * chain_length), dtype=np.uint64
        )
        # Simulate a single OS preemption spike on U=8 during the long probe.
        if unroll == 8 and chain_length > 64:
            ticks[-1] += 130_000
        return ticks, clock_hz

    stream = _FakeStream(on_launch)
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=_metric_config(),
    )

    calibration = benchmark.calibrate_workload(
        _input_generator().batch(32), timer_quantum_ns=32.0, deadline=monotonic() + 60.0
    )

    assert calibration.unroll_factor == 8


@pytest.mark.parametrize(("missing_clock", "winner"), [(False, 1), (True, 4)])
def test_calibrate_workload_ranks_all_factors_in_the_same_unit(
    missing_clock: bool, winner: int
) -> None:
    def on_launch(name, _num_passes, chain_length, batch_size, _inputs, _profile):
        unroll = int(name.removeprefix("expfLatency"))
        short = chain_length == 64
        # U=1 is slower in ns and faster in cycles, even with different clocks
        # in the two probes. Its missing clock must switch every score to ns.
        if unroll == 1:
            step_ns = 15
            clock_hz = (None if missing_clock else 1.7e9) if short else 1.6e9
        else:
            step_ns = 10
            clock_hz = 3.1e9 if short else 3.2e9
        return np.full(batch_size, step_ns * chain_length, dtype=np.uint64), clock_hz

    metric = _metric_config(
        chain=replace(_metric_config().chain, unroll_factors=[1, 4]),
        throttle=ThrottleConfig(min_clock_ratio=0.0, initial_delay_s=0.0),
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels((1, 4)),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=metric,
    )

    calibration = benchmark.calibrate_workload(
        _input_generator().batch(8), timer_quantum_ns=32.0, deadline=monotonic() + 60.0
    )

    assert calibration.unroll_factor == winner


def test_calibration_pairs_timings_for_each_input_tuple() -> None:
    source = np.array([5, 1, 7, 3], dtype=np.float32)
    observed_inputs = []

    def on_launch(_name, _passes, length, _size, arguments, _profile):
        (values,) = arguments
        observed_inputs.append(values.copy())
        ticks = 1000 * values + length * 2 * (1 + values)
        return ticks.astype(np.uint64), 2e9

    metric = _metric_config()
    metric.chain.unroll_factors = [4]
    metric.warmup.initial_launches = 0
    benchmark = latency.LatencyBenchmark(
        _make_kernels((4,)),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=metric,
    )
    calibration = benchmark.calibrate_workload(
        inputs.InputBatch("core", {"x": source}),
        timer_quantum_ns=32.0,
        deadline=monotonic() + 60.0,
    )

    np.testing.assert_array_equal(observed_inputs, [source, source])
    assert calibration.chain_step_ns == pytest.approx(10.0)
    assert calibration.fixed_cost_ns == pytest.approx(6400.0)


def test_calibrate_workload_aligns_short_probes_for_all_factors() -> None:
    def on_launch(_name, _num_passes, chain_length, batch_size, _inputs, _profile):
        return np.full(batch_size, 10 * chain_length, dtype=np.uint64), 2e9

    stream = _FakeStream(on_launch)
    metric = _metric_config()
    metric.chain = replace(
        metric.chain, unroll_factors=[8, 4], min_length=17, max_length=24
    )
    metric.warmup = replace(metric.warmup, initial_launches=0)
    benchmark = latency.LatencyBenchmark(
        _make_kernels((8, 4)),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=metric,
    )

    calibration = benchmark.calibrate_workload(
        _input_generator().batch(8), timer_quantum_ns=32.0, deadline=monotonic() + 60.0
    )

    assert [(name, length) for name, _, length, _ in stream.launches] == [
        ("expfLatency4", 8),
        ("expfLatency8", 8),
        ("expfLatency4", 24),
        ("expfLatency8", 24),
    ]
    assert calibration.chain_length == 24


@pytest.mark.parametrize(
    ("factors", "min_length", "max_length", "warmup", "short", "long", "final"),
    [
        ((1, 3, 8), 49, 56, 56, 24, 48, 54),
        ((128,), 128, 256, 128, 128, 256, 256),
        ((3, 5, 7), 106, 210, 66, 105, 210, 210),
    ],
)
def test_calibrate_workload_aligns_to_configured_factors(
    monkeypatch, factors, min_length, max_length, warmup, short, long, final
) -> None:
    monkeypatch.setattr(KernelKind, "unroll_factors", property(lambda _: factors))
    winner = 3 if factors == (1, 3, 8) else factors[0]

    def on_launch(name, _num_passes, length, batch_size, _inputs, _profile):
        unroll = int(name.removeprefix("expfLatency"))
        step = 10 if unroll == winner else 20
        return np.full(batch_size, step * length, dtype=np.uint64), 2e9

    stream = _FakeStream(on_launch)
    metric = _metric_config()
    metric.chain = replace(
        metric.chain,
        unroll_factors=list(factors),
        min_length=min_length,
        max_length=max_length,
    )
    metric.warmup = replace(metric.warmup, initial_launches=1)
    benchmark = latency.LatencyBenchmark(
        _make_kernels(factors),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=metric,
    )
    calibration = benchmark.calibrate_workload(
        _input_generator().batch(8), timer_quantum_ns=32.0, deadline=monotonic() + 60.0
    )

    assert [length for _, _, length, _ in stream.launches] == [
        warmup,
        *[short] * len(factors),
        *[long] * len(factors),
    ]
    assert calibration.unroll_factor == winner
    assert calibration.chain_length == final


def test_validate_latency_config_requires_two_mmc_aligned_probes(monkeypatch) -> None:
    monkeypatch.setattr(KernelKind, "unroll_factors", property(lambda _: (3, 5, 7)))
    metric = _metric_config()
    metric.chain = replace(metric.chain, unroll_factors=[3, 5, 7], max_length=209)
    with pytest.raises(
        ValueError,
        match=r"max_length is 209.*\[3, 5, 7\].*at least 210 calls.*divisible",
    ):
        latency.validate_latency_config(metric)


@pytest.mark.parametrize(
    ("min_length", "max_length", "message"),
    [
        (1, 7, r"max_length is 7.*\[8\].*at least 16 calls"),
        (7, 7, r"range \[7, 7\].*Set both min_length and max_length to 8"),
        (17, 23, r"range \[17, 23\].*Lower min_length to 16 or raise max_length to 24"),
    ],
)
def test_validate_latency_config_explains_unusable_chain_length_ranges(
    min_length: int, max_length: int, message: str
) -> None:
    metric = _metric_config()
    metric.chain = replace(
        metric.chain, unroll_factors=[8], min_length=min_length, max_length=max_length
    )
    with pytest.raises(ValueError, match=message):
        latency.validate_latency_config(metric)


@pytest.mark.parametrize(
    ("short_ns", "max_pass_us", "expected"),
    [(0, 2.0, 2048), (640, 2.0, 200), (640, 0.65, 72)],
)
def test_select_second_probe_length(short_ns, max_pass_us, expected) -> None:
    chain = replace(_metric_config().chain, max_pass_duration_us=max_pass_us)
    assert (
        _calibration._select_long_chain_length_for_probes(
            [np.full(8, short_ns, dtype=np.float64)],
            chain=chain,
            short_chain_length=64,
            alignment=8,
            max_chain_length=4096,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("min_length", "quantum", "fixed_cost", "expected"),
    [
        (128, 440, 0, 176),
        (128, 600, 0, 200),
        (160, 1, 0, 160),
        (160, 1, 2000, 160),
        (160, 1, 2500, 160),
    ],
)
def test_select_chain_length_respects_projected_cap(
    min_length, quantum, fixed_cost, expected
) -> None:
    assert (
        _calibration._select_chain_length(
            unroll_factor=8,
            chain_step_low_ns=10,
            chain_step_high_ns=10,
            fixed_cost_high_ns=fixed_cost,
            timer_quantum_ns=quantum,
            min_length=min_length,
            max_length=512,
            min_pass_duration_us=1,
            max_pass_duration_us=2,
            max_fixed_cost_ratio=0.1,
            max_quantization_error=0.25,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("window", "max_size", "expected"),
    [
        ((2.9, 3.1), 8, 3),
        ((3.1, 3.4), 8, 3),
        ((2.1, 4.1), 8, 4),
        ((1.0, 1e12), 10**12, 2**20),
        pytest.param((2.0**520, 2.0**522), 2**523, 2**521, id="large-powers"),
        pytest.param(
            (25.0 * 2**516, 25.0 * 2**516),
            2**521,
            25 * 2**516,
            id="large-integers",
        ),
    ],
)
def test_select_batch_size_with_integer_and_power_of_two_candidates(
    window, max_size, expected
) -> None:
    metric = _metric_config()
    metric.batch = replace(
        metric.batch,
        max_size=max_size,
        min_duration_ms=window[0],
        max_duration_ms=window[1],
    )
    metric.collection = replace(metric.collection, min_observations=max_size)
    assert _calibration._select_batch_size(1e6, config=metric) == expected


@pytest.mark.parametrize("factors", [(1,), (1, 2)])
def test_calibrate_workload_includes_paired_fixed_cost_in_batch_size(factors) -> None:
    def on_launch(_name, _num_passes, length, batch_size, _inputs, _profile):
        ticks = np.array([10, 5, 14], dtype=np.uint64) * length + [0, 680, 104]
        return ticks.astype(np.uint64)[:batch_size], 2e9

    metric = _metric_config()
    metric.chain = replace(
        metric.chain,
        unroll_factors=list(factors),
        num_passes=2,
        min_length=64,
        max_length=64,
    )
    metric.batch = replace(metric.batch, min_duration_ms=0.0059, max_duration_ms=0.0061)
    benchmark = latency.LatencyBenchmark(
        _make_kernels(factors),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=metric,
    )
    calibration = benchmark.calibrate_workload(
        _input_generator().batch(3), timer_quantum_ns=32.0, deadline=monotonic() + 60.0
    )
    assert calibration.batch_size == 3


@pytest.mark.parametrize(
    ("max_pass_duration_us", "expected_long_length"),
    [(25.0, 512), (50.0, 2048)],
)
def test_calibrate_workload_probe_long_length_is_order_independent(
    max_pass_duration_us: float, expected_long_length: int
) -> None:
    def on_launch(name, _num_passes, chain_length, batch_size, _inputs, _profile):
        unroll = int(name.removeprefix("expfLatency"))
        # U=4 projects 40.96 us at 2048 calls, while U=1 projects 10.24 us.
        ns_per_call = 5.0 if unroll == 1 else 20.0
        return np.full(
            batch_size, round(ns_per_call * chain_length), dtype=np.uint64
        ), 2e9

    runs = []
    for factors in ([1, 4], [4, 1]):
        stream = _FakeStream(on_launch)
        metric = _metric_config()
        metric.chain = replace(
            metric.chain,
            unroll_factors=factors,
            min_pass_duration_us=10.0,
            max_pass_duration_us=max_pass_duration_us,
        )
        metric.warmup = replace(metric.warmup, initial_launches=1)
        benchmark = latency.LatencyBenchmark(
            _make_kernels((1, 4)),  # type: ignore[arg-type]
            stream=stream,
            device_info=stream.device_info,
            config=metric,
        )
        benchmark.calibrate_workload(
            _input_generator().batch(8),
            timer_quantum_ns=32.0,
            deadline=monotonic() + 60.0,
        )
        runs.append([(name, length) for name, _, length, _ in stream.launches])

    assert runs[0] == runs[1]
    assert runs[0] == [
        ("expfLatency1", 64),
        ("expfLatency1", 64),
        ("expfLatency4", 64),
        ("expfLatency1", expected_long_length),
        ("expfLatency4", expected_long_length),
    ]


@pytest.mark.parametrize(
    ("batch_size", "num_invalid_slopes", "expected_step"),
    [(1, 0, 1.0), (10, 1, None), (11, 1, 6.0), (32, 3, 16.5), (32, 4, None)],
)
def test_calibrate_workload_preserves_slope_ranks(
    batch_size: int, num_invalid_slopes: int, expected_step: float | None
) -> None:
    def on_launch(_name, _num_passes, chain_length, launch_size, _inputs, _profile):
        ticks = np.arange(1, launch_size + 1, dtype=np.uint64) * chain_length
        if chain_length > 64:
            ticks[:num_invalid_slopes] = 64
        return ticks, 2e9

    metric = _metric_config()
    metric.chain = replace(metric.chain, unroll_factors=[4])
    metric.warmup = replace(metric.warmup, initial_launches=0)
    benchmark = latency.LatencyBenchmark(
        _make_kernels((4,)),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=metric,
    )
    calibration_batch = _input_generator().batch(batch_size)
    deadline = monotonic() + 60.0
    if expected_step is None:
        with pytest.raises(
            RuntimeError,
            match=rf"{num_invalid_slopes} of {batch_size} inputs.*"
            rf"At most {(batch_size - 1) // 10} invalid estimates",
        ):
            benchmark.calibrate_workload(
                calibration_batch, timer_quantum_ns=32.0, deadline=deadline
            )
    else:
        calibration = benchmark.calibrate_workload(
            calibration_batch, timer_quantum_ns=32.0, deadline=deadline
        )
        assert calibration.chain_step_ns == pytest.approx(expected_step)


def test_calibrate_workload_rejects_empty_batch_before_launch() -> None:
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=_metric_config(),
    )
    with pytest.raises(ValueError, match="latency inputs must be nonempty"):
        benchmark.calibrate_workload(
            inputs.InputBatch("core", {"x": np.empty(0, dtype=np.float32)}),
            timer_quantum_ns=32.0,
            deadline=monotonic() + 60.0,
        )
    assert not stream.created_buffers


# ===----------------------------------------------------------------------=== #
# Kernel execution
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize("warmup", [False, True])
def test_runner_validates_chain_parameters_before_allocating(warmup: bool) -> None:
    stream = _FakeStream(lambda *_: (np.array([100], dtype=np.uint64), 2e9))
    spec = _latency_spec()
    runner = latency._runner.KernelRunner(
        spec, stream=stream, device_info=stream.device_info
    )  # type: ignore[arg-type]
    kernel = _make_kernel("expfLatency4", spec)
    batch = _input_generator().batch(1)
    limit = int(np.iinfo(np.uint32).max)
    deadline = monotonic() + 60.0

    def launch(num_passes, chain_length):
        if warmup:
            runner.warmup(
                kernel,
                batch,
                num_passes=num_passes,
                chain_length=chain_length,
                launches=1,
                deadline=deadline,
            )
        else:
            runner.measure_batch(
                kernel,
                batch,
                num_passes=num_passes,
                chain_length=chain_length,
                deadline=deadline,
            )

    for name, values in [
        ("num_passes", (limit + 1, 1)),
        ("chain_length", (1, limit + 1)),
        ("num_passes", (True, 1)),
        ("chain_length", (1, 4.0)),
        ("num_passes", (0, 1)),
        ("chain_length", (1, 0)),
    ]:
        with pytest.raises(ValueError, match=name):
            launch(*values)

    assert stream.created_buffers == []
    assert stream.launches == []
    launch(limit, limit)
    assert stream.launches == [("expfLatency4", limit, limit, 1)]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("field", ["num_passes", "max_length"])
def test_benchmark_checks_abi_limits_for_configured_contrasts(field, enabled) -> None:
    metric = _metric_config()
    metric.stationarity_check.enabled = enabled
    limit = int(np.iinfo(np.uint32).max)
    maximum = (
        (limit - int(enabled)) if field == "num_passes" else limit // (1 + enabled)
    )
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    setattr(metric.chain, field, maximum)
    latency.LatencyBenchmark(
        _make_kernels(), stream=stream, device_info=stream.device_info, config=metric
    )  # type: ignore[arg-type]

    setattr(metric.chain, field, maximum + 1)
    message = rf"metric\.chain\.{field} is {maximum + 1} and must be at most {maximum}"
    if enabled:
        action = (
            "adds one pass" if field == "num_passes" else "doubles the chain length"
        )
        message += f" because the stationarity check {action}"
    with pytest.raises(ValueError, match=f"^{message}$"):
        latency.LatencyBenchmark(
            _make_kernels(),
            stream=stream,
            device_info=stream.device_info,
            config=metric,
        )  # type: ignore[arg-type]
    assert not stream.created_buffers


@pytest.mark.parametrize(
    ("constant", "value", "match"),
    [
        ("_SHORT_LENGTH", 2**32, "chain_length"),
        ("_LENGTHS", (8192, 32768, 2**32), "chain_length"),
        ("_NUM_PASSES", 2**32, "num_passes"),
    ],
)
def test_instrumental_calibration_checks_abi_before_probing(
    monkeypatch, constant, value, match
):
    monkeypatch.setattr(latency._dependency_cost, constant, value)
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match=match):
        latency.estimate_dependency_cost(
            stream=stream,
            device_info=stream.device_info,
            control_unroll16=_make_kernel("idfLatency16"),  # type: ignore[arg-type]
            control_unroll64=_make_kernel("idfLatency64"),  # type: ignore[arg-type]
        )
    assert not stream.created_buffers


def test_measure_batch_reuses_buffers_and_retries_throttled_launches(
    monkeypatch,
) -> None:
    sleep_mock = Mock()
    monkeypatch.setattr(latency._runner, "sleep", sleep_mock)

    clocks = iter([1_000_000_000.0, None, 2_000_000_000.0, 2_000_000_000.0])

    def on_launch(_name, _num_passes, chain_length, batch_size, _inputs, _profile):
        ticks = np.full(batch_size, chain_length * 10, dtype=np.uint64)
        return ticks, next(clocks)

    stream = _FakeStream(on_launch)
    spec = _latency_spec()
    kernel = _make_kernel("expfLatency4", spec)
    runner = latency._runner.KernelRunner(
        spec,
        stream=stream,
        device_info=stream.device_info,
        throttle=ThrottlePolicy(min_clock_ratio=0.75, initial_delay_s=0.01),
    )
    generator = _input_generator()

    ticks_large, clock_large = runner.measure_batch(
        kernel,  # type: ignore[arg-type]
        generator.batch(16),
        num_passes=2,
        chain_length=64,
        deadline=monotonic() + 60.0,
        require_clock=True,
    )
    created_after_first = len(stream.created_buffers)

    ticks_small, clock_small = runner.measure_batch(
        kernel,  # type: ignore[arg-type]
        generator.batch(8),
        num_passes=2,
        chain_length=64,
        deadline=monotonic() + 60.0,
        require_clock=True,
    )

    assert ticks_large.shape == (16,)
    assert ticks_small.shape == (8,)
    assert clock_large == 2_000_000_000.0
    assert clock_small == 2_000_000_000.0
    assert sleep_mock.call_count == 2
    assert len(stream.created_buffers) == created_after_first


def test_warmup_checks_deadline_only_when_launching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(latency._runner, "monotonic", lambda: 10.0)
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=_metric_config(),
    )
    batch = _input_generator().batch(4)

    benchmark.warmup(
        batch, unroll_factor=4, num_passes=2, chain_length=64, launches=0, deadline=inf
    )
    with pytest.raises(
        TimeoutError, match=r"domain 'core' timed out \(during warmup\)"
    ):
        benchmark.warmup(
            batch,
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            launches=1,
            deadline=10.0,
        )
    for invalid_deadline in (inf, nan):
        with pytest.raises(
            ValueError, match=rf"deadline for domain 'core'.*got {invalid_deadline}"
        ):
            benchmark.warmup(
                batch,
                unroll_factor=4,
                num_passes=2,
                chain_length=64,
                launches=1,
                deadline=invalid_deadline,
            )


# ===----------------------------------------------------------------------=== #
# Instrumental dependency cost
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("lengths", ()),
        ("lengths", (8192, 0)),
        ("lengths", (-1, 8192)),
        ("timer_quantum_ns", 0.0),
        ("timer_quantum_ns", -1.0),
        ("timer_quantum_ns", nan),
        ("timer_quantum_ns", inf),
        ("cycles_per_call", 0.0),
        ("cycles_per_call", -1.0),
        ("cycles_per_call", nan),
        ("cycles_per_call", inf),
        ("failure_reason", "calibration inconclusive"),
    ],
)
def test_dependency_cost_estimate_rejects_invalid_values(field_name, value) -> None:
    estimate = latency.DependencyCostEstimate((8192, 32768), 32.0, cycles_per_call=4.0)

    with pytest.raises(ValueError, match=field_name):
        replace(estimate, **{field_name: value})


@pytest.mark.parametrize("dtype", ["invalid", "int32"])
def test_dependency_cost_estimate_rejects_invalid_control_dtype(dtype: str) -> None:
    with pytest.raises(ValueError, match=rf"latency control dtype '{dtype}'"):
        latency.DependencyCostEstimate((8192,), 32.0, control_dtype=dtype)


def test_dependency_cost_estimate_allows_partial_inconclusive_estimate() -> None:
    estimate = latency.DependencyCostEstimate(
        lengths=(8192, 32768),
        timer_quantum_ns=32.0,
        cycles_per_call_u16=4.0,
        failure_reason="growth indistinguishable from noise",
    )

    assert estimate.cycles_per_call is None
    assert estimate.cycles_per_call_u16 == 4.0
    assert estimate.cycles_per_call_u64 is None
    assert estimate.failure_reason == "growth indistinguishable from noise"


@pytest.mark.parametrize(
    ("symbol16", "symbol64", "bad_unroll"),
    [
        (None, "idfLatency64", 16),
        ("idfLatency16", None, 64),
        ("idfLatency64", "idfLatency16", 16),
        ("idfLatency16", "idfLatency16", 64),
        ("expfLatency16", "idfLatency64", 16),
        ("idLatency16", "idfLatency64", 16),
    ],
)
def test_estimate_dependency_cost_rejects_mismatched_control_symbols(
    symbol16, symbol64, bad_unroll
):
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    control16 = _make_kernel("idfLatency16")
    control64 = _make_kernel("idfLatency64")
    control16.symbol = symbol16
    control64.symbol = symbol64
    with pytest.raises(
        ValueError,
        match=rf"control_unroll{bad_unroll} must have symbol 'idfLatency{bad_unroll}'",
    ):
        latency.estimate_dependency_cost(
            stream=stream,
            device_info=stream.device_info,
            control_unroll16=control16,
            control_unroll64=control64,
        )
    assert stream.created_buffers == []


@pytest.mark.parametrize(
    ("input_type", "dtype", "identity"),
    [
        ("_Float16", "float16", "idf16"),
        ("float", "float32", "idf"),
        ("double", "float64", "id"),
    ],
)
def test_estimate_dependency_cost_cancels_loop_bubble_and_extracts_timer_quantum(
    input_type: str, dtype: str, identity: str
) -> None:
    clock_hz = 2_000_000_000.0
    quantum_ticks = 32

    def on_launch(name, _num_passes, chain_length, batch_size, _inputs, _profile):
        # True dependency cost = 4.0 cycles/call; loop bubble = 8.0 cycles/iteration:
        # U=16 -> 4.5 cycles/call, U=64 -> 4.125 cycles/call.
        cycles_per_call = 4.5 if name.endswith("16") else 4.125
        fixed_cost_cycles = 64.0
        raw_ns = (fixed_cost_cycles + cycles_per_call * chain_length) * (1e9 / clock_hz)
        quantized = int(round(raw_ns / quantum_ticks)) * quantum_ticks
        ticks = np.full(batch_size, quantized, dtype=np.uint64)
        if chain_length == 16 and batch_size > 1:
            ticks[1] += quantum_ticks
        return ticks, clock_hz

    stream = _FakeStream(on_launch)
    spec = _latency_spec(input_type)
    estimate = latency.estimate_dependency_cost(
        stream=stream,
        device_info=stream.device_info,
        control_unroll16=_make_kernel(f"{identity}Latency16", spec),  # type: ignore[arg-type]
        control_unroll64=_make_kernel(f"{identity}Latency64", spec),  # type: ignore[arg-type]
        warmup_launches=2,
        throttle_config=ThrottleConfig(min_clock_ratio=0.75, initial_delay_s=0.0),
    )

    assert estimate.failure_reason is None
    assert estimate.timer_quantum_ns == pytest.approx(32.0)
    assert estimate.cycles_per_call_u16 == pytest.approx(4.5, rel=1e-3)
    assert estimate.cycles_per_call_u64 == pytest.approx(4.125, rel=1e-3)
    assert estimate.cycles_per_call == pytest.approx(4.0, rel=1e-3)

    assert estimate.device_info == stream.device_info
    assert estimate.control_dtype == dtype

    warmup, second_warmup, short, *long_probes = stream.launches
    assert warmup == second_warmup == (f"{identity}Latency16", 2, 16, 1)
    assert short == (f"{identity}Latency16", 2, 16, 5)
    lengths = estimate.lengths
    assert len(lengths) >= 3
    assert lengths == tuple(sorted(set(lengths)))
    assert all(length > 0 and length % 64 == 0 for length in lengths)
    assert long_probes == [
        (f"{identity}Latency{unroll}", 2, length, 5)
        for unroll in (16, 64)
        for length in lengths
    ]


@pytest.mark.parametrize(
    ("invalid_unroll", "ticks_for_length", "expected_reason"),
    [
        (16, lambda _length: 1000, "U=16 timing increase too small to resolve"),
        (
            64,
            lambda length: 1000 + (length if length < 100000 else 3 * length),
            "U=64 cycles/call varied across chain lengths",
        ),
    ],
)
def test_estimate_dependency_cost_reports_inconclusive_on_invalid_growth(
    invalid_unroll: int, ticks_for_length, expected_reason: str
) -> None:
    clock_hz = 2_000_000_000.0

    def on_launch(name, _num_passes, chain_length, batch_size, _inputs, _profile):
        value = (
            ticks_for_length(chain_length)
            if name == f"idfLatency{invalid_unroll}"
            else 1000 + chain_length
        )
        ticks = np.full(batch_size, value, dtype=np.uint64)
        return ticks, clock_hz

    stream = _FakeStream(on_launch)
    estimate = latency.estimate_dependency_cost(
        stream=stream,
        device_info=stream.device_info,
        control_unroll16=_make_kernel("idfLatency16"),  # type: ignore[arg-type]
        control_unroll64=_make_kernel("idfLatency64"),  # type: ignore[arg-type]
        warmup_launches=0,
    )

    assert estimate.cycles_per_call is None
    assert estimate.failure_reason == expected_reason


@pytest.mark.parametrize(
    ("completed_ticks", "quantum"),
    [
        ((), 1),
        ((96, 64), 32),
        ((96, 128, 160, 224), 32),
        ((96, 128, 160, 224, 80), 16),
    ],
    ids=["no-reads", "partial-first", "complete-first", "partial-second"],
)
def test_instrumental_timeout_keeps_each_completed_probe(
    completed_ticks: tuple[int, ...], quantum: int
) -> None:
    observations = iter(completed_ticks)

    def on_launch(_name, _num_passes, _chain_length, batch_size, _inputs, _profile):
        ticks = next(observations, None)
        if ticks is None:
            raise TimeoutError("control measurement timed out")
        return np.full(batch_size, ticks, dtype=np.uint64), 2e9

    stream = _FakeStream(on_launch)
    estimate = latency.estimate_dependency_cost(
        stream=stream,
        device_info=stream.device_info,
        control_unroll16=_make_kernel("idfLatency16"),  # type: ignore[arg-type]
        control_unroll64=_make_kernel("idfLatency64"),  # type: ignore[arg-type]
        warmup_launches=0,
    )

    assert estimate.cycles_per_call is None
    assert estimate.failure_reason == "control measurement timed out"
    assert estimate.timer_quantum_ns == pytest.approx(quantum)
    assert estimate.device_info == stream.device_info
    assert estimate.control_dtype == "float32"


@pytest.mark.parametrize(
    ("ticks", "quantum"), [([64, 96], 32), ([64, 128], 64), ([64, 96, 65], 1)]
)
def test_timer_quantum_estimate_depends_on_the_sampled_grid(
    ticks: list[int], quantum: int
) -> None:
    assert latency._dependency_cost._estimate_timer_quantum_ns(
        elapsed_ticks_by_launch=[np.array(ticks, dtype=np.uint64)],
        timer_hz=1_000_000_000,
    ) == pytest.approx(quantum)


# ===----------------------------------------------------------------------=== #
# Stationarity
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize(
    ("status", "num_rounds", "has_contrasts", "reason", "message"),
    [
        ("inconclusive", -1, False, "invalid mean", "num_rounds must be nonnegative"),
        ("disabled", 1, False, None, "disabled stationarity requires zero rounds"),
        ("disabled", 0, True, None, "disabled stationarity requires zero rounds"),
        (
            "disabled",
            0,
            False,
            "invalid mean",
            "disabled stationarity requires zero rounds",
        ),
        ("stationary", 0, True, None, "contrasts require completed rounds"),
        ("stationary", 16, False, None, "decision requires contrasts"),
        ("drift_detected", 16, True, "invalid mean", "no inconclusive reason"),
        ("inconclusive", 0, False, None, "inconclusive stationarity requires a reason"),
        ("inconclusive", 64, True, None, "inconclusive stationarity requires a reason"),
        ("inconclusive", 0, False, " ", "inconclusive stationarity requires a reason"),
        ("inconclusive", 0, True, "invalid mean", "contrasts require completed rounds"),
    ],
)
def test_stationarity_result_rejects_inconsistent_state(
    status: str,
    num_rounds: int,
    has_contrasts: bool,
    reason: str | None,
    message: str,
) -> None:
    bounds = RatioBounds(1.0, 0.99, 1.01)
    contrast = latency.LatencyContrastResult(
        name="2x_chain",
        num_passes=2,
        chain_length=128,
        bounds=bounds,
        drift_bounds=bounds,
    )

    with pytest.raises(ValueError, match=message):
        latency.LatencyStationarityResult(
            status=latency.LatencyStationarityStatus(status),
            num_rounds=num_rounds,
            contrasts=(contrast,) if has_contrasts else (),
            inconclusive_reason=reason,
        )


def test_stationarity_checker_detects_drift_and_uses_latin_square_order() -> None:
    clock_hz = 2_000_000_000.0
    observed_configs: list[tuple[int, int]] = []

    def on_launch(_name, num_passes, chain_length, batch_size, _inputs, _profile):
        observed_configs.append((num_passes, chain_length))
        # Inject 10% drift when chain_length doubles (e.g. unamortized fixed cost).
        chain_step_ns = 10.0 if chain_length == 512 else 11.0
        ticks = np.full(
            batch_size, round(chain_step_ns * chain_length), dtype=np.uint64
        )
        return ticks, clock_hz

    metric = _metric_config(
        chain=LatencyChainConfig(
            unroll_factors=[4],
            num_passes=2,
            min_length=512,
            max_length=512,
            min_pass_duration_us=32.0,
            max_pass_duration_us=200.0,
            max_fixed_cost_ratio=0.002,
            max_quantization_error=0.001,
            discount_dependency_cost=False,
        ),
    )
    stream = _FakeStream(on_launch)
    benchmark = latency.LatencyBenchmark(
        _make_kernels((4,)),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=metric,
    )
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=512,
        batch_size=16,
        timer_quantum_ns=32.0,
    )
    stationarity_checker = benchmark.create_stationarity_checker(
        calibration,
        _input_generator(),
    )
    deadline = monotonic() + 60.0
    while not stationarity_checker.is_finished:
        stationarity_checker.measure_next_round(deadline=deadline)

    assert (
        stationarity_checker.result.status
        is latency.LatencyStationarityStatus.DRIFT_DETECTED
    )
    assert stationarity_checker.result.num_rounds == 16
    # Verify cyclic Latin Square order on the first 3 rounds (3 configs per round).
    assert observed_configs[0:3] == [(2, 512), (2, 1024), (3, 512)]
    assert observed_configs[3:6] == [(2, 1024), (3, 512), (2, 512)]
    assert observed_configs[6:9] == [(3, 512), (2, 512), (2, 1024)]


@pytest.mark.parametrize(
    "log_ratio_mean",
    [
        pytest.param(0.018, id="only-one-equivalent"),
        pytest.param(0.031, id="bonferroni"),
    ],
)
def test_stationarity_continues_when_a_contrast_is_near_the_margin(
    log_ratio_mean: float,
) -> None:
    num_launches = 0
    spread = 0.0045 * sqrt(15)

    def on_launch(_name, _num_passes, chain_length, batch_size, _inputs, _profile):
        nonlocal num_launches
        round_index = num_launches // 3
        num_launches += 1
        log_ratio = log_ratio_mean + (-spread if round_index < 8 else spread)
        ratio = exp(log_ratio) if chain_length == 128 else 1.0
        ticks = round(chain_length * 1_000_000 * ratio)
        return np.full(batch_size, ticks, dtype=np.uint64), 2e9

    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=_metric_config(),
    )
    checker = benchmark.create_stationarity_checker(
        latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=8,
            timer_quantum_ns=32.0,
        ),
        _input_generator(),
    )

    for _ in range(16):
        checker.measure_next_round(deadline=monotonic() + 60.0)
    assert num_launches == 48
    assert not checker.is_finished


def test_disabled_stationarity_does_not_open_input_stream() -> None:
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    metric = _metric_config()
    metric.stationarity_check = replace(metric.stationarity_check, enabled=False)
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=metric,
    )
    generator = Mock(spec=inputs.InputGenerator)
    checker = benchmark.create_stationarity_checker(
        latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=8,
            timer_quantum_ns=32.0,
        ),
        generator,
    )

    checker.measure_next_round(deadline=inf)

    generator.batches.assert_not_called()
    assert checker.is_finished
    assert checker.result.status is latency.LatencyStationarityStatus.DISABLED
    assert checker.result.num_rounds == 0


@pytest.mark.parametrize(("invalid_length", "name"), [(64, "ref"), (128, "2x_chain")])
@pytest.mark.parametrize("num_rounds", [0, 1])
def test_stationarity_rejects_nonpositive_discounted_mean(
    invalid_length: int, name: str, num_rounds: int
) -> None:
    launches = 0

    def on_launch(_name, num_passes, chain_length, batch_size, _inputs, _profile):
        nonlocal launches
        invalid = launches >= 3 * num_rounds and (num_passes, chain_length) == (
            2,
            invalid_length,
        )
        step_ns = 2 if invalid else 10
        launches += 1
        return np.full(batch_size, step_ns * chain_length, dtype=np.uint64), 2e9

    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        dependency_cost=latency.DependencyCostEstimate(
            (8192,), 32.0, cycles_per_call=4.0
        ),
        config=_metric_config(),
    )
    checker = benchmark.create_stationarity_checker(
        latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=8,
            timer_quantum_ns=32.0,
        ),
        _input_generator(),
    )

    deadline = monotonic() + 60.0
    for _ in range(num_rounds):
        checker.measure_next_round(deadline=deadline)
        assert not checker.is_finished
    checker.measure_next_round(deadline=deadline)

    assert checker.is_finished
    assert checker.result.status is latency.LatencyStationarityStatus.INCONCLUSIVE
    assert checker.result.num_rounds == num_rounds
    assert checker.result.contrasts == ()
    assert (
        checker.result.inconclusive_reason is not None
        and name in checker.result.inconclusive_reason
    )


def test_stationarity_reports_inconclusive_at_maximum_rounds() -> None:
    doubled_chain_launches = 0

    def on_launch(_name, _num_passes, chain_length, batch_size, _inputs, _profile):
        nonlocal doubled_chain_launches
        step_ns = 100
        if chain_length == 128:
            # The paired ratios alternate between 1.00 and 1.04, so the
            # interval straddles the upper equivalence limit of 1.02.
            step_ns += 4 * (doubled_chain_launches % 2)
            doubled_chain_launches += 1
        return np.full(batch_size, step_ns * chain_length, dtype=np.uint64), 2e9

    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=_metric_config(),
    )
    checker = benchmark.create_stationarity_checker(
        latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=8,
            timer_quantum_ns=32.0,
        ),
        _input_generator(),
    )
    deadline = monotonic() + 60.0
    while not checker.is_finished:
        checker.measure_next_round(deadline=deadline)

    assert checker.result.status is latency.LatencyStationarityStatus.INCONCLUSIVE
    assert checker.result.num_rounds == 64
    assert [item.name for item in checker.result.contrasts] == [
        "2x_chain",
        "plus_1_pass",
    ]
    assert (
        checker.result.inconclusive_reason
        == "maximum rounds reached without a decision"
    )


# ===----------------------------------------------------------------------=== #
# Latency collection
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize("stage_alpha", [0.0, -0.1, 1.0, 1.1, nan, inf])
def test_latency_measurement_rejects_invalid_stage_alpha(stage_alpha: float) -> None:
    with pytest.raises(ValueError, match="stage_alpha"):
        latency.LatencyMeasurement(
            domain="core",
            device_info=_device_info(),
            calibration=latency.LatencyCalibration(
                unroll_factor=4,
                num_passes=2,
                chain_length=64,
                batch_size=2,
                timer_quantum_ns=32.0,
            ),
            elapsed_ticks=np.array([640, 768], dtype=np.uint64),
            num_observations_by_batch=(2,),
            clock_hz_by_batch=(None,),
            stage_alpha=stage_alpha,
            stationarity=latency.LatencyStationarityResult(
                latency.LatencyStationarityStatus.DISABLED, 0
            ),
        )


@pytest.mark.parametrize(
    ("name", "num_passes", "chain_length"),
    [
        ("2x_chain", 3, 128),
        ("2x_chain", 2, 64),
        ("plus_1_pass", 2, 64),
        ("plus_1_pass", 3, 128),
        ("unknown", 2, 128),
    ],
)
def test_latency_measurement_rejects_incompatible_contrasts(
    name, num_passes, chain_length
):
    bounds = RatioBounds(1.0, 0.99, 1.01)
    stationarity = latency.LatencyStationarityResult(
        latency.LatencyStationarityStatus.STATIONARY,
        16,
        contrasts=(
            latency.LatencyContrastResult(
                name=name,
                num_passes=num_passes,
                chain_length=chain_length,
                bounds=bounds,
                drift_bounds=bounds,
            ),
        ),
    )
    with pytest.raises(ValueError, match=rf"stationarity contrast '{name}'"):
        latency.LatencyMeasurement(
            domain="core",
            device_info=_device_info(),
            calibration=latency.LatencyCalibration(
                unroll_factor=4,
                num_passes=2,
                chain_length=64,
                batch_size=2,
                timer_quantum_ns=32.0,
            ),
            elapsed_ticks=np.array([640, 768], dtype=np.uint64),
            num_observations_by_batch=(2,),
            clock_hz_by_batch=(None,),
            stage_alpha=0.05,
            stationarity=stationarity,
        )


def test_collector_and_checker_converge_at_first_stage_for_low_variance_workload() -> (
    None
):
    clock_hz = 2_000_000_000.0

    def on_launch(_name, _num_passes, chain_length, _batch_size, input_values, _prof):
        chain_step_ns = 10.0 + 0.05 * np.abs(input_values[0].astype(np.float64))
        ticks = np.round(chain_step_ns * chain_length).astype(np.uint64)
        return ticks, clock_hz

    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=1024,
        batch_size=16,
        timer_quantum_ns=32.0,
    )
    dependency_cost = latency.DependencyCostEstimate(
        lengths=(8192, 32768, 131072),
        timer_quantum_ns=32.0,
        cycles_per_call=4.0,
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        dependency_cost=dependency_cost,
        config=_metric_config(),
    )

    _, sampling_inputs, stationarity_inputs = _input_generator(seed=99).spawn(3)
    latency_collector = benchmark.create_collector(calibration, sampling_inputs)
    with pytest.raises(RuntimeError, match="latency collection has not finished"):
        latency_collector.build_measurement(
            latency.LatencyStationarityResult(
                status=latency.LatencyStationarityStatus.DISABLED, num_rounds=0
            )
        )
    deadline = monotonic() + 60.0
    while not latency_collector.is_finished:
        latency_collector.measure_next_batch(deadline=deadline)

    stationarity_checker = benchmark.create_stationarity_checker(
        calibration, stationarity_inputs
    )
    with pytest.raises(RuntimeError, match="stationarity check has not finished"):
        _ = stationarity_checker.result
    while not stationarity_checker.is_finished:
        stationarity_checker.measure_next_round(deadline=deadline)

    measurement = latency_collector.build_measurement(stationarity_checker.result)

    # Stopped at Stage 1 (min_observations = 64 -> 4 batches of 16).
    assert measurement.elapsed_ticks.size == 64
    assert measurement.num_batches == 4
    assert (
        measurement.stationarity.status is latency.LatencyStationarityStatus.STATIONARY
    )
    assert measurement.stationarity.num_rounds == 16
    assert [c.name for c in measurement.stationarity.contrasts] == [
        "2x_chain",
        "plus_1_pass",
    ]


def test_collector_expands_stages_when_variance_is_high() -> None:
    clock_hz = 2_000_000_000.0

    def on_launch(_name, _num_passes, chain_length, _batch_size, input_values, _prof):
        # High bimodal latency variance across x -> cannot converge at stage 1 (16 obs).
        chain_step_ns = np.where(input_values[0] >= 0.0, 20.0, 10.0)
        ticks = np.round(chain_step_ns * chain_length).astype(np.uint64)
        return ticks, clock_hz

    metric = _metric_config(
        chain=replace(_metric_config().chain, discount_dependency_cost=False),
        collection=CollectionConfig(
            min_observations=16,
            max_observations=64,
            confidence_level=0.95,
            max_relative_error=0.01,
        ),
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=metric,
    )
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=512,
        batch_size=16,
        timer_quantum_ns=32.0,
    )
    latency_collector = benchmark.create_collector(
        calibration, _input_generator(seed=7)
    )
    deadline = monotonic() + 60.0
    while not latency_collector.is_finished:
        latency_collector.measure_next_batch(deadline=deadline)

    measurement = latency_collector.build_measurement(
        latency.LatencyStationarityResult(
            status=latency.LatencyStationarityStatus.DISABLED,
            num_rounds=0,
        )
    )

    assert measurement.elapsed_ticks.size == 64
    assert measurement.num_batches == 4


@pytest.mark.parametrize("batch_size", [3, 10])
def test_collector_preserves_contiguous_input_prefix_across_non_dividing_batches(
    batch_size: int,
) -> None:
    observed_inputs: list[np.ndarray] = []

    def on_launch(_name, _num_passes, chain_length, _batch_size, input_values, _prof):
        observed_inputs.append(input_values[0].copy())
        chain_step_ns = np.where(input_values[0] >= 0.0, 20.0, 10.0)
        return np.round(chain_step_ns * chain_length).astype(np.uint64), 2e9

    metric = _metric_config(
        collection=CollectionConfig(
            min_observations=16,
            max_observations=32,
            confidence_level=0.95,
            max_relative_error=0.01,
        ),
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        config=metric,
    )
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=512,
        batch_size=batch_size,
        timer_quantum_ns=32.0,
    )
    latency_collector = benchmark.create_collector(
        calibration,
        _input_generator(seed=123),
    )
    deadline = monotonic() + 60.0
    while not latency_collector.is_finished:
        latency_collector.measure_next_batch(deadline=deadline)

    expected = _input_generator(seed=123).batch(32).inputs["x"]
    np.testing.assert_array_equal(np.concatenate(observed_inputs), expected)
    full_batches, remainder = divmod(expected.size, batch_size)
    assert [batch.size for batch in observed_inputs] == [batch_size] * full_batches + [
        remainder
    ]


def _stream_case(phase, runner, generator, config):
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=64,
        batch_size=8,
        timer_quantum_ns=32.0,
    )
    kernel = _make_kernel("expfLatency4")
    if phase == "check":
        checker = latency.LatencyStationarityChecker(
            runner,
            kernel,
            calibration=calibration,
            input_generator=generator,
            config=config.stationarity_check,
        )
        return checker, checker.measure_next_round, lambda: checker.result

    collector = latency.LatencyCollector(
        runner,
        kernel,
        calibration=calibration,
        input_generator=generator,
        config=config.collection,
    )
    return (
        collector,
        collector.measure_next_batch,
        lambda: collector.build_measurement(
            latency.LatencyStationarityResult(
                latency.LatencyStationarityStatus.DISABLED, 0
            )
        ),
    )


@pytest.mark.parametrize("phase", ["collect", "check"])
@pytest.mark.parametrize(
    ("domain", "size", "error_type", "match"),
    [
        ("core", None, RuntimeError, "domain 'core'.*ran out.*8 tuples"),
        ("core", 7, ValueError, r"must contain 8 tuples \(got 7\)"),
        ("core", 9, ValueError, r"must contain 8 tuples \(got 9\)"),
        ("wrong", 8, ValueError, "domain 'wrong'.*expected domain 'core'"),
    ],
)
def test_latency_stream_rejects_invalid_batches_before_measurement(
    phase, domain, size, error_type, match
):
    source = _input_generator().batch(size) if size is not None else None
    batches = [] if source is None else [replace(source, domain=domain)]
    generator = Mock(domain="core")
    generator.batches.return_value = iter(batches)
    runner = Mock()
    config = _metric_config(collection=CollectionConfig(2, 4, 0.95, 0.1))
    case, advance, read_result = _stream_case(phase, runner, generator, config)
    with pytest.raises(error_type, match=match) as original:
        advance(deadline=1.0)

    assert not case.is_finished
    for action in (lambda: advance(deadline=2.0), read_result):
        with pytest.raises(RuntimeError, match="failed") as failure:
            action()
        assert failure.value.__cause__ is original.value
    runner.measure_batch.assert_not_called()
    generator.batches.assert_called_once_with(8)


@pytest.mark.parametrize("phase", ["collect", "check"])
def test_latency_stream_retries_same_batch_after_measurement_timeout(phase):
    first, second = tuple(_input_generator().batches(8, num_batches=2))
    generator = Mock(domain="core")
    generator.batches.return_value = iter([first, second])
    runner = Mock(device_info=_device_info())
    attempts = []

    def measure(_kernel, batch, *, num_passes, chain_length, deadline, require_clock):
        attempts.append((batch, num_passes, chain_length, deadline))
        if len(attempts) == (1 if phase == "collect" else 2):
            raise TimeoutError("launch timed out")
        return np.full(batch.size, 10 * chain_length, dtype=np.uint64), 2e9

    runner.measure_batch.side_effect = measure
    config = _metric_config(collection=CollectionConfig(16, 16, 0.95, 0.1))
    case, advance, read_result = _stream_case(phase, runner, generator, config)
    with pytest.raises(TimeoutError, match="launch timed out"):
        advance(deadline=1.0)
    assert not case.is_finished
    advance(deadline=2.0)
    advance(deadline=3.0)

    if phase == "collect":
        assert case.is_finished
        measurement = read_result()
        assert measurement.num_observations == 16
        assert measurement.num_observations_by_batch == (8, 8)
        assert [batch is first for batch, *_ in attempts] == [True, True, False]
        assert attempts[-1][0] is second
        assert [deadline for *_, deadline in attempts] == [1.0, 2.0, 3.0]
    else:
        assert all(batch is first for batch, *_ in attempts[:5])
        assert all(batch is second for batch, *_ in attempts[5:])
        assert [entry[1:] for entry in attempts] == [
            (2, 64, 1.0),
            (2, 128, 1.0),
            (2, 64, 2.0),
            (2, 128, 2.0),
            (3, 64, 2.0),
            (2, 128, 3.0),
            (3, 64, 3.0),
            (2, 64, 3.0),
        ]


@pytest.mark.parametrize("phase", ["collect", "check"])
def test_latency_stream_remains_failed_after_stage_evaluation_error(phase, monkeypatch):
    generator = Mock(domain="core")
    generator.batches.return_value = _input_generator().batches(8)
    runner = Mock(device_info=_device_info())
    runner.measure_batch.side_effect = lambda _kernel, batch, **kw: (
        np.full(batch.size, kw["chain_length"], dtype=np.uint64),
        2e9,
    )
    config = _metric_config(collection=CollectionConfig(8, 16, 0.95, 0.1))
    monkeypatch.setattr(latency._stationarity, "plan_doubling_stages", lambda *_: (2,))
    case, advance, read_result = _stream_case(phase, runner, generator, config)
    failed_evaluation = TimeoutError("evaluation failed")
    evaluate = (
        "_evaluate_stage" if phase == "check" else "_compute_relative_error_of_mean"
    )
    monkeypatch.setattr(case, evaluate, Mock(side_effect=failed_evaluation))

    if phase == "check":
        advance(deadline=1.0)
    with pytest.raises(TimeoutError, match="evaluation failed"):
        advance(deadline=1.0)
    assert runner.measure_batch.call_count == (6 if phase == "check" else 1)
    num_calls_after_failure = runner.measure_batch.call_count

    assert not case.is_finished
    for action in (lambda: advance(deadline=2.0), read_result):
        with pytest.raises(RuntimeError, match="failed") as failure:
            action()
        assert failure.value.__cause__ is failed_evaluation
    assert runner.measure_batch.call_count == num_calls_after_failure


@pytest.mark.parametrize(
    ("field", "limit", "message"),
    [
        ("chain_length", int(np.iinfo(np.uint32).max) // 2, "chain_length"),
        ("num_passes", int(np.iinfo(np.uint32).max) - 1, "num_passes"),
    ],
)
def test_direct_checker_validates_contrast_abi_limits(field, limit, message):
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    spec = _latency_spec()
    runner = latency._runner.KernelRunner(
        spec, stream=stream, device_info=stream.device_info
    )  # type: ignore[arg-type]
    kernel = _make_kernel("expfLatency1", spec)
    calibration = latency.LatencyCalibration(
        unroll_factor=1,
        num_passes=2,
        chain_length=64,
        batch_size=8,
        timer_quantum_ns=32.0,
    )
    generator = Mock(domain="core")
    config = _metric_config().stationarity_check
    with pytest.raises(ValueError, match=message):
        latency.LatencyStationarityChecker(
            runner,
            kernel,
            calibration=replace(calibration, **{field: limit + 1}),
            input_generator=generator,
            config=config,
        )
    generator.batches.assert_not_called()

    checker = latency.LatencyStationarityChecker(
        runner,
        kernel,
        calibration=replace(calibration, **{field: limit}),
        input_generator=generator,
        config=config,
    )
    assert not checker.is_finished
    generator.batches.assert_called_once_with(8)


def test_direct_latency_streams_validate_config_before_opening_generator():
    generator = Mock(domain="core")
    runner = Mock()
    config = _metric_config()
    config.collection.max_relative_error = nan
    with pytest.raises(ValueError, match="max_relative_error"):
        _stream_case("collect", runner, generator, config)
    config.stationarity_check.relative_tolerance = -1.0
    with pytest.raises(ValueError, match="relative_tolerance"):
        _stream_case("check", runner, generator, config)
    generator.batches.assert_not_called()


def test_direct_latency_streams_keep_configured_stopping_parameters():
    generator = Mock(domain="core")
    generator.batches.side_effect = _input_generator().batches
    runner = Mock(device_info=_device_info())

    def measure(_kernel, batch, *, chain_length, **kwargs):
        step = 20 if chain_length > 64 else 10
        return np.full(batch.size, step * chain_length, dtype=np.uint64), 2e9

    runner.measure_batch.side_effect = measure
    config = _metric_config(collection=CollectionConfig(16, 16, 0.95, 0.1))
    collector, advance, read_measurement = _stream_case(
        "collect", runner, generator, config
    )
    checker, advance_round, read_stationarity = _stream_case(
        "check", runner, generator, config
    )

    config.collection.max_observations = 1
    config.stationarity_check.relative_tolerance = 2.0

    advance(deadline=1.0)
    assert not collector.is_finished
    advance(deadline=1.0)
    assert read_measurement().num_observations == 16
    for _ in range(16):
        advance_round(deadline=1.0)
    assert checker.is_finished
    assert (
        read_stationarity().status is latency.LatencyStationarityStatus.DRIFT_DETECTED
    )


def test_collector_can_stop_at_second_stage_within_one_launch() -> None:
    def on_launch(_name, _num_passes, chain_length, batch_size, _inputs, _profile):
        return np.resize(
            np.array([8, 12], dtype=np.uint64), batch_size
        ) * chain_length, 2e9

    stream = _FakeStream(on_launch)
    metric = _metric_config(
        collection=CollectionConfig(4, 32, 0.95, 0.35),
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        config=metric,
    )
    collector = benchmark.create_collector(
        latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=20,
            timer_quantum_ns=32.0,
        ),
        _input_generator(),
    )

    collector.measure_next_batch(deadline=monotonic() + 60.0)
    assert collector.is_finished
    collector.measure_next_batch(deadline=inf)
    measurement = collector.build_measurement(
        latency.LatencyStationarityResult(latency.LatencyStationarityStatus.DISABLED, 0)
    )

    assert [batch_size for _, _, _, batch_size in stream.launches] == [20]
    assert measurement.num_observations == 8
    assert measurement.num_observations_by_batch == (8,)
    np.testing.assert_array_equal(measurement.elapsed_ticks, [512, 768] * 4)


def test_collector_reports_context_on_nonpositive_discounted_mean() -> None:
    def on_launch(_name, _num_passes, chain_length, batch_size, _inputs, _profile):
        return np.full(batch_size, 2 * chain_length, dtype=np.uint64), 2e9

    stream = _FakeStream(on_launch)
    metric = _metric_config(
        collection=CollectionConfig(4, 16, 0.95, 0.015),
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels(),  # type: ignore[arg-type]
        stream=stream,
        device_info=stream.device_info,
        dependency_cost=latency.DependencyCostEstimate(
            (8192,), 32.0, cycles_per_call=4.0
        ),
        config=metric,
    )
    collector = benchmark.create_collector(
        latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=4,
            timer_quantum_ns=32.0,
        ),
        _input_generator(),
    )

    with pytest.raises(
        ValueError,
        match=r"'core'.*mean 0\.0 ns/call, dependency cost discount 2\.0 ns/call",
    ):
        collector.measure_next_batch(deadline=monotonic() + 60.0)


# ===----------------------------------------------------------------------=== #
# Benchmark validation
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize(
    ("constructor", "args"),
    [
        (latency.LatencyCalibration, (4, 2, 64, 8, 32.0)),
        (
            latency.LatencyContrastResult,
            (
                "2x_chain",
                2,
                128,
                RatioBounds(1.0, 0.99, 1.01),
                RatioBounds(1.0, 0.98, 1.02),
            ),
        ),
        (latency.DependencyCostEstimate, ((8192,), 32.0, 4.0)),
    ],
)
def test_public_constructors_reject_positional_fields(
    constructor: Callable[..., object], args: tuple[object, ...]
) -> None:
    with pytest.raises(TypeError, match="positional"):
        constructor(*args)


@pytest.mark.parametrize(
    ("symbol4", "symbol8", "error"),
    [
        ("myLatencyFunctionLatency4", "myLatencyFunctionLatency8", None),
        ("expfLatency8", "expfLatency8", "symbol 'expfLatency8'.*unroll factor 4"),
        ("expfLatency4", "sinfLatency8", "symbols must name the same function"),
        ("Latency4", "Latency8", "symbol 'Latency4'.*unroll factor 4"),
    ],
)
def test_benchmark_validates_workload_symbols(symbol4, symbol8, error):
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    metric = _metric_config()
    metric.chain.unroll_factors = [4, 8]
    kernels = _make_kernels((4, 8))
    kernels[4].symbol = symbol4
    kernels[8].symbol = symbol8

    if error is None:
        latency.LatencyBenchmark(
            kernels, stream=stream, device_info=stream.device_info, config=metric
        )
    else:
        with pytest.raises(ValueError, match=error):
            latency.LatencyBenchmark(
                kernels, stream=stream, device_info=stream.device_info, config=metric
            )
    assert stream.created_buffers == []


def test_benchmark_rejects_using_same_kernel_for_multiple_factors():
    symbol = "expfLatency4"
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    metric = _metric_config()
    metric.chain.unroll_factors = [4, 8]
    kernel = _make_kernel("expfLatency4")
    kernel.symbol = symbol
    with pytest.raises(
        ValueError, match="same latency kernel.*multiple unroll factors"
    ):
        latency.LatencyBenchmark(
            {4: kernel, 8: kernel},
            stream=stream,
            device_info=stream.device_info,
            config=metric,
        )


@pytest.mark.parametrize("second_input_dtype", [None, "int32"])
@pytest.mark.parametrize(
    ("mismatch", "error"),
    [
        ("equal", None),
        ("device", "dependency cost was estimated for a different device"),
        ("timer", "dependency cost was estimated for a different device"),
        ("dtype", "control dtype 'float64'.*workload dtype 'float32'"),
    ],
)
def test_benchmark_checks_active_discount_metadata(mismatch, error, second_input_dtype):
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    device = replace(stream.device_info)
    dtype = "f4"
    if mismatch == "device":
        device = replace(device, device_id=device.device_id + 1)
    elif mismatch == "timer":
        device = replace(
            device, timer_info=replace(device.timer_info, frequency_hz=2_000_000_000)
        )
    elif mismatch == "dtype":
        dtype = "float64"

    estimate = latency.DependencyCostEstimate(
        (8192,), 32.0, cycles_per_call=4.0, device_info=device, control_dtype=dtype
    )
    assert estimate.control_dtype == ("float64" if mismatch == "dtype" else "float32")
    metric = _metric_config()
    metric.chain.discount_dependency_cost = True
    spec = _latency_spec()
    if second_input_dtype is not None:
        spec = KernelSpec(
            spec.arguments + (KernelArgument("exponent", second_input_dtype, True),)
        )
    kernels = _make_kernels(spec=spec)
    if error is None:
        latency.LatencyBenchmark(
            kernels,
            stream=stream,
            device_info=stream.device_info,
            config=metric,
            dependency_cost=estimate,
        )
    else:
        with pytest.raises(ValueError, match=error):
            latency.LatencyBenchmark(
                kernels,
                stream=stream,
                device_info=stream.device_info,
                config=metric,
                dependency_cost=estimate,
            )


def test_benchmark_uses_private_configuration_snapshot() -> None:
    metric = _metric_config()
    metric.chain = replace(metric.chain, unroll_factors=[1, 4])
    stream = _FakeStream(lambda *_: pytest.fail("unexpected launch"))
    benchmark = latency.LatencyBenchmark(
        _make_kernels((1, 4)),
        stream=stream,
        device_info=stream.device_info,
        config=metric,  # type: ignore[arg-type]
    )
    metric.chain.unroll_factors[:] = [1]
    metric.chain.min_length = metric.chain.max_length
    metric.batch.min_size = metric.batch.max_size
    metric.collection.max_observations = 1
    metric.stationarity_check.enabled = False

    calibration = latency.LatencyCalibration(
        unroll_factor=1,
        num_passes=metric.chain.num_passes,
        chain_length=64,
        batch_size=8,
        timer_quantum_ns=32.0,
    )
    collector = benchmark.create_collector(calibration, _input_generator())
    checker = benchmark.create_stationarity_checker(calibration, _input_generator())

    assert not benchmark.is_fixed_workload
    assert not collector.is_finished
    assert not checker.is_finished


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unroll_factors", [True]),
        ("unroll_factors", [4.0]),
        ("min_length", 64.0),
        ("max_length", 512.0),
    ],
)
def test_validate_latency_config_rejects_noninteger_chain_parameters(field, value):
    metric = _metric_config()
    setattr(metric.chain, field, value)
    with pytest.raises(ValueError, match=field):
        latency.validate_latency_config(metric)


@pytest.mark.parametrize(
    ("factor", "length"), [(True, 64), (4.0, 64), (1, True), (4, 64.0)]
)
def test_latency_calibration_rejects_noninteger_factors_and_lengths(factor, length):
    with pytest.raises(ValueError, match="must be integers"):
        latency.LatencyCalibration(
            unroll_factor=factor,
            chain_length=length,
            num_passes=2,
            batch_size=8,
            timer_quantum_ns=32.0,
        )


def test_benchmark_validates_kernel_specs_and_required_unroll_factors() -> None:
    stream = _FakeStream(lambda *_: (np.zeros(1, dtype=np.uint64), 2e9))
    metric = _metric_config()

    with pytest.raises(ValueError, match="missing latency kernels"):
        latency.LatencyBenchmark(
            _make_kernels((1, 2, 4)),  # type: ignore[arg-type]
            stream=stream,
            device_info=stream.device_info,
            config=metric,
        )

    bad_spec = KernelSpec((KernelArgument("wrong", "uint32", False),))
    with pytest.raises(ValueError, match="latency protocol"):
        latency.LatencyBenchmark(
            _make_kernels((1, 2, 4, 8), spec=bad_spec),  # type: ignore[arg-type]
            stream=stream,
            device_info=stream.device_info,
            config=metric,
        )

    mixed = _make_kernels((1, 2, 4, 8))
    mixed[8] = _make_kernel("expfLatency8", _latency_spec("double"))
    with pytest.raises(ValueError, match="same kernel spec"):
        latency.LatencyBenchmark(
            mixed,  # type: ignore[arg-type]
            stream=stream,
            device_info=stream.device_info,
            config=metric,
        )


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda c: replace(c, case_timeout_s=0.0), "case_timeout_s"),
        (
            lambda c: replace(c, batch=replace(c.batch, min_size=0)),
            "batch.min_size",
        ),
        (
            lambda c: replace(c, batch=replace(c.batch, min_size=8, max_size=4)),
            "batch.max_size",
        ),
        (
            lambda c: replace(c, batch=replace(c.batch, min_duration_ms=0.0)),
            "batch.min_duration_ms",
        ),
        (
            lambda c: replace(c, batch=replace(c.batch, max_duration_ms=1.0)),
            "batch.max_duration_ms",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, unroll_factors=[])),
            "unroll_factors",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, unroll_factors=[2, 2])),
            "unroll_factors",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, unroll_factors=[1, 16])),
            "unroll_factors",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, num_passes=0)),
            "num_passes",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, min_length=0)),
            "min_length",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, min_length=128, max_length=64)),
            "max_length",
        ),
        (
            lambda c: replace(
                c,
                chain=replace(
                    c.chain, unroll_factors=[8, 4], min_length=20, max_length=20
                ),
            ),
            "multiple of unroll factor 8",
        ),
        (
            lambda c: replace(
                c,
                chain=replace(c.chain, unroll_factors=[8], min_length=1, max_length=15),
            ),
            "set it to at least 16 calls",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, min_pass_duration_us=0.0)),
            "min_pass_duration_us",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, max_pass_duration_us=10.0)),
            "max_pass_duration_us",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, max_fixed_cost_ratio=1.0)),
            "max_fixed_cost_ratio",
        ),
        (
            lambda c: replace(c, chain=replace(c.chain, max_quantization_error=0.0)),
            "max_quantization_error",
        ),
        (
            lambda c: replace(c, collection=replace(c.collection, min_observations=1)),
            "min_observations",
        ),
        (
            lambda c: replace(
                c,
                collection=replace(
                    c.collection, min_observations=64, max_observations=32
                ),
            ),
            "max_observations",
        ),
        (
            lambda c: replace(
                c, collection=replace(c.collection, confidence_level=1.0)
            ),
            "collection.confidence_level",
        ),
        (
            lambda c: replace(
                c,
                collection=replace(c.collection, max_relative_error=0.0),
            ),
            "max_relative_error",
        ),
        (
            lambda c: replace(
                c,
                stationarity_check=replace(c.stationarity_check, confidence_level=0.0),
            ),
            "stationarity_check.confidence_level",
        ),
        (
            lambda c: replace(
                c,
                stationarity_check=replace(
                    c.stationarity_check, relative_tolerance=0.0
                ),
            ),
            "relative_tolerance",
        ),
        (
            lambda c: replace(c, warmup=replace(c.warmup, initial_launches=-1)),
            "initial_launches",
        ),
        (
            lambda c: replace(c, warmup=replace(c.warmup, between_kernel_launches=-1)),
            "between_kernel_launches",
        ),
        (
            lambda c: replace(c, throttle=replace(c.throttle, min_clock_ratio=1.2)),
            "min_clock_ratio",
        ),
        (
            lambda c: replace(c, throttle=replace(c.throttle, initial_delay_s=-0.1)),
            "initial_delay_s",
        ),
    ],
)
def test_validate_latency_config_rejects_invalid_values(mutator, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        latency.validate_latency_config(mutator(_metric_config()))


# ===----------------------------------------------------------------------=== #
# Analysis
# ===----------------------------------------------------------------------=== #


def test_analyze_applies_dependency_cost_discount_and_computes_statistics() -> None:
    device = _device_info(timer_hz=1_000_000_000)
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=100,
        batch_size=3,
        timer_quantum_ns=32.0,
    )
    measurement = latency.LatencyMeasurement(
        domain="core",
        device_info=device,
        calibration=calibration,
        elapsed_ticks=np.array([1000, 1100, 1200, 1300], dtype=np.uint64),
        num_observations_by_batch=(3, 1),
        clock_hz_by_batch=(2e9, 4e9),
        stage_alpha=0.025,
        stationarity=latency.LatencyStationarityResult(
            status=latency.LatencyStationarityStatus.DISABLED,
            num_rounds=0,
        ),
        discount=DependencyCostDiscount(cycles_per_call=4.0),
    )
    result = latency.analyze(measurement)

    np.testing.assert_allclose(result.latencies, [8.0, 9.0, 10.0, 12.0])
    assert result.mean == pytest.approx(9.75)
    assert result.stdev == pytest.approx(float(np.std([8.0, 9.0, 10.0, 12.0], ddof=1)))
    assert result.min == pytest.approx(8.0)
    assert result.max == pytest.approx(12.0)
    assert result.num_observations == 4
    assert result.standard_error_of_mean == pytest.approx(result.stdev / sqrt(4))
    assert result.relative_error_of_mean > 0.0
    assert result.mean_clock_hz == pytest.approx(2.5e9)
    assert result.mean_dependency_cost_discount == pytest.approx(1.75)
    assert result.dependency_cost_skip_reason is None


def test_analyze_rejects_a_single_observation() -> None:
    measurement = latency.LatencyMeasurement(
        domain="core",
        device_info=_device_info(),
        calibration=latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=2,
            timer_quantum_ns=32.0,
        ),
        elapsed_ticks=np.array([640], dtype=np.uint64),
        num_observations_by_batch=(1,),
        clock_hz_by_batch=(None,),
        stage_alpha=0.05,
        stationarity=latency.LatencyStationarityResult(
            status=latency.LatencyStationarityStatus.DISABLED, num_rounds=0
        ),
    )

    with pytest.raises(ValueError, match="requires at least 2 observations"):
        latency.analyze(measurement)


def test_analyze_reports_context_on_nonpositive_discounted_mean() -> None:
    measurement = latency.LatencyMeasurement(
        domain="core",
        device_info=_device_info(),
        calibration=latency.LatencyCalibration(
            unroll_factor=4,
            num_passes=2,
            chain_length=64,
            batch_size=2,
            timer_quantum_ns=32.0,
        ),
        elapsed_ticks=np.array([128, 128], dtype=np.uint64),
        num_observations_by_batch=(2,),
        clock_hz_by_batch=(2e9,),
        stage_alpha=0.05,
        stationarity=latency.LatencyStationarityResult(
            status=latency.LatencyStationarityStatus.DISABLED, num_rounds=0
        ),
        discount=latency.DependencyCostDiscount(cycles_per_call=4.0),
    )

    with pytest.raises(
        ValueError,
        match=r"'core'.*mean 0\.0 ns/call, dependency cost discount 2\.0 ns/call",
    ):
        latency.analyze(measurement)


@pytest.mark.parametrize(
    ("enabled", "estimate", "input_names", "expected_reason"),
    [
        (
            False,
            latency.DependencyCostEstimate(
                (8192,), 32.0, cycles_per_call=4.0, control_dtype="float64"
            ),
            ("x",),
            "discount disabled",
        ),
        (
            True,
            latency.DependencyCostEstimate((8192,), 32.0, failure_reason="noisy"),
            ("x",),
            "calibration inconclusive",
        ),
        (True, None, ("x",), "dependency cost unavailable"),
        pytest.param(
            True,
            latency.DependencyCostEstimate(
                (8192,), 32.0, cycles_per_call=4.0, control_dtype="float32"
            ),
            ("x", "y"),
            None,
            id="binary-valid-estimate",
        ),
        pytest.param(
            False,
            latency.DependencyCostEstimate((8192,), 32.0, cycles_per_call=4.0),
            ("x", "y"),
            "discount disabled",
            id="binary-disabled",
        ),
        pytest.param(
            True,
            latency.DependencyCostEstimate((8192,), 32.0, failure_reason="noisy"),
            ("x", "y"),
            "calibration inconclusive",
            id="binary-inconclusive",
        ),
        pytest.param(
            True,
            latency.DependencyCostEstimate(
                (8192,), 32.0, cycles_per_call=4.0, control_dtype="float32"
            ),
            ("x", "y", "z"),
            None,
            id="ternary-valid-estimate",
        ),
    ],
)
def test_analyze_applies_or_records_skipped_dependency_cost_discount(
    enabled: bool,
    estimate: latency.DependencyCostEstimate | None,
    input_names: tuple[str, ...],
    expected_reason: str | None,
) -> None:
    def on_launch(_name, _num_passes, chain_length, batch_size, _inputs, _profile):
        clock_hz = 2e9 if expected_reason is None else None
        return np.full(batch_size, 10 * chain_length, dtype=np.uint64), clock_hz

    metric = _metric_config()
    metric = replace(
        metric,
        chain=replace(metric.chain, discount_dependency_cost=enabled),
        throttle=ThrottleConfig(min_clock_ratio=0.0, initial_delay_s=0.0),
        collection=replace(metric.collection, min_observations=4, max_observations=4),
        stationarity_check=replace(metric.stationarity_check, enabled=False),
    )
    spec = KernelSpec(
        _latency_spec().arguments[:-1]
        + tuple(KernelArgument(name, "float32", True) for name in input_names)
    )
    benchmark = latency.LatencyBenchmark(
        _make_kernels(spec=spec),  # type: ignore[arg-type]
        stream=_FakeStream(on_launch),
        device_info=_device_info(),
        dependency_cost=estimate,
        config=metric,
    )
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        num_passes=2,
        chain_length=100,
        batch_size=4,
        timer_quantum_ns=32.0,
    )
    generator = inputs.RandomGenerator(
        {name: Uniform(low=-10.0, high=10.0, dtype=np.float32) for name in input_names},
        domain="core",
        rng=np.random.Generator(np.random.PCG64DXSM(42)),
    )
    collector = benchmark.create_collector(calibration, generator)
    checker = benchmark.create_stationarity_checker(calibration, generator)
    collector.measure_next_batch(deadline=monotonic() + 60.0)
    measurement = collector.build_measurement(checker.result)

    result = latency.analyze(measurement)

    if expected_reason is None:
        assert measurement.discount.is_active
        assert measurement.discount.cycles_per_call == 4.0
        assert result.mean == pytest.approx(8.0)
        assert result.mean_clock_hz == pytest.approx(2e9)
        assert result.mean_dependency_cost_discount == pytest.approx(2.0)
    else:
        assert not measurement.discount.is_active
        assert measurement.discount.cycles_per_call is None
        assert result.mean == pytest.approx(10.0)
        assert result.mean_clock_hz is None
        assert result.mean_dependency_cost_discount is None
    assert result.dependency_cost_skip_reason == expected_reason
