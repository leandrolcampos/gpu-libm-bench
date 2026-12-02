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

"""Tests for latency calibration, sequential sampling, TOST, and analysis."""

from dataclasses import replace
from math import sqrt
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gpu_libm_bench import inputs
from gpu_libm_bench.benchmarks import latency
from gpu_libm_bench.benchmarks._throttle import ThrottlePolicy
from gpu_libm_bench.configs import (
    ArgumentConfig,
    EstimationConfig,
    FunctionConfig,
    LatencyBatchConfig,
    LatencyChainConfig,
    LatencyConfig,
    SignatureConfig,
    StationarityCheckConfig,
    ThrottleConfig,
    WarmupConfig,
)
from gpu_libm_bench.devices import (
    DeviceBuffer,
    DeviceInfo,
    KernelMetric,
    KernelProfile,
    LaunchConfig,
    LaunchLimits,
    TimerInfo,
)
from gpu_libm_bench.distributions import Uniform
from gpu_libm_bench.kernels import KernelArgument, KernelKind, KernelSpec


def _device_info(
    *,
    timer_hz: int = 1_000_000_000,
    default_clock_hz: int = 2_000_000_000,
) -> DeviceInfo:
    return DeviceInfo(
        backend="cuda",
        id=0,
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
            pass_count=2,
            min_length=64,
            max_length=16384,
            min_pass_duration_us=32.0,
            max_pass_duration_us=200.0,
            max_fixed_cost_ratio=0.002,
            max_quantization_error=0.001,
            discount_dependency_cost=True,
        ),
        estimation=EstimationConfig(
            min_observations=64,
            max_observations=256,
            confidence_level=0.95,
            max_relative_error_of_mean=0.015,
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
    return SimpleNamespace(name=name, spec=_latency_spec() if spec is None else spec)


def _make_kernels(
    factors: tuple[int, ...] = (1, 2, 4, 8), spec: KernelSpec | None = None
) -> dict[int, SimpleNamespace]:
    resolved = _latency_spec() if spec is None else spec
    return {
        factor: _make_kernel(f"expfLatency{factor}", resolved) for factor in factors
    }


class _FakeContext:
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

    def create_buffer(self, size: int, *, dtype) -> DeviceBuffer:
        resolved = np.dtype(dtype)
        array = np.zeros(size, dtype=resolved)
        native = SimpleNamespace(size_bytes=size * resolved.itemsize)
        buffer = DeviceBuffer(native, resolved)
        self._storage[id(buffer)] = array
        self.created_buffers.append((size, resolved))
        return buffer

    def copy_to_device(self, destination: DeviceBuffer, source: np.ndarray) -> None:
        target = self._storage[id(destination)]
        if target.size < source.size:
            raise ValueError("copy exceeds destination capacity")
        target[: source.size] = source

    def copy_to_host(self, destination: np.ndarray, source: DeviceBuffer) -> None:
        backing = self._storage[id(source)]
        if destination.size < backing.size:
            raise ValueError("copy exceeds destination capacity")
        destination[: backing.size] = backing

    def launch(self, kernel, *arguments, config: LaunchConfig) -> None:
        assert config == LaunchConfig()
        self._execute(kernel, arguments, profile_clock=False)

    def launch_and_profile(
        self,
        kernel,
        *arguments,
        config: LaunchConfig,
        metrics: set[KernelMetric],
    ) -> KernelProfile:
        assert config == LaunchConfig()
        assert metrics == {KernelMetric.CLOCK_FREQUENCY}
        clock_hz = self._execute(kernel, arguments, profile_clock=True)
        return KernelProfile(clock_frequency_hz=clock_hz)

    def _execute(self, kernel, arguments, *, profile_clock: bool) -> float | None:
        pass_count = int(arguments[0])
        chain_length = int(arguments[1])
        batch_size = int(arguments[2])
        elapsed_buffer = arguments[4]
        input_buffers = arguments[6:]
        input_values = tuple(
            self._storage[id(buf)][:batch_size].copy() for buf in input_buffers
        )
        self.launches.append((kernel.name, pass_count, chain_length, batch_size))
        ticks, clock_hz = self._on_launch(
            kernel.name,
            pass_count,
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


# Config validation


def test_validate_latency_config_accepts_valid_configuration() -> None:
    latency.validate_latency_config(_metric_config())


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
            lambda c: replace(c, chain=replace(c.chain, pass_count=0)),
            "pass_count",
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
            lambda c: replace(c, estimation=replace(c.estimation, min_observations=1)),
            "min_observations",
        ),
        (
            lambda c: replace(
                c,
                estimation=replace(
                    c.estimation, min_observations=64, max_observations=32
                ),
            ),
            "max_observations",
        ),
        (
            lambda c: replace(
                c, estimation=replace(c.estimation, confidence_level=1.0)
            ),
            "estimation.confidence_level",
        ),
        (
            lambda c: replace(
                c,
                estimation=replace(c.estimation, max_relative_error_of_mean=0.0),
            ),
            "max_relative_error_of_mean",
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


# Differential dependency cost estimation


def test_estimate_dependency_cost_cancels_loop_bubble_and_extracts_timer_quantum() -> (
    None
):
    clock_hz = 2_000_000_000.0
    quantum_ticks = 32

    def on_launch(name, pass_count, chain_length, batch_size, _inputs, _profile):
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

    context = _FakeContext(on_launch)
    estimate = latency.estimate_dependency_cost(
        context,  # type: ignore[arg-type]
        _make_kernel("idfLatency16"),  # type: ignore[arg-type]
        _make_kernel("idfLatency64"),  # type: ignore[arg-type]
        warmup_launches=2,
        throttle=ThrottlePolicy(min_clock_ratio=0.75),
    )

    assert estimate.failure_reason is None
    assert estimate.timer_quantum_ns == pytest.approx(32.0)
    assert estimate.cycles_per_call_u16 == pytest.approx(4.5, rel=1e-3)
    assert estimate.cycles_per_call_u64 == pytest.approx(4.125, rel=1e-3)
    assert estimate.cycles_per_call == pytest.approx(4.0, rel=1e-3)


@pytest.mark.parametrize(
    ("ticks_for_length", "expected_reason"),
    [
        (lambda _length: 1000, "growth indistinguishable from noise"),
        (
            lambda length: 1000 + (length if length < 100000 else 3 * length),
            "inconsistent interval slopes",
        ),
    ],
)
def test_estimate_dependency_cost_reports_inconclusive_on_invalid_growth(
    ticks_for_length, expected_reason: str
) -> None:
    clock_hz = 2_000_000_000.0

    def on_launch(_name, _pass_count, chain_length, batch_size, _inputs, _profile):
        ticks = np.full(batch_size, ticks_for_length(chain_length), dtype=np.uint64)
        return ticks, clock_hz

    context = _FakeContext(on_launch)
    estimate = latency.estimate_dependency_cost(
        context,  # type: ignore[arg-type]
        _make_kernel("idfLatency16"),  # type: ignore[arg-type]
        _make_kernel("idfLatency64"),  # type: ignore[arg-type]
        warmup_launches=0,
    )

    assert estimate.cycles_per_call is None
    assert estimate.failure_reason == expected_reason


def test_estimate_dependency_cost_handles_timeout_gracefully(monkeypatch) -> None:
    clock_ticks = iter([0.0, 0.0, 1.0, 2.0])

    def fake_monotonic() -> float:
        return next(clock_ticks, 10.0)

    monkeypatch.setattr(latency._dependency_cost, "monotonic", fake_monotonic)
    monkeypatch.setattr(latency._runner, "monotonic", fake_monotonic)

    def on_launch(_name, _pass_count, _chain_length, batch_size, _inputs, _profile):
        return np.full(batch_size, 64, dtype=np.uint64), None

    context = _FakeContext(on_launch)
    estimate = latency.estimate_dependency_cost(
        context,  # type: ignore[arg-type]
        _make_kernel("idfLatency16"),  # type: ignore[arg-type]
        _make_kernel("idfLatency64"),  # type: ignore[arg-type]
        warmup_launches=0,
        timeout_s=0.5,
    )

    assert estimate.cycles_per_call is None
    assert estimate.failure_reason is not None
    assert "timed out" in estimate.failure_reason
    assert estimate.timer_quantum_ns >= 1.0


# LatencyBenchmark construction and calibration


def test_benchmark_validates_kernel_specs_and_required_unroll_factors() -> None:
    context = _FakeContext(lambda *_: (np.zeros(1, dtype=np.uint64), 2e9))
    metric = _metric_config()

    with pytest.raises(ValueError, match="missing latency kernels"):
        latency.LatencyBenchmark(
            context,  # type: ignore[arg-type]
            _make_kernels((1, 2, 4)),  # type: ignore[arg-type]
            metric,
        )

    bad_spec = KernelSpec((KernelArgument("wrong", "uint32", False),))
    with pytest.raises(ValueError, match="latency protocol"):
        latency.LatencyBenchmark(
            context,  # type: ignore[arg-type]
            _make_kernels((1, 2, 4, 8), spec=bad_spec),  # type: ignore[arg-type]
            metric,
        )

    mixed = _make_kernels((1, 2, 4, 8))
    mixed[8] = _make_kernel("expfLatency8", _latency_spec("double"))
    with pytest.raises(ValueError, match="same kernel spec"):
        latency.LatencyBenchmark(
            context,  # type: ignore[arg-type]
            mixed,  # type: ignore[arg-type]
            metric,
        )


def test_calibrate_workload_skips_probes_in_fixed_mode() -> None:
    context = _FakeContext(lambda *_: (np.zeros(1, dtype=np.uint64), 2e9))
    metric = _metric_config(
        batch=LatencyBatchConfig(
            min_size=16, max_size=16, min_duration_ms=2.0, max_duration_ms=10.0
        ),
        chain=LatencyChainConfig(
            unroll_factors=[4],
            pass_count=2,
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
        context,  # type: ignore[arg-type]
        _make_kernels((4,)),  # type: ignore[arg-type]
        metric,
    )
    pilot = _input_generator().batch(8)

    calibration = benchmark.calibrate_workload(pilot, timer_quantum_ns=32.0)

    assert context.launches == []
    assert calibration.unroll_factor == 4
    assert calibration.pass_count == 2
    assert calibration.chain_length == 512
    assert calibration.batch_size == 16


@pytest.mark.parametrize(
    ("cycles_by_unroll", "expected_unroll"),
    [
        # 4 and 8 are within 0.5% tie tolerance -> prefer 4 to avoid I-cache bloat.
        ({1: 24.0, 2: 21.0, 4: 20.05, 8: 20.00}, 4),
        # 8 beats 4 by > 0.5% -> select 8.
        ({1: 24.0, 2: 21.5, 4: 20.5, 8: 20.0}, 8),
        # 2 is clearly fastest (e.g. large body spilling I-cache at 4 and 8).
        ({1: 55.0, 2: 50.0, 4: 60.0, 8: 75.0}, 2),
    ],
)
def test_calibrate_workload_selects_unroll_chain_and_batch_size(
    cycles_by_unroll: dict[int, float], expected_unroll: int
) -> None:
    clock_hz = 2_000_000_000.0

    def on_launch(name, _pass_count, chain_length, batch_size, _inputs, _profile):
        unroll = int(name.removeprefix("expfLatency"))
        chain_step_ns = cycles_by_unroll[unroll] * (1e9 / clock_hz)
        fixed_cost_ns = 15.0
        ticks = np.full(
            batch_size,
            round(fixed_cost_ns + chain_step_ns * chain_length),
            dtype=np.uint64,
        )
        return ticks, clock_hz

    context = _FakeContext(on_launch)
    metric = _metric_config(
        estimation=EstimationConfig(
            min_observations=2048,
            max_observations=32768,
            confidence_level=0.95,
            max_relative_error_of_mean=0.015,
        )
    )
    benchmark = latency.LatencyBenchmark(
        context,  # type: ignore[arg-type]
        _make_kernels(),  # type: ignore[arg-type]
        metric,
    )
    pilot = _input_generator().batch(16)

    calibration = benchmark.calibrate_workload(pilot, timer_quantum_ns=32.0)

    assert calibration.unroll_factor == expected_unroll
    assert (
        metric.chain.min_length <= calibration.chain_length <= metric.chain.max_length
    )
    assert calibration.chain_length & (calibration.chain_length - 1) == 0
    assert metric.batch.min_size <= calibration.batch_size <= metric.batch.max_size
    assert calibration.batch_size & (calibration.batch_size - 1) == 0
    assert metric.estimation.min_observations % calibration.batch_size == 0
    assert calibration.chain_step_ns == pytest.approx(
        cycles_by_unroll[expected_unroll] * (1e9 / clock_hz), rel=1e-2
    )
    assert calibration.fixed_cost_ns == pytest.approx(15.0, abs=1.0)


def test_calibrate_workload_falls_back_to_time_units_when_probe_clock_is_missing() -> (
    None
):
    clock_hz = 2_000_000_000.0

    def on_launch(name, _pass_count, chain_length, batch_size, _inputs, _profile):
        unroll = int(name.removeprefix("expfLatency"))
        # Unroll 1 is slower (15 ns/call) than unroll 4 (10 ns/call), but lacks
        # clock profiling. Falling back to ns/call across all candidates avoids
        # comparing unroll 1 in ns/call (15) against unroll 4 in cycles/call (20).
        chain_step_ns = 15.0 if unroll == 1 else 10.0
        ticks = np.full(
            batch_size, round(chain_step_ns * chain_length), dtype=np.uint64
        )
        return ticks, (None if unroll == 1 else clock_hz)

    context = _FakeContext(on_launch)
    metric = _metric_config(
        chain=replace(_metric_config().chain, unroll_factors=[1, 4]),
        throttle=ThrottleConfig(min_clock_ratio=0.0, initial_delay_s=0.0),
    )
    benchmark = latency.LatencyBenchmark(
        context,  # type: ignore[arg-type]
        _make_kernels((1, 4)),  # type: ignore[arg-type]
        metric,
    )

    calibration = benchmark.calibrate_workload(
        _input_generator().batch(8), timer_quantum_ns=32.0
    )

    assert calibration.unroll_factor == 4


# Batch execution, buffer reuse, and throttling


def test_measure_batch_reuses_buffers_and_retries_throttled_launches(
    monkeypatch,
) -> None:
    sleep_mock = Mock()
    monkeypatch.setattr(latency._runner, "sleep", sleep_mock)

    clocks = iter([1_000_000_000.0, None, 2_000_000_000.0, 2_000_000_000.0])

    def on_launch(_name, _pass_count, chain_length, batch_size, _inputs, _profile):
        ticks = np.full(batch_size, chain_length * 10, dtype=np.uint64)
        return ticks, next(clocks)

    context = _FakeContext(on_launch)
    metric = _metric_config(
        throttle=ThrottleConfig(min_clock_ratio=0.75, initial_delay_s=0.01)
    )
    benchmark = latency.LatencyBenchmark(
        context,  # type: ignore[arg-type]
        _make_kernels(),  # type: ignore[arg-type]
        metric,
    )
    generator = _input_generator()

    ticks_large, clock_large = benchmark.measure_batch(
        generator.batch(16),
        unroll_factor=4,
        pass_count=2,
        chain_length=64,
        require_clock=True,
    )
    created_after_first = len(context.created_buffers)

    ticks_small, clock_small = benchmark.measure_batch(
        generator.batch(8),
        unroll_factor=4,
        pass_count=2,
        chain_length=64,
        require_clock=True,
    )

    assert ticks_large.shape == (16,)
    assert ticks_small.shape == (8,)
    assert clock_large == 2_000_000_000.0
    assert clock_small == 2_000_000_000.0
    assert sleep_mock.call_count == 2
    assert len(context.created_buffers) == created_after_first


# Sequential sampling and TOST stationarity


def test_collector_and_checker_converge_at_first_stage_for_low_variance_workload() -> (
    None
):
    clock_hz = 2_000_000_000.0

    def on_launch(_name, _pass_count, chain_length, _batch_size, input_values, _prof):
        chain_step_ns = 10.0 + 0.05 * np.abs(input_values[0].astype(np.float64))
        ticks = np.round(chain_step_ns * chain_length).astype(np.uint64)
        return ticks, clock_hz

    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        pass_count=2,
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
        _FakeContext(on_launch),  # type: ignore[arg-type]
        _make_kernels(),  # type: ignore[arg-type]
        _metric_config(),
    )

    _, sampling_inputs, stationarity_inputs = _input_generator(seed=99).spawn(3)
    latency_collector = benchmark.create_collector(
        calibration, sampling_inputs, dependency_cost=dependency_cost
    )
    while not latency_collector.is_finished:
        latency_collector.measure_next_batch()

    stationarity_checker = benchmark.create_stationarity_checker(
        calibration, stationarity_inputs, dependency_cost=dependency_cost
    )
    while not stationarity_checker.is_finished:
        stationarity_checker.measure_next_round()

    measurement = latency_collector.build_measurement(stationarity_checker.result)

    # Stopped at Stage 1 (min_observations = 64 -> 4 batches of 16).
    assert measurement.elapsed_ticks.size == 64
    assert measurement.num_batches == 4
    assert (
        measurement.stationarity.status is latency.LatencyStationarityStatus.STATIONARY
    )
    assert measurement.stationarity.rounds_completed == 16
    assert [c.name for c in measurement.stationarity.contrasts] == [
        "2x_chain",
        "plus_1_pass",
    ]


def test_collector_expands_stages_when_variance_is_high() -> None:
    clock_hz = 2_000_000_000.0

    def on_launch(_name, _pass_count, chain_length, _batch_size, input_values, _prof):
        # High bimodal latency variance across x -> cannot converge at stage 1 (16 obs).
        chain_step_ns = np.where(input_values[0] >= 0.0, 20.0, 10.0)
        ticks = np.round(chain_step_ns * chain_length).astype(np.uint64)
        return ticks, clock_hz

    metric = _metric_config(
        chain=replace(_metric_config().chain, discount_dependency_cost=False),
        estimation=EstimationConfig(
            min_observations=16,
            max_observations=64,
            confidence_level=0.95,
            max_relative_error_of_mean=0.01,
        ),
    )
    benchmark = latency.LatencyBenchmark(
        _FakeContext(on_launch),  # type: ignore[arg-type]
        _make_kernels(),  # type: ignore[arg-type]
        metric,
    )
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        pass_count=2,
        chain_length=512,
        batch_size=16,
        timer_quantum_ns=32.0,
    )
    latency_collector = benchmark.create_collector(
        calibration, _input_generator(seed=7)
    )
    while not latency_collector.is_finished:
        latency_collector.measure_next_batch()

    measurement = latency_collector.build_measurement(
        latency.LatencyStationarityResult(
            status=latency.LatencyStationarityStatus.DISABLED,
            rounds_completed=0,
        )
    )

    assert measurement.elapsed_ticks.size == 64
    assert measurement.num_batches == 4


def test_collector_preserves_contiguous_input_prefix_across_non_dividing_batches() -> (
    None
):
    observed_inputs: list[np.ndarray] = []

    def on_launch(_name, _pass_count, chain_length, _batch_size, input_values, _prof):
        observed_inputs.append(input_values[0].copy())
        chain_step_ns = np.where(input_values[0] >= 0.0, 20.0, 10.0)
        return np.round(chain_step_ns * chain_length).astype(np.uint64), 2e9

    metric = _metric_config(
        estimation=EstimationConfig(
            min_observations=16,
            max_observations=32,
            confidence_level=0.95,
            max_relative_error_of_mean=0.01,
        ),
    )
    benchmark = latency.LatencyBenchmark(
        _FakeContext(on_launch),  # type: ignore[arg-type]
        _make_kernels(),  # type: ignore[arg-type]
        metric,
    )
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        pass_count=2,
        chain_length=512,
        batch_size=10,
        timer_quantum_ns=32.0,
    )
    latency_collector = benchmark.create_collector(
        calibration,
        _input_generator(seed=123),
    )
    while not latency_collector.is_finished:
        latency_collector.measure_next_batch()

    expected = _input_generator(seed=123).batch(32).inputs["x"]
    np.testing.assert_array_equal(np.concatenate(observed_inputs), expected)


def test_stationarity_checker_detects_drift_and_uses_latin_square_order() -> None:
    clock_hz = 2_000_000_000.0
    observed_configs: list[tuple[int, int]] = []

    def on_launch(_name, pass_count, chain_length, batch_size, _inputs, _profile):
        observed_configs.append((pass_count, chain_length))
        # Inject 10% drift when chain_length doubles (e.g. unamortized fixed cost).
        chain_step_ns = 10.0 if chain_length == 512 else 11.0
        ticks = np.full(
            batch_size, round(chain_step_ns * chain_length), dtype=np.uint64
        )
        return ticks, clock_hz

    metric = _metric_config(
        chain=LatencyChainConfig(
            unroll_factors=[4],
            pass_count=2,
            min_length=512,
            max_length=512,
            min_pass_duration_us=32.0,
            max_pass_duration_us=200.0,
            max_fixed_cost_ratio=0.002,
            max_quantization_error=0.001,
            discount_dependency_cost=False,
        ),
    )
    context = _FakeContext(on_launch)
    benchmark = latency.LatencyBenchmark(
        context,  # type: ignore[arg-type]
        _make_kernels((4,)),  # type: ignore[arg-type]
        metric,
    )
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        pass_count=2,
        chain_length=512,
        batch_size=16,
        timer_quantum_ns=32.0,
    )
    stationarity_checker = benchmark.create_stationarity_checker(
        calibration,
        _input_generator(),
    )
    while not stationarity_checker.is_finished:
        stationarity_checker.measure_next_round()

    assert (
        stationarity_checker.result.status
        is latency.LatencyStationarityStatus.DRIFT_DETECTED
    )
    assert stationarity_checker.result.rounds_completed == 16
    # Verify cyclic Latin Square order on the first 3 rounds (3 configs per round).
    assert observed_configs[0:3] == [(2, 512), (2, 1024), (3, 512)]
    assert observed_configs[3:6] == [(2, 1024), (3, 512), (2, 512)]
    assert observed_configs[6:9] == [(3, 512), (2, 512), (2, 1024)]


# Analysis


def test_analyze_applies_dependency_cost_discount_and_computes_statistics() -> None:
    device = _device_info(timer_hz=1_000_000_000)
    calibration = latency.LatencyCalibration(
        unroll_factor=4,
        pass_count=2,
        chain_length=100,
        batch_size=4,
        timer_quantum_ns=32.0,
    )
    measurement = latency.LatencyMeasurement(
        domain="core",
        device_info=device,
        calibration=calibration,
        elapsed_ticks=np.array([1000, 1100, 1200, 1300], dtype=np.uint64),
        clock_frequencies_hz=np.full(4, 2_000_000_000.0, dtype=np.float64),
        num_batches=1,
        stage_alpha=0.025,
        stationarity=latency.LatencyStationarityResult(
            status=latency.LatencyStationarityStatus.STATIONARY,
            rounds_completed=16,
        ),
    )
    dependency_cost = latency.DependencyCostEstimate(
        lengths=(8192, 32768, 131072),
        timer_quantum_ns=32.0,
        cycles_per_call=4.0,
    )

    result = latency.analyze(
        measurement,
        dependency_cost=dependency_cost,
        should_discount_dependency_cost=True,
    )

    np.testing.assert_allclose(result.latencies, [8.0, 9.0, 10.0, 11.0])
    assert result.mean == pytest.approx(9.5)
    assert result.stdev == pytest.approx(float(np.std([8.0, 9.0, 10.0, 11.0], ddof=1)))
    assert result.min == pytest.approx(8.0)
    assert result.max == pytest.approx(11.0)
    assert result.num_observations == 4
    assert result.standard_error_of_mean == pytest.approx(result.stdev / sqrt(4))
    assert result.relative_error_of_mean > 0.0
    assert result.mean_clock_hz == pytest.approx(2_000_000_000.0)
    assert result.mean_dependency_cost_discount == pytest.approx(2.0)
    assert result.dependency_cost_skip_reason is None


@pytest.mark.parametrize(
    ("should_discount", "dependency_cost", "clocks", "expected_reason"),
    [
        (
            False,
            latency.DependencyCostEstimate((8192,), 32.0, 4.0),
            np.full(4, 2e9),
            "discount disabled",
        ),
        (
            True,
            latency.DependencyCostEstimate((8192,), 32.0, None, failure_reason="noisy"),
            np.full(4, 2e9),
            "calibration inconclusive",
        ),
        (
            True,
            latency.DependencyCostEstimate((8192,), 32.0, 4.0),
            None,
            "incomplete launch clocks",
        ),
    ],
)
def test_analyze_records_dependency_cost_skip_reason(
    should_discount: bool,
    dependency_cost: latency.DependencyCostEstimate,
    clocks: np.ndarray | None,
    expected_reason: str,
) -> None:
    measurement = latency.LatencyMeasurement(
        domain="core",
        device_info=_device_info(),
        calibration=latency.LatencyCalibration(
            unroll_factor=4,
            pass_count=2,
            chain_length=100,
            batch_size=4,
            timer_quantum_ns=32.0,
        ),
        elapsed_ticks=np.array([1000, 1100, 1200, 1300], dtype=np.uint64),
        clock_frequencies_hz=clocks,
        num_batches=1,
        stage_alpha=0.05,
        stationarity=latency.LatencyStationarityResult(
            status=latency.LatencyStationarityStatus.DISABLED,
            rounds_completed=0,
        ),
    )

    result = latency.analyze(
        measurement,
        dependency_cost=dependency_cost,
        should_discount_dependency_cost=should_discount,
    )

    assert result.mean == pytest.approx(11.5)
    assert result.mean_dependency_cost_discount is None
    assert result.dependency_cost_skip_reason == expected_reason
