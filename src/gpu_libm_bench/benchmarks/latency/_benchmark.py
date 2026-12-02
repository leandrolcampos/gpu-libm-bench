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

"""Latency benchmark interface."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import LatencyChainConfig, LatencyConfig
from gpu_libm_bench.devices import DeviceContext, DeviceInfo, DeviceKernel
from gpu_libm_bench.kernels import KernelKind

from .._statistics import compute_trimmed_mean
from .._throttle import ThrottlePolicy
from ._calibration import (
    LatencyCalibration,
    select_batch_size,
    select_chain_length,
    select_unroll_factor,
    validate_chain_length,
)
from ._dependency_cost import DependencyCostEstimate
from ._measurement import LatencyCollector
from ._observations import DependencyCostDiscount
from ._runner import KernelRunner, check_deadline
from ._stationarity import LatencyStationarityChecker

_PROBE_SHORT_LENGTH = 64
_PROBE_MEDIUM_LENGTH = 512
_PROBE_LONG_LENGTH = 2048


@dataclass(frozen=True, slots=True)
class _UnrollProbe:
    short_times_ns: NDArray[np.float64]
    long_times_ns: NDArray[np.float64]
    mean_chain_step_ns: float
    mean_chain_step_cycles: float | None


class LatencyBenchmark:
    def __init__(
        self,
        context: DeviceContext,
        kernels: Mapping[int, DeviceKernel],
        *,
        dependency_cost: DependencyCostEstimate | None = None,
        config: LatencyConfig,
    ) -> None:
        validate_latency_config(config)

        missing = [
            factor for factor in config.chain.unroll_factors if factor not in kernels
        ]
        if missing:
            raise ValueError(f"missing latency kernels for unroll factors: {missing}")

        first_spec = kernels[config.chain.unroll_factors[0]].spec
        for factor in config.chain.unroll_factors[1:]:
            if kernels[factor].spec != first_spec:
                raise ValueError("all latency kernels must share the same kernel spec")

        runner = KernelRunner(
            context,
            first_spec,
            throttle=ThrottlePolicy.from_config(config.throttle),
        )
        max_allowed_length = (
            runner.max_chain_length // 2
            if config.stationarity_check.enabled
            else runner.max_chain_length
        )
        if config.chain.max_length > max_allowed_length:
            raise ValueError(
                f"metric.chain.max_length must be at most {max_allowed_length}"
            )

        self._runner = runner
        self._kernels = {
            factor: kernels[factor] for factor in config.chain.unroll_factors
        }
        self._discount = _resolve_dependency_discount(
            enabled=config.chain.discount_dependency_cost,
            dependency_cost=dependency_cost,
        )
        self._config = config

    @property
    def device_info(self) -> DeviceInfo:
        return self._runner.device_info

    @property
    def config(self) -> LatencyConfig:
        return self._config

    @property
    def is_fixed_workload(self) -> bool:
        chain = self._config.chain
        batch = self._config.batch
        return (
            len(chain.unroll_factors) == 1
            and chain.min_length == chain.max_length
            and batch.min_size == batch.max_size
        )

    def calibrate_workload(
        self,
        pilot_batch: inputs.InputBatch,
        *,
        timer_quantum_ns: float,
        deadline: float,
    ) -> LatencyCalibration:
        chain = self._config.chain
        batch_config = self._config.batch
        check_deadline(deadline, pilot_batch.domain)

        if self.is_fixed_workload:
            return LatencyCalibration(
                unroll_factor=chain.unroll_factors[0],
                pass_count=chain.pass_count,
                chain_length=chain.min_length,
                batch_size=batch_config.min_size,
                timer_quantum_ns=timer_quantum_ns,
            )

        self.warmup(
            pilot_batch[:1],
            unroll_factor=chain.unroll_factors[0],
            pass_count=chain.pass_count,
            chain_length=min(_PROBE_SHORT_LENGTH, self._aligned_probe_max()),
            launches=self._config.warmup.initial_launches,
            deadline=deadline,
        )

        if len(chain.unroll_factors) == 1 and chain.min_length == chain.max_length:
            return self._calibrate_batch_only(
                pilot_batch, timer_quantum_ns=timer_quantum_ns, deadline=deadline
            )

        short_length, long_length, probes = self._probe_unroll_factors(
            pilot_batch, deadline=deadline
        )
        selected_unroll = _select_probed_unroll_factor(
            probes,
            domain=pilot_batch.domain,
            short_length=short_length,
            long_length=long_length,
        )
        (
            chain_step_low_ns,
            chain_step_median_ns,
            chain_step_high_ns,
            fixed_cost_high_ns,
        ) = _compute_probe_quantiles(
            probes[selected_unroll],
            domain=pilot_batch.domain,
            unroll_factor=selected_unroll,
            short_length=short_length,
            long_length=long_length,
        )

        chain_length = (
            chain.min_length
            if chain.min_length == chain.max_length
            else select_chain_length(
                chain_step_low_ns=chain_step_low_ns,
                chain_step_high_ns=chain_step_high_ns,
                fixed_cost_high_ns=fixed_cost_high_ns,
                timer_quantum_ns=timer_quantum_ns,
                min_length=_aligned_minimum(chain.min_length, selected_unroll),
                max_length=_aligned_maximum(chain.max_length, selected_unroll),
                min_pass_duration_us=chain.min_pass_duration_us,
                max_pass_duration_us=chain.max_pass_duration_us,
                max_fixed_cost_ratio=chain.max_fixed_cost_ratio,
                max_quantization_error=chain.max_quantization_error,
            )
        )
        batch_size = self._select_batch_size(chain_step_median_ns, chain_length)

        return LatencyCalibration(
            unroll_factor=selected_unroll,
            pass_count=chain.pass_count,
            chain_length=chain_length,
            batch_size=batch_size,
            timer_quantum_ns=timer_quantum_ns,
            chain_step_ns=chain_step_median_ns,
            fixed_cost_ns=fixed_cost_high_ns,
        )

    def warmup(
        self,
        batch: inputs.InputBatch,
        *,
        unroll_factor: int,
        pass_count: int,
        chain_length: int,
        launches: int,
        deadline: float,
    ) -> None:
        validate_chain_length(unroll_factor=unroll_factor, chain_length=chain_length)
        self._runner.warmup(
            self._kernels[unroll_factor],
            batch,
            pass_count=pass_count,
            chain_length=chain_length,
            launches=launches,
            deadline=deadline,
        )

    def create_collector(
        self,
        calibration: LatencyCalibration,
        input_generator: inputs.InputGenerator,
    ) -> LatencyCollector:
        return LatencyCollector(
            self._runner,
            self._kernels[calibration.unroll_factor],
            calibration=calibration,
            input_generator=input_generator,
            discount=self._discount,
            config=self._config.collection,
        )

    def create_stationarity_checker(
        self,
        calibration: LatencyCalibration,
        input_generator: inputs.InputGenerator,
    ) -> LatencyStationarityChecker:
        return LatencyStationarityChecker(
            self._runner,
            self._kernels[calibration.unroll_factor],
            calibration=calibration,
            input_generator=input_generator,
            discount=self._discount,
            config=self._config.stationarity_check,
        )

    def _measure_batch(
        self,
        batch: inputs.InputBatch,
        *,
        unroll_factor: int,
        pass_count: int,
        chain_length: int,
        deadline: float,
        require_clock: bool = False,
    ) -> tuple[NDArray[np.uint64], float | None]:
        validate_chain_length(unroll_factor=unroll_factor, chain_length=chain_length)
        return self._runner.measure_batch(
            self._kernels[unroll_factor],
            batch,
            pass_count=pass_count,
            chain_length=chain_length,
            deadline=deadline,
            require_clock=require_clock,
        )

    def _calibrate_batch_only(
        self,
        pilot_batch: inputs.InputBatch,
        *,
        timer_quantum_ns: float,
        deadline: float,
    ) -> LatencyCalibration:
        chain = self._config.chain
        unroll_factor = chain.unroll_factors[0]
        chain_length = chain.min_length
        ticks, _ = self._measure_batch(
            pilot_batch,
            unroll_factor=unroll_factor,
            pass_count=chain.pass_count,
            chain_length=chain_length,
            deadline=deadline,
        )
        chain_step_ns = float(
            np.median(self.device_info.timer_info.to_ns(ticks)) / chain_length
        )
        if not isfinite(chain_step_ns) or chain_step_ns <= 0.0:
            raise RuntimeError(
                f"latency calibration for {pilot_batch.domain!r}: invalid batch "
                f"duration per call ({chain_step_ns} ns) at chain length {chain_length}"
            )
        return LatencyCalibration(
            unroll_factor=unroll_factor,
            pass_count=chain.pass_count,
            chain_length=chain_length,
            batch_size=self._select_batch_size(chain_step_ns, chain_length),
            timer_quantum_ns=timer_quantum_ns,
            chain_step_ns=chain_step_ns,
        )

    def _select_batch_size(self, chain_step_ns: float, chain_length: int) -> int:
        batch_config = self._config.batch
        if batch_config.min_size == batch_config.max_size:
            return batch_config.min_size
        return select_batch_size(
            chain_step_ns=chain_step_ns,
            pass_count=self._config.chain.pass_count,
            chain_length=chain_length,
            min_size=batch_config.min_size,
            max_size=min(
                batch_config.max_size, self._config.collection.min_observations
            ),
            min_duration_ms=batch_config.min_duration_ms,
            max_duration_ms=batch_config.max_duration_ms,
        )

    def _aligned_probe_max(self) -> int:
        chain = self._config.chain
        return _aligned_maximum(chain.max_length, max(chain.unroll_factors))

    def _select_probe_long_length(
        self,
        short_times_ns: NDArray[np.float64],
        *,
        short_length: int,
        medium_length: int,
    ) -> int:
        chain = self._config.chain
        candidate_long = min(_PROBE_LONG_LENGTH, self._aligned_probe_max())
        projected_long_ns = float(np.median(short_times_ns)) * (
            candidate_long / short_length
        )
        if (
            candidate_long > medium_length
            and projected_long_ns <= 1e3 * chain.max_pass_duration_us
        ):
            return candidate_long
        return medium_length

    def _probe_unroll_factors(
        self, pilot_batch: inputs.InputBatch, *, deadline: float
    ) -> tuple[int, int, dict[int, _UnrollProbe]]:
        chain = self._config.chain
        alignment = max(chain.unroll_factors)
        probe_max = self._aligned_probe_max()
        short_length = min(
            _PROBE_SHORT_LENGTH, probe_max // (2 * alignment) * alignment
        )
        medium_length = min(_PROBE_MEDIUM_LENGTH, probe_max)
        timer_info = self.device_info.timer_info
        timer_hz = timer_info.frequency_hz
        long_length: int | None = None
        probes: dict[int, _UnrollProbe] = {}

        for unroll_factor in chain.unroll_factors:
            short_ticks, short_clock_hz = self._measure_batch(
                pilot_batch,
                unroll_factor=unroll_factor,
                pass_count=chain.pass_count,
                chain_length=short_length,
                deadline=deadline,
            )
            short_times_ns = timer_info.to_ns(short_ticks)
            if long_length is None:
                long_length = self._select_probe_long_length(
                    short_times_ns,
                    short_length=short_length,
                    medium_length=medium_length,
                )
            long_ticks, long_clock_hz = self._measure_batch(
                pilot_batch,
                unroll_factor=unroll_factor,
                pass_count=chain.pass_count,
                chain_length=long_length,
                deadline=deadline,
            )
            long_times_ns = timer_info.to_ns(long_ticks)

            length_delta = long_length - short_length
            mean_chain_step_ns = compute_trimmed_mean(
                (long_times_ns - short_times_ns) / length_delta
            )
            mean_chain_step_cycles: float | None = None
            if short_clock_hz is not None and long_clock_hz is not None:
                short_cycles = short_ticks * (short_clock_hz / timer_hz)
                long_cycles = long_ticks * (long_clock_hz / timer_hz)
                mean_chain_step_cycles = compute_trimmed_mean(
                    (long_cycles - short_cycles) / length_delta
                )
            probes[unroll_factor] = _UnrollProbe(
                short_times_ns=short_times_ns,
                long_times_ns=long_times_ns,
                mean_chain_step_ns=mean_chain_step_ns,
                mean_chain_step_cycles=mean_chain_step_cycles,
            )

        assert long_length is not None
        return short_length, long_length, probes


def validate_latency_config(config: LatencyConfig) -> None:
    _require_positive(config.case_timeout_s, "metric.case_timeout_s")

    batch = config.batch
    if batch.min_size < 1:
        raise ValueError("metric.batch.min_size must be at least 1")
    if batch.max_size < batch.min_size:
        raise ValueError("metric.batch.max_size must be >= metric.batch.min_size")
    _require_positive(batch.min_duration_ms, "metric.batch.min_duration_ms")
    if (
        not isfinite(batch.max_duration_ms)
        or batch.max_duration_ms < batch.min_duration_ms
    ):
        raise ValueError(
            "metric.batch.max_duration_ms must be finite and >= "
            "metric.batch.min_duration_ms"
        )

    _validate_chain_config(config.chain)

    collection = config.collection
    if collection.min_observations < 2:
        raise ValueError("metric.collection.min_observations must be at least 2")
    if collection.max_observations < collection.min_observations:
        raise ValueError(
            "metric.collection.max_observations must be >= "
            "metric.collection.min_observations"
        )
    _require_open_unit_interval(
        collection.confidence_level, "metric.collection.confidence_level"
    )
    _require_positive(
        collection.max_relative_error_of_mean,
        "metric.collection.max_relative_error_of_mean",
    )

    stationarity_check = config.stationarity_check
    _require_open_unit_interval(
        stationarity_check.confidence_level,
        "metric.stationarity_check.confidence_level",
    )
    _require_positive(
        stationarity_check.relative_tolerance,
        "metric.stationarity_check.relative_tolerance",
    )

    if config.warmup.initial_launches < 0:
        raise ValueError("metric.warmup.initial_launches must be nonnegative")
    if config.warmup.between_kernel_launches < 0:
        raise ValueError("metric.warmup.between_kernel_launches must be nonnegative")

    ThrottlePolicy.from_config(config.throttle)


def _validate_chain_config(chain: LatencyChainConfig) -> None:
    valid_unroll_factors = KernelKind.LATENCY.unroll_factors
    if (
        not chain.unroll_factors
        or len(set(chain.unroll_factors)) != len(chain.unroll_factors)
        or any(factor not in valid_unroll_factors for factor in chain.unroll_factors)
    ):
        raise ValueError(
            "metric.chain.unroll_factors must be a nonempty list of unique "
            f"values in {valid_unroll_factors}"
        )
    if chain.pass_count < 1:
        raise ValueError("metric.chain.pass_count must be at least 1")
    if chain.min_length < 1:
        raise ValueError("metric.chain.min_length must be at least 1")
    if chain.max_length < chain.min_length:
        raise ValueError("metric.chain.max_length must be >= metric.chain.min_length")
    alignment = max(chain.unroll_factors)
    needs_probes = len(chain.unroll_factors) > 1 or chain.min_length < chain.max_length
    if needs_probes and chain.max_length < 2 * alignment:
        raise ValueError("metric.chain.max_length must allow two aligned probe lengths")
    if _aligned_minimum(chain.min_length, alignment) > chain.max_length:
        raise ValueError(
            "metric.chain length range must contain a multiple of the largest "
            "unroll factor"
        )
    _require_positive(chain.min_pass_duration_us, "metric.chain.min_pass_duration_us")
    if (
        not isfinite(chain.max_pass_duration_us)
        or chain.max_pass_duration_us < chain.min_pass_duration_us
    ):
        raise ValueError(
            "metric.chain.max_pass_duration_us must be finite and >= "
            "metric.chain.min_pass_duration_us"
        )
    _require_open_unit_interval(
        chain.max_fixed_cost_ratio, "metric.chain.max_fixed_cost_ratio"
    )
    _require_open_unit_interval(
        chain.max_quantization_error, "metric.chain.max_quantization_error"
    )


def _resolve_dependency_discount(
    *,
    enabled: bool,
    dependency_cost: DependencyCostEstimate | None,
) -> DependencyCostDiscount:
    if not enabled:
        return DependencyCostDiscount(skip_reason="discount disabled")
    if dependency_cost is None:
        return DependencyCostDiscount(skip_reason="dependency cost unavailable")
    if dependency_cost.cycles_per_call is None:
        return DependencyCostDiscount(skip_reason="calibration inconclusive")
    return DependencyCostDiscount(dependency_cost.cycles_per_call)


def _select_probed_unroll_factor(
    probes: Mapping[int, _UnrollProbe],
    *,
    domain: str,
    short_length: int,
    long_length: int,
) -> int:
    scores = _score_unroll_probes(probes)
    valid_factors = [
        factor for factor, score in scores.items() if isfinite(score) and score > 0.0
    ]
    if not valid_factors:
        raise RuntimeError(
            f"latency calibration for {domain!r}: no unroll factor "
            f"has a finite positive mean slope at lengths "
            f"{short_length}, {long_length}"
        )
    return select_unroll_factor(valid_factors, scores)


def _compute_probe_quantiles(
    probe: _UnrollProbe,
    *,
    domain: str,
    unroll_factor: int,
    short_length: int,
    long_length: int,
) -> tuple[float, float, float, float]:
    slopes = (probe.long_times_ns - probe.short_times_ns) / (long_length - short_length)
    valid = np.isfinite(slopes) & (slopes > 0.0)
    invalid_count = slopes.size - np.count_nonzero(valid)
    max_invalid = (slopes.size - 1) // 10
    if invalid_count > max_invalid:
        raise RuntimeError(
            f"latency calibration for {domain!r}, U={unroll_factor}, "
            f"lengths {short_length}, {long_length}: {invalid_count} of "
            f"{slopes.size} slopes invalid for Q0.10 (maximum {max_invalid})"
        )
    # Preserve pilot ranks. All placeholders lie below both Q0.10 endpoints.
    chain_step_low_ns, chain_step_median_ns, chain_step_high_ns = np.quantile(
        np.where(valid, slopes, 0.0), [0.10, 0.50, 0.90]
    ).tolist()
    fixed_costs_ns = np.maximum(
        0.0, probe.short_times_ns[valid] - slopes[valid] * short_length
    )
    fixed_cost_high_ns = float(np.quantile(fixed_costs_ns, 0.90))
    return (
        chain_step_low_ns,
        chain_step_median_ns,
        chain_step_high_ns,
        fixed_cost_high_ns,
    )


def _aligned_minimum(length: int, factor: int) -> int:
    return length + (-length % factor)


def _aligned_maximum(length: int, factor: int) -> int:
    return length // factor * factor


def _score_unroll_probes(probes: Mapping[int, _UnrollProbe]) -> dict[int, float]:
    # Score all candidates in a consistent unit: cycles/call when every
    # probe has a valid launch clock, otherwise ns/call.
    use_cycles = all(
        probe.mean_chain_step_cycles is not None for probe in probes.values()
    )
    return {
        factor: (
            probe.mean_chain_step_cycles
            if use_cycles and probe.mean_chain_step_cycles is not None
            else probe.mean_chain_step_ns
        )
        for factor, probe in probes.items()
    }


def _require_positive(value: float, name: str) -> None:
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _require_open_unit_interval(value: float, name: str) -> None:
    if not isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1")
