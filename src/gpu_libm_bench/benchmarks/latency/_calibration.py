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

"""Workload calibration for unroll factor, chain length, and batch size."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, floor, isfinite, log, sqrt

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import LatencyChainConfig, LatencyConfig
from gpu_libm_bench.devices import DeviceKernel

from .._statistics import compute_trimmed_mean
from ._runner import KernelRunner, check_deadline

_UNROLL_TIE_TOLERANCE = 1.005
_SHORT_CHAIN_LENGTH_FOR_PROBES = 64
_MEDIUM_CHAIN_LENGTH_FOR_PROBES = 512
_LONG_CHAIN_LENGTH_FOR_PROBES = 2048


@dataclass(frozen=True, slots=True, kw_only=True)
class LatencyCalibration:
    unroll_factor: int
    pass_count: int
    chain_length: int
    batch_size: int
    timer_quantum_ns: float
    chain_step_ns: float | None = None
    fixed_cost_ns: float | None = None

    def __post_init__(self) -> None:
        if self.pass_count <= 0:
            raise ValueError("pass_count must be positive")
        validate_chain_length(
            unroll_factor=self.unroll_factor, chain_length=self.chain_length
        )
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not isfinite(self.timer_quantum_ns) or self.timer_quantum_ns <= 0.0:
            raise ValueError("timer_quantum_ns must be finite and positive")
        if self.chain_step_ns is not None and (
            not isfinite(self.chain_step_ns) or self.chain_step_ns <= 0.0
        ):
            raise ValueError("chain_step_ns must be finite and positive")
        if self.fixed_cost_ns is not None and (
            not isfinite(self.fixed_cost_ns) or self.fixed_cost_ns < 0.0
        ):
            raise ValueError("fixed_cost_ns must be finite and nonnegative")


# ===----------------------------------------------------------------------=== #
# Workload calibration
# ===----------------------------------------------------------------------=== #


def calibrate_workload(
    runner: KernelRunner,
    kernels: Mapping[int, DeviceKernel],
    pilot_batch: inputs.InputBatch,
    *,
    timer_quantum_ns: float,
    config: LatencyConfig,
    deadline: float,
) -> LatencyCalibration:
    chain = config.chain
    batch_config = config.batch
    check_deadline(deadline, pilot_batch.domain)

    if is_fixed_workload(config):
        return LatencyCalibration(
            unroll_factor=chain.unroll_factors[0],
            pass_count=chain.pass_count,
            chain_length=chain.min_length,
            batch_size=batch_config.min_size,
            timer_quantum_ns=timer_quantum_ns,
        )

    warmup_unroll = min(chain.unroll_factors)
    warmup_chain_length = min(
        _SHORT_CHAIN_LENGTH_FOR_PROBES, _max_chain_length_for_probes(chain)
    )
    validate_chain_length(unroll_factor=warmup_unroll, chain_length=warmup_chain_length)
    runner.warmup(
        kernels[warmup_unroll],
        pilot_batch[:1],
        pass_count=chain.pass_count,
        chain_length=warmup_chain_length,
        launches=config.warmup.initial_launches,
        deadline=deadline,
    )

    if len(chain.unroll_factors) == 1 and chain.min_length == chain.max_length:
        return _calibrate_batch_size_only(
            runner,
            kernels,
            pilot_batch,
            timer_quantum_ns=timer_quantum_ns,
            config=config,
            deadline=deadline,
        )

    short_chain_length, long_chain_length, probes = _measure_calibration_probes(
        runner, kernels, pilot_batch, chain=chain, deadline=deadline
    )
    selected_unroll = _select_unroll_factor(
        probes,
        domain=pilot_batch.domain,
        short_chain_length=short_chain_length,
        long_chain_length=long_chain_length,
    )
    (
        chain_step_low_ns,
        chain_step_median_ns,
        chain_step_high_ns,
        fixed_cost_high_ns,
    ) = _estimate_timing_quantiles(
        probes[selected_unroll],
        domain=pilot_batch.domain,
        unroll_factor=selected_unroll,
        short_chain_length=short_chain_length,
        long_chain_length=long_chain_length,
    )

    chain_length = (
        chain.min_length
        if chain.min_length == chain.max_length
        else _select_chain_length(
            chain_step_low_ns=chain_step_low_ns,
            chain_step_high_ns=chain_step_high_ns,
            fixed_cost_high_ns=fixed_cost_high_ns,
            timer_quantum_ns=timer_quantum_ns,
            min_length=round_up_to_multiple(chain.min_length, multiple=selected_unroll),
            max_length=_round_down_to_multiple(
                chain.max_length, multiple=selected_unroll
            ),
            min_pass_duration_us=chain.min_pass_duration_us,
            max_pass_duration_us=chain.max_pass_duration_us,
            max_fixed_cost_ratio=chain.max_fixed_cost_ratio,
            max_quantization_error=chain.max_quantization_error,
        )
    )
    batch_size = _select_batch_size(chain_step_median_ns, chain_length, config=config)

    return LatencyCalibration(
        unroll_factor=selected_unroll,
        pass_count=chain.pass_count,
        chain_length=chain_length,
        batch_size=batch_size,
        timer_quantum_ns=timer_quantum_ns,
        chain_step_ns=chain_step_median_ns,
        fixed_cost_ns=fixed_cost_high_ns,
    )


def is_fixed_workload(config: LatencyConfig) -> bool:
    chain = config.chain
    batch = config.batch
    return (
        len(chain.unroll_factors) == 1
        and chain.min_length == chain.max_length
        and batch.min_size == batch.max_size
    )


def validate_chain_length(*, unroll_factor: int, chain_length: int) -> None:
    if unroll_factor <= 0 or chain_length <= 0 or chain_length % unroll_factor != 0:
        raise ValueError(
            "chain length must be a positive multiple of the unroll factor"
        )


def round_up_to_multiple(value: int, *, multiple: int) -> int:
    return value + (-value % multiple)


def _round_down_to_multiple(value: int, *, multiple: int) -> int:
    return value // multiple * multiple


def _calibrate_batch_size_only(
    runner: KernelRunner,
    kernels: Mapping[int, DeviceKernel],
    pilot_batch: inputs.InputBatch,
    *,
    timer_quantum_ns: float,
    config: LatencyConfig,
    deadline: float,
) -> LatencyCalibration:
    chain = config.chain
    unroll_factor = chain.unroll_factors[0]
    chain_length = chain.min_length
    validate_chain_length(unroll_factor=unroll_factor, chain_length=chain_length)

    ticks, _ = runner.measure_batch(
        kernels[unroll_factor],
        pilot_batch,
        pass_count=chain.pass_count,
        chain_length=chain_length,
        deadline=deadline,
    )

    observed_ns_per_call = float(
        np.median(runner.device_info.timer_info.to_ns(ticks)) / chain_length
    )
    if not isfinite(observed_ns_per_call) or observed_ns_per_call <= 0.0:
        raise RuntimeError(
            f"latency calibration for {pilot_batch.domain!r}: invalid batch "
            f"duration per call ({observed_ns_per_call} ns) at chain length "
            f"{chain_length}"
        )

    return LatencyCalibration(
        unroll_factor=unroll_factor,
        pass_count=chain.pass_count,
        chain_length=chain_length,
        batch_size=_select_batch_size(
            observed_ns_per_call, chain_length, config=config
        ),
        timer_quantum_ns=timer_quantum_ns,
    )


# ===----------------------------------------------------------------------=== #
# Probe measurements
# ===----------------------------------------------------------------------=== #


@dataclass(frozen=True, slots=True)
class _CalibrationProbe:
    short_times_ns: NDArray[np.float64]
    long_times_ns: NDArray[np.float64]
    mean_chain_step_ns: float
    mean_chain_step_cycles: float | None


def _measure_calibration_probes(
    runner: KernelRunner,
    kernels: Mapping[int, DeviceKernel],
    pilot_batch: inputs.InputBatch,
    *,
    chain: LatencyChainConfig,
    deadline: float,
) -> tuple[int, int, dict[int, _CalibrationProbe]]:
    # Align both probe chain lengths to the largest unroll factor to avoid
    # scalar remainder iterations, leaving room for two distinct lengths.
    alignment = max(chain.unroll_factors)
    max_chain_length = _max_chain_length_for_probes(chain)
    # Short probes may run below the minimum length of the measured workload.
    short_chain_length = min(
        _SHORT_CHAIN_LENGTH_FOR_PROBES,
        _round_down_to_multiple(max_chain_length // 2, multiple=alignment),
    )
    medium_chain_length = min(_MEDIUM_CHAIN_LENGTH_FOR_PROBES, max_chain_length)

    timer_info = runner.device_info.timer_info
    timer_hz = timer_info.frequency_hz
    ordered_factors = sorted(chain.unroll_factors)

    short_probes: dict[
        int, tuple[NDArray[np.uint64], float | None, NDArray[np.float64]]
    ] = {}
    for unroll_factor in ordered_factors:
        validate_chain_length(
            unroll_factor=unroll_factor, chain_length=short_chain_length
        )
        short_ticks, short_gpu_clock_hz = runner.measure_batch(
            kernels[unroll_factor],
            pilot_batch,
            pass_count=chain.pass_count,
            chain_length=short_chain_length,
            deadline=deadline,
        )
        short_probes[unroll_factor] = (
            short_ticks,
            short_gpu_clock_hz,
            timer_info.to_ns(short_ticks),
        )

    # Choose one common long chain length from all short probes so every
    # unroll candidate is scored over the same chain interval.
    long_chain_length = _select_long_chain_length_for_probes(
        [times_ns for _, _, times_ns in short_probes.values()],
        chain=chain,
        short_chain_length=short_chain_length,
        medium_chain_length=medium_chain_length,
    )

    length_delta = long_chain_length - short_chain_length
    probes: dict[int, _CalibrationProbe] = {}
    for unroll_factor in ordered_factors:
        validate_chain_length(
            unroll_factor=unroll_factor, chain_length=long_chain_length
        )
        short_ticks, short_gpu_clock_hz, short_times_ns = short_probes[unroll_factor]
        long_ticks, long_gpu_clock_hz = runner.measure_batch(
            kernels[unroll_factor],
            pilot_batch,
            pass_count=chain.pass_count,
            chain_length=long_chain_length,
            deadline=deadline,
        )
        long_times_ns = timer_info.to_ns(long_ticks)

        # Pair timings by input to get the slope of time = fixed_cost + length * step.
        # Trim both tails to reduce the influence of timing outliers.
        mean_chain_step_ns = compute_trimmed_mean(
            (long_times_ns - short_times_ns) / length_delta
        )
        mean_chain_step_cycles: float | None = None
        if short_gpu_clock_hz is not None and long_gpu_clock_hz is not None:
            short_cycles = short_ticks * (short_gpu_clock_hz / timer_hz)
            long_cycles = long_ticks * (long_gpu_clock_hz / timer_hz)
            mean_chain_step_cycles = compute_trimmed_mean(
                (long_cycles - short_cycles) / length_delta
            )
        probes[unroll_factor] = _CalibrationProbe(
            short_times_ns=short_times_ns,
            long_times_ns=long_times_ns,
            mean_chain_step_ns=mean_chain_step_ns,
            mean_chain_step_cycles=mean_chain_step_cycles,
        )

    return short_chain_length, long_chain_length, probes


def _select_long_chain_length_for_probes(
    short_times_ns: Sequence[NDArray[np.float64]],
    *,
    chain: LatencyChainConfig,
    short_chain_length: int,
    medium_chain_length: int,
) -> int:
    candidate_long = min(
        _LONG_CHAIN_LENGTH_FOR_PROBES, _max_chain_length_for_probes(chain)
    )
    max_short_median_ns = max(float(np.median(times)) for times in short_times_ns)
    projected_long_ns = max_short_median_ns * (candidate_long / short_chain_length)
    if (
        candidate_long > medium_chain_length
        and projected_long_ns <= 1e3 * chain.max_pass_duration_us
    ):
        return candidate_long
    return medium_chain_length


def _max_chain_length_for_probes(chain: LatencyChainConfig) -> int:
    # Align to the largest unroll factor (all factors are powers of two).
    return _round_down_to_multiple(chain.max_length, multiple=max(chain.unroll_factors))


# ===----------------------------------------------------------------------=== #
# Parameter selection
# ===----------------------------------------------------------------------=== #


def _score_calibration_probes(
    probes: Mapping[int, _CalibrationProbe],
) -> dict[int, float]:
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


def _select_unroll_factor(
    probes: Mapping[int, _CalibrationProbe],
    *,
    domain: str,
    short_chain_length: int,
    long_chain_length: int,
) -> int:
    scores = _score_calibration_probes(probes)
    valid_factors = [
        factor for factor, score in scores.items() if isfinite(score) and score > 0.0
    ]
    if not valid_factors:
        raise RuntimeError(
            f"latency calibration for {domain!r}: no unroll factor "
            f"has a finite positive mean slope at lengths "
            f"{short_chain_length}, {long_chain_length}"
        )

    best_score = min(scores[factor] for factor in valid_factors)
    tied = [
        factor
        for factor in valid_factors
        if scores[factor] <= _UNROLL_TIE_TOLERANCE * best_score
    ]

    # Within a tie, maximize unrolling up to 4 to hide loop-control overhead on
    # fast branches without bloating the instruction cache.
    bounded = [factor for factor in tied if factor <= 4]
    if bounded:
        return max(bounded)
    return min(tied)


def _estimate_timing_quantiles(
    probe: _CalibrationProbe,
    *,
    domain: str,
    unroll_factor: int,
    short_chain_length: int,
    long_chain_length: int,
) -> tuple[float, float, float, float]:
    slopes = (probe.long_times_ns - probe.short_times_ns) / (
        long_chain_length - short_chain_length
    )
    valid = np.isfinite(slopes) & (slopes > 0.0)
    invalid_count = slopes.size - np.count_nonzero(valid)
    # The lower interpolation rank for Q0.10 must contain a valid slope.
    max_invalid = (slopes.size - 1) // 10
    if invalid_count > max_invalid:
        raise RuntimeError(
            f"latency calibration for {domain!r}, U={unroll_factor}, "
            f"lengths {short_chain_length}, {long_chain_length}: {invalid_count} of "
            f"{slopes.size} slopes invalid for Q0.10 (maximum {max_invalid})"
        )

    # Preserve pilot ranks. All placeholders lie below both Q0.10 endpoints.
    chain_step_low_ns, chain_step_median_ns, chain_step_high_ns = np.quantile(
        np.where(valid, slopes, 0.0), [0.10, 0.50, 0.90]
    ).tolist()

    fixed_costs_ns = np.maximum(
        0.0, probe.short_times_ns[valid] - slopes[valid] * short_chain_length
    )
    fixed_cost_high_ns = float(np.quantile(fixed_costs_ns, 0.90))
    return (
        chain_step_low_ns,
        chain_step_median_ns,
        chain_step_high_ns,
        fixed_cost_high_ns,
    )


def _select_chain_length(
    *,
    chain_step_low_ns: float,
    chain_step_high_ns: float,
    fixed_cost_high_ns: float,
    timer_quantum_ns: float,
    min_length: int,
    max_length: int,
    min_pass_duration_us: float,
    max_pass_duration_us: float,
    max_fixed_cost_ratio: float,
    max_quantization_error: float,
) -> int:
    min_duration_ns = 1e3 * min_pass_duration_us
    max_duration_ns = 1e3 * max_pass_duration_us

    # Use the fast tail (low step) for lower bounds and the slow tail (high step)
    # to cap the estimated variable pass duration (min_length takes precedence).
    quantization_length = ceil(
        timer_quantum_ns / (max_quantization_error * chain_step_low_ns)
    )

    # Require fixed_cost / (fixed_cost + N * step) <= max_fixed_cost_ratio.
    fixed_cost_length = ceil(
        fixed_cost_high_ns
        * (1.0 - max_fixed_cost_ratio)
        / (max_fixed_cost_ratio * chain_step_low_ns)
    )

    min_duration_length = ceil(
        max(0.0, min_duration_ns - fixed_cost_high_ns) / chain_step_low_ns
    )
    max_duration_length = max(min_length, floor(max_duration_ns / chain_step_high_ns))

    raw_length = min(
        max(min_length, quantization_length, fixed_cost_length, min_duration_length),
        max_duration_length,
        max_length,
    )

    # Prefer the next power of two, stepping down if it exceeds the estimated
    # duration cap and min_length allows.
    power_of_two = 1 << (raw_length - 1).bit_length()
    if (
        chain_step_high_ns * power_of_two > max_duration_ns
        and power_of_two // 2 >= min_length
    ):
        return min(power_of_two // 2, max_length)
    return min(power_of_two, max_length)


def _select_batch_size(
    chain_step_ns: float, chain_length: int, *, config: LatencyConfig
) -> int:
    batch_config = config.batch
    min_size = batch_config.min_size
    if min_size == batch_config.max_size:
        return min_size

    # Keep each launch within the first stopping stage when min_size allows.
    max_size = min(batch_config.max_size, config.collection.min_observations)
    if max_size <= min_size:
        return min_size

    estimated_tuple_runtime_ns = max(
        config.chain.pass_count * chain_length * chain_step_ns, 1e-6
    )
    min_ns = 1e6 * batch_config.min_duration_ms
    max_ns = 1e6 * batch_config.max_duration_ms
    center_ns = sqrt(min_ns * max_ns)

    candidates: list[int] = []
    size = 1 << (min_size - 1).bit_length()
    while size <= max_size:
        candidates.append(size)
        size *= 2
    if not candidates:
        return min_size

    in_window = [
        candidate
        for candidate in candidates
        if min_ns <= candidate * estimated_tuple_runtime_ns <= max_ns
    ]
    pool = in_window if in_window else candidates
    # Pick the power of two closest multiplicatively to the window center.
    return min(
        pool,
        key=lambda candidate: abs(
            log((candidate * estimated_tuple_runtime_ns) / center_ns)
        ),
    )
