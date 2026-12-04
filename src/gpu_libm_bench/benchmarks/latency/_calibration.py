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
from math import ceil, floor, isfinite, lcm, sqrt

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
            raise ValueError(f"pass_count must be positive (got {self.pass_count!r})")
        validate_chain_length(
            unroll_factor=self.unroll_factor, chain_length=self.chain_length
        )
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError(
                f"batch_size must be a positive integer (got {self.batch_size!r})"
            )
        if not isfinite(self.timer_quantum_ns) or self.timer_quantum_ns <= 0.0:
            raise ValueError(
                "timer_quantum_ns must be finite and positive "
                f"(got {self.timer_quantum_ns!r})"
            )
        if self.chain_step_ns is not None and (
            not isfinite(self.chain_step_ns) or self.chain_step_ns <= 0.0
        ):
            raise ValueError(
                f"chain_step_ns must be finite and positive "
                f"(got {self.chain_step_ns!r})"
            )
        if self.fixed_cost_ns is not None and (
            not isfinite(self.fixed_cost_ns) or self.fixed_cost_ns < 0.0
        ):
            raise ValueError(
                f"fixed_cost_ns must be finite and nonnegative "
                f"(got {self.fixed_cost_ns!r})"
            )


# ===----------------------------------------------------------------------=== #
# Workload calibration
# ===----------------------------------------------------------------------=== #


def calibrate_workload(
    runner: KernelRunner,
    kernels: Mapping[int, DeviceKernel],
    calibration_batch: inputs.InputBatch,
    *,
    timer_quantum_ns: float,
    config: LatencyConfig,
    deadline: float,
) -> LatencyCalibration:
    chain = config.chain
    batch_config = config.batch
    check_deadline(deadline, calibration_batch.domain)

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
        round_up_to_multiple(_SHORT_CHAIN_LENGTH_FOR_PROBES, multiple=warmup_unroll),
        _round_down_to_multiple(chain.max_length, multiple=warmup_unroll),
    )
    validate_chain_length(unroll_factor=warmup_unroll, chain_length=warmup_chain_length)
    runner.warmup(
        kernels[warmup_unroll],
        calibration_batch[:1],
        pass_count=chain.pass_count,
        chain_length=warmup_chain_length,
        launches=config.warmup.initial_launches,
        deadline=deadline,
    )

    if len(chain.unroll_factors) == 1 and chain.min_length == chain.max_length:
        return _calibrate_batch_size_only(
            runner,
            kernels,
            calibration_batch,
            timer_quantum_ns=timer_quantum_ns,
            config=config,
            deadline=deadline,
        )

    short_chain_length, long_chain_length, probes = _measure_calibration_probes(
        runner, kernels, calibration_batch, chain=chain, deadline=deadline
    )
    selected_unroll = _select_unroll_factor(
        probes,
        domain=calibration_batch.domain,
        short_chain_length=short_chain_length,
        long_chain_length=long_chain_length,
    )
    (
        chain_step_low_ns,
        chain_step_median_ns,
        chain_step_high_ns,
        fixed_cost_high_ns,
        valid_steps_ns,
        fixed_costs_ns,
    ) = _estimate_timing_quantiles(
        probes[selected_unroll],
        domain=calibration_batch.domain,
        unroll_factor=selected_unroll,
        short_chain_length=short_chain_length,
        long_chain_length=long_chain_length,
    )

    chain_length = (
        chain.min_length
        if chain.min_length == chain.max_length
        else _select_chain_length(
            unroll_factor=selected_unroll,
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
    predicted_pass_ns = float(np.median(fixed_costs_ns + chain_length * valid_steps_ns))
    # Estimate the duration of earlier passes using the final pass duration.
    batch_size = _select_batch_size(chain.pass_count * predicted_pass_ns, config=config)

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
    if type(unroll_factor) is not int or type(chain_length) is not int:
        raise ValueError(
            "unroll factor and chain length must be integers "
            f"(got unroll_factor={unroll_factor!r}, chain_length={chain_length!r})"
        )
    if unroll_factor <= 0:
        raise ValueError(f"unroll factor must be positive (got {unroll_factor})")
    if chain_length <= 0 or chain_length % unroll_factor != 0:
        raise ValueError(
            f"chain length must be a positive multiple of the unroll factor "
            f"({unroll_factor}), got {chain_length}"
        )


def round_up_to_multiple(value: int, *, multiple: int) -> int:
    return value + (-value % multiple)


def _round_down_to_multiple(value: int, *, multiple: int) -> int:
    return value // multiple * multiple


def _calibrate_batch_size_only(
    runner: KernelRunner,
    kernels: Mapping[int, DeviceKernel],
    calibration_batch: inputs.InputBatch,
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
        calibration_batch,
        pass_count=chain.pass_count,
        chain_length=chain_length,
        deadline=deadline,
    )

    observed_pass_ns = float(np.median(runner.device_info.timer_info.to_ns(ticks)))
    if not isfinite(observed_pass_ns) or observed_pass_ns <= 0.0:
        message = (
            f"latency calibration for domain {calibration_batch.domain!r} measured "
            f"an invalid median pass time of {observed_pass_ns:g} ns "
            f"with {chain_length} calls"
        )
        if observed_pass_ns == 0.0:
            message += (
                ". For a longer fixed chain, increase both metric.chain.min_length "
                f"and metric.chain.max_length to the same multiple of {unroll_factor}."
            )
        raise RuntimeError(message)

    return LatencyCalibration(
        unroll_factor=unroll_factor,
        pass_count=chain.pass_count,
        chain_length=chain_length,
        # Estimate the duration of earlier passes using the final pass duration.
        batch_size=_select_batch_size(
            chain.pass_count * observed_pass_ns, config=config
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
    calibration_batch: inputs.InputBatch,
    *,
    chain: LatencyChainConfig,
    deadline: float,
) -> tuple[int, int, dict[int, _CalibrationProbe]]:
    # Use the same short and long chain lengths for every unroll factor so their
    # timing estimates cover the same interval. Both lengths must be divisible
    # by every factor. The configured minimum applies to the final workload.
    alignment = lcm(*chain.unroll_factors)
    max_chain_length = _round_down_to_multiple(chain.max_length, multiple=alignment)
    short_chain_length = min(
        round_up_to_multiple(_SHORT_CHAIN_LENGTH_FOR_PROBES, multiple=alignment),
        _round_down_to_multiple(max_chain_length // 2, multiple=alignment),
    )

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
        short_ticks, short_clock_hz = runner.measure_batch(
            kernels[unroll_factor],
            calibration_batch,
            pass_count=chain.pass_count,
            chain_length=short_chain_length,
            deadline=deadline,
        )
        short_probes[unroll_factor] = (
            short_ticks,
            short_clock_hz,
            timer_info.to_ns(short_ticks),
        )

    # Choose one common long chain length from all short probes so every
    # unroll candidate is scored over the same chain interval.
    long_chain_length = _select_long_chain_length_for_probes(
        [times_ns for _, _, times_ns in short_probes.values()],
        chain=chain,
        short_chain_length=short_chain_length,
        alignment=alignment,
        max_chain_length=max_chain_length,
    )

    length_delta = long_chain_length - short_chain_length
    probes: dict[int, _CalibrationProbe] = {}
    for unroll_factor in ordered_factors:
        validate_chain_length(
            unroll_factor=unroll_factor, chain_length=long_chain_length
        )
        short_ticks, short_clock_hz, short_times_ns = short_probes[unroll_factor]
        long_ticks, long_clock_hz = runner.measure_batch(
            kernels[unroll_factor],
            calibration_batch,
            pass_count=chain.pass_count,
            chain_length=long_chain_length,
            deadline=deadline,
        )
        long_times_ns = timer_info.to_ns(long_ticks)

        # For each input tuple at this unroll factor, subtract its short-chain
        # time from its long-chain time. In time = fixed_cost + length * step,
        # the fixed cost cancels. The variable cost is length * step, where
        # length is the number of calls and step is the time added per call.
        # Trimming 10% from each tail reduces the influence of timing outliers.
        # With this default, a calibration batch of fewer than 10 tuples
        # keeps every observation.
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
    alignment: int,
    max_chain_length: int,
) -> int:
    min_second_length = short_chain_length + alignment
    candidate_medium = min(
        max_chain_length,
        max(
            min_second_length,
            round_up_to_multiple(_MEDIUM_CHAIN_LENGTH_FOR_PROBES, multiple=alignment),
        ),
    )
    candidate_long = min(
        max_chain_length,
        max(
            min_second_length,
            round_up_to_multiple(_LONG_CHAIN_LENGTH_FOR_PROBES, multiple=alignment),
        ),
    )
    max_short_median_ns = max(float(np.median(times)) for times in short_times_ns)
    # If every short-chain median is zero, give the timer more calls to measure.
    if max_short_median_ns == 0.0:
        return candidate_long

    max_duration_ns = 1e3 * chain.max_pass_duration_us
    if max_short_median_ns * (candidate_long / short_chain_length) <= max_duration_ns:
        return candidate_long
    if max_short_median_ns * (candidate_medium / short_chain_length) <= max_duration_ns:
        return candidate_medium

    projected_limit = floor(max_duration_ns / max_short_median_ns * short_chain_length)
    return max(
        min_second_length,
        _round_down_to_multiple(
            min(candidate_medium, projected_limit), multiple=alignment
        ),
    )


# ===----------------------------------------------------------------------=== #
# Parameter selection
# ===----------------------------------------------------------------------=== #


def _score_calibration_probes(
    probes: Mapping[int, _CalibrationProbe],
) -> tuple[dict[int, float], str]:
    # Score all candidates in a consistent unit: cycles/call when every
    # probe has a valid launch clock, otherwise ns/call.
    use_cycles = all(
        probe.mean_chain_step_cycles is not None for probe in probes.values()
    )
    scores = {
        factor: (
            probe.mean_chain_step_cycles
            if use_cycles and probe.mean_chain_step_cycles is not None
            else probe.mean_chain_step_ns
        )
        for factor, probe in probes.items()
    }
    return scores, "cycles per call" if use_cycles else "time per call"


def _select_unroll_factor(
    probes: Mapping[int, _CalibrationProbe],
    *,
    domain: str,
    short_chain_length: int,
    long_chain_length: int,
) -> int:
    scores, quantity = _score_calibration_probes(probes)
    valid_factors = [
        factor for factor, score in scores.items() if isfinite(score) and score > 0.0
    ]
    if not valid_factors:
        raise RuntimeError(
            f"latency calibration for domain {domain!r} could not estimate a "
            f"positive, finite mean {quantity} for any of the unroll factors "
            f"{list(probes)} using chains of {short_chain_length} and "
            f"{long_chain_length} calls"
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
) -> tuple[float, float, float, float, NDArray[np.float64], NDArray[np.float64]]:
    # The two probes fit a line per tuple. The optional 2x_chain contrast
    # checks latency sensitivity to chain length. Batch duration remains
    # a separate prediction from the fitted model.
    slopes = (probe.long_times_ns - probe.short_times_ns) / (
        long_chain_length - short_chain_length
    )
    valid = np.isfinite(slopes) & (slopes > 0.0)
    num_invalid_slopes = slopes.size - np.count_nonzero(valid)
    # The lower interpolation rank for Q0.10 must contain a valid slope.
    # Tolerating the first invalid slope therefore requires at least 11 tuples.
    max_invalid_slopes = (slopes.size - 1) // 10
    if num_invalid_slopes > max_invalid_slopes:
        raise RuntimeError(
            f"latency calibration for domain {domain!r} could not estimate a "
            f"positive, finite time per call for {num_invalid_slopes} of {slopes.size} "
            f"inputs at unroll factor {unroll_factor}, using chains of "
            f"{short_chain_length} and {long_chain_length} calls. "
            f"At most {max_invalid_slopes} invalid estimates are allowed."
        )

    # Keep invalid estimates below all valid ones so the quantile ranks still
    # refer to the full calibration batch.
    chain_step_low_ns, chain_step_median_ns, chain_step_high_ns = np.quantile(
        np.where(valid, slopes, 0.0), [0.10, 0.50, 0.90]
    ).tolist()

    valid_steps_ns = slopes[valid]
    fixed_costs_ns = np.maximum(
        0.0, probe.short_times_ns[valid] - valid_steps_ns * short_chain_length
    )
    fixed_cost_high_ns = float(np.quantile(fixed_costs_ns, 0.90))
    return (
        chain_step_low_ns,
        chain_step_median_ns,
        chain_step_high_ns,
        fixed_cost_high_ns,
        valid_steps_ns,
        fixed_costs_ns,
    )


def _select_chain_length(
    *,
    unroll_factor: int,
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

    # Cap the projected total pass duration, respecting the configured minimum.
    duration_limit = (max_duration_ns - fixed_cost_high_ns) / chain_step_high_ns
    if duration_limit < min_length:
        return min_length
    upper = _round_down_to_multiple(
        floor(min(max_length, duration_limit)), multiple=unroll_factor
    )

    # Require fixed_cost / (fixed_cost + N * step) <= max_fixed_cost_ratio.
    quantization_length = timer_quantum_ns / chain_step_low_ns / max_quantization_error
    fixed_cost_length = (
        fixed_cost_high_ns
        / chain_step_low_ns
        * (1.0 - max_fixed_cost_ratio)
        / max_fixed_cost_ratio
    )
    min_duration_length = (
        max(0.0, min_duration_ns - fixed_cost_high_ns) / chain_step_low_ns
    )
    desired = max(
        min_length, quantization_length, fixed_cost_length, min_duration_length
    )
    if desired > upper:
        return upper

    lower = round_up_to_multiple(ceil(desired), multiple=unroll_factor)
    steps = lower // unroll_factor
    preferred = unroll_factor * (1 << (steps - 1).bit_length())
    return preferred if preferred <= upper else lower


def _select_batch_size(tuple_runtime_ns: float, *, config: LatencyConfig) -> int:
    batch = config.batch
    min_size = batch.min_size
    # Keep each launch within the first stopping stage when min_size allows.
    max_size = min(batch.max_size, max(min_size, config.collection.min_observations))
    if min_size == max_size:
        return min_size

    # Work in units of tuples, keeping the window calculations independent
    # of the number of allowed batch sizes.
    min_target = (1e6 * batch.min_duration_ms) / tuple_runtime_ns
    max_target = (1e6 * batch.max_duration_ms) / tuple_runtime_ns
    target = sqrt(batch.min_duration_ms) * sqrt(batch.max_duration_ms)
    target = target / tuple_runtime_ns * 1e6
    window_min = ceil(max(min_size, min(min_target, max_size + 1)))
    window_max = floor(min(max_size, max_target))

    if window_min <= window_max:
        first_power = 1 << (window_min - 1).bit_length()
        last_power = 1 << (window_max.bit_length() - 1)
        if first_power <= last_power:
            # Only the powers bordering the geometric center can win.
            target = min(last_power, max(first_power, target))
            below = 1 << (floor(target).bit_length() - 1)
            above = min(2 * below, last_power)
            return below if target <= sqrt(below) * sqrt(above) else above
        min_size, max_size = window_min, window_max

    target = min(max_size, max(min_size, target))
    below, above = floor(target), ceil(target)
    return below if target <= sqrt(below) * sqrt(above) else above
