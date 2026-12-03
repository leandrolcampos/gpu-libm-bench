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

"""Timer quantum and dependency cost calibration with identity kernels."""

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from math import gcd, isfinite
from time import monotonic

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import ThrottleConfig
from gpu_libm_bench.devices import DeviceContext, DeviceKernel

from .._throttle import ThrottlePolicy
from ._runner import KernelRunner

_PASS_COUNT = 2
_SHORT_LENGTH = 16
_LENGTHS = (8192, 32768, 131072)
_BATCH_SIZE = 5
_MAX_RELATIVE_SLOPE_DIFFERENCE = 0.05


@dataclass(frozen=True, slots=True)
class DependencyCostEstimate:
    lengths: tuple[int, ...]
    timer_quantum_ns: float
    _: KW_ONLY
    cycles_per_call: float | None = None
    cycles_per_call_u16: float | None = None
    cycles_per_call_u64: float | None = None
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.lengths or any(length <= 0 for length in self.lengths):
            raise ValueError(
                "lengths must be nonempty and contain only positive lengths"
            )
        if not isfinite(self.timer_quantum_ns) or self.timer_quantum_ns <= 0.0:
            raise ValueError("timer_quantum_ns must be finite and positive")
        if self.cycles_per_call is not None:
            if self.failure_reason is not None:
                raise ValueError("cycles_per_call cannot be set with failure_reason")
            if not isfinite(self.cycles_per_call) or self.cycles_per_call <= 0.0:
                raise ValueError("cycles_per_call must be finite and positive")


def estimate_dependency_cost(
    context: DeviceContext,
    *,
    control_unroll16: DeviceKernel,
    control_unroll64: DeviceKernel,
    warmup_launches: int = 4,
    throttle_config: ThrottleConfig | None = None,
    timeout_s: float = 10.0,
) -> DependencyCostEstimate:
    if control_unroll16.spec != control_unroll64.spec:
        raise ValueError("identity control kernels must share the same kernel spec")
    if warmup_launches < 0:
        raise ValueError("warmup_launches must be nonnegative")
    if not isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("timeout_s must be finite and positive")

    throttle = (
        None if throttle_config is None else ThrottlePolicy.from_config(throttle_config)
    )
    runner = KernelRunner(context, control_unroll16.spec, throttle=throttle)
    if len(runner.input_arguments) != 1:
        raise ValueError("identity control kernels must declare a single input")

    lengths = _LENGTHS
    runner.validate_launch_counts(pass_count=_PASS_COUNT, chain_length=_SHORT_LENGTH)
    runner.validate_launch_counts(pass_count=_PASS_COUNT, chain_length=max(lengths))
    timer_hz = context.device_info.timer_info.frequency_hz
    deadline = monotonic() + timeout_s
    (input_argument,) = runner.input_arguments
    batch = inputs.InputBatch(
        "identity",
        {input_argument.name: np.zeros(_BATCH_SIZE, dtype=input_argument.dtype)},
    )

    observed_ticks: list[NDArray[np.uint64]] = []
    try:
        runner.warmup(
            control_unroll16,
            batch[:1],
            pass_count=_PASS_COUNT,
            chain_length=_SHORT_LENGTH,
            launches=warmup_launches,
            deadline=deadline,
        )
        # Short probe exposes small tick differences for timer-quantum GCD.
        short_ticks, _ = runner.measure_batch(
            control_unroll16,
            batch,
            pass_count=_PASS_COUNT,
            chain_length=_SHORT_LENGTH,
            deadline=deadline,
        )
        observed_ticks.append(short_ticks)
        cycles_u16, resolution_u16, ticks_u16 = _measure_control_cycles(
            runner,
            control_unroll16,
            batch,
            lengths,
            timer_hz=timer_hz,
            deadline=deadline,
        )
        observed_ticks.extend(ticks_u16)
        cycles_u64, resolution_u64, ticks_u64 = _measure_control_cycles(
            runner,
            control_unroll64,
            batch,
            lengths,
            timer_hz=timer_hz,
            deadline=deadline,
        )
        observed_ticks.extend(ticks_u64)
    except TimeoutError as error:
        return DependencyCostEstimate(
            lengths=lengths,
            timer_quantum_ns=_estimate_timer_quantum_ns(observed_ticks, timer_hz),
            failure_reason=str(error),
        )

    return _estimate_differential_cost(
        lengths=lengths,
        timer_quantum_ns=_estimate_timer_quantum_ns(observed_ticks, timer_hz),
        cycles_u16=cycles_u16,
        resolution_u16=resolution_u16,
        cycles_u64=cycles_u64,
        resolution_u64=resolution_u64,
    )


def _measure_control_cycles(
    runner: KernelRunner,
    kernel: DeviceKernel,
    batch: inputs.InputBatch,
    lengths: tuple[int, ...],
    *,
    timer_hz: int,
    deadline: float,
) -> tuple[NDArray[np.float64], float, list[NDArray[np.uint64]]]:
    cycles = np.empty((len(lengths), batch.size), dtype=np.float64)
    max_cycles_per_timer_tick = 0.0
    observed_ticks: list[NDArray[np.uint64]] = []
    for row, length in enumerate(lengths):
        ticks, gpu_clock_hz = runner.measure_batch(
            kernel,
            batch,
            pass_count=_PASS_COUNT,
            chain_length=length,
            deadline=deadline,
            require_clock=True,
        )
        assert gpu_clock_hz is not None
        observed_ticks.append(ticks)
        cycles_per_tick = gpu_clock_hz / timer_hz
        cycles[row] = ticks * cycles_per_tick
        max_cycles_per_timer_tick = max(max_cycles_per_timer_tick, cycles_per_tick)
    return cycles, max_cycles_per_timer_tick, observed_ticks


def _estimate_timer_quantum_ns(
    tick_arrays: Sequence[NDArray[np.uint64]], timer_hz: int
) -> float:
    positive_ticks = [
        int(tick) for ticks in tick_arrays for tick in ticks if int(tick) > 0
    ]
    # Fall back to one nominal tick when no positive reading is available.
    tick_gcd = gcd(*positive_ticks) if positive_ticks else 1
    return tick_gcd * 1e9 / timer_hz


def _estimate_differential_cost(
    *,
    lengths: tuple[int, ...],
    timer_quantum_ns: float,
    cycles_u16: NDArray[np.float64],
    resolution_u16: float,
    cycles_u64: NDArray[np.float64],
    resolution_u64: float,
) -> DependencyCostEstimate:
    slope_u16, reason_u16 = _fit_control_slope(lengths, cycles_u16, resolution_u16)
    if slope_u16 is None:
        return DependencyCostEstimate(
            lengths=lengths,
            timer_quantum_ns=timer_quantum_ns,
            failure_reason=reason_u16,
        )

    slope_u64, reason_u64 = _fit_control_slope(lengths, cycles_u64, resolution_u64)
    if slope_u64 is None:
        return DependencyCostEstimate(
            lengths=lengths,
            timer_quantum_ns=timer_quantum_ns,
            cycles_per_call_u16=slope_u16,
            failure_reason=reason_u64,
        )

    # Cancel the loop-branch cost (modeled as 1/unroll): (64*c64 - 16*c16) / 48.
    differential_cycles = (4.0 * slope_u64 - slope_u16) / 3.0
    if not isfinite(differential_cycles) or differential_cycles <= 0.0:
        return DependencyCostEstimate(
            lengths=lengths,
            timer_quantum_ns=timer_quantum_ns,
            cycles_per_call_u16=slope_u16,
            cycles_per_call_u64=slope_u64,
            failure_reason="nonpositive differential dependency cost",
        )

    return DependencyCostEstimate(
        lengths=lengths,
        timer_quantum_ns=timer_quantum_ns,
        cycles_per_call=differential_cycles,
        cycles_per_call_u16=slope_u16,
        cycles_per_call_u64=slope_u64,
    )


def _fit_control_slope(
    lengths: tuple[int, ...],
    cycles: NDArray[np.float64],
    max_cycles_per_timer_tick: float,
) -> tuple[float | None, str | None]:
    medians = np.median(cycles, axis=1)
    median_absolute_deviations = np.median(np.abs(cycles - medians[:, None]), axis=1)
    growth = np.diff(medians)
    growth_threshold_cycles = (
        max_cycles_per_timer_tick
        + median_absolute_deviations[:-1]
        + median_absolute_deviations[1:]
    )
    if np.any(growth <= growth_threshold_cycles):
        return None, "growth indistinguishable from noise"

    slopes = growth / np.diff(lengths)
    if np.ptp(slopes) > _MAX_RELATIVE_SLOPE_DIFFERENCE * np.mean(slopes):
        return None, "inconsistent interval slopes"

    cycles_per_call, _ = np.polyfit(lengths, medians, deg=1)
    return float(cycles_per_call), None
