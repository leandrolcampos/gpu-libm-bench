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

"""Dependency cost calibration with identity kernels."""

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, replace
from math import gcd, isfinite
from time import monotonic

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import ThrottleConfig
from gpu_libm_bench.gpu import DeviceInfo, DeviceKernel, DeviceStream
from gpu_libm_bench.kernels import KernelArgument

from .._throttle import ThrottlePolicy
from ._observations import DependencyCostDiscount
from ._runner import KernelRunner

_NUM_PASSES = 2
_SHORT_LENGTH = 16
_LENGTHS = (8192, 32768, 131072)
_IDENTITY_NAMES = {
    "float16": "idf16",
    "float32": "idf",
    "float64": "id",
}


# ===----------------------------------------------------------------------=== #
# Calibration
# ===----------------------------------------------------------------------=== #


@dataclass(frozen=True, slots=True)
class DependencyCostEstimate:
    lengths: tuple[int, ...]
    timer_quantum_ns: float
    _: KW_ONLY
    cycles_per_call: float | None = None
    cycles_per_call_u16: float | None = None
    cycles_per_call_u64: float | None = None
    failure_reason: str | None = None
    device_info: DeviceInfo | None = None
    control_dtype: str | None = None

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
        if self.control_dtype is not None:
            object.__setattr__(
                self, "control_dtype", _normalize_control_dtype(self.control_dtype)
            )


def get_identity_function_name(dtype: str) -> str:
    return _IDENTITY_NAMES[_normalize_control_dtype(dtype)]


def estimate_dependency_cost(
    *,
    stream: DeviceStream,
    device_info: DeviceInfo,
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
    runner = KernelRunner(
        control_unroll16.spec, stream=stream, device_info=device_info, throttle=throttle
    )
    input_spec, control_dtype = _validate_identity_controls(
        runner, control_unroll16=control_unroll16, control_unroll64=control_unroll64
    )

    lengths = _LENGTHS
    runner.validate_chain_parameters(num_passes=_NUM_PASSES, chain_length=_SHORT_LENGTH)
    runner.validate_chain_parameters(num_passes=_NUM_PASSES, chain_length=max(lengths))
    timer_hz = device_info.timer_info.frequency_hz
    deadline = monotonic() + timeout_s
    batch_size = 5
    batch = inputs.InputBatch(
        domain="identity",
        inputs={input_spec.name: np.zeros(batch_size, dtype=input_spec.dtype)},
    )

    observed_ticks: list[NDArray[np.uint64]] = []
    try:
        runner.warmup(
            control_unroll16,
            batch[:1],
            num_passes=_NUM_PASSES,
            chain_length=_SHORT_LENGTH,
            launches=warmup_launches,
            deadline=deadline,
        )
        # Include a short-chain reading so the longer timings are less likely
        # to make the GCD overestimate the timer's tick interval.
        short_ticks, _ = runner.measure_batch(
            control_unroll16,
            batch,
            num_passes=_NUM_PASSES,
            chain_length=_SHORT_LENGTH,
            deadline=deadline,
        )
        observed_ticks.append(short_ticks)
        cycles_u16, resolution_u16 = _measure_control_cycles(
            runner,
            control_unroll16,
            batch,
            lengths,
            timer_hz=timer_hz,
            deadline=deadline,
            observed_ticks=observed_ticks,
        )
        cycles_u64, resolution_u64 = _measure_control_cycles(
            runner,
            control_unroll64,
            batch,
            lengths,
            timer_hz=timer_hz,
            deadline=deadline,
            observed_ticks=observed_ticks,
        )
    except TimeoutError as error:
        estimate = DependencyCostEstimate(
            lengths=lengths,
            timer_quantum_ns=_estimate_timer_quantum_ns(
                elapsed_ticks_by_launch=observed_ticks, timer_hz=timer_hz
            ),
            failure_reason=str(error),
        )
    else:
        estimate = _estimate_differential_cost(
            lengths=lengths,
            timer_quantum_ns=_estimate_timer_quantum_ns(
                elapsed_ticks_by_launch=observed_ticks, timer_hz=timer_hz
            ),
            cycles_u16=cycles_u16,
            resolution_u16=resolution_u16,
            cycles_u64=cycles_u64,
            resolution_u64=resolution_u64,
        )

    return replace(estimate, device_info=device_info, control_dtype=control_dtype)


def resolve_dependency_discount(
    runner: KernelRunner,
    *,
    enabled: bool,
    dependency_cost: DependencyCostEstimate | None,
) -> DependencyCostDiscount:
    if not enabled:
        return DependencyCostDiscount(skip_reason="discount disabled")
    if len(runner.input_specs) != 1:
        return DependencyCostDiscount(
            skip_reason="dependency cost is calibrated only for single-input kernels"
        )
    if dependency_cost is None:
        return DependencyCostDiscount(skip_reason="dependency cost unavailable")
    if dependency_cost.cycles_per_call is None:
        return DependencyCostDiscount(skip_reason="calibration inconclusive")
    if (
        dependency_cost.device_info is not None
        and dependency_cost.device_info != runner.device_info
    ):
        raise ValueError("dependency cost was estimated for a different device")

    control_dtype = dependency_cost.control_dtype
    if control_dtype is not None:
        workload_dtype = np.dtype(runner.input_specs[0].dtype).name
        if control_dtype != workload_dtype:
            raise ValueError(
                f"dependency cost control dtype {control_dtype!r} does not match "
                f"workload dtype {workload_dtype!r}"
            )

    return DependencyCostDiscount(dependency_cost.cycles_per_call)


# ===----------------------------------------------------------------------=== #
# Control measurement
# ===----------------------------------------------------------------------=== #


def _validate_identity_controls(
    runner: KernelRunner,
    *,
    control_unroll16: DeviceKernel,
    control_unroll64: DeviceKernel,
) -> tuple[KernelArgument, str]:
    if len(runner.input_specs) != 1:
        raise ValueError("identity control kernels must declare a single input")

    (input_spec,) = runner.input_specs
    control_dtype = _normalize_control_dtype(input_spec.dtype)
    identity_name = _IDENTITY_NAMES[control_dtype]
    for unroll, control in ((16, control_unroll16), (64, control_unroll64)):
        expected = f"{identity_name}Latency{unroll}"
        if control.symbol != expected:
            raise ValueError(
                f"control_unroll{unroll} must have symbol {expected!r}, "
                f"got {control.symbol!r}"
            )

    return input_spec, control_dtype


def _normalize_control_dtype(value: str) -> str:
    try:
        dtype = np.dtype(value).name
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid latency control dtype {value!r}") from error
    if dtype not in _IDENTITY_NAMES:
        raise ValueError(f"unsupported latency control dtype {value!r}")
    return dtype


def _measure_control_cycles(
    runner: KernelRunner,
    kernel: DeviceKernel,
    batch: inputs.InputBatch,
    lengths: tuple[int, ...],
    *,
    timer_hz: int,
    deadline: float,
    observed_ticks: list[NDArray[np.uint64]],
) -> tuple[NDArray[np.float64], float]:
    cycles = np.empty((len(lengths), batch.size), dtype=np.float64)
    max_cycles_per_timer_tick = 0.0
    for row, length in enumerate(lengths):
        ticks, clock_hz = runner.measure_batch(
            kernel,
            batch,
            num_passes=_NUM_PASSES,
            chain_length=length,
            deadline=deadline,
            require_clock=True,
        )
        assert clock_hz is not None
        observed_ticks.append(ticks)
        cycles_per_tick = clock_hz / timer_hz
        cycles[row] = ticks * cycles_per_tick
        max_cycles_per_timer_tick = max(max_cycles_per_timer_tick, cycles_per_tick)
    return cycles, max_cycles_per_timer_tick


# ===----------------------------------------------------------------------=== #
# Cost estimation
# ===----------------------------------------------------------------------=== #


def _estimate_timer_quantum_ns(
    *, elapsed_ticks_by_launch: Sequence[NDArray[np.uint64]], timer_hz: int
) -> float:
    positive_ticks = [
        int(tick)
        for elapsed_ticks in elapsed_ticks_by_launch
        for tick in elapsed_ticks
        if int(tick) > 0
    ]
    # On a common timer grid the GCD is a multiple of the physical quantum.
    # A subgrid can overestimate it, and an off-grid reading can reduce it.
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
            failure_reason=f"U=16 {reason_u16}",
        )

    slope_u64, reason_u64 = _fit_control_slope(lengths, cycles_u64, resolution_u64)
    if slope_u64 is None:
        return DependencyCostEstimate(
            lengths=lengths,
            timer_quantum_ns=timer_quantum_ns,
            cycles_per_call_u16=slope_u16,
            failure_reason=f"U=64 {reason_u64}",
        )

    # Both controls assume the same branch cost per loop and no extra
    # instruction-cache misses or spills at U=64. Weighting each slope by its
    # unroll factor cancels the branch term, giving
    # (64 * slope_u64 - 16 * slope_u16) / 48.
    differential_cycles = (4.0 * slope_u64 - slope_u16) / 3.0
    if not isfinite(differential_cycles) or differential_cycles <= 0.0:
        return DependencyCostEstimate(
            lengths=lengths,
            timer_quantum_ns=timer_quantum_ns,
            cycles_per_call_u16=slope_u16,
            cycles_per_call_u64=slope_u64,
            failure_reason=(
                f"invalid differential estimate ({differential_cycles:g} cycles/call)"
            ),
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
        return None, "timing increase too small to resolve"

    slopes = growth / np.diff(lengths)
    max_relative_slope_difference = 0.05
    if np.ptp(slopes) > max_relative_slope_difference * np.mean(slopes):
        return None, "cycles/call varied across chain lengths"

    cycles_per_call, _ = np.polyfit(lengths, medians, deg=1)
    return float(cycles_per_call), None
