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

"""Tick-to-latency conversion and dependency cost discounting."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from gpu_libm_bench.devices import TimerInfo


@dataclass(frozen=True, slots=True)
class DependencyCostDiscount:
    cycles_per_call: float | None = None
    skip_reason: str | None = None

    def __post_init__(self) -> None:
        if self.cycles_per_call is None:
            return
        if self.skip_reason is not None:
            raise ValueError("active dependency discount cannot have a skip reason")
        if not isfinite(self.cycles_per_call) or self.cycles_per_call <= 0.0:
            raise ValueError("dependency cost must be finite and positive")

    @property
    def is_active(self) -> bool:
        return self.cycles_per_call is not None


@dataclass(frozen=True, slots=True)
class LatencyObservations:
    latencies: NDArray[np.float64]
    mean_dependency_cost_discount: float | None = None


def validate_observation_metadata(
    elapsed_ticks: NDArray[np.uint64],
    *,
    batch_observation_counts: tuple[int, ...],
    batch_clock_frequencies_hz: tuple[float | None, ...],
    discount: DependencyCostDiscount,
) -> None:
    if not isinstance(elapsed_ticks, np.ndarray) or elapsed_ticks.dtype != np.dtype(
        np.uint64
    ):
        raise ValueError("elapsed ticks must be a NumPy array with dtype uint64")
    if elapsed_ticks.ndim != 1:
        raise ValueError(
            f"elapsed ticks must be one-dimensional (got shape {elapsed_ticks.shape})"
        )
    if len(batch_clock_frequencies_hz) != len(batch_observation_counts):
        raise ValueError(
            "each batch must have one clock entry "
            f"(got {len(batch_clock_frequencies_hz)} for "
            f"{len(batch_observation_counts)} batches)"
        )
    if any(
        isinstance(count, (bool, np.bool_))
        or not isinstance(count, (int, np.integer))
        or count <= 0
        for count in batch_observation_counts
    ):
        raise ValueError("batch observation counts must be positive integers")
    total_count = sum(int(count) for count in batch_observation_counts)
    if total_count != elapsed_ticks.size:
        raise ValueError(
            f"batch observation counts sum to {total_count}, but elapsed_ticks "
            f"has size {elapsed_ticks.size}"
        )
    for clock in batch_clock_frequencies_hz:
        if clock is None:
            if discount.is_active:
                raise ValueError(
                    "active dependency discount requires a clock per batch"
                )
        elif not isfinite(clock) or clock <= 0.0:
            raise ValueError("batch clock frequencies must be finite and positive")


def compute_latencies(
    elapsed_ticks: NDArray[np.uint64],
    *,
    timer_info: "TimerInfo",
    chain_length: int,
    batch_observation_counts: tuple[int, ...],
    batch_clock_frequencies_hz: tuple[float | None, ...],
    discount: DependencyCostDiscount | None = None,
) -> LatencyObservations:
    if chain_length <= 0:
        raise ValueError("chain length must be positive")
    discount = DependencyCostDiscount() if discount is None else discount
    validate_observation_metadata(
        elapsed_ticks,
        batch_observation_counts=batch_observation_counts,
        batch_clock_frequencies_hz=batch_clock_frequencies_hz,
        discount=discount,
    )

    # The kernel records only the final pass for each tuple, so divide by the
    # number of calls in that pass.
    latencies = timer_info.to_ns(elapsed_ticks) / chain_length
    if discount.cycles_per_call is None or not elapsed_ticks.size:
        return LatencyObservations(latencies)

    # Approximate dependency cost as additive in cycles per call and use the
    # launch-wide clock as the clock of each observation in that batch.
    batch_clocks_hz = np.asarray(batch_clock_frequencies_hz, dtype=np.float64)
    dependency_costs_ns = np.repeat(
        discount.cycles_per_call * 1e9 / batch_clocks_hz, batch_observation_counts
    )
    return LatencyObservations(
        latencies=latencies - dependency_costs_ns,
        mean_dependency_cost_discount=float(np.mean(dependency_costs_ns)),
    )


def require_positive_mean_latency(
    sample_mean: float,
    *,
    domain: str,
    mean_dependency_cost_discount: float | None = None,
) -> None:
    if isfinite(sample_mean) and sample_mean > 0.0:
        return
    detail = f"mean {sample_mean} ns/call"
    if mean_dependency_cost_discount is not None:
        detail = (
            f"{detail}, dependency cost discount "
            f"{mean_dependency_cost_discount} ns/call"
        )
    raise ValueError(
        f"latency mean for {domain!r} must be finite and positive ({detail})"
    )
