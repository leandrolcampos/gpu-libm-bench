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

"""Statistical analysis of latency measurements."""

from dataclasses import dataclass
from math import sqrt
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from .._sequential import compute_relative_error_of_mean
from ._dependency_cost import DependencyCostEstimate, discount_dependency_cost
from ._measurement import LatencyMeasurement


@dataclass(frozen=True, slots=True)
class LatencyResult:
    measurement: LatencyMeasurement
    latencies: NDArray[np.float64]
    mean: float
    stdev: float
    min: float
    max: float
    num_observations: int
    standard_error_of_mean: float
    relative_error_of_mean: float
    mean_clock_hz: float | None = None
    mean_dependency_cost_discount: float | None = None
    dependency_cost_skip_reason: str | None = None
    unit: ClassVar[str] = "ns/call"


def analyze(
    measurement: LatencyMeasurement,
    *,
    dependency_cost: DependencyCostEstimate | None = None,
    should_discount_dependency_cost: bool = True,
) -> LatencyResult:
    if measurement.elapsed_ticks.size < 2:
        raise ValueError("latency analysis requires at least 2 observations")

    raw_latencies = (
        measurement.device_info.timer_info.to_ns(measurement.elapsed_ticks)
        / measurement.calibration.chain_length
    )
    mean_dependency_cost_discount: float | None = None
    dependency_cost_skip_reason: str | None = None
    if not should_discount_dependency_cost:
        latencies = raw_latencies
        dependency_cost_skip_reason = "discount disabled"
    elif dependency_cost is None:
        latencies = raw_latencies
    else:
        discounted = discount_dependency_cost(
            raw_latencies,
            dependency_cost,
            clock_frequencies_hz=measurement.clock_frequencies_hz,
        )
        latencies = discounted.latencies_ns
        mean_dependency_cost_discount = discounted.mean_dependency_cost_ns
        dependency_cost_skip_reason = discounted.skip_reason

    sample_mean = float(np.mean(latencies))
    sample_stdev = float(np.std(latencies, ddof=1))
    num_observations = int(latencies.size)
    standard_error_of_mean = sample_stdev / sqrt(num_observations)
    relative_error_of_mean = compute_relative_error_of_mean(
        sample_mean, sample_stdev, num_observations, alpha=measurement.stage_alpha
    )
    mean_clock_hz = (
        float(np.mean(measurement.clock_frequencies_hz))
        if measurement.clock_frequencies_hz is not None
        else None
    )

    return LatencyResult(
        measurement=measurement,
        latencies=latencies,
        mean=sample_mean,
        stdev=sample_stdev,
        min=float(np.min(latencies)),
        max=float(np.max(latencies)),
        num_observations=num_observations,
        standard_error_of_mean=standard_error_of_mean,
        relative_error_of_mean=relative_error_of_mean,
        mean_clock_hz=mean_clock_hz,
        mean_dependency_cost_discount=mean_dependency_cost_discount,
        dependency_cost_skip_reason=dependency_cost_skip_reason,
    )
