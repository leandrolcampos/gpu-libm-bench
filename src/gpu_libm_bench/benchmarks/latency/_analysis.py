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

"""Latency summary statistics."""

from dataclasses import dataclass
from math import sqrt
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numpy.typing import NDArray

from .._statistics import compute_relative_error_of_mean
from ._observations import compute_latencies, require_positive_mean_latency

if TYPE_CHECKING:
    from ._measurement import LatencyMeasurement


@dataclass(frozen=True, slots=True)
class LatencyResult:
    measurement: "LatencyMeasurement"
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


def analyze(measurement: "LatencyMeasurement") -> LatencyResult:
    num_observations = measurement.num_observations
    if num_observations < 2:
        raise ValueError("latency analysis requires at least 2 observations")

    observations = compute_latencies(
        measurement.elapsed_ticks,
        timer_info=measurement.device_info.timer_info,
        chain_length=measurement.calibration.chain_length,
        batch_observation_counts=measurement.batch_observation_counts,
        batch_clock_frequencies_hz=measurement.batch_clock_frequencies_hz,
        discount=measurement.discount,
    )
    latencies = observations.latencies
    sample_mean = float(np.mean(latencies))
    require_positive_mean_latency(
        sample_mean,
        domain=measurement.domain,
        mean_dependency_cost_discount=observations.mean_dependency_cost_discount,
    )
    sample_stdev = float(np.std(latencies, ddof=1))
    # The per-tuple standard error assumes negligible correlation, including
    # between observations from the same launch.
    standard_error_of_mean = sample_stdev / sqrt(num_observations)
    relative_error_of_mean = compute_relative_error_of_mean(
        sample_mean=sample_mean,
        sample_stdev=sample_stdev,
        count=num_observations,
        alpha=measurement.stage_alpha,
    )

    mean_clock_hz = None
    if all(clock is not None for clock in measurement.batch_clock_frequencies_hz):
        clocks = np.asarray(measurement.batch_clock_frequencies_hz, dtype=np.float64)
        mean_clock_hz = float(
            np.average(clocks, weights=measurement.batch_observation_counts)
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
        mean_dependency_cost_discount=observations.mean_dependency_cost_discount,
        dependency_cost_skip_reason=measurement.discount.skip_reason,
    )
