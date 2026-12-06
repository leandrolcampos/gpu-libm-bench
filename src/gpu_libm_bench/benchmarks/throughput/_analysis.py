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

"""Throughput summary statistics and the inverted confidence interval."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import inf, sqrt
from statistics import mean, stdev
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from .._statistics import compute_relative_error_of_mean

if TYPE_CHECKING:
    from ._measurement import ThroughputMeasurement


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputResult:
    measurement: "ThroughputMeasurement"
    aggregate: float
    aggregate_lower_bound: float
    aggregate_upper_bound: float
    standard_error_of_aggregate: float
    relative_error_of_aggregate: float
    stdev: float
    min: float
    max: float
    num_observations: int
    mean_clock_hz: float | None
    unit: ClassVar[str] = "Gcall/s"


def analyze(measurement: "ThroughputMeasurement") -> ThroughputResult:
    durations_ms = measurement.durations_ms
    calibration = measurement.calibration
    calls = calibration.num_passes * calibration.batch_size
    mean_duration_ms = mean(durations_ms)
    duration_stdev_ms = stdev(durations_ms)
    num_observations = measurement.num_observations
    aggregate = calls / mean_duration_ms / 1e6
    rates = tuple(calls / duration_ms / 1e6 for duration_ms in durations_ms)
    relative_error_of_duration = compute_relative_error_of_mean(
        sample_mean=mean_duration_ms,
        sample_stdev=duration_stdev_ms,
        num_observations=num_observations,
        alpha=measurement.stage_alpha,
    )
    # The delta method estimates the standard error of the reciprocal.
    standard_error = (
        aggregate * (duration_stdev_ms / mean_duration_ms) / sqrt(num_observations)
    )

    mean_clock_hz = None
    if all(clock_hz is not None for clock_hz in measurement.clock_hz_by_batch):
        clocks_hz = np.asarray(measurement.clock_hz_by_batch, dtype=np.float64)
        mean_clock_hz = float(np.average(clocks_hz, weights=durations_ms))

    return ThroughputResult(
        measurement=measurement,
        aggregate=aggregate,
        aggregate_lower_bound=aggregate / (1.0 + relative_error_of_duration),
        aggregate_upper_bound=aggregate / (1.0 - relative_error_of_duration)
        if relative_error_of_duration < 1.0
        else inf,
        standard_error_of_aggregate=standard_error,
        relative_error_of_aggregate=_invert_relative_error(relative_error_of_duration),
        stdev=stdev(rates),
        min=min(rates),
        max=max(rates),
        num_observations=num_observations,
        mean_clock_hz=mean_clock_hz,
    )


def compute_relative_error_of_aggregate(
    durations_ms: Sequence[float], *, alpha: float
) -> float:
    relative_error_of_duration = compute_relative_error_of_mean(
        sample_mean=mean(durations_ms),
        sample_stdev=stdev(durations_ms),
        num_observations=len(durations_ms),
        alpha=alpha,
    )
    return _invert_relative_error(relative_error_of_duration)


def _invert_relative_error(relative_error_of_duration: float) -> float:
    # The upper endpoint is farther from the estimate in the inverted interval.
    if relative_error_of_duration >= 1.0:
        return inf
    return relative_error_of_duration / (1.0 - relative_error_of_duration)
