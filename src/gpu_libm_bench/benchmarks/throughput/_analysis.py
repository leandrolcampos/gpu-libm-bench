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
from math import inf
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
    relative_error_of_mean: float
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
    aggregate = calls / mean(durations_ms) / 1e6
    rates = tuple(calls / duration_ms / 1e6 for duration_ms in durations_ms)
    relative_error = compute_duration_relative_error(
        durations_ms, alpha=measurement.stage_alpha
    )

    mean_clock_hz = None
    if all(clock_hz is not None for clock_hz in measurement.clock_hz_by_batch):
        clocks_hz = np.asarray(measurement.clock_hz_by_batch, dtype=np.float64)
        mean_clock_hz = float(np.average(clocks_hz, weights=durations_ms))

    return ThroughputResult(
        measurement=measurement,
        aggregate=aggregate,
        aggregate_lower_bound=aggregate / (1.0 + relative_error),
        aggregate_upper_bound=aggregate / (1.0 - relative_error)
        if relative_error < 1.0
        else inf,
        relative_error_of_mean=relative_error,
        stdev=stdev(rates),
        min=min(rates),
        max=max(rates),
        num_observations=measurement.num_observations,
        mean_clock_hz=mean_clock_hz,
    )


def compute_duration_relative_error(
    durations_ms: Sequence[float], *, alpha: float
) -> float:
    return compute_relative_error_of_mean(
        sample_mean=mean(durations_ms),
        sample_stdev=stdev(durations_ms),
        num_observations=len(durations_ms),
        alpha=alpha,
    )
