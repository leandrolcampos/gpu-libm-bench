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

"""Shared statistical utilities for benchmarks."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from statistics import mean, stdev

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t  # type: ignore[import-untyped]


@dataclass(frozen=True, slots=True)
class RatioBounds:
    estimate: float
    lower_bound: float
    upper_bound: float


def plan_doubling_stages(min_size: int, max_size: int) -> tuple[int, ...]:
    if min_size < 2:
        raise ValueError("min_size must be at least 2")
    if max_size < min_size:
        raise ValueError("max_size must be greater than or equal to min_size")

    stages = []
    size = min_size
    while size < max_size:
        stages.append(size)
        size *= 2
    stages.append(max_size)
    return tuple(stages)


def spend_stage_alphas(confidence_level: float, num_stages: int) -> tuple[float, ...]:
    if not isfinite(confidence_level) or not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be strictly between 0 and 1")
    if num_stages < 1:
        raise ValueError("num_stages must be at least 1")

    alpha = 1.0 - confidence_level
    if num_stages == 1:
        return (alpha,)

    first = alpha / 2.0
    remaining = first / (num_stages - 1)
    return (first,) + (remaining,) * (num_stages - 1)


def compute_trimmed_mean(
    values: Sequence[float] | NDArray[np.float64],
    *,
    trim_fraction_per_tail: float = 0.1,
) -> float:
    if not isfinite(trim_fraction_per_tail) or not (
        0.0 <= trim_fraction_per_tail < 0.5
    ):
        raise ValueError("trim_fraction_per_tail must be in [0, 0.5)")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("values must be a nonempty one-dimensional sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite")

    num_trimmed_per_tail = int(array.size * trim_fraction_per_tail)
    if num_trimmed_per_tail == 0:
        return float(np.mean(array))
    ordered = np.sort(array)
    return float(np.mean(ordered[num_trimmed_per_tail:-num_trimmed_per_tail]))


def compute_relative_error_of_mean(
    sample_mean: float,
    sample_stdev: float,
    num_observations: int,
    *,
    alpha: float,
) -> float:
    if num_observations < 2:
        raise ValueError("num_observations must be at least 2")
    if not isfinite(sample_mean) or sample_mean <= 0.0:
        raise ValueError("sample_mean must be finite and positive")
    if not isfinite(sample_stdev) or sample_stdev < 0.0:
        raise ValueError("sample_stdev must be finite and nonnegative")
    if not isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")

    if sample_stdev == 0.0:
        return 0.0

    # Relative half-width of the t interval, treating observations as independent.
    quantile = _compute_student_t_quantile(1.0 - alpha / 2.0, num_observations - 1)
    return quantile * sample_stdev / (sample_mean * sqrt(num_observations))


def rotate_latin_square[T](items: Sequence[T], round_index: int) -> tuple[T, ...]:
    if not items:
        raise ValueError("items must not be empty")
    if round_index < 0:
        raise ValueError("round_index must be nonnegative")

    offset = round_index % len(items)
    return (*items[offset:], *items[:offset])


def compute_paired_ratio_bounds(
    *,
    reference_observations: Sequence[float],
    contrast_observations: Sequence[float],
    lower_alpha: float,
    upper_alpha: float,
) -> RatioBounds:
    if len(reference_observations) != len(contrast_observations):
        raise ValueError("reference and contrast must have the same length")
    if len(reference_observations) < 2:
        raise ValueError("at least 2 paired observations are required")
    if any(not isfinite(value) or value <= 0.0 for value in reference_observations):
        raise ValueError("reference observations must be finite and positive")
    if any(not isfinite(value) or value <= 0.0 for value in contrast_observations):
        raise ValueError("contrast observations must be finite and positive")

    # The t bounds assume independent pairs and an adequate t approximation
    # for the mean log-ratio.
    log_ratios = [
        log(contrast_value) - log(reference_value)
        for reference_value, contrast_value in zip(
            reference_observations, contrast_observations, strict=True
        )
    ]
    center = mean(log_ratios)
    degrees_of_freedom = len(log_ratios) - 1
    lower_quantile = _compute_student_t_quantile(1.0 - lower_alpha, degrees_of_freedom)
    upper_quantile = _compute_student_t_quantile(1.0 - upper_alpha, degrees_of_freedom)
    standard_error_of_mean = stdev(log_ratios) / sqrt(len(log_ratios))

    return RatioBounds(
        estimate=exp(center),
        lower_bound=exp(center - lower_quantile * standard_error_of_mean),
        upper_bound=exp(center + upper_quantile * standard_error_of_mean),
    )


def _compute_student_t_quantile(probability: float, degrees_of_freedom: int) -> float:
    if not isfinite(probability) or not (0.0 < probability < 1.0):
        raise ValueError("probability must be strictly between 0 and 1")
    if degrees_of_freedom < 1:
        raise ValueError("degrees_of_freedom must be at least 1")

    return float(t.ppf(probability, degrees_of_freedom))
