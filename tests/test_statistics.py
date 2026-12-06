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

"""Tests for shared statistical utilities."""

from math import exp, inf, log, nan, sqrt
from statistics import mean, stdev

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import t  # type: ignore[import-untyped]

from gpu_libm_bench.benchmarks._statistics import (
    compute_paired_ratio_bounds,
    compute_relative_error_of_mean,
    compute_trimmed_mean,
    plan_doubling_stages,
    rotate_latin_square,
    spend_stage_alphas,
)


@pytest.mark.parametrize(
    ("min_size", "max_size", "expected"),
    [
        (2048, 32768, (2048, 4096, 8192, 16384, 32768)),
        (16, 64, (16, 32, 64)),
        (16, 16, (16,)),
        (16, 50, (16, 32, 50)),
    ],
)
def test_plan_doubling_stages_builds_expected_schedule(
    min_size: int, max_size: int, expected: tuple[int, ...]
) -> None:
    assert plan_doubling_stages(min_size, max_size) == expected


@pytest.mark.parametrize(("min_size", "max_size"), [(1, 16), (0, 8), (32, 16)])
def test_plan_doubling_stages_rejects_invalid_bounds(
    min_size: int, max_size: int
) -> None:
    with pytest.raises(ValueError):
        plan_doubling_stages(min_size, max_size)


@pytest.mark.parametrize(
    ("confidence_level", "num_stages", "expected"),
    [
        (0.95, 1, (0.05,)),
        (0.95, 3, (0.025, 0.0125, 0.0125)),
        (0.95, 5, (0.025, 0.00625, 0.00625, 0.00625, 0.00625)),
    ],
)
def test_spend_stage_alphas_splits_type_i_error_across_stages(
    confidence_level: float, num_stages: int, expected: tuple[float, ...]
) -> None:
    alphas = spend_stage_alphas(confidence_level, num_stages)

    assert alphas == pytest.approx(expected)
    assert sum(alphas) == pytest.approx(1.0 - confidence_level)


@pytest.mark.parametrize(
    ("confidence_level", "num_stages"),
    [(0.0, 3), (1.0, 3), (nan, 3), (0.95, 0)],
)
def test_spend_stage_alphas_rejects_invalid_arguments(
    confidence_level: float, num_stages: int
) -> None:
    with pytest.raises(ValueError):
        spend_stage_alphas(confidence_level, num_stages)


def test_compute_trimmed_mean_trims_both_tails() -> None:
    # 32 observations: 10 at 10.0, 21 at 20.0, 1 preemption outlier at 500.0.
    # Trimming 10% from each tail drops 3 lowest and 3 highest observations.
    values = [10.0] * 10 + [20.0] * 21 + [500.0]
    expected = (7 * 10.0 + 19 * 20.0) / 26

    assert compute_trimmed_mean(values) == pytest.approx(expected)
    assert compute_trimmed_mean([10.0, 20.0, 30.0]) == pytest.approx(20.0)
    assert compute_trimmed_mean(values, trim_fraction_per_tail=0.0) == pytest.approx(
        mean(values)
    )


@pytest.mark.parametrize(("size", "expected"), [(9, 20.0), (10, 10.0)])
def test_trimmed_mean_first_trims_at_ten_samples(size, expected) -> None:
    assert compute_trimmed_mean([10.0] * (size - 1) + [100.0]) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    ("values", "trim_fraction_per_tail"),
    [
        ([], 0.1),
        (np.array([[1.0, 2.0]]), 0.1),
        ([1.0, nan], 0.1),
        ([1.0, inf], 0.1),
        ([1.0, 2.0], -0.1),
        ([1.0, 2.0], 0.5),
        ([1.0, 2.0], nan),
    ],
)
def test_compute_trimmed_mean_rejects_invalid_arguments(
    values: list[float] | NDArray[np.float64], trim_fraction_per_tail: float
) -> None:
    with pytest.raises(ValueError):
        compute_trimmed_mean(values, trim_fraction_per_tail=trim_fraction_per_tail)


def test_compute_relative_error_of_mean_uses_two_sided_t_half_width() -> None:
    assert compute_relative_error_of_mean(10.0, 0.0, 16, alpha=0.05) == 0.0

    expected = float(t.ppf(0.975, 15)) * 2.0 / (10.0 * sqrt(16))
    assert compute_relative_error_of_mean(10.0, 2.0, 16, alpha=0.05) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    ("sample_mean", "sample_stdev", "num_observations", "alpha"),
    [
        (10.0, 1.0, 1, 0.05),
        (0.0, 1.0, 16, 0.05),
        (inf, 1.0, 16, 0.05),
        (10.0, -0.1, 16, 0.05),
        (10.0, nan, 16, 0.05),
        (10.0, 1.0, 16, 0.0),
        (10.0, 1.0, 16, 1.0),
    ],
)
def test_compute_relative_error_of_mean_rejects_invalid_inputs(
    sample_mean: float, sample_stdev: float, num_observations: int, alpha: float
) -> None:
    with pytest.raises(ValueError):
        compute_relative_error_of_mean(
            sample_mean, sample_stdev, num_observations, alpha=alpha
        )


def test_rotate_latin_square_rotates_cyclically_and_validates_inputs() -> None:
    items = ("ref", "2x_chain", "plus_1_pass")

    assert rotate_latin_square(items, 0) == ("ref", "2x_chain", "plus_1_pass")
    assert rotate_latin_square(items, 1) == ("2x_chain", "plus_1_pass", "ref")
    assert rotate_latin_square(items, 2) == ("plus_1_pass", "ref", "2x_chain")
    assert rotate_latin_square(items, 3) == ("ref", "2x_chain", "plus_1_pass")

    with pytest.raises(ValueError, match="empty"):
        rotate_latin_square((), 0)
    with pytest.raises(ValueError, match="round_index"):
        rotate_latin_square(items, -1)


def test_compute_paired_ratio_bounds_supports_symmetric_and_asymmetric_alphas() -> None:
    reference_observations = (100.0, 102.0, 98.0, 101.0)
    contrast_observations = (101.0, 104.0, 97.0, 103.0)
    log_ratios = [
        log(contrast_value) - log(reference_value)
        for reference_value, contrast_value in zip(
            reference_observations, contrast_observations, strict=True
        )
    ]
    center = mean(log_ratios)
    standard_error_of_mean = stdev(log_ratios) / sqrt(len(log_ratios))

    symmetric = compute_paired_ratio_bounds(
        reference_observations=reference_observations,
        contrast_observations=contrast_observations,
        lower_alpha=0.025,
        upper_alpha=0.025,
    )
    t_sym = float(t.ppf(0.975, 3))
    assert symmetric.estimate == pytest.approx(exp(center))
    assert symmetric.lower_bound == pytest.approx(
        exp(center - t_sym * standard_error_of_mean)
    )
    assert symmetric.upper_bound == pytest.approx(
        exp(center + t_sym * standard_error_of_mean)
    )

    asymmetric = compute_paired_ratio_bounds(
        reference_observations=reference_observations,
        contrast_observations=contrast_observations,
        lower_alpha=0.025 / 3,
        upper_alpha=0.025,
    )
    t_low = float(t.ppf(1.0 - 0.025 / 3, 3))
    assert asymmetric.estimate == pytest.approx(exp(center))
    assert asymmetric.lower_bound == pytest.approx(
        exp(center - t_low * standard_error_of_mean)
    )
    assert asymmetric.upper_bound == pytest.approx(
        exp(center + t_sym * standard_error_of_mean)
    )
    assert asymmetric.lower_bound < symmetric.lower_bound


@pytest.mark.parametrize(
    ("reference_observations", "contrast_observations"),
    [
        ((10.0, 20.0), (10.0,)),
        ((10.0,), (10.0,)),
        ((0.0, 10.0), (10.0, 10.0)),
        ((10.0, 10.0), (10.0, -1.0)),
        ((10.0, nan), (10.0, 10.0)),
    ],
)
def test_compute_paired_ratio_bounds_rejects_invalid_observations(
    reference_observations: tuple[float, ...], contrast_observations: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError):
        compute_paired_ratio_bounds(
            reference_observations=reference_observations,
            contrast_observations=contrast_observations,
            lower_alpha=0.025,
            upper_alpha=0.025,
        )
