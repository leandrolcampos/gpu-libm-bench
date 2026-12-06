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

"""Shared validation for benchmark configuration sections."""

from math import isfinite

from gpu_libm_bench.configs import (
    CollectionConfig,
    StationarityCheckConfig,
    WarmupConfig,
)


def validate_collection_config(collection: CollectionConfig) -> None:
    if type(collection.min_observations) is not int or collection.min_observations < 2:
        raise ValueError(
            "metric.collection.min_observations must be an integer of at least 2 "
            f"(got {collection.min_observations!r})"
        )
    if type(collection.max_observations) is not int:
        raise ValueError(
            "metric.collection.max_observations must be an integer "
            f"(got {collection.max_observations!r})"
        )
    if collection.max_observations < collection.min_observations:
        raise ValueError(
            f"metric.collection.max_observations is {collection.max_observations} "
            "and must be at least metric.collection.min_observations "
            f"({collection.min_observations})"
        )
    require_open_unit_interval(
        collection.confidence_level, "metric.collection.confidence_level"
    )
    require_positive(
        collection.max_relative_error_of_mean,
        "metric.collection.max_relative_error_of_mean",
    )


def validate_stationarity_config(stationarity_check: StationarityCheckConfig) -> None:
    require_open_unit_interval(
        stationarity_check.confidence_level,
        "metric.stationarity_check.confidence_level",
    )
    require_positive(
        stationarity_check.relative_tolerance,
        "metric.stationarity_check.relative_tolerance",
    )


def validate_warmup_config(warmup: WarmupConfig) -> None:
    if warmup.initial_launches < 0:
        raise ValueError(
            "metric.warmup.initial_launches must be nonnegative "
            f"(got {warmup.initial_launches})"
        )
    if warmup.between_kernel_launches < 0:
        raise ValueError(
            "metric.warmup.between_kernel_launches must be nonnegative "
            f"(got {warmup.between_kernel_launches})"
        )


def require_positive(value: float, name: str) -> None:
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive (got {value!r})")


def require_open_unit_interval(value: float, name: str) -> None:
    if not isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1 (got {value!r})")
