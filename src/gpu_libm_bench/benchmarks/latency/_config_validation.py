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

"""Validation of latency benchmark configuration."""

from math import isfinite, lcm

from gpu_libm_bench.configs import (
    CollectionConfig,
    LatencyChainConfig,
    LatencyConfig,
    StationarityCheckConfig,
)
from gpu_libm_bench.kernels import KernelKind

from .._throttle import ThrottlePolicy
from ._calibration import round_up_to_multiple


def validate_latency_config(config: LatencyConfig) -> None:
    _require_positive(config.case_timeout_s, "metric.case_timeout_s")

    batch = config.batch
    if batch.min_size < 1:
        raise ValueError("metric.batch.min_size must be at least 1")
    if batch.max_size < batch.min_size:
        raise ValueError("metric.batch.max_size must be >= metric.batch.min_size")
    _require_positive(batch.min_duration_ms, "metric.batch.min_duration_ms")
    if (
        not isfinite(batch.max_duration_ms)
        or batch.max_duration_ms < batch.min_duration_ms
    ):
        raise ValueError(
            "metric.batch.max_duration_ms must be finite and >= "
            "metric.batch.min_duration_ms"
        )

    _validate_chain_config(config.chain)

    validate_collection_config(config.collection)
    validate_stationarity_config(config.stationarity_check)

    if config.warmup.initial_launches < 0:
        raise ValueError("metric.warmup.initial_launches must be nonnegative")
    if config.warmup.between_kernel_launches < 0:
        raise ValueError("metric.warmup.between_kernel_launches must be nonnegative")

    # Reuse ThrottlePolicy's validation for the configuration values.
    ThrottlePolicy.from_config(config.throttle)


def _validate_chain_config(chain: LatencyChainConfig) -> None:
    valid_unroll_factors = KernelKind.LATENCY.unroll_factors
    if (
        not chain.unroll_factors
        or any(type(factor) is not int for factor in chain.unroll_factors)
        or len(set(chain.unroll_factors)) != len(chain.unroll_factors)
        or any(factor not in valid_unroll_factors for factor in chain.unroll_factors)
    ):
        raise ValueError(
            "metric.chain.unroll_factors must be a nonempty list of unique "
            f"values in {valid_unroll_factors}"
        )
    if type(chain.pass_count) is not int or chain.pass_count < 1:
        raise ValueError("metric.chain.pass_count must be an integer of at least 1")
    if type(chain.min_length) is not int or chain.min_length < 1:
        raise ValueError("metric.chain.min_length must be an integer of at least 1")
    if type(chain.max_length) is not int:
        raise ValueError("metric.chain.max_length must be an integer")
    if chain.max_length < chain.min_length:
        raise ValueError("metric.chain.max_length must be >= metric.chain.min_length")
    alignment = lcm(*chain.unroll_factors)
    needs_probes = len(chain.unroll_factors) > 1 or chain.min_length < chain.max_length
    if needs_probes and chain.max_length < 2 * alignment:
        raise ValueError("metric.chain.max_length must allow two aligned probe lengths")
    for factor in chain.unroll_factors:
        if round_up_to_multiple(chain.min_length, multiple=factor) > chain.max_length:
            raise ValueError(
                "metric.chain length range must contain a multiple of "
                f"unroll factor {factor}"
            )
    _require_positive(chain.min_pass_duration_us, "metric.chain.min_pass_duration_us")
    if (
        not isfinite(chain.max_pass_duration_us)
        or chain.max_pass_duration_us < chain.min_pass_duration_us
    ):
        raise ValueError(
            "metric.chain.max_pass_duration_us must be finite and >= "
            "metric.chain.min_pass_duration_us"
        )
    _require_open_unit_interval(
        chain.max_fixed_cost_ratio, "metric.chain.max_fixed_cost_ratio"
    )
    _require_open_unit_interval(
        chain.max_quantization_error, "metric.chain.max_quantization_error"
    )


def validate_collection_config(collection: CollectionConfig) -> None:
    if type(collection.min_observations) is not int or collection.min_observations < 2:
        raise ValueError(
            "metric.collection.min_observations must be an integer of at least 2"
        )
    if type(collection.max_observations) is not int:
        raise ValueError("metric.collection.max_observations must be an integer")
    if collection.max_observations < collection.min_observations:
        raise ValueError(
            "metric.collection.max_observations must be >= "
            "metric.collection.min_observations"
        )
    _require_open_unit_interval(
        collection.confidence_level, "metric.collection.confidence_level"
    )
    _require_positive(
        collection.max_relative_error_of_mean,
        "metric.collection.max_relative_error_of_mean",
    )


def validate_stationarity_config(stationarity_check: StationarityCheckConfig) -> None:
    _require_open_unit_interval(
        stationarity_check.confidence_level,
        "metric.stationarity_check.confidence_level",
    )
    _require_positive(
        stationarity_check.relative_tolerance,
        "metric.stationarity_check.relative_tolerance",
    )


def _require_positive(value: float, name: str) -> None:
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _require_open_unit_interval(value: float, name: str) -> None:
    if not isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1")
