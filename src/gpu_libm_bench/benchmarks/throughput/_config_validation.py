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

"""Validation of throughput configuration and kernel ABI limits."""

from gpu_libm_bench.configs import ThroughputConfig
from gpu_libm_bench.kernels import KernelKind

from .._config_validation import (
    require_open_unit_interval,
    require_positive,
    validate_collection_config,
    validate_stationarity_config,
    validate_warmup_config,
)
from .._throttle import ThrottlePolicy
from ._planning import validate_planning_parameters
from ._runner import NUM_PASSES_MAX


def validate_throughput_config(config: ThroughputConfig) -> None:
    require_positive(config.case_timeout_s, "metric.case_timeout_s")
    for name, value in (
        ("search.num_finalists", config.search.num_finalists),
        ("search.screening_launches", config.search.screening_launches),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(
                f"metric.{name} must be a positive integer (got {value!r})"
            )

    geometry = config.geometry
    validate_planning_parameters(
        unroll_factors=geometry.unroll_factors,
        block_sizes=geometry.block_sizes,
        waves_per_grid=geometry.waves_per_grid,
        min_batch_size=config.batch.min_size,
        max_memory_ratio=config.batch.max_memory_ratio,
        diagnostic_names={
            "unroll_factors": "metric.geometry.unroll_factors",
            "block_sizes": "metric.geometry.block_sizes",
            "waves_per_grid": "metric.geometry.waves_per_grid",
            "min_batch_size": "metric.batch.min_size",
            "max_memory_ratio": "metric.batch.max_memory_ratio",
        },
    )
    valid_factors = KernelKind.THROUGHPUT.unroll_factors
    if any(factor not in valid_factors for factor in geometry.unroll_factors):
        raise ValueError(
            f"metric.geometry.unroll_factors must be chosen from {valid_factors} "
            f"(got {geometry.unroll_factors!r})"
        )

    passes = config.passes
    pass_limit = (
        NUM_PASSES_MAX // 2 if config.stationarity_check.enabled else NUM_PASSES_MAX
    )
    if type(passes.min_passes) is not int or not 1 <= passes.min_passes <= pass_limit:
        raise ValueError(
            f"metric.passes.min_passes must be an integer in [1, {pass_limit}] "
            f"(got {passes.min_passes!r})"
        )
    if (
        type(passes.max_passes) is not int
        or not passes.min_passes <= passes.max_passes <= pass_limit
    ):
        raise ValueError(
            f"metric.passes.max_passes must be an integer in "
            f"[{passes.min_passes}, {pass_limit}] (got {passes.max_passes!r})"
        )
    _validate_duration_window(
        min_ms=passes.min_launch_duration_ms,
        max_ms=passes.max_launch_duration_ms,
        section="passes",
        kind="launch",
    )
    _validate_duration_window(
        min_ms=config.search.min_screening_duration_ms,
        max_ms=config.search.max_screening_duration_ms,
        section="search",
        kind="screening",
    )
    require_open_unit_interval(
        passes.max_fixed_cost_ratio, "metric.passes.max_fixed_cost_ratio"
    )
    validate_collection_config(config.collection)
    validate_stationarity_config(config.stationarity_check)
    validate_warmup_config(config.warmup)
    # Construct the policy here to validate throttle settings before creating
    # a runner.
    ThrottlePolicy.from_config(config.throttle)


def _validate_duration_window(
    *, min_ms: float, max_ms: float, section: str, kind: str
) -> None:
    min_field = f"metric.{section}.min_{kind}_duration_ms"
    max_field = f"metric.{section}.max_{kind}_duration_ms"
    require_positive(min_ms, min_field)
    require_positive(max_ms, max_field)
    if max_ms < min_ms:
        raise ValueError(
            f"{max_field} ({max_ms}) must be at least {min_field} ({min_ms})"
        )
