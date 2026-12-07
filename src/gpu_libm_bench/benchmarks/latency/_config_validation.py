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

from gpu_libm_bench.configs import LatencyChainConfig, LatencyConfig
from gpu_libm_bench.kernels import KernelKind

from .._config_validation import (
    require_open_unit_interval,
    require_positive,
    validate_collection_config,
    validate_stationarity_config,
    validate_warmup_config,
)
from .._throttle import ThrottlePolicy
from ._calibration import round_up_to_multiple
from ._runner import CHAIN_PARAMETER_MAX


def validate_latency_config(config: LatencyConfig) -> None:
    require_positive(config.case_timeout_s, "metric.case_timeout_s")

    batch = config.batch
    if batch.min_size < 1:
        raise ValueError(
            f"metric.batch.min_size must be at least 1 (got {batch.min_size})"
        )
    if batch.max_size < batch.min_size:
        raise ValueError(
            f"metric.batch.max_size is {batch.max_size} and must be at least "
            f"metric.batch.min_size ({batch.min_size})"
        )
    require_positive(batch.min_duration_ms, "metric.batch.min_duration_ms")
    if (
        not isfinite(batch.max_duration_ms)
        or batch.max_duration_ms < batch.min_duration_ms
    ):
        raise ValueError(
            f"metric.batch.max_duration_ms is {batch.max_duration_ms} and must be "
            f"finite and at least metric.batch.min_duration_ms "
            f"({batch.min_duration_ms})"
        )

    _validate_chain_config(
        config.chain, check_stationarity=config.stationarity_check.enabled
    )

    validate_collection_config(config.collection)
    validate_stationarity_config(config.stationarity_check)
    validate_warmup_config(config.warmup)

    # Construct the policy here to validate throttle settings before creating
    # a runner.
    ThrottlePolicy.from_config(config.throttle)


def _validate_chain_config(
    chain: LatencyChainConfig, *, check_stationarity: bool
) -> None:
    valid_unroll_factors = KernelKind.LATENCY.unroll_factors
    if (
        not chain.unroll_factors
        or any(type(factor) is not int for factor in chain.unroll_factors)
        or len(set(chain.unroll_factors)) != len(chain.unroll_factors)
        or any(factor not in valid_unroll_factors for factor in chain.unroll_factors)
    ):
        raise ValueError(
            "metric.chain.unroll_factors must contain one or more distinct integers "
            f"from {valid_unroll_factors} (got {chain.unroll_factors!r})"
        )
    if type(chain.num_passes) is not int or chain.num_passes < 1:
        raise ValueError(
            "metric.chain.num_passes must be an integer of at least 1 "
            f"(got {chain.num_passes!r})"
        )
    if type(chain.min_length) is not int or chain.min_length < 1:
        raise ValueError(
            "metric.chain.min_length must be an integer of at least 1 "
            f"(got {chain.min_length!r})"
        )
    if type(chain.max_length) is not int:
        raise ValueError(
            f"metric.chain.max_length must be an integer (got {chain.max_length!r})"
        )
    if chain.max_length < chain.min_length:
        raise ValueError(
            f"metric.chain.max_length is {chain.max_length} and must be at least "
            f"metric.chain.min_length ({chain.min_length})"
        )
    pass_limit = CHAIN_PARAMETER_MAX - int(check_stationarity)
    length_limit = CHAIN_PARAMETER_MAX // (2 if check_stationarity else 1)
    if chain.num_passes > pass_limit:
        message = (
            f"metric.chain.num_passes is {chain.num_passes} and must be at most "
            f"{pass_limit}"
        )
        if check_stationarity:
            message += " because the stationarity check adds one pass"
        raise ValueError(message)
    if chain.max_length > length_limit:
        message = (
            f"metric.chain.max_length is {chain.max_length} and must be at most "
            f"{length_limit}"
        )
        if check_stationarity:
            message += " because the stationarity check doubles the chain length"
        raise ValueError(message)

    _validate_chain_alignment(chain, length_limit=length_limit)
    require_positive(chain.min_pass_duration_us, "metric.chain.min_pass_duration_us")
    if (
        not isfinite(chain.max_pass_duration_us)
        or chain.max_pass_duration_us < chain.min_pass_duration_us
    ):
        raise ValueError(
            f"metric.chain.max_pass_duration_us is {chain.max_pass_duration_us} and "
            "must be finite and at least metric.chain.min_pass_duration_us "
            f"({chain.min_pass_duration_us})"
        )
    require_open_unit_interval(
        chain.max_fixed_cost_ratio, "metric.chain.max_fixed_cost_ratio"
    )
    require_open_unit_interval(
        chain.max_quantization_error, "metric.chain.max_quantization_error"
    )


def _validate_chain_alignment(chain: LatencyChainConfig, *, length_limit: int) -> None:
    alignment = lcm(*chain.unroll_factors)
    needs_probes = len(chain.unroll_factors) > 1 or chain.min_length < chain.max_length
    if needs_probes and chain.max_length < 2 * alignment:
        raise ValueError(
            f"metric.chain.max_length is {chain.max_length}. With unroll factors "
            f"{chain.unroll_factors}, set it to at least {2 * alignment} calls so "
            "calibration can measure two chain lengths divisible by every factor."
        )
    for factor in chain.unroll_factors:
        next_multiple = round_up_to_multiple(chain.min_length, multiple=factor)
        if next_multiple <= chain.max_length:
            continue

        previous_multiple = next_multiple - factor
        if not needs_probes:
            length = (
                next_multiple if next_multiple <= length_limit else previous_multiple
            )
            correction = (
                f"Set both min_length and max_length to {length} to keep the "
                "chain length fixed"
            )
        elif next_multiple > length_limit:
            correction = f"Lower min_length to {previous_multiple}"
        elif previous_multiple < 1:
            correction = f"Raise max_length to {next_multiple}"
        else:
            correction = (
                f"Lower min_length to {previous_multiple} or raise max_length "
                f"to {next_multiple}"
            )
        raise ValueError(
            f"metric.chain length range [{chain.min_length}, {chain.max_length}] "
            f"contains no multiple of unroll factor {factor}. {correction}."
        )
