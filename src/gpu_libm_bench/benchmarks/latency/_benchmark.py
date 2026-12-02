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

"""Latency benchmark interface."""

from collections.abc import Mapping
from math import isfinite

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import LatencyChainConfig, LatencyConfig
from gpu_libm_bench.devices import DeviceContext, DeviceInfo, DeviceKernel
from gpu_libm_bench.kernels import KernelKind

from .._throttle import ThrottlePolicy
from . import _calibration
from ._calibration import (
    LatencyCalibration,
    round_up_to_multiple,
    validate_chain_length,
)
from ._dependency_cost import DependencyCostEstimate
from ._measurement import LatencyCollector
from ._observations import DependencyCostDiscount
from ._runner import KernelRunner
from ._stationarity import LatencyStationarityChecker


class LatencyBenchmark:
    def __init__(
        self,
        context: DeviceContext,
        kernels: Mapping[int, DeviceKernel],
        *,
        dependency_cost: DependencyCostEstimate | None = None,
        config: LatencyConfig,
    ) -> None:
        validate_latency_config(config)

        missing = [
            factor for factor in config.chain.unroll_factors if factor not in kernels
        ]
        if missing:
            raise ValueError(f"missing latency kernels for unroll factors: {missing}")

        first_spec = kernels[config.chain.unroll_factors[0]].spec
        for factor in config.chain.unroll_factors[1:]:
            if kernels[factor].spec != first_spec:
                raise ValueError("all latency kernels must share the same kernel spec")

        runner = KernelRunner(
            context,
            first_spec,
            throttle=ThrottlePolicy.from_config(config.throttle),
        )

        # Leave room for the doubled chain in the stationarity check.
        max_allowed_length = (
            runner.max_chain_length // 2
            if config.stationarity_check.enabled
            else runner.max_chain_length
        )
        if config.chain.max_length > max_allowed_length:
            raise ValueError(
                f"metric.chain.max_length must be at most {max_allowed_length}"
            )

        self._runner = runner
        self._kernels = {
            factor: kernels[factor] for factor in config.chain.unroll_factors
        }
        self._discount = _resolve_dependency_discount(
            enabled=config.chain.discount_dependency_cost,
            dependency_cost=dependency_cost,
        )
        self._config = config

    @property
    def device_info(self) -> DeviceInfo:
        return self._runner.device_info

    @property
    def config(self) -> LatencyConfig:
        return self._config

    @property
    def is_fixed_workload(self) -> bool:
        return _calibration.is_fixed_workload(self._config)

    def calibrate_workload(
        self,
        pilot_batch: inputs.InputBatch,
        *,
        timer_quantum_ns: float,
        deadline: float,
    ) -> LatencyCalibration:
        return _calibration.calibrate_workload(
            self._runner,
            self._kernels,
            pilot_batch,
            timer_quantum_ns=timer_quantum_ns,
            config=self._config,
            deadline=deadline,
        )

    def warmup(
        self,
        batch: inputs.InputBatch,
        *,
        unroll_factor: int,
        pass_count: int,
        chain_length: int,
        launches: int,
        deadline: float,
    ) -> None:
        validate_chain_length(unroll_factor=unroll_factor, chain_length=chain_length)
        self._runner.warmup(
            self._kernels[unroll_factor],
            batch,
            pass_count=pass_count,
            chain_length=chain_length,
            launches=launches,
            deadline=deadline,
        )

    def create_collector(
        self,
        calibration: LatencyCalibration,
        input_generator: inputs.InputGenerator,
    ) -> LatencyCollector:
        return LatencyCollector(
            self._runner,
            self._kernels[calibration.unroll_factor],
            calibration=calibration,
            input_generator=input_generator,
            discount=self._discount,
            config=self._config.collection,
        )

    def create_stationarity_checker(
        self,
        calibration: LatencyCalibration,
        input_generator: inputs.InputGenerator,
    ) -> LatencyStationarityChecker:
        return LatencyStationarityChecker(
            self._runner,
            self._kernels[calibration.unroll_factor],
            calibration=calibration,
            input_generator=input_generator,
            discount=self._discount,
            config=self._config.stationarity_check,
        )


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

    collection = config.collection
    if collection.min_observations < 2:
        raise ValueError("metric.collection.min_observations must be at least 2")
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

    stationarity_check = config.stationarity_check
    _require_open_unit_interval(
        stationarity_check.confidence_level,
        "metric.stationarity_check.confidence_level",
    )
    _require_positive(
        stationarity_check.relative_tolerance,
        "metric.stationarity_check.relative_tolerance",
    )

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
        or len(set(chain.unroll_factors)) != len(chain.unroll_factors)
        or any(factor not in valid_unroll_factors for factor in chain.unroll_factors)
    ):
        raise ValueError(
            "metric.chain.unroll_factors must be a nonempty list of unique "
            f"values in {valid_unroll_factors}"
        )
    if chain.pass_count < 1:
        raise ValueError("metric.chain.pass_count must be at least 1")
    if chain.min_length < 1:
        raise ValueError("metric.chain.min_length must be at least 1")
    if chain.max_length < chain.min_length:
        raise ValueError("metric.chain.max_length must be >= metric.chain.min_length")
    alignment = max(chain.unroll_factors)
    needs_probes = len(chain.unroll_factors) > 1 or chain.min_length < chain.max_length
    if needs_probes and chain.max_length < 2 * alignment:
        raise ValueError("metric.chain.max_length must allow two aligned probe lengths")
    if round_up_to_multiple(chain.min_length, multiple=alignment) > chain.max_length:
        raise ValueError(
            "metric.chain length range must contain a multiple of the largest "
            "unroll factor"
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


def _resolve_dependency_discount(
    *,
    enabled: bool,
    dependency_cost: DependencyCostEstimate | None,
) -> DependencyCostDiscount:
    if not enabled:
        return DependencyCostDiscount(skip_reason="discount disabled")
    if dependency_cost is None:
        return DependencyCostDiscount(skip_reason="dependency cost unavailable")
    if dependency_cost.cycles_per_call is None:
        return DependencyCostDiscount(skip_reason="calibration inconclusive")
    return DependencyCostDiscount(dependency_cost.cycles_per_call)


def _require_positive(value: float, name: str) -> None:
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _require_open_unit_interval(value: float, name: str) -> None:
    if not isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1")
