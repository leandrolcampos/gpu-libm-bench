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
from copy import deepcopy

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import LatencyConfig
from gpu_libm_bench.devices import DeviceContext, DeviceInfo, DeviceKernel

from .._throttle import ThrottlePolicy
from . import _calibration
from ._calibration import LatencyCalibration, validate_chain_length
from ._config_validation import validate_latency_config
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
        config = deepcopy(config)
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

        max_pass_count = config.chain.pass_count
        max_chain_length = config.chain.max_length
        if config.stationarity_check.enabled:
            max_pass_count += 1
            max_chain_length *= 2
        runner.validate_launch_counts(
            pass_count=max_pass_count, chain_length=max_chain_length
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
        return deepcopy(self._config)

    @property
    def is_fixed_workload(self) -> bool:
        return _calibration.is_fixed_workload(self._config)

    def calibrate_workload(
        self,
        calibration_batch: inputs.InputBatch,
        *,
        timer_quantum_ns: float,
        deadline: float,
    ) -> LatencyCalibration:
        return _calibration.calibrate_workload(
            self._runner,
            self._kernels,
            calibration_batch,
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
