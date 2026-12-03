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
from gpu_libm_bench.devices import DeviceContext, DeviceKernel

from .._throttle import ThrottlePolicy
from . import _calibration
from ._calibration import LatencyCalibration, validate_chain_length
from ._config_validation import validate_latency_config
from ._dependency_cost import DependencyCostEstimate, resolve_dependency_discount
from ._measurement import LatencyCollector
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

        selected_kernels = {
            factor: kernels[factor] for factor in config.chain.unroll_factors
        }
        _validate_workload_symbols(selected_kernels)

        first_spec = selected_kernels[config.chain.unroll_factors[0]].spec
        for factor in config.chain.unroll_factors[1:]:
            if selected_kernels[factor].spec != first_spec:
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
        runner.validate_chain_parameters(
            pass_count=max_pass_count, chain_length=max_chain_length
        )

        self._runner = runner
        self._kernels = selected_kernels
        self._discount = resolve_dependency_discount(
            runner,
            enabled=config.chain.discount_dependency_cost,
            dependency_cost=dependency_cost,
        )
        self._config = config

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


def _validate_workload_symbols(kernels: Mapping[int, DeviceKernel]) -> None:
    if len({id(kernel) for kernel in kernels.values()}) != len(kernels):
        raise ValueError("the same latency kernel cannot serve multiple unroll factors")

    symbols = {
        factor: symbol
        for factor, kernel in kernels.items()
        if (symbol := kernel.symbol) is not None
    }
    if not symbols:
        return
    if len(symbols) != len(kernels):
        missing = [factor for factor in kernels if factor not in symbols]
        raise ValueError(
            f"missing latency kernel symbols for unroll factors: {missing}"
        )

    functions = set()
    for factor, symbol in symbols.items():
        suffix = f"Latency{factor}"
        function = symbol.removesuffix(suffix)
        if not symbol.endswith(suffix) or not function:
            raise ValueError(
                f"latency kernel symbol {symbol!r} must match <function>{suffix} "
                f"for unroll factor {factor}"
            )
        functions.add(function)

    if len(functions) != 1:
        raise ValueError("all latency kernel symbols must name the same function")
