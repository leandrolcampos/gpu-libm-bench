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

"""Throughput benchmark interface."""

from collections.abc import Mapping
from copy import deepcopy

from gpu_libm_bench.configs import ThroughputConfig
from gpu_libm_bench.gpu import DeviceInfo, DeviceKernel, DeviceStream
from gpu_libm_bench.inputs import InputGenerator

from .._throttle import ThrottlePolicy
from . import _calibration
from ._calibration import ThroughputCalibration
from ._config_validation import validate_throughput_config
from ._measurement import ThroughputCollector
from ._planning import plan_throughput_geometries, validate_kernel_availability
from ._runner import KernelRunner


class ThroughputBenchmark:
    def __init__(
        self,
        kernels: Mapping[int, DeviceKernel],
        *,
        stream: DeviceStream,
        device_info: DeviceInfo,
        config: ThroughputConfig,
    ) -> None:
        config = deepcopy(config)
        validate_throughput_config(config)
        geometry = config.geometry
        validate_kernel_availability(kernels, unroll_factors=geometry.unroll_factors)
        self._kernels = {factor: kernels[factor] for factor in geometry.unroll_factors}
        _validate_workload_symbols(self._kernels)

        self._search_plan = plan_throughput_geometries(
            device_info,
            self._kernels,
            unroll_factors=geometry.unroll_factors,
            block_sizes=geometry.block_sizes,
            waves_per_grid=geometry.waves_per_grid,
            min_batch_size=config.batch.min_size,
            max_memory_ratio=config.batch.max_memory_ratio,
        )
        self._runner = KernelRunner(
            self._kernels[geometry.unroll_factors[0]].spec,
            stream=stream,
            device_info=device_info,
            throttle=ThrottlePolicy.from_config(config.throttle),
        )
        self._config = config

    @property
    def is_fixed_workload(self) -> bool:
        return _calibration.is_fixed_workload(
            self._search_plan, passes=self._config.passes
        )

    def calibrate_workload(
        self, input_generator: InputGenerator, *, deadline: float
    ) -> ThroughputCalibration:
        return _calibration.calibrate_workload(
            self._runner,
            self._kernels,
            search_plan=self._search_plan,
            input_generator=input_generator,
            deadline=deadline,
            config=self._config,
        )

    def create_collector(
        self,
        calibration: ThroughputCalibration,
        input_generator: InputGenerator,
        *,
        stationarity_generator: InputGenerator,
    ) -> ThroughputCollector:
        launch_plan = calibration.launch_plan
        if launch_plan not in self._search_plan.candidates:
            raise ValueError(
                f"calibrated launch plan is outside the search plan: {launch_plan}"
            )

        passes = self._config.passes
        if not passes.min_passes <= calibration.num_passes <= passes.max_passes:
            raise ValueError(
                f"calibrated num_passes must be in "
                f"[{passes.min_passes}, {passes.max_passes}] "
                f"(got {calibration.num_passes})"
            )

        return ThroughputCollector(
            self._runner,
            self._kernels[launch_plan.unroll_factor],
            calibration=calibration,
            input_generator=input_generator,
            stationarity_generator=stationarity_generator,
            memory_limit_bytes=self._search_plan.memory_limit_bytes,
            stationarity_check=self._config.stationarity_check,
            config=self._config.collection,
        )


def _validate_workload_symbols(kernels: Mapping[int, DeviceKernel]) -> None:
    functions = set()
    for factor, kernel in kernels.items():
        suffix = f"Throughput{factor}"
        symbol = kernel.symbol
        if not symbol.endswith(suffix) or symbol == suffix:
            raise ValueError(
                f"throughput kernel symbol {symbol!r} must match <function>{suffix} "
                f"for unroll factor {factor}"
            )
        functions.add(symbol.removesuffix(suffix))
    if len(functions) != 1:
        raise ValueError("all throughput kernel symbols must name the same function")
