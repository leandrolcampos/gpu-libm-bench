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

"""Sequential doubling-stage latency measurement collection."""

from dataclasses import dataclass
from math import inf

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import EstimationConfig
from gpu_libm_bench.devices import DeviceInfo, DeviceKernel

from .._sequential import (
    compute_relative_error_of_mean,
    plan_doubling_stages,
    spend_stage_alphas,
)
from ._calibration import LatencyCalibration
from ._dependency_cost import DependencyCostEstimate, discount_dependency_cost
from ._runner import KernelRunner
from ._stationarity import LatencyStationarityResult


@dataclass(frozen=True, slots=True)
class LatencyMeasurement:
    domain: str
    device_info: DeviceInfo
    calibration: LatencyCalibration
    elapsed_ticks: NDArray[np.uint64]
    clock_frequencies_hz: NDArray[np.float64] | None
    num_batches: int
    stage_alpha: float
    stationarity: LatencyStationarityResult


class LatencyCollector:
    def __init__(
        self,
        runner: KernelRunner,
        kernel: DeviceKernel,
        *,
        calibration: LatencyCalibration,
        config: EstimationConfig,
        input_generator: inputs.InputGenerator,
        dependency_cost: DependencyCostEstimate | None = None,
    ) -> None:
        self._runner = runner
        self._kernel = kernel
        self._domain = input_generator.domain
        self._calibration = calibration
        self._config = config
        self._batches = input_generator.batches(calibration.batch_size)
        self._pending_batch: inputs.InputBatch | None = None
        self._dependency_cost = dependency_cost
        self._require_clock = (
            dependency_cost is not None and dependency_cost.cycles_per_call is not None
        )

        self._stages = plan_doubling_stages(
            config.min_observations, config.max_observations
        )
        self._alphas = spend_stage_alphas(config.confidence_level, len(self._stages))
        self._stage_index = 0
        self._finished = False

        self._ticks_by_batch: list[NDArray[np.uint64]] = []
        self._clocks_by_batch: list[NDArray[np.float64]] = []
        self._has_all_clocks = True
        self._num_observations = 0
        self._num_batches = 0

    @property
    def is_finished(self) -> bool:
        return self._finished

    def measure_next_batch(self, *, deadline: float = inf) -> None:
        if self._finished:
            return

        target_observations = self._stages[self._stage_index]
        remaining = target_observations - self._num_observations
        batch = self._next_batch(remaining)

        ticks, clock_hz = self._runner.measure_batch(
            self._kernel,
            batch,
            pass_count=self._calibration.pass_count,
            chain_length=self._calibration.chain_length,
            deadline=deadline,
            require_clock=self._require_clock,
        )
        self._ticks_by_batch.append(ticks)
        if clock_hz is not None:
            self._clocks_by_batch.append(
                np.full(batch.size, clock_hz, dtype=np.float64)
            )
        else:
            self._has_all_clocks = False
        self._num_observations += batch.size
        self._num_batches += 1

        if self._num_observations < target_observations:
            return
        if (
            self._stage_index == len(self._stages) - 1
            or self._compute_relative_error_of_mean()
            <= self._config.max_relative_error_of_mean
        ):
            self._finished = True
        else:
            self._stage_index += 1

    def build_measurement(
        self, stationarity: LatencyStationarityResult
    ) -> LatencyMeasurement:
        if not self._finished:
            raise RuntimeError("latency collection has not finished")

        elapsed_ticks, clocks = self._assemble_observations()
        return LatencyMeasurement(
            domain=self._domain,
            device_info=self._runner.device_info,
            calibration=self._calibration,
            elapsed_ticks=elapsed_ticks,
            clock_frequencies_hz=clocks,
            num_batches=self._num_batches,
            stage_alpha=self._alphas[self._stage_index],
            stationarity=stationarity,
        )

    def _next_batch(self, max_size: int) -> inputs.InputBatch:
        if self._pending_batch is not None:
            batch = self._pending_batch
            self._pending_batch = None
        else:
            batch = next(self._batches)

        if batch.size > max_size:
            self._pending_batch = batch[max_size:]
            batch = batch[:max_size]
        return batch

    def _assemble_observations(
        self,
    ) -> tuple[NDArray[np.uint64], NDArray[np.float64] | None]:
        elapsed_ticks = np.concatenate(self._ticks_by_batch)
        clocks = (
            np.concatenate(self._clocks_by_batch)
            if self._has_all_clocks and self._clocks_by_batch
            else None
        )
        return elapsed_ticks, clocks

    def _compute_relative_error_of_mean(self) -> float:
        elapsed_ticks, clocks = self._assemble_observations()
        raw_latencies = (
            self._runner.device_info.timer_info.to_ns(elapsed_ticks)
            / self._calibration.chain_length
        )
        if self._dependency_cost is not None:
            latencies = discount_dependency_cost(
                raw_latencies,
                self._dependency_cost,
                clock_frequencies_hz=clocks,
            ).latencies_ns
        else:
            latencies = raw_latencies

        return compute_relative_error_of_mean(
            float(np.mean(latencies)),
            float(np.std(latencies, ddof=1)),
            latencies.size,
            alpha=self._alphas[self._stage_index],
        )
