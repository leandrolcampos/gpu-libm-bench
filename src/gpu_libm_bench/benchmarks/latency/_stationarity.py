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

"""Sequential bilateral TOST stationarity check in Latin Square order."""

from dataclasses import dataclass
from enum import StrEnum
from math import inf

import numpy as np

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import StationarityCheckConfig
from gpu_libm_bench.devices import DeviceKernel

from .._sequential import (
    RatioBounds,
    compute_paired_ratio_bounds,
    plan_doubling_stages,
    rotate_latin_square,
    spend_stage_alphas,
)
from ._calibration import LatencyCalibration
from ._dependency_cost import DependencyCostEstimate, discount_dependency_cost
from ._runner import KernelRunner

_BATCH_SIZE = 8
_MIN_ROUNDS = 16
_MAX_ROUNDS = 64


@dataclass(frozen=True, slots=True)
class _CheckConfig:
    name: str
    pass_count: int
    chain_length: int


class LatencyStationarityStatus(StrEnum):
    STATIONARY = "stationary"
    DRIFT_DETECTED = "drift_detected"
    INCONCLUSIVE = "inconclusive"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class LatencyContrastResult:
    name: str
    pass_count: int
    chain_length: int
    bounds: RatioBounds
    drift_bounds: RatioBounds


@dataclass(frozen=True, slots=True)
class LatencyStationarityResult:
    status: LatencyStationarityStatus
    rounds_completed: int
    contrasts: tuple[LatencyContrastResult, ...] = ()


class LatencyStationarityChecker:
    def __init__(
        self,
        runner: KernelRunner,
        kernel: DeviceKernel,
        *,
        calibration: LatencyCalibration,
        config: StationarityCheckConfig,
        input_generator: inputs.InputGenerator,
        dependency_cost: DependencyCostEstimate | None = None,
    ) -> None:
        self._runner = runner
        self._kernel = kernel
        self._calibration = calibration
        self._config = config
        self._batches = input_generator.batches(_BATCH_SIZE)
        self._dependency_cost = dependency_cost
        self._require_clock = (
            dependency_cost is not None and dependency_cost.cycles_per_call is not None
        )

        self._configs = (
            _CheckConfig("ref", calibration.pass_count, calibration.chain_length),
            _CheckConfig(
                "2x_chain", calibration.pass_count, 2 * calibration.chain_length
            ),
            _CheckConfig(
                "plus_1_pass", calibration.pass_count + 1, calibration.chain_length
            ),
        )
        self._stages = plan_doubling_stages(_MIN_ROUNDS, _MAX_ROUNDS)
        self._alphas = spend_stage_alphas(config.confidence_level, len(self._stages))

        self._stage_index = 0
        self._rounds_completed = 0
        self._round_means: dict[str, list[float]] = {
            config.name: [] for config in self._configs
        }
        self._result: LatencyStationarityResult | None = None

    @property
    def is_finished(self) -> bool:
        return self._result is not None

    @property
    def result(self) -> LatencyStationarityResult:
        if self._result is None:
            raise RuntimeError("stationarity check has not finished")
        return self._result

    def measure_next_round(self, *, deadline: float = inf) -> None:
        if self._result is not None:
            return

        batch = next(self._batches)
        for config in rotate_latin_square(self._configs, self._rounds_completed):
            self._round_means[config.name].append(
                self._measure_round_mean(
                    batch,
                    pass_count=config.pass_count,
                    chain_length=config.chain_length,
                    deadline=deadline,
                )
            )

        self._rounds_completed += 1
        if self._rounds_completed >= self._stages[self._stage_index]:
            self._evaluate_stage()

    def _measure_round_mean(
        self,
        batch: inputs.InputBatch,
        *,
        pass_count: int,
        chain_length: int,
        deadline: float,
    ) -> float:
        ticks, clock_hz = self._runner.measure_batch(
            self._kernel,
            batch,
            pass_count=pass_count,
            chain_length=chain_length,
            deadline=deadline,
            require_clock=self._require_clock,
        )
        clocks = (
            np.full(batch.size, clock_hz, dtype=np.float64)
            if clock_hz is not None
            else None
        )
        raw_latencies = self._runner.device_info.timer_info.to_ns(ticks) / chain_length
        if self._dependency_cost is not None:
            latencies = discount_dependency_cost(
                raw_latencies,
                self._dependency_cost,
                clock_frequencies_hz=clocks,
            ).latencies_ns
        else:
            latencies = raw_latencies

        mean_latency = float(np.mean(latencies))
        if mean_latency > 0.0:
            return mean_latency
        # Fall back to raw latency so paired log-ratios remain well-defined if
        # dependency-cost subtraction yields a nonpositive mean.
        return float(np.mean(raw_latencies))

    def _evaluate_stage(self) -> None:
        tolerance = self._config.relative_tolerance
        lower_limit = 1.0 / (1.0 + tolerance)
        upper_limit = 1.0 + tolerance
        alpha = self._alphas[self._stage_index]

        contrast_configs = self._configs[1:]
        drift_alpha = alpha / (2 * len(contrast_configs))
        reference = self._round_means["ref"]

        contrasts = tuple(
            LatencyContrastResult(
                name=config.name,
                pass_count=config.pass_count,
                chain_length=config.chain_length,
                bounds=compute_paired_ratio_bounds(
                    reference,
                    self._round_means[config.name],
                    lower_alpha=alpha,
                    upper_alpha=alpha,
                ),
                drift_bounds=compute_paired_ratio_bounds(
                    reference,
                    self._round_means[config.name],
                    lower_alpha=drift_alpha,
                    upper_alpha=drift_alpha,
                ),
            )
            for config in contrast_configs
        )

        status: LatencyStationarityStatus | None = None
        if all(
            lower_limit <= item.bounds.lower_bound
            and item.bounds.upper_bound <= upper_limit
            for item in contrasts
        ):
            status = LatencyStationarityStatus.STATIONARY
        elif any(
            item.drift_bounds.upper_bound < lower_limit
            or item.drift_bounds.lower_bound > upper_limit
            for item in contrasts
        ):
            status = LatencyStationarityStatus.DRIFT_DETECTED
        elif self._stage_index == len(self._stages) - 1:
            status = LatencyStationarityStatus.INCONCLUSIVE

        if status is not None:
            self._result = LatencyStationarityResult(
                status=status,
                rounds_completed=self._rounds_completed,
                contrasts=contrasts,
            )
        else:
            self._stage_index += 1
