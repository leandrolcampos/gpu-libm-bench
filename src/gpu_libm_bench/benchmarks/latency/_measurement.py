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

"""Latency collection with precision-based stopping."""

from dataclasses import dataclass, field
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import CollectionConfig
from gpu_libm_bench.devices import DeviceInfo, DeviceKernel

from .._batch_stream import next_checked_batch
from .._config_validation import validate_collection_config
from .._statistics import (
    compute_relative_error_of_mean,
    plan_doubling_stages,
    spend_stage_alphas,
)
from ._calibration import LatencyCalibration
from ._observations import (
    DependencyCostDiscount,
    compute_latencies,
    require_positive_mean_latency,
    validate_observation_metadata,
)
from ._runner import KernelRunner
from ._stationarity import LatencyStationarityResult, stationarity_contrasts


@dataclass(frozen=True, slots=True)
class LatencyMeasurement:
    domain: str
    device_info: DeviceInfo
    calibration: LatencyCalibration
    elapsed_ticks: NDArray[np.uint64]
    num_observations_by_batch: tuple[int, ...]
    clock_hz_by_batch: tuple[float | None, ...]
    stage_alpha: float
    stationarity: LatencyStationarityResult
    discount: DependencyCostDiscount = field(default_factory=DependencyCostDiscount)

    def __post_init__(self) -> None:
        validate_observation_metadata(
            self.elapsed_ticks,
            num_observations_by_batch=self.num_observations_by_batch,
            clock_hz_by_batch=self.clock_hz_by_batch,
            discount=self.discount,
        )
        if not isfinite(self.stage_alpha) or not 0.0 < self.stage_alpha < 1.0:
            raise ValueError("stage_alpha must be finite and strictly between 0 and 1")

        if self.stationarity.contrasts:
            expected = {
                variant.name: (variant.num_passes, variant.chain_length)
                for variant in stationarity_contrasts(self.calibration)
            }
            for contrast in self.stationarity.contrasts:
                expected_chain_parameters = expected.get(contrast.name)
                if expected_chain_parameters is None:
                    raise ValueError(
                        f"unknown latency stationarity contrast {contrast.name!r}"
                    )
                if (
                    contrast.num_passes,
                    contrast.chain_length,
                ) != expected_chain_parameters:
                    raise ValueError(
                        f"stationarity contrast {contrast.name!r} must use "
                        f"num_passes={expected_chain_parameters[0]} and "
                        f"chain_length={expected_chain_parameters[1]} "
                        "for this calibration"
                    )

        object.__setattr__(
            self,
            "elapsed_ticks",
            np.frombuffer(self.elapsed_ticks.tobytes(), dtype=np.uint64),
        )

    @property
    def num_observations(self) -> int:
        return self.elapsed_ticks.size

    @property
    def num_batches(self) -> int:
        return len(self.num_observations_by_batch)


class LatencyCollector:
    def __init__(
        self,
        runner: KernelRunner,
        kernel: DeviceKernel,
        *,
        calibration: LatencyCalibration,
        input_generator: inputs.InputGenerator,
        discount: DependencyCostDiscount | None = None,
        config: CollectionConfig,
    ) -> None:
        validate_collection_config(config)
        runner.validate_chain_parameters(
            num_passes=calibration.num_passes, chain_length=calibration.chain_length
        )
        self._runner = runner
        self._kernel = kernel
        self._calibration = calibration
        self._domain = input_generator.domain
        self._batches = input_generator.batches(calibration.batch_size)
        self._discount = DependencyCostDiscount() if discount is None else discount
        self._max_relative_error_of_mean = config.max_relative_error_of_mean

        self._stages = plan_doubling_stages(
            config.min_observations, config.max_observations
        )
        self._alphas = spend_stage_alphas(config.confidence_level, len(self._stages))
        self._stage_index = 0
        self._finished = False
        self._pending_batch: inputs.InputBatch | None = None
        self._terminal_error: Exception | None = None

        self._ticks_by_batch: list[NDArray[np.uint64]] = []
        self._clock_hz_by_batch: list[float | None] = []
        self._total_measured = 0

    @property
    def is_finished(self) -> bool:
        return self._terminal_error is None and self._finished

    def measure_next_batch(self, *, deadline: float) -> None:
        if self._terminal_error is not None:
            raise RuntimeError("latency collection failed") from self._terminal_error
        if self._finished:
            return

        retryable_timeout = False
        try:
            if self._pending_batch is None:
                batch = next_checked_batch(
                    self._batches,
                    expected_domain=self._domain,
                    expected_size=self._calibration.batch_size,
                    metric_name="latency",
                )
                remaining = self._stages[-1] - self._total_measured
                self._pending_batch = (
                    batch[:remaining] if batch.size > remaining else batch
                )

            try:
                ticks, clock_hz = self._runner.measure_batch(
                    self._kernel,
                    self._pending_batch,
                    num_passes=self._calibration.num_passes,
                    chain_length=self._calibration.chain_length,
                    deadline=deadline,
                    require_clock=self._discount.is_active,
                )
            except TimeoutError:
                retryable_timeout = True
                raise

            self._record_batch(ticks, clock_hz)
            self._pending_batch = None
        except Exception as error:
            if not retryable_timeout:
                self._terminal_error = error
                self._pending_batch = None
            raise

    def build_measurement(
        self, stationarity: LatencyStationarityResult
    ) -> LatencyMeasurement:
        if self._terminal_error is not None:
            raise RuntimeError("latency collection failed") from self._terminal_error
        if not self._finished:
            raise RuntimeError("latency collection has not finished")

        elapsed_ticks, num_observations_by_batch = self._stage_prefix()
        return LatencyMeasurement(
            domain=self._domain,
            device_info=self._runner.device_info,
            calibration=self._calibration,
            elapsed_ticks=elapsed_ticks,
            num_observations_by_batch=num_observations_by_batch,
            clock_hz_by_batch=tuple(self._clock_hz_by_batch),
            stage_alpha=self._alphas[self._stage_index],
            stationarity=stationarity,
            discount=self._discount,
        )

    def _record_batch(self, ticks: NDArray[np.uint64], clock_hz: float | None) -> None:
        self._ticks_by_batch.append(ticks)
        self._clock_hz_by_batch.append(clock_hz)
        self._total_measured += ticks.size

        # A single fixed-size launch can cross more than one stopping stage.
        while self._stages[self._stage_index] <= self._total_measured:
            at_observation_limit = self._stage_index == len(self._stages) - 1
            if (
                at_observation_limit
                or self._compute_relative_error_of_mean()
                <= self._max_relative_error_of_mean
            ):
                self._finished = True
                return
            self._stage_index += 1

    def _stage_prefix(self) -> tuple[NDArray[np.uint64], tuple[int, ...]]:
        # Trim the last launch's contribution to the stage size. Its clock still
        # applies to the retained ticks, and later stages can reuse the excess.
        excess = self._total_measured - self._stages[self._stage_index]
        batches = self._ticks_by_batch.copy()
        if excess:
            batches[-1] = batches[-1][:-excess]
        return np.concatenate(batches), tuple(batch.size for batch in batches)

    def _compute_relative_error_of_mean(self) -> float:
        elapsed_ticks, num_observations_by_batch = self._stage_prefix()
        observations = compute_latencies(
            elapsed_ticks,
            timer_info=self._runner.device_info.timer_info,
            chain_length=self._calibration.chain_length,
            num_observations_by_batch=num_observations_by_batch,
            clock_hz_by_batch=tuple(self._clock_hz_by_batch),
            discount=self._discount,
        )
        latencies = observations.latencies
        sample_mean = float(np.mean(latencies))
        require_positive_mean_latency(
            sample_mean,
            domain=self._domain,
            mean_dependency_cost_discount=observations.mean_dependency_cost_discount,
        )
        # The stopping interval assumes negligible correlation between tuples.
        return compute_relative_error_of_mean(
            sample_mean=sample_mean,
            sample_stdev=float(np.std(latencies, ddof=1)),
            num_observations=latencies.size,
            alpha=self._alphas[self._stage_index],
        )
