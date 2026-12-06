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

"""Stationarity checks across chain lengths and pass counts."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import StationarityCheckConfig
from gpu_libm_bench.devices import DeviceKernel

from .._batch_stream import next_checked_batch
from .._config_validation import validate_stationarity_config
from .._statistics import (
    RatioBounds,
    compute_paired_ratio_bounds,
    plan_doubling_stages,
    rotate_latin_square,
    spend_stage_alphas,
)
from ._calibration import LatencyCalibration
from ._observations import DependencyCostDiscount, compute_latencies
from ._runner import KernelRunner

_BATCH_SIZE = 8
_MIN_ROUNDS = 16
_MAX_ROUNDS = 64


@dataclass(frozen=True, slots=True, kw_only=True)
class StationarityVariant:
    name: str
    num_passes: int
    chain_length: int


class LatencyStationarityStatus(StrEnum):
    STATIONARY = "stationary"
    DRIFT_DETECTED = "drift_detected"
    INCONCLUSIVE = "inconclusive"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True, kw_only=True)
class LatencyContrastResult:
    name: str
    num_passes: int
    chain_length: int
    bounds: RatioBounds
    drift_bounds: RatioBounds


@dataclass(frozen=True, slots=True)
class LatencyStationarityResult:
    status: LatencyStationarityStatus
    num_rounds: int
    contrasts: tuple[LatencyContrastResult, ...] = ()
    inconclusive_reason: str | None = None

    def __post_init__(self) -> None:
        if self.num_rounds < 0:
            raise ValueError("num_rounds must be nonnegative")
        if self.status is LatencyStationarityStatus.DISABLED:
            if (
                self.num_rounds != 0
                or self.contrasts
                or self.inconclusive_reason is not None
            ):
                raise ValueError(
                    "disabled stationarity requires zero rounds, no contrasts, "
                    "and no reason"
                )
            return
        if self.contrasts and self.num_rounds == 0:
            raise ValueError("stationarity contrasts require completed rounds")
        if self.status is LatencyStationarityStatus.INCONCLUSIVE:
            if self.inconclusive_reason is None or not self.inconclusive_reason.strip():
                raise ValueError("inconclusive stationarity requires a reason")
        elif not self.contrasts or self.inconclusive_reason is not None:
            raise ValueError(
                "a stationarity decision requires contrasts and no inconclusive reason"
            )


class LatencyStationarityChecker:
    def __init__(
        self,
        runner: KernelRunner,
        kernel: DeviceKernel,
        *,
        calibration: LatencyCalibration,
        input_generator: inputs.InputGenerator,
        discount: DependencyCostDiscount | None = None,
        config: StationarityCheckConfig,
    ) -> None:
        self._runner = runner
        self._kernel = kernel
        self._reference = StationarityVariant(
            name="ref",
            num_passes=calibration.num_passes,
            chain_length=calibration.chain_length,
        )
        self._contrasts = stationarity_contrasts(calibration)
        self._variants = (self._reference, *self._contrasts)
        self._discount = DependencyCostDiscount() if discount is None else discount
        self._relative_tolerance = config.relative_tolerance
        self._pending_batch: inputs.InputBatch | None = None
        self._terminal_error: Exception | None = None

        self._stage_index = 0
        self._num_rounds = 0
        self._round_means: dict[str, list[float]] = {
            variant.name: [] for variant in self._variants
        }
        self._result: LatencyStationarityResult | None = None
        if config.enabled:
            validate_stationarity_config(config)
            for variant in self._variants:
                runner.validate_chain_parameters(
                    num_passes=variant.num_passes, chain_length=variant.chain_length
                )
            self._domain = input_generator.domain
            self._batches = input_generator.batches(_BATCH_SIZE)
            self._stages = plan_doubling_stages(_MIN_ROUNDS, _MAX_ROUNDS)
            self._alphas = spend_stage_alphas(
                config.confidence_level, len(self._stages)
            )
        else:
            self._stages = ()
            self._alphas = ()
            self._result = LatencyStationarityResult(
                status=LatencyStationarityStatus.DISABLED, num_rounds=0
            )

    @property
    def is_finished(self) -> bool:
        return self._terminal_error is None and self._result is not None

    @property
    def result(self) -> LatencyStationarityResult:
        if self._terminal_error is not None:
            raise RuntimeError(
                "latency stationarity check failed"
            ) from self._terminal_error
        if self._result is None:
            raise RuntimeError("stationarity check has not finished")
        return self._result

    def measure_next_round(self, *, deadline: float) -> None:
        if self._terminal_error is not None:
            raise RuntimeError(
                "latency stationarity check failed"
            ) from self._terminal_error
        if self._result is not None:
            return

        retryable_timeout = False
        try:
            if self._pending_batch is None:
                self._pending_batch = next_checked_batch(
                    self._batches,
                    expected_domain=self._domain,
                    expected_size=_BATCH_SIZE,
                    metric_name="latency",
                )

            # A timeout retries the whole round, including variants already measured.
            round_means = {}
            for variant in rotate_latin_square(self._variants, self._num_rounds):
                try:
                    ticks, clock_hz = self._runner.measure_batch(
                        self._kernel,
                        self._pending_batch,
                        num_passes=variant.num_passes,
                        chain_length=variant.chain_length,
                        deadline=deadline,
                        require_clock=self._discount.is_active,
                    )
                except TimeoutError:
                    retryable_timeout = True
                    raise

                mean = self._variant_mean(
                    ticks, clock_hz, chain_length=variant.chain_length
                )
                if not isfinite(mean) or mean <= 0.0:
                    self._result = LatencyStationarityResult(
                        status=LatencyStationarityStatus.INCONCLUSIVE,
                        num_rounds=self._num_rounds,
                        inconclusive_reason=(
                            f"{variant.name} mean must be finite and positive "
                            f"for a log-ratio (got {mean})"
                        ),
                    )
                    self._pending_batch = None
                    return
                round_means[variant.name] = mean

            for name, mean in round_means.items():
                self._round_means[name].append(mean)
            self._num_rounds += 1
            if self._num_rounds >= self._stages[self._stage_index]:
                self._evaluate_stage()
            self._pending_batch = None
        except Exception as error:
            if not retryable_timeout:
                self._terminal_error = error
                self._pending_batch = None
            raise

    def _variant_mean(
        self,
        ticks: NDArray[np.uint64],
        clock_hz: float | None,
        *,
        chain_length: int,
    ) -> float:
        observations = compute_latencies(
            ticks,
            timer_info=self._runner.device_info.timer_info,
            chain_length=chain_length,
            num_observations_by_batch=(ticks.size,),
            clock_hz_by_batch=(clock_hz,),
            discount=self._discount,
        )
        return float(np.mean(observations.latencies))

    def _evaluate_stage(self) -> None:
        tolerance = self._relative_tolerance
        # Equivalence bounds stay symmetric when the ratio is inverted.
        upper_limit = 1.0 + tolerance
        lower_limit = 1.0 / upper_limit
        alpha = self._alphas[self._stage_index]

        # Equivalence requires both one-sided tests to pass on every contrast
        # (each uses alpha); drift splits alpha across both tails of all contrasts.
        drift_alpha = alpha / (2 * len(self._contrasts))
        reference_observations = self._round_means[self._reference.name]

        # Within each round, compare each variant's mean latency with the
        # reference mean for the same input batch. The t bounds assume
        # independent rounds and an adequate t approximation for the mean log-ratio.
        contrasts = tuple(
            LatencyContrastResult(
                name=variant.name,
                num_passes=variant.num_passes,
                chain_length=variant.chain_length,
                bounds=compute_paired_ratio_bounds(
                    reference_observations=reference_observations,
                    contrast_observations=self._round_means[variant.name],
                    lower_alpha=alpha,
                    upper_alpha=alpha,
                ),
                drift_bounds=compute_paired_ratio_bounds(
                    reference_observations=reference_observations,
                    contrast_observations=self._round_means[variant.name],
                    lower_alpha=drift_alpha,
                    upper_alpha=drift_alpha,
                ),
            )
            for variant in self._contrasts
        )

        status: LatencyStationarityStatus | None = None
        inconclusive_reason = None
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
            inconclusive_reason = "maximum rounds reached without a decision"

        if status is not None:
            self._result = LatencyStationarityResult(
                status=status,
                num_rounds=self._num_rounds,
                contrasts=contrasts,
                inconclusive_reason=inconclusive_reason,
            )
        else:
            self._stage_index += 1


def stationarity_contrasts(
    calibration: LatencyCalibration,
) -> tuple[StationarityVariant, StationarityVariant]:
    # Check sensitivity to a longer chain and to one extra pass.
    return (
        StationarityVariant(
            name="2x_chain",
            num_passes=calibration.num_passes,
            chain_length=2 * calibration.chain_length,
        ),
        StationarityVariant(
            name="plus_1_pass",
            num_passes=calibration.num_passes + 1,
            chain_length=calibration.chain_length,
        ),
    )


def validate_stationarity_contrasts(
    calibration: LatencyCalibration,
    contrasts: tuple[LatencyContrastResult, ...],
) -> None:
    if not contrasts:
        return

    expected_by_name = {
        variant.name: variant for variant in stationarity_contrasts(calibration)
    }
    for contrast in contrasts:
        expected = expected_by_name.get(contrast.name)
        if expected is None:
            raise ValueError(f"unknown latency stationarity contrast {contrast.name!r}")
        if (contrast.num_passes, contrast.chain_length) != (
            expected.num_passes,
            expected.chain_length,
        ):
            raise ValueError(
                f"stationarity contrast {contrast.name!r} must use "
                f"num_passes={expected.num_passes} and "
                f"chain_length={expected.chain_length} for this calibration"
            )
