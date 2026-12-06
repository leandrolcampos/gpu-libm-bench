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

"""Sequential throughput confirmation over independent input batches."""

from collections.abc import Iterator
from dataclasses import dataclass

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import CollectionConfig, StationarityCheckConfig
from gpu_libm_bench.devices import DeviceInfo, DeviceKernel

from .._batch_stream import next_checked_batch
from .._config_validation import (
    require_open_unit_interval,
    require_positive,
    validate_collection_config,
    validate_stationarity_config,
)
from .._statistics import plan_doubling_stages, rotate_latin_square, spend_stage_alphas
from ._analysis import compute_relative_error_of_aggregate
from ._calibration import ThroughputCalibration
from ._runner import KernelRunner, check_deadline
from ._stationarity import (
    ThroughputStationarityResult,
    ThroughputStationarityStatus,
    evaluate_stationarity,
    plan_stationarity_variants,
    validate_stationarity_contrasts,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputMeasurement:
    domain: str
    device_info: DeviceInfo
    calibration: ThroughputCalibration
    durations_ms: tuple[float, ...]
    clock_hz_by_batch: tuple[float | None, ...]
    stage_alpha: float
    stationarity: ThroughputStationarityResult

    def __post_init__(self) -> None:
        if self.num_observations < 2:
            raise ValueError("throughput measurement requires at least 2 observations")
        if len(self.clock_hz_by_batch) != self.num_observations:
            raise ValueError("each throughput duration must have a clock entry")
        for duration_ms in self.durations_ms:
            require_positive(duration_ms, "duration_ms")
        for clock_hz in self.clock_hz_by_batch:
            if clock_hz is not None:
                require_positive(clock_hz, "clock_hz")
        require_open_unit_interval(self.stage_alpha, "stage_alpha")
        if (
            self.stationarity.contrasts
            and self.stationarity.num_rounds != self.num_observations
        ):
            raise ValueError("stationarity rounds must match throughput observations")
        validate_stationarity_contrasts(self.calibration, self.stationarity.contrasts)

    @property
    def num_observations(self) -> int:
        return len(self.durations_ms)


@dataclass(slots=True, kw_only=True)
class _PendingRound:
    batch: inputs.InputBatch
    extra_batch: inputs.InputBatch | None
    loaded_inputs_token: object | None = None


class ThroughputCollector:
    def __init__(
        self,
        runner: KernelRunner,
        kernel: DeviceKernel,
        *,
        calibration: ThroughputCalibration,
        input_generator: inputs.InputGenerator,
        stationarity_generator: inputs.InputGenerator | None = None,
        memory_limit_bytes: int,
        stationarity_check: StationarityCheckConfig,
        config: CollectionConfig,
    ) -> None:
        validate_collection_config(config)
        if stationarity_check.enabled:
            validate_stationarity_config(stationarity_check)

        self._variants = plan_stationarity_variants(
            calibration,
            enabled=stationarity_check.enabled,
            launch_limits=runner.device_info.launch_limits,
            input_tuple_bytes=runner.input_tuple_bytes,
            checksum_bytes_per_thread=runner.checksum_bytes_per_thread,
            memory_limit_bytes=memory_limit_bytes,
        )
        for variant in self._variants:
            runner.validate_launch_parameters(
                num_passes=variant.num_passes,
                batch_size=variant.batch_size,
                launch_config=variant.launch_config,
            )

        self._runner = runner
        self._kernel = kernel
        self._calibration = calibration
        self._domain = input_generator.domain
        self._extra_batches = self._open_extra_batches(
            input_generator, stationarity_generator=stationarity_generator
        )
        self._batches = input_generator.batches(calibration.batch_size)

        self._max_relative_error = config.max_relative_error
        self._relative_tolerance = stationarity_check.relative_tolerance
        self._stages = plan_doubling_stages(
            config.min_observations, config.max_observations
        )
        self._alphas = spend_stage_alphas(config.confidence_level, len(self._stages))
        self._stationarity_alphas: tuple[float | None, ...] = (
            spend_stage_alphas(stationarity_check.confidence_level, len(self._stages))
            if stationarity_check.enabled
            else (None,) * len(self._stages)
        )
        self._stage_index = 0

        self._pending_round: _PendingRound | None = None
        self._terminal_error: Exception | None = None
        self._stationarity: ThroughputStationarityResult | None = None
        self._durations_ms: dict[str, list[float]] = {
            variant.name: [] for variant in self._variants
        }
        self._clock_hz_by_batch: list[float | None] = []

    @property
    def is_finished(self) -> bool:
        return self._stationarity is not None

    def measure_next_round(self, *, deadline: float, warmup_launches: int = 0) -> None:
        if self._terminal_error is not None:
            raise RuntimeError("throughput collection failed") from self._terminal_error
        if self.is_finished:
            return

        retryable_timeout = False
        try:
            if self._pending_round is None:
                self._pending_round = self._next_round()

            try:
                profiles = self._measure_round(
                    self._pending_round,
                    deadline=deadline,
                    warmup_launches=warmup_launches,
                )
            except TimeoutError:
                retryable_timeout = True
                raise

            self._record_round(profiles)
            self._pending_round = None
        except Exception as error:
            if not retryable_timeout:
                self._terminal_error = error
                self._pending_round = None
            raise

    def build_measurement(self) -> ThroughputMeasurement:
        if self._terminal_error is not None:
            raise RuntimeError("throughput collection failed") from self._terminal_error
        if self._stationarity is None:
            raise RuntimeError("throughput collection has not finished")

        return ThroughputMeasurement(
            domain=self._domain,
            device_info=self._runner.device_info,
            calibration=self._calibration,
            durations_ms=tuple(self._durations_ms["ref"]),
            clock_hz_by_batch=tuple(self._clock_hz_by_batch),
            stage_alpha=self._alphas[self._stage_index],
            stationarity=self._stationarity,
        )

    def _open_extra_batches(
        self,
        input_generator: inputs.InputGenerator,
        *,
        stationarity_generator: inputs.InputGenerator | None,
    ) -> Iterator[inputs.InputBatch] | None:
        if not any(variant.name == "2x_groups" for variant in self._variants):
            return None
        if stationarity_generator is None:
            raise ValueError("2x_groups requires a stationarity input generator")
        if stationarity_generator is input_generator:
            raise ValueError("2x_groups requires a separate stationarity stream")
        if stationarity_generator.domain != self._domain:
            raise ValueError(
                f"throughput stationarity input generator for domain "
                f"{stationarity_generator.domain!r} must match domain "
                f"{self._domain!r}"
            )

        return stationarity_generator.batches(self._calibration.batch_size)

    def _next_round(self) -> _PendingRound:
        batch = next_checked_batch(
            self._batches,
            expected_domain=self._domain,
            expected_size=self._calibration.batch_size,
            metric_name="throughput",
        )
        extra_batch = None
        if self._extra_batches is not None:
            extra_batch = next_checked_batch(
                self._extra_batches,
                expected_domain=self._domain,
                expected_size=self._calibration.batch_size,
                metric_name="throughput stationarity",
            )
        return _PendingRound(batch=batch, extra_batch=extra_batch)

    def _measure_round(
        self, pending: _PendingRound, *, deadline: float, warmup_launches: int
    ) -> dict[str, tuple[float, float | None]]:
        check_deadline(deadline, self._domain)
        if (
            pending.loaded_inputs_token is None
            or pending.loaded_inputs_token is not self._runner.loaded_inputs_token
        ):
            self._runner.load_inputs(pending.batch, extra_batch=pending.extra_batch)
            pending.loaded_inputs_token = self._runner.loaded_inputs_token

        reference = self._variants[0]
        self._runner.warmup(
            self._kernel,
            num_passes=reference.num_passes,
            batch_size=reference.batch_size,
            launch_config=reference.launch_config,
            launches=warmup_launches,
            domain=self._domain,
            deadline=deadline,
        )
        round_index = len(self._clock_hz_by_batch)
        profiles = {}
        for variant in rotate_latin_square(self._variants, round_index):
            profiles[variant.name] = self._runner.measure_launch(
                self._kernel,
                num_passes=variant.num_passes,
                batch_size=variant.batch_size,
                launch_config=variant.launch_config,
                domain=self._domain,
                deadline=deadline,
            )
        return profiles

    def _record_round(self, profiles: dict[str, tuple[float, float | None]]) -> None:
        for name, (duration_ms, _) in profiles.items():
            self._durations_ms[name].append(duration_ms)
        self._clock_hz_by_batch.append(profiles["ref"][1])

        durations_ms = self._durations_ms["ref"]
        if len(durations_ms) != self._stages[self._stage_index]:
            return

        at_observation_limit = self._stage_index == len(self._stages) - 1
        stationarity = evaluate_stationarity(
            self._variants,
            self._durations_ms,
            relative_tolerance=self._relative_tolerance,
            stage_alpha=self._stationarity_alphas[self._stage_index],
            at_observation_limit=at_observation_limit,
        )
        if stationarity is not None and (
            at_observation_limit
            or stationarity.status is ThroughputStationarityStatus.GAIN_DETECTED
            or compute_relative_error_of_aggregate(
                durations_ms, alpha=self._alphas[self._stage_index]
            )
            <= self._max_relative_error
        ):
            self._stationarity = stationarity
            return

        self._stage_index += 1
