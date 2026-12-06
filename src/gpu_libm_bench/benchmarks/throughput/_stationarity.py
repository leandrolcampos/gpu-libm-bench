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

"""Throughput contrast planning and paired stationarity decisions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

from gpu_libm_bench.devices import LaunchConfig, LaunchLimits

from .._statistics import RatioBounds, compute_paired_ratio_bounds
from ._calibration import ThroughputCalibration
from ._runner import BATCH_SIZE_MAX, NUM_PASSES_MAX


@dataclass(frozen=True, slots=True, kw_only=True)
class StationarityVariant:
    name: str
    num_passes: int
    batch_size: int
    launch_config: LaunchConfig


class ThroughputStationarityStatus(StrEnum):
    STATIONARY = "stationary"
    GAIN_DETECTED = "gain_detected"
    INCONCLUSIVE = "inconclusive"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputContrastResult:
    name: str
    num_passes: int
    batch_size: int
    launch_config: LaunchConfig
    bounds: RatioBounds


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputStationarityResult:
    status: ThroughputStationarityStatus
    num_rounds: int
    contrasts: tuple[ThroughputContrastResult, ...] = ()
    inconclusive_reason: str | None = None

    def __post_init__(self) -> None:
        if self.contrasts:
            if self.num_rounds < 2:
                raise ValueError("stationarity contrasts require at least two rounds")
            if len({contrast.name for contrast in self.contrasts}) != len(
                self.contrasts
            ):
                raise ValueError("stationarity contrast names must be unique")
        elif self.num_rounds != 0:
            raise ValueError("stationarity without contrasts requires zero rounds")

        if self.status is ThroughputStationarityStatus.INCONCLUSIVE:
            if not self.inconclusive_reason or not self.inconclusive_reason.strip():
                raise ValueError("inconclusive stationarity requires a reason")
        elif self.inconclusive_reason is not None:
            raise ValueError("only inconclusive stationarity can have a reason")

        if self.status is ThroughputStationarityStatus.DISABLED:
            if self.contrasts:
                raise ValueError("disabled stationarity cannot have contrasts")
        elif self.status is not ThroughputStationarityStatus.INCONCLUSIVE:
            if not self.contrasts:
                raise ValueError("a stationarity decision requires contrasts")


def plan_stationarity_variants(
    calibration: ThroughputCalibration,
    *,
    enabled: bool,
    launch_limits: LaunchLimits,
    input_tuple_bytes: int,
    checksum_bytes_per_thread: int,
    memory_limit_bytes: int,
) -> tuple[StationarityVariant, ...]:
    reference, *contrasts = _stationarity_variants(calibration)
    input_bytes = reference.batch_size * input_tuple_bytes
    checksum_bytes = calibration.launch_plan.num_threads * checksum_bytes_per_thread
    required_bytes = input_bytes + checksum_bytes
    if required_bytes > memory_limit_bytes:
        raise ValueError(
            f"throughput reference requires {required_bytes} bytes, "
            f"exceeding memory_limit_bytes ({memory_limit_bytes})"
        )
    if not enabled:
        return (reference,)

    # The runner retains both capacities across launches, so each added contrast
    # must fit together with the capacities of the variants already selected.
    variants = [reference]
    for contrast in contrasts:
        grid_size = contrast.launch_config.grid_dim[0]
        if grid_size > launch_limits.max_grid_dim[0]:
            continue

        next_input_bytes = max(input_bytes, contrast.batch_size * input_tuple_bytes)
        next_checksum_bytes = max(
            checksum_bytes,
            grid_size * calibration.launch_plan.block_size * checksum_bytes_per_thread,
        )
        if next_input_bytes + next_checksum_bytes <= memory_limit_bytes:
            variants.append(contrast)
            input_bytes = next_input_bytes
            checksum_bytes = next_checksum_bytes

    return tuple(variants)


def validate_stationarity_contrasts(
    calibration: ThroughputCalibration,
    contrasts: tuple[ThroughputContrastResult, ...],
) -> None:
    if not contrasts:
        return

    expected_by_name = {
        variant.name: variant for variant in _stationarity_variants(calibration)[1:]
    }
    for contrast in contrasts:
        expected = expected_by_name.get(contrast.name)
        if expected is None:
            raise ValueError(
                f"throughput stationarity contrast {contrast.name!r} is unavailable "
                "for this calibration"
            )
        if (
            contrast.num_passes,
            contrast.batch_size,
            contrast.launch_config,
        ) != (expected.num_passes, expected.batch_size, expected.launch_config):
            raise ValueError(
                f"throughput stationarity contrast {contrast.name!r} must use "
                f"num_passes={expected.num_passes}, batch_size={expected.batch_size}, "
                f"and launch_config={expected.launch_config} for this calibration"
            )


def evaluate_stationarity(
    variants: Sequence[StationarityVariant],
    durations_ms: Mapping[str, Sequence[float]],
    *,
    relative_tolerance: float,
    stage_alpha: float | None,
    at_observation_limit: bool,
) -> ThroughputStationarityResult | None:
    reference, *contrasts = variants
    if stage_alpha is None:
        return ThroughputStationarityResult(
            status=ThroughputStationarityStatus.DISABLED, num_rounds=0
        )
    if not contrasts:
        return ThroughputStationarityResult(
            status=ThroughputStationarityStatus.INCONCLUSIVE,
            num_rounds=0,
            inconclusive_reason="no viable stationarity contrast",
        )

    reference_rates = _rates(reference, durations_ms[reference.name])
    contrast_results = tuple(
        ThroughputContrastResult(
            name=variant.name,
            num_passes=variant.num_passes,
            batch_size=variant.batch_size,
            launch_config=variant.launch_config,
            bounds=compute_paired_ratio_bounds(
                reference_observations=reference_rates,
                contrast_observations=_rates(variant, durations_ms[variant.name]),
                lower_alpha=stage_alpha / len(contrasts),
                upper_alpha=stage_alpha,
            ),
        )
        for variant in contrasts
    )
    threshold = 1.0 + relative_tolerance
    reason = None
    if any(contrast.bounds.lower_bound > threshold for contrast in contrast_results):
        status = ThroughputStationarityStatus.GAIN_DETECTED
    elif all(contrast.bounds.upper_bound <= threshold for contrast in contrast_results):
        status = ThroughputStationarityStatus.STATIONARY
    elif at_observation_limit:
        status = ThroughputStationarityStatus.INCONCLUSIVE
        reason = "maximum observations reached without a stationarity decision"
    else:
        return None

    return ThroughputStationarityResult(
        status=status,
        num_rounds=len(reference_rates),
        contrasts=contrast_results,
        inconclusive_reason=reason,
    )


def _rates(
    variant: StationarityVariant, durations_ms: Sequence[float]
) -> tuple[float, ...]:
    calls = variant.num_passes * variant.batch_size
    return tuple(calls / duration_ms for duration_ms in durations_ms)


def _stationarity_variants(
    calibration: ThroughputCalibration,
) -> tuple[StationarityVariant, ...]:
    launch_plan = calibration.launch_plan
    reference = StationarityVariant(
        name="ref",
        num_passes=calibration.num_passes,
        batch_size=calibration.batch_size,
        launch_config=launch_plan.launch_config,
    )
    variants = [reference]
    if 2 * reference.num_passes <= NUM_PASSES_MAX:
        variants.append(
            replace(reference, name="2x_passes", num_passes=2 * reference.num_passes)
        )
    if 2 * reference.batch_size <= BATCH_SIZE_MAX:
        variants.append(
            replace(reference, name="2x_groups", batch_size=2 * reference.batch_size)
        )

    # The batch stays fixed, so doubling the grid halves the groups per thread.
    launch_config = replace(
        reference.launch_config, grid_dim=(2 * launch_plan.grid_size, 1, 1)
    )
    variants.append(replace(reference, name="2x_grid", launch_config=launch_config))
    return tuple(variants)
