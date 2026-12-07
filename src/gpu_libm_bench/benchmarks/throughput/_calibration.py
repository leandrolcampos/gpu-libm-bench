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

"""Throughput workload calibration."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil, floor, isfinite
from statistics import median

from gpu_libm_bench.configs import ThroughputConfig, ThroughputPassesConfig
from gpu_libm_bench.gpu import DeviceKernel
from gpu_libm_bench.inputs import InputGenerator

from .._batch_stream import next_checked_batch
from .._config_validation import require_positive
from .._statistics import rotate_latin_square
from ._planning import ThroughputLaunchPlan, ThroughputSearchPlan
from ._runner import BATCH_SIZE_MAX, NUM_PASSES_MAX, KernelRunner, check_deadline

# ===----------------------------------------------------------------------=== #
# Calibration model
# ===----------------------------------------------------------------------=== #


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputCalibration:
    launch_plan: ThroughputLaunchPlan
    num_passes: int
    fixed_cost_ms: float | None = None
    pass_step_ms: float | None = None

    def __post_init__(self) -> None:
        if (
            type(self.num_passes) is not int
            or not 1 <= self.num_passes <= NUM_PASSES_MAX
        ):
            raise ValueError(
                f"num_passes must be an integer in [1, {NUM_PASSES_MAX}] "
                f"(got {self.num_passes!r})"
            )
        if self.batch_size > BATCH_SIZE_MAX:
            raise ValueError(
                f"batch_size ({self.batch_size}) exceeds the throughput kernel limit "
                f"({BATCH_SIZE_MAX})"
            )
        if (self.fixed_cost_ms is None) != (self.pass_step_ms is None):
            raise ValueError("fixed_cost_ms and pass_step_ms must be supplied together")
        if self.fixed_cost_ms is not None and (
            not isfinite(self.fixed_cost_ms) or self.fixed_cost_ms < 0.0
        ):
            raise ValueError("fixed_cost_ms must be finite and nonnegative")
        if self.pass_step_ms is not None:
            require_positive(self.pass_step_ms, "pass_step_ms")

    @property
    def batch_size(self) -> int:
        return self.launch_plan.batch_size


def is_fixed_workload(
    search_plan: ThroughputSearchPlan, *, passes: ThroughputPassesConfig
) -> bool:
    return len(search_plan.candidates) == 1 and passes.min_passes == passes.max_passes


# ===----------------------------------------------------------------------=== #
# Workload calibration
# ===----------------------------------------------------------------------=== #


def calibrate_workload(
    runner: KernelRunner,
    kernels: Mapping[int, DeviceKernel],
    *,
    search_plan: ThroughputSearchPlan,
    input_generator: InputGenerator,
    deadline: float,
    config: ThroughputConfig,
) -> ThroughputCalibration:
    domain = input_generator.domain
    passes = config.passes
    # A previous domain can leave confirmation buffers sized for a different plan.
    runner.release_buffers()
    check_deadline(deadline, domain)
    if is_fixed_workload(search_plan, passes=passes):
        return ThroughputCalibration(
            launch_plan=search_plan.candidates[0], num_passes=passes.min_passes
        )

    try:
        batch_size = search_plan.max_batch_size
        batch = next_checked_batch(
            input_generator.batches(batch_size, num_batches=1),
            expected_domain=domain,
            expected_size=batch_size,
            metric_name="throughput calibration",
        )
        check_deadline(deadline, domain)
        runner.load_inputs(batch)
        probe = search_plan.probe_candidate
        initial_passes = (
            passes.min_passes
            if passes.min_passes == passes.max_passes
            else min(2, passes.max_passes - 1)
        )
        runner.warmup(
            kernels[probe.unroll_factor],
            num_passes=initial_passes,
            batch_size=probe.batch_size,
            launch_config=probe.launch_config,
            launches=config.warmup.initial_launches,
            domain=domain,
            deadline=deadline,
        )
        finalists = _screen_candidates(
            runner,
            kernels,
            search_plan=search_plan,
            domain=domain,
            deadline=deadline,
            config=config,
        )
        calibrations = tuple(
            _calibrate_candidate(
                runner,
                kernels[candidate.unroll_factor],
                candidate,
                domain=domain,
                deadline=deadline,
                config=config,
            )
            for candidate in finalists
        )
        if len(calibrations) == 1:
            return calibrations[0]
        return _select_finalist(
            runner,
            kernels,
            calibrations,
            num_rounds=config.search.screening_launches,
            domain=domain,
            deadline=deadline,
        )
    finally:
        # Search and confirmation can retain buffers sized for different geometries.
        runner.release_buffers()


# ===----------------------------------------------------------------------=== #
# Geometry screening
# ===----------------------------------------------------------------------=== #


def _screen_candidates(
    runner: KernelRunner,
    kernels: Mapping[int, DeviceKernel],
    *,
    search_plan: ThroughputSearchPlan,
    domain: str,
    deadline: float,
    config: ThroughputConfig,
) -> tuple[ThroughputLaunchPlan, ...]:
    candidates = search_plan.candidates
    search = config.search
    passes = config.passes
    if len(candidates) <= search.num_finalists:
        return candidates

    screening_estimate = None
    if passes.min_passes != passes.max_passes:
        probe = search_plan.probe_candidate
        fixed_cost_ms, pass_step_ms = _probe_pass_cost(
            runner,
            kernels[probe.unroll_factor],
            probe,
            max_passes=passes.max_passes,
            max_duration_ms=search.max_screening_duration_ms,
            launches=search.screening_launches,
            domain=domain,
            deadline=deadline,
        )
        screening_estimate = fixed_cost_ms, pass_step_ms / probe.batch_size

    rates = {}
    for candidate in candidates:
        num_passes = passes.min_passes
        if screening_estimate is not None:
            fixed_cost_ms, pass_cost_per_tuple_ms = screening_estimate
            num_passes = _select_num_passes(
                min_passes=passes.min_passes,
                max_passes=passes.max_passes,
                min_duration_ms=search.min_screening_duration_ms,
                max_duration_ms=search.max_screening_duration_ms,
                fixed_cost_ms=fixed_cost_ms,
                pass_step_ms=pass_cost_per_tuple_ms * candidate.batch_size,
            )
        duration_ms = _measure_median_duration(
            runner,
            kernels[candidate.unroll_factor],
            candidate,
            num_passes=num_passes,
            launches=search.screening_launches,
            domain=domain,
            deadline=deadline,
        )
        rates[candidate] = num_passes * candidate.batch_size / duration_ms

    selected = set(
        sorted(rates, key=rates.__getitem__, reverse=True)[: search.num_finalists]
    )
    # Preserve canonical candidate order as the basis for rotating finalists
    # across confirmation rounds.
    return tuple(candidate for candidate in candidates if candidate in selected)


def _calibrate_candidate(
    runner: KernelRunner,
    kernel: DeviceKernel,
    candidate: ThroughputLaunchPlan,
    *,
    domain: str,
    deadline: float,
    config: ThroughputConfig,
) -> ThroughputCalibration:
    passes = config.passes
    if passes.min_passes == passes.max_passes:
        return ThroughputCalibration(
            launch_plan=candidate, num_passes=passes.min_passes
        )

    fixed_cost_ms, pass_step_ms = _probe_pass_cost(
        runner,
        kernel,
        candidate,
        max_passes=passes.max_passes,
        max_duration_ms=passes.max_launch_duration_ms,
        launches=config.search.screening_launches,
        domain=domain,
        deadline=deadline,
    )
    num_passes = _select_num_passes(
        min_passes=passes.min_passes,
        max_passes=passes.max_passes,
        min_duration_ms=passes.min_launch_duration_ms,
        max_duration_ms=passes.max_launch_duration_ms,
        fixed_cost_ms=fixed_cost_ms,
        pass_step_ms=pass_step_ms,
        max_fixed_cost_ratio=passes.max_fixed_cost_ratio,
    )
    return ThroughputCalibration(
        launch_plan=candidate,
        num_passes=num_passes,
        fixed_cost_ms=fixed_cost_ms,
        pass_step_ms=pass_step_ms,
    )


def _select_finalist(
    runner: KernelRunner,
    kernels: Mapping[int, DeviceKernel],
    calibrations: tuple[ThroughputCalibration, ...],
    *,
    num_rounds: int,
    domain: str,
    deadline: float,
) -> ThroughputCalibration:
    durations: dict[ThroughputCalibration, list[float]] = {
        calibration: [] for calibration in calibrations
    }
    for round_index in range(num_rounds):
        for calibration in rotate_latin_square(calibrations, round_index):
            launch_plan = calibration.launch_plan
            duration_ms, _ = runner.measure_launch(
                kernels[launch_plan.unroll_factor],
                num_passes=calibration.num_passes,
                batch_size=launch_plan.batch_size,
                launch_config=launch_plan.launch_config,
                domain=domain,
                deadline=deadline,
            )
            durations[calibration].append(duration_ms)

    rates = {
        calibration: calibration.num_passes
        * calibration.batch_size
        / (median(durations_ms) * 1e6)
        for calibration, durations_ms in durations.items()
    }
    tie_tolerance = 0.0075
    minimum_tied_rate = (1.0 - tie_tolerance) * max(rates.values())
    return min(
        (
            calibration
            for calibration, rate in rates.items()
            if rate >= minimum_tied_rate
        ),
        key=lambda calibration: (
            calibration.batch_size,
            calibration.launch_plan.num_threads,
            calibration.launch_plan.unroll_factor,
            -calibration.launch_plan.block_size,
            calibration.launch_plan.grid_size,
        ),
    )


# ===----------------------------------------------------------------------=== #
# Pass-count calibration
# ===----------------------------------------------------------------------=== #


def _measure_median_duration(
    runner: KernelRunner,
    kernel: DeviceKernel,
    candidate: ThroughputLaunchPlan,
    *,
    num_passes: int,
    launches: int,
    domain: str,
    deadline: float,
) -> float:
    launch_config = candidate.launch_config
    return median(
        runner.measure_launch(
            kernel,
            num_passes=num_passes,
            batch_size=candidate.batch_size,
            launch_config=launch_config,
            domain=domain,
            deadline=deadline,
        )[0]
        for _ in range(launches)
    )


def _probe_pass_cost(
    runner: KernelRunner,
    kernel: DeviceKernel,
    candidate: ThroughputLaunchPlan,
    *,
    max_passes: int,
    max_duration_ms: float,
    launches: int,
    domain: str,
    deadline: float,
) -> tuple[float, float]:
    first_passes = min(2, max_passes - 1)
    first_duration_ms = _measure_median_duration(
        runner,
        kernel,
        candidate,
        num_passes=first_passes,
        launches=launches,
        domain=domain,
        deadline=deadline,
    )
    second_passes = _select_second_probe_passes(
        first_passes=first_passes,
        first_duration_ms=first_duration_ms,
        max_passes=max_passes,
        max_duration_ms=max_duration_ms,
    )
    second_duration_ms = _measure_median_duration(
        runner,
        kernel,
        candidate,
        num_passes=second_passes,
        launches=launches,
        domain=domain,
        deadline=deadline,
    )
    pass_step_ms = (second_duration_ms - first_duration_ms) / (
        second_passes - first_passes
    )
    if not isfinite(pass_step_ms) or pass_step_ms <= 0.0:
        raise RuntimeError(
            f"throughput calibration for domain {domain!r} returned an invalid pass "
            f"step of {pass_step_ms!r} ms for {candidate} "
            f"(P1={first_passes}, P2={second_passes})"
        )
    fixed_cost_ms = max(0.0, first_duration_ms - pass_step_ms * first_passes)
    return fixed_cost_ms, pass_step_ms


def _select_second_probe_passes(
    *,
    first_passes: int,
    first_duration_ms: float,
    max_passes: int,
    max_duration_ms: float,
) -> int:
    min_passes = first_passes + 1
    limit = min(max_passes, (max_duration_ms / first_duration_ms) * first_passes)
    for target in (64, 16):
        num_passes = min(max_passes, max(min_passes, target))
        if num_passes <= limit:
            return num_passes
    return max(min_passes, min(16, floor(limit)))


def _select_num_passes(
    *,
    min_passes: int,
    max_passes: int,
    min_duration_ms: float,
    max_duration_ms: float,
    fixed_cost_ms: float,
    pass_step_ms: float,
    max_fixed_cost_ratio: float | None = None,
) -> int:
    if min_passes == max_passes:
        return min_passes

    limit = (max_duration_ms - fixed_cost_ms) / pass_step_ms
    if limit < min_passes:
        return min_passes
    upper = floor(min(max_passes, limit))

    wanted = max(min_passes, (min_duration_ms - fixed_cost_ms) / pass_step_ms)
    if max_fixed_cost_ratio is not None:
        fixed_cost_passes = (
            fixed_cost_ms * (1.0 - max_fixed_cost_ratio) / max_fixed_cost_ratio
        ) / pass_step_ms
        wanted = max(wanted, fixed_cost_passes)
    if wanted > upper:
        return upper

    lower = ceil(wanted)
    power_of_two = 1 << (lower - 1).bit_length()
    return power_of_two if power_of_two <= upper else lower
