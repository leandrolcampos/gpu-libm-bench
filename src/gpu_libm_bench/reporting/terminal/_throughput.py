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

"""Terminal reporting for throughput experiments."""

from collections.abc import Sequence
from math import isinf

from rich.console import Group
from rich.text import Text

from gpu_libm_bench.benchmarks.throughput import ThroughputResult
from gpu_libm_bench.configs import ThroughputConfig
from gpu_libm_bench.experiment import ExperimentResult, ThroughputResults

from ._layout import Indented, build_domain_report, format_number


def build_report(experiment: ExperimentResult) -> tuple[str, Group]:
    libraries = experiment.results_for(ThroughputResults)
    rows = {
        domain: tuple(
            _format_row(library.image_build_info.image.library, library[domain])
            for library in libraries
        )
        for domain in libraries[0]
    }
    tables = build_domain_report(
        ("Library", "Aggregate", "StDev", "Min", "Max", "Observations", "Stationarity"),
        rows,
        experiment.generator_descriptions,
    )
    return (
        "Observations: one per reference launch (full batch across all passes)",
        tables,
    )


def build_details(
    results: Sequence[ThroughputResults], config: ThroughputConfig
) -> Group:
    sections: list[Text | Indented] = [_methodology(config)]

    for domain in results[0]:
        for library in results:
            name = library.image_build_info.image.library
            sections.append(
                Indented(
                    Group(
                        Text(f"Domain: {domain} — Library: {name}", style="bold"),
                        Indented(_case_details(library[domain])),
                    ),
                    left=0,
                    top=1,
                )
            )
    return Group(*sections)


def _format_row(library: str, result: ThroughputResult) -> tuple[str, ...]:
    return (
        library,
        format_number(result.aggregate),
        format_number(result.stdev),
        format_number(result.min),
        format_number(result.max),
        f"{result.num_observations:,}",
        result.measurement.stationarity.status.value.replace("_", " "),
    )


def _methodology(config: ThroughputConfig) -> Text:
    collection = config.collection
    min_observations = collection.min_observations
    max_observations = collection.max_observations
    observations = f"{min_observations:,}"
    if min_observations != max_observations:
        observations += f"–{max_observations:,}"
    confidence = format_number(100 * collection.confidence_level)
    target_error = format_number(100 * collection.max_relative_error)

    check = config.stationarity_check
    stationarity = "disabled"
    if check.enabled:
        stationarity_confidence = format_number(100 * check.confidence_level)
        tolerance = format_number(100 * check.relative_tolerance)
        threshold = format_number(1.0 + check.relative_tolerance)
        stationarity = (
            f"{stationarity_confidence}% confidence; relative tolerance {tolerance}%; "
            f"gain threshold {threshold}"
        )

    warmup = config.warmup
    launches = "launch" if warmup.initial_launches == 1 else "launches"
    return Text(
        "Method: independent calls; total calls / total GPU time\n"
        f"Collection: {confidence}% confidence; "
        f"target relative error ≤ {target_error}% ({observations} observations)\n"
        f"Stationarity check: {stationarity}\n"
        f"Warmup: {warmup.initial_launches:,} initial {launches}; "
        f"{warmup.between_kernel_launches:,} on library switch\n"
        f"Throttle: min clock ratio {format_number(config.throttle.min_clock_ratio)}"
    )


def _case_details(result: ThroughputResult) -> Text:
    measurement = result.measurement
    calibration = measurement.calibration
    launch = calibration.launch_plan
    lower = format_number(result.aggregate_lower_bound)
    upper = format_number(result.aggregate_upper_bound)
    standard_error = format_number(result.standard_error_of_aggregate)
    relative_error = (
        "unbounded"
        if isinf(result.relative_error_of_aggregate)
        else f"{format_number(100 * result.relative_error_of_aggregate)}%"
    )
    passes = "pass" if calibration.num_passes == 1 else "passes"
    calls_per_observation = calibration.batch_size * calibration.num_passes
    lines = [
        f"Precision of aggregate: CI [{lower}, {upper}] {result.unit}; "
        f"approx. standard error {standard_error} {result.unit}; "
        f"max relative error {relative_error}",
        f"Calibration: unroll factor {launch.unroll_factor}; "
        f"{launch.block_size:,} threads/block; {launch.grid_size:,} blocks/grid; "
        f"batch size {launch.batch_size:,}; "
        f"{launch.num_groups_per_thread:,} groups/thread; "
        f"{calibration.num_passes:,} {passes} "
        f"({calls_per_observation:,} calls/observation)",
    ]

    if calibration.fixed_cost_ms is not None and calibration.pass_step_ms is not None:
        fixed_cost = format_number(calibration.fixed_cost_ms)
        pass_step = format_number(calibration.pass_step_ms)
        lines.append(
            f"  Estimates: fixed cost {fixed_cost} ms; pass step {pass_step} ms/pass"
        )
    if result.mean_clock_hz is not None:
        lines.append(
            f"Mean clock frequency: {format_number(result.mean_clock_hz / 1e9)} GHz"
        )

    stationarity = measurement.stationarity
    description = stationarity.status.value.replace("_", " ")
    if stationarity.inconclusive_reason:
        description += f" ({stationarity.inconclusive_reason})"
    lines.append(f"Stationarity: {description}")
    for contrast in stationarity.contrasts:
        bounds = contrast.bounds
        lower = format_number(bounds.lower_bound)
        upper = format_number(bounds.upper_bound)
        lines.append(f"  {contrast.name}: [{lower}, {upper}]")
    return Text("\n".join(lines))
