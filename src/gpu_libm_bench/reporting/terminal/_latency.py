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

"""Terminal presentation of latency statistics and methodology."""

from collections.abc import Sequence

from rich.console import Group
from rich.text import Text

from gpu_libm_bench.benchmarks.latency import (
    DependencyCostEstimate,
    LatencyResult,
    LatencyStationarityResult,
    LatencyStationarityStatus,
)
from gpu_libm_bench.configs import LatencyConfig
from gpu_libm_bench.experiment import ExperimentResult, LatencyResults

from ._layout import Indented, build_domain_report, format_number


def build_report(experiment: ExperimentResult) -> tuple[str, Group]:
    libraries = experiment.results_for(LatencyResults)
    rows = {
        domain: tuple(
            _format_row(library.image_build_info.image.library, library[domain])
            for library in libraries
        )
        for domain in libraries[0]
    }
    tables = build_domain_report(
        ("Library", "Mean", "StDev", "Min", "Max", "Observations", "Stationarity"),
        rows,
        experiment.generator_descriptions,
    )
    return "Observations: one per input tuple (dependent chain, final pass)", tables


def build_details(results: Sequence[LatencyResults], config: LatencyConfig) -> Group:
    sections: list[Text | Indented] = [_methodology(config)]

    estimate = results[0].dependency_cost
    if estimate is not None:
        sections.append(_dependency_cost_details(estimate))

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


def _format_row(library: str, result: LatencyResult) -> tuple[str, ...]:
    return (
        library,
        format_number(result.mean),
        format_number(result.stdev),
        format_number(result.min),
        format_number(result.max),
        f"{result.num_observations:,}",
        _format_status(result.measurement.stationarity.status),
    )


def _format_status(status: LatencyStationarityStatus) -> str:
    return status.value.replace("_", " ")


def _methodology(config: LatencyConfig) -> Text:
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
        lower = format_number(1.0 / (1.0 + check.relative_tolerance))
        upper = format_number(1.0 + check.relative_tolerance)
        stationarity = (
            f"{stationarity_confidence}% confidence; relative tolerance {tolerance}%; "
            f"equivalence bounds [{lower}, {upper}]"
        )

    warmup = config.warmup
    launches = "launch" if warmup.initial_launches == 1 else "launches"
    return Text(
        "Method: dependent-call chain\n"
        f"Collection: {confidence}% confidence; "
        f"target relative error ≤ {target_error}% ({observations} observations)\n"
        f"Stationarity check: {stationarity}\n"
        f"Warmup: {warmup.initial_launches:,} initial {launches}; "
        f"{warmup.between_kernel_launches:,} on library switch\n"
        f"Throttle: min clock ratio {format_number(config.throttle.min_clock_ratio)}"
    )


def _dependency_cost_details(estimate: DependencyCostEstimate) -> Text:
    lengths = ", ".join(map(str, estimate.lengths))
    quantum = format_number(estimate.timer_quantum_ns)
    if estimate.cycles_per_call is None:
        cost = "inconclusive"
        if estimate.failure_reason:
            cost += f": {estimate.failure_reason}"
    else:
        cost = f"{format_number(estimate.cycles_per_call)} cycles/call"
    control = f"{estimate.control_dtype}; " if estimate.control_dtype else ""
    return Text(
        f"Instrumental dependency cost: {cost} "
        f"(single-input identity control; {control}"
        f"estimated timer quantum {quantum} ns; lengths {lengths})"
    )


def _case_details(result: LatencyResult) -> Text:
    measurement = result.measurement
    calibration = measurement.calibration
    standard_error = format_number(result.standard_error_of_mean)
    relative_error = format_number(100 * result.relative_error_of_mean)
    batches = "batch" if measurement.num_batches == 1 else "batches"
    passes = "pass" if calibration.num_passes == 1 else "passes"
    lines = [
        f"Precision of mean: standard error {standard_error} ns/call; "
        f"relative error ±{relative_error}%",
        f"Calibration: unroll factor {calibration.unroll_factor}; "
        f"chain length {calibration.chain_length:,}; "
        f"{calibration.num_passes:,} {passes}; "
        f"batch size {calibration.batch_size:,} "
        f"({measurement.num_batches:,} {batches})",
    ]
    estimates = []
    if calibration.chain_step_ns is not None:
        estimates.append(
            f"median chain step {format_number(calibration.chain_step_ns)} ns/call"
        )
    if calibration.fixed_cost_ns is not None:
        estimates.append(
            f"p90 fixed cost {format_number(calibration.fixed_cost_ns)} ns"
        )
    if estimates:
        lines.append(f"  Estimates: {'; '.join(estimates)}")
    if result.mean_clock_hz is not None:
        lines.append(
            f"Mean clock frequency: {format_number(result.mean_clock_hz / 1e9)} GHz"
        )
    if result.mean_dependency_cost_discount is not None:
        discount = format_number(result.mean_dependency_cost_discount)
        lines.append(f"Dependency cost discount: {discount} ns/call")
    elif result.dependency_cost_skip_reason:
        lines.append(
            f"Dependency cost discount: skipped ({result.dependency_cost_skip_reason})"
        )

    lines.extend(_stationarity_lines(measurement.stationarity))
    return Text("\n".join(lines))


def _stationarity_lines(stationarity: LatencyStationarityResult) -> list[str]:
    status = _format_status(stationarity.status)
    rounds = "round" if stationarity.num_rounds == 1 else "rounds"
    lines = [f"Stationarity: {status} ({stationarity.num_rounds:,} {rounds})"]
    if stationarity.inconclusive_reason:
        lines.append(f"  Reason: {stationarity.inconclusive_reason}")
    for contrast in stationarity.contrasts:
        if contrast.name == "2x_chain":
            label = f"2x chain (length {contrast.chain_length:,})"
        elif contrast.name == "plus_1_pass":
            passes = "pass" if contrast.num_passes == 1 else "passes"
            label = f"+1 pass ({contrast.num_passes:,} {passes})"
        else:
            label = contrast.name.replace("_", " ")
        lower = format_number(contrast.bounds.lower_bound)
        upper = format_number(contrast.bounds.upper_bound)
        line = f"  {label}: equivalence bounds [{lower}, {upper}]"
        if stationarity.status is LatencyStationarityStatus.DRIFT_DETECTED:
            drift_lower = format_number(contrast.drift_bounds.lower_bound)
            drift_upper = format_number(contrast.drift_bounds.upper_bound)
            line += f"; drift bounds [{drift_lower}, {drift_upper}]"
        lines.append(line)
    return lines
