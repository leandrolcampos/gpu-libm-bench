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

"""Tests for terminal benchmark reports."""

from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console

from gpu_libm_bench.benchmarks._statistics import RatioBounds
from gpu_libm_bench.benchmarks.latency import (
    DependencyCostEstimate,
    LatencyCalibration,
    LatencyContrastResult,
    LatencyMeasurement,
    LatencyResult,
    LatencyStationarityResult,
    LatencyStationarityStatus,
)
from gpu_libm_bench.compiler.images import DeviceImage, DeviceImageBuildInfo
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.configs import (
    ArgumentConfig,
    BackendConfig,
    CollectionConfig,
    DomainConfig,
    ExperimentConfig,
    FunctionConfig,
    LatencyBatchConfig,
    LatencyChainConfig,
    LatencyConfig,
    LibraryBitcodeConfig,
    LibraryConfig,
    LLVMConfig,
    RandomGeneratorConfig,
    RunConfig,
    SignatureConfig,
    StationarityCheckConfig,
    ThrottleConfig,
    WarmupConfig,
)
from gpu_libm_bench.experiment import ExperimentResult, LatencyResults
from gpu_libm_bench.gpu import DeviceInfo, LaunchLimits, TimerInfo
from gpu_libm_bench.reporting.terminal import print_result


@pytest.fixture
def experiment() -> ExperimentResult:
    target = CompilationTarget("cuda", "nvptx64-nvidia-cuda", "sm_120")
    device_info = DeviceInfo(
        backend="cuda",
        device_id=0,
        name="test GPU",
        architecture="sm_120",
        multiprocessor_count=16,
        warp_size=32,
        default_clock_frequency_hz=2_000_000_000,
        total_memory_bytes=2**30,
        l2_cache_size_bytes=0,
        launch_limits=LaunchLimits(
            max_grid_dim=(2**31 - 1, 65_535, 65_535),
            max_block_dim=(1024, 1024, 64),
            max_threads_per_block=1024,
            max_shared_memory_bytes_per_block=48 * 1024,
        ),
        timer_info=TimerInfo(
            source="%globaltimer", counter_bits=64, frequency_hz=10**9
        ),
    )

    domains = {
        name: DomainConfig(
            RandomGeneratorConfig(
                "random",
                {"x": {"distribution": "uniform", "low": low, "high": high}},
            )
        )
        for name, low, high in (("core", -10.0, 10.0), ("finite_output", -103.0, 88.0))
    }
    config = ExperimentConfig(
        FunctionConfig(
            "expf",
            SignatureConfig("float", [ArgumentConfig("x", "float", "input")]),
            domains,
        ),
        LatencyConfig(
            name="latency",
            unit="ns/call",
            case_timeout_s=60.0,
            batch=LatencyBatchConfig(2, 2, 2.0, 10.0),
            chain=LatencyChainConfig([4], 2, 512, 512, 32.0, 200.0, 0.002, 0.001, True),
            collection=CollectionConfig(2, 2, 0.95, 0.015),
            stationarity_check=StationarityCheckConfig(False, 0.95, 0.02),
            warmup=WarmupConfig(10, 1),
            throttle=ThrottleConfig(min_clock_ratio=0.75, initial_delay_s=0.05),
        ),
        BackendConfig("cuda", target.target_triple, target.architecture, 0, "/cuda"),
        {
            "llvm-libm": LibraryConfig(
                "llvm-libm", {"cuda": LibraryBitcodeConfig("/libm.bc")}
            ),
            "variant": LibraryConfig(
                "variant", {"cuda": LibraryBitcodeConfig("/variant.bc")}
            ),
        },
        RunConfig(42, None),
        LLVMConfig("/llvm"),
    )

    image_build_info = DeviceImageBuildInfo(
        image=DeviceImage(Path("/math.cubin"), target, "llvm-libm", ("expf",), None),
        compiler=Path("/llvm/bin/clang++"),
        compiler_version="clang version 24.0.0",
        sdk_name="CUDA Toolkit",
        sdk_version="13.4",
        sdk_root=Path("/cuda"),
        bitcode_path=Path("/libm.bc"),
        nvvm_reflect=(("__CUDA_FTZ", 0), ("__CUDA_PREC_SQRT", 1)),
        compile_options=("-O3", "-nogpulib"),
        link_options=("-nostdlib",),
    )

    results = []
    for name in domains:
        measurement = LatencyMeasurement(
            domain=name,
            device_info=device_info,
            calibration=LatencyCalibration(
                unroll_factor=4,
                num_passes=2,
                chain_length=512,
                batch_size=2,
                timer_quantum_ns=32.0,
            ),
            elapsed_ticks=np.full(2, 987654321, dtype=np.uint64),
            num_observations_by_batch=(2,),
            clock_hz_by_batch=(2e9,),
            stage_alpha=0.05,
            stationarity=LatencyStationarityResult(
                LatencyStationarityStatus.DISABLED, 0
            ),
        )

        latencies = (
            np.array([10.123456789, 14.123456789])
            if name == "core"
            else np.array([17.942, 19.542])
        )
        results.append(
            LatencyResult(
                measurement=measurement,
                latencies=latencies,
                mean=float(np.mean(latencies)),
                stdev=float(np.std(latencies, ddof=1)),
                min=float(np.min(latencies)),
                max=float(np.max(latencies)),
                num_observations=2,
                standard_error_of_mean=0.25,
                relative_error_of_mean=0.015,
                mean_clock_hz=2e9,
            )
        )

    return ExperimentResult(
        config,
        device_info,
        {"Python": "3.12", "NumPy": "2.0"},
        {"core": "x: uniform(-10, 10)", "finite_output": "x: uniform(-103, 88)"},
        (
            LatencyResults(image_build_info, tuple(results)),
            LatencyResults(
                replace(
                    image_build_info,
                    image=replace(
                        image_build_info.image,
                        library="variant",
                        image_path=Path("/variant.cubin"),
                    ),
                    bitcode_path=Path("/variant.bc"),
                    nvvm_reflect=(),
                ),
                tuple(
                    replace(
                        result,
                        latencies=result.latencies + 10,
                        mean=result.mean + 10,
                        min=result.min + 10,
                        max=result.max + 10,
                    )
                    for result in reversed(results)
                ),
            ),
        ),
    )


def _render(
    result: ExperimentResult, *, width: int = 140, show_details: bool = False
) -> str:
    output = StringIO()
    print_result(
        result,
        show_details=show_details,
        console=Console(file=output, width=width, color_system=None),
    )
    return output.getvalue()


def test_report_presents_domain_statistics_without_details(
    experiment: ExperimentResult,
) -> None:
    output = _render(experiment)

    assert output.count("float expf(float x)") == 1
    assert output.count("Latency (ns/call)") == 1
    assert output.count("Domain: core") == output.count("Domain: finite_output") == 1
    assert "x: uniform(-10, 10)" in output

    assert "float expf(float x)\n\n  Latency (ns/call)" in output
    observations = "Observations: one per input tuple (dependent chain, final pass)"
    assert output.count("Observations:") == 1
    assert f"  Latency (ns/call)\n  {observations}\n\n    cuda — 0:" in output
    assert output.index("cuda — 0:") < output.index("Domain: core")

    core = output.split("Domain: core", 1)[1].split("Domain: finite_output", 1)[0]
    labels = next(line for line in core.splitlines() if "StDev" in line)
    row = next(line for line in core.splitlines() if "12.123" in line)

    assert [cell.strip() for cell in labels.split("│")[1:-1]] == [
        "Library",
        "Mean",
        "StDev",
        "Min",
        "Max",
        "Observations",
        "Stationarity",
    ]
    assert [cell.strip() for cell in row.split("│")[1:-1]] == [
        "llvm-libm",
        "12.123",
        "2.8284",
        "10.123",
        "14.123",
        "2",
        "disabled",
    ]

    libraries = [
        line.split("│")[1].strip()
        for line in core.splitlines()
        if "llvm-libm" in line or "variant" in line
    ]
    assert libraries == ["llvm-libm", "variant"]
    assert "22.123" in core

    finite_output = output.split("Domain: finite_output", 1)[1]
    assert "18.742" in finite_output and "28.742" in finite_output

    assert "Configuration and Provenance" not in output
    assert "Compiler:" not in output and "Memory:" not in output


def test_report_uses_recorded_generator_descriptions(
    experiment: ExperimentResult,
) -> None:
    descriptions = {
        name: f"x: recorded generator for {name}\nrange: recorded range for {name}"
        for name in experiment.results[0]
    }
    result = replace(experiment, generator_descriptions=descriptions)

    output = _render(result)

    for name, description in descriptions.items():
        section = output.split(f"Domain: {name}", 1)[1].split("Domain:", 1)[0]
        for line in description.splitlines():
            assert line in section


def test_domain_tables_preserve_widths_and_values(experiment: ExperimentResult) -> None:
    finite_output = replace(
        experiment.results[0]["finite_output"],
        mean=12345678.9,
        stdev=765432.1,
        min=10000000.0,
        max=15000000.0,
        num_observations=2_048,
    )
    large = replace(
        experiment,
        results=(
            replace(
                experiment.results[0],
                results=(experiment.results[0]["core"], finite_output),
            ),
            experiment.results[1],
        ),
    )

    output = _render(large, width=40)

    headers = [line for line in output.splitlines() if "StDev" in line]
    assert len(headers) == 2
    assert headers[0] == headers[1]

    row = next(line for line in output.splitlines() if "1.2346e+07" in line)
    assert len(row) > 40
    assert "7.6543e+05" in row and "1.5e+07" in row
    assert row.split("│")[6].strip() == "2,048"


@pytest.mark.parametrize(
    ("estimate", "expected"),
    [
        (
            DependencyCostEstimate(
                (8192, 32768, 131072),
                32.0,
                cycles_per_call=6.0,
                control_dtype="float32",
            ),
            "6 cycles/call",
        ),
        (
            DependencyCostEstimate(
                (8192, 32768, 131072), 32.0, failure_reason="clock unavailable"
            ),
            "inconclusive: clock unavailable",
        ),
        (
            DependencyCostEstimate(
                (8192, 32768, 131072),
                32.0,
                failure_reason="U=16 timing increase too small to resolve",
            ),
            "inconclusive: U=16 timing increase too small to resolve",
        ),
        (
            DependencyCostEstimate(
                (8192, 32768, 131072),
                32.0,
                failure_reason="U=64 cycles/call varied across chain lengths",
            ),
            "inconclusive: U=64 cycles/call varied across chain lengths",
        ),
        (DependencyCostEstimate((8192, 32768, 131072), 32.0), "inconclusive"),
    ],
)
def test_dependency_cost_is_reported_once_in_details(experiment, estimate, expected):
    experiment = replace(
        experiment,
        results=tuple(
            replace(library, dependency_cost=estimate) for library in experiment.results
        ),
    )
    label = "Instrumental dependency cost"
    assert label not in _render(experiment)
    output = _render(experiment, show_details=True)
    assert output.count(label) == 1
    assert output.count("timer quantum") == 1
    control = "float32; " if estimate.control_dtype is not None else ""
    assert (
        f"{label}: {expected} (single-input identity control; {control}"
        "estimated timer quantum 32 ns; "
        "lengths 8192, 32768, 131072)\n\n  Domain: core"
    ) in output


def test_details_report_applied_discount_and_skip_reason(experiment):
    first, second = experiment.results
    libraries = (
        replace(
            first,
            results=tuple(
                replace(result, mean_dependency_cost_discount=2.0935)
                for result in first.results
            ),
        ),
        replace(
            second,
            results=tuple(
                replace(result, dependency_cost_skip_reason="discount disabled")
                for result in second.results
            ),
        ),
    )
    output = _render(replace(experiment, results=libraries), show_details=True)
    assert output.count("Method: dependent-call chain") == 1
    assert output.count("    Dependency cost discount: 2.0935 ns/call\n") == 2
    assert (
        output.count("    Dependency cost discount: skipped (discount disabled)\n") == 2
    )


def test_report_includes_provenance_when_requested(
    experiment: ExperimentResult,
) -> None:
    output = _render(experiment, show_details=True)
    comparisons, provenance = output.split("Configuration and Provenance", 1)

    assert "Method:" not in comparisons and "Compiler:" not in comparisons
    assert "cuda — 0: test GPU (sm_120)" in comparisons
    assert "Memory:" not in comparisons and "Timer:" not in comparisons

    assert provenance.count("Memory: 1,024.00 MiB") == 1
    assert provenance.count("Timer: %globaltimer; 64 bits; 1,000,000,000 Hz") == 1
    assert provenance.count("Seed: 42") == 1
    assert provenance.count("Environment: Python=3.12; NumPy=2.0") == 1

    methodology, builds = provenance.split("\n  Library: llvm-libm\n", 1)
    assert (
        "  Method: dependent-call chain\n"
        "  Collection: 95% confidence; target relative error ≤ 1.5% (2 observations)\n"
        "  Stationarity check: disabled\n"
        "  Warmup: 10 initial launches; 1 on library switch\n"
        "  Throttle: min clock ratio 0.75\n\n"
    ) in methodology
    assert "Method:" not in builds
    assert builds.count("Compiler:") == 2

    case_lines = (
        "    Precision of mean: standard error 0.25 ns/call; relative error ±1.5%\n"
        "    Calibration: unroll factor 4; chain length 512; 2 passes; "
        "batch size 2 (1 batch)\n"
        "    Mean clock frequency: 2 GHz\n"
        "    Stationarity: disabled (0 rounds)\n"
    )
    for domain in ("core", "finite_output"):
        for library in ("llvm-libm", "variant"):
            assert f"\n\n  Domain: {domain} — Library: {library}\n{case_lines}" in (
                methodology
            )

    original, variant = builds.split("\n  Library: variant\n", 1)
    assert "/libm.bc" in original and "/variant.bc" not in original
    assert "/variant.bc" in variant and "/variant.cubin" in variant
    assert "NVVM reflection: __CUDA_FTZ=0; __CUDA_PREC_SQRT=1" in original
    assert provenance.count("NVVM reflection:") == 1

    for metadata in (
        "clang version 24.0.0",
        "CUDA Toolkit 13.4",
        "/math.cubin",
        "-nogpulib",
    ):
        assert metadata in provenance

    for raw_value in ("1234567", "7654321", "987654321", "10.123456789"):
        assert raw_value not in output


def test_report_shows_collection_observation_range(
    experiment: ExperimentResult,
) -> None:
    config = experiment.config
    metric = config.metric
    assert isinstance(metric, LatencyConfig)
    collection = replace(
        metric.collection, min_observations=2048, max_observations=32768
    )
    experiment = replace(
        experiment,
        config=replace(config, metric=replace(metric, collection=collection)),
    )

    assert "(2,048–32,768 observations)" in _render(experiment, show_details=True)


def test_report_identifies_libraries_with_different_measurement_settings(
    experiment: ExperimentResult,
) -> None:
    variant = experiment.results[1]
    finite_output = variant["finite_output"]
    changed = replace(
        finite_output,
        measurement=replace(
            finite_output.measurement,
            calibration=replace(
                finite_output.measurement.calibration,
                num_passes=1,
                chain_length=1024,
                chain_step_ns=5.0,
                fixed_cost_ns=0.0,
            ),
        ),
    )
    result = replace(
        experiment,
        results=(
            experiment.results[0],
            replace(variant, results=(changed, variant["core"])),
        ),
    )

    output = _render(result, show_details=True)
    details = output.split("Configuration and Provenance", 1)[1]
    original = details.split("Domain: finite_output — Library: llvm-libm\n", 1)[
        1
    ].split("\n\n", 1)[0]
    variant = details.split("Domain: finite_output — Library: variant\n", 1)[1].split(
        "\n\n", 1
    )[0]
    assert "chain length 512" in original
    assert "Estimates:" not in original
    assert "chain length 1,024; 1 pass;" in variant
    assert (
        "      Estimates: median chain step 5 ns/call; p90 fixed cost 0 ns" in variant
    )


@pytest.mark.parametrize(
    ("status", "num_rounds", "reason", "has_contrasts", "label"),
    [
        (LatencyStationarityStatus.STATIONARY, 16, None, True, "stationary"),
        (LatencyStationarityStatus.DRIFT_DETECTED, 16, None, True, "drift detected"),
        (
            LatencyStationarityStatus.INCONCLUSIVE,
            1,
            "invalid reference mean",
            False,
            "inconclusive",
        ),
        (
            LatencyStationarityStatus.INCONCLUSIVE,
            64,
            "maximum rounds reached without a decision",
            True,
            "inconclusive",
        ),
    ],
)
def test_report_stationarity_details(
    experiment, status, num_rounds, reason, has_contrasts, label
):
    bounds = RatioBounds(1.0, 0.99, 1.01)
    if status is LatencyStationarityStatus.DRIFT_DETECTED:
        chain_bounds = RatioBounds(1.04, 1.035, 1.045)
        chain_drift_bounds = RatioBounds(1.04, 1.03, 1.05)
    else:
        chain_bounds = bounds
        chain_drift_bounds = RatioBounds(1.0, 0.98, 1.02)
    contrasts = (
        (
            LatencyContrastResult(
                name="2x_chain",
                num_passes=2,
                chain_length=1024,
                bounds=chain_bounds,
                drift_bounds=chain_drift_bounds,
            ),
            LatencyContrastResult(
                name="plus_1_pass",
                num_passes=3,
                chain_length=512,
                bounds=bounds,
                drift_bounds=RatioBounds(1.0, 0.98, 1.02),
            ),
        )
        if has_contrasts
        else ()
    )
    stationarity = LatencyStationarityResult(status, num_rounds, contrasts, reason)
    first, second = experiment.results
    core = first["core"]
    core = replace(
        core, measurement=replace(core.measurement, stationarity=stationarity)
    )
    metric = experiment.config.metric
    assert isinstance(metric, LatencyConfig)
    experiment = replace(
        experiment,
        config=replace(
            experiment.config,
            metric=replace(
                metric,
                stationarity_check=replace(metric.stationarity_check, enabled=True),
            ),
        ),
        results=(replace(first, results=(core, first["finite_output"])), second),
    )

    output = _render(experiment, show_details=True)
    table, details = output.split("Configuration and Provenance", 1)
    row = next(line for line in table.splitlines() if "12.123" in line)
    assert row.split("│")[-2].strip() == label
    assert (
        "  Stationarity check: 95% confidence; relative tolerance 2%; "
        "equivalence bounds [0.98039, 1.02]\n"
    ) in details
    rounds = "1 round" if num_rounds == 1 else f"{num_rounds} rounds"
    assert f"    Stationarity: {label} ({rounds})\n" in details
    assert (
        "      2x chain (length 1,024): equivalence bounds" in details
    ) == has_contrasts
    assert (
        "      +1 pass (3 passes): equivalence bounds [0.99, 1.01]" in details
    ) == has_contrasts
    if status is LatencyStationarityStatus.DRIFT_DETECTED:
        assert (
            "      2x chain (length 1,024): equivalence bounds [1.035, 1.045]; "
            "drift bounds [1.03, 1.05]\n"
        ) in details
        assert (
            "+1 pass (3 passes): equivalence bounds [0.99, 1.01]; "
            "drift bounds [0.98, 1.02]" in details
        )
    else:
        assert "drift bounds" not in details
    assert "2x_chain" not in details and "plus_1_pass" not in details
    if reason is not None:
        assert f"      Reason: {reason}\n" in details


@pytest.mark.parametrize("calibrated", [False, True])
def test_throughput_report_renders_aggregate_and_details(
    experiment: ExperimentResult, calibrated: bool
) -> None:
    from hydra import compose, initialize_config_module

    from gpu_libm_bench.benchmarks.throughput import (
        ThroughputCalibration,
        ThroughputContrastResult,
        ThroughputMeasurement,
        ThroughputStationarityResult,
        ThroughputStationarityStatus,
        analyze,
    )
    from gpu_libm_bench.benchmarks.throughput._planning import ThroughputLaunchPlan
    from gpu_libm_bench.configs import (
        register_config_schema,
        validate_experiment_config,
    )
    from gpu_libm_bench.experiment import ThroughputResults

    register_config_schema()
    overrides = ["function=expf", "metric=throughput", "backend=cuda"]
    if not calibrated:
        overrides.extend(
            [
                "metric.stationarity_check.enabled=false",
                "metric.passes.min_passes=16",
                "metric.passes.max_passes=16",
            ]
        )
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        metric = validate_experiment_config(
            compose(config_name="experiment_config", overrides=overrides)
        ).metric

    plan = ThroughputLaunchPlan(
        unroll_factor=4, block_size=128, grid_size=16, num_groups_per_thread=4
    )
    calibration = ThroughputCalibration(
        launch_plan=plan,
        num_passes=16,
        fixed_cost_ms=0.01 if calibrated else None,
        pass_step_ms=0.1 if calibrated else None,
    )
    stationarity = (
        ThroughputStationarityResult(
            status=ThroughputStationarityStatus.INCONCLUSIVE,
            num_rounds=2,
            contrasts=(
                ThroughputContrastResult(
                    name="2x_passes",
                    num_passes=32,
                    batch_size=plan.batch_size,
                    launch_config=plan.launch_config,
                    bounds=RatioBounds(estimate=1.0, lower_bound=0.9, upper_bound=1.2),
                ),
            ),
            inconclusive_reason=(
                "maximum observations reached without a stationarity decision"
            ),
        )
        if calibrated
        else ThroughputStationarityResult(
            status=ThroughputStationarityStatus.DISABLED, num_rounds=0
        )
    )
    library = experiment.results_for(LatencyResults)[0]
    durations_ms = (1.0, 2.0) if calibrated else (1.0,) * 2_048
    measurement = ThroughputMeasurement(
        domain=next(iter(library)),
        device_info=experiment.device_info,
        calibration=calibration,
        durations_ms=durations_ms,
        clock_hz_by_batch=(2e9,) * len(durations_ms),
        stage_alpha=0.05,
        stationarity=stationarity,
    )
    report = replace(
        experiment,
        config=replace(experiment.config, metric=metric),
        results=(ThroughputResults(library.image_build_info, (analyze(measurement),)),),
    )

    summary = _render(report)
    observations = (
        "Observations: one per reference launch (full batch across all passes)"
    )
    assert summary.count("Observations:") == 1
    assert f"  Throughput (Gcall/s)\n  {observations}\n\n    cuda — 0:" in summary
    assert "Aggregate" in summary
    assert ("0.34953" if calibrated else "0.52429") in summary
    assert "Observations" in summary and "Stationarity" in summary
    row = next(line for line in summary.splitlines() if "llvm-libm" in line)
    assert row.split("│")[6].strip() == ("2" if calibrated else "2,048")
    assert "Precision of aggregate" not in summary
    assert "calls/observation" not in summary

    details = _render(report, show_details=True)
    assert details.count("Observations:") == 1
    assert "Method: independent calls; total calls / total GPU time" in details
    assert "Collection: 95% confidence; target relative error" in details
    assert "Precision of aggregate: CI [" in details
    assert (
        "Calibration: unroll factor 4; 128 threads/block; 16 blocks/grid; "
        "batch size 32,768; 4 groups/thread; 16 passes (524,288 calls/observation)"
    ) in details
    assert "Mean clock frequency: 2 GHz" in details
    assert "L2 cache" not in details
    if calibrated:
        assert ", inf] Gcall/s" in details
        assert "approx. standard error 0.11651 Gcall/s" in details
        assert "max relative error unbounded" in details
        assert "Estimates: fixed cost 0.01 ms; pass step 0.1 ms/pass" in details
        assert "Stationarity: inconclusive (maximum observations reached" in details
        assert "2x_passes: [0.9, 1.2]" in details
    else:
        assert "CI [0.52429, 0.52429] Gcall/s" in details
        assert "approx. standard error 0 Gcall/s; max relative error 0%" in details
        assert "Estimates:" not in details
        assert "Stationarity: disabled" in details
