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

"""Tests for terminal benchmark reports and aggregate-only presentation."""

from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console

from gpu_libm_bench import inputs
from gpu_libm_bench.benchmarks.latency import (
    ChainCostEstimate,
    LatencyMeasurement,
    LatencyResult,
)
from gpu_libm_bench.compiler.images import DeviceImageBuildInfo
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.configs import (
    ArgumentConfig,
    BackendConfig,
    DomainConfig,
    ExperimentConfig,
    FunctionConfig,
    LatencyConfig,
    LibraryBitcodeConfig,
    LibraryConfig,
    LLVMConfig,
    RandomGeneratorConfig,
    RunConfig,
    SampleConfig,
    SignatureConfig,
    ThrottleConfig,
)
from gpu_libm_bench.devices import DeviceImage, DeviceInfo, LaunchLimits, TimerInfo
from gpu_libm_bench.experiment import ExperimentResult, LatencyResults
from gpu_libm_bench.reporting.terminal import print_result


@pytest.fixture
def experiment() -> ExperimentResult:
    target = CompilationTarget("cuda", "nvptx64-nvidia-cuda", "sm_120")
    device_info = DeviceInfo(
        "cuda",
        0,
        "test GPU",
        "sm_120",
        16,
        32,
        2_000_000_000,
        2**30,
        0,
        LaunchLimits((2**31 - 1, 65_535, 65_535), (1024, 1024, 64), 1024, 48 * 1024),
        TimerInfo("%globaltimer", 64, 10**9),
    )

    domains = {
        name: DomainConfig(
            RandomGeneratorConfig(
                "random",
                {"x": {"distribution": "uniform", "low": low, "high": high}},
            )
        )
        for name, low, high in (("core", -10.0, 10.0), ("finite", -103.0, 88.0))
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
            sample=SampleConfig(size=2, timeout_s=60.0),
            chain_length=512,
            warmup_runs=10,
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
        nvvm_reflect=(("__CUDA_FTZ", 0),),
        compile_options=("-O3", "-nogpulib"),
        link_options=("-nostdlib",),
    )

    results = []
    for name in domains:
        measurement = LatencyMeasurement(
            inputs=inputs.InputBatch(
                name, {"x": np.array([1234567, 7654321], dtype=np.float32)}
            ),
            elapsed_ticks=np.full(2, 987654321, dtype=np.uint64),
            device_info=device_info,
            pass_count=2,
            chain_length=512,
            warmup_runs=10,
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
            )
        )

    return ExperimentResult(
        config,
        device_info,
        {"Python": "3.12", "NumPy": "2.0"},
        {"core": "x: uniform(-10, 10)", "finite": "x: uniform(-103, 88)"},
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
    assert output.count("Domain: core") == output.count("Domain: finite") == 1
    assert "x: uniform(-10, 10)" in output

    assert "float expf(float x)\n\n  Latency (ns/call)" in output
    assert output.index("Latency (ns/call)") < output.index("cuda — 0:")
    assert output.index("cuda — 0:") < output.index("Domain: core")

    core = output.split("Domain: core", 1)[1].split("Domain: finite", 1)[0]
    labels = next(line for line in core.splitlines() if "StDev" in line)
    row = next(line for line in core.splitlines() if "12.123" in line)

    assert [cell.strip() for cell in labels.split("│")[1:-1]] == [
        "Library",
        "Mean",
        "StDev",
        "Min",
        "Max",
        "Sample size",
    ]
    assert [cell.strip() for cell in row.split("│")[1:-1]] == [
        "llvm-libm",
        "12.123",
        "2.8284",
        "10.123",
        "14.123",
        "2",
    ]

    libraries = [
        line.split("│")[1].strip()
        for line in core.splitlines()
        if "llvm-libm" in line or "variant" in line
    ]
    assert libraries == ["llvm-libm", "variant"]
    assert "22.123" in core

    finite = output.split("Domain: finite", 1)[1]
    assert "18.742" in finite and "28.742" in finite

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
    finite = replace(
        experiment.results[0]["finite"],
        mean=12345678.9,
        stdev=765432.1,
        min=10000000.0,
        max=15000000.0,
    )
    large = replace(
        experiment,
        results=(
            replace(
                experiment.results[0],
                results=(experiment.results[0]["core"], finite),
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


@pytest.mark.parametrize(
    ("estimate", "expected"),
    [
        (
            ChainCostEstimate((8192, 32768, 131072), cycles_per_call=6.0),
            "6 cycles/call",
        ),
        (
            ChainCostEstimate((8192, 32768, 131072), reason="clock unavailable"),
            "inconclusive: clock unavailable",
        ),
    ],
)
def test_chain_cost_is_reported_once_in_details(experiment, estimate, expected):
    experiment = replace(
        experiment,
        results=tuple(
            replace(library, chain_cost=estimate) for library in experiment.results
        ),
    )
    label = "Estimated chain cost"
    assert label not in _render(experiment)
    output = _render(experiment, show_details=True, width=140)
    assert output.count(label) == 1
    assert f"{label}: {expected} (float, lengths 8192, 32768, 131072" in output


def test_different_discounts_share_one_methodology(experiment):
    libraries = tuple(
        replace(
            library,
            results=tuple(
                replace(result, mean_chain_cost_discount=cost)
                for result in library.results
            ),
        )
        for library, cost in zip(experiment.results, (2.0935, 2.0934), strict=True)
    )
    output = _render(replace(experiment, results=libraries), show_details=True)
    assert (
        output.count("Method: dependent-call chain (estimated chain cost subtracted)")
        == 1
    )
    assert "2.0935 ns/call" not in output
    assert "2.0934 ns/call" not in output


def test_report_includes_provenance_when_requested(
    experiment: ExperimentResult,
) -> None:
    output = _render(experiment, show_details=True)
    comparisons, provenance = output.split("Configuration and Provenance", 1)

    assert "Method:" not in comparisons and "Compiler:" not in comparisons
    assert "cuda — 0: test GPU (sm_120)" in comparisons
    assert "Memory:" not in comparisons and "Timer:" not in comparisons

    assert provenance.count("Memory: 1,024.00 MiB") == 1
    assert provenance.count("Timer: %globaltimer, 64 bits, 1000000000 Hz") == 1
    assert provenance.count("Seed: 42") == 1
    assert provenance.count("Environment: Python=3.12; NumPy=2.0") == 1

    method_lines = (
        "Method: dependent-call chain",
        "Estimator: mean of per-input latencies",
        "Chain length: 512",
        "Passes: 2",
        "Warmup runs: 10",
    )
    assert provenance.count("\n".join(f"  {line}" for line in method_lines)) == 1

    assert "Domains: core, finite" in provenance

    methodology, builds = provenance.split("Library: llvm-libm", 1)
    assert "Method:" in methodology and "Method:" not in builds
    assert builds.count("Compiler:") == 2

    original, variant = provenance.split("Library: variant", 1)
    assert "/libm.bc" in original and "/variant.bc" not in original
    assert "/variant.bc" in variant and "/variant.cubin" in variant
    assert "NVVM reflection: __CUDA_FTZ=0" in original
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


def test_report_identifies_libraries_with_different_measurement_settings(
    experiment: ExperimentResult,
) -> None:
    variant = experiment.results[1]
    finite = variant["finite"]
    changed = replace(
        finite,
        measurement=replace(finite.measurement, warmup_runs=20),
    )
    result = replace(
        experiment,
        results=(
            experiment.results[0],
            replace(variant, results=(changed, variant["core"])),
        ),
    )

    output = _render(result, show_details=True)
    details = output.split("Configuration and Provenance", 1)[1].split("Library:", 1)[0]

    assert details.count("Domains: core") == 1

    original = details.split("Libraries: llvm-libm\n", 1)[1].split("Libraries:", 1)[0]
    variant = details.split("Libraries: variant\n", 1)[1].split("Libraries:", 1)[0]
    assert "Domains: finite\n" in original and "Warmup runs: 10\n" in original
    assert "Domains: finite\n" in variant and "Warmup runs: 20\n" in variant
