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

"""Tests for benchmark experiment orchestration and result validation."""

import subprocess
import sys
from dataclasses import replace
from math import exp, log, sqrt
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import MagicMock, Mock, call

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from rich.console import Console

from gpu_libm_bench import inputs
from gpu_libm_bench.benchmarks import latency, throughput
from gpu_libm_bench.compiler.backends import BackendModuleNotFoundError
from gpu_libm_bench.compiler.images import DeviceImageBuildInfo
from gpu_libm_bench.compiler.libraries import ResolvedLibrary
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.compiler.toolchains import CUDAToolkit, LLVMToolchain
from gpu_libm_bench.configs import (
    DomainConfig,
    ExperimentConfig,
    LatencyConfig,
    LibraryConfig,
    RandomGeneratorConfig,
    ThroughputConfig,
    register_config_schema,
    validate_experiment_config,
)
from gpu_libm_bench.devices import (
    DeviceImage,
    DeviceInfo,
    DeviceKernel,
    KernelInfo,
    KernelProfile,
    LaunchLimits,
    TimerInfo,
)
from gpu_libm_bench.distributions import Uniform
from gpu_libm_bench.experiment import (
    Experiment,
    ExperimentResult,
    LatencyResults,
    ThroughputResults,
    _latency,
    _throughput,
)
from gpu_libm_bench.experiment import experiment as experiment_module
from gpu_libm_bench.kernels import KernelKind, KernelSpec
from gpu_libm_bench.reporting.terminal import print_result


@pytest.fixture
def config() -> ExperimentConfig:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        composed = compose(
            config_name="experiment_config",
            overrides=[
                "function=expf",
                "metric=latency",
                "backend=cuda",
                "run.libraries=[llvm-libm]",
                "metric.collection.min_observations=128",
            ],
        )

    return validate_experiment_config(composed)


@pytest.fixture
def experiment_result(config: ExperimentConfig) -> ExperimentResult:
    assert isinstance(config.metric, LatencyConfig)
    device_info = DeviceInfo(
        "cuda",
        0,
        "test GPU",
        "sm_120",
        16,
        32,
        2_000_000_000,
        1024,
        0,
        LaunchLimits((2**31 - 1, 65_535, 65_535), (1024, 1024, 64), 1024, 48 * 1024),
        TimerInfo("timer", 64, 10**9),
    )
    measurement = latency.LatencyMeasurement(
        domain="core",
        device_info=device_info,
        calibration=latency.LatencyCalibration(
            unroll_factor=4,
            pass_count=2,
            chain_length=64,
            batch_size=8,
            timer_quantum_ns=32.0,
        ),
        elapsed_ticks=np.full(8, 64, dtype=np.uint64),
        num_observations_by_batch=(8,),
        clock_hz_by_batch=(2e9,),
        stage_alpha=0.05,
        stationarity=latency.LatencyStationarityResult(
            latency.LatencyStationarityStatus.DISABLED, 0
        ),
    )

    target = CompilationTarget("cuda", config.backend.target_triple, "sm_120")
    image_build_info = DeviceImageBuildInfo(
        image=DeviceImage(Path("/math.cubin"), target, "llvm-libm", ("expf",), None),
        compiler=Path("/llvm/bin/clang++"),
        compiler_version="clang version 24.0.0",
        sdk_name="CUDA Toolkit",
        sdk_version="13.4",
        sdk_root=Path("/cuda"),
        bitcode_path=Path("/libm.bc"),
    )

    return ExperimentResult(
        config,
        device_info,
        {},
        Experiment(config).generator_descriptions,
        (LatencyResults(image_build_info, (latency.analyze(measurement),)),),
    )


@pytest.fixture
def execution(
    experiment_result: ExperimentResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    image_build_info = experiment_result.results[0].image_build_info
    context = MagicMock()
    context.__enter__.return_value = context
    context.device_info = experiment_result.device_info

    llvm = LLVMToolchain(
        Path("/llvm"),
        Path("/llvm/clang++"),
        Path("/llvm/llvm-dis"),
        Path("/llvm/llvm-nm"),
        (),
        "test LLVM",
    )
    backend_sdk = CUDAToolkit(Path("/cuda"), Path("/cuda/bin/ptxas"), "13.4")

    def build(*, resolved_library, target, build_directory, **kwargs):
        return replace(
            image_build_info.image,
            image_path=build_directory / "math.cubin",
            library=resolved_library.name,
            target=target,
        )

    benchmarks = []
    events = []
    context.latency_events = events

    def load_module(image):
        module = Mock()

        def get_kernel(symbol, *, spec):
            kernel = Mock(symbol=symbol, library=image.library)
            kernel.spec = spec
            return kernel

        module.get_kernel.side_effect = get_kernel
        return module

    context.load_module.side_effect = load_module

    def benchmark(context, kernels, *, dependency_cost, config):
        kernel = next(iter(kernels.values()))
        library = kernel.library
        fixed = (
            len(config.chain.unroll_factors) == 1
            and config.chain.min_length == config.chain.max_length
            and config.batch.min_size == config.batch.max_size
        )
        value = Mock(is_fixed_workload=fixed)
        value.library = library
        value.measurement_deadlines = []
        value.sampled_batches = []
        value.stationarity_batches = []

        def calibrate_workload(calibration_batch, *, timer_quantum_ns, deadline):
            events.append(("calibrate", library, calibration_batch.domain))
            return latency.LatencyCalibration(
                unroll_factor=config.chain.unroll_factors[0],
                pass_count=config.chain.pass_count,
                chain_length=config.chain.min_length,
                batch_size=config.batch.min_size
                if fixed
                else (35 if library == "other" else 64),
                timer_quantum_ns=timer_quantum_ns,
                chain_step_ns=None if fixed else 10.0,
            )

        def make_runner(batches, phase):
            runner = Mock(device_info=context.device_info)

            def measure_batch(
                kernel, batch, *, pass_count, chain_length, deadline, require_clock
            ):
                events.append((phase, library, batch.domain))
                value.measurement_deadlines.append(deadline)
                batches.append(batch)
                return np.full(batch.size, 10 * chain_length, dtype=np.uint64), 2e9

            runner.measure_batch.side_effect = measure_batch
            return runner

        def create_collector(calibration, generator):
            return latency.LatencyCollector(
                make_runner(value.sampled_batches, "collect"),
                kernel,
                calibration=calibration,
                input_generator=generator,
                config=config.collection,
            )

        def create_checker(calibration, generator):
            return latency.LatencyStationarityChecker(
                make_runner(value.stationarity_batches, "tost"),
                kernel,
                calibration=calibration,
                input_generator=generator,
                config=config.stationarity_check,
            )

        value.calibrate_workload.side_effect = calibrate_workload
        value.create_collector.side_effect = create_collector
        value.create_stationarity_checker.side_effect = create_checker
        value.warmup.side_effect = lambda batch, **kwargs: events.append(
            ("warmup", library, batch.domain)
        )
        benchmarks.append(value)
        return value

    monkeypatch.setattr(
        _latency,
        "estimate_dependency_cost",
        Mock(
            return_value=latency.DependencyCostEstimate(
                (8192,), 32.0, cycles_per_call=4.0
            )
        ),
    )

    monkeypatch.setattr(
        experiment_module, "resolve_backend_sdk", Mock(return_value=backend_sdk)
    )
    monkeypatch.setattr(experiment_module, "resolve_llvm", Mock(return_value=llvm))

    monkeypatch.setattr(experiment_module, "get_backend_module", Mock())
    monkeypatch.setattr(experiment_module, "build_backend", Mock())

    monkeypatch.setattr(experiment_module, "DeviceContext", Mock(return_value=context))
    monkeypatch.setattr(
        experiment_module,
        "resolve_target",
        Mock(return_value=image_build_info.image.target),
    )

    monkeypatch.setattr(
        experiment_module.paths, "build_root", lambda: tmp_path / "build"
    )
    monkeypatch.setattr(
        experiment_module._libraries,
        "select_libraries",
        Mock(
            return_value=(ResolvedLibrary("llvm-libm", image_build_info.bitcode_path),)
        ),
    )
    monkeypatch.setattr(experiment_module, "build_kernels", Mock(side_effect=build))
    monkeypatch.setattr(
        experiment_module,
        "read_device_image_build_info",
        Mock(side_effect=lambda image: replace(image_build_info, image=image)),
    )
    monkeypatch.setattr(_latency, "LatencyBenchmark", Mock(side_effect=benchmark))

    return context, benchmarks


# Result validation


@pytest.mark.parametrize(
    ("mismatch", "message"),
    [
        ("backend", "device backend does not match"),
        ("duplicate_library", "at most one result per library"),
        ("unknown_library", "unknown library"),
        ("image_target", "device image target does not match"),
        ("metric", "unsupported experiment metric"),
        ("measurement_device", "measurement device does not match device_info"),
        ("unknown_domain", "unknown domain"),
        ("missing_description", "has no generator description"),
    ],
)
def test_experiment_result_rejects_inconsistent_metadata_and_measurements(
    experiment_result: ExperimentResult, mismatch: str, message: str
) -> None:
    changes = {}
    library = experiment_result.results[0]

    if mismatch == "backend":
        changes["device_info"] = replace(experiment_result.device_info, backend="hip")
    elif mismatch in ("measurement_device", "unknown_domain"):
        result = library["core"]
        measurement = result.measurement

        if mismatch == "measurement_device":
            measurement = replace(
                measurement,
                device_info=replace(experiment_result.device_info, id=1),
            )
        else:
            measurement = replace(measurement, domain="unknown")
        changes["results"] = (
            replace(
                library,
                results=(replace(result, measurement=measurement),),
            ),
        )
    elif mismatch == "missing_description":
        changes["generator_descriptions"] = {}
    elif mismatch == "metric":
        changes["config"] = replace(
            experiment_result.config,
            metric=replace(experiment_result.config.metric, name="unsupported"),
        )
    elif mismatch == "duplicate_library":
        changes["results"] = (library, library)
    else:
        image_build_info = library.image_build_info
        image = image_build_info.image
        if mismatch == "unknown_library":
            image = replace(image, library="unknown")
        else:
            image = replace(image, target=replace(image.target, architecture="sm_90"))
        changes["results"] = (
            replace(library, image_build_info=replace(image_build_info, image=image)),
        )

    with pytest.raises(ValueError, match=message):
        replace(experiment_result, **changes)


def test_latency_results_reject_duplicate_measurement_domains(
    experiment_result: ExperimentResult,
) -> None:
    library = experiment_result.results[0]
    core = library["core"]

    with pytest.raises(ValueError, match="at most one result per domain"):
        replace(library, results=(core, core))


def test_latency_libraries_require_matching_domains(
    experiment_result: ExperimentResult,
) -> None:
    first = experiment_result.results[0]
    image_build_info = first.image_build_info
    second = replace(
        first,
        image_build_info=replace(
            image_build_info, image=replace(image_build_info.image, library="other")
        ),
        results=(),
    )
    config = replace(
        experiment_result.config,
        libraries={
            **experiment_result.config.libraries,
            "other": LibraryConfig("other", {}),
        },
    )

    with pytest.raises(ValueError, match="same domains"):
        replace(experiment_result, config=config, results=(first, second))


# Input generation


def test_throughput_requires_at_least_two_confirmation_generators(
    execution,
) -> None:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        composed = compose(
            config_name="experiment_config",
            overrides=[
                "function=expf",
                "metric=throughput",
                "backend=cuda",
                "metric.confirmation.repetitions=1",
            ],
        )

    config = validate_experiment_config(composed)
    with pytest.raises(ValueError, match=r"metric\.confirmation\.repetitions must"):
        Experiment(config).run()


def test_experiment_init_is_metric_agnostic_and_canonicalizes_domain_streams() -> None:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        latency_config = validate_experiment_config(
            compose(
                config_name="experiment_config",
                overrides=[
                    "function=expf",
                    "metric=latency",
                    "backend=cuda",
                    "run.domains=[finite,core]",
                ],
            )
        )
        throughput_config = validate_experiment_config(
            compose(
                config_name="experiment_config",
                overrides=[
                    "function=expf",
                    "metric=throughput",
                    "backend=cuda",
                    "run.domains=[core,finite]",
                ],
            )
        )

    latency_experiment = Experiment(latency_config)
    throughput_experiment = Experiment(throughput_config)

    for domain in ("core", "finite"):
        np.testing.assert_array_equal(
            latency_experiment._input_generators[domain].batch(16).inputs["x"],
            throughput_experiment._input_generators[domain].batch(16).inputs["x"],
        )


def test_run_samples_inputs_within_each_domain_bounds(
    config: ExperimentConfig, execution
) -> None:
    config = replace(
        config,
        function=replace(
            config.function,
            domains={
                "core": config.function.domains["core"],
                "shifted": DomainConfig(
                    generator=RandomGeneratorConfig(
                        name="random",
                        inputs={
                            "x": {"distribution": "uniform", "low": 20, "high": 30}
                        },
                    )
                ),
            },
        ),
    )
    assert isinstance(config.metric, LatencyConfig)

    _, benchmarks = execution
    result = Experiment(config).run()
    assert list(result.results[0]) == ["core", "shifted"]

    for batch in benchmarks[0].sampled_batches:
        assert set(batch.inputs) == {"x"}
        input_values = batch.inputs["x"]

        generator = config.function.domains[batch.domain].generator
        assert isinstance(generator, RandomGeneratorConfig)
        bounds = generator.inputs["x"]

        assert input_values.dtype == np.dtype(np.float32)
        assert input_values.shape == (batch.size,)
        assert input_values.flags.c_contiguous
        assert np.all(input_values >= bounds["low"])
        assert np.all(input_values <= bounds["high"])


@pytest.mark.parametrize("domains", [None, ["finite"], ["finite", "core"]])
def test_selected_domain_inputs_are_reproducible(
    config: ExperimentConfig, domains: list[str] | None, execution
) -> None:
    assert isinstance(config.metric, LatencyConfig)
    config = replace(
        config,
        run=replace(config.run, domains=domains),
        metric=replace(
            config.metric,
            collection=replace(
                config.metric.collection, min_observations=32, max_observations=32
            ),
        ),
    )
    _, benchmarks = execution
    experiment = Experiment(config)
    first = experiment.run().results[0]
    expected_domains = list(config.function.domains) if domains is None else domains
    assert list(first) == expected_domains
    first_benchmark = benchmarks[0]

    for repeated_experiment in (experiment, Experiment(config)):
        repeated_experiment.run()
        for domain in expected_domains:
            np.testing.assert_array_equal(
                _collected_inputs(benchmarks[-1], domain),
                _collected_inputs(first_benchmark, domain),
            )

    changed_seed = replace(config, run=replace(config.run, seed=123))
    Experiment(changed_seed).run()
    domain = expected_domains[0]
    assert not np.array_equal(
        _collected_inputs(benchmarks[-1], domain),
        _collected_inputs(first_benchmark, domain),
    )


def test_identical_domains_use_distinct_streams(
    config: ExperimentConfig, execution
) -> None:
    paired = replace(
        config,
        function=replace(
            config.function,
            domains={
                "left": config.function.domains["core"],
                "right": config.function.domains["core"],
            },
        ),
    )
    _, benchmarks = execution
    Experiment(paired).run()

    assert not np.array_equal(
        _collected_inputs(benchmarks[0], "left"),
        _collected_inputs(benchmarks[0], "right"),
    )


def _collected_inputs(benchmark, domain: str) -> np.ndarray:
    return np.concatenate(
        [
            batch.inputs["x"]
            for batch in benchmark.sampled_batches
            if batch.domain == domain
        ]
    )


def test_inputs_are_reproducible_across_processes(tmp_path: Path) -> None:
    script = """
from hydra import compose, initialize_config_module
from gpu_libm_bench.configs import register_config_schema, validate_experiment_config
from gpu_libm_bench.experiment import Experiment

register_config_schema()
with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
    config = compose(config_name="experiment_config", overrides=[
        "function=expf", "metric=latency", "backend=cuda", "run.libraries=[llvm-libm]",
    ])

generator = next(
    iter(Experiment(validate_experiment_config(config))._input_generators.values())
)
batch = generator.batch(32)
print(batch.inputs["x"].tobytes().hex())
"""
    outputs = []
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        outputs.append(result.stdout)

    assert outputs[0] == outputs[1]


def test_input_sampling_does_not_consume_ordering_stream(
    config: ExperimentConfig,
    execution,
) -> None:
    expected_ordering = Experiment(config).ordering_rng.random(16)
    experiment = Experiment(config)

    experiment.run()

    np.testing.assert_array_equal(experiment.ordering_rng.random(16), expected_ordering)


# Experiment execution


def test_run_builds_a_missing_backend(config: ExperimentConfig, execution) -> None:
    experiment_module.get_backend_module.side_effect = BackendModuleNotFoundError(
        "extension is missing"
    )

    Experiment(config).run()

    experiment_module.build_backend.assert_called_once_with(
        "cuda",
        backend_sdk=experiment_module.resolve_backend_sdk.return_value,
    )


@pytest.mark.parametrize(
    "operation",
    ["build_kernels", "calibrate_workload"],
)
def test_run_propagates_failures_and_closes_the_context(
    config: ExperimentConfig, execution, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    context, _ = execution
    error = RuntimeError(f"{operation} failed")
    if operation == "calibrate_workload":
        benchmark = Mock()
        benchmark.calibrate_workload.side_effect = error
        monkeypatch.setattr(_latency, "LatencyBenchmark", Mock(return_value=benchmark))
    else:
        monkeypatch.setattr(experiment_module, operation, Mock(side_effect=error))

    with pytest.raises(RuntimeError) as caught:
        Experiment(config).run()

    assert caught.value is error
    context.__exit__.assert_called_once()


@pytest.mark.parametrize(
    ("return_type", "expected_name", "expected_dtype"),
    [
        ("_Float16", "idf16", "float16"),
        ("float", "idf", "float32"),
        ("double", "id", "float64"),
    ],
)
def test_latency_control_matches_return_type(
    return_type: str, expected_name: str, expected_dtype: str
) -> None:
    name, spec = _latency._get_identity_control(return_type)
    assert name == expected_name
    input_arg = next(arg for arg in spec.arguments if arg.name == "x")
    assert input_arg.dtype == expected_dtype
    assert input_arg.is_pointer


def test_latency_control_rejects_unsupported_return_type() -> None:
    with pytest.raises(ValueError, match="_Float16, float, or double"):
        _latency._get_identity_control("int")


def test_run_latency_reuses_instrumental_calibration(
    config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(config.metric, LatencyConfig)
    metric = replace(
        config.metric,
        chain=replace(config.metric.chain, unroll_factors=[2, 8]),
    )
    target = CompilationTarget("cuda", config.backend.target_triple, "sm_120")
    images = (
        DeviceImage(Path("/first.cubin"), target, "first", ("expf",), None),
        DeviceImage(Path("/second.cubin"), target, "second", ("expf",), None),
    )
    build_infos = [Mock(spec=DeviceImageBuildInfo, image=image) for image in images]
    control_u16, control_u64 = Mock(), Mock()
    first_kernels = {2: Mock(), 8: Mock()}
    second_kernels = {2: Mock(), 8: Mock()}
    first_module, second_module = Mock(), Mock()
    first_module.get_kernel.side_effect = [
        control_u16,
        control_u64,
        *first_kernels.values(),
    ]
    second_module.get_kernel.side_effect = list(second_kernels.values())
    context = Mock()
    context.load_module.side_effect = [first_module, second_module]

    estimate = latency.DependencyCostEstimate(
        (8192, 32768, 131072), 32.0, failure_reason="clock unavailable"
    )
    estimate_cost = Mock(return_value=estimate)
    build_benchmark = Mock(side_effect=[Mock(), Mock()])
    monkeypatch.setattr(_latency, "estimate_dependency_cost", estimate_cost)
    monkeypatch.setattr(_latency, "LatencyBenchmark", build_benchmark)

    results = _latency.run(
        context,
        config.function,
        build_infos,
        {},
        metric,
        ordering_rng=np.random.default_rng(0),
    )

    assert [result.image_build_info for result in results] == build_infos
    assert context.load_module.call_args_list == [call(image) for image in images]
    _, identity_spec = _latency._get_identity_control("float")
    function_spec = KernelSpec.from_config(config.function, kind=KernelKind.LATENCY)
    assert first_module.get_kernel.call_args_list == [
        call("idfLatency16", spec=identity_spec),
        call("idfLatency64", spec=identity_spec),
        call("expfLatency2", spec=function_spec),
        call("expfLatency8", spec=function_spec),
    ]
    assert second_module.get_kernel.call_args_list == [
        call("expfLatency2", spec=function_spec),
        call("expfLatency8", spec=function_spec),
    ]
    estimate_cost.assert_called_once_with(
        context,
        control_unroll16=control_u16,
        control_unroll64=control_u64,
        warmup_launches=metric.warmup.initial_launches,
        throttle_config=metric.throttle,
    )
    assert all(result.dependency_cost is estimate for result in results)
    assert build_benchmark.call_args_list == [
        call(context, first_kernels, dependency_cost=estimate, config=metric),
        call(context, second_kernels, dependency_cost=estimate, config=metric),
    ]


def test_run_latency_with_no_images_does_not_load_modules(
    config: ExperimentConfig,
) -> None:
    assert isinstance(config.metric, LatencyConfig)
    context = Mock()

    assert (
        _latency.run(
            context,
            config.function,
            (),
            {},
            config.metric,
            ordering_rng=np.random.default_rng(0),
        )
        == ()
    )
    context.load_module.assert_not_called()


def test_run_latency_rejects_invalid_chain_limits_before_loading_modules(
    experiment_result: ExperimentResult,
) -> None:
    config = experiment_result.config
    assert isinstance(config.metric, LatencyConfig)
    metric = replace(
        config.metric,
        chain=replace(config.metric.chain, max_length=2**31),
        stationarity_check=replace(config.metric.stationarity_check, enabled=True),
    )
    context = Mock()
    with pytest.raises(
        ValueError, match=r"max_length is 2147483648.*at most 2147483647"
    ):
        _latency.run(
            context,
            config.function,
            (experiment_result.results[0].image_build_info,),
            {},
            metric,
            ordering_rng=np.random.default_rng(0),
        )
    context.load_module.assert_not_called()


@pytest.mark.parametrize("min_clock_ratio", [0.0, 0.75])
def test_run_latency_handles_persistent_unavailable_clock(
    experiment_result: ExperimentResult,
    min_clock_ratio: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = experiment_result.config
    assert isinstance(config.metric, LatencyConfig)
    metric = replace(
        config.metric,
        case_timeout_s=3.0,
        batch=replace(config.metric.batch, min_size=2, max_size=2),
        chain=replace(
            config.metric.chain,
            unroll_factors=[4],
            max_length=config.metric.chain.min_length,
            discount_dependency_cost=min_clock_ratio > 0.0,
        ),
        collection=replace(
            config.metric.collection, min_observations=2, max_observations=2
        ),
        stationarity_check=replace(config.metric.stationarity_check, enabled=False),
        warmup=replace(config.metric.warmup, initial_launches=0),
        throttle=replace(
            config.metric.throttle, min_clock_ratio=min_clock_ratio, initial_delay_s=0.0
        ),
    )
    generator = inputs.RandomGenerator(
        {"x": Uniform(low=-10.0, high=10.0, dtype=np.float32)},
        domain="core",
        rng=np.random.default_rng(42),
    )
    now = 0.0
    workload_inputs = []

    def launch_and_profile(
        kernel, _passes, length, size, _mask, elapsed, _output, source, **_kwargs
    ) -> KernelProfile:
        nonlocal now
        now += 1.0
        if kernel.symbol == "expfLatency4":
            workload_inputs.append(source[:size].copy())
        elapsed[:size] = 10 * length
        return KernelProfile(clock_frequency_hz=None)

    for module in (latency._dependency_cost, latency._runner, _latency):
        monkeypatch.setattr(module, "monotonic", lambda: now)

    module = Mock()
    module.get_kernel.side_effect = lambda symbol, *, spec: DeviceKernel(
        Mock(), spec, symbol=symbol
    )
    context = Mock(device_info=experiment_result.device_info)
    context.load_module.return_value = module
    context.create_buffer.side_effect = np.zeros
    context.copy_to_device.side_effect = np.copyto
    context.copy_to_host.side_effect = np.copyto
    context.launch_and_profile.side_effect = launch_and_profile
    image = experiment_result.results[0].image_build_info

    def run() -> tuple[LatencyResults, ...]:
        return _latency.run(
            context,
            config.function,
            (image,),
            {"core": generator},
            metric,
            ordering_rng=np.random.default_rng(0),
        )

    if min_clock_ratio > 0.0:
        with pytest.raises(
            TimeoutError,
            match=(
                r"expf \(llvm-libm\): latency collection for domain 'core' "
                r"exceeded the 3 s case budget \(metric\.case_timeout_s\).*"
                r"discarded 3 launches because the GPU clock was unavailable"
            ),
        ) as caught:
            run()
        assert str(caught.value).count("domain 'core'") == 1
        assert isinstance(caught.value.__cause__, TimeoutError)
        assert len(workload_inputs) == 3
        for batch in workload_inputs[1:]:
            np.testing.assert_array_equal(batch, workload_inputs[0])
    else:
        (library,) = run()
        dependency_cost = library.dependency_cost
        assert dependency_cost is not None
        assert dependency_cost.cycles_per_call is None
        assert dependency_cost.failure_reason is not None
        assert "GPU clock was unavailable" in dependency_cost.failure_reason
        assert library["core"].mean == pytest.approx(10.0)
        assert len(workload_inputs) == 1


def test_run_latency_rejects_duplicate_libraries_before_loading_modules(
    experiment_result: ExperimentResult,
) -> None:
    config = experiment_result.config
    assert isinstance(config.metric, LatencyConfig)
    context = Mock()
    info = experiment_result.results[0].image_build_info

    with pytest.raises(ValueError, match="duplicate latency library: 'llvm-libm'"):
        _latency.run(
            context,
            config.function,
            (info, info),
            {},
            config.metric,
            ordering_rng=np.random.default_rng(0),
        )
    context.load_module.assert_not_called()


def _two_library_config(config: ExperimentConfig) -> ExperimentConfig:
    config = replace(
        config,
        libraries={
            **config.libraries,
            "other": replace(config.libraries["llvm-libm"], name="other"),
        },
        run=replace(config.run, libraries=["other", "llvm-libm"]),
    )
    experiment_module._libraries.select_libraries.return_value = (
        ResolvedLibrary("other", Path("/other.bc")),
        ResolvedLibrary("llvm-libm", Path("/libm.bc")),
    )
    return config


@pytest.mark.parametrize("fixed_workload", [False, True])
def test_run_measures_each_library_with_the_same_domain_inputs(
    config: ExperimentConfig, execution, tmp_path: Path, fixed_workload: bool
) -> None:
    context, benchmarks = execution
    config = _two_library_config(config)
    assert isinstance(config.metric, LatencyConfig)
    if fixed_workload:
        config = replace(
            config,
            metric=replace(
                config.metric,
                batch=replace(config.metric.batch, min_size=64, max_size=64),
                chain=replace(config.metric.chain, unroll_factors=[4], max_length=64),
            ),
        )
    experiment = Experiment(config)
    result = experiment.run()

    assert [
        call.kwargs["build_directory"]
        for call in experiment_module.build_kernels.call_args_list
    ] == [
        tmp_path / "build/kernels/cuda/sm_120" / library
        for library in ("support", "other", "llvm-libm")
    ]
    support = experiment_module.build_kernels.call_args_list[0].kwargs
    assert support["resolved_library"] == ResolvedLibrary("support")
    assert support["target"] == experiment_module.resolve_target.return_value

    assert [library.image_build_info.image.library for library in result.results] == [
        "other",
        "llvm-libm",
    ]

    first_benchmark, second_benchmark = benchmarks
    _latency.estimate_dependency_cost.assert_called_once()
    assert all(
        library.dependency_cost is _latency.estimate_dependency_cost.return_value
        for library in result.results
    )
    if not fixed_workload:
        assert (
            first_benchmark.sampled_batches[0].size
            != second_benchmark.sampled_batches[0].size
        )
    last_library = None
    for domain in config.function.domains:
        calibration_gen, collection_gen, stationarity_gen = (
            experiment._input_generators[domain].spawn(3)
        )
        expected_inputs = collection_gen.batch(128).inputs["x"]
        expected_tost = stationarity_gen.batch(16 * 8).inputs["x"]
        expected_warmup = calibration_gen.batch(1).inputs["x"]
        for library_result, benchmark in zip(result.results, benchmarks, strict=True):
            num_observations = library_result[domain].num_observations
            assert num_observations == 128
            np.testing.assert_array_equal(
                _collected_inputs(benchmark, domain)[:num_observations], expected_inputs
            )
            stationarity_batches = [
                batch.inputs["x"]
                for batch in benchmark.stationarity_batches
                if batch.domain == domain
            ]
            np.testing.assert_array_equal(
                np.concatenate(stationarity_batches[::3]), expected_tost
            )
            for warmup in benchmark.warmup.call_args_list:
                if warmup.args[0].domain == domain:
                    np.testing.assert_array_equal(
                        warmup.args[0].inputs["x"], expected_warmup
                    )

        events = [
            (phase, library)
            for phase, library, name in context.latency_events
            if name == domain
        ]
        calibrated, work = events[:2], events[2:]
        assert {phase for phase, _ in calibrated} == {"calibrate"}
        if not fixed_workload:
            last_library = calibrated[-1][1]
        previous_phase = None
        # Each warmup belongs to the first measured launch after a real switch.
        for phase, library in work:
            if phase == "warmup":
                assert previous_phase != "warmup"
                assert last_library is not None and last_library != library
            else:
                assert (previous_phase == "warmup") == (
                    last_library is not None and last_library != library
                )
                last_library = library
            previous_phase = phase
        collected = [library for phase, library in work if phase == "collect"]
        assert set(collected[:2]) == set(collected[2:4]) == {"other", "llvm-libm"}
        assert collected[4:] == ([] if fixed_workload else ["other", "other"])

    assert result.device_info == context.device_info
    assert result.config.backend.architecture == "sm_120"
    assert config.backend.architecture is None

    experiment_module.build_backend.assert_not_called()
    context.__exit__.assert_called_once()
    events = tuple(context.latency_events)
    context.latency_events.clear()
    Experiment(config).run()
    assert tuple(context.latency_events) == events


@pytest.mark.parametrize("slow_turn_s", [4.0, 5.0])
def test_latency_timeout_counts_only_each_librarys_turns(
    config: ExperimentConfig,
    execution,
    monkeypatch: pytest.MonkeyPatch,
    slow_turn_s: float,
) -> None:
    context, _ = execution
    config = _two_library_config(config)
    assert isinstance(config.metric, LatencyConfig)
    config = replace(
        config,
        run=replace(config.run, domains=["core"]),
        metric=replace(
            config.metric,
            case_timeout_s=10.0,
            stationarity_check=replace(config.metric.stationarity_check, enabled=False),
            warmup=replace(config.metric.warmup, between_kernel_launches=0),
        ),
    )
    durations = {
        ("calibrate", "other"): 1.0,
        ("calibrate", "llvm-libm"): 1.0,
        ("collect", "other"): 1.0,
        ("collect", "llvm-libm"): slow_turn_s,
    }
    monkeypatch.setattr(
        _latency,
        "monotonic",
        lambda: sum(
            durations[phase, library] for phase, library, _ in context.latency_events
        ),
    )

    experiment = Experiment(config)
    if slow_turn_s == 4.0:
        assert [
            result["core"].num_observations for result in experiment.run().results
        ] == [128, 128]
        assert _latency.monotonic() > config.metric.case_timeout_s
    else:
        with pytest.raises(
            TimeoutError,
            match=r"expf \(llvm-libm\): latency collection for domain 'core' "
            r"exceeded the 10 s case budget",
        ):
            experiment.run()
        # The second and final collection turn for this library exceeded its balance.
        assert context.latency_events.count(("collect", "llvm-libm", "core")) == 2
        context.__exit__.assert_called_once()


@pytest.mark.parametrize("first_library_switches", [False, True])
def test_latency_fixed_workload_tracks_switches_between_domains(
    config: ExperimentConfig, execution, first_library_switches: bool
) -> None:
    context, _ = execution
    config = _two_library_config(config)
    assert isinstance(config.metric, LatencyConfig)
    config = replace(
        config,
        run=replace(config.run, domains=["core", "finite"]),
        metric=replace(
            config.metric,
            batch=replace(config.metric.batch, min_size=128, max_size=128),
            chain=replace(config.metric.chain, unroll_factors=[1], max_length=64),
            stationarity_check=replace(config.metric.stationarity_check, enabled=False),
        ),
    )
    order = ["other", "llvm-libm"]
    second_domain_order = order if first_library_switches else order[::-1]
    experiment = Experiment(config)
    experiment.ordering_rng = Mock()
    experiment.ordering_rng.permutation.side_effect = [
        np.array(libraries) for libraries in (order, order, order, second_domain_order)
    ]

    experiment.run()

    def work(domain):
        return [
            (phase, library)
            for phase, library, name in context.latency_events
            if name == domain and phase != "calibrate"
        ]

    assert work("core") == [
        ("collect", "other"),
        ("warmup", "llvm-libm"),
        ("collect", "llvm-libm"),
    ]
    first, second = second_domain_order
    expected = [("collect", first), ("warmup", second), ("collect", second)]
    if first_library_switches:
        expected.insert(0, ("warmup", first))
    assert work("finite") == expected


@pytest.mark.parametrize("warmup_s", [0.0, 3.0])
def test_latency_warmup_and_collection_share_turn_budget(
    config: ExperimentConfig,
    execution,
    monkeypatch: pytest.MonkeyPatch,
    warmup_s: float,
) -> None:
    context, benchmarks = execution
    config = _two_library_config(config)
    assert isinstance(config.metric, LatencyConfig)
    config = replace(
        config,
        run=replace(config.run, domains=["core"]),
        metric=replace(
            config.metric,
            case_timeout_s=10.0,
            batch=replace(config.metric.batch, min_size=128, max_size=128),
            chain=replace(config.metric.chain, unroll_factors=[1], max_length=64),
            stationarity_check=replace(config.metric.stationarity_check, enabled=False),
        ),
    )
    durations = {"calibrate": 0.0, "collect": 8.0, "warmup": warmup_s}
    monkeypatch.setattr(
        _latency,
        "monotonic",
        lambda: sum(durations[phase] for phase, _, _ in context.latency_events),
    )
    experiment = Experiment(config)
    experiment.ordering_rng = Mock()
    experiment.ordering_rng.permutation.return_value = np.array(["other", "llvm-libm"])

    if warmup_s > 0.0:
        with pytest.raises(
            TimeoutError, match=r"expf \(llvm-libm\): latency collection"
        ):
            experiment.run()
    else:
        assert [
            result["core"].num_observations for result in experiment.run().results
        ] == [128, 128]

    _, warmed = benchmarks
    warmed.warmup.assert_called_once()
    assert warmed.measurement_deadlines == [warmed.warmup.call_args.kwargs["deadline"]]


@pytest.mark.parametrize(
    ("outcome", "gain_threshold", "expected_evidence"),
    [
        ("decline", 0.05, "Relevant gains ruled out in tested contrasts"),
        ("gain", 0.05, "Relevant gain detected: larger batch"),
        ("gain", 0.25, "Relevant gains ruled out in tested contrasts"),
        ("custom", 0.05, "Relevant gain not ruled out: larger batch"),
        ("partial", 0.05, "Relevant gains ruled out in tested contrasts"),
        ("timeout", 0.05, "Incomplete larger batch contrast collection"),
        ("max_unroll", 0.05, "No viable parallelism contrast"),
        ("invalid_threshold", -0.01, None),
    ],
)
def test_throughput_selects_a_complete_search_winner_and_confirms_its_rate(
    execution,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    gain_threshold: float,
    expected_evidence: str | None,
) -> None:
    custom_confirmation = outcome == "custom"
    confirmation_overrides = (
        [
            "metric.confirmation.repetitions=3",
            "metric.confirmation.confidence_level=0.9",
            "metric.confirmation.batch_volume_growth_ratio=0.25",
            "metric.confirmation.max_waves_per_grid=1",
        ]
        if custom_confirmation
        else []
    )
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        composed = compose(
            config_name="experiment_config",
            overrides=[
                "function=expf",
                "metric=throughput",
                "backend=cuda",
                "run.domains=[core]",
                "metric.sample.size=2",
                "metric.pass_count=1",
                "metric.search.max_candidates=4",
                "metric.search.batch_volume_to_l2_ratios=[0.75,3.0]",
                "metric.search.warps_per_block=[8]",
                "metric.search.waves_per_grid=[1,3]",
                f"metric.confirmation.relative_gain_threshold={gain_threshold}",
                *confirmation_overrides,
            ],
        )
    config = validate_experiment_config(composed)
    assert isinstance(config.metric, ThroughputConfig)
    context, _ = execution
    context.device_info = replace(
        context.device_info,
        multiprocessor_count=2,
        total_memory_bytes=1 << 30,
        l2_cache_size_bytes=48 << 10,
        launch_limits=(
            replace(context.device_info.launch_limits, max_grid_dim=(2, 1, 1))
            if outcome == "max_unroll"
            else context.device_info.launch_limits
        ),
    )
    context.load_module.side_effect = None
    kernel = context.load_module.return_value.get_kernel.return_value
    kernel.info = KernelInfo(256, 16, 0, 0)
    kernel.spec = KernelSpec.from_config(config.function, kind=KernelKind.THROUGHPUT)
    kernel.max_active_blocks_per_multiprocessor.return_value = 1
    monkeypatch.setattr(
        experiment_module._libraries,
        "select_libraries",
        Mock(
            side_effect=lambda configuration, **_: tuple(
                ResolvedLibrary(library, Path("/libm.bc"))
                for library in configuration.run.libraries or configuration.libraries
            )
        ),
    )
    measured_inputs = {library: [] for library in config.libraries}
    winning_unroll_factor = 8 if outcome == "max_unroll" else 2
    reference_batch_size = 9 << 10

    def benchmark(
        context, kernel, launch, *, sample_size, pass_count, warmup_runs, **kwargs
    ):
        def measure(domain, batches):
            observed = measured_inputs[launch.request.library]
            search = len(observed) < config.metric.search.max_candidates
            rate = (
                100.0 if launch.request.unroll_factor == winning_unroll_factor else 50.0
            )
            timed_out = (
                search and outcome == "partial" and launch.request.unroll_factor == 4
            )
            if timed_out:
                rate = 200.0
            if not search:
                timed_out = (
                    outcome == "timeout" and launch.batch_size > reference_batch_size
                )
                rate = 101.0
                if launch.batch_size > reference_batch_size:
                    if outcome == "decline":
                        rate = 75.0
                    elif outcome == "gain":
                        rate = 120.0
                    elif custom_confirmation:
                        repetition = sum(
                            size == launch.batch_size for size, _ in observed
                        )
                        rate = (90.0, 112.0)[repetition % 2]
            observed.append(
                (launch.batch_size, tuple(batch.inputs["x"] for batch in batches))
            )
            return throughput.ThroughputMeasurement(
                domain=domain,
                attempts=tuple(
                    throughput.ThroughputAttempt(
                        index, launch.batch_size / rate / 1e6, None, None
                    )
                    for index in range(1 if timed_out else sample_size)
                ),
                device_info=context.device_info,
                pass_count=pass_count,
                launch=launch,
                sample_size=sample_size,
                warmup_runs=warmup_runs,
                min_clock_frequency_hz=0,
                timed_out=timed_out,
            )

        return Mock(measure=measure)

    monkeypatch.setattr(_throughput._experiment, "ThroughputBenchmark", benchmark)

    if expected_evidence is None:
        with pytest.raises(
            ValueError, match=r"metric\.confirmation\.relative_gain_threshold must"
        ):
            Experiment(config).run()
        return

    experiment = Experiment(config).run()

    libraries = experiment.results_for(ThroughputResults)
    first_library, second_library = measured_inputs.values()
    for (size, inputs_a), (other_size, inputs_b) in zip(
        first_library, second_library, strict=True
    ):
        assert size == other_size
        np.testing.assert_array_equal(inputs_a, inputs_b)
    for _, batches in first_library[1:4]:
        np.testing.assert_array_equal(batches, first_library[0][1])
    for library in libraries:
        result = library["core"]
        assert result.search_winner is not None
        assert (
            result.search_winner.measurement.launch.request.unroll_factor
            == winning_unroll_factor
        )
        confirmation = result.confirmation
        assert confirmation is not None
        repetitions = 3 if custom_confirmation else 5
        assert len(confirmation.reference_measurements) == repetitions
        assert result.reported_result is not None
        assert (
            result.reported_result.measurement.launch
            == result.search_winner.measurement.launch
        )
        assert result.reported_result.aggregate == pytest.approx(101.0)
        assert result.reported_result.measurement.num_observations == 2 * repetitions
        if custom_confirmation:
            batch_contrast, grid_contrast, *_ = confirmation.contrasts
            assert batch_contrast.launch is not None
            assert batch_contrast.launch.batch_size == reference_batch_size * 5 // 4
            assert grid_contrast.launch is None

            log_ratios = [
                log((90, 112)[index % 2] / 101) for index in range(repetitions)
            ]
            bounds = batch_contrast.ratio_bounds
            assert bounds is not None
            half_width = 1.885618083 * stdev(log_ratios) / sqrt(repetitions)
            assert bounds.lower == pytest.approx(exp(mean(log_ratios) - half_width))
            assert bounds.upper == pytest.approx(exp(mean(log_ratios) + half_width))

    console = Console(width=132)
    with console.capture() as captured:
        print_result(experiment, show_details=True, console=console)
    output = captured.get()
    assert f"Local stability: {expected_evidence}" in output
    if custom_confirmation:
        assert "one-sided 90% bounds" in output
        assert "Passes: 1" in output
        assert "Warmup runs: 10" in output
        assert (
            "Launches: 2 accepted launches per repetition (sample.size) "
            "× 3 repetitions (confirmation.repetitions)." in output
        )

        with console.capture() as captured:
            print_result(experiment, show_details=False, console=console)

        output = captured.get()
        assert "Aggregate" in output
        assert "Accepted launches" in output
        assert "2 × 3" in output
        assert "Candidates" in output
        assert "Local stability" not in output

    if outcome == "decline":
        confirmation_inputs = first_library[4][1]
        assert not np.array_equal(confirmation_inputs, first_library[0][1])
        assert not np.array_equal(confirmation_inputs, first_library[8][1])
        np.testing.assert_array_equal(confirmation_inputs, first_library[6][1])
        library_name = next(iter(config.libraries))
        measured_inputs[library_name] = []
        isolated = replace(config, run=replace(config.run, libraries=[library_name]))
        Experiment(isolated).run()
        for (_, joint), (_, solo) in zip(
            first_library, measured_inputs[library_name], strict=True
        ):
            np.testing.assert_array_equal(joint, solo)
