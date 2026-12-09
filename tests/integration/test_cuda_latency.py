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

"""Integration tests for dependent-call latency measurements."""

import os
from collections.abc import Iterator
from dataclasses import replace
from itertools import repeat
from pathlib import Path
from statistics import median
from time import monotonic
from unittest.mock import Mock

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from gpu_libm_bench import inputs
from gpu_libm_bench.benchmarks.latency import (
    LatencyBenchmark,
    analyze,
    estimate_dependency_cost,
)
from gpu_libm_bench.compiler.images import DeviceImage, resolve_device_image
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.configs import (
    ArgumentConfig,
    ExperimentConfig,
    FunctionConfig,
    LatencyConfig,
    SignatureConfig,
    register_config_schema,
    validate_experiment_config,
)
from gpu_libm_bench.gpu import (
    DeviceModule,
    DeviceStream,
    LaunchConfig,
    get_device,
    get_device_info,
)
from gpu_libm_bench.kernels import KernelArgument, KernelKind, KernelRequest, KernelSpec
from gpu_libm_bench.types import Scalar

pytestmark = [pytest.mark.cuda, pytest.mark.execution]


@pytest.fixture
def stream() -> Iterator[DeviceStream]:
    with get_device().create_stream() as value:
        yield value


@pytest.fixture(scope="module")
def experiment_config() -> ExperimentConfig:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        config = compose(
            config_name="experiment_config",
            overrides=[
                "function=expf",
                "metric=latency",
                "backend=cuda",
                "run.libraries=[llvm-libm]",
            ],
        )

    return validate_experiment_config(config)


@pytest.fixture(scope="module")
def function(experiment_config: ExperimentConfig) -> FunctionConfig:
    return experiment_config.function


@pytest.fixture
def module(stream: DeviceStream) -> DeviceModule:
    device = stream.get_device()
    target = CompilationTarget("cuda", "nvptx64-nvidia-cuda", device.get_architecture())

    configured = os.environ.get("GPU_LIBM_BENCH_DEVICE_IMAGE")
    image = resolve_device_image(
        "llvm-libm",
        target=target,
        image_path=Path(configured) if configured is not None else None,
    )

    return device.load_module(image)


@pytest.fixture
def latency_module(stream: DeviceStream, cuda_probe_directory) -> DeviceModule:
    device = stream.get_device()
    target = CompilationTarget("cuda", "nvptx64-nvidia-cuda", device.get_architecture())

    configured = os.environ.get("GPU_LIBM_BENCH_LATENCY_IMAGE")
    if configured is not None:
        path = Path(configured)
    else:
        path = cuda_probe_directory(target) / "latency.cubin"

    return device.load_module(DeviceImage(path, target, "tests", (), None))


@pytest.fixture(scope="module")
def identity_spec() -> KernelSpec:
    identity = FunctionConfig(
        "idf", SignatureConfig("float", [ArgumentConfig("x", "float", "input")]), {}
    )
    return KernelSpec.from_config(identity, kind=KernelKind.LATENCY)


def test_estimate_dependency_cost_from_identity_controls(
    stream: DeviceStream, module: DeviceModule, identity_spec: KernelSpec
) -> None:
    device_info = get_device_info(stream.get_device())
    estimate = estimate_dependency_cost(
        stream=stream,
        device_info=device_info,
        control_unroll16=module.get_kernel("idfLatency16", spec=identity_spec),
        control_unroll64=module.get_kernel("idfLatency64", spec=identity_spec),
    )

    assert estimate.cycles_per_call is not None, estimate.failure_reason
    assert estimate.cycles_per_call > 0.0


def test_production_latency_ticks_do_not_accumulate_across_passes(
    stream: DeviceStream, module: DeviceModule, identity_spec: KernelSpec
) -> None:
    kernel = module.get_kernel("idfLatency16", spec=identity_spec)
    device = stream.get_device()
    x = device.create_buffer(1, dtype=np.float32)
    mask = device.create_buffer(1, dtype=np.uint32)
    elapsed = device.create_buffer(1, dtype=np.uint64)
    output = device.create_buffer(1, dtype=np.uint32)
    host_ticks = np.empty(1, dtype=np.uint64)
    zero_ticks = np.zeros(1, dtype=np.uint64)
    launch = LaunchConfig(grid_dim=(1, 1, 1), block_dim=(1, 1, 1))

    stream.copy_to_device(destination=x, source=np.array([1.25], dtype=np.float32))
    stream.copy_to_device(destination=mask, source=np.zeros(1, dtype=np.uint32))

    def measure_ticks(num_passes: int) -> int:
        stream.copy_to_device(destination=elapsed, source=zero_ticks)
        stream.launch(
            kernel,
            np.uint32(num_passes),
            np.uint32(32768),
            np.uint64(1),
            mask,
            elapsed,
            output,
            x,
            config=launch,
        )
        stream.copy_from_device(destination=host_ticks, source=elapsed)
        return int(host_ticks[0])

    for _ in range(2):
        measure_ticks(1)
        measure_ticks(8)

    samples: dict[int, list[int]] = {1: [], 8: []}
    for pair in range(7):
        for num_passes in (1, 8) if pair % 2 == 0 else (8, 1):
            ticks = measure_ticks(num_passes)
            assert ticks > 0, f"expected positive ticks with {num_passes} passes"
            samples[num_passes].append(ticks)

    one_pass = median(samples[1])
    eight_passes = median(samples[8])
    # The margin allows timing noise while detecting a sum of all eight passes.
    assert eight_passes < 4 * one_pass, (
        f"median ticks with 8 passes: {eight_passes}; with 1 pass: {one_pass}"
    )


@pytest.mark.parametrize("chain_length", [64, 512])
def test_latency_benchmark_preserves_evaluation_results(
    stream: DeviceStream,
    module: DeviceModule,
    experiment_config: ExperimentConfig,
    chain_length: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    function = experiment_config.function
    source = np.array([-110, -80, -1, 0, 1, 80, 100], dtype=np.float32)
    expected = np.empty_like(source)

    device = stream.get_device()
    reference_input = device.create_buffer(source.size, dtype=np.float32)
    reference_output = device.create_buffer(source.size, dtype=np.float32)

    stream.copy_to_device(destination=reference_input, source=source)

    evaluation_kernel = module.get_kernel(
        KernelRequest("llvm-libm", function.name, KernelKind.EVALUATION).symbol,
        spec=KernelSpec.from_config(function, kind=KernelKind.EVALUATION),
    )
    stream.launch(
        evaluation_kernel,
        np.uint64(source.size),
        reference_output,
        reference_input,
        config=LaunchConfig(block_dim=(32, 1, 1)),
    )
    stream.copy_from_device(destination=expected, source=reference_output)

    metric = experiment_config.metric
    assert isinstance(metric, LatencyConfig)
    metric = replace(
        metric,
        batch=replace(metric.batch, min_size=source.size, max_size=source.size),
        chain=replace(
            metric.chain,
            unroll_factors=[1],
            min_length=chain_length,
            max_length=chain_length,
            discount_dependency_cost=False,
        ),
        collection=replace(
            metric.collection,
            min_observations=source.size,
            max_observations=source.size,
        ),
        throttle=replace(metric.throttle, min_clock_ratio=0.0),
    )
    kind = KernelKind.LATENCY
    kernel = module.get_kernel(
        KernelRequest("llvm-libm", function.name, kind, unroll_factor=1).symbol,
        spec=KernelSpec.from_config(function, kind=kind),
    )
    device_info = get_device_info(device)
    benchmark = LatencyBenchmark(
        {1: kernel}, stream=stream, device_info=device_info, config=metric
    )
    batch = inputs.InputBatch("core", {"x": source})
    generator = Mock(spec=inputs.InputGenerator, domain=batch.domain)
    generator.batches.side_effect = lambda size: repeat(
        inputs.InputBatch(batch.domain, {"x": np.resize(source, size)})
    )
    deadline = monotonic() + metric.case_timeout_s
    calibration = benchmark.calibrate_workload(
        batch,
        timer_quantum_ns=1e9 / device_info.timer_info.frequency_hz,
        deadline=deadline,
    )
    collector = benchmark.create_collector(calibration, generator)
    observed = np.empty(source.size, dtype=np.uint32)
    launch_and_profile = stream.launch_and_profile

    def record_result(kernel, *arguments, config, metrics):
        profile = launch_and_profile(kernel, *arguments, config=config, metrics=metrics)
        stream.copy_from_device(destination=observed, source=arguments[5])
        return profile

    with monkeypatch.context() as patch:
        patch.setattr(stream, "launch_and_profile", record_result)
        collector.measure_next_batch(deadline=deadline)

    np.testing.assert_array_equal(observed, expected.view(np.uint32))
    checker = benchmark.create_stationarity_checker(calibration, generator)
    while not checker.is_finished:
        checker.measure_next_round(deadline=deadline)
    result = analyze(collector.build_measurement(checker.result))
    assert result.num_observations == source.size
    assert result.mean > 0.0


@pytest.mark.parametrize("chain_length", [1, 7])
def test_all_calls_preserve_input_bits_across_passes(
    stream: DeviceStream,
    latency_module: DeviceModule,
    function: FunctionConfig,
    chain_length: int,
) -> None:
    num_passes = 2

    parameters = KernelSpec.from_config(function, kind=KernelKind.LATENCY).arguments
    spec = KernelSpec(
        parameters[:-1]
        + (
            KernelArgument("observed_inputs", "uint64", True),
            KernelArgument("num_observed_calls", "uint32", True),
        )
        + parameters[-1:]
    )
    kernel = latency_module.get_kernel("latencyProbe", spec=spec)

    device = stream.get_device()
    x = device.create_buffer(1, dtype=np.float32)
    mask = device.create_buffer(1, dtype=np.uint32)
    elapsed = device.create_buffer(1, dtype=np.uint64)
    output = device.create_buffer(1, dtype=np.uint32)

    num_expected_calls = chain_length * num_passes
    observed = device.create_buffer(num_expected_calls + 1, dtype=np.uint64)
    num_observed_calls_buffer = device.create_buffer(1, dtype=np.uint32)

    trace = np.empty(num_expected_calls + 1, dtype=np.uint64)
    num_observed_calls = np.empty(1, dtype=np.uint32)
    result = np.empty(1, dtype=np.uint32)

    stream.copy_to_device(destination=mask, source=np.zeros(1, dtype=np.uint32))

    # Include signed zeros, subnormals, infinities, and NaNs with payloads.
    for pattern in (
        0x00000000,
        0x80000000,
        0x00000001,
        0x80000001,
        0x7F800000,
        0xFF800000,
        0x7FC12345,
        0x7F812345,
    ):
        source = np.array([pattern], dtype=np.uint32).view(np.float32)
        stream.copy_to_device(destination=x, source=source)
        stream.copy_to_device(
            destination=observed,
            source=np.full(num_expected_calls + 1, 0xDEADBEEF, dtype=np.uint64),
        )

        stream.launch(
            kernel,
            np.uint32(num_passes),
            np.uint32(chain_length),
            np.uint64(1),
            mask,
            elapsed,
            output,
            observed,
            num_observed_calls_buffer,
            x,
            config=LaunchConfig(),
        )

        stream.copy_from_device(destination=trace, source=observed)
        stream.copy_from_device(
            destination=num_observed_calls, source=num_observed_calls_buffer
        )
        stream.copy_from_device(destination=result, source=output)

        assert num_observed_calls[0] == num_expected_calls
        assert (trace[:num_expected_calls] == pattern).all()
        assert trace[num_expected_calls] == 0xDEADBEEF
        assert result[0] == pattern


@pytest.mark.parametrize(
    ("symbol", "signature", "inputs"),
    [
        (
            "halfBinaryLatencyProbe",
            SignatureConfig(
                "_Float16",
                [
                    ArgumentConfig("x", "_Float16", "input"),
                    ArgumentConfig("y", "_Float16", "input"),
                ],
            ),
            (np.uint16(0x7E15).view(np.float16), np.float16(-0.0)),
        ),
        (
            "halfIntLatencyProbe",
            SignatureConfig(
                "_Float16",
                [
                    ArgumentConfig("x", "_Float16", "input"),
                    ArgumentConfig("exponent", "int", "input"),
                ],
            ),
            (np.uint16(0x0001).view(np.float16), np.int32(-0x1234567)),
        ),
        (
            "doubleIntLatencyProbe",
            SignatureConfig(
                "double",
                [
                    ArgumentConfig("x", "double", "input"),
                    ArgumentConfig("exponent", "int", "input"),
                ],
            ),
            (np.uint64(0x3FF0123456789ABC).view(np.float64), np.int32(-7)),
        ),
        (
            "doubleTernaryLatencyProbe",
            SignatureConfig(
                "double",
                [
                    ArgumentConfig("x", "double", "input"),
                    ArgumentConfig("y", "double", "input"),
                    ArgumentConfig("z", "double", "input"),
                ],
            ),
            (
                np.uint64(0x7FF8000012345678).view(np.float64),
                np.uint64(0x0000000089ABCDEF).view(np.float64),
                np.float64(-0.0),
            ),
        ),
    ],
)
def test_latency_preserves_all_arguments_for_scalar_signatures(
    stream: DeviceStream,
    latency_module: DeviceModule,
    symbol: str,
    signature: SignatureConfig,
    inputs: tuple[Scalar, ...],
) -> None:
    num_passes, chain_length = 2, 7
    num_expected_calls = chain_length * num_passes
    sources = tuple(np.array([value]) for value in inputs)
    storage_dtype = np.dtype(f"uint{sources[0].dtype.itemsize * 8}")

    buffers = tuple(
        stream.get_device().create_buffer(1, dtype=source.dtype) for source in sources
    )

    for buffer, source in zip(buffers, sources, strict=True):
        stream.copy_to_device(destination=buffer, source=source)

    mask = stream.get_device().create_buffer(1, dtype=storage_dtype)
    elapsed = stream.get_device().create_buffer(1, dtype=np.uint64)
    output = stream.get_device().create_buffer(1, dtype=storage_dtype)
    trace = np.full(num_expected_calls * len(inputs) + 1, 0xDEADBEEF, dtype=np.uint64)
    observed = stream.get_device().create_buffer(trace.size, dtype=trace.dtype)
    num_observed_calls_buffer = stream.get_device().create_buffer(1, dtype=np.uint32)

    stream.copy_to_device(destination=mask, source=np.zeros(1, dtype=storage_dtype))
    stream.copy_to_device(destination=observed, source=trace)

    parameters = KernelSpec.from_config(
        FunctionConfig(symbol, signature, domains={}), kind=KernelKind.LATENCY
    ).arguments
    spec = KernelSpec(
        parameters[: -len(inputs)]
        + (
            KernelArgument("observed_inputs", "uint64", True),
            KernelArgument("num_observed_calls", "uint32", True),
        )
        + parameters[-len(inputs) :]
    )
    kernel = latency_module.get_kernel(symbol, spec=spec)

    stream.launch(
        kernel,
        np.uint32(num_passes),
        np.uint32(chain_length),
        np.uint64(1),
        mask,
        elapsed,
        output,
        observed,
        num_observed_calls_buffer,
        *buffers,
        config=LaunchConfig(),
    )

    num_observed_calls = np.empty(1, dtype=np.uint32)
    result = np.empty(1, dtype=storage_dtype)

    stream.copy_from_device(destination=trace, source=observed)
    stream.copy_from_device(
        destination=num_observed_calls, source=num_observed_calls_buffer
    )
    stream.copy_from_device(destination=result, source=output)

    expected_inputs = np.array(
        [source.view(f"uint{source.dtype.itemsize * 8}")[0] for source in sources],
        dtype=np.uint64,
    )

    assert num_observed_calls[0] == num_expected_calls
    np.testing.assert_array_equal(
        trace[:-1], np.tile(expected_inputs, num_expected_calls)
    )
    assert trace[-1] == 0xDEADBEEF
    np.testing.assert_array_equal(result, sources[0].view(storage_dtype))


@pytest.mark.parametrize(
    ("mask", "state", "selected_word"),
    [
        pytest.param(0, 0x0000_0011_89AB_CDEF, None, id="zero-mask"),
        pytest.param(1, 0x0000_0000_0000_0002, None, id="unmasked-state-bits"),
        pytest.param(1, 0x0000_0000_89AB_CDEF, 0x89AB_CDEF, id="low-word"),
        pytest.param(1, 0x0000_0011_0000_0000, 0x0000_0011, id="high-word"),
        pytest.param(1, 0x0000_0011_89AB_CDEF, 0x89AB_CDFF, id="both-words"),
    ],
)
def test_each_input_depends_on_previous_result(
    stream: DeviceStream,
    latency_module: DeviceModule,
    mask: int,
    state: int,
    selected_word: int | None,
) -> None:
    spec = KernelSpec(
        (
            KernelArgument("mask", "uint64", False),
            KernelArgument("state", "uint64", False),
            KernelArgument("observed_inputs", "uint64", True),
            KernelArgument("x", "float64", False),
            KernelArgument("y", "float64", False),
            KernelArgument("exponent", "int32", False),
        )
    )
    kernel = latency_module.get_kernel("probeDependentInputs", spec=spec)
    x, y, exponent = np.float64(1.25), np.float64(-2.5), np.int32(-7)
    trace = np.zeros(3, dtype=np.uint64)
    observed = stream.get_device().create_buffer(trace.size, dtype=trace.dtype)
    stream.copy_to_device(destination=observed, source=trace)

    stream.launch(
        kernel,
        np.uint64(mask),
        np.uint64(state),
        observed,
        x,
        y,
        exponent,
        config=LaunchConfig(),
    )
    stream.copy_from_device(destination=trace, source=observed)

    if selected_word is None:
        expected = (x.view(np.uint64), y.view(np.uint64), exponent.view(np.uint32))
    else:
        selected_double = (selected_word << 32) | selected_word
        expected = (selected_double, selected_double, selected_word)

    np.testing.assert_array_equal(trace, np.array(expected, dtype=np.uint64))
