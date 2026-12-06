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

"""CUDA throughput kernel, measurement, and buffer lifetime integration tests."""

import os
import weakref
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from numpy.typing import NDArray

from gpu_libm_bench.benchmarks._throttle import ThrottlePolicy
from gpu_libm_bench.benchmarks.throughput import ThroughputCollector, analyze
from gpu_libm_bench.benchmarks.throughput._calibration import calibrate_workload
from gpu_libm_bench.benchmarks.throughput._planning import (
    ThroughputLaunchPlan,
    ThroughputSearchPlan,
)
from gpu_libm_bench.benchmarks.throughput._runner import KernelRunner
from gpu_libm_bench.compiler.images import DeviceImage, resolve_device_image
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.configs import (
    ExperimentConfig,
    ThroughputConfig,
    register_config_schema,
    validate_experiment_config,
)
from gpu_libm_bench.gpu import (
    Device,
    DeviceModule,
    LaunchConfig,
    get_device,
    get_device_info,
)
from gpu_libm_bench.inputs import InputGenerator
from gpu_libm_bench.kernels import KernelArgument, KernelKind, KernelSpec

pytestmark = [pytest.mark.cuda, pytest.mark.execution]


@pytest.fixture
def exp2f_config() -> ExperimentConfig:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        return validate_experiment_config(
            compose(
                config_name="experiment_config",
                overrides=[
                    "backend=cuda",
                    "function=exp2f",
                    "metric=throughput",
                    "metric.passes.min_passes=4",
                    "metric.passes.max_passes=4",
                    "metric.warmup.initial_launches=0",
                    "metric.search.screening_launches=1",
                    "metric.collection.min_observations=2",
                    "metric.collection.max_observations=2",
                ],
            )
        )


def _load_production_module(device: Device) -> DeviceModule:
    target = CompilationTarget("cuda", "nvptx64-nvidia-cuda", device.get_architecture())
    configured = os.environ.get("GPU_LIBM_BENCH_DEVICE_IMAGE")
    image = resolve_device_image(
        "llvm-libm", target=target, image_path=Path(configured) if configured else None
    )
    return device.load_module(image)


@pytest.mark.parametrize(
    ("symbol", "sources"),
    [
        pytest.param(
            "halfBinaryThroughputProbe",
            (
                np.array([0x3E00, 0x8001, 0x7C00], dtype=np.uint16).view(np.float16),
                np.array([0x8000, 0x0003, 0x7E35], dtype=np.uint16).view(np.float16),
            ),
            id="half-binary",
        ),
        pytest.param(
            "mixedThroughputProbe",
            (
                np.array([-0x123456789, 0x100000001, -0x300000007], dtype=np.int64),
                np.array([0xFFFFFFFF, 0x80000001, 17], dtype=np.uint32),
                np.array([-7, 3, -19], dtype=np.int32),
                np.array(
                    [0xBFF4000000000001, 0x0000000100000003, 0x7FF8123456789ABC],
                    dtype=np.uint64,
                ).view(np.float64),
            ),
            id="mixed-integer-and-double",
        ),
    ],
)
def test_throughput_preserves_all_arguments_for_scalar_signatures(
    symbol: str, sources: tuple[NDArray[np.generic], ...], cuda_probe_directory
) -> None:
    num_passes, batch_size = 2, 3
    source_bits = tuple(source.view(f"uint{source.itemsize * 8}") for source in sources)
    # Both probes return their last argument.
    return_bits = source_bits[-1]
    checksum = np.zeros(1, dtype=return_bits.dtype)
    trace = np.zeros(batch_size * num_passes * len(sources), dtype=np.uint64)
    num_observed_calls = np.zeros(1, dtype=np.uint64)

    spec = KernelSpec(
        (
            KernelArgument("num_passes", "uint32", False),
            KernelArgument("mask", "uint32", False),
            KernelArgument("batch_size", "uint64", False),
            KernelArgument("checksums", checksum.dtype.name, True),
            KernelArgument("observed_inputs", "uint64", True),
            KernelArgument("num_observed_calls", "uint64", True),
            *(
                KernelArgument(f"input_{index}", source.dtype.name, True)
                for index, source in enumerate(sources)
            ),
        )
    )

    device = get_device()
    with device.create_stream() as stream:
        target = CompilationTarget(
            "cuda",
            "nvptx64-nvidia-cuda",
            device.get_architecture(),
        )
        configured = os.environ.get("GPU_LIBM_BENCH_THROUGHPUT_IMAGE")
        if configured is not None:
            path = Path(configured)
        else:
            path = cuda_probe_directory(target) / "throughput.cubin"
        module = device.load_module(DeviceImage(path, target, "tests", (), None))
        kernel = module.get_kernel(symbol, spec=spec)

        outputs = (checksum, trace, num_observed_calls)
        arrays = outputs + sources
        buffers = tuple(
            device.create_buffer(array.size, dtype=array.dtype) for array in arrays
        )
        for buffer, array in zip(buffers, arrays, strict=True):
            stream.copy_to_device(destination=buffer, source=array)

        stream.launch(
            kernel,
            np.uint32(num_passes),
            np.uint32(0),
            np.uint64(batch_size),
            *buffers,
            config=LaunchConfig(),
        )
        for array, buffer in zip(outputs, buffers[: len(outputs)], strict=True):
            stream.copy_from_device(destination=array, source=buffer)

    # The first two inputs run together for both passes, then the tail runs twice.
    expected_inputs = np.column_stack(source_bits)[[0, 1, 0, 1, 2, 2]]
    assert num_observed_calls[0] == batch_size * num_passes
    np.testing.assert_array_equal(trace.reshape(expected_inputs.shape), expected_inputs)
    assert checksum[0] == np.bitwise_xor.reduce(return_bits + return_bits)


def test_production_throughput_checksums_cover_full_groups_and_scalar_tail(
    exp2f_config: ExperimentConfig,
) -> None:
    num_passes, unroll_factor = 4, 4
    spec = KernelSpec.from_config(exp2f_config.function, kind=KernelKind.THROUGHPUT)

    device = get_device()
    with device.create_stream() as stream:
        device_info = get_device_info(device)
        block_size = device_info.warp_size
        num_threads = 2 * block_size
        batch_size = num_threads * (unroll_factor + 1) + 3
        exponents = np.arange(batch_size) % 17 - 8
        values = exponents.astype(np.float32)
        kernel = _load_production_module(device).get_kernel(
            "exp2fThroughput4", spec=spec
        )
        inputs = device.create_buffer(batch_size, dtype=np.float32)
        checksums = device.create_buffer(num_threads, dtype=np.uint32)
        observed = np.empty(num_threads, dtype=np.uint32)

        stream.copy_to_device(destination=inputs, source=values)
        stream.launch(
            kernel,
            np.uint32(num_passes),
            np.uint32(0),
            np.uint64(batch_size),
            checksums,
            inputs,
            config=LaunchConfig(grid_dim=(2, 1, 1), block_dim=(block_size, 1, 1)),
        )
        stream.copy_from_device(destination=observed, source=checksums)

    output_bits = np.ldexp(np.ones(batch_size, dtype=np.float32), exponents).view(
        np.uint32
    )
    # Each thread adds the passes for an input and XORs the sums for its strided inputs.
    expected = np.zeros(num_threads, dtype=np.uint32)
    np.bitwise_xor.at(
        expected,
        np.arange(batch_size) % num_threads,
        output_bits * np.uint32(num_passes),
    )
    np.testing.assert_array_equal(observed, expected)


def test_throughput_search_and_confirmation_stay_within_runner_memory_budget(
    exp2f_config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = exp2f_config.metric
    assert isinstance(config, ThroughputConfig)
    spec = KernelSpec.from_config(exp2f_config.function, kind=KernelKind.THROUGHPUT)
    function = exp2f_config.function
    calibration_gen, sampling_gen, stationarity_gen = InputGenerator.from_config(
        function.domains["core"].generator,
        function.signature,
        domain="core",
        rng=np.random.default_rng(42),
    ).spawn(3)

    device = get_device()
    with device.create_stream() as stream:
        device_info = get_device_info(device)
        block_size = device_info.warp_size
        kernel = _load_production_module(device).get_kernel(
            "exp2fThroughput1", spec=spec
        )
        runner = KernelRunner(
            spec,
            stream=stream,
            device_info=device_info,
            throttle=ThrottlePolicy(min_clock_ratio=0.0),
        )
        smaller_grid = ThroughputLaunchPlan(
            unroll_factor=1,
            block_size=block_size,
            grid_size=1,
            num_groups_per_thread=16,
        )
        larger_grid = ThroughputLaunchPlan(
            unroll_factor=1, block_size=block_size, grid_size=3, num_groups_per_thread=4
        )
        input_bytes = smaller_grid.batch_size * runner.input_tuple_bytes
        checksum_bytes = smaller_grid.num_threads * runner.checksum_bytes_per_thread
        plan = ThroughputSearchPlan(
            candidates=(smaller_grid, larger_grid),
            probe_candidate=smaller_grid,
            input_tuple_bytes=runner.input_tuple_bytes,
            checksum_bytes_per_thread=runner.checksum_bytes_per_thread,
            memory_limit_bytes=2 * input_bytes + 2 * checksum_bytes,
        )
        assert 2 * input_bytes + 3 * checksum_bytes > plan.memory_limit_bytes

        live_bytes = 0
        peak_bytes = 0
        create_buffer = Device.create_buffer

        def release(size: int) -> None:
            nonlocal live_bytes
            live_bytes -= size

        def track_buffer(device, num_elements, *, dtype):
            nonlocal live_bytes, peak_bytes
            buffer = create_buffer(device, num_elements, dtype=dtype)
            live_bytes += buffer.num_bytes
            peak_bytes = max(peak_bytes, live_bytes)
            weakref.finalize(buffer, release, buffer.num_bytes)
            return buffer

        monkeypatch.setattr(Device, "create_buffer", track_buffer)
        measure_launch = runner.measure_launch

        def measure_search_launch(*args, **kwargs):
            _, clock_hz = measure_launch(*args, **kwargs)
            # Execute both grids and keep the winner independent of GPU timing.
            grid_size = kwargs["launch_config"].grid_dim[0]
            return (1.0 if grid_size == 1 else 2.0), clock_hz

        with monkeypatch.context() as search:
            search.setattr(runner, "measure_launch", measure_search_launch)
            calibration = calibrate_workload(
                runner,
                {1: kernel},
                search_plan=plan,
                input_generator=calibration_gen,
                deadline=monotonic() + 10,
                config=config,
            )

        assert calibration.launch_plan == smaller_grid
        assert peak_bytes == input_bytes + 3 * checksum_bytes < plan.memory_limit_bytes
        assert live_bytes == 0

        collector = ThroughputCollector(
            runner,
            kernel,
            calibration=calibration,
            input_generator=sampling_gen,
            stationarity_generator=stationarity_gen,
            memory_limit_bytes=plan.memory_limit_bytes,
            stationarity_check=config.stationarity_check,
            config=config.collection,
        )
        deadline = monotonic() + 10
        while not collector.is_finished:
            collector.measure_next_round(deadline=deadline)

        result = analyze(collector.build_measurement())
        assert result.num_observations == 2
        assert [
            contrast.name for contrast in result.measurement.stationarity.contrasts
        ] == ["2x_passes", "2x_groups", "2x_grid"]
        assert peak_bytes == plan.memory_limit_bytes
        assert live_bytes == plan.memory_limit_bytes
        runner.release_buffers()
        assert live_bytes == 0
