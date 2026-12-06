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

"""Integration tests for the CUDA execution API."""

import ctypes
import os
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from itertools import repeat
from math import prod
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from gpu_libm_bench.backends import Backend, get_backend_module, resolve_profiling_image
from gpu_libm_bench.compiler import paths
from gpu_libm_bench.compiler.images import DeviceImage, resolve_device_image
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.configs import (
    FunctionConfig,
    load_function_signature_config,
    register_config_schema,
    validate_experiment_config,
)
from gpu_libm_bench.gpu import (
    Device,
    DeviceAttribute,
    DeviceKernel,
    DeviceStream,
    KernelAttribute,
    KernelMetric,
    LaunchConfig,
    get_device,
    get_device_count,
)
from gpu_libm_bench.gpu import stream as stream_module
from gpu_libm_bench.kernels import KernelKind, KernelRequest, KernelSpec

pytestmark = [pytest.mark.cuda, pytest.mark.execution]


# ===----------------------------------------------------------------------=== #
# Fixtures
# ===----------------------------------------------------------------------=== #


@pytest.fixture
def stream() -> Iterator[DeviceStream]:
    with get_device().create_stream() as value:
        yield value


@pytest.fixture(scope="module")
def image() -> DeviceImage:
    target = CompilationTarget(
        "cuda", "nvptx64-nvidia-cuda", get_device().get_architecture()
    )
    configured = os.environ.get("GPU_LIBM_BENCH_DEVICE_IMAGE")

    return resolve_device_image(
        "llvm-libm",
        target=target,
        image_path=Path(configured) if configured is not None else None,
    )


@pytest.fixture(scope="module")
def spec() -> KernelSpec:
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

    return KernelSpec.from_config(
        validate_experiment_config(config).function, kind=KernelKind.EVALUATION
    )


def load_kernel(device: Device, image: DeviceImage, spec: KernelSpec) -> DeviceKernel:
    module = device.load_module(image)
    request = KernelRequest("llvm-libm", "expf", KernelKind.EVALUATION)
    return module.get_kernel(request.symbol, spec=spec)


# ===----------------------------------------------------------------------=== #
# Stream lifetime
# ===----------------------------------------------------------------------=== #


def test_kernel_and_buffer_can_be_reused_after_stream_release(
    image: DeviceImage, spec: KernelSpec
) -> None:
    source = np.array([-1, 0, 1], dtype=np.float32)
    destination = np.empty_like(source)
    device = get_device()
    kernel = load_kernel(device, image, spec)
    buffer = device.create_buffer(source.size, dtype=source.dtype)

    with device.create_stream() as original:
        assert not original.is_released()
        selected_device = original.get_device()
        original.copy_to_device(destination=buffer, source=source)

    assert original.is_released()
    original.release()
    assert original.get_device().get_id() == selected_device.get_id() == device.get_id()
    assert selected_device.get_attribute(DeviceAttribute.WARP_SIZE) == 32

    with pytest.raises(RuntimeError, match="released"):
        original.copy_to_device(destination=buffer, source=source)

    output = selected_device.create_buffer(destination.size, dtype=destination.dtype)
    with get_device().create_stream() as stream:
        stream.launch(
            kernel,
            np.uint64(source.size),
            output,
            buffer,
            config=LaunchConfig(block_dim=(32, 1, 1)),
        )
        stream.copy_from_device(destination=destination, source=output)

    np.testing.assert_allclose(destination, np.exp(source), rtol=4e-7)


def test_stream_rejects_resources_from_another_cuda_device(
    image: DeviceImage, spec: KernelSpec
) -> None:
    if get_device_count() < 2:
        pytest.skip("At least two NVIDIA devices must be visible.")

    device = get_device(0)
    other_device = get_device(1)
    kernel = load_kernel(device, image, spec)
    buffer = device.create_buffer(1, dtype=np.float32)
    foreign_buffer = other_device.create_buffer(1, dtype=np.float32)
    host_array = np.zeros(1, dtype=np.float32)

    with other_device.create_stream() as stream:
        with pytest.raises(ValueError, match="different CUDA device"):
            stream.copy_to_device(destination=buffer, source=host_array)
        with pytest.raises(ValueError, match="different CUDA device"):
            stream.copy_from_device(destination=host_array, source=buffer)
        with pytest.raises(ValueError, match="different CUDA device"):
            stream.launch(
                kernel,
                np.uint64(1),
                foreign_buffer,
                foreign_buffer,
                config=LaunchConfig(),
            )

    with device.create_stream() as stream:
        with pytest.raises(ValueError, match="different CUDA device"):
            stream.launch(
                kernel, np.uint64(1), buffer, foreign_buffer, config=LaunchConfig()
            )


def test_device_operations_restore_the_external_cuda_context(
    image: DeviceImage, spec: KernelSpec
) -> None:
    driver = ctypes.CDLL("libcuda.so.1")
    previous = ctypes.c_void_p()
    assert driver.cuCtxGetCurrent(ctypes.byref(previous)) == 0

    external = ctypes.c_void_p()
    assert driver.cuCtxCreate_v2(ctypes.byref(external), 0, 0) == 0

    try:
        source = np.zeros(1, dtype=np.float32)
        destination = np.empty_like(source)

        device = get_device()
        buffer = device.create_buffer(1, dtype=source.dtype)
        kernel = load_kernel(device, image, spec)

        with device.create_stream() as stream:
            stream.copy_to_device(destination=buffer, source=source)
            stream.launch_and_profile(
                kernel,
                np.uint64(1),
                buffer,
                buffer,
                config=LaunchConfig(),
                metrics=set(KernelMetric),
            )
            stream.copy_from_device(destination=destination, source=buffer)

            current = ctypes.c_void_p()
            assert driver.cuCtxGetCurrent(ctypes.byref(current)) == 0
            assert current.value == external.value

        assert driver.cuCtxGetCurrent(ctypes.byref(current)) == 0
        assert current.value == external.value

        assert kernel.get_attribute(KernelAttribute.MAX_THREADS_PER_BLOCK) > 0
        assert kernel.get_attribute(KernelAttribute.STATIC_SHARED_MEMORY_BYTES) >= 0
        assert kernel.get_attribute(KernelAttribute.REGISTERS_PER_THREAD) >= 0
        assert kernel.get_attribute(KernelAttribute.LOCAL_MEMORY_BYTES_PER_THREAD) >= 0
        assert driver.cuCtxGetCurrent(ctypes.byref(current)) == 0
        assert current.value == external.value

        assert kernel.get_max_active_blocks_per_multiprocessor(threads_per_block=1) > 0
        assert driver.cuCtxGetCurrent(ctypes.byref(current)) == 0
        assert current.value == external.value
    finally:
        assert driver.cuCtxDestroy_v2(external) == 0
        assert driver.cuCtxSetCurrent(previous) == 0


# ===----------------------------------------------------------------------=== #
# Memory transfers
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize("dtype", [np.float32, np.uint64])
def test_copy_preserves_values_and_destination_tail(
    stream: DeviceStream, dtype: type[np.float32] | type[np.uint64]
) -> None:
    source = np.arange(19, dtype=dtype)
    if dtype is np.uint64:
        source += np.uint64(1 << 63)
    else:
        source = source * np.float32(0.25) - np.float32(1)
    source.flags.writeable = False

    destination = np.full(source.size + 8, 99, dtype=dtype)
    initial = np.full(source.size + 5, 123, dtype=dtype)
    buffer = stream.get_device().create_buffer(initial.size, dtype=source.dtype)
    stream.copy_to_device(destination=buffer, source=initial)
    stream.copy_to_device(destination=buffer, source=source)
    stream.copy_from_device(destination=destination, source=buffer)

    np.testing.assert_array_equal(destination[: source.size], source)
    np.testing.assert_array_equal(destination[source.size : initial.size], initial[-5:])
    assert (destination[initial.size :] == 99).all()


def test_copy_rejects_wrong_dtype_size_or_memory_layout(stream: DeviceStream) -> None:
    buffer = stream.get_device().create_buffer(8, dtype=np.float32)

    with pytest.raises(ValueError, match="same dtype"):
        stream.copy_to_device(destination=buffer, source=np.zeros(8, dtype=np.float64))
    with pytest.raises(ValueError, match="same dtype"):
        stream.copy_from_device(
            destination=np.zeros(8, dtype=np.float64), source=buffer
        )

    with pytest.raises(ValueError, match="capacity"):
        stream.copy_to_device(destination=buffer, source=np.zeros(9, dtype=np.float32))
    with pytest.raises(ValueError, match="capacity"):
        stream.copy_from_device(
            destination=np.zeros(7, dtype=np.float32), source=buffer
        )

    with pytest.raises(ValueError, match="source.*contiguous"):
        stream.copy_to_device(
            destination=buffer, source=np.zeros(16, dtype=np.float32)[::2]
        )
    with pytest.raises(ValueError, match="destination.*contiguous"):
        stream.copy_from_device(
            destination=np.zeros(16, dtype=np.float32)[::2], source=buffer
        )

    destination = np.zeros(8, dtype=np.float32)
    destination.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        stream.copy_from_device(destination=destination, source=buffer)


# ===----------------------------------------------------------------------=== #
# Kernel launches
# ===----------------------------------------------------------------------=== #


def test_module_lookup_rejects_missing_image_and_kernel_symbol(
    stream: DeviceStream, image: DeviceImage, spec: KernelSpec, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError, match="missing.cubin"):
        stream.get_device().load_module(
            replace(image, image_path=tmp_path / "missing.cubin")
        )

    module = stream.get_device().load_module(image)
    with pytest.raises(RuntimeError, match="missingKernel"):
        module.get_kernel("missingKernel", spec=spec)


def test_device_rejects_image_from_another_backend(image: DeviceImage) -> None:
    target = CompilationTarget(Backend.HIP, "amdgcn-amd-amdhsa", "gfx90a")
    with pytest.raises(ValueError, match="backend does not match the device"):
        get_device().load_module(replace(image, target=target))


def test_launch_rejects_incompatible_arguments(
    stream: DeviceStream, image: DeviceImage, spec: KernelSpec
) -> None:
    device = stream.get_device()
    kernel = load_kernel(device, image, spec)
    buffer = device.create_buffer(8, dtype=np.float32)
    config = LaunchConfig()

    with pytest.raises(ValueError, match="argument count"):
        stream.launch(kernel, buffer, config=config)
    with pytest.raises(ValueError, match="wrong dtype"):
        stream.launch(kernel, np.int32(8), buffer, buffer, config=config)
    with pytest.raises(TypeError, match="expects a device buffer"):
        stream.launch(kernel, np.uint64(8), buffer, np.float32(0), config=config)


def test_launch_observes_the_latest_host_copy(
    stream: DeviceStream, image: DeviceImage, spec: KernelSpec
) -> None:
    source = np.empty(1 << 16, dtype=np.float32)
    destination = np.empty_like(source)

    device = stream.get_device()
    x = device.create_buffer(source.size, dtype=source.dtype)
    y = device.create_buffer(destination.size, dtype=destination.dtype)
    kernel = load_kernel(device, image, spec)
    config = LaunchConfig(grid_dim=(source.size // 256, 1, 1), block_dim=(256, 1, 1))

    for value in (-1, 1) * 16:
        source.fill(value)
        stream.copy_to_device(destination=x, source=source)
        stream.launch(kernel, np.uint64(source.size), y, x, config=config)
        stream.copy_from_device(destination=destination, source=y)

        np.testing.assert_allclose(destination, np.exp(np.float32(value)), rtol=4e-7)


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(LaunchConfig(grid_dim=(2, 1, 1), block_dim=(32, 1, 1)), id="1d"),
        pytest.param(LaunchConfig(grid_dim=(2, 2, 1), block_dim=(5, 3, 1)), id="2d"),
        pytest.param(LaunchConfig(grid_dim=(2, 2, 2), block_dim=(3, 2, 2)), id="3d"),
    ],
)
def test_evaluation_writes_only_the_requested_output_range(
    stream: DeviceStream, image: DeviceImage, spec: KernelSpec, config: LaunchConfig
) -> None:
    batch_size = prod(config.grid_dim) * prod(config.block_dim) - 7
    source = np.linspace(-2, 2, batch_size, dtype=np.float32)
    destination = np.full(batch_size + 11, np.nan, dtype=np.float32)

    device = stream.get_device()
    x = device.create_buffer(source.size, dtype=source.dtype)
    y = device.create_buffer(destination.size, dtype=destination.dtype)
    stream.copy_to_device(destination=x, source=source)
    stream.copy_to_device(destination=y, source=destination)

    kernel = load_kernel(device, image, spec)
    stream.launch(kernel, np.uint64(batch_size), y, x, config=config)
    stream.copy_from_device(destination=destination, source=y)

    np.testing.assert_allclose(destination[:batch_size], np.exp(source), rtol=4e-7)
    assert np.isnan(destination[batch_size:]).all()


@pytest.mark.parametrize("unroll_factor", (1, 2, 4, 8))
def test_expf_throughput_checksums_include_all_passes_and_tail_inputs(
    stream: DeviceStream, image: DeviceImage, spec: KernelSpec, unroll_factor: int
) -> None:
    config = LaunchConfig(grid_dim=(2, 2, 1), block_dim=(8, 2, 1))
    stride = prod(config.grid_dim) * prod(config.block_dim)
    batch_sizes = (stride - 3, (2 * unroll_factor + 1) * stride + 5)
    source = np.linspace(-3, 5, batch_sizes[-1], dtype=np.float32)
    values = np.empty_like(source)
    checksums = np.empty(stride, dtype=np.uint32)
    device = stream.get_device()
    x = device.create_buffer(source.size, dtype=source.dtype)
    y = device.create_buffer(values.size, dtype=values.dtype)
    output = device.create_buffer(checksums.size, dtype=checksums.dtype)
    stream.copy_to_device(destination=x, source=source)

    evaluation = load_kernel(device, image, spec)
    stream.launch(
        evaluation,
        np.uint64(source.size),
        y,
        x,
        config=LaunchConfig(grid_dim=(source.size, 1, 1)),
    )
    stream.copy_from_device(destination=values, source=y)

    kind = KernelKind.THROUGHPUT
    function = FunctionConfig("expf", load_function_signature_config("expf"), {})
    request = KernelRequest(
        image.library, function.name, kind, unroll_factor=unroll_factor
    )
    kernel = device.load_module(image).get_kernel(
        request.symbol, spec=KernelSpec.from_config(function, kind=kind)
    )
    bits = values.view(np.uint32)
    for num_passes in (1, 64):
        repeated_bits = bits * np.uint32(num_passes)
        for batch_size in batch_sizes:
            stream.launch(
                kernel,
                np.uint32(num_passes),
                np.uint32(0),
                np.uint64(batch_size),
                output,
                x,
                config=config,
            )
            stream.copy_from_device(destination=checksums, source=output)
            expected = [
                np.bitwise_xor.reduce(repeated_bits[thread:batch_size:stride])
                for thread in range(stride)
            ]
            np.testing.assert_array_equal(checksums, expected)


# ===----------------------------------------------------------------------=== #
# Profiling
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize("invalid_image", [False, True], ids=["absent", "invalid"])
def test_duration_rejects_unusable_support_image_before_launching_kernel(
    image: DeviceImage,
    spec: KernelSpec,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_image: bool,
) -> None:
    monkeypatch.setattr(paths, "package_root", lambda: tmp_path / "package")
    monkeypatch.setattr(paths, "build_root", lambda: tmp_path / "build")
    error, message = FileNotFoundError, "profiling image for .* was not found"
    if invalid_image:
        directory = paths.image_build_directory(
            "support",
            backend=image.target.backend,
            architecture=image.target.architecture,
        )
        directory.mkdir(parents=True)
        (directory / "support.cubin").write_text("invalid device image")
        error, message = RuntimeError, r"cuModuleLoad\(.*support\.cubin\)"

    source = np.zeros(1, dtype=np.float32)
    result = np.empty_like(source)
    config = LaunchConfig()
    with get_device().create_stream() as stream:
        buffer = stream.get_device().create_buffer(1, dtype=source.dtype)
        stream.copy_to_device(destination=buffer, source=source)
        kernel = load_kernel(stream.get_device(), image, spec)

        with pytest.raises(error, match=message):
            stream.launch_and_profile(
                kernel,
                np.uint64(1),
                buffer,
                buffer,
                config=config,
                metrics={KernelMetric.DURATION},
            )

        stream.copy_from_device(destination=result, source=buffer)
        np.testing.assert_array_equal(result, source)

        stream.launch(kernel, np.uint64(1), buffer, buffer, config=config)
        stream.copy_from_device(destination=result, source=buffer)
        np.testing.assert_array_equal(result, np.exp(source))


@pytest.mark.parametrize(
    "metrics", [{KernelMetric.CLOCK_FREQUENCY}, {KernelMetric.DURATION}]
)
def test_profile_returns_only_requested_metrics_and_executes_kernel_once(
    stream: DeviceStream,
    image: DeviceImage,
    spec: KernelSpec,
    metrics: set[KernelMetric],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_resolver = Mock(wraps=resolve_profiling_image)
    monkeypatch.setattr(stream_module, "resolve_profiling_image", image_resolver)
    source = np.linspace(-1, 1, 1 << 16, dtype=np.float32)
    result = np.empty_like(source)
    device = stream.get_device()
    buffer = device.create_buffer(source.size, dtype=source.dtype)
    kernel = load_kernel(device, image, spec)
    config = LaunchConfig(grid_dim=(source.size // 256, 1, 1), block_dim=(256, 1, 1))

    for requested_metrics in (metrics, set(KernelMetric), metrics):
        stream.copy_to_device(destination=buffer, source=source)
        profile = stream.launch_and_profile(
            kernel,
            np.uint64(source.size),
            buffer,
            buffer,
            config=config,
            metrics=requested_metrics,
        )
        stream.copy_from_device(destination=result, source=buffer)

        np.testing.assert_allclose(result, np.exp(source), rtol=4e-7)
        if KernelMetric.CLOCK_FREQUENCY in requested_metrics:
            assert profile.clock_frequency_hz is not None
            assert 1e6 < profile.clock_frequency_hz < 1e11
        else:
            assert profile.clock_frequency_hz is None
        if KernelMetric.DURATION in requested_metrics:
            assert profile.duration_ms is not None
            assert profile.duration_ms > 0
        else:
            assert profile.duration_ms is None

    image_resolver.assert_called_once_with(
        backend=device.backend, architecture=image.target.architecture
    )


# ===----------------------------------------------------------------------=== #
# Native bindings
# ===----------------------------------------------------------------------=== #


@pytest.mark.parametrize("operation_name", ["launch", "cold_profile", "warm_profile"])
def test_native_launch_and_profile_reject_invalid_arguments(
    stream: DeviceStream, image: DeviceImage, operation_name: str
) -> None:
    native = stream._native
    device = get_backend_module("cuda").get_device()
    module = device.load_module(image.image_path)
    kernel = module.get_kernel(
        KernelRequest("llvm-libm", "expf", KernelKind.EVALUATION).symbol
    )
    buffer = device.create_buffer(4)
    kernel_arguments = (np.uint64(1), buffer, buffer)
    source = np.zeros(1, dtype=np.float32)
    destination = np.empty_like(source)
    native.copy_to_device(destination=buffer, source=source)

    if operation_name == "warm_profile":
        native.launch_and_profile(
            kernel,
            kernel_arguments,
            grid_dim=(1, 1, 1),
            block_dim=(1, 1, 1),
            dynamic_shared_memory_bytes=0,
            metrics={get_backend_module("cuda").KernelMetric.DURATION},
            profiling_image_resolver=partial(
                resolve_profiling_image,
                backend=image.target.backend,
                architecture=image.target.architecture,
            ),
        )
        native.copy_to_device(destination=buffer, source=source)

    image_resolver = Mock(side_effect=AssertionError("unexpected image resolution"))
    operation = native.launch
    options = {}
    if operation_name != "launch":
        operation = native.launch_and_profile
        options["metrics"] = {get_backend_module("cuda").KernelMetric.DURATION}
        options["profiling_image_resolver"] = image_resolver

    with pytest.raises(TypeError, match="incompatible function arguments"):
        operation(kernel, kernel_arguments, (1, 1, 1), (1, 1, 1), 0, **options)

    with pytest.raises(TypeError, match="NumPy scalars"):
        operation(
            kernel,
            (1, buffer, buffer),
            grid_dim=(1, 1, 1),
            block_dim=(1, 1, 1),
            dynamic_shared_memory_bytes=0,
            **options,
        )

    object_scalar = np.zeros((), dtype=[("value", object)])[()]
    with pytest.raises(TypeError, match="Python objects"):
        operation(
            kernel,
            (object_scalar,),
            grid_dim=(1, 1, 1),
            block_dim=(1, 1, 1),
            dynamic_shared_memory_bytes=0,
            **options,
        )

    def four_then_fail() -> Iterator[int]:
        yield from (1, 1, 1, 1)
        raise RuntimeError("iterator should not be read past the fourth item")

    def fail_on_fourth() -> Iterator[int]:
        yield from (1, 1, 1)
        raise RuntimeError("could not read the fourth item")

    for grid_dim, block_dim, dynamic_shared_memory_bytes, error, message in (
        ((1, 1), (1, 1, 1), 0, ValueError, "three dimensions"),
        ((False, 1, 1, 1), (1, 1, 1), 0, ValueError, "three dimensions"),
        (four_then_fail(), (1, 1, 1), 0, ValueError, "three dimensions"),
        (
            fail_on_fourth(),
            (1, 1, 1),
            0,
            RuntimeError,
            "could not read the fourth item",
        ),
        ((1, 1, 1), repeat(1), 0, ValueError, "three dimensions"),
        ((0, 1, 1), (1, 1, 1), 0, ValueError, "must be positive"),
        ((-1, 1, 1), (1, 1, 1), 0, ValueError, "must be positive"),
        ((1 << 32, 1, 1), (1, 1, 1), 0, ValueError, "fit in uint32"),
        ((True, 1, 1), (1, 1, 1), 0, TypeError, "must be integers"),
        ((1, 1, 1), (1, np.bool_(True), 1), 0, TypeError, "must be integers"),
        ((1, 1, 1), (1, 1, 1), -1, ValueError, "must be nonnegative"),
        ((1, 1, 1), (1, 1, 1), False, TypeError, "must be an integer"),
        ((1, 1, 1), (1, 1, 1), np.bool_(False), TypeError, "must be an integer"),
        ((1, 1, 1), (1, 1, 1), 1 << 32, ValueError, "CUDA launch limit"),
        ((1, 1, 1), (1, 1, 1), 1 << 64, ValueError, "native size_t limit"),
    ):
        with pytest.raises(error, match=message):
            operation(
                kernel,
                kernel_arguments,
                grid_dim=grid_dim,
                block_dim=block_dim,
                dynamic_shared_memory_bytes=dynamic_shared_memory_bytes,
                **options,
            )

    if operation_name != "launch":
        with pytest.raises(ValueError, match="at least one metric"):
            operation(
                kernel,
                kernel_arguments,
                grid_dim=(1, 1, 1),
                block_dim=(1, 1, 1),
                dynamic_shared_memory_bytes=0,
                **{**options, "metrics": set()},
            )

    image_resolver.assert_not_called()
    native.copy_from_device(destination=destination, source=buffer)
    np.testing.assert_array_equal(destination, source)


def test_native_launch_accepts_uint32_upper_bound_and_index_protocol(
    stream: DeviceStream, image: DeviceImage
) -> None:
    class IndexValue:
        def __init__(self, value: int) -> None:
            self._value = value

        def __index__(self) -> int:
            return self._value

    native = stream._native
    device = get_backend_module("cuda").get_device()
    module = device.load_module(image.image_path)
    kernel = module.get_kernel(
        KernelRequest("llvm-libm", "expf", KernelKind.EVALUATION).symbol
    )
    buffer = device.create_buffer(4)
    kernel_arguments = (np.uint64(1), buffer, buffer)
    source = np.zeros(1, dtype=np.float32)
    destination = np.empty_like(source)
    native.copy_to_device(destination=buffer, source=source)

    upper = int(np.iinfo(np.uint32).max)
    for grid_dim, block_dim, dynamic_shared_memory_bytes in (
        ((IndexValue(upper), 1, 1), (1, 1, 1), 0),
        ((1, 1, 1), (1, IndexValue(upper), 1), 0),
        ((1, 1, 1), (1, 1, 1), IndexValue(upper)),
    ):
        with pytest.raises(RuntimeError, match="cuLaunchKernel"):
            native.launch(
                kernel,
                kernel_arguments,
                grid_dim=grid_dim,
                block_dim=block_dim,
                dynamic_shared_memory_bytes=dynamic_shared_memory_bytes,
            )

    native.launch(
        kernel,
        kernel_arguments,
        grid_dim=(IndexValue(1), 1, 1),
        block_dim=(IndexValue(1), 1, 1),
        dynamic_shared_memory_bytes=IndexValue(0),
    )
    native.copy_from_device(destination=destination, source=buffer)
    np.testing.assert_allclose(destination, np.exp(source), rtol=4e-7)


def test_native_profile_rejects_stream_released_by_image_resolver(
    stream: DeviceStream, image: DeviceImage
) -> None:
    backend = get_backend_module("cuda")
    device = backend.get_device()
    buffer = device.create_buffer(4)
    module = device.load_module(image.image_path)
    symbol = KernelRequest("llvm-libm", "expf", KernelKind.EVALUATION).symbol
    kernel = module.get_kernel(symbol)

    def release_stream_and_resolve_image() -> Path:
        stream.release()
        return resolve_profiling_image(
            backend=image.target.backend, architecture=image.target.architecture
        )

    with pytest.raises(RuntimeError, match="device stream has been released"):
        stream._native.launch_and_profile(
            kernel,
            (np.uint64(1), buffer, buffer),
            grid_dim=(1, 1, 1),
            block_dim=(1, 1, 1),
            dynamic_shared_memory_bytes=0,
            metrics={backend.KernelMetric.DURATION},
            profiling_image_resolver=release_stream_and_resolve_image,
        )


def test_native_execution_accepts_keyword_arguments(
    stream: DeviceStream, image: DeviceImage
) -> None:
    native = stream._native
    device = get_backend_module("cuda").get_device()
    source = np.array([-1, 0, 1], dtype=np.float32)
    destination = np.empty_like(source)
    x = device.create_buffer(num_bytes=source.nbytes)
    y = device.create_buffer(num_bytes=destination.nbytes)

    native.copy_to_device(destination=x, source=source)

    module = device.load_module(image_path=image.image_path)
    symbol = KernelRequest("llvm-libm", "expf", KernelKind.EVALUATION).symbol
    kernel = module.get_kernel(symbol=symbol)
    launch_arguments = {
        "kernel": kernel,
        "kernel_arguments": (np.uint64(source.size), y, x),
        "grid_dim": (1, 1, 1),
        "block_dim": (32, 1, 1),
        "dynamic_shared_memory_bytes": 0,
    }

    native.launch(**launch_arguments)
    native.copy_from_device(destination=destination, source=y)

    np.testing.assert_allclose(destination, np.exp(source), rtol=4e-7)

    metrics = {get_backend_module("cuda").KernelMetric.DURATION}
    with pytest.raises(RuntimeError, match="cast"):
        native.launch_and_profile(
            **launch_arguments,
            metrics=metrics,
            profiling_image_resolver=object,
        )

    profile = native.launch_and_profile(
        **launch_arguments,
        metrics=metrics,
        profiling_image_resolver=partial(
            resolve_profiling_image,
            backend=image.target.backend,
            architecture=image.target.architecture,
        ),
    )
    assert profile["duration_ms"] > 0
    assert profile["clock_frequency_hz"] is None
