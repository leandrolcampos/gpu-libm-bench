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

"""Tests for the GPU execution API."""

import subprocess
import sys
from collections.abc import Iterator
from enum import Enum
from itertools import repeat
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call

import numpy as np
import pytest

from gpu_libm_bench.backends import Backend, BackendModuleNotFoundError, _loading
from gpu_libm_bench.compiler import paths
from gpu_libm_bench.compiler.images import DeviceImage
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.gpu import (
    Device,
    DeviceInfo,
    DeviceKernel,
    DeviceModule,
    KernelAttribute,
    LaunchConfig,
    LaunchLimits,
    TimerInfo,
    get_device,
    get_device_count,
)
from gpu_libm_bench.gpu import device as device_module
from gpu_libm_bench.gpu import module as module_module
from gpu_libm_bench.kernels import KernelSpec

# ===----------------------------------------------------------------------=== #
# Devices
# ===----------------------------------------------------------------------=== #


class _IndexValue:
    def __init__(self, value: int) -> None:
        self._value = value

    def __index__(self) -> int:
        return self._value


def test_get_device_normalizes_index_before_calling_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Mock()
    backend.get_device.return_value.get_id.return_value = 3
    monkeypatch.setattr(device_module, "get_backend_module", Mock(return_value=backend))

    device = get_device(_IndexValue(3))

    assert device.get_id() == 3
    backend.get_device.assert_called_once_with(3)


@pytest.mark.parametrize("device_id", [True, np.bool_(False)])
def test_get_device_rejects_boolean_before_loading_backend(
    device_id: bool | np.bool_, monkeypatch: pytest.MonkeyPatch
) -> None:
    load_backend = Mock()
    monkeypatch.setattr(device_module, "get_backend_module", load_backend)

    with pytest.raises(TypeError, match="device_id must be an integer"):
        get_device(device_id)

    load_backend.assert_not_called()


def test_device_rejects_non_device_attribute(monkeypatch: pytest.MonkeyPatch) -> None:
    load_backend = Mock()
    monkeypatch.setattr(device_module, "get_backend_module", load_backend)
    native = Mock()
    device = Device(native, backend=Backend.CUDA)

    with pytest.raises(TypeError, match="attribute must be a DeviceAttribute"):
        device.get_attribute(KernelAttribute.MAX_THREADS_PER_BLOCK)

    load_backend.assert_not_called()
    native.get_attribute.assert_not_called()


def test_device_creates_buffer_from_index() -> None:
    native = Mock()
    native.create_buffer.return_value.num_bytes = 12
    device = Device(native, backend=Backend.CUDA)

    buffer = device.create_buffer(_IndexValue(3), dtype=np.float32)

    native.create_buffer.assert_called_once_with(12)
    assert buffer.num_elements == 3


@pytest.mark.parametrize(
    ("num_elements", "error", "message"),
    [
        (True, TypeError, "num_elements must be an integer"),
        (np.bool_(False), TypeError, "num_elements must be an integer"),
        (-1, ValueError, "num_elements must be nonnegative"),
    ],
)
def test_device_rejects_invalid_buffer_size(
    num_elements: bool | np.bool_ | int, error: type[Exception], message: str
) -> None:
    native = Mock()
    device = Device(native, backend=Backend.CUDA)

    with pytest.raises(error, match=message):
        device.create_buffer(num_elements, dtype=np.float32)

    native.create_buffer.assert_not_called()


def test_launch_limits_requires_keyword_arguments() -> None:
    with pytest.raises(TypeError, match="positional"):
        LaunchLimits((1024, 1, 1), (32, 1, 1), 32, 48 * 1024)


def test_device_info_normalizes_backend_and_requires_keyword_arguments() -> None:
    fields = dict(
        device_id=0,
        name="GPU",
        architecture="sm_90",
        multiprocessor_count=16,
        warp_size=32,
        default_clock_frequency_hz=2_000_000_000,
        total_memory_bytes=1 << 30,
        l2_cache_size_bytes=0,
        launch_limits=LaunchLimits(
            max_grid_dim=(1024, 1, 1),
            max_block_dim=(32, 1, 1),
            max_threads_per_block=32,
            max_shared_memory_bytes_per_block=48 * 1024,
        ),
        timer_info=TimerInfo(
            source="test counter", counter_bits=64, frequency_hz=10**9
        ),
    )

    assert DeviceInfo(backend="cuda", **fields).backend is Backend.CUDA
    with pytest.raises(TypeError, match="positional"):
        DeviceInfo("cuda", **fields)


# ===----------------------------------------------------------------------=== #
# Modules and kernels
# ===----------------------------------------------------------------------=== #


def test_kernel_attributes_are_queried_and_cached_individually(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_attributes = Enum(
        "NativeKernelAttribute", [attribute.name for attribute in KernelAttribute]
    )
    load_backend = Mock(return_value=Mock(KernelAttribute=native_attributes))
    monkeypatch.setattr(module_module, "get_backend_module", load_backend)
    native = Mock()
    native.get_attribute.side_effect = (256, 1 << 40, 0)
    kernel = DeviceKernel(
        native, spec=KernelSpec(arguments=()), backend=Backend.CUDA, symbol="testKernel"
    )

    native.get_attribute.assert_not_called()
    load_backend.assert_not_called()
    with pytest.raises(TypeError, match="KernelAttribute"):
        kernel.get_attribute("MAX_THREADS_PER_BLOCK")
    assert kernel.get_attribute(KernelAttribute.MAX_THREADS_PER_BLOCK) == 256
    assert kernel.get_attribute(KernelAttribute.STATIC_SHARED_MEMORY_BYTES) == 1 << 40
    assert kernel.get_attribute(KernelAttribute.LOCAL_MEMORY_BYTES_PER_THREAD) == 0
    assert kernel.get_attribute(KernelAttribute.MAX_THREADS_PER_BLOCK) == 256
    assert kernel.get_attribute(KernelAttribute.LOCAL_MEMORY_BYTES_PER_THREAD) == 0
    assert native.get_attribute.call_args_list == [
        call(native_attributes["MAX_THREADS_PER_BLOCK"]),
        call(native_attributes["STATIC_SHARED_MEMORY_BYTES"]),
        call(native_attributes["LOCAL_MEMORY_BYTES_PER_THREAD"]),
    ]
    assert load_backend.call_args_list == [call(Backend.CUDA)] * 3


def test_kernel_occupancy_is_cached_by_launch_configuration() -> None:
    native = Mock()
    native.get_max_active_blocks_per_multiprocessor.return_value = 0
    kernel = DeviceKernel(
        native, spec=KernelSpec(arguments=()), backend=Backend.CUDA, symbol="testKernel"
    )

    assert kernel.symbol == "testKernel"

    assert kernel.get_max_active_blocks_per_multiprocessor(threads_per_block=128) == 0
    assert (
        kernel.get_max_active_blocks_per_multiprocessor(
            threads_per_block=128, dynamic_shared_memory_bytes=0
        )
        == 0
    )
    native.get_max_active_blocks_per_multiprocessor.assert_called_once_with(
        threads_per_block=128,
        dynamic_shared_memory_bytes=0,
    )

    native.get_max_active_blocks_per_multiprocessor.return_value = 2
    assert (
        kernel.get_max_active_blocks_per_multiprocessor(
            threads_per_block=128, dynamic_shared_memory_bytes=1024
        )
        == 2
    )
    assert kernel.get_max_active_blocks_per_multiprocessor(threads_per_block=64) == 2

    with pytest.raises(TypeError, match="threads_per_block must be an integer"):
        kernel.get_max_active_blocks_per_multiprocessor(threads_per_block=128.0)
    with pytest.raises(
        TypeError, match="dynamic_shared_memory_bytes must be an integer"
    ):
        kernel.get_max_active_blocks_per_multiprocessor(
            threads_per_block=128, dynamic_shared_memory_bytes=False
        )
    assert native.get_max_active_blocks_per_multiprocessor.call_count == 3


@pytest.mark.parametrize("symbol", ["", "   "])
def test_device_kernel_rejects_blank_symbol(symbol: str) -> None:
    with pytest.raises(ValueError, match="kernel symbol"):
        DeviceKernel(
            Mock(), spec=KernelSpec(arguments=()), backend=Backend.CUDA, symbol=symbol
        )


def test_device_kernel_rejects_missing_symbol() -> None:
    with pytest.raises(TypeError, match="kernel symbol must be a string"):
        DeviceKernel(
            Mock(), spec=KernelSpec(arguments=()), backend=Backend.CUDA, symbol=None
        )


def test_device_module_retains_requested_kernel_symbol() -> None:
    native = Mock()
    target = CompilationTarget("cuda", "nvptx64-nvidia-cuda", "sm_90")
    image = DeviceImage(Path("math.cubin"), target, "llvm-libm", None, None)
    module = DeviceModule(native, image=image)
    spec = KernelSpec(arguments=())

    kernel = module.get_kernel("expfLatency4", spec=spec)

    native.get_kernel.assert_called_once_with("expfLatency4")
    assert kernel.symbol == "expfLatency4"
    assert kernel.spec is spec


# ===----------------------------------------------------------------------=== #
# Backend discovery
# ===----------------------------------------------------------------------=== #


def test_import_does_not_load_cuda(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import gpu_libm_bench.gpu; "
            "assert 'gpu_libm_bench.backends._cuda' not in sys.modules",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_query_discovers_and_reuses_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module_name = "gpu_libm_bench.backends._cuda"
    monkeypatch.setitem(sys.modules, module_name, None)
    monkeypatch.delitem(sys.modules, module_name)
    monkeypatch.setattr(paths, "build_root", lambda: tmp_path)
    monkeypatch.setattr(_loading, "EXTENSION_SUFFIXES", [".py"])

    directory = tmp_path / "backends/cuda/python"
    directory.mkdir(parents=True)
    path = directory / "_cuda.py"
    path.write_text("def get_device_count():\n    return 2\n")

    assert get_device_count() == 2

    path.unlink()
    assert get_device_count() == 2


def test_missing_backend_has_an_actionable_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module_name = "gpu_libm_bench.backends._cuda"

    def missing_module(name: str) -> None:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(paths, "build_root", lambda: tmp_path)
    monkeypatch.setattr(_loading, "import_module", missing_module)

    with pytest.raises(
        BackendModuleNotFoundError,
        match="python -m gpu_libm_bench.compiler backend backend=cuda",
    ) as error:
        get_device_count()

    assert module_name in str(error.value)
    assert str(tmp_path / "backends/cuda/python") in str(error.value)


@pytest.mark.parametrize(
    "error",
    [
        ImportError("libcuda.so.1: cannot open shared object file"),
        ModuleNotFoundError("Missing backend dependency", name="backend_dependency"),
    ],
)
def test_backend_dependency_failure_is_preserved(
    monkeypatch: pytest.MonkeyPatch,
    error: ImportError,
) -> None:
    def broken_module(name: str) -> None:
        raise error

    monkeypatch.setattr(_loading, "import_module", broken_module)

    with pytest.raises(RuntimeError) as caught:
        get_device_count()

    assert caught.value.__cause__ is error
    assert not isinstance(caught.value, BackendModuleNotFoundError)


# ===----------------------------------------------------------------------=== #
# Launch configuration
# ===----------------------------------------------------------------------=== #


def test_launch_configuration_accepts_uint32_upper_bound_and_requires_keywords() -> (
    None
):
    upper = int(np.iinfo(np.uint32).max)
    config = LaunchConfig(
        grid_dim=(_IndexValue(upper), 1, 1),
        block_dim=(1, _IndexValue(upper), 1),
        dynamic_shared_memory_bytes=_IndexValue(1 << 32),
    )
    assert config.grid_dim == (upper, 1, 1)
    assert config.block_dim == (1, upper, 1)
    assert config.dynamic_shared_memory_bytes == 1 << 32

    with pytest.raises(TypeError, match="positional"):
        LaunchConfig((1, 1, 1))


def test_launch_configuration_stops_reading_after_fourth_dimension() -> None:
    def four_then_fail() -> Iterator[int]:
        yield from (1, 1, 1, 1)
        raise RuntimeError("iterator should not be read past the fourth item")

    with pytest.raises(ValueError, match="grid_dim must have exactly three dimensions"):
        LaunchConfig(grid_dim=four_then_fail())
    with pytest.raises(
        ValueError, match="block_dim must have exactly three dimensions"
    ):
        LaunchConfig(block_dim=repeat(1))


@pytest.mark.parametrize(
    ("parameters", "error", "message"),
    [
        (
            {"grid_dim": (1, 1)},
            ValueError,
            "grid_dim must have exactly three dimensions",
        ),
        (
            {"block_dim": (1, 1, 1, 1)},
            ValueError,
            "block_dim must have exactly three dimensions",
        ),
        (
            {"grid_dim": (False, 1, 1, 1)},
            ValueError,
            "grid_dim must have exactly three dimensions",
        ),
        ({"grid_dim": (-1, 1, 1)}, ValueError, "grid_dim dimensions must be positive"),
        ({"block_dim": (1, 0, 1)}, ValueError, "block_dim dimensions must be positive"),
        (
            {"grid_dim": (1 << 32, 1, 1)},
            ValueError,
            "grid_dim dimensions must fit in uint32",
        ),
        (
            {"block_dim": (1, 1, 1 << 32)},
            ValueError,
            "block_dim dimensions must fit in uint32",
        ),
        ({"grid_dim": (1, 1.5, 1)}, TypeError, "grid_dim dimensions must be integers"),
        ({"grid_dim": (True, 1, 1)}, TypeError, "grid_dim dimensions must be integers"),
        (
            {"block_dim": (1, np.bool_(True), 1)},
            TypeError,
            "block_dim dimensions must be integers",
        ),
        (
            {"block_dim": (1, "1", 1)},
            TypeError,
            "block_dim dimensions must be integers",
        ),
        ({"grid_dim": "123"}, TypeError, "grid_dim dimensions must be integers"),
        (
            {"dynamic_shared_memory_bytes": -1},
            ValueError,
            "dynamic_shared_memory_bytes must be nonnegative",
        ),
        (
            {"dynamic_shared_memory_bytes": 1.5},
            TypeError,
            "dynamic_shared_memory_bytes must be an integer",
        ),
        (
            {"dynamic_shared_memory_bytes": False},
            TypeError,
            "dynamic_shared_memory_bytes must be an integer",
        ),
        (
            {"dynamic_shared_memory_bytes": np.bool_(False)},
            TypeError,
            "dynamic_shared_memory_bytes must be an integer",
        ),
    ],
)
def test_invalid_launch_configuration(
    parameters: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        LaunchConfig(**parameters)
