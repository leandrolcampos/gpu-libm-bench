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

"""Tests for GPU device interfaces."""

import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock, PropertyMock

import pytest

from gpu_libm_bench.backends import BackendModuleNotFoundError, _loading
from gpu_libm_bench.compiler import paths
from gpu_libm_bench.devices import (
    DeviceContext,
    DeviceKernel,
    DeviceModule,
    KernelInfo,
    LaunchConfig,
)
from gpu_libm_bench.kernels import KernelSpec


def test_kernel_info_and_occupancy() -> None:
    native = Mock()
    info = PropertyMock(
        return_value={
            "max_threads_per_block": 256,
            "registers_per_thread": 16,
            "static_shared_memory_bytes": 32,
            "local_memory_bytes_per_thread": 0,
        }
    )
    type(native).info = info
    native.max_active_blocks_per_multiprocessor.return_value = 0
    kernel = DeviceKernel(native, KernelSpec(arguments=()))

    assert kernel.symbol is None
    info.assert_not_called()
    assert kernel.info == KernelInfo(256, 16, 32, 0)
    assert kernel.info is kernel.info
    info.assert_called_once_with()

    assert kernel.max_active_blocks_per_multiprocessor(threads_per_block=128) == 0
    assert (
        kernel.max_active_blocks_per_multiprocessor(
            threads_per_block=128, dynamic_shared_memory_bytes=0
        )
        == 0
    )
    native.max_active_blocks_per_multiprocessor.assert_called_once_with(
        threads_per_block=128,
        dynamic_shared_memory_bytes=0,
    )

    native.max_active_blocks_per_multiprocessor.return_value = 2
    assert (
        kernel.max_active_blocks_per_multiprocessor(
            threads_per_block=128, dynamic_shared_memory_bytes=1024
        )
        == 2
    )
    assert kernel.max_active_blocks_per_multiprocessor(threads_per_block=64) == 2

    with pytest.raises(TypeError, match="threads_per_block must be an integer"):
        kernel.max_active_blocks_per_multiprocessor(threads_per_block=128.0)
    with pytest.raises(
        TypeError, match="dynamic_shared_memory_bytes must be an integer"
    ):
        kernel.max_active_blocks_per_multiprocessor(
            threads_per_block=128, dynamic_shared_memory_bytes=False
        )
    assert native.max_active_blocks_per_multiprocessor.call_count == 3


@pytest.mark.parametrize("symbol", ["", "   "])
def test_device_kernel_rejects_blank_symbol(symbol: str) -> None:
    with pytest.raises(ValueError, match="kernel symbol"):
        DeviceKernel(Mock(), KernelSpec(arguments=()), symbol=symbol)


def test_device_module_retains_requested_kernel_symbol() -> None:
    native = Mock()
    module = DeviceModule(native, image=Mock())
    spec = KernelSpec(arguments=())

    kernel = module.get_kernel("expfLatency4", spec=spec)

    native.get_kernel.assert_called_once_with("expfLatency4")
    assert kernel.symbol == "expfLatency4"
    assert kernel.spec is spec


def test_import_does_not_load_cuda(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import gpu_libm_bench.devices; "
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
    path.write_text(
        "roots = []\n"
        "def device_count():\n    return 2\n"
        "def _set_images_build_root(root):\n    roots.append(root)\n"
    )

    assert DeviceContext.device_count() == 2

    path.unlink()
    assert DeviceContext.device_count() == 2
    module = sys.modules[module_name]
    assert module.roots == [str(paths.images_build_root())]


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
        DeviceContext.device_count()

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
        DeviceContext.device_count()

    assert caught.value.__cause__ is error
    assert not isinstance(caught.value, BackendModuleNotFoundError)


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
        ({"grid_dim": (-1, 1, 1)}, ValueError, "grid_dim dimensions must be positive"),
        ({"block_dim": (1, 0, 1)}, ValueError, "block_dim dimensions must be positive"),
        ({"grid_dim": (1, 1.5, 1)}, TypeError, "grid_dim dimensions must be integers"),
        (
            {"block_dim": (1, "1", 1)},
            TypeError,
            "block_dim dimensions must be integers",
        ),
        (
            {"shared_memory_bytes": -1},
            ValueError,
            "shared_memory_bytes must be nonnegative",
        ),
        (
            {"shared_memory_bytes": 1.5},
            TypeError,
            "shared_memory_bytes must be an integer",
        ),
    ],
)
def test_invalid_launch_configuration(
    parameters: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        LaunchConfig(**parameters)
