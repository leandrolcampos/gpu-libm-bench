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

"""Tests for native backend discovery and loading."""

from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from gpu_libm_bench.backends import (
    Backend,
    BackendModuleNotFoundError,
    _loading,
    get_backend_module,
    resolve_profiling_image,
)
from gpu_libm_bench.compiler import paths


@pytest.mark.parametrize(
    ("backend", "error"), [("hip", NotImplementedError), ("unknown", ValueError)]
)
def test_backend_module_selection_rejects_unavailable_backends(
    backend: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        get_backend_module(backend)


@pytest.mark.parametrize(
    ("backend", "error"), [("hip", NotImplementedError), ("unknown", ValueError)]
)
def test_profiling_image_selection_rejects_unavailable_backends(
    backend: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        resolve_profiling_image(backend=backend, architecture="sm_90")


@pytest.mark.parametrize("installed", [True, False])
def test_backend_discovery_without_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: bool
) -> None:
    module_name = "gpu_libm_bench.backends._cuda"
    module = ModuleType(module_name)
    monkeypatch.setattr(
        paths, "package_root", lambda: tmp_path / "site-packages/gpu_libm_bench"
    )

    def import_backend(name: str) -> ModuleType:
        assert name == module_name
        if installed:
            return module
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(_loading, "import_module", import_backend)

    if installed:
        source_root = Mock(side_effect=AssertionError("unexpected source lookup"))
        monkeypatch.setattr(paths, "source_root", source_root)
        assert get_backend_module("cuda") is module
    else:
        with pytest.raises(
            BackendModuleNotFoundError, match="no editable checkout"
        ) as error:
            get_backend_module("cuda")

        assert module_name in str(error.value)
        assert isinstance(error.value.__cause__, FileNotFoundError)


def test_failure_loading_a_checkout_extension_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name = "gpu_libm_bench.backends._cuda"
    monkeypatch.setattr(paths, "build_root", lambda: tmp_path)
    monkeypatch.setattr(_loading, "EXTENSION_SUFFIXES", [".py"])
    monkeypatch.setattr(
        _loading,
        "import_module",
        Mock(side_effect=ModuleNotFoundError(name=module_name)),
    )
    directory = tmp_path / "backends/cuda/python"
    directory.mkdir(parents=True)
    (directory / "_cuda.py").write_text("raise FileNotFoundError('extension resource')")

    with pytest.raises(FileNotFoundError, match="extension resource"):
        get_backend_module("cuda")


def test_profiling_image_prefers_package_then_uses_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths, "package_root", lambda: tmp_path / "package")
    monkeypatch.setattr(paths, "build_root", lambda: tmp_path / "build")
    installed = tmp_path / "package/backends/images/cuda/sm_90/support.cubin"
    checkout = tmp_path / "build/kernels/cuda/sm_90/support/support.cubin"
    for path in (installed, checkout):
        path.parent.mkdir(parents=True)
        path.touch()

    assert resolve_profiling_image(backend="cuda", architecture="sm_90") == installed

    installed.unlink()
    assert (
        resolve_profiling_image(backend=Backend.CUDA, architecture="sm_90") == checkout
    )

    checkout.unlink()
    with pytest.raises(FileNotFoundError, match="backend.architecture=sm_90") as error:
        resolve_profiling_image(backend=Backend.CUDA, architecture="sm_90")
    assert str(installed) in str(error.value)
    assert str(checkout) in str(error.value)


def test_profiling_image_discovery_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "site-packages/gpu_libm_bench"
    monkeypatch.setattr(paths, "package_root", lambda: package)
    installed = package / "backends/images/cuda/sm_90/support.cubin"
    installed.parent.mkdir(parents=True)
    installed.touch()

    assert (
        resolve_profiling_image(backend=Backend.CUDA, architecture="sm_90") == installed
    )

    installed.unlink()
    with pytest.raises(FileNotFoundError, match="no editable checkout") as error:
        resolve_profiling_image(backend=Backend.CUDA, architecture="sm_90")
    assert str(installed) in str(error.value)
    assert isinstance(error.value.__cause__, FileNotFoundError)


def test_profiling_image_discovery_rejects_invalid_packaged_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths, "package_root", lambda: tmp_path)
    lookup_build = Mock()
    monkeypatch.setattr(paths, "image_build_directory", lookup_build)
    invalid = tmp_path / "backends/images/cuda/sm_90/support.cubin"
    invalid.mkdir(parents=True)

    with pytest.raises(ValueError, match="not a regular file"):
        resolve_profiling_image(backend=Backend.CUDA, architecture="sm_90")
    lookup_build.assert_not_called()
