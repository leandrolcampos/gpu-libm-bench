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
    BackendModuleNotFoundError,
    _loading,
    get_backend_module,
)
from gpu_libm_bench.compiler import paths


def test_backend_initialization_retries_failures_and_reuses_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = ModuleType("gpu_libm_bench.backends._cuda")
    initialize = Mock(side_effect=[RuntimeError("initialization failed"), None])
    module._set_images_build_root = initialize
    monkeypatch.setattr(_loading, "import_module", lambda _: module)
    monkeypatch.setattr(paths, "build_root", lambda: tmp_path / "build")

    with pytest.raises(RuntimeError, match="initialization failed"):
        get_backend_module("cuda")

    assert get_backend_module("cuda") is module
    assert get_backend_module("cuda") is module
    assert initialize.call_count == 2
    initialize.assert_called_with(str(tmp_path / "build/kernels"))


@pytest.mark.parametrize(
    ("backend", "error"), [("hip", NotImplementedError), ("unknown", ValueError)]
)
def test_backend_module_selection_rejects_unavailable_backends(
    backend: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        get_backend_module(backend)


@pytest.mark.parametrize("installed", [True, False])
def test_backend_discovery_without_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: bool
) -> None:
    module_name = "gpu_libm_bench.backends._cuda"
    module = ModuleType(module_name)
    initialize = Mock()
    module._set_images_build_root = initialize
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
        assert get_backend_module("cuda") is module
        initialize.assert_not_called()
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
