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

"""Tests for native backend build paths and SDK compatibility."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from gpu_libm_bench.compiler import backends
from gpu_libm_bench.compiler._cmake import CMakeBuild
from gpu_libm_bench.compiler.backends import configure_backend
from gpu_libm_bench.compiler.toolchains import BackendSDK, CUDAToolkit, ROCmCoreSDK


@pytest.mark.parametrize(
    ("build_directory", "expected_directory"),
    [
        (None, "build/backends/cuda"),
        ("custom", "custom"),
    ],
)
def test_backend_build_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    build_directory: str | None,
    expected_directory: str,
) -> None:
    pybind11 = SimpleNamespace(__version__="3.0", get_cmake_dir=lambda: "/pybind")
    monkeypatch.setattr(backends, "import_module", lambda _: pybind11)
    monkeypatch.setattr(CMakeBuild, "configure", lambda self: None)
    monkeypatch.setattr(backends.paths, "build_root", lambda: tmp_path / "build")

    backend_sdk = CUDAToolkit(Path("/cuda"), Path("/cuda/bin/ptxas"), "13.4")
    build = configure_backend(
        "cuda",
        backend_sdk=backend_sdk,
        build_directory=tmp_path / build_directory
        if build_directory is not None
        else None,
    )

    expected = tmp_path / expected_directory
    assert build.source_directory == backends.paths.source_root() / "backends/cuda"
    assert build.build_directory == expected


@pytest.mark.parametrize(
    ("backend", "backend_sdk", "error", "message"),
    [
        ("cuda", object(), TypeError, "unsupported backend SDK type: object"),
        (
            "hip",
            CUDAToolkit(Path("/cuda"), Path("/cuda/bin/ptxas"), "13.4"),
            ValueError,
            "non-cuda backend",
        ),
        (
            "cuda",
            ROCmCoreSDK(Path("/rocm"), "test"),
            ValueError,
            "non-hip backend",
        ),
        (
            "hip",
            ROCmCoreSDK(Path("/rocm"), "test"),
            NotImplementedError,
            "hip backend.*not implemented",
        ),
    ],
)
def test_backend_configuration_rejects_incompatible_backend_sdk(
    backend: str, backend_sdk: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        configure_backend(backend, backend_sdk=cast(BackendSDK, backend_sdk))
