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

"""Native backend compilation."""

import sys
import sysconfig
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

from gpu_libm_bench.backends import Backend

from . import paths
from ._cmake import CMakeBuild
from .toolchains import (
    BackendSDK,
    CUDAToolkit,
    ROCmCoreSDK,
    validate_backend_sdk_compatibility,
)


def build_backend(
    backend: Backend | str,
    *,
    backend_sdk: BackendSDK,
    build_directory: Path | None = None,
    build_tests: bool = False,
) -> Path:
    build = configure_backend(
        backend,
        backend_sdk=backend_sdk,
        build_directory=build_directory,
        build_tests=build_tests,
    )
    build.build()

    directory = build.build_directory.expanduser().resolve() / "python"
    for suffix in EXTENSION_SUFFIXES:
        path = directory / f"_{backend}{suffix}"
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"backend build did not produce an extension in {directory}"
    )


def configure_backend(
    backend: Backend | str,
    *,
    backend_sdk: BackendSDK,
    build_directory: Path | None = None,
    build_tests: bool = False,
) -> CMakeBuild:
    validate_backend_sdk_compatibility(backend, backend_sdk)
    backend = Backend(backend)

    match backend_sdk:
        case CUDAToolkit():
            backend_sdk_arguments = (f"-DCUDAToolkit_ROOT={backend_sdk.root}",)
            backend_sdk_files = (backend_sdk.ptxas,)
        case ROCmCoreSDK():
            raise NotImplementedError(
                "hip backend with ROCm Core SDK is not implemented yet"
            )

    pybind11 = import_module("pybind11")
    project = paths.source_root()

    build = CMakeBuild(
        project / "backends" / backend,
        build_directory
        if build_directory is not None
        else paths.backend_build_directory(backend),
        arguments=(
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DBUILD_TESTING={'ON' if build_tests else 'OFF'}",
            *backend_sdk_arguments,
        ),
        toolchain=(
            backend,
            str(backend_sdk.root),
            backend_sdk.version,
            sys.executable,
            str(sysconfig.get_config_var("SOABI")),
            pybind11.__version__,
            pybind11.get_cmake_dir(),
        ),
        toolchain_files=(Path(sys.executable), *backend_sdk_files),
    )

    build.configure()
    return build
