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

"""Shared prerequisites for integration builds without a GPU."""

import os
import shutil
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TypedDict

import pytest
from hydra import compose, initialize_config_module

from gpu_libm_bench.compiler import paths
from gpu_libm_bench.compiler.images import configure_kernels
from gpu_libm_bench.compiler.libraries import (
    BitcodeNotFoundError,
    ResolvedLibrary,
    resolve_library,
)
from gpu_libm_bench.compiler.targets import (
    CompilationTarget,
    TargetUnavailableError,
    resolve_target,
)
from gpu_libm_bench.compiler.toolchains import (
    BackendSDK,
    BackendSDKUnavailableError,
    LLVMToolchain,
    resolve_backend_sdk,
    resolve_llvm,
)
from gpu_libm_bench.configs import (
    BackendConfig,
    BuildConfig,
    register_config_schema,
    validate_build_config,
)


class ImageBuildOptions(TypedDict):
    resolved_library: ResolvedLibrary
    target: CompilationTarget
    llvm: LLVMToolchain
    backend_sdk: BackendSDK


@pytest.fixture(scope="module")
def prepare_image_build() -> Callable[[str, str | None], ImageBuildOptions]:
    return _prepare_image_build


@pytest.fixture
def cuda_sdk() -> BackendSDK:
    return _resolve_sdk(_build_config("cuda", None).backend)


@pytest.fixture(scope="session")
def cuda_probe_directory() -> Callable[[CompilationTarget], Path]:
    @cache
    def build_probes(target: CompilationTarget) -> Path:
        config = _build_config("cuda", None)
        backend_sdk = _resolve_sdk(config.backend)
        llvm = resolve_llvm(Path(config.llvm.root) if config.llvm.root else None)
        directory = paths.build_root() / "cuda-test-kernels" / target.architecture
        # An empty library selection enables a build of just the CMake test targets.
        configure_kernels(
            resolved_library=ResolvedLibrary(""),
            target=target,
            llvm=llvm,
            backend_sdk=backend_sdk,
            build_directory=directory,
            build_tests=True,
        ).build()
        return directory / "tests"

    return build_probes


def _prepare_image_build(
    backend_name: str, library_name: str | None
) -> ImageBuildOptions:
    config = _build_config(backend_name, library_name)
    backend = config.backend
    backend_sdk = _resolve_sdk(backend)
    llvm_root = Path(config.llvm.root) if config.llvm.root is not None else None
    if (
        llvm_root is None
        and "LLVM_ROOT" not in os.environ
        and shutil.which("clang++") is None
    ):
        pytest.skip("LLVM was not found")
    llvm = resolve_llvm(llvm_root)

    architecture = backend.architecture or os.environ.get("GPU_LIBM_BENCH_ARCHITECTURE")
    if architecture is None:
        architecture = {"cuda": "sm_80"}[backend_name]
    try:
        target = resolve_target(
            backend=backend.name,
            target_triple=backend.target_triple,
            architecture=architecture,
            llvm=llvm,
            backend_sdk=backend_sdk,
        )
    except TargetUnavailableError as error:
        pytest.skip(str(error))

    resolved_library = ResolvedLibrary("support")
    if config.library is not None:
        try:
            resolved_library = resolve_library(
                library_config=config.library,
                llvm=llvm,
                target=target,
                backend_sdk=backend_sdk,
            )
        except BitcodeNotFoundError as error:
            if config.library.backends[backend.name].bitcode_path is not None:
                raise
            pytest.skip(str(error))

    return {
        "resolved_library": resolved_library,
        "target": target,
        "llvm": llvm,
        "backend_sdk": backend_sdk,
    }


def _build_config(backend: str, library: str | None) -> BuildConfig:
    register_config_schema()
    overrides = [f"backend={backend}"]
    if library is not None:
        overrides.append(f"+library={library}")
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        return validate_build_config(
            compose(config_name="build_config", overrides=overrides)
        )


def _resolve_sdk(backend: BackendConfig) -> BackendSDK:
    root = Path(backend.sdk_root) if backend.sdk_root is not None else None
    try:
        return resolve_backend_sdk(backend=backend.name, root=root)
    except BackendSDKUnavailableError as error:
        if root is not None:
            raise
        pytest.skip(str(error))
