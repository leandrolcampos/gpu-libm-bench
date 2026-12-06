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

"""Command-line interface for GPU builds."""

import argparse
import json
import sys
from collections.abc import Sequence
from itertools import groupby
from os.path import abspath
from pathlib import Path
from typing import cast

from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.core.override_parser.types import Override

from gpu_libm_bench.backends import BackendModuleNotFoundError, get_backend_module
from gpu_libm_bench.configs import (
    BackendConfig,
    BuildConfig,
    LibraryConfig,
    register_config_schema,
    validate_build_config,
)
from gpu_libm_bench.gpu import DeviceInfo, get_device, get_device_count, get_device_info

from . import paths
from ._cmake import CMakeBuild
from ._commands import run_tool
from .backends import build_backend, configure_backend
from .images import build_kernels, configure_kernels
from .libraries import LibraryUnavailableError, ResolvedLibrary, resolve_library
from .targets import CompilationTarget, TargetUnavailableError, resolve_target
from .toolchains import (
    BackendSDK,
    BackendSDKUnavailableError,
    LLVMToolchain,
    resolve_backend_sdk,
    resolve_llvm,
)

# ===----------------------------------------------------------------------=== #
# Command-line dispatch
# ===----------------------------------------------------------------------=== #


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Configure or build all available native GPU backends or kernels.",
        epilog=(
            "Filter with backend=<name> and/or library=<name>. "
            "Kernel builds include all registered functions."
        ),
    )
    parser.add_argument("project", choices=("backend", "kernels"))
    parser.add_argument(
        "--build-root", type=Path, help="Root directory for native builds."
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--configure-only", action="store_true")
    mode.add_argument(
        "--tidy", action="store_true", help="Configure kernels and run clang-tidy."
    )

    parser.add_argument("--build-tests", action="store_true")
    parser.add_argument(
        "overrides", nargs="*", help="Hydra compilation configuration overrides"
    )

    arguments = parser.parse_intermixed_args()
    if arguments.tidy and arguments.project != "kernels":
        parser.error("--tidy is supported only for kernels")

    register_config_schema()
    parsed = OverridesParser.create().parse_overrides(arguments.overrides)

    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        loader = GlobalHydra.instance().config_loader()
        backends, explicit_backend = _selected_options(
            "backend", parsed, loader.get_group_options("backend")
        )

        if arguments.project == "kernels":
            libraries, explicit_library = _selected_options(
                "library", parsed, loader.get_group_options("library")
            )
        else:
            if any(override.key_or_group == "library" for override in parsed):
                parser.error("library selection is supported only for kernels")
            libraries = []
            explicit_library = False

        overrides = [
            cast("str", override.input_line)
            for override in parsed
            if override.key_or_group not in {"backend", "library"}
        ]

        configs: list[BuildConfig] = []
        for backend in backends:
            for library in libraries if arguments.project == "kernels" else [None]:
                config = compose(
                    config_name="build_config",
                    overrides=[
                        f"backend={backend}",
                        *([f"+library={library}"] if library is not None else []),
                        *overrides,
                    ],
                )
                configs.append(validate_build_config(config))

    if arguments.project == "backend":
        _compile_backends(configs, arguments, explicit_backend=explicit_backend)
    else:
        _compile_kernels(
            configs,
            arguments,
            explicit_backend=explicit_backend,
            explicit_library=explicit_library,
        )


def _selected_options(
    group: str, overrides: Sequence[Override], available: list[str]
) -> tuple[list[str], bool]:
    selection = next(
        (
            override
            for override in reversed(overrides)
            if override.key_or_group == group
        ),
        None,
    )

    if selection is None:
        return available, False
    if selection.is_delete() or selection.is_sweep_override():
        raise ValueError(f"{group} must be a single name")

    name = selection.value()
    if name is None:
        return available, False
    if not isinstance(name, str):
        raise ValueError(f"{group} must be a single name")
    if name not in available:
        raise ValueError(f"unknown {group}: {name!r}")
    return [name], True


# ===----------------------------------------------------------------------=== #
# Backend builds
# ===----------------------------------------------------------------------=== #


def _compile_backends(
    configs: Sequence[BuildConfig],
    arguments: argparse.Namespace,
    *,
    explicit_backend: bool,
) -> None:
    build_root = arguments.build_root
    compile_backend = configure_backend if arguments.configure_only else build_backend
    completed = 0

    for config in configs:
        backend = config.backend
        try:
            backend_sdk = resolve_backend_sdk(
                backend=backend.name,
                root=Path(backend.sdk_root) if backend.sdk_root is not None else None,
            )
        except BackendSDKUnavailableError as error:
            if explicit_backend:
                raise
            print(f"Skipping {backend.name}: {error}", file=sys.stderr)
            continue

        compile_backend(
            backend.name,
            backend_sdk=backend_sdk,
            build_directory=paths.backend_build_directory(backend.name, root=build_root)
            if build_root is not None
            else None,
            build_tests=arguments.build_tests,
        )
        completed += 1

    if not completed:
        raise RuntimeError("no native backends are available for compilation")


# ===----------------------------------------------------------------------=== #
# Kernel image builds
# ===----------------------------------------------------------------------=== #


def _compile_kernels(
    configs: Sequence[BuildConfig],
    arguments: argparse.Namespace,
    *,
    explicit_backend: bool,
    explicit_library: bool,
) -> None:
    llvm: LLVMToolchain | None = None
    completed = False
    requested_library: str | None = None

    for _, group in groupby(configs, key=lambda config: config.backend.name):
        choices = tuple(group)
        backend = choices[0].backend
        library_configs = _select_library_configs(choices)
        selected_library_config = choices[0].library

        if explicit_library and selected_library_config is not None:
            requested_library = selected_library_config.name

        if not library_configs:
            if explicit_backend and explicit_library:
                raise LibraryUnavailableError(
                    f"library {requested_library!r} does not support backend "
                    f"{backend.name!r}"
                )
            continue

        try:
            backend_sdk = resolve_backend_sdk(
                backend=backend.name,
                root=Path(backend.sdk_root) if backend.sdk_root is not None else None,
            )
            if llvm is None:
                llvm_config = choices[0].llvm
                llvm = resolve_llvm(
                    Path(llvm_config.root) if llvm_config.root is not None else None
                )

            device_info = _get_device_info(backend, backend_sdk=backend_sdk)
            target = resolve_target(
                backend=backend.name,
                target_triple=backend.target_triple,
                architecture=backend.architecture,
                llvm=llvm,
                device_info=device_info,
                backend_sdk=backend_sdk,
            )
        except (BackendSDKUnavailableError, TargetUnavailableError) as error:
            if explicit_backend:
                raise
            print(f"Skipping {backend.name}: {error}", file=sys.stderr)
            continue

        _compile_library_kernels(
            ResolvedLibrary("support"),
            arguments,
            llvm=llvm,
            target=target,
            backend_sdk=backend_sdk,
        )

        for library_config in library_configs:
            try:
                resolved_library = resolve_library(
                    library_config=library_config,
                    llvm=llvm,
                    target=target,
                    backend_sdk=backend_sdk,
                )
                _compile_library_kernels(
                    resolved_library,
                    arguments,
                    llvm=llvm,
                    target=target,
                    backend_sdk=backend_sdk,
                )
            except LibraryUnavailableError as error:
                if explicit_backend and explicit_library:
                    raise
                print(
                    f"Skipping {library_config.name}/{backend.name}: {error}",
                    file=sys.stderr,
                )
                continue

            completed = True

    if not completed:
        if requested_library is not None:
            raise LibraryUnavailableError(
                f"selected math library is unavailable: {requested_library}"
            )
        raise LibraryUnavailableError(
            "no library/backend combinations are available for kernel compilation"
        )


def _select_library_configs(configs: Sequence[BuildConfig]) -> list[LibraryConfig]:
    library_configs = []
    names: set[str] = set()

    for config in configs:
        library_config = config.library
        if library_config is None:
            raise ValueError("kernel compilation requires a library")
        if library_config.name in names:
            raise ValueError("selected libraries must have distinct names")
        names.add(library_config.name)

        if config.backend.name in library_config.backends:
            library_configs.append(library_config)

    return library_configs


def _get_device_info(
    backend: BackendConfig, *, backend_sdk: BackendSDK
) -> DeviceInfo | None:
    if backend.architecture is not None:
        return None

    try:
        get_backend_module(backend.name)
    except BackendModuleNotFoundError:
        build_backend(backend.name, backend_sdk=backend_sdk)

    if get_device_count(backend=backend.name) == 0:
        raise TargetUnavailableError(
            f"cannot infer an architecture for {backend.name}: "
            "no devices found; set backend.architecture"
        )
    return get_device_info(get_device(backend.device_id, backend=backend.name))


def _compile_library_kernels(
    resolved_library: ResolvedLibrary,
    arguments: argparse.Namespace,
    *,
    llvm: LLVMToolchain,
    target: CompilationTarget,
    backend_sdk: BackendSDK,
) -> None:
    compile_kernels = (
        configure_kernels
        if arguments.configure_only or arguments.tidy
        else build_kernels
    )
    build_root = arguments.build_root
    build = compile_kernels(
        resolved_library=resolved_library,
        target=target,
        llvm=llvm,
        backend_sdk=backend_sdk,
        build_directory=paths.image_build_directory(
            resolved_library.name,
            backend=target.backend,
            architecture=target.architecture,
            root=build_root,
        )
        if build_root is not None
        else None,
        build_tests=arguments.build_tests,
    )

    if arguments.tidy:
        build_directory = cast(CMakeBuild, build).build_directory
        database = json.loads(
            (build_directory / "compile_commands.json").read_text(encoding="utf-8")
        )
        sources = sorted(
            {abspath(Path(entry["directory"]) / entry["file"]) for entry in database}
        )
        if sources:
            run_tool(
                ["clang-tidy", "-quiet", "-p", build_directory, *sources],
                stream=True,
                timeout=None,
            )


if __name__ == "__main__":
    main()
