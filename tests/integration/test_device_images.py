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

"""Integration tests for device image builds and math library linkage."""

import json
import os
import re
import shlex
import subprocess
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from gpu_libm_bench.compiler._commands import run_tool
from gpu_libm_bench.compiler.images import build_kernels, resolve_device_image
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.compiler.toolchains import LLVMToolchain, resolve_llvm
from gpu_libm_bench.configs import load_library_config
from gpu_libm_bench.devices import DeviceImage
from gpu_libm_bench.kernels import KernelKind, KernelRequest

pytestmark = pytest.mark.images


def _image_cases() -> list:
    configured = os.environ.get("GPU_LIBM_BENCH_DEVICE_IMAGE")
    if configured is not None:
        return [pytest.param(Path(configured).resolve(), id="configured-image")]

    library_names = sorted(
        resource.name.removesuffix(".yaml")
        for resource in files("gpu_libm_bench.configs.yaml")
        .joinpath("library")
        .iterdir()
        if resource.is_file() and resource.name.endswith(".yaml")
    )
    return [
        pytest.param((library, backend), id=f"{library}-{backend}")
        for library in library_names
        for backend in sorted(load_library_config(library).backends)
    ]


@pytest.fixture(scope="module", params=_image_cases())
def compiled_image(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    prepare_image_build,
) -> tuple[DeviceImage, LLVMToolchain, dict[str, Any]]:
    case = request.param
    if isinstance(case, Path):
        metadata = json.loads(case.with_suffix(".manifest.json").read_text())
        target = CompilationTarget(
            metadata["backend"], metadata["target_triple"], metadata["architecture"]
        )
        image = resolve_device_image(
            metadata["library"], target=target, image_path=case
        )
        return image, resolve_llvm(Path(metadata["llvm_root"])), metadata

    library, backend = case
    options = prepare_image_build(backend, library)
    image = build_kernels(
        **options, build_directory=tmp_path_factory.mktemp(f"{library}-{backend}")
    )
    assert image.manifest_path is not None
    metadata = json.loads(image.manifest_path.read_text())
    return image, options["llvm"], metadata


@pytest.fixture(scope="module")
def unlinked_functions(
    compiled_image: tuple[DeviceImage, LLVMToolchain, dict[str, Any]],
) -> dict[str, tuple[str, list[str]]]:
    image, _, metadata = compiled_image
    assert image.functions
    library = load_library_config(image.library)
    database = json.loads(Path(metadata["compile_commands"]).read_text())
    commands = {Path(entry["file"]): entry["command"] for entry in database}
    sources = {
        Path(source).stem.lower(): Path(source) for source in metadata["sources"]
    }
    return {
        function: (
            library.symbol_for(function),
            _without_library_bitcode(shlex.split(commands[sources[function]])),
        )
        for function in image.functions
    }


def _without_library_bitcode(arguments: list[str]) -> list[str]:
    command = []
    index = 0
    while index < len(arguments):
        if arguments[index : index + 3] == [
            "-Xclang",
            "-mlink-builtin-bitcode",
            "-Xclang",
        ]:
            index += 4
        elif arguments[index] == "-o":
            index += 2
        elif arguments[index] == "-c":
            index += 1
        else:
            command.append(arguments[index])
            index += 1

    return command


def test_kernel_wrappers_call_the_configured_math_symbol(
    compiled_image: tuple[DeviceImage, LLVMToolchain, dict[str, Any]],
    unlinked_functions: dict[str, tuple[str, list[str]]],
    tmp_path: Path,
) -> None:
    image, _, _ = compiled_image
    for function, (native_symbol, command) in unlinked_functions.items():
        raw = tmp_path / f"{function}.ll"
        run_tool([*command, "-S", "-emit-llvm", "-o", raw])

        raw_ir = raw.read_text()
        for request in _kernel_requests(image.library, function):
            wrapper = re.search(
                rf"^define\b[^\n]*@{re.escape(request.symbol)}\([^\n]*\n(.*?)^}}",
                raw_ir,
                re.MULTILINE | re.DOTALL,
            )
            assert wrapper is not None, request.symbol
            assert re.search(
                rf"\bcall\b[^\n]*@{re.escape(native_symbol)}\(", wrapper[1]
            ), request.symbol


def test_linking_fails_without_the_configured_math_library(
    compiled_image: tuple[DeviceImage, LLVMToolchain, dict[str, Any]],
    unlinked_functions: dict[str, tuple[str, list[str]]],
    tmp_path: Path,
) -> None:
    image, _, metadata = compiled_image
    function = min(unlinked_functions)
    native_symbol, compile_command = unlinked_functions[function]
    command = [
        *compile_command,
        *metadata["link_options"],
        "-o",
        str(tmp_path / f"{function}{image.image_path.suffix}"),
    ]
    result = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode != 0, function
    assert re.search(
        rf"(?:undefined|unresolved)[^\n]*\b{re.escape(native_symbol)}\b",
        result.stderr,
        re.I,
    ), result.stderr


def test_device_image_targets_configured_architecture_and_exports_kernels(
    compiled_image: tuple[DeviceImage, LLVMToolchain, dict[str, Any]],
) -> None:
    image, llvm, metadata = compiled_image
    symbols = run_tool(
        [
            llvm.llvm_nm,
            "--defined-only",
            "--extern-only",
            "--just-symbol-name",
            image.image_path,
        ]
    ).splitlines()

    ptx = Path(metadata["ptx"]).read_text()
    assert re.search(
        rf"^\.target {re.escape(image.target.architecture)}(?:,|\s|$)",
        ptx,
        re.MULTILINE,
    )

    assert image.functions
    for function in image.functions:
        for request in _kernel_requests(image.library, function):
            assert request.symbol in symbols
            assert re.search(
                rf"\.visible\s+\.entry\s+{re.escape(request.symbol)}\(", ptx
            )

    cuobjdump = Path(metadata["sdk_root"]) / "bin" / "cuobjdump"
    dump = run_tool([cuobjdump, "--dump-sass", image.image_path])
    assert f"code for {image.target.architecture}" in dump


def _kernel_requests(library: str, function: str) -> list[KernelRequest]:
    return [
        KernelRequest(library, function, kind, unroll_factor=factor)
        for kind in KernelKind
        for factor in kind.unroll_factors or (None,)
    ]
