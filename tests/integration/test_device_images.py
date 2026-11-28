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
from pathlib import Path
from typing import Any

import pytest

from gpu_libm_bench.compiler import paths
from gpu_libm_bench.compiler._commands import run_tool
from gpu_libm_bench.compiler.images import resolve_device_image
from gpu_libm_bench.compiler.targets import CompilationTarget
from gpu_libm_bench.compiler.toolchains import LLVMToolchain, resolve_llvm
from gpu_libm_bench.configs import load_library_config
from gpu_libm_bench.devices import DeviceImage
from gpu_libm_bench.kernels import KernelKind, KernelRequest

pytestmark = pytest.mark.images


@pytest.fixture(scope="module")
def compiled_image() -> tuple[DeviceImage, LLVMToolchain, dict[str, Any]]:
    configured = os.environ.get("GPU_LIBM_BENCH_DEVICE_IMAGE")
    if configured is not None:
        image_path = Path(configured).resolve()
    else:
        root = paths.images_build_root()
        candidates = list(root.glob("cuda/*/llvm-libm/math.cubin"))
        if len(candidates) != 1:
            pytest.fail(
                "Build a device image or set GPU_LIBM_BENCH_DEVICE_IMAGE to select one."
            )
        image_path = candidates[0]

    metadata = json.loads(image_path.with_suffix(".manifest.json").read_text())
    target = CompilationTarget(
        metadata["backend"], metadata["target_triple"], metadata["architecture"]
    )
    image = resolve_device_image(
        metadata["library"], target=target, image_path=image_path
    )
    llvm = resolve_llvm(Path(metadata["llvm_root"]))

    return image, llvm, metadata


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
    _, _, metadata = compiled_image
    for function, (native_symbol, compile_command) in unlinked_functions.items():
        command = [
            *compile_command,
            *metadata["link_options"],
            "-o",
            str(tmp_path / f"{function}.cubin"),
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
