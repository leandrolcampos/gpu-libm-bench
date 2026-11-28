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

"""Math library resolution across compilation targets."""

import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from gpu_libm_bench.backends import Backend
from gpu_libm_bench.configs import LibraryConfig

from ._commands import run_tool
from .targets import CompilationTarget
from .toolchains import BackendSDK, CUDAToolkit, LLVMToolchain

# ===----------------------------------------------------------------------=== #
# Library resolution
# ===----------------------------------------------------------------------=== #


@dataclass(frozen=True, slots=True)
class ResolvedLibrary:
    name: str
    bitcode_path: Path | None = None
    bindings: tuple[tuple[str, str], ...] = ()
    nvvm_reflect: tuple[tuple[str, int], ...] = ()


class LibraryUnavailableError(RuntimeError):
    pass


class BitcodeNotFoundError(LibraryUnavailableError):
    pass


def resolve_library(
    *,
    library_config: LibraryConfig,
    llvm: LLVMToolchain,
    target: CompilationTarget,
    backend_sdk: BackendSDK,
) -> ResolvedLibrary:
    bitcode_finders = {
        "llvm-libm": partial(_find_llvm_libm_bitcode, llvm, target),
        "libdevice": partial(_find_libdevice_bitcode, backend_sdk),
    }
    name = library_config.name
    find_bitcode = bitcode_finders.get(name)
    if find_bitcode is None:
        raise ValueError(f"unsupported library: {name!r}")

    bitcode_config = library_config.backends.get(target.backend)
    if bitcode_config is None:
        raise LibraryUnavailableError(
            f"library {name!r} does not declare support for "
            f"backend {target.backend.value!r}"
        )

    if target.backend == Backend.CUDA:
        _validate_nvvm_reflect(library_config)

    bitcode_path = bitcode_config.bitcode_path
    path = find_bitcode() if bitcode_path is None else Path(bitcode_path)
    path = path.expanduser().resolve()

    bindings = tuple(
        (function, library_config.symbol_for(function))
        for function in sorted(library_config.functions)
    )

    accepted_triples: tuple[str, ...] = (target.target_triple,)
    if name == "libdevice" and target.target_triple == "nvptx64-nvidia-cuda":
        # libdevice bitcode uses nvptx64-nvidia-gpulibs or nvptx-unknown-unknown
        # triple (before CUDA-10.x) and is compatible with all NVPTX variants.
        accepted_triples += ("nvptx64-nvidia-gpulibs", "nvptx-unknown-unknown")

    _validate_bitcode(
        path, llvm=llvm, accepted_triples=accepted_triples, bindings=bindings
    )

    nvvm_reflect = (
        _resolve_nvvm_reflect(library_config, llvm, target)
        if target.backend == Backend.CUDA
        else ()
    )
    return ResolvedLibrary(name, path, bindings, nvvm_reflect)


# ===----------------------------------------------------------------------=== #
# Bitcode discovery and validation
# ===----------------------------------------------------------------------=== #


def _find_llvm_libm_bitcode(llvm: LLVMToolchain, target: CompilationTarget) -> Path:
    candidates = [
        directory / target.target_triple / "libm.bc" for directory in llvm.library_dirs
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(path) for path in candidates)
    raise BitcodeNotFoundError(
        f"LLVM-libm bitcode was not found. Searched: {searched}. "
        "Provide an explicit bitcode_path for a custom installation"
    )


def _find_libdevice_bitcode(backend_sdk: BackendSDK) -> Path:
    if not isinstance(backend_sdk, CUDAToolkit):
        raise ValueError("libdevice requires a CUDA Toolkit")
    return backend_sdk.root / "nvvm" / "libdevice" / "libdevice.10.bc"


def _validate_bitcode(
    path: Path,
    *,
    llvm: LLVMToolchain,
    accepted_triples: tuple[str, ...],
    bindings: tuple[tuple[str, str], ...],
) -> None:
    if not path.is_file():
        raise BitcodeNotFoundError(f"library bitcode was not found: {path}")

    ir = run_tool([llvm.llvm_dis, path, "-o", "-"])
    triple = re.search(r'^target triple = "([^"]+)"', ir, re.MULTILINE)
    if triple is None:
        raise ValueError(f"bitcode {path} does not declare a target triple")
    actual = triple.group(1)
    if actual not in accepted_triples:
        expected = " or ".join(repr(triple) for triple in accepted_triples)
        raise LibraryUnavailableError(
            f"bitcode {path} has target triple {actual!r}; expected {expected}"
        )

    if not bindings:
        return

    output = run_tool(
        [
            llvm.llvm_nm,
            "--defined-only",
            "--extern-only",
            "--just-symbol-name",
            path,
        ]
    )
    symbols = set(output.splitlines())
    missing = [
        f"{name} -> {symbol}" for name, symbol in bindings if symbol not in symbols
    ]
    if missing:
        raise LibraryUnavailableError(
            f"bitcode {path} does not define symbols for bindings: {', '.join(missing)}"
        )


# ===----------------------------------------------------------------------=== #
# NVVM reflection
# ===----------------------------------------------------------------------=== #


def _validate_nvvm_reflect(library_config: LibraryConfig) -> None:
    symbols: set[str] = set()
    for name, entry in library_config.nvvm_reflect.items():
        if not name.strip():
            raise ValueError("nvvm_reflect name must not be empty")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry.symbol):
            raise ValueError(
                f"nvvm_reflect symbol {entry.symbol!r} must be a C identifier"
            )
        if entry.symbol in symbols:
            raise ValueError(f"duplicate nvvm_reflect symbol: {entry.symbol!r}")
        symbols.add(entry.symbol)

        value = entry.value
        if value is not None and not (
            isinstance(value, int) and 0 <= value <= 0xFFFFFFFF
        ):
            raise ValueError(
                f"{entry.symbol} expects a boolean or an unsigned 32-bit integer"
            )


def _resolve_nvvm_reflect(
    library: LibraryConfig, llvm: LLVMToolchain, target: CompilationTarget
) -> tuple[tuple[str, int], ...]:
    resolved = []
    for entry in library.nvvm_reflect.values():
        value = entry.value
        if value is None:
            if library.name != "libdevice" or entry.symbol != "__CUDA_ARCH":
                raise ValueError(
                    f"cannot derive nvvm_reflect symbol {entry.symbol!r} from the "
                    f"target for library {library.name!r}; provide an explicit value"
                )
            value = _read_cuda_arch(llvm, target)
        resolved.append((entry.symbol, int(value)))
    return tuple(sorted(resolved))


def _read_cuda_arch(llvm: LLVMToolchain, target: CompilationTarget) -> int:
    macros = run_tool(
        [
            llvm.clang,
            f"--target={target.target_triple}",
            f"-march={target.architecture}",
            "-nogpulib",
            "-dM",
            "-E",
            "-x",
            "c++",
            "/dev/null",
        ]
    )

    match = re.search(r"^#define __CUDA_ARCH__ ([0-9]+)$", macros, re.MULTILINE)
    if match is None or int(match[1]) > 0xFFFFFFFF:
        raise ValueError(
            f"invalid or missing __CUDA_ARCH__ for {target.architecture!r}"
        )
    return int(match[1])
