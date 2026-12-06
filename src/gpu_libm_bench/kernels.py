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

"""Kernel identities and launch argument contracts."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .configs import FunctionConfig, SignatureConfig

_FLOAT_STORAGE_DTYPES = {
    "float16": "uint16",
    "float32": "uint32",
    "float64": "uint64",
}


class KernelKind(StrEnum):
    EVALUATION = "evaluation"
    LATENCY = "latency"
    THROUGHPUT = "throughput"

    @property
    def unroll_factors(self) -> tuple[int, ...]:
        if self in {KernelKind.LATENCY, KernelKind.THROUGHPUT}:
            return (1, 2, 4, 8)
        return ()


@dataclass(frozen=True, slots=True)
class KernelRequest:
    library: str
    function: str
    kind: KernelKind
    unroll_factor: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.kind.unroll_factors:
            if (
                type(self.unroll_factor) is not int
                or self.unroll_factor not in self.kind.unroll_factors
            ):
                raise ValueError(
                    f"{self.kind.value} unroll_factor must be 1, 2, 4, or 8"
                )
        elif self.unroll_factor is not None:
            raise ValueError(
                "unroll_factor is only supported for latency and throughput kernels"
            )

    @property
    def symbol(self) -> str:
        name = f"{self.function}{self.kind.value.capitalize()}"
        if self.unroll_factor is not None:
            return f"{name}{self.unroll_factor}"
        return name


@dataclass(frozen=True, slots=True)
class KernelArgument:
    name: str
    dtype: str
    is_pointer: bool


@dataclass(frozen=True, slots=True)
class KernelSpec:
    arguments: tuple[KernelArgument, ...]

    @staticmethod
    def from_config(config: "FunctionConfig", *, kind: KernelKind) -> "KernelSpec":
        if kind is KernelKind.EVALUATION:
            return _evaluation_spec(config.signature)
        if kind is KernelKind.LATENCY:
            return _latency_spec(config.signature)
        if kind is KernelKind.THROUGHPUT:
            return _throughput_spec(config.signature)
        raise ValueError(f"unsupported kernel kind: {kind!r}")


def _evaluation_spec(signature: "SignatureConfig") -> KernelSpec:
    output_dtype, arguments = _process_signature(signature)

    return KernelSpec(
        (
            KernelArgument("batch_size", "uint64", False),
            KernelArgument("output", output_dtype, True),
        )
        + arguments
    )


def _latency_spec(signature: "SignatureConfig") -> KernelSpec:
    output_dtype, arguments = _process_signature(signature)
    storage_dtype = _FLOAT_STORAGE_DTYPES[output_dtype]

    return KernelSpec(
        (
            KernelArgument("num_passes", "uint32", False),
            KernelArgument("chain_length", "uint32", False),
            KernelArgument("batch_size", "uint64", False),
            KernelArgument("mask", storage_dtype, True),
            KernelArgument("elapsed_ticks", "uint64", True),
            KernelArgument("output", storage_dtype, True),
        )
        + arguments
    )


def _throughput_spec(signature: "SignatureConfig") -> KernelSpec:
    output_dtype, arguments = _process_signature(
        signature, require_matching_first=False
    )
    if output_dtype not in _FLOAT_STORAGE_DTYPES:
        raise ValueError("throughput kernels require a floating-point return value")

    return KernelSpec(
        (
            KernelArgument("num_passes", "uint32", False),
            KernelArgument("mask", "uint32", False),
            KernelArgument("batch_size", "uint64", False),
            KernelArgument("checksums", _FLOAT_STORAGE_DTYPES[output_dtype], True),
        )
        + arguments
    )


def _process_signature(
    signature: "SignatureConfig", *, require_matching_first: bool = True
) -> tuple[str, tuple[KernelArgument, ...]]:
    # Supports powers, exponentials, logarithms, and trigonometric functions,
    # except the sincos family (sincos, sincosf, sincosf16).
    if not signature.arguments:
        raise ValueError("signature must declare at least one argument")

    first = signature.arguments[0]
    first_type = first.type.strip()
    if require_matching_first and (
        first.role != "input" or first_type not in {"_Float16", "float", "double"}
    ):
        raise ValueError(
            "first signature argument must be a scalar _Float16, float, or double input"
        )

    return_type = signature.return_type.strip()
    if return_type == "void" or any(
        argument.role != "input" for argument in signature.arguments
    ):
        raise ValueError("kernels require a return value and scalar input arguments")
    if require_matching_first and return_type != first_type:
        raise ValueError("return type must match the first input type")

    return (
        _scalar_dtype(return_type),
        tuple(
            KernelArgument(argument.name, _scalar_dtype(argument.type.strip()), True)
            for argument in signature.arguments
        ),
    )


def _scalar_dtype(type_name: str) -> str:
    scalar_dtypes = {
        "_Float16": "float16",
        "float": "float32",
        "double": "float64",
        "int": "int32",
    }
    try:
        return scalar_dtypes[type_name]
    except KeyError as error:
        raise ValueError(
            f"unsupported scalar type in kernel spec: {type_name!r}"
        ) from error
