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

"""Input generators and batches for mathematical functions."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass
from operator import index
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .configs import (
    DistributionConfig,
    InputGeneratorConfig,
    RandomGeneratorConfig,
    SignatureConfig,
)
from .distributions import Distribution
from .types import FloatType, Scalar


@dataclass(frozen=True, slots=True)
class InputBatch:
    domain: str
    inputs: dict[str, NDArray[Scalar]]

    def __post_init__(self) -> None:
        if not self.inputs:
            raise ValueError("InputBatch must contain at least one input")

        size: int | None = None
        for name, values in self.inputs.items():
            if not isinstance(values, np.ndarray):
                raise TypeError(f"InputBatch input {name!r} must be a NumPy array")
            if values.ndim != 1:
                raise ValueError(
                    f"InputBatch input {name!r} must be a one-dimensional array"
                )
            if size is not None and values.size != size:
                raise ValueError("InputBatch inputs must have the same length")
            size = values.size

    def __getitem__(self, key: slice) -> "InputBatch":
        if not isinstance(key, slice):
            raise TypeError("InputBatch indices must be slices")

        return InputBatch(
            domain=self.domain,
            inputs={name: values[key] for name, values in self.inputs.items()},
        )

    @property
    def size(self) -> int:
        return len(next(iter(self.inputs.values())))


class InputGenerator(ABC):
    @staticmethod
    def from_config(
        config: InputGeneratorConfig,
        signature: SignatureConfig,
        **kwargs: Any,
    ) -> "InputGenerator":
        if config.name == "random":
            return RandomGenerator.from_config(config, signature, **kwargs)
        raise ValueError(f"unknown input generator: {config.name!r}")

    @abstractmethod
    def __str__(self) -> str: ...

    @property
    @abstractmethod
    def domain(self) -> str: ...

    @abstractmethod
    def batches(
        self,
        batch_size: int,
        *,
        num_batches: int | None = None,
    ) -> Iterator[InputBatch]: ...

    def batch(self, batch_size: int) -> InputBatch:
        return next(self.batches(batch_size, num_batches=1))

    @abstractmethod
    def spawn(self, num_generators: int) -> tuple["InputGenerator", ...]: ...


class RandomGenerator(InputGenerator):
    def __init__(
        self,
        distributions: Mapping[str, Distribution[Scalar]],
        *,
        domain: str,
        rng: np.random.Generator,
    ) -> None:
        if not distributions:
            raise ValueError("at least one input distribution is required")

        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a NumPy Generator")

        self._domain = domain
        self._distributions = dict(distributions)

        self._rng = deepcopy(rng)
        input_names = sorted(self._distributions)
        self._input_rngs = dict(
            zip(input_names, rng.spawn(len(input_names)), strict=True)
        )

    @staticmethod
    def from_config(
        config: InputGeneratorConfig,
        signature: SignatureConfig,
        **kwargs: Any,
    ) -> "RandomGenerator":
        if not isinstance(config, RandomGeneratorConfig):
            raise ValueError("random input generation requires RandomGeneratorConfig")

        distributions = _distributions_from_config(signature, config.inputs)
        return RandomGenerator(distributions, **kwargs)

    def __str__(self) -> str:
        return "\n".join(
            f"{name}: {distribution}"
            for name, distribution in self._distributions.items()
        )

    @property
    def domain(self) -> str:
        return self._domain

    def batches(
        self,
        batch_size: int,
        *,
        num_batches: int | None = None,
    ) -> Iterator[InputBatch]:
        batch_size = _normalize_positive_integer(batch_size, "batch_size")
        if num_batches is not None:
            num_batches = _normalize_positive_integer(num_batches, "num_batches")
        return self._generate_batches(batch_size, num_batches)

    def spawn(self, num_generators: int) -> tuple["RandomGenerator", ...]:
        num_generators = _normalize_positive_integer(num_generators, "num_generators")
        return tuple(
            RandomGenerator(self._distributions, domain=self._domain, rng=child_rng)
            for child_rng in deepcopy(self._rng).spawn(num_generators)
        )

    def _generate_batches(
        self, batch_size: int, num_batches: int | None
    ) -> Iterator[InputBatch]:
        input_rngs = deepcopy(self._input_rngs)
        produced = 0
        while num_batches is None or produced < num_batches:
            yield InputBatch(
                domain=self._domain,
                inputs={
                    name: distribution(input_rngs[name], batch_size)
                    for name, distribution in self._distributions.items()
                },
            )
            produced += 1


def _distributions_from_config(
    signature: SignatureConfig, parameters: Mapping[str, DistributionConfig]
) -> dict[str, Distribution[Scalar]]:
    input_dtypes: dict[str, FloatType] = {
        "float": np.float32,
        "double": np.float64,
        "_Float16": np.float16,
    }
    arguments = [
        argument for argument in signature.arguments if argument.role == "input"
    ]

    distributions: dict[str, Distribution[Scalar]] = {}
    for argument in arguments:
        try:
            dtype = input_dtypes[argument.type]
        except KeyError as error:
            raise ValueError(
                f"unsupported input type {argument.type!r} for input {argument.name!r}"
            ) from error

        try:
            distributions[argument.name] = Distribution.from_config(
                parameters[argument.name], dtype=dtype
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"input {argument.name!r}: {error}") from error

    return distributions


def _normalize_positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        value = index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value
