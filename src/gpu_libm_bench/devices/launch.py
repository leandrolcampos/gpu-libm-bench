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

"""GPU kernel launch configurations."""

from dataclasses import dataclass
from itertools import islice
from operator import index

import numpy as np

_UINT32_MAX = (1 << 32) - 1


@dataclass(frozen=True, slots=True, kw_only=True)
class LaunchConfig:
    grid_dim: tuple[int, int, int] = (1, 1, 1)
    block_dim: tuple[int, int, int] = (1, 1, 1)
    dynamic_shared_memory_bytes: int = 0

    def __post_init__(self) -> None:
        for name, dimensions in (
            ("grid_dim", self.grid_dim),
            ("block_dim", self.block_dim),
        ):
            if isinstance(dimensions, (str, bytes)):
                raise TypeError(f"{name} dimensions must be integers")
            try:
                raw = tuple(islice(dimensions, 4))
            except TypeError as error:
                raise TypeError(f"{name} dimensions must be integers") from error

            if len(raw) != 3:
                raise ValueError(f"{name} must have exactly three dimensions")

            normalized = tuple(
                _normalize_integer(dimension, f"{name} dimensions must be integers")
                for dimension in raw
            )

            if any(dimension <= 0 for dimension in normalized):
                raise ValueError(f"{name} dimensions must be positive")

            if any(dimension > _UINT32_MAX for dimension in normalized):
                raise ValueError(f"{name} dimensions must fit in uint32")

            object.__setattr__(self, name, normalized)

        dynamic_shared_memory_bytes = _normalize_integer(
            self.dynamic_shared_memory_bytes,
            "dynamic_shared_memory_bytes must be an integer",
        )
        if dynamic_shared_memory_bytes < 0:
            raise ValueError("dynamic_shared_memory_bytes must be nonnegative")

        object.__setattr__(
            self, "dynamic_shared_memory_bytes", dynamic_shared_memory_bytes
        )


def _normalize_integer(value: object, message: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(message)
    try:
        return index(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(message) from error
