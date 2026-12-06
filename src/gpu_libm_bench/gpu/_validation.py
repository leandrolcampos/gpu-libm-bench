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

"""Validation for arguments to the GPU API."""

from operator import index
from typing import SupportsIndex, cast

import numpy as np
from numpy.typing import DTypeLike

from gpu_libm_bench.types import Scalar


def normalize_integer(value: object, *, message: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(message)
    try:
        return index(cast("SupportsIndex", value))
    except TypeError as error:
        raise TypeError(message) from error


def normalize_buffer_dtype(dtype: DTypeLike) -> np.dtype[Scalar]:
    resolved = np.dtype(dtype)
    if resolved.kind not in "biufc" or not resolved.isnative:
        raise TypeError(
            f"device buffers require a native numeric dtype, got {resolved}"
        )
    return cast("np.dtype[Scalar]", resolved)
