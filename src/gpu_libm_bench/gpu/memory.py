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

"""Typed device memory resources."""

from typing import TYPE_CHECKING, Generic, TypeVar, cast

import numpy as np
from numpy.typing import DTypeLike

from gpu_libm_bench.types import Scalar

if TYPE_CHECKING:
    from gpu_libm_bench.backends import NativeDeviceBuffer


T = TypeVar("T", bound=Scalar)


class DeviceBuffer(Generic[T]):  # noqa: UP046 -- Keep the scalar type invariant.
    def __init__(self, native: "NativeDeviceBuffer", dtype: np.dtype[T]) -> None:
        self._native = native
        self._dtype = dtype

    @property
    def num_elements(self) -> int:
        return self.num_bytes // self.dtype.itemsize

    @property
    def dtype(self) -> np.dtype[T]:
        return self._dtype

    @property
    def num_bytes(self) -> int:
        return self._native.num_bytes

    @property
    def size(self) -> int:
        # Preserve the legacy name until the consumers migrate in stage 7.
        return self.num_elements


def _buffer_dtype(dtype: DTypeLike) -> np.dtype[Scalar]:
    resolved = np.dtype(dtype)
    if resolved.kind not in "biufc" or not resolved.isnative:
        raise TypeError(
            f"device buffers require a native numeric dtype, got {resolved}"
        )
    return cast("np.dtype[Scalar]", resolved)
