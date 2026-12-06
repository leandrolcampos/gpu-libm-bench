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

"""Backend identities and native backend loading."""

from typing import TYPE_CHECKING

from ._identity import Backend
from ._loading import (
    BackendModuleNotFoundError,
    get_backend_module,
    resolve_profiling_image,
)

if TYPE_CHECKING:
    from . import _native  # pyright: ignore[reportMissingModuleSource]

    NativeBackendModule = _native.NativeBackendModule
    NativeDevice = _native.Device
    NativeDeviceBuffer = _native.DeviceBuffer
    NativeDeviceKernel = _native.DeviceKernel
    NativeDeviceModule = _native.DeviceModule
    NativeDeviceStream = _native.DeviceStream

__all__ = [
    "Backend",
    "BackendModuleNotFoundError",
    "get_backend_module",
    "resolve_profiling_image",
]
