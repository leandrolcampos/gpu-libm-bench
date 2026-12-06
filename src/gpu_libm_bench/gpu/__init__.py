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

"""GPU devices, execution streams, and their resources."""

from .device import (
    Device,
    DeviceAttribute,
    DeviceInfo,
    LaunchLimits,
    get_device,
    get_device_count,
    get_device_info,
    get_supported_backends,
)
from .launch import LaunchConfig
from .memory import DeviceBuffer
from .module import DeviceKernel, DeviceModule, KernelAttribute
from .profiling import KernelMetric, KernelProfile, TimerInfo
from .stream import DeviceStream

__all__ = [
    "Device",
    "DeviceAttribute",
    "DeviceBuffer",
    "DeviceInfo",
    "DeviceKernel",
    "DeviceModule",
    "DeviceStream",
    "KernelAttribute",
    "KernelMetric",
    "KernelProfile",
    "LaunchConfig",
    "LaunchLimits",
    "TimerInfo",
    "get_device",
    "get_device_count",
    "get_device_info",
    "get_supported_backends",
]
