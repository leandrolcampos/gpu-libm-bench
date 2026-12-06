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

"""Throttle detection and recovery policy for GPU benchmarks."""

from dataclasses import dataclass
from math import isfinite

from gpu_libm_bench.configs import ThrottleConfig
from gpu_libm_bench.devices import DeviceInfo


@dataclass(frozen=True, slots=True)
class ThrottlePolicy:
    min_clock_ratio: float = 0.0
    initial_delay_s: float = 0.0

    def __post_init__(self) -> None:
        if not isfinite(self.min_clock_ratio) or not (
            0.0 <= self.min_clock_ratio <= 1.0
        ):
            raise ValueError("min_clock_ratio must be between 0 and 1")
        if not isfinite(self.initial_delay_s) or self.initial_delay_s < 0.0:
            raise ValueError("initial_delay_s must be finite and nonnegative")

    @classmethod
    def from_config(cls, config: ThrottleConfig) -> "ThrottlePolicy":
        return cls(
            min_clock_ratio=config.min_clock_ratio,
            initial_delay_s=config.initial_delay_s,
        )

    def minimum_clock_hz(self, device_info: DeviceInfo) -> float:
        if self.min_clock_ratio == 0.0:
            return 0.0
        default = device_info.default_clock_frequency_hz
        if default <= 0:
            raise ValueError(
                "throttle detection requires a positive default clock frequency"
            )
        return self.min_clock_ratio * default

    @staticmethod
    def recovery_delay_s(delay_s: float, consecutive_discards: int) -> float:
        if consecutive_discards >= 4:
            return delay_s + min(1.5 * delay_s, 0.5)
        return delay_s


def format_discard_summary(
    *, throttled_discards: int, unavailable_discards: int, min_clock_hz: float
) -> str | None:
    parts = []
    if throttled_discards:
        launches = "launch" if throttled_discards == 1 else "launches"
        parts.append(
            f"discarded {throttled_discards} {launches} with GPU clock "
            f"below {min_clock_hz / 1e9:g} GHz"
        )
    if unavailable_discards:
        launches = "launch" if unavailable_discards == 1 else "launches"
        parts.append(
            f"discarded {unavailable_discards} {launches} because the GPU clock "
            "was unavailable"
        )
    return ", ".join(parts) if parts else None
