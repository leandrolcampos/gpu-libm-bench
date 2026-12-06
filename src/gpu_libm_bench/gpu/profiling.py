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

"""Device timer information and kernel profiling metrics and results."""

from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class TimerInfo:
    source: str
    counter_bits: int
    frequency_hz: int

    def __post_init__(self) -> None:
        if self.frequency_hz <= 0:
            raise ValueError("timer frequency must be positive")

    def to_ns(self, ticks: NDArray[np.uint64]) -> NDArray[np.float64]:
        return ticks.astype(np.float64) * (1_000_000_000 / self.frequency_hz)


class KernelMetric(Enum):
    CLOCK_FREQUENCY = auto()
    DURATION = auto()


@dataclass(frozen=True, slots=True, kw_only=True)
class KernelProfile:
    clock_frequency_hz: float | None = None
    duration_ms: float | None = None

    def __post_init__(self) -> None:
        if self.clock_frequency_hz is not None and (
            not isfinite(self.clock_frequency_hz) or self.clock_frequency_hz <= 0.0
        ):
            raise ValueError("clock_frequency_hz must be finite and positive")

        if self.duration_ms is not None and (
            not isfinite(self.duration_ms) or self.duration_ms < 0.0
        ):
            raise ValueError("duration_ms must be finite and nonnegative")
