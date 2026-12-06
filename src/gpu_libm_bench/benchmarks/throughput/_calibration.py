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

"""Calibrated reference workload for throughput confirmation."""

from dataclasses import dataclass

from ._planning import ThroughputLaunchPlan
from ._runner import BATCH_SIZE_MAX, NUM_PASSES_MAX


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputCalibration:
    launch_plan: ThroughputLaunchPlan
    num_passes: int

    def __post_init__(self) -> None:
        if (
            type(self.num_passes) is not int
            or not 1 <= self.num_passes <= NUM_PASSES_MAX
        ):
            raise ValueError(
                f"num_passes must be an integer in [1, {NUM_PASSES_MAX}] "
                f"(got {self.num_passes!r})"
            )
        if self.batch_size > BATCH_SIZE_MAX:
            raise ValueError(
                f"batch_size ({self.batch_size}) exceeds the throughput kernel limit "
                f"({BATCH_SIZE_MAX})"
            )

    @property
    def batch_size(self) -> int:
        return self.launch_plan.batch_size
