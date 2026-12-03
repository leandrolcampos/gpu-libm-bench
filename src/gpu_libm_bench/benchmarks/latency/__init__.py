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

"""Dependent-call latency benchmarks."""

from ._analysis import LatencyResult, analyze
from ._benchmark import LatencyBenchmark
from ._calibration import LatencyCalibration
from ._config_validation import validate_latency_config
from ._dependency_cost import (
    DependencyCostEstimate,
    estimate_dependency_cost,
    get_identity_function_name,
)
from ._measurement import LatencyCollector, LatencyMeasurement
from ._observations import DependencyCostDiscount
from ._runner import LatencyDeadlineExceeded
from ._stationarity import (
    LatencyContrastResult,
    LatencyStationarityChecker,
    LatencyStationarityResult,
    LatencyStationarityStatus,
)

__all__ = [
    "DependencyCostDiscount",
    "DependencyCostEstimate",
    "LatencyBenchmark",
    "LatencyCalibration",
    "LatencyCollector",
    "LatencyContrastResult",
    "LatencyDeadlineExceeded",
    "LatencyMeasurement",
    "LatencyResult",
    "LatencyStationarityChecker",
    "LatencyStationarityResult",
    "LatencyStationarityStatus",
    "analyze",
    "estimate_dependency_cost",
    "get_identity_function_name",
    "validate_latency_config",
]
