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

"""Independent-call throughput benchmarks."""

from ._analysis import ThroughputResult, analyze
from ._benchmark import ThroughputBenchmark
from ._calibration import ThroughputCalibration
from ._config_validation import validate_throughput_config
from ._measurement import ThroughputCollector, ThroughputMeasurement
from ._runner import ThroughputDeadlineExceeded
from ._stationarity import (
    ThroughputContrastResult,
    ThroughputStationarityResult,
    ThroughputStationarityStatus,
)

__all__ = [
    "ThroughputBenchmark",
    "ThroughputCalibration",
    "ThroughputCollector",
    "ThroughputContrastResult",
    "ThroughputDeadlineExceeded",
    "ThroughputMeasurement",
    "ThroughputResult",
    "ThroughputStationarityResult",
    "ThroughputStationarityStatus",
    "analyze",
    "validate_throughput_config",
]
