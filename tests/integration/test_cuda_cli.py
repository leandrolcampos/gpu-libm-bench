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

"""Integration tests for CUDA experiments through the command-line interface."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cuda, pytest.mark.execution]


@pytest.mark.parametrize(
    ("function", "signature", "metric"),
    [
        ("expf", "float expf(float x)", "latency"),
        ("hypotf", "float hypotf(float x, float y)", "latency"),
        ("expf", "float expf(float x)", "throughput"),
    ],
)
def test_cli_prints_experiment_results_and_optional_details(
    tmp_path: Path, function: str, signature: str, metric: str
) -> None:
    executable = Path(sys.executable).with_name("gpu-libm-bench")
    arguments = [
        executable,
        f"function={function}",
        f"metric={metric}",
        "backend=cuda",
        "run.libraries=[llvm-libm]",
        "run.domains=[core]",
        "metric.collection.min_observations=2",
        "metric.collection.max_observations=2",
        "metric.warmup.initial_launches=1",
    ]
    if metric == "latency":
        arguments += [
            "metric.batch.min_size=2",
            "metric.batch.max_size=2",
            "metric.chain.unroll_factors=[4]",
            "metric.chain.min_length=512",
            "metric.chain.max_length=512",
        ]
        title = "Latency (ns/call)"
    else:
        arguments += [
            "metric.geometry.unroll_factors=[4]",
            "metric.geometry.block_sizes=[128,256]",
            "metric.geometry.waves_per_grid=[1]",
            "metric.search.num_finalists=1",
            "metric.throttle.min_clock_ratio=0",
        ]
        title = "Throughput (Gcall/s)"

    for show_details in (False, True):
        result = subprocess.run(
            [*arguments, *(["--details"] if show_details else [])],
            cwd=tmp_path,
            env={**os.environ, "HYDRA_FULL_ERROR": "0", "COLUMNS": "140"},
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

        assert result.returncode == 0, result.stderr

        assert signature in result.stdout
        assert title in result.stdout
        assert "cuda — 0:" in result.stdout
        assert "Domain: core" in result.stdout
        assert "llvm-libm" in result.stdout
        assert result.stdout.count("Observations:") == 1
        assert "Stationarity" in result.stdout
        assert ("Configuration and Provenance" in result.stdout) == show_details
        if metric == "latency":
            assert ("Single-input identity cost (float32):" in result.stdout) == (
                show_details
            )
            assert ("Estimated timer quantum:" in result.stdout) == show_details
            if function == "hypotf" and show_details:
                assert "Dependency cost discount:" in result.stdout
                assert "Dependency cost discount: skipped" not in result.stdout
        else:
            assert "Aggregate" in result.stdout
            assert ("Precision of aggregate: CI [" in result.stdout) == show_details
            assert ("calls/observation" in result.stdout) == show_details
            assert ("Estimates:" in result.stdout) == show_details
            assert "L2 cache" not in result.stdout
