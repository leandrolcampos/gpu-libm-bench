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

"""Integration tests for CUDA experiments and incremental image builds."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from gpu_libm_bench.configs import register_config_schema, validate_experiment_config
from gpu_libm_bench.experiment import Experiment
from gpu_libm_bench.experiment import experiment as experiment_module

pytestmark = [pytest.mark.cuda, pytest.mark.execution]


def test_experiment_compares_libraries_and_reuses_their_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        config = validate_experiment_config(
            compose(
                config_name="experiment_config",
                overrides=[
                    "function=expf",
                    "metric=latency",
                    "backend=cuda",
                    "run.domains=[core]",
                    "metric.collection.min_observations=3",
                    "metric.collection.max_observations=3",
                    "metric.batch.min_size=3",
                    "metric.batch.max_size=3",
                    "metric.chain.unroll_factors=[4]",
                    "metric.chain.min_length=512",
                    "metric.chain.max_length=512",
                    "metric.warmup.initial_launches=1",
                ],
            )
        )

    monkeypatch.setattr(
        experiment_module.paths, "build_root", lambda: tmp_path / "build"
    )

    first = Experiment(config).run()
    images = [result.image_build_info.image for result in first.results]
    assert [image.library for image in images] == ["llvm-libm", "libdevice"]

    timestamps = [image.image_path.stat().st_mtime_ns for image in images]
    second = Experiment(config).run()

    assert [image.image_path.stat().st_mtime_ns for image in images] == timestamps
    assert first.config.backend.architecture == first.device_info.architecture

    for before, after in zip(first.results, second.results, strict=True):
        assert before.image_build_info == after.image_build_info
        assert list(before) == list(after) == ["core"]
        result = before["core"]
        assert result.measurement.elapsed_ticks.shape == (3,)
        assert np.isfinite(result.mean)
