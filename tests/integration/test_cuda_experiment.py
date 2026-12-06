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

from dataclasses import replace
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from gpu_libm_bench.configs import (
    ThroughputConfig,
    register_config_schema,
    validate_experiment_config,
)
from gpu_libm_bench.experiment import Experiment, ThroughputResults
from gpu_libm_bench.experiment import experiment as experiment_module
from gpu_libm_bench.gpu import DeviceModule, DeviceStream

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


def test_throughput_cuda_replays_reference_inputs_when_interleaved_or_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        config = validate_experiment_config(
            compose(
                config_name="experiment_config",
                overrides=[
                    "function=expf",
                    "metric=throughput",
                    "backend=cuda",
                    "run.libraries=[libdevice,llvm-libm]",
                    "run.domains=[core]",
                    "metric.geometry.unroll_factors=[1]",
                    "metric.geometry.block_sizes=[128]",
                    "metric.geometry.waves_per_grid=[1]",
                    "metric.passes.min_passes=8",
                    "metric.passes.max_passes=8",
                    "metric.collection.min_observations=3",
                    "metric.collection.max_observations=3",
                    "metric.throttle.min_clock_ratio=0",
                ],
            )
        )
    assert isinstance(config.metric, ThroughputConfig)
    monkeypatch.setattr(
        experiment_module.paths, "build_root", lambda: tmp_path / "build"
    )

    libraries = WeakKeyDictionary()
    resident = WeakKeyDictionary()
    profiled: dict[str, list] = {}
    num_transfers = 0
    get_kernel = DeviceModule.get_kernel
    copy_to_device = DeviceStream.copy_to_device
    launch_and_profile = DeviceStream.launch_and_profile

    def track_kernel(module, symbol, *, spec):
        kernel = get_kernel(module, symbol, spec=spec)
        libraries[kernel] = module.image.library
        return kernel

    def track_copy(stream, *, destination, source):
        nonlocal num_transfers
        copy_to_device(stream, destination=destination, source=source)
        resident[destination] = source
        num_transfers += 1

    def track_launch(stream, kernel, *args, config, metrics):
        profile = launch_and_profile(
            stream, kernel, *args, config=config, metrics=metrics
        )
        num_passes, _, batch_size, _, device_input = args
        source = resident[device_input]
        profiled.setdefault(libraries[kernel], []).append(
            (int(num_passes), int(batch_size), config, source[: int(batch_size)])
        )
        return profile

    monkeypatch.setattr(DeviceModule, "get_kernel", track_kernel)
    monkeypatch.setattr(DeviceStream, "copy_to_device", track_copy)
    monkeypatch.setattr(DeviceStream, "launch_and_profile", track_launch)

    def run(experiment_config):
        nonlocal num_transfers
        profiled.clear()
        num_transfers = 0
        result = Experiment(experiment_config).run()
        results = result.results_for(ThroughputResults)
        assert num_transfers == 3 * len(results)
        reference_inputs = {}
        for library_result in results:
            library = library_result.image_build_info.image.library
            case = library_result["core"]
            calibration = case.measurement.calibration
            reference = (
                calibration.num_passes,
                calibration.batch_size,
                calibration.launch_plan.launch_config,
            )
            reference_inputs[library] = [
                source
                for passes, size, launch, source in profiled[library]
                if (passes, size, launch) == reference
            ]
            assert len(reference_inputs[library]) == case.num_observations == 3
            assert np.isfinite(case.aggregate) and case.aggregate > 0.0
            assert (
                case.aggregate_lower_bound
                <= case.aggregate
                <= case.aggregate_upper_bound
            )
        return results, reference_inputs

    checked, checked_inputs = run(config)
    assert list(checked_inputs) == ["libdevice", "llvm-libm"]
    assert all(
        len(library["core"].measurement.stationarity.contrasts) == 3
        for library in checked
    )

    unchecked_config = replace(
        config,
        metric=replace(
            config.metric,
            stationarity_check=replace(config.metric.stationarity_check, enabled=False),
        ),
    )
    unchecked, unchecked_inputs = run(unchecked_config)
    assert all(
        library["core"].measurement.stationarity.num_rounds == 0
        for library in unchecked
    )
    for library in checked_inputs:
        np.testing.assert_array_equal(
            checked_inputs[library], unchecked_inputs[library]
        )

    _, solo_inputs = run(
        replace(config, run=replace(config.run, libraries=["libdevice"]))
    )
    np.testing.assert_array_equal(checked_inputs["libdevice"], solo_inputs["libdevice"])
