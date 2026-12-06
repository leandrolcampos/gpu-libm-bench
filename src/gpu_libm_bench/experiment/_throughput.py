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

"""Throughput experiment execution."""

from collections.abc import Collection, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic

import numpy as np

from gpu_libm_bench.benchmarks.throughput import (
    ThroughputBenchmark,
    ThroughputDeadlineExceeded,
    ThroughputResult,
    analyze,
    validate_throughput_config,
)
from gpu_libm_bench.compiler.images import DeviceImageBuildInfo
from gpu_libm_bench.configs import FunctionConfig, ThroughputConfig
from gpu_libm_bench.gpu import DeviceInfo, DeviceStream
from gpu_libm_bench.inputs import InputGenerator
from gpu_libm_bench.kernels import KernelKind, KernelRequest, KernelSpec

# ===----------------------------------------------------------------------=== #
# Results
# ===----------------------------------------------------------------------=== #


@dataclass(frozen=True, slots=True)
class ThroughputResults(Mapping[str, ThroughputResult]):
    image_build_info: DeviceImageBuildInfo
    results: tuple[ThroughputResult, ...]

    def __post_init__(self) -> None:
        domains = [result.measurement.domain for result in self.results]
        if len(set(domains)) != len(domains):
            raise ValueError(
                "throughput results must contain at most one result per domain"
            )

    def __getitem__(self, domain: str) -> ThroughputResult:
        for result in self.results:
            if result.measurement.domain == domain:
                return result
        raise KeyError(domain)

    def __iter__(self) -> Iterator[str]:
        return (result.measurement.domain for result in self.results)

    def __len__(self) -> int:
        return len(self.results)

    def validate_against(
        self,
        *,
        device_info: DeviceInfo,
        domain_names: Collection[str],
        generator_descriptions: Mapping[str, str],
    ) -> None:
        for result in self.results:
            if result.measurement.device_info != device_info:
                raise ValueError("measurement device does not match device_info")

            domain = result.measurement.domain
            if domain not in domain_names:
                raise ValueError(f"throughput result has an unknown domain: {domain!r}")
            if domain not in generator_descriptions:
                raise ValueError(f"domain {domain!r} has no generator description")


def validate_results(
    results: tuple[ThroughputResults, ...],
    *,
    device_info: DeviceInfo,
    domain_names: Collection[str],
    generator_descriptions: Mapping[str, str],
) -> None:
    domains = set(results[0]) if results else set()
    for library_result in results:
        library_result.validate_against(
            device_info=device_info,
            domain_names=domain_names,
            generator_descriptions=generator_descriptions,
        )
        if set(library_result) != domains:
            raise ValueError(
                "throughput libraries must have results for the same domains"
            )


# ===----------------------------------------------------------------------=== #
# Execution
# ===----------------------------------------------------------------------=== #


def run(
    function: FunctionConfig,
    image_build_infos: Sequence[DeviceImageBuildInfo],
    input_generators: Mapping[str, InputGenerator],
    config: ThroughputConfig,
    *,
    stream: DeviceStream,
    device_info: DeviceInfo,
    ordering_rng: np.random.Generator,
) -> tuple[ThroughputResults, ...]:
    validate_throughput_config(config)
    if not image_build_infos:
        return ()
    libraries = tuple(info.image.library for info in image_build_infos)
    seen: set[str] = set()
    for library in libraries:
        if library in seen:
            raise ValueError(f"duplicate throughput library: {library!r}")
        seen.add(library)

    benchmarks = _prepare_benchmarks(
        function,
        image_build_infos,
        stream=stream,
        device_info=device_info,
        config=config,
    )
    results: dict[str, list[ThroughputResult]] = {library: [] for library in libraries}
    last_library: str | None = None
    for generator in input_generators.values():
        domain_results, last_library = _measure_domain(
            function.name,
            benchmarks,
            generator,
            ordering_rng=ordering_rng,
            last_library=last_library,
            config=config,
        )
        for library, result in domain_results.items():
            results[library].append(result)

    return tuple(
        ThroughputResults(info, tuple(results[info.image.library]))
        for info in image_build_infos
    )


def _measure_domain(
    function_name: str,
    benchmarks: Mapping[str, ThroughputBenchmark],
    generator: InputGenerator,
    *,
    ordering_rng: np.random.Generator,
    last_library: str | None,
    config: ThroughputConfig,
) -> tuple[dict[str, ThroughputResult], str | None]:
    calibration_gen, sampling_gen, stationarity_gen = generator.spawn(3)
    remaining_s = dict.fromkeys(benchmarks, config.case_timeout_s)

    @contextmanager
    def turn(library: str, phase: str) -> Generator[float, None, None]:
        label = f"{function_name} ({library}): {phase} for domain {generator.domain!r}"
        budget = f"{config.case_timeout_s:g} s case budget (metric.case_timeout_s)"
        exceeded = f"{label} exceeded the {budget}"
        if remaining_s[library] <= 0.0:
            raise TimeoutError(exceeded)
        deadline = monotonic() + remaining_s[library]
        try:
            yield deadline
        except ThroughputDeadlineExceeded as error:
            message = exceeded
            if error.detail:
                message = f"{message} ({error.detail})"
            raise TimeoutError(message) from error
        except TimeoutError as error:
            raise TimeoutError(f"{label} timed out ({budget}): {error}") from error

        remaining_s[library] = deadline - monotonic()
        if remaining_s[library] <= 0.0:
            raise TimeoutError(exceeded)

    calibrations = {}
    for library in ordering_rng.permutation(list(benchmarks)).tolist():
        benchmark = benchmarks[library]
        with turn(library, "throughput calibration") as deadline:
            calibrations[library] = benchmark.calibrate_workload(
                calibration_gen, deadline=deadline
            )
        if not benchmark.is_fixed_workload:
            last_library = library

    collectors = {
        library: benchmark.create_collector(
            calibrations[library], sampling_gen, stationarity_generator=stationarity_gen
        )
        for library, benchmark in benchmarks.items()
    }
    active = list(collectors)
    while active:
        for library in ordering_rng.permutation(active).tolist():
            with turn(library, "throughput confirmation") as deadline:
                warmup_launches = (
                    config.warmup.between_kernel_launches
                    if last_library is not None and last_library != library
                    else 0
                )
                collectors[library].measure_next_round(
                    deadline=deadline, warmup_launches=warmup_launches
                )
            last_library = library
        active = [library for library in active if not collectors[library].is_finished]

    return (
        {
            library: analyze(collector.build_measurement())
            for library, collector in collectors.items()
        },
        last_library,
    )


def _prepare_benchmarks(
    function: FunctionConfig,
    image_build_infos: Sequence[DeviceImageBuildInfo],
    *,
    stream: DeviceStream,
    device_info: DeviceInfo,
    config: ThroughputConfig,
) -> dict[str, ThroughputBenchmark]:
    kind = KernelKind.THROUGHPUT
    spec = KernelSpec.from_config(function, kind=kind)
    device = stream.get_device()
    benchmarks = {}
    for info in image_build_infos:
        library = info.image.library
        module = device.load_module(info.image)
        kernels = {
            factor: module.get_kernel(
                KernelRequest(
                    library, function.name, kind, unroll_factor=factor
                ).symbol,
                spec=spec,
            )
            for factor in config.geometry.unroll_factors
        }
        benchmarks[library] = ThroughputBenchmark(
            kernels, stream=stream, device_info=device_info, config=config
        )
    return benchmarks
