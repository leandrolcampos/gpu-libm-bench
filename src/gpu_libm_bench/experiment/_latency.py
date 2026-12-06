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

"""Latency experiment execution."""

from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic

import numpy as np

from gpu_libm_bench import inputs
from gpu_libm_bench.benchmarks.latency import (
    DependencyCostEstimate,
    LatencyBenchmark,
    LatencyCalibration,
    LatencyCollector,
    LatencyDeadlineExceeded,
    LatencyResult,
    LatencyStationarityChecker,
    analyze,
    estimate_dependency_cost,
    get_identity_function_name,
    validate_latency_config,
)
from gpu_libm_bench.compiler.images import DeviceImageBuildInfo
from gpu_libm_bench.configs import (
    ArgumentConfig,
    FunctionConfig,
    LatencyConfig,
    SignatureConfig,
)
from gpu_libm_bench.gpu import DeviceInfo, DeviceStream
from gpu_libm_bench.kernels import (
    KernelKind,
    KernelRequest,
    KernelSpec,
)

# ===----------------------------------------------------------------------=== #
# Results
# ===----------------------------------------------------------------------=== #


@dataclass(frozen=True, slots=True)
class LatencyResults(Mapping[str, LatencyResult]):
    image_build_info: DeviceImageBuildInfo
    results: tuple[LatencyResult, ...]
    dependency_cost: DependencyCostEstimate | None = None

    def __post_init__(self) -> None:
        domains = [result.measurement.domain for result in self.results]
        if len(set(domains)) != len(domains):
            raise ValueError(
                "latency results must contain at most one result per domain"
            )

    def __getitem__(self, domain: str) -> LatencyResult:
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
                raise ValueError(f"latency result has an unknown domain: {domain!r}")
            if domain not in generator_descriptions:
                raise ValueError(f"domain {domain!r} has no generator description")


def validate_results(
    results: tuple[LatencyResults, ...],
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
            raise ValueError("latency libraries must have results for the same domains")


# ===----------------------------------------------------------------------=== #
# Execution
# ===----------------------------------------------------------------------=== #


def run(
    function: FunctionConfig,
    image_build_infos: Sequence[DeviceImageBuildInfo],
    input_generators: Mapping[str, inputs.InputGenerator],
    config: LatencyConfig,
    *,
    stream: DeviceStream,
    device_info: DeviceInfo,
    ordering_rng: np.random.Generator,
) -> tuple[LatencyResults, ...]:
    validate_latency_config(config)
    if not image_build_infos:
        return ()
    libraries = tuple(info.image.library for info in image_build_infos)
    seen: set[str] = set()
    for library in libraries:
        if library in seen:
            raise ValueError(f"duplicate latency library: {library!r}")
        seen.add(library)
    prepared, dependency_cost = _prepare_benchmarks(
        function,
        image_build_infos,
        stream=stream,
        device_info=device_info,
        config=config,
    )

    benchmarks = dict(zip(libraries, prepared, strict=True))
    results: dict[str, list[LatencyResult]] = {library: [] for library in libraries}
    last_library: str | None = None
    for generator in input_generators.values():
        domain_results, last_library = _measure_domain(
            function.name,
            benchmarks,
            generator,
            timer_quantum_ns=dependency_cost.timer_quantum_ns,
            ordering_rng=ordering_rng,
            last_library=last_library,
            config=config,
        )
        for library, result in domain_results.items():
            results[library].append(result)

    return tuple(
        LatencyResults(info, tuple(results[info.image.library]), dependency_cost)
        for info in image_build_infos
    )


def _measure_domain(
    function_name: str,
    benchmarks: Mapping[str, LatencyBenchmark],
    generator: inputs.InputGenerator,
    *,
    timer_quantum_ns: float,
    ordering_rng: np.random.Generator,
    last_library: str | None,
    config: LatencyConfig,
) -> tuple[dict[str, LatencyResult], str | None]:
    calibration_gen, collection_gen, stationarity_gen = generator.spawn(3)
    calibration_batch = calibration_gen.batch(
        min(32, config.collection.min_observations)
    )
    warmup_batch = calibration_batch[:1]
    remaining_s = dict.fromkeys(benchmarks, config.case_timeout_s)
    calibrations: dict[str, LatencyCalibration] = {}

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
        except LatencyDeadlineExceeded as error:
            message = exceeded
            if error.detail:
                message = f"{message} ({error.detail})"
            raise TimeoutError(message) from error
        except TimeoutError as error:
            raise TimeoutError(f"{label} timed out ({budget}): {error}") from error

        remaining_s[library] = deadline - monotonic()
        if remaining_s[library] <= 0.0:
            raise TimeoutError(exceeded)

    for library in ordering_rng.permutation(list(benchmarks)).tolist():
        benchmark = benchmarks[library]
        with turn(library, "latency calibration") as deadline:
            calibration = benchmark.calibrate_workload(
                calibration_batch, timer_quantum_ns=timer_quantum_ns, deadline=deadline
            )
        calibrations[library] = calibration
        if not benchmark.is_fixed_workload:
            last_library = library

    def interleave[T: (LatencyCollector, LatencyStationarityChecker)](
        cases: Mapping[str, T], advance: Callable[[T, float], None], *, phase: str
    ) -> None:
        nonlocal last_library
        warmup_launches = config.warmup.between_kernel_launches
        active = [library for library, case in cases.items() if not case.is_finished]
        while active:
            for library in ordering_rng.permutation(active).tolist():
                with turn(library, phase) as deadline:
                    if (
                        warmup_launches
                        and last_library is not None
                        and last_library != library
                    ):
                        calibration = calibrations[library]
                        benchmarks[library].warmup(
                            warmup_batch,
                            unroll_factor=calibration.unroll_factor,
                            num_passes=calibration.num_passes,
                            chain_length=calibration.chain_length,
                            launches=warmup_launches,
                            deadline=deadline,
                        )
                    advance(cases[library], deadline)
                    last_library = library
            active = [library for library in active if not cases[library].is_finished]

    collectors = {
        library: benchmark.create_collector(calibrations[library], collection_gen)
        for library, benchmark in benchmarks.items()
    }
    interleave(
        collectors,
        lambda collector, deadline: collector.measure_next_batch(deadline=deadline),
        phase="latency collection",
    )

    checkers = {
        library: benchmark.create_stationarity_checker(
            calibrations[library], stationarity_gen
        )
        for library, benchmark in benchmarks.items()
    }
    interleave(
        checkers,
        lambda checker, deadline: checker.measure_next_round(deadline=deadline),
        phase="stationarity check",
    )

    results = {
        library: analyze(collector.build_measurement(checkers[library].result))
        for library, collector in collectors.items()
    }
    return results, last_library


def _prepare_benchmarks(
    function: FunctionConfig,
    image_build_infos: Sequence[DeviceImageBuildInfo],
    *,
    stream: DeviceStream,
    device_info: DeviceInfo,
    config: LatencyConfig,
) -> tuple[tuple[LatencyBenchmark, ...], DependencyCostEstimate]:
    kind = KernelKind.LATENCY
    spec = KernelSpec.from_config(function, kind=kind)
    identity_name, identity_spec = _get_identity_control(function.signature.return_type)

    device = stream.get_device()
    modules = [device.load_module(info.image) for info in image_build_infos]
    first_module = modules[0]
    dependency_cost = estimate_dependency_cost(
        stream=stream,
        device_info=device_info,
        control_unroll16=first_module.get_kernel(
            f"{identity_name}Latency16", spec=identity_spec
        ),
        control_unroll64=first_module.get_kernel(
            f"{identity_name}Latency64", spec=identity_spec
        ),
        warmup_launches=config.warmup.initial_launches,
        throttle_config=config.throttle,
    )

    benchmarks = []
    for info, module in zip(image_build_infos, modules, strict=True):
        kernels = {
            factor: module.get_kernel(
                KernelRequest(
                    info.image.library, function.name, kind, unroll_factor=factor
                ).symbol,
                spec=spec,
            )
            for factor in config.chain.unroll_factors
        }
        benchmarks.append(
            LatencyBenchmark(
                kernels,
                stream=stream,
                device_info=device_info,
                dependency_cost=dependency_cost,
                config=config,
            )
        )

    return tuple(benchmarks), dependency_cost


def _get_identity_control(return_type: str) -> tuple[str, KernelSpec]:
    return_type = return_type.strip()
    signature = SignatureConfig(
        return_type, [ArgumentConfig("x", return_type, "input")]
    )
    spec = KernelSpec.from_config(
        FunctionConfig(name="identity", signature=signature, domains={}),
        kind=KernelKind.LATENCY,
    )
    dtype = next(arg.dtype for arg in spec.arguments if arg.name == "x")
    return get_identity_function_name(dtype), spec
