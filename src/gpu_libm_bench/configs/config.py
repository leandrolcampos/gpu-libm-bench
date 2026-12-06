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

"""Schemas, loading, and validation for build and experiment configurations."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any, cast

from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from . import yaml

# ===----------------------------------------------------------------------=== #
# Function signatures and input domains
# ===----------------------------------------------------------------------=== #


@dataclass
class ArgumentConfig:
    name: str
    type: str
    role: str


@dataclass
class SignatureConfig:
    return_type: str
    arguments: list[ArgumentConfig]


DistributionConfig = dict[str, Any]


@dataclass
class InputGeneratorConfig:
    name: str


@dataclass
class RandomGeneratorConfig(InputGeneratorConfig):
    inputs: dict[str, DistributionConfig]


@dataclass
class DomainConfig:
    generator: InputGeneratorConfig


@dataclass
class FunctionConfig:
    name: str
    signature: SignatureConfig
    domains: dict[str, DomainConfig]


# ===----------------------------------------------------------------------=== #
# Measurement metrics
# ===----------------------------------------------------------------------=== #


@dataclass
class MetricConfig:
    name: str
    unit: str


@dataclass
class CollectionConfig:
    min_observations: int
    max_observations: int
    confidence_level: float
    max_relative_error: float


@dataclass
class StationarityCheckConfig:
    enabled: bool
    confidence_level: float
    relative_tolerance: float


@dataclass
class WarmupConfig:
    initial_launches: int
    between_kernel_launches: int


@dataclass
class ThrottleConfig:
    min_clock_ratio: float
    initial_delay_s: float


@dataclass
class LatencyBatchConfig:
    min_size: int
    max_size: int
    min_duration_ms: float
    max_duration_ms: float


@dataclass
class LatencyChainConfig:
    unroll_factors: list[int]
    num_passes: int
    min_length: int
    max_length: int
    min_pass_duration_us: float
    max_pass_duration_us: float
    max_fixed_cost_ratio: float
    max_quantization_error: float
    discount_dependency_cost: bool


@dataclass
class LatencyConfig(MetricConfig):
    case_timeout_s: float
    batch: LatencyBatchConfig
    chain: LatencyChainConfig
    collection: CollectionConfig
    stationarity_check: StationarityCheckConfig
    warmup: WarmupConfig
    throttle: ThrottleConfig


@dataclass
class ThroughputBatchConfig:
    min_size: int
    max_memory_ratio: float


@dataclass
class ThroughputGeometryConfig:
    unroll_factors: list[int]
    block_sizes: list[int]
    waves_per_grid: list[int]


@dataclass
class ThroughputPassesConfig:
    min_passes: int
    max_passes: int
    min_launch_duration_ms: float
    max_launch_duration_ms: float
    max_fixed_cost_ratio: float


@dataclass
class ThroughputSearchConfig:
    num_finalists: int
    screening_launches: int
    min_screening_duration_ms: float
    max_screening_duration_ms: float


@dataclass
class ThroughputConfig(MetricConfig):
    case_timeout_s: float
    batch: ThroughputBatchConfig
    geometry: ThroughputGeometryConfig
    passes: ThroughputPassesConfig
    search: ThroughputSearchConfig
    collection: CollectionConfig
    stationarity_check: StationarityCheckConfig
    warmup: WarmupConfig
    throttle: ThrottleConfig


# ===----------------------------------------------------------------------=== #
# Backends, toolchains, and libraries
# ===----------------------------------------------------------------------=== #


@dataclass
class BackendConfig:
    name: str
    target_triple: str
    architecture: str | None = None
    device_id: int = 0
    sdk_root: str | None = None


@dataclass
class LLVMConfig:
    root: str | None = None


@dataclass
class LibraryBitcodeConfig:
    bitcode_path: str | None = None


@dataclass
class LibraryFunctionConfig:
    symbol: str | None = None


@dataclass
class NVVMReflectConfig:
    symbol: str
    value: int | bool | None = None


@dataclass
class LibraryConfig:
    name: str
    backends: dict[str, LibraryBitcodeConfig]
    functions: dict[str, LibraryFunctionConfig] = field(default_factory=dict)
    nvvm_reflect: dict[str, NVVMReflectConfig] = field(default_factory=dict)

    def symbol_for(self, function: str) -> str:
        symbol = self.functions[function].symbol
        return function if symbol is None else symbol


# ===----------------------------------------------------------------------=== #
# Build and experiment schemas
# ===----------------------------------------------------------------------=== #


@dataclass
class BuildConfig:
    backend: BackendConfig
    llvm: LLVMConfig
    library: LibraryConfig | None = None


@dataclass
class RunConfig:
    seed: int
    domains: list[str] | None = None
    libraries: list[str] | None = None


@dataclass
class ExperimentConfig:
    function: FunctionConfig
    metric: MetricConfig
    backend: BackendConfig
    libraries: dict[str, LibraryConfig]
    run: RunConfig
    llvm: LLVMConfig


# ===----------------------------------------------------------------------=== #
# Schema registration and configuration loading
# ===----------------------------------------------------------------------=== #


def register_config_schema() -> None:
    ConfigStore.instance().store(
        name="build_schema",
        node=BuildConfig,
        provider="gpu-libm-bench",
        replace=True,
    )

    ConfigStore.instance().store(
        name="experiment_schema",
        node=ExperimentConfig,
        provider="gpu-libm-bench",
        replace=True,
    )

    ConfigStore.instance().store(
        group="schema/metric",
        name="latency",
        node=LatencyConfig,
        package="metric",
        provider="gpu-libm-bench",
        replace=True,
    )

    ConfigStore.instance().store(
        group="schema/metric",
        name="throughput",
        node=ThroughputConfig,
        package="metric",
        provider="gpu-libm-bench",
        replace=True,
    )

    ConfigStore.instance().store(
        group="schema/input_generator",
        name="random",
        node=RandomGeneratorConfig,
        provider="gpu-libm-bench",
        replace=True,
    )


def load_function_signature_config(name: str) -> SignatureConfig:
    config = _load_packaged_config("function", name)
    structured = OmegaConf.merge(
        OmegaConf.structured(SignatureConfig), config.signature
    )
    return cast("SignatureConfig", OmegaConf.to_object(structured))


def load_library_config(name: str) -> LibraryConfig:
    config = _load_packaged_config("library", name)
    structured = OmegaConf.merge(OmegaConf.structured(LibraryConfig), config)
    library_config = cast("LibraryConfig", OmegaConf.to_object(structured))
    _validate_library_config(library_config)
    return library_config


def _load_packaged_config(group: str, name: str) -> DictConfig:
    resource = files(yaml).joinpath(group, f"{name}.yaml")
    with resource.open(encoding="utf-8") as stream:
        return cast("DictConfig", OmegaConf.load(stream))


# ===----------------------------------------------------------------------=== #
# Configuration validation
# ===----------------------------------------------------------------------=== #


def validate_build_config(config: DictConfig) -> BuildConfig:
    structured = OmegaConf.merge(OmegaConf.structured(BuildConfig), config)
    build = cast("BuildConfig", OmegaConf.to_object(structured))

    _validate_backend_config(build.backend)
    if build.library is not None:
        _validate_library_config(build.library)

    return build


def validate_experiment_config(config: DictConfig) -> ExperimentConfig:
    structured = OmegaConf.merge(OmegaConf.structured(ExperimentConfig), config)
    experiment = cast("ExperimentConfig", OmegaConf.to_object(structured))

    _validate_backend_config(experiment.backend)

    domains = experiment.function.domains
    if not domains:
        raise ValueError("function.domains must contain at least one domain")
    if any(not name.strip() for name in domains):
        raise ValueError("domain names must not be empty")

    selected = experiment.run.domains
    if selected is not None:
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("run.domains must be a nonempty list without duplicates")

        for name in selected:
            if name not in domains:
                raise ValueError(f"run.domains contains an unknown domain: {name!r}")

    _validate_function_inputs(
        experiment.function, domains if selected is None else selected
    )

    for name, library_config in experiment.libraries.items():
        _validate_library_config(library_config)
        if not name.strip() or name != library_config.name:
            raise ValueError("library catalog keys must match nonempty library names")

    selected_libraries = experiment.run.libraries
    if selected_libraries is not None:
        if not selected_libraries or len(set(selected_libraries)) != len(
            selected_libraries
        ):
            raise ValueError("run.libraries must be a nonempty list without duplicates")

        for name in selected_libraries:
            if name not in experiment.libraries:
                raise ValueError(f"run.libraries contains an unknown library: {name!r}")

    return experiment


def _validate_backend_config(backend: BackendConfig) -> None:
    if not backend.name.strip():
        raise ValueError("backend.name must not be empty")


def _validate_library_config(library_config: LibraryConfig) -> None:
    if not library_config.name.strip():
        raise ValueError("library.name must not be empty")

    for name, binding in library_config.functions.items():
        if not name.strip():
            raise ValueError("library function name must not be empty")
        if binding.symbol is not None and not binding.symbol.strip():
            raise ValueError(
                f"library {library_config.name!r} function {name!r}: "
                "symbol must not be empty"
            )


def _validate_function_inputs(
    function: FunctionConfig, domain_names: Iterable[str]
) -> None:
    arguments = function.signature.arguments
    names = [argument.name for argument in arguments]
    if len(set(names)) != len(names):
        raise ValueError("signature argument names must be unique")
    if any(argument.role not in {"input", "output"} for argument in arguments):
        raise ValueError("signature argument roles must be 'input' or 'output'")

    inputs = {argument.name for argument in arguments if argument.role == "input"}
    if not inputs:
        raise ValueError("signature must declare at least one input argument")

    for name in domain_names:
        generator = function.domains[name].generator
        if (
            isinstance(generator, RandomGeneratorConfig)
            and set(generator.inputs) != inputs
        ):
            raise ValueError(
                f"domain {name!r} inputs must match the signature input arguments"
            )
